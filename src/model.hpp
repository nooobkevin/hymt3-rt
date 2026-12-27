#pragma once
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <fstream>
#include <stdexcept>
#include <algorithm>
#include "config.hpp"
#include "gguf.hpp"
#include "kernels.hpp"

namespace hymt3 {

static inline void hip_check(hipError_t e, const char* expr, const char* file, int line) {
    if (e != hipSuccess) {
        fprintf(stderr, "HIP error %d (%s) at %s:%d: %s\n", (int)e, hipGetErrorString(e), file, line, expr);
        std::exit(1);
    }
}
#define HY_HIP(x) ::hymt3::hip_check((x), #x, __FILE__, __LINE__)

static inline size_t align256(size_t x) { return (x + 255ull) & ~255ull; }

// Packed on-disk cache for Tile-16 weights (single source of truth for model upload)
struct CacheHeader {
    char magic[8];   // "HYMT3T16"
    uint32_t version; // 1
    uint32_t reserved;
    uint64_t total_bytes;
    uint64_t src_gguf_size;
};

struct SlabLayout {
    size_t total = 0;
    size_t alloc(size_t bytes) {
        size_t off = total;
        total = align256(total + bytes);
        return off;
    }
};

// Helper to repack Q8_0 (supports vertical concat for QKV!) directly into host slab pointers
static inline void repack_q8_0_into(const BlockQ8_0* src, int src_rows, int dst_row0, int K,
                                    int8_t* dst_qs, uint16_t* dst_d) {
    int nb = K / 32;
    for (int m = 0; m < src_rows; ++m) {
        int dm = dst_row0 + m;
        int mt = dm >> 4, r = dm & 15;
        for (int blk = 0; blk < nb; ++blk) {
            const BlockQ8_0& b = src[(size_t)m * nb + blk];
            size_t base = (size_t)(mt * nb + blk) * 16;
            dst_d[base + r] = b.d;
            memcpy(&dst_qs[(base * 2 + r) * 16], b.qs, 16);
            memcpy(&dst_qs[(base * 2 + 16 + r) * 16], b.qs + 16, 16);
        }
    }
}

static inline void repack_q4_k_into(const BlockQ4_K* src, int M, int K,
                                    uint8_t* dst_qs, uint16_t* dst_scmn, uint32_t* dst_dm) {
    int nb = K / 32, nsb = K / 256;
    for (int m = 0; m < M; ++m) {
        int mt = m >> 4, r = m & 15;
        for (int sb = 0; sb < nsb; ++sb) {
            const BlockQ4_K& b = src[(size_t)m * nsb + sb];
            dst_dm[(size_t)(mt * nsb + sb) * 16 + r] = (uint32_t)b.d | ((uint32_t)b.dmin << 16);
            for (int pair = 0; pair < 4; ++pair) {
                uint8_t sc0, m0, sc1, m1;
                get_scale_min_k4(pair * 2 + 0, b.scales, &sc0, &m0);
                get_scale_min_k4(pair * 2 + 1, b.scales, &sc1, &m1);
                int blk0 = sb * 8 + pair * 2 + 0;
                int blk1 = sb * 8 + pair * 2 + 1;
                size_t i0 = (size_t)(mt * nb + blk0) * 16 + r;
                size_t i1 = (size_t)(mt * nb + blk1) * 16 + r;
                dst_scmn[i0] = (uint16_t)sc0 | ((uint16_t)m0 << 8);
                dst_scmn[i1] = (uint16_t)sc1 | ((uint16_t)m1 << 8);
                const uint8_t* qp = b.qs + pair * 32;
                uint8_t* o0 = &dst_qs[i0 * 16];
                uint8_t* o1 = &dst_qs[i1 * 16];
                for (int l = 0; l < 16; ++l) {
                    o0[l] = (uint8_t)((qp[l] & 0xF) | ((qp[l + 16] & 0xF) << 4));
                    o1[l] = (uint8_t)((qp[l] >> 4)  | ((qp[l + 16] >> 4)  << 4));
                }
            }
        }
    }
}

static inline void repack_q6_k_into(const BlockQ6_K* src, int M, int K,
                                    uint8_t* dst_ql, uint8_t* dst_qh, int8_t* dst_sc, uint16_t* dst_d) {
    int nb = K / 32, nsb = K / 256;
    for (int m = 0; m < M; ++m) {
        int mt = m >> 4, r = m & 15;
        for (int sb = 0; sb < nsb; ++sb) {
            const BlockQ6_K& b = src[(size_t)m * nsb + sb];
            dst_d[(size_t)(mt * nsb + sb) * 16 + r] = b.d;
            for (int half = 0; half < 2; ++half) {
                const uint8_t* ql = b.ql + half * 64;
                const uint8_t* qh = b.qh + half * 32;
                const int8_t* sc = b.scales + half * 8;
                int blk_base = sb * 8 + half * 4;
                auto idx_of = [&](int k_blk) -> size_t { return (size_t)(mt * nb + k_blk) * 16 + r; };
                repack_q6_k_block32(ql,      qh, 0, 0, &dst_ql[idx_of(blk_base + 0) * 16], &dst_qh[idx_of(blk_base + 0) * 8]);
                repack_q6_k_block32(ql + 32, qh, 0, 2, &dst_ql[idx_of(blk_base + 1) * 16], &dst_qh[idx_of(blk_base + 1) * 8]);
                repack_q6_k_block32(ql,      qh, 4, 4, &dst_ql[idx_of(blk_base + 2) * 16], &dst_qh[idx_of(blk_base + 2) * 8]);
                repack_q6_k_block32(ql + 32, qh, 4, 6, &dst_ql[idx_of(blk_base + 3) * 16], &dst_qh[idx_of(blk_base + 3) * 8]);
                for (int q = 0; q < 4; ++q) {
                    size_t si = idx_of(blk_base + q) * 2;
                    dst_sc[si + 0] = sc[q * 2 + 0];
                    dst_sc[si + 1] = sc[q * 2 + 1];
                }
            }
        }
    }
}

// Map tensor offsets identically on host slab and device slab
static inline void assign_weight_pointers(ModelWeights& w, uint8_t* base, bool set_dims_only = false) {
    (void)set_dims_only;
    SlabLayout L;
    auto ptr_at = [&](size_t bytes) -> uint8_t* { return base + L.alloc(bytes); };

    auto bind_q8 = [&](DevQ8_0_Tile16& t, int M, int K) {
        int Mp = ((M + 15) / 16) * 16;
        t.M = M; t.Mp = Mp; t.K = K;
        t.qs = (int8_t*)ptr_at((size_t)Mp * K);
        t.d  = (_Float16*)ptr_at((size_t)Mp * (K / 32) * 2);
    };
    auto bind_q4k = [&](DevQ4_K_Tile16& t, int M, int K) {
        int Mp = ((M + 15) / 16) * 16;
        t.M = M; t.Mp = Mp; t.K = K;
        t.qs   = (uint8_t*)ptr_at((size_t)Mp * (K / 2));
        t.scmn = (uint16_t*)ptr_at((size_t)Mp * (K / 32) * 2);
        t.dm   = (__half2*)ptr_at((size_t)Mp * (K / 256) * 4);
    };
    auto bind_q6k = [&](DevQ6_K_Tile16& t, int M, int K) {
        int Mp = ((M + 15) / 16) * 16;
        t.M = M; t.Mp = Mp; t.K = K;
        t.ql = (uint8_t*)ptr_at((size_t)Mp * (K / 2));
        t.qh = (uint8_t*)ptr_at((size_t)Mp * (K / 4));
        t.sc = (int8_t*)ptr_at((size_t)Mp * (K / 16));
        t.d  = (_Float16*)ptr_at((size_t)Mp * (K / 256) * 2);
    };

    bind_q6k(w.tok_embd, VOCAB, HIDDEN);
    w.output_norm = (float*)ptr_at((size_t)HIDDEN * 4);
    for (int i = 0; i < NUM_LAYERS; ++i) {
        auto& lw = w.layers[i];
        lw.attn_norm = (float*)ptr_at((size_t)HIDDEN * 4);
        lw.q_norm    = (float*)ptr_at((size_t)HEAD_DIM * 4);
        lw.k_norm    = (float*)ptr_at((size_t)HEAD_DIM * 4);
        lw.ffn_norm  = (float*)ptr_at((size_t)HIDDEN * 4);
        bind_q8(lw.wqkv, QKV_DIM, HIDDEN);
        bind_q8(lw.wo, HIDDEN, HIDDEN);
        bind_q4k(lw.wgate, INTER, HIDDEN);
        bind_q4k(lw.wup, INTER, HIDDEN);
        bind_q6k(lw.wdown, HIDDEN, INTER);
    }
    w.raw_bytes = L.total;
}

static inline ModelWeights load_model_weights(const GgufFile& gguf, const std::string& gguf_path,
                                               const std::string& cache_path) {
    ModelWeights dummy{};
    assign_weight_pointers(dummy, nullptr);
    const size_t total_bytes = dummy.raw_bytes;

    struct stat st{};
    uint64_t src_sz = (stat(gguf_path.c_str(), &st) == 0) ? (uint64_t)st.st_size : 0;

    std::vector<uint8_t> host_buf;
    bool loaded_cache = false;
    if (!cache_path.empty()) {
        std::ifstream ifs(cache_path, std::ios::binary);
        if (ifs) {
            CacheHeader hdr{};
            if (ifs.read((char*)&hdr, sizeof(hdr)) &&
                memcmp(hdr.magic, "HYMT3T16", 8) == 0 &&
                hdr.version == 1 && hdr.total_bytes == total_bytes && hdr.src_gguf_size == src_sz) {
                host_buf.resize(total_bytes);
                if (ifs.read((char*)host_buf.data(), total_bytes)) {
                    loaded_cache = true;
                    fprintf(stderr, "[hymt3-rt] loaded Tile-16 cache %s (%.1f MB)\n",
                            cache_path.c_str(), total_bytes / 1e6);
                }
            }
        }
    }

    if (!loaded_cache) {
        fprintf(stderr, "[hymt3-rt] repacking GGUF -> lossless Tile-16 (%.1f MB)...\n", total_bytes / 1e6);
        host_buf.assign(total_bytes, 0);
        ModelWeights hw{};
        assign_weight_pointers(hw, host_buf.data());

        const auto& te = gguf.tensor("token_embd.weight");
        repack_q6_k_into((const BlockQ6_K*)te.data, VOCAB, HIDDEN,
                         hw.tok_embd.ql, hw.tok_embd.qh, hw.tok_embd.sc, (uint16_t*)hw.tok_embd.d);
        memcpy(hw.output_norm, gguf.tensor("output_norm.weight").data, HIDDEN * 4);

        for (int i = 0; i < NUM_LAYERS; ++i) {
            std::string p = "blk." + std::to_string(i) + ".";
            auto& lw = hw.layers[i];
            memcpy(lw.attn_norm, gguf.tensor(p + "attn_norm.weight").data, HIDDEN * 4);
            memcpy(lw.q_norm,    gguf.tensor(p + "attn_q_norm.weight").data, HEAD_DIM * 4);
            memcpy(lw.k_norm,    gguf.tensor(p + "attn_k_norm.weight").data, HEAD_DIM * 4);
            memcpy(lw.ffn_norm,  gguf.tensor(p + "ffn_norm.weight").data, HIDDEN * 4);

            repack_q8_0_into((const BlockQ8_0*)gguf.tensor(p + "attn_q.weight").data,
                             NUM_Q_HEADS * HEAD_DIM, 0, HIDDEN, lw.wqkv.qs, (uint16_t*)lw.wqkv.d);
            repack_q8_0_into((const BlockQ8_0*)gguf.tensor(p + "attn_k.weight").data,
                             NUM_KV_HEADS * HEAD_DIM, NUM_Q_HEADS * HEAD_DIM, HIDDEN, lw.wqkv.qs, (uint16_t*)lw.wqkv.d);
            repack_q8_0_into((const BlockQ8_0*)gguf.tensor(p + "attn_v.weight").data,
                             NUM_KV_HEADS * HEAD_DIM, (NUM_Q_HEADS + NUM_KV_HEADS) * HEAD_DIM, HIDDEN, lw.wqkv.qs, (uint16_t*)lw.wqkv.d);
            repack_q8_0_into((const BlockQ8_0*)gguf.tensor(p + "attn_output.weight").data,
                             HIDDEN, 0, HIDDEN, lw.wo.qs, (uint16_t*)lw.wo.d);
            repack_q4_k_into((const BlockQ4_K*)gguf.tensor(p + "ffn_gate.weight").data,
                             INTER, HIDDEN, lw.wgate.qs, lw.wgate.scmn, (uint32_t*)lw.wgate.dm);
            repack_q4_k_into((const BlockQ4_K*)gguf.tensor(p + "ffn_up.weight").data,
                             INTER, HIDDEN, lw.wup.qs, lw.wup.scmn, (uint32_t*)lw.wup.dm);
            repack_q6_k_into((const BlockQ6_K*)gguf.tensor(p + "ffn_down.weight").data,
                             HIDDEN, INTER, lw.wdown.ql, lw.wdown.qh, lw.wdown.sc, (uint16_t*)lw.wdown.d);
        }
        if (!cache_path.empty()) {
            std::ofstream ofs(cache_path, std::ios::binary | std::ios::trunc);
            if (ofs) {
                CacheHeader hdr{};
                memcpy(hdr.magic, "HYMT3T16", 8);
                hdr.version = 1;
                hdr.total_bytes = total_bytes;
                hdr.src_gguf_size = src_sz;
                ofs.write((const char*)&hdr, sizeof(hdr));
                ofs.write((const char*)host_buf.data(), total_bytes);
                fprintf(stderr, "[hymt3-rt] saved Tile-16 cache %s\n", cache_path.c_str());
            }
        }
    }

    ModelWeights dw{};
    void* d_slab = nullptr;
    HY_HIP(hipMalloc(&d_slab, total_bytes));
    HY_HIP(hipMemcpy(d_slab, host_buf.data(), total_bytes, hipMemcpyHostToDevice));
    dw.raw_slab = d_slab;
    assign_weight_pointers(dw, (uint8_t*)d_slab);
    return dw;
}

static inline void free_model_weights(ModelWeights& w) {
    if (w.raw_slab) { HY_HIP(hipFree(w.raw_slab)); w.raw_slab = nullptr; }
}

static inline KvPool alloc_kv_pool() {
    KvPool kv{};
    size_t qb = (size_t)NUM_LAYERS * kv.q_layer_stride;
    size_t db = (size_t)NUM_LAYERS * kv.d_layer_stride * sizeof(_Float16);
    HY_HIP(hipMalloc(&kv.k_q, qb));
    HY_HIP(hipMalloc(&kv.k_d, db));
    HY_HIP(hipMalloc(&kv.v_q, qb));
    HY_HIP(hipMalloc(&kv.v_d, db));
    fprintf(stderr, "[hymt3-rt] allocated Q8_0 paged KV pool: %d pages x %d = %d slots (%.1f MB)\n",
            NUM_PAGES, PAGE_SIZE, NUM_PAGES * PAGE_SIZE, (2.0 * (qb + db)) / 1e6);
    return kv;
}

static inline void free_kv_pool(KvPool& kv) {
    if (kv.k_q) HY_HIP(hipFree(kv.k_q));
    if (kv.k_d) HY_HIP(hipFree(kv.k_d));
    if (kv.v_q) HY_HIP(hipFree(kv.v_q));
    if (kv.v_d) HY_HIP(hipFree(kv.v_d));
    kv = {};
}

static inline ScratchArena alloc_scratch_arena() {
    ScratchArena s{};
    SlabLayout L;
    auto off_x      = L.alloc((size_t)MAX_UBATCH * HIDDEN * 4);
    auto off_qkv    = L.alloc((size_t)MAX_UBATCH * QKV_DIM * 4);
    auto off_qrot   = L.alloc((size_t)MAX_UBATCH * NUM_Q_HEADS * HEAD_DIM * 4);
    auto off_aout   = L.alloc((size_t)MAX_UBATCH * HIDDEN * 4);
    auto off_ffn    = L.alloc((size_t)MAX_UBATCH * INTER * 4);
    auto off_xq     = L.alloc((size_t)MAX_UBATCH * INTER);
    auto off_xd     = L.alloc((size_t)MAX_UBATCH * (INTER / 32) * 2);
    auto off_xs     = L.alloc((size_t)MAX_UBATCH * (INTER / 32) * 2);
    auto off_fpo    = L.alloc((size_t)MAX_BATCH * FA_TOTAL_SPLITS * NUM_Q_HEADS * HEAD_DIM * 4);
    auto off_fpm    = L.alloc((size_t)MAX_BATCH * FA_TOTAL_SPLITS * NUM_Q_HEADS * 4);
    auto off_fpl    = L.alloc((size_t)MAX_BATCH * FA_TOTAL_SPLITS * NUM_Q_HEADS * 4);
    auto off_xemit  = L.alloc((size_t)MAX_PREFILL_SEQS * HIDDEN * 4);
    auto off_logits = L.alloc((size_t)MAX_BATCH * VOCAB_PAD * 4);

    uint8_t* base = nullptr;
    HY_HIP(hipMalloc(&base, L.total));
    s.raw_slab = base;
    s.raw_bytes = L.total;
    s.x         = (float*)(base + off_x);
    s.qkv       = (float*)(base + off_qkv);
    s.q_rot     = (float*)(base + off_qrot);
    s.attn_out  = (float*)(base + off_aout);
    s.ffn_mid   = (float*)(base + off_ffn);
    s.xq        = (int8_t*)(base + off_xq);
    s.xd        = (_Float16*)(base + off_xd);
    s.xs        = (_Float16*)(base + off_xs);
    s.fa_part_o = (float*)(base + off_fpo);
    s.fa_part_m = (float*)(base + off_fpm);
    s.fa_part_l = (float*)(base + off_fpl);
    s.x_emit    = (float*)(base + off_xemit);
    s.logits    = (float*)(base + off_logits);
    fprintf(stderr, "[hymt3-rt] allocated static scratch arena: %.1f MB\n", L.total / 1e6);
    return s;
}

static inline void free_scratch_arena(ScratchArena& s) {
    if (s.raw_slab) HY_HIP(hipFree(s.raw_slab));
    s = {};
}

} // namespace hymt3
