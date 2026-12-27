#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include "config.hpp"

namespace hymt3 {

// Device pointers for Tile-16 quantized matrices (lossless!)
struct DevQ8_0_Tile16 {
    int8_t* qs = nullptr;     // [Mp/16, K/32, 2, 16, 16]
    _Float16* d = nullptr;    // [Mp/16, K/32, 16]
    int M = 0, Mp = 0, K = 0;
};

struct DevQ4_K_Tile16 {
    uint8_t* qs = nullptr;    // [Mp/16, K/32, 16, 16] (uint4)
    uint16_t* scmn = nullptr; // [Mp/16, K/32, 16] (lo byte=sc, hi byte=mn)
    __half2* dm = nullptr;    // [Mp/16, K/256, 16] (.x=d, .y=dmin)
    int M = 0, Mp = 0, K = 0;
};

struct DevQ6_K_Tile16 {
    uint8_t* ql = nullptr;    // [Mp/16, K/32, 16, 16] (uint4)
    uint8_t* qh = nullptr;    // [Mp/16, K/32, 16, 8]  (uint2)
    int8_t* sc = nullptr;     // [Mp/16, K/32, 16, 2]  (char2)
    _Float16* d = nullptr;    // [Mp/16, K/256, 16]
    int M = 0, Mp = 0, K = 0;
};

struct LayerWeights {
    float* attn_norm = nullptr;   // [2048]
    float* q_norm = nullptr;      // [128]
    float* k_norm = nullptr;      // [128]
    float* ffn_norm = nullptr;    // [2048]
    DevQ8_0_Tile16 wqkv;          // [3072, 2048] (Q=0..2047, K=2048..2559, V=2560..3071)
    DevQ8_0_Tile16 wo;            // [2048, 2048]
    DevQ4_K_Tile16 wgate;         // [6144, 2048]
    DevQ4_K_Tile16 wup;           // [6144, 2048]
    DevQ6_K_Tile16 wdown;         // [2048, 6144]
};

struct ModelWeights {
    DevQ6_K_Tile16 tok_embd;      // [120818 -> 120832, 2048] (tied lm_head)
    float* output_norm = nullptr; // [2048]
    LayerWeights layers[NUM_LAYERS];
    DevQ6_K_Tile16 lm_head_hot;   // optional [HOT_VOCAB, 2048] two-tier hot vocab
    int32_t* hot_to_full = nullptr; // [HOT_VOCAB]
    bool has_hot_lm = false;
    void* raw_slab = nullptr;
    size_t raw_bytes = 0;
};

// Coalesced paged Q8_0 KV pool: [layer, page, kvh, off, dim]
struct KvPool {
    int8_t* k_q = nullptr;   // [L, NUM_PAGES, 4, 16, 128]
    _Float16* k_d = nullptr; // [L, NUM_PAGES, 4, 16, 4]
    int8_t* v_q = nullptr;
    _Float16* v_d = nullptr;
    size_t q_layer_stride = (size_t)NUM_PAGES * NUM_KV_HEADS * PAGE_SIZE * HEAD_DIM;
    size_t d_layer_stride = (size_t)NUM_PAGES * NUM_KV_HEADS * PAGE_SIZE * (HEAD_DIM / 32);
};

// Pre-allocated zero-malloc scratchpad arena for decode & prefill
struct ScratchArena {
    float* x = nullptr;          // [MAX_UBATCH, HIDDEN]
    float* qkv = nullptr;        // [MAX_UBATCH, QKV_DIM]
    float* q_rot = nullptr;      // [MAX_UBATCH, NUM_Q_HEADS * HEAD_DIM]
    float* attn_out = nullptr;   // [MAX_UBATCH, HIDDEN]
    float* ffn_mid = nullptr;    // [MAX_UBATCH, INTER]
    int8_t* xq = nullptr;        // [MAX_UBATCH, INTER] (reused for H=2048 and I=6144!)
    _Float16* xd = nullptr;      // [MAX_UBATCH, INTER/32]
    _Float16* xs = nullptr;      // [MAX_UBATCH, INTER/32]
    float* fa_part_o = nullptr;  // [MAX_BATCH, FA_TOTAL_SPLITS, NUM_Q_HEADS, HEAD_DIM]
    float* fa_part_m = nullptr;  // [MAX_BATCH, FA_TOTAL_SPLITS, NUM_Q_HEADS]
    float* fa_part_l = nullptr;  // [MAX_BATCH, FA_TOTAL_SPLITS, NUM_Q_HEADS]
    float* x_emit = nullptr;     // [MAX_PREFILL_SEQS, HIDDEN]
    float* logits = nullptr;     // [MAX_BATCH, VOCAB_PAD]
    void* raw_slab = nullptr;
    size_t raw_bytes = 0;
};

// Kernel launchers (defined in kernels.hip)
void launch_embed_lookup(const DevQ6_K_Tile16& embd, const int32_t* token_ids, float* out_x,
                         int N, hipStream_t stream);

void launch_rmsnorm_quant_q8_1(const float* x, const float* w,
                               int8_t* xq, _Float16* xd, _Float16* xs,
                               int N, int K, hipStream_t stream);

void launch_rmsnorm_f16(const float* x, const float* w, _Float16* xh,
                        int N, int K, hipStream_t stream);

void launch_quant_q8_1(const float* x, int8_t* xq, _Float16* xd, _Float16* xs,
                       int N, int K, hipStream_t stream);

void launch_gemm_q8_0(const DevQ8_0_Tile16& W, const int8_t* xq, const _Float16* xd,
                      float* Y, int B, bool add_resid, hipStream_t stream);

void launch_gemm_q4_k_silu(const DevQ4_K_Tile16& Wg, const DevQ4_K_Tile16& Wu,
                           const int8_t* xq, const _Float16* xd, const _Float16* xs,
                           float* Y, int B, hipStream_t stream);

void launch_gemm_q4_k_silu_f16_prefill(const DevQ4_K_Tile16& Wg, const DevQ4_K_Tile16& Wu,
                                       const _Float16* xh, float* Y, int B, hipStream_t stream);

void launch_gemm_q6_k(const DevQ6_K_Tile16& W, const int8_t* xq, const _Float16* xd,
                      float* Y, int B, bool add_resid, hipStream_t stream);

void launch_gemm_q6_k_lm(const DevQ6_K_Tile16& W, const int8_t* xq, const _Float16* xd,
                         float* Y, int B, hipStream_t stream);

void launch_rope_qknorm_kv_decode(const float* qkv, const float* q_norm, const float* k_norm,
                                  const DecodeStepControl* ctrl, KvPool kv, int layer,
                                  float* q_out, int B_bucket, hipStream_t stream);

void launch_rope_qknorm_kv_prefill(const float* qkv, const float* q_norm, const float* k_norm,
                                   const PrefillBatchControl* ctrl, KvPool kv, int layer,
                                   float* q_out, int N, hipStream_t stream);

void launch_fa_decode(const float* q_rot, KvPool kv, int layer,
                      const DecodeStepControl* ctrl, ScratchArena& scratch,
                      int B_bucket, hipStream_t stream);

void launch_fa_prefill(const float* q_rot, KvPool kv, int layer,
                       const PrefillBatchControl* ctrl, float* attn_out,
                       int n_seqs, int max_q_len, hipStream_t stream);

void launch_gather_emit(const float* x, const PrefillBatchControl* ctrl, float* x_emit,
                        int n_emit, hipStream_t stream);

void launch_sample_decode(const float* logits, DecodeStepControl* ctrl,
                          int B_bucket, hipStream_t stream);

void launch_sample_prefill(const float* logits, PrefillBatchControl* ctrl,
                           int n_emit, hipStream_t stream);

void record_decode_step(const ModelWeights& w, KvPool kv, ScratchArena& s,
                        DecodeStepControl* d_ctrl, int B_bucket, hipStream_t stream);

// Execute batched/chunked prefill forward pass directly on stream
void run_prefill_batch(const ModelWeights& w, KvPool kv, ScratchArena& s,
                       PrefillBatchControl* d_ctrl, int N, int n_seqs, int max_q_len,
                       int n_emit, hipStream_t stream);

} // namespace hymt3
