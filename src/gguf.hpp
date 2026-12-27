#pragma once
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <unordered_map>
#include <stdexcept>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace hymt3 {

enum class GgmlType : uint32_t {
    F32  = 0,
    F16  = 1,
    Q4_0 = 2,
    Q8_0 = 8,
    Q4_K = 12,
    Q6_K = 14,
    BF16 = 30,
};

enum class GgufValType : uint32_t {
    UINT8 = 0, INT8 = 1, UINT16 = 2, INT16 = 3,
    UINT32 = 4, INT32 = 5, FLOAT32 = 6, BOOL = 7,
    STRING = 8, ARRAY = 9, UINT64 = 10, INT64 = 11, FLOAT64 = 12,
};

struct TensorInfo {
    std::string name;
    std::vector<uint64_t> dims; // ggml order: ne[0] = inner/K, ne[1] = outer/M
    GgmlType type;
    uint64_t offset;
    const uint8_t* data = nullptr;
};

// Packed ggml block structs (exact layout from ggml-common.h)
struct __attribute__((packed)) BlockQ8_0 {
    uint16_t d;
    int8_t qs[32];
};
static_assert(sizeof(BlockQ8_0) == 34);

struct __attribute__((packed)) BlockQ4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};
static_assert(sizeof(BlockQ4_K) == 144);

struct __attribute__((packed)) BlockQ6_K {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    uint16_t d;
};
static_assert(sizeof(BlockQ6_K) == 210);

static inline float fp16_to_fp32(uint16_t h) {
    _Float16 f;
    memcpy(&f, &h, 2);
    return (float)f;
}

static inline uint16_t fp32_to_fp16(float x) {
    _Float16 f = (_Float16)x;
    uint16_t h;
    memcpy(&h, &f, 2);
    return h;
}

static inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (uint8_t)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4)  | ((q[j] >> 6) << 4));
    }
}

// Exact reference dequantizers (matching ggml-quants.c bit-for-bit)
static inline void dequant_row_q8_0(const BlockQ8_0* x, float* y, int64_t k) {
    const int64_t nb = k / 32;
    for (int64_t i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(x[i].d);
        for (int j = 0; j < 32; ++j) y[i * 32 + j] = (float)x[i].qs[j] * d;
    }
}

static inline void dequant_row_q4_k(const BlockQ4_K* x, float* y, int64_t k) {
    const int64_t nb = k / 256;
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t* q = x[i].qs;
        const float d = fp16_to_fp32(x[i].d);
        const float min = fp16_to_fp32(x[i].dmin);
        int is = 0;
        uint8_t sc, m;
        for (int j = 0; j < 256; j += 64) {
            get_scale_min_k4(is + 0, x[i].scales, &sc, &m);
            const float d1 = d * sc, m1 = min * m;
            get_scale_min_k4(is + 1, x[i].scales, &sc, &m);
            const float d2 = d * sc, m2 = min * m;
            for (int l = 0; l < 32; ++l) *y++ = d1 * (float)(q[l] & 0xF) - m1;
            for (int l = 0; l < 32; ++l) *y++ = d2 * (float)(q[l] >> 4)  - m2;
            q += 32;
            is += 2;
        }
    }
}

static inline void dequant_row_q6_k(const BlockQ6_K* x, float* y, int64_t k) {
    const int64_t nb = k / 256;
    for (int64_t i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(x[i].d);
        const uint8_t* ql = x[i].ql;
        const uint8_t* qh = x[i].qh;
        const int8_t* sc = x[i].scales;
        for (int n = 0; n < 256; n += 128) {
            for (int l = 0; l < 32; ++l) {
                int is = l / 16;
                const int8_t q1 = (int8_t)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int8_t q3 = (int8_t)((ql[l +  0] >> 4)  | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int8_t q4 = (int8_t)((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[l +  0] = d * sc[is + 0] * q1;
                y[l + 32] = d * sc[is + 2] * q2;
                y[l + 64] = d * sc[is + 4] * q3;
                y[l + 96] = d * sc[is + 6] * q4;
            }
            y += 128; ql += 64; qh += 32; sc += 8;
        }
    }
}

// Lossless SOA + Tile-16 Repack structs (single source of truth for CPU unpack & GPU kernels)
struct RepackQ8_0_SOA {
    std::vector<int8_t> qs;    // [M, K]
    std::vector<uint16_t> d;   // [M, K/32]
};
struct RepackQ8_0_Tile16 {
    int M = 0, Mp = 0, K = 0;
    std::vector<int8_t> qs;    // [Mp/16, K/32, 2, 16, 16] (512B per blk per 16 rows)
    std::vector<uint16_t> d;   // [Mp/16, K/32, 16]
};

struct RepackQ4_K_SOA {
    std::vector<uint8_t> qs;     // [M, K/32, 16] lo nibble = elem 0..15, hi nibble = elem 16..31
    std::vector<uint8_t> sc;     // [M, K/32]
    std::vector<uint8_t> mn;     // [M, K/32]
    std::vector<uint16_t> d;     // [M, K/256]
    std::vector<uint16_t> dmin;  // [M, K/256]
};
struct RepackQ4_K_Tile16 {
    int M = 0, Mp = 0, K = 0;
    std::vector<uint8_t> qs;     // [Mp/16, K/32, 16, 16]
    std::vector<uint8_t> sc;     // [Mp/16, K/32, 16]
    std::vector<uint8_t> mn;     // [Mp/16, K/32, 16]
    std::vector<uint16_t> d;     // [Mp/16, K/256, 16]
    std::vector<uint16_t> dmin;  // [Mp/16, K/256, 16]
};

struct RepackQ6_K_SOA {
    std::vector<uint8_t> ql;   // [M, K/32, 16] lo nibble = elem 0..15, hi nibble = elem 16..31
    std::vector<uint8_t> qh;   // [M, K/32, 8]  byte j (0..7): bits 0..1=j, 2..3=j+8, 4..5=j+16, 6..7=j+24
    std::vector<int8_t> sc;    // [M, K/16]
    std::vector<uint16_t> d;   // [M, K/256]
};
struct RepackQ6_K_Tile16 {
    int M = 0, Mp = 0, K = 0;
    std::vector<uint8_t> ql;   // [Mp/16, K/32, 16, 16]
    std::vector<uint8_t> qh;   // [Mp/16, K/32, 16, 8]
    std::vector<int8_t> sc;    // [Mp/16, K/32, 16, 2]
    std::vector<uint16_t> d;   // [Mp/16, K/256, 16]
};

static inline RepackQ8_0_SOA repack_q8_0_soa(const BlockQ8_0* src, int M, int K) {
    int nb = K / 32;
    RepackQ8_0_SOA out;
    out.qs.resize((size_t)M * K);
    out.d.resize((size_t)M * nb);
    for (int m = 0; m < M; ++m) {
        for (int blk = 0; blk < nb; ++blk) {
            const BlockQ8_0& b = src[(size_t)m * nb + blk];
            out.d[(size_t)m * nb + blk] = b.d;
            memcpy(&out.qs[(size_t)m * K + blk * 32], b.qs, 32);
        }
    }
    return out;
}

static inline RepackQ8_0_Tile16 repack_q8_0_tile16(const BlockQ8_0* src, int M, int K) {
    int nb = K / 32;
    int Mp = ((M + 15) / 16) * 16;
    RepackQ8_0_Tile16 out;
    out.M = M; out.Mp = Mp; out.K = K;
    out.qs.assign((size_t)Mp * K, 0);
    out.d.assign((size_t)Mp * nb, 0);
    for (int m = 0; m < M; ++m) {
        int mt = m >> 4, r = m & 15;
        for (int blk = 0; blk < nb; ++blk) {
            const BlockQ8_0& b = src[(size_t)m * nb + blk];
            size_t base = (size_t)(mt * nb + blk) * 16;
            out.d[base + r] = b.d;
            memcpy(&out.qs[(base * 2 + r) * 16], b.qs, 16);
            memcpy(&out.qs[(base * 2 + 16 + r) * 16], b.qs + 16, 16);
        }
    }
    return out;
}

static inline RepackQ4_K_SOA repack_q4_k_soa(const BlockQ4_K* src, int M, int K) {
    int nb = K / 32, nsb = K / 256;
    RepackQ4_K_SOA out;
    out.qs.resize((size_t)M * nb * 16);
    out.sc.resize((size_t)M * nb);
    out.mn.resize((size_t)M * nb);
    out.d.resize((size_t)M * nsb);
    out.dmin.resize((size_t)M * nsb);
    for (int m = 0; m < M; ++m) {
        for (int sb = 0; sb < nsb; ++sb) {
            const BlockQ4_K& b = src[(size_t)m * nsb + sb];
            out.d[(size_t)m * nsb + sb] = b.d;
            out.dmin[(size_t)m * nsb + sb] = b.dmin;
            for (int pair = 0; pair < 4; ++pair) {
                uint8_t sc0, m0, sc1, m1;
                get_scale_min_k4(pair * 2 + 0, b.scales, &sc0, &m0);
                get_scale_min_k4(pair * 2 + 1, b.scales, &sc1, &m1);
                int blk0 = sb * 8 + pair * 2 + 0;
                int blk1 = sb * 8 + pair * 2 + 1;
                out.sc[(size_t)m * nb + blk0] = sc0; out.mn[(size_t)m * nb + blk0] = m0;
                out.sc[(size_t)m * nb + blk1] = sc1; out.mn[(size_t)m * nb + blk1] = m1;
                const uint8_t* qp = b.qs + pair * 32;
                uint8_t* o0 = &out.qs[((size_t)m * nb + blk0) * 16];
                uint8_t* o1 = &out.qs[((size_t)m * nb + blk1) * 16];
                for (int l = 0; l < 16; ++l) {
                    o0[l] = (uint8_t)((qp[l] & 0xF) | ((qp[l + 16] & 0xF) << 4));
                    o1[l] = (uint8_t)((qp[l] >> 4)  | ((qp[l + 16] >> 4)  << 4));
                }
            }
        }
    }
    return out;
}

static inline RepackQ4_K_Tile16 repack_q4_k_tile16(const BlockQ4_K* src, int M, int K) {
    int nb = K / 32, nsb = K / 256;
    int Mp = ((M + 15) / 16) * 16;
    RepackQ4_K_Tile16 out;
    out.M = M; out.Mp = Mp; out.K = K;
    out.qs.assign((size_t)Mp * nb * 16, 0);
    out.sc.assign((size_t)Mp * nb, 0);
    out.mn.assign((size_t)Mp * nb, 0);
    out.d.assign((size_t)Mp * nsb, 0);
    out.dmin.assign((size_t)Mp * nsb, 0);
    for (int m = 0; m < M; ++m) {
        int mt = m >> 4, r = m & 15;
        for (int sb = 0; sb < nsb; ++sb) {
            const BlockQ4_K& b = src[(size_t)m * nsb + sb];
            out.d[(size_t)(mt * nsb + sb) * 16 + r] = b.d;
            out.dmin[(size_t)(mt * nsb + sb) * 16 + r] = b.dmin;
            for (int pair = 0; pair < 4; ++pair) {
                uint8_t sc0, m0, sc1, m1;
                get_scale_min_k4(pair * 2 + 0, b.scales, &sc0, &m0);
                get_scale_min_k4(pair * 2 + 1, b.scales, &sc1, &m1);
                int blk0 = sb * 8 + pair * 2 + 0;
                int blk1 = sb * 8 + pair * 2 + 1;
                size_t i0 = (size_t)(mt * nb + blk0) * 16 + r;
                size_t i1 = (size_t)(mt * nb + blk1) * 16 + r;
                out.sc[i0] = sc0; out.mn[i0] = m0;
                out.sc[i1] = sc1; out.mn[i1] = m1;
                const uint8_t* qp = b.qs + pair * 32;
                uint8_t* o0 = &out.qs[i0 * 16];
                uint8_t* o1 = &out.qs[i1 * 16];
                for (int l = 0; l < 16; ++l) {
                    o0[l] = (uint8_t)((qp[l] & 0xF) | ((qp[l + 16] & 0xF) << 4));
                    o1[l] = (uint8_t)((qp[l] >> 4)  | ((qp[l + 16] >> 4)  << 4));
                }
            }
        }
    }
    return out;
}

static inline void repack_q6_k_block32(const uint8_t* ql_src, const uint8_t* qh_src,
                                       int ql_shift, int qh_base_shift,
                                       uint8_t* ql_dst, uint8_t* qh_dst) {
    // Maps 32 elements from ggml Q6_K chunk into:
    //   ql_dst[l] (l=0..15): low nibble = elem l, high nibble = elem l+16
    //   qh_dst[j] (j=0..7):  bits 0..1=elem j, 2..3=elem j+8, 4..5=elem j+16, 6..7=elem j+24
    for (int l = 0; l < 16; ++l) {
        uint8_t lo = (uint8_t)((ql_src[l] >> ql_shift) & 0xF);
        uint8_t hi = (uint8_t)((ql_src[l + 16] >> ql_shift) & 0xF);
        ql_dst[l] = (uint8_t)(lo | (hi << 4));
    }
    for (int j = 0; j < 8; ++j) {
        uint8_t b0 = (uint8_t)((qh_src[j]      >> qh_base_shift) & 3);
        uint8_t b1 = (uint8_t)((qh_src[j + 8]  >> qh_base_shift) & 3);
        uint8_t b2 = (uint8_t)((qh_src[j + 16] >> qh_base_shift) & 3);
        uint8_t b3 = (uint8_t)((qh_src[j + 24] >> qh_base_shift) & 3);
        qh_dst[j] = (uint8_t)(b0 | (b1 << 2) | (b2 << 4) | (b3 << 6));
    }
}

static inline RepackQ6_K_SOA repack_q6_k_soa(const BlockQ6_K* src, int M, int K) {
    int nb = K / 32, nsb = K / 256, n16 = K / 16;
    RepackQ6_K_SOA out;
    out.ql.resize((size_t)M * nb * 16);
    out.qh.resize((size_t)M * nb * 8);
    out.sc.resize((size_t)M * n16);
    out.d.resize((size_t)M * nsb);
    for (int m = 0; m < M; ++m) {
        for (int sb = 0; sb < nsb; ++sb) {
            const BlockQ6_K& b = src[(size_t)m * nsb + sb];
            out.d[(size_t)m * nsb + sb] = b.d;
            for (int half = 0; half < 2; ++half) {
                const uint8_t* ql = b.ql + half * 64;
                const uint8_t* qh = b.qh + half * 32;
                const int8_t* sc = b.scales + half * 8;
                int blk_base = sb * 8 + half * 4;
                // q1: ql[0..31] lo, qh>>0, sc[0,1]
                repack_q6_k_block32(ql,      qh, 0, 0, &out.ql[((size_t)m * nb + blk_base + 0) * 16], &out.qh[((size_t)m * nb + blk_base + 0) * 8]);
                // q2: ql[32..63] lo, qh>>2, sc[2,3]
                repack_q6_k_block32(ql + 32, qh, 0, 2, &out.ql[((size_t)m * nb + blk_base + 1) * 16], &out.qh[((size_t)m * nb + blk_base + 1) * 8]);
                // q3: ql[0..31] hi, qh>>4, sc[4,5]
                repack_q6_k_block32(ql,      qh, 4, 4, &out.ql[((size_t)m * nb + blk_base + 2) * 16], &out.qh[((size_t)m * nb + blk_base + 2) * 8]);
                // q4: ql[32..63] hi, qh>>6, sc[6,7]
                repack_q6_k_block32(ql + 32, qh, 4, 6, &out.ql[((size_t)m * nb + blk_base + 3) * 16], &out.qh[((size_t)m * nb + blk_base + 3) * 8]);
                for (int i = 0; i < 8; ++i) out.sc[(size_t)m * n16 + blk_base * 2 + i] = sc[i];
            }
        }
    }
    return out;
}

static inline RepackQ6_K_Tile16 repack_q6_k_tile16(const BlockQ6_K* src, int M, int K) {
    int nb = K / 32, nsb = K / 256;
    int Mp = ((M + 15) / 16) * 16;
    RepackQ6_K_Tile16 out;
    out.M = M; out.Mp = Mp; out.K = K;
    out.ql.assign((size_t)Mp * nb * 16, 0);
    out.qh.assign((size_t)Mp * nb * 8, 0);
    out.sc.assign((size_t)Mp * nb * 2, 0);
    out.d.assign((size_t)Mp * nsb, 0);
    for (int m = 0; m < M; ++m) {
        int mt = m >> 4, r = m & 15;
        for (int sb = 0; sb < nsb; ++sb) {
            const BlockQ6_K& b = src[(size_t)m * nsb + sb];
            out.d[(size_t)(mt * nsb + sb) * 16 + r] = b.d;
            for (int half = 0; half < 2; ++half) {
                const uint8_t* ql = b.ql + half * 64;
                const uint8_t* qh = b.qh + half * 32;
                const int8_t* sc = b.scales + half * 8;
                int blk_base = sb * 8 + half * 4;
                auto idx_of = [&](int k_blk) -> size_t { return (size_t)(mt * nb + k_blk) * 16 + r; };
                repack_q6_k_block32(ql,      qh, 0, 0, &out.ql[idx_of(blk_base + 0) * 16], &out.qh[idx_of(blk_base + 0) * 8]);
                repack_q6_k_block32(ql + 32, qh, 0, 2, &out.ql[idx_of(blk_base + 1) * 16], &out.qh[idx_of(blk_base + 1) * 8]);
                repack_q6_k_block32(ql,      qh, 4, 4, &out.ql[idx_of(blk_base + 2) * 16], &out.qh[idx_of(blk_base + 2) * 8]);
                repack_q6_k_block32(ql + 32, qh, 4, 6, &out.ql[idx_of(blk_base + 3) * 16], &out.qh[idx_of(blk_base + 3) * 8]);
                for (int q = 0; q < 4; ++q) {
                    size_t si = idx_of(blk_base + q) * 2;
                    out.sc[si + 0] = sc[q * 2 + 0];
                    out.sc[si + 1] = sc[q * 2 + 1];
                }
            }
        }
    }
    return out;
}

// Lossless CPU unpackers (for bijection proof vs dequant_row_*)
static inline void unpack_q8_0_soa_row(const RepackQ8_0_SOA& r, int m, int K, float* y) {
    int nb = K / 32;
    for (int blk = 0; blk < nb; ++blk) {
        float d = fp16_to_fp32(r.d[(size_t)m * nb + blk]);
        for (int j = 0; j < 32; ++j) y[blk * 32 + j] = (float)r.qs[(size_t)m * K + blk * 32 + j] * d;
    }
}
static inline void unpack_q8_0_tile16_row(const RepackQ8_0_Tile16& r, int m, int K, float* y) {
    int nb = K / 32, mt = m >> 4, rr = m & 15;
    for (int blk = 0; blk < nb; ++blk) {
        size_t base = (size_t)(mt * nb + blk) * 16;
        float d = fp16_to_fp32(r.d[base + rr]);
        for (int j = 0; j < 16; ++j) {
            y[blk * 32 + j]      = (float)r.qs[(base * 2 + rr) * 16 + j] * d;
            y[blk * 32 + j + 16] = (float)r.qs[(base * 2 + 16 + rr) * 16 + j] * d;
        }
    }
}
static inline void unpack_q4_k_soa_row(const RepackQ4_K_SOA& r, int m, int K, float* y) {
    int nb = K / 32, nsb = K / 256;
    for (int blk = 0; blk < nb; ++blk) {
        int sb = blk >> 3;
        float d1 = fp16_to_fp32(r.d[(size_t)m * nsb + sb]) * r.sc[(size_t)m * nb + blk];
        float m1 = fp16_to_fp32(r.dmin[(size_t)m * nsb + sb]) * r.mn[(size_t)m * nb + blk];
        const uint8_t* qp = &r.qs[((size_t)m * nb + blk) * 16];
        for (int l = 0; l < 16; ++l) {
            y[blk * 32 + l]      = d1 * (float)(qp[l] & 0xF) - m1;
            y[blk * 32 + l + 16] = d1 * (float)(qp[l] >> 4)  - m1;
        }
    }
}
static inline void unpack_q4_k_tile16_row(const RepackQ4_K_Tile16& r, int m, int K, float* y) {
    int nb = K / 32, nsb = K / 256, mt = m >> 4, rr = m & 15;
    for (int blk = 0; blk < nb; ++blk) {
        int sb = blk >> 3;
        size_t i = (size_t)(mt * nb + blk) * 16 + rr;
        size_t si = (size_t)(mt * nsb + sb) * 16 + rr;
        float d1 = fp16_to_fp32(r.d[si]) * r.sc[i];
        float m1 = fp16_to_fp32(r.dmin[si]) * r.mn[i];
        const uint8_t* qp = &r.qs[i * 16];
        for (int l = 0; l < 16; ++l) {
            y[blk * 32 + l]      = d1 * (float)(qp[l] & 0xF) - m1;
            y[blk * 32 + l + 16] = d1 * (float)(qp[l] >> 4)  - m1;
        }
    }
}
static inline void unpack_q6_k_soa_row(const RepackQ6_K_SOA& r, int m, int K, float* y) {
    int nb = K / 32, nsb = K / 256, n16 = K / 16;
    for (int blk = 0; blk < nb; ++blk) {
        int sb = blk >> 3;
        float dsb = fp16_to_fp32(r.d[(size_t)m * nsb + sb]);
        float s0 = dsb * r.sc[(size_t)m * n16 + blk * 2 + 0];
        float s1 = dsb * r.sc[(size_t)m * n16 + blk * 2 + 1];
        const uint8_t* ql = &r.ql[((size_t)m * nb + blk) * 16];
        const uint8_t* qh = &r.qh[((size_t)m * nb + blk) * 8];
        for (int l = 0; l < 16; ++l) {
            uint8_t qhb = qh[l & 7];
            int sh0 = l < 8 ? 0 : 2, sh1 = l < 8 ? 4 : 6;
            int8_t qlo = (int8_t)((ql[l] & 0xF) | (((qhb >> sh0) & 3) << 4)) - 32;
            int8_t qhi = (int8_t)((ql[l] >> 4)  | (((qhb >> sh1) & 3) << 4)) - 32;
            y[blk * 32 + l]      = s0 * qlo;
            y[blk * 32 + l + 16] = s1 * qhi;
        }
    }
}
static inline void unpack_q6_k_tile16_row(const RepackQ6_K_Tile16& r, int m, int K, float* y) {
    int nb = K / 32, nsb = K / 256, mt = m >> 4, rr = m & 15;
    for (int blk = 0; blk < nb; ++blk) {
        int sb = blk >> 3;
        size_t i = (size_t)(mt * nb + blk) * 16 + rr;
        float dsb = fp16_to_fp32(r.d[(size_t)(mt * nsb + sb) * 16 + rr]);
        float s0 = dsb * r.sc[i * 2 + 0];
        float s1 = dsb * r.sc[i * 2 + 1];
        const uint8_t* ql = &r.ql[i * 16];
        const uint8_t* qh = &r.qh[i * 8];
        for (int l = 0; l < 16; ++l) {
            uint8_t qhb = qh[l & 7];
            int sh0 = l < 8 ? 0 : 2, sh1 = l < 8 ? 4 : 6;
            int8_t qlo = (int8_t)((ql[l] & 0xF) | (((qhb >> sh0) & 3) << 4)) - 32;
            int8_t qhi = (int8_t)((ql[l] >> 4)  | (((qhb >> sh1) & 3) << 4)) - 32;
            y[blk * 32 + l]      = s0 * qlo;
            y[blk * 32 + l + 16] = s1 * qhi;
        }
    }
}

class GgufFile {
public:
    uint32_t version = 0;
    uint64_t n_tensors = 0;
    uint64_t n_kv = 0;
    uint64_t alignment = 32;
    std::unordered_map<std::string, uint64_t> kv_u64;
    std::unordered_map<std::string, int64_t> kv_i64;
    std::unordered_map<std::string, double> kv_f64;
    std::unordered_map<std::string, std::string> kv_str;
    std::vector<std::string> tokens;
    std::vector<std::string> merges;
    std::vector<int32_t> token_types;
    std::unordered_map<std::string, TensorInfo> tensors;

    explicit GgufFile(const std::string& path) {
        fd_ = open(path.c_str(), O_RDONLY);
        if (fd_ < 0) throw std::runtime_error("Failed to open GGUF: " + path);
        struct stat st{};
        if (fstat(fd_, &st) != 0) { close(fd_); throw std::runtime_error("fstat failed"); }
        size_ = (size_t)st.st_size;
        base_ = (const uint8_t*)mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
        if (base_ == MAP_FAILED) { close(fd_); throw std::runtime_error("mmap failed"); }
        parse();
    }
    ~GgufFile() {
        if (base_ && base_ != MAP_FAILED) munmap((void*)base_, size_);
        if (fd_ >= 0) close(fd_);
    }
    GgufFile(const GgufFile&) = delete;
    GgufFile& operator=(const GgufFile&) = delete;

    const TensorInfo& tensor(const std::string& name) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) throw std::runtime_error("Missing tensor: " + name);
        return it->second;
    }

private:
    int fd_ = -1;
    size_t size_ = 0;
    const uint8_t* base_ = nullptr;
    size_t pos_ = 0;

    template<typename T> T read() {
        if (pos_ + sizeof(T) > size_) throw std::runtime_error("GGUF EOF");
        T v; memcpy(&v, base_ + pos_, sizeof(T)); pos_ += sizeof(T); return v;
    }
    std::string read_str() {
        uint64_t n = read<uint64_t>();
        if (pos_ + n > size_) throw std::runtime_error("GGUF str EOF");
        std::string s((const char*)(base_ + pos_), n);
        pos_ += n;
        return s;
    }
    void skip_scalar(GgufValType t) {
        switch (t) {
            case GgufValType::UINT8: case GgufValType::INT8: case GgufValType::BOOL: pos_ += 1; break;
            case GgufValType::UINT16: case GgufValType::INT16: pos_ += 2; break;
            case GgufValType::UINT32: case GgufValType::INT32: case GgufValType::FLOAT32: pos_ += 4; break;
            case GgufValType::UINT64: case GgufValType::INT64: case GgufValType::FLOAT64: pos_ += 8; break;
            case GgufValType::STRING: { uint64_t n = read<uint64_t>(); pos_ += n; break; }
            default: throw std::runtime_error("Unsupported scalar type");
        }
    }
    void parse() {
        if (size_ < 24 || memcmp(base_, "GGUF", 4) != 0) throw std::runtime_error("Bad GGUF magic");
        pos_ = 4;
        version = read<uint32_t>();
        n_tensors = read<uint64_t>();
        n_kv = read<uint64_t>();
        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string k = read_str();
            auto t = (GgufValType)read<uint32_t>();
            if (t == GgufValType::STRING) {
                kv_str[k] = read_str();
            } else if (t == GgufValType::UINT8) kv_u64[k] = read<uint8_t>();
            else if (t == GgufValType::UINT16) kv_u64[k] = read<uint16_t>();
            else if (t == GgufValType::UINT32) kv_u64[k] = read<uint32_t>();
            else if (t == GgufValType::UINT64) kv_u64[k] = read<uint64_t>();
            else if (t == GgufValType::INT8) kv_i64[k] = read<int8_t>();
            else if (t == GgufValType::INT16) kv_i64[k] = read<int16_t>();
            else if (t == GgufValType::INT32) kv_i64[k] = read<int32_t>();
            else if (t == GgufValType::INT64) kv_i64[k] = read<int64_t>();
            else if (t == GgufValType::FLOAT32) kv_f64[k] = read<float>();
            else if (t == GgufValType::FLOAT64) kv_f64[k] = read<double>();
            else if (t == GgufValType::BOOL) kv_u64[k] = read<uint8_t>();
            else if (t == GgufValType::ARRAY) {
                auto et = (GgufValType)read<uint32_t>();
                uint64_t cnt = read<uint64_t>();
                if (k == "tokenizer.ggml.tokens" && et == GgufValType::STRING) {
                    tokens.reserve(cnt);
                    for (uint64_t j = 0; j < cnt; ++j) tokens.push_back(read_str());
                } else if (k == "tokenizer.ggml.merges" && et == GgufValType::STRING) {
                    merges.reserve(cnt);
                    for (uint64_t j = 0; j < cnt; ++j) merges.push_back(read_str());
                } else if (k == "tokenizer.ggml.token_type" && et == GgufValType::INT32) {
                    token_types.reserve(cnt);
                    for (uint64_t j = 0; j < cnt; ++j) token_types.push_back(read<int32_t>());
                } else {
                    for (uint64_t j = 0; j < cnt; ++j) skip_scalar(et);
                }
            }
        }
        if (auto it = kv_u64.find("general.alignment"); it != kv_u64.end()) alignment = it->second;
        std::vector<TensorInfo> tmp;
        tmp.reserve(n_tensors);
        for (uint64_t i = 0; i < n_tensors; ++i) {
            TensorInfo ti;
            ti.name = read_str();
            uint32_t nd = read<uint32_t>();
            ti.dims.resize(nd);
            for (uint32_t d = 0; d < nd; ++d) ti.dims[d] = read<uint64_t>();
            ti.type = (GgmlType)read<uint32_t>();
            ti.offset = read<uint64_t>();
            tmp.push_back(std::move(ti));
        }
        uint64_t data_off = (pos_ + alignment - 1) / alignment * alignment;
        for (auto& ti : tmp) {
            ti.data = base_ + data_off + ti.offset;
            tensors.emplace(ti.name, std::move(ti));
        }
    }
};

} // namespace hymt3
