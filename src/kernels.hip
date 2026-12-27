#include "kernels.hpp"
#include <cmath>
#include <cfloat>
#include <algorithm>

namespace hymt3 {

typedef int v4i __attribute__((ext_vector_type(4)));
typedef int v8i __attribute__((ext_vector_type(8)));
typedef float v8f __attribute__((ext_vector_type(8)));
typedef _Float16 v16h __attribute__((ext_vector_type(16)));

static inline __device__ int32_t sdot4_i8(uint32_t a, uint32_t b, int32_t c) {
    return __builtin_amdgcn_sudot4(true, (int)a, true, (int)b, c, false);
}
static inline __device__ int32_t udot4_u8_i8(uint32_t a, uint32_t b, int32_t c) {
    return __builtin_amdgcn_sudot4(false, (int)a, true, (int)b, c, false);
}
static inline __device__ uint32_t unpack_q6_4(uint32_t ql4, uint32_t qh4_shifted) {
    uint32_t u6 = (ql4 & 0x0f0f0f0fu) | ((qh4_shifted & 0x03030303u) << 4);
    return (u6 + 0x60606060u) ^ 0x80808080u;
}
static inline __device__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
}
static inline __device__ int32_t warp_sum_i(int32_t v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
}
static inline __device__ float warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, 32));
    return v;
}

// ============================================================================
// 1. Embedding lookup directly from Q6_K Tile-16 tied table
// ============================================================================
__global__ void __launch_bounds__(64)
embed_lookup_q6k_kernel(const uint8_t* __restrict__ ql, const uint8_t* __restrict__ qh,
                        const int8_t* __restrict__ sc, const _Float16* __restrict__ d,
                        const int32_t* __restrict__ token_ids, float* __restrict__ out_x,
                        int N) {
    int n = blockIdx.x;
    if (n >= N) return;
    int blk = threadIdx.x; // 0..63 (K=2048 -> 64 blocks of 32)
    int32_t id = token_ids[n];
    if (id < 0) id = 0;
    if (id >= VOCAB) id = VOCAB - 1;
    int mt = id >> 4, r = id & 15;
    constexpr int nb = HIDDEN / 32;   // 64
    constexpr int nsb = HIDDEN / 256; // 8
    int sb = blk >> 3;
    size_t idx = (size_t)(mt * nb + blk) * 16 + r;
    float dsb = (float)d[(size_t)(mt * nsb + sb) * 16 + r];
    float s0 = dsb * (float)sc[idx * 2 + 0];
    float s1 = dsb * (float)sc[idx * 2 + 1];
    const uint8_t* pql = ql + idx * 16;
    const uint8_t* pqh = qh + idx * 8;
    float* o = out_x + (size_t)n * HIDDEN + blk * 32;
    #pragma unroll
    for (int l = 0; l < 16; ++l) {
        uint8_t qlb = pql[l];
        uint8_t qhb = pqh[l & 7];
        int sh0 = (l < 8) ? 0 : 2;
        int sh1 = (l < 8) ? 4 : 6;
        int qlo = (int)((qlb & 0xF) | (((qhb >> sh0) & 3) << 4)) - 32;
        int qhi = (int)((qlb >> 4)  | (((qhb >> sh1) & 3) << 4)) - 32;
        o[l]      = s0 * (float)qlo;
        o[l + 16] = s1 * (float)qhi;
    }
}

// ============================================================================
// 2. RMSNorm + Q8_1 Quantize (fused into 1 kernel!)
// ============================================================================
__global__ void __launch_bounds__(256)
rmsnorm_quant_q8_1_kernel(const float* __restrict__ x, const float* __restrict__ w,
                          int8_t* __restrict__ xq, _Float16* __restrict__ xd, _Float16* __restrict__ xs,
                          int N, int K) {
    __shared__ float s_sum[8];
    int row = blockIdx.x;
    if (row >= N) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    const float* xr = x + (size_t)row * K;
    float ss = 0.0f;
    const float4* xr4 = reinterpret_cast<const float4*>(xr);
    int k4 = K >> 2;
    for (int i = tid; i < k4; i += 256) {
        float4 v = xr4[i];
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    ss = warp_sum(ss);
    if (lane == 0) s_sum[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? s_sum[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) s_sum[0] = rsqrtf(v / (float)K + RMS_EPS);
    }
    __syncthreads();
    float inv = s_sum[0];
    int nb = K >> 5;
    for (int blk = wid; blk < nb; blk += 8) {
        int k = blk * 32 + lane;
        float val = xr[k] * inv * w[k];
        float amax = warp_max(fabsf(val));
        float d = amax / 127.0f;
        float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        int32_t q = __float2int_rn(val * id);
        q = max(-127, min(127, q));
        xq[(size_t)row * K + k] = (int8_t)q;
        int32_t qsum = warp_sum_i(q);
        if (lane == 0) {
            xd[(size_t)row * nb + blk] = (_Float16)d;
            xs[(size_t)row * nb + blk] = (_Float16)(d * (float)qsum);
        }
    }
}

__global__ void __launch_bounds__(128)
quant_q8_1_rows_kernel(const float* __restrict__ x,
                       int8_t* __restrict__ xq, _Float16* __restrict__ xd, _Float16* __restrict__ xs,
                       int total_blocks) {
    int blk = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (blk >= total_blocks) return;
    int lane = threadIdx.x & 31;
    size_t k = (size_t)blk * 32 + lane;
    float val = x[k];
    float amax = warp_max(fabsf(val));
    float d = amax / 127.0f;
    float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
    int32_t q = __float2int_rn(val * id);
    q = max(-127, min(127, q));
    xq[k] = (int8_t)q;
    int32_t qsum = warp_sum_i(q);
    if (lane == 0) {
        xd[blk] = (_Float16)d;
        xs[blk] = (_Float16)(d * (float)qsum);
    }
}

// ============================================================================
// 3. Tile-16 Q8_0 GEMM (Intra-WG Split-K decode + 2D LDS-tiled prefill)
// ============================================================================
template<int BT, int SK, bool ADD_RESID>
__global__ void __launch_bounds__(SK * 32)
q8_0_tile16_sudot4_sk(const uint4* __restrict__ Wq, const _Float16* __restrict__ Wd,
                      const uint4* __restrict__ Xq4, const _Float16* __restrict__ Xd,
                      float* __restrict__ Y, int M, int K, int B) {
    __shared__ float s_part[SK][BT][16];
    int mt = blockIdx.x;
    int m0 = mt * 16;
    if (m0 >= M) return;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int l16 = lane & 15;
    int half = lane >> 4;
    int nb = K >> 5;
    int K16 = K >> 4;
    int row = m0 + l16;

    float acc[BT];
    #pragma unroll
    for (int b = 0; b < BT; ++b) acc[b] = 0.0f;

    for (int blk = wid; blk < nb; blk += SK) {
        size_t base = (size_t)(mt * nb + blk) * 16;
        uint4 wv = Wq[(base * 2 + half * 16) + l16];
        float wd = (float)Wd[base + l16];
        #pragma unroll
        for (int b = 0; b < BT; ++b) {
            if (b < B) {
                uint4 xv = Xq4[(size_t)b * K16 + blk * 2 + half];
                float xd = (float)Xd[(size_t)b * nb + blk];
                int32_t d = 0;
                d = sdot4_i8(wv.x, xv.x, d);
                d = sdot4_i8(wv.y, xv.y, d);
                d = sdot4_i8(wv.z, xv.z, d);
                d = sdot4_i8(wv.w, xv.w, d);
                acc[b] += (float)d * (wd * xd);
            }
        }
    }
    #pragma unroll
    for (int b = 0; b < BT; ++b) {
        float s = acc[b] + __shfl_xor(acc[b], 16, 32);
        if (half == 0) {
            if constexpr (SK == 1) {
                if (b < B && row < M) {
                    if constexpr (ADD_RESID) Y[(size_t)b * M + row] += s;
                    else Y[(size_t)b * M + row] = s;
                }
            } else {
                s_part[wid][b][l16] = s;
            }
        }
    }
    if constexpr (SK > 1) {
        __syncthreads();
        if (wid == 0 && half == 0 && row < M) {
            #pragma unroll
            for (int b = 0; b < BT; ++b) {
                if (b < B) {
                    float s = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < SK; ++w) s += s_part[w][b][l16];
                    if constexpr (ADD_RESID) Y[(size_t)b * M + row] += s;
                    else Y[(size_t)b * M + row] = s;
                }
            }
        }
    }
}

template<int SK, bool ADD_RESID>
__global__ void __launch_bounds__(SK * 32)
q8_0_tile16_wmma_sk(const uint4* __restrict__ Wq, const _Float16* __restrict__ Wd,
                    const uint4* __restrict__ Xq4, const _Float16* __restrict__ Xd,
                    float* __restrict__ Y, int M, int K, int B) {
    __shared__ float s_part[SK][8][32];
    int mt = blockIdx.x;
    if (mt * 16 >= M) return;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int l16 = lane & 15;
    int lhi = lane >> 4;
    int nb = K >> 5;
    int K16 = K >> 4;

    v8f acc_f = {0,0,0,0,0,0,0,0};
    for (int blk = wid; blk < nb; blk += SK) {
        v4i bf0 = {0,0,0,0}, bf1 = {0,0,0,0};
        float xd_v = 0.0f;
        if (l16 < B) {
            uint4 b0 = Xq4[(size_t)l16 * K16 + blk * 2 + 0];
            uint4 b1 = Xq4[(size_t)l16 * K16 + blk * 2 + 1];
            bf0 = {(int)b0.x, (int)b0.y, (int)b0.z, (int)b0.w};
            bf1 = {(int)b1.x, (int)b1.y, (int)b1.z, (int)b1.w};
            xd_v = (float)Xd[(size_t)l16 * nb + blk];
        }
        size_t base = (size_t)(mt * nb + blk) * 16;
        uint4 a0 = Wq[base * 2 + l16];
        uint4 a1 = Wq[base * 2 + 16 + l16];
        v4i af0 = {(int)a0.x, (int)a0.y, (int)a0.z, (int)a0.w};
        v4i af1 = {(int)a1.x, (int)a1.y, (int)a1.z, (int)a1.w};
        float wd_mine = (float)Wd[base + l16];
        v8i ci = {0,0,0,0,0,0,0,0};
        ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af0, true, bf0, ci, false);
        ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af1, true, bf1, ci, false);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float wd = __shfl(wd_mine, lhi + 2 * i, 32);
            acc_f[i] += (float)ci[i] * (wd * xd_v);
        }
    }
    if constexpr (SK == 1) {
        if (l16 < B) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int row = mt * 16 + lhi + 2 * i;
                if (row < M) {
                    if constexpr (ADD_RESID) Y[(size_t)l16 * M + row] += acc_f[i];
                    else Y[(size_t)l16 * M + row] = acc_f[i];
                }
            }
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) s_part[wid][i][lane] = acc_f[i];
        __syncthreads();
        if (wid == 0 && l16 < B) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int row = mt * 16 + lhi + 2 * i;
                if (row < M) {
                    float s = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < SK; ++w) s += s_part[w][i][lane];
                    if constexpr (ADD_RESID) Y[(size_t)l16 * M + row] += s;
                    else Y[(size_t)l16 * M + row] = s;
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256)
rmsnorm_f16_kernel(const float* __restrict__ x, const float* __restrict__ w,
                   _Float16* __restrict__ xh, int N, int K) {
    __shared__ float s_sum[8];
    int row = blockIdx.x;
    if (row >= N) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const float* xr = x + (size_t)row * K;
    float ss = 0.0f;
    const float4* xr4 = reinterpret_cast<const float4*>(xr);
    int k4 = K >> 2;
    for (int i = tid; i < k4; i += 256) {
        float4 v = xr4[i];
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    ss = warp_sum(ss);
    if (lane == 0) s_sum[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? s_sum[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) s_sum[0] = rsqrtf(v / (float)K + RMS_EPS);
    }
    __syncthreads();
    float inv = s_sum[0];
    const float4* w4 = reinterpret_cast<const float4*>(w);
    uint2* oh4 = reinterpret_cast<uint2*>(xh + (size_t)row * K);
    for (int i = tid; i < k4; i += 256) {
        float4 v = xr4[i], wv = w4[i];
        __half2 h0 = __float22half2_rn(make_float2(v.x * inv * wv.x, v.y * inv * wv.y));
        __half2 h1 = __float22half2_rn(make_float2(v.z * inv * wv.z, v.w * inv * wv.w));
        uint2 out; out.x = *reinterpret_cast<uint32_t*>(&h0); out.y = *reinterpret_cast<uint32_t*>(&h1);
        oh4[i] = out;
    }
}

template<bool ADD_RESID>
__global__ void __launch_bounds__(128)
q8_0_prefill_wmma(const uint4* __restrict__ Wq, const _Float16* __restrict__ Wd,
                  const uint4* __restrict__ Xq4, const _Float16* __restrict__ Xd,
                  float* __restrict__ Y, int M, int K, int B) {
    __shared__ uint4 s_xq[64][2];
    __shared__ float s_xd[64];
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int l16 = lane & 15;
    int lhi = lane >> 4;
    int wm = (wid >> 1) * 2;
    int wn = (wid & 1) * 2;
    int mt0 = blockIdx.x * 4;
    int n0 = blockIdx.y * 64;
    int nb = K >> 5;
    int K16 = K >> 4;

    v8f acc[2][2];
    #pragma unroll
    for (int tm = 0; tm < 2; ++tm)
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt)
            acc[tm][nt] = {0,0,0,0,0,0,0,0};

    for (int blk = 0; blk < nb; ++blk) {
        int lc = tid >> 1, lh = tid & 1;
        int gcol = n0 + lc;
        if (gcol < B) {
            s_xq[lc][lh] = Xq4[(size_t)gcol * K16 + blk * 2 + lh];
            if (lh == 0) s_xd[lc] = (float)Xd[(size_t)gcol * nb + blk];
        } else {
            s_xq[lc][lh] = make_uint4(0,0,0,0);
            if (lh == 0) s_xd[lc] = 0.0f;
        }
        __syncthreads();
        v4i bf0[2], bf1[2];
        float xd_v[2];
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            int c = (wn + nt) * 16 + l16;
            uint4 b0 = s_xq[c][0], b1 = s_xq[c][1];
            bf0[nt] = {(int)b0.x, (int)b0.y, (int)b0.z, (int)b0.w};
            bf1[nt] = {(int)b1.x, (int)b1.y, (int)b1.z, (int)b1.w};
            xd_v[nt] = s_xd[c];
        }
        #pragma unroll
        for (int tm = 0; tm < 2; ++tm) {
            int mt = mt0 + wm + tm;
            if (mt * 16 < M) {
                size_t base = (size_t)(mt * nb + blk) * 16;
                uint4 a0 = Wq[base * 2 + l16];
                uint4 a1 = Wq[base * 2 + 16 + l16];
                v4i af0 = {(int)a0.x, (int)a0.y, (int)a0.z, (int)a0.w};
                v4i af1 = {(int)a1.x, (int)a1.y, (int)a1.z, (int)a1.w};
                float wd_m = (float)Wd[base + l16];
                float wd8[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) wd8[i] = __shfl(wd_m, lhi + 2 * i, 32);
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    v8i ci = {0,0,0,0,0,0,0,0};
                    ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af0, true, bf0[nt], ci, false);
                    ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af1, true, bf1[nt], ci, false);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) acc[tm][nt][i] += (float)ci[i] * (wd8[i] * xd_v[nt]);
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int tm = 0; tm < 2; ++tm) {
        int mt = mt0 + wm + tm;
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            int col = n0 + (wn + nt) * 16 + l16;
            if (col < B) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int row = mt * 16 + lhi + 2 * i;
                    if (row < M) {
                        if constexpr (ADD_RESID) Y[(size_t)col * M + row] += acc[tm][nt][i];
                        else Y[(size_t)col * M + row] = acc[tm][nt][i];
                    }
                }
            }
        }
    }
}

// ============================================================================
// 4. Tile-16 Q4_K Fused Gate+Up+SiLU (Split-K + dm hoisting + LDS prefill)
// ============================================================================
template<int BT, int SK>
__global__ void __launch_bounds__(SK * 32)
q4_k_tile16_silu_sudot4_sk(const uint4* __restrict__ Wg_q, const uint16_t* __restrict__ Wg_scmn, const __half2* __restrict__ Wg_dm,
                           const uint4* __restrict__ Wu_q, const uint16_t* __restrict__ Wu_scmn, const __half2* __restrict__ Wu_dm,
                           const uint4* __restrict__ Xq4, const _Float16* __restrict__ Xd, const _Float16* __restrict__ Xs,
                           float* __restrict__ Y, int M_out, int K, int B) {
    __shared__ float s_g[SK][BT][16];
    __shared__ float s_u[SK][BT][16];
    int mt = blockIdx.x;
    if (mt * 16 >= M_out) return;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int l16 = lane & 15;
    int is_up = lane >> 4;
    int nb = K >> 5;
    int nsb = K >> 8;
    int K16 = K >> 4;
    const uint4* Wq = is_up ? Wu_q : Wg_q;
    const uint16_t* Wscmn = is_up ? Wu_scmn : Wg_scmn;
    const __half2* Wdm = is_up ? Wu_dm : Wg_dm;

    float acc[BT];
    #pragma unroll
    for (int b = 0; b < BT; ++b) acc[b] = 0.0f;

    for (int blk = wid; blk < nb; blk += SK) {
        int sb = blk >> 3;
        size_t sidx = (size_t)(mt * nsb + sb) * 16 + l16;
        float2 dm = __half22float2(Wdm[sidx]);
        size_t idx = (size_t)(mt * nb + blk) * 16 + l16;
        uint4 wv = Wq[idx];
        uint16_t sm = Wscmn[idx];
        float wd = dm.x * (float)(sm & 0xFFu);
        float wm = dm.y * (float)(sm >> 8);
        uint32_t wl0 = wv.x & 0x0f0f0f0fu, wh0 = (wv.x >> 4) & 0x0f0f0f0fu;
        uint32_t wl1 = wv.y & 0x0f0f0f0fu, wh1 = (wv.y >> 4) & 0x0f0f0f0fu;
        uint32_t wl2 = wv.z & 0x0f0f0f0fu, wh2 = (wv.z >> 4) & 0x0f0f0f0fu;
        uint32_t wl3 = wv.w & 0x0f0f0f0fu, wh3 = (wv.w >> 4) & 0x0f0f0f0fu;
        #pragma unroll
        for (int b = 0; b < BT; ++b) {
            if (b < B) {
                uint4 xl = Xq4[(size_t)b * K16 + blk * 2 + 0];
                uint4 xh = Xq4[(size_t)b * K16 + blk * 2 + 1];
                float xd = (float)Xd[(size_t)b * nb + blk];
                float xs = (float)Xs[(size_t)b * nb + blk];
                int32_t d = 0;
                d = udot4_u8_i8(wl0, xl.x, d);
                d = udot4_u8_i8(wl1, xl.y, d);
                d = udot4_u8_i8(wl2, xl.z, d);
                d = udot4_u8_i8(wl3, xl.w, d);
                d = udot4_u8_i8(wh0, xh.x, d);
                d = udot4_u8_i8(wh1, xh.y, d);
                d = udot4_u8_i8(wh2, xh.z, d);
                d = udot4_u8_i8(wh3, xh.w, d);
                acc[b] += wd * (float)d * xd - wm * xs;
            }
        }
    }
    #pragma unroll
    for (int b = 0; b < BT; ++b) {
        float other = __shfl_xor(acc[b], 16, 32);
        if (is_up == 0) {
            if constexpr (SK == 1) {
                if (b < B) {
                    float g = acc[b];
                    Y[(size_t)b * M_out + (mt * 16 + l16)] = (g / (1.0f + __expf(-g))) * other;
                }
            } else {
                s_g[wid][b][l16] = acc[b];
                s_u[wid][b][l16] = other;
            }
        }
    }
    if constexpr (SK > 1) {
        __syncthreads();
        if (wid == 0 && is_up == 0) {
            #pragma unroll
            for (int b = 0; b < BT; ++b) {
                if (b < B) {
                    float g = 0.0f, u = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < SK; ++w) { g += s_g[w][b][l16]; u += s_u[w][b][l16]; }
                    Y[(size_t)b * M_out + (mt * 16 + l16)] = (g / (1.0f + __expf(-g))) * u;
                }
            }
        }
    }
}

template<int SK>
__global__ void __launch_bounds__(SK * 32)
q4_k_tile16_silu_wmma_sk(const uint4* __restrict__ Wg_q, const uint16_t* __restrict__ Wg_scmn, const __half2* __restrict__ Wg_dm,
                         const uint4* __restrict__ Wu_q, const uint16_t* __restrict__ Wu_scmn, const __half2* __restrict__ Wu_dm,
                         const uint4* __restrict__ Xq4, const _Float16* __restrict__ Xd, const _Float16* __restrict__ Xs,
                         float* __restrict__ Y, int M_out, int K, int B) {
    __shared__ float s_g[SK][8][32];
    __shared__ float s_u[SK][8][32];
    int mt = blockIdx.x;
    if (mt * 16 >= M_out) return;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int l16 = lane & 15;
    int lhi = lane >> 4;
    int nb = K >> 5;
    int nsb = K >> 8;
    int K16 = K >> 4;

    v8f acc_g = {0,0,0,0,0,0,0,0};
    v8f acc_u = {0,0,0,0,0,0,0,0};

    for (int blk = wid; blk < nb; blk += SK) {
        int sb = blk >> 3;
        size_t sidx = (size_t)(mt * nsb + sb) * 16 + l16;
        float2 dmg = __half22float2(Wg_dm[sidx]);
        float2 dmu = __half22float2(Wu_dm[sidx]);
        v4i bf0 = {0,0,0,0}, bf1 = {0,0,0,0};
        float xd_v = 0.0f, xs_v = 0.0f;
        if (l16 < B) {
            uint4 b0 = Xq4[(size_t)l16 * K16 + blk * 2 + 0];
            uint4 b1 = Xq4[(size_t)l16 * K16 + blk * 2 + 1];
            bf0 = {(int)b0.x, (int)b0.y, (int)b0.z, (int)b0.w};
            bf1 = {(int)b1.x, (int)b1.y, (int)b1.z, (int)b1.w};
            xd_v = (float)Xd[(size_t)l16 * nb + blk];
            xs_v = (float)Xs[(size_t)l16 * nb + blk];
        }
        size_t idx = (size_t)(mt * nb + blk) * 16 + l16;
        {
            uint4 wv = Wg_q[idx]; uint16_t sm = Wg_scmn[idx];
            float wd_m = dmg.x * (float)(sm & 0xFFu), wm_m = dmg.y * (float)(sm >> 8);
            v8i ci = {0,0,0,0,0,0,0,0};
            {
                v4i af0 = {(int)(wv.x & 0x0f0f0f0fu), (int)(wv.y & 0x0f0f0f0fu), (int)(wv.z & 0x0f0f0f0fu), (int)(wv.w & 0x0f0f0f0fu)};
                ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, af0, true, bf0, ci, false);
            }
            {
                v4i af1 = {(int)((wv.x >> 4) & 0x0f0f0f0fu), (int)((wv.y >> 4) & 0x0f0f0f0fu), (int)((wv.z >> 4) & 0x0f0f0f0fu), (int)((wv.w >> 4) & 0x0f0f0f0fu)};
                ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, af1, true, bf1, ci, false);
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc_g[i] += __shfl(wd_m, lhi + 2 * i, 32) * (float)ci[i] * xd_v - __shfl(wm_m, lhi + 2 * i, 32) * xs_v;
            }
        }
        {
            uint4 wv = Wu_q[idx]; uint16_t sm = Wu_scmn[idx];
            float wd_m = dmu.x * (float)(sm & 0xFFu), wm_m = dmu.y * (float)(sm >> 8);
            v8i ci = {0,0,0,0,0,0,0,0};
            {
                v4i af0 = {(int)(wv.x & 0x0f0f0f0fu), (int)(wv.y & 0x0f0f0f0fu), (int)(wv.z & 0x0f0f0f0fu), (int)(wv.w & 0x0f0f0f0fu)};
                ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, af0, true, bf0, ci, false);
            }
            {
                v4i af1 = {(int)((wv.x >> 4) & 0x0f0f0f0fu), (int)((wv.y >> 4) & 0x0f0f0f0fu), (int)((wv.z >> 4) & 0x0f0f0f0fu), (int)((wv.w >> 4) & 0x0f0f0f0fu)};
                ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, af1, true, bf1, ci, false);
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc_u[i] += __shfl(wd_m, lhi + 2 * i, 32) * (float)ci[i] * xd_v - __shfl(wm_m, lhi + 2 * i, 32) * xs_v;
            }
        }
    }
    if constexpr (SK == 1) {
        if (l16 < B) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float g = acc_g[i];
                Y[(size_t)l16 * M_out + (mt * 16 + lhi + 2 * i)] = (g / (1.0f + __expf(-g))) * acc_u[i];
            }
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) { s_g[wid][i][lane] = acc_g[i]; s_u[wid][i][lane] = acc_u[i]; }
        __syncthreads();
        if (wid == 0 && l16 < B) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float g = 0.0f, u = 0.0f;
                #pragma unroll
                for (int w = 0; w < SK; ++w) { g += s_g[w][i][lane]; u += s_u[w][i][lane]; }
                Y[(size_t)l16 * M_out + (mt * 16 + lhi + 2 * i)] = (g / (1.0f + __expf(-g))) * u;
            }
        }
    }
}

__global__ void __launch_bounds__(128)
q4_k_silu_prefill_wmma(const uint4* __restrict__ Wg_q, const uint16_t* __restrict__ Wg_scmn, const __half2* __restrict__ Wg_dm,
                       const uint4* __restrict__ Wu_q, const uint16_t* __restrict__ Wu_scmn, const __half2* __restrict__ Wu_dm,
                       const uint4* __restrict__ Xq4, const _Float16* __restrict__ Xd, const _Float16* __restrict__ Xs,
                       float* __restrict__ Y, int M_out, int K, int B) {
    __shared__ uint4 s_xq[64][2];
    __shared__ float s_xd[64];
    __shared__ float s_xs[64];
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int l16 = lane & 15;
    int lhi = lane >> 4;
    int mt = blockIdx.x * 2 + (wid >> 1);
    int wn = (wid & 1) * 2;
    int n0 = blockIdx.y * 64;
    int nb = K >> 5;
    int nsb = K >> 8;
    int K16 = K >> 4;

    v8f acc_g[2], acc_u[2];
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) { acc_g[nt] = {0,0,0,0,0,0,0,0}; acc_u[nt] = {0,0,0,0,0,0,0,0}; }

    for (int sb = 0; sb < nsb; ++sb) {
        size_t sidx = (size_t)(mt * nsb + sb) * 16 + l16;
        float2 dmg = (mt * 16 < M_out) ? __half22float2(Wg_dm[sidx]) : make_float2(0,0);
        float2 dmu = (mt * 16 < M_out) ? __half22float2(Wu_dm[sidx]) : make_float2(0,0);
        for (int sub = 0; sub < 8; ++sub) {
            int blk = sb * 8 + sub;
            int lc = tid >> 1, lh = tid & 1;
            int gcol = n0 + lc;
            if (gcol < B) {
                s_xq[lc][lh] = Xq4[(size_t)gcol * K16 + blk * 2 + lh];
                if (lh == 0) { s_xd[lc] = (float)Xd[(size_t)gcol * nb + blk]; s_xs[lc] = (float)Xs[(size_t)gcol * nb + blk]; }
            } else {
                s_xq[lc][lh] = make_uint4(0,0,0,0);
                if (lh == 0) { s_xd[lc] = 0.0f; s_xs[lc] = 0.0f; }
            }
            __syncthreads();
            if (mt * 16 < M_out) {
                v4i bf0[2], bf1[2];
                float xd_v[2], xs_v[2];
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    int c = (wn + nt) * 16 + l16;
                    uint4 b0 = s_xq[c][0], b1 = s_xq[c][1];
                    bf0[nt] = {(int)b0.x, (int)b0.y, (int)b0.z, (int)b0.w};
                    bf1[nt] = {(int)b1.x, (int)b1.y, (int)b1.z, (int)b1.w};
                    xd_v[nt] = s_xd[c]; xs_v[nt] = s_xs[c];
                }
                size_t idx = (size_t)(mt * nb + blk) * 16 + l16;
                {
                    uint4 wv = Wg_q[idx]; uint16_t sm = Wg_scmn[idx];
                    float wd_m = dmg.x * (float)(sm & 0xFFu), wm_m = dmg.y * (float)(sm >> 8);
                    v4i af0 = {(int)(wv.x & 0x0f0f0f0fu), (int)(wv.y & 0x0f0f0f0fu), (int)(wv.z & 0x0f0f0f0fu), (int)(wv.w & 0x0f0f0f0fu)};
                    v4i af1 = {(int)((wv.x >> 4) & 0x0f0f0f0fu), (int)((wv.y >> 4) & 0x0f0f0f0fu), (int)((wv.z >> 4) & 0x0f0f0f0fu), (int)((wv.w >> 4) & 0x0f0f0f0fu)};
                    float wd8[8], wm8[8];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) { wd8[i] = __shfl(wd_m, lhi + 2 * i, 32); wm8[i] = __shfl(wm_m, lhi + 2 * i, 32); }
                    #pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        v8i ci = {0,0,0,0,0,0,0,0};
                        ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, af0, true, bf0[nt], ci, false);
                        ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, af1, true, bf1[nt], ci, false);
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) acc_g[nt][i] += wd8[i] * (float)ci[i] * xd_v[nt] - wm8[i] * xs_v[nt];
                    }
                }
                {
                    uint4 wv = Wu_q[idx]; uint16_t sm = Wu_scmn[idx];
                    float wd_m = dmu.x * (float)(sm & 0xFFu), wm_m = dmu.y * (float)(sm >> 8);
                    v4i af0 = {(int)(wv.x & 0x0f0f0f0fu), (int)(wv.y & 0x0f0f0f0fu), (int)(wv.z & 0x0f0f0f0fu), (int)(wv.w & 0x0f0f0f0fu)};
                    v4i af1 = {(int)((wv.x >> 4) & 0x0f0f0f0fu), (int)((wv.y >> 4) & 0x0f0f0f0fu), (int)((wv.z >> 4) & 0x0f0f0f0fu), (int)((wv.w >> 4) & 0x0f0f0f0fu)};
                    float wd8[8], wm8[8];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) { wd8[i] = __shfl(wd_m, lhi + 2 * i, 32); wm8[i] = __shfl(wm_m, lhi + 2 * i, 32); }
                    #pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        v8i ci = {0,0,0,0,0,0,0,0};
                        ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, af0, true, bf0[nt], ci, false);
                        ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, af1, true, bf1[nt], ci, false);
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) acc_u[nt][i] += wd8[i] * (float)ci[i] * xd_v[nt] - wm8[i] * xs_v[nt];
                    }
                }
            }
            __syncthreads();
        }
    }
    if (mt * 16 < M_out) {
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            int col = n0 + (wn + nt) * 16 + l16;
            if (col < B) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float g = acc_g[nt][i];
                    Y[(size_t)col * M_out + (mt * 16 + lhi + 2 * i)] = (g / (1.0f + __expf(-g))) * acc_u[nt][i];
                }
            }
        }
    }
}

// ============================================================================
// 5. Tile-16 Q6_K GEMM (Split-K + d hoisting + LDS prefill + cond LM head)
// ============================================================================
template<int WPB, int NT, bool AR>
__global__ void __launch_bounds__(WPB * 32)
q8_0_prefill_l1_wmma(const uint4* __restrict__ Wq, const _Float16* __restrict__ Wd,
                     const uint4* __restrict__ Xq4, const _Float16* __restrict__ Xd,
                     float* __restrict__ Y, int M, int K, int B) {
    int mt = blockIdx.x;
    if (mt * 16 >= M) return;
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31, l16 = lane & 15, lhi = lane >> 4;
    int n_base = (blockIdx.y * WPB + wid) * (NT * 16);
    if (n_base >= B) return;
    int nb = K >> 5, K16 = K >> 4;
    v8f acc[NT];
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) acc[nt] = {0,0,0,0,0,0,0,0};
    for (int blk = 0; blk < nb; ++blk) {
        size_t base = (size_t)(mt * nb + blk) * 16;
        uint4 a0 = Wq[base * 2 + l16], a1 = Wq[base * 2 + 16 + l16];
        v4i af0 = {(int)a0.x,(int)a0.y,(int)a0.z,(int)a0.w};
        v4i af1 = {(int)a1.x,(int)a1.y,(int)a1.z,(int)a1.w};
        float wd_m = (float)Wd[base + l16];
        float wd8[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) wd8[i] = __shfl(wd_m, lhi + 2 * i, 32);
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            int col = n_base + nt * 16 + l16;
            v4i bf0 = {0,0,0,0}, bf1 = {0,0,0,0}; float xd_v = 0.0f;
            if (col < B) {
                uint4 b0 = Xq4[(size_t)col * K16 + blk * 2 + 0];
                uint4 b1 = Xq4[(size_t)col * K16 + blk * 2 + 1];
                bf0 = {(int)b0.x,(int)b0.y,(int)b0.z,(int)b0.w};
                bf1 = {(int)b1.x,(int)b1.y,(int)b1.z,(int)b1.w};
                xd_v = (float)Xd[(size_t)col * nb + blk];
            }
            v8i ci = {0,0,0,0,0,0,0,0};
            ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af0, true, bf0, ci, false);
            ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af1, true, bf1, ci, false);
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[nt][i] += (float)ci[i] * (wd8[i] * xd_v);
        }
    }
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        int col = n_base + nt * 16 + l16;
        if (col < B) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int row = mt * 16 + lhi + 2 * i;
                if (row < M) {
                    if constexpr (AR) Y[(size_t)col * M + row] += acc[nt][i];
                    else Y[(size_t)col * M + row] = acc[nt][i];
                }
            }
        }
    }
}

static inline __device__ v16h unpack_q4_h16_exact(uint4 wv, int shift, __half2 d2, __half2 neg_m2) {
    v16h out;
    __half2* oh = reinterpret_cast<__half2*>(&out);
    uint32_t w[4] = {wv.x >> shift, wv.y >> shift, wv.z >> shift, wv.w >> shift};
    __half2 c1024 = __float2half2_rn(1024.0f);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t even = (w[i] & 0x000F000Fu) | 0x64006400u;
        uint32_t odd  = ((w[i] >> 8) & 0x000F000Fu) | 0x64006400u;
        __half2 qe = __hsub2(*reinterpret_cast<const __half2*>(&even), c1024);
        __half2 qo = __hsub2(*reinterpret_cast<const __half2*>(&odd),  c1024);
        __half2 he = __hfma2(qe, d2, neg_m2);
        __half2 ho = __hfma2(qo, d2, neg_m2);
        oh[i * 2 + 0] = __halves2half2(__low2half(he), __low2half(ho));
        oh[i * 2 + 1] = __halves2half2(__high2half(he), __high2half(ho));
    }
    return out;
}

template<int WPB, int NT>
__global__ void __launch_bounds__(WPB * 32)
q4_k_silu_prefill_f16_wmma(const uint4* __restrict__ Wg_q, const uint16_t* __restrict__ Wg_scmn, const __half2* __restrict__ Wg_dm,
                           const uint4* __restrict__ Wu_q, const uint16_t* __restrict__ Wu_scmn, const __half2* __restrict__ Wu_dm,
                           const uint4* __restrict__ Xh_u4, float* __restrict__ Y, int M_out, int K, int B) {
    int mt = blockIdx.x; if (mt * 16 >= M_out) return;
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31, l16 = lane & 15, lhi = lane >> 4;
    int n_base = (blockIdx.y * WPB + wid) * (NT * 16);
    if (n_base >= B) return;
    int nb = K >> 5, nsb = K >> 8, K8 = K >> 3;
    v8f acc_g[NT], acc_u[NT];
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) { acc_g[nt] = {0,0,0,0,0,0,0,0}; acc_u[nt] = {0,0,0,0,0,0,0,0}; }
    for (int blk = 0; blk < nb; ++blk) {
        int sb = blk >> 3;
        size_t sidx = (size_t)(mt * nsb + sb) * 16 + l16;
        size_t idx = (size_t)(mt * nb + blk) * 16 + l16;
        v16h bf0[NT], bf1[NT];
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            int col = n_base + nt * 16 + l16;
            if (col < B) {
                const uint4* xp = Xh_u4 + (size_t)col * K8 + blk * 4;
                union { uint4 u[2]; v16h h; } c0, c1;
                c0.u[0] = xp[0]; c0.u[1] = xp[1]; bf0[nt] = c0.h;
                c1.u[0] = xp[2]; c1.u[1] = xp[3]; bf1[nt] = c1.h;
            } else {
                #pragma unroll
                for (int i = 0; i < 16; ++i) { bf0[nt][i] = (_Float16)0.0f; bf1[nt][i] = (_Float16)0.0f; }
            }
        }
        {
            float2 dm = __half22float2(Wg_dm[sidx]); uint16_t sm = Wg_scmn[idx]; uint4 wv = Wg_q[idx];
            __half2 d2 = __float2half2_rn(dm.x * (float)(sm & 0xFFu)), nm2 = __float2half2_rn(-dm.y * (float)(sm >> 8));
            v16h af0 = unpack_q4_h16_exact(wv, 0, d2, nm2);
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) acc_g[nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af0, bf0[nt], acc_g[nt]);
            v16h af1 = unpack_q4_h16_exact(wv, 4, d2, nm2);
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) acc_g[nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af1, bf1[nt], acc_g[nt]);
        }
        {
            float2 dm = __half22float2(Wu_dm[sidx]); uint16_t sm = Wu_scmn[idx]; uint4 wv = Wu_q[idx];
            __half2 d2 = __float2half2_rn(dm.x * (float)(sm & 0xFFu)), nm2 = __float2half2_rn(-dm.y * (float)(sm >> 8));
            v16h af0 = unpack_q4_h16_exact(wv, 0, d2, nm2);
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) acc_u[nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af0, bf0[nt], acc_u[nt]);
            v16h af1 = unpack_q4_h16_exact(wv, 4, d2, nm2);
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) acc_u[nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af1, bf1[nt], acc_u[nt]);
        }
    }
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        int col = n_base + nt * 16 + l16;
        if (col < B) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float g = acc_g[nt][i];
                Y[(size_t)col * M_out + (mt * 16 + lhi + 2 * i)] = (g / (1.0f + __expf(-g))) * acc_u[nt][i];
            }
        }
    }
}

template<int WM_GROUPS, int WN_GROUPS, int NT, int BK, bool AR>
__global__ void __launch_bounds__(WM_GROUPS * WN_GROUPS * 32)
q6_k_prefill_lds_bk(const uint4* __restrict__ Wql, const uint2* __restrict__ Wqh,
                    const int8_t* __restrict__ Wsc, const _Float16* __restrict__ Wd,
                    const uint4* __restrict__ Xq4, const _Float16* __restrict__ Xd,
                    float* __restrict__ Y, int M, int K, int B) {
    constexpr int WPB = WM_GROUPS * WN_GROUPS;
    constexpr int N_TILE = WN_GROUPS * NT * 16;
    __shared__ uint4 s_xq[BK][N_TILE][2];
    __shared__ _Float16 s_xd[BK][N_TILE];
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, l16 = lane & 15, lhi = lane >> 4;
    int wm = wid / WN_GROUPS, wn = wid % WN_GROUPS;
    int mt = blockIdx.x * WM_GROUPS + wm;
    int n0 = blockIdx.y * N_TILE;
    int nb = K >> 5, nsb = K >> 8, K16 = K >> 4;
    v8f acc[NT];
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) acc[nt] = {0,0,0,0,0,0,0,0};
    for (int b0 = 0; b0 < nb; b0 += BK) {
        constexpr int TOTAL_U4 = BK * N_TILE * 2;
        for (int idx = tid; idx < TOTAL_U4; idx += WPB * 32) {
            int lh = idx & 1; int tmp = idx >> 1;
            int lc = tmp % N_TILE; int kb = tmp / N_TILE;
            int gcol = n0 + lc; int blk = b0 + kb;
            if (gcol < B && blk < nb) {
                s_xq[kb][lc][lh] = Xq4[(size_t)gcol * K16 + blk * 2 + lh];
                if (lh == 0) s_xd[kb][lc] = Xd[(size_t)gcol * nb + blk];
            } else {
                s_xq[kb][lc][lh] = make_uint4(0,0,0,0);
                if (lh == 0) s_xd[kb][lc] = (_Float16)0.0f;
            }
        }
        __syncthreads();
        if (mt * 16 < M) {
            for (int kb = 0; kb < BK; ++kb) {
                int blk = b0 + kb;
                int sb = blk >> 3;
                float d_sb = (float)Wd[(size_t)(mt * nsb + sb) * 16 + l16];
                size_t idx = (size_t)(mt * nb + blk) * 16 + l16;
                uint4 ql = Wql[idx]; uint2 qh = Wqh[idx];
                {
                    float s0_m = d_sb * (float)Wsc[idx * 2 + 0];
                    v4i af0 = {(int)unpack_q6_4(ql.x, qh.x), (int)unpack_q6_4(ql.y, qh.y),
                               (int)unpack_q6_4(ql.z, qh.x >> 2), (int)unpack_q6_4(ql.w, qh.y >> 2)};
                    float s8[8];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) s8[i] = __shfl(s0_m, lhi + 2 * i, 32);
                    #pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
                        int c = (wn * NT + nt) * 16 + l16;
                        uint4 x0 = s_xq[kb][c][0]; float xd_v = (float)s_xd[kb][c];
                        v4i bf0 = {(int)x0.x,(int)x0.y,(int)x0.z,(int)x0.w};
                        v8i c0 = {0,0,0,0,0,0,0,0};
                        c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af0, true, bf0, c0, false);
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) acc[nt][i] += ((float)c0[i] * xd_v) * s8[i];
                    }
                }
                {
                    float s1_m = d_sb * (float)Wsc[idx * 2 + 1];
                    v4i af1 = {(int)unpack_q6_4(ql.x >> 4, qh.x >> 4), (int)unpack_q6_4(ql.y >> 4, qh.y >> 4),
                               (int)unpack_q6_4(ql.z >> 4, qh.x >> 6), (int)unpack_q6_4(ql.w >> 4, qh.y >> 6)};
                    float s8[8];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) s8[i] = __shfl(s1_m, lhi + 2 * i, 32);
                    #pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
                        int c = (wn * NT + nt) * 16 + l16;
                        uint4 x1 = s_xq[kb][c][1]; float xd_v = (float)s_xd[kb][c];
                        v4i bf1 = {(int)x1.x,(int)x1.y,(int)x1.z,(int)x1.w};
                        v8i c1 = {0,0,0,0,0,0,0,0};
                        c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af1, true, bf1, c1, false);
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) acc[nt][i] += ((float)c1[i] * xd_v) * s8[i];
                    }
                }
            }
        }
        __syncthreads();
    }
    if (mt * 16 < M) {
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            int col = n0 + (wn * NT + nt) * 16 + l16;
            if (col < B) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int row = mt * 16 + lhi + 2 * i;
                    if (row < M) {
                        if constexpr (AR) Y[(size_t)col * M + row] += acc[nt][i];
                        else Y[(size_t)col * M + row] = acc[nt][i];
                    }
                }
            }
        }
    }
}

template<int BT, int SK, bool ADD_RESID>
__global__ void __launch_bounds__(SK * 32)
q6_k_tile16_sudot4_sk(const uint4* __restrict__ Wql, const uint2* __restrict__ Wqh,
                      const int8_t* __restrict__ Wsc, const _Float16* __restrict__ Wd,
                      const uint4* __restrict__ Xq4, const _Float16* __restrict__ Xd,
                      float* __restrict__ Y, int M, int K, int B) {
    __shared__ float s_part[SK][BT][16];
    int mt = blockIdx.x;
    if (mt * 16 >= M) return;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int l16 = lane & 15;
    int half = lane >> 4;
    int nb = K >> 5;
    int nsb = K >> 8;
    int K16 = K >> 4;
    int row = mt * 16 + l16;

    float acc[BT];
    #pragma unroll
    for (int b = 0; b < BT; ++b) acc[b] = 0.0f;

    for (int blk = wid * 2 + half; blk < nb; blk += SK * 2) {
        int sb = blk >> 3;
        float d_sb = (float)Wd[(size_t)(mt * nsb + sb) * 16 + l16];
        size_t idx = (size_t)(mt * nb + blk) * 16 + l16;
        uint4 ql = Wql[idx];
        uint2 qh = Wqh[idx];
        float s0 = d_sb * (float)Wsc[idx * 2 + 0];
        float s1 = d_sb * (float)Wsc[idx * 2 + 1];
        uint32_t w0 = unpack_q6_4(ql.x, qh.x);
        uint32_t w1 = unpack_q6_4(ql.y, qh.y);
        uint32_t w2 = unpack_q6_4(ql.z, qh.x >> 2);
        uint32_t w3 = unpack_q6_4(ql.w, qh.y >> 2);
        uint32_t w4 = unpack_q6_4(ql.x >> 4, qh.x >> 4);
        uint32_t w5 = unpack_q6_4(ql.y >> 4, qh.y >> 4);
        uint32_t w6 = unpack_q6_4(ql.z >> 4, qh.x >> 6);
        uint32_t w7 = unpack_q6_4(ql.w >> 4, qh.y >> 6);
        #pragma unroll
        for (int b = 0; b < BT; ++b) {
            if (b < B) {
                uint4 xl = Xq4[(size_t)b * K16 + blk * 2 + 0];
                uint4 xh = Xq4[(size_t)b * K16 + blk * 2 + 1];
                float xd = (float)Xd[(size_t)b * nb + blk];
                int32_t d0 = 0, d1 = 0;
                d0 = sdot4_i8(w0, xl.x, d0); d0 = sdot4_i8(w1, xl.y, d0);
                d0 = sdot4_i8(w2, xl.z, d0); d0 = sdot4_i8(w3, xl.w, d0);
                d1 = sdot4_i8(w4, xh.x, d1); d1 = sdot4_i8(w5, xh.y, d1);
                d1 = sdot4_i8(w6, xh.z, d1); d1 = sdot4_i8(w7, xh.w, d1);
                acc[b] += ((float)d0 * s0 + (float)d1 * s1) * xd;
            }
        }
    }
    #pragma unroll
    for (int b = 0; b < BT; ++b) {
        float s = acc[b] + __shfl_xor(acc[b], 16, 32);
        if (half == 0) {
            if constexpr (SK == 1) {
                if (b < B && row < M) {
                    if constexpr (ADD_RESID) Y[(size_t)b * M + row] += s;
                    else Y[(size_t)b * M + row] = s;
                }
            } else {
                s_part[wid][b][l16] = s;
            }
        }
    }
    if constexpr (SK > 1) {
        __syncthreads();
        if (wid == 0 && half == 0 && row < M) {
            #pragma unroll
            for (int b = 0; b < BT; ++b) {
                if (b < B) {
                    float s = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < SK; ++w) s += s_part[w][b][l16];
                    if constexpr (ADD_RESID) Y[(size_t)b * M + row] += s;
                    else Y[(size_t)b * M + row] = s;
                }
            }
        }
    }
}

template<int SK, bool ADD_RESID>
__global__ void __launch_bounds__(SK * 32)
q6_k_tile16_wmma_sk(const uint4* __restrict__ Wql, const uint2* __restrict__ Wqh,
                    const int8_t* __restrict__ Wsc, const _Float16* __restrict__ Wd,
                    const uint4* __restrict__ Xq4, const _Float16* __restrict__ Xd,
                    float* __restrict__ Y, int M, int K, int B) {
    __shared__ float s_part[SK][8][32];
    int mt = blockIdx.x;
    if (mt * 16 >= M) return;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int l16 = lane & 15;
    int lhi = lane >> 4;
    int nb = K >> 5;
    int nsb = K >> 8;
    int K16 = K >> 4;

    v8f acc_f = {0,0,0,0,0,0,0,0};
    for (int blk = wid; blk < nb; blk += SK) {
        int sb = blk >> 3;
        float d_sb = (float)Wd[(size_t)(mt * nsb + sb) * 16 + l16];
        size_t idx = (size_t)(mt * nb + blk) * 16 + l16;
        uint4 ql = Wql[idx];
        uint2 qh = Wqh[idx];
        float xd_v = (l16 < B) ? (float)Xd[(size_t)l16 * nb + blk] : 0.0f;
        {
            float s0_m = d_sb * (float)Wsc[idx * 2 + 0];
            v4i bf0 = {0,0,0,0};
            if (l16 < B) {
                uint4 b0 = Xq4[(size_t)l16 * K16 + blk * 2 + 0];
                bf0 = {(int)b0.x, (int)b0.y, (int)b0.z, (int)b0.w};
            }
            v4i af0 = {(int)unpack_q6_4(ql.x, qh.x), (int)unpack_q6_4(ql.y, qh.y),
                       (int)unpack_q6_4(ql.z, qh.x >> 2), (int)unpack_q6_4(ql.w, qh.y >> 2)};
            v8i c0 = {0,0,0,0,0,0,0,0};
            c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af0, true, bf0, c0, false);
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc_f[i] += ((float)c0[i] * xd_v) * __shfl(s0_m, lhi + 2 * i, 32);
        }
        {
            float s1_m = d_sb * (float)Wsc[idx * 2 + 1];
            v4i bf1 = {0,0,0,0};
            if (l16 < B) {
                uint4 b1 = Xq4[(size_t)l16 * K16 + blk * 2 + 1];
                bf1 = {(int)b1.x, (int)b1.y, (int)b1.z, (int)b1.w};
            }
            v4i af1 = {(int)unpack_q6_4(ql.x >> 4, qh.x >> 4), (int)unpack_q6_4(ql.y >> 4, qh.y >> 4),
                       (int)unpack_q6_4(ql.z >> 4, qh.x >> 6), (int)unpack_q6_4(ql.w >> 4, qh.y >> 6)};
            v8i c1 = {0,0,0,0,0,0,0,0};
            c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af1, true, bf1, c1, false);
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc_f[i] += ((float)c1[i] * xd_v) * __shfl(s1_m, lhi + 2 * i, 32);
        }
    }
    if constexpr (SK == 1) {
        if (l16 < B) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int row = mt * 16 + lhi + 2 * i;
                if (row < M) {
                    if constexpr (ADD_RESID) Y[(size_t)l16 * M + row] += acc_f[i];
                    else Y[(size_t)l16 * M + row] = acc_f[i];
                }
            }
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) s_part[wid][i][lane] = acc_f[i];
        __syncthreads();
        if (wid == 0 && l16 < B) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int row = mt * 16 + lhi + 2 * i;
                if (row < M) {
                    float s = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < SK; ++w) s += s_part[w][i][lane];
                    if constexpr (ADD_RESID) Y[(size_t)l16 * M + row] += s;
                    else Y[(size_t)l16 * M + row] = s;
                }
            }
        }
    }
}

template<bool ADD_RESID>
__global__ void __launch_bounds__(128)
q6_k_prefill_wmma(const uint4* __restrict__ Wql, const uint2* __restrict__ Wqh,
                  const int8_t* __restrict__ Wsc, const _Float16* __restrict__ Wd,
                  const uint4* __restrict__ Xq4, const _Float16* __restrict__ Xd,
                  float* __restrict__ Y, int M, int K, int B) {
    __shared__ uint4 s_xq[64][2];
    __shared__ float s_xd[64];
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int l16 = lane & 15;
    int lhi = lane >> 4;
    int wm = (wid >> 1) * 2;
    int wn = (wid & 1) * 2;
    int mt0 = blockIdx.x * 4;
    int n0 = blockIdx.y * 64;
    int nb = K >> 5;
    int nsb = K >> 8;
    int K16 = K >> 4;

    v8f acc[2][2];
    #pragma unroll
    for (int tm = 0; tm < 2; ++tm)
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt)
            acc[tm][nt] = {0,0,0,0,0,0,0,0};

    for (int sb = 0; sb < nsb; ++sb) {
        float d_sb[2];
        #pragma unroll
        for (int tm = 0; tm < 2; ++tm) {
            int mt = mt0 + wm + tm;
            d_sb[tm] = (mt * 16 < M) ? (float)Wd[(size_t)(mt * nsb + sb) * 16 + l16] : 0.0f;
        }
        for (int sub = 0; sub < 8; ++sub) {
            int blk = sb * 8 + sub;
            int lc = tid >> 1, lh = tid & 1;
            int gcol = n0 + lc;
            if (gcol < B) {
                s_xq[lc][lh] = Xq4[(size_t)gcol * K16 + blk * 2 + lh];
                if (lh == 0) s_xd[lc] = (float)Xd[(size_t)gcol * nb + blk];
            } else {
                s_xq[lc][lh] = make_uint4(0,0,0,0);
                if (lh == 0) s_xd[lc] = 0.0f;
            }
            __syncthreads();
            v4i bf0[2], bf1[2];
            float xd_v[2];
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                int c = (wn + nt) * 16 + l16;
                uint4 b0 = s_xq[c][0], b1 = s_xq[c][1];
                bf0[nt] = {(int)b0.x, (int)b0.y, (int)b0.z, (int)b0.w};
                bf1[nt] = {(int)b1.x, (int)b1.y, (int)b1.z, (int)b1.w};
                xd_v[nt] = s_xd[c];
            }
            #pragma unroll
            for (int tm = 0; tm < 2; ++tm) {
                int mt = mt0 + wm + tm;
                if (mt * 16 < M) {
                    size_t idx = (size_t)(mt * nb + blk) * 16 + l16;
                    uint4 ql = Wql[idx];
                    uint2 qh = Wqh[idx];
                    float s0_m = d_sb[tm] * (float)Wsc[idx * 2 + 0];
                    float s1_m = d_sb[tm] * (float)Wsc[idx * 2 + 1];
                    v4i af0 = {(int)unpack_q6_4(ql.x, qh.x), (int)unpack_q6_4(ql.y, qh.y),
                               (int)unpack_q6_4(ql.z, qh.x >> 2), (int)unpack_q6_4(ql.w, qh.y >> 2)};
                    v4i af1 = {(int)unpack_q6_4(ql.x >> 4, qh.x >> 4), (int)unpack_q6_4(ql.y >> 4, qh.y >> 4),
                               (int)unpack_q6_4(ql.z >> 4, qh.x >> 6), (int)unpack_q6_4(ql.w >> 4, qh.y >> 6)};
                    float s0_8[8], s1_8[8];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) { int sl = lhi + 2 * i; s0_8[i] = __shfl(s0_m, sl, 32); s1_8[i] = __shfl(s1_m, sl, 32); }
                    #pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        v8i c0 = {0,0,0,0,0,0,0,0}, c1 = {0,0,0,0,0,0,0,0};
                        c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af0, true, bf0[nt], c0, false);
                        c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af1, true, bf1[nt], c1, false);
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) acc[tm][nt][i] += ((float)c0[i] * s0_8[i] + (float)c1[i] * s1_8[i]) * xd_v[nt];
                    }
                }
            }
            __syncthreads();
        }
    }
    #pragma unroll
    for (int tm = 0; tm < 2; ++tm) {
        int mt = mt0 + wm + tm;
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            int col = n0 + (wn + nt) * 16 + l16;
            if (col < B) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int row = mt * 16 + lhi + 2 * i;
                    if (row < M) {
                        if constexpr (ADD_RESID) Y[(size_t)col * M + row] += acc[tm][nt][i];
                        else Y[(size_t)col * M + row] = acc[tm][nt][i];
                    }
                }
            }
        }
    }
}

// ============================================================================
// 6. Fused NEOX RoPE -> QK-RMSNorm -> MUL(w) -> Paged Q8_0 KV Store
//    Exact non-commutative order: NEOX RoPE -> RMSNorm -> weight multiply.
// ============================================================================
template<bool IS_DECODE>
__global__ void __launch_bounds__(32)
rope_qknorm_kv_kernel(const float* __restrict__ qkv,
                      const float* __restrict__ q_norm, const float* __restrict__ k_norm,
                      const DecodeStepControl* __restrict__ d_ctrl,
                      const PrefillBatchControl* __restrict__ p_ctrl,
                      int8_t* __restrict__ k_q, _Float16* __restrict__ k_d,
                      int8_t* __restrict__ v_q, _Float16* __restrict__ v_d,
                      float* __restrict__ q_out) {
    __shared__ float sk[HEAD_DIM];
    int h = blockIdx.x;   // 0..15 Q, 16..19 K, 20..23 V
    int tok = blockIdx.y; // 0..B_bucket-1 or 0..N-1
    int lane = threadIdx.x;

    int p = 0, pg = 0, off = 0;
    if constexpr (IS_DECODE) {
        if (tok >= d_ctrl->B_active) return;
        p = d_ctrl->pos[tok];
        pg = d_ctrl->page_table[tok][p / PAGE_SIZE];
        off = p & (PAGE_SIZE - 1);
    } else {
        if (tok >= p_ctrl->n_tokens) return;
        p = p_ctrl->pos[tok];
        pg = p_ctrl->dst_page[tok];
        off = p_ctrl->dst_off[tok];
    }

    const float* tok_qkv = qkv + (size_t)tok * QKV_DIM;
    if (h < NUM_Q_HEADS + NUM_KV_HEADS) {
        bool is_q = (h < NUM_Q_HEADS);
        int head_idx = is_q ? h : (h - NUM_Q_HEADS);
        const float* src = tok_qkv + (size_t)h * HEAD_DIM;
        const float* nw = is_q ? q_norm : k_norm;

        int i0 = lane;      // 0..31 -> pair (i0, i0+64)
        int i1 = lane + 32; // 32..63 -> pair (i1, i1+64)
        float freq0 = powf(ROPE_BASE, -float(2 * i0) / float(HEAD_DIM));
        float freq1 = powf(ROPE_BASE, -float(2 * i1) / float(HEAD_DIM));
        float s0, c0, s1, c1;
        sincosf(float(p) * freq0, &s0, &c0);
        sincosf(float(p) * freq1, &s1, &c1);

        float x0 = src[i0], x0h = src[i0 + 64];
        float x1 = src[i1], x1h = src[i1 + 64];
        // NEOX RoPE FIRST
        float r0 = x0 * c0 - x0h * s0;
        float r0h = x0 * s0 + x0h * c0;
        float r1 = x1 * c1 - x1h * s1;
        float r1h = x1 * s1 + x1h * c1;
        // RMSNorm THEN MUL(w)
        float ss = warp_sum(r0 * r0 + r0h * r0h + r1 * r1 + r1h * r1h);
        float inv = rsqrtf(ss / float(HEAD_DIM) + RMS_EPS);
        r0 *= inv * nw[i0];
        r0h *= inv * nw[i0 + 64];
        r1 *= inv * nw[i1];
        r1h *= inv * nw[i1 + 64];

        if (is_q) {
            float* dst = q_out + ((size_t)tok * NUM_Q_HEADS + head_idx) * HEAD_DIM;
            dst[i0] = r0; dst[i0 + 64] = r0h;
            dst[i1] = r1; dst[i1 + 64] = r1h;
        } else {
            sk[i0] = r0; sk[i0 + 64] = r0h;
            sk[i1] = r1; sk[i1 + 64] = r1h;
            __syncthreads();
            size_t base_q = (((size_t)pg * NUM_KV_HEADS + head_idx) * PAGE_SIZE + off) * HEAD_DIM;
            size_t base_d = (((size_t)pg * NUM_KV_HEADS + head_idx) * PAGE_SIZE + off) * (HEAD_DIM / 32);
            #pragma unroll
            for (int blk = 0; blk < 4; ++blk) {
                float v = sk[blk * 32 + lane];
                float amax = warp_max(fabsf(v));
                float d = amax / 127.0f;
                float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
                int32_t q = max(-127, min(127, __float2int_rn(v * id)));
                k_q[base_q + blk * 32 + lane] = (int8_t)q;
                if (lane == 0) k_d[base_d + blk] = (_Float16)d;
            }
        }
    } else {
        int kvh = h - (NUM_Q_HEADS + NUM_KV_HEADS);
        const float* src = tok_qkv + (size_t)(NUM_Q_HEADS + NUM_KV_HEADS + kvh) * HEAD_DIM;
        size_t base_q = (((size_t)pg * NUM_KV_HEADS + kvh) * PAGE_SIZE + off) * HEAD_DIM;
        size_t base_d = (((size_t)pg * NUM_KV_HEADS + kvh) * PAGE_SIZE + off) * (HEAD_DIM / 32);
        #pragma unroll
        for (int blk = 0; blk < 4; ++blk) {
            float v = src[blk * 32 + lane];
            float amax = warp_max(fabsf(v));
            float d = amax / 127.0f;
            float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
            int32_t q = max(-127, min(127, __float2int_rn(v * id)));
            v_q[base_q + blk * 32 + lane] = (int8_t)q;
            if (lane == 0) v_d[base_d + blk] = (_Float16)d;
        }
    }
}

// ============================================================================
// 7. Paged GQA4 Q8_0 FlashAttention (L2-Cached Split-KV Decode + LDS Prefill)
// ============================================================================
template<int SPLITS, int UNR>
__global__ void __launch_bounds__(32)
fa_decode_gqa4_splitkv_kernel(const float* __restrict__ q_rot,
                              const int8_t* __restrict__ k_q, const _Float16* __restrict__ k_d,
                              const int8_t* __restrict__ v_q, const _Float16* __restrict__ v_d,
                              const DecodeStepControl* __restrict__ ctrl,
                              float* __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l) {
    int kvh = blockIdx.x;
    int b = blockIdx.y;
    int sp = blockIdx.z;
    int lane = threadIdx.x;
    int dim0 = lane * 4;
    int blk = lane >> 3;

    if (b >= ctrl->B_active) return;
    int seq_len = ctrl->seq_lens[b];
    int n_pages = (seq_len + PAGE_SIZE - 1) / PAGE_SIZE;
    int pages_per_split = (n_pages + SPLITS - 1) / SPLITS;
    int p0 = sp * pages_per_split;
    int p1 = min(n_pages, p0 + pages_per_split);

    float m[GQA_GROUP], l[GQA_GROUP], acc[GQA_GROUP][4];
    #pragma unroll
    for (int g = 0; g < GQA_GROUP; ++g) {
        m[g] = -FLT_MAX; l[g] = 0.0f;
        acc[g][0] = acc[g][1] = acc[g][2] = acc[g][3] = 0.0f;
    }

    if (p0 < p1) {
        float qv[GQA_GROUP][4];
        #pragma unroll
        for (int g = 0; g < GQA_GROUP; ++g) {
            int qh = kvh * GQA_GROUP + g;
            const float4 q4 = *reinterpret_cast<const float4*>(q_rot + ((size_t)b * NUM_Q_HEADS + qh) * HEAD_DIM + dim0);
            qv[g][0] = q4.x * ATTN_SCALE; qv[g][1] = q4.y * ATTN_SCALE;
            qv[g][2] = q4.z * ATTN_SCALE; qv[g][3] = q4.w * ATTN_SCALE;
        }
        auto step = [&](char4 k4, float kd, char4 v4, float vd) {
            float kf0 = (float)k4.x * kd, kf1 = (float)k4.y * kd, kf2 = (float)k4.z * kd, kf3 = (float)k4.w * kd;
            float sc[GQA_GROUP];
            #pragma unroll
            for (int g = 0; g < GQA_GROUP; ++g) {
                sc[g] = warp_sum(qv[g][0] * kf0 + qv[g][1] * kf1 + qv[g][2] * kf2 + qv[g][3] * kf3);
            }
            float vf0 = (float)v4.x * vd, vf1 = (float)v4.y * vd, vf2 = (float)v4.z * vd, vf3 = (float)v4.w * vd;
            #pragma unroll
            for (int g = 0; g < GQA_GROUP; ++g) {
                float mnew = fmaxf(m[g], sc[g]);
                float alpha = __expf(m[g] - mnew);
                float p = __expf(sc[g] - mnew);
                l[g] = l[g] * alpha + p;
                acc[g][0] = acc[g][0] * alpha + p * vf0;
                acc[g][1] = acc[g][1] * alpha + p * vf1;
                acc[g][2] = acc[g][2] * alpha + p * vf2;
                acc[g][3] = acc[g][3] * alpha + p * vf3;
                m[g] = mnew;
            }
        };
        for (int pi = p0; pi < p1; ++pi) {
            int pg = ctrl->page_table[b][pi];
            int lim = min(PAGE_SIZE, seq_len - pi * PAGE_SIZE);
            size_t pg_base_q = ((size_t)pg * NUM_KV_HEADS + kvh) * PAGE_SIZE * HEAD_DIM;
            size_t pg_base_d = ((size_t)pg * NUM_KV_HEADS + kvh) * PAGE_SIZE * 4;
            int off = 0;
            for (; off + UNR - 1 < lim; off += UNR) {
                char4 k4[UNR], v4[UNR];
                float kd[UNR], vd[UNR];
                #pragma unroll
                for (int u = 0; u < UNR; ++u) {
                    k4[u] = *reinterpret_cast<const char4*>(k_q + pg_base_q + (off + u) * HEAD_DIM + dim0);
                    kd[u] = (float)k_d[pg_base_d + (off + u) * 4 + blk];
                    v4[u] = *reinterpret_cast<const char4*>(v_q + pg_base_q + (off + u) * HEAD_DIM + dim0);
                    vd[u] = (float)v_d[pg_base_d + (off + u) * 4 + blk];
                }
                #pragma unroll
                for (int u = 0; u < UNR; ++u) step(k4[u], kd[u], v4[u], vd[u]);
            }
            for (; off < lim; ++off) {
                char4 k4 = *reinterpret_cast<const char4*>(k_q + pg_base_q + off * HEAD_DIM + dim0);
                float kd = (float)k_d[pg_base_d + off * 4 + blk];
                char4 v4 = *reinterpret_cast<const char4*>(v_q + pg_base_q + off * HEAD_DIM + dim0);
                float vd = (float)v_d[pg_base_d + off * 4 + blk];
                step(k4, kd, v4, vd);
            }
        }
    }
    #pragma unroll
    for (int g = 0; g < GQA_GROUP; ++g) {
        int qh = kvh * GQA_GROUP + g;
        size_t o_idx = (((size_t)b * SPLITS + sp) * NUM_Q_HEADS + qh) * HEAD_DIM + dim0;
        *reinterpret_cast<float4*>(part_o + o_idx) = make_float4(acc[g][0], acc[g][1], acc[g][2], acc[g][3]);
        if (lane == 0) {
            size_t ml_idx = ((size_t)b * SPLITS + sp) * NUM_Q_HEADS + qh;
            part_m[ml_idx] = m[g];
            part_l[ml_idx] = l[g];
        }
    }
}

template<int SPLITS>
__global__ void __launch_bounds__(32)
fa_decode_combine_quant_kernel(const float* __restrict__ part_o, const float* __restrict__ part_m,
                               const float* __restrict__ part_l, const DecodeStepControl* __restrict__ ctrl,
                               int8_t* __restrict__ xq, _Float16* __restrict__ xd) {
    int qh = blockIdx.x;
    int b = blockIdx.y;
    int lane = threadIdx.x;
    int dim0 = lane * 4;
    if (b >= ctrl->B_active) return;

    float gm = -FLT_MAX;
    #pragma unroll
    for (int sp = 0; sp < SPLITS; ++sp) {
        size_t ml_idx = ((size_t)b * SPLITS + sp) * NUM_Q_HEADS + qh;
        if (part_l[ml_idx] > 0.0f) gm = fmaxf(gm, part_m[ml_idx]);
    }
    float gl = 0.0f, o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    #pragma unroll
    for (int sp = 0; sp < SPLITS; ++sp) {
        size_t ml_idx = ((size_t)b * SPLITS + sp) * NUM_Q_HEADS + qh;
        float l_sp = part_l[ml_idx];
        if (l_sp > 0.0f) {
            float w = __expf(part_m[ml_idx] - gm);
            gl += l_sp * w;
            float4 v = *reinterpret_cast<const float4*>(part_o + ml_idx * HEAD_DIM + dim0);
            o0 += v.x * w; o1 += v.y * w; o2 += v.z * w; o3 += v.w * w;
        }
    }
    float inv = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    o0 *= inv; o1 *= inv; o2 *= inv; o3 *= inv;

    float amax = fmaxf(fmaxf(fabsf(o0), fabsf(o1)), fmaxf(fabsf(o2), fabsf(o3)));
    amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
    float d = amax / 127.0f;
    float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
    char4 q4;
    q4.x = (int8_t)max(-127, min(127, __float2int_rn(o0 * id)));
    q4.y = (int8_t)max(-127, min(127, __float2int_rn(o1 * id)));
    q4.z = (int8_t)max(-127, min(127, __float2int_rn(o2 * id)));
    q4.w = (int8_t)max(-127, min(127, __float2int_rn(o3 * id)));
    *reinterpret_cast<char4*>(xq + ((size_t)b * NUM_Q_HEADS + qh) * HEAD_DIM + dim0) = q4;
    if ((lane & 7) == 0) xd[((size_t)b * NUM_Q_HEADS + qh) * 4 + (lane >> 3)] = (_Float16)d;
}

__global__ void __launch_bounds__(256)
fa_prefill_gqa4_kernel(const float* __restrict__ q_rot,
                       const int8_t* __restrict__ k_q, const _Float16* __restrict__ k_d,
                       const int8_t* __restrict__ v_q, const _Float16* __restrict__ v_d,
                       const PrefillBatchControl* __restrict__ ctrl,
                       float* __restrict__ attn_out) {
    __shared__ _Float16 sK[PAGE_SIZE][HEAD_DIM];
    __shared__ _Float16 sV[PAGE_SIZE][HEAD_DIM];
    int kvh = blockIdx.x;
    int q_base = blockIdx.y * 8;
    int seq = blockIdx.z;
    if (seq >= ctrl->n_seqs) return;
    int q_len = ctrl->seq_q_len[seq];
    if (q_base >= q_len) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int dim0 = lane * 4;
    int blk = lane >> 3;

    int q_idx = q_base + wid;
    bool active = (q_idx < q_len);
    int q_tok = ctrl->seq_q_start[seq] + q_idx;
    int past = ctrl->seq_past_len[seq];
    int my_k_len = active ? (past + q_idx + 1) : 0;
    int max_k_len = past + min(q_len, q_base + 8);
    int n_pages = (max_k_len + PAGE_SIZE - 1) / PAGE_SIZE;

    float qv[GQA_GROUP][4], m[GQA_GROUP], l[GQA_GROUP], acc[GQA_GROUP][4];
    #pragma unroll
    for (int g = 0; g < GQA_GROUP; ++g) {
        m[g] = -FLT_MAX; l[g] = 0.0f;
        acc[g][0] = acc[g][1] = acc[g][2] = acc[g][3] = 0.0f;
        if (active) {
            int qh = kvh * GQA_GROUP + g;
            float4 q4 = *reinterpret_cast<const float4*>(q_rot + ((size_t)q_tok * NUM_Q_HEADS + qh) * HEAD_DIM + dim0);
            qv[g][0] = q4.x * ATTN_SCALE; qv[g][1] = q4.y * ATTN_SCALE;
            qv[g][2] = q4.z * ATTN_SCALE; qv[g][3] = q4.w * ATTN_SCALE;
        }
    }

    for (int pi = 0; pi < n_pages; ++pi) {
        int pg = ctrl->seq_page_table[seq][pi];
        size_t pg_base_q = ((size_t)pg * NUM_KV_HEADS + kvh) * PAGE_SIZE * HEAD_DIM;
        size_t pg_base_d = ((size_t)pg * NUM_KV_HEADS + kvh) * PAGE_SIZE * 4;
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            int off = wid * 2 + r;
            char4 k4 = *reinterpret_cast<const char4*>(k_q + pg_base_q + off * HEAD_DIM + dim0);
            float kd = (float)k_d[pg_base_d + off * 4 + blk];
            __half2 kh0 = __float22half2_rn(make_float2((float)k4.x * kd, (float)k4.y * kd));
            __half2 kh1 = __float22half2_rn(make_float2((float)k4.z * kd, (float)k4.w * kd));
            *reinterpret_cast<__half2*>(&sK[off][dim0 + 0]) = kh0;
            *reinterpret_cast<__half2*>(&sK[off][dim0 + 2]) = kh1;
            char4 v4 = *reinterpret_cast<const char4*>(v_q + pg_base_q + off * HEAD_DIM + dim0);
            float vd = (float)v_d[pg_base_d + off * 4 + blk];
            __half2 vh0 = __float22half2_rn(make_float2((float)v4.x * vd, (float)v4.y * vd));
            __half2 vh1 = __float22half2_rn(make_float2((float)v4.z * vd, (float)v4.w * vd));
            *reinterpret_cast<__half2*>(&sV[off][dim0 + 0]) = vh0;
            *reinterpret_cast<__half2*>(&sV[off][dim0 + 2]) = vh1;
        }
        __syncthreads();
        if (active) {
            int lim = min(PAGE_SIZE, my_k_len - pi * PAGE_SIZE);
            for (int off = 0; off < lim; ++off) {
                uint2 kp = *reinterpret_cast<const uint2*>(&sK[off][dim0]);
                uint2 vp = *reinterpret_cast<const uint2*>(&sV[off][dim0]);
                float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&kp.x));
                float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&kp.y));
                float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&vp.x));
                float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&vp.y));
                #pragma unroll
                for (int g = 0; g < GQA_GROUP; ++g) {
                    float sc = warp_sum(qv[g][0] * kf0.x + qv[g][1] * kf0.y + qv[g][2] * kf1.x + qv[g][3] * kf1.y);
                    float mnew = fmaxf(m[g], sc);
                    float alpha = __expf(m[g] - mnew);
                    float p = __expf(sc - mnew);
                    l[g] = l[g] * alpha + p;
                    acc[g][0] = acc[g][0] * alpha + p * vf0.x;
                    acc[g][1] = acc[g][1] * alpha + p * vf0.y;
                    acc[g][2] = acc[g][2] * alpha + p * vf1.x;
                    acc[g][3] = acc[g][3] * alpha + p * vf1.y;
                    m[g] = mnew;
                }
            }
        }
        __syncthreads();
    }
    if (active) {
        #pragma unroll
        for (int g = 0; g < GQA_GROUP; ++g) {
            int qh = kvh * GQA_GROUP + g;
            float inv = (l[g] > 0.0f) ? (1.0f / l[g]) : 0.0f;
            *reinterpret_cast<float4*>(attn_out + ((size_t)q_tok * NUM_Q_HEADS + qh) * HEAD_DIM + dim0) =
                make_float4(acc[g][0] * inv, acc[g][1] * inv, acc[g][2] * inv, acc[g][3] * inv);
        }
    }
}

// 8. Gather emit rows + Sampling + Signal Done
// ============================================================================
__global__ void __launch_bounds__(256)
gather_emit_kernel(const float* __restrict__ x, const PrefillBatchControl* __restrict__ ctrl,
                   float* __restrict__ x_emit, int n_emit) {
    int e = blockIdx.x;
    if (e >= n_emit) return;
    int seq = ctrl->emit_seq_idx[e];
    int tok = ctrl->seq_emit_tok[seq];
    const float* src = x + (size_t)tok * HIDDEN;
    float* dst = x_emit + (size_t)e * HIDDEN;
    for (int k = threadIdx.x; k < HIDDEN; k += 256) dst[k] = src[k];
}

static inline __device__ uint64_t xorshift64(uint64_t& s) {
    s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s;
}

static __device__ int32_t block_sample_row(const float* row, float temp, int top_k, float top_p,
                                           float rep_pen, const int32_t* rep_toks, int rep_len,
                                           uint64_t seed) {
    __shared__ float s_val[256];
    __shared__ int32_t s_idx[256];
    int tid = threadIdx.x;

    if (temp <= 0.0f) {
        float best_v = -FLT_MAX;
        int32_t best_i = 0;
        for (int i = tid; i < VOCAB; i += 256) {
            float v = row[i];
            if (rep_pen > 1.0f && rep_len > 0) {
                for (int r = 0; r < rep_len; ++r) {
                    if (rep_toks[r] == i) { v = v > 0 ? v / rep_pen : v * rep_pen; break; }
                }
            }
            if (v > best_v || (v == best_v && i < best_i)) { best_v = v; best_i = i; }
        }
        s_val[tid] = best_v; s_idx[tid] = best_i;
        __syncthreads();
        for (int off = 128; off > 0; off >>= 1) {
            if (tid < off) {
                float ov = s_val[tid + off]; int32_t oi = s_idx[tid + off];
                if (ov > s_val[tid] || (ov == s_val[tid] && oi < s_idx[tid])) {
                    s_val[tid] = ov; s_idx[tid] = oi;
                }
            }
            __syncthreads();
        }
        return s_idx[0];
    }

    // Stochastic: per-thread top-2 -> 512 candidates -> block top-K -> softmax -> top-p
    float b0v = -FLT_MAX, b1v = -FLT_MAX;
    int32_t b0i = 0, b1i = 0;
    for (int i = tid; i < VOCAB; i += 256) {
        float v = row[i];
        if (rep_pen > 1.0f && rep_len > 0) {
            for (int r = 0; r < rep_len; ++r) {
                if (rep_toks[r] == i) { v = v > 0 ? v / rep_pen : v * rep_pen; break; }
            }
        }
        if (v > b0v) { b1v = b0v; b1i = b0i; b0v = v; b0i = i; }
        else if (v > b1v) { b1v = v; b1i = i; }
    }
    __shared__ float c_val[512];
    __shared__ int32_t c_idx[512];
    c_val[tid] = b0v; c_idx[tid] = b0i;
    c_val[tid + 256] = b1v; c_idx[tid + 256] = b1i;
    __syncthreads();

    int32_t out_tok = 0;
    if (tid == 0) {
        int K = max(1, min(top_k > 0 ? top_k : 20, 64));
        float kv[64]; int32_t ki[64];
        for (int k = 0; k < K; ++k) {
            int best = 0; float bv = -FLT_MAX;
            for (int j = 0; j < 512; ++j) {
                if (c_val[j] > bv) { bv = c_val[j]; best = j; }
            }
            kv[k] = bv; ki[k] = c_idx[best];
            c_val[best] = -FLT_MAX;
        }
        float inv_t = 1.0f / temp;
        float mx = kv[0];
        float probs[64], sum = 0.0f;
        for (int k = 0; k < K; ++k) { probs[k] = expf((kv[k] - mx) * inv_t); sum += probs[k]; }
        float inv_s = 1.0f / sum;
        float cum = 0.0f; int keep = K;
        float pp = (top_p > 0.0f && top_p < 1.0f) ? top_p : 1.0f;
        for (int k = 0; k < K; ++k) {
            probs[k] *= inv_s;
            cum += probs[k];
            if (cum >= pp) { keep = k + 1; break; }
        }
        float norm = 0.0f;
        for (int k = 0; k < keep; ++k) norm += probs[k];
        uint64_t rng = seed ? seed : 0x9e3779b97f4a7c15ull;
        float u = float(xorshift64(rng) & 0xFFFFFFu) / float(1u << 24) * norm;
        float acc = 0.0f; out_tok = ki[0];
        for (int k = 0; k < keep; ++k) {
            acc += probs[k];
            if (u <= acc) { out_tok = ki[k]; break; }
        }
    }
    return out_tok;
}

__global__ void __launch_bounds__(1024)
sample_decode_greedy_vec_kernel(const float* __restrict__ logits, DecodeStepControl* __restrict__ ctrl) {
    __shared__ float s_val[32];
    __shared__ int32_t s_idx[32];
    int b = blockIdx.x;
    if (b >= ctrl->B_active) return;
    if (!ctrl->greedy_only || ctrl->repeat_penalty[b] > 1.0f) return;
    const float4* row4 = reinterpret_cast<const float4*>(logits + (size_t)b * VOCAB);
    int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    int n4 = VOCAB_PAD >> 2;
    float best_v = -FLT_MAX;
    int32_t best_i = 0;
    for (int i4 = tid; i4 < n4; i4 += 1024) {
        float4 v4 = row4[i4];
        int base = i4 << 2;
        float vs[4] = {v4.x, v4.y, v4.z, v4.w};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int idx = base + k;
            if (idx < VOCAB && (vs[k] > best_v || (vs[k] == best_v && idx < best_i))) {
                best_v = vs[k]; best_i = idx;
            }
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor(best_v, off, 32);
        int32_t oi = __shfl_xor(best_i, off, 32);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (lane == 0) { s_val[wid] = best_v; s_idx[wid] = best_i; }
    __syncthreads();
    if (wid == 0) {
        best_v = s_val[lane]; best_i = s_idx[lane];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor(best_v, off, 32);
            int32_t oi = __shfl_xor(best_i, off, 32);
            if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
        }
        if (lane == 0) ctrl->sampled_ids[b] = best_i;
    }
}

__global__ void __launch_bounds__(256)
sample_decode_kernel(const float* __restrict__ logits, DecodeStepControl* __restrict__ ctrl) {
    int b = blockIdx.x;
    if (b >= ctrl->B_active) return;
    if (ctrl->greedy_only && ctrl->repeat_penalty[b] <= 1.0f) return;
    const float* row = logits + (size_t)b * VOCAB;
    float temp = ctrl->greedy_only ? 0.0f : ctrl->temperature[b];
    int32_t tok = block_sample_row(row, temp, ctrl->top_k[b], ctrl->top_p[b],
                                   ctrl->repeat_penalty[b], ctrl->repeat_tokens[b],
                                   ctrl->repeat_len[b], ctrl->seed[b] ^ ((uint64_t)ctrl->step_id * 0x517cc1b727220a95ull));
    if (threadIdx.x == 0) ctrl->sampled_ids[b] = tok;
}

__global__ void __launch_bounds__(256)
sample_prefill_kernel(const float* __restrict__ logits, PrefillBatchControl* __restrict__ ctrl, int n_emit) {
    int e = blockIdx.x;
    if (e >= n_emit) return;
    int seq = ctrl->emit_seq_idx[e];
    const float* row = logits + (size_t)e * VOCAB;
    float temp = ctrl->greedy_only ? 0.0f : ctrl->temperature[seq];
    int32_t tok = block_sample_row(row, temp, ctrl->top_k[seq], ctrl->top_p[seq],
                                   1.0f, nullptr, 0, ctrl->seed[seq] ^ ((uint64_t)ctrl->step_id * 0x517cc1b727220a95ull));
    if (threadIdx.x == 0) ctrl->sampled_ids[seq] = tok;
}

__global__ void __launch_bounds__(32)
signal_done_decode_kernel(DecodeStepControl* ctrl) {
    if (threadIdx.x == 0) {
        uint32_t sid = ctrl->step_id;
        __threadfence_system();
        ctrl->done_flag = sid;
    }
}

__global__ void __launch_bounds__(32)
signal_done_prefill_kernel(PrefillBatchControl* ctrl) {
    if (threadIdx.x == 0) {
        uint32_t sid = ctrl->step_id;
        __threadfence_system();
        ctrl->done_flag = sid;
    }
}

// ============================================================================
// C++ Dispatch Wrappers
// ============================================================================
void launch_embed_lookup(const DevQ6_K_Tile16& embd, const int32_t* token_ids, float* out_x,
                         int N, hipStream_t stream) {
    embed_lookup_q6k_kernel<<<N, 64, 0, stream>>>(embd.ql, embd.qh, embd.sc, embd.d, token_ids, out_x, N);
}

void launch_rmsnorm_quant_q8_1(const float* x, const float* w,
                               int8_t* xq, _Float16* xd, _Float16* xs,
                               int N, int K, hipStream_t stream) {
    rmsnorm_quant_q8_1_kernel<<<N, 256, 0, stream>>>(x, w, xq, xd, xs, N, K);
}

void launch_rmsnorm_f16(const float* x, const float* w, _Float16* xh,
                        int N, int K, hipStream_t stream) {
    rmsnorm_f16_kernel<<<N, 256, 0, stream>>>(x, w, xh, N, K);
}

void launch_quant_q8_1(const float* x, int8_t* xq, _Float16* xd, _Float16* xs,
                       int N, int K, hipStream_t stream) {
    int total_blocks = N * (K / 32);
    quant_q8_1_rows_kernel<<<(total_blocks + 3) / 4, 128, 0, stream>>>(x, xq, xd, xs, total_blocks);
}

void launch_gemm_q8_0(const DevQ8_0_Tile16& W, const int8_t* xq, const _Float16* xd,
                      float* Y, int B, bool add_resid, hipStream_t stream) {
    int MT = W.Mp / 16;
    auto* Wq4 = reinterpret_cast<const uint4*>(W.qs);
    auto* Xq4 = reinterpret_cast<const uint4*>(xq);
    auto run_sd = [&]<int BT, int SK, bool AR>() {
        q8_0_tile16_sudot4_sk<BT, SK, AR><<<MT, SK * 32, 0, stream>>>(Wq4, W.d, Xq4, xd, Y, W.M, W.K, B);
    };
    auto run_wm = [&]<int SK, bool AR>() {
        q8_0_tile16_wmma_sk<SK, AR><<<MT, SK * 32, 0, stream>>>(Wq4, W.d, Xq4, xd, Y, W.M, W.K, B);
    };
    if (B <= 1)       { add_resid ? run_sd.template operator()<1, 4, true>() : run_sd.template operator()<1, 4, false>(); }
    else if (B <= 16) { add_resid ? run_wm.template operator()<8, true>() : run_wm.template operator()<8, false>(); }
    else if (B <= 64) {
        dim3 grid(MT, (B + 63) / 64);
        if (add_resid) q8_0_prefill_l1_wmma<4, 1, true><<<grid, 128, 0, stream>>>(Wq4, W.d, Xq4, xd, Y, W.M, W.K, B);
        else           q8_0_prefill_l1_wmma<4, 1, false><<<grid, 128, 0, stream>>>(Wq4, W.d, Xq4, xd, Y, W.M, W.K, B);
    }
    else {
        dim3 grid(MT, (B + 127) / 128);
        if (add_resid) q8_0_prefill_l1_wmma<4, 2, true><<<grid, 128, 0, stream>>>(Wq4, W.d, Xq4, xd, Y, W.M, W.K, B);
        else           q8_0_prefill_l1_wmma<4, 2, false><<<grid, 128, 0, stream>>>(Wq4, W.d, Xq4, xd, Y, W.M, W.K, B);
    }
}

void launch_gemm_q4_k_silu(const DevQ4_K_Tile16& Wg, const DevQ4_K_Tile16& Wu,
                           const int8_t* xq, const _Float16* xd, const _Float16* xs,
                           float* Y, int B, hipStream_t stream) {
    int MT = Wg.Mp / 16;
    auto* Wgq = reinterpret_cast<const uint4*>(Wg.qs);
    auto* Wuq = reinterpret_cast<const uint4*>(Wu.qs);
    auto* Xq4 = reinterpret_cast<const uint4*>(xq);
    if (B <= 16) {
        q4_k_tile16_silu_wmma_sk<8><<<MT, 256, 0, stream>>>(
            Wgq, Wg.scmn, Wg.dm, Wuq, Wu.scmn, Wu.dm, Xq4, xd, xs, Y, Wg.M, Wg.K, B);
    } else {
        dim3 grid((MT + 1) / 2, (B + 63) / 64);
        q4_k_silu_prefill_wmma<<<grid, 128, 0, stream>>>(
            Wgq, Wg.scmn, Wg.dm, Wuq, Wu.scmn, Wu.dm, Xq4, xd, xs, Y, Wg.M, Wg.K, B);
    }
}

void launch_gemm_q4_k_silu_f16_prefill(const DevQ4_K_Tile16& Wg, const DevQ4_K_Tile16& Wu,
                                       const _Float16* xh, float* Y, int B, hipStream_t stream) {
    int MT = Wg.Mp / 16;
    auto* Wgq = reinterpret_cast<const uint4*>(Wg.qs);
    auto* Wuq = reinterpret_cast<const uint4*>(Wu.qs);
    auto* Xh4 = reinterpret_cast<const uint4*>(xh);
    if (B <= 64) {
        dim3 grid(MT, (B + 63) / 64);
        q4_k_silu_prefill_f16_wmma<4, 1><<<grid, 128, 0, stream>>>(
            Wgq, Wg.scmn, Wg.dm, Wuq, Wu.scmn, Wu.dm, Xh4, Y, Wg.M, Wg.K, B);
    } else {
        dim3 grid(MT, (B + 127) / 128);
        q4_k_silu_prefill_f16_wmma<2, 4><<<grid, 64, 0, stream>>>(
            Wgq, Wg.scmn, Wg.dm, Wuq, Wu.scmn, Wu.dm, Xh4, Y, Wg.M, Wg.K, B);
    }
}

void launch_gemm_q6_k(const DevQ6_K_Tile16& W, const int8_t* xq, const _Float16* xd,
                      float* Y, int B, bool add_resid, hipStream_t stream) {
    int MT = W.Mp / 16;
    auto* Wql = reinterpret_cast<const uint4*>(W.ql);
    auto* Wqh = reinterpret_cast<const uint2*>(W.qh);
    auto* Xq4 = reinterpret_cast<const uint4*>(xq);
    auto run_sd = [&]<int BT, int SK, bool AR>() {
        q6_k_tile16_sudot4_sk<BT, SK, AR><<<MT, SK * 32, 0, stream>>>(
            Wql, Wqh, W.sc, W.d, Xq4, xd, Y, W.M, W.K, B);
    };
    auto run_wm = [&]<int SK, bool AR>() {
        q6_k_tile16_wmma_sk<SK, AR><<<MT, SK * 32, 0, stream>>>(
            Wql, Wqh, W.sc, W.d, Xq4, xd, Y, W.M, W.K, B);
    };
    if (B <= 1)       { add_resid ? run_sd.template operator()<1, 4, true>() : run_sd.template operator()<1, 4, false>(); }
    else if (B <= 2)  { add_resid ? run_sd.template operator()<2, 8, true>() : run_sd.template operator()<2, 8, false>(); }
    else if (B <= 4)  { add_resid ? run_sd.template operator()<4, 8, true>() : run_sd.template operator()<4, 8, false>(); }
    else if (B <= 16) { add_resid ? run_wm.template operator()<8, true>() : run_wm.template operator()<8, false>(); }
    else if (B <= 64) {
        dim3 grid((MT + 3) / 4, (B + 63) / 64);
        if (add_resid) q6_k_prefill_lds_bk<4, 2, 2, 2, true><<<grid, 256, 0, stream>>>(Wql, Wqh, W.sc, W.d, Xq4, xd, Y, W.M, W.K, B);
        else           q6_k_prefill_lds_bk<4, 2, 2, 2, false><<<grid, 256, 0, stream>>>(Wql, Wqh, W.sc, W.d, Xq4, xd, Y, W.M, W.K, B);
    }
    else {
        dim3 grid((MT + 1) / 2, (B + 127) / 128);
        if (add_resid) q6_k_prefill_lds_bk<2, 2, 4, 2, true><<<grid, 128, 0, stream>>>(Wql, Wqh, W.sc, W.d, Xq4, xd, Y, W.M, W.K, B);
        else           q6_k_prefill_lds_bk<2, 2, 4, 2, false><<<grid, 128, 0, stream>>>(Wql, Wqh, W.sc, W.d, Xq4, xd, Y, W.M, W.K, B);
    }
}

template<int BT, int WPB>
__global__ void __launch_bounds__(WPB * 32)
q6_k_lm_sudot4_wpb(const uint4* __restrict__ Wql, const uint2* __restrict__ Wqh,
                   const int8_t* __restrict__ Wsc, const _Float16* __restrict__ Wd,
                   const uint4* __restrict__ Xq4, const _Float16* __restrict__ Xd,
                   float* __restrict__ Y, int M, int K, int B) {
    int mt = blockIdx.x * WPB + (threadIdx.x >> 5);
    if (mt * 16 >= M) return;
    int lane = threadIdx.x & 31;
    int l16 = lane & 15;
    int half = lane >> 4;
    int nb = K >> 5;
    int nsb = K >> 8;
    int K16 = K >> 4;
    int row = mt * 16 + l16;
    float acc[BT];
    #pragma unroll
    for (int b = 0; b < BT; ++b) acc[b] = 0.0f;
    for (int sb = 0; sb < nsb; ++sb) {
        float d_sb = (float)Wd[(size_t)(mt * nsb + sb) * 16 + l16];
        for (int pair = 0; pair < 4; ++pair) {
            int blk = sb * 8 + pair * 2 + half;
            size_t idx = (size_t)(mt * nb + blk) * 16 + l16;
            uint4 ql = Wql[idx]; uint2 qh = Wqh[idx];
            float s0 = d_sb * (float)Wsc[idx * 2 + 0], s1 = d_sb * (float)Wsc[idx * 2 + 1];
            uint32_t w0 = unpack_q6_4(ql.x, qh.x), w1 = unpack_q6_4(ql.y, qh.y);
            uint32_t w2 = unpack_q6_4(ql.z, qh.x >> 2), w3 = unpack_q6_4(ql.w, qh.y >> 2);
            uint32_t w4 = unpack_q6_4(ql.x >> 4, qh.x >> 4), w5 = unpack_q6_4(ql.y >> 4, qh.y >> 4);
            uint32_t w6 = unpack_q6_4(ql.z >> 4, qh.x >> 6), w7 = unpack_q6_4(ql.w >> 4, qh.y >> 6);
            #pragma unroll
            for (int b = 0; b < BT; ++b) {
                if (b < B) {
                    uint4 xl = Xq4[(size_t)b * K16 + blk * 2 + 0], xh = Xq4[(size_t)b * K16 + blk * 2 + 1];
                    float xd = (float)Xd[(size_t)b * nb + blk];
                    int32_t d0 = 0, d1 = 0;
                    d0 = sdot4_i8(w0, xl.x, d0); d0 = sdot4_i8(w1, xl.y, d0); d0 = sdot4_i8(w2, xl.z, d0); d0 = sdot4_i8(w3, xl.w, d0);
                    d1 = sdot4_i8(w4, xh.x, d1); d1 = sdot4_i8(w5, xh.y, d1); d1 = sdot4_i8(w6, xh.z, d1); d1 = sdot4_i8(w7, xh.w, d1);
                    acc[b] += ((float)d0 * s0 + (float)d1 * s1) * xd;
                }
            }
        }
    }
    #pragma unroll
    for (int b = 0; b < BT; ++b) {
        float s = acc[b] + __shfl_xor(acc[b], 16, 32);
        if (half == 0 && b < B && row < M) Y[(size_t)b * M + row] = s;
    }
}

template<int WPB>
__global__ void __launch_bounds__(WPB * 32)
q6_k_lm_wmma_wpb(const uint4* __restrict__ Wql, const uint2* __restrict__ Wqh,
                 const int8_t* __restrict__ Wsc, const _Float16* __restrict__ Wd,
                 const uint4* __restrict__ Xq4, const _Float16* __restrict__ Xd,
                 float* __restrict__ Y, int M, int K, int B) {
    int mt = blockIdx.x * WPB + (threadIdx.x >> 5);
    if (mt * 16 >= M) return;
    int lane = threadIdx.x & 31;
    int l16 = lane & 15;
    int lhi = lane >> 4;
    int nb = K >> 5;
    int nsb = K >> 8;
    int K16 = K >> 4;
    v8f acc_f = {0,0,0,0,0,0,0,0};
    for (int sb = 0; sb < nsb; ++sb) {
        float d_sb = (float)Wd[(size_t)(mt * nsb + sb) * 16 + l16];
        for (int sub = 0; sub < 8; ++sub) {
            int blk = sb * 8 + sub;
            size_t idx = (size_t)(mt * nb + blk) * 16 + l16;
            uint4 ql = Wql[idx]; uint2 qh = Wqh[idx];
            float xd_v = (l16 < B) ? (float)Xd[(size_t)l16 * nb + blk] : 0.0f;
            {
                float s0_m = d_sb * (float)Wsc[idx * 2 + 0];
                v4i bf0 = {0,0,0,0};
                if (l16 < B) {
                    uint4 b0 = Xq4[(size_t)l16 * K16 + blk * 2 + 0];
                    bf0 = {(int)b0.x, (int)b0.y, (int)b0.z, (int)b0.w};
                }
                v4i af0 = {(int)unpack_q6_4(ql.x, qh.x), (int)unpack_q6_4(ql.y, qh.y),
                           (int)unpack_q6_4(ql.z, qh.x >> 2), (int)unpack_q6_4(ql.w, qh.y >> 2)};
                v8i c0 = {0,0,0,0,0,0,0,0};
                c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af0, true, bf0, c0, false);
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc_f[i] += ((float)c0[i] * xd_v) * __shfl(s0_m, lhi + 2 * i, 32);
            }
            {
                float s1_m = d_sb * (float)Wsc[idx * 2 + 1];
                v4i bf1 = {0,0,0,0};
                if (l16 < B) {
                    uint4 b1 = Xq4[(size_t)l16 * K16 + blk * 2 + 1];
                    bf1 = {(int)b1.x, (int)b1.y, (int)b1.z, (int)b1.w};
                }
                v4i af1 = {(int)unpack_q6_4(ql.x >> 4, qh.x >> 4), (int)unpack_q6_4(ql.y >> 4, qh.y >> 4),
                           (int)unpack_q6_4(ql.z >> 4, qh.x >> 6), (int)unpack_q6_4(ql.w >> 4, qh.y >> 6)};
                v8i c1 = {0,0,0,0,0,0,0,0};
                c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af1, true, bf1, c1, false);
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc_f[i] += ((float)c1[i] * xd_v) * __shfl(s1_m, lhi + 2 * i, 32);
            }
        }
    }
    if (l16 < B) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int row = mt * 16 + lhi + 2 * i;
            if (row < M) Y[(size_t)l16 * M + row] = acc_f[i];
        }
    }
}

void launch_gemm_q6_k_lm(const DevQ6_K_Tile16& W, const int8_t* xq, const _Float16* xd,
                         float* Y, int B, hipStream_t stream) {
    int MT = W.Mp / 16;
    auto* Wql = reinterpret_cast<const uint4*>(W.ql);
    auto* Wqh = reinterpret_cast<const uint2*>(W.qh);
    auto* Xq4 = reinterpret_cast<const uint4*>(xq);
    auto run_sd = [&]<int BT>() {
        q6_k_lm_sudot4_wpb<BT, 4><<<(MT + 3) / 4, 128, 0, stream>>>(Wql, Wqh, W.sc, W.d, Xq4, xd, Y, W.M, W.K, B);
    };
    if (B <= 1)       run_sd.template operator()<1>();
    else if (B <= 2)  run_sd.template operator()<2>();
    else if (B <= 4)  run_sd.template operator()<4>();
    else if (B <= 16) q6_k_tile16_wmma_sk<8, false><<<MT, 256, 0, stream>>>(Wql, Wqh, W.sc, W.d, Xq4, xd, Y, W.M, W.K, B);
    else {
        dim3 grid((MT + 3) / 4, (B + 63) / 64);
        q6_k_prefill_wmma<false><<<grid, 128, 0, stream>>>(Wql, Wqh, W.sc, W.d, Xq4, xd, Y, W.M, W.K, B);
    }
}

void launch_rope_qknorm_kv_decode(const float* qkv, const float* q_norm, const float* k_norm,
                                  const DecodeStepControl* ctrl, KvPool kv, int layer,
                                  float* q_out, int B_bucket, hipStream_t stream) {
    dim3 grid(NUM_Q_HEADS + 2 * NUM_KV_HEADS, B_bucket);
    rope_qknorm_kv_kernel<true><<<grid, 32, 0, stream>>>(
        qkv, q_norm, k_norm, ctrl, nullptr,
        kv.k_q + (size_t)layer * kv.q_layer_stride, kv.k_d + (size_t)layer * kv.d_layer_stride,
        kv.v_q + (size_t)layer * kv.q_layer_stride, kv.v_d + (size_t)layer * kv.d_layer_stride,
        q_out);
}

void launch_rope_qknorm_kv_prefill(const float* qkv, const float* q_norm, const float* k_norm,
                                   const PrefillBatchControl* ctrl, KvPool kv, int layer,
                                   float* q_out, int N, hipStream_t stream) {
    dim3 grid(NUM_Q_HEADS + 2 * NUM_KV_HEADS, N);
    rope_qknorm_kv_kernel<false><<<grid, 32, 0, stream>>>(
        qkv, q_norm, k_norm, nullptr, ctrl,
        kv.k_q + (size_t)layer * kv.q_layer_stride, kv.k_d + (size_t)layer * kv.d_layer_stride,
        kv.v_q + (size_t)layer * kv.q_layer_stride, kv.v_d + (size_t)layer * kv.d_layer_stride,
        q_out);
}

void launch_fa_decode(const float* q_rot, KvPool kv, int layer,
                      const DecodeStepControl* ctrl, ScratchArena& s,
                      int B_bucket, hipStream_t stream) {
    const int8_t* kq = kv.k_q + (size_t)layer * kv.q_layer_stride;
    const _Float16* kd = kv.k_d + (size_t)layer * kv.d_layer_stride;
    const int8_t* vq = kv.v_q + (size_t)layer * kv.q_layer_stride;
    const _Float16* vd = kv.v_d + (size_t)layer * kv.d_layer_stride;
    auto run_fa = [&]<int SP, int UNR>() {
        dim3 grid(NUM_KV_HEADS, B_bucket, SP);
        fa_decode_gqa4_splitkv_kernel<SP, UNR><<<grid, 32, 0, stream>>>(
            q_rot, kq, kd, vq, vd, ctrl, s.fa_part_o, s.fa_part_m, s.fa_part_l);
        dim3 grid_c(NUM_Q_HEADS, B_bucket);
        fa_decode_combine_quant_kernel<SP><<<grid_c, 32, 0, stream>>>(
            s.fa_part_o, s.fa_part_m, s.fa_part_l, ctrl, s.xq, s.xd);
    };
    if (B_bucket <= 1)      run_fa.template operator()<16, 4>();
    else if (B_bucket <= 4) run_fa.template operator()<8, 4>();
    else                    run_fa.template operator()<4, 2>();
}

void launch_fa_prefill(const float* q_rot, KvPool kv, int layer,
                       const PrefillBatchControl* ctrl, float* attn_out,
                       int n_seqs, int max_q_len, hipStream_t stream) {
    dim3 grid(NUM_KV_HEADS, (max_q_len + 7) / 8, n_seqs);
    fa_prefill_gqa4_kernel<<<grid, 256, 0, stream>>>(
        q_rot,
        kv.k_q + (size_t)layer * kv.q_layer_stride, kv.k_d + (size_t)layer * kv.d_layer_stride,
        kv.v_q + (size_t)layer * kv.q_layer_stride, kv.v_d + (size_t)layer * kv.d_layer_stride,
        ctrl, attn_out);
}

void launch_gather_emit(const float* x, const PrefillBatchControl* ctrl, float* x_emit,
                        int n_emit, hipStream_t stream) {
    gather_emit_kernel<<<n_emit, 256, 0, stream>>>(x, ctrl, x_emit, n_emit);
}

void launch_sample_decode(const float* logits, DecodeStepControl* ctrl,
                          int B_bucket, hipStream_t stream) {
    sample_decode_greedy_vec_kernel<<<B_bucket, 1024, 0, stream>>>(logits, ctrl);
    sample_decode_kernel<<<B_bucket, 256, 0, stream>>>(logits, ctrl);
    signal_done_decode_kernel<<<1, 32, 0, stream>>>(ctrl);
}

void launch_sample_prefill(const float* logits, PrefillBatchControl* ctrl,
                           int n_emit, hipStream_t stream) {
    if (n_emit > 0) sample_prefill_kernel<<<n_emit, 256, 0, stream>>>(logits, ctrl, n_emit);
    signal_done_prefill_kernel<<<1, 32, 0, stream>>>(ctrl);
}

void record_decode_step(const ModelWeights& w, KvPool kv, ScratchArena& s,
                        DecodeStepControl* d_ctrl, int B_bucket, hipStream_t stream) {
    launch_embed_lookup(w.tok_embd, d_ctrl->token_ids, s.x, B_bucket, stream);
    for (int l = 0; l < NUM_LAYERS; ++l) {
        const auto& lw = w.layers[l];
        launch_rmsnorm_quant_q8_1(s.x, lw.attn_norm, s.xq, s.xd, s.xs, B_bucket, HIDDEN, stream);
        launch_gemm_q8_0(lw.wqkv, s.xq, s.xd, s.qkv, B_bucket, false, stream);
        launch_rope_qknorm_kv_decode(s.qkv, lw.q_norm, lw.k_norm, d_ctrl, kv, l, s.q_rot, B_bucket, stream);
        launch_fa_decode(s.q_rot, kv, l, d_ctrl, s, B_bucket, stream);
        launch_gemm_q8_0(lw.wo, s.xq, s.xd, s.x, B_bucket, true, stream);
        launch_rmsnorm_quant_q8_1(s.x, lw.ffn_norm, s.xq, s.xd, s.xs, B_bucket, HIDDEN, stream);
        launch_gemm_q4_k_silu(lw.wgate, lw.wup, s.xq, s.xd, s.xs, s.ffn_mid, B_bucket, stream);
        launch_quant_q8_1(s.ffn_mid, s.xq, s.xd, s.xs, B_bucket, INTER, stream);
        launch_gemm_q6_k(lw.wdown, s.xq, s.xd, s.x, B_bucket, true, stream);
    }
    launch_rmsnorm_quant_q8_1(s.x, w.output_norm, s.xq, s.xd, s.xs, B_bucket, HIDDEN, stream);
    launch_gemm_q6_k_lm(w.tok_embd, s.xq, s.xd, s.logits, B_bucket, stream);
    launch_sample_decode(s.logits, d_ctrl, B_bucket, stream);
}

void run_prefill_batch(const ModelWeights& w, KvPool kv, ScratchArena& s,
                       PrefillBatchControl* d_ctrl, int N, int n_seqs, int max_q_len,
                       int n_emit, hipStream_t stream) {
    launch_embed_lookup(w.tok_embd, d_ctrl->token_ids, s.x, N, stream);
    for (int l = 0; l < NUM_LAYERS; ++l) {
        const auto& lw = w.layers[l];
        launch_rmsnorm_quant_q8_1(s.x, lw.attn_norm, s.xq, s.xd, s.xs, N, HIDDEN, stream);
        launch_gemm_q8_0(lw.wqkv, s.xq, s.xd, s.qkv, N, false, stream);
        launch_rope_qknorm_kv_prefill(s.qkv, lw.q_norm, lw.k_norm, d_ctrl, kv, l, s.q_rot, N, stream);
        launch_fa_prefill(s.q_rot, kv, l, d_ctrl, s.attn_out, n_seqs, max_q_len, stream);
        launch_quant_q8_1(s.attn_out, s.xq, s.xd, s.xs, N, HIDDEN, stream);
        launch_gemm_q8_0(lw.wo, s.xq, s.xd, s.x, N, true, stream);
        if (N > 16) {
            // s.logits (7.73 MB) is unused during all 32 layers of prefill; reuse as FP16 xh buffer (max 2.1 MB)!
            _Float16* xh = reinterpret_cast<_Float16*>(s.logits);
            launch_rmsnorm_f16(s.x, lw.ffn_norm, xh, N, HIDDEN, stream);
            launch_gemm_q4_k_silu_f16_prefill(lw.wgate, lw.wup, xh, s.ffn_mid, N, stream);
        } else {
            launch_rmsnorm_quant_q8_1(s.x, lw.ffn_norm, s.xq, s.xd, s.xs, N, HIDDEN, stream);
            launch_gemm_q4_k_silu(lw.wgate, lw.wup, s.xq, s.xd, s.xs, s.ffn_mid, N, stream);
        }
        launch_quant_q8_1(s.ffn_mid, s.xq, s.xd, s.xs, N, INTER, stream);
        launch_gemm_q6_k(lw.wdown, s.xq, s.xd, s.x, N, true, stream);
    }
    if (n_emit > 0) {
        launch_gather_emit(s.x, d_ctrl, s.x_emit, n_emit, stream);
        launch_rmsnorm_quant_q8_1(s.x_emit, w.output_norm, s.xq, s.xd, s.xs, n_emit, HIDDEN, stream);
        launch_gemm_q6_k_lm(w.tok_embd, s.xq, s.xd, s.logits, n_emit, stream);
    }
    launch_sample_prefill(s.logits, d_ctrl, n_emit, stream);
}

} // namespace hymt3
