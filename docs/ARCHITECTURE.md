# `hymt3-rt` Technical Architecture

`hymt3-rt` is a zero-dependency C++20/HIP inference runtime tailored specifically for `tencent/Hy-MT3-1.8B` (`Q4_K_M` GGUF) on **AMD Ryzen AI 9 HX 370 / Radeon 890M (`gfx1150`, RDNA 3.5, 16 CU, Wave32, 2 MB L2, LPDDR5X UMA)**. It links directly against the HIP runtime with zero `llama.cpp` or `ggml` dependencies, producing a single `~550 KB` binary.

## Model & Hardware Match

- **Model (`tencent/Hy-MT3-1.8B`, `hunyuan_v1_dense`)**: 32 dense layers, `hidden_size = 2048`, `intermediate_size = 6144`, GQA `16Q / 4KV` (`head_dim = 128`), non-commutative `NEOX` RoPE followed by QK-RMSNorm (`ROPE -> RMSNorm -> MUL(w)`), tied `Q6_K` embeddings / LM head over the full `120,818`-token vocabulary (102 languages).
- **Target Silicon (`gfx1150`, Radeon 890M iGPU)**: 16 RDNA 3.5 CUs (8 WGPs, Wave32), `16x16x16` `wmma_i32_16x16x16_iu8_w32` and `f16` WMMA instructions, 2 MB shared L2 cache, LPDDR5X unified memory (~95–110 GB/s effective bandwidth).

## Core Design

1. **Offline Lossless Tile-16 Weight Repack & Binary Cache (`src/model.hpp`, `src/gguf.hpp`)**
   - Loads standard `Q4_K_M` GGUF weights (`Q8_0` QKV/O, `Q4_K` Gate/Up, `Q6_K` Down/Embedding/LM Head) and repacks every matrix once into a contiguous SoA Tile-16 layout (`[M/16, K/blk, 16 rows]`) aligned for Wave32 coalesced loads and WMMA fragments.
   - Persists the repacked slab to `--cache <file>` (`HYMT3T16` header + source GGUF size check) so subsequent cold starts finish in `< 1 s`.
   - `Q6_K` unpacking uses SWAR bit manipulation (`unpack_q6_4`) to eliminate per-element scalar bitshifts.

2. **Static Indirect `hipGraph` Decode Buckets & Split-K WMMA GEMMs (`src/kernels.hip`)**
   - Pre-captures 6 static HIP Graphs at startup for decode batch buckets `B in {1, 2, 4, 8, 12, 16}` reading per-step token IDs, page tables, sequence lengths, and sampling params from a host-mapped coherent `DecodeStepControl` struct — eliminating ~320 per-step host kernel launches.
   - Block-interleaved `Split-K = 8` WMMA decode micro-kernels keep all 16 CUs saturated on skinny matrices (`M <= 16`) while keeping VGPR pressure low (`Q8_0 QKV` 79–89.5 GB/s, `Q4_K SiLU` 84.6–88.5 GB/s, `Q6_K Down` 70.7–89.6 GB/s, `Q6_K LM120K` 77.5–96.2 GB/s).
   - Fused `Gate + Up + SiLU` for FFN and fused `Residual Add + RMSNorm + Q8_1 Quant` keep intermediates inside registers/L2 rather than spilling to LPDDR5X.
- Fused `Gate + Up + SiLU` for FFN, GEMM epilogue residual addition (`add_resid`), and fused `RMSNorm + Q8_1 Quant` keep intermediates inside registers/L2 rather than spilling to LPDDR5X.

3. **Prefill GEMMs & Vectorized FlashAttention (`src/kernels.hip`)**
   - `Q4_K SiLU` prefill (`N > 16`) uses `f16` WMMA (`q4_k_silu_prefill_f16_wmma<4, 1>` for `17..64` tokens and `<2, 4>` above `64`) with exact `(1024 + q) - 1024` `half2` unpacking and `rmsnorm_f16` reusing the idle `s.logits` scratch slice.
   - `Q8_0` prefill uses zero-LDS L1-broadcast WMMA (`q8_0_prefill_l1_wmma`); `Q6_K` prefill uses `BK=2`-staged LDS WMMA (`q6_k_prefill_lds_bk`).
   - `rope_qknorm_kv_kernel` fuses exact `NEOX` RoPE -> QK-RMSNorm -> weight multiply -> paged `Q8_0` KV cache store in a single kernel.
   - `fa_decode_gqa4_splitkv_kernel<SPLITS, UNR>` adapts split factor and unroll depth per batch bucket (`<16, 4>` at `B=1`, `<8, 4>` at `B<=4`, `<4, 2>` at `B>4`), followed by fused `fa_decode_combine_quant_kernel` to skip 32 separate `quant_q8_1` launches per decode step.
   - `sample_decode_greedy_vec_kernel` runs a 1024-thread `float4` argmax (~10 us); stochastic GPU sampling runs on 256 threads (keeping top-2 candidates per thread = 512 total) with temperature, top-k (`<= 64`), top-p, and repeat penalty.

4. **Paged Radix KV Cache & Bounded Fair Lookahead Scheduler (`src/radix_cache.hpp`, `src/engine.hpp`)**
   - 16-token ref-counted paged prefix tree (`2048` pages = `32,768` `Q8_0` KV slots, `1140.9 MB`, `MAX_SEQ = 4096`, LRU leaf eviction) with OOM-safe page reservation and cooperative client cancellation.
   - **Uncached-page coalescing** holds back sibling requests sharing an uncached first missing page until the leader commits it, boosting shared-system-prompt cache hit rates on real browser translation bursts to `78–86%`.
   - **Bounded Fair Lookahead Prefill (`ahead_fair`)**: Keeps decode batch width at `MAX_BATCH = 16`; when `max_batch_ == 16` and `active.size() == 16`, admits up to `LOOKAHEAD_SLOTS = 8` extra FIFO requests (total up to `24` active slots, bounded by `MAX_PREFILL_SEQS = 16`, `LOOKAHEAD_MAX_TOKENS = 512`, conservative KV page accounting, and requiring at least `2` combined pending/selected prefill sequences so a lone queued request behind 16 active decoders does not trigger an unbatched prefill). A `decode_due` fairness guard ensures existing decode batches always advance between lookahead prefill rounds, preventing starvation even under continuous 1-token bursts.

5. **Zero-Dependency OpenAI-Compatible HTTP Server (`src/server.cpp`)**
   - Single-binary POSIX socket server supporting `/v1/chat/completions` (non-streaming and SSE streaming with complete-UTF-8 carry buffering, `usage`, and `timings`), `/v1/models`, `/health`, and Prometheus `/metrics` (including `hymt3_rt_prefill_seconds_total`, `hymt3_rt_decode_seconds_total`, `hymt3_rt_radix_pages_pinned`, `hymt3_rt_max_batch`).
   - Handles `Expect: 100-continue`, `Transfer-Encoding: chunked`, CORS `OPTIONS`, `HEAD`, `max_completion_tokens`, OpenAI content-part arrays, and mid-stream client disconnect cleanup.

## Verified Benchmarks (AMD Ryzen AI 9 HX 370 / Radeon 890M `gfx1150`)

### vs. `llama.cpp` (Cold 32-Request Webpage Translation Replay, Greedy, Full 120K Vocab)

| Engine | Concurrency | QPS | Wall (s) | Output Tok/s | Prefix Cache Hit |
| --- | --- | ---: | ---: | ---: | ---: |
| `llama.cpp` HIP (`vec-wide`) | `C=4` FIFO | 0.74–0.76 | 42.3–43.2 | — | 48.7% |
| `llama.cpp` Vulkan stock | `C=4` FIFO | 0.98–0.99 | 32.2 | — | 48.7% |
| `llama.cpp` Vulkan `dot2` | `C=4` FIFO | 1.00–1.02 | 31.5 | — | 48.7% |
| **`hymt3-rt`** | **`C=4` FIFO** | **1.17** | **27.4** | **177** | **58.1%** |
| `llama.cpp` Vulkan stock | `C=16` FIFO | 1.45–1.47 | 21.8–22.1 | — | 43.7% |
| `llama.cpp` Vulkan `dot2` | `C=16` FIFO | 1.52–1.53 | 20.9–21.0 | — | 43.7% |
| **`hymt3-rt`** | **`C=16` FIFO** | **2.23–2.25** | **14.2–14.4** | **338–342** | **58.1%** |

- Single-stream (`B=1`) decode: **`63.3 tok/s`** vs. `llama.cpp` Vulkan `dot2` **`43.2 tok/s`** (`+46.5%`); prefill **`1,942 tok/s`**.

### Burst Concurrency & Bounded Fair Lookahead (`ahead_fair`, 659-Request Real-World Immersive Translate Replay)

| Scheduler / Concurrency | QPS | p95 Latency (s) | Prefill Time (s) | Decode Time (s) |
| --- | ---: | ---: | ---: | ---: |
| `C=24` FIFO (baseline, 16 slots) | 7.705 | 4.961 | 31.20 | 54.30 |
| **`C=24` FIFO (`ahead_fair`, 16 decode + 8 lookahead)** | **8.508 (+10.4%)** | **4.483 (-9.6%)** | **23.17 (-25.7%)** | **54.27** |

- On a separate 32-request `C=4` regression check, `ahead_fair` preserves low-concurrency behavior (`3.050 -> 3.057 QPS`).
- On a separate 3-day continuous live run (~950 webpage translation requests from Immersive Translate): 100% HTTP 200, 0 errors, 0 restarts, 0 graph recaptures, 0 leaked KV pages, and `78–86%` prefix cache hit rate.

## Negative Empirical Results (Tried & Intentionally Excluded)

- **Explicit Cascade Shared-Prefix Attention Kernel**: Hardware L2 broadcast of the ~261 KB shared prefix at `SPLITS=4` beat a custom shared-prefix register kernel by `24–25%` with zero extra kernel launch.
- **Two-Tier Hot-Vocab LM Head Speculation**: Zero-false-accept gating accepted only `34.8%` (`HOT_8192`) to `52.0%` (`HOT_16384`) on disjoint validation prompts, causing fallback on `>92%` of `B=4` and `>99%` of `B>=9` steps. Kept exact full 120,818-vocab LM head.
- **Unicode Script Vocab Pruning**: `93.7%` of Hy-MT3's vocabulary is already CJK + ASCII (`94.2%` with Greek/symbols), leaving `<6%` prunable tokens.
- **Wider Decode Buckets (`B = 24/32/48/64`)**: Increased decode latency due to LPDDR5X saturation and tail drag; keeping decode at `16` and using bounded lookahead prefill (`+8` slots) delivered higher QPS and lower p95.
