#pragma once
#include <cstdint>

namespace hymt3 {

// Fixed Hy-MT3-1.8B (hunyuan_v1_dense) architecture constants
static constexpr int NUM_LAYERS = 32;
static constexpr int HIDDEN = 2048;
static constexpr int INTER = 6144;
static constexpr int NUM_Q_HEADS = 16;
static constexpr int NUM_KV_HEADS = 4;
static constexpr int HEAD_DIM = 128;
static constexpr int GQA_GROUP = NUM_Q_HEADS / NUM_KV_HEADS; // 4
static constexpr int QKV_DIM = (NUM_Q_HEADS + 2 * NUM_KV_HEADS) * HEAD_DIM; // 3072
static constexpr int VOCAB = 120818;
static constexpr int VOCAB_PAD = ((VOCAB + 15) / 16) * 16; // 120832
static constexpr float RMS_EPS = 1e-5f;
static constexpr float ROPE_BASE = 11158840.0f; // NTK-scaled base from GGUF
static constexpr float ATTN_SCALE = 0.08838834764831843f; // 1 / sqrt(128)

// Runtime capacity constants (sized for Hy-MT3 short-sequence translation)
static constexpr int PAGE_SIZE = 16;
static constexpr int NUM_PAGES = 2048; // 32,768 KV token slots (~1.14 GB Q8_0)
static constexpr int MAX_BATCH = 16;
static constexpr int MAX_SEQ = 4096;
static constexpr int MAX_PAGES_PER_SEQ = MAX_SEQ / PAGE_SIZE; // 256
static constexpr int MAX_UBATCH = 512;
static constexpr int MAX_PREFILL_SEQS = 16;
static constexpr int FA_DECODE_SPLITS = 16;
static constexpr int FA_SHARED_SPLITS = 0;
static constexpr int FA_TOTAL_SPLITS = FA_DECODE_SPLITS;
static constexpr int MAX_REPEAT_WINDOW = 64;

// Token IDs
static constexpr int32_t TOK_BOS = 120000;
static constexpr int32_t TOK_EOS_ALT = 120001;
static constexpr int32_t TOK_EOT = 120008;
static constexpr int32_t TOK_EOS = 120020;

// Decode batch buckets for static hipGraph capture
static constexpr int kDecodeBuckets[] = {1, 2, 4, 8, 12, 16};
static constexpr int NUM_DECODE_BUCKETS = 6;

// Host-mapped coherent UMA control block read indirectly by static decode hipGraphs
struct alignas(64) DecodeStepControl {
    int32_t B_active;
    int32_t greedy_only;
    uint32_t step_id;
    int32_t shared_prefix_pages;
    uint32_t shared_mask;
    int32_t shared_leader;
    uint32_t lm_fallback_mask;
    float hot_tau_abs;
    float hot_tau_margin;
    int32_t _pad0;
    int32_t token_ids[MAX_BATCH];
    int32_t pos[MAX_BATCH];
    int32_t seq_lens[MAX_BATCH]; // pos[b] + 1
    int32_t page_table[MAX_BATCH][MAX_PAGES_PER_SEQ];
    float temperature[MAX_BATCH];
    int32_t top_k[MAX_BATCH];
    float top_p[MAX_BATCH];
    float repeat_penalty[MAX_BATCH];
    int32_t repeat_len[MAX_BATCH];
    int32_t repeat_tokens[MAX_BATCH][MAX_REPEAT_WINDOW];
    uint64_t seed[MAX_BATCH];
    int32_t sampled_ids[MAX_BATCH];
    volatile uint32_t done_flag;
};

// Host-mapped coherent UMA control block for batched/chunked prefill
struct alignas(64) PrefillBatchControl {
    int32_t n_tokens;
    int32_t n_seqs;
    int32_t n_emit;
    int32_t greedy_only;
    int32_t token_ids[MAX_UBATCH];
    int32_t pos[MAX_UBATCH];
    int32_t dst_page[MAX_UBATCH];
    int32_t dst_off[MAX_UBATCH];
    int32_t tok_seq_idx[MAX_UBATCH]; // which seq (0..n_seqs-1) owns token n
    int32_t seq_q_start[MAX_PREFILL_SEQS];
    int32_t seq_q_len[MAX_PREFILL_SEQS];
    int32_t seq_past_len[MAX_PREFILL_SEQS];
    int32_t seq_emit_tok[MAX_PREFILL_SEQS]; // token idx in [0..n_tokens-1] or -1
    int32_t emit_seq_idx[MAX_PREFILL_SEQS]; // maps emit slot e -> seq idx s
    int32_t seq_page_table[MAX_PREFILL_SEQS][MAX_PAGES_PER_SEQ];
    float temperature[MAX_PREFILL_SEQS];
    int32_t top_k[MAX_PREFILL_SEQS];
    float top_p[MAX_PREFILL_SEQS];
    uint64_t seed[MAX_PREFILL_SEQS];
    int32_t sampled_ids[MAX_PREFILL_SEQS];
    uint32_t step_id;
    volatile uint32_t done_flag;
};

} // namespace hymt3
