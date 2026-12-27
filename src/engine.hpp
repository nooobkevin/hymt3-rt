#pragma once
#include <hip/hip_runtime.h>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>
#include <immintrin.h>
#include "config.hpp"
#include "gguf.hpp"
#include "tokenizer.hpp"
#include "kernels.hpp"
#include "model.hpp"
#include "radix_cache.hpp"

namespace hymt3 {

struct GenRequest {
    std::vector<int32_t> prompt_ids;
    int max_tokens = 256;
    bool ignore_eos = false;
    float temperature = 0.0f;
    int top_k = 20;
    float top_p = 0.8f;
    float repeat_penalty = 1.0f;
    uint64_t seed = 42;
    std::vector<std::string> stop_strings;
    std::atomic<bool> cancelled{false};

    // Completion callback called from engine thread for every generated token
    std::function<void(int32_t tok, bool done, const char* finish_reason)> on_token;
    // Metrics filled before final callback
    int prompt_tokens = 0;
    int cached_tokens = 0;
    int completion_tokens = 0;
    double prompt_ms = 0.0;
    double decode_ms = 0.0;
};

struct EngineStats {
    std::atomic<uint64_t> prompt_tokens_total{0};
    std::atomic<uint64_t> prompt_tokens_cached_total{0};
    std::atomic<uint64_t> tokens_predicted_total{0};
    std::atomic<uint64_t> decode_steps{0};
    std::atomic<uint64_t> prefill_steps{0};
    std::atomic<uint64_t> prefill_us{0};
    std::atomic<uint64_t> decode_us{0};
    std::atomic<uint64_t> graph_launches{0};
    std::atomic<uint64_t> graph_recaptures{0};
    std::atomic<uint64_t> requests_completed{0};
    std::atomic<uint64_t> requests_cancelled{0};
    std::atomic<int> radix_pages_cached{0};
    std::atomic<int> radix_pages_free{0};
    std::atomic<int> radix_pages_pinned{0};
};

class Engine {
public:
    Engine(const std::string& gguf_path, const std::string& cache_path, int max_batch = MAX_BATCH, bool sched_lpt = false)
        : gguf_(gguf_path), tokenizer_(gguf_), max_batch_(std::min(max_batch, MAX_BATCH)), sched_lpt_(sched_lpt) {
        weights_ = load_model_weights(gguf_, gguf_path, cache_path);
        kv_ = alloc_kv_pool();
        scratch_ = alloc_scratch_arena();
        HY_HIP(hipStreamCreate(&stream_));
        HY_HIP(hipHostMalloc(&h_dc_, sizeof(DecodeStepControl), hipHostMallocMapped | hipHostMallocCoherent));
        HY_HIP(hipHostGetDevicePointer((void**)&d_dc_, h_dc_, 0));
        HY_HIP(hipHostMalloc(&h_pc_, sizeof(PrefillBatchControl), hipHostMallocMapped | hipHostMallocCoherent));
        HY_HIP(hipHostGetDevicePointer((void**)&d_pc_, h_pc_, 0));
        memset(h_dc_, 0, sizeof(*h_dc_));
        memset(h_pc_, 0, sizeof(*h_pc_));

        // Pre-capture static indirect-param hipGraph for every decode batch bucket!
        fprintf(stderr, "[hymt3-rt] capturing %d static decode hipGraphs (buckets 1..16)...\n", NUM_DECODE_BUCKETS);
        for (int i = 0; i < NUM_DECODE_BUCKETS; ++i) {
            int b = kDecodeBuckets[i];
            hipGraph_t gr;
            HY_HIP(hipStreamBeginCapture(stream_, hipStreamCaptureModeGlobal));
            record_decode_step(weights_, kv_, scratch_, d_dc_, b, stream_);
            HY_HIP(hipStreamEndCapture(stream_, &gr));
            HY_HIP(hipGraphInstantiate(&decode_graphs_[i], gr, nullptr, nullptr, 0));
            HY_HIP(hipGraphDestroy(gr));
        }
        fprintf(stderr, "[hymt3-rt] all static decode hipGraphs captured. Engine ready.\n");
        worker_ = std::thread([this] { run_loop(); });
    }

    ~Engine() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        if (worker_.joinable()) worker_.join();
        for (int i = 0; i < NUM_DECODE_BUCKETS; ++i) {
            if (decode_graphs_[i]) HY_HIP(hipGraphExecDestroy(decode_graphs_[i]));
        }
        HY_HIP(hipHostFree(h_dc_));
        HY_HIP(hipHostFree(h_pc_));
        HY_HIP(hipStreamDestroy(stream_));
        free_scratch_arena(scratch_);
        free_kv_pool(kv_);
        free_model_weights(weights_);
    }

    const Tokenizer& tokenizer() const { return tokenizer_; }
    const EngineStats& stats() const { return stats_; }
    int max_batch() const { return max_batch_; }

    void submit(std::shared_ptr<GenRequest> req) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            waiting_.push_back(std::move(req));
        }
        cv_.notify_one();
    }

private:
    struct Slot {
        std::shared_ptr<GenRequest> req;
        std::vector<int32_t> pages;      // allocated/pinned KV pages
        std::vector<int32_t> all_toks;   // prompt + generated tokens
        std::vector<int32_t> gen_toks;
        int prefill_pos = 0;             // how many prompt tokens already in KV
        int32_t pending_tok = 0;         // last generated token (feed to next decode step)
        std::chrono::steady_clock::time_point t_prefill_start{};
        std::chrono::steady_clock::time_point t_decode_start{};
        bool prefill_done = false;
        int cached_tokens = 0;
        std::string accum_text;
    };

    GgufFile gguf_;
    Tokenizer tokenizer_;
    int max_batch_;
    bool sched_lpt_;
    ModelWeights weights_{};
    KvPool kv_{};
    ScratchArena scratch_{};
    hipStream_t stream_{};
    DecodeStepControl *h_dc_ = nullptr, *d_dc_ = nullptr;
    PrefillBatchControl *h_pc_ = nullptr, *d_pc_ = nullptr;
    hipGraphExec_t decode_graphs_[NUM_DECODE_BUCKETS]{};
    RadixCache radix_{NUM_PAGES};
    EngineStats stats_;

    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::shared_ptr<GenRequest>> waiting_;
    bool stop_ = false;
    std::thread worker_;
    uint32_t seq_id_ = 1;
    static constexpr int LOOKAHEAD_SLOTS = 8;
    static constexpr int LOOKAHEAD_MAX_TOKENS = MAX_UBATCH;

    static uint64_t prefix_sig(const std::vector<int32_t>& toks) {
        int n = std::min((int)toks.size(), PAGE_SIZE);
        uint64_t h = 14695981039346656037ull;
        for (int i = 0; i < n; ++i) { h ^= (uint32_t)toks[i]; h *= 1099511628211ull; }
        return h;
    }

    static uint64_t page_sig(const std::vector<int32_t>& toks, int page_idx) {
        int start = page_idx * PAGE_SIZE;
        if (start + PAGE_SIZE > (int)toks.size()) return 0;
        uint64_t h = 14695981039346656037ull ^ (uint64_t)(uint32_t)page_idx * 0x9e3779b97f4a7c15ull;
        for (int i = 0; i < PAGE_SIZE; ++i) { h ^= (uint32_t)toks[start + i]; h *= 1099511628211ull; }
        return h;
    }

    static int pick_bucket_idx(int B) {
        for (int i = 0; i < NUM_DECODE_BUCKETS; ++i) {
            if (kDecodeBuckets[i] >= B) return i;
        }
        return NUM_DECODE_BUCKETS - 1;
    }

    static int max_slot_pages(const GenRequest& req) {
        int total_toks = std::min(MAX_SEQ, (int)req.prompt_ids.size() + std::max(1, req.max_tokens));
        return (total_toks + PAGE_SIZE - 1) / PAGE_SIZE;
    }

    bool ensure_page(Slot& sl, int page_idx) {
        if (page_idx < 0 || page_idx >= MAX_PAGES_PER_SEQ) return false;
        while ((int)sl.pages.size() <= page_idx) {
            int32_t pg = radix_.try_alloc_page();
            if (pg < 0) return false;
            sl.pages.push_back(pg);
        }
        return true;
    }

    void commit_full_pages(Slot& sl, int valid_toks) {
        int full = valid_toks / PAGE_SIZE;
        for (int p = 0; p < full; ++p) {
            int32_t parent = (p == 0) ? -1 : sl.pages[p - 1];
            radix_.insert_page(sl.pages[p], parent, &sl.all_toks[(size_t)p * PAGE_SIZE]);
        }
    }

    bool check_stop_str(const Slot& sl) {
        if (sl.req->stop_strings.empty()) return false;
        for (const auto& st : sl.req->stop_strings) {
            if (!st.empty() && sl.accum_text.size() >= st.size() &&
                sl.accum_text.compare(sl.accum_text.size() - st.size(), st.size(), st) == 0) {
                return true;
            }
        }
        return false;
    }

    void finish_slot(Slot& sl, int32_t tok, const char* reason, bool emit_tok) {
        auto now = std::chrono::steady_clock::now();
        sl.req->prompt_tokens = (int)sl.req->prompt_ids.size();
        sl.req->cached_tokens = sl.cached_tokens;
        sl.req->completion_tokens = (int)sl.gen_toks.size();
        if (sl.prefill_done) {
            sl.req->decode_ms = std::chrono::duration<double, std::milli>(now - sl.t_decode_start).count();
        }
        int valid_kv = sl.prefill_done ? ((int)sl.all_toks.size() - 1) : sl.prefill_pos;
        valid_kv = std::min(valid_kv, (int)sl.pages.size() * PAGE_SIZE);
        commit_full_pages(sl, valid_kv);
        radix_.release_pages(sl.pages);
        stats_.requests_completed.fetch_add(1, std::memory_order_relaxed);
        stats_.tokens_predicted_total.fetch_add(sl.gen_toks.size(), std::memory_order_relaxed);
        if (reason && std::strcmp(reason, "cancelled") == 0) {
            stats_.requests_cancelled.fetch_add(1, std::memory_order_relaxed);
        }
        stats_.radix_pages_cached.store(radix_.num_cached(), std::memory_order_relaxed);
        stats_.radix_pages_free.store(radix_.num_free(), std::memory_order_relaxed);
        stats_.radix_pages_pinned.store(radix_.num_pinned(), std::memory_order_relaxed);
        if (emit_tok && sl.req->on_token) sl.req->on_token(tok, true, reason);
        else if (sl.req->on_token) sl.req->on_token(-1, true, reason);
    }

    // Try admitting waiting requests up to max_batch_, using cold-start prefix coalescing!
    // When multiple waiting requests share an uncached first-page prefix, only admit ONE leader
    // for that prefix so siblings hit RadixCache immediately on the next iteration!
    void admit_waiting(std::vector<Slot>& active) {
        std::unordered_set<uint64_t> uncached_page_sigs;
        int reserved_extra = 0;
        int pending_seqs = 0;
        int pending_toks = 0;
        for (const auto& sl : active) {
            reserved_extra += std::max(0, max_slot_pages(*sl.req) - (int)sl.pages.size());
            if (!sl.prefill_done) {
                ++pending_seqs;
                pending_toks += std::max(0, (int)sl.req->prompt_ids.size() - sl.prefill_pos);
                uint64_t s = page_sig(sl.req->prompt_ids, sl.prefill_pos / PAGE_SIZE);
                if (s) uncached_page_sigs.insert(s);
            }
        }
        auto admit_slot = [&](std::shared_ptr<GenRequest> req) {
            int hit_pages = radix_.peek_match_pages(req->prompt_ids);
            uint64_t sig = page_sig(req->prompt_ids, hit_pages);
            if (sig) {
                uncached_page_sigs.insert(sig);
            }
            Slot sl;
            sl.req = std::move(req);
            sl.all_toks = sl.req->prompt_ids;
            auto match = radix_.match_and_pin(sl.req->prompt_ids);
            sl.pages = std::move(match.pages);
            sl.prefill_pos = match.matched_tokens;
            sl.cached_tokens = match.matched_tokens;
            sl.t_prefill_start = std::chrono::steady_clock::now();
            stats_.prompt_tokens_total.fetch_add(sl.req->prompt_ids.size(), std::memory_order_relaxed);
            stats_.prompt_tokens_cached_total.fetch_add(sl.cached_tokens, std::memory_order_relaxed);
            reserved_extra += std::max(0, max_slot_pages(*sl.req) - (int)sl.pages.size());
            ++pending_seqs;
            pending_toks += std::max(0, (int)sl.req->prompt_ids.size() - sl.prefill_pos);
            active.push_back(std::move(sl));
            stats_.radix_pages_pinned.store(radix_.num_pinned(), std::memory_order_relaxed);
        };
        std::lock_guard<std::mutex> lk(mu_);
        for (auto it = waiting_.begin(); it != waiting_.end(); ) {
            if ((*it)->cancelled.load(std::memory_order_relaxed)) {
                auto req = std::move(*it);
                it = waiting_.erase(it);
                stats_.requests_cancelled.fetch_add(1, std::memory_order_relaxed);
                if (req->on_token) req->on_token(-1, true, "cancelled");
            } else {
                ++it;
            }
        }
        while (!waiting_.empty() && (int)active.size() < max_batch_) {
            auto best_it = waiting_.end();
            size_t best_len = 0;
            int safe_avail = (NUM_PAGES - radix_.num_pinned()) - reserved_extra;
            for (auto it = waiting_.begin(); it != waiting_.end(); ++it) {
                auto& req = *it;
                auto pm = radix_.peek_match_info(req->prompt_ids);
                int max_pg = max_slot_pages(*req);
                int need_pages = std::max(0, max_pg - pm.hit_pages) + pm.unpinned_hit_pages;
                if (!active.empty() && safe_avail < need_pages) continue;
                uint64_t sig = page_sig(req->prompt_ids, pm.hit_pages);
                if (sig && uncached_page_sigs.count(sig)) continue;
                if (!sched_lpt_) { best_it = it; break; }
                if (best_it == waiting_.end() || req->prompt_ids.size() > best_len) {
                    best_it = it;
                    best_len = req->prompt_ids.size();
                }
            }
            if (best_it == waiting_.end()) break;
            auto req = std::move(*best_it);
            waiting_.erase(best_it);
            admit_slot(std::move(req));
        }
        if (max_batch_ == MAX_BATCH && (int)active.size() == max_batch_ && !waiting_.empty()) {
            int max_extra = std::min(LOOKAHEAD_SLOTS, MAX_PREFILL_SEQS - pending_seqs);
            int tok_budget = LOOKAHEAD_MAX_TOKENS - pending_toks;
            if (max_extra > 0 && tok_budget > 0) {
                int proj_avail = (NUM_PAGES - radix_.num_pinned()) - reserved_extra;
                int extra_toks = 0;
                std::unordered_set<uint64_t> extra_sigs;
                std::vector<size_t> picked;
                for (size_t idx = 0; idx < waiting_.size() && (int)picked.size() < max_extra; ++idx) {
                    const auto& req = waiting_[idx];
                    auto pm = radix_.peek_match_info(req->prompt_ids);
                    int uncached = std::max(1, (int)req->prompt_ids.size() - pm.hit_pages * PAGE_SIZE);
                    int need_pages = std::max(0, max_slot_pages(*req) - pm.hit_pages) + pm.unpinned_hit_pages;
                    if (proj_avail < need_pages) break;
                    if (extra_toks + uncached > tok_budget) break;
                    uint64_t sig = page_sig(req->prompt_ids, pm.hit_pages);
                    if (sig && (uncached_page_sigs.count(sig) || extra_sigs.count(sig))) continue;
                    proj_avail -= need_pages;
                    extra_toks += uncached;
                    if (sig) extra_sigs.insert(sig);
                    picked.push_back(idx);
                }
                if (pending_seqs + (int)picked.size() >= 2) {
                    size_t erased = 0;
                    for (size_t idx : picked) {
                        auto pos = waiting_.begin() + static_cast<std::ptrdiff_t>(idx - erased);
                        auto req = std::move(*pos);
                        waiting_.erase(pos);
                        ++erased;
                        admit_slot(std::move(req));
                    }
                }
            }
        }
    }

    void run_prefill_step(std::vector<Slot>& active) {
        for (int si = (int)active.size() - 1; si >= 0; --si) {
            if (active[si].req->cancelled.load(std::memory_order_relaxed)) {
                finish_slot(active[si], -1, "cancelled", false);
                active.erase(active.begin() + si);
            }
        }
        // Collect pending prefill slots into one unified ubatch up to MAX_UBATCH=512
        int N = 0, n_seqs = 0, n_emit = 0, max_q_len = 0;
        std::vector<int> slot_indices;
        std::vector<int> err_slots;
        int any_stochastic = 0;

        for (int si = 0; si < (int)active.size() && n_seqs < MAX_PREFILL_SEQS; ++si) {
            Slot& sl = active[si];
            if (sl.prefill_done) continue;
            int rem = (int)sl.req->prompt_ids.size() - sl.prefill_pos;
            if (rem <= 0) continue;
            int room = MAX_UBATCH - N;
            if (room <= 0) break;
            // Also if this slot doesn't fit completely and N > 0, let it lead next chunk cleanly
            int chunk = std::min(rem, room);
            bool is_last = (sl.prefill_pos + chunk == (int)sl.req->prompt_ids.size());
            int last_page = (sl.prefill_pos + chunk - 1) / PAGE_SIZE;
            if (!ensure_page(sl, last_page)) {
                err_slots.push_back(si);
                continue;
            }
            int seq = n_seqs++;
            slot_indices.push_back(si);

            h_pc_->seq_q_start[seq] = N;
            h_pc_->seq_q_len[seq] = chunk;
            h_pc_->seq_past_len[seq] = sl.prefill_pos;
            h_pc_->seq_emit_tok[seq] = is_last ? (N + chunk - 1) : -1;
            if (is_last) h_pc_->emit_seq_idx[n_emit++] = seq;
            if (sl.req->temperature > 0.0f) any_stochastic = 1;
            h_pc_->temperature[seq] = sl.req->temperature;
            h_pc_->top_k[seq] = sl.req->top_k;
            h_pc_->top_p[seq] = sl.req->top_p;
            h_pc_->seed[seq] = sl.req->seed;

            for (int pi = 0; pi <= last_page; ++pi) h_pc_->seq_page_table[seq][pi] = sl.pages[pi];
            for (int i = 0; i < chunk; ++i) {
                int p = sl.prefill_pos + i;
                h_pc_->token_ids[N + i] = sl.req->prompt_ids[p];
                h_pc_->pos[N + i] = p;
                h_pc_->dst_page[N + i] = sl.pages[p / PAGE_SIZE];
                h_pc_->dst_off[N + i] = p % PAGE_SIZE;
                h_pc_->tok_seq_idx[N + i] = seq;
            }
            N += chunk;
            max_q_len = std::max(max_q_len, chunk);
            if (n_seqs >= MAX_PREFILL_SEQS) break;
        }
        if (n_seqs == 0) {
            std::sort(err_slots.rbegin(), err_slots.rend());
            for (int idx : err_slots) {
                finish_slot(active[idx], -1, "error", false);
                active.erase(active.begin() + idx);
            }
            return;
        }

        h_pc_->n_tokens = N;
        h_pc_->n_seqs = n_seqs;
        h_pc_->n_emit = n_emit;
        h_pc_->greedy_only = any_stochastic ? 0 : 1;
        uint32_t sid = ++seq_id_;
        h_pc_->step_id = sid;
        run_prefill_batch(weights_, kv_, scratch_, d_pc_, N, n_seqs, max_q_len, n_emit, stream_);
        while (h_pc_->done_flag != sid) { _mm_pause(); }
        stats_.prefill_steps.fetch_add(1, std::memory_order_relaxed);

        // Process outputs (reverse erase indices carefully)
        std::vector<int> done_slots = err_slots;
        for (int idx : err_slots) {
            finish_slot(active[idx], -1, "error", false);
        }
        for (int seq = 0; seq < n_seqs; ++seq) {
            int si = slot_indices[seq];
            Slot& sl = active[si];
            int chunk = h_pc_->seq_q_len[seq];
            sl.prefill_pos += chunk;
            // Immediately commit newly filled full prompt pages so waiting siblings hit RadixCache!
            commit_full_pages(sl, sl.prefill_pos);
            if (h_pc_->seq_emit_tok[seq] >= 0) {
                auto now = std::chrono::steady_clock::now();
                sl.prefill_done = true;
                sl.req->prompt_ms = std::chrono::duration<double, std::milli>(now - sl.t_prefill_start).count();
                sl.t_decode_start = now;
                int32_t tok = h_pc_->sampled_ids[seq];
                sl.pending_tok = tok;
                sl.gen_toks.push_back(tok);
                sl.all_toks.push_back(tok);
                if (!sl.req->stop_strings.empty()) sl.accum_text += tokenizer_.decode_token(tok, true);

                bool is_eos = (!sl.req->ignore_eos && tokenizer_.is_stop(tok));
                bool is_len = ((int)sl.gen_toks.size() >= sl.req->max_tokens);
                bool is_stop_s = check_stop_str(sl);
                if (is_eos || is_len || is_stop_s) {
                    finish_slot(sl, tok, (is_eos || is_stop_s) ? "stop" : "length", !is_eos);
                    done_slots.push_back(si);
                } else if (sl.req->on_token) {
                    sl.req->on_token(tok, false, nullptr);
                }
            }
        }
        std::sort(done_slots.rbegin(), done_slots.rend());
        for (int idx : done_slots) active.erase(active.begin() + idx);
        stats_.radix_pages_cached.store(radix_.num_cached(), std::memory_order_relaxed);
        stats_.radix_pages_free.store(radix_.num_free(), std::memory_order_relaxed);
        stats_.radix_pages_pinned.store(radix_.num_pinned(), std::memory_order_relaxed);
    }

    void run_decode_step(std::vector<Slot>& active) {
        for (int si = (int)active.size() - 1; si >= 0; --si) {
            if (active[si].req->cancelled.load(std::memory_order_relaxed)) {
                finish_slot(active[si], -1, "cancelled", false);
                active.erase(active.begin() + si);
            }
        }
        std::vector<int> dec_slots;
        std::vector<int> err_slots;
        int any_stoch = 0;
        for (int si = 0; si < (int)active.size() && (int)dec_slots.size() < max_batch_; ++si) {
            Slot& sl = active[si];
            if (!sl.prefill_done) continue;
            int p = (int)sl.all_toks.size() - 1; // position of pending_tok
            if (p >= MAX_SEQ - 1) p = MAX_SEQ - 2;
            int pg_idx = p / PAGE_SIZE;
            if (!ensure_page(sl, pg_idx)) {
                err_slots.push_back(si);
                continue;
            }
            int b = (int)dec_slots.size();
            dec_slots.push_back(si);
            h_dc_->token_ids[b] = sl.pending_tok;
            h_dc_->pos[b] = p;
            h_dc_->seq_lens[b] = p + 1;
            for (int pi = 0; pi <= pg_idx; ++pi) h_dc_->page_table[b][pi] = sl.pages[pi];
            if (sl.req->temperature > 0.0f) any_stoch = 1;
            h_dc_->temperature[b] = sl.req->temperature;
            h_dc_->top_k[b] = sl.req->top_k;
            h_dc_->top_p[b] = sl.req->top_p;
            h_dc_->repeat_penalty[b] = sl.req->repeat_penalty;
            if (sl.req->repeat_penalty > 1.0f) {
                int rlen = std::min((int)sl.gen_toks.size(), MAX_REPEAT_WINDOW);
                h_dc_->repeat_len[b] = rlen;
                for (int r = 0; r < rlen; ++r) {
                    h_dc_->repeat_tokens[b][r] = sl.gen_toks[sl.gen_toks.size() - rlen + r];
                }
            } else {
                h_dc_->repeat_len[b] = 0;
            }
            h_dc_->seed[b] = sl.req->seed;
        }
        int B = (int)dec_slots.size();
        if (B == 0) {
            std::sort(err_slots.rbegin(), err_slots.rend());
            for (int idx : err_slots) {
                finish_slot(active[idx], -1, "error", false);
                active.erase(active.begin() + idx);
            }
            return;
        }
        h_dc_->B_active = B;
        h_dc_->greedy_only = any_stoch ? 0 : 1;
        h_dc_->shared_prefix_pages = 0;
        h_dc_->shared_mask = 0;
        h_dc_->shared_leader = 0;
        h_dc_->lm_fallback_mask = 0;
        uint32_t sid = ++seq_id_;
        h_dc_->step_id = sid;
        int bidx = pick_bucket_idx(B);
        HY_HIP(hipGraphLaunch(decode_graphs_[bidx], stream_));
        while (h_dc_->done_flag != sid) { _mm_pause(); }
        stats_.decode_steps.fetch_add(1, std::memory_order_relaxed);
        stats_.graph_launches.fetch_add(1, std::memory_order_relaxed);

        std::vector<int> done_slots = err_slots;
        for (int idx : err_slots) {
            finish_slot(active[idx], -1, "error", false);
        }
        for (int b = 0; b < B; ++b) {
            int si = dec_slots[b];
            Slot& sl = active[si];
            int32_t tok = h_dc_->sampled_ids[b];
            sl.pending_tok = tok;
            sl.gen_toks.push_back(tok);
            sl.all_toks.push_back(tok);
            if (!sl.req->stop_strings.empty()) sl.accum_text += tokenizer_.decode_token(tok, true);

            bool is_eos = (!sl.req->ignore_eos && tokenizer_.is_stop(tok));
            bool is_len = ((int)sl.gen_toks.size() >= sl.req->max_tokens || (int)sl.all_toks.size() >= MAX_SEQ - 1);
            bool is_stop_s = check_stop_str(sl);
            if (is_eos || is_len || is_stop_s) {
                finish_slot(sl, tok, (is_eos || is_stop_s) ? "stop" : "length", !is_eos);
                done_slots.push_back(si);
            } else if (sl.req->on_token) {
                sl.req->on_token(tok, false, nullptr);
            }
        }
        std::sort(done_slots.rbegin(), done_slots.rend());
        for (int idx : done_slots) active.erase(active.begin() + idx);
    }

    void run_loop() {
        std::vector<Slot> active;
        active.reserve(max_batch_ == MAX_BATCH ? max_batch_ + LOOKAHEAD_SLOTS : max_batch_);
        bool decode_due = false;
        for (;;) {
            admit_waiting(active);
            if (active.empty()) {
                decode_due = false;
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [this] { return stop_ || !waiting_.empty(); });
                if (stop_ && waiting_.empty()) break;
                continue;
            }
            bool has_prefill = false, has_decode = false;
            for (const auto& sl : active) {
                if (sl.prefill_done) has_decode = true;
                else has_prefill = true;
            }
            // A stream of one-token lookahead requests must not starve
            // existing decoders. Capture overflow before prefill erases
            // completed slots; retain baseline scheduling at <= max_batch_.
            const bool do_prefill = has_prefill && !(decode_due && has_decode);
            decode_due = do_prefill && (int)active.size() > max_batch_;
            auto started = std::chrono::steady_clock::now();
            if (do_prefill) {
                run_prefill_step(active);
            } else {
                run_decode_step(active);
            }
            auto elapsed = std::chrono::steady_clock::now() - started;
            auto& counter = do_prefill ? stats_.prefill_us : stats_.decode_us;
            counter.fetch_add(std::chrono::duration_cast<std::chrono::microseconds>(elapsed).count(),
                              std::memory_order_relaxed);
        }
    }
};

} // namespace hymt3
