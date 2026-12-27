#pragma once
#include <cstdint>
#include <cstring>
#include <vector>
#include <unordered_map>
#include <algorithm>
#include <stdexcept>
#include "config.hpp"

namespace hymt3 {

// Zero-copy ref-counted block RadixCache (PAGE_SIZE = 16 tokens).
// Each cached page is keyed by (parent_hash, 16 exact token IDs) forming a strict
// prefix-tree node. Invariant: free_list + cached_unreferenced + pinned_pages == NUM_PAGES.
struct PageKey {
    int32_t parent_page; // -1 for root (pos 0..15)
    int32_t toks[PAGE_SIZE];
    bool operator==(const PageKey& o) const {
        return parent_page == o.parent_page && memcmp(toks, o.toks, sizeof(toks)) == 0;
    }
};

struct PageKeyHash {
    size_t operator()(const PageKey& k) const {
        uint64_t h = (uint64_t)(uint32_t)k.parent_page * 0x9e3779b97f4a7c15ull;
        for (int i = 0; i < PAGE_SIZE; ++i) {
            h ^= (uint64_t)(uint32_t)k.toks[i] + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        }
        return (size_t)h;
    }
};

class RadixCache {
public:
    explicit RadixCache(int num_pages = NUM_PAGES) : num_pages_(num_pages), meta_(num_pages) {
        free_list_.reserve(num_pages);
        for (int i = num_pages - 1; i >= 0; --i) free_list_.push_back(i);
    }

    struct MatchResult {
        std::vector<int32_t> pages; // pinned page IDs covering [0, matched_tokens)
        int matched_tokens = 0;     // always multiple of PAGE_SIZE
    };

    struct PeekMatchInfo {
        int hit_pages = 0;
        int unpinned_hit_pages = 0;
    };

    // Match longest contiguous prefix of full 16-token pages, pinning every matched page.
    // Never matches the very last token of prompt (keep >= 1 token uncached to compute logits!).
    MatchResult match_and_pin(const std::vector<int32_t>& toks) {
        MatchResult res;
        ++clock_;
        int max_full = (toks.size() > 1) ? (int)((toks.size() - 1) / PAGE_SIZE) : 0;
        int32_t parent = -1;
        for (int p = 0; p < max_full; ++p) {
            PageKey key;
            key.parent_page = parent;
            memcpy(key.toks, &toks[(size_t)p * PAGE_SIZE], PAGE_SIZE * sizeof(int32_t));
            auto it = map_.find(key);
            if (it == map_.end()) break;
            int32_t pg = it->second;
            meta_[pg].ref_count++;
            meta_[pg].last_used = clock_;
            res.pages.push_back(pg);
            parent = pg;
        }
        res.matched_tokens = (int)res.pages.size() * PAGE_SIZE;
        return res;
    }

    // Count how many full prefix pages are currently in cache without pinning.
    PeekMatchInfo peek_match_info(const std::vector<int32_t>& toks) const {
        PeekMatchInfo info;
        int max_full = (toks.size() > 1) ? (int)((toks.size() - 1) / PAGE_SIZE) : 0;
        int32_t parent = -1;
        for (int p = 0; p < max_full; ++p) {
            PageKey key;
            key.parent_page = parent;
            memcpy(key.toks, &toks[(size_t)p * PAGE_SIZE], PAGE_SIZE * sizeof(int32_t));
            auto it = map_.find(key);
            if (it == map_.end()) break;
            int32_t pg = it->second;
            if (meta_[pg].ref_count == 0) ++info.unpinned_hit_pages;
            parent = pg;
            ++info.hit_pages;
        }
        return info;
    }

    int peek_match_pages(const std::vector<int32_t>& toks) const {
        return peek_match_info(toks).hit_pages;
    }

    int32_t try_alloc_page() {
        ++clock_;
        if (!free_list_.empty()) {
            int32_t pg = free_list_.back();
            free_list_.pop_back();
            meta_[pg] = {1, false, clock_, {}, 0};
            return pg;
        }
        // Evict LRU unreferenced leaf page (children == 0 && ref_count == 0)
        int32_t victim = -1;
        uint64_t best_ts = UINT64_MAX;
        for (int i = 0; i < num_pages_; ++i) {
            if (meta_[i].in_cache && meta_[i].ref_count == 0 && meta_[i].children == 0) {
                if (meta_[i].last_used < best_ts) {
                    best_ts = meta_[i].last_used;
                    victim = i;
                }
            }
        }
        if (victim < 0) {
            return -1;
        }
        remove_from_cache(victim);
        meta_[victim] = {1, false, clock_, {}, 0};
        return victim;
    }

    int32_t alloc_page() {
        int32_t pg = try_alloc_page();
        if (pg < 0) {
            throw std::runtime_error("RadixCache OOM: no free or evictable KV pages");
        }
        return pg;
    }

    // Register a completed full page belonging to parent_page (-1 for root).
    // Returns true if inserted into cache (false if already cached or key already occupied).
    bool insert_page(int32_t pg, int32_t parent_page, const int32_t* toks16) {
        if (meta_[pg].in_cache) return false;
        if (parent_page >= 0 && !meta_[parent_page].in_cache) return false;
        PageKey key;
        key.parent_page = parent_page;
        memcpy(key.toks, toks16, PAGE_SIZE * sizeof(int32_t));
        if (map_.find(key) != map_.end()) return false;
        meta_[pg].in_cache = true;
        meta_[pg].key = key;
        meta_[pg].last_used = ++clock_;
        map_.emplace(key, pg);
        if (parent_page >= 0) meta_[parent_page].children++;
        return true;
    }

    // Lookup if a full page key already exists in cache (without pinning)
    int32_t find_page(int32_t parent_page, const int32_t* toks16) const {
        PageKey key;
        key.parent_page = parent_page;
        memcpy(key.toks, toks16, PAGE_SIZE * sizeof(int32_t));
        auto it = map_.find(key);
        return (it == map_.end()) ? -1 : it->second;
    }

    void release_pages(const std::vector<int32_t>& pages) {
        for (int32_t pg : pages) {
            auto& m = meta_[pg];
            if (m.ref_count > 0) --m.ref_count;
            m.last_used = ++clock_;
            if (m.ref_count == 0 && !m.in_cache) {
                free_list_.push_back(pg);
            }
        }
    }

    int num_free() const { return (int)free_list_.size(); }
    int num_cached() const { return (int)map_.size(); }
    int num_pinned() const {
        int c = 0;
        for (const auto& m : meta_) if (m.ref_count > 0) ++c;
        return c;
    }
    int check_invariant() const {
        int free_cnt = (int)free_list_.size();
        int cached_unpinned = 0, pinned = 0;
        for (const auto& m : meta_) {
            if (m.ref_count > 0) ++pinned;
            else if (m.in_cache) ++cached_unpinned;
        }
        return (free_cnt + cached_unpinned + pinned == num_pages_) ? 0 : -1;
    }

private:
    struct Meta {
        int32_t ref_count = 0;
        bool in_cache = false;
        uint64_t last_used = 0;
        PageKey key{};
        int32_t children = 0;
    };
    int num_pages_;
    uint64_t clock_ = 0;
    std::vector<Meta> meta_;
    std::vector<int32_t> free_list_;
    std::unordered_map<PageKey, int32_t, PageKeyHash> map_;

    void remove_from_cache(int32_t pg) {
        auto& m = meta_[pg];
        if (!m.in_cache) return;
        map_.erase(m.key);
        if (m.key.parent_page >= 0) meta_[m.key.parent_page].children--;
        m.in_cache = false;
    }
};

} // namespace hymt3
