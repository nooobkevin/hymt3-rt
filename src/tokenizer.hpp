#pragma once
#include <cstdint>
#include <string>
#include <vector>
#include <unordered_map>
#include <algorithm>
#include <array>
#include "gguf.hpp"
#include "unicode_tables.hpp"

namespace hymt3 {

class Tokenizer {
public:
    int32_t bos_id = 120000;
    int32_t eos_id = 120020; // <|hy_place_holder_no_2|>
    int32_t eot_id = 120008; // <|hy_EOT|>
    int32_t eos_alt_id = 120001; // <|hy_end_of_sentence|>

    explicit Tokenizer(const GgufFile& gguf) : tokens_(gguf.tokens), types_(gguf.token_types) {
        init_byte_tables();
        vocab_map_.reserve(tokens_.size() * 2);
        for (int32_t i = 0; i < (int32_t)tokens_.size(); ++i) {
            vocab_map_[tokens_[i]] = i;
            int32_t tt = (i < (int32_t)types_.size()) ? types_[i] : 1;
            // CONTROL=3, USER_DEFINED=4
            if (tt == 3 || tt == 4) {
                if (!tokens_[i].empty()) special_tokens_.push_back({tokens_[i], i});
            }
        }
        // Longest-first for greedy special token matching (matches llama.cpp)
        std::sort(special_tokens_.begin(), special_tokens_.end(),
                  [](const auto& a, const auto& b) {
                      return a.first.size() != b.first.size() ? a.first.size() > b.first.size() : a.second < b.second;
                  });
        // Build special token index by first byte for fast scanning
        for (size_t i = 0; i < special_tokens_.size(); ++i) {
            uint8_t fb = (uint8_t)special_tokens_[i].first[0];
            special_by_byte_[fb].push_back(i);
        }
        ranks_.reserve(gguf.merges.size() * 2);
        for (uint32_t r = 0; r < (uint32_t)gguf.merges.size(); ++r) {
            ranks_[gguf.merges[r]] = r;
        }
        if (auto it = gguf.kv_u64.find("tokenizer.ggml.bos_token_id"); it != gguf.kv_u64.end()) bos_id = (int32_t)it->second;
        if (auto it = gguf.kv_u64.find("tokenizer.ggml.eos_token_id"); it != gguf.kv_u64.end()) eos_id = (int32_t)it->second;
    }

    size_t vocab_size() const { return tokens_.size(); }
    const std::string& token_str(int32_t id) const { return tokens_.at(id); }
    bool is_stop(int32_t id) const { return id == eos_id || id == eos_alt_id || id == eot_id; }

    std::vector<int32_t> encode(const std::string& text, bool parse_special = true) const {
        std::vector<int32_t> out;
        if (!parse_special) {
            encode_normal(text, out);
            return out;
        }
        size_t pos = 0;
        size_t norm_start = 0;
        while (pos < text.size()) {
            uint8_t b = (uint8_t)text[pos];
            const auto& cands = special_by_byte_[b];
            int matched_id = -1;
            size_t matched_len = 0;
            for (size_t ci : cands) {
                const std::string& s = special_tokens_[ci].first;
                if (pos + s.size() <= text.size() && memcmp(text.data() + pos, s.data(), s.size()) == 0) {
                    matched_id = special_tokens_[ci].second;
                    matched_len = s.size();
                    break; // sorted longest-first
                }
            }
            if (matched_id >= 0) {
                if (pos > norm_start) {
                    encode_normal(text.substr(norm_start, pos - norm_start), out);
                }
                out.push_back(matched_id);
                pos += matched_len;
                norm_start = pos;
            } else {
                ++pos;
            }
        }
        if (pos > norm_start) {
            encode_normal(text.substr(norm_start, pos - norm_start), out);
        }
        return out;
    }

    std::string decode(const std::vector<int32_t>& ids, bool skip_special = true) const {
        std::string out;
        for (int32_t id : ids) out += decode_token(id, skip_special);
        return out;
    }

    std::string decode_token(int32_t id, bool skip_special = true) const {
        if (id < 0 || id >= (int32_t)tokens_.size()) return "";
        int32_t tt = (id < (int32_t)types_.size()) ? types_[id] : 1;
        if (tt == 3) return skip_special ? "" : tokens_[id];
        if (tt == 4) return tokens_[id];
        // Byte-level GPT-2 inverse decode
        const std::string& s = tokens_[id];
        std::string res;
        res.reserve(s.size());
        size_t i = 0;
        while (i < s.size()) {
            uint32_t cp = decode_utf8(s, i);
            if (cp < utf8_to_byte_.size() && utf8_to_byte_[cp] >= 0) {
                res.push_back((char)utf8_to_byte_[cp]);
            }
        }
        return res;
    }

private:
    const std::vector<std::string>& tokens_;
    const std::vector<int32_t>& types_;
    std::unordered_map<std::string, int32_t> vocab_map_;
    std::unordered_map<std::string, uint32_t> ranks_;
    std::vector<std::pair<std::string, int32_t>> special_tokens_;
    std::array<std::vector<size_t>, 256> special_by_byte_;
    std::array<std::string, 256> byte_to_utf8_;
    std::vector<int> utf8_to_byte_;

    static std::string encode_utf8(uint32_t cp) {
        std::string s;
        if (cp <= 0x7F) { s.push_back((char)cp); }
        else if (cp <= 0x7FF) {
            s.push_back((char)(0xC0 | (cp >> 6)));
            s.push_back((char)(0x80 | (cp & 0x3F)));
        } else if (cp <= 0xFFFF) {
            s.push_back((char)(0xE0 | (cp >> 12)));
            s.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            s.push_back((char)(0x80 | (cp & 0x3F)));
        } else {
            s.push_back((char)(0xF0 | (cp >> 18)));
            s.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
            s.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            s.push_back((char)(0x80 | (cp & 0x3F)));
        }
        return s;
    }

    static uint32_t decode_utf8(const std::string& s, size_t& i) {
        uint8_t c = (uint8_t)s[i++];
        if (c < 0x80) return c;
        if ((c & 0xE0) == 0xC0 && i < s.size()) {
            return ((c & 0x1F) << 6) | ((uint8_t)s[i++] & 0x3F);
        }
        if ((c & 0xF0) == 0xE0 && i + 1 < s.size()) {
            uint32_t c1 = (uint8_t)s[i++] & 0x3F;
            uint32_t c2 = (uint8_t)s[i++] & 0x3F;
            return ((c & 0x0F) << 12) | (c1 << 6) | c2;
        }
        if ((c & 0xF8) == 0xF0 && i + 2 < s.size()) {
            uint32_t c1 = (uint8_t)s[i++] & 0x3F;
            uint32_t c2 = (uint8_t)s[i++] & 0x3F;
            uint32_t c3 = (uint8_t)s[i++] & 0x3F;
            return ((c & 0x07) << 18) | (c1 << 12) | (c2 << 6) | c3;
        }
        return c;
    }

    void init_byte_tables() {
        std::array<bool, 256> direct{};
        for (int ch = 0x21; ch <= 0x7E; ++ch) direct[ch] = true;
        for (int ch = 0xA1; ch <= 0xAC; ++ch) direct[ch] = true;
        for (int ch = 0xAE; ch <= 0xFF; ++ch) direct[ch] = true;
        int n = 0;
        utf8_to_byte_.assign(512, -1);
        for (int ch = 0; ch < 256; ++ch) {
            uint32_t cp = direct[ch] ? (uint32_t)ch : (uint32_t)(256 + n++);
            byte_to_utf8_[ch] = encode_utf8(cp);
            if (cp >= utf8_to_byte_.size()) utf8_to_byte_.resize(cp + 1, -1);
            utf8_to_byte_[cp] = ch;
        }
    }

    // Stage 1: \p{N}{1,3}
    // Stage 2: [一-龥぀-ゟ゠-ヿ]+
    // Stage 3 (deepseek3):
    //   [!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+
    //   | [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
    //   | ' '?[\p{P}\p{S}]+[\r\n]*
    //   | \s*[\r\n]+|\s+(?!\S)|\s+
    static std::vector<std::string> pretokenize(const std::string& text) {
        std::vector<uint32_t> cps;
        std::vector<size_t> offs;
        size_t i = 0;
        while (i < text.size()) {
            offs.push_back(i);
            cps.push_back(decode_utf8(text, i));
        }
        offs.push_back(text.size());
        const size_t N = cps.size();
        // Stage 1: num3 (\p{N}{1,3})
        // Keep array of slices (start, end, done)
        struct Slice { size_t a, b; bool done; };
        std::vector<Slice> cur = {{0, N, false}}, nxt;

        auto split_fn = [&](auto match_at) {
            nxt.clear();
            for (const auto& sl : cur) {
                if (sl.done) { nxt.push_back(sl); continue; }
                size_t p = sl.a, plain = sl.a;
                while (p < sl.b) {
                    size_t m = match_at(p, sl.b);
                    if (m > p) {
                        if (p > plain) nxt.push_back({plain, p, false});
                        nxt.push_back({p, m, true});
                        p = m;
                        plain = m;
                    } else {
                        ++p;
                    }
                }
                if (plain < sl.b) nxt.push_back({plain, sl.b, false});
            }
            cur.swap(nxt);
        };

        // Stage 1: \p{N}{1,3}
        split_fn([&](size_t p, size_t end) -> size_t {
            size_t k = 0;
            while (p + k < end && k < 3 && uni::category(cps[p + k]) == uni::N) ++k;
            return p + k;
        });
        // Stage 2: cjk_run
        split_fn([&](size_t p, size_t end) -> size_t {
            size_t k = p;
            while (k < end && uni::is_cjk(cps[k])) ++k;
            return k;
        });
        // Stage 3: deepseek3
        split_fn([&](size_t p, size_t end) -> size_t {
            uint32_t c0 = cps[p];
            uint8_t cat0 = uni::category(c0);
            // Branch 1: ascii_punct + [A-Za-z]+
            if (uni::is_ascii_punct(c0) && p + 1 < end && uni::is_ascii_alpha(cps[p + 1])) {
                size_t k = p + 1;
                while (k < end && uni::is_ascii_alpha(cps[k])) ++k;
                return k;
            }
            // Branch 2: [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
            auto is_LM = [](uint8_t c) { return c == uni::L || c == uni::M; };
            auto is_PS = [](uint8_t c) { return c == uni::P || c == uni::S; };
            auto is_crlf = [](uint32_t c) { return c == '\r' || c == '\n'; };
            if (is_LM(cat0)) {
                size_t k = p + 1;
                while (k < end && is_LM(uni::category(cps[k]))) ++k;
                return k;
            }
            if (!is_crlf(c0) && cat0 != uni::L && !is_PS(cat0) && p + 1 < end && is_LM(uni::category(cps[p + 1]))) {
                size_t k = p + 2;
                while (k < end && is_LM(uni::category(cps[k]))) ++k;
                return k;
            }
            // Branch 3: ' '?[\p{P}\p{S}]+[\r\n]*
            if (is_PS(cat0)) {
                size_t k = p + 1;
                while (k < end && is_PS(uni::category(cps[k]))) ++k;
                while (k < end && is_crlf(cps[k])) ++k;
                return k;
            }
            if (c0 == ' ' && p + 1 < end && is_PS(uni::category(cps[p + 1]))) {
                size_t k = p + 2;
                while (k < end && is_PS(uni::category(cps[k]))) ++k;
                while (k < end && is_crlf(cps[k])) ++k;
                return k;
            }
            // Branch 4: \s*[\r\n]+|\s+(?!\S)|\s+
            if (cat0 == uni::WS) {
                size_t k = p;
                size_t last_crlf = p;
                while (k < end && uni::category(cps[k]) == uni::WS) {
                    if (is_crlf(cps[k])) last_crlf = k + 1;
                    ++k;
                }
                if (last_crlf > p) return last_crlf; // \s*[\r\n]+
                if (k == end) return k;              // \s+(?!\S) at EOS
                // \s+(?!\S): if followed by non-WS, backtrack 1 space (matches llama.cpp unicode.cpp!)
                if (k - p > 1) return k - 1;
                return k;
            }
            return p;
        });

        std::vector<std::string> pieces;
        pieces.reserve(cur.size());
        for (const auto& sl : cur) {
            if (sl.b > sl.a) pieces.push_back(text.substr(offs[sl.a], offs[sl.b] - offs[sl.a]));
        }
        return pieces;
    }

    void encode_piece_bpe(const std::string& raw, std::vector<int32_t>& out) const {
        std::string mapped;
        mapped.reserve(raw.size() * 2);
        for (unsigned char b : raw) mapped += byte_to_utf8_[b];
        if (auto it = vocab_map_.find(mapped); it != vocab_map_.end()) {
            out.push_back(it->second);
            return;
        }
        // Initial symbols = single GPT-2 UTF-8 chars (1 per raw byte)
        std::vector<std::string> syms;
        syms.reserve(raw.size());
        for (unsigned char b : raw) syms.push_back(byte_to_utf8_[b]);
        // Greedy lowest-rank BPE merge loop
        while (syms.size() >= 2) {
            uint32_t best_rank = UINT32_MAX;
            size_t best_i = 0;
            std::string key;
            for (size_t i = 0; i + 1 < syms.size(); ++i) {
                key.clear();
                key.append(syms[i]);
                key.push_back(' ');
                key.append(syms[i + 1]);
                auto it = ranks_.find(key);
                if (it != ranks_.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_i = i;
                }
            }
            if (best_rank == UINT32_MAX) break;
            syms[best_i] += syms[best_i + 1];
            syms.erase(syms.begin() + (ptrdiff_t)(best_i + 1));
        }
        for (const auto& sym : syms) {
            auto it = vocab_map_.find(sym);
            if (it != vocab_map_.end()) {
                out.push_back(it->second);
            } else {
                // Fallback byte by byte
                size_t i = 0;
                while (i < sym.size()) {
                    uint32_t cp = decode_utf8(sym, i);
                    std::string ch = encode_utf8(cp);
                    auto bi = vocab_map_.find(ch);
                    if (bi != vocab_map_.end()) out.push_back(bi->second);
                }
            }
        }
    }

    void encode_normal(const std::string& text, std::vector<int32_t>& out) const {
        auto pieces = pretokenize(text);
        for (const auto& p : pieces) encode_piece_bpe(p, out);
    }
};

} // namespace hymt3
