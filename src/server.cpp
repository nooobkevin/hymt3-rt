#include "config.hpp"
#include "gguf.hpp"
#include "chat_template.hpp"
#include "tokenizer.hpp"
#include "engine.hpp"
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#include <algorithm>
#include <csignal>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <vector>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include <sstream>
#include <stdexcept>

using namespace hymt3;

static std::atomic<bool> g_shutdown{false};
static std::atomic<int> g_active_clients{0};
static void on_sig(int) { g_shutdown.store(true); }

struct ClientGuard {
    ClientGuard() { g_active_clients.fetch_add(1, std::memory_order_relaxed); }
    ~ClientGuard() { g_active_clients.fetch_sub(1, std::memory_order_relaxed); }
};

// Minimal JSON parser & escaper for OpenAI /v1/chat/completions
static void append_utf8(std::string& o, uint32_t cp) {
    if (cp <= 0x7F) o.push_back((char)cp);
    else if (cp <= 0x7FF) { o.push_back((char)(0xC0|(cp>>6))); o.push_back((char)(0x80|(cp&0x3F))); }
    else if (cp <= 0xFFFF) { o.push_back((char)(0xE0|(cp>>12))); o.push_back((char)(0x80|((cp>>6)&0x3F))); o.push_back((char)(0x80|(cp&0x3F))); }
    else { o.push_back((char)(0xF0|(cp>>18))); o.push_back((char)(0x80|((cp>>12)&0x3F))); o.push_back((char)(0x80|((cp>>6)&0x3F))); o.push_back((char)(0x80|(cp&0x3F))); }
}

static std::string json_esc(const std::string& in) {
    std::string o; o.reserve(in.size() + 8);
    for (size_t i = 0; i < in.size(); ) {
        unsigned char c = (unsigned char)in[i];
        if (c == '"') { o += "\\\""; ++i; }
        else if (c == '\\') { o += "\\\\"; ++i; }
        else if (c == '\n') { o += "\\n"; ++i; }
        else if (c == '\r') { o += "\\r"; ++i; }
        else if (c == '\t') { o += "\\t"; ++i; }
        else if (c == '\b') { o += "\\b"; ++i; }
        else if (c == '\f') { o += "\\f"; ++i; }
        else if (c < 0x20) { char buf[8]; snprintf(buf, sizeof(buf), "\\u%04x", c); o += buf; ++i; }
        else if (c < 0x80) { o.push_back((char)c); ++i; }
        else {
            int need = 0;
            if ((c & 0xE0) == 0xC0) need = 2;
            else if ((c & 0xF0) == 0xE0) need = 3;
            else if ((c & 0xF8) == 0xF0) need = 4;
            bool ok = (need > 0 && i + (size_t)need <= in.size());
            for (int k = 1; ok && k < need; ++k) ok = (((unsigned char)in[i + k] & 0xC0) == 0x80);
            if (ok) { o.append(in, i, (size_t)need); i += (size_t)need; }
            else { o += "\xEF\xBF\xBD"; ++i; }
        }
    }
    return o;
}

struct MiniJson {
    const std::string& s;
    size_t p = 0;
    void ws() { while (p < s.size() && (s[p]==' '||s[p]=='\n'||s[p]=='\r'||s[p]=='\t')) ++p; }
    char peek() const { return p < s.size() ? s[p] : '\0'; }
    bool consume(char c) { ws(); if (p < s.size() && s[p] == c) { ++p; return true; } return false; }
    void expect(char c) { if (!consume(c)) throw std::runtime_error(std::string("JSON expected ") + c); }
    uint32_t hex4() {
        uint32_t v = 0;
        for (int i = 0; i < 4 && p < s.size(); ++i) {
            char c = s[p++]; v <<= 4;
            if (c >= '0' && c <= '9') v |= (c - '0');
            else if (c >= 'a' && c <= 'f') v |= (c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= (c - 'A' + 10);
        }
        return v;
    }
    std::string parse_str() {
        expect('"');
        std::string o;
        while (p < s.size() && s[p] != '"') {
            if (s[p] == '\\') {
                ++p; if (p >= s.size()) break;
                char e = s[p++];
                if (e == '"' || e == '\\' || e == '/') o.push_back(e);
                else if (e == 'b') o.push_back('\b');
                else if (e == 'f') o.push_back('\f');
                else if (e == 'n') o.push_back('\n');
                else if (e == 'r') o.push_back('\r');
                else if (e == 't') o.push_back('\t');
                else if (e == 'u') {
                    uint32_t cp = hex4();
                    if (cp >= 0xD800 && cp <= 0xDBFF && p + 1 < s.size() && s[p] == '\\' && s[p+1] == 'u') {
                        size_t save = p;
                        p += 2;
                        uint32_t lo = hex4();
                        if (lo >= 0xDC00 && lo <= 0xDFFF) {
                            cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                        } else {
                            p = save;
                        }
                    }
                    append_utf8(o, cp);
                }
            } else o.push_back(s[p++]);
        }
        expect('"');
        return o;
    }
    double parse_num() {
        ws();
        size_t start = p;
        while (p < s.size() && (s[p]=='-'||s[p]=='+'||s[p]=='.'||s[p]=='e'||s[p]=='E'||(s[p]>='0'&&s[p]<='9'))) ++p;
        return std::stod(s.substr(start, p - start));
    }
    bool parse_bool() {
        ws();
        if (s.compare(p, 4, "true") == 0) { p += 4; return true; }
        if (s.compare(p, 5, "false") == 0) { p += 5; return false; }
        throw std::runtime_error("JSON expected bool");
    }
    void skip() {
        ws();
        if (p >= s.size()) return;
        if (s[p] == '"') { (void)parse_str(); }
        else if (s[p] == '[') {
            ++p; if (consume(']')) return;
            for (;;) { skip(); if (consume(',')) continue; expect(']'); break; }
        } else if (s[p] == '{') {
            ++p; if (consume('}')) return;
            for (;;) { (void)parse_str(); expect(':'); skip(); if (consume(',')) continue; expect('}'); break; }
        } else {
            size_t start = p;
            while (p < s.size() && s[p]!=',' && s[p]!='}' && s[p]!=']' && s[p]!=' ' && s[p]!='\n' && s[p]!='\r' && s[p]!='\t') ++p;
            if (p == start) throw std::runtime_error("JSON unexpected token");
        }
    }
};

struct ParsedReq {
    std::vector<ChatMessage> messages;
    std::string model = "hy-mt3-1.8b";
    int max_tokens = 256;
    bool stream = false;
    bool ignore_eos = false;
    float temperature = 0.7f;
    int top_k = 20;
    float top_p = 0.8f;
    float repeat_penalty = 1.0f;
    uint64_t seed = 42;
    bool has_seed = false;
    std::vector<std::string> stop;
};

static ParsedReq parse_chat_req(const std::string& body) {
    ParsedReq r;
    MiniJson jp{body};
    jp.expect('{');
    if (jp.consume('}')) return r;
    for (;;) {
        std::string k = jp.parse_str();
        jp.expect(':'); jp.ws();
        if (k == "model" && jp.peek() == '"') r.model = jp.parse_str();
        else if ((k == "max_tokens" || k == "max_completion_tokens") && jp.peek() != 'n' && jp.peek() != '\0') r.max_tokens = std::max(1, (int)jp.parse_num());
        else if (k == "temperature" && jp.peek() != 'n' && jp.peek() != '\0') r.temperature = (float)jp.parse_num();
        else if (k == "top_k" && jp.peek() != 'n' && jp.peek() != '\0') r.top_k = (int)jp.parse_num();
        else if (k == "top_p" && jp.peek() != 'n' && jp.peek() != '\0') r.top_p = (float)jp.parse_num();
        else if (k == "repeat_penalty" && jp.peek() != 'n' && jp.peek() != '\0') r.repeat_penalty = (float)jp.parse_num();
        else if (k == "seed" && jp.peek() != 'n' && jp.peek() != '\0') { r.seed = (uint64_t)(int64_t)jp.parse_num(); r.has_seed = true; }
        else if (k == "stream" && (jp.peek() == 't' || jp.peek() == 'f')) r.stream = jp.parse_bool();
        else if (k == "ignore_eos" && (jp.peek() == 't' || jp.peek() == 'f')) r.ignore_eos = jp.parse_bool();
        else if (k == "stop") {
            if (jp.peek() == '"') r.stop.push_back(jp.parse_str());
            else if (jp.peek() == '[') {
                jp.expect('[');
                if (!jp.consume(']')) {
                    for (;;) { jp.ws(); if (jp.peek() == '"') r.stop.push_back(jp.parse_str()); else jp.skip(); if (jp.consume(',')) continue; jp.expect(']'); break; }
                }
            } else jp.skip();
        } else if (k == "messages" && jp.peek() == '[') {
            jp.expect('[');
            if (!jp.consume(']')) {
                for (;;) {
                    ChatMessage m;
                    jp.expect('{');
                    if (!jp.consume('}')) {
                        for (;;) {
                            std::string mk = jp.parse_str(); jp.expect(':'); jp.ws();
                            if (mk == "role" && jp.peek() == '"') m.role = jp.parse_str();
                            else if (mk == "content") {
                                if (jp.peek() == '"') {
                                    m.content = jp.parse_str();
                                } else if (jp.peek() == '[') {
                                    jp.expect('[');
                                    if (!jp.consume(']')) {
                                        for (;;) {
                                            jp.ws();
                                            if (jp.peek() == '{') {
                                                jp.expect('{');
                                                if (!jp.consume('}')) {
                                                    for (;;) {
                                                        std::string pk = jp.parse_str(); jp.expect(':'); jp.ws();
                                                        if (pk == "text" && jp.peek() == '"') m.content += jp.parse_str();
                                                        else jp.skip();
                                                        if (jp.consume(',')) continue;
                                                        jp.expect('}'); break;
                                                    }
                                                }
                                            } else {
                                                jp.skip();
                                            }
                                            if (jp.consume(',')) continue;
                                            jp.expect(']'); break;
                                        }
                                    }
                                } else {
                                    jp.skip();
                                }
                            } else jp.skip();
                            if (jp.consume(',')) continue;
                            jp.expect('}'); break;
                        }
                    }
                    r.messages.push_back(std::move(m));
                    if (jp.consume(',')) continue;
                    jp.expect(']'); break;
                }
            }
        } else {
            jp.skip();
        }
        if (jp.consume(',')) continue;
        jp.expect('}'); break;
    }
    r.temperature = std::max(0.0f, r.temperature);
    r.top_k = std::max(0, r.top_k);
    r.repeat_penalty = std::max(1.0f, r.repeat_penalty);
    if (r.top_p <= 0.0f || r.top_p > 1.0f) r.top_p = 1.0f;
    return r;
}

static std::string extract_complete_utf8(std::string& buf) {
    if (buf.empty()) return "";
    size_t len = buf.size();
    size_t cut = len;
    size_t back_max = std::min<size_t>(3, len);
    for (size_t back = 1; back <= back_max; ++back) {
        size_t pos = len - back;
        unsigned char c = (unsigned char)buf[pos];
        if ((c & 0xC0) == 0x80) continue;
        size_t expected = 0;
        if (c >= 0xC2 && c <= 0xDF) expected = 2;
        else if (c >= 0xE0 && c <= 0xEF) expected = 3;
        else if (c >= 0xF0 && c <= 0xF4) expected = 4;
        if (expected > back) cut = pos;
        break;
    }
    std::string out = buf.substr(0, cut);
    buf.erase(0, cut);
    return out;
}

static bool send_all(int fd, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = send(fd, data + sent, len - sent, MSG_NOSIGNAL);
        if (n <= 0) return false;
        sent += (size_t)n;
    }
    return true;
}

static void send_http(int fd, int code, const char* status, const char* ctype, const std::string& body, bool head_only = false) {
    char hdr[512];
    int hn = snprintf(hdr, sizeof(hdr),
                      "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nAccess-Control-Allow-Origin: *\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n",
                      code, status, ctype, body.size());
    send_all(fd, hdr, (size_t)hn);
    if (!head_only && !body.empty()) {
        send_all(fd, body.data(), body.size());
    }
}

struct HttpRequest {
    std::string method;
    std::string path;
    std::string body;
    int error_code = 0;
};

static constexpr size_t MAX_HTTP_HDR_BYTES = 64 * 1024;
static constexpr size_t MAX_HTTP_BODY_BYTES = 8 * 1024 * 1024;

static bool recv_line(int fd, std::string& pending, std::string& out_line) {
    char tmp[4096];
    for (;;) {
        size_t pos = pending.find('\n');
        if (pos != std::string::npos) {
            out_line = pending.substr(0, pos + 1);
            pending.erase(0, pos + 1);
            return true;
        }
        if (pending.size() > 65536) return false;
        ssize_t n = recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) return false;
        pending.append(tmp, (size_t)n);
    }
}

static HttpRequest read_http_req(int fd) {
    HttpRequest req;
    std::string buf;
    buf.reserve(4096);
    char tmp[4096];
    size_t hdr_end = std::string::npos;
    while (hdr_end == std::string::npos) {
        ssize_t n = recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) return req;
        buf.append(tmp, (size_t)n);
        hdr_end = buf.find("\r\n\r\n");
        if (hdr_end == std::string::npos && buf.size() > MAX_HTTP_HDR_BYTES) {
            req.error_code = 431;
            return req;
        }
    }
    if (hdr_end > MAX_HTTP_HDR_BYTES) {
        req.error_code = 431;
        return req;
    }
    std::string hdrs = buf.substr(0, hdr_end);
    std::istringstream iss(hdrs);
    iss >> req.method >> req.path;
    size_t qpos = req.path.find('?');
    if (qpos != std::string::npos) req.path.resize(qpos);
    size_t clen = 0;
    bool has_clen = false;
    bool is_chunked = false;
    bool expect_100 = false;
    std::string line;
    while (std::getline(iss, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        std::string low = line;
        for (char& c : low) if (c >= 'A' && c <= 'Z') c = (char)(c + 32);
        if (low.rfind("content-length:", 0) == 0) {
            std::string val = low.substr(15);
            size_t s = val.find_first_not_of(" \t");
            size_t e = val.find_last_not_of(" \t");
            if (s == std::string::npos) { req.error_code = 400; return req; }
            val = val.substr(s, e - s + 1);
            try {
                size_t idx = 0;
                unsigned long long parsed = std::stoull(val, &idx);
                if (idx != val.size()) { req.error_code = 400; return req; }
                clen = (size_t)parsed;
                has_clen = true;
            } catch (...) {
                req.error_code = 400;
                return req;
            }
            if (clen > MAX_HTTP_BODY_BYTES) { req.error_code = 413; return req; }
        } else if (low.rfind("transfer-encoding:", 0) == 0 && low.find("chunked") != std::string::npos) {
            is_chunked = true;
        } else if (low.rfind("expect:", 0) == 0 && low.find("100-continue") != std::string::npos) {
            expect_100 = true;
        }
    }
    if (expect_100) {
        send_all(fd, "HTTP/1.1 100 Continue\r\n\r\n", 25);
    }
    std::string pending = buf.substr(hdr_end + 4);
    if (is_chunked) {
        std::string out;
        std::string sz_line;
        for (;;) {
            if (!recv_line(fd, pending, sz_line)) { req.error_code = 400; return req; }
            while (!sz_line.empty() && (sz_line.back() == '\n' || sz_line.back() == '\r' || sz_line.back() == ' ' || sz_line.back() == '\t')) sz_line.pop_back();
            size_t semi = sz_line.find(';');
            if (semi != std::string::npos) sz_line.resize(semi);
            if (sz_line.empty()) { req.error_code = 400; return req; }
            size_t chunk_sz = 0;
            try {
                size_t idx = 0;
                chunk_sz = (size_t)std::stoull(sz_line, &idx, 16);
                if (idx != sz_line.size()) { req.error_code = 400; return req; }
            } catch (...) {
                req.error_code = 400;
                return req;
            }
            if (chunk_sz == 0) {
                std::string tr;
                while (recv_line(fd, pending, tr)) {
                    if (tr == "\r\n" || tr == "\n") break;
                }
                break;
            }
            if (out.size() + chunk_sz > MAX_HTTP_BODY_BYTES) { req.error_code = 413; return req; }
            while (pending.size() < chunk_sz) {
                ssize_t n = recv(fd, tmp, sizeof(tmp), 0);
                if (n <= 0) { req.error_code = 400; return req; }
                pending.append(tmp, (size_t)n);
            }
            out.append(pending, 0, chunk_sz);
            pending.erase(0, chunk_sz);
            std::string crlf;
            if (!recv_line(fd, pending, crlf)) { req.error_code = 400; return req; }
        }
        req.body = std::move(out);
    } else if (has_clen) {
        if (pending.size() > clen) pending.resize(clen);
        while (pending.size() < clen) {
            ssize_t n = recv(fd, tmp, sizeof(tmp), 0);
            if (n <= 0) { req.error_code = 400; return req; }
            size_t need = clen - pending.size();
            pending.append(tmp, std::min((size_t)n, need));
        }
        req.body = std::move(pending);
    }
    return req;
}

struct StreamState {
    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
    std::string finish_reason = "stop";
    std::vector<int32_t> out_toks;
    std::vector<int32_t> pending_stream;
};

static void handle_client(int fd, Engine* engine) {
    ClientGuard guard;
    try {
        HttpRequest hreq = read_http_req(fd);
        if (hreq.error_code == 431) {
            send_http(fd, 431, "Request Header Fields Too Large", "application/json", "{\"error\":\"headers too large\"}");
            close(fd); return;
        }
        if (hreq.error_code == 413) {
            send_http(fd, 413, "Payload Too Large", "application/json", "{\"error\":\"payload too large\"}");
            close(fd); return;
        }
        if (hreq.error_code == 400) {
            send_http(fd, 400, "Bad Request", "application/json", "{\"error\":\"malformed http request\"}");
            close(fd); return;
        }
        const std::string& method = hreq.method;
        const std::string& path = hreq.path;
        const std::string& body = hreq.body;
        if (method.empty()) { close(fd); return; }
        bool is_head = (method == "HEAD");

        if (method == "OPTIONS") {
            const char* resp =
                "HTTP/1.1 204 No Content\r\n"
                "Access-Control-Allow-Origin: *\r\n"
                "Access-Control-Allow-Methods: GET, POST, HEAD, OPTIONS\r\n"
                "Access-Control-Allow-Headers: *\r\n"
                "Content-Length: 0\r\n"
                "Connection: close\r\n\r\n";
            send_all(fd, resp, std::strlen(resp));
            close(fd); return;
        }

        if ((method == "GET" || is_head) && path == "/health") {
            send_http(fd, 200, "OK", "application/json", "{\"status\":\"ok\"}", is_head);
            close(fd); return;
        }
        if ((method == "GET" || is_head) && (path == "/v1/models" || path == "/models")) {
            send_http(fd, 200, "OK", "application/json",
                      "{\"object\":\"list\",\"data\":[{\"id\":\"hy-mt3-1.8b\",\"object\":\"model\",\"created\":1735000000,\"owned_by\":\"hymt3-rt\"}]}",
                      is_head);
            close(fd); return;
        }
        if ((method == "GET" || is_head) && path == "/metrics") {
            const auto& st = engine->stats();
            std::ostringstream os;
            os << "llamacpp:prompt_tokens_total " << st.prompt_tokens_total.load() << "\n"
               << "llamacpp:prompt_tokens_cached_total " << st.prompt_tokens_cached_total.load() << "\n"
               << "llamacpp:tokens_predicted_total " << st.tokens_predicted_total.load() << "\n"
               << "hymt3_rt_decode_steps " << st.decode_steps.load() << "\n"
               << "hymt3_rt_prefill_steps " << st.prefill_steps.load() << "\n"
               << "hymt3_rt_prefill_seconds_total " << st.prefill_us.load() / 1e6 << "\n"
               << "hymt3_rt_decode_seconds_total " << st.decode_us.load() / 1e6 << "\n"
               << "hymt3_rt_max_batch " << engine->max_batch() << "\n"
               << "hymt3_rt_graph_launches " << st.graph_launches.load() << "\n"
               << "hymt3_rt_graph_recaptures " << st.graph_recaptures.load() << "\n"
               << "hymt3_rt_requests_completed " << st.requests_completed.load() << "\n"
               << "hymt3_rt_requests_cancelled " << st.requests_cancelled.load() << "\n"
               << "hymt3_rt_radix_pages_cached " << st.radix_pages_cached.load() << "\n"
               << "hymt3_rt_radix_pages_free " << st.radix_pages_free.load() << "\n"
               << "hymt3_rt_radix_pages_pinned " << st.radix_pages_pinned.load() << "\n";
            send_http(fd, 200, "OK", "text/plain", os.str(), is_head);
            close(fd); return;
        }
        if (method == "POST" && (path == "/v1/chat/completions" || path == "/chat/completions")) {
            ParsedReq pr;
            try {
                pr = parse_chat_req(body);
            } catch (const std::exception& e) {
                send_http(fd, 400, "Bad Request", "application/json", std::string("{\"error\":\"") + json_esc(e.what()) + "\"}");
                close(fd); return;
            }
            if (pr.messages.empty()) {
                send_http(fd, 400, "Bad Request", "application/json", "{\"error\":\"messages must not be empty\"}");
                close(fd); return;
            }
            std::string prompt_str = format_chat_prompt(pr.messages, true);
            auto prompt_ids = engine->tokenizer().encode(prompt_str, true);
            if (prompt_ids.empty() || (int)prompt_ids.size() >= MAX_SEQ - 16) {
                send_http(fd, 400, "Bad Request", "application/json", "{\"error\":\"prompt length out of range\"}");
                close(fd); return;
            }
            long created = (long)std::time(nullptr);
            static std::atomic<uint64_t> rid_seq{1};
            uint64_t rid_num = rid_seq.fetch_add(1);
            std::string rid = "chatcmpl-hymt3rt-" + std::to_string(rid_num);

            auto req = std::make_shared<GenRequest>();
            req->prompt_ids = std::move(prompt_ids);
            req->max_tokens = std::min(pr.max_tokens, MAX_SEQ - 1 - (int)req->prompt_ids.size());
            req->ignore_eos = pr.ignore_eos;
            req->temperature = pr.temperature;
            req->top_k = pr.top_k;
            req->top_p = pr.top_p;
            req->repeat_penalty = pr.repeat_penalty;
            req->seed = pr.has_seed ? pr.seed : (0x9e3779b97f4a7c15ull ^ (rid_num * 0xbf58476d1ce4e5b9ull));
            req->stop_strings = std::move(pr.stop);

            auto st = std::make_shared<StreamState>();
            req->on_token = [st, is_stream = pr.stream](int32_t tok, bool is_done, const char* fr) {
                std::lock_guard<std::mutex> lk(st->mu);
                if (tok >= 0) {
                    st->out_toks.push_back(tok);
                    if (is_stream) st->pending_stream.push_back(tok);
                }
                if (is_done) { st->done = true; if (fr) st->finish_reason = fr; }
                st->cv.notify_one();
            };

            engine->submit(req);

            if (pr.stream) {
                std::string hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n";
                if (!send_all(fd, hdr.data(), hdr.size())) {
                    req->cancelled.store(true, std::memory_order_relaxed);
                    close(fd); return;
                }
                std::string utf8_buf;
                bool client_gone = false;
                for (;;) {
                    std::vector<int32_t> batch;
                    bool fin = false;
                    std::string fr;
                    {
                        std::unique_lock<std::mutex> lk(st->mu);
                        st->cv.wait(lk, [&] { return st->done || !st->pending_stream.empty(); });
                        batch.swap(st->pending_stream);
                        fin = st->done; fr = st->finish_reason;
                    }
                    for (int32_t t : batch) {
                        utf8_buf += engine->tokenizer().decode_token(t, true);
                        std::string delta = extract_complete_utf8(utf8_buf);
                        if (!delta.empty()) {
                            std::string ev = "data: {\"id\":\"" + rid + "\",\"object\":\"chat.completion.chunk\",\"created\":"
                                + std::to_string(created) + ",\"model\":\"" + json_esc(pr.model)
                                + "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" + json_esc(delta)
                                + "\"},\"finish_reason\":null}]}\n\n";
                            if (!send_all(fd, ev.data(), ev.size())) {
                                req->cancelled.store(true, std::memory_order_relaxed);
                                client_gone = true;
                                break;
                            }
                        }
                    }
                    if (client_gone) break;
                    if (fin) {
                        if (!utf8_buf.empty()) {
                            std::string ev = "data: {\"id\":\"" + rid + "\",\"object\":\"chat.completion.chunk\",\"created\":"
                                + std::to_string(created) + ",\"model\":\"" + json_esc(pr.model)
                                + "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" + json_esc(utf8_buf)
                                + "\"},\"finish_reason\":null}]}\n\n";
                            if (!send_all(fd, ev.data(), ev.size())) break;
                            utf8_buf.clear();
                        }
                        int pt = req->prompt_tokens, ct = req->completion_tokens, cn = req->cached_tokens;
                        int pn = pt - cn;
                        std::ostringstream os;
                        os << "data: {\"id\":\"" << rid << "\",\"object\":\"chat.completion.chunk\",\"created\":" << created
                           << ",\"model\":\"" << json_esc(pr.model)
                           << "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" << fr << "\"}],"
                           << "\"usage\":{\"prompt_tokens\":" << pt << ",\"completion_tokens\":" << ct
                           << ",\"total_tokens\":" << (pt + ct) << ",\"prompt_tokens_details\":{\"cached_tokens\":" << cn << "}},"
                           << "\"timings\":{\"cache_n\":" << cn << ",\"prompt_n\":" << pn
                           << ",\"prompt_ms\":" << req->prompt_ms << ",\"predicted_n\":" << ct
                           << ",\"predicted_ms\":" << req->decode_ms
                           << ",\"predicted_per_second\":" << (req->decode_ms > 0 ? ct * 1000.0 / req->decode_ms : 0.0)
                           << "}}\n\ndata: [DONE]\n\n";
                        std::string ev = os.str();
                        send_all(fd, ev.data(), ev.size());
                        break;
                    }
                }
                close(fd); return;
            } else {
                std::unique_lock<std::mutex> lk(st->mu);
                st->cv.wait(lk, [&] { return st->done; });
                if (st->finish_reason == "error") {
                    send_http(fd, 500, "Internal Server Error", "application/json", "{\"error\":\"engine error\"}");
                    close(fd); return;
                }
                std::string content = engine->tokenizer().decode(st->out_toks, true);
                int pt = req->prompt_tokens, ct = req->completion_tokens, cn = req->cached_tokens;
                int pn = pt - cn;
                std::ostringstream os;
                os << "{\"id\":\"" << rid << "\",\"object\":\"chat.completion\",\"created\":" << created
                   << ",\"model\":\"" << json_esc(pr.model) << "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\""
                   << json_esc(content) << "\"},\"finish_reason\":\"" << st->finish_reason << "\"}],"
                   << "\"usage\":{\"prompt_tokens\":" << pt << ",\"completion_tokens\":" << ct
                   << ",\"total_tokens\":" << (pt + ct) << ",\"prompt_tokens_details\":{\"cached_tokens\":" << cn << "}},"
                   << "\"timings\":{\"cache_n\":" << cn << ",\"prompt_n\":" << pn
                   << ",\"prompt_ms\":" << req->prompt_ms << ",\"predicted_n\":" << ct
                   << ",\"predicted_ms\":" << req->decode_ms
                   << ",\"predicted_per_second\":" << (req->decode_ms > 0 ? ct * 1000.0 / req->decode_ms : 0.0) << "}}";
                send_http(fd, 200, "OK", "application/json", os.str());
                close(fd); return;
            }
        }
        send_http(fd, 404, "Not Found", "application/json", "{\"error\":\"not found\"}", is_head);
    } catch (const std::exception& e) {
        send_http(fd, 500, "Internal Server Error", "application/json", std::string("{\"error\":\"") + json_esc(e.what()) + "\"}");
    } catch (...) {
        send_http(fd, 500, "Internal Server Error", "application/json", "{\"error\":\"internal server error\"}");
    }
    close(fd);
}

int main(int argc, char** argv) {
    std::string model_path = std::getenv("HYMT3_MODEL") ? std::getenv("HYMT3_MODEL") : "";
    std::string cache_path = std::getenv("HYMT3_CACHE") ? std::getenv("HYMT3_CACHE") : "";
    std::string host = "127.0.0.1";
    int port = 8082;
    int max_batch = 16;
    bool sched_lpt = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-h" || a == "--help") {
            fprintf(stderr,
                    "Usage: %s --model <path.gguf> [--cache <tile16.bin>] [--host 127.0.0.1] [--port 8082] [--max-batch 16] [--sched fifo|lpt]\n"
                    "Env:   HYMT3_MODEL, HYMT3_CACHE\n",
                    argv[0]);
            return 0;
        } else if (a == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--cache" && i + 1 < argc) cache_path = argv[++i];
        else if (a == "--host" && i + 1 < argc) host = argv[++i];
        else if (a == "--port" && i + 1 < argc) port = std::stoi(argv[++i]);
        else if (a == "--max-batch" && i + 1 < argc) max_batch = std::stoi(argv[++i]);
        else if (a == "--sched" && i + 1 < argc) {
            std::string s = argv[++i];
            sched_lpt = (s == "lpt");
        }
    }
    if (model_path.empty()) {
        fprintf(stderr, "Error: --model <path.gguf> (or HYMT3_MODEL) is required. Use --help for usage.\n");
        return 2;
    }
    std::signal(SIGPIPE, SIG_IGN);
    std::signal(SIGINT, on_sig);
    std::signal(SIGTERM, on_sig);

    Engine engine(model_path, cache_path, max_batch, sched_lpt);

    int sfd = socket(AF_INET, SOCK_STREAM, 0);
    int opt = 1;
    setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    inet_pton(AF_INET, host.c_str(), &addr.sin_addr);
    if (bind(sfd, (sockaddr*)&addr, sizeof(addr)) != 0) { perror("bind"); return 1; }
    if (listen(sfd, 128) != 0) { perror("listen"); return 1; }
    fprintf(stderr, "[hymt3-rt] listening on http://%s:%d (max_batch=%d sched=%s)\n",
            host.c_str(), port, max_batch, sched_lpt ? "lpt" : "fifo");

    while (!g_shutdown.load()) {
        fd_set fds; FD_ZERO(&fds); FD_SET(sfd, &fds);
        timeval tv{0, 200000};
        if (select(sfd + 1, &fds, nullptr, nullptr, &tv) > 0) {
            int cfd = accept(sfd, nullptr, nullptr);
            if (cfd >= 0) {
                timeval rtv{30, 0};
                timeval stv{60, 0};
                setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &rtv, sizeof(rtv));
                setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &stv, sizeof(stv));
                std::thread(handle_client, cfd, &engine).detach();
            }
        }
    }
    close(sfd);
    for (int i = 0; i < 500 && g_active_clients.load(std::memory_order_relaxed) > 0; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return 0;
}
