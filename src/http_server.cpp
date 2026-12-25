// ============================================================================
// qwen4-http — Native C++20 Bare-Metal HTTP/1.1 Keep-Alive + SSE Server
// for alibaba/Qwen4-35B-A3B (Native BF16 MoE + MTP + Prefix Cache)
//
// Zero Python in the hot decode/SSE loop / 3-Way Parallel Cold Start /
// Native Tiktoken Detokenizer / MAX_SLOTS=8 Continuous Batching + HETERO_BATCH /
// Full OpenAI (/v1/chat/completions, /v1/completions, /v1/models, /health)
// + Anthropic (/v1/messages NS+SSE) API compatibility.
// ============================================================================
#include "tiktoken_detok.hpp"
#include "metal_bridge.h"
#include "mm_sidecar_client.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

extern "C" {
void* q4m_create(const char* model_dir, const char* metallib_path, uint32_t max_ctx);
void q4m_destroy(void* handle);
int32_t q4m_max_slots();
uint32_t q4m_max_ctx(void* handle);
int32_t q4m_can_admit(void* handle, uint32_t need_toks);
void q4m_get_stats(void* handle, uint64_t* cycles, uint64_t* proposed, uint64_t* accepted, uint64_t* emitted);
int32_t q4m_slot_prefill_ex(
    void* handle, int32_t slot,
    const int32_t* prompt_ids, uint32_t prompt_len,
    uint32_t max_new_tokens,
    float temp, int32_t top_k, float top_p, uint64_t seed,
    uint32_t* cached_tokens_out, double* prefill_ms_out, int32_t* first_tok_out
);
int32_t q4m_slot_prefill_mm(
    void* handle, int32_t slot,
    const int32_t* prompt_ids, uint32_t prompt_len,
    const int32_t* mm_positions, const uint16_t* mm_embeds_bf16, uint32_t num_mm_tokens,
    const int32_t* position_ids_3d, int32_t has_pos3d, int32_t mrope_delta,
    uint32_t max_new_tokens,
    float temp, int32_t top_k, float top_p, uint64_t seed,
    double* prefill_ms_out, int32_t* first_tok_out
);
int32_t q4m_batch_prefill_cold_ex(
    void* handle, const int32_t* slot_ids, const int32_t* prompt_flat, const uint32_t* lens,
    const uint32_t* max_new_arr, int32_t B,
    const float* temps, const int32_t* top_ks, const float* top_ps, const uint64_t* seeds,
    int32_t* first_toks_out, double* prefill_ms_out
);
void q4m_save_exact_prefix(void* handle, int32_t slot);
void q4m_slot_release(void* handle, int32_t slot);
int32_t q4m_step_c1(
    void* handle, int32_t slot, int32_t rem_tokens,
    int32_t depth, uint32_t v_draft,
    int32_t* emitted_out, int32_t* emitted_cnt_out
);
int32_t q4m_step_batch(
    void* handle, const int32_t* slot_ids, int32_t B,
    uint32_t v_draft,
    int32_t* emitted_flat_out,
    int32_t* emitted_cnts_out
);
}

static constexpr int32_t EOS_EOT         = 248044;
static constexpr int32_t EOS_IM_END      = 248046;
static constexpr int32_t TOK_THINK_OPEN  = 248068;
static constexpr int32_t TOK_THINK_CLOSE = 248069;

static inline bool is_stop_id(int32_t t) {
    return t == EOS_IM_END || t == EOS_EOT;
}

static std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out.append("\\\""); break;
            case '\\': out.append("\\\\"); break;
            case '\b': out.append("\\b"); break;
            case '\f': out.append("\\f"); break;
            case '\n': out.append("\\n"); break;
            case '\r': out.append("\\r"); break;
            case '\t': out.append("\\t"); break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                    out.append(buf);
                } else {
                    out.push_back((char)c);
                }
        }
    }
    return out;
}

static std::string gen_hex_id(const char* prefix, size_t nhex) {
    static std::atomic<uint64_t> ctr{1};
    uint64_t x = (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count() ^
                 (ctr.fetch_add(1, std::memory_order_relaxed) * 0x9e3779b97f4a7c15ull);
    static const char hex[] = "0123456789abcdef";
    std::string s(prefix);
    for (size_t i = 0; i < nhex; ++i) {
        x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
        s.push_back(hex[(x * 0x2545F4914F6CDD1Dull >> 60) & 0xF]);
    }
    return s;
}

// ============================================================================
// Minimal JSON value extractor for flat helper response line
// ============================================================================
struct ParsedReq {
    bool ok = false;
    std::string error;
    std::vector<int32_t> ids;
    bool in_think = false;
    bool stream = false;
    int max_tokens = 512;
    float temperature = 0.6f;
    float top_p = 0.95f;
    int top_k = 20;
    uint64_t seed = 42;
    std::string model = "Qwen4-35B-A3B";
    std::vector<std::string> stop;
};

static bool find_key(const std::string& s, const char* key, size_t& val_pos) {
    std::string pat = std::string("\"") + key + "\":";
    size_t p = s.find(pat);
    if (p == std::string::npos) return false;
    p += pat.size();
    while (p < s.size() && (s[p] == ' ' || s[p] == '\t')) p++;
    val_pos = p;
    return p < s.size();
}

static std::string parse_json_str(const std::string& s, size_t& pos) {
    std::string out;
    if (pos >= s.size() || s[pos] != '"') return out;
    pos++;
    while (pos < s.size()) {
        char c = s[pos++];
        if (c == '"') break;
        if (c == '\\' && pos < s.size()) {
            char e = s[pos++];
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u':
                    if (pos + 4 <= s.size()) {
                        unsigned cp = (unsigned)std::strtoul(s.substr(pos, 4).c_str(), nullptr, 16);
                        pos += 4;
                        if (cp < 0x80) out.push_back((char)cp);
                        else if (cp < 0x800) {
                            out.push_back((char)(0xC0 | (cp >> 6)));
                            out.push_back((char)(0x80 | (cp & 0x3F)));
                        } else {
                            out.push_back((char)(0xE0 | (cp >> 12)));
                            out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
                            out.push_back((char)(0x80 | (cp & 0x3F)));
                        }
                    }
                    break;
                default: out.push_back(e); break;
            }
        } else {
            out.push_back(c);
        }
    }
    return out;
}

static ParsedReq parse_helper_resp(const std::string& line) {
    ParsedReq r;
    size_t p = 0;
    if (!find_key(line, "ok", p)) { r.error = "malformed helper response"; return r; }
    r.ok = (line.compare(p, 4, "true") == 0);
    if (!r.ok) {
        if (find_key(line, "error", p)) r.error = parse_json_str(line, p);
        else r.error = "tokenizer error";
        return r;
    }
    if (find_key(line, "in_think", p)) r.in_think = (line.compare(p, 4, "true") == 0);
    if (find_key(line, "stream", p)) r.stream = (line.compare(p, 4, "true") == 0);
    if (find_key(line, "max_tokens", p)) r.max_tokens = std::atoi(line.c_str() + p);
    if (find_key(line, "temperature", p)) r.temperature = std::strtof(line.c_str() + p, nullptr);
    if (find_key(line, "top_p", p)) r.top_p = std::strtof(line.c_str() + p, nullptr);
    if (find_key(line, "top_k", p)) r.top_k = std::atoi(line.c_str() + p);
    if (find_key(line, "seed", p)) r.seed = std::strtoull(line.c_str() + p, nullptr, 10);
    if (find_key(line, "model", p)) r.model = parse_json_str(line, p);
    if (find_key(line, "ids", p) && line[p] == '[') {
        p++;
        const char* cur = line.c_str() + p;
        const char* end = line.c_str() + line.size();
        while (cur < end) {
            while (cur < end && (*cur == ' ' || *cur == ',' || *cur == '\t')) cur++;
            if (cur >= end || *cur == ']') break;
            char* nxt = nullptr;
            long v = std::strtol(cur, &nxt, 10);
            if (nxt == cur) break;
            r.ids.push_back((int32_t)v);
            cur = nxt;
        }
    }
    if (find_key(line, "stop", p) && line[p] == '[') {
        p++;
        while (p < line.size()) {
            while (p < line.size() && (line[p] == ' ' || line[p] == ',')) p++;
            if (p >= line.size() || line[p] == ']') break;
            if (line[p] == '"') {
                std::string st = parse_json_str(line, p);
                if (!st.empty()) r.stop.push_back(std::move(st));
            } else break;
        }
    }
    return r;
}

class TokenizerPipe {
public:
    pid_t pid_ = -1;
    int to_fd_ = -1;
    FILE* from_fp_ = nullptr;
    std::mutex mu_;

    ~TokenizerPipe() { stop(); }

    bool spawn(const std::string& py_bin, const std::string& script, const std::string& model_dir) {
        int pin[2], pout[2];
        if (pipe(pin) != 0 || pipe(pout) != 0) return false;
        pid_t pid = fork();
        if (pid < 0) return false;
        if (pid == 0) {
            dup2(pin[0], STDIN_FILENO);
            dup2(pout[1], STDOUT_FILENO);
            close(pin[0]); close(pin[1]);
            close(pout[0]); close(pout[1]);
            const char* argv[] = {py_bin.c_str(), "-u", script.c_str(), model_dir.c_str(), nullptr};
            execv(py_bin.c_str(), (char* const*)argv);
            _exit(127);
        }
        close(pin[0]);
        close(pout[1]);
        pid_ = pid;
        to_fd_ = pin[1];
        from_fp_ = fdopen(pout[0], "r");
        return from_fp_ != nullptr;
    }

    bool wait_ready() {
        std::string line = read_line();
        if (line.find("\"ready\": true") != std::string::npos || line.find("\"ready\":true") != std::string::npos) {
            std::fprintf(stderr, "[qwen4-http] Prompt tokenizer helper READY (pid=%d)\n", (int)pid_);
            return true;
        }
        std::fprintf(stderr, "[qwen4-http] Tokenizer helper failed: %s\n", line.c_str());
        return false;
    }

    ParsedReq parse(const char* endpoint, const std::string& raw_body) {
        std::lock_guard<std::mutex> lk(mu_);
        std::string req = std::string("{\"endpoint\":\"") + endpoint + "\",\"body\":\"" + json_escape(raw_body) + "\"}\n";
        const char* p = req.data();
        size_t rem = req.size();
        while (rem > 0) {
            ssize_t w = write(to_fd_, p, rem);
            if (w < 0 && errno == EINTR) continue;
            if (w <= 0) { ParsedReq r; r.error = "tokenizer pipe write failed"; return r; }
            p += w; rem -= (size_t)w;
        }
        std::string line = read_line();
        if (line.empty()) { ParsedReq r; r.error = "tokenizer pipe EOF"; return r; }
        return parse_helper_resp(line);
    }

    void stop() {
        if (to_fd_ >= 0) { close(to_fd_); to_fd_ = -1; }
        if (from_fp_) { fclose(from_fp_); from_fp_ = nullptr; }
        if (pid_ > 0) {
            kill(pid_, SIGTERM);
            waitpid(pid_, nullptr, 0);
            pid_ = -1;
        }
    }

private:
    std::string read_line() {
        if (!from_fp_) return {};
        std::string out;
        char buf[8192];
        while (fgets(buf, sizeof(buf), from_fp_)) {
            out.append(buf);
            if (!out.empty() && out.back() == '\n') break;
        }
        return out;
    }
};

// Move 37 R7: 4-Worker Pre-Warmed TokenizerPool (parallel cold spawn + sticky Worker-0 for >=4KB BPE prefix LRU!)
class TokenizerPool {
public:
    static constexpr int N_WORKERS = 4;
    TokenizerPipe workers_[N_WORKERS];
    std::atomic<uint32_t> rr_{0};

    bool spawn_and_wait(const std::string& py_bin, const std::string& script, const std::string& model_dir) {
        for (int i = 0; i < N_WORKERS; ++i) {
            if (!workers_[i].spawn(py_bin, script, model_dir)) return false;
        }
        bool ok = true;
        for (int i = 0; i < N_WORKERS; ++i) {
            if (!workers_[i].wait_ready()) ok = false;
        }
        return ok;
    }

    ParsedReq parse(const char* endpoint, const std::string& raw_body) {
        // Route long prompts (>=4 KiB) stickily to Worker 0 so warm 4K/16K prompts ALWAYS hit Level-2 BPE LRU!
        int idx = (raw_body.size() >= 4096) ? 0 : (int)(rr_.fetch_add(1, std::memory_order_relaxed) % (uint32_t)N_WORKERS);
        return workers_[idx].parse(endpoint, raw_body);
    }

    void stop() {
        for (int i = 0; i < N_WORKERS; ++i) workers_[i].stop();
    }
};

// ============================================================================
// Continuous Batching GPU Scheduler (MAX_SLOTS=8, ZERO Python in decode loop!)
// ============================================================================
struct TokEvent {
    bool is_done = false;
    int32_t tok_id = 0;
    std::string finish_reason;
    int prompt_tokens = 0;
    int completion_tokens = 0;
    int cached_tokens = 0;
};

struct ActiveReq {
    std::vector<int32_t> prompt_ids;
    // Multimodal payload (populated ONLY when is_mm == true; 0 bytes for text-only!)
    bool is_mm = false;
    std::vector<int32_t>  mm_positions;
    std::vector<uint16_t> mm_embeds_bf16;
    bool has_position_ids_3d = false;
    std::vector<int32_t>  position_ids_3d;
    int32_t mrope_delta = 0;

    int max_tokens = 512;
    float temperature = 0.6f;
    int top_k = 20;
    float top_p = 0.95f;
    uint64_t seed = 42;
    int slot = -1;
    uint32_t cached_tokens = 0;
    int gen_count = 0;
    bool finished = false;
    std::atomic<bool> cancelled{false};
    std::string finish_reason = "length";

    std::mutex q_mu;
    std::condition_variable q_cv;
    std::deque<TokEvent> q;

    void push_tok(int32_t id) {
        {
            std::lock_guard<std::mutex> lk(q_mu);
            q.push_back(TokEvent{false, id, {}, 0, 0, 0});
        }
        q_cv.notify_one();
    }

    void push_done(const std::string& reason, int pt, int ct, int cached) {
        {
            std::lock_guard<std::mutex> lk(q_mu);
            q.push_back(TokEvent{true, 0, reason, pt, ct, cached});
        }
        q_cv.notify_one();
    }

    TokEvent pop() {
        std::unique_lock<std::mutex> lk(q_mu);
        q_cv.wait(lk, [&]() { return !q.empty(); });
        TokEvent ev = std::move(q.front());
        q.pop_front();
        return ev;
    }

    bool pop_wait(TokEvent& out, int timeout_ms) {
        std::unique_lock<std::mutex> lk(q_mu);
        if (!q_cv.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&]() { return !q.empty(); })) {
            return false;
        }
        out = std::move(q.front());
        q.pop_front();
        return true;
    }
};

class Scheduler {
public:
    void* handle_ = nullptr;
    int max_slots_ = 8;
    uint32_t max_ctx_ = 1048576;
    int mtp_depth_ = 3;
    uint32_t v_draft_ = 98304;
    std::atomic<bool> stop_{false};
    std::atomic<int> inflight_http_{0};

    std::mutex p_mu_;
    std::condition_variable p_cv_;
    std::deque<std::shared_ptr<ActiveReq>> pending_;
    std::thread worker_;

    void start(void* handle, int mtp_depth, uint32_t v_draft) {
        handle_ = handle;
        max_slots_ = q4m_max_slots();
        max_ctx_ = q4m_max_ctx(handle);
        mtp_depth_ = mtp_depth;
        v_draft_ = v_draft;
        worker_ = std::thread([this]() { run_loop(); });
    }

    void stop() {
        stop_.store(true);
        p_cv_.notify_all();
        if (worker_.joinable()) worker_.join();
    }

    void submit(std::shared_ptr<ActiveReq> req) {
        {
            std::lock_guard<std::mutex> lk(p_mu_);
            pending_.push_back(std::move(req));
        }
        p_cv_.notify_one();
    }

private:
    bool emit_tok(ActiveReq& req, int32_t tok_id) {
        if (req.cancelled.load(std::memory_order_relaxed)) {
            req.finished = true;
            req.finish_reason = "stop";
            return true;
        }
        if (is_stop_id(tok_id)) {
            req.finished = true;
            req.finish_reason = "stop";
            return true;
        }
        req.gen_count++;
        req.push_tok(tok_id);
        if (req.gen_count >= req.max_tokens) {
            req.finished = true;
            req.finish_reason = "length";
            return true;
        }
        return false;
    }

    void finish_req(std::shared_ptr<ActiveReq> req, std::map<int, std::shared_ptr<ActiveReq>>& active) {
        if (req->slot >= 0) {
            q4m_slot_release(handle_, req->slot);
            active.erase(req->slot);
            req->slot = -1;
        }
        req->push_done(req->finish_reason, (int)req->prompt_ids.size(), req->gen_count, (int)req->cached_tokens);
    }

    void admit_pending(std::map<int, std::shared_ptr<ActiveReq>>& active) {
        std::vector<std::shared_ptr<ActiveReq>> batch_cands;
        std::vector<std::shared_ptr<ActiveReq>> single_cands;
        int avail = max_slots_ - (int)active.size();
        if (avail <= 0) return;

        auto req_need_toks = [&](const ActiveReq& req) -> uint32_t {
            uint64_t need = (uint64_t)req.prompt_ids.size() + (uint64_t)std::max(1, req.max_tokens) + 128ull;
            return (uint32_t)std::min<uint64_t>(max_ctx_, need);
        };

        uint32_t batch_toks = 0;
        {
            std::lock_guard<std::mutex> lk(p_mu_);
            while (!pending_.empty() && (int)(batch_cands.size() + single_cands.size()) < avail) {
                auto& front = pending_.front();
                if (front->cancelled.load(std::memory_order_relaxed)) {
                    auto req = std::move(front);
                    pending_.pop_front();
                    req->finish_reason = "stop";
                    req->push_done("stop", (int)req->prompt_ids.size(), 0, 0);
                    continue;
                }
                uint32_t need = req_need_toks(*front);
                if (!q4m_can_admit(handle_, need)) {
                    // Elastic KV pool currently lacks a contiguous span of `need` tokens;
                    // wait cleanly without starving this head-of-line request!
                    break;
                }
                auto req = std::move(front);
                pending_.pop_front();
                size_t pl = req->prompt_ids.size();
                if (!req->is_mm && pl >= 17 && pl <= 255 && req->max_tokens <= 3600 &&
                    batch_toks + (uint32_t)pl + 2u * ((uint32_t)batch_cands.size() + 1u) <= 6144u) {
                    batch_toks += (uint32_t)pl;
                    batch_cands.push_back(std::move(req));
                } else {
                    single_cands.push_back(std::move(req));
                    // Re-check elastic KV pool after single prefill if it is large (> 4K)
                    if (need > 4096u) break;
                }
            }
        }

        // Move 37 R4: True Batched Cold Prefill when >= 2 short cold prompts arrive together (1 weight pass instead of B!)
        if (batch_cands.size() >= 2) {
            int B = (int)batch_cands.size();
            std::vector<int32_t> sids(B), flat_ids;
            std::vector<uint32_t> lens(B), max_news(B);
            std::vector<float> temps(B), top_ps(B);
            std::vector<int32_t> top_ks(B), first_toks(B, 0);
            std::vector<uint64_t> seeds(B);
            flat_ids.reserve(batch_toks);

            for (int b = 0; b < B; ++b) {
                int free_slot = -1;
                for (int s = 0; s < max_slots_; ++s) {
                    if (active.find(s) == active.end()) { free_slot = s; break; }
                }
                sids[b] = free_slot;
                batch_cands[b]->slot = free_slot;
                active[free_slot] = batch_cands[b];
                lens[b] = (uint32_t)batch_cands[b]->prompt_ids.size();
                max_news[b] = (uint32_t)std::max(1, batch_cands[b]->max_tokens);
                flat_ids.insert(flat_ids.end(), batch_cands[b]->prompt_ids.begin(), batch_cands[b]->prompt_ids.end());
                temps[b] = batch_cands[b]->temperature;
                top_ks[b] = batch_cands[b]->top_k;
                top_ps[b] = batch_cands[b]->top_p;
                seeds[b] = batch_cands[b]->seed;
            }
            double pms = 0.0;
            int32_t rc = q4m_batch_prefill_cold_ex(
                handle_, sids.data(), flat_ids.data(), lens.data(), max_news.data(), B,
                temps.data(), top_ks.data(), top_ps.data(), seeds.data(),
                first_toks.data(), &pms
            );
            std::fprintf(stderr, "[batch_prefill] B=%d total_toks=%u gpu_ms=%.1f\n", B, batch_toks, pms);
            for (int b = 0; b < B; ++b) {
                auto& req = batch_cands[b];
                if (rc != 0) {
                    req->finish_reason = "error";
                    finish_req(req, active);
                    continue;
                }
                req->cached_tokens = 0;
                if (emit_tok(*req, first_toks[b])) {
                    finish_req(req, active);
                }
            }
        } else if (batch_cands.size() == 1) {
            single_cands.push_back(std::move(batch_cands[0]));
        }

        for (auto& req : single_cands) {
            uint32_t need = req_need_toks(*req);
            if (!q4m_can_admit(handle_, need)) {
                std::lock_guard<std::mutex> lk(p_mu_);
                pending_.push_front(std::move(req));
                break;
            }
            int free_slot = -1;
            for (int s = 0; s < max_slots_; ++s) {
                if (active.find(s) == active.end()) { free_slot = s; break; }
            }
            if (free_slot < 0) {
                std::lock_guard<std::mutex> lk(p_mu_);
                pending_.push_front(std::move(req));
                break;
            }
            req->slot = free_slot;
            active[free_slot] = req;

            uint32_t cached = 0;
            double pms = 0.0;
            int32_t first_tok = 0;
            int32_t rc = 0;
            if (req->is_mm) {
                rc = q4m_slot_prefill_mm(
                    handle_, free_slot,
                    req->prompt_ids.data(), (uint32_t)req->prompt_ids.size(),
                    req->mm_positions.empty() ? nullptr : req->mm_positions.data(),
                    req->mm_embeds_bf16.empty() ? nullptr : req->mm_embeds_bf16.data(),
                    (uint32_t)req->mm_positions.size(),
                    req->has_position_ids_3d ? req->position_ids_3d.data() : nullptr,
                    req->has_position_ids_3d ? 1 : 0,
                    req->mrope_delta,
                    (uint32_t)std::max(1, req->max_tokens),
                    req->temperature, req->top_k, req->top_p, req->seed,
                    &pms, &first_tok
                );
                // Free large multimodal buffers immediately after prefill!
                std::vector<uint16_t>().swap(req->mm_embeds_bf16);
                std::vector<int32_t>().swap(req->mm_positions);
                std::vector<int32_t>().swap(req->position_ids_3d);
                std::fprintf(stderr, "[prefill_mm] slot=%d pt=%zu mrope_delta=%d gpu_ms=%.1f\n",
                             free_slot, req->prompt_ids.size(), req->mrope_delta, pms);
            } else {
                rc = q4m_slot_prefill_ex(
                    handle_, free_slot,
                    req->prompt_ids.data(), (uint32_t)req->prompt_ids.size(),
                    (uint32_t)std::max(1, req->max_tokens),
                    req->temperature, req->top_k, req->top_p, req->seed,
                    &cached, &pms, &first_tok
                );
            }
            if (rc == -2) {
                // KV pool busy: put back at front of queue cleanly!
                active.erase(free_slot);
                req->slot = -1;
                std::lock_guard<std::mutex> lk(p_mu_);
                pending_.push_front(std::move(req));
                break;
            }
            if (rc != 0) {
                req->finish_reason = "error";
                finish_req(req, active);
                continue;
            }
            if (!req->is_mm && req->prompt_ids.size() >= 512) {
                std::fprintf(stderr, "[prefill] slot=%d pt=%zu cached=%u gpu_ms=%.1f\n",
                             free_slot, req->prompt_ids.size(), cached, pms);
            }
            req->cached_tokens = cached;
            bool finished_now = emit_tok(*req, first_tok);
            if (!req->is_mm && req->prompt_ids.size() >= 512 && req->temperature <= 0.0f && cached < req->prompt_ids.size()) {
                q4m_save_exact_prefix(handle_, free_slot);
            }
            if (finished_now) {
                finish_req(req, active);
            }
        }
    }

    void run_loop() {
        mm_set_qos_interactive();
        std::map<int, std::shared_ptr<ActiveReq>> active;
        int32_t emitted_c1[128];
        int32_t emitted_cnt = 0;
        int32_t slot_arr[64];
        int32_t emitted_batch[256];
        int32_t cnts_batch[64];

        while (!stop_.load()) {
            if (active.empty()) {
                std::unique_lock<std::mutex> lk(p_mu_);
                p_cv_.wait_for(lk, std::chrono::milliseconds(50), [&]() { return stop_.load() || !pending_.empty(); });
                if (stop_.load()) break;
                if (pending_.empty()) continue;
            }

            // Burst coalesce (up to 8.0 ms in 200us steps) ONLY when more HTTP requests are actively tokenizing!
            // Zero wait (0.00ms) for c1 (pending == inflight_http == 1); coalesces full c4/c8 into ONE prefill_batch_cold pass!
            // Move 37 R5 TokGuard: ZERO sleep (0.000ms!) on steady-state decode AND c1!
            // Only coalesce when new HTTP requests are actively arriving / tokenizing!
            if ((int)active.size() < max_slots_) {
                int pend_0 = 0;
                {
                    std::lock_guard<std::mutex> lk(p_mu_);
                    pend_0 = (int)pending_.size();
                }
                int infl_0 = inflight_http_.load(std::memory_order_relaxed);
                bool need_coalesce = (infl_0 > (int)active.size() + pend_0) || (active.empty() && pend_0 >= 2 && pend_0 < max_slots_);
                if (need_coalesce) {
                    int quiet_ticks = 0;
                    int last_seen = (int)active.size() + pend_0;
                    for (int w = 0; w < 160; ++w) {
                        int pend_n = 0;
                        {
                            std::lock_guard<std::mutex> lk(p_mu_);
                            pend_n = (int)pending_.size();
                        }
                        int infl = inflight_http_.load(std::memory_order_relaxed);
                        int tot = (int)active.size() + pend_n;
                        if (tot >= max_slots_) break;
                        if (tot >= infl) {
                            if (!active.empty() || infl <= 1) break;
                            if (tot == last_seen) {
                                if (++quiet_ticks >= 12) break; // 1.6ms quiet on cold multi-client burst
                            } else {
                                quiet_ticks = 0;
                                last_seen = tot;
                            }
                        } else {
                            quiet_ticks = 0;
                            last_seen = tot;
                        }
                        std::this_thread::sleep_for(std::chrono::microseconds(200));
                    }
                }
            }

            admit_pending(active);
            if (active.empty()) continue;

            // Drop any cancelled slots before stepping
            for (auto it = active.begin(); it != active.end(); ) {
                if (it->second->cancelled.load(std::memory_order_relaxed)) {
                    auto req = it->second;
                    ++it;
                    req->finish_reason = "stop";
                    finish_req(req, active);
                } else {
                    ++it;
                }
            }
            if (active.empty()) continue;

            if (active.size() == 1) {
                auto it = active.begin();
                int slot = it->first;
                auto req = it->second;
                int rem = req->max_tokens - req->gen_count;
                q4m_step_c1(handle_, slot, rem, mtp_depth_, v_draft_, emitted_c1, &emitted_cnt);
                if (emitted_cnt <= 0) {
                    req->finish_reason = "length";
                    finish_req(req, active);
                } else {
                    for (int i = 0; i < emitted_cnt; ++i) {
                        if (emit_tok(*req, emitted_c1[i])) {
                            finish_req(req, active);
                            break;
                        }
                    }
                }
            } else {
                int B = 0;
                for (auto& kv : active) slot_arr[B++] = kv.first;
                q4m_step_batch(handle_, slot_arr, B, v_draft_, emitted_batch, cnts_batch);
                for (int i = 0; i < B; ++i) {
                    auto it = active.find(slot_arr[i]);
                    if (it == active.end()) continue;
                    auto req = it->second;
                    int cnt = cnts_batch[i];
                    if (cnt <= 0) {
                        req->finish_reason = "length";
                        finish_req(req, active);
                        continue;
                    }
                    for (int k = 0; k < cnt; ++k) {
                        if (emit_tok(*req, emitted_batch[i * 4 + k])) {
                            finish_req(req, active);
                            break;
                        }
                    }
                }
            }
        }
    }
};

// ============================================================================
// Socket Helpers (Keep-Alive HTTP/1.1 + Zero-Copy Chunked SSE)
// ============================================================================
static bool send_all(int fd, const char* data, size_t len) {
    while (len > 0) {
        ssize_t w = send(fd, data, len, MSG_NOSIGNAL);
        if (w <= 0) return false;
        data += w;
        len -= (size_t)w;
    }
    return true;
}

static bool send_chunk(int fd, const std::string& payload) {
    char hdr[32];
    int hlen = std::snprintf(hdr, sizeof(hdr), "%zx\r\n", payload.size());
    std::string frame;
    frame.reserve((size_t)hlen + payload.size() + 2);
    frame.append(hdr, (size_t)hlen);
    frame.append(payload);
    frame.append("\r\n");
    return send_all(fd, frame.data(), frame.size());
}

static void send_json_resp(int fd, int status, const char* status_txt, const std::string& body, bool keep_alive) {
    char hdr[512];
    int hlen = std::snprintf(
        hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: application/json\r\n"
        "Content-Length: %zu\r\n"
        "Connection: %s\r\n\r\n",
        status, status_txt, body.size(), keep_alive ? "keep-alive" : "close"
    );
    send_all(fd, hdr, (size_t)hlen);
    send_all(fd, body.data(), body.size());
}

static bool start_sse_resp(int fd, bool keep_alive) {
    char hdr[512];
    int hlen = std::snprintf(
        hdr, sizeof(hdr),
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream\r\n"
        "Cache-Control: no-cache\r\n"
        "Transfer-Encoding: chunked\r\n"
        "Connection: %s\r\n\r\n",
        keep_alive ? "keep-alive" : "close"
    );
    return send_all(fd, hdr, (size_t)hlen);
}

static bool end_sse_resp(int fd) {
    return send_all(fd, "0\r\n\r\n", 5);
}

struct ServerCtx {
    void* handle = nullptr;
    qwen4::TiktokenDetokenizer detok;
    TokenizerPool tok_pipe;
    std::unique_ptr<mm_sidecar::Client> mm_client; // Lazy — 0 boot cost & 0 RSS for text-only!
    Scheduler sched;
    std::string model_name = "Qwen4-35B-A3B";
    uint32_t max_ctx = 1048576;
};

static std::atomic<bool> g_shutdown{false};
static int g_listen_fd = -1;

static void handle_sig(int) {
    g_shutdown.store(true);
    if (g_listen_fd >= 0) close(g_listen_fd);
}

static constexpr size_t MAX_HTTP_BODY_BYTES = 256ull * 1024ull * 1024ull; // 256 MiB for multi-image/1M prompts

static bool read_http_request(int fd, std::string& rem_buf, std::string& method, std::string& path,
                              std::string& body, bool& keep_alive, bool& too_large) {
    too_large = false;
    char tmp[16384];
    size_t hdr_end = std::string::npos;
    while ((hdr_end = rem_buf.find("\r\n\r\n")) == std::string::npos) {
        ssize_t n = recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) return false;
        rem_buf.append(tmp, (size_t)n);
        if (rem_buf.size() > 1024 * 1024) return false; // 1 MiB header limit
    }
    std::string hdr = rem_buf.substr(0, hdr_end);
    size_t sp1 = hdr.find(' ');
    if (sp1 == std::string::npos) return false;
    size_t sp2 = hdr.find(' ', sp1 + 1);
    if (sp2 == std::string::npos) return false;
    method = hdr.substr(0, sp1);
    path = hdr.substr(sp1 + 1, sp2 - sp1 - 1);
    size_t qm = path.find('?');
    if (qm != std::string::npos) path.resize(qm);

    size_t content_len = 0;
    keep_alive = true;
    size_t pos = hdr.find("\r\n");
    while (pos != std::string::npos) {
        pos += 2;
        size_t nl = hdr.find("\r\n", pos);
        std::string line = (nl == std::string::npos) ? hdr.substr(pos) : hdr.substr(pos, nl - pos);
        size_t col = line.find(':');
        if (col != std::string::npos) {
            std::string k = line.substr(0, col);
            for (char& c : k) if (c >= 'A' && c <= 'Z') c += 32;
            std::string v = line.substr(col + 1);
            size_t vs = v.find_first_not_of(" \t");
            if (vs != std::string::npos) v = v.substr(vs);
            if (k == "content-length") content_len = (size_t)std::strtoull(v.c_str(), nullptr, 10);
            else if (k == "connection") {
                for (char& c : v) if (c >= 'A' && c <= 'Z') c += 32;
                if (v.find("close") != std::string::npos) keep_alive = false;
            }
        }
        pos = nl;
    }

    if (content_len > MAX_HTTP_BODY_BYTES) {
        too_large = true;
        keep_alive = false;
        return false;
    }

    size_t body_start = hdr_end + 4;
    if (rem_buf.capacity() < body_start + content_len) {
        rem_buf.reserve(body_start + content_len);
    }
    while (rem_buf.size() < body_start + content_len) {
        ssize_t n = recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) return false;
        rem_buf.append(tmp, (size_t)n);
    }
    body = rem_buf.substr(body_start, content_len);
    rem_buf.erase(0, body_start + content_len);
    return true;
}

// ============================================================================
// Qwen-XML & JSON <tool_call> Parser -> OpenAI structured tool_calls
// ============================================================================
struct ParsedToolCall {
    std::string name;
    std::string arguments_json;
};

static std::string tc_trim(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
    return s.substr(a, b - a);
}

static std::string tc_strip_edge_newline(const std::string& s) {
    size_t a = 0, b = s.size();
    if (a + 1 < b && s[a] == '\r' && s[a + 1] == '\n') a += 2;
    else if (a < b && s[a] == '\n') a += 1;
    if (b >= a + 2 && s[b - 2] == '\r' && s[b - 1] == '\n') b -= 2;
    else if (b > a && s[b - 1] == '\n') b -= 1;
    return s.substr(a, b - a);
}

static void tc_skip_ws(const std::string& s, size_t& p) {
    while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\r' || s[p] == '\n')) ++p;
}

static bool tc_parse_json_string(const std::string& s, size_t& p, std::string& out) {
    if (p >= s.size() || s[p] != '"') return false;
    ++p;
    out.clear();
    while (p < s.size()) {
        char c = s[p++];
        if (c == '"') return true;
        if (c == '\\') {
            if (p >= s.size()) return false;
            char e = s[p++];
            switch (e) {
                case '"':  out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/'); break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u': {
                    if (p + 4 > s.size()) return false;
                    unsigned cp = 0;
                    for (int k = 0; k < 4; ++k) {
                        char h = s[p++];
                        cp <<= 4;
                        if (h >= '0' && h <= '9') cp |= (unsigned)(h - '0');
                        else if (h >= 'a' && h <= 'f') cp |= (unsigned)(h - 'a' + 10);
                        else if (h >= 'A' && h <= 'F') cp |= (unsigned)(h - 'A' + 10);
                        else return false;
                    }
                    if (cp < 0x80u) {
                        out.push_back((char)cp);
                    } else if (cp < 0x800u) {
                        out.push_back((char)(0xC0u | (cp >> 6)));
                        out.push_back((char)(0x80u | (cp & 0x3Fu)));
                    } else {
                        out.push_back((char)(0xE0u | (cp >> 12)));
                        out.push_back((char)(0x80u | ((cp >> 6) & 0x3Fu)));
                        out.push_back((char)(0x80u | (cp & 0x3Fu)));
                    }
                    break;
                }
                default: return false;
            }
        } else {
            if ((unsigned char)c < 0x20u) return false;
            out.push_back(c);
        }
    }
    return false;
}

static bool tc_validate_json_value(const std::string& s, size_t& p, int depth) {
    if (depth > 64) return false;
    tc_skip_ws(s, p);
    if (p >= s.size()) return false;
    char c = s[p];
    if (c == '"') { std::string tmp; return tc_parse_json_string(s, p, tmp); }
    if (c == '{') {
        ++p; tc_skip_ws(s, p);
        if (p < s.size() && s[p] == '}') { ++p; return true; }
        while (true) {
            tc_skip_ws(s, p);
            std::string k;
            if (!tc_parse_json_string(s, p, k)) return false;
            tc_skip_ws(s, p);
            if (p >= s.size() || s[p] != ':') return false;
            ++p;
            if (!tc_validate_json_value(s, p, depth + 1)) return false;
            tc_skip_ws(s, p);
            if (p >= s.size()) return false;
            if (s[p] == '}') { ++p; return true; }
            if (s[p] != ',') return false;
            ++p;
        }
    }
    if (c == '[') {
        ++p; tc_skip_ws(s, p);
        if (p < s.size() && s[p] == ']') { ++p; return true; }
        while (true) {
            if (!tc_validate_json_value(s, p, depth + 1)) return false;
            tc_skip_ws(s, p);
            if (p >= s.size()) return false;
            if (s[p] == ']') { ++p; return true; }
            if (s[p] != ',') return false;
            ++p;
        }
    }
    if (s.compare(p, 4, "true") == 0)  { p += 4; return true; }
    if (s.compare(p, 5, "false") == 0) { p += 5; return true; }
    if (s.compare(p, 4, "null") == 0)  { p += 4; return true; }
    if (c == '-' || (c >= '0' && c <= '9')) {
        if (s[p] == '-') ++p;
        if (p >= s.size()) return false;
        if (s[p] == '0') ++p;
        else if (s[p] >= '1' && s[p] <= '9') { while (p < s.size() && s[p] >= '0' && s[p] <= '9') ++p; }
        else return false;
        if (p < s.size() && s[p] == '.') {
            ++p;
            if (p >= s.size() || s[p] < '0' || s[p] > '9') return false;
            while (p < s.size() && s[p] >= '0' && s[p] <= '9') ++p;
        }
        if (p < s.size() && (s[p] == 'e' || s[p] == 'E')) {
            ++p;
            if (p < s.size() && (s[p] == '+' || s[p] == '-')) ++p;
            if (p >= s.size() || s[p] < '0' || s[p] > '9') return false;
            while (p < s.size() && s[p] >= '0' && s[p] <= '9') ++p;
        }
        return true;
    }
    return false;
}

static bool tc_is_valid_json(const std::string& s) {
    size_t p = 0;
    if (!tc_validate_json_value(s, p, 0)) return false;
    tc_skip_ws(s, p);
    return p == s.size();
}

static std::string tc_encode_param_value(const std::string& raw) {
    if (!raw.empty()) {
        std::string trimmed = tc_trim(raw);
        if (!trimmed.empty() && trimmed[0] != '"' && tc_is_valid_json(trimmed)) return trimmed;
    }
    return "\"" + json_escape(raw) + "\"";
}

static bool tc_parse_function_xml(const std::string& body, bool allow_unclosed, ParsedToolCall& out) {
    size_t fpos = body.find("<function=");
    if (fpos == std::string::npos) return false;
    size_t fgt = body.find('>', fpos + 10);
    if (fgt == std::string::npos) return false;
    std::string fname = tc_trim(body.substr(fpos + 10, fgt - (fpos + 10)));
    if (fname.empty()) return false;
    size_t fend = body.find("</function>", fgt + 1);
    if (fend == std::string::npos) {
        if (!allow_unclosed) return false;
        fend = body.size();
    }
    std::string inner = body.substr(fgt + 1, fend - (fgt + 1));
    std::string args = "{";
    bool first = true;
    size_t pos = 0;
    while (pos < inner.size()) {
        size_t ppos = inner.find("<parameter=", pos);
        if (ppos == std::string::npos) break;
        size_t pgt = inner.find('>', ppos + 11);
        if (pgt == std::string::npos) break;
        std::string key = tc_trim(inner.substr(ppos + 11, pgt - (ppos + 11)));
        size_t pend = inner.find("</parameter>", pgt + 1);
        size_t val_end = (pend != std::string::npos) ? pend : inner.size();
        std::string raw_val = tc_strip_edge_newline(inner.substr(pgt + 1, val_end - (pgt + 1)));
        if (!key.empty()) {
            if (!first) args.push_back(',');
            first = false;
            args.push_back('"');
            args.append(json_escape(key));
            args.append("\":");
            args.append(tc_encode_param_value(raw_val));
        }
        pos = (pend != std::string::npos) ? (pend + 12) : inner.size();
    }
    args.push_back('}');
    out.name = std::move(fname);
    out.arguments_json = std::move(args);
    return true;
}

static bool tc_parse_json_call(const std::string& body, ParsedToolCall& out) {
    std::string s = tc_trim(body);
    if (s.empty() || s[0] != '{') return false;
    size_t p = 1;
    std::string name;
    std::string args = "{}";
    while (p < s.size()) {
        tc_skip_ws(s, p);
        if (p >= s.size() || s[p] == '}') break;
        if (s[p] == ',') { ++p; continue; }
        std::string key;
        if (!tc_parse_json_string(s, p, key)) return false;
        tc_skip_ws(s, p);
        if (p >= s.size() || s[p] != ':') return false;
        ++p;
        tc_skip_ws(s, p);
        size_t vstart = p;
        if (!tc_validate_json_value(s, p, 0)) return false;
        size_t vend = p;
        if (key == "name") {
            size_t sp = vstart;
            tc_parse_json_string(s, sp, name);
        } else if (key == "arguments" || key == "args") {
            if (vstart < vend && s[vstart] == '{') {
                args = s.substr(vstart, vend - vstart);
            } else if (vstart < vend && s[vstart] == '"') {
                size_t sp = vstart;
                std::string unesc;
                if (tc_parse_json_string(s, sp, unesc)) {
                    std::string tr = tc_trim(unesc);
                    if (!tr.empty() && tr[0] == '{' && tc_is_valid_json(tr)) args = std::move(tr);
                }
            }
        }
    }
    if (name.empty()) return false;
    out.name = std::move(name);
    out.arguments_json = std::move(args);
    return true;
}

static void extract_qwen_tool_calls(
    const std::string& text,
    std::string& clean_content,
    std::vector<ParsedToolCall>& calls
) {
    calls.clear();
    std::vector<std::pair<size_t, size_t>> spans;
    size_t pos = 0;
    while (pos < text.size()) {
        size_t op = text.find("<tool_call>", pos);
        if (op == std::string::npos) break;
        size_t cl = text.find("</tool_call>", op + 11);
        size_t body_end = (cl != std::string::npos) ? cl : text.size();
        size_t span_end = (cl != std::string::npos) ? (cl + 12) : text.size();
        std::string inner = text.substr(op + 11, body_end - (op + 11));
        ParsedToolCall tc;
        if (tc_parse_function_xml(inner, true, tc) || tc_parse_json_call(inner, tc)) {
            calls.push_back(std::move(tc));
            spans.emplace_back(op, span_end);
            pos = span_end;
        } else {
            pos = op + 11;
        }
    }
    std::string rem;
    rem.reserve(text.size());
    size_t cur = 0;
    for (const auto& sp : spans) {
        if (sp.first > cur) rem.append(text, cur, sp.first - cur);
        cur = sp.second;
    }
    if (cur < text.size()) rem.append(text, cur, text.size() - cur);

    std::vector<std::pair<size_t, size_t>> fspans;
    pos = 0;
    while (pos < rem.size()) {
        size_t op = rem.find("<function=", pos);
        if (op == std::string::npos) break;
        size_t cl = rem.find("</function>", op + 10);
        if (cl == std::string::npos) break;
        size_t span_end = cl + 11;
        std::string block = rem.substr(op, span_end - op);
        ParsedToolCall tc;
        if (tc_parse_function_xml(block, false, tc)) {
            calls.push_back(std::move(tc));
            fspans.emplace_back(op, span_end);
            pos = span_end;
        } else {
            pos = op + 10;
        }
    }
    if (calls.empty()) { clean_content = text; return; }
    clean_content.clear();
    clean_content.reserve(rem.size());
    cur = 0;
    for (const auto& sp : fspans) {
        if (sp.first > cur) clean_content.append(rem, cur, sp.first - cur);
        cur = sp.second;
    }
    if (cur < rem.size()) clean_content.append(rem, cur, rem.size() - cur);
    size_t b = clean_content.size();
    while (b > 0 && (clean_content[b - 1] == ' ' || clean_content[b - 1] == '\t' ||
                     clean_content[b - 1] == '\r' || clean_content[b - 1] == '\n')) --b;
    clean_content.resize(b);
    bool all_ws = true;
    for (char c : clean_content) {
        if (c != ' ' && c != '\t' && c != '\r' && c != '\n') { all_ws = false; break; }
    }
    if (all_ws) clean_content.clear();
}

static std::string format_tool_calls_json(const std::vector<ParsedToolCall>& calls, bool streaming) {
    std::string out = "[";
    for (size_t i = 0; i < calls.size(); ++i) {
        if (i > 0) out.push_back(',');
        out.push_back('{');
        if (streaming) out.append("\"index\":").append(std::to_string(i)).append(",");
        out.append("\"id\":\"call_").append(std::to_string(i))
           .append("\",\"type\":\"function\",\"function\":{\"name\":\"")
           .append(json_escape(calls[i].name)).append("\",\"arguments\":\"")
           .append(json_escape(calls[i].arguments_json)).append("\"}}");
    }
    out.push_back(']');
    return out;
}

struct ToolStreamFilter {
    bool in_tool = false;
    bool saw_non_ws = false;
    std::string pending;
    std::string tool_buf;

    static size_t partial_tag_suffix(const std::string& s) {
        static constexpr const char* TAGS[2] = {"<tool_call>", "<function="};
        static constexpr size_t LENS[2] = {11, 10};
        size_t best = 0;
        for (int t = 0; t < 2; ++t) {
            size_t max_k = s.size() < (LENS[t] - 1) ? s.size() : (LENS[t] - 1);
            for (size_t k = max_k; k > best; --k) {
                if (s.compare(s.size() - k, k, TAGS[t], k) == 0) { best = k; break; }
            }
        }
        return best;
    }

    std::string push(const std::string& chunk) {
        if (chunk.empty()) return {};
        if (in_tool) { tool_buf.append(chunk); return {}; }
        pending.append(chunk);
        size_t p1 = pending.find("<tool_call>");
        size_t p2 = pending.find("<function=");
        size_t pos = p1 < p2 ? p1 : p2;
        if (pos != std::string::npos) {
            std::string pre = pending.substr(0, pos);
            tool_buf.append(pending, pos, std::string::npos);
            pending.clear();
            in_tool = true;
            if (!saw_non_ws) {
                bool pre_all_ws = true;
                for (char c : pre) {
                    if (c != ' ' && c != '\t' && c != '\r' && c != '\n') { pre_all_ws = false; break; }
                }
                if (pre_all_ws) return {};
                saw_non_ws = true;
            }
            return pre;
        }
        if (!saw_non_ws) {
            size_t first_non_ws = 0;
            while (first_non_ws < pending.size() &&
                   (pending[first_non_ws] == ' ' || pending[first_non_ws] == '\t' ||
                    pending[first_non_ws] == '\r' || pending[first_non_ws] == '\n')) ++first_non_ws;
            if (first_non_ws == pending.size()) return {};
            size_t hold = partial_tag_suffix(pending);
            if (pending.size() - hold <= first_non_ws) return {};
            saw_non_ws = true;
        }
        size_t hold = partial_tag_suffix(pending);
        size_t emit_len = pending.size() - hold;
        if (emit_len == 0) return {};
        std::string out = pending.substr(0, emit_len);
        pending.erase(0, emit_len);
        return out;
    }

    void finish(std::string& tail_content, std::vector<ParsedToolCall>& calls) {
        tail_content.clear();
        calls.clear();
        if (!in_tool) {
            tail_content = std::move(pending);
            pending.clear();
            return;
        }
        extract_qwen_tool_calls(tool_buf, tail_content, calls);
        tool_buf.clear();
    }
};

static void handle_client(int fd, ServerCtx* srv) {
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    struct timeval tv{1800, 0};
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

    std::string rem_buf;
    while (!g_shutdown.load()) {
        std::string method, path, body;
        bool keep_alive = true;
        bool too_large = false;
        if (!read_http_request(fd, rem_buf, method, path, body, keep_alive, too_large)) {
            if (too_large) {
                send_json_resp(fd, 413, "Payload Too Large",
                               "{\"error\":{\"message\":\"request body exceeds 256 MiB limit\",\"type\":\"invalid_request_error\"}}",
                               false);
            }
            break;
        }

        if (method == "GET" && path == "/health") {
            uint64_t cyc = 0, prop = 0, acc = 0, em = 0;
            q4m_get_stats(srv->handle, &cyc, &prop, &acc, &em);
            double mean_em = cyc ? (double)em / (double)cyc : 0.0;
            double acc_pct = prop ? 100.0 * (double)acc / (double)prop : 0.0;
            char buf[640];
            std::snprintf(
                buf, sizeof(buf),
                "{\"status\":\"ok\",\"engine\":\"qwen4-metal\",\"model\":\"%s\",\"slots\":%d,"
                "\"max_ctx\":%u,\"vision\":true,"
                "\"mtp\":{\"cycles\":%llu,\"proposed\":%llu,\"accepted\":%llu,\"emitted\":%llu,"
                "\"mean_emit\":%.3f,\"accept_pct\":%.2f}}",
                json_escape(srv->model_name).c_str(), srv->sched.max_slots_,
                srv->max_ctx,
                (unsigned long long)cyc, (unsigned long long)prop,
                (unsigned long long)acc, (unsigned long long)em,
                mean_em, acc_pct
            );
            send_json_resp(fd, 200, "OK", buf, keep_alive);
            if (!keep_alive) break;
            continue;
        }
        if (method == "GET" && path == "/v1/models") {
            std::string resp = "{\"object\":\"list\",\"data\":[{\"id\":\"" + json_escape(srv->model_name) +
                               "\",\"object\":\"model\",\"owned_by\":\"qwen4-metal\"}]}";
            send_json_resp(fd, 200, "OK", resp, keep_alive);
            if (!keep_alive) break;
            continue;
        }
        if (method != "POST" || (path != "/v1/chat/completions" && path != "/v1/completions" && path != "/v1/messages")) {
            send_json_resp(fd, 404, "Not Found", "{\"error\":{\"message\":\"Not Found\"}}", keep_alive);
            if (!keep_alive) break;
            continue;
        }

        const char* ep = (path == "/v1/completions") ? "completions" :
                         (path == "/v1/messages")    ? "anthropic"   : "chat";
        srv->sched.inflight_http_.fetch_add(1, std::memory_order_relaxed);
        ParsedReq pr;
        auto req = std::make_shared<ActiveReq>();

        if (mm_sidecar::has_multimodal_content(body)) {
            if (path == "/v1/completions") {
                srv->sched.inflight_http_.fetch_sub(1, std::memory_order_relaxed);
                send_json_resp(fd, 400, "Bad Request",
                               "{\"error\":{\"message\":\"multimodal inputs require /v1/chat/completions or /v1/messages\",\"type\":\"invalid_request_error\"}}",
                               keep_alive);
                if (!keep_alive) break;
                continue;
            }
            mm_sidecar::MMResult mm = srv->mm_client->encode_raw_request(body, path.c_str());
            if (!mm.ok || mm.input_ids.empty()) {
                srv->sched.inflight_http_.fetch_sub(1, std::memory_order_relaxed);
                std::string err = "{\"error\":{\"message\":\"" + json_escape(mm.error.empty() ? "multimodal encode failed" : mm.error) + "\",\"type\":\"invalid_request_error\"}}";
                send_json_resp(fd, 400, "Bad Request", err, keep_alive);
                if (!keep_alive) break;
                continue;
            }
            pr.ok = true;
            pr.ids = std::move(mm.input_ids);
            pr.in_think = mm.parsed.in_thinking;
            pr.stream = mm.parsed.stream;
            pr.max_tokens = mm.parsed.max_tokens;
            pr.temperature = mm.parsed.temperature;
            pr.top_p = mm.parsed.top_p;
            pr.top_k = mm.parsed.top_k;
            pr.seed = mm.parsed.has_seed
                          ? mm.parsed.seed
                          : (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count();
            pr.model = mm.parsed.model.empty() ? srv->model_name : mm.parsed.model;
            pr.stop = std::move(mm.parsed.stop_strings);

            req->is_mm = (mm.num_mm_tokens > 0 || mm.has_position_ids_3d);
            req->mm_positions = std::move(mm.mm_positions);
            req->mm_embeds_bf16 = std::move(mm.mm_embeds_bf16);
            req->has_position_ids_3d = mm.has_position_ids_3d;
            req->position_ids_3d = std::move(mm.position_ids_3d);
            req->mrope_delta = mm.mrope_delta;
        } else {
            pr = srv->tok_pipe.parse(ep, body);
            if (!pr.ok || pr.ids.empty()) {
                srv->sched.inflight_http_.fetch_sub(1, std::memory_order_relaxed);
                std::string err = "{\"error\":{\"message\":\"" + json_escape(pr.error.empty() ? "empty prompt" : pr.error) + "\",\"type\":\"invalid_request_error\"}}";
                send_json_resp(fd, 400, "Bad Request", err, keep_alive);
                if (!keep_alive) break;
                continue;
            }
        }

        if (pr.ids.size() >= srv->max_ctx) {
            srv->sched.inflight_http_.fetch_sub(1, std::memory_order_relaxed);
            std::string err = "{\"error\":{\"message\":\"prompt_tokens (" + std::to_string(pr.ids.size()) +
                              ") must be less than max_ctx (" + std::to_string(srv->max_ctx) +
                              ")\",\"type\":\"invalid_request_error\"}}";
            send_json_resp(fd, 400, "Bad Request", err, keep_alive);
            if (!keep_alive) break;
            continue;
        }
        uint32_t avail_out = srv->max_ctx - (uint32_t)pr.ids.size();
        if (pr.max_tokens < 1) pr.max_tokens = 1;
        if ((uint32_t)pr.max_tokens > avail_out) pr.max_tokens = (int)avail_out;

        req->prompt_ids = std::move(pr.ids);
        req->max_tokens = pr.max_tokens;
        req->temperature = pr.temperature;
        req->top_k = pr.top_k;
        req->top_p = pr.top_p;
        req->seed = pr.seed;
        srv->sched.submit(req);

        std::string model_out = srv->model_name;
        long created = (long)std::time(nullptr);

        auto handle_stop_match = [&](std::string& accum, std::string& delta) -> bool {
            if (pr.stop.empty()) return false;
            accum.append(delta);
            for (const auto& st : pr.stop) {
                size_t p = accum.find(st);
                if (p != std::string::npos) {
                    size_t excess = accum.size() - p;
                    if (excess <= delta.size()) delta.resize(delta.size() - excess);
                    else delta.clear();
                    req->cancelled.store(true, std::memory_order_relaxed);
                    return true;
                }
            }
            return false;
        };

        if (path == "/v1/completions") {
            std::string cmpl_id = gen_hex_id("cmpl-", 16);
            std::string pending_bytes, stop_accum;
            if (!pr.stream) {
                std::string full_text;
                std::string fr = "length";
                int pt = 0, ct = 0, cached = 0;
                while (true) {
                    TokEvent ev = req->pop();
                    if (!ev.is_done) {
                        pending_bytes.append(srv->detok.token_bytes(ev.tok_id));
                        std::string piece = qwen4::TiktokenDetokenizer::flush_utf8(pending_bytes, false);
                        if (!piece.empty()) {
                            bool hit = handle_stop_match(stop_accum, piece);
                            full_text.append(piece);
                            if (hit) fr = "stop";
                        }
                    } else {
                        std::string tail = qwen4::TiktokenDetokenizer::flush_utf8(pending_bytes, true);
                        if (!tail.empty()) { handle_stop_match(stop_accum, tail); full_text.append(tail); }
                        if (fr != "stop") fr = ev.finish_reason;
                        pt = ev.prompt_tokens; ct = ev.completion_tokens; cached = ev.cached_tokens;
                        break;
                    }
                }
                std::string out = "{\"id\":\"" + cmpl_id + "\",\"object\":\"text_completion\",\"created\":" +
                    std::to_string(created) + ",\"model\":\"" + json_escape(model_out) +
                    "\",\"choices\":[{\"index\":0,\"text\":\"" + json_escape(full_text) +
                    "\",\"finish_reason\":\"" + fr + "\"}],\"usage\":{\"prompt_tokens\":" + std::to_string(pt) +
                    ",\"completion_tokens\":" + std::to_string(ct) + ",\"total_tokens\":" + std::to_string(pt + ct) +
                    ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(cached) + "}}}";
                send_json_resp(fd, 200, "OK", out, keep_alive);
            } else {
                bool ok_sock = start_sse_resp(fd, keep_alive);
                if (!ok_sock) req->cancelled.store(true);
                std::string fr = "length";
                while (true) {
                    TokEvent ev;
                    while (!req->pop_wait(ev, 5000)) {
                        if (ok_sock && !send_chunk(fd, ": keep-alive\n\n")) {
                            ok_sock = false;
                            req->cancelled.store(true);
                        }
                    }
                    if (!ev.is_done) {
                        pending_bytes.append(srv->detok.token_bytes(ev.tok_id));
                        std::string piece = qwen4::TiktokenDetokenizer::flush_utf8(pending_bytes, false);
                        if (!piece.empty()) {
                            bool hit = handle_stop_match(stop_accum, piece);
                            if (hit) fr = "stop";
                            if (!piece.empty() && ok_sock) {
                                std::string chunk = "data: {\"id\":\"" + cmpl_id + "\",\"object\":\"text_completion\",\"created\":" +
                                    std::to_string(created) + ",\"model\":\"" + json_escape(model_out) +
                                    "\",\"choices\":[{\"index\":0,\"text\":\"" + json_escape(piece) +
                                    "\",\"finish_reason\":null}]}\n\n";
                                if (!send_chunk(fd, chunk)) { ok_sock = false; req->cancelled.store(true); }
                            }
                        }
                    } else {
                        std::string tail = qwen4::TiktokenDetokenizer::flush_utf8(pending_bytes, true);
                        if (!tail.empty() && ok_sock) {
                            handle_stop_match(stop_accum, tail);
                            if (!tail.empty()) {
                                std::string chunk = "data: {\"id\":\"" + cmpl_id + "\",\"object\":\"text_completion\",\"created\":" +
                                    std::to_string(created) + ",\"model\":\"" + json_escape(model_out) +
                                    "\",\"choices\":[{\"index\":0,\"text\":\"" + json_escape(tail) +
                                    "\",\"finish_reason\":null}]}\n\n";
                                send_chunk(fd, chunk);
                            }
                        }
                        if (fr != "stop") fr = ev.finish_reason;
                        if (ok_sock) {
                            std::string end_c = "data: {\"id\":\"" + cmpl_id + "\",\"object\":\"text_completion\",\"created\":" +
                                std::to_string(created) + ",\"model\":\"" + json_escape(model_out) +
                                "\",\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":\"" + fr +
                                "\"}],\"usage\":{\"prompt_tokens\":" + std::to_string(ev.prompt_tokens) +
                                ",\"completion_tokens\":" + std::to_string(ev.completion_tokens) +
                                ",\"total_tokens\":" + std::to_string(ev.prompt_tokens + ev.completion_tokens) +
                                ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(ev.cached_tokens) + "}}}\n\n";
                            send_chunk(fd, end_c);
                            send_chunk(fd, "data: [DONE]\n\n");
                            end_sse_resp(fd);
                        }
                        break;
                    }
                }
            }
        } else if (path == "/v1/messages") {
            std::string msg_id = gen_hex_id("msg_", 20);
            bool in_think = pr.in_think;
            std::string pending_bytes, stop_accum;
            auto map_stop = [](const std::string& fr) -> const char* {
                return (fr == "stop") ? "end_turn" : "max_tokens";
            };
            if (!pr.stream) {
                std::string r_txt, c_txt, fr = "length";
                int pt = 0, ct = 0, cached = 0;
                while (true) {
                    TokEvent ev = req->pop();
                    if (!ev.is_done) {
                        if (ev.tok_id == TOK_THINK_OPEN) { in_think = true; continue; }
                        if (ev.tok_id == TOK_THINK_CLOSE) {
                            std::string fl = qwen4::TiktokenDetokenizer::flush_utf8(pending_bytes, true);
                            if (!fl.empty()) r_txt.append(fl);
                            in_think = false;
                            continue;
                        }
                        pending_bytes.append(srv->detok.token_bytes(ev.tok_id));
                        std::string piece = qwen4::TiktokenDetokenizer::flush_utf8(pending_bytes, false);
                        if (!piece.empty()) {
                            if (in_think) r_txt.append(piece);
                            else {
                                if (handle_stop_match(stop_accum, piece)) fr = "stop";
                                c_txt.append(piece);
                            }
                        }
                    } else {
                        std::string tail = qwen4::TiktokenDetokenizer::flush_utf8(pending_bytes, true);
                        if (!tail.empty()) {
                            if (in_think) r_txt.append(tail);
                            else { handle_stop_match(stop_accum, tail); c_txt.append(tail); }
                        }
                        if (fr != "stop") fr = ev.finish_reason;
                        pt = ev.prompt_tokens; ct = ev.completion_tokens; cached = ev.cached_tokens;
                        break;
                    }
                }
                std::string blocks = "[";
                if (!r_txt.empty()) blocks += "{\"type\":\"thinking\",\"thinking\":\"" + json_escape(r_txt) + "\"},";
                blocks += "{\"type\":\"text\",\"text\":\"" + json_escape(c_txt) + "\"}]";
                std::string out = "{\"id\":\"" + msg_id + "\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"" +
                    json_escape(model_out) + "\",\"content\":" + blocks + ",\"stop_reason\":\"" + map_stop(fr) +
                    "\",\"stop_sequence\":null,\"usage\":{\"input_tokens\":" + std::to_string(pt) +
                    ",\"output_tokens\":" + std::to_string(ct) + ",\"cache_read_input_tokens\":" + std::to_string(cached) + "}}";
                send_json_resp(fd, 200, "OK", out, keep_alive);
            } else {
                bool ok_sock = start_sse_resp(fd, keep_alive);
                if (!ok_sock) req->cancelled.store(true);
                auto emit_ev = [&](const char* name, const std::string& data) {
                    if (!ok_sock) return;
                    std::string s = std::string("event: ") + name + "\ndata: " + data + "\n\n";
                    if (!send_chunk(fd, s)) { ok_sock = false; req->cancelled.store(true); }
                };
                emit_ev("message_start", "{\"type\":\"message_start\",\"message\":{\"id\":\"" + msg_id +
                    "\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"" + json_escape(model_out) +
                    "\",\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{\"input_tokens\":" +
                    std::to_string(req->prompt_ids.size()) + ",\"output_tokens\":0}}}");
                int blk_idx = -1;
                int cur_type = 0; // 0=none, 1=thinking, 2=text
                auto open_blk = [&](int btype) {
                    if (cur_type == btype) return;
                    if (cur_type != 0) emit_ev("content_block_stop", "{\"type\":\"content_block_stop\",\"index\":" + std::to_string(blk_idx) + "}");
                    blk_idx++;
                    cur_type = btype;
                    if (btype == 1) emit_ev("content_block_start", "{\"type\":\"content_block_start\",\"index\":" + std::to_string(blk_idx) + ",\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\"}}");
                    else emit_ev("content_block_start", "{\"type\":\"content_block_start\",\"index\":" + std::to_string(blk_idx) + ",\"content_block\":{\"type\":\"text\",\"text\":\"\"}}");
                };
                std::string fr = "length";
                while (true) {
                    TokEvent ev;
                    while (!req->pop_wait(ev, 5000)) {
                        if (ok_sock && !send_chunk(fd, ": keep-alive\n\n")) {
                            ok_sock = false;
                            req->cancelled.store(true);
                        }
                    }
                    if (!ev.is_done) {
                        if (ev.tok_id == TOK_THINK_OPEN) { in_think = true; continue; }
                        if (ev.tok_id == TOK_THINK_CLOSE) {
                            std::string fl = qwen4::TiktokenDetokenizer::flush_utf8(pending_bytes, true);
                            if (!fl.empty()) {
                                open_blk(1);
                                emit_ev("content_block_delta", "{\"type\":\"content_block_delta\",\"index\":" + std::to_string(blk_idx) +
                                        ",\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"" + json_escape(fl) + "\"}}");
                            }
                            in_think = false;
                            continue;
                        }
                        pending_bytes.append(srv->detok.token_bytes(ev.tok_id));
                        std::string piece = qwen4::TiktokenDetokenizer::flush_utf8(pending_bytes, false);
                        if (!piece.empty()) {
                            if (in_think) {
                                open_blk(1);
                                emit_ev("content_block_delta", "{\"type\":\"content_block_delta\",\"index\":" + std::to_string(blk_idx) +
                                        ",\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"" + json_escape(piece) + "\"}}");
                            } else {
                                if (handle_stop_match(stop_accum, piece)) fr = "stop";
                                if (!piece.empty()) {
                                    open_blk(2);
                                    emit_ev("content_block_delta", "{\"type\":\"content_block_delta\",\"index\":" + std::to_string(blk_idx) +
                                            ",\"delta\":{\"type\":\"text_delta\",\"text\":\"" + json_escape(piece) + "\"}}");
                                }
                            }
                        }
                    } else {
                        std::string tail = qwen4::TiktokenDetokenizer::flush_utf8(pending_bytes, true);
                        if (!tail.empty()) {
                            if (in_think) {
                                open_blk(1);
                                emit_ev("content_block_delta", "{\"type\":\"content_block_delta\",\"index\":" + std::to_string(blk_idx) +
                                        ",\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"" + json_escape(tail) + "\"}}");
                            } else {
                                handle_stop_match(stop_accum, tail);
                                if (!tail.empty()) {
                                    open_blk(2);
                                    emit_ev("content_block_delta", "{\"type\":\"content_block_delta\",\"index\":" + std::to_string(blk_idx) +
                                            ",\"delta\":{\"type\":\"text_delta\",\"text\":\"" + json_escape(tail) + "\"}}");
                                }
                            }
                        }
                        if (cur_type == 0) open_blk(2);
                        emit_ev("content_block_stop", "{\"type\":\"content_block_stop\",\"index\":" + std::to_string(blk_idx) + "}");
                        if (fr != "stop") fr = ev.finish_reason;
                        emit_ev("message_delta", "{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"" +
                                std::string(map_stop(fr)) + "\",\"stop_sequence\":null},\"usage\":{\"output_tokens\":" +
                                std::to_string(ev.completion_tokens) + "}}");
                        emit_ev("message_stop", "{\"type\":\"message_stop\"}");
                        if (ok_sock) end_sse_resp(fd);
                        break;
                    }
                }
            }
        } else {
            // /v1/chat/completions
            std::string chat_id = gen_hex_id("chatcmpl-", 16);
            bool in_think = pr.in_think;
            std::string pending_bytes, stop_accum;
            if (!pr.stream) {
                std::string r_txt, c_txt, fr = "length";
                int pt = 0, ct = 0, cached = 0;
                while (true) {
                    TokEvent ev = req->pop();
                    if (!ev.is_done) {
                        if (ev.tok_id == TOK_THINK_OPEN) { in_think = true; continue; }
                        if (ev.tok_id == TOK_THINK_CLOSE) {
                            std::string fl = qwen4::TiktokenDetokenizer::flush_utf8(pending_bytes, true);
                            if (!fl.empty()) r_txt.append(fl);
                            in_think = false;
                            continue;
                        }
                        pending_bytes.append(srv->detok.token_bytes(ev.tok_id));
                        std::string piece = qwen4::TiktokenDetokenizer::flush_utf8(pending_bytes, false);
                        if (!piece.empty()) {
                            if (in_think) r_txt.append(piece);
                            else {
                                if (handle_stop_match(stop_accum, piece)) fr = "stop";
                                c_txt.append(piece);
                            }
                        }
                    } else {
                        std::string tail = qwen4::TiktokenDetokenizer::flush_utf8(pending_bytes, true);
                        if (!tail.empty()) {
                            if (in_think) r_txt.append(tail);
                            else { handle_stop_match(stop_accum, tail); c_txt.append(tail); }
                        }
                        if (fr != "stop") fr = ev.finish_reason;
                        pt = ev.prompt_tokens; ct = ev.completion_tokens; cached = ev.cached_tokens;
                        break;
                    }
                }
                std::string clean_c;
                std::vector<ParsedToolCall> parsed_calls;
                extract_qwen_tool_calls(c_txt, clean_c, parsed_calls);
                if (!parsed_calls.empty()) fr = "tool_calls";
                std::string msg = "{\"role\":\"assistant\",\"content\":\"" + json_escape(clean_c) + "\"";
                if (!r_txt.empty()) msg += ",\"reasoning_content\":\"" + json_escape(r_txt) + "\"";
                if (!parsed_calls.empty()) msg += ",\"tool_calls\":" + format_tool_calls_json(parsed_calls, false);
                msg += "}";
                std::string out = "{\"id\":\"" + chat_id + "\",\"object\":\"chat.completion\",\"created\":" +
                    std::to_string(created) + ",\"model\":\"" + json_escape(model_out) +
                    "\",\"choices\":[{\"index\":0,\"message\":" + msg + ",\"finish_reason\":\"" + fr +
                    "\"}],\"usage\":{\"prompt_tokens\":" + std::to_string(pt) + ",\"completion_tokens\":" +
                    std::to_string(ct) + ",\"total_tokens\":" + std::to_string(pt + ct) +
                    ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(cached) + "}}}";
                send_json_resp(fd, 200, "OK", out, keep_alive);
            } else {
                bool ok_sock = start_sse_resp(fd, keep_alive);
                if (!ok_sock) req->cancelled.store(true);
                bool first_delta = true;
                ToolStreamFilter tool_filter;
                auto emit_delta = [&](const char* field, const std::string& txt) {
                    if (!ok_sock || txt.empty()) return;
                    std::string chunk = "data: {\"id\":\"" + chat_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                        std::to_string(created) + ",\"model\":\"" + json_escape(model_out) +
                        "\",\"choices\":[{\"index\":0,\"delta\":{";
                    if (first_delta) { chunk.append("\"role\":\"assistant\","); first_delta = false; }
                    chunk.append("\"").append(field).append("\":\"").append(json_escape(txt))
                         .append("\"},\"finish_reason\":null}]}\n\n");
                    if (!send_chunk(fd, chunk)) { ok_sock = false; req->cancelled.store(true); }
                };
                std::string fr = "length";
                while (true) {
                    TokEvent ev;
                    while (!req->pop_wait(ev, 5000)) {
                        if (ok_sock && !send_chunk(fd, ": keep-alive\n\n")) {
                            ok_sock = false;
                            req->cancelled.store(true);
                        }
                    }
                    if (!ev.is_done) {
                        if (ev.tok_id == TOK_THINK_OPEN) { in_think = true; continue; }
                        if (ev.tok_id == TOK_THINK_CLOSE) {
                            std::string fl = qwen4::TiktokenDetokenizer::flush_utf8(pending_bytes, true);
                            emit_delta("reasoning_content", fl);
                            in_think = false;
                            continue;
                        }
                        pending_bytes.append(srv->detok.token_bytes(ev.tok_id));
                        std::string piece = qwen4::TiktokenDetokenizer::flush_utf8(pending_bytes, false);
                        if (!piece.empty()) {
                            if (in_think) emit_delta("reasoning_content", piece);
                            else {
                                if (handle_stop_match(stop_accum, piece)) fr = "stop";
                                std::string fd_out = tool_filter.push(piece);
                                if (!fd_out.empty()) emit_delta("content", fd_out);
                            }
                        }
                    } else {
                        std::string tail = qwen4::TiktokenDetokenizer::flush_utf8(pending_bytes, true);
                        if (!tail.empty()) {
                            if (in_think) emit_delta("reasoning_content", tail);
                            else {
                                handle_stop_match(stop_accum, tail);
                                std::string fd_out = tool_filter.push(tail);
                                if (!fd_out.empty()) emit_delta("content", fd_out);
                            }
                        }
                        if (fr != "stop") fr = ev.finish_reason;
                        std::string tail_content;
                        std::vector<ParsedToolCall> parsed_calls;
                        tool_filter.finish(tail_content, parsed_calls);
                        if (!tail_content.empty()) emit_delta("content", tail_content);
                        if (!parsed_calls.empty()) {
                            fr = "tool_calls";
                            if (ok_sock) {
                                std::string tc_c = "data: {\"id\":\"" + chat_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                                    std::to_string(created) + ",\"model\":\"" + json_escape(model_out) +
                                    "\",\"choices\":[{\"index\":0,\"delta\":{";
                                if (first_delta) { tc_c.append("\"role\":\"assistant\","); first_delta = false; }
                                tc_c.append("\"tool_calls\":").append(format_tool_calls_json(parsed_calls, true))
                                    .append("},\"finish_reason\":null}]}\n\n");
                                if (!send_chunk(fd, tc_c)) ok_sock = false;
                            }
                        }
                        if (ok_sock) {
                            std::string end_c = "data: {\"id\":\"" + chat_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                                std::to_string(created) + ",\"model\":\"" + json_escape(model_out) +
                                "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" + fr +
                                "\"}],\"usage\":{\"prompt_tokens\":" + std::to_string(ev.prompt_tokens) +
                                ",\"completion_tokens\":" + std::to_string(ev.completion_tokens) +
                                ",\"total_tokens\":" + std::to_string(ev.prompt_tokens + ev.completion_tokens) +
                                ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(ev.cached_tokens) + "}}}\n\n";
                            send_chunk(fd, end_c);
                            send_chunk(fd, "data: [DONE]\n\n");
                            end_sse_resp(fd);
                        }
                        break;
                    }
                }
            }
        }
        srv->sched.inflight_http_.fetch_sub(1, std::memory_order_relaxed);
        if (!keep_alive) break;
    }
    close(fd);
}

int main(int argc, char** argv) {
    auto t0 = std::chrono::steady_clock::now();
    std::string host = "0.0.0.0";
    int port = 8127;
    const char* home_env = std::getenv("HOME");
    std::string model_dir = std::getenv("MODEL_DIR") ? std::getenv("MODEL_DIR") : (std::string(home_env ? home_env : ".") + "/models/alibaba/Qwen4-35B-A3B");
    std::string model_name = "Qwen4-35B-A3B";
    std::string metallib = "build/qwen4.metallib";
    std::string py_bin = ".venv/bin/python";
    std::string helper_script = "tokenizer_helper.py";
    uint32_t max_ctx = 1048576;
    int mtp_depth = 3;
    uint32_t v_draft = 98304;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--host") host = next();
        else if (a == "--port") port = std::atoi(next().c_str());
        else if (a == "--model-dir") model_dir = next();
        else if (a == "--model-name") model_name = next();
        else if (a == "--metallib" || a == "--shader") metallib = next();
        else if (a == "--python") py_bin = next();
        else if (a == "--helper") helper_script = next();
        else if (a == "--max-ctx") max_ctx = (uint32_t)std::atoi(next().c_str());
        else if (a == "--mtp-depth") mtp_depth = std::atoi(next().c_str());
        else if (a == "--v-draft") v_draft = (uint32_t)std::atoi(next().c_str());
    }

    signal(SIGPIPE, SIG_IGN);
    signal(SIGTERM, handle_sig);
    signal(SIGINT, handle_sig);

    ServerCtx srv;
    srv.model_name = model_name;
    {
        mm_sidecar::Config mm_cfg;
        mm_cfg.model_dir = model_dir;
        srv.mm_client = std::make_unique<mm_sidecar::Client>(mm_cfg);
    }

    // Move 37 R4: 3-Way Parallel Cold Start (TiktokenDetok || tokenizer_helper.py || q4m_create!)
    bool detok_ok = false, tok_ok = false;
    std::thread t_detok([&]() { detok_ok = srv.detok.load(model_dir); });
    std::thread t_tok([&]() {
        tok_ok = srv.tok_pipe.spawn_and_wait(py_bin, helper_script, model_dir);
    });
    srv.handle = q4m_create(model_dir.c_str(), metallib.c_str(), max_ctx);
    t_detok.join();
    t_tok.join();

    if (!srv.handle || !detok_ok || !tok_ok) {
        std::fprintf(stderr, "[qwen4-http] Startup failed (engine=%d detok=%d tok=%d)\n",
                     srv.handle != nullptr, (int)detok_ok, (int)tok_ok);
        return 1;
    }

    srv.max_ctx = q4m_max_ctx(srv.handle);
    srv.sched.start(srv.handle, mtp_depth, v_draft);

    int lfd = socket(AF_INET, SOCK_STREAM, 0);
    int opt = 1;
    setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    inet_pton(AF_INET, host.c_str(), &addr.sin_addr);
    if (bind(lfd, (sockaddr*)&addr, sizeof(addr)) != 0 || listen(lfd, 512) != 0) {
        std::fprintf(stderr, "[qwen4-http] Failed to bind/listen on %s:%d\n", host.c_str(), port);
        return 1;
    }
    g_listen_fd = lfd;

    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[qwen4-http] Ready on http://%s:%d in %.2fs (slots=%d, max_ctx=%u, vision=lazy-sidecar, mtp_depth=%d, v_draft=%u)\n",
                 host.c_str(), port, dt, srv.sched.max_slots_, srv.max_ctx, mtp_depth, v_draft);

    while (!g_shutdown.load()) {
        int cfd = accept(lfd, nullptr, nullptr);
        if (cfd < 0) {
            if (g_shutdown.load()) break;
            continue;
        }
        std::thread(handle_client, cfd, &srv).detach();
    }

    srv.sched.stop();
    if (srv.mm_client) srv.mm_client->stop();
    srv.tok_pipe.stop();
    q4m_destroy(srv.handle);
    return 0;
}
