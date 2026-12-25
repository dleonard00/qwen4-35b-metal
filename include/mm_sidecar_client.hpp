#pragma once
// ============================================================================
// mm_sidecar_client.hpp — Zero-Dependency C++20 Header-Only Client for
// the persistent MLX multimodal (vision/audio/video) encoder sidecar.
//
// Features:
//   - Lazy posix_spawn on FIRST multimodal request (text-only boot = +0 ms,
//     text-only RSS = +0 GB, text-only decode loop = 100% untouched).
//   - Persistent AF_UNIX SOCK_STREAM control channel + 64B-aligned mmap shm
//     binary payload transfer (immediately unlinked on open -> zero leaks).
//   - Portable sidecar discovery: checks explicit hint, $MM_SIDECAR_DIR,
//     repo-local ./mm_sidecar (relative to executable or CWD), or a sibling
//     ../metal-mm-sidecar workspace checkout.
//   - Supports OpenAI /v1/chat/completions & Anthropic /v1/messages raw bodies.
// ============================================================================

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <mach-o/dyld.h>
#include <signal.h>
#include <spawn.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/types.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

extern char** environ;

namespace mm_sidecar {

static constexpr uint32_t SHM_MAGIC   = 0x4D4D5331u; // 'MMS1'
static constexpr uint32_t SHM_VERSION = 1u;

static constexpr uint32_t MM_FLAG_HAS_POS_3D        = 1u << 0;
static constexpr uint32_t MM_FLAG_HAS_TOKEN_TYPES   = 1u << 1;
static constexpr uint32_t MM_FLAG_HAS_BIDIR_SPANS   = 1u << 2;
static constexpr uint32_t MM_FLAG_HAS_DEEPSTACK     = 1u << 3;
static constexpr uint32_t MM_FLAG_EMBEDS_POST_SCALE = 1u << 4;

static constexpr uint8_t MM_TYPE_TEXT  = 0;
static constexpr uint8_t MM_TYPE_IMAGE = 1;
static constexpr uint8_t MM_TYPE_VIDEO = 2;
static constexpr uint8_t MM_TYPE_AUDIO = 3;

struct MMShmHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t seq_len;
    uint32_t hidden_size;
    uint32_t num_mm_tokens;
    uint32_t flags;
    int32_t  mrope_delta;
    uint32_t num_bidir_spans;
    uint32_t num_deepstack_layers;
    uint32_t reserved0;
    uint64_t off_input_ids;
    uint64_t off_mm_positions;
    uint64_t off_mm_embeds_bf16;
    uint64_t off_position_ids_3d;
    uint64_t off_mm_token_types;
    uint64_t off_bidir_spans;
    uint64_t off_deepstack_layers;
    uint64_t off_deepstack_embeds;
    uint8_t  pad[24];
};
static_assert(sizeof(MMShmHeader) == 128, "MMShmHeader must be 128 bytes");
static_assert(offsetof(MMShmHeader, off_input_ids) == 40, "off_input_ids alignment mismatch");

struct MMBidirSpan {
    int32_t start = 0;
    int32_t end   = 0; // half-open [start, end)
};

struct MMParsedMeta {
    bool in_thinking = false;
    bool stream = false;
    int max_tokens = 2048;
    float temperature = 0.0f;
    float top_p = 1.0f;
    int top_k = 0;
    bool has_seed = false;
    uint64_t seed = 42;
    std::string model;
    std::vector<std::string> stop_strings;
};

struct MMResult {
    bool ok = false;
    std::string error;
    std::string family;
    std::string model_type;
    double encode_ms = 0.0;
    double sidecar_rss_mb = 0.0;

    uint32_t seq_len = 0;
    uint32_t hidden_size = 0;
    uint32_t num_mm_tokens = 0;
    uint32_t flags = 0;

    // Expanded prompt token IDs [seq_len]
    std::vector<int32_t>  input_ids;
    // Indices into input_ids where multimodal soft embeddings are scattered [num_mm_tokens]
    std::vector<int32_t>  mm_positions;
    // Contiguous BF16 embeddings [num_mm_tokens * hidden_size] (raw IEEE BF16 uint16)
    std::vector<uint16_t> mm_embeds_bf16;

    // Optional 3D M-RoPE positions (Qwen3.5 / 3.8 / 4 VL):
    // Row-major [3, seq_len]: T = [0..seq_len), H = [seq_len..2*seq_len), W = [2*seq_len..3*seq_len)
    bool has_position_ids_3d = false;
    std::vector<int32_t>  position_ids_3d;
    // Decode position formula: pos_3d(step) = (seq_len + mrope_delta + step) for all 3 dims
    int32_t mrope_delta = 0;

    // Optional per-token modality type [seq_len]: 0=text, 1=image, 2=video, 3=audio
    // Used by DeepSeek-V4.1 (bias_vl router & ~engram_mask) and Gemma4 (PLE mask)
    bool has_mm_token_types = false;
    std::vector<uint8_t>  mm_token_types;

    // Optional blockwise bidirectional vision attention spans (Gemma4)
    std::vector<MMBidirSpan> bidir_spans;

    // Optional DeepStack visual injection features (future Qwen3-VL checkpoints)
    std::vector<int32_t>  deepstack_layers;      // [num_deepstack_layers]
    std::vector<uint16_t> deepstack_embeds_bf16; // [num_deepstack_layers * num_mm_tokens * hidden_size]

    // True for Gemma4: scatter mm_embeds_bf16 AFTER multiplying text embeddings by sqrt(H)
    bool embeds_post_scale = false;

    // Parsed OpenAI / Anthropic request metadata
    MMParsedMeta parsed;

    // Convenience: scatter BF16 multimodal embeddings into a contiguous [buf_seq_len, hidden_size] BF16 buffer
    void scatter_into_bf16(uint16_t* hidden_bf16, size_t buf_seq_len) const {
        if (!hidden_bf16 || num_mm_tokens == 0 || hidden_size == 0) return;
        const size_t row_bytes = (size_t)hidden_size * sizeof(uint16_t);
        for (size_t i = 0; i < mm_positions.size(); ++i) {
            const int32_t pos = mm_positions[i];
            if (pos >= 0 && (size_t)pos < buf_seq_len) {
                std::memcpy(
                    hidden_bf16 + (size_t)pos * hidden_size,
                    mm_embeds_bf16.data() + i * hidden_size,
                    row_bytes
                );
            }
        }
    }
};

struct Config {
    std::string model_dir;
    std::string sidecar_dir;     // Auto-detected if empty
    std::string python_bin;      // Defaults to <sidecar_dir>/.venv/bin/python
    std::string script_path;     // Defaults to <sidecar_dir>/mm_sidecar.py
    std::string socket_path;     // Defaults to /tmp/mm_sidecar_<pid>_<id>.sock
    std::string family;          // Optional family override (auto-detected if empty)
    std::string shm_dir = "/tmp";
    int startup_timeout_ms = 60000;
    int io_timeout_ms      = 180000;
};

// Fast O(N) check whether a raw HTTP JSON body contains any multimodal content parts.
// Ignores escaped quotes inside user text strings (e.g., discussing "\"image_url\"" in text-only chat).
// Text-only requests return false in <1us without ever spawning the sidecar!
inline bool has_multimodal_content(std::string_view raw_json) {
    auto has_unescaped = [&](std::string_view needle) -> bool {
        size_t pos = 0;
        while ((pos = raw_json.find(needle, pos)) != std::string_view::npos) {
            if (pos == 0 || raw_json[pos - 1] != '\\') return true;
            pos += needle.size();
        }
        return false;
    };
    if (has_unescaped("\"image_url\"")) return true;
    if (has_unescaped("\"input_image\"")) return true;
    if (has_unescaped("\"input_audio\"")) return true;
    if (has_unescaped("\"audio_url\"")) return true;
    if (has_unescaped("\"video_url\"")) return true;
    if (has_unescaped("\"input_video\"")) return true;
    if (has_unescaped("\"type\":\"image\"")) return true;
    if (has_unescaped("\"type\": \"image\"")) return true;
    if (has_unescaped("\"type\":\"video\"")) return true;
    if (has_unescaped("\"type\": \"video\"")) return true;
    if (has_unescaped("\"type\":\"audio\"")) return true;
    if (has_unescaped("\"type\": \"audio\"")) return true;
    return false;
}

namespace detail {

inline bool file_exists(const std::string& p) {
    struct stat st{};
    return !p.empty() && stat(p.c_str(), &st) == 0;
}

inline std::string executable_dir() {
    uint32_t sz = 0;
    _NSGetExecutablePath(nullptr, &sz);
    if (sz == 0) return "";
    std::string raw(sz, '\0');
    if (_NSGetExecutablePath(raw.data(), &sz) != 0) return "";
    char resolved[PATH_MAX];
    const char* path = ::realpath(raw.c_str(), resolved) ? resolved : raw.c_str();
    std::string s(path);
    size_t slash = s.find_last_of('/');
    return (slash == std::string::npos) ? "" : s.substr(0, slash);
}

inline std::string resolve_sidecar_dir(const std::string& hint) {
    auto ok = [](const std::string& d) {
        return !d.empty() && file_exists(d + "/mm_sidecar.py");
    };
    if (ok(hint)) return hint;
    if (const char* env = std::getenv("MM_SIDECAR_DIR")) {
        if (*env && ok(std::string(env))) return std::string(env);
    }
    const std::string exe = executable_dir();
    std::vector<std::string> cands;
    if (!exe.empty()) {
        cands.push_back(exe + "/../mm_sidecar");
        cands.push_back(exe + "/mm_sidecar");
        cands.push_back(exe + "/../../metal-mm-sidecar");
        cands.push_back(exe + "/../../../metal-mm-sidecar");
    }
    cands.push_back("mm_sidecar");
    cands.push_back("../metal-mm-sidecar");
    cands.push_back("../../metal-mm-sidecar");
    for (const auto& cand : cands) {
        if (ok(cand)) return cand;
    }
    return hint.empty() ? std::string("mm_sidecar") : hint;
}

inline std::string resolve_python_bin(const std::string& sidecar_dir, const std::string& explicit_py) {
    if (!explicit_py.empty() && file_exists(explicit_py)) return explicit_py;
    if (const char* env = std::getenv("MM_SIDECAR_PYTHON")) {
        if (*env && file_exists(std::string(env))) return std::string(env);
    }
    std::vector<std::string> cands;
    if (!sidecar_dir.empty()) cands.push_back(sidecar_dir + "/.venv/bin/python");
    const std::string exe = executable_dir();
    if (!exe.empty()) {
        cands.push_back(exe + "/../../metal-mm-sidecar/.venv/bin/python");
        cands.push_back(exe + "/../../../metal-mm-sidecar/.venv/bin/python");
        cands.push_back(exe + "/../mm_sidecar/.venv/bin/python");
        cands.push_back(exe + "/../.venv/bin/python");
    }
    cands.push_back("../metal-mm-sidecar/.venv/bin/python");
    cands.push_back("../../metal-mm-sidecar/.venv/bin/python");
    cands.push_back("mm_sidecar/.venv/bin/python");
    cands.push_back(".venv/bin/python");
    for (const auto& cand : cands) {
        if (file_exists(cand)) return cand;
    }
    return sidecar_dir.empty() ? std::string("mm_sidecar/.venv/bin/python")
                               : (sidecar_dir + "/.venv/bin/python");
}

inline void append_json_escaped(std::string& out, std::string_view s) {
    out.reserve(out.size() + s.size() + 32);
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
}

inline void skip_ws(const std::string& s, size_t& p) {
    while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\r' || s[p] == '\n')) ++p;
}

inline bool parse_json_string(const std::string& s, size_t& p, std::string& out) {
    skip_ws(s, p);
    if (p >= s.size() || s[p] != '"') return false;
    ++p;
    out.clear();
    while (p < s.size()) {
        char c = s[p++];
        if (c == '"') return true;
        if (c == '\\' && p < s.size()) {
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
                    if (p + 4 <= s.size()) {
                        unsigned code = 0;
                        for (int k = 0; k < 4; ++k) {
                            char h = s[p + k];
                            code <<= 4;
                            if (h >= '0' && h <= '9') code |= (unsigned)(h - '0');
                            else if (h >= 'a' && h <= 'f') code |= (unsigned)(h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') code |= (unsigned)(h - 'A' + 10);
                        }
                        p += 4;
                        if (code < 0x80u) {
                            out.push_back((char)code);
                        } else if (code < 0x800u) {
                            out.push_back((char)(0xC0u | (code >> 6)));
                            out.push_back((char)(0x80u | (code & 0x3Fu)));
                        } else {
                            out.push_back((char)(0xE0u | (code >> 12)));
                            out.push_back((char)(0x80u | ((code >> 6) & 0x3Fu)));
                            out.push_back((char)(0x80u | (code & 0x3Fu)));
                        }
                    }
                    break;
                }
                default: out.push_back(e); break;
            }
        } else {
            out.push_back(c);
        }
    }
    return false;
}

// Find a JSON key value starting from `start_pos` (simple flat/nested object scanner)
inline size_t find_json_val(const std::string& s, const char* key, size_t start_pos = 0) {
    std::string pat = std::string("\"") + key + "\"";
    size_t pos = start_pos;
    while ((pos = s.find(pat, pos)) != std::string::npos) {
        size_t after = pos + pat.size();
        skip_ws(s, after);
        if (after < s.size() && s[after] == ':') {
            ++after;
            skip_ws(s, after);
            return after;
        }
        pos = after;
    }
    return std::string::npos;
}

inline bool write_all(int fd, const void* data, size_t len) {
    const uint8_t* ptr = static_cast<const uint8_t*>(data);
    size_t off = 0;
    while (off < len) {
        ssize_t w = ::send(fd, ptr + off, len - off, 0);
        if (w < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (w == 0) return false;
        off += (size_t)w;
    }
    return true;
}

inline bool read_all(int fd, void* data, size_t len) {
    uint8_t* ptr = static_cast<uint8_t*>(data);
    size_t off = 0;
    while (off < len) {
        ssize_t r = ::recv(fd, ptr + off, len - off, 0);
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        off += (size_t)r;
    }
    return true;
}

} // namespace detail

class Client {
public:
    explicit Client(Config cfg) : cfg_(std::move(cfg)) {
        cfg_.sidecar_dir = detail::resolve_sidecar_dir(cfg_.sidecar_dir);
        cfg_.python_bin = detail::resolve_python_bin(cfg_.sidecar_dir, cfg_.python_bin);
        if (cfg_.script_path.empty()) {
            cfg_.script_path = cfg_.sidecar_dir + "/mm_sidecar.py";
        }
        if (cfg_.socket_path.empty()) {
            static std::atomic<uint64_t> g_inst{1};
            uint64_t id = g_inst.fetch_add(1, std::memory_order_relaxed);
            cfg_.socket_path = "/tmp/mm_sidecar_" + std::to_string((long)getpid()) +
                               "_" + std::to_string(id) + ".sock";
        }
    }

    ~Client() { stop(); }

    Client(const Client&) = delete;
    Client& operator=(const Client&) = delete;

    // Optional eager warmup (not needed unless caller explicitly wants pre-warmed vision weights)
    bool warmup(std::string* err = nullptr) {
        std::lock_guard<std::mutex> lk(mu_);
        return ensure_connected_locked(err);
    }

    bool is_running() const {
        return pid_.load(std::memory_order_relaxed) > 0;
    }

    void stop() {
        std::lock_guard<std::mutex> lk(mu_);
        if (sock_fd_ >= 0) {
            // Try polite shutdown frame
            const char* req = "{\"op\":\"shutdown\"}";
            uint32_t n = (uint32_t)std::strlen(req);
            (void)detail::write_all(sock_fd_, &n, 4);
            (void)detail::write_all(sock_fd_, req, n);
            ::close(sock_fd_);
            sock_fd_ = -1;
        }
        pid_t p = pid_.exchange(-1);
        if (p > 0) {
            // Wait briefly for clean exit, then SIGTERM / SIGKILL
            for (int i = 0; i < 20; ++i) {
                int st = 0;
                pid_t r = ::waitpid(p, &st, WNOHANG);
                if (r == p || r < 0) { p = -1; break; }
                std::this_thread::sleep_for(std::chrono::milliseconds(25));
            }
            if (p > 0) {
                ::kill(p, SIGTERM);
                for (int i = 0; i < 20; ++i) {
                    int st = 0;
                    pid_t r = ::waitpid(p, &st, WNOHANG);
                    if (r == p || r < 0) { p = -1; break; }
                    std::this_thread::sleep_for(std::chrono::milliseconds(50));
                }
            }
            if (p > 0) {
                ::kill(p, SIGKILL);
                int st = 0;
                ::waitpid(p, &st, 0);
            }
        }
        if (!cfg_.socket_path.empty()) {
            ::unlink(cfg_.socket_path.c_str());
        }
    }

    bool ping(std::string* out_json = nullptr, std::string* err = nullptr) {
        std::lock_guard<std::mutex> lk(mu_);
        std::string resp;
        if (!rpc_locked("{\"op\":\"ping\"}", resp, err)) return false;
        if (out_json) *out_json = resp;
        return resp.find("\"ok\":true") != std::string::npos;
    }

    // Drop-in helper for C++ HTTP servers: pass the exact raw OpenAI / Anthropic HTTP JSON body!
    MMResult encode_raw_request(
        std::string_view raw_http_json,
        const char* endpoint = "/v1/chat/completions",
        int max_image_pixels = 0,
        float video_fps = 0.0f,
        int max_video_frames = 0
    ) {
        std::string req;
        req.reserve(raw_http_json.size() + 192);
        req.append("{\"op\":\"encode\",\"endpoint\":\"");
        detail::append_json_escaped(req, endpoint ? endpoint : "/v1/chat/completions");
        req.append("\",\"raw_body\":\"");
        detail::append_json_escaped(req, raw_http_json);
        req.push_back('"');
        if (max_image_pixels > 0) {
            req.append(",\"max_image_pixels\":");
            req.append(std::to_string(max_image_pixels));
        }
        if (video_fps > 0.0f) {
            char buf[32];
            std::snprintf(buf, sizeof(buf), ",\"video_fps\":%.4f", video_fps);
            req.append(buf);
        }
        if (max_video_frames > 0) {
            req.append(",\"max_video_frames\":");
            req.append(std::to_string(max_video_frames));
        }
        req.push_back('}');
        return encode_json(req);
    }

    // Generic structured JSON request (must be a valid JSON object; `"op":"encode"` is default on server)
    MMResult encode_json(std::string_view request_json) {
        MMResult out;
        std::string resp;
        std::string err;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!rpc_locked(request_json, resp, &err)) {
                out.error = err.empty() ? "mm-sidecar RPC failed" : err;
                return out;
            }
        }
        return parse_encode_response(resp);
    }

private:
    Config cfg_;
    std::mutex mu_;
    std::atomic<pid_t> pid_{-1};
    int sock_fd_ = -1;

    bool connect_socket_once() {
        int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
        if (fd < 0) return false;
        struct sockaddr_un addr{};
        addr.sun_family = AF_UNIX;
        if (cfg_.socket_path.size() >= sizeof(addr.sun_path)) {
            ::close(fd);
            return false;
        }
        std::strncpy(addr.sun_path, cfg_.socket_path.c_str(), sizeof(addr.sun_path) - 1);
        if (::connect(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
            ::close(fd);
            return false;
        }
        // Apply socket send/recv timeouts
        struct timeval tv{};
        tv.tv_sec  = cfg_.io_timeout_ms / 1000;
        tv.tv_usec = (cfg_.io_timeout_ms % 1000) * 1000;
        ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
        sock_fd_ = fd;
        return true;
    }

    bool spawn_locked(std::string* err) {
        if (cfg_.model_dir.empty()) {
            if (err) *err = "mm_sidecar::Config::model_dir is empty";
            return false;
        }
        if (!detail::file_exists(cfg_.python_bin)) {
            if (err) *err = "mm-sidecar python not found: " + cfg_.python_bin;
            return false;
        }
        if (!detail::file_exists(cfg_.script_path)) {
            if (err) *err = "mm-sidecar script not found: " + cfg_.script_path;
            return false;
        }
        ::unlink(cfg_.socket_path.c_str());

        std::string ppid_str = std::to_string((long)getpid());
        std::vector<std::string> args = {
            cfg_.python_bin,
            cfg_.script_path,
            "--model", cfg_.model_dir,
            "--socket", cfg_.socket_path,
            "--shm-dir", cfg_.shm_dir,
            "--parent-pid", ppid_str,
        };
        if (!cfg_.family.empty()) {
            args.push_back("--family");
            args.push_back(cfg_.family);
        }
        std::vector<char*> argv;
        argv.reserve(args.size() + 1);
        for (auto& a : args) argv.push_back(a.data());
        argv.push_back(nullptr);

        posix_spawn_file_actions_t actions;
        posix_spawn_file_actions_init(&actions);
        // Redirect child stdout to /dev/null so it never interferes with parent stdout;
        // keep stderr attached so [mm-sidecar] READY / ERROR logs appear in server logs.
        posix_spawn_file_actions_addopen(&actions, STDOUT_FILENO, "/dev/null", O_WRONLY, 0);

        pid_t child = -1;
        int rc = ::posix_spawn(&child, cfg_.python_bin.c_str(), &actions, nullptr, argv.data(), environ);
        posix_spawn_file_actions_destroy(&actions);
        if (rc != 0 || child <= 0) {
            if (err) *err = "posix_spawn failed: " + std::string(std::strerror(rc));
            return false;
        }
        pid_.store(child, std::memory_order_relaxed);

        // Wait for Unix socket to become connectable (or detect early child death)
        const auto deadline = std::chrono::steady_clock::now() +
                              std::chrono::milliseconds(cfg_.startup_timeout_ms);
        while (std::chrono::steady_clock::now() < deadline) {
            if (connect_socket_once()) return true;
            int st = 0;
            pid_t r = ::waitpid(child, &st, WNOHANG);
            if (r == child) {
                pid_.store(-1, std::memory_order_relaxed);
                if (err) {
                    *err = "mm-sidecar exited prematurely during startup (status=" +
                           std::to_string(st) + ")";
                }
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(25));
        }

        if (err) *err = "Timed out waiting for mm-sidecar socket: " + cfg_.socket_path;
        ::kill(child, SIGTERM);
        int st = 0;
        ::waitpid(child, &st, 0);
        pid_.store(-1, std::memory_order_relaxed);
        return false;
    }

    bool ensure_connected_locked(std::string* err) {
        if (sock_fd_ >= 0) return true;
        // If child is alive, try reconnecting first
        pid_t p = pid_.load(std::memory_order_relaxed);
        if (p > 0) {
            int st = 0;
            if (::waitpid(p, &st, WNOHANG) == 0) {
                if (connect_socket_once()) return true;
            } else {
                pid_.store(-1, std::memory_order_relaxed);
            }
        }
        return spawn_locked(err);
    }

    bool rpc_locked(std::string_view payload, std::string& resp_out, std::string* err) {
        for (int attempt = 0; attempt < 2; ++attempt) {
            if (!ensure_connected_locked(err)) return false;
            uint32_t req_len = (uint32_t)payload.size();
            if (!detail::write_all(sock_fd_, &req_len, 4) ||
                !detail::write_all(sock_fd_, payload.data(), payload.size())) {
                ::close(sock_fd_);
                sock_fd_ = -1;
                if (attempt == 0) continue;
                if (err) *err = "Failed writing request to mm-sidecar socket";
                return false;
            }
            uint32_t resp_len = 0;
            if (!detail::read_all(sock_fd_, &resp_len, 4) || resp_len == 0 || resp_len > 16u * 1024u * 1024u) {
                ::close(sock_fd_);
                sock_fd_ = -1;
                if (attempt == 0) continue;
                if (err) *err = "Failed reading response header from mm-sidecar socket";
                return false;
            }
            resp_out.resize(resp_len);
            if (!detail::read_all(sock_fd_, resp_out.data(), resp_len)) {
                ::close(sock_fd_);
                sock_fd_ = -1;
                if (attempt == 0) continue;
                if (err) *err = "Failed reading response body from mm-sidecar socket";
                return false;
            }
            return true;
        }
        return false;
    }

    static MMResult parse_encode_response(const std::string& resp) {
        MMResult out;
        size_t p_ok = detail::find_json_val(resp, "ok");
        if (p_ok == std::string::npos || resp.compare(p_ok, 4, "true") != 0) {
            size_t p_err = detail::find_json_val(resp, "error");
            if (p_err != std::string::npos && resp[p_err] == '"') {
                detail::parse_json_string(resp, p_err, out.error);
            } else {
                out.error = "mm-sidecar returned error: " + resp;
            }
            return out;
        }

        std::string shm_path;
        size_t p_shm = detail::find_json_val(resp, "shm_path");
        if (p_shm == std::string::npos || !detail::parse_json_string(resp, p_shm, shm_path)) {
            out.error = "mm-sidecar response missing shm_path";
            return out;
        }
        size_t shm_size = 0;
        if (size_t p = detail::find_json_val(resp, "shm_size"); p != std::string::npos) {
            shm_size = (size_t)std::strtoull(resp.c_str() + p, nullptr, 10);
        }
        if (size_t p = detail::find_json_val(resp, "family"); p != std::string::npos) {
            detail::parse_json_string(resp, p, out.family);
        }
        if (size_t p = detail::find_json_val(resp, "model_type"); p != std::string::npos) {
            detail::parse_json_string(resp, p, out.model_type);
        }
        if (size_t p = detail::find_json_val(resp, "encode_ms"); p != std::string::npos) {
            out.encode_ms = std::strtod(resp.c_str() + p, nullptr);
        }
        if (size_t p = detail::find_json_val(resp, "rss_mb"); p != std::string::npos) {
            out.sidecar_rss_mb = std::strtod(resp.c_str() + p, nullptr);
        }

        // Parse nested `"parsed":{...}` request metadata
        if (size_t pp = detail::find_json_val(resp, "parsed"); pp != std::string::npos && resp[pp] == '{') {
            if (size_t p = detail::find_json_val(resp, "in_thinking", pp); p != std::string::npos)
                out.parsed.in_thinking = (resp.compare(p, 4, "true") == 0);
            if (size_t p = detail::find_json_val(resp, "stream", pp); p != std::string::npos)
                out.parsed.stream = (resp.compare(p, 4, "true") == 0);
            if (size_t p = detail::find_json_val(resp, "max_tokens", pp); p != std::string::npos)
                out.parsed.max_tokens = std::max(1, (int)std::strtol(resp.c_str() + p, nullptr, 10));
            if (size_t p = detail::find_json_val(resp, "temperature", pp); p != std::string::npos)
                out.parsed.temperature = std::strtof(resp.c_str() + p, nullptr);
            if (size_t p = detail::find_json_val(resp, "top_p", pp); p != std::string::npos)
                out.parsed.top_p = std::strtof(resp.c_str() + p, nullptr);
            if (size_t p = detail::find_json_val(resp, "top_k", pp); p != std::string::npos)
                out.parsed.top_k = (int)std::strtol(resp.c_str() + p, nullptr, 10);
            if (size_t p = detail::find_json_val(resp, "seed", pp); p != std::string::npos && resp.compare(p, 4, "null") != 0) {
                out.parsed.has_seed = true;
                out.parsed.seed = (uint64_t)std::strtoull(resp.c_str() + p, nullptr, 10);
            }
            if (size_t p = detail::find_json_val(resp, "model", pp); p != std::string::npos && resp[p] == '"') {
                detail::parse_json_string(resp, p, out.parsed.model);
            }
            if (size_t p = detail::find_json_val(resp, "stop", pp); p != std::string::npos && resp[p] == '[') {
                ++p;
                while (p < resp.size()) {
                    detail::skip_ws(resp, p);
                    if (p >= resp.size() || resp[p] == ']') break;
                    if (resp[p] == ',') { ++p; continue; }
                    std::string s;
                    if (!detail::parse_json_string(resp, p, s)) break;
                    if (!s.empty()) out.parsed.stop_strings.push_back(std::move(s));
                }
            }
        }

        // Open shm file and IMMEDIATELY unlink it so the OS reclaims it on close/munmap even on crash!
        int fd = ::open(shm_path.c_str(), O_RDONLY);
        ::unlink(shm_path.c_str());
        if (fd < 0) {
            out.error = "Failed to open shm payload: " + shm_path;
            return out;
        }
        struct stat st{};
        if (::fstat(fd, &st) != 0 || (size_t)st.st_size < sizeof(MMShmHeader)) {
            ::close(fd);
            out.error = "Invalid shm payload size";
            return out;
        }
        const size_t map_size = (shm_size > 0 && shm_size <= (size_t)st.st_size)
                                    ? shm_size
                                    : (size_t)st.st_size;
        void* mapped = ::mmap(nullptr, map_size, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (mapped == MAP_FAILED) {
            out.error = "mmap failed on shm payload";
            return out;
        }

        const uint8_t* base = static_cast<const uint8_t*>(mapped);
        MMShmHeader hdr{};
        std::memcpy(&hdr, base, sizeof(hdr));
        if (hdr.magic != SHM_MAGIC || hdr.version != SHM_VERSION) {
            ::munmap(mapped, map_size);
            out.error = "MMShmHeader magic/version mismatch";
            return out;
        }

        auto check_range = [&](uint64_t off, size_t bytes) -> bool {
            return bytes == 0 || (off >= sizeof(MMShmHeader) && off <= map_size && bytes <= map_size - off);
        };

        out.seq_len       = hdr.seq_len;
        out.hidden_size   = hdr.hidden_size;
        out.num_mm_tokens = hdr.num_mm_tokens;
        out.flags         = hdr.flags;
        out.mrope_delta   = hdr.mrope_delta;
        out.embeds_post_scale = (hdr.flags & MM_FLAG_EMBEDS_POST_SCALE) != 0;

        // 1. input_ids
        const size_t ids_bytes = (size_t)hdr.seq_len * sizeof(int32_t);
        if (!check_range(hdr.off_input_ids, ids_bytes)) {
            ::munmap(mapped, map_size);
            out.error = "input_ids range out of bounds";
            return out;
        }
        out.input_ids.resize(hdr.seq_len);
        if (ids_bytes > 0) std::memcpy(out.input_ids.data(), base + hdr.off_input_ids, ids_bytes);

        // 2. mm_positions & mm_embeds_bf16
        const size_t pos_bytes = (size_t)hdr.num_mm_tokens * sizeof(int32_t);
        const size_t emb_elems = (size_t)hdr.num_mm_tokens * (size_t)hdr.hidden_size;
        const size_t emb_bytes = emb_elems * sizeof(uint16_t);
        if (!check_range(hdr.off_mm_positions, pos_bytes) ||
            !check_range(hdr.off_mm_embeds_bf16, emb_bytes)) {
            ::munmap(mapped, map_size);
            out.error = "mm_positions/mm_embeds range out of bounds";
            return out;
        }
        out.mm_positions.resize(hdr.num_mm_tokens);
        out.mm_embeds_bf16.resize(emb_elems);
        if (pos_bytes > 0) std::memcpy(out.mm_positions.data(), base + hdr.off_mm_positions, pos_bytes);
        if (emb_bytes > 0) std::memcpy(out.mm_embeds_bf16.data(), base + hdr.off_mm_embeds_bf16, emb_bytes);

        // 3. Optional position_ids_3d [3, seq_len]
        if ((hdr.flags & MM_FLAG_HAS_POS_3D) && hdr.off_position_ids_3d != 0) {
            const size_t p3d_elems = 3u * (size_t)hdr.seq_len;
            const size_t p3d_bytes = p3d_elems * sizeof(int32_t);
            if (!check_range(hdr.off_position_ids_3d, p3d_bytes)) {
                ::munmap(mapped, map_size);
                out.error = "position_ids_3d range out of bounds";
                return out;
            }
            out.has_position_ids_3d = true;
            out.position_ids_3d.resize(p3d_elems);
            if (p3d_bytes > 0) {
                std::memcpy(out.position_ids_3d.data(), base + hdr.off_position_ids_3d, p3d_bytes);
            }
        }

        // 4. Optional mm_token_types [seq_len]
        if ((hdr.flags & MM_FLAG_HAS_TOKEN_TYPES) && hdr.off_mm_token_types != 0) {
            const size_t tt_bytes = (size_t)hdr.seq_len * sizeof(uint8_t);
            if (!check_range(hdr.off_mm_token_types, tt_bytes)) {
                ::munmap(mapped, map_size);
                out.error = "mm_token_types range out of bounds";
                return out;
            }
            out.has_mm_token_types = true;
            out.mm_token_types.resize(hdr.seq_len);
            if (tt_bytes > 0) {
                std::memcpy(out.mm_token_types.data(), base + hdr.off_mm_token_types, tt_bytes);
            }
        }

        // 5. Optional bidir_spans [num_bidir_spans, 2]
        if ((hdr.flags & MM_FLAG_HAS_BIDIR_SPANS) && hdr.num_bidir_spans > 0 && hdr.off_bidir_spans != 0) {
            const size_t bs_bytes = (size_t)hdr.num_bidir_spans * 2u * sizeof(int32_t);
            if (!check_range(hdr.off_bidir_spans, bs_bytes)) {
                ::munmap(mapped, map_size);
                out.error = "bidir_spans range out of bounds";
                return out;
            }
            out.bidir_spans.resize(hdr.num_bidir_spans);
            const int32_t* sp = reinterpret_cast<const int32_t*>(base + hdr.off_bidir_spans);
            for (uint32_t i = 0; i < hdr.num_bidir_spans; ++i) {
                out.bidir_spans[i] = MMBidirSpan{sp[2 * i], sp[2 * i + 1]};
            }
        }

        // 6. Optional DeepStack visual injection features
        if ((hdr.flags & MM_FLAG_HAS_DEEPSTACK) && hdr.num_deepstack_layers > 0 &&
            hdr.off_deepstack_layers != 0 && hdr.off_deepstack_embeds != 0) {
            const size_t dsl_bytes = (size_t)hdr.num_deepstack_layers * sizeof(int32_t);
            const size_t dse_elems = (size_t)hdr.num_deepstack_layers * emb_elems;
            const size_t dse_bytes = dse_elems * sizeof(uint16_t);
            if (!check_range(hdr.off_deepstack_layers, dsl_bytes) ||
                !check_range(hdr.off_deepstack_embeds, dse_bytes)) {
                ::munmap(mapped, map_size);
                out.error = "deepstack range out of bounds";
                return out;
            }
            out.deepstack_layers.resize(hdr.num_deepstack_layers);
            out.deepstack_embeds_bf16.resize(dse_elems);
            std::memcpy(out.deepstack_layers.data(), base + hdr.off_deepstack_layers, dsl_bytes);
            if (dse_bytes > 0) {
                std::memcpy(out.deepstack_embeds_bf16.data(), base + hdr.off_deepstack_embeds, dse_bytes);
            }
        }

        ::munmap(mapped, map_size);
        out.ok = true;
        return out;
    }
};

} // namespace mm_sidecar
