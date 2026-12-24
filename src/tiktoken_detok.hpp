#pragma once
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

namespace qwen4 {

class TiktokenDetokenizer {
public:
    bool load(const std::string& model_dir) {
        id_to_bytes_.assign(256000, std::string());
        std::string path = model_dir + "/tiktoken.model";
        std::ifstream ifs(path);
        if (!ifs) {
            std::fprintf(stderr, "[detok] Failed to open %s\n", path.c_str());
            return false;
        }
        static const int8_t b64[256] = {
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
            52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
            -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
            15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
            -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
            41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        };
        std::string line;
        size_t count = 0;
        while (std::getline(ifs, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            size_t sp = line.find(' ');
            if (sp == std::string::npos || sp == 0) continue;
            int id = std::atoi(line.c_str() + sp + 1);
            if (id < 0 || id >= (int)id_to_bytes_.size()) continue;
            std::string out;
            out.reserve((sp * 3) / 4);
            uint32_t val = 0;
            int valb = -8;
            for (size_t i = 0; i < sp; ++i) {
                int8_t d = b64[(uint8_t)line[i]];
                if (d < 0) break;
                val = (val << 6) | (uint32_t)d;
                valb += 6;
                if (valb >= 0) {
                    out.push_back((char)((val >> valb) & 0xFFu));
                    valb -= 8;
                }
            }
            id_to_bytes_[id] = std::move(out);
            count++;
        }
        // Populate known Qwen4 special tokens from tokenizer_config.json (if any non-stop token is decoded)
        id_to_bytes_[248044] = "<|endoftext|>";
        id_to_bytes_[248045] = "<|im_start|>";
        id_to_bytes_[248046] = "<|im_end|>";
        id_to_bytes_[248058] = "<tool_call>";
        id_to_bytes_[248059] = "</tool_call>";
        id_to_bytes_[248066] = "<tool_response>";
        id_to_bytes_[248067] = "</tool_response>";
        id_to_bytes_[248068] = "<think>";
        id_to_bytes_[248069] = "</think>";
        std::fprintf(stderr, "[detok] Loaded %zu tiktoken entries from %s\n", count, path.c_str());
        return count > 100000;
    }

    const std::string& token_bytes(int32_t id) const {
        static const std::string empty;
        if (id < 0 || (size_t)id >= id_to_bytes_.size()) return empty;
        return id_to_bytes_[id];
    }

    // Pop longest valid UTF-8 prefix from pending byte buffer (holds split multibyte UTF-8 until next token!)
    static std::string flush_utf8(std::string& buf, bool force_all = false) {
        if (buf.empty()) return {};
        if (force_all) {
            std::string out = sanitize_utf8(buf);
            buf.clear();
            return out;
        }
        size_t n = buf.size();
        size_t valid_end = 0;
        size_t i = 0;
        while (i < n) {
            uint8_t c = (uint8_t)buf[i];
            size_t len = 1;
            if ((c & 0x80u) == 0u) len = 1;
            else if ((c & 0xE0u) == 0xC0u) len = 2;
            else if ((c & 0xF0u) == 0xE0u) len = 3;
            else if ((c & 0xF8u) == 0xF0u) len = 4;
            else {
                // Invalid lead byte: emit replacement or skip
                i++;
                valid_end = i;
                continue;
            }
            if (i + len > n) break; // Incomplete trailing UTF-8 sequence — hold for next token!
            bool ok = true;
            for (size_t k = 1; k < len; ++k) {
                if (((uint8_t)buf[i + k] & 0xC0u) != 0x80u) { ok = false; break; }
            }
            if (!ok) {
                i++;
                valid_end = i;
                continue;
            }
            i += len;
            valid_end = i;
        }
        if (valid_end == 0) return {};
        std::string out = sanitize_utf8(buf.substr(0, valid_end));
        buf.erase(0, valid_end);
        return out;
    }

private:
    static std::string sanitize_utf8(const std::string& s) {
        std::string out;
        out.reserve(s.size());
        size_t i = 0, n = s.size();
        while (i < n) {
            uint8_t c = (uint8_t)s[i];
            size_t len = 1;
            if ((c & 0x80u) == 0u) len = 1;
            else if ((c & 0xE0u) == 0xC0u) len = 2;
            else if ((c & 0xF0u) == 0xE0u) len = 3;
            else if ((c & 0xF8u) == 0xF0u) len = 4;
            else { out.append("\xEF\xBF\xBD"); i++; continue; }
            if (i + len > n) { out.append("\xEF\xBF\xBD"); break; }
            bool ok = true;
            for (size_t k = 1; k < len; ++k) {
                if (((uint8_t)s[i + k] & 0xC0u) != 0x80u) { ok = false; break; }
            }
            if (!ok) { out.append("\xEF\xBF\xBD"); i++; continue; }
            out.append(s, i, len);
            i += len;
        }
        return out;
    }

    std::vector<std::string> id_to_bytes_;
};

} // namespace qwen4
