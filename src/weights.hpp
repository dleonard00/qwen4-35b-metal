#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#include <string>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#include "arena.hpp"
#include "metal_bridge.h"
#include "safetensors.hpp"

namespace qwen4 {

using ergo::MetalArena;
using ergo::SafetensorsIndex;
using ergo::Slice;
using ergo::TensorInfo;

struct Qwen4Config {
    static constexpr uint32_t NUM_LAYERS = 40;
    static constexpr uint32_t H = 2048;
    static constexpr uint32_t HC = 4;
    static constexpr uint32_t HC_H = 8192;
    static constexpr uint32_t HC_LOWRANK = 256;
    static constexpr uint32_t VOCAB = 248320;
    static constexpr uint32_t EOS_ID = 248044;
    // Full attention (every 4th layer: 3,7,11,15,19,23,27,31,35,39)
    static constexpr uint32_t FA_Q_HEADS = 16;
    static constexpr uint32_t FA_KV_HEADS = 2;
    static constexpr uint32_t FA_HEAD_DIM = 256;
    static constexpr float ROPE_THETA = 10000000.0f;
    // Linear attention (GDN)
    static constexpr uint32_t LIN_K_HEADS = 16;
    static constexpr uint32_t LIN_V_HEADS = 32;
    static constexpr uint32_t LIN_HEAD_DIM = 128;
    static constexpr uint32_t LIN_CONV_DIM = 8192;
    static constexpr uint32_t LIN_CONV_K = 4;
    // MoE
    static constexpr uint32_t NUM_EXPERTS = 256;
    static constexpr uint32_t TOP_K = 8;
    static constexpr uint32_t MOE_INTER = 512;
    static constexpr uint32_t SH_INTER = 512;
    // PLE (Layer 1)
    static constexpr uint32_t PLE_LAYER = 1;
    static constexpr uint32_t PLE_SHARDS = 128;
    static constexpr uint32_t PLE_SHARD_ROWS = 1250028;
    static constexpr uint32_t PLE_HEAD_DIM = 128;
    static constexpr uint32_t PLE_CONV_STATE = 9;
    static constexpr float RMS_EPS = 1e-6f;

    static constexpr bool is_full_attn(uint32_t l) { return (l % 4u) == 3u; }
};

struct HCWeights {
    Slice hc_norm;      // [8192] BF16
    Slice down_inj;     // [260, 8192] (or [256, 8192] if no inject) BF16
    Slice up;           // [8192, 256] BF16
    bool has_inject = true;
};

struct GDNWeights {
    Slice in_proj_all;  // [12352, 2048] = qkv(8192) + z(4096) + b(32) + a(32) BF16
    Slice conv_w;       // [8192, 4] BF16
    Slice A_log;        // [32] BF16
    Slice dt_bias;      // [32] BF16
    Slice norm_w;       // [128] BF16
    Slice out_proj;     // [2048, 4096] BF16
};

struct FullAttnWeights {
    Slice qkv_proj;     // [9216, 2048] = q(8192) + k(512) + v(512) BF16
    Slice q_norm;       // [256] BF16
    Slice k_norm;       // [256] BF16
    Slice o_proj;       // [2048, 4096] BF16
};

struct MoeWeights {
    Slice prelude;      // [1284, 2048] = gate(256) + sh_gate(1) + sh_g(512) + sh_u(512) + pad(3) BF16
    Slice gate_up_proj; // [256, 1024, 2048] BF16
    Slice down_proj;    // [256, 2048, 512] BF16
    Slice sh_down_proj; // [2048, 512] BF16
};

struct PleWeights {
    Slice table;        // [128 * 1250028, 128] BF16 (~40.96 GB contiguous!)
    Slice head_sizes;   // [16] I64
    Slice head_offsets; // [16] I64
    Slice kv_proj;      // [10240, 2048] = key_proj(8192) + value_proj(2048) BF16
    Slice norm_key;     // [8192] BF16
    Slice norm_query;   // [8192] BF16
    Slice norm_conv;    // [8192] BF16
    Slice conv_w;       // [8192, 4] BF16
    int64_t mult[3] = {0, 0, 0};
};

struct LayerWeights {
    bool is_full = false;
    HCWeights attn_hc;
    GDNWeights gdn;
    FullAttnWeights fa;
    HCWeights mlp_hc;
    MoeWeights moe;
};

struct MtpWeights {
    bool present = false;
    Slice pre_fc_norm_emb; // [2048] BF16
    Slice pre_fc_norm_hid; // [8192] BF16
    Slice fc_emb;          // [2048, 2048] BF16
    Slice fc_hid;          // [2048, 2048] BF16
    LayerWeights layer0;   // FullAttn + MoE
    HCWeights final_hc;    // has_inject = false
};

struct Qwen4Weights {
    Slice embed_tokens;    // [248320, 2048] BF16
    Slice lm_head;         // [248320, 2048] BF16
    HCWeights final_hc;    // has_inject = false
    PleWeights ple;
    LayerWeights layers[Qwen4Config::NUM_LAYERS];
    MtpWeights mtp;

    struct CopyJob {
        std::string file;
        uint64_t file_offset;
        size_t nbytes;
        void* dst;
    };

    bool load(const std::string& model_dir, MetalArena& arena, MMPipeline* first_touch_pso) {
        auto t0 = std::chrono::steady_clock::now();
        SafetensorsIndex idx;
        if (!idx.load_directory(model_dir)) {
            fprintf(stderr, "[weights] Failed to index safetensors in %s\n", model_dir.c_str());
            return false;
        }

        std::vector<CopyJob> jobs;
        jobs.reserve(1600);

        auto queue_tensor = [&](const std::string& name, void* dst, size_t expected_bytes) -> bool {
            auto it = idx.tensors.find(name);
            if (it == idx.tensors.end()) {
                fprintf(stderr, "[weights] Missing tensor: %s\n", name.c_str());
                return false;
            }
            const TensorInfo* ti = &it->second;
            if (ti->nbytes != expected_bytes) {
                fprintf(stderr, "[weights] Size mismatch for %s: got %llu expected %zu\n",
                        name.c_str(), (unsigned long long)ti->nbytes, expected_bytes);
                return false;
            }
            jobs.push_back(CopyJob{ti->file_path, ti->file_offset, (size_t)ti->nbytes, dst});
            return true;
        };

        auto alloc_and_queue = [&](const std::string& name, size_t bytes, Slice& out) -> bool {
            out = arena.alloc(bytes);
            return queue_tensor(name, out.cpu_ptr, bytes);
        };

        auto load_hc = [&](const std::string& prefix, bool has_inj, HCWeights& hc) -> bool {
            hc.has_inject = has_inj;
            if (!alloc_and_queue(prefix + ".hc_norm.weight", 8192ull * 2, hc.hc_norm)) return false;
            size_t down_bytes = 256ull * 8192ull * 2;
            size_t inj_bytes = has_inj ? (4ull * 8192ull * 2) : 0;
            hc.down_inj = arena.alloc(down_bytes + inj_bytes);
            if (!queue_tensor(prefix + ".input_mix_weight_down.weight", hc.down_inj.cpu_ptr, down_bytes)) return false;
            if (has_inj) {
                if (!queue_tensor(prefix + ".block_inject_weight.weight",
                                  static_cast<uint8_t*>(hc.down_inj.cpu_ptr) + down_bytes, inj_bytes))
                    return false;
            }
            if (!alloc_and_queue(prefix + ".input_mix_weight_up.weight", 8192ull * 256ull * 2, hc.up)) return false;
            return true;
        };

        auto load_moe = [&](const std::string& prefix, MoeWeights& m) -> bool {
            // prelude [1284, 2048] = gate(256) + sh_gate(1) + sh_g(512) + sh_u(512) + pad(3)
            m.prelude = arena.alloc(1284ull * 2048ull * 2);
            uint8_t* p = static_cast<uint8_t*>(m.prelude.cpu_ptr);
            size_t b_gate = 256ull * 2048ull * 2;
            size_t b_shg  = 1ull * 2048ull * 2;
            size_t b_shgu = 512ull * 2048ull * 2;
            if (!queue_tensor(prefix + ".gate.weight", p, b_gate)) return false;
            if (!queue_tensor(prefix + ".shared_expert_gate.weight", p + b_gate, b_shg)) return false;
            if (!queue_tensor(prefix + ".shared_expert.gate_proj.weight", p + b_gate + b_shg, b_shgu)) return false;
            if (!queue_tensor(prefix + ".shared_expert.up_proj.weight", p + b_gate + b_shg + b_shgu, b_shgu)) return false;
            // Zero-fill 3 pad rows after first-touch!
            if (!alloc_and_queue(prefix + ".experts.gate_up_proj", 256ull * 1024ull * 2048ull * 2, m.gate_up_proj)) return false;
            if (!alloc_and_queue(prefix + ".experts.down_proj", 256ull * 2048ull * 512ull * 2, m.down_proj)) return false;
            if (!alloc_and_queue(prefix + ".shared_expert.down_proj.weight", 2048ull * 512ull * 2, m.sh_down_proj)) return false;
            return true;
        };

        auto load_fa = [&](const std::string& prefix, FullAttnWeights& fa) -> bool {
            size_t b_q = 8192ull * 2048ull * 2;
            size_t b_k = 512ull * 2048ull * 2;
            size_t b_v = 512ull * 2048ull * 2;
            fa.qkv_proj = arena.alloc(b_q + b_k + b_v);
            uint8_t* p = static_cast<uint8_t*>(fa.qkv_proj.cpu_ptr);
            if (!queue_tensor(prefix + ".q_proj.weight", p, b_q)) return false;
            if (!queue_tensor(prefix + ".k_proj.weight", p + b_q, b_k)) return false;
            if (!queue_tensor(prefix + ".v_proj.weight", p + b_q + b_k, b_v)) return false;
            if (!alloc_and_queue(prefix + ".q_norm.weight", 256ull * 2, fa.q_norm)) return false;
            if (!alloc_and_queue(prefix + ".k_norm.weight", 256ull * 2, fa.k_norm)) return false;
            if (!alloc_and_queue(prefix + ".o_proj.weight", 2048ull * 4096ull * 2, fa.o_proj)) return false;
            return true;
        };

        // 1. Embeddings, LM Head, Final HC
        if (!alloc_and_queue("model.language_model.embed_tokens.weight",
                             (size_t)Qwen4Config::VOCAB * Qwen4Config::H * 2, embed_tokens)) return false;
        if (!alloc_and_queue("lm_head.weight",
                             (size_t)Qwen4Config::VOCAB * Qwen4Config::H * 2, lm_head)) return false;
        if (!load_hc("model.language_model.hyper_connection_mixer", false, final_hc)) return false;

        // 2. 40 Layers
        for (uint32_t l = 0; l < Qwen4Config::NUM_LAYERS; ++l) {
            std::string lp = "model.language_model.layers." + std::to_string(l);
            LayerWeights& lw = layers[l];
            lw.is_full = Qwen4Config::is_full_attn(l);
            if (!load_hc(lp + ".attn_hyper_connection", true, lw.attn_hc)) return false;
            if (lw.is_full) {
                if (!load_fa(lp + ".self_attn", lw.fa)) return false;
            } else {
                std::string gp = lp + ".linear_attn";
                size_t b_qkv = 8192ull * 2048ull * 2;
                size_t b_z   = 4096ull * 2048ull * 2;
                size_t b_b   = 32ull * 2048ull * 2;
                size_t b_a   = 32ull * 2048ull * 2;
                lw.gdn.in_proj_all = arena.alloc(b_qkv + b_z + b_b + b_a);
                uint8_t* p = static_cast<uint8_t*>(lw.gdn.in_proj_all.cpu_ptr);
                if (!queue_tensor(gp + ".in_proj_qkv.weight", p, b_qkv)) return false;
                if (!queue_tensor(gp + ".in_proj_z.weight", p + b_qkv, b_z)) return false;
                if (!queue_tensor(gp + ".in_proj_b.weight", p + b_qkv + b_z, b_b)) return false;
                if (!queue_tensor(gp + ".in_proj_a.weight", p + b_qkv + b_z + b_b, b_a)) return false;
                if (!alloc_and_queue(gp + ".conv1d.weight", 8192ull * 4ull * 2, lw.gdn.conv_w)) return false;
                if (!alloc_and_queue(gp + ".A_log", 32ull * 2, lw.gdn.A_log)) return false;
                if (!alloc_and_queue(gp + ".dt_bias", 32ull * 2, lw.gdn.dt_bias)) return false;
                if (!alloc_and_queue(gp + ".norm.weight", 128ull * 2, lw.gdn.norm_w)) return false;
                if (!alloc_and_queue(gp + ".out_proj.weight", 2048ull * 4096ull * 2, lw.gdn.out_proj)) return false;
            }
            if (!load_hc(lp + ".mlp_hyper_connection", true, lw.mlp_hc)) return false;
            if (!load_moe(lp + ".mlp", lw.moe)) return false;
        }

        // 3. PLE (Layer 1)
        {
            std::string pp = "model.language_model.layers.1.ple";
            size_t b_k = 8192ull * 2048ull * 2;
            size_t b_v = 2048ull * 2048ull * 2;
            ple.kv_proj = arena.alloc(b_k + b_v);
            if (!queue_tensor(pp + ".key_proj.weight", ple.kv_proj.cpu_ptr, b_k)) return false;
            if (!queue_tensor(pp + ".value_proj.weight", static_cast<uint8_t*>(ple.kv_proj.cpu_ptr) + b_k, b_v)) return false;
            if (!alloc_and_queue(pp + ".norm_key.weight", 8192ull * 2, ple.norm_key)) return false;
            if (!alloc_and_queue(pp + ".norm_query.weight", 8192ull * 2, ple.norm_query)) return false;
            if (!alloc_and_queue(pp + ".norm_conv.weight", 8192ull * 2, ple.norm_conv)) return false;
            if (!alloc_and_queue(pp + ".conv1d.weight", 8192ull * 4ull * 2, ple.conv_w)) return false;
            if (!alloc_and_queue(pp + ".ple_embedding.ngram_heads_vocab_sizes", 16ull * 8, ple.head_sizes)) return false;
            if (!alloc_and_queue(pp + ".ple_embedding.ngram_heads_offsets", 16ull * 8, ple.head_offsets)) return false;
            if (!queue_tensor(pp + ".ple_embedding.layer_multipliers", ple.mult, 3ull * 8)) return false;

            // Contiguous 40.96 GB PLE table across 128 shards
            size_t shard_bytes = (size_t)Qwen4Config::PLE_SHARD_ROWS * Qwen4Config::PLE_HEAD_DIM * 2;
            ple.table = arena.alloc(shard_bytes * Qwen4Config::PLE_SHARDS);
            uint8_t* tp = static_cast<uint8_t*>(ple.table.cpu_ptr);
            for (uint32_t s = 0; s < Qwen4Config::PLE_SHARDS; ++s) {
                std::string k = pp + ".ple_embedding.ngram_embedding.shard_" + std::to_string(s) + ".weight";
                if (!queue_tensor(k, tp + (size_t)s * shard_bytes, shard_bytes)) return false;
            }
        }

        // 4. MTP (optional, present in Qwen4-35B-A3B!)
        if (idx.tensors.find("mtp.fc_embedding.weight") != idx.tensors.end()) {
            mtp.present = true;
            if (!alloc_and_queue("mtp.pre_fc_norm_embedding.weight", 2048ull * 2, mtp.pre_fc_norm_emb)) return false;
            if (!alloc_and_queue("mtp.pre_fc_norm_hidden.weight", 8192ull * 2, mtp.pre_fc_norm_hid)) return false;
            if (!alloc_and_queue("mtp.fc_embedding.weight", 2048ull * 2048ull * 2, mtp.fc_emb)) return false;
            if (!alloc_and_queue("mtp.fc_hidden.weight", 2048ull * 2048ull * 2, mtp.fc_hid)) return false;
            mtp.layer0.is_full = true;
            if (!load_hc("mtp.layers.0.attn_hyper_connection", true, mtp.layer0.attn_hc)) return false;
            if (!load_fa("mtp.layers.0.self_attn", mtp.layer0.fa)) return false;
            if (!load_hc("mtp.layers.0.mlp_hyper_connection", true, mtp.layer0.mlp_hc)) return false;
            if (!load_moe("mtp.layers.0.mlp", mtp.layer0.moe)) return false;
            if (!load_hc("mtp.hyper_connection_mixer", false, mtp.final_hc)) return false;
        }

        // Commit residency + GPU first-touch ALL slabs in UltraFusion 32-band striped order BEFORE CPU pread!
        auto t_ft0 = std::chrono::steady_clock::now();
        arena.commit_and_first_touch(first_touch_pso);
        auto t_ft1 = std::chrono::steady_clock::now();

        // Group copy jobs by shard file and execute across 12 parallel worker threads!
        std::unordered_map<std::string, std::vector<CopyJob>> by_file;
        for (auto& j : jobs) by_file[j.file].push_back(std::move(j));
        std::vector<std::string> files;
        files.reserve(by_file.size());
        for (auto& kv : by_file) files.push_back(kv.first);
        std::sort(files.begin(), files.end());

        std::atomic<size_t> next_file{0};
        std::atomic<bool> ok{true};
        int n_threads = std::min<int>(16, (int)files.size());
        std::vector<std::thread> threads;
        for (int ti = 0; ti < n_threads; ++ti) {
            threads.emplace_back([&]() {
                std::vector<uint8_t> bounce(4u * 1024u * 1024u);
                while (true) {
                    size_t fi = next_file.fetch_add(1);
                    if (fi >= files.size() || !ok.load()) break;
                    const std::string& fp = files[fi];
                    int fd = ::open(fp.c_str(), O_RDONLY);
                    if (fd < 0) { ok.store(false); break; }
                    for (const auto& j : by_file[fp]) {
                        if (!SafetensorsIndex::pread_exact(fd, j.dst, j.nbytes, j.file_offset, bounce)) {
                            ok.store(false);
                            break;
                        }
                    }
                    ::close(fd);
                }
            });
        }
        for (auto& th : threads) th.join();
        if (!ok.load()) {
            fprintf(stderr, "[weights] Parallel pread failed\n");
            return false;
        }

        // Zero-pad the 3 trailing rows of every moe.prelude [1284, 2048]
        for (uint32_t l = 0; l < Qwen4Config::NUM_LAYERS; ++l) {
            uint8_t* p = static_cast<uint8_t*>(layers[l].moe.prelude.cpu_ptr);
            std::memset(p + 1281ull * 2048ull * 2, 0, 3ull * 2048ull * 2);
        }
        if (mtp.present) {
            uint8_t* p = static_cast<uint8_t*>(mtp.layer0.moe.prelude.cpu_ptr);
            std::memset(p + 1281ull * 2048ull * 2, 0, 3ull * 2048ull * 2);
        }

        auto t1 = std::chrono::steady_clock::now();
        double tot_s = std::chrono::duration<double>(t1 - t0).count();
        double ft_s = std::chrono::duration<double>(t_ft1 - t_ft0).count();
        fprintf(stderr, "[weights] Loaded %.2f GiB across %zu slabs in %.2fs (GPU first-touch: %.2fs, MTP=%d)\n",
                (double)arena.total_allocated_bytes() / (1024.0 * 1024.0 * 1024.0),
                arena.num_slabs(), tot_s, ft_s, mtp.present ? 1 : 0);
        return true;
    }
};

} // namespace qwen4
