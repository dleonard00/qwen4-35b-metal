#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <algorithm>
#include <chrono>
#include "engine.hpp"

static std::vector<std::pair<std::string, std::vector<int32_t>>> load_prompts(const std::string& path) {
    std::vector<std::pair<std::string, std::vector<int32_t>>> out;
    std::ifstream f(path);
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        std::istringstream iss(line);
        std::string tag;
        iss >> tag;
        std::vector<int32_t> ids;
        int32_t x;
        while (iss >> x) ids.push_back(x);
        if (!ids.empty()) out.emplace_back(tag, std::move(ids));
    }
    return out;
}

int main(int argc, char** argv) {
    const char* home_env = std::getenv("HOME");
    std::string default_model = std::string(home_env ? home_env : ".") + "/models/alibaba/Qwen4-35B-A3B";
    std::string model_dir = (argc > 1) ? argv[1] : (std::getenv("MODEL_DIR") ? std::getenv("MODEL_DIR") : default_model);
    std::string metallib  = (argc > 2) ? argv[2] : "build/qwen4.metallib";
    std::string prompts_f = (argc > 3) ? argv[3] : "/tmp/qwen4_6prompts.txt";

    qwen4::Qwen4Engine eng;
    if (!eng.init(model_dir, metallib, 24576)) {
        fprintf(stderr, "Engine init failed!\n");
        return 1;
    }

    auto prompts = load_prompts(prompts_f);

    // 1. 4K cold, 4K warm (PrefixCache hit!), & 16K cold prefill
    printf("\n=== 1. Cold & Warm Prefix Cache Prefill (MAX_CHUNK=2048) ===\n");
    {
        std::vector<int32_t> p4k_cold(4607), p4k_warm(4605), p16k(18608);
        for (size_t i = 0; i < p4k_cold.size(); ++i) p4k_cold[i] = 100 + (int32_t)(i % 30000);
        for (size_t i = 0; i < 4560; ++i) p4k_warm[i] = p4k_cold[i];
        for (size_t i = 4560; i < p4k_warm.size(); ++i) p4k_warm[i] = 500 + (int32_t)i;
        for (size_t i = 0; i < p16k.size(); ++i) p16k[i] = 100 + (int32_t)(i % 30000);

        uint64_t rng = 42;
        uint32_t c_cold = 0, c_warm = 0, c_16k = 0;
        double ms_cold = 0, ms_warm = 0, ms_16k = 0;
        int32_t f_cold = eng.prefill_slot_cached(0, p4k_cold, false, 0.0f, 0, 1.0f, rng, &c_cold, &ms_cold);
        int32_t f_warm = eng.prefill_slot_cached(0, p4k_warm, false, 0.0f, 0, 1.0f, rng, &c_warm, &ms_warm);
        // Verify warm parity against uncached fresh prefill!
        eng.prefix_cache_.clear();
        int32_t f_warm_ref = eng.prefill_slot_cached(0, p4k_warm, false, 0.0f, 0, 1.0f, rng, nullptr, nullptr);
        eng.prefix_cache_.clear();
        int32_t f_16k = eng.prefill_slot_cached(0, p16k, false, 0.0f, 0, 1.0f, rng, &c_16k, &ms_16k);
        eng.prefix_cache_.clear();

        printf("  4K cold (4607 tok): cached=%4u | %6.1f ms -> %7.1f tok/s (first=%d)\n",
               c_cold, ms_cold, 4607.0 / (ms_cold * 1e-3), f_cold);
        printf("  4K warm (4605 tok): cached=%4u | %6.1f ms -> TTFT=%.4fs (first=%d vs ref=%d %s)\n",
               c_warm, ms_warm, ms_warm * 1e-3, f_warm, f_warm_ref, (f_warm == f_warm_ref ? "EXACT!" : "DIFF"));
        printf(" 16K cold (18608 tok): cached=%4u | %6.1f ms -> %7.1f tok/s (first=%d)\n",
               c_16k, ms_16k, 18608.0 / (ms_16k * 1e-3), f_16k);
    }

    // 2. c1 T=0.0 (6 prompts, 256 tok each)
    printf("\n=== 2. c1 T=0.0 (6 Prompts, 256 tok, Q4 MTP d=3 V=98304) ===\n");
    std::vector<std::vector<int32_t>> c1_ref_outs;
    {
        std::vector<double> speeds;
        for (auto& [tag, ids] : prompts) {
            auto res = eng.generate_mtp_stream(ids, 256, 0.0f, 0, 1.0f, 42, {});
            c1_ref_outs.push_back(res.tokens);
            double tok_s = (res.tokens.size() - 1) / (res.decode_ms * 1e-3);
            double tpc = (res.cycles > 0) ? (double)(res.tokens.size() - 1) / res.cycles : 0.0;
            speeds.push_back(tok_s);
            printf("  [%-8s] tok=%3zu cyc=%3d t/c=%.2f | ttft=%5.1fms | %6.2f tok/s\n",
                   tag.c_str(), res.tokens.size(), res.cycles, tpc, res.prefill_ms, tok_s);
        }
        std::sort(speeds.begin(), speeds.end());
        printf("  >>> c1 T=0.0 MEDIAN = %.2f tok/s (min=%.2f, max=%.2f) <<<\n",
               0.5 * (speeds[2] + speeds[3]), speeds.front(), speeds.back());
    }

    // 3. c4 + d=1 Batched MTP Speculative Decode (4 slots x 256 tok = 1024 tok!)
    printf("\n=== 3. c4 + d=1 Batched MTP Speculative Decode (4 slots x 256 tok = 1024 tok) ===\n");
    {
        eng.prefix_cache_.clear();
        uint64_t rng = 42;
        int sids[4] = {0, 1, 2, 3};
        int32_t cur[4] = {}, dft[4] = {};
        std::vector<int32_t> outs[4];
        auto tw0 = std::chrono::steady_clock::now();
        // Prefill + prime MTP on each slot, saving its last h_res into sc_mtp_h_tree[b]!
        for (int b = 0; b < 4; ++b) {
            cur[b] = eng.prefill_slot_cached(b, prompts[b].second, true, 0.0f, 0, 1.0f, rng);
            outs[b].push_back(cur[b]);
            // Save sc_mtp_h_save[0] -> sc_mtp_h_tree[b]
            mm_cmd_begin(eng.ctx_); mm_enc_begin(eng.ctx_);
            mm_enc_copy_buf(eng.ctx_, eng.sc_mtp_h_save.buf, eng.sc_mtp_h_save.offset,
                            eng.sc_mtp_h_tree.buf, eng.sc_mtp_h_tree.offset + (size_t)b * 8192ull * 2, 8192ull * 2);
            mm_enc_end(eng.ctx_); mm_cmd_submit_and_wait(eng.ctx_, nullptr);
        }
        // Copy sc_mtp_h_tree[0..3] -> sc_mtp_h_save[0..3] and draft initial 4 tokens in ONE batched MTP call!
        mm_cmd_begin(eng.ctx_); mm_enc_begin(eng.ctx_);
        mm_enc_copy_buf(eng.ctx_, eng.sc_mtp_h_tree.buf, eng.sc_mtp_h_tree.offset,
                        eng.sc_mtp_h_save.buf, eng.sc_mtp_h_save.offset, 4ull * 8192ull * 2);
        mm_enc_end(eng.ctx_); mm_cmd_submit_and_wait(eng.ctx_, nullptr);

        auto td0 = std::chrono::steady_clock::now();
        bool no_rb[4] = {false, false, false, false};
        uint32_t km1[4] = {1, 1, 1, 1}, hs0[4] = {0, 1, 2, 3};
        eng.rollback_and_draft_batch(sids, no_rb, km1, hs0, cur, 4, 65536, dft);

        int cycles = 0, total_acc = 0, total_dft = 0;
        double ver_ms = 0.0, mtp_ms = 0.0;
        while (true) {
            int active_slots[4], active_idx[4];
            int32_t act_cur[4], act_dft[4];
            uint32_t B = 0;
            for (int b = 0; b < 4; ++b) {
                if ((int)outs[b].size() < 256) {
                    active_slots[B] = sids[b];
                    active_idx[B] = b;
                    act_cur[B] = cur[b];
                    act_dft[B] = dft[b];
                    B++;
                }
            }
            if (B == 0) break;

            uint32_t old_pos[4];
            for (uint32_t j = 0; j < B; ++j) old_pos[j] = eng.slots_[active_slots[j]].pos;

            int32_t ver[8] = {};
            ver_ms += eng.forward_batch_slots_spec(active_slots, act_cur, act_dft, B, ver);
            cycles++;

            bool need_rb[4] = {};
            uint32_t keep_m[4] = {}, h_src[4] = {};
            int32_t sync_flat[8] = {};
            uint32_t s_pos = 0;
            for (uint32_t j = 0; j < B; ++j) {
                int b = active_idx[j];
                auto& sq = eng.slots_[active_slots[j]];
                total_dft++;
                if (ver[j * 2] == act_dft[j]) {
                    total_acc++;
                    if ((int)outs[b].size() < 256) outs[b].push_back(act_dft[j]);
                    int32_t bonus = ver[j * 2 + 1];
                    if ((int)outs[b].size() < 256) outs[b].push_back(bonus);
                    cur[b] = bonus;
                    keep_m[j] = 2;
                    h_src[j] = j * 2;
                    sync_flat[s_pos++] = act_dft[j];
                    sync_flat[s_pos++] = bonus;
                    need_rb[j] = false;
                    // Zero-copy ping-pong commit!
                    std::swap(sq.ple_conv, sq.snap_ple_conv);
                    for (int i = 0; i < 30; ++i) {
                        std::swap(sq.gdn_conv[i], sq.snap_gdn_conv[i]);
                        std::swap(sq.gdn_ssm[i], sq.snap_gdn_ssm[i]);
                    }
                } else {
                    int32_t bonus = ver[j * 2];
                    if ((int)outs[b].size() < 256) outs[b].push_back(bonus);
                    cur[b] = bonus;
                    keep_m[j] = 1;
                    h_src[j] = j * 2;
                    sync_flat[s_pos++] = bonus;
                    need_rb[j] = true;
                    sq.pos = old_pos[j] + 1;
                    sq.ple_hist[0] = sq.snap_ple_hist[1];
                    sq.ple_hist[1] = act_cur[j];
                }
            }
            int32_t next_dft[4] = {};
            mtp_ms += eng.rollback_and_draft_batch(active_slots, need_rb, keep_m, h_src, sync_flat, B, 65536, next_dft);
            for (uint32_t j = 0; j < B; ++j) dft[active_idx[j]] = next_dft[j];
        }
        auto tw1 = std::chrono::steady_clock::now();
        double wall_s = std::chrono::duration<double>(tw1 - tw0).count();
        double dec_s  = std::chrono::duration<double>(tw1 - td0).count();
        int tot_toks = 0; for (int b = 0; b < 4; ++b) tot_toks += (int)outs[b].size();
        printf("  c4+MTP wall=%.3fs -> AGG E2E = %.2f tok/s | AGG DECODE = %.2f tok/s (%.2f tok/s/req)\n",
               wall_s, tot_toks / wall_s, (tot_toks - 4) / dec_s, ((tot_toks - 4) / 4.0) / dec_s);
        printf("  cycles=%d acc=%.1f%% | ver=%.1fms/c mtp+rb=%.1fms/c\n",
               cycles, 100.0 * total_acc / std::max(total_dft, 1), ver_ms / cycles, mtp_ms / cycles);
        for (int b = 0; b < 4; ++b) {
            int match = 0;
            for (size_t i = 0; i < std::min(outs[b].size(), c1_ref_outs[b].size()); ++i) {
                if (outs[b][i] == c1_ref_outs[b][i]) match++;
                else break;
            }
            printf("    Slot %d [%-8s]: exact match vs c1 T=0.0 = %d / 256\n",
                   b, prompts[b].first.c_str(), match);
        }
    }

    // 4. c4 + d=2 Batched MTP Speculative Decode (4 slots x 256 tok = 1024 tok, K_win=3, R<=12!)
    printf("\n=== 4. c4 + d=2 Batched MTP Speculative Decode (4 slots x 256 tok = 1024 tok, R<=12) ===\n");
    {
        eng.prefix_cache_.clear();
        uint64_t rng = 42;
        int sids[4] = {0, 1, 2, 3};
        int32_t cur[4] = {}, dft0[4] = {}, dft1[4] = {};
        std::vector<int32_t> outs[4];
        auto tw0 = std::chrono::steady_clock::now();
        for (int b = 0; b < 4; ++b) {
            cur[b] = eng.prefill_slot_cached(b, prompts[b].second, true, 0.0f, 0, 1.0f, rng);
            outs[b].push_back(cur[b]);
            mm_cmd_begin(eng.ctx_); mm_enc_begin(eng.ctx_);
            mm_enc_copy_buf(eng.ctx_, eng.sc_mtp_h_save.buf, eng.sc_mtp_h_save.offset,
                            eng.sc_mtp_h_tree.buf, eng.sc_mtp_h_tree.offset + (size_t)b * 8192ull * 2, 8192ull * 2);
            mm_enc_end(eng.ctx_); mm_cmd_submit_and_wait(eng.ctx_, nullptr);
        }
        mm_cmd_begin(eng.ctx_); mm_enc_begin(eng.ctx_);
        mm_enc_copy_buf(eng.ctx_, eng.sc_mtp_h_tree.buf, eng.sc_mtp_h_tree.offset,
                        eng.sc_mtp_h_save.buf, eng.sc_mtp_h_save.offset, 4ull * 8192ull * 2);
        mm_enc_end(eng.ctx_); mm_cmd_submit_and_wait(eng.ctx_, nullptr);

        auto td0 = std::chrono::steady_clock::now();
        bool no_rb[4] = {false, false, false, false};
        uint32_t km1[4] = {1, 1, 1, 1}, hs0[4] = {0, 1, 2, 3};
        int32_t init_d[8] = {};
        eng.rollback_and_draft_batch_k(sids, no_rb, km1, hs0, cur, 4, 98304, 2, init_d);
        for (int b = 0; b < 4; ++b) { dft0[b] = init_d[b]; dft1[b] = init_d[4 + b]; }

        int cycles = 0, total_acc = 0, total_dft = 0;
        double ver_ms = 0.0, mtp_ms = 0.0;
        while (true) {
            int active_slots[4], active_idx[4];
            int32_t toks_flat[12] = {};
            uint32_t B = 0;
            for (int b = 0; b < 4; ++b) {
                if ((int)outs[b].size() < 256) {
                    active_slots[B] = sids[b];
                    active_idx[B] = b;
                    toks_flat[B * 3 + 0] = cur[b];
                    toks_flat[B * 3 + 1] = dft0[b];
                    toks_flat[B * 3 + 2] = dft1[b];
                    B++;
                }
            }
            if (B == 0) break;

            uint32_t old_pos[4];
            for (uint32_t j = 0; j < B; ++j) old_pos[j] = eng.slots_[active_slots[j]].pos;

            int32_t ver[12] = {};
            ver_ms += eng.forward_batch_slots_spec_k(active_slots, toks_flat, B, 3u, ver);
            cycles++;

            bool need_rb[4] = {};
            uint32_t keep_m[4] = {}, h_src[4] = {};
            int32_t sync_flat[12] = {};
            uint32_t s_pos = 0;
            for (uint32_t j = 0; j < B; ++j) {
                int b = active_idx[j];
                auto& sq = eng.slots_[active_slots[j]];
                total_dft += 2;
                int acc = 0;
                if (ver[j * 3 + 0] == dft0[b]) {
                    acc = 1;
                    if (ver[j * 3 + 1] == dft1[b]) acc = 2;
                }
                total_acc += acc;
                int32_t bonus = ver[j * 3 + acc];
                if (acc >= 1 && (int)outs[b].size() < 256) outs[b].push_back(dft0[b]);
                if (acc >= 2 && (int)outs[b].size() < 256) outs[b].push_back(dft1[b]);
                if ((int)outs[b].size() < 256) outs[b].push_back(bonus);
                cur[b] = bonus;
                keep_m[j] = (uint32_t)(acc + 1);
                h_src[j] = j * 3u;
                if (acc >= 1) sync_flat[s_pos++] = dft0[b];
                if (acc >= 2) sync_flat[s_pos++] = dft1[b];
                sync_flat[s_pos++] = bonus;
                if (acc == 2) {
                    need_rb[j] = false;
                    std::swap(sq.ple_conv, sq.snap_ple_conv);
                    for (int i = 0; i < 30; ++i) {
                        std::swap(sq.gdn_conv[i], sq.snap_gdn_conv[i]);
                        std::swap(sq.gdn_ssm[i], sq.snap_gdn_ssm[i]);
                    }
                } else {
                    need_rb[j] = true;
                    sq.pos = old_pos[j] + keep_m[j];
                    int32_t fh[5] = {sq.snap_ple_hist[0], sq.snap_ple_hist[1], toks_flat[j*3+0], toks_flat[j*3+1], toks_flat[j*3+2]};
                    sq.ple_hist[0] = fh[keep_m[j]];
                    sq.ple_hist[1] = fh[keep_m[j] + 1];
                }
            }
            int32_t next_d[8] = {};
            mtp_ms += eng.rollback_and_draft_batch_k(active_slots, need_rb, keep_m, h_src, sync_flat, B, 98304, 2, next_d);
            for (uint32_t j = 0; j < B; ++j) {
                dft0[active_idx[j]] = next_d[j];
                dft1[active_idx[j]] = next_d[B + j];
            }
        }
        auto tw1 = std::chrono::steady_clock::now();
        double wall_s = std::chrono::duration<double>(tw1 - tw0).count();
        double dec_s  = std::chrono::duration<double>(tw1 - td0).count();
        int tot_toks = 0; for (int b = 0; b < 4; ++b) tot_toks += (int)outs[b].size();
        printf("  c4+d2 wall=%.3fs -> AGG E2E = %.2f tok/s | AGG DECODE = %.2f tok/s (%.2f tok/s/req)\n",
               wall_s, tot_toks / wall_s, (tot_toks - 4) / dec_s, ((tot_toks - 4) / 4.0) / dec_s);
        printf("  cycles=%d acc=%.1f%% | ver=%.1fms/c mtp+rb=%.1fms/c\n",
               cycles, 100.0 * total_acc / std::max(total_dft, 1), ver_ms / cycles, mtp_ms / cycles);
        for (int b = 0; b < 4; ++b) {
            int match = 0;
            for (size_t i = 0; i < std::min(outs[b].size(), c1_ref_outs[b].size()); ++i) {
                if (outs[b][i] == c1_ref_outs[b][i]) match++;
                else break;
            }
            printf("    Slot %d [%-8s]: exact match vs c1 T=0.0 = %d / 256\n",
                   b, prompts[b].first.c_str(), match);
        }
    }
    return 0;
}
