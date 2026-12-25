#include <cstdio>
#include <vector>
#include <algorithm>
#include <chrono>
#include "engine.hpp"

template<typename Fn>
double bench_ms(Fn&& fn, int warmup=3, int iters=10) {
    for (int i = 0; i < warmup; ++i) fn();
    std::vector<double> ts;
    for (int i = 0; i < iters; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        fn();
        auto t1 = std::chrono::steady_clock::now();
        ts.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(ts.begin(), ts.end());
    return ts[ts.size() / 2];
}

int main(int argc, char** argv) {
    const char* home_env = std::getenv("HOME");
    std::string default_model = std::string(home_env ? home_env : ".") + "/models/alibaba/Qwen4-35B-A3B";
    std::string model_dir = (argc > 1) ? argv[1] : (std::getenv("MODEL_DIR") ? std::getenv("MODEL_DIR") : default_model);
    std::string metallib  = (argc > 2) ? argv[2] : "build/qwen4.metallib";
    qwen4::Qwen4Engine eng;
    if (!eng.init(model_dir, metallib, 20480)) return 1;

    if (argc > 3 && std::string(argv[3]) == "--r7-w3") {
        auto b1 = [&](auto fn, int w = 1, int it = 3) {
            return bench_ms([&]() {
                mm_cmd_begin(eng.ctx_); mm_enc_begin(eng.ctx_);
                fn();
                mm_enc_end(eng.ctx_); mm_cmd_submit_and_wait(eng.ctx_, nullptr);
            }, w, it);
        };

        // 1. 4SG-BK128-24K vs 4SG-BK128-16K + max_diff parity vs 8SG-BK128!
        {
            const uint32_t R = 4096;
            auto run_fa = [&](MMPipeline* pipe, uint32_t thr, uint32_t past) {
                return b1([&]() {
                    for (uint32_t l = 0; l < 40; ++l) if (eng.W_.layers[l].is_full) {
                        int fs = eng.fa_slot_[l];
                        struct { uint32_t R, past_len; float scale; } p{R, past, 0.0625f};
                        uint64_t pa = mm_push_constants(eng.ctx_, &p, sizeof(p));
                        mm_enc_set_pipeline(eng.ctx_, pipe);
                        mm_argtable_set_addr(eng.at_, 0, eng.sc_fa_q.gpu_addr);
                        mm_argtable_set_addr(eng.at_, 1, eng.seq_.fa_k[fs].gpu_addr);
                        mm_argtable_set_addr(eng.at_, 2, eng.seq_.fa_v[fs].gpu_addr);
                        mm_argtable_set_addr(eng.at_, 3, eng.sc_fa_gate.gpu_addr);
                        mm_argtable_set_addr(eng.at_, 4, eng.sc_fa_out.gpu_addr);
                        mm_argtable_set_addr(eng.at_, 5, pa);
                        mm_enc_set_argtable(eng.ctx_, eng.at_);
                        mm_enc_dispatch_tg(eng.ctx_, 2, (R + 3u) >> 2, 1, thr, 1, 1);
                        mm_enc_barrier(eng.ctx_);
                    }
                }, 1, 3);
            };
            printf("\n[W3 A/B 1: 10x FA Attn R=4096 past=0]     4SG-24K=%.2f | 4SG-16K=%.2f ms\n",
                   run_fa(eng.p_fa_pf_4sg_bk128, 128, 0), run_fa(eng.p_fa_pf_4sg_bk128_16k, 128, 0));
            printf("[W3 A/B 1: 10x FA Attn R=4096 past=12288] 4SG-24K=%.2f | 4SG-16K=%.2f ms\n",
                   run_fa(eng.p_fa_pf_4sg_bk128, 128, 12288), run_fa(eng.p_fa_pf_4sg_bk128_16k, 128, 12288));

            // 1B. Split-KV 8SG vs 4SG on warm tail R=24, past=16360
            auto run_skv = [&](MMPipeline* pipe, uint32_t thr) {
                return b1([&]() {
                    for (uint32_t l = 0; l < 40; ++l) if (eng.W_.layers[l].is_full) {
                        int fs = eng.fa_slot_[l];
                        uint64_t po = eng.sc_pf_pool.gpu_addr, pm = po + 16777216ull, pl = pm + 65536ull;
                        struct { uint32_t R, past_len, num_splits; float scale; } p{24u, 16360u, 8u, 0.0625f};
                        uint64_t pa = mm_push_constants(eng.ctx_, &p, sizeof(p));
                        mm_enc_set_pipeline(eng.ctx_, pipe);
                        mm_argtable_set_addr(eng.at_, 0, eng.sc_fa_q.gpu_addr);
                        mm_argtable_set_addr(eng.at_, 1, eng.seq_.fa_k[fs].gpu_addr);
                        mm_argtable_set_addr(eng.at_, 2, eng.seq_.fa_v[fs].gpu_addr);
                        mm_argtable_set_addr(eng.at_, 3, po);
                        mm_argtable_set_addr(eng.at_, 4, pm);
                        mm_argtable_set_addr(eng.at_, 5, pl);
                        mm_argtable_set_addr(eng.at_, 6, pa);
                        mm_enc_set_argtable(eng.ctx_, eng.at_);
                        mm_enc_dispatch_tg(eng.ctx_, 2, 6, 8, thr, 1, 1);
                        mm_enc_barrier(eng.ctx_);
                    }
                }, 1, 5);
            };
            printf("[W3 A/B 1B: 10x FA SplitKV R=24 past=16360] 8SG=%.2f | 4SG=%.2f ms\n",
                   run_skv(eng.p_fa_pf_skv, 256), run_skv(eng.p_fa_pf_skv_4sg, 128));
        }

        // 2. Full E2E Prefill: DOC4K cold (4448) + 16K cold (18608)!
        {
            std::vector<int32_t> doc4k;
            if (FILE* f = fopen("/tmp/doc4k_tokens.bin", "rb")) {
                fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
                doc4k.resize(sz / 4); fread(doc4k.data(), 4, doc4k.size(), f); fclose(f);
            }
            uint64_t rng = 42;
            double m4 = 0, m16 = 0;
            if (!doc4k.empty()) {
                eng.prefix_cache_.clear();
                int32_t f4 = eng.prefill_slot_cached(0, doc4k, false, 0.0f, 0, 1.0f, rng, nullptr, &m4);
                printf("[W3 A/B 2: E2E DOC4K cold (%zu)] %.2f ms -> %.1f tok/s (tok=%d, R6 was 483.48ms/9199.9)\n",
                       doc4k.size(), m4, (double)doc4k.size() / (m4 * 1e-3), f4);
            }
            std::vector<int32_t> p16k(18608);
            for (size_t i = 0; i < p16k.size(); ++i) p16k[i] = 100 + (int32_t)(i % 30000);
            eng.prefix_cache_.clear();
            int32_t f16 = eng.prefill_slot_cached(0, p16k, false, 0.0f, 0, 1.0f, rng, nullptr, &m16);
            printf("[W3 A/B 2: E2E 16K cold (18608)]  %.2f ms -> %.1f tok/s (tok=%d, R6 was 2195.6ms/8475.2)\n",
                   m16, 18608.0 / (m16 * 1e-3), f16);
        }

        // 3. Diverse-Token c32 (d=1 vs d=2) & c64 (d=1 vs d=2) Verify Timing + Projected Tok/s!
        {
            int sids[64];
            uint32_t K1[64], K2[64];
            int32_t toks[256], ver[256] = {};
            for (int b = 0; b < 64; ++b) {
                eng.acquire_slot_kv(b, 4096);
                eng.slots_[b].reset();
                sids[b] = b;
                K1[b] = 2u; K2[b] = 3u;
                toks[b * 3 + 0] = 1000 + b * 41;
                toks[b * 3 + 1] = 5000 + b * 53;
                toks[b * 3 + 2] = 9000 + b * 67;
            }
            auto run_ver = [&](uint32_t B, const uint32_t* K, float temp) {
                return bench_ms([&]() {
                    for (uint32_t b = 0; b < B; ++b) eng.slots_[b].pos = 64;
                    eng.forward_batch_slots_ragged(sids, toks, K, B, ver, temp);
                }, 1, 4);
            };
            double t32_d1_0 = run_ver(32, K1, 0.0f), t32_d2_0 = run_ver(32, K2, 0.0f);
            double t32_d1_6 = run_ver(32, K1, 0.6f), t32_d2_6 = run_ver(32, K2, 0.6f);
            double t64_d1_0 = run_ver(64, K1, 0.0f), t64_d2_0 = run_ver(64, K2, 0.0f);
            double t64_d1_6 = run_ver(64, K1, 0.6f), t64_d2_6 = run_ver(64, K2, 0.6f);
            printf("[W3 A/B 3: Diverse-Token c32 & c64 Verify (d=1 vs d=2, T=0 vs T=0.6)]\n");
            printf("  c32 T=0.0: d=1(R=64)=%6.2fms (est %4.0f) | d=2(R=96) =%6.2fms (est %4.0f)\n",
                   t32_d1_0, 32*1.75/((t32_d1_0+5.5)*1e-3), t32_d2_0, 32*2.28/((t32_d2_0+8.5)*1e-3));
            printf("  c32 T=0.6: d=1(R=64)=%6.2fms (est %4.0f) | d=2(R=96) =%6.2fms (est %4.0f)\n",
                   t32_d1_6, 32*1.58/((t32_d1_6+6.0)*1e-3), t32_d2_6, 32*1.90/((t32_d2_6+9.5)*1e-3));
            printf("  c64 T=0.0: d=1(R=128)=%5.2fms (est %4.0f) | d=2(R=192)=%6.2fms (est %4.0f)\n",
                   t64_d1_0, 64*1.75/((t64_d1_0+9.5)*1e-3), t64_d2_0, 64*2.28/((t64_d2_0+14.0)*1e-3));
            printf("  c64 T=0.6: d=1(R=128)=%5.2fms (est %4.0f) | d=2(R=192)=%6.2fms (est %4.0f)\n",
                   t64_d1_6, 64*1.58/((t64_d1_6+10.5)*1e-3), t64_d2_6, 64*1.90/((t64_d2_6+15.0)*1e-3));
        }
        return 0;
    }

    if (argc > 3 && std::string(argv[3]) == "--r7-w2") {
        auto b1 = [&](auto fn, int w = 1, int it = 3) {
            return bench_ms([&]() {
                mm_cmd_begin(eng.ctx_); mm_enc_begin(eng.ctx_);
                fn();
                mm_enc_end(eng.ctx_); mm_cmd_submit_and_wait(eng.ctx_, nullptr);
            }, w, it);
        };

        // 1. 4-SG FA Prefill A/B (past=0 & past=12288)
        {
            const uint32_t R = 4096;
            auto run_fa = [&](MMPipeline* pipe, uint32_t gy, uint32_t thr, uint32_t past) {
                return b1([&]() {
                    for (uint32_t l = 0; l < 40; ++l) if (eng.W_.layers[l].is_full) {
                        int fs = eng.fa_slot_[l];
                        struct { uint32_t R, past_len; float scale; } p{R, past, 0.0625f};
                        uint64_t pa = mm_push_constants(eng.ctx_, &p, sizeof(p));
                        mm_enc_set_pipeline(eng.ctx_, pipe);
                        mm_argtable_set_addr(eng.at_, 0, eng.sc_fa_q.gpu_addr);
                        mm_argtable_set_addr(eng.at_, 1, eng.seq_.fa_k[fs].gpu_addr);
                        mm_argtable_set_addr(eng.at_, 2, eng.seq_.fa_v[fs].gpu_addr);
                        mm_argtable_set_addr(eng.at_, 3, eng.sc_fa_gate.gpu_addr);
                        mm_argtable_set_addr(eng.at_, 4, eng.sc_fa_out.gpu_addr);
                        mm_argtable_set_addr(eng.at_, 5, pa);
                        mm_enc_set_argtable(eng.ctx_, eng.at_);
                        mm_enc_dispatch_tg(eng.ctx_, 2, gy, 1, thr, 1, 1);
                        mm_enc_barrier(eng.ctx_);
                    }
                }, 1, 3);
            };
            printf("\n[W2 A/B 1: 10x FA Attn R=4096 past=0]     8SG-BK128=%.2f | 4SG-BK64=%.2f | 4SG-BK128=%.2f ms\n",
                   run_fa(eng.p_fa_pf, 1024, 256, 0),
                   run_fa(eng.p_fa_pf_4sg_bk64, 1024, 128, 0),
                   run_fa(eng.p_fa_pf_4sg_bk128, 1024, 128, 0));
            printf("[W2 A/B 1: 10x FA Attn R=4096 past=12288] 8SG-BK128=%.2f | 4SG-BK64=%.2f | 4SG-BK128=%.2f ms\n",
                   run_fa(eng.p_fa_pf, 1024, 256, 12288),
                   run_fa(eng.p_fa_pf_4sg_bk64, 1024, 128, 12288),
                   run_fa(eng.p_fa_pf_4sg_bk128, 1024, 128, 12288));
        }

        // 2. Dense Linear R=64 & R=128 A/B (tm1_r16 vs tm2_r16 vs tm1_r32 vs NAX!)
        {
            std::vector<int32_t> p128(128);
            for (int i = 0; i < 128; ++i) p128[i] = 1000 + i * 37;
            eng.seq_.reset();
            eng.forward_chunk(p128.data(), 128, 1, false, nullptr, false);

            for (uint32_t R : {64u, 128u}) {
                auto run_dense = [&](int mode) {
                    return b1([&]() {
                        for (int l = 0; l < 40; ++l) {
                            auto dispatch = [&](uint64_t x, uint64_t w, uint64_t y, uint32_t O, uint32_t K) {
                                if (mode == 3) {
                                    struct { int32_t M, N, K; uint32_t flags; } p{(int32_t)R, (int32_t)O, (int32_t)K, 0};
                                    uint64_t pa = mm_push_constants(eng.ctx_, &p, sizeof(p));
                                    mm_enc_set_pipeline(eng.ctx_, eng.p_gemm_nax);
                                    mm_argtable_set_addr(eng.at_, 0, x); mm_argtable_set_addr(eng.at_, 1, w);
                                    mm_argtable_set_addr(eng.at_, 2, y); mm_argtable_set_addr(eng.at_, 3, pa);
                                    mm_enc_set_argtable(eng.ctx_, eng.at_);
                                    mm_enc_dispatch_tg(eng.ctx_, (O + 63u) >> 6, (R + 63u) >> 6, 1, 128, 1, 1);
                                } else if (mode == 2) {
                                    for (uint32_t r0 = 0; r0 < R; r0 += 32u) {
                                        struct { uint32_t R, O, K, flags; } p{32u, O, K, 0};
                                        uint64_t pa = mm_push_constants(eng.ctx_, &p, sizeof(p));
                                        mm_enc_set_pipeline(eng.ctx_, eng.p_gemv_tm1_r32);
                                        mm_argtable_set_addr(eng.at_, 0, x + (uint64_t)r0 * K * 2ull);
                                        mm_argtable_set_addr(eng.at_, 1, w);
                                        mm_argtable_set_addr(eng.at_, 2, y + (uint64_t)r0 * O * 2ull);
                                        mm_argtable_set_addr(eng.at_, 3, pa);
                                        mm_enc_set_argtable(eng.ctx_, eng.at_);
                                        mm_enc_dispatch_tg(eng.ctx_, (O + 1u) >> 1, 1, 1, 64, 1, 1);
                                    }
                                } else if (mode == 1) {
                                    for (uint32_t r0 = 0; r0 < R; r0 += 16u) {
                                        struct { uint32_t R, O, K, flags; } p{16u, O, K, 0};
                                        uint64_t pa = mm_push_constants(eng.ctx_, &p, sizeof(p));
                                        mm_enc_set_pipeline(eng.ctx_, eng.p_gemv_r[16]);
                                        mm_argtable_set_addr(eng.at_, 0, x + (uint64_t)r0 * K * 2ull);
                                        mm_argtable_set_addr(eng.at_, 1, w);
                                        mm_argtable_set_addr(eng.at_, 2, y + (uint64_t)r0 * O * 2ull);
                                        mm_argtable_set_addr(eng.at_, 3, pa);
                                        mm_enc_set_argtable(eng.ctx_, eng.at_);
                                        mm_enc_dispatch_tg(eng.ctx_, (O + 3u) >> 2, 1, 1, 64, 1, 1);
                                    }
                                } else {
                                    for (uint32_t r0 = 0; r0 < R; r0 += 16u) {
                                        struct { uint32_t R, O, K, flags; } p{16u, O, K, 0};
                                        uint64_t pa = mm_push_constants(eng.ctx_, &p, sizeof(p));
                                        mm_enc_set_pipeline(eng.ctx_, eng.p_gemv_tm1_r[16]);
                                        mm_argtable_set_addr(eng.at_, 0, x + (uint64_t)r0 * K * 2ull);
                                        mm_argtable_set_addr(eng.at_, 1, w);
                                        mm_argtable_set_addr(eng.at_, 2, y + (uint64_t)r0 * O * 2ull);
                                        mm_argtable_set_addr(eng.at_, 3, pa);
                                        mm_enc_set_argtable(eng.ctx_, eng.at_);
                                        mm_enc_dispatch_tg(eng.ctx_, (O + 1u) >> 1, 1, 1, 64, 1, 1);
                                    }
                                }
                                mm_enc_barrier(eng.ctx_);
                            };
                            if (eng.W_.layers[l].is_full) {
                                dispatch(eng.sc_mixed.gpu_addr, eng.W_.layers[l].fa.qkv_proj.gpu_addr, eng.sc_fa_qkv.gpu_addr, 9216, 2048);
                                dispatch(eng.sc_fa_out.gpu_addr, eng.W_.layers[l].fa.o_proj.gpu_addr, eng.sc_branch.gpu_addr, 2048, 4096);
                            } else {
                                dispatch(eng.sc_mixed.gpu_addr, eng.W_.layers[l].gdn.in_proj_all.gpu_addr, eng.sc_qkvzba.gpu_addr, 12352, 2048);
                                dispatch(eng.sc_gdn_gated.gpu_addr, eng.W_.layers[l].gdn.out_proj.gpu_addr, eng.sc_branch.gpu_addr, 2048, 4096);
                            }
                        }
                    }, 1, 3);
                };
                printf("[W2 A/B 2: 40L Dense GDN+FA R=%3u] tm1_r16=%.2f | tm2_r16=%.2f | tm1_r32=%.2f | NAX=%.2f ms\n",
                       R, run_dense(0), run_dense(1), run_dense(2), run_dense(3));
            }
        }

        // 3. Clean Diverse-Token c32 (R=64) & c64 (R=128) Verify A/B (T==0 Exact vs T>0 NAX!) + True 64/64 Parity!
        {
            int sids[64];
            uint32_t K_arr[64];
            int32_t toks_same[128], toks_div[128], ver[128] = {};
            for (int b = 0; b < 64; ++b) {
                eng.acquire_slot_kv(b, 4096);
                eng.slots_[b].reset();
                for (int fi = 0; fi < 10; ++fi) {
                    std::memset(eng.slots_[b].fa_k[fi].cpu_ptr, 0, 64 * 2 * 256 * 2);
                    std::memset(eng.slots_[b].fa_v[fi].cpu_ptr, 0, 64 * 2 * 256 * 2);
                }
                sids[b] = b;
                K_arr[b] = 2u;
                toks_same[b * 2 + 0] = 151644;
                toks_same[b * 2 + 1] = 872;
                toks_div[b * 2 + 0] = 1000 + b * 41;
                toks_div[b * 2 + 1] = 5000 + b * 53;
            }
            eng.slots_[0].reset();
            int32_t ref_toks[2] = {};
            int32_t t0 = 151644, t1 = 872;
            eng.forward_chunk_slot(0, &t0, 1, 1, false, &ref_toks[0], false);
            eng.forward_chunk_slot(0, &t1, 1, 1, false, &ref_toks[1], false);

            for (int b = 0; b < 64; ++b) eng.slots_[b].reset();
            eng.forward_batch_slots_ragged(sids, toks_same, K_arr, 64, ver, 0.0f);
            int m64 = 0;
            for (int b = 0; b < 64; ++b) if (ver[b * 2 + 0] == ref_toks[0] && ver[b * 2 + 1] == ref_toks[1]) m64++;

            double t32_t0 = bench_ms([&]() {
                for (int b = 0; b < 32; ++b) eng.slots_[b].pos = 64;
                eng.forward_batch_slots_ragged(sids, toks_div, K_arr, 32, ver, 0.0f);
            }, 1, 4);
            double t32_tp = bench_ms([&]() {
                for (int b = 0; b < 32; ++b) eng.slots_[b].pos = 64;
                eng.forward_batch_slots_ragged(sids, toks_div, K_arr, 32, ver, 0.6f);
            }, 1, 4);
            double t64_t0 = bench_ms([&]() {
                for (int b = 0; b < 64; ++b) eng.slots_[b].pos = 64;
                eng.forward_batch_slots_ragged(sids, toks_div, K_arr, 64, ver, 0.0f);
            }, 1, 4);
            double t64_tp = bench_ms([&]() {
                for (int b = 0; b < 64; ++b) eng.slots_[b].pos = 64;
                eng.forward_batch_slots_ragged(sids, toks_div, K_arr, 64, ver, 0.6f);
            }, 1, 4);
            printf("[W2 A/B 3: REAL Diverse-Token c32 & c64 Verify]\n");
            printf("  True Clean 64/64 Parity vs R=1: %d/64 (ref=%d,%d)\n", m64, ref_toks[0], ref_toks[1]);
            printf("  c32 (R=64, diverse):  T=0 exact=%.2f ms | T=0.6 NAX=%.2f ms (delta=%+.2f ms!)\n", t32_t0, t32_tp, t32_tp - t32_t0);
            printf("  c64 (R=128, diverse): T=0 exact=%.2f ms | T=0.6 NAX=%.2f ms (delta=%+.2f ms!)\n", t64_t0, t64_tp, t64_tp - t64_t0);
        }
        return 0;
    }

    if (argc > 3 && std::string(argv[3]) == "--r7-ab") {
        auto b1 = [&](auto fn, int w = 1, int it = 3) {
            return bench_ms([&]() {
                mm_cmd_begin(eng.ctx_); mm_enc_begin(eng.ctx_);
                fn();
                mm_enc_end(eng.ctx_); mm_cmd_submit_and_wait(eng.ctx_, nullptr);
            }, w, it);
        };

        // 1. GDN WY c32 dv=32 vs dv=16 at R=4096
        {
            const uint32_t R = 4096;
            const uint32_t nc = (R + 31u) >> 5;
            auto run_wy = [&](MMPipeline* s2_pipe, uint32_t gx) {
                return b1([&]() {
                    for (uint32_t l = 0; l < 40; ++l) if (!eng.W_.layers[l].is_full) {
                        int sl = eng.gdn_slot_[l];
                        struct { uint32_t B, num_chunks, chk_r, pad; } pw{R, nc, 0u, 0u};
                        uint64_t paw = mm_push_constants(eng.ctx_, &pw, sizeof(pw));
                        mm_enc_set_pipeline(eng.ctx_, eng.p_gdn_wy_s1_c32);
                        mm_argtable_set_addr(eng.at_, 0, eng.sc_gdn_q.gpu_addr);
                        mm_argtable_set_addr(eng.at_, 1, eng.sc_gdn_k.gpu_addr);
                        mm_argtable_set_addr(eng.at_, 2, eng.sc_gdn_v.gpu_addr);
                        mm_argtable_set_addr(eng.at_, 3, eng.sc_gdn_gb.gpu_addr);
                        mm_argtable_set_addr(eng.at_, 4, eng.sc_wy_w.gpu_addr);
                        mm_argtable_set_addr(eng.at_, 5, eng.sc_wy_u.gpu_addr);
                        mm_argtable_set_addr(eng.at_, 6, eng.sc_wy_qs.gpu_addr);
                        mm_argtable_set_addr(eng.at_, 7, eng.sc_wy_ks.gpu_addr);
                        mm_argtable_set_addr(eng.at_, 8, eng.sc_wy_p.gpu_addr);
                        mm_argtable_set_addr(eng.at_, 9, eng.sc_wy_gend.gpu_addr);
                        mm_argtable_set_addr(eng.at_, 10, paw);
                        mm_enc_set_argtable(eng.ctx_, eng.at_);
                        mm_enc_dispatch_tg(eng.ctx_, 32, nc, 1, 128, 1, 1);
                        mm_enc_barrier(eng.ctx_);
                        mm_enc_set_pipeline(eng.ctx_, s2_pipe);
                        mm_argtable_set_addr(eng.at_, 0, eng.sc_wy_w.gpu_addr);
                        mm_argtable_set_addr(eng.at_, 1, eng.sc_wy_u.gpu_addr);
                        mm_argtable_set_addr(eng.at_, 2, eng.sc_wy_qs.gpu_addr);
                        mm_argtable_set_addr(eng.at_, 3, eng.sc_wy_ks.gpu_addr);
                        mm_argtable_set_addr(eng.at_, 4, eng.sc_wy_p.gpu_addr);
                        mm_argtable_set_addr(eng.at_, 5, eng.sc_wy_gend.gpu_addr);
                        mm_argtable_set_addr(eng.at_, 6, eng.seq_.gdn_ssm[sl].gpu_addr);
                        mm_argtable_set_addr(eng.at_, 7, eng.seq_.snap_gdn_ssm[sl].gpu_addr);
                        mm_argtable_set_addr(eng.at_, 8, eng.seq_.snap_gdn_ssm[sl].gpu_addr);
                        mm_argtable_set_addr(eng.at_, 9, eng.sc_gdn_y.gpu_addr);
                        mm_argtable_set_addr(eng.at_, 10, paw);
                        mm_enc_set_argtable(eng.ctx_, eng.at_);
                        mm_enc_dispatch_tg(eng.ctx_, gx, 32, 1, 128, 1, 1);
                        mm_enc_barrier(eng.ctx_);
                    }
                }, 1, 3);
            };
            double t32 = run_wy(eng.p_gdn_wy_s2_c32, 4u);
            double t16 = run_wy(eng.p_gdn_wy_s2_c32_dv16, 8u);
            printf("\n[R7 A/B 1: 30x GDN WY c32 R=4096] dv=32(128 TG)=%.2f ms | dv=16(256 TG)=%.2f ms (delta=%+.2f ms)\n",
                   t32, t16, t16 - t32);
        }

        // 2. 10x FullAttn Prefill A/B (R=4096, past_len=0 & past_len=12288)
        {
            const uint32_t R = 4096;
            auto run_fa_attn = [&](MMPipeline* pipe, uint32_t gy, uint32_t past) {
                return b1([&]() {
                    for (uint32_t l = 0; l < 40; ++l) if (eng.W_.layers[l].is_full) {
                        int fs = eng.fa_slot_[l];
                        struct { uint32_t R, past_len; float scale; } p{R, past, 0.0625f};
                        uint64_t pa = mm_push_constants(eng.ctx_, &p, sizeof(p));
                        mm_enc_set_pipeline(eng.ctx_, pipe);
                        mm_argtable_set_addr(eng.at_, 0, eng.sc_fa_q.gpu_addr);
                        mm_argtable_set_addr(eng.at_, 1, eng.seq_.fa_k[fs].gpu_addr);
                        mm_argtable_set_addr(eng.at_, 2, eng.seq_.fa_v[fs].gpu_addr);
                        mm_argtable_set_addr(eng.at_, 3, eng.sc_fa_gate.gpu_addr);
                        mm_argtable_set_addr(eng.at_, 4, eng.sc_fa_out.gpu_addr);
                        mm_argtable_set_addr(eng.at_, 5, pa);
                        mm_enc_set_argtable(eng.ctx_, eng.at_);
                        mm_enc_dispatch_tg(eng.ctx_, 2, gy, 1, 256, 1, 1);
                        mm_enc_barrier(eng.ctx_);
                    }
                }, 1, 3);
            };
            double f0_24 = run_fa_attn(eng.p_fa_pf, (R + 3u) >> 2, 0u);
            double f0_16 = run_fa_attn(eng.p_fa_pf_16k, (R + 3u) >> 2, 0u);
            double f0_64 = run_fa_attn(eng.p_fa_pf_bq64_16k, (R + 7u) >> 3, 0u);
            double f0_64_24 = run_fa_attn(eng.p_fa_pf_bq64, (R + 7u) >> 3, 0u);
            double f12_24 = run_fa_attn(eng.p_fa_pf, (R + 3u) >> 2, 12288u);
            double f12_16 = run_fa_attn(eng.p_fa_pf_16k, (R + 3u) >> 2, 12288u);
            double f12_64 = run_fa_attn(eng.p_fa_pf_bq64_16k, (R + 7u) >> 3, 12288u);
            double f12_64_24 = run_fa_attn(eng.p_fa_pf_bq64, (R + 7u) >> 3, 12288u);
            printf("[R7 A/B 2: 10x FA Attn R=4096 past=0]     BQ32-24K=%.2f | BQ32-16K=%.2f | BQ64-16K=%.2f | BQ64-24K=%.2f ms\n",
                   f0_24, f0_16, f0_64, f0_64_24);
            printf("[R7 A/B 2: 10x FA Attn R=4096 past=12288] BQ32-24K=%.2f | BQ32-16K=%.2f | BQ64-16K=%.2f | BQ64-24K=%.2f ms\n",
                   f12_24, f12_16, f12_64, f12_64_24);
        }

        // 3. 40x MoE NAX R=4096 (with 16.000 KiB register-cached moe_pf_up_nax_dg_m128!)
        {
            std::vector<int32_t> p4k(4096);
            for (size_t i = 0; i < p4k.size(); ++i) p4k[i] = 100 + (int32_t)(i % 30000);
            eng.seq_.reset();
            eng.forward_chunk(p4k.data(), 4096, 1, false, nullptr, false);
            double t_moe = b1([&]() {
                for (uint32_t l = 0; l < 40; ++l) eng.enc_moe(eng.W_.layers[l].moe, 4096);
            }, 1, 3);
            printf("[R7 A/B 3: 40x MoE NAX R=4096 (16KB m128)] %.2f ms (R6 baseline was 159.5 ms!)\n", t_moe);
        }

        // 4. Bit-exact parity & speed for c32 (R=64) & c64 (R=128) with gemv_bf16_tgm_exact!
        {
            eng.acquire_slot_kv(0, 4096);
            eng.slots_[0].reset();
            eng.slots_[0].pos = 64;
            int32_t ref_toks[2] = {};
            int32_t t0 = 151644, t1 = 872;
            eng.forward_chunk_slot(0, &t0, 1, 1, false, &ref_toks[0], false);
            eng.forward_chunk_slot(0, &t1, 1, 1, false, &ref_toks[1], false);

            int sids[64];
            uint32_t K_arr[64];
            int32_t toks_flat[128];
            int32_t ver[128] = {};
            for (int b = 0; b < 64; ++b) {
                eng.acquire_slot_kv(b, 4096);
                eng.slots_[b].reset();
                sids[b] = b;
                K_arr[b] = 2u;
                toks_flat[b * 2 + 0] = 151644;
                toks_flat[b * 2 + 1] = 872;
            }
            for (int b = 0; b < 32; ++b) { eng.slots_[b].reset(); eng.slots_[b].pos = 64; }
            eng.forward_batch_slots_ragged(sids, toks_flat, K_arr, 32, ver, 0.0f);
            int m32 = 0;
            for (int b = 0; b < 32; ++b) if (ver[b * 2 + 0] == ref_toks[0] && ver[b * 2 + 1] == ref_toks[1]) m32++;

            for (int b = 0; b < 64; ++b) { eng.slots_[b].reset(); eng.slots_[b].pos = 64; }
            eng.forward_batch_slots_ragged(sids, toks_flat, K_arr, 64, ver, 0.0f);
            int m64 = 0;
            for (int b = 0; b < 64; ++b) if (ver[b * 2 + 0] == ref_toks[0] && ver[b * 2 + 1] == ref_toks[1]) m64++;

            double t_b32 = bench_ms([&]() {
                for (int b = 0; b < 32; ++b) eng.slots_[b].pos = 64;
                eng.forward_batch_slots_ragged(sids, toks_flat, K_arr, 32, ver, 0.0f);
            }, 1, 5);
            double t_b64 = bench_ms([&]() {
                for (int b = 0; b < 64; ++b) eng.slots_[b].pos = 64;
                eng.forward_batch_slots_ragged(sids, toks_flat, K_arr, 64, ver, 0.0f);
            }, 1, 5);
            printf("[R7 A/B 4: Zero-Blit 3D Ragged Verify + TGM-Exact]\n");
            printf("  c32 (R=64):  %.2f ms (R6 was 47.93 ms!) | parity vs R=1: %d/32 (ref=%d,%d) | est c32=%.0f tok/s\n",
                   t_b32, m32, ref_toks[0], ref_toks[1], 32.0 * 1.75 / ((t_b32 + 5.5) * 1e-3));
            printf("  c64 (R=128): %.2f ms                    | parity vs R=1: %d/64 (ref=%d,%d) | est c64=%.0f tok/s\n",
                   t_b64, m64, ref_toks[0], ref_toks[1], 64.0 * 1.75 / ((t_b64 + 8.0) * 1e-3));

            eng.exact_decode_mode_ = true;
            eng.allow_sb_lo_moe_ = true;
            for (uint32_t R : {64u, 128u}) {
                double t_hc  = b1([&]() { for (int l=0; l<40; ++l) { eng.enc_hc(eng.W_.layers[l].attn_hc, R, false); eng.enc_hc(eng.W_.layers[l].mlp_hc, R, false); } eng.enc_hc(eng.W_.final_hc, R, false); }, 1, 3);
                double t_dl  = b1([&]() {
                    for (int l=0; l<40; ++l) {
                        if (eng.W_.layers[l].is_full) {
                            eng.enc_linear(eng.sc_mixed.gpu_addr, eng.W_.layers[l].fa.qkv_proj.gpu_addr, eng.sc_fa_qkv.gpu_addr, R, 9216, 2048);
                            eng.enc_linear(eng.sc_fa_out.gpu_addr, eng.W_.layers[l].fa.o_proj.gpu_addr, eng.sc_branch.gpu_addr, R, 2048, 4096);
                        } else {
                            eng.enc_linear(eng.sc_mixed.gpu_addr, eng.W_.layers[l].gdn.in_proj_all.gpu_addr, eng.sc_qkvzba.gpu_addr, R, 12352, 2048);
                            eng.enc_linear(eng.sc_gdn_gated.gpu_addr, eng.W_.layers[l].gdn.out_proj.gpu_addr, eng.sc_branch.gpu_addr, R, 2048, 4096);
                        }
                    }
                }, 1, 3);
                double t_moe = b1([&]() { for (int l=0; l<40; ++l) eng.enc_moe(eng.W_.layers[l].moe, R); }, 1, 3);
                double t_lm  = b1([&]() { eng.enc_linear(eng.sc_mixed.gpu_addr, eng.W_.lm_head.gpu_addr, eng.sc_logits.gpu_addr, R, qwen4::Qwen4Config::VOCAB, 2048); }, 1, 3);
                printf("  [Breakdown R=%3u] HC=%.2f  Dense(GDN+FA)=%.2f  MoE=%.2f  lm_head=%.2f  SUM=%.2f ms\n",
                       R, t_hc, t_dl, t_moe, t_lm, t_hc + t_dl + t_moe + t_lm);
            }
            eng.exact_decode_mode_ = false;
            eng.allow_sb_lo_moe_ = false;
        }

        // 5. DOC4K cold, exact-repeat warm, and warm tail!
        {
            std::vector<int32_t> doc4k;
            if (FILE* f = fopen("/tmp/doc4k_tokens.bin", "rb")) {
                fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
                doc4k.resize(sz / 4); fread(doc4k.data(), 4, doc4k.size(), f); fclose(f);
            }
            if (!doc4k.empty()) {
                eng.prefix_cache_.clear();
                uint64_t rng = 42;
                uint32_t cc = 0, ce = 0; double mc = 0, me = 0;
                int32_t fc = eng.prefill_slot_cached(0, doc4k, false, 0.0f, 0, 1.0f, rng, &cc, &mc);
                uint32_t lc = eng.last_prefill_chunk_[0];
                const uint8_t* h_ptr = static_cast<const uint8_t*>(eng.sc_h_res.cpu_ptr) + (size_t)(lc - 1u) * 8192ull * 2ull;
                eng.save_exact_prefix_snapshot(0, doc4k.data(), (uint32_t)doc4k.size(), fc, h_ptr);
                int32_t fe = eng.prefill_slot_cached(0, doc4k, false, 0.0f, 0, 1.0f, rng, &ce, &me);
                printf("[R7 A/B 5: DOC4K] cold(%zu)=%.2f ms (%.1f tok/s, tok=%d) | exact_repeat=%.2f ms (cached=%u, tok=%d %s)\n",
                       doc4k.size(), mc, (double)doc4k.size() / (mc * 1e-3), fc, me, ce, fe, (fe == fc) ? "EXACT" : "DIFF");
            }
        }
        return 0;
    }

    if (argc > 3 && std::string(argv[3]) == "--r6-check") {
        std::vector<int32_t> doc4k;
        if (FILE* f = fopen("/tmp/doc4k_tokens.bin", "rb")) {
            fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
            doc4k.resize(sz / 4); fread(doc4k.data(), 4, doc4k.size(), f); fclose(f);
        }
        std::vector<int32_t> doc4k_w = doc4k;
        if (doc4k_w.size() > 20) {
            for (size_t i = doc4k_w.size() - 18; i < doc4k_w.size() - 8; ++i) doc4k_w[i] = 1000 + (int32_t)i;
        }
        uint64_t rng = 42;
        uint32_t cc = 0, cw = 0; double mc = 0, mw = 0;
        int32_t fc = eng.prefill_slot_cached(0, doc4k, false, 0.0f, 0, 1.0f, rng, &cc, &mc);
        int32_t fw = eng.prefill_slot_cached(0, doc4k_w, false, 0.0f, 0, 1.0f, rng, &cw, &mw);
        eng.prefix_cache_.clear();
        int32_t fw_ref = eng.prefill_slot_cached(0, doc4k_w, false, 0.0f, 0, 1.0f, rng, nullptr, nullptr);
        printf("\n=== R6 Wave 1+2 E2E Real DOC4K Prefill + Warm Cache ===\n");
        printf("  DOC4K cold (%zu): %.2f ms -> %.1f tok/s (tok=%d)\n", doc4k.size(), mc, (double)doc4k.size() / (mc * 1e-3), fc);
        printf("  DOC4K warm (%zu): %.2f ms (cached=%u, tok=%d vs ref=%d %s)\n", doc4k_w.size(), mw, cw, fw, fw_ref, fw == fw_ref ? "EXACT" : "DIFF");

        int sids[32];
        uint32_t K_arr[32];
        int32_t toks_flat[64];
        int32_t ver[64] = {};
        for (int b = 0; b < 32; ++b) {
            eng.acquire_slot_kv(b, 8192);
            eng.slots_[b].reset();
            sids[b] = b;
            K_arr[b] = 2u;
            toks_flat[b * 2 + 0] = 151644;
            toks_flat[b * 2 + 1] = 872;
        }
        double t_b32 = bench_ms([&]() {
            for (int b = 0; b < 32; ++b) eng.slots_[b].pos = 64;
            eng.forward_batch_slots_ragged(sids, toks_flat, K_arr, 32, ver, 0.0f);
        }, 1, 5);
        int match = 0;
        for (int b = 0; b < 32; ++b) if (ver[b * 2 + 0] == ver[0] && ver[b * 2 + 1] == ver[1]) match++;
        printf("  c32 Zero-Blit 3D Ragged Verify (R=64): %.2f ms (32-slot identical parity: %d/32, est c32=%.0f tok/s)\n",
               t_b32, match, 32.0 * 1.75 / ((t_b32 + 5.5) * 1e-3));

        return 0;
    }

        if (argc > 3 && std::string(argv[3]) == "--pf-detail") {
            const uint32_t R = 4096;
            auto b1 = [&](auto fn) {
                return bench_ms([&]() {
                    mm_cmd_begin(eng.ctx_); mm_enc_begin(eng.ctx_);
                    fn();
                    mm_enc_end(eng.ctx_); mm_cmd_submit_and_wait(eng.ctx_, nullptr);
                }, 1, 3);
            };
            double t_ple = b1([&]() { eng.enc_ple(R); });
            double t_ng  = b1([&]() {
                for (uint32_t l = 0; l < 40; ++l) if (!eng.W_.layers[l].is_full) {
                    const auto& g = eng.W_.layers[l].gdn;
                    struct { uint32_t R, stride; float eps; } p{R, 12352, qwen4::Qwen4Config::RMS_EPS};
                    uint64_t pa = mm_push_constants(eng.ctx_, &p, sizeof(p));
                    mm_enc_set_pipeline(eng.ctx_, eng.p_gdn_ng);
                    mm_argtable_set_addr(eng.at_, 0, eng.sc_gdn_y.gpu_addr);
                    mm_argtable_set_addr(eng.at_, 1, eng.sc_qkvzba.gpu_addr);
                    mm_argtable_set_addr(eng.at_, 2, g.norm_w.gpu_addr);
                    mm_argtable_set_addr(eng.at_, 3, eng.sc_gdn_gated.gpu_addr);
                    mm_argtable_set_addr(eng.at_, 4, pa);
                    mm_enc_set_argtable(eng.ctx_, eng.at_);
                    mm_enc_dispatch_tg(eng.ctx_, 32, R, 1, 128, 1, 1);
                    mm_enc_barrier(eng.ctx_);
                }
            });
            double t_hc_wn = b1([&]() {
                for (uint32_t l = 0; l < 40; ++l) {
                    for (int k = 0; k < 2; ++k) {
                        const auto& hc = k ? eng.W_.layers[l].mlp_hc : eng.W_.layers[l].attn_hc;
                        struct { uint32_t R, H, has_w; float eps; } p{R, 2048, 1u, qwen4::Qwen4Config::RMS_EPS};
                        uint64_t pa = mm_push_constants(eng.ctx_, &p, sizeof(p));
                        mm_enc_set_pipeline(eng.ctx_, eng.p_hc_write_norm);
                        mm_argtable_set_addr(eng.at_, 0, eng.sc_h_res.gpu_addr);
                        mm_argtable_set_addr(eng.at_, 1, eng.sc_branch.gpu_addr);
                        mm_argtable_set_addr(eng.at_, 2, eng.sc_hc_inj.gpu_addr);
                        mm_argtable_set_addr(eng.at_, 3, hc.hc_norm.gpu_addr);
                        mm_argtable_set_addr(eng.at_, 4, eng.sc_normed.gpu_addr);
                        mm_argtable_set_addr(eng.at_, 5, pa);
                        mm_enc_set_argtable(eng.ctx_, eng.at_);
                        mm_enc_dispatch_tg(eng.ctx_, 4, R, 1, 256, 1, 1);
                        mm_enc_barrier(eng.ctx_);
                    }
                }
            });
            double t_hc_dn = b1([&]() {
                for (uint32_t l = 0; l < 40; ++l) for (int k = 0; k < 2; ++k) {
                    const auto& hc = k ? eng.W_.layers[l].mlp_hc : eng.W_.layers[l].attn_hc;
                    struct { int32_t M, K; uint32_t lowrank, has_inj; } p{(int32_t)R, 8192, 256u, 1u};
                    uint64_t pa = mm_push_constants(eng.ctx_, &p, sizeof(p));
                    mm_enc_set_pipeline(eng.ctx_, eng.p_hc_down_act_nax);
                    mm_argtable_set_addr(eng.at_, 0, eng.sc_normed.gpu_addr);
                    mm_argtable_set_addr(eng.at_, 1, hc.down_inj.gpu_addr);
                    mm_argtable_set_addr(eng.at_, 2, eng.sc_hc_mix_act.gpu_addr);
                    mm_argtable_set_addr(eng.at_, 3, eng.sc_hc_inj.gpu_addr);
                    mm_argtable_set_addr(eng.at_, 4, pa);
                    mm_enc_set_argtable(eng.ctx_, eng.at_);
                    mm_enc_dispatch_tg(eng.ctx_, 5, (R + 63u) >> 6, 1, 128, 1, 1);
                    mm_enc_barrier(eng.ctx_);
                }
            });
            double t_hc_up = b1([&]() {
                for (uint32_t l = 0; l < 40; ++l) for (int k = 0; k < 2; ++k) {
                    const auto& hc = k ? eng.W_.layers[l].mlp_hc : eng.W_.layers[l].attn_hc;
                    eng.enc_linear(eng.sc_hc_mix_act.gpu_addr, hc.up.gpu_addr, eng.sc_hc_up_raw.gpu_addr, R, 8192, 256);
                }
            });
            double t_hc_mix = b1([&]() {
                for (uint32_t l = 0; l < 40; ++l) for (int k = 0; k < 2; ++k) {
                    struct { uint32_t R, H; } p{R, 2048};
                    uint64_t pa = mm_push_constants(eng.ctx_, &p, sizeof(p));
                    mm_enc_set_pipeline(eng.ctx_, eng.p_hc_up_mix_pf);
                    mm_argtable_set_addr(eng.at_, 0, eng.sc_hc_up_raw.gpu_addr);
                    mm_argtable_set_addr(eng.at_, 1, eng.sc_normed.gpu_addr);
                    mm_argtable_set_addr(eng.at_, 2, eng.sc_mixed.gpu_addr);
                    mm_argtable_set_addr(eng.at_, 3, pa);
                    mm_enc_set_argtable(eng.ctx_, eng.at_);
                    mm_enc_dispatch_threads(eng.ctx_, 512, R, 1, 64, 4, 1);
                    mm_enc_barrier(eng.ctx_);
                }
            });
            double t_hc_up8 = b1([&]() {
                for (uint32_t l = 0; l < 40; ++l) for (int k = 0; k < 2; ++k) {
                    const auto& hc = k ? eng.W_.layers[l].mlp_hc : eng.W_.layers[l].attn_hc;
                    struct { int32_t M, H, K; uint32_t pad; } p{(int32_t)R, 2048, 256, 0u};
                    uint64_t pa = mm_push_constants(eng.ctx_, &p, sizeof(p));
                    mm_enc_set_pipeline(eng.ctx_, eng.p_hc_up_mix_nax_8sg);
                    mm_argtable_set_addr(eng.at_, 0, eng.sc_hc_mix_act.gpu_addr);
                    mm_argtable_set_addr(eng.at_, 1, hc.up.gpu_addr);
                    mm_argtable_set_addr(eng.at_, 2, eng.sc_normed.gpu_addr);
                    mm_argtable_set_addr(eng.at_, 3, eng.sc_mixed.gpu_addr);
                    mm_argtable_set_addr(eng.at_, 4, pa);
                    mm_enc_set_argtable(eng.ctx_, eng.at_);
                    mm_enc_dispatch_tg(eng.ctx_, 32, (R + 63u) >> 6, 1, 256, 1, 1);
                    mm_enc_barrier(eng.ctx_);
                }
            });
            // MoE Up A/B: Gather + Fused m64 vs Direct-Gather 8-SG Fused m64 (eliminates gather!)
            // First populate real router indices on layer 0
            std::vector<int32_t> ptmp(R);
            for (uint32_t i = 0; i < R; ++i) ptmp[i] = 100 + (int32_t)(i % 30000);
            eng.seq_.reset();
            eng.forward_chunk_slot(0, ptmp.data(), R, 0, false, nullptr, false);
            double t_moe_gath_up = b1([&]() {
                for (uint32_t l = 0; l < 40; ++l) {
                    const auto& m = eng.W_.layers[l].moe;
                    mm_enc_set_pipeline(eng.ctx_, eng.p_moe_pf_gather);
                    mm_argtable_set_addr(eng.at_, 0, eng.sc_mixed.gpu_addr);
                    mm_argtable_set_addr(eng.at_, 1, eng.sc_pf_sorted_tok.gpu_addr);
                    mm_argtable_set_addr(eng.at_, 2, eng.sc_pf_x_packed.gpu_addr);
                    mm_enc_set_argtable(eng.ctx_, eng.at_);
                    mm_enc_dispatch_tg(eng.ctx_, R * 8u, 1, 1, 256, 1, 1);
                    mm_enc_barrier(eng.ctx_);
                    mm_enc_set_pipeline(eng.ctx_, eng.p_moe_pf_up_nax);
                    mm_argtable_set_addr(eng.at_, 0, eng.sc_pf_x_packed.gpu_addr);
                    mm_argtable_set_addr(eng.at_, 1, m.gate_up_proj.gpu_addr);
                    mm_argtable_set_addr(eng.at_, 2, eng.sc_pf_tile_exp.gpu_addr);
                    mm_argtable_set_addr(eng.at_, 3, eng.sc_pf_tile_m0.gpu_addr);
                    mm_argtable_set_addr(eng.at_, 4, eng.sc_pf_tile_mc.gpu_addr);
                    mm_argtable_set_addr(eng.at_, 5, eng.sc_moe_act.gpu_addr);
                    mm_enc_set_argtable(eng.ctx_, eng.at_);
                    mm_enc_dispatch_tg_indirect(eng.ctx_, eng.sc_pf_ind_up.gpu_addr, 128, 1, 1);
                    mm_enc_barrier(eng.ctx_);
                }
            });
            double t_moe_dg_up = b1([&]() {
                for (uint32_t l = 0; l < 40; ++l) {
                    const auto& m = eng.W_.layers[l].moe;
                    mm_enc_set_pipeline(eng.ctx_, eng.p_moe_pf_up_nax_dg);
                    mm_argtable_set_addr(eng.at_, 0, eng.sc_mixed.gpu_addr);
                    mm_argtable_set_addr(eng.at_, 1, m.gate_up_proj.gpu_addr);
                    mm_argtable_set_addr(eng.at_, 2, eng.sc_pf_sorted_tok.gpu_addr);
                    mm_argtable_set_addr(eng.at_, 3, eng.sc_pf_tile_exp.gpu_addr);
                    mm_argtable_set_addr(eng.at_, 4, eng.sc_pf_tile_m0.gpu_addr);
                    mm_argtable_set_addr(eng.at_, 5, eng.sc_pf_tile_mc.gpu_addr);
                    mm_argtable_set_addr(eng.at_, 6, eng.sc_moe_act.gpu_addr);
                    mm_enc_set_argtable(eng.ctx_, eng.at_);
                    mm_enc_dispatch_tg_indirect(eng.ctx_, eng.sc_pf_ind_up.gpu_addr, 256, 1, 1);
                    mm_enc_barrier(eng.ctx_);
                }
            });
            double t_moe_dg_bk128 = b1([&]() {
                for (uint32_t l = 0; l < 40; ++l) {
                    const auto& m = eng.W_.layers[l].moe;
                    mm_enc_set_pipeline(eng.ctx_, eng.p_moe_pf_up_nax_dg_bk128);
                    mm_argtable_set_addr(eng.at_, 0, eng.sc_mixed.gpu_addr);
                    mm_argtable_set_addr(eng.at_, 1, m.gate_up_proj.gpu_addr);
                    mm_argtable_set_addr(eng.at_, 2, eng.sc_pf_sorted_tok.gpu_addr);
                    mm_argtable_set_addr(eng.at_, 3, eng.sc_pf_tile_exp.gpu_addr);
                    mm_argtable_set_addr(eng.at_, 4, eng.sc_pf_tile_m0.gpu_addr);
                    mm_argtable_set_addr(eng.at_, 5, eng.sc_pf_tile_mc.gpu_addr);
                    mm_argtable_set_addr(eng.at_, 6, eng.sc_moe_act.gpu_addr);
                    mm_enc_set_argtable(eng.ctx_, eng.at_);
                    mm_enc_dispatch_tg_indirect(eng.ctx_, eng.sc_pf_ind_up.gpu_addr, 256, 1, 1);
                    mm_enc_barrier(eng.ctx_);
                }
            });
            printf("\n=== Wave 1G A/B (R=4096) ===\n");
            printf("  40x MoE Up: dg_bk64=%.2f | dg_bk128=%.2f ms\n", t_moe_dg_up, t_moe_dg_bk128);

            // Compare true cached=0 4K & 16K cold!
            eng.prefix_cache_.clear();
            std::vector<int32_t> p4k(4607), p4k_b(4607), p16k(18608);
            for (size_t i = 0; i < 4607; ++i) { p4k[i] = 100 + (int32_t)(i % 30000); p4k_b[i] = 200 + (int32_t)(i % 30000); }
            for (size_t i = 0; i < 18608; ++i) p16k[i] = 777 + (int32_t)((i * 3) % 30000);
            uint64_t rng = 42; uint32_t cc1 = 0, cc2 = 0, cc16 = 0; double m1 = 0, m2 = 0, m16 = 0;
            int32_t f1 = eng.prefill_slot_cached(0, p4k, false, 0.0f, 0, 1.0f, rng, &cc1, &m1);
            int32_t f2 = eng.prefill_slot_cached(0, p4k_b, false, 0.0f, 0, 1.0f, rng, &cc2, &m2);
            int32_t f16 = eng.prefill_slot_cached(0, p16k, false, 0.0f, 0, 1.0f, rng, &cc16, &m16);
            printf("  4K cold #1 (cached=%u): %6.1f ms -> %7.1f tok/s (tok=%d)\n", cc1, m1, 4607.0 / (m1 * 1e-3), f1);
            printf("  4K cold #2 (cached=%u): %6.1f ms -> %7.1f tok/s (tok=%d)\n", cc2, m2, 4607.0 / (m2 * 1e-3), f2);
            printf(" 16K cold    (cached=%u): %6.1f ms -> %7.1f tok/s (tok=%d)\n", cc16, m16, 18608.0 / (m16 * 1e-3), f16);
            return 0;
        }
        if (argc > 3 && std::string(argv[3]) == "--diag") {
        // 1. Compare flash_prefill_d256_nax vs exact scalar flash_prefill_d256_gate at past_len=0 & past_len=2048!
        auto* p_fa_ref = mm_pipeline_create(eng.ctx_, "flash_prefill_d256_gate");
        std::vector<int32_t> p256(256);
        for (int i = 0; i < 256; ++i) p256[i] = 100 + (i * 37) % 10000;
        eng.seq_.reset();
        int32_t tok_nax = 0, tok_ref = 0;
        eng.forward_chunk(p256.data(), 256, 1, false, &tok_nax, false);
        // Now test layer 3 FA directly: NAX vs scalar ref on same q/k/v!
        {
            const uint32_t R = 128, past = 128;
            // Fill KV cache with 256 tokens
            eng.seq_.reset();
            eng.forward_chunk(p256.data(), 256, 0, false, nullptr, false);
            // Run layer 3 qkv + prep for 128 tokens at past_len=128
            const auto& fa = eng.W_.layers[3].fa;
            int fs = eng.fa_slot_[3];
            std::vector<uint16_t> out_nax(R * 4096), out_ref(R * 4096);
            // NAX path (packed Q)
            mm_cmd_begin(eng.ctx_); mm_enc_begin(eng.ctx_);
            eng.enc_linear(eng.sc_mixed.gpu_addr, fa.qkv_proj.gpu_addr, eng.sc_fa_qkv.gpu_addr, R, 9216, 2048);
            {
                struct { uint32_t R, past_len, max_ctx, L_a; int32_t fork_pos; float theta, eps; int32_t rope_pos_offset; } p{R, past, eng.seq_.max_ctx, R, 0, qwen4::Qwen4Config::ROPE_THETA, qwen4::Qwen4Config::RMS_EPS, 0};
                uint64_t pa = mm_push_constants(eng.ctx_, &p, sizeof(p));
                mm_enc_set_pipeline(eng.ctx_, eng.p_fa_prep);
                mm_argtable_set_addr(eng.at_, 0, eng.sc_fa_qkv.gpu_addr);
                mm_argtable_set_addr(eng.at_, 1, fa.q_norm.gpu_addr);
                mm_argtable_set_addr(eng.at_, 2, fa.k_norm.gpu_addr);
                mm_argtable_set_addr(eng.at_, 3, eng.sc_fa_q.gpu_addr);
                mm_argtable_set_addr(eng.at_, 4, eng.sc_fa_gate.gpu_addr);
                mm_argtable_set_addr(eng.at_, 5, eng.seq_.fa_k[fs].gpu_addr);
                mm_argtable_set_addr(eng.at_, 6, eng.seq_.fa_v[fs].gpu_addr);
                mm_argtable_set_addr(eng.at_, 7, pa);
                mm_enc_set_argtable(eng.ctx_, eng.at_);
                mm_enc_dispatch_tg(eng.ctx_, 18, R, 1, 256, 1, 1);
                mm_enc_barrier(eng.ctx_);
            }
            {
                struct { uint32_t R, past_len; float scale; } p{R, past, 0.0625f};
                uint64_t pa = mm_push_constants(eng.ctx_, &p, sizeof(p));
                mm_enc_set_pipeline(eng.ctx_, eng.p_fa_pf);
                mm_argtable_set_addr(eng.at_, 0, eng.sc_fa_q.gpu_addr);
                mm_argtable_set_addr(eng.at_, 1, eng.seq_.fa_k[fs].gpu_addr);
                mm_argtable_set_addr(eng.at_, 2, eng.seq_.fa_v[fs].gpu_addr);
                mm_argtable_set_addr(eng.at_, 3, eng.sc_fa_gate.gpu_addr);
                mm_argtable_set_addr(eng.at_, 4, eng.sc_fa_out.gpu_addr);
                mm_argtable_set_addr(eng.at_, 5, pa);
                mm_enc_set_argtable(eng.ctx_, eng.at_);
                mm_enc_dispatch_tg(eng.ctx_, 2, (R + 3u) >> 2, 1, 256, 1, 1);
                mm_enc_barrier(eng.ctx_);
            }
            mm_enc_end(eng.ctx_); mm_cmd_submit_and_wait(eng.ctx_, nullptr);
            std::memcpy(out_nax.data(), eng.sc_fa_out.cpu_ptr, R * 4096 * 2);

            // Unpack sc_fa_q [2, R, 8, 256] -> [R, 16, 256] into sc_ple_gv for scalar ref!
            uint16_t* qp_in = (uint16_t*)eng.sc_fa_q.cpu_ptr;
            uint16_t* qp_un = (uint16_t*)eng.sc_gdn_y.cpu_ptr; // scratch
            // Wait: sc_gdn_y aliases sc_pf_pool! Use a CPU vector then copy into sc_mtp_h_save!
            std::vector<uint16_t> q_un(R * 4096);
            for (uint32_t hkv = 0; hkv < 2; ++hkv)
                for (uint32_t r = 0; r < R; ++r)
                    for (uint32_t hi = 0; hi < 8; ++hi)
                        std::memcpy(&q_un[(r * 16 + hkv * 8 + hi) * 256], &qp_in[((hkv * R + r) * 8 + hi) * 256], 256 * 2);
            std::memcpy(eng.sc_mtp_h_save.cpu_ptr, q_un.data(), R * 4096 * 2);
            mm_cmd_begin(eng.ctx_); mm_enc_begin(eng.ctx_);
            {
                struct { uint32_t R, past_len; float scale; } p{R, past, 0.0625f};
                uint64_t pa = mm_push_constants(eng.ctx_, &p, sizeof(p));
                mm_enc_set_pipeline(eng.ctx_, p_fa_ref);
                mm_argtable_set_addr(eng.at_, 0, eng.sc_mtp_h_save.gpu_addr);
                mm_argtable_set_addr(eng.at_, 1, eng.seq_.fa_k[fs].gpu_addr);
                mm_argtable_set_addr(eng.at_, 2, eng.seq_.fa_v[fs].gpu_addr);
                mm_argtable_set_addr(eng.at_, 3, eng.sc_fa_gate.gpu_addr);
                mm_argtable_set_addr(eng.at_, 4, eng.sc_fa_out.gpu_addr);
                mm_argtable_set_addr(eng.at_, 5, pa);
                mm_enc_set_argtable(eng.ctx_, eng.at_);
                mm_enc_dispatch_tg(eng.ctx_, 16, (R + 3u) >> 2, 1, 128, 1, 1);
                mm_enc_barrier(eng.ctx_);
            }
            mm_enc_end(eng.ctx_); mm_cmd_submit_and_wait(eng.ctx_, nullptr);
            std::memcpy(out_ref.data(), eng.sc_fa_out.cpu_ptr, R * 4096 * 2);
            double max_d = 0, sum_d = 0, max_hkv0 = 0, max_hkv1 = 0;
            for (uint32_t r = 0; r < R; ++r)
                for (uint32_t h = 0; h < 16; ++h)
                    for (uint32_t d = 0; d < 256; ++d) {
                        uint32_t idx = (r * 16 + h) * 256 + d;
                        float a = qwen4::Qwen4Engine::bf16_to_f32(out_nax[idx]);
                        float b = qwen4::Qwen4Engine::bf16_to_f32(out_ref[idx]);
                        double diff = std::abs(a - b);
                        max_d = std::max(max_d, diff);
                        if (h < 8) max_hkv0 = std::max(max_hkv0, diff);
                        else max_hkv1 = std::max(max_hkv1, diff);
                        sum_d += diff;
                    }
            printf("[DIAG FA NAX vs REF] R=%u past=%u: max_diff=%.6f (hkv0=%.6f hkv1=%.6f) mean_diff=%.6f\n",
                   R, past, max_d, max_hkv0, max_hkv1, sum_d / (R * 4096.0));
        }
        // 1B. Compare Chunkwise WY NAX GDN vs Sequential gdn_recurrence_f32_2dv on real layer 0 activations (R=256)!
        {
            const uint32_t R = 256;
            const auto& g = eng.W_.layers[0].gdn;
            std::vector<uint16_t> y_ref(R * 4096), y_nax(R * 4096);
            std::vector<float> s_ref(32 * 128 * 128), s_nax(32 * 128 * 128);
            std::memset(eng.seq_.gdn_ssm[0].cpu_ptr, 0, 32 * 128 * 128 * 4);
            std::memset(eng.seq_.gdn_conv[0].cpu_ptr, 0, eng.seq_.gdn_conv[0].size);
            // Prepare real q, k, v, gb from layer 0
            mm_cmd_begin(eng.ctx_); mm_enc_begin(eng.ctx_);
            eng.enc_linear(eng.sc_mixed.gpu_addr, g.in_proj_all.gpu_addr, eng.sc_qkvzba.gpu_addr, R, 12352, 2048);
            {
                struct { uint32_t R, C, stride, L_a, fork_pos, use_map, row_map[8], chk_r; } pc{R, 8192, 12352, R, 0, 0, {0,1,2,3,4,5,6,7}, 0u};
                uint64_t pac = mm_push_constants(eng.ctx_, &pc, sizeof(pc));
                mm_enc_set_pipeline(eng.ctx_, eng.p_gdn_conv_pf);
                mm_argtable_set_addr(eng.at_, 0, eng.sc_qkvzba.gpu_addr); mm_argtable_set_addr(eng.at_, 1, eng.seq_.gdn_conv[0].gpu_addr);
                mm_argtable_set_addr(eng.at_, 2, eng.seq_.snap_gdn_conv[0].gpu_addr); mm_argtable_set_addr(eng.at_, 3, g.conv_w.gpu_addr);
                mm_argtable_set_addr(eng.at_, 4, eng.sc_gdn_q.gpu_addr); mm_argtable_set_addr(eng.at_, 5, eng.sc_gdn_k.gpu_addr);
                mm_argtable_set_addr(eng.at_, 6, eng.sc_gdn_v.gpu_addr); mm_argtable_set_addr(eng.at_, 7, pac);
                mm_argtable_set_addr(eng.at_, 8, eng.seq_.snap_gdn_conv[0].gpu_addr);
                mm_enc_set_argtable(eng.ctx_, eng.at_); mm_enc_dispatch_tg(eng.ctx_, 64, (R + 15u) >> 4, 1, 128, 1, 1);
                struct { uint32_t R, stride, L_a, fork_pos, use_map, row_map[8], chk_r; } pr{R, 12352, R, 0, 0, {0,1,2,3,4,5,6,7}, 0u};
                uint64_t par = mm_push_constants(eng.ctx_, &pr, sizeof(pr));
                mm_enc_set_pipeline(eng.ctx_, eng.p_gdn_gb);
                mm_argtable_set_addr(eng.at_, 0, eng.sc_qkvzba.gpu_addr); mm_argtable_set_addr(eng.at_, 1, g.A_log.gpu_addr);
                mm_argtable_set_addr(eng.at_, 2, g.dt_bias.gpu_addr); mm_argtable_set_addr(eng.at_, 3, eng.sc_gdn_gb.gpu_addr);
                mm_argtable_set_addr(eng.at_, 4, par);
                mm_enc_set_argtable(eng.ctx_, eng.at_); mm_enc_dispatch_tg(eng.ctx_, R, 1, 1, 32, 1, 1); mm_enc_barrier(eng.ctx_);
                // Run sequential ref
                mm_enc_set_pipeline(eng.ctx_, eng.p_gdn_rec_2dv);
                mm_argtable_set_addr(eng.at_, 0, eng.sc_gdn_q.gpu_addr); mm_argtable_set_addr(eng.at_, 1, eng.sc_gdn_k.gpu_addr);
                mm_argtable_set_addr(eng.at_, 2, eng.sc_gdn_v.gpu_addr); mm_argtable_set_addr(eng.at_, 3, eng.sc_gdn_gb.gpu_addr);
                mm_argtable_set_addr(eng.at_, 4, eng.seq_.gdn_ssm[0].gpu_addr); mm_argtable_set_addr(eng.at_, 5, eng.seq_.snap_gdn_ssm[0].gpu_addr);
                mm_argtable_set_addr(eng.at_, 6, eng.sc_gdn_y.gpu_addr); mm_argtable_set_addr(eng.at_, 7, par);
                mm_argtable_set_addr(eng.at_, 8, eng.seq_.snap_gdn_ssm[0].gpu_addr);
                mm_enc_set_argtable(eng.ctx_, eng.at_); mm_enc_dispatch_tg(eng.ctx_, 32, 16, 1, 128, 1, 1); mm_enc_barrier(eng.ctx_);
            }
            mm_enc_end(eng.ctx_); mm_cmd_submit_and_wait(eng.ctx_, nullptr);
            std::memcpy(y_ref.data(), eng.sc_gdn_y.cpu_ptr, R * 4096 * 2);
            std::memcpy(s_ref.data(), eng.seq_.snap_gdn_ssm[0].cpu_ptr, 32 * 128 * 128 * 4);

            // Run Chunkwise WY NAX from SAME zero initial state
            mm_cmd_begin(eng.ctx_); mm_enc_begin(eng.ctx_);
            {
                uint32_t nc = (R + 63u) >> 6;
                struct { uint32_t R, num_chunks, chk_chunk, pad; } cp{R, nc, 0u, 0u};
                uint64_t pac = mm_push_constants(eng.ctx_, &cp, sizeof(cp));
                mm_enc_set_pipeline(eng.ctx_, eng.p_gdn_wy_prep);
                mm_argtable_set_addr(eng.at_, 0, eng.sc_gdn_q.gpu_addr); mm_argtable_set_addr(eng.at_, 1, eng.sc_gdn_k.gpu_addr);
                mm_argtable_set_addr(eng.at_, 2, eng.sc_gdn_v.gpu_addr); mm_argtable_set_addr(eng.at_, 3, eng.sc_gdn_gb.gpu_addr);
                mm_argtable_set_addr(eng.at_, 4, eng.sc_gdn_gated.gpu_addr); mm_argtable_set_addr(eng.at_, 5, eng.sc_moe_act.gpu_addr);
                mm_argtable_set_addr(eng.at_, 6, eng.sc_pf_sh_out.gpu_addr); mm_argtable_set_addr(eng.at_, 7, eng.sc_moe_pre.gpu_addr);
                mm_argtable_set_addr(eng.at_, 8, pac);
                mm_enc_set_argtable(eng.ctx_, eng.at_); mm_enc_dispatch_tg(eng.ctx_, 32, nc, 1, 128, 1, 1); mm_enc_barrier(eng.ctx_);
                mm_enc_set_pipeline(eng.ctx_, eng.p_gdn_state_nax);
                mm_argtable_set_addr(eng.at_, 0, eng.sc_gdn_q.gpu_addr); mm_argtable_set_addr(eng.at_, 1, eng.sc_gdn_k.gpu_addr);
                mm_argtable_set_addr(eng.at_, 2, eng.sc_gdn_gated.gpu_addr); mm_argtable_set_addr(eng.at_, 3, eng.sc_moe_act.gpu_addr);
                mm_argtable_set_addr(eng.at_, 4, eng.sc_pf_sh_out.gpu_addr); mm_argtable_set_addr(eng.at_, 5, eng.sc_moe_pre.gpu_addr);
                mm_argtable_set_addr(eng.at_, 6, eng.seq_.gdn_ssm[0].gpu_addr); mm_argtable_set_addr(eng.at_, 7, eng.seq_.snap_gdn_ssm[0].gpu_addr);
                mm_argtable_set_addr(eng.at_, 8, eng.seq_.snap_gdn_ssm[0].gpu_addr); mm_argtable_set_addr(eng.at_, 9, eng.sc_gdn_y.gpu_addr);
                mm_argtable_set_addr(eng.at_, 10, pac);
                mm_enc_set_argtable(eng.ctx_, eng.at_); mm_enc_dispatch_tg(eng.ctx_, 32, 2, 1, 256, 1, 1); mm_enc_barrier(eng.ctx_);
            }
            mm_enc_end(eng.ctx_); mm_cmd_submit_and_wait(eng.ctx_, nullptr);
            std::memcpy(y_nax.data(), eng.sc_gdn_y.cpu_ptr, R * 4096 * 2);
            std::memcpy(s_nax.data(), eng.seq_.snap_gdn_ssm[0].cpu_ptr, 32 * 128 * 128 * 4);
            double ym = 0, ys = 0, sm = 0, ss = 0;
            for (size_t i = 0; i < y_ref.size(); ++i) {
                double d = std::abs(qwen4::Qwen4Engine::bf16_to_f32(y_nax[i]) - qwen4::Qwen4Engine::bf16_to_f32(y_ref[i]));
                ym = std::max(ym, d); ys += d;
            }
            for (size_t i = 0; i < s_ref.size(); ++i) {
                double d = std::abs(s_nax[i] - s_ref[i]);
                sm = std::max(sm, d); ss += d;
            }
            printf("[DIAG GDN WY NAX vs 2DV] R=%u: y max_diff=%.6f mean=%.6f | state max_diff=%.6f mean=%.6f\n",
                   R, ym, ys / y_ref.size(), sm, ss / s_ref.size());
        }
        // 2. Compare AR (R=1) vs generate_greedy_mtp (linear d=3) vs generate_greedy_tree (BR=2) on 64 tokens!
        std::vector<int32_t> pr = {151644, 872, 198, 22480, 15517, 429, 1052, 525, 42089, 1657, 7960, 5109, 315, 279, 1352, 220, 19, 74, 489, 220, 18, 11, 21172, 1449, 3019, 9355, 13, 151645, 198, 151644, 77091, 198};
        // AR ref
        eng.seq_.reset();
        int32_t tok = eng.prefill(pr);
        std::vector<int32_t> ar = {tok};
        for (int i = 1; i < 64; ++i) {
            eng.forward_chunk(&tok, 1, 1, false, &tok, false);
            ar.push_back(tok);
        }
        auto lin = eng.generate_greedy_mtp(pr, 64, 3, 98304);
        auto tr  = eng.generate_greedy_tree(pr, 64, 98304, true, true);
        int ml = 0, mt = 0, fl = -1, ft = -1;
        for (int i = 0; i < 64; ++i) {
            if (lin[i] == ar[i]) ml++; else if (fl < 0) fl = i;
            if (tr[i]  == ar[i]) mt++; else if (ft < 0) ft = i;
        }
        printf("[DIAG DECODE 64t] AR vs lin_d3: %d/64 (first_diff=%d) | AR vs tree: %d/64 (first_diff=%d)\n",
               ml, fl, mt, ft);
        return 0;
    }

    std::vector<int32_t> p32(32, 100);
    eng.prefill(p32);

    printf("\n=== Bare-Metal Component Breakdown (ms, single MTL4CommandBuffer each) ===\n");
    for (uint32_t R : {1u, 2u, 4u, 6u, 8u, 12u, 16u}) {
        double t_hc = bench_ms([&](){
            mm_cmd_begin(eng.ctx_); mm_enc_begin(eng.ctx_);
            for (int l = 0; l < 40; ++l) {
                eng.enc_hc(eng.W_.layers[l].attn_hc, R, false);
                eng.enc_hc(eng.W_.layers[l].mlp_hc, R, false);
            }
            eng.enc_hc(eng.W_.final_hc, R, false);
            mm_enc_end(eng.ctx_); mm_cmd_submit_and_wait(eng.ctx_, nullptr);
        });
        double t_gdn = bench_ms([&](){
            mm_cmd_begin(eng.ctx_); mm_enc_begin(eng.ctx_);
            for (int l = 0; l < 40; ++l)
                if (!eng.W_.layers[l].is_full) eng.enc_gdn(eng.seq_, eng.W_.layers[l].gdn, eng.gdn_slot_[l], R);
            mm_enc_end(eng.ctx_); mm_cmd_submit_and_wait(eng.ctx_, nullptr);
        });
        double t_fa = bench_ms([&](){
            mm_cmd_begin(eng.ctx_); mm_enc_begin(eng.ctx_);
            for (int l = 0; l < 40; ++l)
                if (eng.W_.layers[l].is_full) {
                    int fs = eng.fa_slot_[l];
                    eng.enc_full_attn(eng.W_.layers[l].fa, eng.seq_.fa_k[fs], eng.seq_.fa_v[fs], 256, R);
                }
            mm_enc_end(eng.ctx_); mm_cmd_submit_and_wait(eng.ctx_, nullptr);
        });
        double t_moe = bench_ms([&](){
            mm_cmd_begin(eng.ctx_); mm_enc_begin(eng.ctx_);
            for (int l = 0; l < 40; ++l) eng.enc_moe(eng.W_.layers[l].moe, R);
            mm_enc_end(eng.ctx_); mm_cmd_submit_and_wait(eng.ctx_, nullptr);
        });
        double t_lm = bench_ms([&](){
            mm_cmd_begin(eng.ctx_); mm_enc_begin(eng.ctx_);
            eng.enc_linear(eng.sc_mixed.gpu_addr, eng.W_.lm_head.gpu_addr, eng.sc_logits.gpu_addr, R, qwen4::Qwen4Config::VOCAB, 2048);
            mm_enc_end(eng.ctx_); mm_cmd_submit_and_wait(eng.ctx_, nullptr);
        });
        double t_ple = bench_ms([&](){
            mm_cmd_begin(eng.ctx_); mm_enc_begin(eng.ctx_);
            eng.enc_ple(R);
            mm_enc_end(eng.ctx_); mm_cmd_submit_and_wait(eng.ctx_, nullptr);
        });
        printf("  R=%u: 81xHC=%5.2f  30xGDN=%5.2f  10xFA=%5.2f  40xMoE=%5.2f  PLE=%4.2f  lm_head=%4.2f  | SUM=%5.2f ms\n",
               R, t_hc, t_gdn, t_fa, t_moe, t_ple, t_lm, t_hc+t_gdn+t_fa+t_moe+t_ple+t_lm);
    }

    eng.profile_components(4);
    eng.profile_components(8);
    eng.profile_prefill(2048, 0);
    eng.profile_prefill(2048, 14336);
    eng.profile_prefill(4096, 0);
    eng.profile_prefill(4096, 12288);

    // Quick A/B: gdn_rec_4dv vs gdn_rec_2dv at R=4096
    {
        uint32_t R = 4096;
        auto run_gdn = [&](MMPipeline* pipe, uint32_t gy, bool has_chk) {
            return bench_ms([&]() {
                mm_cmd_begin(eng.ctx_); mm_enc_begin(eng.ctx_);
                for (uint32_t l = 0; l < 40; ++l) if (!eng.W_.layers[l].is_full) {
                    int sl = eng.gdn_slot_[l];
                    struct { uint32_t R, stride, L_a, fork_pos, use_map, row_map[8], chk_r; } pr{R, 12352, R, 0, 0, {0,1,2,3,4,5,6,7}, 0u};
                    uint64_t par = mm_push_constants(eng.ctx_, &pr, sizeof(pr));
                    mm_enc_set_pipeline(eng.ctx_, pipe);
                    mm_argtable_set_addr(eng.at_, 0, eng.sc_gdn_q.gpu_addr);
                    mm_argtable_set_addr(eng.at_, 1, eng.sc_gdn_k.gpu_addr);
                    mm_argtable_set_addr(eng.at_, 2, eng.sc_gdn_v.gpu_addr);
                    mm_argtable_set_addr(eng.at_, 3, eng.sc_gdn_gb.gpu_addr);
                    mm_argtable_set_addr(eng.at_, 4, eng.seq_.gdn_ssm[sl].gpu_addr);
                    mm_argtable_set_addr(eng.at_, 5, eng.seq_.gdn_ssm[sl].gpu_addr);
                    mm_argtable_set_addr(eng.at_, 6, eng.sc_gdn_y.gpu_addr);
                    mm_argtable_set_addr(eng.at_, 7, par);
                    if (has_chk) mm_argtable_set_addr(eng.at_, 8, eng.seq_.snap_gdn_ssm[sl].gpu_addr);
                    mm_enc_set_argtable(eng.ctx_, eng.at_);
                    mm_enc_dispatch_tg(eng.ctx_, 32, gy, 1, 128, 1, 1);
                    mm_enc_barrier(eng.ctx_);
                }
                mm_enc_end(eng.ctx_); mm_cmd_submit_and_wait(eng.ctx_, nullptr);
            }, 1, 3);
        };
        double t4 = run_gdn(eng.p_gdn_rec_4dv, 8, false);
        double t2 = run_gdn(eng.p_gdn_rec_2dv, 16, true);
        double t1 = run_gdn(eng.p_gdn_rec, 32, false);
        printf("\n=== GDN Recurrence A/B (R=4096) ===\n  4dv(256 TG)=%.2f ms | 2dv(512 TG)=%.2f ms | 1dv(1024 TG)=%.2f ms\n", t4, t2, t1);

        // Dense NAX GEMM tile A/B on 30x GDN lin (R=4096): 64x64 vs 64x128 vs 128x64 vs 128x128!
        auto run_gemm = [&](MMPipeline* pipe, uint32_t bm, uint32_t bn, uint32_t thr) {
            return bench_ms([&]() {
                mm_cmd_begin(eng.ctx_); mm_enc_begin(eng.ctx_);
                for (uint32_t l = 0; l < 40; ++l) if (!eng.W_.layers[l].is_full) {
                    const auto& g = eng.W_.layers[l].gdn;
                    {
                        struct { int32_t M, N, K; uint32_t flags; } p{4096, 12352, 2048, 0};
                        uint64_t pa = mm_push_constants(eng.ctx_, &p, sizeof(p));
                        mm_enc_set_pipeline(eng.ctx_, pipe);
                        mm_argtable_set_addr(eng.at_, 0, eng.sc_mixed.gpu_addr);
                        mm_argtable_set_addr(eng.at_, 1, g.in_proj_all.gpu_addr);
                        mm_argtable_set_addr(eng.at_, 2, eng.sc_qkvzba.gpu_addr);
                        mm_argtable_set_addr(eng.at_, 3, pa);
                        mm_enc_set_argtable(eng.ctx_, eng.at_);
                        mm_enc_dispatch_tg(eng.ctx_, (12352u + bn - 1u) / bn, (4096u + bm - 1u) / bm, 1, thr, 1, 1);
                        mm_enc_barrier(eng.ctx_);
                    }
                    {
                        struct { int32_t M, N, K; uint32_t flags; } p{4096, 2048, 4096, 0};
                        uint64_t pa = mm_push_constants(eng.ctx_, &p, sizeof(p));
                        mm_enc_set_pipeline(eng.ctx_, pipe);
                        mm_argtable_set_addr(eng.at_, 0, eng.sc_gdn_gated.gpu_addr);
                        mm_argtable_set_addr(eng.at_, 1, g.out_proj.gpu_addr);
                        mm_argtable_set_addr(eng.at_, 2, eng.sc_branch.gpu_addr);
                        mm_argtable_set_addr(eng.at_, 3, pa);
                        mm_enc_set_argtable(eng.ctx_, eng.at_);
                        mm_enc_dispatch_tg(eng.ctx_, (2048u + bn - 1u) / bn, (4096u + bm - 1u) / bm, 1, thr, 1, 1);
                        mm_enc_barrier(eng.ctx_);
                    }
                }
                mm_enc_end(eng.ctx_); mm_cmd_submit_and_wait(eng.ctx_, nullptr);
            }, 1, 3);
        };
        double g64 = run_gemm(eng.p_gemm_nax, 64, 64, 128);
        double g64x128 = run_gemm(eng.p_gemm_nax_64x128, 64, 128, 256);
        double g128x64 = run_gemm(eng.p_gemm_nax_m128, 128, 64, 256);
        double g128x128 = run_gemm(eng.p_gemm_nax_128x128, 128, 128, 256);
        printf("=== Dense GEMM Tile A/B (30x GDN lin, R=4096) ===\n  64x64=%.2f | 64x128=%.2f | 128x64=%.2f | 128x128=%.2f ms\n",
               g64, g64x128, g128x64, g128x128);
    }

    // Quick parity check: R=1 step-by-step vs R=4/12 chunk forward (verifies warp router + moe_dn_dedup + smallm NAX!)
    {
        std::vector<int32_t> p16 = {151644, 872, 198, 3838, 374, 220, 17, 489, 220, 17, 30, 151645, 198, 151644, 77091, 198};
        eng.seq_.reset();
        int32_t ref_toks[16] = {};
        for (size_t i = 0; i < p16.size(); ++i) {
            eng.forward_chunk(&p16[i], 1, 1, false, &ref_toks[i], false);
        }
        eng.seq_.reset();
        int32_t c4_toks[16] = {};
        for (size_t i = 0; i < 16; i += 4) {
            eng.forward_chunk(&p16[i], 4, 4, false, &c4_toks[i], false);
        }
        eng.seq_.reset();
        int32_t c16_toks[16] = {};
        eng.forward_chunk(p16.data(), 16, 16, false, c16_toks, false);
        int m4 = 0, m16 = 0;
        for (int i = 0; i < 16; ++i) {
            if (c4_toks[i] == ref_toks[i]) m4++;
            if (c16_toks[i] == ref_toks[i]) m16++;
        }
        printf("\n=== Wave 2 Bit-Exact Parity ===\n  R=4 vs R=1: %d/16 | R=16 vs R=1: %d/16 (last: ref=%d r4=%d r16=%d)\n",
               m4, m16, ref_toks[15], c4_toks[15], c16_toks[15]);
    }
    // Quick parity check: verify 4K & 16K prefill exact first token + warm cache match!
    {
        std::vector<int32_t> p4k(4607), p4k_w(4605);
        for (size_t i = 0; i < p4k.size(); ++i) p4k[i] = 100 + (int32_t)(i % 30000);
        for (size_t i = 0; i < 4560; ++i) p4k_w[i] = p4k[i];
        for (size_t i = 4560; i < p4k_w.size(); ++i) p4k_w[i] = 500 + (int32_t)i;
        uint64_t rng = 42;
        uint32_t cc = 0, cw = 0;
        double mc = 0, mw = 0;
        int32_t fc = eng.prefill_slot_cached(0, p4k, false, 0.0f, 0, 1.0f, rng, &cc, &mc);
        int32_t fw = eng.prefill_slot_cached(0, p4k_w, false, 0.0f, 0, 1.0f, rng, &cw, &mw);
        eng.prefix_cache_.clear();
        int32_t fw_ref = eng.prefill_slot_cached(0, p4k_w, false, 0.0f, 0, 1.0f, rng, nullptr, nullptr);
        eng.prefix_cache_.clear();
        std::vector<int32_t> p16k(18608);
        for (size_t i = 0; i < p16k.size(); ++i) p16k[i] = 100 + (int32_t)(i % 30000);
        double m16 = 0;
        int32_t f16 = eng.prefill_slot_cached(0, p16k, false, 0.0f, 0, 1.0f, rng, nullptr, &m16);
        printf("\n=== Wave 1 Prefill E2E ===\n");
        printf("  4K cold (4607):  %6.1f ms -> %7.1f tok/s (tok=%d)\n", mc, 4607.0 / (mc * 1e-3), fc);
        printf("  4K warm (4605):  %6.1f ms (cached=%u, tok=%d vs ref=%d %s)\n", mw, cw, fw, fw_ref, fw == fw_ref ? "EXACT" : "DIFF");
        printf(" 16K cold (18608): %6.1f ms -> %7.1f tok/s (tok=%d)\n", m16, 18608.0 / (m16 * 1e-3), f16);
    }
    return 0;
}
