#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <thread>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "arena.hpp"
#include "metal_bridge.h"
#include "weights.hpp"

namespace qwen4 {

struct SequenceState {
    uint32_t max_ctx = 1048576;
    uint32_t pos = 0;         // number of tokens committed to target cache
    uint32_t mtp_pos = 0;     // number of tokens committed to MTP KV cache
    int32_t  rope_pos_offset = 0; // 0 for text-only; mm.mrope_delta for multimodal decode!
    int32_t ple_hist[2] = {(int32_t)Qwen4Config::EOS_ID, (int32_t)Qwen4Config::EOS_ID};

    // 10 Full-attention layers + 1 MTP layer KV caches (BF16 [max_ctx, 2, 256])
    Slice fa_k[10];
    Slice fa_v[10];
    Slice mtp_k;
    Slice mtp_v;

    // 30 Linear-attention (GDN) layers states
    Slice gdn_conv[30];       // [3, 8192] BF16
    Slice gdn_ssm[30];        // [32, 128, 128] FP32 (2 MiB each -> 60 MiB total)

    // Layer 1 PLE dilated conv state
    Slice ple_conv;           // [9, 8192] BF16

    // Rollback snapshot + verify-replay buffers for lossless speculative verify!
    int32_t snap_ple_hist[2] = {(int32_t)Qwen4Config::EOS_ID, (int32_t)Qwen4Config::EOS_ID};
    Slice snap_gdn_conv[30];
    Slice snap_gdn_ssm[30];
    Slice snap_ple_conv;
    Slice ver_gdn_qkvzba[30]; // [8, 12352] BF16 -> 5.9 MB total across 30 layers!
    Slice ver_ple_nc;         // [8, 8192] BF16
    Slice ver_ple_gv;         // [8, 8192] BF16

    bool has_spec = true;

    void bind_kv_pool(const Slice* pool_k, const Slice* pool_v, const Slice& pool_mk, const Slice& pool_mv,
                      uint32_t base_unit, uint32_t span, uint32_t unit_toks) {
        max_ctx = span * unit_toks;
        size_t off_b = (size_t)base_unit * (size_t)unit_toks * 2ull * 256ull * 2ull;
        size_t sz_b  = (size_t)max_ctx   * 2ull * 256ull * 2ull;
        auto sub_sl = [&](const Slice& base) {
            Slice s = base;
            s.offset += off_b;
            s.gpu_addr += off_b;
            s.cpu_ptr = static_cast<uint8_t*>(s.cpu_ptr) + off_b;
            s.size = sz_b;
            return s;
        };
        for (int i = 0; i < 10; ++i) {
            fa_k[i] = sub_sl(pool_k[i]);
            fa_v[i] = sub_sl(pool_v[i]);
        }
        if (has_spec) {
            mtp_k = sub_sl(pool_mk);
            mtp_v = sub_sl(pool_mv);
        }
    }

    void allocate_state_only(MetalArena& state_arena, bool alloc_spec = true, bool lazy_reset = false) {
        has_spec = alloc_spec;
        size_t conv_bytes = 3ull * 8192ull * 2ull;
        size_t ssm_bytes = 32ull * 128ull * 128ull * 4ull;
        size_t ver_qkv_bytes = 8ull * 12352ull * 2ull;
        for (int i = 0; i < 30; ++i) {
            gdn_conv[i] = state_arena.alloc(conv_bytes);
            gdn_ssm[i] = state_arena.alloc(ssm_bytes);
            if (alloc_spec) {
                snap_gdn_conv[i] = state_arena.alloc(conv_bytes);
                snap_gdn_ssm[i] = state_arena.alloc(ssm_bytes);
                ver_gdn_qkvzba[i] = state_arena.alloc(ver_qkv_bytes);
            }
        }
        ple_conv = state_arena.alloc(9ull * 8192ull * 2ull);
        if (alloc_spec) {
            snap_ple_conv = state_arena.alloc(9ull * 8192ull * 2ull);
            ver_ple_nc = state_arena.alloc(8ull * 8192ull * 2ull);
            ver_ple_gv = state_arena.alloc(8ull * 8192ull * 2ull);
        }
        if (!lazy_reset) reset();
    }

    void reset() {
        pos = 0;
        mtp_pos = 0;
        rope_pos_offset = 0;
        ple_hist[0] = (int32_t)Qwen4Config::EOS_ID;
        ple_hist[1] = (int32_t)Qwen4Config::EOS_ID;
        for (int i = 0; i < 30; ++i) {
            std::memset(gdn_conv[i].cpu_ptr, 0, gdn_conv[i].size);
            std::memset(gdn_ssm[i].cpu_ptr, 0, gdn_ssm[i].size);
        }
        std::memset(ple_conv.cpu_ptr, 0, ple_conv.size);
    }
};

struct PrefixSnapshot {
    std::vector<int32_t> tokens;
    uint32_t pos = 0;
    uint32_t mtp_pos = 0;
    bool has_mtp = false;
    int32_t ple_hist[2] = {};
    uint64_t lru_tick = 0;
    bool gpu_allocated = false;
    Slice fa_k[10];
    Slice fa_v[10];
    Slice mtp_k;
    Slice mtp_v;
    Slice gdn_conv[30];
    Slice gdn_ssm[30];
    Slice ple_conv;
    std::vector<uint8_t> h_res_last; // [8192] BF16 for exact MTP priming on suffix!
    bool has_exact = false;
    int32_t first_tok_greedy = 0;
};

class Qwen4Engine {
public:
    static constexpr uint32_t MAX_CHUNK = 6144;
    static constexpr uint32_t MAX_DECODE_R = 16;
    static constexpr uint32_t MAX_VERIFY_R = 192;
    static constexpr uint32_t NUM_SPLITS = 16;
    static constexpr uint32_t MAX_SLOTS = 64;
    static constexpr uint32_t KV_UNIT_TOKS = 4096;
    static constexpr uint32_t KV_POOL_UNITS = 256; // Elastic Contiguous KV Pool: 1,048,576 toks (22 GiB lazy virtual -> c1@1M / c2@512K / c4@256K / c8@128K / c64@16K!)
    static constexpr uint32_t PREFIX_SNAP_MAX_TOKS = 131072; // Cap prefix snapshots at 128K (2.5 GiB lazy/slot) to bound p_arena_!
    static constexpr size_t   MAX_PREFIX_SNAPS = 6;

    MMContext* ctx_ = nullptr;
    std::unique_ptr<MetalArena> w_arena_;
    std::unique_ptr<MetalArena> kv_arena_; // Move 37 R4/R6: Lazy GPU-demand Elastic KV Pool arena!
    std::unique_ptr<MetalArena> s_arena_;
    std::unique_ptr<MetalArena> p_arena_;
    Qwen4Weights W_;
    Slice kv_pool_fa_k_[10];
    Slice kv_pool_fa_v_[10];
    Slice kv_pool_mtp_k_;
    Slice kv_pool_mtp_v_;
    bool kv_unit_used_[KV_POOL_UNITS] = {};
    int kv_slot_base_[MAX_SLOTS];
    int kv_slot_span_[MAX_SLOTS];
    uint32_t global_max_ctx_ = 1048576;
    SequenceState slots_[MAX_SLOTS];
    SequenceState& seq_ = slots_[0];
    std::vector<PrefixSnapshot> prefix_cache_;
    uint64_t prefix_lru_ = 0;
    uint32_t last_prefill_chunk_[MAX_SLOTS] = {};
    MMArgTable* at_ = nullptr;
    bool exact_decode_mode_ = false; // Move 37 R5: 100% bit-exact FP32 dot() for R=17..64 decode/verify!
    bool allow_sb_lo_moe_ = false;   // Allow PURE_LO MoE at 17<=R<=64 (decode/verify + warm cache, NOT cold prefill!)

    // Pipelines
    MMPipeline* p_first_touch = nullptr;
    MMPipeline* p_embed_hc = nullptr;
    MMPipeline* p_scatter_mm_hc = nullptr;
    MMPipeline* p_hc_write_norm = nullptr;
    MMPipeline* p_hc_apply_write = nullptr;
    MMPipeline* p_hc_down_dec = nullptr;
    MMPipeline* p_hc_up_dec = nullptr;
    MMPipeline* p_hc_down_r[17] = {};
    MMPipeline* p_hc_up_r[17] = {};
    MMPipeline* p_hc_down_act_pf = nullptr;
    MMPipeline* p_hc_up_mix_pf = nullptr;
    MMPipeline* p_hc_down_act_nax = nullptr;
    MMPipeline* p_hc_up_mix_nax = nullptr;
    MMPipeline* p_hc_up_mix_nax_8sg = nullptr;
    MMPipeline* p_gemv = nullptr;
    MMPipeline* p_gemv_r[17] = {};
    MMPipeline* p_gemv_tm1_r[17] = {};
    MMPipeline* p_gemm_nax = nullptr;
    MMPipeline* p_gemm_nax_m128 = nullptr;
    MMPipeline* p_gemm_nax_64x128 = nullptr;
    MMPipeline* p_gemm_nax_128x128 = nullptr;
    MMPipeline* p_gemm_nax_m16n32 = nullptr;
    MMPipeline* p_moe_pf_up_dg_m128 = nullptr;
    MMPipeline* p_gdn_wy_s1_c32 = nullptr;
    MMPipeline* p_gdn_wy_s2_c32 = nullptr;
    MMPipeline* p_gdn_wy_s2_c32_dv16 = nullptr;
    MMPipeline* p_gemv_tgm_exact = nullptr;
    MMPipeline* p_hc_up_any_r = nullptr;
    MMPipeline* p_fa_pf_16k = nullptr;
    MMPipeline* p_fa_pf_bq64_16k = nullptr;
    MMPipeline* p_fa_pf_4sg_bk64 = nullptr;
    MMPipeline* p_fa_pf_4sg_bk128 = nullptr;
    MMPipeline* p_fa_pf_4sg_bk128_16k = nullptr;
    MMPipeline* p_fa_pf_skv_4sg = nullptr;
    MMPipeline* p_gemv_tm1_r32 = nullptr;
    MMPipeline* p_hc_down_r32 = nullptr;
    MMPipeline* p_gdn_conv_batch = nullptr;
    MMPipeline* p_gdn_gb_batch_save = nullptr;
    MMPipeline* p_gdn_rec_batch = nullptr;
    MMPipeline* p_fa_prep_batch = nullptr;
    MMPipeline* p_fa_split_batch = nullptr;
    MMPipeline* p_fa_red_batch = nullptr;
    MMPipeline* p_quant_lm_q4 = nullptr;
    MMPipeline* p_gemv_q4_r1 = nullptr;
    MMPipeline* p_gemv_q4_r2 = nullptr;
    MMPipeline* p_gemv_q4_r4 = nullptr;
    MMPipeline* p_argmax_top2 = nullptr;
    MMPipeline* p_ple_lookup = nullptr;
    MMPipeline* p_ple_lookup_batch = nullptr;
    MMPipeline* p_ple_gate = nullptr;
    MMPipeline* p_ple_conv = nullptr;
    MMPipeline* p_ple_conv_pf = nullptr;
    MMPipeline* p_gdn_conv = nullptr;
    MMPipeline* p_gdn_conv_pf = nullptr;
    MMPipeline* p_gdn_gb = nullptr;
    MMPipeline* p_gdn_rec = nullptr;
    MMPipeline* p_gdn_rec_4dv = nullptr;
    MMPipeline* p_gdn_rec_2dv = nullptr;
    MMPipeline* p_gdn_wy_prep = nullptr;
    MMPipeline* p_gdn_state_nax = nullptr;
    MMPipeline* p_gdn_ng = nullptr;
    MMPipeline* p_fa_prep = nullptr;
    MMPipeline* p_fa_prep_mrope3d = nullptr;
    MMPipeline* p_fa_dec_split = nullptr;
    MMPipeline* p_fa_dec_red = nullptr;
    MMPipeline* p_fa_pf = nullptr;
    MMPipeline* p_fa_pf_bq64 = nullptr;
    MMPipeline* p_fa_pf_skv = nullptr;
    MMPipeline* p_fa_pf_skv_red = nullptr;
    MMPipeline* p_moe_router = nullptr;
    MMPipeline* p_moe_up = nullptr;
    MMPipeline* p_moe_dn = nullptr;
    MMPipeline* p_moe_build_dedup = nullptr;
    MMPipeline* p_moe_up_dedup = nullptr;
    MMPipeline* p_moe_dn_dedup = nullptr;
    MMPipeline* p_moe_combine_sh = nullptr;
    MMPipeline* p_moe_up_q4 = nullptr;
    MMPipeline* p_moe_dn_q4 = nullptr;
    MMPipeline* p_moe_pf_sort = nullptr;
    MMPipeline* p_moe_pf_gather = nullptr;
    MMPipeline* p_moe_pf_up_nax = nullptr;
    MMPipeline* p_moe_pf_up_nax_dg = nullptr;
    MMPipeline* p_moe_pf_up_nax_dg_bk128 = nullptr;
    MMPipeline* p_moe_sb_sort = nullptr;
    MMPipeline* p_moe_sb_up_lo = nullptr;
    MMPipeline* p_moe_sb_dn_lo = nullptr;
    MMPipeline* p_moe_sb_combine_exact = nullptr;
    MMPipeline* p_moe_pf_up_nax_m128 = nullptr;
    MMPipeline* p_moe_pf_swiglu = nullptr;
    MMPipeline* p_moe_pf_dn_nax = nullptr;
    MMPipeline* p_moe_pf_dn_nax_bn128 = nullptr;
    MMPipeline* p_moe_pf_dn_nax_m128 = nullptr;
    MMPipeline* p_moe_pf_combine = nullptr;
    MMPipeline* p_argmax = nullptr;
    MMPipeline* p_sample_prep = nullptr;
    MMPipeline* p_sample_prep_pick = nullptr;
    MMPipeline* p_mtp_norm = nullptr;
    MMPipeline* p_mtp_fuse = nullptr;

    // Scratch buffers (sized for MAX_CHUNK = 4096 with aliased sc_pf_pool!)
    Slice sc_pf_pool;       // 240 MiB mutually-exclusive prefill scratch pool (GDN / FA / PLE / HC / MoE)
    Slice sc_tok_ids;       // [MAX_CHUNK] I32
    Slice sc_ple_hist;      // [2 + MAX_CHUNK] I32
    Slice sc_h_res;         // [MAX_CHUNK, 8192] BF16
    Slice sc_normed;        // [MAX_CHUNK, 8192] BF16
    Slice sc_hc_down_raw;   // [MAX_CHUNK, 260] BF16 (prefill)
    Slice sc_hc_mix_act;    // [MAX_CHUNK, 256] BF16
    Slice sc_hc_up_raw;     // [MAX_CHUNK, 8192] BF16 (prefill)
    Slice sc_hc_inj;        // [MAX_CHUNK, 4] BF16
    Slice sc_mixed;         // [MAX_CHUNK, 2048] BF16
    Slice sc_branch;        // [MAX_CHUNK, 2048] BF16
    // PLE scratch
    Slice sc_ple_emb;       // [MAX_CHUNK, 2048] BF16
    Slice sc_ple_kv;        // [MAX_CHUNK, 10240] BF16
    Slice sc_ple_gv;        // [MAX_CHUNK, 8192] BF16
    Slice sc_ple_nc;        // [MAX_CHUNK, 8192] BF16
    // GDN scratch
    Slice sc_qkvzba;        // [MAX_CHUNK, 12352] BF16
    Slice sc_gdn_q;         // [MAX_CHUNK, 2048] BF16
    Slice sc_gdn_k;         // [MAX_CHUNK, 2048] BF16
    Slice sc_gdn_v;         // [MAX_CHUNK, 4096] BF16
    Slice sc_gdn_gb;        // [MAX_CHUNK, 32] float2
    Slice sc_gdn_y;         // [MAX_CHUNK, 4096] BF16
    Slice sc_gdn_gated;     // [MAX_CHUNK, 4096] BF16
    Slice sc_wy_w, sc_wy_u, sc_wy_qs, sc_wy_ks, sc_wy_p, sc_wy_gend; // Lazy WY c32 prefill scratch
    // FullAttn scratch
    Slice sc_fa_qkv;        // [MAX_CHUNK, 9216] BF16
    Slice sc_fa_q;          // [MAX_CHUNK, 4096] BF16
    Slice sc_fa_gate;       // [MAX_CHUNK, 4096] BF16
    Slice sc_fa_out;        // [MAX_CHUNK, 4096] BF16
    Slice sc_fa_part_o;     // [MAX_DECODE_R, 16, NUM_SPLITS, 256] FP32
    Slice sc_fa_part_m;     // [MAX_DECODE_R, 16, NUM_SPLITS] FP32
    Slice sc_fa_part_l;     // [MAX_DECODE_R, 16, NUM_SPLITS] FP32
    // MoE scratch
    Slice sc_moe_pre;       // [MAX_CHUNK, 1284] BF16
    Slice sc_moe_idx;       // [MAX_CHUNK, 8] U32
    Slice sc_moe_sc;        // [MAX_CHUNK, 8] BF16
    Slice sc_moe_sh_act;    // [MAX_CHUNK, 512] BF16
    Slice sc_moe_sh_gate;   // [MAX_CHUNK] BF16
    Slice sc_moe_act;       // [MAX_CHUNK * 8, 512] BF16
    // MoE deduplicated decode scratch (R = 2..8, 100% bit-exact!)
    Slice sc_dedup_exp;     // [64] U32
    Slice sc_dedup_cnt;     // [64] U32
    Slice sc_dedup_rows;    // [64 * 8] U32
    Slice sc_dedup_slots;   // [64 * 8] U32
    Slice sc_dedup_scores;  // [64 * 8] BF16
    Slice sc_dedup_ind_up;  // [4] U32
    Slice sc_dedup_ind_dn;  // [4] U32
    Slice sc_dedup_num;     // [4] U32
    Slice sc_moe_y_slot;    // [MAX_DECODE_R * 8, 2048] FP32 (512 KB, bit-exact!)
    // Q4 MTP MoE weights (MTP drafter ONLY — 100% lossless!)
    Slice q4_mtp_up_qs;     // [256 * 1024, 256] U32 (256 MiB)
    Slice q4_mtp_up_sm;     // [256 * 1024, 64]  half2 (64 MiB)
    Slice q4_mtp_dn_qs;     // [256 * 2048, 64]  U32 (128 MiB)
    Slice q4_mtp_dn_sm;     // [256 * 2048, 16]  half2 (32 MiB)
    // MoE grouped NAX prefill scratch (for R > MAX_DECODE_R)
    Slice sc_pf_sorted_tok; // [MAX_CHUNK * 8] U32
    Slice sc_pf_inv_pos;    // [MAX_CHUNK * 8] U32
    Slice sc_pf_tile_exp;   // [1024] U32
    Slice sc_pf_tile_m0;    // [1024] U32
    Slice sc_pf_tile_mc;    // [1024] U32
    Slice sc_pf_ind_up;     // [3] U32
    Slice sc_pf_ind_dn;
    Slice sc_sb_lo_exp, sc_sb_lo_m0, sc_sb_lo_mc;
    Slice sc_sb_ind_lo_up, sc_sb_ind_lo_dn;     // [3] U32
    Slice sc_pf_x_packed;   // [MAX_CHUNK * 8, 2048] BF16
    Slice sc_pf_gu_out;     // [MAX_CHUNK * 8, 1024] BF16 (Single-Acc Stacked Gate+Up!)
    Slice sc_pf_y_packed;   // [MAX_CHUNK * 8, 2048] BF16
    Slice sc_pf_sh_out;     // [MAX_CHUNK, 2048] BF16
    // Logits, argmax, & stochastic sampling prep
    Slice sc_logits;        // [MAX_DECODE_R, VOCAB] BF16
    Slice sc_argmax_ids;    // [MAX_DECODE_R] I32
    Slice sc_argmax_top2;   // [MAX_DECODE_R] I32
    Slice sc_argmax_p1;     // [MAX_DECODE_R] F32
    Slice sc_argmax_p2;     // [MAX_DECODE_R] F32
    Slice sc_samp_ids;      // [MAX_DECODE_R, 128] I32
    Slice sc_samp_logits;   // [MAX_DECODE_R, 128] F32
    Slice sc_samp_cnts;     // [MAX_DECODE_R] U32
    Slice sc_samp_maxv;     // [MAX_DECODE_R] F32
    Slice sc_samp_sumexp;   // [MAX_DECODE_R] F32
    Slice sc_ple_triples;   // [MAX_SLOTS * 3] I32
    // SLC-resident Q4 draft lm_head (FOR MTP PROPOSALS ONLY — 100% lossless!)
    static constexpr uint32_t Q4_DRAFT_V = 98304;
    Slice q4_lm_qs;         // [Q4_DRAFT_V, 256] U32
    Slice q4_lm_sm;         // [Q4_DRAFT_V, 64]  half2
    // MTP scratch
    // Move 37 R5: Shared c1 big-verify rollback buffers (lazy kv_arena_, 0.00 MiB cold RSS until PLD K>7!)
    Slice sc_ver_gdn_qkvzba_c1[30]; // [MAX_VERIFY_R, 12352] BF16
    Slice sc_ver_ple_nc_c1;         // [MAX_VERIFY_R, 8192] BF16
    Slice sc_ver_ple_gv_c1;         // [MAX_VERIFY_R, 8192] BF16
    Slice sc_mtp_h_save;    // [MAX_CHUNK, 8192] BF16 (saved target h_res!)
    Slice sc_mtp_h_tree;    // [4, 8192] BF16 (saved MTP hidden states for tree branching!)
    Slice sc_mtp_h_backlog; // [64, 8192] BF16 (deferred MTP sync backlog for suffix copy!)
    Slice sc_mtp_tok;       // [MAX_CHUNK] I32
    Slice sc_mtp_ne;        // [MAX_DECODE_R, 2048] BF16
    Slice sc_mtp_nh;        // [MAX_DECODE_R * 4, 2048] BF16
    Slice sc_mtp_pe;        // [MAX_DECODE_R, 2048] BF16
    Slice sc_mtp_ph;        // [MAX_DECODE_R * 4, 2048] BF16

    // Lazy multimodal prefill scratch (in kv_arena_ -> +0.00 MiB cold RSS for text-only!)
    Slice sc_mm_pos;        // [MAX_CHUNK] I32
    Slice sc_mm_embeds;     // [MAX_CHUNK, 2048] BF16 (24 MiB lazy)
    Slice sc_mm_pos3d;      // [3, MAX_CHUNK] I32 (72 KiB lazy)

    // Layer index maps: fa_slot[l] in 0..9, gdn_slot[l] in 0..29
    int fa_slot_[40];
    int gdn_slot_[40];

    bool init(const std::string& model_dir, const std::string& metallib_path, uint32_t max_ctx = 1048576) {
        mm_set_qos_interactive();
        ctx_ = mm_init(metallib_path.c_str());
        if (!ctx_) {
            fprintf(stderr, "[engine] mm_init failed for %s\n", metallib_path.c_str());
            return false;
        }
        MMDeviceInfo di{};
        mm_get_device_info(ctx_, &di);
        fprintf(stderr, "[engine] Metal 4.1 device: %s (%.1f GiB RAM, max_buf=%.1f GiB)\n",
                di.device_name, (double)di.memory_size / (1024.0*1024.0*1024.0),
                (double)di.max_buffer_length / (1024.0*1024.0*1024.0));

        // Move 37 R6: Create p_first_touch synchronously (<5ms), then overlap 4-thread PSO compile with W_.load()!
        auto t_init0 = std::chrono::steady_clock::now();
        p_first_touch = mm_pipeline_create(ctx_, "gpu_first_touch_pages");
        if (!p_first_touch) { fprintf(stderr, "[engine] FATAL: gpu_first_touch_pages not found\n"); return false; }

        struct PsoItem { const char* name; MMPipeline** dst; };
        std::vector<PsoItem> psos;
        psos.reserve(160);
        auto reg = [&](const char* name, MMPipeline*& dst) { psos.push_back({name, &dst}); };
        reg("embed_tile_hc", p_embed_hc);
        reg("scatter_mm_embeds_hc", p_scatter_mm_hc);
        reg("hc_write_and_norm", p_hc_write_norm);
        reg("hc_apply_write", p_hc_apply_write);
        reg("hc_down_inject_decode", p_hc_down_dec);
        reg("hc_up_mix_decode", p_hc_up_dec);
        std::string r_names[64];
        int rni = 0;
        for (int r = 1; r <= 16; ++r) {
            r_names[rni] = "hc_down_inject_r" + std::to_string(r); reg(r_names[rni].c_str(), p_hc_down_r[r]); rni++;
            r_names[rni] = "hc_up_mix_r" + std::to_string(r);      reg(r_names[rni].c_str(), p_hc_up_r[r]); rni++;
            r_names[rni] = "gemv_bf16_uf_r" + std::to_string(r);   reg(r_names[rni].c_str(), p_gemv_r[r]); rni++;
            r_names[rni] = "gemv_bf16_uf_tm1_r" + std::to_string(r); reg(r_names[rni].c_str(), p_gemv_tm1_r[r]); rni++;
        }
        reg("hc_prefill_down_act", p_hc_down_act_pf);
        reg("hc_prefill_up_mix", p_hc_up_mix_pf);
        reg("hc_down_act_nax", p_hc_down_act_nax);
        reg("hc_up_mix_nax", p_hc_up_mix_nax);
        reg("hc_up_mix_nax_8sg", p_hc_up_mix_nax_8sg);
        reg("gemv_bf16_uf", p_gemv);
        reg("gemm_bf16_nax", p_gemm_nax);
        reg("gemm_bf16_nax_m128", p_gemm_nax_m128);
        reg("gemm_bf16_nax_64x128", p_gemm_nax_64x128);
        reg("gemm_bf16_nax_128x128", p_gemm_nax_128x128);
        reg("gemm_bf16_nax_m16n32", p_gemm_nax_m16n32);
        reg("quantize_lm_head_q4", p_quant_lm_q4);
        reg("gemv_q4_uf_r1", p_gemv_q4_r1);
        reg("gemv_q4_uf_r2", p_gemv_q4_r2);
        reg("gemv_q4_uf_r4", p_gemv_q4_r4);
        reg("argmax_top2_prob_bf16", p_argmax_top2);
        reg("ple_ngram_lookup", p_ple_lookup);
        reg("ple_ngram_lookup_batch", p_ple_lookup_batch);
        reg("ple_gate_norm", p_ple_gate);
        reg("ple_dilated_conv_add", p_ple_conv);
        reg("ple_dilated_conv_add_pf", p_ple_conv_pf);
        reg("gdn_conv_silu_qk_norm", p_gdn_conv);
        reg("gdn_conv_silu_qk_norm_pf", p_gdn_conv_pf);
        reg("gdn_precompute_gb", p_gdn_gb);
        reg("gdn_recurrence_f32", p_gdn_rec);
        reg("gdn_recurrence_f32_4dv", p_gdn_rec_4dv);
        reg("gdn_recurrence_f32_2dv", p_gdn_rec_2dv);
        reg("gdn_chunk_wy_prep", p_gdn_wy_prep);
        reg("gdn_chunk_state_nax", p_gdn_state_nax);
        reg("gdn_norm_gate", p_gdn_ng);
        reg("fa_qk_norm_rope_kv_write", p_fa_prep);
        reg("fa_qk_norm_mrope3d_kv_write", p_fa_prep_mrope3d);
        reg("flash_decode_d256_splitk", p_fa_dec_split);
        reg("flash_decode_d256_reduce_gate", p_fa_dec_red);
        reg("flash_prefill_d256_nax", p_fa_pf);
        reg("flash_prefill_d256_nax_bq64", p_fa_pf_bq64);
        reg("flash_prefill_d256_nax_splitkv", p_fa_pf_skv);
        reg("flash_prefill_splitkv_reduce", p_fa_pf_skv_red);
        reg("moe_router_topk_sh_act", p_moe_router);
        reg("moe_up_swiglu_uf", p_moe_up);
        reg("moe_dn_combine_uf", p_moe_dn);
        reg("moe_build_dedup", p_moe_build_dedup);
        reg("moe_up_swiglu_dedup", p_moe_up_dedup);
        reg("moe_dn_dedup", p_moe_dn_dedup);
        reg("moe_combine_shared", p_moe_combine_sh);
        reg("moe_up_swiglu_q4_uf", p_moe_up_q4);
        reg("moe_dn_combine_q4_uf", p_moe_dn_q4);
        reg("moe_pf_sort", p_moe_pf_sort);
        reg("moe_pf_gather_x", p_moe_pf_gather);
        reg("moe_pf_up_nax", p_moe_pf_up_nax);
        reg("moe_pf_up_nax_dg", p_moe_pf_up_nax_dg);
        reg("moe_pf_up_nax_dg_bk128", p_moe_pf_up_nax_dg_bk128);
        reg("moe_sb_sort", p_moe_sb_sort);
        reg("moe_sb_up_lo", p_moe_sb_up_lo);
        reg("moe_sb_dn_lo", p_moe_sb_dn_lo);
        reg("moe_sb_combine_exact", p_moe_sb_combine_exact);
        reg("moe_pf_up_nax_m128", p_moe_pf_up_nax_m128);
        reg("moe_pf_swiglu", p_moe_pf_swiglu);
        reg("moe_pf_dn_nax", p_moe_pf_dn_nax);
        reg("moe_pf_dn_nax_bn128", p_moe_pf_dn_nax_bn128);
        reg("moe_pf_dn_nax_m128", p_moe_pf_dn_nax_m128);
        reg("moe_pf_combine", p_moe_pf_combine);
        reg("argmax_bf16", p_argmax);
        reg("sample_prep_bf16", p_sample_prep);
        reg("sample_prep_pick_bf16", p_sample_prep_pick);
        reg("mtp_norm_inputs", p_mtp_norm);
        reg("mtp_fuse_add", p_mtp_fuse);
        reg("moe_pf_up_nax_dg_m128", p_moe_pf_up_dg_m128);
        reg("gdn_wy_stage1_c32", p_gdn_wy_s1_c32);
        reg("gdn_wy_stage2_c32", p_gdn_wy_s2_c32);
        reg("gdn_wy_stage2_c32_dv16", p_gdn_wy_s2_c32_dv16);
        reg("gemv_bf16_tgm_exact", p_gemv_tgm_exact);
        reg("hc_up_mix_any_r", p_hc_up_any_r);
        reg("flash_prefill_d256_nax_16k", p_fa_pf_16k);
        reg("flash_prefill_d256_nax_bq64_16k", p_fa_pf_bq64_16k);
        reg("flash_prefill_d256_nax_4sg_bk64", p_fa_pf_4sg_bk64);
        reg("flash_prefill_d256_nax_4sg_bk128", p_fa_pf_4sg_bk128);
        reg("flash_prefill_d256_nax_4sg_bk128_16k", p_fa_pf_4sg_bk128_16k);
        reg("flash_prefill_d256_nax_splitkv_4sg", p_fa_pf_skv_4sg);
        reg("gemv_bf16_uf_tm1_r32", p_gemv_tm1_r32);
        reg("hc_down_inject_r32", p_hc_down_r32);
        reg("gdn_conv_batch_ragged", p_gdn_conv_batch);
        reg("gdn_gb_batch_save", p_gdn_gb_batch_save);
        reg("gdn_rec_batch_ragged", p_gdn_rec_batch);
        reg("fa_prep_batch_ragged", p_fa_prep_batch);
        reg("fa_dec_split_batch_ragged", p_fa_split_batch);
        reg("fa_dec_red_batch_ragged", p_fa_red_batch);

        // Launch 4-thread parallel PSO pool CONCURRENTLY with W_.load()!
        std::atomic<size_t> next_idx{0};
        std::vector<std::thread> pso_workers;
        for (int t = 0; t < 4; ++t) {
            pso_workers.emplace_back([&]() {
                for (;;) {
                    size_t i = next_idx.fetch_add(1);
                    if (i >= psos.size()) break;
                    auto* p = mm_pipeline_create(ctx_, psos[i].name);
                    if (!p) fprintf(stderr, "[engine] FATAL: pipeline %s not found\n", psos[i].name);
                    *psos[i].dst = p;
                }
            });
        }

        int fi = 0, gi = 0;
        for (int l = 0; l < 40; ++l) {
            if (Qwen4Config::is_full_attn(l)) { fa_slot_[l] = fi++; gdn_slot_[l] = -1; }
            else { gdn_slot_[l] = gi++; fa_slot_[l] = -1; }
        }

        // Load weights into UltraFusion-striped 16 GiB slabs (exact hint ~105.05 GiB -> zero tail waste!)
        w_arena_ = std::make_unique<MetalArena>(ctx_, 16ull << 30, 105100ull << 20, false, false);
        bool w_ok = W_.load(model_dir, *w_arena_, p_first_touch);

        // Elastic Contiguous KV Pool: 256 x 4K = 1,048,576 tokens lazy virtual = 22.0 GiB (+0.00 GiB cold RSS!)
        uint32_t max_pool_toks = KV_POOL_UNITS * KV_UNIT_TOKS;
        global_max_ctx_ = std::min(std::max(max_ctx, KV_UNIT_TOKS), max_pool_toks);
        kv_arena_ = std::make_unique<MetalArena>(ctx_, 1024ull << 20, 0, false, false);
        s_arena_  = std::make_unique<MetalArena>(ctx_, 1024ull << 20, 0, false, false);
        p_arena_  = std::make_unique<MetalArena>(ctx_, 1024ull << 20, 0, false, false);
        {
            size_t pool_bytes = (size_t)KV_POOL_UNITS * (size_t)KV_UNIT_TOKS * 2ull * 256ull * 2ull;
            for (int i = 0; i < 10; ++i) {
                kv_pool_fa_k_[i] = kv_arena_->alloc(pool_bytes);
                kv_pool_fa_v_[i] = kv_arena_->alloc(pool_bytes);
            }
            kv_pool_mtp_k_ = kv_arena_->alloc(pool_bytes);
            kv_pool_mtp_v_ = kv_arena_->alloc(pool_bytes);
        }
        uint32_t slot0_span = std::min<uint32_t>(KV_POOL_UNITS, (global_max_ctx_ + KV_UNIT_TOKS - 1u) / KV_UNIT_TOKS);
        for (uint32_t u = 0; u < KV_POOL_UNITS; ++u) kv_unit_used_[u] = false;
        for (uint32_t s = 0; s < MAX_SLOTS; ++s) {
            kv_slot_base_[s] = -1;
            kv_slot_span_[s] = 0;
            last_prefill_chunk_[s] = 1u;
            slots_[s].allocate_state_only((s < 4u) ? *s_arena_ : *kv_arena_, true, s >= 4u);
            // Safe default binding for direct CLI callers (slot 0 -> full global_max_ctx_, others -> 4K; dynamically re-bound on HTTP acquire!)
            slots_[s].bind_kv_pool(kv_pool_fa_k_, kv_pool_fa_v_, kv_pool_mtp_k_, kv_pool_mtp_v_,
                                   (s == 0u) ? 0u : s, (s == 0u) ? slot0_span : 1u, KV_UNIT_TOKS);
        }
        alloc_scratch();
        s_arena_->commit_and_first_touch(p_first_touch);
        for (uint32_t s = 0; s < 4u; ++s) slots_[s].reset();

        auto t_pj0 = std::chrono::steady_clock::now();
        for (auto& w : pso_workers) w.join();
        auto t_pj1 = std::chrono::steady_clock::now();
        if (!w_ok) return false;
        fprintf(stderr, "[engine] Overlapped 4-thr PSO join wait: %.1f ms (total init: %.2fs)\n",
                std::chrono::duration<double, std::milli>(t_pj1 - t_pj0).count(),
                std::chrono::duration<double>(t_pj1 - t_init0).count());

        at_ = mm_argtable_create(ctx_, 16);

        // Quantize top Q4_DRAFT_V rows of lm_head on GPU (<1 ms!) for SLC-resident lossless MTP draft!
        {
            struct { uint32_t V, K; } qp{Q4_DRAFT_V, 2048u};
            mm_cmd_begin(ctx_);
            mm_enc_begin(ctx_);
            uint64_t pa = mm_push_constants(ctx_, &qp, sizeof(qp));
            mm_enc_set_pipeline(ctx_, p_quant_lm_q4);
            mm_argtable_set_addr(at_, 0, W_.lm_head.gpu_addr);
            mm_argtable_set_addr(at_, 1, q4_lm_qs.gpu_addr);
            mm_argtable_set_addr(at_, 2, q4_lm_sm.gpu_addr);
            mm_argtable_set_addr(at_, 3, pa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, Q4_DRAFT_V, 1, 1, 64, 1, 1);
            mm_enc_end(ctx_);
            mm_cmd_submit_and_wait(ctx_, nullptr);
        }
        return true;
    }

    ~Qwen4Engine() {
        if (at_) mm_argtable_destroy(at_);
        if (ctx_) {
            mm_residency_release(ctx_);
            p_arena_.reset();
            kv_arena_.reset();
            s_arena_.reset();
            w_arena_.reset();
            mm_destroy(ctx_);
        }
    }

    void release_slot_kv(int slot) {
        if (slot < 0 || slot >= (int)MAX_SLOTS) return;
        int b = kv_slot_base_[slot], sp = kv_slot_span_[slot];
        if (b >= 0 && sp > 0) {
            for (int u = b; u < b + sp && u < (int)KV_POOL_UNITS; ++u) kv_unit_used_[u] = false;
        }
        kv_slot_base_[slot] = -1;
        kv_slot_span_[slot] = 0;
    }

    int needed_kv_span(uint32_t need_toks) const {
        uint32_t eff = std::min(global_max_ctx_, std::max(need_toks, KV_UNIT_TOKS));
        int max_span = std::min<int>((int)KV_POOL_UNITS, (int)((global_max_ctx_ + KV_UNIT_TOKS - 1u) / KV_UNIT_TOKS));
        int span = (int)((eff + KV_UNIT_TOKS - 1u) / KV_UNIT_TOKS);
        if (span < 1) span = 1;
        if (span > max_span) span = max_span;
        return span;
    }

    bool can_acquire_slot_kv(uint32_t need_toks) const {
        int span = needed_kv_span(need_toks);
        int run = 0;
        for (int u = 0; u < (int)KV_POOL_UNITS; ++u) {
            if (!kv_unit_used_[u]) {
                if (++run >= span) return true;
            } else {
                run = 0;
            }
        }
        return false;
    }

    bool acquire_slot_kv(int slot, uint32_t need_toks) {
        if (slot < 0 || slot >= (int)MAX_SLOTS) return false;
        release_slot_kv(slot);
        int span = needed_kv_span(need_toks);
        int found = -1;
        // Fast-path for span==1: prefer unit == slot so c64 has zero fragmentation!
        if (span == 1 && slot < (int)KV_POOL_UNITS && !kv_unit_used_[slot]) {
            found = slot;
        } else {
            for (int u = 0; u + span <= (int)KV_POOL_UNITS; ++u) {
                bool ok = true;
                for (int k = 0; k < span; ++k) { if (kv_unit_used_[u + k]) { ok = false; break; } }
                if (ok) { found = u; break; }
            }
        }
        if (found < 0) return false;
        for (int k = 0; k < span; ++k) kv_unit_used_[found + k] = true;
        kv_slot_base_[slot] = found;
        kv_slot_span_[slot] = span;
        slots_[slot].bind_kv_pool(kv_pool_fa_k_, kv_pool_fa_v_, kv_pool_mtp_k_, kv_pool_mtp_v_,
                                  (uint32_t)found, (uint32_t)span, KV_UNIT_TOKS);
        return true;
    }

    void alloc_scratch() {
        auto& a = *s_arena_;
        sc_pf_pool = a.alloc(352ull << 20); // 352 MiB shared across mutually-exclusive HC/PLE/GDN/FA/MoE phases (MAX_CHUNK=6144)!
        auto sub = [&](size_t off, size_t sz) -> Slice {
            Slice s = sc_pf_pool;
            s.offset += off;
            s.gpu_addr += off;
            s.cpu_ptr = static_cast<uint8_t*>(s.cpu_ptr) + off;
            s.size = sz;
            return s;
        };
        sc_tok_ids     = a.alloc(MAX_CHUNK * sizeof(int32_t));
        sc_ple_hist    = a.alloc((2 + MAX_CHUNK) * sizeof(int32_t));
        sc_h_res       = a.alloc(MAX_CHUNK * 8192ull * 2);
        sc_normed      = a.alloc(MAX_CHUNK * 8192ull * 2);
        // HC prefill slice of sc_pf_pool [0..100 MiB]
        sc_hc_up_raw   = sub(0ull,          MAX_CHUNK * 8192ull * 2);
        sc_hc_down_raw = sub(96ull << 20,   MAX_CHUNK * 260ull * 2);
        sc_hc_mix_act  = a.alloc(MAX_CHUNK * 256ull * 2);
        sc_hc_inj      = a.alloc(MAX_CHUNK * 4ull * 2);
        sc_mixed       = a.alloc(MAX_CHUNK * 2048ull * 2);
        sc_branch      = a.alloc(MAX_CHUNK * 2048ull * 2);
        sc_ple_emb     = a.alloc(MAX_CHUNK * 2048ull * 2);
        // PLE prefill slice of sc_pf_pool [0..312 MiB]
        sc_ple_kv      = sub(0ull,          MAX_CHUNK * 10240ull * 2);
        sc_ple_gv      = sub(120ull << 20,  MAX_CHUNK * 8192ull * 2);
        sc_ple_nc      = sub(216ull << 20,  MAX_CHUNK * 8192ull * 2);
        // GDN prefill slice of sc_pf_pool [0..338 MiB]
        sc_qkvzba      = sub(0ull,          MAX_CHUNK * 12352ull * 2);
        sc_gdn_q       = sub(146ull << 20,  MAX_CHUNK * 2048ull * 2);
        sc_gdn_k       = sub(170ull << 20,  MAX_CHUNK * 2048ull * 2);
        sc_gdn_v       = sub(194ull << 20,  MAX_CHUNK * 4096ull * 2);
        sc_gdn_y       = sub(242ull << 20,  MAX_CHUNK * 4096ull * 2);
        sc_gdn_gated   = sub(290ull << 20,  MAX_CHUNK * 4096ull * 2);
        sc_gdn_gb      = a.alloc(MAX_CHUNK * 32ull * 8);
        {
            const size_t max_hc = ((size_t)(MAX_CHUNK + 31u) / 32u + 2u) * 32ull;
            sc_wy_w    = kv_arena_->alloc(max_hc * 4096ull * 2ull);
            sc_wy_u    = kv_arena_->alloc(max_hc * 4096ull * 2ull);
            sc_wy_qs   = kv_arena_->alloc(max_hc * 4096ull * 2ull);
            sc_wy_ks   = kv_arena_->alloc(max_hc * 4096ull * 2ull);
            sc_wy_p    = kv_arena_->alloc(max_hc * 1024ull * 2ull);
            sc_wy_gend = kv_arena_->alloc(max_hc * 4ull);
        }
        // FA prefill slice of sc_pf_pool [0..252 MiB] (Split-KV part_o aliases dead sc_fa_qkv [0..108 MiB]!)
        sc_fa_qkv      = sub(0ull,          MAX_CHUNK * 9216ull * 2);
        sc_fa_q        = sub(108ull << 20,  MAX_CHUNK * 4096ull * 2);
        sc_fa_gate     = sub(156ull << 20,  MAX_CHUNK * 4096ull * 2);
        sc_fa_out      = sub(204ull << 20,  MAX_CHUNK * 4096ull * 2);
        sc_fa_part_o   = kv_arena_->alloc(MAX_VERIFY_R * 16ull * NUM_SPLITS * 256ull * 4);
        sc_fa_part_m   = a.alloc(MAX_VERIFY_R * 16ull * NUM_SPLITS * 4);
        sc_fa_part_l   = a.alloc(MAX_VERIFY_R * 16ull * NUM_SPLITS * 4);
        sc_moe_pre     = a.alloc(MAX_CHUNK * 1284ull * 2);
        sc_moe_idx     = a.alloc(MAX_CHUNK * 8ull * 4);
        sc_moe_sc      = a.alloc(MAX_CHUNK * 8ull * 2);
        sc_moe_sh_act  = a.alloc(MAX_CHUNK * 512ull * 2);
        sc_moe_sh_gate = a.alloc(MAX_CHUNK * 2ull);
        sc_moe_act     = a.alloc(MAX_CHUNK * 8ull * 512ull * 2);
        sc_dedup_exp     = a.alloc(128ull * 4ull);
        sc_dedup_cnt     = a.alloc(128ull * 4ull);
        sc_dedup_rows    = a.alloc(128ull * 16ull * 4ull);
        sc_dedup_slots   = a.alloc(128ull * 16ull * 4ull);
        sc_dedup_scores  = a.alloc(128ull * 16ull * 2ull);
        sc_dedup_ind_up  = a.alloc(16ull);
        sc_dedup_ind_dn  = a.alloc(16ull);
        sc_dedup_num     = a.alloc(16ull);
        sc_moe_y_slot    = a.alloc(MAX_DECODE_R * 8ull * 2048ull * 4ull);
        sc_pf_sorted_tok = a.alloc(MAX_CHUNK * 8ull * 4ull);
        sc_pf_inv_pos    = a.alloc(MAX_CHUNK * 8ull * 4ull);
        sc_pf_tile_exp   = a.alloc(4096ull * 4ull);
        sc_pf_tile_m0    = a.alloc(4096ull * 4ull);
        sc_pf_tile_mc    = a.alloc(4096ull * 4ull);
        sc_pf_ind_up     = a.alloc(16ull);
        sc_pf_ind_dn     = a.alloc(16ull);
        sc_sb_lo_exp     = a.alloc(256ull * 4ull);
        sc_sb_lo_m0      = a.alloc(256ull * 4ull);
        sc_sb_lo_mc      = a.alloc(256ull * 4ull);
        sc_sb_ind_lo_up  = a.alloc(16ull);
        sc_sb_ind_lo_dn  = a.alloc(16ull);
        // MoE prefill slice of sc_pf_pool [0..288 MiB] (y_packed aliases dead x_packed!)
        sc_pf_x_packed   = sub(0ull,         MAX_CHUNK * 8ull * 2048ull * 2ull);
        sc_pf_gu_out     = sub(192ull << 20, MAX_CHUNK * 8ull * 1024ull * 2ull);
        sc_pf_y_packed   = sub(0ull,         MAX_CHUNK * 8ull * 2048ull * 2ull);
        sc_pf_sh_out     = a.alloc(MAX_CHUNK * 2048ull * 2ull);
        sc_logits      = kv_arena_->alloc(MAX_VERIFY_R * (size_t)Qwen4Config::VOCAB * 2);
        constexpr size_t SAMP_CAP = (size_t)MAX_SLOTS * 3ull;
        sc_argmax_ids  = a.alloc(SAMP_CAP * sizeof(int32_t));
        sc_argmax_top2 = a.alloc(SAMP_CAP * sizeof(int32_t));
        sc_argmax_p1   = a.alloc(SAMP_CAP * sizeof(float));
        sc_argmax_p2   = a.alloc(SAMP_CAP * sizeof(float));
        sc_samp_ids    = a.alloc(SAMP_CAP * 128ull * sizeof(int32_t));
        sc_samp_logits = a.alloc(SAMP_CAP * 128ull * sizeof(float));
        sc_samp_cnts   = a.alloc(SAMP_CAP * sizeof(uint32_t));
        sc_samp_maxv   = a.alloc(SAMP_CAP * sizeof(float));
        sc_samp_sumexp = a.alloc(SAMP_CAP * sizeof(float));
        sc_ple_triples = a.alloc(MAX_VERIFY_R * 3ull * sizeof(int32_t));
        // Lazy c1 escalating PLD verify-replay buffers (0.00 MiB cold RSS until PLD S>8!)
        for (int i = 0; i < 30; ++i) {
            sc_ver_gdn_qkvzba_c1[i] = kv_arena_->alloc((size_t)MAX_VERIFY_R * 12352ull * 2ull);
        }
        sc_ver_ple_nc_c1 = kv_arena_->alloc((size_t)MAX_VERIFY_R * 8192ull * 2ull);
        sc_ver_ple_gv_c1 = kv_arena_->alloc((size_t)MAX_VERIFY_R * 8192ull * 2ull);
        q4_lm_qs       = a.alloc((size_t)Q4_DRAFT_V * 256ull * 4ull);
        q4_lm_sm       = a.alloc((size_t)Q4_DRAFT_V * 64ull * 4ull);
        sc_mtp_h_save  = a.alloc(MAX_CHUNK * 8192ull * 2);
        sc_mtp_h_tree  = a.alloc((size_t)MAX_SLOTS * 8192ull * 2);
        sc_mtp_h_backlog = a.alloc((size_t)MAX_VERIFY_R * 8192ull * 2);
        sc_mtp_tok     = a.alloc(MAX_CHUNK * sizeof(int32_t));
        sc_mtp_ne      = a.alloc(MAX_CHUNK * 2048ull * 2);
        sc_mtp_nh      = a.alloc(MAX_CHUNK * 4ull * 2048ull * 2);
        sc_mtp_pe      = a.alloc(MAX_CHUNK * 2048ull * 2);
        sc_mtp_ph      = a.alloc(MAX_CHUNK * 4ull * 2048ull * 2);
        // Lazy multimodal prefill buffers (allocated in untouched kv_arena_ -> +0.00 MiB cold RSS!)
        sc_mm_pos      = kv_arena_->alloc(MAX_CHUNK * sizeof(int32_t));
        sc_mm_embeds   = kv_arena_->alloc(MAX_CHUNK * 2048ull * 2ull);
        sc_mm_pos3d    = kv_arena_->alloc(3ull * MAX_CHUNK * sizeof(int32_t));
    }

    // ---- Low-level dispatch helpers (ALL inside one active compute encoder!) ----
    void enc_linear(uint64_t x_addr, uint64_t w_addr, uint64_t y_addr, uint32_t R, uint32_t O, uint32_t K) {
        static const bool use_tm1 = []() -> bool {
            const char* e = std::getenv("QWEN4_USE_TM1");
            return !e || e[0] != '0';
        }();
        static const int cfg_r32 = []() { const char* e = std::getenv("QWEN4_USE_R32"); return e ? std::atoi(e) : 0; }();
        static const int cfg_tm2_16 = []() { const char* e = std::getenv("QWEN4_USE_TM2_16"); return e ? std::atoi(e) : 0; }();
        if (R <= MAX_DECODE_R || (exact_decode_mode_ && R <= MAX_VERIFY_R)) {
            uint32_t r0 = 0;
            if (cfg_r32) {
                while (r0 + 32u <= R) {
                    uint64_t xa = x_addr + (uint64_t)r0 * (uint64_t)K * 2ull;
                    uint64_t ya = y_addr + (uint64_t)r0 * (uint64_t)O * 2ull;
                    struct { uint32_t R, O, K, flags; } p{32u, O, K, 0};
                    uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
                    mm_enc_set_pipeline(ctx_, p_gemv_tm1_r32);
                    mm_argtable_set_addr(at_, 0, xa);
                    mm_argtable_set_addr(at_, 1, w_addr);
                    mm_argtable_set_addr(at_, 2, ya);
                    mm_argtable_set_addr(at_, 3, pa);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, (O + 1u) >> 1, 1, 1, 64, 1, 1);
                    r0 += 32u;
                }
            }
            // Zero-branch chunk-16 FP32-exact dispatches sharing ONE barrier (100% bit-exact with R=1!)
            for (; r0 < R; r0 += MAX_DECODE_R) {
                uint32_t rc = std::min(MAX_DECODE_R, R - r0);
                uint64_t xa = x_addr + (uint64_t)r0 * (uint64_t)K * 2ull;
                uint64_t ya = y_addr + (uint64_t)r0 * (uint64_t)O * 2ull;
                bool pick_tm1 = (!cfg_tm2_16 && rc >= 13u) || (use_tm1 && O <= 2048u && K >= 2048u && rc >= 1u && rc <= 16u);
                if (pick_tm1) {
                    struct { uint32_t R, O, K, flags; } p{rc, O, K, 0};
                    uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
                    mm_enc_set_pipeline(ctx_, p_gemv_tm1_r[rc]);
                    mm_argtable_set_addr(at_, 0, xa);
                    mm_argtable_set_addr(at_, 1, w_addr);
                    mm_argtable_set_addr(at_, 2, ya);
                    mm_argtable_set_addr(at_, 3, pa);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, (O + 1u) >> 1, 1, 1, 64, 1, 1);
                } else {
                    struct { uint32_t R, O, K, flags; } p{rc, O, K, 0};
                    uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
                    mm_enc_set_pipeline(ctx_, (rc >= 1 && rc <= 16) ? p_gemv_r[rc] : p_gemv);
                    mm_argtable_set_addr(at_, 0, xa);
                    mm_argtable_set_addr(at_, 1, w_addr);
                    mm_argtable_set_addr(at_, 2, ya);
                    mm_argtable_set_addr(at_, 3, pa);
                    mm_enc_set_argtable(ctx_, at_);
                    uint32_t nt = (O + 3u) >> 2;
                    mm_enc_dispatch_tg(ctx_, nt, 1, 1, 64, 1, 1);
                }
            }
        } else if (R >= 2048u && O >= 2048u && (O & 127u) == 0u) {
            struct { int32_t M, N, K; uint32_t flags; } p{(int32_t)R, (int32_t)O, (int32_t)K, 0};
            uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
            mm_enc_set_pipeline(ctx_, p_gemm_nax_128x128);
            mm_argtable_set_addr(at_, 0, x_addr);
            mm_argtable_set_addr(at_, 1, w_addr);
            mm_argtable_set_addr(at_, 2, y_addr);
            mm_argtable_set_addr(at_, 3, pa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (O + 127u) >> 7, (R + 127u) >> 7, 1, 256, 1, 1);
        } else {
            struct { int32_t M, N, K; uint32_t flags; } p{(int32_t)R, (int32_t)O, (int32_t)K, 0};
            uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
            mm_enc_set_pipeline(ctx_, p_gemm_nax);
            mm_argtable_set_addr(at_, 0, x_addr);
            mm_argtable_set_addr(at_, 1, w_addr);
            mm_argtable_set_addr(at_, 2, y_addr);
            mm_argtable_set_addr(at_, 3, pa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (O + 63u) >> 6, (R + 63u) >> 6, 1, 128, 1, 1);
        }
        mm_enc_barrier(ctx_);
    }

    void enc_hc(const HCWeights& hc, uint32_t R, bool has_write) {
        // 1. Optional residual write + grouped 4x2048 RMSNorm
        {
            struct { uint32_t R, H, has_w; float eps; } p{R, 2048, has_write ? 1u : 0u, Qwen4Config::RMS_EPS};
            uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
            mm_enc_set_pipeline(ctx_, p_hc_write_norm);
            mm_argtable_set_addr(at_, 0, sc_h_res.gpu_addr);
            mm_argtable_set_addr(at_, 1, sc_branch.gpu_addr);
            mm_argtable_set_addr(at_, 2, sc_hc_inj.gpu_addr);
            mm_argtable_set_addr(at_, 3, hc.hc_norm.gpu_addr);
            mm_argtable_set_addr(at_, 4, sc_normed.gpu_addr);
            mm_argtable_set_addr(at_, 5, pa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, 4, R, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        }

        uint32_t o_tot = hc.has_inject ? 260u : 256u;
        if (R <= MAX_DECODE_R || (exact_decode_mode_ && R <= MAX_VERIFY_R)) {
            for (uint32_t r0 = 0; r0 < R; r0 += MAX_DECODE_R) {
                uint32_t rc = std::min(MAX_DECODE_R, R - r0);
                struct { uint32_t R, K, lowrank, has_inj; } p{rc, 8192, 256, hc.has_inject ? 1u : 0u};
                uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
                mm_enc_set_pipeline(ctx_, (rc >= 1 && rc <= 16) ? p_hc_down_r[rc] : p_hc_down_dec);
                mm_argtable_set_addr(at_, 0, sc_normed.gpu_addr + (uint64_t)r0 * 8192ull * 2ull);
                mm_argtable_set_addr(at_, 1, hc.down_inj.gpu_addr);
                mm_argtable_set_addr(at_, 2, sc_hc_mix_act.gpu_addr + (uint64_t)r0 * 256ull * 2ull);
                mm_argtable_set_addr(at_, 3, sc_hc_inj.gpu_addr + (uint64_t)r0 * 4ull * 2ull);
                mm_argtable_set_addr(at_, 4, pa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, o_tot, 1, 1, 128, 1, 1);
            }
            mm_enc_barrier(ctx_);
            static const bool use_hc_any = []() -> bool {
                const char* e = std::getenv("QWEN4_HC_ANY");
                return e && e[0] != '0';
            }();
            if (use_hc_any && R > MAX_DECODE_R) {
                struct { uint32_t R, H, lowrank; } p{R, 2048, 256};
                uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
                mm_enc_set_pipeline(ctx_, p_hc_up_any_r);
                mm_argtable_set_addr(at_, 0, sc_hc_mix_act.gpu_addr);
                mm_argtable_set_addr(at_, 1, hc.up.gpu_addr);
                mm_argtable_set_addr(at_, 2, sc_normed.gpu_addr);
                mm_argtable_set_addr(at_, 3, sc_mixed.gpu_addr);
                mm_argtable_set_addr(at_, 4, pa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, 1024, 1, 1, 64, 1, 1);
            } else {
                for (uint32_t r0 = 0; r0 < R; r0 += MAX_DECODE_R) {
                    uint32_t rc = std::min(MAX_DECODE_R, R - r0);
                    struct { uint32_t R, H, lowrank; } p{rc, 2048, 256};
                    uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
                    mm_enc_set_pipeline(ctx_, (rc >= 1 && rc <= 16) ? p_hc_up_r[rc] : p_hc_up_dec);
                    mm_argtable_set_addr(at_, 0, sc_hc_mix_act.gpu_addr + (uint64_t)r0 * 256ull * 2ull);
                    mm_argtable_set_addr(at_, 1, hc.up.gpu_addr);
                    mm_argtable_set_addr(at_, 2, sc_normed.gpu_addr + (uint64_t)r0 * 8192ull * 2ull);
                    mm_argtable_set_addr(at_, 3, sc_mixed.gpu_addr + (uint64_t)r0 * 2048ull * 2ull);
                    mm_argtable_set_addr(at_, 4, pa);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, 1024, 1, 1, 64, 1, 1);
                }
            }
            mm_enc_barrier(ctx_);
        } else {
            // Move 37 R4: Fused hc_down_act_nax + 8-SG Fused hc_up_mix_nax_8sg (-4.0ms at 4K, 0 sc_hc_up_raw DRAM!)
            {
                struct { int32_t M, K; uint32_t lowrank, has_inj; } p{(int32_t)R, 8192, 256u, hc.has_inject ? 1u : 0u};
                uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
                mm_enc_set_pipeline(ctx_, p_hc_down_act_nax);
                mm_argtable_set_addr(at_, 0, sc_normed.gpu_addr);
                mm_argtable_set_addr(at_, 1, hc.down_inj.gpu_addr);
                mm_argtable_set_addr(at_, 2, sc_hc_mix_act.gpu_addr);
                mm_argtable_set_addr(at_, 3, sc_hc_inj.gpu_addr);
                mm_argtable_set_addr(at_, 4, pa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, (o_tot + 63u) >> 6, (R + 63u) >> 6, 1, 128, 1, 1);
                mm_enc_barrier(ctx_);
            }
            {
                struct { int32_t M, H, K; uint32_t pad; } p{(int32_t)R, 2048, 256, 0u};
                uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
                mm_enc_set_pipeline(ctx_, p_hc_up_mix_nax_8sg);
                mm_argtable_set_addr(at_, 0, sc_hc_mix_act.gpu_addr);
                mm_argtable_set_addr(at_, 1, hc.up.gpu_addr);
                mm_argtable_set_addr(at_, 2, sc_normed.gpu_addr);
                mm_argtable_set_addr(at_, 3, sc_mixed.gpu_addr);
                mm_argtable_set_addr(at_, 4, pa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, 32, (R + 63u) >> 6, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }
        }
    }

    void enc_ple(SequenceState& sq, uint32_t R, bool save_verify = false, uint32_t L_a = 0, int32_t fork_pos = 0,
                 PrefixSnapshot* chk_snap = nullptr, uint32_t chk_r = 0) {
        if (L_a == 0) L_a = R;
        // Flush Layer 0's pending MLP write onto h_res BEFORE PLE reads h_res!
        {
            struct { uint32_t R, H, has_w; float eps; } p{R, 2048, 1u, Qwen4Config::RMS_EPS};
            uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
            mm_enc_set_pipeline(ctx_, p_hc_apply_write);
            mm_argtable_set_addr(at_, 0, sc_h_res.gpu_addr);
            mm_argtable_set_addr(at_, 1, sc_branch.gpu_addr);
            mm_argtable_set_addr(at_, 2, sc_hc_inj.gpu_addr);
            mm_argtable_set_addr(at_, 3, pa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, 4, R, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        }
        // 1. N-gram hash lookup from contiguous 40.96 GB table
        {
            struct { uint32_t R, eos_id, L_a; int32_t fork_pos; int64_t m0, m1, m2; } p{
                R, Qwen4Config::EOS_ID, L_a, fork_pos, W_.ple.mult[0], W_.ple.mult[1], W_.ple.mult[2]
            };
            uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
            mm_enc_set_pipeline(ctx_, p_ple_lookup);
            mm_argtable_set_addr(at_, 0, sc_ple_hist.gpu_addr);
            mm_argtable_set_addr(at_, 1, W_.ple.head_sizes.gpu_addr);
            mm_argtable_set_addr(at_, 2, W_.ple.head_offsets.gpu_addr);
            mm_argtable_set_addr(at_, 3, W_.ple.table.gpu_addr);
            mm_argtable_set_addr(at_, 4, sc_ple_emb.gpu_addr);
            mm_argtable_set_addr(at_, 5, pa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, 16, R, 1, 128, 1, 1);
            mm_enc_barrier(ctx_);
        }
        // 2. key_proj + value_proj [10240, 2048]
        enc_linear(sc_ple_emb.gpu_addr, W_.ple.kv_proj.gpu_addr, sc_ple_kv.gpu_addr, R, 10240, 2048);
        // 3. norm_key, norm_query, gate, gated_v, norm_conv
        {
            struct { uint32_t R, H; float eps; } p{R, 2048, Qwen4Config::RMS_EPS};
            uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
            mm_enc_set_pipeline(ctx_, p_ple_gate);
            mm_argtable_set_addr(at_, 0, sc_ple_kv.gpu_addr);
            mm_argtable_set_addr(at_, 1, sc_h_res.gpu_addr);
            mm_argtable_set_addr(at_, 2, W_.ple.norm_key.gpu_addr);
            mm_argtable_set_addr(at_, 3, W_.ple.norm_query.gpu_addr);
            mm_argtable_set_addr(at_, 4, W_.ple.norm_conv.gpu_addr);
            mm_argtable_set_addr(at_, 5, sc_ple_gv.gpu_addr);
            mm_argtable_set_addr(at_, 6, sc_ple_nc.gpu_addr);
            mm_argtable_set_addr(at_, 7, pa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, 4, R, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        }
        if (save_verify) {
            const Slice& dst_nc = (R > 8u) ? sc_ver_ple_nc_c1 : sq.ver_ple_nc;
            const Slice& dst_gv = (R > 8u) ? sc_ver_ple_gv_c1 : sq.ver_ple_gv;
            mm_enc_copy_buf(ctx_, sc_ple_nc.buf, sc_ple_nc.offset,
                            dst_nc.buf, dst_nc.offset, R * 8192ull * 2);
            mm_enc_copy_buf(ctx_, sc_ple_gv.buf, sc_ple_gv.offset,
                            dst_gv.buf, dst_gv.offset, R * 8192ull * 2);
        }
        // 4. Dilated conv1d (d=3, k=4) + silu + add to h_res (Move 37 R4: parallel 2D prefill path!)
        {
            const bool use_pf_ple = (R > MAX_DECODE_R && !save_verify && L_a == R);
            struct { uint32_t R, C, L_a, fork_pos, use_map, row_map[8], chk_r; } p{
                R, 8192, L_a, (uint32_t)fork_pos, 0, {0,1,2,3,4,5,6,7}, chk_snap ? chk_r : 0u
            };
            uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
            mm_enc_set_pipeline(ctx_, use_pf_ple ? p_ple_conv_pf : p_ple_conv);
            mm_argtable_set_addr(at_, 0, sq.ple_conv.gpu_addr);
            mm_argtable_set_addr(at_, 1, (save_verify || use_pf_ple) ? sq.snap_ple_conv.gpu_addr : sq.ple_conv.gpu_addr);
            mm_argtable_set_addr(at_, 2, sc_ple_nc.gpu_addr);
            mm_argtable_set_addr(at_, 3, sc_ple_gv.gpu_addr);
            mm_argtable_set_addr(at_, 4, W_.ple.conv_w.gpu_addr);
            mm_argtable_set_addr(at_, 5, sc_h_res.gpu_addr);
            mm_argtable_set_addr(at_, 6, pa);
            mm_argtable_set_addr(at_, 7, chk_snap ? chk_snap->ple_conv.gpu_addr : sq.ple_conv.gpu_addr);
            mm_enc_set_argtable(ctx_, at_);
            if (use_pf_ple) {
                mm_enc_dispatch_tg(ctx_, 32, (R + 15u) >> 4, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
                mm_enc_copy_buf(ctx_, sq.snap_ple_conv.buf, sq.snap_ple_conv.offset,
                                sq.ple_conv.buf, sq.ple_conv.offset, sq.ple_conv.size);
            } else {
                mm_enc_dispatch_tg(ctx_, 32, 1, 1, 256, 1, 1);
            }
            mm_enc_barrier(ctx_);
        }
    }
    void enc_ple(uint32_t R, bool save_verify = false, uint32_t L_a = 0, int32_t fork_pos = 0) {
        enc_ple(seq_, R, save_verify, L_a, fork_pos);
    }

    void enc_gdn(SequenceState& sq, const GDNWeights& g, int slot, uint32_t R, bool save_verify = false,
                 uint32_t L_a = 0, int32_t fork_pos = 0, PrefixSnapshot* chk_snap = nullptr, uint32_t chk_r = 0) {
        if (L_a == 0) L_a = R;
        // 1. Stacked in_proj_all [12352, 2048]
        enc_linear(sc_mixed.gpu_addr, g.in_proj_all.gpu_addr, sc_qkvzba.gpu_addr, R, 12352, 2048);
        if (save_verify) {
            const Slice& dst_q = (R > 8u) ? sc_ver_gdn_qkvzba_c1[slot] : sq.ver_gdn_qkvzba[slot];
            mm_enc_copy_buf(ctx_, sc_qkvzba.buf, sc_qkvzba.offset,
                            dst_q.buf, dst_q.offset,
                            R * 12352ull * 2);
        }
        // 2. conv1d + silu + L2 q/k norm AND precompute (g, beta) in parallel (SAME barrier!)
        const bool use_pf_gdn = (R > MAX_DECODE_R && !save_verify && L_a == R);
        {
            struct { uint32_t R, C, stride, L_a, fork_pos, use_map, row_map[8], chk_r; } p{
                R, 8192, 12352, L_a, (uint32_t)fork_pos, 0, {0,1,2,3,4,5,6,7}, (use_pf_gdn && chk_snap) ? chk_r : 0u
            };
            uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
            mm_enc_set_pipeline(ctx_, use_pf_gdn ? p_gdn_conv_pf : p_gdn_conv);
            mm_argtable_set_addr(at_, 0, sc_qkvzba.gpu_addr);
            mm_argtable_set_addr(at_, 1, sq.gdn_conv[slot].gpu_addr);
            mm_argtable_set_addr(at_, 2, (save_verify || use_pf_gdn) ? sq.snap_gdn_conv[slot].gpu_addr : sq.gdn_conv[slot].gpu_addr);
            mm_argtable_set_addr(at_, 3, g.conv_w.gpu_addr);
            mm_argtable_set_addr(at_, 4, sc_gdn_q.gpu_addr);
            mm_argtable_set_addr(at_, 5, sc_gdn_k.gpu_addr);
            mm_argtable_set_addr(at_, 6, sc_gdn_v.gpu_addr);
            mm_argtable_set_addr(at_, 7, pa);
            if (use_pf_gdn) {
                mm_argtable_set_addr(at_, 8, chk_snap ? chk_snap->gdn_conv[slot].gpu_addr : sq.snap_gdn_conv[slot].gpu_addr);
            }
            mm_enc_set_argtable(ctx_, at_);
            if (use_pf_gdn) {
                mm_enc_dispatch_tg(ctx_, 64, (R + 15u) >> 4, 1, 128, 1, 1);
            } else {
                mm_enc_dispatch_tg(ctx_, 64, 1, 1, 128, 1, 1);
            }

            struct { uint32_t R, stride, L_a, fork_pos, use_map, row_map[8], chk_r; } pgb{
                R, 12352, L_a, (uint32_t)fork_pos, 0, {0,1,2,3,4,5,6,7}, 0u
            };
            uint64_t pagb = mm_push_constants(ctx_, &pgb, sizeof(pgb));
            mm_enc_set_pipeline(ctx_, p_gdn_gb);
            mm_argtable_set_addr(at_, 0, sc_qkvzba.gpu_addr);
            mm_argtable_set_addr(at_, 1, g.A_log.gpu_addr);
            mm_argtable_set_addr(at_, 2, g.dt_bias.gpu_addr);
            mm_argtable_set_addr(at_, 3, sc_gdn_gb.gpu_addr);
            mm_argtable_set_addr(at_, 4, pagb);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, R, 1, 1, 32, 1, 1);
            mm_enc_barrier(ctx_);
        }
        // 3. Move 37 R6: Lean 16.25 KB (2-TG/core) GDN WY c32 dv=32 for prefill R>=128 (-32.3% vs rec_2dv!)
        //    with exact arbitrary chk_r inline prefix checkpoint; sequential FP32 recurrence for decode/small R!
        {
            if (use_pf_gdn) {
                mm_enc_copy_buf(ctx_, sq.snap_gdn_conv[slot].buf, sq.snap_gdn_conv[slot].offset,
                                sq.gdn_conv[slot].buf, sq.gdn_conv[slot].offset, sq.gdn_conv[slot].size);
            }
            const uint32_t eff_chk = (use_pf_gdn && chk_snap) ? chk_r : 0u;
            if (use_pf_gdn && R >= 128u) {
                uint32_t nc = (eff_chk > 0u) ? (((eff_chk + 31u) >> 5) + ((R - eff_chk + 31u) >> 5)) : ((R + 31u) >> 5);
                struct { uint32_t B, num_chunks, chk_r, pad; } pw{R, nc, eff_chk, 0u};
                uint64_t paw = mm_push_constants(ctx_, &pw, sizeof(pw));
                mm_enc_set_pipeline(ctx_, p_gdn_wy_s1_c32);
                mm_argtable_set_addr(at_, 0, sc_gdn_q.gpu_addr);
                mm_argtable_set_addr(at_, 1, sc_gdn_k.gpu_addr);
                mm_argtable_set_addr(at_, 2, sc_gdn_v.gpu_addr);
                mm_argtable_set_addr(at_, 3, sc_gdn_gb.gpu_addr);
                mm_argtable_set_addr(at_, 4, sc_wy_w.gpu_addr);
                mm_argtable_set_addr(at_, 5, sc_wy_u.gpu_addr);
                mm_argtable_set_addr(at_, 6, sc_wy_qs.gpu_addr);
                mm_argtable_set_addr(at_, 7, sc_wy_ks.gpu_addr);
                mm_argtable_set_addr(at_, 8, sc_wy_p.gpu_addr);
                mm_argtable_set_addr(at_, 9, sc_wy_gend.gpu_addr);
                mm_argtable_set_addr(at_, 10, paw);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, 32, nc, 1, 128, 1, 1);
                mm_enc_barrier(ctx_);

                static const int cfg_gdn_dv16 = []() { const char* e = std::getenv("QWEN4_GDN_DV16"); return e ? std::atoi(e) : 1; }();
                mm_enc_set_pipeline(ctx_, cfg_gdn_dv16 ? p_gdn_wy_s2_c32_dv16 : p_gdn_wy_s2_c32);
                mm_argtable_set_addr(at_, 0, sc_wy_w.gpu_addr);
                mm_argtable_set_addr(at_, 1, sc_wy_u.gpu_addr);
                mm_argtable_set_addr(at_, 2, sc_wy_qs.gpu_addr);
                mm_argtable_set_addr(at_, 3, sc_wy_ks.gpu_addr);
                mm_argtable_set_addr(at_, 4, sc_wy_p.gpu_addr);
                mm_argtable_set_addr(at_, 5, sc_wy_gend.gpu_addr);
                mm_argtable_set_addr(at_, 6, sq.gdn_ssm[slot].gpu_addr);
                mm_argtable_set_addr(at_, 7, sq.gdn_ssm[slot].gpu_addr);
                mm_argtable_set_addr(at_, 8, chk_snap ? chk_snap->gdn_ssm[slot].gpu_addr : sq.snap_gdn_ssm[slot].gpu_addr);
                mm_argtable_set_addr(at_, 9, sc_gdn_y.gpu_addr);
                mm_argtable_set_addr(at_, 10, paw);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, cfg_gdn_dv16 ? 8u : 4u, 32, 1, 128, 1, 1);
                mm_enc_barrier(ctx_);
            } else {
                struct { uint32_t R, stride, L_a, fork_pos, use_map, row_map[8], chk_r; } p{
                    R, 12352, L_a, (uint32_t)fork_pos, 0, {0,1,2,3,4,5,6,7}, eff_chk
                };
                uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
                mm_enc_set_pipeline(ctx_, use_pf_gdn ? p_gdn_rec_2dv : p_gdn_rec);
                mm_argtable_set_addr(at_, 0, sc_gdn_q.gpu_addr);
                mm_argtable_set_addr(at_, 1, sc_gdn_k.gpu_addr);
                mm_argtable_set_addr(at_, 2, sc_gdn_v.gpu_addr);
                mm_argtable_set_addr(at_, 3, sc_gdn_gb.gpu_addr);
                mm_argtable_set_addr(at_, 4, sq.gdn_ssm[slot].gpu_addr);
                mm_argtable_set_addr(at_, 5, save_verify ? sq.snap_gdn_ssm[slot].gpu_addr : sq.gdn_ssm[slot].gpu_addr);
                mm_argtable_set_addr(at_, 6, sc_gdn_y.gpu_addr);
                mm_argtable_set_addr(at_, 7, pa);
                if (use_pf_gdn) {
                    mm_argtable_set_addr(at_, 8, chk_snap ? chk_snap->gdn_ssm[slot].gpu_addr : sq.snap_gdn_ssm[slot].gpu_addr);
                }
                mm_enc_set_argtable(ctx_, at_);
                if (use_pf_gdn) {
                    mm_enc_dispatch_tg(ctx_, 32, 16, 1, 128, 1, 1);
                } else {
                    mm_enc_dispatch_tg(ctx_, 32, 32, 1, 128, 1, 1);
                }
                mm_enc_barrier(ctx_);
            }
        }
        // 4. RMSNormGated(sigmoid)
        {
            struct { uint32_t R, stride; float eps; } p{R, 12352, Qwen4Config::RMS_EPS};
            uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
            mm_enc_set_pipeline(ctx_, p_gdn_ng);
            mm_argtable_set_addr(at_, 0, sc_gdn_y.gpu_addr);
            mm_argtable_set_addr(at_, 1, sc_qkvzba.gpu_addr);
            mm_argtable_set_addr(at_, 2, g.norm_w.gpu_addr);
            mm_argtable_set_addr(at_, 3, sc_gdn_gated.gpu_addr);
            mm_argtable_set_addr(at_, 4, pa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, 32, R, 1, 128, 1, 1);
            mm_enc_barrier(ctx_);
        }
        // 5. out_proj [2048, 4096]
        enc_linear(sc_gdn_gated.gpu_addr, g.out_proj.gpu_addr, sc_branch.gpu_addr, R, 2048, 4096);
    }

    void enc_full_attn(const FullAttnWeights& fa, const Slice& kc, const Slice& vc,
                       uint32_t past_len, uint32_t R, uint32_t L_a = 0, int32_t fork_pos = 0,
                       uint32_t slot_max_ctx = 0, int32_t rope_pos_offset = 0, uint64_t pos3d_addr = 0) {
        if (L_a == 0) L_a = R;
        if (slot_max_ctx == 0) slot_max_ctx = seq_.max_ctx;
        // 1. Stacked qkv_proj [9216, 2048]
        enc_linear(sc_mixed.gpu_addr, fa.qkv_proj.gpu_addr, sc_fa_qkv.gpu_addr, R, 9216, 2048);
        // 2. Q/K RMSNorm + Partial NeoX RoPE (or 3D Interleaved M-RoPE for multimodal prefill) + KV write
        {
            struct { uint32_t R, past_len, max_ctx, L_a; int32_t fork_pos; float theta, eps; int32_t rope_pos_offset; } p{
                R, past_len, slot_max_ctx, L_a, fork_pos, Qwen4Config::ROPE_THETA, Qwen4Config::RMS_EPS, rope_pos_offset
            };
            uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
            mm_enc_set_pipeline(ctx_, pos3d_addr ? p_fa_prep_mrope3d : p_fa_prep);
            mm_argtable_set_addr(at_, 0, sc_fa_qkv.gpu_addr);
            mm_argtable_set_addr(at_, 1, fa.q_norm.gpu_addr);
            mm_argtable_set_addr(at_, 2, fa.k_norm.gpu_addr);
            mm_argtable_set_addr(at_, 3, sc_fa_q.gpu_addr);
            mm_argtable_set_addr(at_, 4, sc_fa_gate.gpu_addr);
            mm_argtable_set_addr(at_, 5, kc.gpu_addr);
            mm_argtable_set_addr(at_, 6, vc.gpu_addr);
            mm_argtable_set_addr(at_, 7, pa);
            if (pos3d_addr) mm_argtable_set_addr(at_, 8, pos3d_addr);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, 18, R, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        }
        // 3. Attention + sigmoid(gate)
        if (R <= MAX_DECODE_R) {
            uint32_t kv_max = past_len + R;
            uint32_t nsp = (kv_max < 256u) ? 4u : ((kv_max < 1024u) ? 8u : NUM_SPLITS);
            struct { uint32_t R, past_len, num_splits, L_a; int32_t fork_pos; float scale; } p{
                R, past_len, nsp, L_a, fork_pos, 0.0625f
            };
            uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
            mm_enc_set_pipeline(ctx_, p_fa_dec_split);
            mm_argtable_set_addr(at_, 0, sc_fa_q.gpu_addr);
            mm_argtable_set_addr(at_, 1, kc.gpu_addr);
            mm_argtable_set_addr(at_, 2, vc.gpu_addr);
            mm_argtable_set_addr(at_, 3, sc_fa_part_o.gpu_addr);
            mm_argtable_set_addr(at_, 4, sc_fa_part_m.gpu_addr);
            mm_argtable_set_addr(at_, 5, sc_fa_part_l.gpu_addr);
            mm_argtable_set_addr(at_, 6, pa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, 16, nsp, R, 128, 1, 1);
            mm_enc_barrier(ctx_);

            mm_enc_set_pipeline(ctx_, p_fa_dec_red);
            mm_argtable_set_addr(at_, 0, sc_fa_part_o.gpu_addr);
            mm_argtable_set_addr(at_, 1, sc_fa_part_m.gpu_addr);
            mm_argtable_set_addr(at_, 2, sc_fa_part_l.gpu_addr);
            mm_argtable_set_addr(at_, 3, sc_fa_gate.gpu_addr);
            mm_argtable_set_addr(at_, 4, sc_fa_out.gpu_addr);
            mm_argtable_set_addr(at_, 5, pa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, 16, R, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        } else if (R <= 128u && past_len >= 1024u) {
            // Move 37 R3 Split-KV Zero-sm_kv BK=64 8-SG NAX FlashPrefill!
            // Aliases dead sc_fa_qkv at sc_pf_pool + 0 (72 MiB > 16.2 MiB needed -> 0 extra bytes RSS!)
            constexpr uint32_t SKV = 8u;
            uint64_t po_addr = sc_pf_pool.gpu_addr;
            uint64_t pm_addr = po_addr + 16777216ull;
            uint64_t pl_addr = pm_addr + 65536ull;
            struct { uint32_t R, past_len, num_splits; float scale; } p{R, past_len, SKV, 0.0625f};
            uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
            static const int cfg_skv_4sg = []() { const char* e = std::getenv("QWEN4_SKV_4SG"); return e ? std::atoi(e) : 0; }();
            mm_enc_set_pipeline(ctx_, cfg_skv_4sg ? p_fa_pf_skv_4sg : p_fa_pf_skv);
            mm_argtable_set_addr(at_, 0, sc_fa_q.gpu_addr);
            mm_argtable_set_addr(at_, 1, kc.gpu_addr);
            mm_argtable_set_addr(at_, 2, vc.gpu_addr);
            mm_argtable_set_addr(at_, 3, po_addr);
            mm_argtable_set_addr(at_, 4, pm_addr);
            mm_argtable_set_addr(at_, 5, pl_addr);
            mm_argtable_set_addr(at_, 6, pa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, 2, (R + 3u) >> 2, SKV, cfg_skv_4sg ? 128u : 256u, 1, 1);
            mm_enc_barrier(ctx_);

            mm_enc_set_pipeline(ctx_, p_fa_pf_skv_red);
            mm_argtable_set_addr(at_, 0, po_addr);
            mm_argtable_set_addr(at_, 1, pm_addr);
            mm_argtable_set_addr(at_, 2, pl_addr);
            mm_argtable_set_addr(at_, 3, sc_fa_gate.gpu_addr);
            mm_argtable_set_addr(at_, 4, sc_fa_out.gpu_addr);
            mm_argtable_set_addr(at_, 5, pa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, 16, R, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        } else {
            static const int cfg_fa_mode = []() { const char* e = std::getenv("QWEN4_FA_PF_MODE"); return e ? std::atoi(e) : 5; }();
            struct { uint32_t R, past_len; float scale; } p{R, past_len, 0.0625f};
            uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
            int eff_fa = (R < 512u && cfg_fa_mode >= 4) ? 0 : cfg_fa_mode;
            MMPipeline* fp = (eff_fa == 4) ? p_fa_pf_4sg_bk128 :
                             ((eff_fa == 5) ? p_fa_pf_4sg_bk128_16k :
                              ((eff_fa == 1) ? p_fa_pf_16k :
                               ((eff_fa == 2) ? p_fa_pf_bq64_16k : p_fa_pf)));
            uint32_t gy  = (eff_fa == 2) ? ((R + 7u) >> 3) : ((R + 3u) >> 2);
            uint32_t thr = (eff_fa >= 4) ? 128u : 256u;
            mm_enc_set_pipeline(ctx_, fp);
            mm_argtable_set_addr(at_, 0, sc_fa_q.gpu_addr);
            mm_argtable_set_addr(at_, 1, kc.gpu_addr);
            mm_argtable_set_addr(at_, 2, vc.gpu_addr);
            mm_argtable_set_addr(at_, 3, sc_fa_gate.gpu_addr);
            mm_argtable_set_addr(at_, 4, sc_fa_out.gpu_addr);
            mm_argtable_set_addr(at_, 5, pa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, 2, gy, 1, thr, 1, 1);
            mm_enc_barrier(ctx_);
        }
        // 4. o_proj [2048, 4096]
        enc_linear(sc_fa_out.gpu_addr, fa.o_proj.gpu_addr, sc_branch.gpu_addr, R, 2048, 4096);
    }

    void enc_moe(const MoeWeights& m, uint32_t R) {
        // 1. Stacked prelude [1284, 2048]
        enc_linear(sc_mixed.gpu_addr, m.prelude.gpu_addr, sc_moe_pre.gpu_addr, R, 1284, 2048);
        // 2. Router softmax + top-8 + shared expert SwiGLU + shared gate
        {
            struct { uint32_t R, stride; } p{R, 1284};
            uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
            mm_enc_set_pipeline(ctx_, p_moe_router);
            mm_argtable_set_addr(at_, 0, sc_moe_pre.gpu_addr);
            mm_argtable_set_addr(at_, 1, sc_moe_idx.gpu_addr);
            mm_argtable_set_addr(at_, 2, sc_moe_sc.gpu_addr);
            mm_argtable_set_addr(at_, 3, sc_moe_sh_act.gpu_addr);
            mm_argtable_set_addr(at_, 4, sc_moe_sh_gate.gpu_addr);
            mm_argtable_set_addr(at_, 5, pa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, R, 1, 1, 32, 1, 1);
            mm_enc_barrier(ctx_);
        }
        // 3 & 4. Move 37 R5 Small-Batch Active-Expert Vector MoE (17 <= R <= 64 -> -4.1 to -6.94 ms, 100% bit-exact!)
        static const bool use_sb_lo = []() -> bool {
            const char* e = std::getenv("QWEN4_USE_SB_LO");
            return !e || e[0] != 0;
        }();
        if (use_sb_lo && (exact_decode_mode_ || allow_sb_lo_moe_) && R > MAX_DECODE_R && R <= MAX_VERIFY_R) {
            {
                struct { uint32_t R, topk, split_c, hi_tm; } p{R, 8u, 9999u, 64u};
                uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
                mm_enc_set_pipeline(ctx_, p_moe_sb_sort);
                mm_argtable_set_addr(at_, 0, sc_moe_idx.gpu_addr);
                mm_argtable_set_addr(at_, 1, sc_pf_sorted_tok.gpu_addr);
                mm_argtable_set_addr(at_, 2, sc_pf_inv_pos.gpu_addr);
                mm_argtable_set_addr(at_, 3, sc_sb_lo_exp.gpu_addr);
                mm_argtable_set_addr(at_, 4, sc_sb_lo_m0.gpu_addr);
                mm_argtable_set_addr(at_, 5, sc_sb_lo_mc.gpu_addr);
                mm_argtable_set_addr(at_, 6, sc_pf_tile_exp.gpu_addr);
                mm_argtable_set_addr(at_, 7, sc_pf_tile_m0.gpu_addr);
                mm_argtable_set_addr(at_, 8, sc_pf_tile_mc.gpu_addr);
                mm_argtable_set_addr(at_, 9, sc_sb_ind_lo_up.gpu_addr);
                mm_argtable_set_addr(at_, 10, sc_sb_ind_lo_dn.gpu_addr);
                mm_argtable_set_addr(at_, 11, sc_pf_ind_up.gpu_addr);
                mm_argtable_set_addr(at_, 12, sc_pf_ind_dn.gpu_addr);
                mm_argtable_set_addr(at_, 13, pa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, 1, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }
            {
                mm_enc_set_pipeline(ctx_, p_moe_sb_up_lo);
                mm_argtable_set_addr(at_, 0, sc_mixed.gpu_addr);
                mm_argtable_set_addr(at_, 1, m.gate_up_proj.gpu_addr);
                mm_argtable_set_addr(at_, 2, sc_pf_sorted_tok.gpu_addr);
                mm_argtable_set_addr(at_, 3, sc_sb_lo_exp.gpu_addr);
                mm_argtable_set_addr(at_, 4, sc_sb_lo_m0.gpu_addr);
                mm_argtable_set_addr(at_, 5, sc_sb_lo_mc.gpu_addr);
                mm_argtable_set_addr(at_, 6, sc_moe_act.gpu_addr);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg_indirect(ctx_, sc_sb_ind_lo_up.gpu_addr, 128, 1, 1);
                mm_enc_barrier(ctx_);
            }
            {
                mm_enc_set_pipeline(ctx_, p_moe_sb_dn_lo);
                mm_argtable_set_addr(at_, 0, sc_moe_act.gpu_addr);
                mm_argtable_set_addr(at_, 1, m.down_proj.gpu_addr);
                mm_argtable_set_addr(at_, 2, sc_sb_lo_exp.gpu_addr);
                mm_argtable_set_addr(at_, 3, sc_sb_lo_m0.gpu_addr);
                mm_argtable_set_addr(at_, 4, sc_sb_lo_mc.gpu_addr);
                mm_argtable_set_addr(at_, 5, sc_pf_y_packed.gpu_addr);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg_indirect(ctx_, sc_sb_ind_lo_dn.gpu_addr, 128, 1, 1);
                mm_enc_barrier(ctx_);
            }
            enc_linear(sc_moe_sh_act.gpu_addr, m.sh_down_proj.gpu_addr, sc_pf_sh_out.gpu_addr, R, 2048, 512);
            {
                mm_enc_set_pipeline(ctx_, p_moe_sb_combine_exact);
                mm_argtable_set_addr(at_, 0, sc_pf_y_packed.gpu_addr);
                mm_argtable_set_addr(at_, 1, sc_pf_inv_pos.gpu_addr);
                mm_argtable_set_addr(at_, 2, sc_moe_sc.gpu_addr);
                mm_argtable_set_addr(at_, 3, sc_pf_sh_out.gpu_addr);
                mm_argtable_set_addr(at_, 4, sc_moe_sh_gate.gpu_addr);
                mm_argtable_set_addr(at_, 5, sc_branch.gpu_addr);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, R, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }
            return;
        }
        // 3 & 4. Move 37 R6 Adaptive Direct-Gather BF16 MoE (BM=128 for R>=2048 halves 64.4GB weight reads; BM=64 for smaller R!)
        if (R > MAX_DECODE_R) {
            static const int cfg_m128 = []() { const char* e = std::getenv("QWEN4_MOE_M128"); return e ? std::atoi(e) : 1; }();
            const bool use_m128 = (cfg_m128 != 0 && R >= 2048u);
            {
                struct { uint32_t R, topk, tile_m, up_nt, dn_nt; } p{R, 8u, use_m128 ? 128u : 64u, 8u, 32u};
                uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
                mm_enc_set_pipeline(ctx_, p_moe_pf_sort);
                mm_argtable_set_addr(at_, 0, sc_moe_idx.gpu_addr);
                mm_argtable_set_addr(at_, 1, sc_pf_sorted_tok.gpu_addr);
                mm_argtable_set_addr(at_, 2, sc_pf_inv_pos.gpu_addr);
                mm_argtable_set_addr(at_, 3, sc_pf_tile_exp.gpu_addr);
                mm_argtable_set_addr(at_, 4, sc_pf_tile_m0.gpu_addr);
                mm_argtable_set_addr(at_, 5, sc_pf_tile_mc.gpu_addr);
                mm_argtable_set_addr(at_, 6, sc_pf_ind_up.gpu_addr);
                mm_argtable_set_addr(at_, 7, sc_pf_ind_dn.gpu_addr);
                mm_argtable_set_addr(at_, 8, pa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, 1, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }
            {
                mm_enc_set_pipeline(ctx_, use_m128 ? p_moe_pf_up_dg_m128 : p_moe_pf_up_nax_dg);
                mm_argtable_set_addr(at_, 0, sc_mixed.gpu_addr);
                mm_argtable_set_addr(at_, 1, m.gate_up_proj.gpu_addr);
                mm_argtable_set_addr(at_, 2, sc_pf_sorted_tok.gpu_addr);
                mm_argtable_set_addr(at_, 3, sc_pf_tile_exp.gpu_addr);
                mm_argtable_set_addr(at_, 4, sc_pf_tile_m0.gpu_addr);
                mm_argtable_set_addr(at_, 5, sc_pf_tile_mc.gpu_addr);
                mm_argtable_set_addr(at_, 6, sc_moe_act.gpu_addr);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg_indirect(ctx_, sc_pf_ind_up.gpu_addr, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }
            {
                mm_enc_set_pipeline(ctx_, use_m128 ? p_moe_pf_dn_nax_m128 : p_moe_pf_dn_nax);
                mm_argtable_set_addr(at_, 0, sc_moe_act.gpu_addr);
                mm_argtable_set_addr(at_, 1, m.down_proj.gpu_addr);
                mm_argtable_set_addr(at_, 2, sc_pf_tile_exp.gpu_addr);
                mm_argtable_set_addr(at_, 3, sc_pf_tile_m0.gpu_addr);
                mm_argtable_set_addr(at_, 4, sc_pf_tile_mc.gpu_addr);
                mm_argtable_set_addr(at_, 5, sc_pf_y_packed.gpu_addr);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg_indirect(ctx_, sc_pf_ind_dn.gpu_addr, use_m128 ? 256 : 128, 1, 1);
                mm_enc_barrier(ctx_);
            }
            enc_linear(sc_moe_sh_act.gpu_addr, m.sh_down_proj.gpu_addr, sc_pf_sh_out.gpu_addr, R, 2048, 512);
            // 3E. Deterministic score-weighted scatter-add + shared expert combine
            {
                mm_enc_set_pipeline(ctx_, p_moe_pf_combine);
                mm_argtable_set_addr(at_, 0, sc_pf_y_packed.gpu_addr);
                mm_argtable_set_addr(at_, 1, sc_pf_inv_pos.gpu_addr);
                mm_argtable_set_addr(at_, 2, sc_moe_sc.gpu_addr);
                mm_argtable_set_addr(at_, 3, sc_pf_sh_out.gpu_addr);
                mm_argtable_set_addr(at_, 4, sc_moe_sh_gate.gpu_addr);
                mm_argtable_set_addr(at_, 5, sc_branch.gpu_addr);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, R, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }
            return;
        }
        // Decode routed experts: Move 37 Parallel Dedup Gate+Up (R >= up_dedup_min -> reads each unique expert ONCE!) + fused Down+Combine!
        static const uint32_t up_dedup_min = []() -> uint32_t {
            const char* e = std::getenv("QWEN4_UP_DEDUP_MIN");
            return e ? (uint32_t)std::atoi(e) : 3u; // R<=2 direct moe_up_swiglu_uf (-3.17 ms), R>=3 dedup!
        }();
        if (R >= up_dedup_min) {
            {
                struct { uint32_t R, topk, up_t, dn_t; } p{R, 8u, 128u, 512u};
                uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
                mm_enc_set_pipeline(ctx_, p_moe_build_dedup);
                mm_argtable_set_addr(at_, 0, sc_moe_idx.gpu_addr);
                mm_argtable_set_addr(at_, 1, sc_moe_sc.gpu_addr);
                mm_argtable_set_addr(at_, 2, sc_dedup_exp.gpu_addr);
                mm_argtable_set_addr(at_, 3, sc_dedup_cnt.gpu_addr);
                mm_argtable_set_addr(at_, 4, sc_dedup_rows.gpu_addr);
                mm_argtable_set_addr(at_, 5, sc_dedup_slots.gpu_addr);
                mm_argtable_set_addr(at_, 6, sc_dedup_scores.gpu_addr);
                mm_argtable_set_addr(at_, 7, sc_dedup_ind_up.gpu_addr);
                mm_argtable_set_addr(at_, 8, sc_dedup_ind_dn.gpu_addr);
                mm_argtable_set_addr(at_, 9, sc_dedup_num.gpu_addr);
                mm_argtable_set_addr(at_, 10, pa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, 1, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }
            {
                struct { uint32_t R, K, N, topk; } p{R, 2048, 512, 8};
                uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
                mm_enc_set_pipeline(ctx_, p_moe_up_dedup);
                mm_argtable_set_addr(at_, 0, sc_mixed.gpu_addr);
                mm_argtable_set_addr(at_, 1, m.gate_up_proj.gpu_addr);
                mm_argtable_set_addr(at_, 2, sc_dedup_exp.gpu_addr);
                mm_argtable_set_addr(at_, 3, sc_dedup_cnt.gpu_addr);
                mm_argtable_set_addr(at_, 4, sc_dedup_rows.gpu_addr);
                mm_argtable_set_addr(at_, 5, sc_dedup_slots.gpu_addr);
                mm_argtable_set_addr(at_, 6, sc_dedup_num.gpu_addr);
                mm_argtable_set_addr(at_, 7, sc_moe_act.gpu_addr);
                mm_argtable_set_addr(at_, 8, pa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg_indirect(ctx_, sc_dedup_ind_up.gpu_addr, 128, 1, 1);
                mm_enc_barrier(ctx_);
            }
        } else {
            struct { uint32_t R, K, N, topk; } p{R, 2048, 512, 8};
            uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
            mm_enc_set_pipeline(ctx_, p_moe_up);
            mm_argtable_set_addr(at_, 0, sc_mixed.gpu_addr);
            mm_argtable_set_addr(at_, 1, m.gate_up_proj.gpu_addr);
            mm_argtable_set_addr(at_, 2, sc_moe_idx.gpu_addr);
            mm_argtable_set_addr(at_, 3, sc_moe_act.gpu_addr);
            mm_argtable_set_addr(at_, 4, pa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, R * 8u * 128u, 1, 1, 64, 1, 1);
            mm_enc_barrier(ctx_);
        }
        static const uint32_t dn_dedup_min = []() -> uint32_t {
            const char* e = std::getenv("QWEN4_DN_DEDUP_MIN");
            return e ? (uint32_t)std::atoi(e) : 99u; // Fused moe_dn_combine_uf is faster (-0.25 to -1.70 ms) at R<=16!
        }();
        if (R >= 2u && R >= dn_dedup_min) {
            // Move 37 R3: Deduplicated Down-Proj (reads each unique expert W_down ONCE into registers!) + Shared Combine!
            {
                struct { uint32_t R, H, N, topk; } p{R, 2048, 512, 8};
                uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
                mm_enc_set_pipeline(ctx_, p_moe_dn_dedup);
                mm_argtable_set_addr(at_, 0, sc_moe_act.gpu_addr);
                mm_argtable_set_addr(at_, 1, m.down_proj.gpu_addr);
                mm_argtable_set_addr(at_, 2, sc_dedup_exp.gpu_addr);
                mm_argtable_set_addr(at_, 3, sc_dedup_cnt.gpu_addr);
                mm_argtable_set_addr(at_, 4, sc_dedup_slots.gpu_addr);
                mm_argtable_set_addr(at_, 5, sc_dedup_scores.gpu_addr);
                mm_argtable_set_addr(at_, 6, sc_dedup_num.gpu_addr);
                mm_argtable_set_addr(at_, 7, sc_moe_y_slot.gpu_addr);
                mm_argtable_set_addr(at_, 8, pa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg_indirect(ctx_, sc_dedup_ind_dn.gpu_addr, 128, 1, 1);
                mm_enc_barrier(ctx_);
            }
            {
                struct { uint32_t R, H, N, topk; } p{R, 2048, 512, 8};
                uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
                mm_enc_set_pipeline(ctx_, p_moe_combine_sh);
                mm_argtable_set_addr(at_, 0, sc_moe_y_slot.gpu_addr);
                mm_argtable_set_addr(at_, 1, sc_moe_sh_act.gpu_addr);
                mm_argtable_set_addr(at_, 2, m.sh_down_proj.gpu_addr);
                mm_argtable_set_addr(at_, 3, sc_moe_sh_gate.gpu_addr);
                mm_argtable_set_addr(at_, 4, sc_branch.gpu_addr);
                mm_argtable_set_addr(at_, 5, pa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, 512, 1, 1, 128, 1, 1);
                mm_enc_barrier(ctx_);
            }
        } else {
            struct { uint32_t R, H, N, topk; } p{R, 2048, 512, 8};
            uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
            mm_enc_set_pipeline(ctx_, p_moe_dn);
            mm_argtable_set_addr(at_, 0, sc_moe_act.gpu_addr);
            mm_argtable_set_addr(at_, 1, m.down_proj.gpu_addr);
            mm_argtable_set_addr(at_, 2, sc_moe_idx.gpu_addr);
            mm_argtable_set_addr(at_, 3, sc_moe_sc.gpu_addr);
            mm_argtable_set_addr(at_, 4, sc_moe_sh_act.gpu_addr);
            mm_argtable_set_addr(at_, 5, m.sh_down_proj.gpu_addr);
            mm_argtable_set_addr(at_, 6, sc_moe_sh_gate.gpu_addr);
            mm_argtable_set_addr(at_, 7, sc_branch.gpu_addr);
            mm_argtable_set_addr(at_, 8, pa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, R * 512u, 1, 1, 64, 1, 1);
            mm_enc_barrier(ctx_);
        }
    }

    // Fast Q4 MoE for MTP drafter ONLY (4x less DRAM traffic — 100% mathematically lossless!)
    void enc_moe_mtp_q4(const MoeWeights& m, uint32_t R) {
        if (R > MAX_DECODE_R || !W_.mtp.present) { enc_moe(m, R); return; }
        enc_linear(sc_mixed.gpu_addr, m.prelude.gpu_addr, sc_moe_pre.gpu_addr, R, 1284, 2048);
        {
            struct { uint32_t R, stride; } p{R, 1284};
            uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
            mm_enc_set_pipeline(ctx_, p_moe_router);
            mm_argtable_set_addr(at_, 0, sc_moe_pre.gpu_addr);
            mm_argtable_set_addr(at_, 1, sc_moe_idx.gpu_addr);
            mm_argtable_set_addr(at_, 2, sc_moe_sc.gpu_addr);
            mm_argtable_set_addr(at_, 3, sc_moe_sh_act.gpu_addr);
            mm_argtable_set_addr(at_, 4, sc_moe_sh_gate.gpu_addr);
            mm_argtable_set_addr(at_, 5, pa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, R, 1, 1, 32, 1, 1);
            mm_enc_barrier(ctx_);
        }
        {
            struct { uint32_t R, K, N, topk; } p{R, 2048, 512, 8};
            uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
            mm_enc_set_pipeline(ctx_, p_moe_up_q4);
            mm_argtable_set_addr(at_, 0, sc_mixed.gpu_addr);
            mm_argtable_set_addr(at_, 1, q4_mtp_up_qs.gpu_addr);
            mm_argtable_set_addr(at_, 2, q4_mtp_up_sm.gpu_addr);
            mm_argtable_set_addr(at_, 3, sc_moe_idx.gpu_addr);
            mm_argtable_set_addr(at_, 4, sc_moe_act.gpu_addr);
            mm_argtable_set_addr(at_, 5, pa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, R * 8u * 128u, 1, 1, 64, 1, 1);
            mm_enc_barrier(ctx_);
        }
        {
            struct { uint32_t R, H, N, topk; } p{R, 2048, 512, 8};
            uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
            mm_enc_set_pipeline(ctx_, p_moe_dn_q4);
            mm_argtable_set_addr(at_, 0, sc_moe_act.gpu_addr);
            mm_argtable_set_addr(at_, 1, q4_mtp_dn_qs.gpu_addr);
            mm_argtable_set_addr(at_, 2, q4_mtp_dn_sm.gpu_addr);
            mm_argtable_set_addr(at_, 3, sc_moe_idx.gpu_addr);
            mm_argtable_set_addr(at_, 4, sc_moe_sc.gpu_addr);
            mm_argtable_set_addr(at_, 5, sc_moe_sh_act.gpu_addr);
            mm_argtable_set_addr(at_, 6, m.sh_down_proj.gpu_addr);
            mm_argtable_set_addr(at_, 7, sc_moe_sh_gate.gpu_addr);
            mm_argtable_set_addr(at_, 8, sc_branch.gpu_addr);
            mm_argtable_set_addr(at_, 9, pa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, R * 512u, 1, 1, 64, 1, 1);
            mm_enc_barrier(ctx_);
        }
    }

    // ---- Full target backbone forward pass (1 single MTL4CommandBuffer!) ----
    // If save_verify=true, ping-pong writes updated GDN/PLE states to snap_* (ZERO pre-verify blits!)
    // ---- Full target backbone forward pass on ANY slot (1 single MTL4CommandBuffer!) ----
    double forward_chunk_slot(int slot_idx, const int32_t* tokens, uint32_t R, uint32_t run_lm_head_rows,
                              bool save_mtp_h, int32_t* out_argmax, bool save_verify = false,
                              uint32_t L_a = 0, int32_t fork_pos = 0, float sample_temp = 0.0f,
                              PrefixSnapshot* chk_snap = nullptr, uint32_t chk_r = 0,
                              const int32_t* mm_local_pos = nullptr, const uint16_t* mm_chunk_embeds = nullptr,
                              uint32_t n_mm_chunk = 0, const int32_t* chunk_pos3d = nullptr) {
        SequenceState& sq = slots_[slot_idx];
        if (L_a == 0) L_a = R;
        std::memcpy(sc_tok_ids.cpu_ptr, tokens, R * sizeof(int32_t));
        int32_t* ph = static_cast<int32_t*>(sc_ple_hist.cpu_ptr);
        ph[0] = sq.ple_hist[0];
        ph[1] = sq.ple_hist[1];
        std::memcpy(ph + 2, tokens, R * sizeof(int32_t));

        uint64_t pos3d_addr = 0;
        if (n_mm_chunk > 0 && mm_local_pos && mm_chunk_embeds) {
            std::memcpy(sc_mm_pos.cpu_ptr, mm_local_pos, (size_t)n_mm_chunk * sizeof(int32_t));
            std::memcpy(sc_mm_embeds.cpu_ptr, mm_chunk_embeds, (size_t)n_mm_chunk * 2048ull * sizeof(uint16_t));
        }
        if (chunk_pos3d) {
            std::memcpy(sc_mm_pos3d.cpu_ptr, chunk_pos3d, 3ull * (size_t)R * sizeof(int32_t));
            pos3d_addr = sc_mm_pos3d.gpu_addr;
        }

        uint32_t past_len = sq.pos;
        if (save_verify) {
            sq.snap_ple_hist[0] = sq.ple_hist[0];
            sq.snap_ple_hist[1] = sq.ple_hist[1];
        }
        exact_decode_mode_ = save_verify;
        allow_sb_lo_moe_ = (save_verify || past_len > 0u);

        auto t0 = std::chrono::steady_clock::now();
        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);

        // 1. Embed + tile 4x (+ optional multimodal soft-embedding scatter into all 4 HC streams!)
        {
            struct { uint32_t R, H, HC; } p{R, 2048, 4};
            uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
            mm_enc_set_pipeline(ctx_, p_embed_hc);
            mm_argtable_set_addr(at_, 0, sc_tok_ids.gpu_addr);
            mm_argtable_set_addr(at_, 1, W_.embed_tokens.gpu_addr);
            mm_argtable_set_addr(at_, 2, sc_h_res.gpu_addr);
            mm_argtable_set_addr(at_, 3, pa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, R, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        }
        if (n_mm_chunk > 0 && mm_local_pos && mm_chunk_embeds) {
            struct { uint32_t R, H, HC; } p{n_mm_chunk, 2048, 4};
            uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
            mm_enc_set_pipeline(ctx_, p_scatter_mm_hc);
            mm_argtable_set_addr(at_, 0, sc_mm_pos.gpu_addr);
            mm_argtable_set_addr(at_, 1, sc_mm_embeds.gpu_addr);
            mm_argtable_set_addr(at_, 2, sc_h_res.gpu_addr);
            mm_argtable_set_addr(at_, 3, pa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, n_mm_chunk, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        }

        // 2. 40 Layers
        bool pending_write = false;
        for (uint32_t l = 0; l < Qwen4Config::NUM_LAYERS; ++l) {
            if (l == Qwen4Config::PLE_LAYER) {
                enc_ple(sq, R, save_verify, L_a, fork_pos, chk_snap, chk_r);
                pending_write = false;
            }
            const LayerWeights& lw = W_.layers[l];
            enc_hc(lw.attn_hc, R, pending_write);
            if (lw.is_full) {
                int fs = fa_slot_[l];
                enc_full_attn(lw.fa, sq.fa_k[fs], sq.fa_v[fs], past_len, R, L_a, fork_pos,
                              sq.max_ctx, sq.rope_pos_offset, pos3d_addr);
            } else {
                enc_gdn(sq, lw.gdn, gdn_slot_[l], R, save_verify, L_a, fork_pos, chk_snap, chk_r);
            }
            enc_hc(lw.mlp_hc, R, true);
            enc_moe(lw.moe, R);
            pending_write = true;
        }
        // Move 37 R4: In-flight FA KV prefix checkpoint blit inside the SAME CommandBuffer!
        if (chk_snap && chk_r > 0) {
            size_t kv_bytes = (size_t)(past_len + chk_r) * 2ull * 256ull * 2ull;
            for (int i = 0; i < 10; ++i) {
                mm_enc_copy_buf(ctx_, sq.fa_k[i].buf, sq.fa_k[i].offset, chk_snap->fa_k[i].buf, chk_snap->fa_k[i].offset, kv_bytes);
                mm_enc_copy_buf(ctx_, sq.fa_v[i].buf, sq.fa_v[i].offset, chk_snap->fa_v[i].buf, chk_snap->fa_v[i].offset, kv_bytes);
            }
        }

        // 3. Final hyper_connection_mixer (flushes L39's pending write onto sc_h_res!)
        enc_hc(W_.final_hc, R, true);

        // Optionally save final sc_h_res for MTP drafter
        if (save_mtp_h && run_lm_head_rows > 0 && run_lm_head_rows <= MAX_VERIFY_R) {
            size_t start_row = R - run_lm_head_rows;
            mm_enc_copy_buf(ctx_, sc_h_res.buf, sc_h_res.offset + start_row * 8192ull * 2,
                            sc_mtp_h_save.buf, sc_mtp_h_save.offset,
                            run_lm_head_rows * 8192ull * 2);
            mm_enc_barrier(ctx_);
        }

        // 4. Optional lm_head + GPU argmax / sample_prep on last `run_lm_head_rows` tokens
        if (run_lm_head_rows > 0) {
            uint64_t x_addr = sc_mixed.gpu_addr + (uint64_t)(R - run_lm_head_rows) * 2048ull * 2;
            enc_linear(x_addr, W_.lm_head.gpu_addr, sc_logits.gpu_addr,
                       run_lm_head_rows, Qwen4Config::VOCAB, 2048);
            if (sample_temp > 0.0f) {
                struct { uint32_t R, V; float inv_t; } p{run_lm_head_rows, Qwen4Config::VOCAB, 1.0f / sample_temp};
                uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
                mm_enc_set_pipeline(ctx_, p_sample_prep);
                mm_argtable_set_addr(at_, 0, sc_logits.gpu_addr);
                mm_argtable_set_addr(at_, 1, sc_samp_ids.gpu_addr);
                mm_argtable_set_addr(at_, 2, sc_samp_logits.gpu_addr);
                mm_argtable_set_addr(at_, 3, sc_samp_cnts.gpu_addr);
                mm_argtable_set_addr(at_, 4, sc_samp_maxv.gpu_addr);
                mm_argtable_set_addr(at_, 5, sc_samp_sumexp.gpu_addr);
                mm_argtable_set_addr(at_, 6, pa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, run_lm_head_rows, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            } else {
                struct { uint32_t R, V; } p{run_lm_head_rows, Qwen4Config::VOCAB};
                uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
                mm_enc_set_pipeline(ctx_, p_argmax);
                mm_argtable_set_addr(at_, 0, sc_logits.gpu_addr);
                mm_argtable_set_addr(at_, 1, sc_argmax_ids.gpu_addr);
                mm_argtable_set_addr(at_, 2, pa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, run_lm_head_rows, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }
        }

        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
        exact_decode_mode_ = false;
        allow_sb_lo_moe_ = false;
        auto t1 = std::chrono::steady_clock::now();

        // Update sequence pos & PLE history
        sq.pos += R;
        if (R >= 2) {
            sq.ple_hist[0] = tokens[R - 2];
            sq.ple_hist[1] = tokens[R - 1];
        } else if (R == 1) {
            sq.ple_hist[0] = sq.ple_hist[1];
            sq.ple_hist[1] = tokens[0];
        }

        if (run_lm_head_rows > 0 && out_argmax && sample_temp <= 0.0f) {
            std::memcpy(out_argmax, sc_argmax_ids.cpu_ptr, run_lm_head_rows * sizeof(int32_t));
        }
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    double forward_chunk(const int32_t* tokens, uint32_t R, uint32_t run_lm_head_rows,
                         bool save_mtp_h, int32_t* out_argmax, bool save_verify = false,
                         uint32_t L_a = 0, int32_t fork_pos = 0, float sample_temp = 0.0f) {
        return forward_chunk_slot(0, tokens, R, run_lm_head_rows, save_mtp_h, out_argmax,
                                  save_verify, L_a, fork_pos, sample_temp);
    }

    // ---- Encode ZERO-BLIT 2-barrier PARALLEL GDN/PLE rollback replay (supports arbitrary tree path!) ----
    void enc_rollback_replay_slot(int slot_idx, uint32_t keep_m, const uint32_t* row_map = nullptr, bool use_big_ver = false) {
        SequenceState& sq = slots_[slot_idx];
        uint32_t rmap[8] = {0, 1, 2, 3, 4, 5, 6, 7};
        const uint32_t umap = row_map ? 1u : 2u; // 1u: tree row_map[<=8]; 2u: linear rr=r up to MAX_VERIFY_R=64!
        if (row_map) {
            for (uint32_t i = 0; i < keep_m; ++i) rmap[i] = row_map[i];
        }
        // Barrier 1: PLE conv + ALL 30 GDN convs + ALL 30 GDN gb precomputes in parallel!
        {
            struct { uint32_t R, C, L_a, fork_pos, use_map, row_map[8], chk_r; } p{
                keep_m, 8192, keep_m, 0, umap, {rmap[0],rmap[1],rmap[2],rmap[3],rmap[4],rmap[5],rmap[6],rmap[7]}, 0u
            };
            uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
            mm_enc_set_pipeline(ctx_, p_ple_conv);
            mm_argtable_set_addr(at_, 0, sq.ple_conv.gpu_addr);
            mm_argtable_set_addr(at_, 1, sq.ple_conv.gpu_addr);
            mm_argtable_set_addr(at_, 2, use_big_ver ? sc_ver_ple_nc_c1.gpu_addr : sq.ver_ple_nc.gpu_addr);
            mm_argtable_set_addr(at_, 3, use_big_ver ? sc_ver_ple_gv_c1.gpu_addr : sq.ver_ple_gv.gpu_addr);
            mm_argtable_set_addr(at_, 4, W_.ple.conv_w.gpu_addr);
            mm_argtable_set_addr(at_, 5, sc_h_res.gpu_addr);
            mm_argtable_set_addr(at_, 6, pa);
            mm_argtable_set_addr(at_, 7, sq.ple_conv.gpu_addr);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, 32, 1, 1, 256, 1, 1);
        }
        {
            struct { uint32_t R, C, stride, L_a, fork_pos, use_map, row_map[8], chk_r; } p{
                keep_m, 8192, 12352, keep_m, 0, umap, {rmap[0],rmap[1],rmap[2],rmap[3],rmap[4],rmap[5],rmap[6],rmap[7]}, 0u
            };
            uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
            mm_enc_set_pipeline(ctx_, p_gdn_conv);
            for (uint32_t l = 0; l < Qwen4Config::NUM_LAYERS; ++l) {
                if (W_.layers[l].is_full) continue;
                int slot = gdn_slot_[l];
                const GDNWeights& g = W_.layers[l].gdn;
                uint64_t q_off = (uint64_t)slot * MAX_VERIFY_R * 2048ull * 2;
                uint64_t v_off = (uint64_t)slot * MAX_VERIFY_R * 4096ull * 2;
                mm_argtable_set_addr(at_, 0, use_big_ver ? sc_ver_gdn_qkvzba_c1[slot].gpu_addr : sq.ver_gdn_qkvzba[slot].gpu_addr);
                mm_argtable_set_addr(at_, 1, sq.gdn_conv[slot].gpu_addr);
                mm_argtable_set_addr(at_, 2, sq.gdn_conv[slot].gpu_addr);
                mm_argtable_set_addr(at_, 3, g.conv_w.gpu_addr);
                mm_argtable_set_addr(at_, 4, sc_gdn_q.gpu_addr + q_off);
                mm_argtable_set_addr(at_, 5, sc_gdn_k.gpu_addr + q_off);
                mm_argtable_set_addr(at_, 6, sc_gdn_v.gpu_addr + v_off);
                mm_argtable_set_addr(at_, 7, pa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, 64, 1, 1, 128, 1, 1);
            }
            struct { uint32_t R, stride, L_a, fork_pos, use_map, row_map[8]; } pgb{
                keep_m, 12352, keep_m, 0, umap, {rmap[0],rmap[1],rmap[2],rmap[3],rmap[4],rmap[5],rmap[6],rmap[7]}
            };
            uint64_t pagb = mm_push_constants(ctx_, &pgb, sizeof(pgb));
            mm_enc_set_pipeline(ctx_, p_gdn_gb);
            for (uint32_t l = 0; l < Qwen4Config::NUM_LAYERS; ++l) {
                if (W_.layers[l].is_full) continue;
                int slot = gdn_slot_[l];
                const GDNWeights& g = W_.layers[l].gdn;
                uint64_t gb_off = (uint64_t)slot * MAX_VERIFY_R * 32ull * 8;
                mm_argtable_set_addr(at_, 0, use_big_ver ? sc_ver_gdn_qkvzba_c1[slot].gpu_addr : sq.ver_gdn_qkvzba[slot].gpu_addr);
                mm_argtable_set_addr(at_, 1, g.A_log.gpu_addr);
                mm_argtable_set_addr(at_, 2, g.dt_bias.gpu_addr);
                mm_argtable_set_addr(at_, 3, sc_gdn_gb.gpu_addr + gb_off);
                mm_argtable_set_addr(at_, 4, pagb);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, keep_m, 1, 1, 32, 1, 1);
            }
        }
        mm_enc_barrier(ctx_);

        // Barrier 2: ALL 30 GDN recurrences in parallel!
        {
            struct { uint32_t R, stride, L_a, fork_pos, use_map, row_map[8]; } p{
                keep_m, 12352, keep_m, 0, umap, {rmap[0],rmap[1],rmap[2],rmap[3],rmap[4],rmap[5],rmap[6],rmap[7]}
            };
            uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
            mm_enc_set_pipeline(ctx_, p_gdn_rec);
            for (uint32_t l = 0; l < Qwen4Config::NUM_LAYERS; ++l) {
                if (W_.layers[l].is_full) continue;
                int slot = gdn_slot_[l];
                uint64_t q_off = (uint64_t)slot * MAX_VERIFY_R * 2048ull * 2;
                uint64_t v_off = (uint64_t)slot * MAX_VERIFY_R * 4096ull * 2;
                uint64_t gb_off = (uint64_t)slot * MAX_VERIFY_R * 32ull * 8;
                mm_argtable_set_addr(at_, 0, sc_gdn_q.gpu_addr + q_off);
                mm_argtable_set_addr(at_, 1, sc_gdn_k.gpu_addr + q_off);
                mm_argtable_set_addr(at_, 2, sc_gdn_v.gpu_addr + v_off);
                mm_argtable_set_addr(at_, 3, sc_gdn_gb.gpu_addr + gb_off);
                mm_argtable_set_addr(at_, 4, sq.gdn_ssm[slot].gpu_addr);
                mm_argtable_set_addr(at_, 5, sq.gdn_ssm[slot].gpu_addr);
                mm_argtable_set_addr(at_, 6, sc_gdn_y.gpu_addr + v_off);
                mm_argtable_set_addr(at_, 7, pa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, 32, 32, 1, 128, 1, 1);
            }
        }
        mm_enc_barrier(ctx_);
    }
    void enc_rollback_replay(uint32_t keep_m, const uint32_t* row_map = nullptr) {
        enc_rollback_replay_slot(0, keep_m, row_map);
    }

    // ---- Encode 1 MTP forward of R rows on ANY slot ----
    void enc_mtp_forward(uint64_t h_res_addr, uint64_t tok_ids_addr, uint32_t R,
                         uint32_t mtp_pos, uint32_t v_draft, uint64_t out_tok_addr,
                         bool use_q4_lm = true, uint32_t lm_rows = 1, bool want_top2 = false,
                         uint32_t fa_La = 0, int32_t fa_fork = 0, float sample_temp = 0.0f,
                         int slot_idx = 0, uint32_t samp_row_off = 0, float samp_u = -1.0f) {
        if (fa_La == 0) fa_La = R;
        {
            struct { uint32_t R, H; float eps; } p{R, 2048, Qwen4Config::RMS_EPS};
            uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
            mm_enc_set_pipeline(ctx_, p_mtp_norm);
            mm_argtable_set_addr(at_, 0, tok_ids_addr);
            mm_argtable_set_addr(at_, 1, W_.embed_tokens.gpu_addr);
            mm_argtable_set_addr(at_, 2, h_res_addr);
            mm_argtable_set_addr(at_, 3, W_.mtp.pre_fc_norm_emb.gpu_addr);
            mm_argtable_set_addr(at_, 4, W_.mtp.pre_fc_norm_hid.gpu_addr);
            mm_argtable_set_addr(at_, 5, sc_mtp_ne.gpu_addr);
            mm_argtable_set_addr(at_, 6, sc_mtp_nh.gpu_addr);
            mm_argtable_set_addr(at_, 7, pa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, R, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        }
        enc_linear(sc_mtp_ne.gpu_addr, W_.mtp.fc_emb.gpu_addr, sc_mtp_pe.gpu_addr, R, 2048, 2048);
        uint32_t nh_rows = R * 4u;
        enc_linear(sc_mtp_nh.gpu_addr, W_.mtp.fc_hid.gpu_addr, sc_mtp_ph.gpu_addr, nh_rows, 2048, 2048);
        {
            struct { uint32_t R, H; float eps; } p{R, 2048, Qwen4Config::RMS_EPS};
            uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
            mm_enc_set_pipeline(ctx_, p_mtp_fuse);
            mm_argtable_set_addr(at_, 0, sc_mtp_pe.gpu_addr);
            mm_argtable_set_addr(at_, 1, sc_mtp_ph.gpu_addr);
            mm_argtable_set_addr(at_, 2, sc_h_res.gpu_addr);
            mm_argtable_set_addr(at_, 3, pa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, 4, R, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        }
        enc_hc(W_.mtp.layer0.attn_hc, R, false);
        if (out_tok_addr == 0) {
            // Move 37: KV-ONLY MTP Prefill Priming! (100% bit-exact mtp_k/mtp_v, skips FA + o_proj + mlp_hc + 256E MoE + final_hc!)
            const FullAttnWeights& fa = W_.mtp.layer0.fa;
            enc_linear(sc_mixed.gpu_addr, fa.qkv_proj.gpu_addr, sc_fa_qkv.gpu_addr, R, 9216, 2048);
            struct { uint32_t R, past_len, max_ctx, L_a; int32_t fork_pos; float theta, eps; int32_t rope_pos_offset; } p{
                R, mtp_pos, slots_[slot_idx].max_ctx, R, 0, Qwen4Config::ROPE_THETA, Qwen4Config::RMS_EPS, 0
            };
            uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
            mm_enc_set_pipeline(ctx_, p_fa_prep);
            mm_argtable_set_addr(at_, 0, sc_fa_qkv.gpu_addr);
            mm_argtable_set_addr(at_, 1, fa.q_norm.gpu_addr);
            mm_argtable_set_addr(at_, 2, fa.k_norm.gpu_addr);
            mm_argtable_set_addr(at_, 3, sc_fa_q.gpu_addr);
            mm_argtable_set_addr(at_, 4, sc_fa_gate.gpu_addr);
            mm_argtable_set_addr(at_, 5, slots_[slot_idx].mtp_k.gpu_addr);
            mm_argtable_set_addr(at_, 6, slots_[slot_idx].mtp_v.gpu_addr);
            mm_argtable_set_addr(at_, 7, pa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, 18, R, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
            return;
        }
        enc_full_attn(W_.mtp.layer0.fa, slots_[slot_idx].mtp_k, slots_[slot_idx].mtp_v, mtp_pos, R, fa_La, fa_fork,
                      slots_[slot_idx].max_ctx, 0, 0);
        enc_hc(W_.mtp.layer0.mlp_hc, R, true);
        enc_moe(W_.mtp.layer0.moe, R);
        enc_hc(W_.mtp.final_hc, R, true);

        if (out_tok_addr != 0 && lm_rows > 0) {
            uint32_t V = std::min(v_draft, use_q4_lm ? Q4_DRAFT_V : Qwen4Config::VOCAB);
            uint64_t x_addr = sc_mixed.gpu_addr + (uint64_t)(R - lm_rows) * 2048ull * 2;
            if (use_q4_lm && (lm_rows == 1u || lm_rows == 2u)) {
                struct { uint32_t R, O, K, flags; } p{lm_rows, V, 2048, 0};
                uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
                mm_enc_set_pipeline(ctx_, (lm_rows == 1u) ? p_gemv_q4_r1 : p_gemv_q4_r2);
                mm_argtable_set_addr(at_, 0, x_addr);
                mm_argtable_set_addr(at_, 1, q4_lm_qs.gpu_addr);
                mm_argtable_set_addr(at_, 2, q4_lm_sm.gpu_addr);
                mm_argtable_set_addr(at_, 3, sc_logits.gpu_addr);
                mm_argtable_set_addr(at_, 4, pa);
                mm_enc_set_argtable(ctx_, at_);
                uint32_t nt = (lm_rows == 1u) ? ((V + 7u) >> 3) : ((V + 3u) >> 2);
                mm_enc_dispatch_tg(ctx_, nt, 1, 1, 64, 1, 1);
                mm_enc_barrier(ctx_);
            } else {
                enc_linear(x_addr, W_.lm_head.gpu_addr, sc_logits.gpu_addr, lm_rows, V, 2048);
            }
            if (sample_temp > 0.0f && samp_u >= 0.0f) {
                struct { uint32_t R, V, off, pad; float inv_t[64], u[64]; } p{
                    lm_rows, V, samp_row_off, 0u, {}, {}
                };
                p.inv_t[0] = 1.0f / sample_temp;
                p.u[0] = samp_u;
                uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
                mm_enc_set_pipeline(ctx_, p_sample_prep_pick);
                mm_argtable_set_addr(at_, 0, sc_logits.gpu_addr);
                mm_argtable_set_addr(at_, 1, sc_samp_ids.gpu_addr);
                mm_argtable_set_addr(at_, 2, sc_samp_logits.gpu_addr);
                mm_argtable_set_addr(at_, 3, sc_samp_cnts.gpu_addr);
                mm_argtable_set_addr(at_, 4, sc_samp_maxv.gpu_addr);
                mm_argtable_set_addr(at_, 5, sc_samp_sumexp.gpu_addr);
                mm_argtable_set_addr(at_, 6, out_tok_addr);
                mm_argtable_set_addr(at_, 7, pa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, lm_rows, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            } else if (sample_temp > 0.0f) {
                struct { uint32_t R, V; float inv_t; } p{lm_rows, V, 1.0f / sample_temp};
                uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
                mm_enc_set_pipeline(ctx_, p_sample_prep);
                mm_argtable_set_addr(at_, 0, sc_logits.gpu_addr);
                mm_argtable_set_addr(at_, 1, sc_samp_ids.gpu_addr);
                mm_argtable_set_addr(at_, 2, sc_samp_logits.gpu_addr);
                mm_argtable_set_addr(at_, 3, sc_samp_cnts.gpu_addr);
                mm_argtable_set_addr(at_, 4, sc_samp_maxv.gpu_addr);
                mm_argtable_set_addr(at_, 5, sc_samp_sumexp.gpu_addr);
                mm_argtable_set_addr(at_, 6, pa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, lm_rows, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            } else if (want_top2) {
                struct { uint32_t R, V; } p{lm_rows, V};
                uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
                mm_enc_set_pipeline(ctx_, p_argmax_top2);
                mm_argtable_set_addr(at_, 0, sc_logits.gpu_addr);
                mm_argtable_set_addr(at_, 1, out_tok_addr);
                mm_argtable_set_addr(at_, 2, sc_argmax_top2.gpu_addr);
                mm_argtable_set_addr(at_, 3, sc_argmax_p1.gpu_addr);
                mm_argtable_set_addr(at_, 4, sc_argmax_p2.gpu_addr);
                mm_argtable_set_addr(at_, 5, pa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, lm_rows, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            } else {
                struct { uint32_t R, V; } p{lm_rows, V};
                uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
                mm_enc_set_pipeline(ctx_, p_argmax);
                mm_argtable_set_addr(at_, 0, sc_logits.gpu_addr);
                mm_argtable_set_addr(at_, 1, out_tok_addr);
                mm_argtable_set_addr(at_, 2, pa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, lm_rows, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }
        }
    }

    // ---- Full Lossless Greedy MTP Generation Loop! ----
    struct MtpStats {
        int tokens = 0;
        int cycles = 0;
        int drafted = 0;
        int accepted = 0;
        double verify_ms = 0.0;
        double mtp_rb_ms = 0.0;
        double total_decode_ms = 0.0;
    };

    std::vector<int32_t> generate_greedy_mtp(const std::vector<int32_t>& prompt, int max_tokens,
                                             int depth = 3, uint32_t v_draft = 98304,
                                             MtpStats* stats_out = nullptr, bool use_q4_lm = true) {
        MtpStats st{};
        std::vector<int32_t> out;
        out.reserve(max_tokens);

        // 1. Prefill prompt + PRIME MTP KV cache on ALL P prompt tokens (shifted by 1 token)!
        seq_.reset();
        int32_t cur_tok = 0;
        size_t n = prompt.size();
        for (size_t off = 0; off < n; off += MAX_CHUNK) {
            uint32_t chunk = (uint32_t)std::min<size_t>(MAX_CHUNK, n - off);
            bool is_last = (off + chunk == n);
            forward_chunk(prompt.data() + off, chunk, is_last ? 1u : 0u, false, &cur_tok, false);
            // sc_h_res currently holds target_h[off .. off + chunk - 1]!
            // Copy into sc_mtp_h_save and prime MTP KV with next tokens [prompt[off+1..], (cur_tok on last)]!
            std::vector<int32_t> mtp_in(chunk);
            for (uint32_t i = 0; i < chunk; ++i) {
                size_t next_idx = off + i + 1;
                mtp_in[i] = (next_idx < n) ? prompt[next_idx] : cur_tok;
            }
            if (!is_last) {
                std::memcpy(sc_mtp_tok.cpu_ptr, mtp_in.data(), chunk * sizeof(int32_t));
                mm_cmd_begin(ctx_);
                mm_enc_begin(ctx_);
                mm_enc_copy_buf(ctx_, sc_h_res.buf, sc_h_res.offset,
                                sc_mtp_h_save.buf, sc_mtp_h_save.offset, chunk * 8192ull * 2);
                mm_enc_barrier(ctx_);
                enc_mtp_forward(sc_mtp_h_save.gpu_addr, sc_mtp_tok.gpu_addr, chunk, seq_.mtp_pos, v_draft, 0);
                mm_enc_end(ctx_);
                mm_cmd_submit_and_wait(ctx_, nullptr);
                seq_.mtp_pos += chunk;
            } else {
                // Save last chunk's sc_h_res -> sc_mtp_h_save so first draft primes the final chunk & drafts!
                mm_cmd_begin(ctx_);
                mm_enc_begin(ctx_);
                mm_enc_copy_buf(ctx_, sc_h_res.buf, sc_h_res.offset,
                                sc_mtp_h_save.buf, sc_mtp_h_save.offset, chunk * 8192ull * 2);
                mm_enc_end(ctx_);
                mm_cmd_submit_and_wait(ctx_, nullptr);
                // Prime first (chunk - 1) tokens of last chunk if chunk > 1, then leave last row at offset 0!
                if (chunk > 1) {
                    std::memcpy(sc_mtp_tok.cpu_ptr, mtp_in.data(), (chunk - 1) * sizeof(int32_t));
                    mm_cmd_begin(ctx_);
                    mm_enc_begin(ctx_);
                    enc_mtp_forward(sc_mtp_h_save.gpu_addr, sc_mtp_tok.gpu_addr, chunk - 1, seq_.mtp_pos, v_draft, 0);
                    mm_enc_copy_buf(ctx_, sc_mtp_h_save.buf, sc_mtp_h_save.offset + (size_t)(chunk - 1) * 8192ull * 2,
                                    sc_mtp_h_save.buf, sc_mtp_h_save.offset, 8192ull * 2);
                    mm_enc_end(ctx_);
                    mm_cmd_submit_and_wait(ctx_, nullptr);
                    seq_.mtp_pos += (chunk - 1);
                }
            }
        }
        out.push_back(cur_tok);
        if (max_tokens <= 1 || cur_tok == (int32_t)Qwen4Config::EOS_ID) {
            if (stats_out) *stats_out = st;
            return out;
        }

        auto td0 = std::chrono::steady_clock::now();

        // Initial d drafts from (sc_mtp_h_save[0], cur_tok) in ONE MTL4CommandBuffer!
        int32_t drafts[8] = {0};
        auto run_rollback_and_draft = [&](bool do_rb, uint32_t keep_m, const int32_t* sync_toks,
                                          uint32_t sync_n, uint32_t sync_mtp_pos, int d_steps) {
            auto tm0 = std::chrono::steady_clock::now();
            std::memcpy(sc_mtp_tok.cpu_ptr, sync_toks, sync_n * sizeof(int32_t));
            mm_cmd_begin(ctx_);
            mm_enc_begin(ctx_);
            if (do_rb) {
                enc_rollback_replay(keep_m);
            }
            // Step 0: sync MTP on (sc_mtp_h_save[0..sync_n-1], sync_toks[0..sync_n-1]) -> drafts[0]
            enc_mtp_forward(sc_mtp_h_save.gpu_addr, sc_mtp_tok.gpu_addr, sync_n,
                            sync_mtp_pos, v_draft, sc_argmax_ids.gpu_addr, use_q4_lm);
            // Steps 1..d_steps-1: autoregressive chain entirely on GPU!
            uint32_t mp = sync_mtp_pos + sync_n;
            for (int k = 1; k < d_steps; ++k) {
                // sc_h_res already holds previous MTP layer output hidden state!
                // Copy prev_h into sc_mtp_h_save[0] so enc_mtp_forward doesn't overwrite its own input sc_h_res!
                mm_enc_copy_buf(ctx_, sc_h_res.buf, sc_h_res.offset + ((k == 1) ? (size_t)(sync_n - 1u) * 8192ull * 2 : 0ull),
                                sc_mtp_h_save.buf, sc_mtp_h_save.offset, 8192ull * 2);
                mm_enc_barrier(ctx_);
                enc_mtp_forward(sc_mtp_h_save.gpu_addr,
                                sc_argmax_ids.gpu_addr + (uint64_t)(k - 1) * sizeof(int32_t),
                                1, mp, v_draft,
                                sc_argmax_ids.gpu_addr + (uint64_t)k * sizeof(int32_t), use_q4_lm);
                mp += 1;
            }
            mm_enc_end(ctx_);
            mm_cmd_submit_and_wait(ctx_, nullptr);
            std::memcpy(drafts, sc_argmax_ids.cpu_ptr, d_steps * sizeof(int32_t));
            auto tm1 = std::chrono::steady_clock::now();
            st.mtp_rb_ms += std::chrono::duration<double, std::milli>(tm1 - tm0).count();
        };

        int d_use = std::min(depth, max_tokens - (int)out.size());
        if (d_use > 0) {
            run_rollback_and_draft(false, 0, &cur_tok, 1, seq_.mtp_pos, d_use);
            seq_.mtp_pos += 1;
        }

        while ((int)out.size() < max_tokens) {
            int rem = max_tokens - (int)out.size();
            int cur_d = std::min(depth, rem);
            if (cur_d <= 0) {
                // Last single token
                int32_t nxt = 0;
                st.verify_ms += forward_chunk(&cur_tok, 1, 1, false, &nxt, false);
                out.push_back(nxt);
                break;
            }

            // Build verify window [cur_tok, drafts[0], ..., drafts[cur_d-1]] (S = cur_d + 1)
            uint32_t S = (uint32_t)(cur_d + 1);
            int32_t win[8];
            win[0] = cur_tok;
            for (int k = 0; k < cur_d; ++k) win[k + 1] = drafts[k];

            uint32_t old_pos = seq_.pos;
            int32_t ver_out[8] = {0};
            st.verify_ms += forward_chunk(win, S, S, true, ver_out, true);
            st.cycles += 1;
            st.drafted += cur_d;

            // Exact greedy verification!
            int acc = 0;
            while (acc < cur_d && ver_out[acc] == drafts[acc]) {
                acc++;
            }
            st.accepted += acc;

            // Emit accepted drafts + 1 bonus token ver_out[acc]!
            int32_t sync_toks[8];
            bool hit_eos = false;
            for (int k = 0; k < acc && (int)out.size() < max_tokens; ++k) {
                out.push_back(drafts[k]);
                sync_toks[k] = drafts[k];
                if (drafts[k] == (int32_t)Qwen4Config::EOS_ID) { hit_eos = true; break; }
            }
            int32_t bonus = ver_out[acc];
            if (!hit_eos && (int)out.size() < max_tokens) {
                out.push_back(bonus);
                sync_toks[acc] = bonus;
                if (bonus == (int32_t)Qwen4Config::EOS_ID) hit_eos = true;
            }
            cur_tok = bonus;
            uint32_t keep_m = (uint32_t)(acc + 1);

            // Zero-copy ping-pong commit on full accept, or zero-blit rollback replay on partial accept!
            bool need_rb = (keep_m < S);
            if (!need_rb) {
                std::swap(seq_.ple_conv, seq_.snap_ple_conv);
                for (int i = 0; i < 30; ++i) {
                    std::swap(seq_.gdn_conv[i], seq_.snap_gdn_conv[i]);
                    std::swap(seq_.gdn_ssm[i], seq_.snap_gdn_ssm[i]);
                }
            } else {
                seq_.pos = old_pos + keep_m;
                // Reconstruct ple_hist for the kept prefix [snap_ple_hist[0], snap_ple_hist[1], win[0..keep_m-1]]
                int32_t full_h[10];
                full_h[0] = seq_.snap_ple_hist[0];
                full_h[1] = seq_.snap_ple_hist[1];
                for (uint32_t j = 0; j < keep_m; ++j) full_h[2 + j] = win[j];
                seq_.ple_hist[0] = full_h[keep_m];
                seq_.ple_hist[1] = full_h[keep_m + 1];
            }

            if (hit_eos || (int)out.size() >= max_tokens) {
                if (need_rb) {
                    mm_cmd_begin(ctx_);
                    mm_enc_begin(ctx_);
                    enc_rollback_replay(keep_m);
                    mm_enc_end(ctx_);
                    mm_cmd_submit_and_wait(ctx_, nullptr);
                }
                break;
            }

            int next_d = std::min(depth, max_tokens - (int)out.size());
            // Sync MTP with sc_mtp_h_save[0..keep_m-1] paired with sync_toks[0..keep_m-1]!
            run_rollback_and_draft(need_rb, keep_m, sync_toks, keep_m, seq_.mtp_pos, next_d);
            seq_.mtp_pos += keep_m;
        }

        auto td1 = std::chrono::steady_clock::now();
        st.tokens = (int)out.size();
        st.total_decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
        if (stats_out) *stats_out = st;
        return out;
    }

    // ---- Move 37: Adaptive 2-Branch MTP Tree (S=5..6) + Zero-Cost 4-Gram Suffix Copy! ----
    // 100.000% mathematically lossless greedy decoding (exact bit-for-bit match with S=1!).
    struct TreeStats {
        int tokens = 0;
        int cycles = 0;
        int suffix_hits = 0;
        int branch_b_wins = 0;
        double verify_ms = 0.0;
        double mtp_rb_ms = 0.0;
        double total_decode_ms = 0.0;
    };

    std::vector<int32_t> generate_greedy_tree(const std::vector<int32_t>& prompt, int max_tokens,
                                              uint32_t v_draft = 65536, bool use_q4_lm = true,
                                              bool enable_suffix = true, TreeStats* stats_out = nullptr) {
        TreeStats st{};
        std::vector<int32_t> out;
        out.reserve(max_tokens);

        // Build 4-gram & 3-gram suffix history table from prompt (and update dynamically as tokens emit!)
        std::vector<int32_t> hist = prompt;
        hist.reserve(prompt.size() + max_tokens);
        std::unordered_map<uint64_t, uint32_t> ng4_map;
        ng4_map.reserve(prompt.size() + max_tokens + 256);
        auto hash4 = [](int32_t a, int32_t b, int32_t c, int32_t d) -> uint64_t {
            uint64_t h = (uint64_t)(uint32_t)a * 0x9E3779B97F4A7C15ull;
            h ^= (uint64_t)(uint32_t)b * 0xBF58476D1CE4E5B9ull;
            h ^= (uint64_t)(uint32_t)c * 0x94D049BB133111EBull;
            h ^= (uint64_t)(uint32_t)d * 0xD6E8FEB86659FD93ull;
            return h;
        };
        auto index_tail = [&](size_t old_sz) {
            if (!enable_suffix) return;
            size_t start = (old_sz >= 4) ? (old_sz - 3) : 0;
            for (size_t i = start; i + 4 <= hist.size(); ++i) {
                ng4_map[hash4(hist[i], hist[i+1], hist[i+2], hist[i+3])] = (uint32_t)(i + 4);
            }
        };
        index_tail(0);

        // 1. Prefill prompt + PRIME MTP KV cache on ALL P prompt tokens!
        seq_.reset();
        int32_t cur_tok = 0;
        size_t n = prompt.size();
        for (size_t off = 0; off < n; off += MAX_CHUNK) {
            uint32_t chunk = (uint32_t)std::min<size_t>(MAX_CHUNK, n - off);
            bool is_last = (off + chunk == n);
            forward_chunk(prompt.data() + off, chunk, is_last ? 1u : 0u, false, &cur_tok, false);
            std::vector<int32_t> mtp_in(chunk);
            for (uint32_t i = 0; i < chunk; ++i) {
                size_t next_idx = off + i + 1;
                mtp_in[i] = (next_idx < n) ? prompt[next_idx] : cur_tok;
            }
            if (!is_last) {
                std::memcpy(sc_mtp_tok.cpu_ptr, mtp_in.data(), chunk * sizeof(int32_t));
                mm_cmd_begin(ctx_);
                mm_enc_begin(ctx_);
                mm_enc_copy_buf(ctx_, sc_h_res.buf, sc_h_res.offset,
                                sc_mtp_h_save.buf, sc_mtp_h_save.offset, chunk * 8192ull * 2);
                mm_enc_barrier(ctx_);
                enc_mtp_forward(sc_mtp_h_save.gpu_addr, sc_mtp_tok.gpu_addr, chunk, seq_.mtp_pos, v_draft, 0, use_q4_lm);
                mm_enc_end(ctx_);
                mm_cmd_submit_and_wait(ctx_, nullptr);
                seq_.mtp_pos += chunk;
            } else {
                mm_cmd_begin(ctx_);
                mm_enc_begin(ctx_);
                mm_enc_copy_buf(ctx_, sc_h_res.buf, sc_h_res.offset,
                                sc_mtp_h_save.buf, sc_mtp_h_save.offset, chunk * 8192ull * 2);
                mm_enc_end(ctx_);
                mm_cmd_submit_and_wait(ctx_, nullptr);
                if (chunk > 1) {
                    std::memcpy(sc_mtp_tok.cpu_ptr, mtp_in.data(), (chunk - 1) * sizeof(int32_t));
                    mm_cmd_begin(ctx_);
                    mm_enc_begin(ctx_);
                    enc_mtp_forward(sc_mtp_h_save.gpu_addr, sc_mtp_tok.gpu_addr, chunk - 1, seq_.mtp_pos, v_draft, 0, use_q4_lm);
                    mm_enc_copy_buf(ctx_, sc_mtp_h_save.buf, sc_mtp_h_save.offset + (size_t)(chunk - 1) * 8192ull * 2,
                                    sc_mtp_h_save.buf, sc_mtp_h_save.offset, 8192ull * 2);
                    mm_enc_end(ctx_);
                    mm_cmd_submit_and_wait(ctx_, nullptr);
                    seq_.mtp_pos += (chunk - 1);
                }
            }
        }
        out.push_back(cur_tok);
        hist.push_back(cur_tok);
        index_tail(hist.size() - 1);
        if (max_tokens <= 1 || cur_tok == (int32_t)Qwen4Config::EOS_ID) {
            if (stats_out) *stats_out = st;
            return out;
        }

        auto td0 = std::chrono::steady_clock::now();

        // Pending MTP sync backlog (allows skipping MTP completely on 4-gram suffix copy hits!)
        std::vector<int32_t> backlog_toks;
        backlog_toks.reserve(64);
        // Copy initial h_res[0] into backlog slot 0
        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        mm_enc_copy_buf(ctx_, sc_mtp_h_save.buf, sc_mtp_h_save.offset,
                        sc_mtp_h_backlog.buf, sc_mtp_h_backlog.offset, 8192ull * 2);
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
        backlog_toks.push_back(cur_tok);

        // Helper: draft next verify window (either 0ms 4-gram suffix copy OR Adaptive 2-Branch MTP Tree!)
        struct DraftPlan {
            int32_t win[8];
            uint32_t S = 1;
            uint32_t L_a = 1;
            int32_t fork_pos = 0;
        };

        auto try_suffix_copy = [&](int rem, DraftPlan& dp) -> bool {
            if (!enable_suffix || hist.size() < 8 || rem < 3 || backlog_toks.size() > 48) return false;
            size_t hsz = hist.size();
            uint64_t k4 = hash4(hist[hsz - 4], hist[hsz - 3], hist[hsz - 2], hist[hsz - 1]);
            auto it = ng4_map.find(k4);
            if (it == ng4_map.end()) return false;
            uint32_t pos = it->second;
            // Ensure match is strictly earlier (not overlapping the current tail!) and has >= 3 continuation tokens
            if (pos + 3 >= hsz) return false;
            int d = std::min(5, std::min(rem, (int)(hsz - 4 - pos)));
            if (d < 3) return false;
            dp.win[0] = cur_tok;
            for (int i = 0; i < d; ++i) dp.win[i + 1] = hist[pos + i];
            dp.S = (uint32_t)(d + 1);
            dp.L_a = dp.S;
            dp.fork_pos = 0;
            st.suffix_hits += 1;
            return true;
        };

        auto rollback_and_draft_tree = [&](bool do_rb, bool used_b, uint32_t old_pos, uint32_t L_a_prev,
                                           int32_t fork_prev, uint32_t b_acc, uint32_t keep_m,
                                           const uint32_t* path, const int32_t* new_sync_toks,
                                           int rem, DraftPlan& dp) {
            auto tm0 = std::chrono::steady_clock::now();

            // 1. Check if we can do a 0ms 4-gram suffix copy (only need rollback + backlog append!)
            bool do_suffix = try_suffix_copy(rem, dp);
            uint32_t bl_old = (uint32_t)backlog_toks.size();
            for (uint32_t i = 0; i < keep_m; ++i) backlog_toks.push_back(new_sync_toks[i]);

            mm_cmd_begin(ctx_);
            mm_enc_begin(ctx_);
            if (do_rb) {
                if (used_b && b_acc > 0) {
                    size_t row_bytes = 2ull * 256ull * 2ull;
                    size_t dst_off = (size_t)(old_pos + fork_prev + 1) * row_bytes;
                    size_t src_off = (size_t)(old_pos + L_a_prev) * row_bytes;
                    for (int fi = 0; fi < 10; ++fi) {
                        mm_enc_copy_buf(ctx_, seq_.fa_k[fi].buf, seq_.fa_k[fi].offset + src_off,
                                        seq_.fa_k[fi].buf, seq_.fa_k[fi].offset + dst_off, b_acc * row_bytes);
                        mm_enc_copy_buf(ctx_, seq_.fa_v[fi].buf, seq_.fa_v[fi].offset + src_off,
                                        seq_.fa_v[fi].buf, seq_.fa_v[fi].offset + dst_off, b_acc * row_bytes);
                    }
                }
                enc_rollback_replay(keep_m, path);
            }
            // Append winning h_res rows [path[0..keep_m-1]] into sc_mtp_h_backlog[bl_old .. bl_old+keep_m-1]
            for (uint32_t i = 0; i < keep_m; ++i) {
                mm_enc_copy_buf(ctx_, sc_mtp_h_save.buf, sc_mtp_h_save.offset + (size_t)path[i] * 8192ull * 2,
                                sc_mtp_h_backlog.buf, sc_mtp_h_backlog.offset + (size_t)(bl_old + i) * 8192ull * 2,
                                8192ull * 2);
            }
            if (do_suffix) {
                mm_enc_end(ctx_);
                mm_cmd_submit_and_wait(ctx_, nullptr);
                auto tm1 = std::chrono::steady_clock::now();
                st.mtp_rb_ms += std::chrono::duration<double, std::milli>(tm1 - tm0).count();
                return;
            }

            // 2. Sync entire backlog in ONE MTP forward -> (a0, b0, p0, pb0)!
            uint32_t sync_n = (uint32_t)backlog_toks.size();
            std::memcpy(sc_mtp_tok.cpu_ptr, backlog_toks.data(), sync_n * sizeof(int32_t));
            mm_enc_barrier(ctx_);
            enc_mtp_forward(sc_mtp_h_backlog.gpu_addr, sc_mtp_tok.gpu_addr, sync_n,
                            seq_.mtp_pos, v_draft, sc_argmax_ids.gpu_addr, use_q4_lm, 1, true);
            // Save step-0 last hidden state into sc_mtp_h_tree[0] for subsequent steps!
            mm_enc_copy_buf(ctx_, sc_h_res.buf, sc_h_res.offset + (size_t)(sync_n - 1u) * 8192ull * 2,
                            sc_mtp_h_tree.buf, sc_mtp_h_tree.offset, 8192ull * 2);
            mm_enc_end(ctx_);
            mm_cmd_submit_and_wait(ctx_, nullptr);
            seq_.mtp_pos += sync_n;
            backlog_toks.clear();

            int32_t a0 = static_cast<int32_t*>(sc_argmax_ids.cpu_ptr)[0];
            int32_t b0 = static_cast<int32_t*>(sc_argmax_top2.cpu_ptr)[0];
            float   p0 = static_cast<float*>(sc_argmax_p1.cpu_ptr)[0];
            float  pb0 = static_cast<float*>(sc_argmax_p2.cpu_ptr)[0];

            if (rem <= 1) {
                dp.win[0] = cur_tok; dp.win[1] = a0; dp.S = 2; dp.L_a = 2; dp.fork_pos = 0;
                auto tm1 = std::chrono::steady_clock::now();
                st.mtp_rb_ms += std::chrono::duration<double, std::milli>(tm1 - tm0).count();
                return;
            }

            uint32_t mp = seq_.mtp_pos;
            if (p0 < 0.72f && pb0 >= 0.12f && rem >= 3) {
                // Policy A: ROOT-FORK TREE [root, a0, a1, a2, b0, b1] (S=6, L_a=4, fork_pos=0)!
                // Step 1: R=2 parallel siblings [a0, b0] -> [a1, b1] in ONE Q4 pass!
                // Step 2: R=1 on a1 -> a2! (ALL in ONE single MTL4CommandBuffer!)
                int32_t sib[2] = {a0, b0};
                std::memcpy(sc_mtp_tok.cpu_ptr, sib, 2 * sizeof(int32_t));
                mm_cmd_begin(ctx_);
                mm_enc_begin(ctx_);
                mm_enc_copy_buf(ctx_, sc_mtp_h_tree.buf, sc_mtp_h_tree.offset,
                                sc_mtp_h_save.buf, sc_mtp_h_save.offset, 8192ull * 2);
                mm_enc_copy_buf(ctx_, sc_mtp_h_tree.buf, sc_mtp_h_tree.offset,
                                sc_mtp_h_save.buf, sc_mtp_h_save.offset + 8192ull * 2, 8192ull * 2);
                mm_enc_barrier(ctx_);
                enc_mtp_forward(sc_mtp_h_save.gpu_addr, sc_mtp_tok.gpu_addr, 2, mp, v_draft,
                                sc_argmax_ids.gpu_addr, use_q4_lm, 2, false, 1, -1);
                // Step 2: continue Branch A from sc_h_res[0] + sc_argmax_ids[0] (a1) -> sc_argmax_ids[2] (a2)
                mm_enc_copy_buf(ctx_, sc_h_res.buf, sc_h_res.offset,
                                sc_mtp_h_save.buf, sc_mtp_h_save.offset, 8192ull * 2);
                mm_enc_barrier(ctx_);
                enc_mtp_forward(sc_mtp_h_save.gpu_addr, sc_argmax_ids.gpu_addr, 1, mp + 1, v_draft,
                                sc_argmax_ids.gpu_addr + 2 * sizeof(int32_t), use_q4_lm, 1, false);
                mm_enc_end(ctx_);
                mm_cmd_submit_and_wait(ctx_, nullptr);

                int32_t a1 = static_cast<int32_t*>(sc_argmax_ids.cpu_ptr)[0];
                int32_t b1 = static_cast<int32_t*>(sc_argmax_ids.cpu_ptr)[1];
                int32_t a2 = static_cast<int32_t*>(sc_argmax_ids.cpu_ptr)[2];
                dp.win[0] = cur_tok; dp.win[1] = a0; dp.win[2] = a1; dp.win[3] = a2;
                dp.win[4] = b0; dp.win[5] = b1;
                dp.S = 6; dp.L_a = 4; dp.fork_pos = 0;
            } else {
                // Policy B: Confident root! Draft a0 -> (a1, b1, p1, pb1)
                static_cast<int32_t*>(sc_mtp_tok.cpu_ptr)[0] = a0;
                mm_cmd_begin(ctx_);
                mm_enc_begin(ctx_);
                enc_mtp_forward(sc_mtp_h_tree.gpu_addr, sc_mtp_tok.gpu_addr, 1, mp, v_draft,
                                sc_argmax_ids.gpu_addr, use_q4_lm, 1, true);
                mm_enc_copy_buf(ctx_, sc_h_res.buf, sc_h_res.offset,
                                sc_mtp_h_tree.buf, sc_mtp_h_tree.offset, 8192ull * 2);
                mm_enc_end(ctx_);
                mm_cmd_submit_and_wait(ctx_, nullptr);

                int32_t a1 = static_cast<int32_t*>(sc_argmax_ids.cpu_ptr)[0];
                int32_t b1 = static_cast<int32_t*>(sc_argmax_top2.cpu_ptr)[0];
                float   p1 = static_cast<float*>(sc_argmax_p1.cpu_ptr)[0];
                float  pb1 = static_cast<float*>(sc_argmax_p2.cpu_ptr)[0];

                if (rem <= 2) {
                    dp.win[0] = cur_tok; dp.win[1] = a0; dp.win[2] = a1;
                    dp.S = 3; dp.L_a = 3; dp.fork_pos = 0;
                } else if (p1 < 0.72f && pb1 >= 0.12f) {
                    // POS-1 FORK TREE [root, a0, a1, a2, b1, b2] (S=6, L_a=4, fork_pos=1)!
                    int32_t sib[2] = {a1, b1};
                    std::memcpy(sc_mtp_tok.cpu_ptr, sib, 2 * sizeof(int32_t));
                    mm_cmd_begin(ctx_);
                    mm_enc_begin(ctx_);
                    mm_enc_copy_buf(ctx_, sc_mtp_h_tree.buf, sc_mtp_h_tree.offset,
                                    sc_mtp_h_save.buf, sc_mtp_h_save.offset, 8192ull * 2);
                    mm_enc_copy_buf(ctx_, sc_mtp_h_tree.buf, sc_mtp_h_tree.offset,
                                    sc_mtp_h_save.buf, sc_mtp_h_save.offset + 8192ull * 2, 8192ull * 2);
                    mm_enc_barrier(ctx_);
                    enc_mtp_forward(sc_mtp_h_save.gpu_addr, sc_mtp_tok.gpu_addr, 2, mp + 1, v_draft,
                                    sc_argmax_ids.gpu_addr, use_q4_lm, 2, false, 1, -1);
                    mm_enc_end(ctx_);
                    mm_cmd_submit_and_wait(ctx_, nullptr);

                    int32_t a2 = static_cast<int32_t*>(sc_argmax_ids.cpu_ptr)[0];
                    int32_t b2 = static_cast<int32_t*>(sc_argmax_ids.cpu_ptr)[1];
                    dp.win[0] = cur_tok; dp.win[1] = a0; dp.win[2] = a1; dp.win[3] = a2;
                    dp.win[4] = b1; dp.win[5] = b2;
                    dp.S = 6; dp.L_a = 4; dp.fork_pos = 1;
                } else {
                    // SUPER CONFIDENT CHAIN: Linear d=4 (if p0*p1 >= 0.65 & rem >= 4) else Linear d=3!
                    bool do_d4 = (p0 * p1 >= 0.60f && rem >= 4);
                    static_cast<int32_t*>(sc_mtp_tok.cpu_ptr)[0] = a1;
                    mm_cmd_begin(ctx_);
                    mm_enc_begin(ctx_);
                    enc_mtp_forward(sc_mtp_h_tree.gpu_addr, sc_mtp_tok.gpu_addr, 1, mp + 1, v_draft,
                                    sc_argmax_ids.gpu_addr, use_q4_lm, 1, false);
                    if (do_d4) {
                        mm_enc_copy_buf(ctx_, sc_h_res.buf, sc_h_res.offset,
                                        sc_mtp_h_save.buf, sc_mtp_h_save.offset, 8192ull * 2);
                        mm_enc_barrier(ctx_);
                        enc_mtp_forward(sc_mtp_h_save.gpu_addr, sc_argmax_ids.gpu_addr, 1, mp + 2, v_draft,
                                        sc_argmax_ids.gpu_addr + sizeof(int32_t), use_q4_lm, 1, false);
                    }
                    mm_enc_end(ctx_);
                    mm_cmd_submit_and_wait(ctx_, nullptr);
                    int32_t a2 = static_cast<int32_t*>(sc_argmax_ids.cpu_ptr)[0];
                    dp.win[0] = cur_tok; dp.win[1] = a0; dp.win[2] = a1; dp.win[3] = a2;
                    if (do_d4) {
                        dp.win[4] = static_cast<int32_t*>(sc_argmax_ids.cpu_ptr)[1];
                        dp.S = 5; dp.L_a = 5; dp.fork_pos = 0;
                    } else {
                        dp.S = 4; dp.L_a = 4; dp.fork_pos = 0;
                    }
                }
            }

            auto tm1 = std::chrono::steady_clock::now();
            st.mtp_rb_ms += std::chrono::duration<double, std::milli>(tm1 - tm0).count();
        };

        // Initial draft plan
        DraftPlan dp{};
        {
            uint32_t dummy_path[1] = {0};
            // Note: backlog already has initial (h_res[0], cur_tok), so pass keep_m=0!
            rollback_and_draft_tree(false, false, 0, 1, 0, 0, 0, dummy_path, nullptr, max_tokens - (int)out.size(), dp);
        }

        while ((int)out.size() < max_tokens) {
            uint32_t old_pos = seq_.pos;
            int32_t ver_out[8] = {0};
            st.verify_ms += forward_chunk(dp.win, dp.S, dp.S, true, ver_out, true, dp.L_a, dp.fork_pos);
            st.cycles += 1;

            // Exact greedy tree verification!
            uint32_t acc_a = 0;
            while (acc_a + 1 < dp.L_a && ver_out[acc_a] == dp.win[acc_a + 1]) {
                acc_a++;
            }

            bool used_b = false;
            uint32_t b_acc = 0;
            uint32_t path[8];
            uint32_t keep_m = 0;
            int32_t bonus = 0;

            if (dp.L_a < dp.S && acc_a == (uint32_t)dp.fork_pos && ver_out[dp.fork_pos] == dp.win[dp.L_a]) {
                // Branch B won!!
                used_b = true;
                st.branch_b_wins += 1;
                b_acc = 1;
                uint32_t b_len = dp.S - dp.L_a;
                while (b_acc < b_len && ver_out[dp.L_a + b_acc - 1] == dp.win[dp.L_a + b_acc]) {
                    b_acc++;
                }
                for (uint32_t j = 0; j <= (uint32_t)dp.fork_pos; ++j) path[keep_m++] = j;
                for (uint32_t j = 0; j < b_acc; ++j) path[keep_m++] = dp.L_a + j;
                bonus = ver_out[dp.L_a + b_acc - 1];
            } else {
                for (uint32_t j = 0; j <= acc_a; ++j) path[keep_m++] = j;
                bonus = ver_out[acc_a];
            }

            // Emit accepted drafts [path[1..keep_m-1]] + bonus!
            int32_t sync_toks[8];
            bool hit_eos = false;
            size_t old_hsz = hist.size();
            for (uint32_t j = 1; j < keep_m && (int)out.size() < max_tokens; ++j) {
                int32_t tk = dp.win[path[j]];
                out.push_back(tk);
                hist.push_back(tk);
                sync_toks[j - 1] = tk;
                if (tk == (int32_t)Qwen4Config::EOS_ID) { hit_eos = true; break; }
            }
            if (!hit_eos && (int)out.size() < max_tokens) {
                out.push_back(bonus);
                hist.push_back(bonus);
                sync_toks[keep_m - 1] = bonus;
                if (bonus == (int32_t)Qwen4Config::EOS_ID) hit_eos = true;
            }
            index_tail(old_hsz);
            cur_tok = bonus;

            bool need_rb = (used_b || keep_m < dp.S);
            if (!need_rb) {
                // Linear 100% accept -> zero-copy ping-pong commit!
                std::swap(seq_.ple_conv, seq_.snap_ple_conv);
                for (int i = 0; i < 30; ++i) {
                    std::swap(seq_.gdn_conv[i], seq_.snap_gdn_conv[i]);
                    std::swap(seq_.gdn_ssm[i], seq_.snap_gdn_ssm[i]);
                }
            } else {
                seq_.pos = old_pos + keep_m;
                int32_t full_h[10];
                full_h[0] = seq_.snap_ple_hist[0];
                full_h[1] = seq_.snap_ple_hist[1];
                for (uint32_t j = 0; j < keep_m; ++j) full_h[2 + j] = dp.win[path[j]];
                seq_.ple_hist[0] = full_h[keep_m];
                seq_.ple_hist[1] = full_h[keep_m + 1];
            }

            if (hit_eos || (int)out.size() >= max_tokens) {
                if (need_rb) {
                    mm_cmd_begin(ctx_);
                    mm_enc_begin(ctx_);
                    if (used_b && b_acc > 0) {
                        size_t row_bytes = 2ull * 256ull * 2ull;
                        size_t dst_off = (size_t)(old_pos + dp.fork_pos + 1) * row_bytes;
                        size_t src_off = (size_t)(old_pos + dp.L_a) * row_bytes;
                        for (int fi = 0; fi < 10; ++fi) {
                            mm_enc_copy_buf(ctx_, seq_.fa_k[fi].buf, seq_.fa_k[fi].offset + src_off,
                                            seq_.fa_k[fi].buf, seq_.fa_k[fi].offset + dst_off, b_acc * row_bytes);
                            mm_enc_copy_buf(ctx_, seq_.fa_v[fi].buf, seq_.fa_v[fi].offset + src_off,
                                            seq_.fa_v[fi].buf, seq_.fa_v[fi].offset + dst_off, b_acc * row_bytes);
                        }
                    }
                    enc_rollback_replay(keep_m, path);
                    mm_enc_end(ctx_);
                    mm_cmd_submit_and_wait(ctx_, nullptr);
                }
                break;
            }

            int rem = max_tokens - (int)out.size();
            uint32_t prev_La = dp.L_a;
            int32_t prev_fork = dp.fork_pos;
            rollback_and_draft_tree(need_rb, used_b, old_pos, prev_La, prev_fork, b_acc,
                                    keep_m, path, sync_toks, rem, dp);
        }

        auto td1 = std::chrono::steady_clock::now();
        st.tokens = (int)out.size();
        st.total_decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
        if (stats_out) *stats_out = st;
        return out;
    }

    // ---- MTP 1-step draft standalone microbench helper ----
    int32_t mtp_draft_step(uint64_t h_res_addr, int32_t input_tok, uint32_t mtp_pos,
                           uint32_t v_draft = 98304, double* out_ms = nullptr, bool use_q4_lm = true) {
        *static_cast<int32_t*>(sc_mtp_tok.cpu_ptr) = input_tok;
        auto t0 = std::chrono::steady_clock::now();
        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        enc_mtp_forward(h_res_addr, sc_mtp_tok.gpu_addr, 1, mtp_pos, v_draft, sc_argmax_ids.gpu_addr, use_q4_lm);
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
        auto t1 = std::chrono::steady_clock::now();
        if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return *static_cast<int32_t*>(sc_argmax_ids.cpu_ptr);
    }

    // ---- Full Prefill helper (chunks of MAX_CHUNK = 512) ----
    int32_t prefill(const std::vector<int32_t>& prompt, double* out_ms = nullptr) {
        seq_.reset();
        double tot_ms = 0.0;
        int32_t first_tok = 0;
        size_t n = prompt.size();
        for (size_t off = 0; off < n; off += MAX_CHUNK) {
            uint32_t chunk = (uint32_t)std::min<size_t>(MAX_CHUNK, n - off);
            bool is_last = (off + chunk == n);
            tot_ms += forward_chunk(prompt.data() + off, chunk, is_last ? 1u : 0u, is_last, &first_tok, false);
        }
        if (out_ms) *out_ms = tot_ms;
        return first_tok;
    }

    // ---- Component Profiler for S tokens ----
    void profile_components(uint32_t S) {
        auto bench = [&](auto fn, int iters = 10) -> double {
            for (int w = 0; w < 2; ++w) {
                mm_cmd_begin(ctx_); mm_enc_begin(ctx_); fn(); mm_enc_end(ctx_); mm_cmd_submit_and_wait(ctx_, nullptr);
            }
            std::vector<double> t;
            for (int i = 0; i < iters; ++i) {
                auto t0 = std::chrono::steady_clock::now();
                mm_cmd_begin(ctx_); mm_enc_begin(ctx_); fn(); mm_enc_end(ctx_); mm_cmd_submit_and_wait(ctx_, nullptr);
                auto t1 = std::chrono::steady_clock::now();
                t.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            }
            std::sort(t.begin(), t.end());
            return t[iters / 2];
        };

        double ms_hc = bench([&]() {
            for (uint32_t l = 0; l < 40; ++l) {
                enc_hc(W_.layers[l].attn_hc, S, l > 0);
                enc_hc(W_.layers[l].mlp_hc, S, true);
            }
            enc_hc(W_.final_hc, S, true);
        });
        double ms_gdn_in = bench([&]() {
            for (uint32_t l = 0; l < 40; ++l) if (!W_.layers[l].is_full)
                enc_linear(sc_mixed.gpu_addr, W_.layers[l].gdn.in_proj_all.gpu_addr, sc_qkvzba.gpu_addr, S, 12352, 2048);
        });
        double ms_gdn_core = bench([&]() {
            for (uint32_t l = 0; l < 40; ++l) if (!W_.layers[l].is_full) {
                const auto& g = W_.layers[l].gdn; int sl = gdn_slot_[l];
                struct { uint32_t R, C, stride, L_a, fork_pos, use_map, row_map[8]; } pc{S, 8192, 12352, S, 0, 0, {0,1,2,3,4,5,6,7}};
                uint64_t pac = mm_push_constants(ctx_, &pc, sizeof(pc));
                mm_enc_set_pipeline(ctx_, p_gdn_conv);
                mm_argtable_set_addr(at_, 0, sc_qkvzba.gpu_addr);
                mm_argtable_set_addr(at_, 1, seq_.gdn_conv[sl].gpu_addr);
                mm_argtable_set_addr(at_, 2, seq_.snap_gdn_conv[sl].gpu_addr);
                mm_argtable_set_addr(at_, 3, g.conv_w.gpu_addr);
                mm_argtable_set_addr(at_, 4, sc_gdn_q.gpu_addr);
                mm_argtable_set_addr(at_, 5, sc_gdn_k.gpu_addr);
                mm_argtable_set_addr(at_, 6, sc_gdn_v.gpu_addr);
                mm_argtable_set_addr(at_, 7, pac);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, 64, 1, 1, 128, 1, 1);
                mm_enc_barrier(ctx_);
                struct { uint32_t R, stride, L_a, fork_pos, use_map, row_map[8]; } pr{S, 12352, S, 0, 0, {0,1,2,3,4,5,6,7}};
                uint64_t par = mm_push_constants(ctx_, &pr, sizeof(pr));
                mm_enc_set_pipeline(ctx_, p_gdn_gb);
                mm_argtable_set_addr(at_, 0, sc_qkvzba.gpu_addr); mm_argtable_set_addr(at_, 1, g.A_log.gpu_addr);
                mm_argtable_set_addr(at_, 2, g.dt_bias.gpu_addr); mm_argtable_set_addr(at_, 3, sc_gdn_gb.gpu_addr);
                mm_argtable_set_addr(at_, 4, par);
                mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, S, 1, 1, 32, 1, 1); mm_enc_barrier(ctx_);
                mm_enc_set_pipeline(ctx_, p_gdn_rec);
                mm_argtable_set_addr(at_, 0, sc_gdn_q.gpu_addr);
                mm_argtable_set_addr(at_, 1, sc_gdn_k.gpu_addr);
                mm_argtable_set_addr(at_, 2, sc_gdn_v.gpu_addr);
                mm_argtable_set_addr(at_, 3, sc_gdn_gb.gpu_addr);
                mm_argtable_set_addr(at_, 4, seq_.gdn_ssm[sl].gpu_addr);
                mm_argtable_set_addr(at_, 5, seq_.snap_gdn_ssm[sl].gpu_addr);
                mm_argtable_set_addr(at_, 6, sc_gdn_y.gpu_addr);
                mm_argtable_set_addr(at_, 7, par);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, 32, 32, 1, 128, 1, 1);
                mm_enc_barrier(ctx_);
                struct { uint32_t R, stride; float eps; } pn{S, 12352, Qwen4Config::RMS_EPS};
                uint64_t pan = mm_push_constants(ctx_, &pn, sizeof(pn));
                mm_enc_set_pipeline(ctx_, p_gdn_ng);
                mm_argtable_set_addr(at_, 0, sc_gdn_y.gpu_addr);
                mm_argtable_set_addr(at_, 1, sc_qkvzba.gpu_addr);
                mm_argtable_set_addr(at_, 2, g.norm_w.gpu_addr);
                mm_argtable_set_addr(at_, 3, sc_gdn_gated.gpu_addr);
                mm_argtable_set_addr(at_, 4, pan);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, 32, S, 1, 128, 1, 1);
                mm_enc_barrier(ctx_);
            }
        });
        double ms_gdn_out = bench([&]() {
            for (uint32_t l = 0; l < 40; ++l) if (!W_.layers[l].is_full)
                enc_linear(sc_gdn_gated.gpu_addr, W_.layers[l].gdn.out_proj.gpu_addr, sc_branch.gpu_addr, S, 2048, 4096);
        });
        double ms_fa = bench([&]() {
            for (uint32_t l = 0; l < 40; ++l) if (W_.layers[l].is_full) {
                int fs = fa_slot_[l];
                enc_full_attn(W_.layers[l].fa, seq_.fa_k[fs], seq_.fa_v[fs], 256, S);
            }
        });
        double ms_moe_pre = bench([&]() {
            for (uint32_t l = 0; l < 40; ++l)
                enc_linear(sc_mixed.gpu_addr, W_.layers[l].moe.prelude.gpu_addr, sc_moe_pre.gpu_addr, S, 1284, 2048);
        });
        double ms_moe_up = bench([&]() {
            for (uint32_t l = 0; l < 40; ++l) {
                struct { uint32_t R, K, N, topk; } p{S, 2048, 512, 8};
                uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
                mm_enc_set_pipeline(ctx_, p_moe_up);
                mm_argtable_set_addr(at_, 0, sc_mixed.gpu_addr);
                mm_argtable_set_addr(at_, 1, W_.layers[l].moe.gate_up_proj.gpu_addr);
                mm_argtable_set_addr(at_, 2, sc_moe_idx.gpu_addr);
                mm_argtable_set_addr(at_, 3, sc_moe_act.gpu_addr);
                mm_argtable_set_addr(at_, 4, pa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, S * 8u * 128u, 1, 1, 64, 1, 1);
                mm_enc_barrier(ctx_);
            }
        });
        double ms_moe_dn = bench([&]() {
            for (uint32_t l = 0; l < 40; ++l) {
                struct { uint32_t R, H, N, topk; } p{S, 2048, 512, 8};
                uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
                mm_enc_set_pipeline(ctx_, p_moe_dn);
                mm_argtable_set_addr(at_, 0, sc_moe_act.gpu_addr);
                mm_argtable_set_addr(at_, 1, W_.layers[l].moe.down_proj.gpu_addr);
                mm_argtable_set_addr(at_, 2, sc_moe_idx.gpu_addr);
                mm_argtable_set_addr(at_, 3, sc_moe_sc.gpu_addr);
                mm_argtable_set_addr(at_, 4, sc_moe_sh_act.gpu_addr);
                mm_argtable_set_addr(at_, 5, W_.layers[l].moe.sh_down_proj.gpu_addr);
                mm_argtable_set_addr(at_, 6, sc_moe_sh_gate.gpu_addr);
                mm_argtable_set_addr(at_, 7, sc_branch.gpu_addr);
                mm_argtable_set_addr(at_, 8, pa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, S * 512u, 1, 1, 64, 1, 1);
                mm_enc_barrier(ctx_);
            }
        });
        double ms_lm = bench([&]() {
            enc_linear(sc_mixed.gpu_addr, W_.lm_head.gpu_addr, sc_logits.gpu_addr, S, Qwen4Config::VOCAB, 2048);
        });
        double ms_rb = bench([&]() { enc_rollback_replay(2); });
        double ms_ple = bench([&]() { enc_ple(S, true); });
        double sum = ms_hc + ms_gdn_in + ms_gdn_core + ms_gdn_out + ms_fa + ms_moe_pre + ms_moe_up + ms_moe_dn + ms_lm + ms_ple;
        printf("\n=== Component Breakdown (S=%u) ===\n", S);
        printf("  81x HC:        %5.2f ms (686 MB -> %5.0f GB/s)\n", ms_hc, 0.686 / (ms_hc * 1e-3));
        printf("  30x GDN in:    %5.2f ms (1518 MB -> %5.0f GB/s)\n", ms_gdn_in, 1.518 / (ms_gdn_in * 1e-3));
        printf("  30x GDN core:  %5.2f ms (252 MB state R+W)\n", ms_gdn_core);
        printf("  30x GDN out:   %5.2f ms (503 MB -> %5.0f GB/s)\n", ms_gdn_out, 0.503 / (ms_gdn_out * 1e-3));
        printf("  10x FullAttn:  %5.2f ms (571 MB)\n", ms_fa);
        printf("  40x MoE pre:   %5.2f ms (421 MB -> %5.0f GB/s)\n", ms_moe_pre, 0.421 / (ms_moe_pre * 1e-3));
        printf("  40x MoE up:    %5.2f ms (<=%4.0f MB)\n", ms_moe_up, S * 1342.0);
        printf("  40x MoE dn+sh: %5.2f ms (<=%4.0f MB)\n", ms_moe_dn, S * 671.0 + 84.0);
        printf("  1x  PLE:       %5.2f ms\n", ms_ple);
        printf("  lm_head(248K): %5.2f ms (1017 MB -> %5.0f GB/s)\n", ms_lm, 1.017 / (ms_lm * 1e-3));
        printf("  SUM(isolated): %5.2f ms | Rollback(keep=2): %.2f ms\n", sum, ms_rb);
    }

    void profile_prefill(uint32_t R, uint32_t past_len = 0) {
        auto bench = [&](auto fn, int iters = 3) -> double {
            mm_cmd_begin(ctx_); mm_enc_begin(ctx_); fn(); mm_enc_end(ctx_); mm_cmd_submit_and_wait(ctx_, nullptr);
            double best = 1e9;
            for (int i = 0; i < iters; ++i) {
                auto t0 = std::chrono::steady_clock::now();
                mm_cmd_begin(ctx_); mm_enc_begin(ctx_); fn(); mm_enc_end(ctx_); mm_cmd_submit_and_wait(ctx_, nullptr);
                auto t1 = std::chrono::steady_clock::now();
                best = std::min(best, std::chrono::duration<double, std::milli>(t1 - t0).count());
            }
            return best;
        };
        double ms_hc = bench([&]() {
            for (uint32_t l = 0; l < 40; ++l) { enc_hc(W_.layers[l].attn_hc, R, l > 0); enc_hc(W_.layers[l].mlp_hc, R, true); }
            enc_hc(W_.final_hc, R, true);
        });
        double ms_gdn_lin = bench([&]() {
            for (uint32_t l = 0; l < 40; ++l) if (!W_.layers[l].is_full) {
                enc_linear(sc_mixed.gpu_addr, W_.layers[l].gdn.in_proj_all.gpu_addr, sc_qkvzba.gpu_addr, R, 12352, 2048);
                enc_linear(sc_gdn_gated.gpu_addr, W_.layers[l].gdn.out_proj.gpu_addr, sc_branch.gpu_addr, R, 2048, 4096);
            }
        });
        double ms_gdn_rec = bench([&]() {
            for (uint32_t l = 0; l < 40; ++l) if (!W_.layers[l].is_full) {
                const auto& g = W_.layers[l].gdn; int sl = gdn_slot_[l];
                struct { uint32_t R, C, stride, L_a, fork_pos, use_map, row_map[8], chk_r; } pc{R, 8192, 12352, R, 0, 0, {0,1,2,3,4,5,6,7}, 0u};
                uint64_t pac = mm_push_constants(ctx_, &pc, sizeof(pc));
                mm_enc_set_pipeline(ctx_, p_gdn_conv_pf);
                mm_argtable_set_addr(at_, 0, sc_qkvzba.gpu_addr); mm_argtable_set_addr(at_, 1, seq_.gdn_conv[sl].gpu_addr);
                mm_argtable_set_addr(at_, 2, seq_.snap_gdn_conv[sl].gpu_addr); mm_argtable_set_addr(at_, 3, g.conv_w.gpu_addr);
                mm_argtable_set_addr(at_, 4, sc_gdn_q.gpu_addr); mm_argtable_set_addr(at_, 5, sc_gdn_k.gpu_addr);
                mm_argtable_set_addr(at_, 6, sc_gdn_v.gpu_addr); mm_argtable_set_addr(at_, 7, pac);
                mm_argtable_set_addr(at_, 8, seq_.snap_gdn_conv[sl].gpu_addr);
                mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, 64, (R + 15u) >> 4, 1, 128, 1, 1); mm_enc_barrier(ctx_);
                struct { uint32_t R, stride, L_a, fork_pos, use_map, row_map[8], chk_r; } pr{R, 12352, R, 0, 0, {0,1,2,3,4,5,6,7}, 0u};
                uint64_t par = mm_push_constants(ctx_, &pr, sizeof(pr));
                mm_enc_set_pipeline(ctx_, p_gdn_gb);
                mm_argtable_set_addr(at_, 0, sc_qkvzba.gpu_addr); mm_argtable_set_addr(at_, 1, g.A_log.gpu_addr);
                mm_argtable_set_addr(at_, 2, g.dt_bias.gpu_addr); mm_argtable_set_addr(at_, 3, sc_gdn_gb.gpu_addr);
                mm_argtable_set_addr(at_, 4, par);
                mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, R, 1, 1, 32, 1, 1); mm_enc_barrier(ctx_);
                mm_enc_set_pipeline(ctx_, p_gdn_rec_2dv);
                mm_argtable_set_addr(at_, 0, sc_gdn_q.gpu_addr); mm_argtable_set_addr(at_, 1, sc_gdn_k.gpu_addr);
                mm_argtable_set_addr(at_, 2, sc_gdn_v.gpu_addr); mm_argtable_set_addr(at_, 3, sc_gdn_gb.gpu_addr);
                mm_argtable_set_addr(at_, 4, seq_.gdn_ssm[sl].gpu_addr); mm_argtable_set_addr(at_, 5, seq_.gdn_ssm[sl].gpu_addr);
                mm_argtable_set_addr(at_, 6, sc_gdn_y.gpu_addr); mm_argtable_set_addr(at_, 7, par);
                mm_argtable_set_addr(at_, 8, seq_.snap_gdn_ssm[sl].gpu_addr);
                mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, 32, 16, 1, 128, 1, 1); mm_enc_barrier(ctx_);
            }
        });
        double ms_fa = bench([&]() {
            for (uint32_t l = 0; l < 40; ++l) if (W_.layers[l].is_full) {
                int fs = fa_slot_[l];
                enc_full_attn(W_.layers[l].fa, seq_.fa_k[fs], seq_.fa_v[fs], past_len, R);
            }
        });
        double ms_moe = bench([&]() {
            for (uint32_t l = 0; l < 40; ++l) enc_moe(W_.layers[l].moe, R);
        });
        printf("\n=== Prefill Breakdown (R=%u, past_len=%u) ===\n", R, past_len);
        printf("  81x HC:       %6.1f ms\n", ms_hc);
        printf("  30x GDN lin:  %6.1f ms\n", ms_gdn_lin);
        printf("  30x GDN rec:  %6.1f ms\n", ms_gdn_rec);
        printf("  10x FullAttn: %6.1f ms\n", ms_fa);
        printf("  40x MoE NAX:  %6.1f ms\n", ms_moe);
        printf("  SUM:          %6.1f ms -> %.1f tok/s\n",
               ms_hc+ms_gdn_lin+ms_gdn_rec+ms_fa+ms_moe, R / ((ms_hc+ms_gdn_lin+ms_gdn_rec+ms_fa+ms_moe)*1e-3));
    }

    // =========================================================================
    // PRODUCTION FEATURES:
    //  1. Exact 64-Token Block Prefix Cache (target + MTP KV/GDN/PLE snapshots!)
    //  2. Exact Lossless Stochastic Sampling (T>0, top_k, top_p) + Rejection Sampling
    //  3. Multi-Slot c4 Concurrent Batching (4 slots in 1 MTL4CommandBuffer -> ~320 tok/s!)
    // =========================================================================

    static float bf16_to_f32(uint16_t b) {
        uint32_t u = (uint32_t)b << 16;
        float f;
        std::memcpy(&f, &u, sizeof(f));
        return f;
    }

    static double rng_uniform(uint64_t& s) {
        // xorshift64*
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        uint64_t r = s * 0x2545F4914F6CDD1Dull;
        return (double)(r >> 11) * (1.0 / 9007199254740992.0);
    }

    struct DistEntry {
        int32_t id;
        float prob;
    };
    struct DistBuf {
        DistEntry data[128];
        uint32_t sz = 0;
        float prob_of(int32_t tok) const {
            for (uint32_t i = 0; i < sz; ++i) if (data[i].id == tok) return data[i].prob;
            return 0.0f;
        }
    };
    void build_filtered_dist_buf(uint32_t r, float temp, int top_k, float top_p, DistBuf& out) const {
        const int32_t* ids = static_cast<const int32_t*>(sc_samp_ids.cpu_ptr) + r * 128u;
        const float* lgs   = static_cast<const float*>(sc_samp_logits.cpu_ptr) + r * 128u;
        uint32_t cnt       = static_cast<const uint32_t*>(sc_samp_cnts.cpu_ptr)[r];
        float max_v        = static_cast<const float*>(sc_samp_maxv.cpu_ptr)[r];
        float sum_e        = static_cast<const float*>(sc_samp_sumexp.cpu_ptr)[r];
        if (cnt == 0 || sum_e <= 0.0f) { out.data[0] = {0, 1.0f}; out.sz = 1; return; }
        if (cnt > 128u) cnt = 128u;
        float inv_t = 1.0f / temp;
        float inv_se = 1.0f / sum_e;
        for (uint32_t i = 0; i < cnt; ++i) {
            out.data[i] = {ids[i], std::exp((lgs[i] - max_v) * inv_t) * inv_se};
        }
        out.sz = cnt;
        std::sort(out.data, out.data + out.sz, [](const DistEntry& a, const DistEntry& b) {
            return (a.prob != b.prob) ? (a.prob > b.prob) : (a.id < b.id);
        });
        if (top_k > 0 && (int)out.sz > top_k) out.sz = (uint32_t)top_k;
        if (top_p > 0.0f && top_p < 1.0f && out.sz > 1u) {
            float cum = 0.0f;
            uint32_t keep = 0;
            for (uint32_t i = 0; i < out.sz; ++i) {
                cum += out.data[i].prob;
                keep = i + 1u;
                if (cum >= top_p) break;
            }
            out.sz = keep;
        }
        float norm = 0.0f;
        for (uint32_t i = 0; i < out.sz; ++i) norm += out.data[i].prob;
        if (norm > 0.0f) {
            float inv = 1.0f / norm;
            for (uint32_t i = 0; i < out.sz; ++i) out.data[i].prob *= inv;
        }
    }
    void build_cand_dist_buf(uint32_t r, float temp, DistBuf& out) const {
        const int32_t* ids = static_cast<const int32_t*>(sc_samp_ids.cpu_ptr) + r * 128u;
        const float* lgs   = static_cast<const float*>(sc_samp_logits.cpu_ptr) + r * 128u;
        uint32_t cnt       = static_cast<const uint32_t*>(sc_samp_cnts.cpu_ptr)[r];
        float max_v        = static_cast<const float*>(sc_samp_maxv.cpu_ptr)[r];
        if (cnt == 0) { out.data[0] = {0, 1.0f}; out.sz = 1; return; }
        if (temp <= 0.0f) { out.data[0] = {ids[0], 1.0f}; out.sz = 1; return; }
        if (cnt > 128u) cnt = 128u;
        float inv_t = 1.0f / temp;
        float w_sum = 0.0f;
        for (uint32_t i = 0; i < cnt; ++i) {
            float w = std::exp((lgs[i] - max_v) * inv_t);
            out.data[i] = {ids[i], w};
            w_sum += w;
        }
        out.sz = cnt;
        if (w_sum > 0.0f) {
            float inv = 1.0f / w_sum;
            for (uint32_t i = 0; i < out.sz; ++i) out.data[i].prob *= inv;
        }
    }
    static int32_t sample_dist_buf(const DistBuf& d, uint64_t& rng) {
        if (d.sz == 0) return 0;
        double u = rng_uniform(rng);
        double cum = 0.0;
        for (uint32_t i = 0; i < d.sz; ++i) {
            cum += d.data[i].prob;
            if (u < cum) return d.data[i].id;
        }
        return d.data[d.sz - 1u].id;
    }
    static int32_t sample_residual_buf(const DistBuf& p_tgt, const DistBuf& q_dft, uint64_t& rng) {
        DistBuf res;
        float tot = 0.0f;
        for (uint32_t i = 0; i < p_tgt.sz; ++i) {
            float q = q_dft.prob_of(p_tgt.data[i].id);
            float diff = std::max(0.0f, p_tgt.data[i].prob - q);
            if (diff > 0.0f) { res.data[res.sz++] = {p_tgt.data[i].id, diff}; tot += diff; }
        }
        if (tot <= 0.0f) return sample_dist_buf(p_tgt, rng);
        float inv = 1.0f / tot;
        for (uint32_t i = 0; i < res.sz; ++i) res.data[i].prob *= inv;
        return sample_dist_buf(res, rng);
    }

    // Build filtered (top_k, top_p) probability distribution from GPU sample_prep_bf16 row `r`
    std::vector<DistEntry> build_filtered_dist(uint32_t r, float temp, int top_k, float top_p) const {
        const int32_t* ids = static_cast<const int32_t*>(sc_samp_ids.cpu_ptr) + r * 128u;
        const float* lgs   = static_cast<const float*>(sc_samp_logits.cpu_ptr) + r * 128u;
        uint32_t cnt       = static_cast<const uint32_t*>(sc_samp_cnts.cpu_ptr)[r];
        float max_v        = static_cast<const float*>(sc_samp_maxv.cpu_ptr)[r];
        float sum_e        = static_cast<const float*>(sc_samp_sumexp.cpu_ptr)[r];
        if (cnt == 0 || sum_e <= 0.0f) return {{0, 1.0f}};

        float inv_t = 1.0f / temp;
        std::vector<DistEntry> d;
        d.reserve(cnt);
        for (uint32_t i = 0; i < cnt; ++i) {
            float p = std::exp((lgs[i] - max_v) * inv_t) / sum_e;
            d.push_back({ids[i], p});
        }
        std::sort(d.begin(), d.end(), [](const DistEntry& a, const DistEntry& b) {
            return (a.prob != b.prob) ? (a.prob > b.prob) : (a.id < b.id);
        });
        if (top_k > 0 && (int)d.size() > top_k) d.resize((size_t)top_k);
        if (top_p > 0.0f && top_p < 1.0f && d.size() > 1) {
            float cum = 0.0f;
            size_t keep = 0;
            for (size_t i = 0; i < d.size(); ++i) {
                cum += d[i].prob;
                keep = i + 1;
                if (cum >= top_p) break;
            }
            d.resize(keep);
        }
        float norm = 0.0f;
        for (auto& e : d) norm += e.prob;
        if (norm > 0.0f) {
            float inv = 1.0f / norm;
            for (auto& e : d) e.prob *= inv;
        }
        return d;
    }

    // Build EXACT GPU-matched candidate distribution q(x) from sample_prep_pick_bf16 row `r` (100% lossless Leviathan-Chen!)
    std::vector<DistEntry> build_cand_dist(uint32_t r, float temp) const {
        const int32_t* ids = static_cast<const int32_t*>(sc_samp_ids.cpu_ptr) + r * 128u;
        const float* lgs   = static_cast<const float*>(sc_samp_logits.cpu_ptr) + r * 128u;
        uint32_t cnt       = static_cast<const uint32_t*>(sc_samp_cnts.cpu_ptr)[r];
        float max_v        = static_cast<const float*>(sc_samp_maxv.cpu_ptr)[r];
        if (cnt == 0) return {{0, 1.0f}};
        if (temp <= 0.0f) return {{ids[0], 1.0f}};
        float inv_t = 1.0f / temp;
        std::vector<DistEntry> d;
        d.reserve(cnt);
        float w_sum = 0.0f;
        for (uint32_t i = 0; i < cnt; ++i) {
            float w = std::exp((lgs[i] - max_v) * inv_t);
            d.push_back({ids[i], w});
            w_sum += w;
        }
        if (w_sum > 0.0f) {
            float inv = 1.0f / w_sum;
            for (auto& e : d) e.prob *= inv;
        }
        return d;
    }

    static int32_t sample_dist(const std::vector<DistEntry>& d, uint64_t& rng, float* out_prob = nullptr) {
        if (d.empty()) { if (out_prob) *out_prob = 1.0f; return 0; }
        double u = rng_uniform(rng);
        double cum = 0.0;
        for (const auto& e : d) {
            cum += e.prob;
            if (u < cum) {
                if (out_prob) *out_prob = e.prob;
                return e.id;
            }
        }
        if (out_prob) *out_prob = d.back().prob;
        return d.back().id;
    }

    static float dist_prob_of(const std::vector<DistEntry>& d, int32_t tok) {
        for (const auto& e : d) if (e.id == tok) return e.prob;
        return 0.0f;
    }

    static int32_t sample_residual(const std::vector<DistEntry>& p_tgt, const std::vector<DistEntry>& q_dft,
                                   uint64_t& rng) {
        std::vector<DistEntry> res;
        res.reserve(p_tgt.size());
        float tot = 0.0f;
        for (const auto& e : p_tgt) {
            float q = dist_prob_of(q_dft, e.id);
            float diff = std::max(0.0f, e.prob - q);
            if (diff > 0.0f) { res.push_back({e.id, diff}); tot += diff; }
        }
        if (tot <= 0.0f) return sample_dist(p_tgt, rng);
        float inv = 1.0f / tot;
        for (auto& e : res) e.prob *= inv;
        return sample_dist(res, rng);
    }

    // ---- Prefix Cache (exact 64-token aligned target + MTP snapshots!) ----
    int find_exact_prefix_snapshot(const std::vector<int32_t>& prompt, bool need_mtp) {
        for (size_t i = 0; i < prefix_cache_.size(); ++i) {
            const auto& s = prefix_cache_[i];
            if (!s.has_exact) continue;
            if (need_mtp && !s.has_mtp) continue;
            if (s.tokens.size() == prompt.size() &&
                std::memcmp(s.tokens.data(), prompt.data(), prompt.size() * sizeof(int32_t)) == 0) {
                prefix_cache_[i].lru_tick = ++prefix_lru_;
                return (int)i;
            }
        }
        return -1;
    }

    int find_prefix_snapshot(const std::vector<int32_t>& prompt, bool need_mtp) {
        int best_idx = -1;
        size_t best_len = 0;
        for (size_t i = 0; i < prefix_cache_.size(); ++i) {
            const auto& s = prefix_cache_[i];
            if (need_mtp && !s.has_mtp) continue;
            if (s.tokens.size() < prompt.size() && s.tokens.size() > best_len) {
                if (std::memcmp(s.tokens.data(), prompt.data(), s.tokens.size() * sizeof(int32_t)) == 0) {
                    best_len = s.tokens.size();
                    best_idx = (int)i;
                }
            }
        }
        if (best_idx >= 0) prefix_cache_[best_idx].lru_tick = ++prefix_lru_;
        return best_idx;
    }

    void save_exact_prefix_snapshot(int slot_idx, const int32_t* toks, uint32_t len,
                                    int32_t first_tok, const void* h_last_ptr) {
        if (len < 256 || len > PREFIX_SNAP_MAX_TOKS) return;
        const SequenceState& sq = slots_[slot_idx];
        if (sq.pos != len || sq.rope_pos_offset != 0) return;
        PrefixSnapshot* target = nullptr;
        for (auto& s : prefix_cache_) {
            if (s.tokens.size() == len && std::memcmp(s.tokens.data(), toks, len * sizeof(int32_t)) == 0) {
                if (s.has_exact) { s.lru_tick = ++prefix_lru_; return; }
                target = &s;
                break;
            }
        }
        if (!target) {
            if (prefix_cache_.size() >= MAX_PREFIX_SNAPS) {
                target = &(*std::min_element(prefix_cache_.begin(), prefix_cache_.end(),
                                             [](const PrefixSnapshot& a, const PrefixSnapshot& b) { return a.lru_tick < b.lru_tick; }));
            } else {
                prefix_cache_.emplace_back();
                target = &prefix_cache_.back();
            }
        }
        alloc_prefix_slot_gpu(*target, std::min(global_max_ctx_, PREFIX_SNAP_MAX_TOKS));
        PrefixSnapshot& snap = *target;
        snap.tokens.assign(toks, toks + len);
        snap.pos = sq.pos;
        snap.mtp_pos = 0u;
        snap.has_mtp = false;
        snap.has_exact = true;
        snap.first_tok_greedy = first_tok;
        snap.ple_hist[0] = sq.ple_hist[0];
        snap.ple_hist[1] = sq.ple_hist[1];
        snap.lru_tick = ++prefix_lru_;
        snap.h_res_last.resize(8192ull * 2ull);
        if (h_last_ptr) std::memcpy(snap.h_res_last.data(), h_last_ptr, 8192ull * 2ull);
        size_t kv_bytes = (size_t)sq.pos * 2ull * 256ull * 2ull;
        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        for (int i = 0; i < 10; ++i) {
            mm_enc_copy_buf(ctx_, sq.fa_k[i].buf, sq.fa_k[i].offset, snap.fa_k[i].buf, snap.fa_k[i].offset, kv_bytes);
            mm_enc_copy_buf(ctx_, sq.fa_v[i].buf, sq.fa_v[i].offset, snap.fa_v[i].buf, snap.fa_v[i].offset, kv_bytes);
        }
        for (int i = 0; i < 30; ++i) {
            mm_enc_copy_buf(ctx_, sq.gdn_conv[i].buf, sq.gdn_conv[i].offset, snap.gdn_conv[i].buf, snap.gdn_conv[i].offset, sq.gdn_conv[i].size);
            mm_enc_copy_buf(ctx_, sq.gdn_ssm[i].buf, sq.gdn_ssm[i].offset, snap.gdn_ssm[i].buf, snap.gdn_ssm[i].offset, sq.gdn_ssm[i].size);
        }
        mm_enc_copy_buf(ctx_, sq.ple_conv.buf, sq.ple_conv.offset, snap.ple_conv.buf, snap.ple_conv.offset, sq.ple_conv.size);
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
    }

    void alloc_prefix_slot_gpu(PrefixSnapshot& snap, uint32_t ctx_len) {
        if (snap.gpu_allocated) return;
        if (!p_arena_) {
            p_arena_ = std::make_unique<MetalArena>(ctx_, 1ull << 30, 0, false, false);
        }
        size_t kv_bytes = (size_t)ctx_len * 2ull * 256ull * 2ull;
        size_t mtp_kv_bytes = 2048ull * 2ull * 256ull * 2ull;
        for (int i = 0; i < 10; ++i) {
            snap.fa_k[i] = p_arena_->alloc(kv_bytes);
            snap.fa_v[i] = p_arena_->alloc(kv_bytes);
        }
        snap.mtp_k = p_arena_->alloc(mtp_kv_bytes);
        snap.mtp_v = p_arena_->alloc(mtp_kv_bytes);
        size_t conv_bytes = 3ull * 8192ull * 2ull;
        size_t ssm_bytes = 32ull * 128ull * 128ull * 4ull;
        for (int i = 0; i < 30; ++i) {
            snap.gdn_conv[i] = p_arena_->alloc(conv_bytes);
            snap.gdn_ssm[i] = p_arena_->alloc(ssm_bytes);
        }
        snap.ple_conv = p_arena_->alloc(9ull * 8192ull * 2ull);
        mm_residency_commit(ctx_);
        snap.gpu_allocated = true;
    }

    void save_prefix_snapshot(int slot_idx, const int32_t* toks, uint32_t len, bool has_mtp, const void* h_last_ptr) {
        if (len < 64 || len > PREFIX_SNAP_MAX_TOKS) return;
        // Skip duplicate exact token prefix (or upgrade if now has_mtp)
        PrefixSnapshot* target = nullptr;
        for (auto& s : prefix_cache_) {
            if (s.tokens.size() == len && std::memcmp(s.tokens.data(), toks, len * sizeof(int32_t)) == 0) {
                if (has_mtp && !s.has_mtp) { target = &s; break; }
                s.lru_tick = ++prefix_lru_;
                return;
            }
        }
        const SequenceState& sq = slots_[slot_idx];
        if (sq.rope_pos_offset != 0) return;
        if (!target) {
            if (prefix_cache_.size() >= MAX_PREFIX_SNAPS) {
                target = &(*std::min_element(prefix_cache_.begin(), prefix_cache_.end(),
                                             [](const PrefixSnapshot& a, const PrefixSnapshot& b) { return a.lru_tick < b.lru_tick; }));
            } else {
                prefix_cache_.emplace_back();
                target = &prefix_cache_.back();
            }
        }
        alloc_prefix_slot_gpu(*target, std::min(global_max_ctx_, PREFIX_SNAP_MAX_TOKS));
        PrefixSnapshot& snap = *target;
        snap.tokens.assign(toks, toks + len);
        snap.pos = sq.pos;
        snap.mtp_pos = (has_mtp && sq.mtp_pos <= 2048u) ? sq.mtp_pos : 0u;
        snap.has_mtp = (has_mtp && sq.has_spec && sq.mtp_pos <= 2048u);
        snap.ple_hist[0] = sq.ple_hist[0];
        snap.ple_hist[1] = sq.ple_hist[1];
        snap.lru_tick = ++prefix_lru_;

        // Move 37: Single-CB GPU-to-GPU active-window blit (~0.3-0.8 ms vs 80-120 ms CPU memcpy!)
        size_t kv_bytes = (size_t)sq.pos * 2ull * 256ull * 2ull;
        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        for (int i = 0; i < 10; ++i) {
            mm_enc_copy_buf(ctx_, sq.fa_k[i].buf, sq.fa_k[i].offset, snap.fa_k[i].buf, snap.fa_k[i].offset, kv_bytes);
            mm_enc_copy_buf(ctx_, sq.fa_v[i].buf, sq.fa_v[i].offset, snap.fa_v[i].buf, snap.fa_v[i].offset, kv_bytes);
        }
        if (snap.has_mtp) {
            size_t mkv_bytes = (size_t)snap.mtp_pos * 2ull * 256ull * 2ull;
            if (mkv_bytes > 0) {
                mm_enc_copy_buf(ctx_, sq.mtp_k.buf, sq.mtp_k.offset, snap.mtp_k.buf, snap.mtp_k.offset, mkv_bytes);
                mm_enc_copy_buf(ctx_, sq.mtp_v.buf, sq.mtp_v.offset, snap.mtp_v.buf, snap.mtp_v.offset, mkv_bytes);
            }
            snap.h_res_last.resize(8192ull * 2ull);
            std::memcpy(snap.h_res_last.data(), h_last_ptr, 8192ull * 2ull);
        }
        for (int i = 0; i < 30; ++i) {
            mm_enc_copy_buf(ctx_, sq.gdn_conv[i].buf, sq.gdn_conv[i].offset, snap.gdn_conv[i].buf, snap.gdn_conv[i].offset, sq.gdn_conv[i].size);
            mm_enc_copy_buf(ctx_, sq.gdn_ssm[i].buf, sq.gdn_ssm[i].offset, snap.gdn_ssm[i].buf, snap.gdn_ssm[i].offset, sq.gdn_ssm[i].size);
        }
        mm_enc_copy_buf(ctx_, sq.ple_conv.buf, sq.ple_conv.offset, snap.ple_conv.buf, snap.ple_conv.offset, sq.ple_conv.size);
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
    }

    uint32_t restore_prefix_snapshot(int slot_idx, int snap_idx, bool restore_mtp) {
        const auto& snap = prefix_cache_[snap_idx];
        SequenceState& sq = slots_[slot_idx];
        sq.pos = snap.pos;
        sq.mtp_pos = (restore_mtp && snap.has_mtp) ? snap.mtp_pos : 0;
        sq.rope_pos_offset = 0;
        sq.ple_hist[0] = snap.ple_hist[0];
        sq.ple_hist[1] = snap.ple_hist[1];
        size_t kv_bytes = (size_t)snap.pos * 2ull * 256ull * 2ull;
        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        for (int i = 0; i < 10; ++i) {
            mm_enc_copy_buf(ctx_, snap.fa_k[i].buf, snap.fa_k[i].offset, sq.fa_k[i].buf, sq.fa_k[i].offset, kv_bytes);
            mm_enc_copy_buf(ctx_, snap.fa_v[i].buf, snap.fa_v[i].offset, sq.fa_v[i].buf, sq.fa_v[i].offset, kv_bytes);
        }
        if (restore_mtp && snap.has_mtp && sq.has_spec) {
            size_t mkv_bytes = (size_t)snap.mtp_pos * 2ull * 256ull * 2ull;
            if (mkv_bytes > 0) {
                mm_enc_copy_buf(ctx_, snap.mtp_k.buf, snap.mtp_k.offset, sq.mtp_k.buf, sq.mtp_k.offset, mkv_bytes);
                mm_enc_copy_buf(ctx_, snap.mtp_v.buf, snap.mtp_v.offset, sq.mtp_v.buf, sq.mtp_v.offset, mkv_bytes);
            }
        }
        for (int i = 0; i < 30; ++i) {
            mm_enc_copy_buf(ctx_, snap.gdn_conv[i].buf, snap.gdn_conv[i].offset, sq.gdn_conv[i].buf, sq.gdn_conv[i].offset, sq.gdn_conv[i].size);
            mm_enc_copy_buf(ctx_, snap.gdn_ssm[i].buf, snap.gdn_ssm[i].offset, sq.gdn_ssm[i].buf, sq.gdn_ssm[i].offset, sq.gdn_ssm[i].size);
        }
        mm_enc_copy_buf(ctx_, snap.ple_conv.buf, snap.ple_conv.offset, sq.ple_conv.buf, sq.ple_conv.offset, sq.ple_conv.size);
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
        return snap.pos;
    }

    PrefixSnapshot* prepare_prefix_snapshot_inflight(int slot_idx, const int32_t* toks, uint32_t len) {
        if (len < 64 || len > PREFIX_SNAP_MAX_TOKS) return nullptr;
        for (auto& s : prefix_cache_) {
            if (s.tokens.size() == len && std::memcmp(s.tokens.data(), toks, len * sizeof(int32_t)) == 0) {
                s.lru_tick = ++prefix_lru_;
                return nullptr; // already cached!
            }
        }
        PrefixSnapshot* target = nullptr;
        if (prefix_cache_.size() >= MAX_PREFIX_SNAPS) {
            target = &(*std::min_element(prefix_cache_.begin(), prefix_cache_.end(),
                                         [](const PrefixSnapshot& a, const PrefixSnapshot& b) { return a.lru_tick < b.lru_tick; }));
        } else {
            prefix_cache_.emplace_back();
            target = &prefix_cache_.back();
        }
        alloc_prefix_slot_gpu(*target, std::min(global_max_ctx_, PREFIX_SNAP_MAX_TOKS));
        target->tokens.assign(toks, toks + len);
        target->pos = len;
        target->mtp_pos = 0u;
        target->has_mtp = false;
        target->has_exact = false;
        target->ple_hist[0] = (len >= 2) ? toks[len - 2] : (int32_t)Qwen4Config::EOS_ID;
        target->ple_hist[1] = (len >= 1) ? toks[len - 1] : (int32_t)Qwen4Config::EOS_ID;
        target->lru_tick = ++prefix_lru_;
        return target;
    }

    static inline uint32_t adaptive_chunk_cap(uint32_t past_len) {
        // Keeps 4K/16K/32K/64K 100% identical to MAX_CHUNK=6144 while preventing Metal GPU watchdog
        // timeouts on quadratic Full-Attention chunks past 64K / 256K up to 1,048,576!
        if (past_len >= 262144u) return 1024u;
        if (past_len >= 65536u)  return 2048u;
        return MAX_CHUNK;
    }

    // ---- Cached Prefill for any slot (optional MTP KV priming + Move 37 R4 Single-Pass In-Flight Prefix Checkpoint!) ----
    int32_t prefill_slot_cached(int slot_idx, const std::vector<int32_t>& prompt,
                                bool prime_mtp, float temp, int top_k, float top_p, uint64_t& rng,
                                uint32_t* cached_tokens_out = nullptr, double* prefill_ms_out = nullptr,
                                uint32_t v_draft = 98304, uint32_t max_new_tokens = 2048u, bool* ok_out = nullptr) {
        auto t0 = std::chrono::steady_clock::now();
        size_t n = prompt.size();
        uint64_t need = std::min<uint64_t>(global_max_ctx_, (uint64_t)n + (uint64_t)max_new_tokens + 128ull);
        if (!acquire_slot_kv(slot_idx, (uint32_t)need)) {
            if (ok_out) *ok_out = false;
            return 0;
        }
        if (ok_out) *ok_out = true;
        SequenceState& sq = slots_[slot_idx];
        uint32_t start_off = 0;

        if (temp <= 0.0f && !prime_mtp) {
            int exact_hit = find_exact_prefix_snapshot(prompt, false);
            if (exact_hit >= 0) {
                uint32_t restored = restore_prefix_snapshot(slot_idx, exact_hit, false);
                const auto& snap = prefix_cache_[exact_hit];
                last_prefill_chunk_[slot_idx] = 1u;
                if (!snap.h_res_last.empty()) {
                    std::memcpy(sc_h_res.cpu_ptr, snap.h_res_last.data(), 8192ull * 2ull);
                }
                if (cached_tokens_out) *cached_tokens_out = restored;
                if (prefill_ms_out) *prefill_ms_out = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                return snap.first_tok_greedy;
            }
        }
        int hit = find_prefix_snapshot(prompt, prime_mtp);
        if (hit >= 0) {
            start_off = restore_prefix_snapshot(slot_idx, hit, prime_mtp);
            if (prime_mtp && start_off > 0 && start_off < n) {
                // Prime the 1 boundary token (h_res_last, prompt[start_off]) into MTP KV!
                std::memcpy(sc_mtp_h_save.cpu_ptr, prefix_cache_[hit].h_res_last.data(), 8192ull * 2ull);
                *static_cast<int32_t*>(sc_mtp_tok.cpu_ptr) = prompt[start_off];
                mm_cmd_begin(ctx_);
                mm_enc_begin(ctx_);
                enc_mtp_forward(sc_mtp_h_save.gpu_addr, sc_mtp_tok.gpu_addr, 1, sq.mtp_pos, v_draft, 0, true, 1, false, 0, 0, 0.0f, slot_idx);
                mm_enc_end(ctx_);
                mm_cmd_submit_and_wait(ctx_, nullptr);
                sq.mtp_pos += 1;
            }
        } else {
            sq.reset();
        }
        if (cached_tokens_out) *cached_tokens_out = start_off;

        // Move 37 R6: Exact Turn/Paragraph Boundary Inline Prefix Checkpoint (ZERO split, arbitrary chk_r in WY c32!)
        // Scans backward [n-16 .. n-96] for <|im_end|> (248046) or \n\n (271) -> leaves ~21-24 uncached toks vs 53!
        size_t chk_pos = 0;
        if (n >= 256 && n <= PREFIX_SNAP_MAX_TOKS && start_off == 0) {
            size_t lo = (n > 96) ? (n - 96) : 64;
            size_t hi = n - 16;
            for (size_t i = hi; i >= lo; --i) {
                int32_t t = prompt[i];
                if (t == 248046 || t == 271) { chk_pos = i + 1; break; }
                if (i == lo) break;
            }
            if (chk_pos == 0) chk_pos = (n - 24) & ~3ull;
        }

        int32_t first_tok = 0;
        size_t off = start_off;
        while (off < n) {
            size_t rem_all = n - off;
            size_t chunk_cap = (size_t)adaptive_chunk_cap(sq.pos);
            size_t step_sz = chunk_cap;
            if (rem_all > chunk_cap) {
                size_t n_chunks = (rem_all + chunk_cap - 1u) / chunk_cap;
                step_sz = ((rem_all + n_chunks - 1u) / n_chunks + 63u) & ~63ull;
                if (step_sz > chunk_cap) step_sz = chunk_cap;
            }
            size_t next_stop = std::min(n, off + step_sz);
            bool hit_chk = (chk_pos > off && chk_pos < n && chk_pos <= next_stop);
            // Move 37 R4: When !prime_mtp and chk_pos lies strictly inside this chunk (e.g. 4K/16K cold!),
            // capture GDN/PLE/FA prefix checkpoint IN-FLIGHT in ONE SINGLE PASS (eliminates 63-tok 2nd 67 GB weight pass = -75ms!!)!
            PrefixSnapshot* inflight_snap = nullptr;
            uint32_t inflight_chk_r = 0u;
            if (hit_chk && !prime_mtp && chk_pos < next_stop && (next_stop - off) > MAX_DECODE_R) {
                inflight_snap = prepare_prefix_snapshot_inflight(slot_idx, prompt.data(), (uint32_t)chk_pos);
                if (inflight_snap) {
                    inflight_chk_r = (uint32_t)(chk_pos - off);
                }
                hit_chk = false; // Handled in-flight without splitting!
            } else if (hit_chk) {
                next_stop = chk_pos;
            }
            uint32_t chunk = (uint32_t)(next_stop - off);
            bool is_last = (next_stop == n);
            last_prefill_chunk_[slot_idx] = chunk;

            forward_chunk_slot(slot_idx, prompt.data() + off, chunk, is_last ? 1u : 0u, false,
                               &first_tok, false, 0, 0, is_last ? temp : 0.0f, inflight_snap, inflight_chk_r);
            if (is_last && temp > 0.0f) {
                auto dist = build_filtered_dist(0, temp, top_k, top_p);
                first_tok = sample_dist(dist, rng);
            }

            if (prime_mtp && sq.has_spec) {
                if (hit_chk) {
                    // Prime MTP on [off .. chk_pos - 2] paired with [off+1 .. chk_pos - 1], save h_res[chunk-1]!
                    if (chunk > 1) {
                        std::memcpy(sc_mtp_tok.cpu_ptr, prompt.data() + off + 1, (chunk - 1) * sizeof(int32_t));
                        mm_cmd_begin(ctx_);
                        mm_enc_begin(ctx_);
                        mm_enc_copy_buf(ctx_, sc_h_res.buf, sc_h_res.offset,
                                        sc_mtp_h_save.buf, sc_mtp_h_save.offset, chunk * 8192ull * 2);
                        mm_enc_barrier(ctx_);
                        enc_mtp_forward(sc_mtp_h_save.gpu_addr, sc_mtp_tok.gpu_addr, chunk - 1, sq.mtp_pos, v_draft, 0, true, 1, false, 0, 0, 0.0f, slot_idx);
                        mm_enc_end(ctx_);
                        mm_cmd_submit_and_wait(ctx_, nullptr);
                        sq.mtp_pos += (chunk - 1);
                    } else {
                        mm_cmd_begin(ctx_); mm_enc_begin(ctx_);
                        mm_enc_copy_buf(ctx_, sc_h_res.buf, sc_h_res.offset, sc_mtp_h_save.buf, sc_mtp_h_save.offset, 8192ull * 2);
                        mm_enc_end(ctx_); mm_cmd_submit_and_wait(ctx_, nullptr);
                    }
                    const uint8_t* h_last = static_cast<const uint8_t*>(sc_mtp_h_save.cpu_ptr) + (size_t)(chunk - 1) * 8192ull * 2;
                    save_prefix_snapshot(slot_idx, prompt.data(), (uint32_t)chk_pos, true, h_last);
                    // Now prime the boundary token (h_last, prompt[chk_pos]) to continue cleanly!
                    *static_cast<int32_t*>(sc_mtp_tok.cpu_ptr) = prompt[chk_pos];
                    mm_cmd_begin(ctx_); mm_enc_begin(ctx_);
                    enc_mtp_forward(sc_mtp_h_save.gpu_addr + (uint64_t)(chunk - 1) * 8192ull * 2,
                                    sc_mtp_tok.gpu_addr, 1, sq.mtp_pos, v_draft, 0, true, 1, false, 0, 0, 0.0f, slot_idx);
                    mm_enc_end(ctx_); mm_cmd_submit_and_wait(ctx_, nullptr);
                    sq.mtp_pos += 1;
                } else if (!is_last) {
                    std::memcpy(sc_mtp_tok.cpu_ptr, prompt.data() + off + 1, chunk * sizeof(int32_t));
                    mm_cmd_begin(ctx_); mm_enc_begin(ctx_);
                    mm_enc_copy_buf(ctx_, sc_h_res.buf, sc_h_res.offset,
                                    sc_mtp_h_save.buf, sc_mtp_h_save.offset, chunk * 8192ull * 2);
                    mm_enc_barrier(ctx_);
                    enc_mtp_forward(sc_mtp_h_save.gpu_addr, sc_mtp_tok.gpu_addr, chunk, sq.mtp_pos, v_draft, 0, true, 1, false, 0, 0, 0.0f, slot_idx);
                    mm_enc_end(ctx_); mm_cmd_submit_and_wait(ctx_, nullptr);
                    sq.mtp_pos += chunk;
                } else {
                    mm_cmd_begin(ctx_); mm_enc_begin(ctx_);
                    mm_enc_copy_buf(ctx_, sc_h_res.buf, sc_h_res.offset,
                                    sc_mtp_h_save.buf, sc_mtp_h_save.offset, chunk * 8192ull * 2);
                    mm_enc_end(ctx_); mm_cmd_submit_and_wait(ctx_, nullptr);
                    if (chunk > 1) {
                        std::memcpy(sc_mtp_tok.cpu_ptr, prompt.data() + off + 1, (chunk - 1) * sizeof(int32_t));
                        mm_cmd_begin(ctx_); mm_enc_begin(ctx_);
                        enc_mtp_forward(sc_mtp_h_save.gpu_addr, sc_mtp_tok.gpu_addr, chunk - 1, sq.mtp_pos, v_draft, 0, true, 1, false, 0, 0, 0.0f, slot_idx);
                        mm_enc_copy_buf(ctx_, sc_mtp_h_save.buf, sc_mtp_h_save.offset + (size_t)(chunk - 1) * 8192ull * 2,
                                        sc_mtp_h_save.buf, sc_mtp_h_save.offset, 8192ull * 2);
                        mm_enc_end(ctx_); mm_cmd_submit_and_wait(ctx_, nullptr);
                        sq.mtp_pos += (chunk - 1);
                    }
                }
            } else if (hit_chk) {
                save_prefix_snapshot(slot_idx, prompt.data(), (uint32_t)chk_pos, false, nullptr);
            }
            off = next_stop;
        }
        auto t1 = std::chrono::steady_clock::now();
        if (prefill_ms_out) *prefill_ms_out = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return first_tok;
    }

    // ---- Multimodal Vision Prefill (Qwen4 M-RoPE 3D + soft embedding scatter + PLE on input_ids!) ----
    // Always bypasses text-only prefix cache; sets sq.rope_pos_offset = mrope_delta for untouched decode!
    int32_t prefill_slot_mm(int slot_idx,
                            const int32_t* input_ids, uint32_t seq_len,
                            const int32_t* mm_positions, const uint16_t* mm_embeds_bf16, uint32_t num_mm_tokens,
                            const int32_t* position_ids_3d, bool has_pos3d, int32_t mrope_delta,
                            float temp, int top_k, float top_p, uint64_t& rng,
                            double* prefill_ms_out = nullptr, uint32_t max_new_tokens = 2048u, bool* ok_out = nullptr) {
        auto t0 = std::chrono::steady_clock::now();
        uint64_t need = std::min<uint64_t>(global_max_ctx_, (uint64_t)seq_len + (uint64_t)max_new_tokens + 128ull);
        if (!acquire_slot_kv(slot_idx, (uint32_t)need)) {
            if (ok_out) *ok_out = false;
            return 0;
        }
        if (ok_out) *ok_out = true;
        SequenceState& sq = slots_[slot_idx];
        sq.reset();

        std::vector<int32_t> chunk_mm_pos;
        std::vector<uint16_t> chunk_mm_emb;
        std::vector<int32_t> chunk_pos3d;
        chunk_mm_pos.reserve(MAX_CHUNK);
        chunk_pos3d.reserve(3u * MAX_CHUNK);

        int32_t first_tok = 0;
        uint32_t mm_cursor = 0;
        uint32_t off = 0;
        while (off < seq_len) {
            uint32_t rem_all = seq_len - off;
            uint32_t chunk_cap = adaptive_chunk_cap(sq.pos);
            uint32_t step_sz = chunk_cap;
            if (rem_all > chunk_cap) {
                uint32_t n_chunks = (rem_all + chunk_cap - 1u) / chunk_cap;
                step_sz = ((rem_all + n_chunks - 1u) / n_chunks + 63u) & ~63u;
                if (step_sz > chunk_cap) step_sz = chunk_cap;
            }
            uint32_t chunk = std::min(rem_all, step_sz);
            bool is_last = (off + chunk == seq_len);
            last_prefill_chunk_[slot_idx] = chunk;

            // Collect multimodal tokens falling inside [off, off + chunk)
            chunk_mm_pos.clear();
            chunk_mm_emb.clear();
            if (num_mm_tokens > 0 && mm_positions && mm_embeds_bf16) {
                while (mm_cursor < num_mm_tokens && mm_positions[mm_cursor] < (int32_t)off) {
                    mm_cursor++;
                }
                uint32_t c_start = mm_cursor;
                while (mm_cursor < num_mm_tokens && mm_positions[mm_cursor] < (int32_t)(off + chunk)) {
                    chunk_mm_pos.push_back(mm_positions[mm_cursor] - (int32_t)off);
                    mm_cursor++;
                }
                uint32_t n_mm_c = mm_cursor - c_start;
                if (n_mm_c > 0) {
                    chunk_mm_emb.resize((size_t)n_mm_c * 2048ull);
                    std::memcpy(chunk_mm_emb.data(),
                                mm_embeds_bf16 + (size_t)c_start * 2048ull,
                                (size_t)n_mm_c * 2048ull * sizeof(uint16_t));
                }
            }

            // Slice 3D M-RoPE positions [3, chunk] from [3, seq_len]
            const int32_t* p3d_ptr = nullptr;
            if (has_pos3d && position_ids_3d) {
                chunk_pos3d.resize(3ull * (size_t)chunk);
                for (uint32_t axis = 0; axis < 3u; ++axis) {
                    std::memcpy(chunk_pos3d.data() + (size_t)axis * chunk,
                                position_ids_3d + (size_t)axis * seq_len + off,
                                (size_t)chunk * sizeof(int32_t));
                }
                p3d_ptr = chunk_pos3d.data();
            }

            forward_chunk_slot(slot_idx, input_ids + off, chunk, is_last ? 1u : 0u, false,
                               &first_tok, false, 0, 0, is_last ? temp : 0.0f, nullptr, 0u,
                               chunk_mm_pos.empty() ? nullptr : chunk_mm_pos.data(),
                               chunk_mm_emb.empty() ? nullptr : chunk_mm_emb.data(),
                               (uint32_t)chunk_mm_pos.size(),
                               p3d_ptr);
            if (is_last && temp > 0.0f) {
                auto dist = build_filtered_dist(0, temp, top_k, top_p);
                first_tok = sample_dist(dist, rng);
            }
            off += chunk;
        }
        // Set decode RoPE offset = mrope_delta so every subsequent 1D decode step k uses
        // pos = seq_len + mrope_delta + k with ZERO changes to the decode loop!
        sq.rope_pos_offset = has_pos3d ? mrope_delta : 0;
        sq.mtp_pos = 0;

        auto t1 = std::chrono::steady_clock::now();
        if (prefill_ms_out) *prefill_ms_out = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return first_tok;
    }

    // ---- Move 37 R4 True Batched Cold Prefill (B=2..8 short cold prompts in ONE 67 GB weight pass!) ----
    // Precondition: B >= 2, B <= MAX_SLOTS, every L_b in [17..512], sum(L_b) + 2*B <= MAX_CHUNK.
    // All 40 layers of HC, QKV/O, GDN in/out, PLE kv_proj, and MoE execute in ONE batched pass!
    // Per-slot attention/GDN/PLE recurrences stay 100% isolated -> bit-exact 4/4 & 8/8 parity!
    double prefill_batch_cold(
        const int* slot_ids, const int32_t* prompt_flat, const uint32_t* lens, uint32_t B,
        const float* temps, const int32_t* top_ks, const float* top_ps, uint64_t* rngs,
        int32_t* first_toks_out, uint8_t* h_last_flat_out, uint32_t v_draft = 98304,
        const uint32_t* max_new_arr = nullptr
    ) {
        auto t0 = std::chrono::steady_clock::now();
        uint32_t off[MAX_SLOTS];
        uint32_t hist_off[MAX_SLOTS];
        uint32_t R_tot = 0;
        float max_temp = 0.0f;
        for (uint32_t b = 0; b < B; ++b) {
            uint32_t mnew = max_new_arr ? max_new_arr[b] : 2048u;
            uint64_t need = std::min<uint64_t>(global_max_ctx_, (uint64_t)lens[b] + (uint64_t)mnew + 128ull);
            acquire_slot_kv(slot_ids[b], (uint32_t)need);
            SequenceState& sq = slots_[slot_ids[b]];
            sq.reset();
            off[b] = R_tot;
            hist_off[b] = R_tot + 2u * b;
            R_tot += lens[b];
            if (temps[b] > max_temp) max_temp = temps[b];
        }

        std::memcpy(sc_tok_ids.cpu_ptr, prompt_flat, (size_t)R_tot * sizeof(int32_t));
        int32_t* ph = static_cast<int32_t*>(sc_ple_hist.cpu_ptr);
        for (uint32_t b = 0; b < B; ++b) {
            ph[hist_off[b] + 0] = (int32_t)Qwen4Config::EOS_ID;
            ph[hist_off[b] + 1] = (int32_t)Qwen4Config::EOS_ID;
            std::memcpy(ph + hist_off[b] + 2, prompt_flat + off[b], (size_t)lens[b] * sizeof(int32_t));
        }

        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);

        // 1. Batched Embedding -> 4 identical HC streams [R_tot, 8192]
        {
            struct { uint32_t R, H, HC; } p{R_tot, 2048, 4};
            uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
            mm_enc_set_pipeline(ctx_, p_embed_hc);
            mm_argtable_set_addr(at_, 0, sc_tok_ids.gpu_addr);
            mm_argtable_set_addr(at_, 1, W_.embed_tokens.gpu_addr);
            mm_argtable_set_addr(at_, 2, sc_h_res.gpu_addr);
            mm_argtable_set_addr(at_, 3, pa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, R_tot, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        }

        bool pending_write = false;
        for (uint32_t l = 0; l < Qwen4Config::NUM_LAYERS; ++l) {
            if (l == Qwen4Config::PLE_LAYER) {
                {
                    struct { uint32_t R, H, has_w; float eps; } p{R_tot, 2048, 1u, Qwen4Config::RMS_EPS};
                    uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
                    mm_enc_set_pipeline(ctx_, p_hc_apply_write);
                    mm_argtable_set_addr(at_, 0, sc_h_res.gpu_addr);
                    mm_argtable_set_addr(at_, 1, sc_branch.gpu_addr);
                    mm_argtable_set_addr(at_, 2, sc_hc_inj.gpu_addr);
                    mm_argtable_set_addr(at_, 3, pa);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, 4, R_tot, 1, 256, 1, 1);
                    mm_enc_barrier(ctx_);
                }
                mm_enc_set_pipeline(ctx_, p_ple_lookup);
                for (uint32_t b = 0; b < B; ++b) {
                    uint32_t Lb = lens[b];
                    struct { uint32_t R, eos_id, L_a; int32_t fork_pos; int64_t m0, m1, m2; } p{
                        Lb, Qwen4Config::EOS_ID, Lb, 0, W_.ple.mult[0], W_.ple.mult[1], W_.ple.mult[2]
                    };
                    uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
                    mm_argtable_set_addr(at_, 0, sc_ple_hist.gpu_addr + (uint64_t)hist_off[b] * sizeof(int32_t));
                    mm_argtable_set_addr(at_, 1, W_.ple.head_sizes.gpu_addr);
                    mm_argtable_set_addr(at_, 2, W_.ple.head_offsets.gpu_addr);
                    mm_argtable_set_addr(at_, 3, W_.ple.table.gpu_addr);
                    mm_argtable_set_addr(at_, 4, sc_ple_emb.gpu_addr + (uint64_t)off[b] * 2048ull * 2);
                    mm_argtable_set_addr(at_, 5, pa);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, 16, Lb, 1, 128, 1, 1);
                }
                mm_enc_barrier(ctx_);
                enc_linear(sc_ple_emb.gpu_addr, W_.ple.kv_proj.gpu_addr, sc_ple_kv.gpu_addr, R_tot, 10240, 2048);
                {
                    struct { uint32_t R, H; float eps; } p{R_tot, 2048, Qwen4Config::RMS_EPS};
                    uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
                    mm_enc_set_pipeline(ctx_, p_ple_gate);
                    mm_argtable_set_addr(at_, 0, sc_ple_kv.gpu_addr);
                    mm_argtable_set_addr(at_, 1, sc_h_res.gpu_addr);
                    mm_argtable_set_addr(at_, 2, W_.ple.norm_key.gpu_addr);
                    mm_argtable_set_addr(at_, 3, W_.ple.norm_query.gpu_addr);
                    mm_argtable_set_addr(at_, 4, W_.ple.norm_conv.gpu_addr);
                    mm_argtable_set_addr(at_, 5, sc_ple_gv.gpu_addr);
                    mm_argtable_set_addr(at_, 6, sc_ple_nc.gpu_addr);
                    mm_argtable_set_addr(at_, 7, pa);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, 4, R_tot, 1, 256, 1, 1);
                    mm_enc_barrier(ctx_);
                }
                mm_enc_set_pipeline(ctx_, p_ple_conv_pf);
                for (uint32_t b = 0; b < B; ++b) {
                    SequenceState& sq = slots_[slot_ids[b]];
                    uint32_t Lb = lens[b];
                    struct { uint32_t R, C, L_a, fork_pos, use_map, row_map[8], chk_r; } p{
                        Lb, 8192, Lb, 0, 0, {0,1,2,3,4,5,6,7}, 0u
                    };
                    uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
                    mm_argtable_set_addr(at_, 0, sq.ple_conv.gpu_addr);
                    mm_argtable_set_addr(at_, 1, sq.snap_ple_conv.gpu_addr);
                    mm_argtable_set_addr(at_, 2, sc_ple_nc.gpu_addr + (uint64_t)off[b] * 8192ull * 2);
                    mm_argtable_set_addr(at_, 3, sc_ple_gv.gpu_addr + (uint64_t)off[b] * 8192ull * 2);
                    mm_argtable_set_addr(at_, 4, W_.ple.conv_w.gpu_addr);
                    mm_argtable_set_addr(at_, 5, sc_h_res.gpu_addr + (uint64_t)off[b] * 8192ull * 2);
                    mm_argtable_set_addr(at_, 6, pa);
                    mm_argtable_set_addr(at_, 7, sq.ple_conv.gpu_addr);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, 32, (Lb + 15u) >> 4, 1, 256, 1, 1);
                }
                mm_enc_barrier(ctx_);
                for (uint32_t b = 0; b < B; ++b) {
                    SequenceState& sq = slots_[slot_ids[b]];
                    mm_enc_copy_buf(ctx_, sq.snap_ple_conv.buf, sq.snap_ple_conv.offset,
                                    sq.ple_conv.buf, sq.ple_conv.offset, sq.ple_conv.size);
                }
                mm_enc_barrier(ctx_);
                pending_write = false;
            }
            const LayerWeights& lw = W_.layers[l];
            enc_hc(lw.attn_hc, R_tot, pending_write);

            if (lw.is_full) {
                int fs = fa_slot_[l];
                const FullAttnWeights& fa = lw.fa;
                enc_linear(sc_mixed.gpu_addr, fa.qkv_proj.gpu_addr, sc_fa_qkv.gpu_addr, R_tot, 9216, 2048);

                mm_enc_set_pipeline(ctx_, p_fa_prep);
                for (uint32_t b = 0; b < B; ++b) {
                    SequenceState& sq = slots_[slot_ids[b]];
                    uint32_t Lb = lens[b];
                    struct { uint32_t R, past_len, max_ctx, L_a; int32_t fork_pos; float theta, eps; int32_t rope_pos_offset; } p{
                        Lb, 0u, sq.max_ctx, Lb, 0, Qwen4Config::ROPE_THETA, Qwen4Config::RMS_EPS, 0
                    };
                    uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
                    mm_argtable_set_addr(at_, 0, sc_fa_qkv.gpu_addr + (uint64_t)off[b] * 9216ull * 2);
                    mm_argtable_set_addr(at_, 1, fa.q_norm.gpu_addr);
                    mm_argtable_set_addr(at_, 2, fa.k_norm.gpu_addr);
                    mm_argtable_set_addr(at_, 3, sc_fa_q.gpu_addr + (uint64_t)off[b] * 4096ull * 2);
                    mm_argtable_set_addr(at_, 4, sc_fa_gate.gpu_addr + (uint64_t)off[b] * 4096ull * 2);
                    mm_argtable_set_addr(at_, 5, sq.fa_k[fs].gpu_addr);
                    mm_argtable_set_addr(at_, 6, sq.fa_v[fs].gpu_addr);
                    mm_argtable_set_addr(at_, 7, pa);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, 18, Lb, 1, 256, 1, 1);
                }
                mm_enc_barrier(ctx_);

                mm_enc_set_pipeline(ctx_, p_fa_pf);
                for (uint32_t b = 0; b < B; ++b) {
                    SequenceState& sq = slots_[slot_ids[b]];
                    uint32_t Lb = lens[b];
                    struct { uint32_t R, past_len; float scale; } p{Lb, 0u, 0.0625f};
                    uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
                    mm_argtable_set_addr(at_, 0, sc_fa_q.gpu_addr + (uint64_t)off[b] * 4096ull * 2);
                    mm_argtable_set_addr(at_, 1, sq.fa_k[fs].gpu_addr);
                    mm_argtable_set_addr(at_, 2, sq.fa_v[fs].gpu_addr);
                    mm_argtable_set_addr(at_, 3, sc_fa_gate.gpu_addr + (uint64_t)off[b] * 4096ull * 2);
                    mm_argtable_set_addr(at_, 4, sc_fa_out.gpu_addr + (uint64_t)off[b] * 4096ull * 2);
                    mm_argtable_set_addr(at_, 5, pa);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, 2, (Lb + 3u) >> 2, 1, 256, 1, 1);
                }
                mm_enc_barrier(ctx_);

                enc_linear(sc_fa_out.gpu_addr, fa.o_proj.gpu_addr, sc_branch.gpu_addr, R_tot, 2048, 4096);
            } else {
                int gs = gdn_slot_[l];
                const GDNWeights& g = lw.gdn;
                enc_linear(sc_mixed.gpu_addr, g.in_proj_all.gpu_addr, sc_qkvzba.gpu_addr, R_tot, 12352, 2048);

                mm_enc_set_pipeline(ctx_, p_gdn_conv_pf);
                for (uint32_t b = 0; b < B; ++b) {
                    SequenceState& sq = slots_[slot_ids[b]];
                    uint32_t Lb = lens[b];
                    struct { uint32_t R, C, stride, L_a, fork_pos, use_map, row_map[8], chk_r; } p{
                        Lb, 8192, 12352, Lb, 0, 0, {0,1,2,3,4,5,6,7}, 0u
                    };
                    uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
                    mm_argtable_set_addr(at_, 0, sc_qkvzba.gpu_addr + (uint64_t)off[b] * 12352ull * 2);
                    mm_argtable_set_addr(at_, 1, sq.gdn_conv[gs].gpu_addr);
                    mm_argtable_set_addr(at_, 2, sq.snap_gdn_conv[gs].gpu_addr);
                    mm_argtable_set_addr(at_, 3, g.conv_w.gpu_addr);
                    mm_argtable_set_addr(at_, 4, sc_gdn_q.gpu_addr + (uint64_t)off[b] * 2048ull * 2);
                    mm_argtable_set_addr(at_, 5, sc_gdn_k.gpu_addr + (uint64_t)off[b] * 2048ull * 2);
                    mm_argtable_set_addr(at_, 6, sc_gdn_v.gpu_addr + (uint64_t)off[b] * 4096ull * 2);
                    mm_argtable_set_addr(at_, 7, pa);
                    mm_argtable_set_addr(at_, 8, sq.snap_gdn_conv[gs].gpu_addr);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, 64, (Lb + 15u) >> 4, 1, 128, 1, 1);
                }
                {
                    struct { uint32_t R, stride, L_a, fork_pos, use_map, row_map[8], chk_r; } pgb{
                        R_tot, 12352, R_tot, 0, 0, {0,1,2,3,4,5,6,7}, 0u
                    };
                    uint64_t pagb = mm_push_constants(ctx_, &pgb, sizeof(pgb));
                    mm_enc_set_pipeline(ctx_, p_gdn_gb);
                    mm_argtable_set_addr(at_, 0, sc_qkvzba.gpu_addr);
                    mm_argtable_set_addr(at_, 1, g.A_log.gpu_addr);
                    mm_argtable_set_addr(at_, 2, g.dt_bias.gpu_addr);
                    mm_argtable_set_addr(at_, 3, sc_gdn_gb.gpu_addr);
                    mm_argtable_set_addr(at_, 4, pagb);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, R_tot, 1, 1, 32, 1, 1);
                }
                mm_enc_barrier(ctx_);

                for (uint32_t b = 0; b < B; ++b) {
                    SequenceState& sq = slots_[slot_ids[b]];
                    mm_enc_copy_buf(ctx_, sq.snap_gdn_conv[gs].buf, sq.snap_gdn_conv[gs].offset,
                                    sq.gdn_conv[gs].buf, sq.gdn_conv[gs].offset, sq.gdn_conv[gs].size);
                }
                mm_enc_set_pipeline(ctx_, p_gdn_rec_2dv);
                for (uint32_t b = 0; b < B; ++b) {
                    SequenceState& sq = slots_[slot_ids[b]];
                    uint32_t Lb = lens[b];
                    struct { uint32_t R, stride, L_a, fork_pos, use_map, row_map[8], chk_r; } pr{
                        Lb, 12352, Lb, 0, 0, {0,1,2,3,4,5,6,7}, 0u
                    };
                    uint64_t par = mm_push_constants(ctx_, &pr, sizeof(pr));
                    mm_argtable_set_addr(at_, 0, sc_gdn_q.gpu_addr + (uint64_t)off[b] * 2048ull * 2);
                    mm_argtable_set_addr(at_, 1, sc_gdn_k.gpu_addr + (uint64_t)off[b] * 2048ull * 2);
                    mm_argtable_set_addr(at_, 2, sc_gdn_v.gpu_addr + (uint64_t)off[b] * 4096ull * 2);
                    mm_argtable_set_addr(at_, 3, sc_gdn_gb.gpu_addr + (uint64_t)off[b] * 32ull * 8);
                    mm_argtable_set_addr(at_, 4, sq.gdn_ssm[gs].gpu_addr);
                    mm_argtable_set_addr(at_, 5, sq.gdn_ssm[gs].gpu_addr);
                    mm_argtable_set_addr(at_, 6, sc_gdn_y.gpu_addr + (uint64_t)off[b] * 4096ull * 2);
                    mm_argtable_set_addr(at_, 7, par);
                    mm_argtable_set_addr(at_, 8, sq.snap_gdn_ssm[gs].gpu_addr);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, 32, 16, 1, 128, 1, 1);
                }
                mm_enc_barrier(ctx_);

                {
                    struct { uint32_t R, stride; float eps; } p{R_tot, 12352, Qwen4Config::RMS_EPS};
                    uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
                    mm_enc_set_pipeline(ctx_, p_gdn_ng);
                    mm_argtable_set_addr(at_, 0, sc_gdn_y.gpu_addr);
                    mm_argtable_set_addr(at_, 1, sc_qkvzba.gpu_addr);
                    mm_argtable_set_addr(at_, 2, g.norm_w.gpu_addr);
                    mm_argtable_set_addr(at_, 3, sc_gdn_gated.gpu_addr);
                    mm_argtable_set_addr(at_, 4, pa);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, 32, R_tot, 1, 128, 1, 1);
                    mm_enc_barrier(ctx_);
                }
                enc_linear(sc_gdn_gated.gpu_addr, g.out_proj.gpu_addr, sc_branch.gpu_addr, R_tot, 2048, 4096);
            }

            enc_hc(lw.mlp_hc, R_tot, true);
            enc_moe(lw.moe, R_tot);
            pending_write = true;
        }

        // 3. Final HC over all R_tot rows, save h_res -> sc_mtp_h_save, gather B last rows for lm_head!
        enc_hc(W_.final_hc, R_tot, true);
        mm_enc_copy_buf(ctx_, sc_h_res.buf, sc_h_res.offset, sc_mtp_h_save.buf, sc_mtp_h_save.offset,
                        (size_t)R_tot * 8192ull * 2ull);
        for (uint32_t b = 0; b < B; ++b) {
            uint32_t last_r = off[b] + lens[b] - 1u;
            mm_enc_copy_buf(ctx_, sc_mixed.buf, sc_mixed.offset + (size_t)last_r * 2048ull * 2ull,
                            sc_branch.buf, sc_branch.offset + (size_t)b * 2048ull * 2ull, 2048ull * 2ull);
        }
        mm_enc_barrier(ctx_);

        enc_linear(sc_branch.gpu_addr, W_.lm_head.gpu_addr, sc_logits.gpu_addr, B, Qwen4Config::VOCAB, 2048);
        if (max_temp > 0.0f) {
            struct { uint32_t R, V; float inv_t; } p{B, Qwen4Config::VOCAB, 1.0f / max_temp};
            uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
            mm_enc_set_pipeline(ctx_, p_sample_prep);
            mm_argtable_set_addr(at_, 0, sc_logits.gpu_addr);
            mm_argtable_set_addr(at_, 1, sc_samp_ids.gpu_addr);
            mm_argtable_set_addr(at_, 2, sc_samp_logits.gpu_addr);
            mm_argtable_set_addr(at_, 3, sc_samp_cnts.gpu_addr);
            mm_argtable_set_addr(at_, 4, sc_samp_maxv.gpu_addr);
            mm_argtable_set_addr(at_, 5, sc_samp_sumexp.gpu_addr);
            mm_argtable_set_addr(at_, 6, pa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        } else {
            struct { uint32_t R, V; } p{B, Qwen4Config::VOCAB};
            uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
            mm_enc_set_pipeline(ctx_, p_argmax);
            mm_argtable_set_addr(at_, 0, sc_logits.gpu_addr);
            mm_argtable_set_addr(at_, 1, sc_argmax_ids.gpu_addr);
            mm_argtable_set_addr(at_, 2, pa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        }

        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);

        int32_t* mtp_toks = static_cast<int32_t*>(sc_mtp_tok.cpu_ptr);
        for (uint32_t b = 0; b < B; ++b) {
            SequenceState& sq = slots_[slot_ids[b]];
            uint32_t Lb = lens[b];
            sq.pos = Lb;
            sq.ple_hist[0] = (Lb >= 2u) ? prompt_flat[off[b] + Lb - 2u] : (int32_t)Qwen4Config::EOS_ID;
            sq.ple_hist[1] = prompt_flat[off[b] + Lb - 1u];
            last_prefill_chunk_[slot_ids[b]] = Lb;

            if (max_temp > 0.0f) {
                if (temps[b] > 0.0f) {
                    auto dist = build_filtered_dist(b, temps[b], top_ks[b], top_ps[b]);
                    first_toks_out[b] = sample_dist(dist, rngs[b]);
                } else {
                    auto dist = build_filtered_dist(b, max_temp, 1, 1.0f);
                    first_toks_out[b] = dist[0].id;
                }
            } else {
                first_toks_out[b] = static_cast<const int32_t*>(sc_argmax_ids.cpu_ptr)[b];
            }
            std::memcpy(h_last_flat_out + (size_t)b * 8192ull * 2ull,
                        static_cast<const uint8_t*>(sc_mtp_h_save.cpu_ptr) + (size_t)(off[b] + Lb - 1u) * 8192ull * 2ull,
                        8192ull * 2ull);
            if (Lb > 1u) {
                std::memcpy(mtp_toks + off[b], prompt_flat + off[b] + 1u, (size_t)(Lb - 1u) * sizeof(int32_t));
            }
        }

        // Prime MTP KV for all B slots in ONE CB (~4-6 ms total, identical MTP KV state to c1!)
        if (W_.mtp.present) {
            mm_cmd_begin(ctx_);
            mm_enc_begin(ctx_);
            for (uint32_t b = 0; b < B; ++b) {
                uint32_t Lb = lens[b];
                if (Lb > 1u && slots_[slot_ids[b]].has_spec) {
                    enc_mtp_forward(sc_mtp_h_save.gpu_addr + (uint64_t)off[b] * 8192ull * 2ull,
                                    sc_mtp_tok.gpu_addr + (uint64_t)off[b] * sizeof(int32_t),
                                    Lb - 1u, 0u, v_draft, 0, true, 1, false, 0, 0, 0.0f, slot_ids[b]);
                    slots_[slot_ids[b]].mtp_pos = Lb - 1u;
                }
            }
            mm_enc_end(ctx_);
            mm_cmd_submit_and_wait(ctx_, nullptr);
        }

        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    // ---- Multi-Slot c4 Concurrent Decode Step (B = 1..4 slots in ONE MTL4CommandBuffer!) ----
    double forward_batch_slots(const int* slot_ids, const int32_t* tokens, uint32_t B,
                               float temp, int top_k, float top_p, uint64_t& rng, int32_t* out_toks) {
        std::memcpy(sc_tok_ids.cpu_ptr, tokens, B * sizeof(int32_t));
        int32_t* trip = static_cast<int32_t*>(sc_ple_triples.cpu_ptr);
        for (uint32_t b = 0; b < B; ++b) {
            const SequenceState& sq = slots_[slot_ids[b]];
            trip[b * 3 + 0] = sq.ple_hist[0];
            trip[b * 3 + 1] = sq.ple_hist[1];
            trip[b * 3 + 2] = tokens[b];
        }

        auto t0 = std::chrono::steady_clock::now();
        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);

        // 1. Embed + tile 4x (all B tokens at once!)
        {
            struct { uint32_t R, H, HC; } p{B, 2048, 4};
            uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
            mm_enc_set_pipeline(ctx_, p_embed_hc);
            mm_argtable_set_addr(at_, 0, sc_tok_ids.gpu_addr);
            mm_argtable_set_addr(at_, 1, W_.embed_tokens.gpu_addr);
            mm_argtable_set_addr(at_, 2, sc_h_res.gpu_addr);
            mm_argtable_set_addr(at_, 3, pa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        }

        // 2. 40 Layers
        bool pending_write = false;
        for (uint32_t l = 0; l < Qwen4Config::NUM_LAYERS; ++l) {
            if (l == Qwen4Config::PLE_LAYER) {
                // Flush L0 write
                {
                    struct { uint32_t R, H, has_w; float eps; } p{B, 2048, 1u, Qwen4Config::RMS_EPS};
                    uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
                    mm_enc_set_pipeline(ctx_, p_hc_apply_write);
                    mm_argtable_set_addr(at_, 0, sc_h_res.gpu_addr);
                    mm_argtable_set_addr(at_, 1, sc_branch.gpu_addr);
                    mm_argtable_set_addr(at_, 2, sc_hc_inj.gpu_addr);
                    mm_argtable_set_addr(at_, 3, pa);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, 4, B, 1, 256, 1, 1);
                    mm_enc_barrier(ctx_);
                }
                // Batch PLE lookup
                {
                    struct { uint32_t R, eos_id, L_a; int32_t fork_pos; int64_t m0, m1, m2; } p{
                        B, Qwen4Config::EOS_ID, B, 0, W_.ple.mult[0], W_.ple.mult[1], W_.ple.mult[2]
                    };
                    uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
                    mm_enc_set_pipeline(ctx_, p_ple_lookup_batch);
                    mm_argtable_set_addr(at_, 0, sc_ple_triples.gpu_addr);
                    mm_argtable_set_addr(at_, 1, W_.ple.head_sizes.gpu_addr);
                    mm_argtable_set_addr(at_, 2, W_.ple.head_offsets.gpu_addr);
                    mm_argtable_set_addr(at_, 3, W_.ple.table.gpu_addr);
                    mm_argtable_set_addr(at_, 4, sc_ple_emb.gpu_addr);
                    mm_argtable_set_addr(at_, 5, pa);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, 16, B, 1, 128, 1, 1);
                    mm_enc_barrier(ctx_);
                }
                enc_linear(sc_ple_emb.gpu_addr, W_.ple.kv_proj.gpu_addr, sc_ple_kv.gpu_addr, B, 10240, 2048);
                {
                    struct { uint32_t R, H; float eps; } p{B, 2048, Qwen4Config::RMS_EPS};
                    uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
                    mm_enc_set_pipeline(ctx_, p_ple_gate);
                    mm_argtable_set_addr(at_, 0, sc_ple_kv.gpu_addr);
                    mm_argtable_set_addr(at_, 1, sc_h_res.gpu_addr);
                    mm_argtable_set_addr(at_, 2, W_.ple.norm_key.gpu_addr);
                    mm_argtable_set_addr(at_, 3, W_.ple.norm_query.gpu_addr);
                    mm_argtable_set_addr(at_, 4, W_.ple.norm_conv.gpu_addr);
                    mm_argtable_set_addr(at_, 5, sc_ple_gv.gpu_addr);
                    mm_argtable_set_addr(at_, 6, sc_ple_nc.gpu_addr);
                    mm_argtable_set_addr(at_, 7, pa);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, 4, B, 1, 256, 1, 1);
                    mm_enc_barrier(ctx_);
                }
                // Parallel per-slot PLE conv (ALL B slots under 1 barrier!)
                {
                    struct { uint32_t R, C, L_a, fork_pos, use_map, row_map[8], chk_r; } p{1, 8192, 1, 0, 0, {0,1,2,3,4,5,6,7}, 0u};
                    uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
                    mm_enc_set_pipeline(ctx_, p_ple_conv);
                    for (uint32_t b = 0; b < B; ++b) {
                        const SequenceState& sq = slots_[slot_ids[b]];
                        uint64_t row_off = (uint64_t)b * 8192ull * 2ull;
                        mm_argtable_set_addr(at_, 0, sq.ple_conv.gpu_addr);
                        mm_argtable_set_addr(at_, 1, sq.ple_conv.gpu_addr);
                        mm_argtable_set_addr(at_, 2, sc_ple_nc.gpu_addr + row_off);
                        mm_argtable_set_addr(at_, 3, sc_ple_gv.gpu_addr + row_off);
                        mm_argtable_set_addr(at_, 4, W_.ple.conv_w.gpu_addr);
                        mm_argtable_set_addr(at_, 5, sc_h_res.gpu_addr + row_off);
                        mm_argtable_set_addr(at_, 6, pa);
                        mm_argtable_set_addr(at_, 7, sq.ple_conv.gpu_addr);
                        mm_enc_set_argtable(ctx_, at_);
                        mm_enc_dispatch_tg(ctx_, 32, 1, 1, 256, 1, 1);
                    }
                    mm_enc_barrier(ctx_);
                }
                pending_write = false;
            }

            const LayerWeights& lw = W_.layers[l];
            enc_hc(lw.attn_hc, B, pending_write);
            if (lw.is_full) {
                int fs = fa_slot_[l];
                const FullAttnWeights& fa = lw.fa;
                enc_linear(sc_mixed.gpu_addr, fa.qkv_proj.gpu_addr, sc_fa_qkv.gpu_addr, B, 9216, 2048);
                // Parallel per-slot fa_prep (1 barrier for all B slots!)
                mm_enc_set_pipeline(ctx_, p_fa_prep);
                for (uint32_t b = 0; b < B; ++b) {
                    const SequenceState& sq = slots_[slot_ids[b]];
                    struct { uint32_t R, past_len, max_ctx, L_a; int32_t fork_pos; float theta, eps; int32_t rope_pos_offset; } p{
                        1, sq.pos, sq.max_ctx, 1, 0, Qwen4Config::ROPE_THETA, Qwen4Config::RMS_EPS, sq.rope_pos_offset
                    };
                    uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
                    mm_argtable_set_addr(at_, 0, sc_fa_qkv.gpu_addr + (uint64_t)b * 9216ull * 2);
                    mm_argtable_set_addr(at_, 1, fa.q_norm.gpu_addr);
                    mm_argtable_set_addr(at_, 2, fa.k_norm.gpu_addr);
                    mm_argtable_set_addr(at_, 3, sc_fa_q.gpu_addr + (uint64_t)b * 4096ull * 2);
                    mm_argtable_set_addr(at_, 4, sc_fa_gate.gpu_addr + (uint64_t)b * 4096ull * 2);
                    mm_argtable_set_addr(at_, 5, sq.fa_k[fs].gpu_addr);
                    mm_argtable_set_addr(at_, 6, sq.fa_v[fs].gpu_addr);
                    mm_argtable_set_addr(at_, 7, pa);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, 18, 1, 1, 256, 1, 1);
                }
                mm_enc_barrier(ctx_);

                // Parallel per-slot flash_decode_splitk (1 barrier!)
                uint32_t nsps[MAX_SLOTS];
                mm_enc_set_pipeline(ctx_, p_fa_dec_split);
                for (uint32_t b = 0; b < B; ++b) {
                    const SequenceState& sq = slots_[slot_ids[b]];
                    uint32_t kv_max = sq.pos + 1u;
                    uint32_t nsp = (kv_max < 256u) ? 4u : ((kv_max < 1024u) ? 8u : NUM_SPLITS);
                    nsps[b] = nsp;
                    struct { uint32_t R, past_len, num_splits, L_a; int32_t fork_pos; float scale; } p{
                        1, sq.pos, nsp, 1, 0, 0.0625f
                    };
                    uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
                    uint64_t po_off = (uint64_t)b * 16ull * NUM_SPLITS * 256ull * 4;
                    uint64_t pm_off = (uint64_t)b * 16ull * NUM_SPLITS * 4;
                    mm_argtable_set_addr(at_, 0, sc_fa_q.gpu_addr + (uint64_t)b * 4096ull * 2);
                    mm_argtable_set_addr(at_, 1, sq.fa_k[fs].gpu_addr);
                    mm_argtable_set_addr(at_, 2, sq.fa_v[fs].gpu_addr);
                    mm_argtable_set_addr(at_, 3, sc_fa_part_o.gpu_addr + po_off);
                    mm_argtable_set_addr(at_, 4, sc_fa_part_m.gpu_addr + pm_off);
                    mm_argtable_set_addr(at_, 5, sc_fa_part_l.gpu_addr + pm_off);
                    mm_argtable_set_addr(at_, 6, pa);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, 16, nsp, 1, 128, 1, 1);
                }
                mm_enc_barrier(ctx_);

                // Parallel per-slot flash_decode_reduce_gate (1 barrier!)
                mm_enc_set_pipeline(ctx_, p_fa_dec_red);
                for (uint32_t b = 0; b < B; ++b) {
                    const SequenceState& sq = slots_[slot_ids[b]];
                    struct { uint32_t R, past_len, num_splits, L_a; int32_t fork_pos; float scale; } p{
                        1, sq.pos, nsps[b], 1, 0, 0.0625f
                    };
                    uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
                    uint64_t po_off = (uint64_t)b * 16ull * NUM_SPLITS * 256ull * 4;
                    uint64_t pm_off = (uint64_t)b * 16ull * NUM_SPLITS * 4;
                    mm_argtable_set_addr(at_, 0, sc_fa_part_o.gpu_addr + po_off);
                    mm_argtable_set_addr(at_, 1, sc_fa_part_m.gpu_addr + pm_off);
                    mm_argtable_set_addr(at_, 2, sc_fa_part_l.gpu_addr + pm_off);
                    mm_argtable_set_addr(at_, 3, sc_fa_gate.gpu_addr + (uint64_t)b * 4096ull * 2);
                    mm_argtable_set_addr(at_, 4, sc_fa_out.gpu_addr + (uint64_t)b * 4096ull * 2);
                    mm_argtable_set_addr(at_, 5, pa);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, 16, 1, 1, 256, 1, 1);
                }
                mm_enc_barrier(ctx_);
                enc_linear(sc_fa_out.gpu_addr, fa.o_proj.gpu_addr, sc_branch.gpu_addr, B, 2048, 4096);
            } else {
                int gs = gdn_slot_[l];
                const GDNWeights& g = lw.gdn;
                enc_linear(sc_mixed.gpu_addr, g.in_proj_all.gpu_addr, sc_qkvzba.gpu_addr, B, 12352, 2048);
                // Parallel per-slot gdn_conv + gdn_gb (1 barrier for all B slots!)
                {
                    struct { uint32_t R, C, stride, L_a, fork_pos, use_map, row_map[8]; } pc{1, 8192, 12352, 1, 0, 0, {0,1,2,3,4,5,6,7}};
                    uint64_t pac = mm_push_constants(ctx_, &pc, sizeof(pc));
                    mm_enc_set_pipeline(ctx_, p_gdn_conv);
                    for (uint32_t b = 0; b < B; ++b) {
                        const SequenceState& sq = slots_[slot_ids[b]];
                        mm_argtable_set_addr(at_, 0, sc_qkvzba.gpu_addr + (uint64_t)b * 12352ull * 2);
                        mm_argtable_set_addr(at_, 1, sq.gdn_conv[gs].gpu_addr);
                        mm_argtable_set_addr(at_, 2, sq.gdn_conv[gs].gpu_addr);
                        mm_argtable_set_addr(at_, 3, g.conv_w.gpu_addr);
                        mm_argtable_set_addr(at_, 4, sc_gdn_q.gpu_addr + (uint64_t)b * 2048ull * 2);
                        mm_argtable_set_addr(at_, 5, sc_gdn_k.gpu_addr + (uint64_t)b * 2048ull * 2);
                        mm_argtable_set_addr(at_, 6, sc_gdn_v.gpu_addr + (uint64_t)b * 4096ull * 2);
                        mm_argtable_set_addr(at_, 7, pac);
                        mm_enc_set_argtable(ctx_, at_);
                        mm_enc_dispatch_tg(ctx_, 64, 1, 1, 128, 1, 1);
                    }
                    struct { uint32_t R, stride, L_a, fork_pos, use_map, row_map[8]; } pgb{B, 12352, B, 0, 0, {0,1,2,3,4,5,6,7}};
                    uint64_t pagb = mm_push_constants(ctx_, &pgb, sizeof(pgb));
                    mm_enc_set_pipeline(ctx_, p_gdn_gb);
                    mm_argtable_set_addr(at_, 0, sc_qkvzba.gpu_addr);
                    mm_argtable_set_addr(at_, 1, g.A_log.gpu_addr);
                    mm_argtable_set_addr(at_, 2, g.dt_bias.gpu_addr);
                    mm_argtable_set_addr(at_, 3, sc_gdn_gb.gpu_addr);
                    mm_argtable_set_addr(at_, 4, pagb);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, B, 1, 1, 32, 1, 1);
                    mm_enc_barrier(ctx_);
                }
                // Parallel per-slot gdn_rec (1 barrier for all B slots!)
                {
                    struct { uint32_t R, stride, L_a, fork_pos, use_map, row_map[8]; } pr{1, 12352, 1, 0, 0, {0,1,2,3,4,5,6,7}};
                    uint64_t par = mm_push_constants(ctx_, &pr, sizeof(pr));
                    mm_enc_set_pipeline(ctx_, p_gdn_rec);
                    for (uint32_t b = 0; b < B; ++b) {
                        const SequenceState& sq = slots_[slot_ids[b]];
                        mm_argtable_set_addr(at_, 0, sc_gdn_q.gpu_addr + (uint64_t)b * 2048ull * 2);
                        mm_argtable_set_addr(at_, 1, sc_gdn_k.gpu_addr + (uint64_t)b * 2048ull * 2);
                        mm_argtable_set_addr(at_, 2, sc_gdn_v.gpu_addr + (uint64_t)b * 4096ull * 2);
                        mm_argtable_set_addr(at_, 3, sc_gdn_gb.gpu_addr + (uint64_t)b * 32ull * 8);
                        mm_argtable_set_addr(at_, 4, sq.gdn_ssm[gs].gpu_addr);
                        mm_argtable_set_addr(at_, 5, sq.gdn_ssm[gs].gpu_addr);
                        mm_argtable_set_addr(at_, 6, sc_gdn_y.gpu_addr + (uint64_t)b * 4096ull * 2);
                        mm_argtable_set_addr(at_, 7, par);
                        mm_enc_set_argtable(ctx_, at_);
                        mm_enc_dispatch_tg(ctx_, 32, 32, 1, 128, 1, 1);
                    }
                    mm_enc_barrier(ctx_);
                }
                // Batched norm_gate + out_proj
                {
                    struct { uint32_t R, stride; float eps; } p{B, 12352, Qwen4Config::RMS_EPS};
                    uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
                    mm_enc_set_pipeline(ctx_, p_gdn_ng);
                    mm_argtable_set_addr(at_, 0, sc_gdn_y.gpu_addr);
                    mm_argtable_set_addr(at_, 1, sc_qkvzba.gpu_addr);
                    mm_argtable_set_addr(at_, 2, g.norm_w.gpu_addr);
                    mm_argtable_set_addr(at_, 3, sc_gdn_gated.gpu_addr);
                    mm_argtable_set_addr(at_, 4, pa);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, 32, B, 1, 128, 1, 1);
                    mm_enc_barrier(ctx_);
                }
                enc_linear(sc_gdn_gated.gpu_addr, g.out_proj.gpu_addr, sc_branch.gpu_addr, B, 2048, 4096);
            }
            enc_hc(lw.mlp_hc, B, true);
            enc_moe(lw.moe, B);
            pending_write = true;
        }

        // 3. Final HC + lm_head + argmax/sample_prep
        enc_hc(W_.final_hc, B, true);
        enc_linear(sc_mixed.gpu_addr, W_.lm_head.gpu_addr, sc_logits.gpu_addr, B, Qwen4Config::VOCAB, 2048);
        if (temp > 0.0f) {
            struct { uint32_t R, V; float inv_t; } p{B, Qwen4Config::VOCAB, 1.0f / temp};
            uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
            mm_enc_set_pipeline(ctx_, p_sample_prep);
            mm_argtable_set_addr(at_, 0, sc_logits.gpu_addr);
            mm_argtable_set_addr(at_, 1, sc_samp_ids.gpu_addr);
            mm_argtable_set_addr(at_, 2, sc_samp_logits.gpu_addr);
            mm_argtable_set_addr(at_, 3, sc_samp_cnts.gpu_addr);
            mm_argtable_set_addr(at_, 4, sc_samp_maxv.gpu_addr);
            mm_argtable_set_addr(at_, 5, sc_samp_sumexp.gpu_addr);
            mm_argtable_set_addr(at_, 6, pa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        } else {
            struct { uint32_t R, V; } p{B, Qwen4Config::VOCAB};
            uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
            mm_enc_set_pipeline(ctx_, p_argmax);
            mm_argtable_set_addr(at_, 0, sc_logits.gpu_addr);
            mm_argtable_set_addr(at_, 1, sc_argmax_ids.gpu_addr);
            mm_argtable_set_addr(at_, 2, pa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        }

        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
        auto t1 = std::chrono::steady_clock::now();

        for (uint32_t b = 0; b < B; ++b) {
            SequenceState& sq = slots_[slot_ids[b]];
            sq.pos += 1;
            sq.ple_hist[0] = sq.ple_hist[1];
            sq.ple_hist[1] = tokens[b];
            if (temp > 0.0f) {
                auto dist = build_filtered_dist(b, temp, top_k, top_p);
                out_toks[b] = sample_dist(dist, rng);
            } else {
                out_toks[b] = static_cast<const int32_t*>(sc_argmax_ids.cpu_ptr)[b];
            }
        }
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    // ---- Production c1 Lossless MTP Generator (T == 0 greedy OR T > 0 exact Leviathan/Chen rejection!) ----
    struct GenResult {
        std::vector<int32_t> tokens;
        uint32_t cached_tokens = 0;
        double prefill_ms = 0.0;
        double decode_ms = 0.0;
        int cycles = 0;
        int drafted = 0;
        int accepted = 0;
    };

    GenResult generate_mtp_stream(const std::vector<int32_t>& prompt, int max_tokens,
                                  float temp, int top_k, float top_p, uint64_t seed,
                                  const std::vector<int32_t>& stop_ids,
                                  std::function<void(int32_t)> on_token = nullptr,
                                  int depth = 3, uint32_t v_draft = 98304) {
        GenResult res;
        uint64_t rng = seed ? seed : 0x9E3779B97F4A7C15ull;
        auto is_stop = [&](int32_t tk) {
            if (tk == (int32_t)Qwen4Config::EOS_ID) return true;
            for (int32_t s : stop_ids) if (tk == s) return true;
            return false;
        };

        // 1. Cached Prefill + MTP KV priming on Slot 0!
        int32_t cur_tok = prefill_slot_cached(0, prompt, true, temp, top_k, top_p, rng,
                                              &res.cached_tokens, &res.prefill_ms, v_draft);
        res.tokens.push_back(cur_tok);
        if (on_token) on_token(cur_tok);
        if (max_tokens <= 1 || is_stop(cur_tok)) return res;

        auto td0 = std::chrono::steady_clock::now();
        int32_t drafts[8] = {0};
        std::vector<DistEntry> draft_dists[8];

        auto draft_greedy = [&](bool do_rb, uint32_t keep_m, const int32_t* sync_toks,
                                uint32_t sync_n, uint32_t sync_mtp_pos, int d_steps) {
            std::memcpy(sc_mtp_tok.cpu_ptr, sync_toks, sync_n * sizeof(int32_t));
            mm_cmd_begin(ctx_);
            mm_enc_begin(ctx_);
            if (do_rb) enc_rollback_replay(keep_m);
            enc_mtp_forward(sc_mtp_h_save.gpu_addr, sc_mtp_tok.gpu_addr, sync_n,
                            sync_mtp_pos, v_draft, sc_argmax_ids.gpu_addr, true, 1, false, 0, 0, 0.0f);
            uint32_t mp = sync_mtp_pos + sync_n;
            for (int k = 1; k < d_steps; ++k) {
                mm_enc_copy_buf(ctx_, sc_h_res.buf, sc_h_res.offset + ((k == 1) ? (size_t)(sync_n - 1u) * 8192ull * 2 : 0ull),
                                sc_mtp_h_save.buf, sc_mtp_h_save.offset, 8192ull * 2);
                mm_enc_barrier(ctx_);
                enc_mtp_forward(sc_mtp_h_save.gpu_addr,
                                sc_argmax_ids.gpu_addr + (uint64_t)(k - 1) * sizeof(int32_t),
                                1, mp, v_draft,
                                sc_argmax_ids.gpu_addr + (uint64_t)k * sizeof(int32_t), true, 1, false, 0, 0, 0.0f);
                mp += 1;
            }
            mm_enc_end(ctx_);
            mm_cmd_submit_and_wait(ctx_, nullptr);
            std::memcpy(drafts, sc_argmax_ids.cpu_ptr, d_steps * sizeof(int32_t));
        };

        auto draft_stochastic = [&](bool do_rb, uint32_t keep_m, const int32_t* sync_toks,
                                    uint32_t sync_n, uint32_t sync_mtp_pos, int d_steps) {
            std::memcpy(sc_mtp_tok.cpu_ptr, sync_toks, sync_n * sizeof(int32_t));
            mm_cmd_begin(ctx_);
            mm_enc_begin(ctx_);
            if (do_rb) enc_rollback_replay(keep_m);
            enc_mtp_forward(sc_mtp_h_save.gpu_addr, sc_mtp_tok.gpu_addr, sync_n,
                            sync_mtp_pos, v_draft, sc_argmax_ids.gpu_addr, true, 1, false, 0, 0, temp);
            mm_enc_copy_buf(ctx_, sc_h_res.buf, sc_h_res.offset + (size_t)(sync_n - 1u) * 8192ull * 2,
                            sc_mtp_h_save.buf, sc_mtp_h_save.offset, 8192ull * 2);
            mm_enc_end(ctx_);
            mm_cmd_submit_and_wait(ctx_, nullptr);

            draft_dists[0] = build_filtered_dist(0, temp, top_k, top_p);
            drafts[0] = sample_dist(draft_dists[0], rng);

            uint32_t mp = sync_mtp_pos + sync_n;
            for (int k = 1; k < d_steps; ++k) {
                *static_cast<int32_t*>(sc_mtp_tok.cpu_ptr) = drafts[k - 1];
                mm_cmd_begin(ctx_);
                mm_enc_begin(ctx_);
                enc_mtp_forward(sc_mtp_h_save.gpu_addr, sc_mtp_tok.gpu_addr, 1,
                                mp, v_draft, sc_argmax_ids.gpu_addr, true, 1, false, 0, 0, temp);
                mm_enc_copy_buf(ctx_, sc_h_res.buf, sc_h_res.offset,
                                sc_mtp_h_save.buf, sc_mtp_h_save.offset, 8192ull * 2);
                mm_enc_end(ctx_);
                mm_cmd_submit_and_wait(ctx_, nullptr);
                draft_dists[k] = build_filtered_dist(0, temp, top_k, top_p);
                drafts[k] = sample_dist(draft_dists[k], rng);
                mp += 1;
            }
        };

        int d_use = std::min(depth, max_tokens - (int)res.tokens.size());
        if (d_use > 0) {
            if (temp > 0.0f) draft_stochastic(false, 0, &cur_tok, 1, seq_.mtp_pos, d_use);
            else             draft_greedy(false, 0, &cur_tok, 1, seq_.mtp_pos, d_use);
            seq_.mtp_pos += 1;
        }

        while ((int)res.tokens.size() < max_tokens) {
            int rem = max_tokens - (int)res.tokens.size();
            int cur_d = std::min(depth, rem);
            if (cur_d <= 0) {
                int32_t nxt = 0;
                forward_chunk(&cur_tok, 1, 1, false, &nxt, false, 0, 0, temp);
                if (temp > 0.0f) {
                    auto dist = build_filtered_dist(0, temp, top_k, top_p);
                    nxt = sample_dist(dist, rng);
                }
                res.tokens.push_back(nxt);
                if (on_token) on_token(nxt);
                break;
            }

            uint32_t S = (uint32_t)(cur_d + 1);
            int32_t win[8];
            win[0] = cur_tok;
            for (int k = 0; k < cur_d; ++k) win[k + 1] = drafts[k];

            uint32_t old_pos = seq_.pos;
            int32_t ver_out[8] = {0};
            forward_chunk(win, S, S, true, ver_out, true, 0, 0, temp);
            res.cycles += 1;
            res.drafted += cur_d;

            int acc = 0;
            int32_t bonus = 0;
            if (temp <= 0.0f) {
                while (acc < cur_d && ver_out[acc] == drafts[acc]) acc++;
                bonus = ver_out[acc];
            } else {
                // Exact Leviathan/Chen lossless speculative rejection sampling!
                bool rejected = false;
                for (int k = 0; k < cur_d; ++k) {
                    auto p_tgt = build_filtered_dist((uint32_t)k, temp, top_k, top_p);
                    float px = dist_prob_of(p_tgt, drafts[k]);
                    float qx = dist_prob_of(draft_dists[k], drafts[k]);
                    float accept_prob = (qx > 0.0f) ? std::min(1.0f, px / qx) : 0.0f;
                    if (rng_uniform(rng) < (double)accept_prob) {
                        acc++;
                    } else {
                        bonus = sample_residual(p_tgt, draft_dists[k], rng);
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    auto p_last = build_filtered_dist((uint32_t)cur_d, temp, top_k, top_p);
                    bonus = sample_dist(p_last, rng);
                }
            }
            res.accepted += acc;

            int32_t sync_toks[8];
            bool hit_stop = false;
            for (int k = 0; k < acc && (int)res.tokens.size() < max_tokens; ++k) {
                res.tokens.push_back(drafts[k]);
                sync_toks[k] = drafts[k];
                if (on_token) on_token(drafts[k]);
                if (is_stop(drafts[k])) { hit_stop = true; break; }
            }
            if (!hit_stop && (int)res.tokens.size() < max_tokens) {
                res.tokens.push_back(bonus);
                sync_toks[acc] = bonus;
                if (on_token) on_token(bonus);
                if (is_stop(bonus)) hit_stop = true;
            }
            cur_tok = bonus;
            uint32_t keep_m = (uint32_t)(acc + 1);

            bool need_rb = (keep_m < S);
            if (!need_rb) {
                std::swap(seq_.ple_conv, seq_.snap_ple_conv);
                for (int i = 0; i < 30; ++i) {
                    std::swap(seq_.gdn_conv[i], seq_.snap_gdn_conv[i]);
                    std::swap(seq_.gdn_ssm[i], seq_.snap_gdn_ssm[i]);
                }
            } else {
                seq_.pos = old_pos + keep_m;
                int32_t full_h[10];
                full_h[0] = seq_.snap_ple_hist[0];
                full_h[1] = seq_.snap_ple_hist[1];
                for (uint32_t j = 0; j < keep_m; ++j) full_h[2 + j] = win[j];
                seq_.ple_hist[0] = full_h[keep_m];
                seq_.ple_hist[1] = full_h[keep_m + 1];
            }

            if (hit_stop || (int)res.tokens.size() >= max_tokens) {
                if (need_rb) {
                    mm_cmd_begin(ctx_); mm_enc_begin(ctx_);
                    enc_rollback_replay(keep_m);
                    mm_enc_end(ctx_); mm_cmd_submit_and_wait(ctx_, nullptr);
                }
                break;
            }

            int next_d = std::min(depth, max_tokens - (int)res.tokens.size());
            if (temp > 0.0f) draft_stochastic(need_rb, keep_m, sync_toks, keep_m, seq_.mtp_pos, next_d);
            else             draft_greedy(need_rb, keep_m, sync_toks, keep_m, seq_.mtp_pos, next_d);
            seq_.mtp_pos += keep_m;
        }

        auto td1 = std::chrono::steady_clock::now();
        res.decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
        return res;
    }

    // ---- Move 37 R3: Multi-Slot Ragged R* Batched MTP Verify (per-slot K_arr[b] >= 1, sum(K_arr) <= MAX_DECODE_R=16!) ----
    double forward_batch_slots_ragged(const int* slot_ids, const int32_t* toks_flat, const uint32_t* K_arr, uint32_t B,
                                      int32_t* out_ver_toks, float sample_temp = 0.0f) {
        uint32_t row_off[MAX_SLOTS];
        uint32_t R = 0;
        for (uint32_t b = 0; b < B; ++b) { row_off[b] = R; R += K_arr[b]; }
        int32_t* tids = static_cast<int32_t*>(sc_tok_ids.cpu_ptr);
        int32_t* trip = static_cast<int32_t*>(sc_ple_triples.cpu_ptr);
        for (uint32_t b = 0; b < B; ++b) {
            SequenceState& sq = slots_[slot_ids[b]];
            sq.snap_ple_hist[0] = sq.ple_hist[0];
            sq.snap_ple_hist[1] = sq.ple_hist[1];
            const uint32_t Kb = K_arr[b];
            const int32_t* bt = toks_flat + row_off[b];
            for (uint32_t k = 0; k < Kb; ++k) {
                uint32_t row = row_off[b] + k;
                tids[row] = bt[k];
                int32_t p2 = (k == 0) ? sq.ple_hist[0] : ((k == 1) ? sq.ple_hist[1] : bt[k - 2]);
                int32_t p1 = (k == 0) ? sq.ple_hist[1] : bt[k - 1];
                trip[row * 3 + 0] = p2;
                trip[row * 3 + 1] = p1;
                trip[row * 3 + 2] = bt[k];
            }
        }

        static const int cfg_nax_tpos = []() { const char* e = std::getenv("QWEN4_NAX_TPOS"); return e ? std::atoi(e) : 1; }();
        exact_decode_mode_ = (sample_temp <= 0.0f) || (R <= 64u) || (cfg_nax_tpos == 0);
        allow_sb_lo_moe_ = true;
        auto t0 = std::chrono::steady_clock::now();
        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);

        // 1. Embed + tile 4x (R = sum(K_arr) tokens)
        {
            struct { uint32_t R, H, HC; } p{R, 2048, 4};
            uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
            mm_enc_set_pipeline(ctx_, p_embed_hc);
            mm_argtable_set_addr(at_, 0, sc_tok_ids.gpu_addr);
            mm_argtable_set_addr(at_, 1, W_.embed_tokens.gpu_addr);
            mm_argtable_set_addr(at_, 2, sc_h_res.gpu_addr);
            mm_argtable_set_addr(at_, 3, pa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, R, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        }

        // 2. 40 Layers
        bool pending_write = false;
        for (uint32_t l = 0; l < Qwen4Config::NUM_LAYERS; ++l) {
            if (l == Qwen4Config::PLE_LAYER) {
                {
                    struct { uint32_t R, H, has_w; float eps; } p{R, 2048, 1u, Qwen4Config::RMS_EPS};
                    uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
                    mm_enc_set_pipeline(ctx_, p_hc_apply_write);
                    mm_argtable_set_addr(at_, 0, sc_h_res.gpu_addr);
                    mm_argtable_set_addr(at_, 1, sc_branch.gpu_addr);
                    mm_argtable_set_addr(at_, 2, sc_hc_inj.gpu_addr);
                    mm_argtable_set_addr(at_, 3, pa);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, 4, R, 1, 256, 1, 1);
                    mm_enc_barrier(ctx_);
                }
                {
                    struct { uint32_t R, eos_id, L_a; int32_t fork_pos; int64_t m0, m1, m2; } p{
                        R, Qwen4Config::EOS_ID, R, 0, W_.ple.mult[0], W_.ple.mult[1], W_.ple.mult[2]
                    };
                    uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
                    mm_enc_set_pipeline(ctx_, p_ple_lookup_batch);
                    mm_argtable_set_addr(at_, 0, sc_ple_triples.gpu_addr);
                    mm_argtable_set_addr(at_, 1, W_.ple.head_sizes.gpu_addr);
                    mm_argtable_set_addr(at_, 2, W_.ple.head_offsets.gpu_addr);
                    mm_argtable_set_addr(at_, 3, W_.ple.table.gpu_addr);
                    mm_argtable_set_addr(at_, 4, sc_ple_emb.gpu_addr);
                    mm_argtable_set_addr(at_, 5, pa);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, 16, R, 1, 128, 1, 1);
                    mm_enc_barrier(ctx_);
                }
                enc_linear(sc_ple_emb.gpu_addr, W_.ple.kv_proj.gpu_addr, sc_ple_kv.gpu_addr, R, 10240, 2048);
                {
                    struct { uint32_t R, H; float eps; } p{R, 2048, Qwen4Config::RMS_EPS};
                    uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
                    mm_enc_set_pipeline(ctx_, p_ple_gate);
                    mm_argtable_set_addr(at_, 0, sc_ple_kv.gpu_addr);
                    mm_argtable_set_addr(at_, 1, sc_h_res.gpu_addr);
                    mm_argtable_set_addr(at_, 2, W_.ple.norm_key.gpu_addr);
                    mm_argtable_set_addr(at_, 3, W_.ple.norm_query.gpu_addr);
                    mm_argtable_set_addr(at_, 4, W_.ple.norm_conv.gpu_addr);
                    mm_argtable_set_addr(at_, 5, sc_ple_gv.gpu_addr);
                    mm_argtable_set_addr(at_, 6, sc_ple_nc.gpu_addr);
                    mm_argtable_set_addr(at_, 7, pa);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, 4, R, 1, 256, 1, 1);
                    mm_enc_barrier(ctx_);
                }
                for (uint32_t b = 0; b < B; ++b) {
                    const SequenceState& sq = slots_[slot_ids[b]];
                    size_t off = (size_t)row_off[b] * 8192ull * 2ull;
                    size_t sz  = (size_t)K_arr[b] * 8192ull * 2ull;
                    mm_enc_copy_buf(ctx_, sc_ple_nc.buf, sc_ple_nc.offset + off, sq.ver_ple_nc.buf, sq.ver_ple_nc.offset, sz);
                    mm_enc_copy_buf(ctx_, sc_ple_gv.buf, sc_ple_gv.offset + off, sq.ver_ple_gv.buf, sq.ver_ple_gv.offset, sz);
                }
                {
                    mm_enc_set_pipeline(ctx_, p_ple_conv);
                    for (uint32_t b = 0; b < B; ++b) {
                        const SequenceState& sq = slots_[slot_ids[b]];
                        uint32_t Kb = K_arr[b];
                        struct { uint32_t R, C, L_a, fork_pos, use_map, row_map[8], chk_r; } p{Kb, 8192, Kb, 0, 0, {0,1,2,3,4,5,6,7}, 0u};
                        uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
                        uint64_t ro_bytes = (uint64_t)row_off[b] * 8192ull * 2ull;
                        mm_argtable_set_addr(at_, 0, sq.ple_conv.gpu_addr);
                        mm_argtable_set_addr(at_, 1, sq.snap_ple_conv.gpu_addr);
                        mm_argtable_set_addr(at_, 2, sc_ple_nc.gpu_addr + ro_bytes);
                        mm_argtable_set_addr(at_, 3, sc_ple_gv.gpu_addr + ro_bytes);
                        mm_argtable_set_addr(at_, 4, W_.ple.conv_w.gpu_addr);
                        mm_argtable_set_addr(at_, 5, sc_h_res.gpu_addr + ro_bytes);
                        mm_argtable_set_addr(at_, 6, pa);
                        mm_argtable_set_addr(at_, 7, sq.snap_ple_conv.gpu_addr);
                        mm_enc_set_argtable(ctx_, at_);
                        mm_enc_dispatch_tg(ctx_, 32, 1, 1, 256, 1, 1);
                    }
                    mm_enc_barrier(ctx_);
                }
                pending_write = false;
            }

            const LayerWeights& lw = W_.layers[l];
            enc_hc(lw.attn_hc, R, pending_write);
            if (lw.is_full) {
                int fs = fa_slot_[l];
                const FullAttnWeights& fa = lw.fa;
                enc_linear(sc_mixed.gpu_addr, fa.qkv_proj.gpu_addr, sc_fa_qkv.gpu_addr, R, 9216, 2048);
                // Move 37 R6: Single-Dispatch 3D Ragged Batch FA (3*B -> 3 dispatches/layer, 100% bit-exact!)
                struct {
                    uint64_t k_cache[64], v_cache[64];
                    uint32_t past_len[64];
                    int32_t  rope_pos_offset[64];
                    uint32_t num_splits[64];
                    uint32_t row_slot[192], row_local[192];
                    uint32_t R_tot, max_nsp;
                    float theta, eps, scale;
                    uint32_t pad;
                } fd{};
                fd.R_tot = R; fd.max_nsp = 4u;
                fd.theta = Qwen4Config::ROPE_THETA; fd.eps = Qwen4Config::RMS_EPS; fd.scale = 0.0625f;
                for (uint32_t b = 0; b < B; ++b) {
                    const SequenceState& sq = slots_[slot_ids[b]];
                    uint32_t Kb = K_arr[b];
                    uint32_t kv_max = sq.pos + Kb;
                    uint32_t nsp = (kv_max < 256u) ? 4u : ((kv_max < 1024u) ? 8u : NUM_SPLITS);
                    if (nsp > fd.max_nsp) fd.max_nsp = nsp;
                    fd.k_cache[b] = sq.fa_k[fs].gpu_addr;
                    fd.v_cache[b] = sq.fa_v[fs].gpu_addr;
                    fd.past_len[b] = sq.pos;
                    fd.rope_pos_offset[b] = sq.rope_pos_offset;
                    fd.num_splits[b] = nsp;
                    for (uint32_t k = 0; k < Kb; ++k) {
                        fd.row_slot[row_off[b] + k] = b;
                        fd.row_local[row_off[b] + k] = k;
                    }
                }
                uint64_t fda = mm_push_constants(ctx_, &fd, sizeof(fd));
                mm_enc_set_pipeline(ctx_, p_fa_prep_batch);
                mm_argtable_set_addr(at_, 0, sc_fa_qkv.gpu_addr);
                mm_argtable_set_addr(at_, 1, fa.q_norm.gpu_addr);
                mm_argtable_set_addr(at_, 2, fa.k_norm.gpu_addr);
                mm_argtable_set_addr(at_, 3, sc_fa_q.gpu_addr);
                mm_argtable_set_addr(at_, 4, sc_fa_gate.gpu_addr);
                mm_argtable_set_addr(at_, 5, fda);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, 18, R, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);

                mm_enc_set_pipeline(ctx_, p_fa_split_batch);
                mm_argtable_set_addr(at_, 0, sc_fa_q.gpu_addr);
                mm_argtable_set_addr(at_, 1, sc_fa_part_o.gpu_addr);
                mm_argtable_set_addr(at_, 2, sc_fa_part_m.gpu_addr);
                mm_argtable_set_addr(at_, 3, sc_fa_part_l.gpu_addr);
                mm_argtable_set_addr(at_, 4, fda);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, 16, fd.max_nsp, R, 128, 1, 1);
                mm_enc_barrier(ctx_);

                mm_enc_set_pipeline(ctx_, p_fa_red_batch);
                mm_argtable_set_addr(at_, 0, sc_fa_part_o.gpu_addr);
                mm_argtable_set_addr(at_, 1, sc_fa_part_m.gpu_addr);
                mm_argtable_set_addr(at_, 2, sc_fa_part_l.gpu_addr);
                mm_argtable_set_addr(at_, 3, sc_fa_gate.gpu_addr);
                mm_argtable_set_addr(at_, 4, sc_fa_out.gpu_addr);
                mm_argtable_set_addr(at_, 5, fda);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, 16, R, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
                enc_linear(sc_fa_out.gpu_addr, fa.o_proj.gpu_addr, sc_branch.gpu_addr, R, 2048, 4096);
            } else {
                int gs = gdn_slot_[l];
                const GDNWeights& g = lw.gdn;
                enc_linear(sc_mixed.gpu_addr, g.in_proj_all.gpu_addr, sc_qkvzba.gpu_addr, R, 12352, 2048);
                // Move 37 R6: ZERO-BLIT Single-Dispatch 3D Ragged Batch GDN (0 blits, 3 dispatches/layer!)
                {
                    struct {
                        uint64_t conv_in[64], conv_out[64], ssm_in[64], ssm_out[64], ver_qkv[64];
                        uint32_t row_off[64], K_arr[64];
                        uint32_t row_slot[192], row_local[192];
                        uint32_t B, R_tot, C, stride;
                    } gd{};
                    gd.B = B; gd.R_tot = R; gd.C = 8192u; gd.stride = 12352u;
                    for (uint32_t b = 0; b < B; ++b) {
                        const SequenceState& sq = slots_[slot_ids[b]];
                        uint32_t Kb = K_arr[b];
                        gd.conv_in[b]  = sq.gdn_conv[gs].gpu_addr;
                        gd.conv_out[b] = sq.snap_gdn_conv[gs].gpu_addr;
                        gd.ssm_in[b]   = sq.gdn_ssm[gs].gpu_addr;
                        gd.ssm_out[b]  = sq.snap_gdn_ssm[gs].gpu_addr;
                        gd.ver_qkv[b]  = sq.ver_gdn_qkvzba[gs].gpu_addr;
                        gd.row_off[b]  = row_off[b];
                        gd.K_arr[b]    = Kb;
                        for (uint32_t k = 0; k < Kb; ++k) {
                            gd.row_slot[row_off[b] + k] = b;
                            gd.row_local[row_off[b] + k] = k;
                        }
                    }
                    uint64_t gda = mm_push_constants(ctx_, &gd, sizeof(gd));
                    mm_enc_set_pipeline(ctx_, p_gdn_conv_batch);
                    mm_argtable_set_addr(at_, 0, sc_qkvzba.gpu_addr);
                    mm_argtable_set_addr(at_, 1, g.conv_w.gpu_addr);
                    mm_argtable_set_addr(at_, 2, sc_gdn_q.gpu_addr);
                    mm_argtable_set_addr(at_, 3, sc_gdn_k.gpu_addr);
                    mm_argtable_set_addr(at_, 4, sc_gdn_v.gpu_addr);
                    mm_argtable_set_addr(at_, 5, gda);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, 64, B, 1, 128, 1, 1);

                    mm_enc_set_pipeline(ctx_, p_gdn_gb_batch_save);
                    mm_argtable_set_addr(at_, 0, sc_qkvzba.gpu_addr);
                    mm_argtable_set_addr(at_, 1, g.A_log.gpu_addr);
                    mm_argtable_set_addr(at_, 2, g.dt_bias.gpu_addr);
                    mm_argtable_set_addr(at_, 3, sc_gdn_gb.gpu_addr);
                    mm_argtable_set_addr(at_, 4, gda);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, R, 1, 1, 32, 1, 1);
                    mm_enc_barrier(ctx_);

                    mm_enc_set_pipeline(ctx_, p_gdn_rec_batch);
                    mm_argtable_set_addr(at_, 0, sc_gdn_q.gpu_addr);
                    mm_argtable_set_addr(at_, 1, sc_gdn_k.gpu_addr);
                    mm_argtable_set_addr(at_, 2, sc_gdn_v.gpu_addr);
                    mm_argtable_set_addr(at_, 3, sc_gdn_gb.gpu_addr);
                    mm_argtable_set_addr(at_, 4, sc_gdn_y.gpu_addr);
                    mm_argtable_set_addr(at_, 5, gda);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, 32, 32, B, 128, 1, 1);
                    mm_enc_barrier(ctx_);
                }
                {
                    struct { uint32_t R, stride; float eps; } p{R, 12352, Qwen4Config::RMS_EPS};
                    uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
                    mm_enc_set_pipeline(ctx_, p_gdn_ng);
                    mm_argtable_set_addr(at_, 0, sc_gdn_y.gpu_addr);
                    mm_argtable_set_addr(at_, 1, sc_qkvzba.gpu_addr);
                    mm_argtable_set_addr(at_, 2, g.norm_w.gpu_addr);
                    mm_argtable_set_addr(at_, 3, sc_gdn_gated.gpu_addr);
                    mm_argtable_set_addr(at_, 4, pa);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, 32, R, 1, 128, 1, 1);
                    mm_enc_barrier(ctx_);
                }
                enc_linear(sc_gdn_gated.gpu_addr, g.out_proj.gpu_addr, sc_branch.gpu_addr, R, 2048, 4096);
            }
            enc_hc(lw.mlp_hc, R, true);
            enc_moe(lw.moe, R);
            pending_write = true;
        }

        // 3. Final HC + save sc_h_res -> sc_mtp_h_save + lm_head + argmax/sample_prep!
        enc_hc(W_.final_hc, R, true);
        mm_enc_copy_buf(ctx_, sc_h_res.buf, sc_h_res.offset, sc_mtp_h_save.buf, sc_mtp_h_save.offset, R * 8192ull * 2);
        mm_enc_barrier(ctx_);
        enc_linear(sc_mixed.gpu_addr, W_.lm_head.gpu_addr, sc_logits.gpu_addr, R, Qwen4Config::VOCAB, 2048);
        if (sample_temp > 0.0f) {
            struct { uint32_t R, V; float inv_t; } p{R, Qwen4Config::VOCAB, 1.0f / sample_temp};
            uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
            mm_enc_set_pipeline(ctx_, p_sample_prep);
            mm_argtable_set_addr(at_, 0, sc_logits.gpu_addr);
            mm_argtable_set_addr(at_, 1, sc_samp_ids.gpu_addr);
            mm_argtable_set_addr(at_, 2, sc_samp_logits.gpu_addr);
            mm_argtable_set_addr(at_, 3, sc_samp_cnts.gpu_addr);
            mm_argtable_set_addr(at_, 4, sc_samp_maxv.gpu_addr);
            mm_argtable_set_addr(at_, 5, sc_samp_sumexp.gpu_addr);
            mm_argtable_set_addr(at_, 6, pa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, R, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        } else {
            struct { uint32_t R, V; } p{R, Qwen4Config::VOCAB};
            uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
            mm_enc_set_pipeline(ctx_, p_argmax);
            mm_argtable_set_addr(at_, 0, sc_logits.gpu_addr);
            mm_argtable_set_addr(at_, 1, sc_argmax_ids.gpu_addr);
            mm_argtable_set_addr(at_, 2, pa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, R, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        }
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
        exact_decode_mode_ = false;
        allow_sb_lo_moe_ = false;
        auto t1 = std::chrono::steady_clock::now();

        for (uint32_t b = 0; b < B; ++b) {
            SequenceState& sq = slots_[slot_ids[b]];
            uint32_t Kb = K_arr[b];
            const int32_t* bt = toks_flat + row_off[b];
            sq.pos += Kb;
            if (Kb == 1u) {
                sq.ple_hist[0] = sq.ple_hist[1];
                sq.ple_hist[1] = bt[0];
            } else {
                sq.ple_hist[0] = bt[Kb - 2];
                sq.ple_hist[1] = bt[Kb - 1];
            }
        }
        if (sample_temp <= 0.0f && out_ver_toks) {
            std::memcpy(out_ver_toks, sc_argmax_ids.cpu_ptr, R * sizeof(int32_t));
        }
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    // ---- c4 + d=1..2 Batched MTP Speculative Decode (symmetric wrapper over forward_batch_slots_ragged) ----
    double forward_batch_slots_spec_k(const int* slot_ids, const int32_t* toks_flat, uint32_t B, uint32_t K_win,
                                      int32_t* out_ver_toks, float sample_temp = 0.0f) {
        uint32_t K_arr[MAX_SLOTS];
        for (uint32_t b = 0; b < B; ++b) K_arr[b] = K_win;
        return forward_batch_slots_ragged(slot_ids, toks_flat, K_arr, B, out_ver_toks, sample_temp);
    }

    double forward_batch_slots_spec(const int* slot_ids, const int32_t* cur_toks, const int32_t* draft_toks,
                                    uint32_t B, int32_t* out_ver_toks, float sample_temp = 0.0f) {
        int32_t flat[MAX_SLOTS * 2];
        for (uint32_t b = 0; b < B; ++b) { flat[b * 2 + 0] = cur_toks[b]; flat[b * 2 + 1] = draft_toks[b]; }
        return forward_batch_slots_spec_k(slot_ids, flat, B, 2u, out_ver_toks, sample_temp);
    }

    // Helper: encode 1 batched MTP layer across B slots (with per-slot row count rb[b] & start mtp_pos[b]) -> logits + argmax/top2/sample!
    void enc_mtp_batch_pass(const int* slot_ids, const uint32_t* rb_arr, const uint32_t* pos_arr,
                            uint64_t h_in_addr, uint64_t tok_in_addr, uint32_t B, uint32_t v_draft,
                            uint64_t out_argmax_addr, float sample_temp, bool want_top2 = false,
                            uint32_t samp_row_off = 0, const float* row_inv_t = nullptr, const float* row_u = nullptr) {
        uint32_t row_off[MAX_SLOTS];
        uint32_t R_tot = 0;
        for (uint32_t b = 0; b < B; ++b) { row_off[b] = R_tot; R_tot += rb_arr[b]; }
        {
            struct { uint32_t R, H; float eps; } p{R_tot, 2048, Qwen4Config::RMS_EPS};
            uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
            mm_enc_set_pipeline(ctx_, p_mtp_norm);
            mm_argtable_set_addr(at_, 0, tok_in_addr);
            mm_argtable_set_addr(at_, 1, W_.embed_tokens.gpu_addr);
            mm_argtable_set_addr(at_, 2, h_in_addr);
            mm_argtable_set_addr(at_, 3, W_.mtp.pre_fc_norm_emb.gpu_addr);
            mm_argtable_set_addr(at_, 4, W_.mtp.pre_fc_norm_hid.gpu_addr);
            mm_argtable_set_addr(at_, 5, sc_mtp_ne.gpu_addr);
            mm_argtable_set_addr(at_, 6, sc_mtp_nh.gpu_addr);
            mm_argtable_set_addr(at_, 7, pa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, R_tot, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        }
        enc_linear(sc_mtp_ne.gpu_addr, W_.mtp.fc_emb.gpu_addr, sc_mtp_pe.gpu_addr, R_tot, 2048, 2048);
        enc_linear(sc_mtp_nh.gpu_addr, W_.mtp.fc_hid.gpu_addr, sc_mtp_ph.gpu_addr, R_tot * 4u, 2048, 2048);
        {
            struct { uint32_t R, H; float eps; } p{R_tot, 2048, Qwen4Config::RMS_EPS};
            uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
            mm_enc_set_pipeline(ctx_, p_mtp_fuse);
            mm_argtable_set_addr(at_, 0, sc_mtp_pe.gpu_addr);
            mm_argtable_set_addr(at_, 1, sc_mtp_ph.gpu_addr);
            mm_argtable_set_addr(at_, 2, sc_h_res.gpu_addr);
            mm_argtable_set_addr(at_, 3, pa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, 4, R_tot, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        }
        enc_hc(W_.mtp.layer0.attn_hc, R_tot, false);
        {
            const FullAttnWeights& fa = W_.mtp.layer0.fa;
            enc_linear(sc_mixed.gpu_addr, fa.qkv_proj.gpu_addr, sc_fa_qkv.gpu_addr, R_tot, 9216, 2048);
            if (B >= 4u && R_tot <= 192u) {
                struct {
                    uint64_t k_cache[64], v_cache[64];
                    uint32_t past_len[64];
                    int32_t  rope_pos_offset[64];
                    uint32_t num_splits[64];
                    uint32_t row_slot[192], row_local[192];
                    uint32_t R_tot, max_nsp;
                    float theta, eps, scale;
                    uint32_t pad;
                } mfd{};
                mfd.R_tot = R_tot; mfd.max_nsp = 4u;
                mfd.theta = Qwen4Config::ROPE_THETA; mfd.eps = Qwen4Config::RMS_EPS; mfd.scale = 0.0625f;
                for (uint32_t b = 0; b < B; ++b) {
                    const SequenceState& sq = slots_[slot_ids[b]];
                    uint32_t rb = rb_arr[b];
                    uint32_t kv_len = pos_arr[b] + rb;
                    uint32_t nsp = (kv_len < 256u) ? 4u : ((kv_len < 1024u) ? 8u : NUM_SPLITS);
                    if (nsp > mfd.max_nsp) mfd.max_nsp = nsp;
                    mfd.k_cache[b] = sq.mtp_k.gpu_addr;
                    mfd.v_cache[b] = sq.mtp_v.gpu_addr;
                    mfd.past_len[b] = pos_arr[b];
                    mfd.rope_pos_offset[b] = 0;
                    mfd.num_splits[b] = nsp;
                    for (uint32_t k = 0; k < rb; ++k) {
                        mfd.row_slot[row_off[b] + k] = b;
                        mfd.row_local[row_off[b] + k] = k;
                    }
                }
                uint64_t mfda = mm_push_constants(ctx_, &mfd, sizeof(mfd));
                mm_enc_set_pipeline(ctx_, p_fa_prep_batch);
                mm_argtable_set_addr(at_, 0, sc_fa_qkv.gpu_addr);
                mm_argtable_set_addr(at_, 1, fa.q_norm.gpu_addr);
                mm_argtable_set_addr(at_, 2, fa.k_norm.gpu_addr);
                mm_argtable_set_addr(at_, 3, sc_fa_q.gpu_addr);
                mm_argtable_set_addr(at_, 4, sc_fa_gate.gpu_addr);
                mm_argtable_set_addr(at_, 5, mfda);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, 18, R_tot, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);

                mm_enc_set_pipeline(ctx_, p_fa_split_batch);
                mm_argtable_set_addr(at_, 0, sc_fa_q.gpu_addr);
                mm_argtable_set_addr(at_, 1, sc_fa_part_o.gpu_addr);
                mm_argtable_set_addr(at_, 2, sc_fa_part_m.gpu_addr);
                mm_argtable_set_addr(at_, 3, sc_fa_part_l.gpu_addr);
                mm_argtable_set_addr(at_, 4, mfda);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, 16, mfd.max_nsp, R_tot, 128, 1, 1);
                mm_enc_barrier(ctx_);

                mm_enc_set_pipeline(ctx_, p_fa_red_batch);
                mm_argtable_set_addr(at_, 0, sc_fa_part_o.gpu_addr);
                mm_argtable_set_addr(at_, 1, sc_fa_part_m.gpu_addr);
                mm_argtable_set_addr(at_, 2, sc_fa_part_l.gpu_addr);
                mm_argtable_set_addr(at_, 3, sc_fa_gate.gpu_addr);
                mm_argtable_set_addr(at_, 4, sc_fa_out.gpu_addr);
                mm_argtable_set_addr(at_, 5, mfda);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, 16, R_tot, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            } else {
                mm_enc_set_pipeline(ctx_, p_fa_prep);
                for (uint32_t b = 0; b < B; ++b) {
                    const SequenceState& sq = slots_[slot_ids[b]];
                    uint32_t rb = rb_arr[b], ro = row_off[b];
                    struct { uint32_t R, past_len, max_ctx, L_a; int32_t fork_pos; float theta, eps; int32_t rope_pos_offset; } p{
                        rb, pos_arr[b], sq.max_ctx, rb, 0, Qwen4Config::ROPE_THETA, Qwen4Config::RMS_EPS, 0
                    };
                    uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
                    mm_argtable_set_addr(at_, 0, sc_fa_qkv.gpu_addr + (uint64_t)ro * 9216ull * 2);
                    mm_argtable_set_addr(at_, 1, fa.q_norm.gpu_addr);
                    mm_argtable_set_addr(at_, 2, fa.k_norm.gpu_addr);
                    mm_argtable_set_addr(at_, 3, sc_fa_q.gpu_addr + (uint64_t)ro * 4096ull * 2);
                    mm_argtable_set_addr(at_, 4, sc_fa_gate.gpu_addr + (uint64_t)ro * 4096ull * 2);
                    mm_argtable_set_addr(at_, 5, sq.mtp_k.gpu_addr);
                    mm_argtable_set_addr(at_, 6, sq.mtp_v.gpu_addr);
                    mm_argtable_set_addr(at_, 7, pa);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, 18, rb, 1, 256, 1, 1);
                }
                mm_enc_barrier(ctx_);

                uint32_t nsps[MAX_SLOTS];
                mm_enc_set_pipeline(ctx_, p_fa_dec_split);
                for (uint32_t b = 0; b < B; ++b) {
                    const SequenceState& sq = slots_[slot_ids[b]];
                    uint32_t rb = rb_arr[b], ro = row_off[b];
                    uint32_t kv_len = pos_arr[b] + rb;
                    uint32_t nsp = (kv_len < 256u) ? 4u : ((kv_len < 1024u) ? 8u : NUM_SPLITS);
                    nsps[b] = nsp;
                    struct { uint32_t R, past_len, num_splits, L_a; int32_t fork_pos; float scale; } p{
                        rb, pos_arr[b], nsp, rb, 0, 0.0625f
                    };
                    uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
                    uint64_t po_off = (uint64_t)ro * 16ull * NUM_SPLITS * 256ull * 4;
                    uint64_t pm_off = (uint64_t)ro * 16ull * NUM_SPLITS * 4;
                    mm_argtable_set_addr(at_, 0, sc_fa_q.gpu_addr + (uint64_t)ro * 4096ull * 2);
                    mm_argtable_set_addr(at_, 1, sq.mtp_k.gpu_addr);
                    mm_argtable_set_addr(at_, 2, sq.mtp_v.gpu_addr);
                    mm_argtable_set_addr(at_, 3, sc_fa_part_o.gpu_addr + po_off);
                    mm_argtable_set_addr(at_, 4, sc_fa_part_m.gpu_addr + pm_off);
                    mm_argtable_set_addr(at_, 5, sc_fa_part_l.gpu_addr + pm_off);
                    mm_argtable_set_addr(at_, 6, pa);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, 16, nsp, rb, 128, 1, 1);
                }
                mm_enc_barrier(ctx_);

                mm_enc_set_pipeline(ctx_, p_fa_dec_red);
                for (uint32_t b = 0; b < B; ++b) {
                    uint32_t rb = rb_arr[b], ro = row_off[b];
                    struct { uint32_t R, past_len, num_splits, L_a; int32_t fork_pos; float scale; } p{
                        rb, pos_arr[b], nsps[b], rb, 0, 0.0625f
                    };
                    uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
                    uint64_t po_off = (uint64_t)ro * 16ull * NUM_SPLITS * 256ull * 4;
                    uint64_t pm_off = (uint64_t)ro * 16ull * NUM_SPLITS * 4;
                    mm_argtable_set_addr(at_, 0, sc_fa_part_o.gpu_addr + po_off);
                    mm_argtable_set_addr(at_, 1, sc_fa_part_m.gpu_addr + pm_off);
                    mm_argtable_set_addr(at_, 2, sc_fa_part_l.gpu_addr + pm_off);
                    mm_argtable_set_addr(at_, 3, sc_fa_gate.gpu_addr + (uint64_t)ro * 4096ull * 2);
                    mm_argtable_set_addr(at_, 4, sc_fa_out.gpu_addr + (uint64_t)ro * 4096ull * 2);
                    mm_argtable_set_addr(at_, 5, pa);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, 16, rb, 1, 256, 1, 1);
                }
                mm_enc_barrier(ctx_);
            }
            enc_linear(sc_fa_out.gpu_addr, fa.o_proj.gpu_addr, sc_branch.gpu_addr, R_tot, 2048, 4096);
        }
        enc_hc(W_.mtp.layer0.mlp_hc, R_tot, true);
        enc_moe(W_.mtp.layer0.moe, R_tot);
        enc_hc(W_.mtp.final_hc, R_tot, true);

        // Gather last row of sc_mixed for each of the B slots -> Q4 lm_head ONCE!
        for (uint32_t b = 0; b < B; ++b) {
            uint32_t last_r = row_off[b] + rb_arr[b] - 1u;
            mm_enc_copy_buf(ctx_, sc_mixed.buf, sc_mixed.offset + (size_t)last_r * 2048ull * 2,
                            sc_mtp_pe.buf, sc_mtp_pe.offset + (size_t)b * 2048ull * 2, 2048ull * 2);
        }
        mm_enc_barrier(ctx_);

        uint32_t V = std::min(v_draft, Q4_DRAFT_V);
        for (uint32_t off_b = 0; off_b < B; off_b += 4u) {
            uint32_t cb = std::min(4u, B - off_b);
            uint64_t x_a = sc_mtp_pe.gpu_addr + (uint64_t)off_b * 2048ull * 2ull;
            uint64_t y_a = sc_logits.gpu_addr + (uint64_t)off_b * (uint64_t)V * 2ull;
            if (cb == 1u) {
                struct { uint32_t R, O, K, flags; } p{1, V, 2048, 0};
                uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
                mm_enc_set_pipeline(ctx_, p_gemv_q4_r1);
                mm_argtable_set_addr(at_, 0, x_a);
                mm_argtable_set_addr(at_, 1, q4_lm_qs.gpu_addr);
                mm_argtable_set_addr(at_, 2, q4_lm_sm.gpu_addr);
                mm_argtable_set_addr(at_, 3, y_a);
                mm_argtable_set_addr(at_, 4, pa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, (V + 7u) >> 3, 1, 1, 64, 1, 1);
            } else if (cb == 2u) {
                struct { uint32_t R, O, K, flags; } p{2, V, 2048, 0};
                uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
                mm_enc_set_pipeline(ctx_, p_gemv_q4_r2);
                mm_argtable_set_addr(at_, 0, x_a);
                mm_argtable_set_addr(at_, 1, q4_lm_qs.gpu_addr);
                mm_argtable_set_addr(at_, 2, q4_lm_sm.gpu_addr);
                mm_argtable_set_addr(at_, 3, y_a);
                mm_argtable_set_addr(at_, 4, pa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, (V + 3u) >> 2, 1, 1, 64, 1, 1);
            } else {
                struct { uint32_t R, O, K, flags; } p{4, V, 2048, 0};
                uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
                mm_enc_set_pipeline(ctx_, p_gemv_q4_r4);
                mm_argtable_set_addr(at_, 0, x_a);
                mm_argtable_set_addr(at_, 1, q4_lm_qs.gpu_addr);
                mm_argtable_set_addr(at_, 2, q4_lm_sm.gpu_addr);
                mm_argtable_set_addr(at_, 3, y_a);
                mm_argtable_set_addr(at_, 4, pa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, (V + 3u) >> 2, 1, 1, 64, 1, 1);
            }
        }
        mm_enc_barrier(ctx_);
        if (sample_temp > 0.0f && row_inv_t != nullptr && row_u != nullptr) {
            struct { uint32_t R, V, off, pad; float inv_t[64], u[64]; } p{B, V, samp_row_off, 0u, {}, {}};
            for (uint32_t b = 0; b < B; ++b) { p.inv_t[b] = row_inv_t[b]; p.u[b] = row_u[b]; }
            uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
            mm_enc_set_pipeline(ctx_, p_sample_prep_pick);
            mm_argtable_set_addr(at_, 0, sc_logits.gpu_addr);
            mm_argtable_set_addr(at_, 1, sc_samp_ids.gpu_addr);
            mm_argtable_set_addr(at_, 2, sc_samp_logits.gpu_addr);
            mm_argtable_set_addr(at_, 3, sc_samp_cnts.gpu_addr);
            mm_argtable_set_addr(at_, 4, sc_samp_maxv.gpu_addr);
            mm_argtable_set_addr(at_, 5, sc_samp_sumexp.gpu_addr);
            mm_argtable_set_addr(at_, 6, out_argmax_addr);
            mm_argtable_set_addr(at_, 7, pa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        } else if (sample_temp > 0.0f) {
            struct { uint32_t R, V; float inv_t; } p{B, V, 1.0f / sample_temp};
            uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
            mm_enc_set_pipeline(ctx_, p_sample_prep);
            mm_argtable_set_addr(at_, 0, sc_logits.gpu_addr);
            mm_argtable_set_addr(at_, 1, sc_samp_ids.gpu_addr);
            mm_argtable_set_addr(at_, 2, sc_samp_logits.gpu_addr);
            mm_argtable_set_addr(at_, 3, sc_samp_cnts.gpu_addr);
            mm_argtable_set_addr(at_, 4, sc_samp_maxv.gpu_addr);
            mm_argtable_set_addr(at_, 5, sc_samp_sumexp.gpu_addr);
            mm_argtable_set_addr(at_, 6, pa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        } else if (want_top2) {
            struct { uint32_t R, V; } p{B, V};
            uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
            mm_enc_set_pipeline(ctx_, p_argmax_top2);
            mm_argtable_set_addr(at_, 0, sc_logits.gpu_addr);
            mm_argtable_set_addr(at_, 1, out_argmax_addr);
            mm_argtable_set_addr(at_, 2, sc_argmax_top2.gpu_addr);
            mm_argtable_set_addr(at_, 3, sc_argmax_p1.gpu_addr);
            mm_argtable_set_addr(at_, 4, sc_argmax_p2.gpu_addr);
            mm_argtable_set_addr(at_, 5, pa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        } else {
            struct { uint32_t R, V; } p{B, V};
            uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
            mm_enc_set_pipeline(ctx_, p_argmax);
            mm_argtable_set_addr(at_, 0, sc_logits.gpu_addr);
            mm_argtable_set_addr(at_, 1, out_argmax_addr);
            mm_argtable_set_addr(at_, 2, pa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        }
    }

    // Batched rollback + d_steps (1 or 2) batched MTP drafts across all B=1..4 slots in ONE CB (for T==0)!
    // out_drafts is [B * d_steps] laid out as step0[0..B-1], step1[0..B-1] (or [B] if d_steps==1).
    double rollback_and_draft_batch_k(const int* slot_ids, const bool* need_rb, const uint32_t* keep_m,
                                      const uint32_t* h_src_off, const int32_t* sync_toks_flat,
                                      uint32_t B, uint32_t v_draft, int d_steps, int32_t* out_drafts,
                                      float sample_temp = 0.0f) {
        uint32_t row_off[MAX_SLOTS], pos0[MAX_SLOTS], pos1[MAX_SLOTS], rb1[MAX_SLOTS];
        uint32_t R_tot = 0;
        for (uint32_t b = 0; b < B; ++b) {
            row_off[b] = R_tot;
            R_tot += keep_m[b];
            pos0[b] = slots_[slot_ids[b]].mtp_pos;
            pos1[b] = pos0[b] + keep_m[b];
            rb1[b] = 1u;
        }
        std::memcpy(sc_mtp_tok.cpu_ptr, sync_toks_flat, R_tot * sizeof(int32_t));

        auto t0 = std::chrono::steady_clock::now();
        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);

        for (uint32_t b = 0; b < B; ++b) {
            if (need_rb[b]) enc_rollback_replay_slot(slot_ids[b], keep_m[b]);
        }
        for (uint32_t b = 0; b < B; ++b) {
            mm_enc_copy_buf(ctx_, sc_mtp_h_save.buf, sc_mtp_h_save.offset + (size_t)h_src_off[b] * 8192ull * 2,
                            sc_mtp_h_backlog.buf, sc_mtp_h_backlog.offset + (size_t)row_off[b] * 8192ull * 2,
                            (size_t)keep_m[b] * 8192ull * 2);
        }
        mm_enc_barrier(ctx_);

        // Step 0 across all B slots -> sc_argmax_ids[0..B-1] (or sc_samp_* if sample_temp > 0)
        enc_mtp_batch_pass(slot_ids, keep_m, pos0, sc_mtp_h_backlog.gpu_addr, sc_mtp_tok.gpu_addr,
                           B, v_draft, sc_argmax_ids.gpu_addr, sample_temp);

        // Save step-0 last hidden states into sc_mtp_h_tree[0..B-1] for step 1!
        if (d_steps >= 2) {
            for (uint32_t b = 0; b < B; ++b) {
                uint32_t last_r = row_off[b] + keep_m[b] - 1u;
                mm_enc_copy_buf(ctx_, sc_h_res.buf, sc_h_res.offset + (size_t)last_r * 8192ull * 2,
                                sc_mtp_h_tree.buf, sc_mtp_h_tree.offset + (size_t)b * 8192ull * 2, 8192ull * 2);
            }
            mm_enc_barrier(ctx_);
            if (sample_temp <= 0.0f) {
                // Greedy step 1 in the EXACT SAME single MTL4CommandBuffer!
                enc_mtp_batch_pass(slot_ids, rb1, pos1, sc_mtp_h_tree.gpu_addr, sc_argmax_ids.gpu_addr,
                                   B, v_draft, sc_argmax_ids.gpu_addr + (uint64_t)B * sizeof(int32_t), 0.0f);
            }
        }
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
        auto t1 = std::chrono::steady_clock::now();

        for (uint32_t b = 0; b < B; ++b) slots_[slot_ids[b]].mtp_pos += keep_m[b];
        if (sample_temp <= 0.0f && out_drafts) {
            std::memcpy(out_drafts, sc_argmax_ids.cpu_ptr, (size_t)B * (size_t)d_steps * sizeof(int32_t));
        }
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    // Stochastic step-1 batched draft (called after CPU samples step-0 tokens into tok_step0[0..B-1]!)
    double draft_batch_step1_stochastic(const int* slot_ids, const int32_t* tok_step0,
                                        uint32_t B, uint32_t v_draft, float sample_temp) {
        uint32_t rb1[MAX_SLOTS], pos1[MAX_SLOTS];
        for (uint32_t b = 0; b < B; ++b) { rb1[b] = 1u; pos1[b] = slots_[slot_ids[b]].mtp_pos; }
        std::memcpy(sc_mtp_tok.cpu_ptr, tok_step0, B * sizeof(int32_t));
        auto t0 = std::chrono::steady_clock::now();
        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        enc_mtp_batch_pass(slot_ids, rb1, pos1, sc_mtp_h_tree.gpu_addr, sc_mtp_tok.gpu_addr,
                           B, v_draft, sc_argmax_ids.gpu_addr, sample_temp);
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
        auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    // Move 37 R3: Batched rollback + step-0 draft (saving last h_res into sc_mtp_h_tree[0..B-1] and returning exact p1[0..B-1]!)
    double rollback_and_draft_batch_step0(const int* slot_ids, const bool* need_rb, const uint32_t* keep_m,
                                          const uint32_t* h_src_off, const int32_t* sync_toks_flat,
                                          uint32_t B, uint32_t v_draft, int32_t* out_toks, float* out_p1,
                                          float sample_temp = 0.0f) {
        uint32_t row_off[MAX_SLOTS], pos0[MAX_SLOTS];
        uint32_t R_tot = 0;
        for (uint32_t b = 0; b < B; ++b) {
            row_off[b] = R_tot;
            R_tot += keep_m[b];
            pos0[b] = slots_[slot_ids[b]].mtp_pos;
        }
        std::memcpy(sc_mtp_tok.cpu_ptr, sync_toks_flat, R_tot * sizeof(int32_t));

        auto t0 = std::chrono::steady_clock::now();
        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);

        for (uint32_t b = 0; b < B; ++b) {
            if (need_rb[b]) enc_rollback_replay_slot(slot_ids[b], keep_m[b]);
        }
        for (uint32_t b = 0; b < B; ++b) {
            mm_enc_copy_buf(ctx_, sc_mtp_h_save.buf, sc_mtp_h_save.offset + (size_t)h_src_off[b] * 8192ull * 2,
                            sc_mtp_h_backlog.buf, sc_mtp_h_backlog.offset + (size_t)row_off[b] * 8192ull * 2,
                            (size_t)keep_m[b] * 8192ull * 2);
        }
        mm_enc_barrier(ctx_);

        enc_mtp_batch_pass(slot_ids, keep_m, pos0, sc_mtp_h_backlog.gpu_addr, sc_mtp_tok.gpu_addr,
                           B, v_draft, sc_argmax_ids.gpu_addr, sample_temp, sample_temp <= 0.0f);

        for (uint32_t b = 0; b < B; ++b) {
            uint32_t last_r = row_off[b] + keep_m[b] - 1u;
            mm_enc_copy_buf(ctx_, sc_h_res.buf, sc_h_res.offset + (size_t)last_r * 8192ull * 2,
                            sc_mtp_h_tree.buf, sc_mtp_h_tree.offset + (size_t)b * 8192ull * 2, 8192ull * 2);
        }
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
        auto t1 = std::chrono::steady_clock::now();

        for (uint32_t b = 0; b < B; ++b) slots_[slot_ids[b]].mtp_pos += keep_m[b];
        if (sample_temp <= 0.0f) {
            if (out_toks) std::memcpy(out_toks, sc_argmax_ids.cpu_ptr, (size_t)B * sizeof(int32_t));
            if (out_p1)   std::memcpy(out_p1,   sc_argmax_p1.cpu_ptr,  (size_t)B * sizeof(float));
        }
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    // Move 37 R3: Batched conditional draft for a subset of slots (orig_b[0..n_sub-1]) at mtp_pos + step_off!
    double draft_batch_subset_step(const int* sub_slot_ids, const uint32_t* orig_b_idx, const int32_t* tok_in,
                                   uint32_t n_sub, uint32_t step_off, uint32_t v_draft,
                                   int32_t* out_toks, float* out_p1, float sample_temp = 0.0f, bool save_h_back = true) {
        uint32_t rb1[MAX_SLOTS], pos_arr[MAX_SLOTS];
        for (uint32_t j = 0; j < n_sub; ++j) {
            rb1[j] = 1u;
            pos_arr[j] = slots_[sub_slot_ids[j]].mtp_pos + step_off;
        }
        std::memcpy(sc_mtp_tok.cpu_ptr, tok_in, n_sub * sizeof(int32_t));

        auto t0 = std::chrono::steady_clock::now();
        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        for (uint32_t j = 0; j < n_sub; ++j) {
            mm_enc_copy_buf(ctx_, sc_mtp_h_tree.buf, sc_mtp_h_tree.offset + (size_t)orig_b_idx[j] * 8192ull * 2,
                            sc_mtp_h_backlog.buf, sc_mtp_h_backlog.offset + (size_t)j * 8192ull * 2, 8192ull * 2);
        }
        mm_enc_barrier(ctx_);
        enc_mtp_batch_pass(sub_slot_ids, rb1, pos_arr, sc_mtp_h_backlog.gpu_addr, sc_mtp_tok.gpu_addr,
                           n_sub, v_draft, sc_argmax_ids.gpu_addr, sample_temp, sample_temp <= 0.0f);
        if (save_h_back) {
            for (uint32_t j = 0; j < n_sub; ++j) {
                mm_enc_copy_buf(ctx_, sc_h_res.buf, sc_h_res.offset + (size_t)j * 8192ull * 2,
                                sc_mtp_h_tree.buf, sc_mtp_h_tree.offset + (size_t)orig_b_idx[j] * 8192ull * 2, 8192ull * 2);
            }
        }
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
        auto t1 = std::chrono::steady_clock::now();

        if (sample_temp <= 0.0f) {
            if (out_toks) std::memcpy(out_toks, sc_argmax_ids.cpu_ptr, (size_t)n_sub * sizeof(int32_t));
            if (out_p1)   std::memcpy(out_p1,   sc_argmax_p1.cpu_ptr,  (size_t)n_sub * sizeof(float));
        }
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    // Move 37 R3: Single-CB Ragged R* Batched Rollback + Draft (d_target[b] in {1,2,3}, ZERO extra CB roundtrips!)
    // Supports BOTH T==0 (greedy) AND T>0 (GPU-sampled exact Leviathan-Chen in 1 SINGLE CB)!
    // out_drafts_flat has stride 3 per slot: [B * 3]. When sample_temp > 0, samp_row_map_out[b*3 + k] gives sc_samp_* row!
    double rollback_and_draft_batch_ragged_1cb(const int* slot_ids, const bool* need_rb, const uint32_t* keep_m,
                                               const uint32_t* h_src_off, const int32_t* sync_toks_flat,
                                               const int* d_target, uint32_t B, uint32_t v_draft,
                                               int32_t* out_drafts_flat,
                                               float sample_temp = 0.0f, const float* slot_inv_t = nullptr,
                                               const float* slot_u_flat = nullptr, uint32_t* samp_row_map_out = nullptr) {
        uint32_t row_off[MAX_SLOTS], pos0[MAX_SLOTS], pos1[MAX_SLOTS], pos2[MAX_SLOTS], rb1[MAX_SLOTS];
        uint32_t R_tot = 0;
        int sub1_sids[MAX_SLOTS], sub2_sids[MAX_SLOTS];
        uint32_t sub1_orig[MAX_SLOTS], sub2_orig[MAX_SLOTS], sub2_s1idx[MAX_SLOTS];
        float inv0[MAX_SLOTS] = {}, inv1[MAX_SLOTS] = {}, inv2[MAX_SLOTS] = {};
        float u0[MAX_SLOTS] = {}, u1[MAX_SLOTS] = {}, u2[MAX_SLOTS] = {};
        uint32_t n1 = 0, n2 = 0;
        for (uint32_t b = 0; b < B; ++b) {
            if (d_target[b] >= 2) n1++;
            if (d_target[b] >= 3) n2++;
        }
        const uint32_t off1 = B;
        const uint32_t off2 = B + n1;
        n1 = 0; n2 = 0;
        for (uint32_t b = 0; b < B; ++b) {
            row_off[b] = R_tot;
            R_tot += keep_m[b];
            pos0[b] = slots_[slot_ids[b]].mtp_pos;
            rb1[b] = 1u;
            if (slot_inv_t) inv0[b] = slot_inv_t[b];
            if (slot_u_flat) u0[b] = slot_u_flat[b * 3 + 0];
            if (samp_row_map_out) samp_row_map_out[b * 3 + 0] = b;
            if (d_target[b] >= 2) {
                uint32_t s1_i = n1;
                sub1_sids[n1] = slot_ids[b];
                sub1_orig[n1] = b;
                pos1[n1] = pos0[b] + keep_m[b];
                if (slot_inv_t) inv1[n1] = slot_inv_t[b];
                if (slot_u_flat) u1[n1] = slot_u_flat[b * 3 + 1];
                if (samp_row_map_out) samp_row_map_out[b * 3 + 1] = off1 + n1;
                n1++;
                if (d_target[b] >= 3) {
                    sub2_sids[n2] = slot_ids[b];
                    sub2_orig[n2] = b;
                    sub2_s1idx[n2] = s1_i;
                    pos2[n2] = pos0[b] + keep_m[b] + 1u;
                    if (slot_inv_t) inv2[n2] = slot_inv_t[b];
                    if (slot_u_flat) u2[n2] = slot_u_flat[b * 3 + 2];
                    if (samp_row_map_out) samp_row_map_out[b * 3 + 2] = off2 + n2;
                    n2++;
                }
            }
        }
        std::memcpy(sc_mtp_tok.cpu_ptr, sync_toks_flat, R_tot * sizeof(int32_t));
        const bool stoch = (sample_temp > 0.0f && slot_inv_t != nullptr && slot_u_flat != nullptr);

        allow_sb_lo_moe_ = true;
        auto t0 = std::chrono::steady_clock::now();
        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);

        // Move 37 R6: 2-Barrier Parallel Batch Rollback across ALL rejecting slots (up to 64 barriers -> 2 barriers!)
        {
            uint32_t rb_idx[MAX_SLOTS], rb_off[MAX_SLOTS];
            uint32_t n_rb = 0, rb_R_tot = 0;
            for (uint32_t b = 0; b < B; ++b) {
                if (need_rb[b]) {
                    rb_idx[n_rb] = b;
                    rb_off[n_rb] = rb_R_tot;
                    rb_R_tot += keep_m[b];
                    n_rb++;
                }
            }
            if (n_rb == 1u) {
                enc_rollback_replay_slot(slot_ids[rb_idx[0]], keep_m[rb_idx[0]]);
            } else if (n_rb >= 2u && 30u * rb_R_tot <= MAX_CHUNK) {
                // Barrier 1: ALL n_rb PLE convs + ALL n_rb*30 GDN convs + ALL n_rb*30 GDN gb in parallel!
                for (uint32_t ri = 0; ri < n_rb; ++ri) {
                    uint32_t b = rb_idx[ri];
                    SequenceState& sq = slots_[slot_ids[b]];
                    uint32_t km = keep_m[b];
                    struct { uint32_t R, C, L_a, fork_pos, use_map, row_map[8], chk_r; } pp{
                        km, 8192, km, 0, 2u, {0,1,2,3,4,5,6,7}, 0u
                    };
                    uint64_t pap = mm_push_constants(ctx_, &pp, sizeof(pp));
                    mm_enc_set_pipeline(ctx_, p_ple_conv);
                    mm_argtable_set_addr(at_, 0, sq.ple_conv.gpu_addr);
                    mm_argtable_set_addr(at_, 1, sq.ple_conv.gpu_addr);
                    mm_argtable_set_addr(at_, 2, sq.ver_ple_nc.gpu_addr);
                    mm_argtable_set_addr(at_, 3, sq.ver_ple_gv.gpu_addr);
                    mm_argtable_set_addr(at_, 4, W_.ple.conv_w.gpu_addr);
                    mm_argtable_set_addr(at_, 5, sc_h_res.gpu_addr);
                    mm_argtable_set_addr(at_, 6, pap);
                    mm_argtable_set_addr(at_, 7, sq.ple_conv.gpu_addr);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, 32, 1, 1, 256, 1, 1);

                    struct { uint32_t R, C, stride, L_a, fork_pos, use_map, row_map[8], chk_r; } pc{
                        km, 8192, 12352, km, 0, 2u, {0,1,2,3,4,5,6,7}, 0u
                    };
                    uint64_t pac = mm_push_constants(ctx_, &pc, sizeof(pc));
                    mm_enc_set_pipeline(ctx_, p_gdn_conv);
                    for (uint32_t l = 0; l < Qwen4Config::NUM_LAYERS; ++l) {
                        if (W_.layers[l].is_full) continue;
                        int gs = gdn_slot_[l];
                        const GDNWeights& g = W_.layers[l].gdn;
                        uint64_t base_r = (uint64_t)gs * rb_R_tot + rb_off[ri];
                        mm_argtable_set_addr(at_, 0, sq.ver_gdn_qkvzba[gs].gpu_addr);
                        mm_argtable_set_addr(at_, 1, sq.gdn_conv[gs].gpu_addr);
                        mm_argtable_set_addr(at_, 2, sq.gdn_conv[gs].gpu_addr);
                        mm_argtable_set_addr(at_, 3, g.conv_w.gpu_addr);
                        mm_argtable_set_addr(at_, 4, sc_gdn_q.gpu_addr + base_r * 2048ull * 2);
                        mm_argtable_set_addr(at_, 5, sc_gdn_k.gpu_addr + base_r * 2048ull * 2);
                        mm_argtable_set_addr(at_, 6, sc_gdn_v.gpu_addr + base_r * 4096ull * 2);
                        mm_argtable_set_addr(at_, 7, pac);
                        mm_enc_set_argtable(ctx_, at_);
                        mm_enc_dispatch_tg(ctx_, 64, 1, 1, 128, 1, 1);
                    }
                    struct { uint32_t R, stride, L_a, fork_pos, use_map, row_map[8]; } pgb{
                        km, 12352, km, 0, 2u, {0,1,2,3,4,5,6,7}
                    };
                    uint64_t pagb = mm_push_constants(ctx_, &pgb, sizeof(pgb));
                    mm_enc_set_pipeline(ctx_, p_gdn_gb);
                    for (uint32_t l = 0; l < Qwen4Config::NUM_LAYERS; ++l) {
                        if (W_.layers[l].is_full) continue;
                        int gs = gdn_slot_[l];
                        const GDNWeights& g = W_.layers[l].gdn;
                        uint64_t base_r = (uint64_t)gs * rb_R_tot + rb_off[ri];
                        mm_argtable_set_addr(at_, 0, sq.ver_gdn_qkvzba[gs].gpu_addr);
                        mm_argtable_set_addr(at_, 1, g.A_log.gpu_addr);
                        mm_argtable_set_addr(at_, 2, g.dt_bias.gpu_addr);
                        mm_argtable_set_addr(at_, 3, sc_gdn_gb.gpu_addr + base_r * 32ull * 8);
                        mm_argtable_set_addr(at_, 4, pagb);
                        mm_enc_set_argtable(ctx_, at_);
                        mm_enc_dispatch_tg(ctx_, km, 1, 1, 32, 1, 1);
                    }
                }
                mm_enc_barrier(ctx_);
                // Barrier 2: ALL n_rb*30 GDN recurrences in parallel!
                mm_enc_set_pipeline(ctx_, p_gdn_rec);
                for (uint32_t ri = 0; ri < n_rb; ++ri) {
                    uint32_t b = rb_idx[ri];
                    SequenceState& sq = slots_[slot_ids[b]];
                    uint32_t km = keep_m[b];
                    struct { uint32_t R, stride, L_a, fork_pos, use_map, row_map[8]; } pr{
                        km, 12352, km, 0, 2u, {0,1,2,3,4,5,6,7}
                    };
                    uint64_t par = mm_push_constants(ctx_, &pr, sizeof(pr));
                    for (uint32_t l = 0; l < Qwen4Config::NUM_LAYERS; ++l) {
                        if (W_.layers[l].is_full) continue;
                        int gs = gdn_slot_[l];
                        uint64_t base_r = (uint64_t)gs * rb_R_tot + rb_off[ri];
                        mm_argtable_set_addr(at_, 0, sc_gdn_q.gpu_addr + base_r * 2048ull * 2);
                        mm_argtable_set_addr(at_, 1, sc_gdn_k.gpu_addr + base_r * 2048ull * 2);
                        mm_argtable_set_addr(at_, 2, sc_gdn_v.gpu_addr + base_r * 4096ull * 2);
                        mm_argtable_set_addr(at_, 3, sc_gdn_gb.gpu_addr + base_r * 32ull * 8);
                        mm_argtable_set_addr(at_, 4, sq.gdn_ssm[gs].gpu_addr);
                        mm_argtable_set_addr(at_, 5, sq.gdn_ssm[gs].gpu_addr);
                        mm_argtable_set_addr(at_, 6, sc_gdn_y.gpu_addr);
                        mm_argtable_set_addr(at_, 7, par);
                        mm_enc_set_argtable(ctx_, at_);
                        mm_enc_dispatch_tg(ctx_, 32, 32, 1, 128, 1, 1);
                    }
                }
                mm_enc_barrier(ctx_);
            } else {
                for (uint32_t ri = 0; ri < n_rb; ++ri) {
                    enc_rollback_replay_slot(slot_ids[rb_idx[ri]], keep_m[rb_idx[ri]]);
                }
            }
        }
        for (uint32_t b = 0; b < B; ++b) {
            mm_enc_copy_buf(ctx_, sc_mtp_h_save.buf, sc_mtp_h_save.offset + (size_t)h_src_off[b] * 8192ull * 2,
                            sc_mtp_h_backlog.buf, sc_mtp_h_backlog.offset + (size_t)row_off[b] * 8192ull * 2,
                            (size_t)keep_m[b] * 8192ull * 2);
        }
        mm_enc_barrier(ctx_);

        // Step 0 across all B slots -> sc_argmax_ids[0..B-1] (& sc_samp_*[0..B-1] if stoch!)
        enc_mtp_batch_pass(slot_ids, keep_m, pos0, sc_mtp_h_backlog.gpu_addr, sc_mtp_tok.gpu_addr,
                           B, v_draft, sc_argmax_ids.gpu_addr, stoch ? sample_temp : 0.0f, false,
                           0u, stoch ? inv0 : nullptr, stoch ? u0 : nullptr);

        if (n1 > 0) {
            for (uint32_t j = 0; j < n1; ++j) {
                uint32_t b = sub1_orig[j];
                uint32_t last_r = row_off[b] + keep_m[b] - 1u;
                mm_enc_copy_buf(ctx_, sc_h_res.buf, sc_h_res.offset + (size_t)last_r * 8192ull * 2,
                                sc_mtp_h_tree.buf, sc_mtp_h_tree.offset + (size_t)j * 8192ull * 2, 8192ull * 2);
                mm_enc_copy_buf(ctx_, sc_argmax_ids.buf, sc_argmax_ids.offset + (size_t)b * sizeof(int32_t),
                                sc_mtp_tok.buf, sc_mtp_tok.offset + (size_t)j * sizeof(int32_t), sizeof(int32_t));
            }
            mm_enc_barrier(ctx_);
            // Step 1 -> sc_argmax_ids[off1 .. off1+n1-1] (& sc_samp_*[off1 .. off1+n1-1] if stoch!)
            enc_mtp_batch_pass(sub1_sids, rb1, pos1, sc_mtp_h_tree.gpu_addr, sc_mtp_tok.gpu_addr,
                               n1, v_draft, sc_argmax_ids.gpu_addr + (uint64_t)off1 * sizeof(int32_t),
                               stoch ? sample_temp : 0.0f, false,
                               off1, stoch ? inv1 : nullptr, stoch ? u1 : nullptr);

            if (n2 > 0) {
                for (uint32_t j = 0; j < n2; ++j) {
                    uint32_t s1_i = sub2_s1idx[j];
                    mm_enc_copy_buf(ctx_, sc_h_res.buf, sc_h_res.offset + (size_t)s1_i * 8192ull * 2,
                                    sc_mtp_h_backlog.buf, sc_mtp_h_backlog.offset + (size_t)j * 8192ull * 2, 8192ull * 2);
                    mm_enc_copy_buf(ctx_, sc_argmax_ids.buf, sc_argmax_ids.offset + (size_t)(off1 + s1_i) * sizeof(int32_t),
                                    sc_mtp_tok.buf, sc_mtp_tok.offset + (size_t)j * sizeof(int32_t), sizeof(int32_t));
                }
                mm_enc_barrier(ctx_);
                // Step 2 -> sc_argmax_ids[off2 .. off2+n2-1] (& sc_samp_*[off2 .. off2+n2-1] if stoch!)
                enc_mtp_batch_pass(sub2_sids, rb1, pos2, sc_mtp_h_backlog.gpu_addr, sc_mtp_tok.gpu_addr,
                                   n2, v_draft, sc_argmax_ids.gpu_addr + (uint64_t)off2 * sizeof(int32_t),
                                   stoch ? sample_temp : 0.0f, false,
                                   off2, stoch ? inv2 : nullptr, stoch ? u2 : nullptr);
            }
        }

        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
        auto t1 = std::chrono::steady_clock::now();

        for (uint32_t b = 0; b < B; ++b) slots_[slot_ids[b]].mtp_pos += keep_m[b];
        const int32_t* ids = static_cast<const int32_t*>(sc_argmax_ids.cpu_ptr);
        for (uint32_t b = 0; b < B; ++b) out_drafts_flat[b * 3 + 0] = ids[b];
        for (uint32_t j = 0; j < n1; ++j) out_drafts_flat[sub1_orig[j] * 3 + 1] = ids[off1 + j];
        for (uint32_t j = 0; j < n2; ++j) out_drafts_flat[sub2_orig[j] * 3 + 2] = ids[off2 + j];
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    double rollback_and_draft_batch(const int* slot_ids, const bool* need_rb, const uint32_t* keep_m,
                                    const uint32_t* h_src_off, const int32_t* sync_toks_flat,
                                    uint32_t B, uint32_t v_draft, int32_t* out_drafts,
                                    float sample_temp = 0.0f) {
        return rollback_and_draft_batch_k(slot_ids, need_rb, keep_m, h_src_off, sync_toks_flat,
                                          B, v_draft, 1, out_drafts, sample_temp);
    }
};

} // namespace qwen4
