#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <unordered_map>
#include <vector>

#include "engine.hpp"

namespace {

static inline uint64_t hash_ng(const int32_t* p, int n) {
    uint64_t h = 0x9E3779B97F4A7C15ull ^ (uint64_t)n;
    for (int i = 0; i < n; ++i) {
        h ^= (uint64_t)(uint32_t)p[i] + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
        h *= 0xBF58476D1CE4E5B9ull;
    }
    return h;
}

struct SlotRuntime {
    bool active = false;
    bool is_mm = false;
    int32_t cur_tok = 0;
    int32_t drafts[128] = {};
    int32_t num_drafts = 0;
    bool last_was_pld = false;
    int pld_cooldown = 0;
    int pld_streak = 0;
    float acc_ema = 2.0f;       // Online streak/acceptance EMA (zero-CB adaptive depth!)
    float p_acc = 0.68f;        // Per-token acceptance probability EMA for Move 37 HETERO_BATCH!
    int last_acc = 2;
    int last_d = 3;
    qwen4::Qwen4Engine::DistBuf draft_dists[8];
    uint64_t rng = 0x9E3779B97F4A7C15ull;
    float temp = 0.0f;
    int32_t top_k = 0;
    float top_p = 1.0f;
    std::vector<uint8_t> h_last;     // [8192] BF16 saved after prefill
    // Per-slot Lazy Flat Prompt-Only 8-gram / 6-gram PLD + Full-History 4-gram Suffix Copy (greedy-only!)
    std::vector<int32_t> prompt_toks;
    std::vector<uint64_t> ng10_keys;
    std::vector<uint32_t> ng10_vals;
    std::vector<uint64_t> ng8_keys;
    std::vector<uint32_t> ng8_vals;
    std::vector<uint64_t> ng6_keys;
    std::vector<uint32_t> ng6_vals;
    uint32_t ng_mask = 0;
    bool pld_indexed = false;
    std::vector<int32_t> hist;
    std::vector<int32_t> backlog_toks;
    std::vector<uint8_t> backlog_h;  // [backlog_toks.size() * 8192 * 2] BF16
    bool has_mtp_primed = false;

    void ensure_prompt_indexed() {
        if (pld_indexed) return;
        pld_indexed = true;
        size_t n = prompt_toks.size();
        if (n < 16) return;
        size_t start = (n > 16384) ? (n - 16384) : 0;
        size_t span = n - start;
        uint32_t cap = 64;
        while (cap < span * 2u) cap <<= 1;
        ng_mask = cap - 1u;
        ng10_keys.assign(cap, 0ull);
        ng10_vals.assign(cap, 0u);
        ng8_keys.assign(cap, 0ull);
        ng8_vals.assign(cap, 0u);
        ng6_keys.assign(cap, 0ull);
        ng6_vals.assign(cap, 0u);
        const int32_t* ids = prompt_toks.data();
        for (size_t i = start; i + 10 <= n; ++i) {
            uint64_t h = hash_ng(ids + i, 10);
            if (h == 0ull) h = 1ull;
            uint32_t idx = (uint32_t)h & ng_mask;
            while (ng10_keys[idx] != 0ull && ng10_keys[idx] != h) idx = (idx + 1u) & ng_mask;
            ng10_keys[idx] = h;
            ng10_vals[idx] = (uint32_t)(i + 10);
        }
        for (size_t i = start; i + 8 <= n; ++i) {
            uint64_t h = hash_ng(ids + i, 8);
            if (h == 0ull) h = 1ull;
            uint32_t idx = (uint32_t)h & ng_mask;
            while (ng8_keys[idx] != 0ull && ng8_keys[idx] != h) idx = (idx + 1u) & ng_mask;
            ng8_keys[idx] = h;
            ng8_vals[idx] = (uint32_t)(i + 8);
        }
        for (size_t i = start; i + 6 <= n; ++i) {
            uint64_t h = hash_ng(ids + i, 6);
            if (h == 0ull) h = 1ull;
            uint32_t idx = (uint32_t)h & ng_mask;
            while (ng6_keys[idx] != 0ull && ng6_keys[idx] != h) idx = (idx + 1u) & ng_mask;
            ng6_keys[idx] = h;
            ng6_vals[idx] = (uint32_t)(i + 6);
        }
    }

    uint32_t lookup_ng(const std::vector<uint64_t>& keys, const std::vector<uint32_t>& vals, const int32_t* p, int n) const {
        if (keys.empty()) return 0u;
        uint64_t h = hash_ng(p, n);
        if (h == 0ull) h = 1ull;
        uint32_t idx = (uint32_t)h & ng_mask;
        while (keys[idx] != 0ull) {
            if (keys[idx] == h) return vals[idx];
            idx = (idx + 1u) & ng_mask;
        }
        return 0u;
    }
};

struct Q4MHandle {
    qwen4::Qwen4Engine eng;
    SlotRuntime rt[qwen4::Qwen4Engine::MAX_SLOTS];
    uint64_t stat_cycles = 0;
    uint64_t stat_proposed = 0;
    uint64_t stat_accepted = 0;
    uint64_t stat_emitted = 0;
};

static void flush_slot_backlog_kv_only(qwen4::Qwen4Engine& eng, SlotRuntime& r, int slot, uint32_t v_draft, size_t keep_tail = 0) {
    if (r.backlog_toks.size() <= keep_tail) return;
    size_t total_flush = r.backlog_toks.size() - keep_tail;
    size_t off = 0;
    while (off < total_flush) {
        uint32_t n = (uint32_t)std::min<size_t>(qwen4::Qwen4Engine::MAX_VERIFY_R, total_flush - off);
        std::memcpy(eng.sc_mtp_h_backlog.cpu_ptr, r.backlog_h.data() + off * 8192ull * 2ull, (size_t)n * 8192ull * 2ull);
        std::memcpy(eng.sc_mtp_tok.cpu_ptr, r.backlog_toks.data() + off, n * sizeof(int32_t));
        mm_cmd_begin(eng.ctx_);
        mm_enc_begin(eng.ctx_);
        eng.enc_mtp_forward(eng.sc_mtp_h_backlog.gpu_addr, eng.sc_mtp_tok.gpu_addr, n,
                            eng.slots_[slot].mtp_pos, v_draft, 0, true, 1, false, 0, 0, 0.0f, slot);
        mm_enc_end(eng.ctx_);
        mm_cmd_submit_and_wait(eng.ctx_, nullptr);
        eng.slots_[slot].mtp_pos += n;
        off += n;
    }
    if (keep_tail == 0) {
        r.backlog_toks.clear();
        r.backlog_h.clear();
    } else {
        r.backlog_toks.erase(r.backlog_toks.begin(), r.backlog_toks.begin() + (ptrdiff_t)total_flush);
        r.backlog_h.erase(r.backlog_h.begin(), r.backlog_h.begin() + (ptrdiff_t)(total_flush * 8192ull * 2ull));
    }
}

} // namespace

extern "C" {

void* q4m_create(const char* model_dir, const char* metallib_path, uint32_t max_ctx) {
    auto* h = new Q4MHandle();
    if (!h->eng.init(model_dir, metallib_path, max_ctx)) {
        delete h;
        return nullptr;
    }
    for (uint32_t s = 0; s < qwen4::Qwen4Engine::MAX_SLOTS; ++s) {
        h->rt[s].h_last.resize(8192ull * 2ull);
    }
    return h;
}

void q4m_destroy(void* handle) {
    if (!handle) return;
    delete static_cast<Q4MHandle*>(handle);
}

int32_t q4m_max_slots() {
    return (int32_t)qwen4::Qwen4Engine::MAX_SLOTS;
}

uint32_t q4m_max_ctx(void* handle) {
    if (!handle) return 0u;
    return static_cast<Q4MHandle*>(handle)->eng.global_max_ctx_;
}

int32_t q4m_can_admit(void* handle, uint32_t need_toks) {
    if (!handle) return 0;
    return static_cast<Q4MHandle*>(handle)->eng.can_acquire_slot_kv(need_toks) ? 1 : 0;
}

void q4m_get_stats(void* handle, uint64_t* cycles, uint64_t* proposed, uint64_t* accepted, uint64_t* emitted) {
    if (!handle) return;
    auto* h = static_cast<Q4MHandle*>(handle);
    if (cycles)   *cycles   = h->stat_cycles;
    if (proposed) *proposed = h->stat_proposed;
    if (accepted) *accepted = h->stat_accepted;
    if (emitted)  *emitted  = h->stat_emitted;
}

int32_t q4m_slot_prefill_ex(
    void* handle, int32_t slot,
    const int32_t* prompt_ids, uint32_t prompt_len,
    uint32_t max_new_tokens,
    float temp, int32_t top_k, float top_p, uint64_t seed,
    uint32_t* cached_tokens_out, double* prefill_ms_out, int32_t* first_tok_out
) {
    if (!handle || slot < 0 || slot >= (int32_t)qwen4::Qwen4Engine::MAX_SLOTS || prompt_len == 0) return -1;
    auto* h = static_cast<Q4MHandle*>(handle);
    auto& r = h->rt[slot];
    r.active = true;
    r.is_mm = false;
    r.temp = temp;
    r.top_k = top_k;
    r.top_p = top_p;
    r.rng = seed ? seed : (0x9E3779B97F4A7C15ull ^ (uint64_t)prompt_len);
    r.num_drafts = 0;
    r.last_was_pld = false;
    r.pld_cooldown = 0;
    r.pld_streak = 0;
    r.acc_ema = 1.6f;
    r.p_acc = 0.68f;
    r.last_acc = 1;
    r.last_d = 3;
    r.backlog_toks.clear();
    r.backlog_h.clear();
    r.hist.assign(prompt_ids, prompt_ids + prompt_len);
    r.prompt_toks.assign(prompt_ids, prompt_ids + prompt_len);
    r.pld_indexed = false;
    r.ng8_keys.clear();
    r.ng6_keys.clear();

    std::vector<int32_t> prompt(prompt_ids, prompt_ids + prompt_len);
    bool prime_mtp = (prompt_len <= 1024u);
    uint32_t cached = 0;
    double pms = 0.0;
    bool kv_ok = false;
    int32_t first_tok = h->eng.prefill_slot_cached(slot, prompt, prime_mtp, temp, top_k, top_p, r.rng,
                                                   &cached, &pms, 98304, max_new_tokens, &kv_ok);
    if (!kv_ok) {
        r.active = false;
        return -2;
    }

    if (prime_mtp) {
        std::memcpy(r.h_last.data(), h->eng.sc_mtp_h_save.cpu_ptr, 8192ull * 2ull);
        r.has_mtp_primed = true;
    } else {
        uint32_t last_chunk = h->eng.last_prefill_chunk_[slot];
        const uint8_t* h_ptr = static_cast<const uint8_t*>(h->eng.sc_h_res.cpu_ptr) + (size_t)(last_chunk - 1u) * 8192ull * 2ull;
        std::memcpy(r.h_last.data(), h_ptr, 8192ull * 2ull);
        h->eng.slots_[slot].mtp_pos = 0;
        r.has_mtp_primed = true;
    }

    r.cur_tok = first_tok;
    r.hist.push_back(first_tok);

    if (cached_tokens_out) *cached_tokens_out = cached;
    if (prefill_ms_out) *prefill_ms_out = pms;
    if (first_tok_out) *first_tok_out = first_tok;
    return 0;
}

int32_t q4m_slot_prefill(
    void* handle, int32_t slot,
    const int32_t* prompt_ids, uint32_t prompt_len,
    float temp, int32_t top_k, float top_p, uint64_t seed,
    uint32_t* cached_tokens_out, double* prefill_ms_out, int32_t* first_tok_out
) {
    return q4m_slot_prefill_ex(handle, slot, prompt_ids, prompt_len, 2048u,
                               temp, top_k, top_p, seed,
                               cached_tokens_out, prefill_ms_out, first_tok_out);
}

int32_t q4m_slot_prefill_mm(
    void* handle, int32_t slot,
    const int32_t* prompt_ids, uint32_t prompt_len,
    const int32_t* mm_positions, const uint16_t* mm_embeds_bf16, uint32_t num_mm_tokens,
    const int32_t* position_ids_3d, int32_t has_pos3d, int32_t mrope_delta,
    uint32_t max_new_tokens,
    float temp, int32_t top_k, float top_p, uint64_t seed,
    double* prefill_ms_out, int32_t* first_tok_out
) {
    if (!handle || slot < 0 || slot >= (int32_t)qwen4::Qwen4Engine::MAX_SLOTS || prompt_len == 0) return -1;
    auto* h = static_cast<Q4MHandle*>(handle);
    auto& r = h->rt[slot];
    r.active = true;
    r.is_mm = true;
    r.temp = temp;
    r.top_k = top_k;
    r.top_p = top_p;
    r.rng = seed ? seed : (0x9E3779B97F4A7C15ull ^ (uint64_t)prompt_len);
    r.num_drafts = 0;
    r.last_was_pld = false;
    r.pld_cooldown = 0;
    r.pld_streak = 0;
    r.acc_ema = 1.6f;
    r.p_acc = 0.68f;
    r.last_acc = 1;
    r.last_d = 3;
    r.backlog_toks.clear();
    r.backlog_h.clear();
    r.hist.clear();
    r.prompt_toks.clear();
    r.pld_indexed = true; // Disable prompt-lookup over image placeholder runs
    r.ng10_keys.clear();
    r.ng8_keys.clear();
    r.ng6_keys.clear();

    double pms = 0.0;
    bool kv_ok = false;
    int32_t first_tok = h->eng.prefill_slot_mm(
        slot, prompt_ids, prompt_len,
        mm_positions, mm_embeds_bf16, num_mm_tokens,
        position_ids_3d, has_pos3d != 0, mrope_delta,
        temp, top_k, top_p, r.rng, &pms, max_new_tokens, &kv_ok
    );
    if (!kv_ok) {
        r.active = false;
        r.is_mm = false;
        return -2;
    }

    uint32_t last_chunk = h->eng.last_prefill_chunk_[slot];
    const uint8_t* h_ptr = static_cast<const uint8_t*>(h->eng.sc_h_res.cpu_ptr) + (size_t)(last_chunk - 1u) * 8192ull * 2ull;
    std::memcpy(r.h_last.data(), h_ptr, 8192ull * 2ull);
    h->eng.slots_[slot].mtp_pos = 0;
    r.has_mtp_primed = true;

    r.cur_tok = first_tok;
    r.hist.push_back(first_tok);

    if (prefill_ms_out) *prefill_ms_out = pms;
    if (first_tok_out) *first_tok_out = first_tok;
    return 0;
}

void q4m_save_exact_prefix(void* handle, int32_t slot) {
    if (!handle || slot < 0 || slot >= (int32_t)qwen4::Qwen4Engine::MAX_SLOTS) return;
    auto* h = static_cast<Q4MHandle*>(handle);
    auto& r = h->rt[slot];
    if (!r.active || r.is_mm || r.temp > 0.0f || r.prompt_toks.size() < 256) return;
    h->eng.save_exact_prefix_snapshot(slot, r.prompt_toks.data(), (uint32_t)r.prompt_toks.size(),
                                      r.cur_tok, r.h_last.data());
}

int32_t q4m_batch_prefill_cold_ex(
    void* handle, const int32_t* slot_ids, const int32_t* prompt_flat, const uint32_t* lens,
    const uint32_t* max_new_arr, int32_t B,
    const float* temps, const int32_t* top_ks, const float* top_ps, const uint64_t* seeds,
    int32_t* first_toks_out, double* prefill_ms_out
) {
    constexpr int MS = (int)qwen4::Qwen4Engine::MAX_SLOTS;
    if (!handle || B < 2 || B > MS) return -1;
    auto* h = static_cast<Q4MHandle*>(handle);
    int sids[MS];
    uint64_t rngs[MS];
    uint32_t off = 0;
    for (int b = 0; b < B; ++b) {
        int s = slot_ids[b];
        if (s < 0 || s >= MS || lens[b] <= qwen4::Qwen4Engine::MAX_DECODE_R) return -1;
        sids[b] = s;
        auto& r = h->rt[s];
        r.active = true;
        r.is_mm = false;
        r.temp = temps[b];
        r.top_k = top_ks[b];
        r.top_p = top_ps[b];
        r.rng = seeds[b] ? seeds[b] : (0x9E3779B97F4A7C15ull ^ (uint64_t)lens[b]);
        rngs[b] = r.rng;
        r.num_drafts = 0;
        r.last_was_pld = false;
        r.pld_cooldown = 0;
        r.pld_streak = 0;
        r.acc_ema = 1.6f;
        r.p_acc = 0.68f;
        r.last_acc = 1;
        r.last_d = 3;
        r.backlog_toks.clear();
        r.backlog_h.clear();
        r.hist.assign(prompt_flat + off, prompt_flat + off + lens[b]);
        r.prompt_toks.assign(prompt_flat + off, prompt_flat + off + lens[b]);
        r.pld_indexed = false;
        r.ng8_keys.clear();
        r.ng6_keys.clear();
        off += lens[b];
    }
    std::vector<uint8_t> h_flat((size_t)B * 8192ull * 2ull);
    double pms = h->eng.prefill_batch_cold(sids, prompt_flat, lens, (uint32_t)B,
                                           temps, top_ks, top_ps, rngs,
                                           first_toks_out, h_flat.data(), 98304, max_new_arr);
    for (int b = 0; b < B; ++b) {
        auto& r = h->rt[sids[b]];
        r.rng = rngs[b];
        r.cur_tok = first_toks_out[b];
        r.hist.push_back(first_toks_out[b]);
        std::memcpy(r.h_last.data(), h_flat.data() + (size_t)b * 8192ull * 2ull, 8192ull * 2ull);
        r.has_mtp_primed = true;
    }
    if (prefill_ms_out) *prefill_ms_out = pms;
    return 0;
}

int32_t q4m_batch_prefill_cold(
    void* handle, const int32_t* slot_ids, const int32_t* prompt_flat, const uint32_t* lens, int32_t B,
    const float* temps, const int32_t* top_ks, const float* top_ps, const uint64_t* seeds,
    int32_t* first_toks_out, double* prefill_ms_out
) {
    return q4m_batch_prefill_cold_ex(handle, slot_ids, prompt_flat, lens, nullptr, B,
                                     temps, top_ks, top_ps, seeds, first_toks_out, prefill_ms_out);
}

void q4m_slot_release(void* handle, int32_t slot) {
    if (!handle || slot < 0 || slot >= (int32_t)qwen4::Qwen4Engine::MAX_SLOTS) return;
    auto* h = static_cast<Q4MHandle*>(handle);
    h->eng.release_slot_kv(slot);
    auto& r = h->rt[slot];
    r.active = false;
    r.is_mm = false;
    r.ng10_keys.clear();
    r.ng10_vals.clear();
    r.num_drafts = 0;
    r.backlog_toks.clear();
    r.backlog_h.clear();
    if (r.hist.capacity() > 65536) std::vector<int32_t>().swap(r.hist);
    else r.hist.clear();
    if (r.prompt_toks.capacity() > 65536) std::vector<int32_t>().swap(r.prompt_toks);
    else r.prompt_toks.clear();
    r.ng8_keys.clear();
    r.ng8_vals.clear();
    r.ng6_keys.clear();
    r.ng6_vals.clear();
    r.pld_indexed = false;
}

// ---- Move 37 R3 Single-Slot c1 Step:
//      T == 0.0: Single-CB Streak-Adaptive MTP (d in [2..5], ZERO extra CB roundtrips!) + Zero-Cost 4-Gram Suffix Copy (PLD)!
//      T >  0.0: Unbiased Martingale Bayes Pruner (K_max=5) + Exact Leviathan-Chen Lossless Rejection! ----
int32_t q4m_step_c1(
    void* handle, int32_t slot, int32_t rem_tokens,
    int32_t depth, uint32_t v_draft,
    int32_t* emitted_out, int32_t* emitted_cnt_out
) {
    if (!handle || slot < 0 || slot >= (int32_t)qwen4::Qwen4Engine::MAX_SLOTS) return -1;
    auto* h = static_cast<Q4MHandle*>(handle);
    auto& eng = h->eng;
    auto& r = h->rt[slot];
    auto& sq = eng.slots_[slot];
    *emitted_cnt_out = 0;
    if (rem_tokens <= 0) return 0;
    uint32_t kv_room = (sq.pos < sq.max_ctx) ? (sq.max_ctx - sq.pos) : 0u;
    if (kv_room == 0u) return 0;
    rem_tokens = std::min<int32_t>(rem_tokens, (int32_t)kv_room);

    static const int cfg_max_k = []() {
        const char* e = std::getenv("QWEN4_C1_MAX_K");
        int v = e ? std::atoi(e) : 4;
        return std::max(2, std::min(6, v));
    }();
    static const int cfg_suffix = []() {
        const char* e = std::getenv("QWEN4_SUFFIX");
        return e ? std::atoi(e) : 1;
    }();
    static const int cfg_pld_max_k = []() {
        const char* e = std::getenv("QWEN4_PLD_MAX_K");
        int v = e ? std::atoi(e) : 127;
        return std::max(7, std::min(127, v));
    }();
    static const float cfg_stoch_tau = []() {
        const char* e = std::getenv("QWEN4_STOCH_TAU");
        return e ? (float)std::atof(e) : 0.36f;
    }();
    static const int cfg_stoch_k = []() {
        const char* e = std::getenv("QWEN4_STOCH_K");
        return e ? std::atoi(e) : 4;
    }();

    // Helper: Single-CB Greedy Draft (optional rollback + Escalating K=7->15->31->63 PLD OR 1-CB d_steps MTP!)
    auto draft_c1_greedy_1cb = [&](bool do_rb, uint32_t keep_m, const int32_t* sync_toks,
                                   const uint8_t* h_src_base, int d_steps, int rem_for_pld, bool use_big_ver = false) {
        if (d_steps <= 0) { r.num_drafts = 0; return; }

        // 1. Append kept (h_res, tok) pairs into per-slot backlog
        if (keep_m > 0 && sync_toks != nullptr) {
            size_t old_b = r.backlog_toks.size();
            r.backlog_h.resize((old_b + keep_m) * 8192ull * 2ull);
            std::memcpy(r.backlog_h.data() + old_b * 8192ull * 2ull, h_src_base, (size_t)keep_m * 8192ull * 2ull);
            for (uint32_t i = 0; i < keep_m; ++i) r.backlog_toks.push_back(sync_toks[i]);
        }

        // 2. Move 37 R6 Edit-Boundary >=10-Gram Cooldown-Bypass Escalating K=7->15->31->63->127 PLD (100% lossless!)
        if (cfg_suffix && r.prompt_toks.size() >= 16 && r.hist.size() >= 8 && r.backlog_toks.size() <= 512 && d_steps >= 2) {
            size_t hsz = r.hist.size();
            size_t psz = r.prompt_toks.size();
            r.ensure_prompt_indexed();
            uint32_t pos = 0u;
            bool bypassed_cd = false;
            bool hit_ng10 = false;
            if (hsz >= 10) {
                pos = r.lookup_ng(r.ng10_keys, r.ng10_vals, &r.hist[hsz - 10], 10);
                if (pos > 0u && pos < psz) {
                    hit_ng10 = true;
                    if (r.pld_cooldown > 0) bypassed_cd = true;
                }
            }
            if ((pos == 0u || pos >= psz) && r.pld_cooldown == 0) {
                pos = r.lookup_ng(r.ng8_keys, r.ng8_vals, &r.hist[hsz - 8], 8);
                if (pos == 0u || pos >= psz) {
                    pos = r.lookup_ng(r.ng6_keys, r.ng6_vals, &r.hist[hsz - 6], 6);
                    if (pos == 0u || pos + 3u > psz) pos = 0u;
                }
            }
            if (pos > 0u && pos < psz) {
                static const int k_ladder[5] = {7, 15, 31, 63, 127};
                if (bypassed_cd) r.pld_cooldown = 0;
                int eff_streak = bypassed_cd ? std::max(1, r.pld_streak) : r.pld_streak;
                int cap = std::min(cfg_pld_max_k, k_ladder[std::clamp(eff_streak, 0, 4)]);
                int copy_n = std::min({cap, (int)(psz - pos), std::max(0, rem_for_pld)});
                if (copy_n >= 3) {
                    if (do_rb) {
                        mm_cmd_begin(eng.ctx_); mm_enc_begin(eng.ctx_);
                        eng.enc_rollback_replay_slot(slot, keep_m, nullptr, use_big_ver);
                        mm_enc_end(eng.ctx_); mm_cmd_submit_and_wait(eng.ctx_, nullptr);
                    }
                    for (int j = 0; j < copy_n; ++j) r.drafts[j] = r.prompt_toks[pos + j];
                    r.num_drafts = copy_n;
                    r.last_was_pld = true;
                    return;
                }
            }
        }
        r.last_was_pld = false;

        // 3. Flush excess backlog (> 64) in chunks before ONE SINGLE CB for rollback + tail sync + d_steps MTP drafts!
        if (r.backlog_toks.size() > qwen4::Qwen4Engine::MAX_VERIFY_R) {
            if (do_rb) {
                mm_cmd_begin(eng.ctx_); mm_enc_begin(eng.ctx_);
                eng.enc_rollback_replay_slot(slot, keep_m, nullptr, use_big_ver);
                mm_enc_end(eng.ctx_); mm_cmd_submit_and_wait(eng.ctx_, nullptr);
                do_rb = false;
            }
            flush_slot_backlog_kv_only(eng, r, slot, v_draft, qwen4::Qwen4Engine::MAX_VERIFY_R);
        }
        uint32_t sync_n = (uint32_t)r.backlog_toks.size();
        std::memcpy(eng.sc_mtp_h_backlog.cpu_ptr, r.backlog_h.data(), (size_t)sync_n * 8192ull * 2ull);
        std::memcpy(eng.sc_mtp_tok.cpu_ptr, r.backlog_toks.data(), sync_n * sizeof(int32_t));
        mm_cmd_begin(eng.ctx_);
        mm_enc_begin(eng.ctx_);
        if (do_rb) eng.enc_rollback_replay_slot(slot, keep_m, nullptr, use_big_ver);
        eng.enc_mtp_forward(eng.sc_mtp_h_backlog.gpu_addr, eng.sc_mtp_tok.gpu_addr, sync_n,
                            sq.mtp_pos, v_draft, eng.sc_argmax_ids.gpu_addr, true, 1, false, 0, 0, 0.0f, slot);
        uint32_t mp = sq.mtp_pos + sync_n;
        for (int k = 1; k < d_steps; ++k) {
            mm_enc_copy_buf(eng.ctx_, eng.sc_h_res.buf,
                            eng.sc_h_res.offset + ((k == 1) ? (size_t)(sync_n - 1u) * 8192ull * 2ull : 0ull),
                            eng.sc_mtp_h_save.buf, eng.sc_mtp_h_save.offset, 8192ull * 2ull);
            mm_enc_barrier(eng.ctx_);
            eng.enc_mtp_forward(eng.sc_mtp_h_save.gpu_addr,
                                eng.sc_argmax_ids.gpu_addr + (uint64_t)(k - 1) * sizeof(int32_t),
                                1, mp, v_draft,
                                eng.sc_argmax_ids.gpu_addr + (uint64_t)k * sizeof(int32_t),
                                true, 1, false, 0, 0, 0.0f, slot);
            mp += 1;
        }
        mm_enc_end(eng.ctx_);
        mm_cmd_submit_and_wait(eng.ctx_, nullptr);
        std::memcpy(r.drafts, eng.sc_argmax_ids.cpu_ptr, d_steps * sizeof(int32_t));
        r.num_drafts = d_steps;
        sq.mtp_pos += sync_n;
        r.backlog_toks.clear();
        r.backlog_h.clear();
    };

    // Helper: Move 37 R3 Single-CB GPU-Sampled Stochastic MTP (ALL d_steps in ONE CB! 100% Exact Leviathan-Chen!)
    auto draft_c1_stoch_1cb = [&](bool do_rb, uint32_t keep_m, const int32_t* sync_toks, uint32_t sync_n, int d_steps) {
        if (d_steps <= 0) { r.num_drafts = 0; return; }
        d_steps = std::min(d_steps, 6);
        float u_vals[6];
        for (int k = 0; k < d_steps; ++k) u_vals[k] = (float)qwen4::Qwen4Engine::rng_uniform(r.rng);

        std::memcpy(eng.sc_mtp_tok.cpu_ptr, sync_toks, sync_n * sizeof(int32_t));
        mm_cmd_begin(eng.ctx_);
        mm_enc_begin(eng.ctx_);
        if (do_rb) eng.enc_rollback_replay_slot(slot, keep_m);
        eng.enc_mtp_forward(eng.sc_mtp_h_save.gpu_addr, eng.sc_mtp_tok.gpu_addr, sync_n,
                            sq.mtp_pos, v_draft, eng.sc_argmax_ids.gpu_addr, true, 1, false, 0, 0,
                            r.temp, slot, 0u, u_vals[0]);
        uint32_t mp = sq.mtp_pos + sync_n;
        for (int k = 1; k < d_steps; ++k) {
            mm_enc_copy_buf(eng.ctx_, eng.sc_h_res.buf,
                            eng.sc_h_res.offset + ((k == 1) ? (size_t)(sync_n - 1u) * 8192ull * 2ull : 0ull),
                            eng.sc_mtp_h_save.buf, eng.sc_mtp_h_save.offset, 8192ull * 2ull);
            mm_enc_barrier(eng.ctx_);
            eng.enc_mtp_forward(eng.sc_mtp_h_save.gpu_addr,
                                eng.sc_argmax_ids.gpu_addr + (uint64_t)(k - 1) * sizeof(int32_t),
                                1, mp, v_draft,
                                eng.sc_argmax_ids.gpu_addr + (uint64_t)k * sizeof(int32_t),
                                true, 1, false, 0, 0, r.temp, slot, (uint32_t)k, u_vals[k]);
            mp += 1;
        }
        mm_enc_end(eng.ctx_);
        mm_cmd_submit_and_wait(eng.ctx_, nullptr);
        sq.mtp_pos += sync_n;

        const int32_t* d_ids = static_cast<const int32_t*>(eng.sc_argmax_ids.cpu_ptr);
        for (int k = 0; k < d_steps; ++k) {
            r.drafts[k] = d_ids[k];
            eng.build_cand_dist_buf((uint32_t)k, r.temp, r.draft_dists[k]);
        }
        r.num_drafts = d_steps;
    };

    // Initial draft after prefill
    if (r.num_drafts == 0) {
        int d_init = std::min(std::max(depth, 3), rem_tokens);
        if (d_init > 0) {
            if (r.temp <= 0.0f) {
                draft_c1_greedy_1cb(false, 1, &r.cur_tok, r.h_last.data(), d_init, rem_tokens, false);
            } else {
                std::memcpy(eng.sc_mtp_h_save.cpu_ptr, r.h_last.data(), 8192ull * 2ull);
                draft_c1_stoch_1cb(false, 0, &r.cur_tok, 1, d_init);
            }
        }
    }

    int cur_d = std::min(r.num_drafts, rem_tokens);
    if (kv_room > 0u) cur_d = std::min<int>(cur_d, (int)kv_room - 1);
    if (cur_d <= 0) {
        int32_t nxt = 0;
        eng.forward_chunk_slot(slot, &r.cur_tok, 1, 1, false, &nxt, false, 0, 0, r.temp);
        if (r.temp > 0.0f) {
            auto dist = eng.build_filtered_dist(0, r.temp, r.top_k, r.top_p);
            nxt = qwen4::Qwen4Engine::sample_dist(dist, r.rng);
        }
        r.cur_tok = nxt;
        emitted_out[0] = nxt;
        *emitted_cnt_out = 1;
        r.num_drafts = 0;
        return 0;
    }

    uint32_t S = (uint32_t)(cur_d + 1);
    const bool use_big_ver = (S > 8u);
    int32_t win[128];
    win[0] = r.cur_tok;
    for (int k = 0; k < cur_d; ++k) win[k + 1] = r.drafts[k];

    uint32_t old_pos = sq.pos;
    int32_t ver_out[128] = {};
    eng.forward_chunk_slot(slot, win, S, S, true, ver_out, true, 0, 0, r.temp);

    int acc = 0;
    int32_t bonus = 0;
    if (r.temp <= 0.0f) {
        while (acc < cur_d && ver_out[acc] == r.drafts[acc]) acc++;
        bonus = ver_out[acc];
    } else {
        bool rejected = false;
        qwen4::Qwen4Engine::DistBuf p_tgt;
        for (int k = 0; k < cur_d; ++k) {
            eng.build_filtered_dist_buf((uint32_t)k, r.temp, r.top_k, r.top_p, p_tgt);
            float px = p_tgt.prob_of(r.drafts[k]);
            float qx = r.draft_dists[k].prob_of(r.drafts[k]);
            float ap = (qx > 0.0f) ? std::min(1.0f, px / qx) : 0.0f;
            if (qwen4::Qwen4Engine::rng_uniform(r.rng) < (double)ap) {
                acc++;
            } else {
                bonus = qwen4::Qwen4Engine::sample_residual_buf(p_tgt, r.draft_dists[k], r.rng);
                rejected = true;
                break;
            }
        }
        if (!rejected) {
            eng.build_filtered_dist_buf((uint32_t)cur_d, r.temp, r.top_k, r.top_p, p_tgt);
            bonus = qwen4::Qwen4Engine::sample_dist_buf(p_tgt, r.rng);
        }
    }

    // Update online acceptance EMA, p_acc, PLD cooldown, and stats!
    h->stat_cycles++;
    h->stat_proposed += (uint64_t)cur_d;
    h->stat_accepted += (uint64_t)acc;
    r.acc_ema = 0.65f * r.acc_ema + 0.35f * (float)acc;
    float p_obs = (cur_d > 0) ? ((float)acc / (float)cur_d) : 0.65f;
    r.p_acc = std::clamp(0.70f * r.p_acc + 0.30f * p_obs, 0.15f, 0.95f);
    if (r.last_was_pld) {
        if (acc == 0) { r.pld_cooldown = 4; r.pld_streak = 0; }
        else if (acc == cur_d) { r.pld_streak = std::min(4, std::max(r.pld_streak + 1, (cur_d >= 63) ? 4 : ((cur_d >= 31) ? 3 : ((cur_d >= 15) ? 2 : 1)))); }
        else if (acc >= 12) { r.pld_streak = std::max(1, std::min(2, r.pld_streak)); }
        else if (acc >= std::max(3, cur_d / 2)) { r.pld_streak = std::min(1, r.pld_streak); }
        else { r.pld_streak = 0; }
    } else if (r.pld_cooldown > 0) {
        r.pld_cooldown--;
    }
    r.last_acc = acc;
    r.last_d = cur_d;

    int32_t sync_toks[128];
    int emitted = 0;
    for (int k = 0; k < acc && emitted < rem_tokens; ++k) {
        emitted_out[emitted++] = r.drafts[k];
        r.hist.push_back(r.drafts[k]);
        sync_toks[k] = r.drafts[k];
    }
    if (emitted < rem_tokens) {
        emitted_out[emitted++] = bonus;
        r.hist.push_back(bonus);
        sync_toks[acc] = bonus;
    }
    h->stat_emitted += (uint64_t)emitted;
    r.cur_tok = bonus;
    uint32_t keep_m = (uint32_t)(acc + 1);
    *emitted_cnt_out = emitted;

    bool need_rb = (keep_m < S);
    if (!need_rb) {
        std::swap(sq.ple_conv, sq.snap_ple_conv);
        for (int i = 0; i < 30; ++i) {
            std::swap(sq.gdn_conv[i], sq.snap_gdn_conv[i]);
            std::swap(sq.gdn_ssm[i], sq.snap_gdn_ssm[i]);
        }
    } else {
        sq.pos = old_pos + keep_m;
        int32_t full_h[130];
        full_h[0] = sq.snap_ple_hist[0];
        full_h[1] = sq.snap_ple_hist[1];
        for (uint32_t j = 0; j < keep_m; ++j) full_h[2 + j] = win[j];
        sq.ple_hist[0] = full_h[keep_m];
        sq.ple_hist[1] = full_h[keep_m + 1];
    }

    int next_rem = rem_tokens - emitted;
    if (next_rem <= 0) {
        if (need_rb) {
            mm_cmd_begin(eng.ctx_); mm_enc_begin(eng.ctx_);
            eng.enc_rollback_replay_slot(slot, keep_m, nullptr, use_big_ver);
            mm_enc_end(eng.ctx_); mm_cmd_submit_and_wait(eng.ctx_, nullptr);
        }
        r.num_drafts = 0;
    } else {
        // Streak-Adaptive Single-CB depth for BOTH T==0 AND T>0 (ZERO extra CB roundtrips!):
        int d_next = 3;
        int max_k = (r.temp <= 0.0f) ? cfg_max_k : cfg_stoch_k;
        if (acc == cur_d) {
            d_next = std::min(max_k, std::max(4, cur_d + 1));
        } else if (r.acc_ema >= 2.3f) {
            d_next = std::min(max_k, 4);
        } else if (acc == 0 && r.acc_ema < 1.25f) {
            d_next = 2;
        }
        d_next = std::min(d_next, next_rem);
        if (r.temp <= 0.0f) {
            draft_c1_greedy_1cb(need_rb, keep_m, sync_toks,
                                static_cast<const uint8_t*>(eng.sc_mtp_h_save.cpu_ptr), d_next, next_rem, use_big_ver);
        } else {
            draft_c1_stoch_1cb(need_rb, keep_m, sync_toks, keep_m, d_next);
        }
    }
    return 0;
}

// ---- Move 37 R4 Multi-Slot Heterogeneous Per-Stream Marginal-Gain Bayes Packing (HETERO_BATCH, B=2..8!) ----
//      Dynamically allocates per-stream d_b in {0,1,2,3} (sum(d_b+1) <= MAX_DECODE_R=16) maximizing E[tokens]/T_step!
//      Supports BOTH T == 0.0 (greedy) AND T > 0.0 (1-CB GPU-sampled exact Leviathan-Chen)!
// emitted_flat_out has stride 4 per slot: [B * 4]!
int32_t q4m_step_batch(
    void* handle, const int32_t* slot_ids, int32_t B,
    uint32_t v_draft,
    int32_t* emitted_flat_out,  // [B * 4]
    int32_t* emitted_cnts_out   // [B]
) {
    constexpr int MS = (int)qwen4::Qwen4Engine::MAX_SLOTS;
    if (!handle || B <= 0 || B > MS) return -1;
    auto* h = static_cast<Q4MHandle*>(handle);
    auto& eng = h->eng;

    static const int cfg_max_r = []() {
        const char* e = std::getenv("QWEN4_C4_MAX_R");
        int v = e ? std::atoi(e) : 192;
        return std::max(8, std::min((int)qwen4::Qwen4Engine::MAX_VERIFY_R, v));
    }();
    static const int cfg_max_d = []() {
        const char* e = std::getenv("QWEN4_C4_MAX_D");
        int v = e ? std::atoi(e) : 3;
        return std::max(1, std::min(3, v));
    }();
    static const int cfg_hetero = []() {
        const char* e = std::getenv("QWEN4_HETERO_BATCH");
        return e ? std::atoi(e) : 1;
    }();
    static const int cfg_d_floor = []() {
        const char* e = std::getenv("QWEN4_BATCH_D_FLOOR");
        return e ? std::max(0, std::min(2, std::atoi(e))) : 1;
    }();
    static const int cfg_fair_lock = []() {
        const char* e = std::getenv("QWEN4_BATCH_FAIR_LOCK");
        return e ? std::atoi(e) : 1;
    }();

    float batch_temp = 0.0f;
    for (int b = 0; b < B; ++b) {
        auto& r = h->rt[slot_ids[b]];
        batch_temp = std::max(batch_temp, r.temp);
        if (!r.backlog_toks.empty()) {
            flush_slot_backlog_kv_only(eng, r, slot_ids[b], v_draft);
            r.num_drafts = 0;
        }
        if (r.num_drafts > cfg_max_d) r.num_drafts = cfg_max_d;
    }

    // Move 37 R4: EXACT Global-Optimum Heterogeneous Per-Stream Marginal-Gain Bayes Packing!
    // Outer loop over D_max in {0..eff_max_d} holds t_dft(D_max) constant, so greedy marginal-gain
    // addition across streams finds the provably global maximum of sum(E[emit]) / T_step(R, d_max)!
    // Move 37 R5: Concave Two-Regime Global-Optimum Fair-Floor HETERO_BATCH (B=2..16, R<=64 w/ PURE_LO!)
    auto choose_hetero_d = [&](const int* d_sids, int n_d, int budget_R, int eff_max_d, int floor_d, int* d_out) {
        auto t_step_ms = [&](int R_tot, int d_max) -> float {
            // Empirically calibrated M5 Ultra 80C timing curve (dedup R<=16, PURE_LO 17<=R<=64):
            float t_ver;
            if (R_tot <= 8)       t_ver = 16.5f + 1.03f * (float)R_tot;
            else if (R_tot <= 16) t_ver = 20.6f + 0.52f * (float)R_tot;
            else                  t_ver = 25.5f + 0.45f * (float)R_tot;
            float t_dft = (d_max <= 0) ? 0.6f : (0.9f + (1.85f + 0.04f * (float)n_d) * (float)d_max);
            return t_ver + t_dft;
        };
        float p_arr[MS];
        for (int j = 0; j < n_d; ++j) {
            const auto& r = h->rt[d_sids[j]];
            p_arr[j] = std::clamp(r.p_acc, 0.15f, 0.94f);
            d_out[j] = 0;
        }
        if (!cfg_hetero) {
            int d_u = std::min(eff_max_d, std::max(0, (budget_R - n_d) / std::max(1, n_d)));
            for (int j = 0; j < n_d; ++j) d_out[j] = d_u;
            return;
        }
        int base_d = std::min(eff_max_d, floor_d);
        while (base_d > 0 && n_d * (1 + base_d) > budget_R) base_d--;

        int best_d[MS] = {};
        float base_E = (float)n_d;
        for (int j = 0; j < n_d; ++j) {
            best_d[j] = base_d;
            float pk = 1.0f;
            for (int k = 1; k <= base_d; ++k) { pk *= p_arr[j]; base_E += pk; }
        }
        float best_global_tps = base_E / t_step_ms(n_d * (1 + base_d), base_d);

        for (int D_cap = std::max(1, base_d); D_cap <= eff_max_d; ++D_cap) {
            int cand_d[MS] = {};
            int cur_R = n_d * (1 + base_d);
            float cur_E = base_E;
            int actual_dmax = base_d;
            for (int j = 0; j < n_d; ++j) cand_d[j] = base_d;
            float best_cap_tps = cur_E / t_step_ms(cur_R, actual_dmax);
            int best_cap_d[MS] = {};
            for (int j = 0; j < n_d; ++j) best_cap_d[j] = base_d;
            while (cur_R < budget_R) {
                int best_j = -1;
                float best_mg = -1.0f;
                for (int j = 0; j < n_d; ++j) {
                    if (cand_d[j] >= D_cap) continue;
                    float mg = std::pow(p_arr[j], (float)(cand_d[j] + 1));
                    if (mg > best_mg) { best_mg = mg; best_j = j; }
                }
                if (best_j < 0) break;
                cand_d[best_j]++;
                cur_E += best_mg;
                cur_R++;
                actual_dmax = std::max(actual_dmax, cand_d[best_j]);
                float tps = cur_E / t_step_ms(cur_R, actual_dmax);
                if (tps > best_cap_tps) {
                    best_cap_tps = tps;
                    for (int j = 0; j < n_d; ++j) best_cap_d[j] = cand_d[j];
                }
            }
            if (best_cap_tps > best_global_tps) {
                best_global_tps = best_cap_tps;
                for (int j = 0; j < n_d; ++j) best_d[j] = best_cap_d[j];
            }
        }
        for (int j = 0; j < n_d; ++j) d_out[j] = best_d[j];
    };

    // Helper: Draft for batch in ONE SINGLE CB for BOTH T==0 AND T>0 (ZERO extra CB roundtrips!)
    auto run_batch_draft = [&](const int* d_sids, const bool* need_rb, const uint32_t* keep_m,
                               const uint32_t* h_src, const int32_t* sync_flat, int n_d, int existing_R) {
        if (n_d <= 0) return;
        int d_tgt[MS] = {};
        static const int cfg_c4_d = []() { const char* e = std::getenv("QWEN4_C4_D"); return e ? std::atoi(e) : 1; }();
        static const int cfg_c8_d = []() { const char* e = std::getenv("QWEN4_C8_D"); return e ? std::atoi(e) : 1; }();
        static const int cfg_c16_d = []() { const char* e = std::getenv("QWEN4_C16_D"); return e ? std::atoi(e) : 1; }();
        static const int cfg_c32_d = []() { const char* e = std::getenv("QWEN4_C32_D"); return e ? std::atoi(e) : 1; }();
        static const int cfg_c64_d = []() { const char* e = std::getenv("QWEN4_C64_D"); return e ? std::atoi(e) : 1; }();
        int budget = std::max(n_d, cfg_max_r - existing_R);
        if (cfg_fair_lock && B >= 4) {
            int tgt_d = (B <= 4) ? cfg_c4_d : ((B <= 8) ? cfg_c8_d : ((B <= 16) ? cfg_c16_d : ((B <= 32) ? cfg_c32_d : cfg_c64_d)));
            if (batch_temp > 0.0f && tgt_d > 1 && B >= 8) tgt_d = 1;
            int max_fit = std::max(0, (budget - n_d) / std::max(1, n_d));
            int d_u = std::min(std::min(cfg_max_d, tgt_d), max_fit);
            for (int j = 0; j < n_d; ++j) d_tgt[j] = d_u;
        } else {
            int eff_max_d = (batch_temp > 0.0f) ? std::min(cfg_max_d, 2) : cfg_max_d;
            choose_hetero_d(d_sids, n_d, budget, eff_max_d, cfg_d_floor, d_tgt);
        }

        // If every slot chose d=0 (rare), still sync MTP KV / rollback with d_tgt=0
        int max_dt = 0;
        for (int j = 0; j < n_d; ++j) if (d_tgt[j] > max_dt) max_dt = d_tgt[j];
        if (max_dt == 0) {
            bool any_rb = false;
            for (int j = 0; j < n_d; ++j) if (need_rb[j]) any_rb = true;
            if (any_rb) {
                mm_cmd_begin(eng.ctx_); mm_enc_begin(eng.ctx_);
                for (int j = 0; j < n_d; ++j) {
                    if (need_rb[j]) eng.enc_rollback_replay_slot(d_sids[j], keep_m[j]);
                }
                mm_enc_end(eng.ctx_); mm_cmd_submit_and_wait(eng.ctx_, nullptr);
            }
            for (int j = 0; j < n_d; ++j) h->rt[d_sids[j]].num_drafts = 0;
            return;
        }
        int32_t d_flat[MS * 3] = {};
        if (batch_temp <= 0.0f) {
            eng.rollback_and_draft_batch_ragged_1cb(d_sids, need_rb, keep_m, h_src, sync_flat,
                                                    d_tgt, (uint32_t)n_d, v_draft, d_flat);
            for (int j = 0; j < n_d; ++j) {
                auto& r = h->rt[d_sids[j]];
                for (int k = 0; k < d_tgt[j]; ++k) r.drafts[k] = d_flat[j * 3 + k];
                r.num_drafts = d_tgt[j];
            }
        } else {
            float slot_inv_t[MS] = {};
            float slot_u[MS * 3] = {};
            uint32_t samp_map[MS * 3] = {};
            for (int j = 0; j < n_d; ++j) {
                auto& r = h->rt[d_sids[j]];
                slot_inv_t[j] = (r.temp > 0.0f) ? (1.0f / r.temp) : 0.0f;
                for (int k = 0; k < std::max(1, d_tgt[j]); ++k) {
                    slot_u[j * 3 + k] = std::min(0.9999999f, (float)qwen4::Qwen4Engine::rng_uniform(r.rng));
                }
            }
            eng.rollback_and_draft_batch_ragged_1cb(d_sids, need_rb, keep_m, h_src, sync_flat,
                                                    d_tgt, (uint32_t)n_d, v_draft, d_flat,
                                                    batch_temp, slot_inv_t, slot_u, samp_map);
            for (int j = 0; j < n_d; ++j) {
                auto& r = h->rt[d_sids[j]];
                for (int k = 0; k < d_tgt[j]; ++k) {
                    r.drafts[k] = d_flat[j * 3 + k];
                    eng.build_cand_dist_buf(samp_map[j * 3 + k], r.temp, r.draft_dists[k]);
                }
                r.num_drafts = d_tgt[j];
            }
        }
    };

    // 1. Draft initial tokens for any newly admitted slot with num_drafts == 0 (all B=1..8!)
    {
        int init_slots[MS];
        int32_t init_toks[MS];
        bool no_rb[MS] = {};
        uint32_t km1[MS], hsrc[MS];
        int n_init = 0;
        int existing_R = 0;
        for (int b = 0; b < B; ++b) {
            int s = slot_ids[b];
            auto& r = h->rt[s];
            if (r.num_drafts == 0) {
                std::memcpy(static_cast<uint8_t*>(eng.sc_mtp_h_save.cpu_ptr) + (size_t)n_init * 8192ull * 2ull,
                            r.h_last.data(), 8192ull * 2ull);
                init_slots[n_init] = s;
                init_toks[n_init] = r.cur_tok;
                km1[n_init] = 1u;
                hsrc[n_init] = (uint32_t)n_init;
                n_init++;
            } else {
                existing_R += (r.num_drafts + 1);
            }
        }
        if (n_init > 0) {
            run_batch_draft(init_slots, no_rb, km1, hsrc, init_toks, n_init, existing_R);
        }
    }

    // 2. Pack ragged verify batch across all B slots (sum(K_arr) <= MAX_DECODE_R=16)!
    int sids[MS];
    uint32_t K_arr[MS];
    uint32_t row_off[MS];
    uint32_t old_pos[MS];
    int32_t toks_flat[256] = {};
    uint32_t R_tot = 0;
    for (int b = 0; b < B; ++b) {
        sids[b] = slot_ids[b];
        auto& r = h->rt[sids[b]];
        old_pos[b] = eng.slots_[sids[b]].pos;
        uint32_t kv_room = (old_pos[b] < eng.slots_[sids[b]].max_ctx) ? (eng.slots_[sids[b]].max_ctx - old_pos[b]) : 0u;
        int db = std::max(0, std::min(3, r.num_drafts));
        if (kv_room <= 1u) db = 0;
        else if ((uint32_t)db > kv_room - 1u) db = (int)(kv_room - 1u);
        while (R_tot + (uint32_t)(db + 1) + (uint32_t)(B - 1 - b) > qwen4::Qwen4Engine::MAX_VERIFY_R && db > 0) {
            db--;
        }
        r.num_drafts = db;
        K_arr[b] = (uint32_t)(db + 1);
        row_off[b] = R_tot;
        toks_flat[R_tot] = r.cur_tok;
        for (int k = 0; k < db; ++k) toks_flat[R_tot + 1 + k] = r.drafts[k];
        R_tot += K_arr[b];
    }

    int32_t ver[256] = {};
    eng.forward_batch_slots_ragged(sids, toks_flat, K_arr, (uint32_t)B, ver, batch_temp);

    // 3. Exact per-slot greedy OR Leviathan-Chen rejection verification!
    bool need_rb[MS] = {};
    uint32_t keep_m[MS] = {}, h_src[MS] = {};
    int32_t sync_flat[256] = {};
    uint32_t s_pos = 0;

    for (int b = 0; b < B; ++b) {
        auto& r = h->rt[sids[b]];
        auto& sq = eng.slots_[sids[b]];
        int d_step = r.num_drafts;
        uint32_t ro = row_off[b];
        uint32_t Kb = K_arr[b];
        int acc = 0;
        int32_t bonus = 0;

        if (batch_temp <= 0.0f) {
            while (acc < d_step && ver[ro + acc] == r.drafts[acc]) acc++;
            bonus = ver[ro + acc];
        } else if (r.temp <= 0.0f) {
            qwen4::Qwen4Engine::DistBuf pk;
            while (acc < d_step) {
                eng.build_filtered_dist_buf(ro + (uint32_t)acc, batch_temp, 1, 1.0f, pk);
                if (pk.data[0].id == r.drafts[acc]) { acc++; }
                else { bonus = pk.data[0].id; break; }
            }
            if (acc == d_step) {
                eng.build_filtered_dist_buf(ro + (uint32_t)d_step, batch_temp, 1, 1.0f, pk);
                bonus = pk.data[0].id;
            }
        } else {
            bool rejected = false;
            qwen4::Qwen4Engine::DistBuf pk;
            for (int k = 0; k < d_step; ++k) {
                eng.build_filtered_dist_buf(ro + (uint32_t)k, r.temp, r.top_k, r.top_p, pk);
                float px = pk.prob_of(r.drafts[k]);
                float qx = r.draft_dists[k].prob_of(r.drafts[k]);
                float ap = (qx > 0.0f) ? std::min(1.0f, px / qx) : 0.0f;
                if (qwen4::Qwen4Engine::rng_uniform(r.rng) < (double)ap) {
                    acc++;
                } else {
                    bonus = qwen4::Qwen4Engine::sample_residual_buf(pk, r.draft_dists[k], r.rng);
                    rejected = true;
                    break;
                }
            }
            if (!rejected) {
                eng.build_filtered_dist_buf(ro + (uint32_t)d_step, r.temp, r.top_k, r.top_p, pk);
                bonus = qwen4::Qwen4Engine::sample_dist_buf(pk, r.rng);
            }
        }

        // Update online acceptance EMA + p_acc for next cycle's HETERO_BATCH allocation!
        h->stat_cycles++;
        h->stat_proposed += (uint64_t)d_step;
        h->stat_accepted += (uint64_t)acc;
        r.acc_ema = 0.65f * r.acc_ema + 0.35f * (float)acc;
        if (d_step > 0) {
            float p_obs = (float)acc / (float)d_step;
            r.p_acc = std::clamp(0.70f * r.p_acc + 0.30f * p_obs, 0.15f, 0.95f);
        }
        r.last_acc = acc;
        r.last_d = d_step;

        int em = 0;
        for (int k = 0; k < acc; ++k) {
            emitted_flat_out[b * 4 + em++] = r.drafts[k];
            r.hist.push_back(r.drafts[k]);
            sync_flat[s_pos++] = r.drafts[k];
        }
        emitted_flat_out[b * 4 + em++] = bonus;
        r.hist.push_back(bonus);
        sync_flat[s_pos++] = bonus;
        emitted_cnts_out[b] = em;
        h->stat_emitted += (uint64_t)em;
        r.cur_tok = bonus;
        keep_m[b] = (uint32_t)(acc + 1);
        h_src[b] = ro;

        if (keep_m[b] == Kb) {
            need_rb[b] = false;
            std::swap(sq.ple_conv, sq.snap_ple_conv);
            for (int i = 0; i < 30; ++i) {
                std::swap(sq.gdn_conv[i], sq.snap_gdn_conv[i]);
                std::swap(sq.gdn_ssm[i], sq.snap_gdn_ssm[i]);
            }
        } else {
            need_rb[b] = true;
            sq.pos = old_pos[b] + keep_m[b];
            int32_t fh[8];
            fh[0] = sq.snap_ple_hist[0];
            fh[1] = sq.snap_ple_hist[1];
            for (uint32_t j = 0; j < keep_m[b]; ++j) fh[2 + j] = toks_flat[ro + j];
            sq.ple_hist[0] = fh[keep_m[b]];
            sq.ple_hist[1] = fh[keep_m[b] + 1];
        }
    }

    // 4. Batched rollback + 1-CB HETERO_BATCH Ragged R* drafting across ALL B slots!
    run_batch_draft(sids, need_rb, keep_m, h_src, sync_flat, B, 0);
    return 0;
}

} // extern "C"
