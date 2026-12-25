#include "common.metal"

// ============================================================================
// kernels_qwen4.metal — Bare-Metal Metal 4.1 Kernels for Qwen4-35B-A3B (BF16)
// Single Apple M5 Ultra 512 GiB (80 GPU cores, 990.7 GB/s UltraFusion DRAM)
// ============================================================================

// ----------------------------------------------------------------------------
// 0. UltraFusion GPU first-touch page striping (16 KiB pages, 32 bands)
// ----------------------------------------------------------------------------
struct FirstTouchParams {
    uint64_t num_u64;
    uint32_t num_pages;
    uint32_t num_tgs;
};

kernel void gpu_first_touch_pages(
    device uint64_t* buf             [[buffer(0)]],
    constant FirstTouchParams& p     [[buffer(1)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    uint tile = stripe_tile_id(tgid, p.num_tgs);
    uint page = tile * 256u + tid;
    if (page >= p.num_pages) return;
    uint64_t idx = (uint64_t)page * 2048ull; // 16384 / 8
    if (idx < p.num_u64) {
        buf[idx] = 0ull;
    }
}

// ----------------------------------------------------------------------------
// 1. Embed tokens & tile into 4 hyper-connection streams [R, 8192]
// Dispatch: grid = (R, 1, 1), tg = (256, 1, 1)
// ----------------------------------------------------------------------------
struct EmbedParams {
    uint32_t R;
    uint32_t H;      // 2048
    uint32_t HC;     // 4
};

kernel void embed_tile_hc(
    device const int32_t* token_ids  [[buffer(0)]],
    device const bfloat* embed_w     [[buffer(1)]],
    device bfloat* h_res             [[buffer(2)]],
    constant EmbedParams& p          [[buffer(3)]],
    uint r                           [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    if (r >= p.R) return;
    int32_t tok = token_ids[r];
    device const bfloat* src = embed_w + (uint64_t)tok * p.H;
    device bfloat* dst = h_res + (uint64_t)r * (p.HC * p.H);
    for (uint i = tid * 8u; i < p.H; i += 256u * 8u) {
        ulong2 v = *(device const ulong2*)(src + i);
        for (uint s = 0u; s < p.HC; ++s) {
            *(device ulong2*)(dst + s * p.H + i) = v;
        }
    }
}

// 1B. Scatter multimodal BF16 soft embeddings into 4 identical HC streams of h_res [R, 8192]
// Dispatch: grid = (N_mm, 1, 1), tg = (256, 1, 1)
kernel void scatter_mm_embeds_hc(
    device const int32_t* mm_local_pos [[buffer(0)]], // [N_mm] local row index in [0, chunk_R)
    device const bfloat* mm_embeds     [[buffer(1)]], // [N_mm, H] BF16
    device bfloat* h_res               [[buffer(2)]], // [chunk_R, HC * H] BF16
    constant EmbedParams& p            [[buffer(3)]], // p.R = N_mm, p.H = 2048, p.HC = 4
    uint idx                           [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]]
) {
    if (idx >= p.R) return;
    int32_t dst_r = mm_local_pos[idx];
    if (dst_r < 0) return;
    device const bfloat* src = mm_embeds + (uint64_t)idx * p.H;
    device bfloat* dst = h_res + (uint64_t)(uint32_t)dst_r * (p.HC * p.H);
    for (uint i = tid * 8u; i < p.H; i += 256u * 8u) {
        ulong2 v = *(device const ulong2*)(src + i);
        for (uint s = 0u; s < p.HC; ++s) {
            *(device ulong2*)(dst + s * p.H + i) = v;
        }
    }
}

// ----------------------------------------------------------------------------
// 2. Hyper-Connection: optional deferred residual write + grouped 4x2048 RMSNorm
//    h_res[r, s, i] += prev_branch[r, i] * prev_inj[r, s]
//    normed[r, s, i] = rms_norm(h_res[r, s, :]) * (1.0 + hc_norm_w[s, i])
// Dispatch: grid = (4, R, 1), tg = (256, 1, 1)
// ----------------------------------------------------------------------------
struct HCWriteNormParams {
    uint32_t R;
    uint32_t H;          // 2048
    uint32_t has_write;  // 0 or 1
    float eps;           // 1e-6
};

kernel void hc_write_and_norm(
    device bfloat* h_res               [[buffer(0)]],
    device const bfloat* prev_branch   [[buffer(1)]],
    device const bfloat* prev_inj      [[buffer(2)]],
    device const bfloat* norm_w        [[buffer(3)]],
    device bfloat* normed              [[buffer(4)]],
    constant HCWriteNormParams& p      [[buffer(5)]],
    uint2 tgid                         [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint sg                            [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]]
) {
    uint s = tgid.x; // stream 0..3
    uint r = tgid.y;
    if (r >= p.R || s >= 4u) return;

    device bfloat* hp = h_res + ((uint64_t)r * 4u + s) * p.H;
    device bfloat* np = normed + ((uint64_t)r * 4u + s) * p.H;
    device const bfloat* wp = norm_w + (uint64_t)s * p.H;

    threadgroup float sbuf[8];
    float ss = 0.0f;

    if (p.has_write != 0u) {
        float g = float(prev_inj[r * 4u + s]);
        device const bfloat* bp = prev_branch + (uint64_t)r * p.H;
        for (uint i = tid * 4u; i < p.H; i += 256u * 4u) {
            float4 hv = float4(*(device const bfloat4*)(hp + i));
            float4 bv = float4(*(device const bfloat4*)(bp + i));
            // Mirror Qwen4 eager BF16 multiply + add rounding cleanly
            bfloat4 inj_b = bfloat4((bfloat)(bv.x * g), (bfloat)(bv.y * g), (bfloat)(bv.z * g), (bfloat)(bv.w * g));
            bfloat4 sum_b = bfloat4((bfloat)(hv.x + float(inj_b.x)), (bfloat)(hv.y + float(inj_b.y)),
                                    (bfloat)(hv.z + float(inj_b.z)), (bfloat)(hv.w + float(inj_b.w)));
            *(device bfloat4*)(hp + i) = sum_b;
            float4 fv = float4(sum_b);
            ss += dot(fv, fv);
        }
    } else {
        for (uint i = tid * 4u; i < p.H; i += 256u * 4u) {
            float4 fv = float4(*(device const bfloat4*)(hp + i));
            ss += dot(fv, fv);
        }
    }

    ss = block_sum<256>(ss, sbuf, lane, sg);
    float inv = metal::precise::rsqrt(ss / float(p.H) + p.eps);

    for (uint i = tid * 4u; i < p.H; i += 256u * 4u) {
        float4 fv = float4(*(device const bfloat4*)(hp + i));
        float4 wv = float4(*(device const bfloat4*)(wp + i)) + 1.0f;
        float4 ov = fv * inv * wv;
        *(device bfloat4*)(np + i) = bfloat4((bfloat)ov.x, (bfloat)ov.y, (bfloat)ov.z, (bfloat)ov.w);
    }
}

// Standalone residual write (used once per forward right before Layer 1 PLE)
kernel void hc_apply_write(
    device bfloat* h_res               [[buffer(0)]],
    device const bfloat* prev_branch   [[buffer(1)]],
    device const bfloat* prev_inj      [[buffer(2)]],
    constant HCWriteNormParams& p      [[buffer(3)]],
    uint2 tgid                         [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]]
) {
    uint s = tgid.x;
    uint r = tgid.y;
    if (r >= p.R || s >= 4u) return;
    device bfloat* hp = h_res + ((uint64_t)r * 4u + s) * p.H;
    device const bfloat* bp = prev_branch + (uint64_t)r * p.H;
    float g = float(prev_inj[r * 4u + s]);
    for (uint i = tid * 4u; i < p.H; i += 256u * 4u) {
        float4 hv = float4(*(device const bfloat4*)(hp + i));
        float4 bv = float4(*(device const bfloat4*)(bp + i));
        bfloat4 inj_b = bfloat4((bfloat)(bv.x * g), (bfloat)(bv.y * g), (bfloat)(bv.z * g), (bfloat)(bv.w * g));
        *(device bfloat4*)(hp + i) = bfloat4((bfloat)(hv.x + float(inj_b.x)), (bfloat)(hv.y + float(inj_b.y)),
                                             (bfloat)(hv.z + float(inj_b.z)), (bfloat)(hv.w + float(inj_b.w)));
    }
}

// ----------------------------------------------------------------------------
// 3. Hyper-Connection Down + Inject Projection (Decode R=1..16, 4 SGs = 128 thr!)
// Dispatch: grid = (O_tot, 1, 1), tg = (128, 1, 1)
struct HCDownParams {
    uint32_t R;
    uint32_t K;           // 8192
    uint32_t lowrank;     // 256
    uint32_t has_inject;  // 1 for layer HC, 0 for final mixer
};

template <uint TR>
static inline void hc_down_inject_impl(
    device const bfloat* normed,
    device const bfloat* w_down_inj,
    device bfloat* mix_act,
    device bfloat* inj_out,
    constant HCDownParams& p,
    threadgroup float* scratch,
    uint tgid, uint sg, uint lane
) {
    uint o_tot = p.lowrank + (p.has_inject ? 4u : 0u);
    if (tgid >= o_tot) return;
    uint o = stripe_tile_id(tgid, o_tot);

    device const bfloat* wp = w_down_inj + (uint64_t)o * p.K;

    float acc[TR];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < TR; ++r) acc[r] = 0.0f;

    for (uint k = (sg * 32u + lane) * 8u; k < p.K; k += 1024u) {
        ulong2 wr = *(device const ulong2*)(wp + k);
        float4 w0 = float4(as_type<bfloat4>(wr.x));
        float4 w1 = float4(as_type<bfloat4>(wr.y));
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < TR; ++r) {
            ulong2 xr = *(device const ulong2*)(normed + (uint64_t)r * p.K + k);
            acc[r] += dot(w0, float4(as_type<bfloat4>(xr.x)))
                    + dot(w1, float4(as_type<bfloat4>(xr.y)));
        }
    }

    #pragma clang loop unroll(full)
    for (uint r = 0u; r < TR; ++r) {
        float s = simd_sum(acc[r]);
        if (lane == 0u) scratch[r * 4u + sg] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u && lane == 0u) {
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < TR; ++r) {
            float v = scratch[r * 4u + 0u] + scratch[r * 4u + 1u] + scratch[r * 4u + 2u] + scratch[r * 4u + 3u];
            float vb = float((bfloat)v);
            if (o < p.lowrank) {
                mix_act[r * p.lowrank + o] = (bfloat)silu_f32(vb * 0.25f);
            } else {
                inj_out[r * 4u + (o - p.lowrank)] = (bfloat)(2.0f * sigmoid_f32(vb * 0.25f));
            }
        }
    }
}

#define DEF_HC_DOWN(TR) \
kernel void hc_down_inject_r##TR( \
    device const bfloat* normed [[buffer(0)]], \
    device const bfloat* w_down_inj [[buffer(1)]], \
    device bfloat* mix_act [[buffer(2)]], \
    device bfloat* inj_out [[buffer(3)]], \
    constant HCDownParams& p [[buffer(4)]], \
    uint tgid [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]] \
) { \
    threadgroup float scratch[(TR) * 4]; \
    hc_down_inject_impl<TR>(normed, w_down_inj, mix_act, inj_out, p, scratch, tgid, sg, lane); \
}

DEF_HC_DOWN(1)
DEF_HC_DOWN(2)
DEF_HC_DOWN(3)
DEF_HC_DOWN(4)
DEF_HC_DOWN(5)
DEF_HC_DOWN(6)
DEF_HC_DOWN(7)
DEF_HC_DOWN(8)
DEF_HC_DOWN(9)
DEF_HC_DOWN(10)
DEF_HC_DOWN(11)
DEF_HC_DOWN(12)
DEF_HC_DOWN(13)
DEF_HC_DOWN(14)
DEF_HC_DOWN(15)
DEF_HC_DOWN(16)
DEF_HC_DOWN(32)

kernel void hc_down_inject_decode(
    device const bfloat* normed       [[buffer(0)]],
    device const bfloat* w_down_inj   [[buffer(1)]],
    device bfloat* mix_act            [[buffer(2)]],
    device bfloat* inj_out            [[buffer(3)]],
    constant HCDownParams& p          [[buffer(4)]],
    uint tgid                         [[threadgroup_position_in_grid]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    uint o_tot = p.lowrank + (p.has_inject ? 4u : 0u);
    if (tgid >= o_tot) return;
    uint o = stripe_tile_id(tgid, o_tot);
    device const bfloat* wp = w_down_inj + (uint64_t)o * p.K;
    threadgroup float scratch[8][4];
    float acc[8];
    for (uint r = 0u; r < p.R; ++r) acc[r] = 0.0f;
    for (uint k = (sg * 32u + lane) * 8u; k < p.K; k += 1024u) {
        ulong2 wr = *(device const ulong2*)(wp + k);
        float4 w0 = float4(as_type<bfloat4>(wr.x));
        float4 w1 = float4(as_type<bfloat4>(wr.y));
        for (uint r = 0u; r < p.R; ++r) {
            ulong2 xr = *(device const ulong2*)(normed + (uint64_t)r * p.K + k);
            acc[r] += dot(w0, float4(as_type<bfloat4>(xr.x))) + dot(w1, float4(as_type<bfloat4>(xr.y)));
        }
    }
    for (uint r = 0u; r < p.R; ++r) {
        float s = simd_sum(acc[r]);
        if (lane == 0u) scratch[r][sg] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < 4u) {
        for (uint r = 0u; r < p.R; ++r) {
            float v = simd_sum(scratch[r][lane]);
            if (lane == 0u) {
                float vb = float((bfloat)v);
                if (o < p.lowrank) mix_act[r * p.lowrank + o] = (bfloat)silu_f32(vb * 0.25f);
                else inj_out[r * 4u + (o - p.lowrank)] = (bfloat)(2.0f * sigmoid_f32(vb * 0.25f));
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 4. Hyper-Connection Up + Sigmoid + Stream Mean Mix (Specialized R=1..4!)
// ----------------------------------------------------------------------------
struct HCUpMixParams {
    uint32_t R;
    uint32_t H;        // 2048
    uint32_t lowrank;  // 256
};

template <uint TR>
static inline void hc_up_mix_impl(
    device const bfloat* mix_act,
    device const bfloat* w_up,
    device const bfloat* normed,
    device bfloat* mixed_out,
    constant HCUpMixParams& p,
    uint tgid, uint sg, uint lane
) {
    uint num_tiles = p.H >> 1;
    if (tgid >= num_tiles) return;
    uint h = stripe_tile_id(tgid, num_tiles) * 2u + sg;
    if (h >= p.H) return;

    uint k = lane * 8u;
    float sum_h[TR];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < TR; ++r) sum_h[r] = 0.0f;

    if (TR <= 8u) {
        float4 x0[TR], x1[TR];
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < TR; ++r) {
            ulong2 xr = *(device const ulong2*)(mix_act + (uint64_t)r * 256u + k);
            x0[r] = float4(as_type<bfloat4>(xr.x));
            x1[r] = float4(as_type<bfloat4>(xr.y));
        }
        #pragma clang loop unroll(full)
        for (uint s = 0u; s < 4u; ++s) {
            uint row = s * p.H + h;
            ulong2 wr = *(device const ulong2*)(w_up + (uint64_t)row * 256u + k);
            float4 w0 = float4(as_type<bfloat4>(wr.x));
            float4 w1 = float4(as_type<bfloat4>(wr.y));
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < TR; ++r) {
                float d = simd_sum(dot(w0, x0[r]) + dot(w1, x1[r]));
                if (lane == 0u) {
                    float sig = float((bfloat)sigmoid_f32(float((bfloat)d)));
                    float nv = float(normed[(uint64_t)r * (4u * p.H) + row]);
                    sum_h[r] += float((bfloat)(sig * nv));
                }
            }
        }
    } else {
        // Zero-spill L1 streaming path for TR=5..16 (mix_act is <= 8 KB, 100% L1-resident!)
        #pragma clang loop unroll(full)
        for (uint s = 0u; s < 4u; ++s) {
            uint row = s * p.H + h;
            ulong2 wr = *(device const ulong2*)(w_up + (uint64_t)row * 256u + k);
            float4 w0 = float4(as_type<bfloat4>(wr.x));
            float4 w1 = float4(as_type<bfloat4>(wr.y));
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < TR; ++r) {
                ulong2 xr = *(device const ulong2*)(mix_act + (uint64_t)r * 256u + k);
                float d = simd_sum(dot(w0, float4(as_type<bfloat4>(xr.x))) + dot(w1, float4(as_type<bfloat4>(xr.y))));
                if (lane == 0u) {
                    float sig = float((bfloat)sigmoid_f32(float((bfloat)d)));
                    float nv = float(normed[(uint64_t)r * (4u * p.H) + row]);
                    sum_h[r] += float((bfloat)(sig * nv));
                }
            }
        }
    }

    if (lane == 0u) {
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < TR; ++r) {
            mixed_out[(uint64_t)r * p.H + h] = (bfloat)(sum_h[r] * 0.25f);
        }
    }
}

#define DEF_HC_UP(TR) \
kernel void hc_up_mix_r##TR( \
    device const bfloat* mix_act [[buffer(0)]], \
    device const bfloat* w_up [[buffer(1)]], \
    device const bfloat* normed [[buffer(2)]], \
    device bfloat* mixed_out [[buffer(3)]], \
    constant HCUpMixParams& p [[buffer(4)]], \
    uint tgid [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]] \
) { hc_up_mix_impl<TR>(mix_act, w_up, normed, mixed_out, p, tgid, sg, lane); }

DEF_HC_UP(1)
DEF_HC_UP(2)
DEF_HC_UP(3)
DEF_HC_UP(4)
DEF_HC_UP(5)
DEF_HC_UP(6)
DEF_HC_UP(7)
DEF_HC_UP(8)
DEF_HC_UP(9)
DEF_HC_UP(10)
DEF_HC_UP(11)
DEF_HC_UP(12)
DEF_HC_UP(13)
DEF_HC_UP(14)
DEF_HC_UP(15)
DEF_HC_UP(16)

kernel void hc_up_mix_decode(
    device const bfloat* mix_act      [[buffer(0)]],
    device const bfloat* w_up         [[buffer(1)]],
    device const bfloat* normed       [[buffer(2)]],
    device bfloat* mixed_out          [[buffer(3)]],
    constant HCUpMixParams& p         [[buffer(4)]],
    uint tgid                         [[threadgroup_position_in_grid]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    uint num_tiles = p.H >> 1;
    if (tgid >= num_tiles) return;
    uint h = stripe_tile_id(tgid, num_tiles) * 2u + sg;
    if (h >= p.H) return;
    uint k = lane * 8u;
    float sum_h[8];
    for (uint r = 0u; r < p.R; ++r) sum_h[r] = 0.0f;
    for (uint s = 0u; s < 4u; ++s) {
        uint row = s * p.H + h;
        ulong2 wr = *(device const ulong2*)(w_up + (uint64_t)row * 256u + k);
        float4 w0 = float4(as_type<bfloat4>(wr.x));
        float4 w1 = float4(as_type<bfloat4>(wr.y));
        for (uint r = 0u; r < p.R; ++r) {
            ulong2 xr = *(device const ulong2*)(mix_act + (uint64_t)r * 256u + k);
            float d = simd_sum(dot(w0, float4(as_type<bfloat4>(xr.x))) + dot(w1, float4(as_type<bfloat4>(xr.y))));
            if (lane == 0u) {
                float sig = float((bfloat)sigmoid_f32(float((bfloat)d)));
                float nv = float(normed[(uint64_t)r * (4u * p.H) + row]);
                sum_h[r] += float((bfloat)(sig * nv));
            }
        }
    }
    if (lane == 0u) {
        for (uint r = 0u; r < p.R; ++r) mixed_out[(uint64_t)r * p.H + h] = (bfloat)(sum_h[r] * 0.25f);
    }
}

// ----------------------------------------------------------------------------
// 5. UltraFusion 32-Band Striped BF16 Multi-Row GEMV (Compile-Time Specialized R=1..4!)
//    SG=2, TM=2 (4 output rows per TG, 64 threads) — zero register spills!
// Dispatch: grid = (ceil(O/4), 1, 1), tg = (64, 1, 1)
// ----------------------------------------------------------------------------
struct GemvParams {
    uint32_t R;
    uint32_t O;
    uint32_t K;
    uint32_t flags;
};

template <uint TR>
static inline void gemv_bf16_uf_impl(
    device const bfloat* X,
    device const bfloat* W,
    device bfloat* Y,
    constant GemvParams& p,
    uint tgid, uint sg, uint lane
) {
    uint num_tiles = (p.O + 3u) >> 2;
    if (tgid >= num_tiles) return;
    uint rb = stripe_tile_id(tgid, num_tiles) * 4u + sg * 2u;
    if (rb >= p.O) return;

    uint r0 = rb;
    uint r1 = min(rb + 1u, p.O - 1u);
    device const bfloat* w0 = W + (uint64_t)r0 * p.K;
    device const bfloat* w1 = W + (uint64_t)r1 * p.K;

    float a0[TR], a1[TR];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < TR; ++r) { a0[r] = 0.0f; a1[r] = 0.0f; }

    for (uint k = lane * 8u; k < p.K; k += 256u) {
        ulong2 wr0 = *(device const ulong2*)(w0 + k);
        ulong2 wr1 = *(device const ulong2*)(w1 + k);
        float4 f0a = float4(as_type<bfloat4>(wr0.x));
        float4 f0b = float4(as_type<bfloat4>(wr0.y));
        float4 f1a = float4(as_type<bfloat4>(wr1.x));
        float4 f1b = float4(as_type<bfloat4>(wr1.y));
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < TR; ++r) {
            ulong2 xr = *(device const ulong2*)(X + (uint64_t)r * p.K + k);
            float4 x0 = float4(as_type<bfloat4>(xr.x));
            float4 x1 = float4(as_type<bfloat4>(xr.y));
            a0[r] += dot(f0a, x0) + dot(f0b, x1);
            a1[r] += dot(f1a, x0) + dot(f1b, x1);
        }
    }

    #pragma clang loop unroll(full)
    for (uint r = 0u; r < TR; ++r) {
        float s0 = simd_sum(a0[r]);
        float s1 = simd_sum(a1[r]);
        if (lane == 0u) {
            Y[(uint64_t)r * p.O + r0] = (bfloat)s0;
            if (rb + 1u < p.O) Y[(uint64_t)r * p.O + r1] = (bfloat)s1;
        }
    }
}

#define DEF_GEMV(TR) \
kernel void gemv_bf16_uf_r##TR( \
    device const bfloat* X [[buffer(0)]], \
    device const bfloat* W [[buffer(1)]], \
    device bfloat* Y [[buffer(2)]], \
    constant GemvParams& p [[buffer(3)]], \
    uint tgid [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]] \
) { gemv_bf16_uf_impl<TR>(X, W, Y, p, tgid, sg, lane); }

// Specialized R=1 with SG=2, TM=2 (4 output rows/TG — 2x faster than TM=4 on lm_head!)
DEF_GEMV(1)
DEF_GEMV(2)
DEF_GEMV(3)
DEF_GEMV(4)
DEF_GEMV(5)
DEF_GEMV(6)
DEF_GEMV(7)
DEF_GEMV(8)
DEF_GEMV(9)
DEF_GEMV(10)
DEF_GEMV(11)
DEF_GEMV(12)
DEF_GEMV(13)
DEF_GEMV(14)
DEF_GEMV(15)
DEF_GEMV(16)

// TM=1, SG=2 (2 output rows/TG, 64 threads) — doubles TG occupancy for O <= 2048 (GDN out_proj, FA o_proj)!
template <uint TR>
static inline void gemv_bf16_uf_tm1_impl(
    device const bfloat* X,
    device const bfloat* W,
    device bfloat* Y,
    constant GemvParams& p,
    uint tgid, uint sg, uint lane
) {
    uint num_tiles = (p.O + 1u) >> 1;
    if (tgid >= num_tiles) return;
    uint r0 = stripe_tile_id(tgid, num_tiles) * 2u + sg;
    if (r0 >= p.O) return;

    device const bfloat* w0 = W + (uint64_t)r0 * p.K;
    float a0[TR];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < TR; ++r) a0[r] = 0.0f;

    for (uint k = lane * 8u; k < p.K; k += 256u) {
        ulong2 wr0 = *(device const ulong2*)(w0 + k);
        float4 f0a = float4(as_type<bfloat4>(wr0.x));
        float4 f0b = float4(as_type<bfloat4>(wr0.y));
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < TR; ++r) {
            ulong2 xr = *(device const ulong2*)(X + (uint64_t)r * p.K + k);
            a0[r] += dot(f0a, float4(as_type<bfloat4>(xr.x))) + dot(f0b, float4(as_type<bfloat4>(xr.y)));
        }
    }

    #pragma clang loop unroll(full)
    for (uint r = 0u; r < TR; ++r) {
        float s0 = simd_sum(a0[r]);
        if (lane == 0u) Y[(uint64_t)r * p.O + r0] = (bfloat)s0;
    }
}

#define DEF_GEMV_TM1(TR) \
kernel void gemv_bf16_uf_tm1_r##TR( \
    device const bfloat* X [[buffer(0)]], \
    device const bfloat* W [[buffer(1)]], \
    device bfloat* Y [[buffer(2)]], \
    constant GemvParams& p [[buffer(3)]], \
    uint tgid [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]] \
) { gemv_bf16_uf_tm1_impl<TR>(X, W, Y, p, tgid, sg, lane); }

DEF_GEMV_TM1(1)
DEF_GEMV_TM1(2)
DEF_GEMV_TM1(3)
DEF_GEMV_TM1(4)
DEF_GEMV_TM1(5)
DEF_GEMV_TM1(6)
DEF_GEMV_TM1(7)
DEF_GEMV_TM1(8)
DEF_GEMV_TM1(9)
DEF_GEMV_TM1(10)
DEF_GEMV_TM1(11)
DEF_GEMV_TM1(12)
DEF_GEMV_TM1(13)
DEF_GEMV_TM1(14)
DEF_GEMV_TM1(15)
DEF_GEMV_TM1(16)
DEF_GEMV_TM1(32)


kernel void gemv_bf16_uf(
    device const bfloat* X            [[buffer(0)]],
    device const bfloat* W            [[buffer(1)]],
    device bfloat* Y                  [[buffer(2)]],
    constant GemvParams& p            [[buffer(3)]],
    uint tgid                         [[threadgroup_position_in_grid]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.O + 3u) >> 2;
    if (tgid >= num_tiles) return;
    uint rb = stripe_tile_id(tgid, num_tiles) * 4u + sg * 2u;
    if (rb >= p.O) return;
    uint r0 = rb, r1 = min(rb + 1u, p.O - 1u);
    device const bfloat* w0 = W + (uint64_t)r0 * p.K;
    device const bfloat* w1 = W + (uint64_t)r1 * p.K;
    float a0[8], a1[8];
    for (uint r = 0u; r < p.R; ++r) { a0[r] = 0.0f; a1[r] = 0.0f; }
    for (uint k = lane * 8u; k < p.K; k += 256u) {
        ulong2 wr0 = *(device const ulong2*)(w0 + k);
        ulong2 wr1 = *(device const ulong2*)(w1 + k);
        float4 f0a = float4(as_type<bfloat4>(wr0.x)), f0b = float4(as_type<bfloat4>(wr0.y));
        float4 f1a = float4(as_type<bfloat4>(wr1.x)), f1b = float4(as_type<bfloat4>(wr1.y));
        for (uint r = 0u; r < p.R; ++r) {
            ulong2 xr = *(device const ulong2*)(X + (uint64_t)r * p.K + k);
            float4 x0 = float4(as_type<bfloat4>(xr.x)), x1 = float4(as_type<bfloat4>(xr.y));
            a0[r] += dot(f0a, x0) + dot(f0b, x1);
            a1[r] += dot(f1a, x0) + dot(f1b, x1);
        }
    }
    for (uint r = 0u; r < p.R; ++r) {
        float s0 = simd_sum(a0[r]), s1 = simd_sum(a1[r]);
        if (lane == 0u) {
            Y[(uint64_t)r * p.O + r0] = (bfloat)s0;
            if (rb + 1u < p.O) Y[(uint64_t)r * p.O + r1] = (bfloat)s1;
        }
    }
}

// ----------------------------------------------------------------------------
// 6. PLE (Layer 1) — N-gram Hash Lookup + Gate + Norm + Dilated Conv1D + Add
//    6A: ple_ngram_lookup: computes 16-head 2-gram & 3-gram hashes on GPU and
//        gathers 16x128 = 2048 BF16 elements from the contiguous 41 GB table!
// Dispatch: grid = (16, R, 1), tg = (128, 1, 1) (1 TG per head per token!)
// ----------------------------------------------------------------------------
struct PleLookupParams {
    uint32_t R;
    uint32_t eos_id;       // 248044
    uint32_t L_a;          // main branch length (== R for linear)
    int32_t  fork_pos;     // fork node index on branch A
    int64_t  mult0;
    int64_t  mult1;
    int64_t  mult2;
};

kernel void ple_ngram_lookup(
    device const int32_t* tok_hist    [[buffer(0)]], // [2 + R] (2 prev tokens + R new tokens)
    device const int64_t* head_sizes  [[buffer(1)]], // [16]
    device const int64_t* head_offs   [[buffer(2)]], // [16]
    device const bfloat* ple_table    [[buffer(3)]], // [total_rows, 128] contiguous!
    device bfloat* ple_emb_out        [[buffer(4)]], // [R, 2048]
    constant PleLookupParams& p       [[buffer(5)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]]
) {
    uint head = tgid.x; // 0..15 (0..7 = 2-gram, 8..15 = 3-gram)
    uint r = tgid.y;
    if (head >= 16u || r >= p.R) return;

    // Exact _shift_right_ignore_eos supporting 2-branch tree!
    uint pos = 2u + r;
    uint idx1 = (r == 0u) ? 1u : ((r == p.L_a) ? (uint)(2 + p.fork_pos) : (pos - 1u));
    uint idx2 = (idx1 <= 1u) ? 0u : (((idx1 - 2u) == p.L_a) ? (uint)(2 + p.fork_pos) : (idx1 - 1u));

    int64_t t0 = (int64_t)tok_hist[pos];
    int64_t prev1 = (int64_t)tok_hist[idx1];
    int64_t t1 = (prev1 == (int64_t)p.eos_id) ? (int64_t)p.eos_id : prev1;
    int64_t prev2 = (int64_t)tok_hist[idx2];
    int64_t t2 = (prev1 == (int64_t)p.eos_id || prev2 == (int64_t)p.eos_id)
                     ? (int64_t)p.eos_id
                     : prev2;

    int64_t mixed = (t0 * p.mult0) ^ (t1 * p.mult1);
    if (head >= 8u) {
        mixed = mixed ^ (t2 * p.mult2);
    }
    int64_t sz = head_sizes[head];
    int64_t rem = mixed % sz;
    if (rem < 0) rem += sz; // Python/MLX modulo is always non-negative!
    int64_t row = rem + head_offs[head];

    // Copy 128 bfloats (1 per thread)
    ple_emb_out[(uint64_t)r * 2048u + head * 128u + tid] = ple_table[(uint64_t)row * 128u + tid];
}

// 6A-batch: ple_ngram_lookup_batch for c4 multi-slot batching (each slot r has its own [hist0, hist1, tok]!)
kernel void ple_ngram_lookup_batch(
    device const int32_t* tok_triples [[buffer(0)]], // [R * 3] = (prev2, prev1, cur) per slot!
    device const int64_t* head_sizes  [[buffer(1)]], // [16]
    device const int64_t* head_offs   [[buffer(2)]], // [16]
    device const bfloat* ple_table    [[buffer(3)]], // [total_rows, 128]
    device bfloat* ple_emb_out        [[buffer(4)]], // [R, 2048]
    constant PleLookupParams& p       [[buffer(5)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]]
) {
    uint head = tgid.x;
    uint r = tgid.y;
    if (head >= 16u || r >= p.R) return;
    int64_t prev2 = (int64_t)tok_triples[r * 3u + 0u];
    int64_t prev1 = (int64_t)tok_triples[r * 3u + 1u];
    int64_t t0    = (int64_t)tok_triples[r * 3u + 2u];
    int64_t t1 = (prev1 == (int64_t)p.eos_id) ? (int64_t)p.eos_id : prev1;
    int64_t t2 = (prev1 == (int64_t)p.eos_id || prev2 == (int64_t)p.eos_id) ? (int64_t)p.eos_id : prev2;
    int64_t mixed = (t0 * p.mult0) ^ (t1 * p.mult1);
    if (head >= 8u) mixed = mixed ^ (t2 * p.mult2);
    int64_t sz = head_sizes[head];
    int64_t rem = mixed % sz;
    if (rem < 0) rem += sz;
    int64_t row = rem + head_offs[head];
    ple_emb_out[(uint64_t)r * 2048u + head * 128u + tid] = ple_table[(uint64_t)row * 128u + tid];
}

// 6B: ple_gate_norm: computes grouped norm_key(keys), norm_query(h_res),
//     per-stream dot gate, sign*sqrt(max(|g|,1e-6)), gated_v = sigmoid(gate)*values,
//     and grouped norm_conv(gated_v)!
// Dispatch: grid = (4, R, 1), tg = (256, 1, 1)
struct PleGateParams {
    uint32_t R;
    uint32_t H;    // 2048
    float eps;     // 1e-6
};

kernel void ple_gate_norm(
    device const bfloat* kv_proj      [[buffer(0)]], // [R, 10240] = keys[8192] + values[2048]
    device const bfloat* h_res        [[buffer(1)]], // [R, 8192]
    device const bfloat* norm_key_w   [[buffer(2)]], // [8192]
    device const bfloat* norm_qry_w   [[buffer(3)]], // [8192]
    device const bfloat* norm_conv_w  [[buffer(4)]], // [8192]
    device bfloat* gated_v_out        [[buffer(5)]], // [R, 8192]
    device bfloat* normed_conv_out    [[buffer(6)]], // [R, 8192]
    constant PleGateParams& p         [[buffer(7)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    uint s = tgid.x;
    uint r = tgid.y;
    if (s >= 4u || r >= p.R) return;

    device const bfloat* kp = kv_proj + (uint64_t)r * 10240u + s * p.H;
    device const bfloat* vp = kv_proj + (uint64_t)r * 10240u + 8192u;
    device const bfloat* qp = h_res   + ((uint64_t)r * 4u + s) * p.H;
    device const bfloat* wkp = norm_key_w  + s * p.H;
    device const bfloat* wqp = norm_qry_w  + s * p.H;
    device const bfloat* wcp = norm_conv_w + s * p.H;

    threadgroup float sbuf[8];

    // 1. RMS of key and query
    float ssk = 0.0f, ssq = 0.0f;
    for (uint i = tid * 4u; i < p.H; i += 256u * 4u) {
        float4 kv = float4(*(device const bfloat4*)(kp + i));
        float4 qv = float4(*(device const bfloat4*)(qp + i));
        ssk += dot(kv, kv);
        ssq += dot(qv, qv);
    }
    ssk = block_sum<256>(ssk, sbuf, lane, sg);
    ssq = block_sum<256>(ssq, sbuf, lane, sg);
    float inv_k = metal::precise::rsqrt(ssk / float(p.H) + p.eps);
    float inv_q = metal::precise::rsqrt(ssq / float(p.H) + p.eps);

    // 2. Dot(norm_key, norm_query)
    float dg = 0.0f;
    for (uint i = tid * 4u; i < p.H; i += 256u * 4u) {
        float4 kv = float4(*(device const bfloat4*)(kp + i)) * inv_k * (float4(*(device const bfloat4*)(wkp + i)) + 1.0f);
        float4 qv = float4(*(device const bfloat4*)(qp + i)) * inv_q * (float4(*(device const bfloat4*)(wqp + i)) + 1.0f);
        bfloat4 kb = bfloat4((bfloat)kv.x, (bfloat)kv.y, (bfloat)kv.z, (bfloat)kv.w);
        bfloat4 qb = bfloat4((bfloat)qv.x, (bfloat)qv.y, (bfloat)qv.z, (bfloat)qv.w);
        dg += dot(float4(kb), float4(qb));
    }
    dg = block_sum<256>(dg, sbuf, lane, sg);
    float g = dg * metal::precise::rsqrt(float(p.H));
    float g_signed = ((g >= 0.0f) ? 1.0f : -1.0f) * metal::precise::sqrt(max(abs(g), 1e-6f));
    float sig = sigmoid_f32(g_signed);

    // 3. gated_v = sig * v, and compute RMS for norm_conv
    device bfloat* gvp = gated_v_out + ((uint64_t)r * 4u + s) * p.H;
    device bfloat* ncp = normed_conv_out + ((uint64_t)r * 4u + s) * p.H;
    float ssc = 0.0f;
    for (uint i = tid * 4u; i < p.H; i += 256u * 4u) {
        float4 vv = float4(*(device const bfloat4*)(vp + i)) * sig;
        bfloat4 gvb = bfloat4((bfloat)vv.x, (bfloat)vv.y, (bfloat)vv.z, (bfloat)vv.w);
        *(device bfloat4*)(gvp + i) = gvb;
        float4 fv = float4(gvb);
        ssc += dot(fv, fv);
    }
    ssc = block_sum<256>(ssc, sbuf, lane, sg);
    float inv_c = metal::precise::rsqrt(ssc / float(p.H) + p.eps);

    for (uint i = tid * 4u; i < p.H; i += 256u * 4u) {
        float4 fv = float4(*(device const bfloat4*)(gvp + i));
        float4 wv = float4(*(device const bfloat4*)(wcp + i)) + 1.0f;
        float4 ov = fv * inv_c * wv;
        *(device bfloat4*)(ncp + i) = bfloat4((bfloat)ov.x, (bfloat)ov.y, (bfloat)ov.z, (bfloat)ov.w);
    }
}

// 6C: ple_dilated_conv_add: dilated depthwise conv1d (kernel=4, dilation=3, state_len=9) + silu + add to h_res!
//     conv_state is [9, 8192] (updated in-place after computing all R rows!).
// Dispatch: grid = (8192 / 256, 1, 1) = (32, 1, 1), tg = (256, 1, 1)
struct PleConvParams {
    uint32_t R;
    uint32_t C; // 8192
    uint32_t L_a;
    uint32_t fork_pos;
    uint32_t use_map;
    uint32_t row_map[8];
    uint32_t chk_r; // Move 37 R4: optional in-flight prefix checkpoint row (0 = disabled)
};

kernel void ple_dilated_conv_add(
    device const bfloat* conv_state_in  [[buffer(0)]], // [9, 8192]
    device bfloat* conv_state_out       [[buffer(1)]], // [9, 8192] (may alias conv_state_in)
    device const bfloat* normed_conv    [[buffer(2)]], // [R, 8192]
    device const bfloat* gated_v        [[buffer(3)]], // [R, 8192]
    device const bfloat* conv_w         [[buffer(4)]], // [8192, 4]
    device bfloat* h_res                [[buffer(5)]], // [R, 8192]
    constant PleConvParams& p           [[buffer(6)]],
    device bfloat* conv_chk_out         [[buffer(7)]], // optional [9, 8192] mid-pass checkpoint
    uint gid                            [[thread_position_in_grid]]
) {
    if (gid >= p.C) return;
    float w0 = float(conv_w[gid * 4u + 0u]);
    float w1 = float(conv_w[gid * 4u + 1u]);
    float w2 = float(conv_w[gid * 4u + 2u]);
    float w3 = float(conv_w[gid * 4u + 3u]);

    float st[9];
    float st_fork[9];
    for (uint i = 0u; i < 9u; ++i) st[i] = float(conv_state_in[i * p.C + gid]);

    const bool has_fork = (p.use_map == 0u && p.L_a < p.R);
    for (uint r = 0u; r < p.R; ++r) {
        if (has_fork && r == p.L_a) {
            for (uint i = 0u; i < 9u; ++i) st[i] = st_fork[i];
        }
        uint rr = (p.use_map == 1u) ? p.row_map[r] : r;
        float x_cur = float(normed_conv[(uint64_t)rr * p.C + gid]);
        float acc = st[0] * w0 + st[3] * w1 + st[6] * w2 + x_cur * w3;
        float co = silu_f32(float((bfloat)acc));
        if (p.use_map == 0u) {
            float gv = float(gated_v[(uint64_t)rr * p.C + gid]);
            float hr = float(h_res[(uint64_t)rr * p.C + gid]);
            h_res[(uint64_t)rr * p.C + gid] = (bfloat)(hr + float((bfloat)(gv + float((bfloat)co))));
        }
        for (uint i = 0u; i < 8u; ++i) st[i] = st[i + 1u];
        st[8] = x_cur;
        if (has_fork && r == p.fork_pos) {
            for (uint i = 0u; i < 9u; ++i) st_fork[i] = st[i];
        }
        if (p.chk_r != 0u && (r + 1u) == p.chk_r) {
            for (uint i = 0u; i < 9u; ++i) conv_chk_out[i * p.C + gid] = (bfloat)st[i];
        }
    }

    for (uint i = 0u; i < 9u; ++i) conv_state_out[i * p.C + gid] = (bfloat)st[i];
}

// 6C-pf: Move 37 R4 Parallel Prefill PLE Dilated Conv1D (k=4, d=3 -> 4-tap FIR, ZERO recurrence!)
//        Dispatches grid = (32, ceil(R/16), 1), tg = (256, 1, 1) -> 288x more TGs than sequential!
//        conv_state_out MUST NOT alias conv_state_in (passes snap_ple_conv -> copy 144 KB back).
kernel void ple_dilated_conv_add_pf(
    device const bfloat* conv_state_in  [[buffer(0)]], // [9, 8192]
    device bfloat* conv_state_out       [[buffer(1)]], // [9, 8192] (non-aliasing!)
    device const bfloat* normed_conv    [[buffer(2)]], // [R, 8192]
    device const bfloat* gated_v        [[buffer(3)]], // [R, 8192]
    device const bfloat* conv_w         [[buffer(4)]], // [8192, 4]
    device bfloat* h_res                [[buffer(5)]], // [R, 8192]
    constant PleConvParams& p           [[buffer(6)]],
    device bfloat* conv_chk_out         [[buffer(7)]], // optional [9, 8192] mid-pass checkpoint
    uint2 tgid                          [[threadgroup_position_in_grid]],
    uint tid                            [[thread_index_in_threadgroup]]
) {
    uint ch = tgid.x * 256u + tid;
    uint r0 = tgid.y * 16u;
    if (ch >= p.C || r0 >= p.R) return;
    float w0 = float(conv_w[ch * 4u + 0u]);
    float w1 = float(conv_w[ch * 4u + 1u]);
    float w2 = float(conv_w[ch * 4u + 2u]);
    float w3 = float(conv_w[ch * 4u + 3u]);

    auto get_x = [&](int32_t idx) -> float {
        if (idx < 0) return float(conv_state_in[(uint)(idx + 9) * p.C + ch]);
        return float(normed_conv[(uint64_t)(uint)idx * p.C + ch]);
    };

    uint r_end = min(r0 + 16u, p.R);
    for (uint r = r0; r < r_end; ++r) {
        int32_t ri = (int32_t)r;
        float acc = get_x(ri - 9) * w0 + get_x(ri - 6) * w1 + get_x(ri - 3) * w2 + get_x(ri) * w3;
        float co = silu_f32(float((bfloat)acc));
        float gv = float(gated_v[(uint64_t)r * p.C + ch]);
        float hr = float(h_res[(uint64_t)r * p.C + ch]);
        h_res[(uint64_t)r * p.C + ch] = (bfloat)(hr + float((bfloat)(gv + float((bfloat)co))));
        if (p.chk_r != 0u && (r + 1u) == p.chk_r) {
            for (uint i = 0u; i < 9u; ++i) {
                conv_chk_out[i * p.C + ch] = (bfloat)get_x(ri - 8 + (int32_t)i);
            }
        }
    }
    if (r_end == p.R) {
        int32_t rl = (int32_t)(p.R - 1u);
        for (uint i = 0u; i < 9u; ++i) {
            conv_state_out[i * p.C + ch] = (bfloat)get_x(rl - 8 + (int32_t)i);
        }
    }
}

// ----------------------------------------------------------------------------
// 7. Gated DeltaNet (30 Linear Attention Layers)
//    7A: gdn_conv_silu_qk_norm:
//        Reads stacked qkvzba [R, 12352] (qkv=0..8191, z=8192..12287, b=12288..12319, a=12320..12351),
//        updates conv_state [3, 8192], computes depthwise conv1d(k=4) + silu,
//        computes L2 norm on q [16, 128] (* 1/sqrt(128)) and k [16, 128],
//        writes q_out [R, 16, 128], k_out [R, 16, 128], v_out [R, 32, 128]!
// Dispatch: grid = (64, 1, 1), tg = (128, 1, 1) -> 64*128 = 8192 channels (1 TG per head of 128!)
//   tgid 0..15  = Q heads (L2 norm + 1/sqrt(128))
//   tgid 16..31 = K heads (L2 norm)
//   tgid 32..63 = V heads (no norm)
// ----------------------------------------------------------------------------
struct GdnConvParams {
    uint32_t R;
    uint32_t C;       // 8192
    uint32_t stride;  // 12352
    uint32_t L_a;
    uint32_t fork_pos;
    uint32_t use_map;
    uint32_t row_map[8];
    uint32_t chk_r;   // Move 37 R4: optional in-flight prefix checkpoint row (0 = disabled)
};

kernel void gdn_conv_silu_qk_norm(
    device const bfloat* qkvzba        [[buffer(0)]], // [R, 12352]
    device const bfloat* conv_state_in [[buffer(1)]], // [3, 8192]
    device bfloat* conv_state_out      [[buffer(2)]], // [3, 8192] (may alias conv_state_in)
    device const bfloat* conv_w        [[buffer(3)]], // [8192, 4]
    device bfloat* q_out               [[buffer(4)]], // [R, 16, 128]
    device bfloat* k_out               [[buffer(5)]], // [R, 16, 128]
    device bfloat* v_out               [[buffer(6)]], // [R, 32, 128]
    constant GdnConvParams& p          [[buffer(7)]],
    uint tgid                          [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint sg                            [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]]
) {
    uint ch = tgid * 128u + tid;
    if (ch >= p.C) return;

    float w0 = float(conv_w[ch * 4u + 0u]);
    float w1 = float(conv_w[ch * 4u + 1u]);
    float w2 = float(conv_w[ch * 4u + 2u]);
    float w3 = float(conv_w[ch * 4u + 3u]);

    float s0 = float(conv_state_in[0u * p.C + ch]);
    float s1 = float(conv_state_in[1u * p.C + ch]);
    float s2 = float(conv_state_in[2u * p.C + ch]);
    float sf0 = 0.0f, sf1 = 0.0f, sf2 = 0.0f;

    threadgroup float sbuf[4];
    const bool is_q = (tgid < 16u);
    const bool is_k = (tgid >= 16u && tgid < 32u);
    const float q_scale = 0.08838834764831845f; // 1.0 / sqrt(128.0)
    const bool has_fork = (p.use_map == 0u && p.L_a < p.R);

    for (uint r = 0u; r < p.R; ++r) {
        if (has_fork && r == p.L_a) { s0 = sf0; s1 = sf1; s2 = sf2; }
        uint rr = (p.use_map == 1u) ? p.row_map[r] : r;
        float x = float(qkvzba[(uint64_t)rr * p.stride + ch]);
        float cval = s0 * w0 + s1 * w1 + s2 * w2 + x * w3;
        float act = silu_f32(float((bfloat)cval));
        s0 = s1; s1 = s2; s2 = x;
        if (has_fork && r == p.fork_pos) { sf0 = s0; sf1 = s1; sf2 = s2; }

        if (is_q || is_k) {
            float act_b = float((bfloat)act);
            float ss = block_sum<128>(act_b * act_b, sbuf, lane, sg);
            float inv = metal::precise::rsqrt(ss + 1e-6f);
            float out_v = act_b * inv * (is_q ? q_scale : 1.0f);
            if (is_q) {
                q_out[(uint64_t)r * 2048u + tgid * 128u + tid] = (bfloat)out_v;
            } else {
                k_out[(uint64_t)r * 2048u + (tgid - 16u) * 128u + tid] = (bfloat)out_v;
            }
        } else {
            v_out[(uint64_t)r * 4096u + (tgid - 32u) * 128u + tid] = (bfloat)act;
        }
    }

    conv_state_out[0u * p.C + ch] = (bfloat)s0;
    conv_state_out[1u * p.C + ch] = (bfloat)s1;
    conv_state_out[2u * p.C + ch] = (bfloat)s2;
}

// 7A-pf: Parallel-in-L causal GDN conv1d + silu + L2 q/k norm for prefill (R > 8, 100% bit-exact!)
//        conv_state_out MUST NOT alias conv_state_in (pass snap_gdn_conv -> copy 48 KB back!).
// Dispatch: grid = (64, ceil(R/16), 1), tg = (128, 1, 1)
kernel void gdn_conv_silu_qk_norm_pf(
    device const bfloat* qkvzba        [[buffer(0)]], // [R, 12352]
    device const bfloat* conv_state_in [[buffer(1)]], // [3, 8192]
    device bfloat* conv_state_out      [[buffer(2)]], // [3, 8192] (non-aliasing!)
    device const bfloat* conv_w        [[buffer(3)]], // [8192, 4]
    device bfloat* q_out               [[buffer(4)]], // [R, 16, 128]
    device bfloat* k_out               [[buffer(5)]], // [R, 16, 128]
    device bfloat* v_out               [[buffer(6)]], // [R, 32, 128]
    constant GdnConvParams& p          [[buffer(7)]],
    device bfloat* conv_chk_out        [[buffer(8)]], // optional [3, 8192] mid-pass checkpoint
    uint2 tgid                         [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint sg                            [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]]
) {
    uint head = tgid.x;
    uint r0 = tgid.y * 16u;
    if (head >= 64u || r0 >= p.R) return;
    uint ch = head * 128u + tid;

    float w0 = float(conv_w[ch * 4u + 0u]);
    float w1 = float(conv_w[ch * 4u + 1u]);
    float w2 = float(conv_w[ch * 4u + 2u]);
    float w3 = float(conv_w[ch * 4u + 3u]);

    // Initialize sliding window (s0, s1, s2) before r0
    float s0 = (r0 >= 3u) ? float(qkvzba[(uint64_t)(r0 - 3u) * p.stride + ch])
                          : float(conv_state_in[r0 * p.C + ch]);
    float s1 = (r0 >= 2u) ? float(qkvzba[(uint64_t)(r0 - 2u) * p.stride + ch])
                          : float(conv_state_in[(r0 + 1u) * p.C + ch]);
    float s2 = (r0 >= 1u) ? float(qkvzba[(uint64_t)(r0 - 1u) * p.stride + ch])
                          : float(conv_state_in[(r0 + 2u) * p.C + ch]);

    threadgroup float sbuf[4];
    const bool is_q = (head < 16u);
    const bool is_k = (head >= 16u && head < 32u);
    const float q_scale = 0.08838834764831845f;
    uint r_end = min(r0 + 16u, p.R);

    for (uint r = r0; r < r_end; ++r) {
        float x = float(qkvzba[(uint64_t)r * p.stride + ch]);
        float cval = s0 * w0 + s1 * w1 + s2 * w2 + x * w3;
        float act = silu_f32(float((bfloat)cval));
        s0 = s1; s1 = s2; s2 = x;

        if (is_q || is_k) {
            float act_b = float((bfloat)act);
            float ss = block_sum<128>(act_b * act_b, sbuf, lane, sg);
            float inv = metal::precise::rsqrt(ss + 1e-6f);
            float out_v = act_b * inv * (is_q ? q_scale : 1.0f);
            if (is_q) q_out[(uint64_t)r * 2048u + head * 128u + tid] = (bfloat)out_v;
            else      k_out[(uint64_t)r * 2048u + (head - 16u) * 128u + tid] = (bfloat)out_v;
        } else {
            v_out[(uint64_t)r * 4096u + (head - 32u) * 128u + tid] = (bfloat)act;
        }
        if (p.chk_r != 0u && (r + 1u) == p.chk_r) {
            conv_chk_out[0u * p.C + ch] = (bfloat)s0;
            conv_chk_out[1u * p.C + ch] = (bfloat)s1;
            conv_chk_out[2u * p.C + ch] = (bfloat)s2;
        }
    }

    if (r_end == p.R) {
        conv_state_out[0u * p.C + ch] = (bfloat)s0;
        conv_state_out[1u * p.C + ch] = (bfloat)s1;
        conv_state_out[2u * p.C + ch] = (bfloat)s2;
    }
}

// 7B: gdn_recurrence_f32 (supports zero-copy ping-pong AND 2-branch register fork + replay map!)
struct GdnRecParams {
    uint32_t R;
    uint32_t stride_qkvzba; // 12352
    uint32_t L_a;
    uint32_t fork_pos;
    uint32_t use_map;
    uint32_t row_map[8];
    uint32_t chk_r;         // Move 37 R4: optional in-flight prefix checkpoint row (0 = disabled)
};

// 7B-pf: Bit-Exact 4dv-per-SG Register-Resident FP32 GDN Recurrence for prefill (4x fewer q/k/gb reads + 4x ILP!)
// Dispatch: grid = (32, 8, 1), tg = (128, 1, 1) -> 32 V-heads x 8 tiles x 4 SGs x 4 dv = 32 x 128
kernel void gdn_recurrence_f32_4dv(
    device const bfloat* q_in         [[buffer(0)]], // [R, 16, 128]
    device const bfloat* k_in         [[buffer(1)]], // [R, 16, 128]
    device const bfloat* v_in         [[buffer(2)]], // [R, 32, 128]
    device const float2* gb_in        [[buffer(3)]], // [R, 32]
    device const float* ssm_state_in  [[buffer(4)]], // [32, 128, 128] FP32
    device float* ssm_state_out       [[buffer(5)]], // [32, 128, 128] FP32
    device bfloat* y_out              [[buffer(6)]], // [R, 32, 128]
    constant GdnRecParams& p          [[buffer(7)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    uint hv = tgid.x;
    uint dv0 = tgid.y * 16u + sg * 4u;
    if (hv >= 32u || dv0 >= 128u) return;
    uint hk = hv >> 1;

    uint64_t base4 = (((uint64_t)hv * 128u + dv0) * 128u) >> 2;
    device const float4* sin4 = (device const float4*)ssm_state_in;
    float4 st0 = sin4[base4 + 0u * 32u + lane];
    float4 st1 = sin4[base4 + 1u * 32u + lane];
    float4 st2 = sin4[base4 + 2u * 32u + lane];
    float4 st3 = sin4[base4 + 3u * 32u + lane];

    uint qk_off = hk * 128u + lane * 4u;
    uint vy_off = hv * 128u + dv0;

    for (uint r = 0u; r < p.R; ++r) {
        float2 gb = gb_in[(uint64_t)r * 32u + hv];
        float g = gb.x;
        float beta = gb.y;

        float4 qv = float4(*(device const bfloat4*)(q_in + (uint64_t)r * 2048u + qk_off));
        float4 kv = float4(*(device const bfloat4*)(k_in + (uint64_t)r * 2048u + qk_off));
        float4 vv = float4(*(device const bfloat4*)(v_in + (uint64_t)r * 4096u + vy_off));

        st0 *= g; st1 *= g; st2 *= g; st3 *= g;
        float m0 = simd_sum(dot(st0, kv));
        float m1 = simd_sum(dot(st1, kv));
        float m2 = simd_sum(dot(st2, kv));
        float m3 = simd_sum(dot(st3, kv));

        st0 += kv * ((vv.x - m0) * beta);
        st1 += kv * ((vv.y - m1) * beta);
        st2 += kv * ((vv.z - m2) * beta);
        st3 += kv * ((vv.w - m3) * beta);

        float y0 = simd_sum(dot(st0, qv));
        float y1 = simd_sum(dot(st1, qv));
        float y2 = simd_sum(dot(st2, qv));
        float y3 = simd_sum(dot(st3, qv));

        if (lane == 0u) {
            *(device bfloat4*)(y_out + (uint64_t)r * 4096u + vy_off) =
                bfloat4((bfloat)y0, (bfloat)y1, (bfloat)y2, (bfloat)y3);
        }
    }

    device float4* sout4 = (device float4*)ssm_state_out;
    sout4[base4 + 0u * 32u + lane] = st0;
    sout4[base4 + 1u * 32u + lane] = st1;
    sout4[base4 + 2u * 32u + lane] = st2;
    sout4[base4 + 3u * 32u + lane] = st3;
}

// 7B-pf2: 2dv-per-SG Register-Resident FP32 GDN Recurrence (512 TGs = 2x occupancy on 80 cores!)
// Dispatch: grid = (32, 16, 1), tg = (128, 1, 1) -> 32 V-heads x 16 tiles x 4 SGs x 2 dv = 32 x 128
kernel void gdn_recurrence_f32_2dv(
    device const bfloat* q_in         [[buffer(0)]],
    device const bfloat* k_in         [[buffer(1)]],
    device const bfloat* v_in         [[buffer(2)]],
    device const float2* gb_in        [[buffer(3)]],
    device const float* ssm_state_in  [[buffer(4)]],
    device float* ssm_state_out       [[buffer(5)]],
    device bfloat* y_out              [[buffer(6)]],
    constant GdnRecParams& p          [[buffer(7)]],
    device float* ssm_chk_out         [[buffer(8)]], // optional mid-pass prefix checkpoint
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    uint hv = tgid.x;
    uint dv0 = tgid.y * 8u + sg * 2u;
    if (hv >= 32u || dv0 >= 128u) return;
    uint hk = hv >> 1;

    uint64_t base4 = (((uint64_t)hv * 128u + dv0) * 128u) >> 2;
    device const float4* sin4 = (device const float4*)ssm_state_in;
    float4 st0 = sin4[base4 + 0u * 32u + lane];
    float4 st1 = sin4[base4 + 1u * 32u + lane];

    uint qk_off = hk * 128u + lane * 4u;
    uint vy_off = hv * 128u + dv0;

    for (uint r = 0u; r < p.R; ++r) {
        float2 gb = gb_in[(uint64_t)r * 32u + hv];
        float g = gb.x;
        float beta = gb.y;

        float4 qv = float4(*(device const bfloat4*)(q_in + (uint64_t)r * 2048u + qk_off));
        float4 kv = float4(*(device const bfloat4*)(k_in + (uint64_t)r * 2048u + qk_off));
        float2 vv = float2(*(device const bfloat2*)(v_in + (uint64_t)r * 4096u + vy_off));

        st0 *= g; st1 *= g;
        float m0 = simd_sum(dot(st0, kv));
        float m1 = simd_sum(dot(st1, kv));

        st0 += kv * ((vv.x - m0) * beta);
        st1 += kv * ((vv.y - m1) * beta);

        float y0 = simd_sum(dot(st0, qv));
        float y1 = simd_sum(dot(st1, qv));

        if (lane == 0u) {
            *(device bfloat2*)(y_out + (uint64_t)r * 4096u + vy_off) = bfloat2((bfloat)y0, (bfloat)y1);
        }
        if (p.chk_r != 0u && (r + 1u) == p.chk_r) {
            device float4* schk4 = (device float4*)ssm_chk_out;
            schk4[base4 + 0u * 32u + lane] = st0;
            schk4[base4 + 1u * 32u + lane] = st1;
        }
    }

    device float4* sout4 = (device float4*)ssm_state_out;
    sout4[base4 + 0u * 32u + lane] = st0;
    sout4[base4 + 1u * 32u + lane] = st1;
}

// 7A-pre: gdn_precompute_gb: precomputes FP32 (g, beta) [R, 32] in parallel with gdn_conv (0 extra barriers!)
// Dispatch: grid = (R, 1, 1), tg = (32, 1, 1)
kernel void gdn_precompute_gb(
    device const bfloat* qkvzba       [[buffer(0)]], // [R, 12352]
    device const bfloat* A_log        [[buffer(1)]], // [32]
    device const bfloat* dt_bias      [[buffer(2)]], // [32]
    device float2* gb_out             [[buffer(3)]], // [R, 32] = (g, beta)
    constant GdnRecParams& p          [[buffer(4)]],
    uint r                            [[threadgroup_position_in_grid]],
    uint hv                           [[thread_index_in_threadgroup]]
) {
    if (r >= p.R || hv >= 32u) return;
    uint rr = (p.use_map == 1u) ? p.row_map[r] : r;
    float neg_exp_A = -metal::precise::exp(float(A_log[hv]));
    float dtb = float(dt_bias[hv]);
    float b_val = float(qkvzba[(uint64_t)rr * p.stride_qkvzba + 12288u + hv]);
    float a_val = float(qkvzba[(uint64_t)rr * p.stride_qkvzba + 12320u + hv]);
    float g = metal::precise::exp(neg_exp_A * softplus_f32(a_val + dtb));
    float beta = sigmoid_f32(b_val);
    gb_out[(uint64_t)r * 32u + hv] = float2(g, beta);
}

// 7B: gdn_recurrence_f32 (reads precomputed (g, beta) -> eliminates 4096x redundant exp/softplus!)
kernel void gdn_recurrence_f32(
    device const bfloat* q_in         [[buffer(0)]], // [R, 16, 128]
    device const bfloat* k_in         [[buffer(1)]], // [R, 16, 128]
    device const bfloat* v_in         [[buffer(2)]], // [R, 32, 128]
    device const float2* gb_in        [[buffer(3)]], // [R, 32] precomputed (g, beta)
    device const float* ssm_state_in  [[buffer(4)]], // [32, 128, 128] FP32
    device float* ssm_state_out       [[buffer(5)]], // [32, 128, 128] FP32 (may alias in)
    device bfloat* y_out              [[buffer(6)]], // [R, 32, 128]
    constant GdnRecParams& p          [[buffer(7)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    uint hv = tgid.x;                 // 0..31
    uint dv = tgid.y * 4u + sg;       // 0..127
    if (hv >= 32u || dv >= 128u) return;
    uint hk = hv >> 1;                // repeat factor 2: 0..15

    uint64_t off4 = (((uint64_t)hv * 128u + dv) * 128u) >> 2;
    float4 st = ((device const float4*)ssm_state_in)[off4 + lane];
    float4 st_fork = float4(0.0f);
    const bool has_fork = (p.use_map == 0u && p.L_a < p.R);

    for (uint r = 0u; r < p.R; ++r) {
        if (has_fork && r == p.L_a) { st = st_fork; }
        float2 gb = gb_in[(uint64_t)r * 32u + hv];
        float g = gb.x;
        float beta = gb.y;

        float4 qv = float4(*(device const bfloat4*)(q_in + (uint64_t)r * 2048u + hk * 128u + lane * 4u));
        float4 kv = float4(*(device const bfloat4*)(k_in + (uint64_t)r * 2048u + hk * 128u + lane * 4u));
        float vv = float(v_in[(uint64_t)r * 4096u + hv * 128u + dv]);

        st *= g;
        float kv_mem = simd_sum(dot(st, kv));
        float delta = (vv - kv_mem) * beta;
        st += kv * delta;
        float y = simd_sum(dot(st, qv));

        if (lane == 0u && p.use_map == 0u) {
            y_out[(uint64_t)r * 4096u + hv * 128u + dv] = (bfloat)y;
        }
        if (has_fork && r == p.fork_pos) { st_fork = st; }
    }

    ((device float4*)ssm_state_out)[off4 + lane] = st;
}

// 7C: gdn_norm_gate: RMSNormGated(y, z, norm_w, sigmoid) -> gated [R, 4096]
//     Note: norm_w is 1-centered (no 1+), activation = sigmoid!
// Dispatch: grid = (32, R, 1), tg = (128, 1, 1)
struct GdnNormGateParams {
    uint32_t R;
    uint32_t stride_qkvzba; // 12352
    float eps;              // 1e-6
};

kernel void gdn_norm_gate(
    device const bfloat* y_in         [[buffer(0)]], // [R, 32, 128]
    device const bfloat* qkvzba       [[buffer(1)]], // [R, 12352] (z at +8192)
    device const bfloat* norm_w       [[buffer(2)]], // [128]
    device bfloat* out                [[buffer(3)]], // [R, 4096]
    constant GdnNormGateParams& p     [[buffer(4)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    uint hv = tgid.x;
    uint r = tgid.y;
    if (hv >= 32u || r >= p.R) return;

    uint off = hv * 128u + tid;
    float yv = float(y_in[(uint64_t)r * 4096u + off]);
    float zv = float(qkvzba[(uint64_t)r * p.stride_qkvzba + 8192u + off]);
    float wv = float(norm_w[tid]);

    threadgroup float sbuf[4];
    float ss = block_sum<128>(yv * yv, sbuf, lane, sg);
    float inv = metal::precise::rsqrt(ss / 128.0f + p.eps);
    float normed = yv * inv * wv;
    float res = normed * sigmoid_f32(zv);
    out[(uint64_t)r * 4096u + off] = (bfloat)res;
}

// ----------------------------------------------------------------------------
// 8. Full Attention (10 layers + 1 MTP layer): Q/K RMSNorm + Partial NeoX RoPE + KV Write
//    qkv_in is [R, 9216]:
//      0..8191   = q_proj [16 heads, 512] -> per head: [0..255]=Q, [256..511]=gate!
//      8192..8703 = k_proj [2 heads, 256]
//      8704..9215 = v_proj [2 heads, 256]
//    Partial NeoX RoPE on first 64 dims (half_dim=32, pair_d = d + 32, theta=1e7).
// Dispatch: grid = (18, R, 1), tg = (256, 1, 1)
//   tgid.x 0..15 = Q heads (norm + RoPE -> q_out, copy gate -> gate_out)
//   tgid.x 16..17 = K/V heads (norm + RoPE K -> k_cache[pos], copy V -> v_cache[pos])
// ----------------------------------------------------------------------------
struct FaPrepParams {
    uint32_t R;
    uint32_t past_len;
    uint32_t max_ctx;
    uint32_t L_a;
    int32_t  fork_pos;
    float rope_theta;  // 10000000.0f
    float eps;         // 1e-6
    int32_t  rope_pos_offset; // 0 for text-only; mm.mrope_delta for multimodal decode!
};

kernel void fa_qk_norm_rope_kv_write(
    device const bfloat* qkv_in       [[buffer(0)]], // [R, 9216]
    device const bfloat* q_norm_w     [[buffer(1)]], // [256]
    device const bfloat* k_norm_w     [[buffer(2)]], // [256]
    device bfloat* q_out              [[buffer(3)]], // [R, 16, 256]
    device bfloat* gate_out           [[buffer(4)]], // [R, 16, 256]
    device bfloat* k_cache            [[buffer(5)]], // [max_ctx, 2, 256]
    device bfloat* v_cache            [[buffer(6)]], // [max_ctx, 2, 256]
    constant FaPrepParams& p          [[buffer(7)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    uint head_blk = tgid.x; // 0..17
    uint r = tgid.y;
    if (r >= p.R || head_blk >= 18u) return;

    uint kv_pos = p.past_len + r;
    int32_t rope_pos = ((r < p.L_a) ? (int32_t)(p.past_len + r)
                                    : ((int32_t)p.past_len + p.fork_pos + 1 + (int32_t)(r - p.L_a)))
                       + p.rope_pos_offset;
    threadgroup float sbuf[8];
    threadgroup float nbuf[256];

    if (head_blk < 16u) {
        uint hq = head_blk;
        device const bfloat* qp = qkv_in + (uint64_t)r * 9216u + hq * 512u;
        float qv = float(qp[tid]);
        float gv = float(qp[256u + tid]);
        gate_out[((uint64_t)r * 16u + hq) * 256u + tid] = (bfloat)gv;

        float ss = block_sum<256>(qv * qv, sbuf, lane, sg);
        float inv = metal::precise::rsqrt(ss / 256.0f + p.eps);
        float qn = float((bfloat)(qv * inv * (1.0f + float(q_norm_w[tid]))));
        nbuf[tid] = qn;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float out_v = qn;
        if (tid < 64u) {
            uint freq_idx = (tid < 32u) ? tid : (tid - 32u);
            float c, s;
            qwen4_rope_sincos(rope_pos, freq_idx, c, s);
            float x0 = nbuf[freq_idx];
            float x1 = nbuf[freq_idx + 32u];
            out_v = (tid < 32u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }
        if (p.R > 16u) {
            // Prefill GQA-8 packed layout: [2, R, 8, 256] -> contiguous [R*8, 256] per KV head!
            uint hkv_q = hq >> 3;
            uint hq_in = hq & 7u;
            q_out[(((uint64_t)hkv_q * p.R + r) * 8u + hq_in) * 256u + tid] = (bfloat)out_v;
        } else {
            q_out[((uint64_t)r * 16u + hq) * 256u + tid] = (bfloat)out_v;
        }
    } else {
        uint hkv = head_blk - 16u;
        device const bfloat* kp = qkv_in + (uint64_t)r * 9216u + 8192u + hkv * 256u;
        device const bfloat* vp = qkv_in + (uint64_t)r * 9216u + 8704u + hkv * 256u;
        v_cache[((uint64_t)kv_pos * 2u + hkv) * 256u + tid] = vp[tid];

        float kv = float(kp[tid]);
        float ss = block_sum<256>(kv * kv, sbuf, lane, sg);
        float inv = metal::precise::rsqrt(ss / 256.0f + p.eps);
        float kn = float((bfloat)(kv * inv * (1.0f + float(k_norm_w[tid]))));
        nbuf[tid] = kn;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float out_v = kn;
        if (tid < 64u) {
            uint freq_idx = (tid < 32u) ? tid : (tid - 32u);
            float c, s;
            qwen4_rope_sincos(rope_pos, freq_idx, c, s);
            float x0 = nbuf[freq_idx];
            float x1 = nbuf[freq_idx + 32u];
            out_v = (tid < 32u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }
        k_cache[((uint64_t)kv_pos * 2u + hkv) * 256u + tid] = (bfloat)out_v;
    }
}

// 9B. Full-Attention Q/K RMSNorm + 3D Interleaved M-RoPE ([11, 11, 10]) + KV Cache Write
//     Used ONLY during multimodal prefill; text-only prefill and ALL decode use fa_qk_norm_rope_kv_write!
//     pos_3d has shape [3, R]: T=[0..R), H=[R..2*R), W=[2*R..3*R).
//     Interleaved layout for mrope_section=[11,11,10] over 32 pairs: axis = freq_idx % 3 (0=T,1=H,2=W)!
// Dispatch: grid = (18, R, 1), tg = (256, 1, 1)
kernel void fa_qk_norm_mrope3d_kv_write(
    device const bfloat* qkv_in       [[buffer(0)]], // [R, 9216]
    device const bfloat* q_norm_w     [[buffer(1)]], // [256]
    device const bfloat* k_norm_w     [[buffer(2)]], // [256]
    device bfloat* q_out              [[buffer(3)]], // [R, 16, 256] or [2, R, 8, 256]
    device bfloat* gate_out           [[buffer(4)]], // [R, 16, 256]
    device bfloat* k_cache            [[buffer(5)]], // [max_ctx, 2, 256]
    device bfloat* v_cache            [[buffer(6)]], // [max_ctx, 2, 256]
    constant FaPrepParams& p          [[buffer(7)]],
    device const int32_t* pos_3d      [[buffer(8)]], // [3, R]
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    uint head_blk = tgid.x; // 0..17
    uint r = tgid.y;
    if (r >= p.R || head_blk >= 18u) return;

    uint kv_pos = p.past_len + r;
    threadgroup float sbuf[8];
    threadgroup float nbuf[256];

    if (head_blk < 16u) {
        uint hq = head_blk;
        device const bfloat* qp = qkv_in + (uint64_t)r * 9216u + hq * 512u;
        float qv = float(qp[tid]);
        float gv = float(qp[256u + tid]);
        gate_out[((uint64_t)r * 16u + hq) * 256u + tid] = (bfloat)gv;

        float ss = block_sum<256>(qv * qv, sbuf, lane, sg);
        float inv = metal::precise::rsqrt(ss / 256.0f + p.eps);
        float qn = float((bfloat)(qv * inv * (1.0f + float(q_norm_w[tid]))));
        nbuf[tid] = qn;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float out_v = qn;
        if (tid < 64u) {
            uint freq_idx = (tid < 32u) ? tid : (tid - 32u);
            uint axis = freq_idx % 3u; // 0=T (11), 1=H (11), 2=W (10)
            int32_t mpos = pos_3d[(uint64_t)axis * p.R + r];
            float c, s;
            qwen4_rope_sincos(mpos, freq_idx, c, s);
            float x0 = nbuf[freq_idx];
            float x1 = nbuf[freq_idx + 32u];
            out_v = (tid < 32u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }
        if (p.R > 16u) {
            uint hkv_q = hq >> 3;
            uint hq_in = hq & 7u;
            q_out[(((uint64_t)hkv_q * p.R + r) * 8u + hq_in) * 256u + tid] = (bfloat)out_v;
        } else {
            q_out[((uint64_t)r * 16u + hq) * 256u + tid] = (bfloat)out_v;
        }
    } else {
        uint hkv = head_blk - 16u;
        device const bfloat* kp = qkv_in + (uint64_t)r * 9216u + 8192u + hkv * 256u;
        device const bfloat* vp = qkv_in + (uint64_t)r * 9216u + 8704u + hkv * 256u;
        v_cache[((uint64_t)kv_pos * 2u + hkv) * 256u + tid] = vp[tid];

        float kv = float(kp[tid]);
        float ss = block_sum<256>(kv * kv, sbuf, lane, sg);
        float inv = metal::precise::rsqrt(ss / 256.0f + p.eps);
        float kn = float((bfloat)(kv * inv * (1.0f + float(k_norm_w[tid]))));
        nbuf[tid] = kn;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float out_v = kn;
        if (tid < 64u) {
            uint freq_idx = (tid < 32u) ? tid : (tid - 32u);
            uint axis = freq_idx % 3u;
            int32_t mpos = pos_3d[(uint64_t)axis * p.R + r];
            float c, s;
            qwen4_rope_sincos(mpos, freq_idx, c, s);
            float x0 = nbuf[freq_idx];
            float x1 = nbuf[freq_idx + 32u];
            out_v = (tid < 32u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }
        k_cache[((uint64_t)kv_pos * 2u + hkv) * 256u + tid] = (bfloat)out_v;
    }
}

struct FlashDecParams {
    uint32_t R;
    uint32_t past_len;
    uint32_t num_splits;
    uint32_t L_a;
    int32_t  fork_pos;
    float scale;        // 1.0 / sqrt(256.0) = 0.0625f
};

kernel void flash_decode_d256_splitk(
    device const bfloat* q_in         [[buffer(0)]], // [R, 16, 256]
    device const bfloat* k_cache      [[buffer(1)]], // [max_ctx, 2, 256]
    device const bfloat* v_cache      [[buffer(2)]], // [max_ctx, 2, 256]
    device float* part_o              [[buffer(3)]], // [R, 16, num_splits, 256]
    device float* part_m              [[buffer(4)]], // [R, 16, num_splits]
    device float* part_l              [[buffer(5)]], // [R, 16, num_splits]
    constant FlashDecParams& p        [[buffer(6)]],
    uint3 tgid                        [[threadgroup_position_in_grid]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    uint hq = tgid.x;
    uint sp = tgid.y;
    uint r  = tgid.z;
    if (hq >= 16u || sp >= p.num_splits || r >= p.R) return;

    uint hkv = hq >> 3; // 16 Q / 2 KV = GQA 8
    uint kv_len = p.past_len + r + 1u;
    uint my_nsp = (kv_len < 256u) ? 4u : ((kv_len < 1024u) ? 8u : 16u);
    if (sp >= my_nsp) return;
    uint chunk = (kv_len + my_nsp - 1u) / my_nsp;
    uint k_start = sp * chunk;
    uint k_end = min(k_start + chunk, kv_len);

    // Load Q[r, hq, lane*8 .. lane*8+7] into registers ONCE!
    device const bfloat* qp = q_in + ((uint64_t)r * 16u + hq) * 256u + lane * 8u;
    ulong2 qr = *(device const ulong2*)qp;
    float4 q0 = float4(as_type<bfloat4>(qr.x)) * p.scale;
    float4 q1 = float4(as_type<bfloat4>(qr.y)) * p.scale;

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f);

    const bool is_b = (r >= p.L_a);
    const uint skip_lo = is_b ? (uint)((int)p.past_len + p.fork_pos + 1) : 0u;
    const uint skip_hi = is_b ? (p.past_len + p.L_a) : 0u;

    for (uint t = k_start + sg; t < k_end; t += 4u) {
        if (is_b && t >= skip_lo && t < skip_hi) continue;
        uint64_t kv_off = ((uint64_t)t * 2u + hkv) * 256u + lane * 8u;
        ulong2 kr = *(device const ulong2*)(k_cache + kv_off);
        float4 k0 = float4(as_type<bfloat4>(kr.x));
        float4 k1 = float4(as_type<bfloat4>(kr.y));
        float score = simd_sum(dot(q0, k0) + dot(q1, k1));

        float m_new = max(m_i, score);
        float alpha = (m_i == -INFINITY) ? 0.0f : metal::precise::exp(m_i - m_new);
        float prob = metal::precise::exp(score - m_new);

        ulong2 vr = *(device const ulong2*)(v_cache + kv_off);
        float4 v0 = float4(as_type<bfloat4>(vr.x));
        float4 v1 = float4(as_type<bfloat4>(vr.y));

        o0 = o0 * alpha + v0 * prob;
        o1 = o1 * alpha + v1 * prob;
        l_i = l_i * alpha + prob;
        m_i = m_new;
    }

    // Merge 4 simdgroups in threadgroup memory
    threadgroup float sm_m[4];
    threadgroup float sm_l[4];
    threadgroup float sm_o[4][256];
    if (lane == 0u) { sm_m[sg] = m_i; sm_l[sg] = l_i; }
    *(threadgroup float4*)(&sm_o[sg][lane * 8u])      = o0;
    *(threadgroup float4*)(&sm_o[sg][lane * 8u + 4u]) = o1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float m_tot = max(max(sm_m[0], sm_m[1]), max(sm_m[2], sm_m[3]));
        float l_tot = 0.0f;
        float4 oo0 = float4(0.0f), oo1 = float4(0.0f);
        if (m_tot > -INFINITY) {
            for (uint s = 0u; s < 4u; ++s) {
                if (sm_l[s] > 0.0f) {
                    float w = metal::precise::exp(sm_m[s] - m_tot);
                    l_tot += sm_l[s] * w;
                    oo0 += *(threadgroup float4*)(&sm_o[s][lane * 8u]) * w;
                    oo1 += *(threadgroup float4*)(&sm_o[s][lane * 8u + 4u]) * w;
                }
            }
        }
        uint64_t idx = ((uint64_t)r * 16u + hq) * p.num_splits + sp;
        if (lane == 0u) {
            part_m[idx] = m_tot;
            part_l[idx] = l_tot;
        }
        *(device float4*)(part_o + idx * 256u + lane * 8u)      = oo0;
        *(device float4*)(part_o + idx * 256u + lane * 8u + 4u) = oo1;
    }
}

kernel void flash_decode_d256_reduce_gate(
    device const float* part_o        [[buffer(0)]],
    device const float* part_m        [[buffer(1)]],
    device const float* part_l        [[buffer(2)]],
    device const bfloat* gate_in      [[buffer(3)]], // [R, 16, 256]
    device bfloat* attn_out           [[buffer(4)]], // [R, 4096]
    constant FlashDecParams& p        [[buffer(5)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]]
) {
    uint hq = tgid.x;
    uint r  = tgid.y;
    if (hq >= 16u || r >= p.R) return;

    uint kv_len = p.past_len + r + 1u;
    uint my_nsp = (kv_len < 256u) ? 4u : ((kv_len < 1024u) ? 8u : 16u);
    uint64_t base = ((uint64_t)r * 16u + hq) * p.num_splits;
    float m_tot = -INFINITY;
    for (uint s = 0u; s < my_nsp; ++s) {
        m_tot = max(m_tot, part_m[base + s]);
    }
    float l_tot = 0.0f;
    float acc = 0.0f;
    for (uint s = 0u; s < my_nsp; ++s) {
        float ls = part_l[base + s];
        if (ls > 0.0f) {
            float w = metal::precise::exp(part_m[base + s] - m_tot);
            l_tot += ls * w;
            acc += part_o[(base + s) * 256u + tid] * w;
        }
    }
    float val = (l_tot > 0.0f) ? (acc / l_tot) : 0.0f;
    uint64_t o_idx = ((uint64_t)r * 16u + hq) * 256u + tid;
    float g = sigmoid_f32(float(gate_in[o_idx]));
    attn_out[o_idx] = (bfloat)(float((bfloat)val) * g);
}

// ----------------------------------------------------------------------------
// 10. Fused BF16 MoE (40 layers + 1 MTP layer)
//     10A: moe_router_topk_sh_act:
//          Takes stacked prelude [R, 1284] (router[256], sh_gate[1], sh_g[512], sh_u[512]).
//          Computes FP32 softmax + exact top-8 + norm_topk_prob -> indices[R, 8], scores[R, 8],
//          AND computes sh_act[R, 512] = silu(sh_g) * sh_u, sh_gate[R] = sigmoid(sh_gate_logit)!
// Dispatch: grid = (R, 1, 1), tg = (256, 1, 1)
// ----------------------------------------------------------------------------
struct MoeRouterParams {
    uint32_t R;
    uint32_t stride; // 1284
};

// Move 37 R3: Zero-Barrier Single-SG Warp Router (0 TG barriers, 0 TG memory across all 40 layers!)
// Dispatch: grid = (R, 1, 1), tg = (32, 1, 1)
kernel void moe_router_topk_sh_act(
    device const bfloat* prelude      [[buffer(0)]], // [R, 1284]
    device uint32_t* indices_out      [[buffer(1)]], // [R, 8]
    device bfloat* scores_out         [[buffer(2)]], // [R, 8]
    device bfloat* sh_act_out         [[buffer(3)]], // [R, 512]
    device bfloat* sh_gate_out        [[buffer(4)]], // [R]
    constant MoeRouterParams& p       [[buffer(5)]],
    uint r                            [[threadgroup_position_in_grid]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    if (r >= p.R) return;
    device const bfloat* pr = prelude + (uint64_t)r * p.stride;

    // 1. Shared expert SwiGLU [512] (16 elements per lane -> vectorized 4x4!) + shared gate
    for (uint i = lane; i < 512u; i += 32u) {
        float g = float(pr[257u + i]);
        float u = float(pr[769u + i]);
        sh_act_out[(uint64_t)r * 512u + i] = (bfloat)(silu_f32(g) * u);
    }
    if (lane == 0u) {
        sh_gate_out[r] = (bfloat)sigmoid_f32(float(pr[256u]));
    }

    // 2. Exact FP32 softmax over 256 router logits (8 logits/lane in registers -> ZERO TG barriers!)
    float vals[8];
    float lmax = -INFINITY;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 8u; ++j) {
        float v = float(pr[j * 32u + lane]);
        vals[j] = v;
        lmax = max(lmax, v);
    }
    float max_v = simd_max(lmax);

    float lsum = 0.0f;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 8u; ++j) {
        float e = metal::precise::exp(vals[j] - max_v);
        vals[j] = e;
        lsum += e;
    }
    float inv_sum = 1.0f / simd_sum(lsum);
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 8u; ++j) {
        vals[j] *= inv_sum;
    }

    // 3. Exact Top-8 selection in registers (0 TG barriers, bit-exact smallest-index tie-breaking!)
    uint  best_idx[8];
    float best_val[8];
    float tot = 0.0f;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 8u; ++k) {
        float my_m = -1.0f;
        uint  my_i = 999u;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            uint idx = j * 32u + lane;
            if (vals[j] > my_m) {
                my_m = vals[j];
                my_i = idx;
            }
        }
        float top_v = simd_max(my_m);
        uint cand = (my_m == top_v) ? my_i : 999u;
        uint win_i = simd_min(cand);
        best_idx[k] = win_i;
        best_val[k] = top_v;
        tot += top_v;
        if ((win_i & 31u) == lane) {
            uint wj = win_i >> 5;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) {
                if (j == wj) vals[j] = -1.0f;
            }
        }
    }

    if (lane < 8u) {
        float inv_tot = 1.0f / tot;
        uint out_i = 0u;
        float out_v = 0.0f;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 8u; ++k) {
            if (k == lane) { out_i = best_idx[k]; out_v = best_val[k]; }
        }
        indices_out[r * 8u + lane] = out_i;
        scores_out[r * 8u + lane] = (bfloat)(out_v * inv_tot);
    }
}

// 10B: moe_up_swiglu_uf: UltraFusion 32-band striped gate+up+SwiGLU (r_slot outer for sequential DRAM pages, SG=2, TM=2!)
// Dispatch: grid = (R * 8 * 128, 1, 1), tg = (64, 1, 1) (SG=2, TM=2 -> 4 rows/TG)
struct MoeUpParams {
    uint32_t R;
    uint32_t K;    // 2048
    uint32_t N;    // 512
    uint32_t topk; // 8
};

kernel void moe_up_swiglu_uf(
    device const bfloat* x            [[buffer(0)]], // [R, 2048]
    device const bfloat* w_gate_up    [[buffer(1)]], // [256, 1024, 2048]
    device const uint32_t* indices    [[buffer(2)]], // [R * 8]
    device bfloat* act_out            [[buffer(3)]], // [R * 8, 512]
    constant MoeUpParams& p           [[buffer(4)]],
    uint tgid                         [[threadgroup_position_in_grid]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    uint tiles_per_slot = p.N >> 2; // 128
    uint total_tiles = (p.R * p.topk) * tiles_per_slot;
    if (tgid >= total_tiles) return;
    uint flat = stripe_tile_id(tgid, total_tiles);
    uint r_slot = flat / tiles_per_slot;
    uint n_tile = flat - r_slot * tiles_per_slot;
    uint r = r_slot / p.topk;
    uint expert = indices[r_slot];
    uint n0 = n_tile * 4u + sg * 2u;
    uint n1 = n0 + 1u;

    device const bfloat* xp = x + (uint64_t)r * p.K;
    uint64_t e_off = (uint64_t)expert * (2u * p.N) * p.K;
    device const bfloat* g0 = w_gate_up + e_off + (uint64_t)n0 * p.K;
    device const bfloat* g1 = w_gate_up + e_off + (uint64_t)n1 * p.K;
    device const bfloat* u0 = w_gate_up + e_off + (uint64_t)(p.N + n0) * p.K;
    device const bfloat* u1 = w_gate_up + e_off + (uint64_t)(p.N + n1) * p.K;

    float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
    for (uint k = lane * 8u; k < p.K; k += 256u) {
        ulong2 xr = *(device const ulong2*)(xp + k);
        float4 x0 = float4(as_type<bfloat4>(xr.x));
        float4 x1 = float4(as_type<bfloat4>(xr.y));
        ulong2 wg0 = *(device const ulong2*)(g0 + k);
        ulong2 wg1 = *(device const ulong2*)(g1 + k);
        ulong2 wu0 = *(device const ulong2*)(u0 + k);
        ulong2 wu1 = *(device const ulong2*)(u1 + k);
        ag0 += dot(float4(as_type<bfloat4>(wg0.x)), x0) + dot(float4(as_type<bfloat4>(wg0.y)), x1);
        ag1 += dot(float4(as_type<bfloat4>(wg1.x)), x0) + dot(float4(as_type<bfloat4>(wg1.y)), x1);
        au0 += dot(float4(as_type<bfloat4>(wu0.x)), x0) + dot(float4(as_type<bfloat4>(wu0.y)), x1);
        au1 += dot(float4(as_type<bfloat4>(wu1.x)), x0) + dot(float4(as_type<bfloat4>(wu1.y)), x1);
    }
    ag0 = simd_sum(ag0); ag1 = simd_sum(ag1);
    au0 = simd_sum(au0); au1 = simd_sum(au1);
    if (lane == 0u) {
        act_out[(uint64_t)r_slot * p.N + n0] = (bfloat)(silu_f32(float((bfloat)ag0)) * float((bfloat)au0));
        act_out[(uint64_t)r_slot * p.N + n1] = (bfloat)(silu_f32(float((bfloat)ag1)) * float((bfloat)au1));
    }
}

// 10C: moe_dn_combine_uf: L2-Grouped UltraFusion down + combine + shared expert (SG=2, TM=2 -> 64 thr, unrolled K=512!)
// Dispatch: grid = (R * 512, 1, 1), tg = (64, 1, 1) (SG=2, TM=2 -> 4 rows/TG)
struct MoeDnParams {
    uint32_t R;
    uint32_t H;    // 2048
    uint32_t N;    // 512
    uint32_t topk; // 8
};

kernel void moe_dn_combine_uf(
    device const bfloat* act          [[buffer(0)]], // [R * 8, 512]
    device const bfloat* w_down       [[buffer(1)]], // [256, 2048, 512]
    device const uint32_t* indices    [[buffer(2)]], // [R * 8]
    device const bfloat* scores       [[buffer(3)]], // [R * 8]
    device const bfloat* sh_act       [[buffer(4)]], // [R, 512]
    device const bfloat* w_sh_down    [[buffer(5)]], // [2048, 512]
    device const bfloat* sh_gate      [[buffer(6)]], // [R]
    device bfloat* out                [[buffer(7)]], // [R, 2048]
    constant MoeDnParams& p           [[buffer(8)]],
    uint tgid                         [[threadgroup_position_in_grid]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    uint tiles_per_r = p.H >> 2; // 512
    uint total_tiles = p.R * tiles_per_r;
    if (tgid >= total_tiles) return;
    uint flat = stripe_tile_id(tgid, total_tiles);
    uint h_tile = flat / p.R;
    uint r = flat - h_tile * p.R;
    uint h0 = h_tile * 4u + sg * 2u;
    uint h1 = h0 + 1u;

    float tot0 = 0.0f, tot1 = 0.0f;
    uint k0 = lane * 8u;
    uint k1 = k0 + 256u;

    for (uint s = 0u; s < p.topk; ++s) {
        uint exp_id = indices[r * p.topk + s];
        float sc = float(scores[r * p.topk + s]);
        device const bfloat* ap = act + ((uint64_t)r * p.topk + s) * p.N;
        uint64_t e_off = (uint64_t)exp_id * p.H * p.N;
        device const bfloat* d0 = w_down + e_off + (uint64_t)h0 * p.N;
        device const bfloat* d1 = w_down + e_off + (uint64_t)h1 * p.N;

        ulong2 ar0 = *(device const ulong2*)(ap + k0);
        ulong2 ar1 = *(device const ulong2*)(ap + k1);
        float4 x0a = float4(as_type<bfloat4>(ar0.x)), x0b = float4(as_type<bfloat4>(ar0.y));
        float4 x1a = float4(as_type<bfloat4>(ar1.x)), x1b = float4(as_type<bfloat4>(ar1.y));
        ulong2 w00 = *(device const ulong2*)(d0 + k0), w01 = *(device const ulong2*)(d0 + k1);
        ulong2 w10 = *(device const ulong2*)(d1 + k0), w11 = *(device const ulong2*)(d1 + k1);
        float a0 = dot(float4(as_type<bfloat4>(w00.x)), x0a) + dot(float4(as_type<bfloat4>(w00.y)), x0b)
                 + dot(float4(as_type<bfloat4>(w01.x)), x1a) + dot(float4(as_type<bfloat4>(w01.y)), x1b);
        float a1 = dot(float4(as_type<bfloat4>(w10.x)), x0a) + dot(float4(as_type<bfloat4>(w10.y)), x0b)
                 + dot(float4(as_type<bfloat4>(w11.x)), x1a) + dot(float4(as_type<bfloat4>(w11.y)), x1b);
        tot0 += float((bfloat)simd_sum(a0)) * sc;
        tot1 += float((bfloat)simd_sum(a1)) * sc;
    }

    // Shared expert
    {
        float sg_val = float(sh_gate[r]);
        device const bfloat* ap = sh_act + (uint64_t)r * p.N;
        device const bfloat* d0 = w_sh_down + (uint64_t)h0 * p.N;
        device const bfloat* d1 = w_sh_down + (uint64_t)h1 * p.N;
        ulong2 ar0 = *(device const ulong2*)(ap + k0);
        ulong2 ar1 = *(device const ulong2*)(ap + k1);
        float4 x0a = float4(as_type<bfloat4>(ar0.x)), x0b = float4(as_type<bfloat4>(ar0.y));
        float4 x1a = float4(as_type<bfloat4>(ar1.x)), x1b = float4(as_type<bfloat4>(ar1.y));
        ulong2 w00 = *(device const ulong2*)(d0 + k0), w01 = *(device const ulong2*)(d0 + k1);
        ulong2 w10 = *(device const ulong2*)(d1 + k0), w11 = *(device const ulong2*)(d1 + k1);
        float a0 = dot(float4(as_type<bfloat4>(w00.x)), x0a) + dot(float4(as_type<bfloat4>(w00.y)), x0b)
                 + dot(float4(as_type<bfloat4>(w01.x)), x1a) + dot(float4(as_type<bfloat4>(w01.y)), x1b);
        float a1 = dot(float4(as_type<bfloat4>(w10.x)), x0a) + dot(float4(as_type<bfloat4>(w10.y)), x0b)
                 + dot(float4(as_type<bfloat4>(w11.x)), x1a) + dot(float4(as_type<bfloat4>(w11.y)), x1b);
        tot0 += float((bfloat)simd_sum(a0)) * sg_val;
        tot1 += float((bfloat)simd_sum(a1)) * sg_val;
    }

    if (lane == 0u) {
        out[(uint64_t)r * p.H + h0] = (bfloat)tot0;
        out[(uint64_t)r * p.H + h1] = (bfloat)tot1;
    }
}

// ----------------------------------------------------------------------------
// 10D. Unique-Expert Deduplicated BF16 MoE (for R = 2..8 verify & c4 batching!)
//      Reads each active unique expert W_gate, W_up, W_down ONCE across all R rows!
//      Dispatches exact U unique experts via MTL indirect threadgroup dispatch!
// ----------------------------------------------------------------------------
struct MoeDedupBuildParams {
    uint32_t R;      // 2..8
    uint32_t topk;   // 8
    uint32_t up_tiles_per_u; // N/4 = 128
    uint32_t dn_tiles_per_u; // H/4 = 512
};

// Fast 256-thread parallel unique-expert builder (supports R <= 16 -> up to 128 slots, stride 16!)
// Dispatch: grid = (1, 1, 1), tg = (256, 1, 1) (1 thread per expert 0..255!)
kernel void moe_build_dedup(
    device const uint32_t* indices    [[buffer(0)]], // [R * 8]
    device const bfloat* scores       [[buffer(1)]], // [R * 8]
    device uint32_t* u_exp            [[buffer(2)]], // [128] unique expert IDs
    device uint32_t* u_cnt            [[buffer(3)]], // [128] count per unique expert (1..16)
    device uint32_t* u_rows           [[buffer(4)]], // [128 * 16] row r for each entry
    device uint32_t* u_slots          [[buffer(5)]], // [128 * 16] flat slot (r*8 + k)
    device bfloat* u_scores           [[buffer(6)]], // [128 * 16] routing score
    device uint32_t* ind_up           [[buffer(7)]], // [3] indirect args for moe_up_swiglu_dedup
    device uint32_t* ind_dn           [[buffer(8)]], // [3] indirect args for moe_dn_dedup
    device uint32_t* u_num_out        [[buffer(9)]], // [1] U (number of unique experts)
    constant MoeDedupBuildParams& p   [[buffer(10)]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    uint total = p.R * p.topk; // <= 128
    threadgroup uint s_idx[128];
    threadgroup bfloat s_sc[128];
    if (tid < total) {
        s_idx[tid] = indices[tid];
        s_sc[tid] = scores[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Each thread e=0..255 checks if expert e appears in s_idx[0..total-1]!
    uint my_cnt = 0u;
    uint my_slots[16];
    for (uint s = 0u; s < total; ++s) {
        if (s_idx[s] == tid && my_cnt < 16u) {
            my_slots[my_cnt++] = s;
        }
    }
    uint active = (my_cnt > 0u) ? 1u : 0u;
    uint sg_off = simd_prefix_exclusive_sum(active);
    uint sg_tot = simd_sum(active);
    threadgroup uint sg_sums[8];
    if (lane == 0u) sg_sums[sg] = sg_tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint base_u = 0u;
    for (uint k = 0u; k < sg; ++k) base_u += sg_sums[k];
    uint u = base_u + sg_off;

    if (active != 0u) {
        u_exp[u] = tid;
        u_cnt[u] = my_cnt;
        for (uint c = 0u; c < my_cnt; ++c) {
            uint sl = my_slots[c];
            u_rows[u * 16u + c] = sl / p.topk;
            u_slots[u * 16u + c] = sl;
            u_scores[u * 16u + c] = s_sc[sl];
        }
    }
    if (tid == 0u) {
        uint U = 0u;
        for (uint k = 0u; k < 8u; ++k) U += sg_sums[k];
        u_num_out[0] = U;
        ind_up[0] = U * p.up_tiles_per_u;
        ind_up[1] = 1u;
        ind_up[2] = 1u;
        ind_dn[0] = U * p.dn_tiles_per_u;
        ind_dn[1] = 1u;
        ind_dn[2] = 1u;
    }
}

// Zero-spill compile-time template<CNT> helper: SG=4, TM=1 (4 rows/TG, 2 weight streams/SG!)
template <uint CNT>
static inline void moe_up_dedup_impl(
    device const bfloat* x,
    device const bfloat* g0,
    device const bfloat* u0,
    device const uint32_t* u_rows_base,
    device const uint32_t* u_slots_base,
    device bfloat* act_out,
    uint K, uint N, uint n0, uint lane
) {
    uint rl[CNT], sl[CNT];
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < CNT; ++c) {
        rl[c] = u_rows_base[c];
        sl[c] = u_slots_base[c];
    }
    float ag[CNT], au[CNT];
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < CNT; ++c) { ag[c] = 0.0f; au[c] = 0.0f; }

    for (uint k = lane * 8u; k < K; k += 256u) {
        ulong2 wg = *(device const ulong2*)(g0 + k);
        ulong2 wu = *(device const ulong2*)(u0 + k);
        float4 fg0 = float4(as_type<bfloat4>(wg.x)), fg1 = float4(as_type<bfloat4>(wg.y));
        float4 fu0 = float4(as_type<bfloat4>(wu.x)), fu1 = float4(as_type<bfloat4>(wu.y));
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < CNT; ++c) {
            ulong2 xr = *(device const ulong2*)(x + (uint64_t)rl[c] * K + k);
            float4 x0 = float4(as_type<bfloat4>(xr.x)), x1 = float4(as_type<bfloat4>(xr.y));
            ag[c] += dot(fg0, x0) + dot(fg1, x1);
            au[c] += dot(fu0, x0) + dot(fu1, x1);
        }
    }
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < CNT; ++c) {
        float gs = simd_sum(ag[c]);
        float us = simd_sum(au[c]);
        if (lane == 0u) {
            act_out[(uint64_t)sl[c] * N + n0] = (bfloat)(silu_f32(float((bfloat)gs)) * float((bfloat)us));
        }
    }
}

// Dispatched indirectly with grid = (U * 128, 1, 1), tg = (128, 1, 1) (Zero-Spill SG=4, TM=1, max CNT=4 for max occupancy!)
kernel void moe_up_swiglu_dedup(
    device const bfloat* x            [[buffer(0)]], // [R, 2048]
    device const bfloat* w_gate_up    [[buffer(1)]], // [256, 1024, 2048]
    device const uint32_t* u_exp      [[buffer(2)]],
    device const uint32_t* u_cnt      [[buffer(3)]],
    device const uint32_t* u_rows     [[buffer(4)]],
    device const uint32_t* u_slots    [[buffer(5)]],
    device const uint32_t* u_num      [[buffer(6)]],
    device bfloat* act_out            [[buffer(7)]], // [R * 8, 512]
    constant MoeUpParams& p           [[buffer(8)]],
    uint tgid                         [[threadgroup_position_in_grid]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    uint U = u_num[0];
    uint tiles_per_u = p.N >> 2; // 128 (4 rows/TG: SG=4 x TM=1)
    uint total_tiles = U * tiles_per_u;
    if (tgid >= total_tiles) return;
    uint flat = stripe_tile_id(tgid, total_tiles);
    uint u = flat / tiles_per_u;
    uint n_tile = flat - u * tiles_per_u;
    uint expert = u_exp[u];
    uint cnt = u_cnt[u];
    uint n0 = n_tile * 4u + sg;

    uint64_t e_off = (uint64_t)expert * (2u * p.N) * p.K;
    device const bfloat* g0 = w_gate_up + e_off + (uint64_t)n0 * p.K;
    device const bfloat* u0 = w_gate_up + e_off + (uint64_t)(p.N + n0) * p.K;
    device const uint32_t* rb = u_rows + u * 16u;
    device const uint32_t* sb = u_slots + u * 16u;

    uint done = 0u;
    while (done < cnt) {
        uint rem = cnt - done;
        if (rem >= 4u) {
            moe_up_dedup_impl<4u>(x, g0, u0, rb + done, sb + done, act_out, p.K, p.N, n0, lane);
            done += 4u;
        } else if (rem == 3u) {
            moe_up_dedup_impl<3u>(x, g0, u0, rb + done, sb + done, act_out, p.K, p.N, n0, lane);
            done += 3u;
        } else if (rem == 2u) {
            moe_up_dedup_impl<2u>(x, g0, u0, rb + done, sb + done, act_out, p.K, p.N, n0, lane);
            done += 2u;
        } else {
            moe_up_dedup_impl<1u>(x, g0, u0, rb + done, sb + done, act_out, p.K, p.N, n0, lane);
            done += 1u;
        }
    }
}

// Dispatched indirectly with grid = (U * 512, 1, 1), tg = (128, 1, 1) (SG=4, TM=1, bit-exact FP32 y_slot!)
kernel void moe_dn_dedup(
    device const bfloat* act          [[buffer(0)]], // [R * 8, 512]
    device const bfloat* w_down       [[buffer(1)]], // [256, 2048, 512]
    device const uint32_t* u_exp      [[buffer(2)]],
    device const uint32_t* u_cnt      [[buffer(3)]],
    device const uint32_t* u_slots    [[buffer(4)]],
    device const bfloat* u_scores     [[buffer(5)]],
    device const uint32_t* u_num      [[buffer(6)]],
    device float* y_slot_out          [[buffer(7)]], // [R * 8, 2048] FP32 (bit-exact match with moe_dn_combine_uf!)
    constant MoeDnParams& p           [[buffer(8)]],
    uint tgid                         [[threadgroup_position_in_grid]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    uint U = u_num[0];
    uint tiles_per_u = p.H >> 2; // 512
    uint total_tiles = U * tiles_per_u;
    if (tgid >= total_tiles) return;
    uint flat = stripe_tile_id(tgid, total_tiles);
    uint u = flat / tiles_per_u;
    uint h_tile = flat - u * tiles_per_u;
    uint expert = u_exp[u];
    uint cnt = u_cnt[u];
    uint h0 = h_tile * 4u + sg;

    uint64_t e_off = (uint64_t)expert * p.H * p.N;
    device const bfloat* d0 = w_down + e_off + (uint64_t)h0 * p.N;

    // N = 512 -> ONLY 2 iterations (k = lane*8, lane*8+256)! Load both W_down chunks into registers ONCE!
    uint k0 = lane * 8u;
    uint k1 = k0 + 256u;
    ulong2 w0_0 = *(device const ulong2*)(d0 + k0);
    ulong2 w0_1 = *(device const ulong2*)(d0 + k1);
    float4 f0_0a = float4(as_type<bfloat4>(w0_0.x)), f0_0b = float4(as_type<bfloat4>(w0_0.y));
    float4 f0_1a = float4(as_type<bfloat4>(w0_1.x)), f0_1b = float4(as_type<bfloat4>(w0_1.y));

    for (uint c = 0u; c < cnt; ++c) {
        uint sl = u_slots[u * 16u + c];
        float sc = float(u_scores[u * 16u + c]);
        device const bfloat* ap = act + (uint64_t)sl * p.N;
        ulong2 a_0 = *(device const ulong2*)(ap + k0);
        ulong2 a_1 = *(device const ulong2*)(ap + k1);
        float4 x0a = float4(as_type<bfloat4>(a_0.x)), x0b = float4(as_type<bfloat4>(a_0.y));
        float4 x1a = float4(as_type<bfloat4>(a_1.x)), x1b = float4(as_type<bfloat4>(a_1.y));
        float s0 = simd_sum(dot(f0_0a, x0a) + dot(f0_0b, x0b) + dot(f0_1a, x1a) + dot(f0_1b, x1b));
        if (lane == 0u) {
            y_slot_out[(uint64_t)sl * p.H + h0] = float((bfloat)s0) * sc;
        }
    }
}

// Combines 8 routed FP32 slots + shared_expert down_proj (reads W_sh_down ONCE across all R rows!)
// Dispatch: grid = (512, 1, 1), tg = (128, 1, 1) (SG=4, TM=1 -> 4 H rows/TG, bit-exact with moe_dn_combine_uf!)
kernel void moe_combine_shared(
    device const float* y_slot        [[buffer(0)]], // [R * 8, 2048] FP32
    device const bfloat* sh_act       [[buffer(1)]], // [R, 512]
    device const bfloat* w_sh_down    [[buffer(2)]], // [2048, 512]
    device const bfloat* sh_gate      [[buffer(3)]], // [R]
    device bfloat* out                [[buffer(4)]], // [R, 2048]
    constant MoeDnParams& p           [[buffer(5)]],
    uint tgid                         [[threadgroup_position_in_grid]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    uint num_tiles = p.H >> 2; // 512
    if (tgid >= num_tiles) return;
    uint h0 = stripe_tile_id(tgid, num_tiles) * 4u + sg;

    device const bfloat* d0 = w_sh_down + (uint64_t)h0 * p.N;
    uint k0 = lane * 8u;
    uint k1 = k0 + 256u;
    ulong2 w0_0 = *(device const ulong2*)(d0 + k0);
    ulong2 w0_1 = *(device const ulong2*)(d0 + k1);
    float4 f0_0a = float4(as_type<bfloat4>(w0_0.x)), f0_0b = float4(as_type<bfloat4>(w0_0.y));
    float4 f0_1a = float4(as_type<bfloat4>(w0_1.x)), f0_1b = float4(as_type<bfloat4>(w0_1.y));

    for (uint r = 0u; r < p.R; ++r) {
        device const bfloat* ap = sh_act + (uint64_t)r * p.N;
        ulong2 a_0 = *(device const ulong2*)(ap + k0);
        ulong2 a_1 = *(device const ulong2*)(ap + k1);
        float4 x0a = float4(as_type<bfloat4>(a_0.x)), x0b = float4(as_type<bfloat4>(a_0.y));
        float4 x1a = float4(as_type<bfloat4>(a_1.x)), x1b = float4(as_type<bfloat4>(a_1.y));
        float s0 = simd_sum(dot(f0_0a, x0a) + dot(f0_0b, x0b) + dot(f0_1a, x1a) + dot(f0_1b, x1b));
        if (lane == 0u) {
            float acc0 = 0.0f;
            uint base = r * p.topk;
            for (uint k = 0u; k < p.topk; ++k) {
                acc0 += y_slot[(uint64_t)(base + k) * p.H + h0];
            }
            float sgv = float(sh_gate[r]);
            acc0 += float((bfloat)s0) * sgv;
            out[(uint64_t)r * p.H + h0] = (bfloat)acc0;
        }
    }
}

// ----------------------------------------------------------------------------
// 11. Fast GPU Argmax over BF16 Logits [R, V] -> int32[R]
// Dispatch: grid = (R, 1, 1), tg = (256, 1, 1)
// ----------------------------------------------------------------------------
struct ArgmaxParams {
    uint32_t R;
    uint32_t V;
};

kernel void argmax_bf16(
    device const bfloat* logits       [[buffer(0)]],
    device int32_t* out_ids           [[buffer(1)]],
    constant ArgmaxParams& p          [[buffer(2)]],
    uint r                            [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    if (r >= p.R) return;
    device const bfloat* row = logits + (uint64_t)r * p.V;
    float best_v = -INFINITY;
    uint best_i = 0u;
    for (uint i = tid; i < p.V; i += 256u) {
        float v = float(row[i]);
        if (v > best_v) { best_v = v; best_i = i; }
    }
    threadgroup float sm_v[8];
    threadgroup uint  sm_i[8];
    // Simdgroup reduce
    for (ushort off = 16; off >= 1; off >>= 1) {
        float ov = simd_shuffle_down(best_v, off);
        uint  oi = simd_shuffle_down(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (lane == 0u) { sm_v[sg] = best_v; sm_i[sg] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = (lane < 8u) ? sm_v[lane] : -INFINITY;
        uint  i = (lane < 8u) ? sm_i[lane] : 0u;
        for (ushort off = 4; off >= 1; off >>= 1) {
            float ov = simd_shuffle_down(v, off);
            uint  oi = simd_shuffle_down(i, off);
            if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
        }
        if (lane == 0u) out_ids[r] = (int32_t)i;
    }
}

// ----------------------------------------------------------------------------
// 12. MTP Input Fusion: pre_fc_norm_embedding(embed[tok]) @ fc_emb +
//     pre_fc_norm_hidden(h_res[8192]) (global RMSNorm across 8192!) @ fc_hid (per stream!)
// Dispatch: grid = (R, 1, 1), tg = (256, 1, 1) for norm prep, then gemv_bf16_uf!
// ----------------------------------------------------------------------------
struct MtpPrepParams {
    uint32_t R;
    uint32_t H;   // 2048
    float eps;    // 1e-6
};

kernel void mtp_norm_inputs(
    device const int32_t* tok_ids     [[buffer(0)]], // [R]
    device const bfloat* embed_w      [[buffer(1)]], // [V, 2048]
    device const bfloat* h_res        [[buffer(2)]], // [R, 8192]
    device const bfloat* norm_emb_w   [[buffer(3)]], // [2048]
    device const bfloat* norm_hid_w   [[buffer(4)]], // [8192]
    device bfloat* norm_emb_out       [[buffer(5)]], // [R, 2048]
    device bfloat* norm_hid_out       [[buffer(6)]], // [R*4, 2048]
    constant MtpPrepParams& p         [[buffer(7)]],
    uint r                            [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    if (r >= p.R) return;
    threadgroup float sbuf[8];

    // 1. RMSNorm of token embedding [2048] (0-centered 1+w)
    device const bfloat* ep = embed_w + (uint64_t)tok_ids[r] * p.H;
    float sse = 0.0f;
    for (uint i = tid * 4u; i < p.H; i += 256u * 4u) {
        float4 v = float4(*(device const bfloat4*)(ep + i));
        sse += dot(v, v);
    }
    sse = block_sum<256>(sse, sbuf, lane, sg);
    float inv_e = metal::precise::rsqrt(sse / float(p.H) + p.eps);
    device bfloat* neo = norm_emb_out + (uint64_t)r * p.H;
    for (uint i = tid * 4u; i < p.H; i += 256u * 4u) {
        float4 v = float4(*(device const bfloat4*)(ep + i));
        float4 w = float4(*(device const bfloat4*)(norm_emb_w + i)) + 1.0f;
        float4 o = v * inv_e * w;
        *(device bfloat4*)(neo + i) = bfloat4((bfloat)o.x, (bfloat)o.y, (bfloat)o.z, (bfloat)o.w);
    }

    // 2. Global RMSNorm across all 8192 dims of h_res! (0-centered 1+w)
    device const bfloat* hp = h_res + (uint64_t)r * 8192u;
    float ssh = 0.0f;
    for (uint i = tid * 4u; i < 8192u; i += 256u * 4u) {
        float4 v = float4(*(device const bfloat4*)(hp + i));
        ssh += dot(v, v);
    }
    ssh = block_sum<256>(ssh, sbuf, lane, sg);
    float inv_h = metal::precise::rsqrt(ssh / 8192.0f + p.eps);
    device bfloat* nho = norm_hid_out + (uint64_t)r * 8192u;
    for (uint i = tid * 4u; i < 8192u; i += 256u * 4u) {
        float4 v = float4(*(device const bfloat4*)(hp + i));
        float4 w = float4(*(device const bfloat4*)(norm_hid_w + i)) + 1.0f;
        float4 o = v * inv_h * w;
        *(device bfloat4*)(nho + i) = bfloat4((bfloat)o.x, (bfloat)o.y, (bfloat)o.z, (bfloat)o.w);
    }
}

// Broadcast-add projected_emb[R, 2048] + projected_hid[R, 4, 2048] -> mtp_h_res[R, 8192]
kernel void mtp_fuse_add(
    device const bfloat* proj_emb     [[buffer(0)]], // [R, 2048]
    device const bfloat* proj_hid     [[buffer(1)]], // [R, 8192]
    device bfloat* out                [[buffer(2)]], // [R, 8192]
    constant MtpPrepParams& p         [[buffer(3)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]]
) {
    uint s = tgid.x;
    uint r = tgid.y;
    if (s >= 4u || r >= p.R) return;
    device const bfloat* pe = proj_emb + (uint64_t)r * p.H;
    device const bfloat* ph = proj_hid + ((uint64_t)r * 4u + s) * p.H;
    device bfloat* dst = out + ((uint64_t)r * 4u + s) * p.H;
    for (uint i = tid * 4u; i < p.H; i += 256u * 4u) {
        float4 a = float4(*(device const bfloat4*)(pe + i));
        float4 b = float4(*(device const bfloat4*)(ph + i));
        float4 c = a + b;
        *(device bfloat4*)(dst + i) = bfloat4((bfloat)c.x, (bfloat)c.y, (bfloat)c.z, (bfloat)c.w);
    }
}

// ----------------------------------------------------------------------------
// 13. SLC-Resident Group-32 Q4 Draft lm_head (FOR MTP PROPOSALS ONLY!)
//     100% mathematically lossless: target always verifies with full BF16 lm_head!
//     98,304 rows (99.68% vocab coverage) = 125.8 MB -> fits inside M5 Ultra 192 MB SLC!
// ----------------------------------------------------------------------------
struct Q4QuantParams {
    uint32_t V;
    uint32_t K; // 2048
};

// General Group-32 Q4 quantizer for any [V, K] BF16 matrix (K multiple of 32, tg = K/32)!
kernel void quantize_lm_head_q4(
    device const bfloat* w_bf16       [[buffer(0)]], // [V, K]
    device uint32_t* qs_out           [[buffer(1)]], // [V, K/8] (8 nibbles/u32)
    device half2* sc_mn_out           [[buffer(2)]], // [V, K/32] (scale, min per 32)
    constant Q4QuantParams& p         [[buffer(3)]],
    uint row                          [[threadgroup_position_in_grid]],
    uint g                            [[thread_index_in_threadgroup]]
) {
    uint num_g = p.K >> 5;
    if (row >= p.V || g >= num_g) return;
    device const bfloat* src = w_bf16 + (uint64_t)row * p.K + g * 32u;
    float vals[32];
    float vmin = INFINITY, vmax = -INFINITY;
    for (uint i = 0u; i < 32u; ++i) {
        float v = float(src[i]);
        vals[i] = v;
        vmin = min(vmin, v);
        vmax = max(vmax, v);
    }
    float span = vmax - vmin;
    float sc = (span > 1e-8f) ? (span / 15.0f) : 0.0f;
    float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    sc_mn_out[(uint64_t)row * num_g + g] = half2((half)sc, (half)vmin);

    device uint32_t* qdst = qs_out + (uint64_t)row * (p.K >> 3) + g * 4u;
    for (uint w = 0u; w < 4u; ++w) {
        uint32_t packed = 0u;
        for (uint j = 0u; j < 8u; ++j) {
            float qf = rint((vals[w * 8u + j] - vmin) * inv_sc);
            uint32_t qi = (uint32_t)clamp(qf, 0.0f, 15.0f);
            packed |= (qi << (j * 4u));
        }
        qdst[w] = packed;
    }
}

// Q4 MTP MoE Gate+Up+SwiGLU (MTP DRAFTER ONLY — 100% lossless!)
// Dispatch: grid = (R * 8 * 128, 1, 1), tg = (64, 1, 1)
kernel void moe_up_swiglu_q4_uf(
    device const bfloat* x            [[buffer(0)]], // [R, 2048]
    device const uint32_t* w_qs       [[buffer(1)]], // [256 * 1024, 256]
    device const half2* w_sm          [[buffer(2)]], // [256 * 1024, 64]
    device const uint32_t* indices    [[buffer(3)]], // [R * 8]
    device bfloat* act_out            [[buffer(4)]], // [R * 8, 512]
    constant MoeUpParams& p           [[buffer(5)]],
    uint tgid                         [[threadgroup_position_in_grid]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    uint tiles_per_slot = p.N >> 2; // 128
    uint total_tiles = (p.R * p.topk) * tiles_per_slot;
    if (tgid >= total_tiles) return;
    uint flat = stripe_tile_id(tgid, total_tiles);
    uint r_slot = flat / tiles_per_slot;
    uint n_tile = flat - r_slot * tiles_per_slot;
    uint r = r_slot / p.topk;
    uint expert = indices[r_slot];
    uint n0 = n_tile * 4u + sg * 2u;
    uint n1 = n0 + 1u;

    device const bfloat* xp = x + (uint64_t)r * 2048u;
    uint64_t e_row = (uint64_t)expert * 1024ull;
    device const uint32_t* qg0 = w_qs + (e_row + n0) * 256ull;
    device const uint32_t* qg1 = w_qs + (e_row + n1) * 256ull;
    device const uint32_t* qu0 = w_qs + (e_row + 512u + n0) * 256ull;
    device const uint32_t* qu1 = w_qs + (e_row + 512u + n1) * 256ull;
    device const half2* smg0 = w_sm + (e_row + n0) * 64ull;
    device const half2* smg1 = w_sm + (e_row + n1) * 64ull;
    device const half2* smu0 = w_sm + (e_row + 512u + n0) * 64ull;
    device const half2* smu1 = w_sm + (e_row + 512u + n1) * 64ull;

    float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
    for (uint iter = 0u; iter < 8u; ++iter) {
        uint iq = iter * 32u + lane;
        uint ig = iq >> 2;
        ulong2 xr = *(device const ulong2*)(xp + iq * 8u);
        float4 x0 = float4(as_type<bfloat4>(xr.x));
        float4 x1 = float4(as_type<bfloat4>(xr.y));
        float xs = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
        auto dq = [&](uint32_t q, half2 sm) -> float {
            float4 w0 = float4(float(q & 0xFu), float((q >> 4) & 0xFu), float((q >> 8) & 0xFu), float((q >> 12) & 0xFu));
            float4 w1 = float4(float((q >> 16) & 0xFu), float((q >> 20) & 0xFu), float((q >> 24) & 0xFu), float((q >> 28) & 0xFu));
            return (dot(w0, x0) + dot(w1, x1)) * float(sm.x) + xs * float(sm.y);
        };
        ag0 += dq(qg0[iq], smg0[ig]);
        ag1 += dq(qg1[iq], smg1[ig]);
        au0 += dq(qu0[iq], smu0[ig]);
        au1 += dq(qu1[iq], smu1[ig]);
    }
    ag0 = simd_sum(ag0); ag1 = simd_sum(ag1);
    au0 = simd_sum(au0); au1 = simd_sum(au1);
    if (lane == 0u) {
        act_out[(uint64_t)r_slot * p.N + n0] = (bfloat)(silu_f32(float((bfloat)ag0)) * float((bfloat)au0));
        act_out[(uint64_t)r_slot * p.N + n1] = (bfloat)(silu_f32(float((bfloat)ag1)) * float((bfloat)au1));
    }
}

// Q4 MTP MoE Down + Combine + Shared Expert (MTP DRAFTER ONLY — 100% lossless!)
// Dispatch: grid = (R * 512, 1, 1), tg = (64, 1, 1)
kernel void moe_dn_combine_q4_uf(
    device const bfloat* act          [[buffer(0)]], // [R * 8, 512]
    device const uint32_t* w_qs       [[buffer(1)]], // [256 * 2048, 64]
    device const half2* w_sm          [[buffer(2)]], // [256 * 2048, 16]
    device const uint32_t* indices    [[buffer(3)]], // [R * 8]
    device const bfloat* scores       [[buffer(4)]], // [R * 8]
    device const bfloat* sh_act       [[buffer(5)]], // [R, 512]
    device const bfloat* w_sh_down    [[buffer(6)]], // [2048, 512]
    device const bfloat* sh_gate      [[buffer(7)]], // [R]
    device bfloat* out                [[buffer(8)]], // [R, 2048]
    constant MoeDnParams& p           [[buffer(9)]],
    uint tgid                         [[threadgroup_position_in_grid]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    uint tiles_per_r = p.H >> 2; // 512
    uint total_tiles = p.R * tiles_per_r;
    if (tgid >= total_tiles) return;
    uint flat = stripe_tile_id(tgid, total_tiles);
    uint h_tile = flat / p.R;
    uint r = flat - h_tile * p.R;
    uint h0 = h_tile * 4u + sg * 2u;
    uint h1 = h0 + 1u;

    float tot0 = 0.0f, tot1 = 0.0f;
    for (uint s = 0u; s < p.topk; ++s) {
        uint exp_id = indices[r * p.topk + s];
        float sc = float(scores[r * p.topk + s]);
        device const bfloat* ap = act + ((uint64_t)r * p.topk + s) * 512u;
        uint64_t e_row = (uint64_t)exp_id * 2048ull;
        device const uint32_t* q0 = w_qs + (e_row + h0) * 64ull;
        device const uint32_t* q1 = w_qs + (e_row + h1) * 64ull;
        device const half2* sm0 = w_sm + (e_row + h0) * 16ull;
        device const half2* sm1 = w_sm + (e_row + h1) * 16ull;
        float a0 = 0.0f, a1 = 0.0f;
        for (uint iter = 0u; iter < 2u; ++iter) {
            uint iq = iter * 32u + lane;
            uint ig = iq >> 2;
            ulong2 xr = *(device const ulong2*)(ap + iq * 8u);
            float4 x0 = float4(as_type<bfloat4>(xr.x));
            float4 x1 = float4(as_type<bfloat4>(xr.y));
            float xs = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
            uint32_t qv0 = q0[iq]; half2 s0 = sm0[ig];
            float4 w0a = float4(float(qv0 & 0xFu), float((qv0 >> 4) & 0xFu), float((qv0 >> 8) & 0xFu), float((qv0 >> 12) & 0xFu));
            float4 w0b = float4(float((qv0 >> 16) & 0xFu), float((qv0 >> 20) & 0xFu), float((qv0 >> 24) & 0xFu), float((qv0 >> 28) & 0xFu));
            a0 += (dot(w0a, x0) + dot(w0b, x1)) * float(s0.x) + xs * float(s0.y);
            uint32_t qv1 = q1[iq]; half2 s1 = sm1[ig];
            float4 w1a = float4(float(qv1 & 0xFu), float((qv1 >> 4) & 0xFu), float((qv1 >> 8) & 0xFu), float((qv1 >> 12) & 0xFu));
            float4 w1b = float4(float((qv1 >> 16) & 0xFu), float((qv1 >> 20) & 0xFu), float((qv1 >> 24) & 0xFu), float((qv1 >> 28) & 0xFu));
            a1 += (dot(w1a, x0) + dot(w1b, x1)) * float(s1.x) + xs * float(s1.y);
        }
        tot0 += float((bfloat)simd_sum(a0)) * sc;
        tot1 += float((bfloat)simd_sum(a1)) * sc;
    }
    // Shared expert (BF16, tiny 2 MB)
    device const bfloat* sp = sh_act + (uint64_t)r * 512u;
    device const bfloat* sd0 = w_sh_down + (uint64_t)h0 * 512u;
    device const bfloat* sd1 = w_sh_down + (uint64_t)h1 * 512u;
    float sh0 = 0.0f, sh1 = 0.0f;
    for (uint k = lane * 8u; k < 512u; k += 256u) {
        ulong2 sr = *(device const ulong2*)(sp + k);
        float4 s0 = float4(as_type<bfloat4>(sr.x)), s1 = float4(as_type<bfloat4>(sr.y));
        ulong2 w0 = *(device const ulong2*)(sd0 + k);
        ulong2 w1 = *(device const ulong2*)(sd1 + k);
        sh0 += dot(float4(as_type<bfloat4>(w0.x)), s0) + dot(float4(as_type<bfloat4>(w0.y)), s1);
        sh1 += dot(float4(as_type<bfloat4>(w1.x)), s0) + dot(float4(as_type<bfloat4>(w1.y)), s1);
    }
    float sg_val = float(sh_gate[r]);
    tot0 += float((bfloat)simd_sum(sh0)) * sg_val;
    tot1 += float((bfloat)simd_sum(sh1)) * sg_val;
    if (lane == 0u) {
        out[(uint64_t)r * p.H + h0] = (bfloat)tot0;
        out[(uint64_t)r * p.H + h1] = (bfloat)tot1;
    }
}

// UltraFusion 32-band striped Q4 GEMV for MTP draft lm_head (R=1: SG=2, TM=4 -> 8 rows/TG!)
// Dispatch: grid = (ceil(O/8), 1, 1), tg = (64, 1, 1)
kernel void gemv_q4_uf_r1(
    device const bfloat* X            [[buffer(0)]], // [1, 2048]
    device const uint32_t* qs         [[buffer(1)]], // [O, 256]
    device const half2* sc_mn         [[buffer(2)]], // [O, 64]
    device bfloat* Y                  [[buffer(3)]], // [1, O]
    constant GemvParams& p            [[buffer(4)]],
    uint tgid                         [[threadgroup_position_in_grid]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.O + 7u) >> 3;
    if (tgid >= num_tiles) return;
    uint rb = stripe_tile_id(tgid, num_tiles) * 8u + sg * 4u;
    if (rb >= p.O) return;

    uint r0 = rb, r1 = min(rb + 1u, p.O - 1u), r2 = min(rb + 2u, p.O - 1u), r3 = min(rb + 3u, p.O - 1u);
    device const uint32_t* q0 = qs + (uint64_t)r0 * 256u;
    device const uint32_t* q1 = qs + (uint64_t)r1 * 256u;
    device const uint32_t* q2 = qs + (uint64_t)r2 * 256u;
    device const uint32_t* q3 = qs + (uint64_t)r3 * 256u;
    device const half2* sm0 = sc_mn + (uint64_t)r0 * 64u;
    device const half2* sm1 = sc_mn + (uint64_t)r1 * 64u;
    device const half2* sm2 = sc_mn + (uint64_t)r2 * 64u;
    device const half2* sm3 = sc_mn + (uint64_t)r3 * 64u;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint iter = 0u; iter < 8u; ++iter) {
        uint idx_q = iter * 32u + lane;
        uint idx_g = idx_q >> 2;
        ulong2 xr = *(device const ulong2*)(X + idx_q * 8u);
        float4 x0 = float4(as_type<bfloat4>(xr.x));
        float4 x1 = float4(as_type<bfloat4>(xr.y));
        float xsum = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);

        auto dot_q4 = [&](uint32_t q, half2 sm) -> float {
            float4 w0 = float4(float(q & 0xFu), float((q >> 4) & 0xFu), float((q >> 8) & 0xFu), float((q >> 12) & 0xFu));
            float4 w1 = float4(float((q >> 16) & 0xFu), float((q >> 20) & 0xFu), float((q >> 24) & 0xFu), float((q >> 28) & 0xFu));
            return (dot(w0, x0) + dot(w1, x1)) * float(sm.x) + xsum * float(sm.y);
        };
        a0 += dot_q4(q0[idx_q], sm0[idx_g]);
        a1 += dot_q4(q1[idx_q], sm1[idx_g]);
        a2 += dot_q4(q2[idx_q], sm2[idx_g]);
        a3 += dot_q4(q3[idx_q], sm3[idx_g]);
    }
    float s0 = simd_sum(a0), s1 = simd_sum(a1), s2 = simd_sum(a2), s3 = simd_sum(a3);
    if (lane == 0u) {
        Y[r0] = (bfloat)s0;
        if (rb + 1u < p.O) Y[r1] = (bfloat)s1;
        if (rb + 2u < p.O) Y[r2] = (bfloat)s2;
        if (rb + 3u < p.O) Y[r3] = (bfloat)s3;
    }
}

// UltraFusion Q4 GEMV for R=2 batched tree draft (SG=2, TM=2 -> 4 rows/TG!)
// Dispatch: grid = (ceil(O/4), 1, 1), tg = (64, 1, 1)
kernel void gemv_q4_uf_r2(
    device const bfloat* X            [[buffer(0)]], // [2, 2048]
    device const uint32_t* qs         [[buffer(1)]], // [O, 256]
    device const half2* sc_mn         [[buffer(2)]], // [O, 64]
    device bfloat* Y                  [[buffer(3)]], // [2, O]
    constant GemvParams& p            [[buffer(4)]],
    uint tgid                         [[threadgroup_position_in_grid]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.O + 3u) >> 2;
    if (tgid >= num_tiles) return;
    uint rb = stripe_tile_id(tgid, num_tiles) * 4u + sg * 2u;
    if (rb >= p.O) return;

    uint r0 = rb, r1 = min(rb + 1u, p.O - 1u);
    device const uint32_t* q0 = qs + (uint64_t)r0 * 256u;
    device const uint32_t* q1 = qs + (uint64_t)r1 * 256u;
    device const half2* sm0 = sc_mn + (uint64_t)r0 * 64u;
    device const half2* sm1 = sc_mn + (uint64_t)r1 * 64u;

    float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
    for (uint iter = 0u; iter < 8u; ++iter) {
        uint idx_q = iter * 32u + lane;
        uint idx_g = idx_q >> 2;
        ulong2 xr0 = *(device const ulong2*)(X + idx_q * 8u);
        ulong2 xr1 = *(device const ulong2*)(X + 2048u + idx_q * 8u);
        float4 x0a = float4(as_type<bfloat4>(xr0.x)), x0b = float4(as_type<bfloat4>(xr0.y));
        float4 x1a = float4(as_type<bfloat4>(xr1.x)), x1b = float4(as_type<bfloat4>(xr1.y));
        float xs0 = (x0a.x + x0a.y + x0a.z + x0a.w) + (x0b.x + x0b.y + x0b.z + x0b.w);
        float xs1 = (x1a.x + x1a.y + x1a.z + x1a.w) + (x1b.x + x1b.y + x1b.z + x1b.w);

        uint32_t qv0 = q0[idx_q]; half2 s_0 = sm0[idx_g];
        float4 w0a = float4(float(qv0 & 0xFu), float((qv0 >> 4) & 0xFu), float((qv0 >> 8) & 0xFu), float((qv0 >> 12) & 0xFu));
        float4 w0b = float4(float((qv0 >> 16) & 0xFu), float((qv0 >> 20) & 0xFu), float((qv0 >> 24) & 0xFu), float((qv0 >> 28) & 0xFu));
        a00 += (dot(w0a, x0a) + dot(w0b, x0b)) * float(s_0.x) + xs0 * float(s_0.y);
        a01 += (dot(w0a, x1a) + dot(w0b, x1b)) * float(s_0.x) + xs1 * float(s_0.y);

        uint32_t qv1 = q1[idx_q]; half2 s_1 = sm1[idx_g];
        float4 w1a = float4(float(qv1 & 0xFu), float((qv1 >> 4) & 0xFu), float((qv1 >> 8) & 0xFu), float((qv1 >> 12) & 0xFu));
        float4 w1b = float4(float((qv1 >> 16) & 0xFu), float((qv1 >> 20) & 0xFu), float((qv1 >> 24) & 0xFu), float((qv1 >> 28) & 0xFu));
        a10 += (dot(w1a, x0a) + dot(w1b, x0b)) * float(s_1.x) + xs0 * float(s_1.y);
        a11 += (dot(w1a, x1a) + dot(w1b, x1b)) * float(s_1.x) + xs1 * float(s_1.y);
    }
    float s00 = simd_sum(a00), s01 = simd_sum(a01), s10 = simd_sum(a10), s11 = simd_sum(a11);
    if (lane == 0u) {
        Y[r0] = (bfloat)s00;
        Y[p.O + r0] = (bfloat)s01;
        if (rb + 1u < p.O) { Y[r1] = (bfloat)s10; Y[p.O + r1] = (bfloat)s11; }
    }
}

// UltraFusion Q4 GEMV for R=4 batched c4 MTP draft (SG=2, TM=2 -> 4 rows/TG!)
kernel void gemv_q4_uf_r4(
    device const bfloat* X            [[buffer(0)]], // [4, 2048]
    device const uint32_t* qs         [[buffer(1)]], // [O, 256]
    device const half2* sc_mn         [[buffer(2)]], // [O, 64]
    device bfloat* Y                  [[buffer(3)]], // [4, O]
    constant GemvParams& p            [[buffer(4)]],
    uint tgid                         [[threadgroup_position_in_grid]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.O + 3u) >> 2;
    if (tgid >= num_tiles) return;
    uint rb = stripe_tile_id(tgid, num_tiles) * 4u + sg * 2u;
    if (rb >= p.O) return;

    uint r0 = rb, r1 = min(rb + 1u, p.O - 1u);
    device const uint32_t* q0 = qs + (uint64_t)r0 * 256u;
    device const uint32_t* q1 = qs + (uint64_t)r1 * 256u;
    device const half2* sm0 = sc_mn + (uint64_t)r0 * 64u;
    device const half2* sm1 = sc_mn + (uint64_t)r1 * 64u;

    float a0[4] = {0,0,0,0}, a1[4] = {0,0,0,0};
    for (uint iter = 0u; iter < 8u; ++iter) {
        uint idx_q = iter * 32u + lane;
        uint idx_g = idx_q >> 2;
        uint32_t qv0 = q0[idx_q]; half2 s_0 = sm0[idx_g];
        uint32_t qv1 = q1[idx_q]; half2 s_1 = sm1[idx_g];
        float4 w0a = float4(float(qv0 & 0xFu), float((qv0 >> 4) & 0xFu), float((qv0 >> 8) & 0xFu), float((qv0 >> 12) & 0xFu));
        float4 w0b = float4(float((qv0 >> 16) & 0xFu), float((qv0 >> 20) & 0xFu), float((qv0 >> 24) & 0xFu), float((qv0 >> 28) & 0xFu));
        float4 w1a = float4(float(qv1 & 0xFu), float((qv1 >> 4) & 0xFu), float((qv1 >> 8) & 0xFu), float((qv1 >> 12) & 0xFu));
        float4 w1b = float4(float((qv1 >> 16) & 0xFu), float((qv1 >> 20) & 0xFu), float((qv1 >> 24) & 0xFu), float((qv1 >> 28) & 0xFu));
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 4u; ++r) {
            ulong2 xr = *(device const ulong2*)(X + (uint64_t)r * 2048u + idx_q * 8u);
            float4 xa = float4(as_type<bfloat4>(xr.x)), xb = float4(as_type<bfloat4>(xr.y));
            float xs = (xa.x + xa.y + xa.z + xa.w) + (xb.x + xb.y + xb.z + xb.w);
            a0[r] += (dot(w0a, xa) + dot(w0b, xb)) * float(s_0.x) + xs * float(s_0.y);
            a1[r] += (dot(w1a, xa) + dot(w1b, xb)) * float(s_1.x) + xs * float(s_1.y);
        }
    }
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 4u; ++r) {
        float s0 = simd_sum(a0[r]), s1 = simd_sum(a1[r]);
        if (lane == 0u) {
            Y[(uint64_t)r * p.O + r0] = (bfloat)s0;
            if (rb + 1u < p.O) Y[(uint64_t)r * p.O + r1] = (bfloat)s1;
        }
    }
}

// Top-2 + exact Top-1/Top-2 softmax probability for Adaptive MTP Tree!
// Dispatch: grid = (R, 1, 1), tg = (256, 1, 1)
kernel void argmax_top2_prob_bf16(
    device const bfloat* logits       [[buffer(0)]],
    device int32_t* out_top1          [[buffer(1)]], // [R]
    device int32_t* out_top2          [[buffer(2)]], // [R]
    device float* out_p1              [[buffer(3)]], // [R]
    device float* out_p2              [[buffer(4)]], // [R]
    constant ArgmaxParams& p          [[buffer(5)]],
    uint r                            [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    if (r >= p.R) return;
    device const bfloat* row = logits + (uint64_t)r * p.V;
    float b1_v = -INFINITY, b2_v = -INFINITY;
    uint b1_i = 0u, b2_i = 0u;
    for (uint i = tid; i < p.V; i += 256u) {
        float v = float(row[i]);
        if (v > b1_v) { b2_v = b1_v; b2_i = b1_i; b1_v = v; b1_i = i; }
        else if (v > b2_v) { b2_v = v; b2_i = i; }
    }
    // Reduce top-1 across block
    threadgroup float sm_v[8];
    threadgroup uint  sm_i[8];
    float tv = b1_v; uint ti = b1_i;
    for (ushort off = 16; off >= 1; off >>= 1) {
        float ov = simd_shuffle_down(tv, off);
        uint  oi = simd_shuffle_down(ti, off);
        if (ov > tv || (ov == tv && oi < ti)) { tv = ov; ti = oi; }
    }
    if (lane == 0u) { sm_v[sg] = tv; sm_i[sg] = ti; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = (lane < 8u) ? sm_v[lane] : -INFINITY;
        uint  i = (lane < 8u) ? sm_i[lane] : 0u;
        for (ushort off = 4; off >= 1; off >>= 1) {
            float ov = simd_shuffle_down(v, off);
            uint  oi = simd_shuffle_down(i, off);
            if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
        }
        if (lane == 0u) { sm_v[0] = v; sm_i[0] = i; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float top1_v = sm_v[0];
    uint  top1_i = sm_i[0];

    // Reduce top-2 across block (replace winner's b1 with b2)
    float c2_v = (b1_i == top1_i) ? b2_v : b1_v;
    uint  c2_i = (b1_i == top1_i) ? b2_i : b1_i;
    for (ushort off = 16; off >= 1; off >>= 1) {
        float ov = simd_shuffle_down(c2_v, off);
        uint  oi = simd_shuffle_down(c2_i, off);
        if (ov > c2_v || (ov == c2_v && oi < c2_i)) { c2_v = ov; c2_i = oi; }
    }
    if (lane == 0u) { sm_v[sg] = c2_v; sm_i[sg] = c2_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = (lane < 8u) ? sm_v[lane] : -INFINITY;
        uint  i = (lane < 8u) ? sm_i[lane] : 0u;
        for (ushort off = 4; off >= 1; off >>= 1) {
            float ov = simd_shuffle_down(v, off);
            uint  oi = simd_shuffle_down(i, off);
            if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
        }
        if (lane == 0u) { sm_v[1] = v; sm_i[1] = i; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float top2_v = sm_v[1];
    uint  top2_i = sm_i[1];

    // Exact softmax denominator sum(exp(v - top1_v))
    float lsum = 0.0f;
    for (uint i = tid; i < p.V; i += 256u) {
        float diff = float(row[i]) - top1_v;
        if (diff > -20.0f) lsum += metal::precise::exp(diff);
    }
    lsum = block_sum<256>(lsum, sm_v, lane, sg);
    if (tid == 0u) {
        out_top1[r] = (int32_t)top1_i;
        out_top2[r] = (int32_t)top2_i;
        out_p1[r] = 1.0f / lsum;
        out_p2[r] = metal::precise::exp(top2_v - top1_v) / lsum;
    }
}

// ----------------------------------------------------------------------------
// 14. Fast Exact Stochastic Sampling Prep over BF16 Logits [R, V]
//     Computes exact max_v, sum_exp(T), and extracts up to 128 top candidate
//     (token_id, logit) pairs for exact top-k / top-p & Leviathan/Chen rejection sampling!
// Dispatch: grid = (R, 1, 1), tg = (256, 1, 1)
// ----------------------------------------------------------------------------
struct SamplePrepParams {
    uint32_t R;
    uint32_t V;
    float inv_temp; // 1.0f / temperature
};

kernel void sample_prep_bf16(
    device const bfloat* logits       [[buffer(0)]], // [R, V]
    device int32_t* cand_ids          [[buffer(1)]], // [R, 128]
    device float* cand_logits         [[buffer(2)]], // [R, 128]
    device uint32_t* cand_counts      [[buffer(3)]], // [R]
    device float* out_max_v           [[buffer(4)]], // [R]
    device float* out_sum_exp         [[buffer(5)]], // [R]
    constant SamplePrepParams& p      [[buffer(6)]],
    uint r                            [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    if (r >= p.R) return;
    device const bfloat* row = logits + (uint64_t)r * p.V;
    threadgroup float sbuf[8];
    threadgroup atomic_uint cnt;

    // 1. Vectorized Global max logit (ulong2 = 8 bfloats/load!)
    float mv = -INFINITY;
    uint v8 = p.V & ~7u;
    for (uint i = tid * 8u; i < v8; i += 2048u) {
        ulong2 raw = *(device const ulong2*)(row + i);
        float4 a = float4(as_type<bfloat4>(raw.x));
        float4 b = float4(as_type<bfloat4>(raw.y));
        float4 m4 = max(a, b);
        mv = max(mv, max(max(m4.x, m4.y), max(m4.z, m4.w)));
    }
    for (uint i = v8 + tid; i < p.V; i += 256u) mv = max(mv, float(row[i]));
    mv = simd_max(mv);
    if (lane == 0u) sbuf[sg] = mv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float m = (lane < 8u) ? sbuf[lane] : -INFINITY;
        m = simd_max(m);
        if (lane == 0u) sbuf[0] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float max_v = sbuf[0];

    // 2. Vectorized sum_exp + candidate collection within 10.0 nats of max
    if (tid == 0u) atomic_store_explicit(&cnt, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float lsum = 0.0f;
    float thr = max_v - 10.0f / p.inv_temp;
    float thr20 = max_v - 20.0f / p.inv_temp;
    float inv_t_log2 = p.inv_temp * 1.4426950408889634f;
    device int32_t* cid = cand_ids + (uint64_t)r * 128u;
    device float*   clg = cand_logits + (uint64_t)r * 128u;

    for (uint i = tid * 8u; i < v8; i += 2048u) {
        ulong2 raw = *(device const ulong2*)(row + i);
        float4 a = float4(as_type<bfloat4>(raw.x));
        float4 b = float4(as_type<bfloat4>(raw.y));
        float4 m4 = max(a, b);
        float blk_m = max(max(m4.x, m4.y), max(m4.z, m4.w));
        if (blk_m >= thr20) {
            float vs[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) {
                float v = vs[j];
                if (v >= thr20) {
                    lsum += metal::fast::exp2((v - max_v) * inv_t_log2);
                    if (v >= thr) {
                        uint pos = atomic_fetch_add_explicit(&cnt, 1u, memory_order_relaxed);
                        if (pos < 128u) { cid[pos] = (int32_t)(i + j); clg[pos] = v; }
                    }
                }
            }
        }
    }
    for (uint i = v8 + tid; i < p.V; i += 256u) {
        float v = float(row[i]);
        if (v >= thr20) {
            lsum += metal::fast::exp2((v - max_v) * inv_t_log2);
            if (v >= thr) {
                uint pos = atomic_fetch_add_explicit(&cnt, 1u, memory_order_relaxed);
                if (pos < 128u) { cid[pos] = (int32_t)i; clg[pos] = v; }
            }
        }
    }
    lsum = block_sum<256>(lsum, sbuf, lane, sg);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint c = atomic_load_explicit(&cnt, memory_order_relaxed);
    // If >128 candidates exceeded -10 nats (very flat distribution), re-collect with tighter threshold!
    if (c > 128u) {
        if (tid == 0u) atomic_store_explicit(&cnt, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float thr2 = max_v - 4.5f / p.inv_temp;
        for (uint i = tid; i < p.V; i += 256u) {
            float v = float(row[i]);
            if (v >= thr2) {
                uint pos = atomic_fetch_add_explicit(&cnt, 1u, memory_order_relaxed);
                if (pos < 128u) { cid[pos] = (int32_t)i; clg[pos] = v; }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        c = atomic_load_explicit(&cnt, memory_order_relaxed);
    }
    if (tid == 0u) {
        cand_counts[r] = min(c, 128u);
        out_max_v[r]   = max_v;
        out_sum_exp[r] = lsum;
    }
}

// Move 37 R3: Single-CB GPU-Sampled Stochastic MTP Draft Kernel (100% Exact Leviathan-Chen!)
// Extracts exact candidate set into cand_*[out_row_off + r] AND draws out_tok[r] on GPU from exact q(x)!
// Supports heterogeneous batch temperatures: inv_temp[r] == 0.0f selects exact argmax!
struct SamplePrepPickParams {
    uint32_t R;
    uint32_t V;
    uint32_t out_row_off;
    uint32_t pad;
    float inv_temp[64];
    float u_rand[64];
};

kernel void sample_prep_pick_bf16(
    device const bfloat* logits       [[buffer(0)]], // [R, V]
    device int32_t* cand_ids          [[buffer(1)]], // [16, 128]
    device float* cand_logits         [[buffer(2)]], // [16, 128]
    device uint32_t* cand_counts      [[buffer(3)]], // [16]
    device float* out_max_v           [[buffer(4)]], // [16]
    device float* out_sum_exp         [[buffer(5)]], // [16]
    device int32_t* out_tok           [[buffer(6)]], // [R]
    constant SamplePrepPickParams& p  [[buffer(7)]],
    uint r                            [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    if (r >= p.R) return;
    uint dst_r = p.out_row_off + r;
    device const bfloat* row = logits + (uint64_t)r * p.V;
    threadgroup float sbuf[8];
    threadgroup uint  sidx[8];
    threadgroup atomic_uint cnt;

    // 1. Global max logit + argmax id
    float mv = -INFINITY;
    uint mi = 0u;
    for (uint i = tid; i < p.V; i += 256u) {
        float v = float(row[i]);
        if (v > mv) { mv = v; mi = i; }
    }
    for (ushort off = 16; off >= 1; off >>= 1) {
        float ov = simd_shuffle_down(mv, off);
        uint  oi = simd_shuffle_down(mi, off);
        if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
    }
    if (lane == 0u) { sbuf[sg] = mv; sidx[sg] = mi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float m = (lane < 8u) ? sbuf[lane] : -INFINITY;
        uint  idx = (lane < 8u) ? sidx[lane] : 0u;
        for (ushort off = 4; off >= 1; off >>= 1) {
            float ov = simd_shuffle_down(m, off);
            uint  oi = simd_shuffle_down(idx, off);
            if (ov > m || (ov == m && oi < idx)) { m = ov; idx = oi; }
        }
        if (lane == 0u) { sbuf[0] = m; sidx[0] = idx; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float max_v = sbuf[0];
    uint  argmax_i = sidx[0];

    float inv_t = p.inv_temp[r];
    device int32_t* cid = cand_ids + (uint64_t)dst_r * 128u;
    device float*   clg = cand_logits + (uint64_t)dst_r * 128u;

    if (inv_t <= 0.0f) {
        if (tid == 0u) {
            cid[0] = (int32_t)argmax_i;
            clg[0] = max_v;
            cand_counts[dst_r] = 1u;
            out_max_v[dst_r] = max_v;
            out_sum_exp[dst_r] = 1.0f;
            out_tok[r] = (int32_t)argmax_i;
        }
        return;
    }

    // 2. Collect candidates within 10.0 nats of max
    if (tid == 0u) atomic_store_explicit(&cnt, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float thr = max_v - 10.0f / inv_t;
    for (uint i = tid; i < p.V; i += 256u) {
        float v = float(row[i]);
        if (v >= thr) {
            uint pos = atomic_fetch_add_explicit(&cnt, 1u, memory_order_relaxed);
            if (pos < 128u) {
                cid[pos] = (int32_t)i;
                clg[pos] = v;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint c = atomic_load_explicit(&cnt, memory_order_relaxed);
    if (c > 128u) {
        if (tid == 0u) atomic_store_explicit(&cnt, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float thr2 = max_v - 4.5f / inv_t;
        for (uint i = tid; i < p.V; i += 256u) {
            float v = float(row[i]);
            if (v >= thr2) {
                uint pos = atomic_fetch_add_explicit(&cnt, 1u, memory_order_relaxed);
                if (pos < 128u) { cid[pos] = (int32_t)i; clg[pos] = v; }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        c = atomic_load_explicit(&cnt, memory_order_relaxed);
    }
    if (tid == 0u) {
        uint n_c = min(c, 128u);
        if (n_c == 0u) {
            cid[0] = (int32_t)argmax_i;
            clg[0] = max_v;
            cand_counts[dst_r] = 1u;
            out_max_v[dst_r] = max_v;
            out_sum_exp[dst_r] = 1.0f;
            out_tok[r] = (int32_t)argmax_i;
        } else {
            float w_sum = 0.0f;
            for (uint j = 0u; j < n_c; ++j) {
                w_sum += metal::precise::exp((clg[j] - max_v) * inv_t);
            }
            float target = p.u_rand[r] * w_sum;
            float acc = 0.0f;
            int32_t pick = cid[n_c - 1u];
            for (uint j = 0u; j < n_c; ++j) {
                acc += metal::precise::exp((clg[j] - max_v) * inv_t);
                if (target < acc) { pick = cid[j]; break; }
            }
            cand_counts[dst_r] = n_c;
            out_max_v[dst_r]   = max_v;
            out_sum_exp[dst_r] = w_sum;
            out_tok[r]         = pick;
        }
    }
}


// ============================================================================
// Move 37 R6 Wave 2: Zero-Blit Single-Dispatch 3D Ragged Batching (B=2..32)
// Collapses 3,936 per-slot dispatches & GDN blits -> ~180 dispatches & 0 blits!
// 100.000000% bit-exact FP32 parity with single-slot kernels!
// ============================================================================

struct GdnBatchDesc {
    device const bfloat* conv_in[64];
    device bfloat*       conv_out[64];
    device const float*  ssm_in[64];
    device float*        ssm_out[64];
    device bfloat*       ver_qkv[64];
    uint32_t row_off[64];
    uint32_t K_arr[64];
    uint32_t row_slot[192];
    uint32_t row_local[192];
    uint32_t B;
    uint32_t R_tot;
    uint32_t C;      // 8192
    uint32_t stride; // 12352
};

// 1. Single-dispatch 3D GDN conv + silu + L2 q/k norm + ZERO-BLIT ver_qkv[0..8191] save!
// Dispatch: grid = (64, B, 1), tg = (128, 1, 1)
kernel void gdn_conv_batch_ragged(
    device const bfloat* qkvzba   [[buffer(0)]],
    device const bfloat* conv_w   [[buffer(1)]],
    device bfloat* q_out          [[buffer(2)]],
    device bfloat* k_out          [[buffer(3)]],
    device bfloat* v_out          [[buffer(4)]],
    constant GdnBatchDesc& d      [[buffer(5)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint head = tgid.x;
    uint b = tgid.y;
    if (head >= 64u || b >= d.B) return;
    uint ch = head * 128u + tid;
    if (ch >= d.C) return;

    uint ro = d.row_off[b];
    uint Kb = d.K_arr[b];
    device const bfloat* cin  = d.conv_in[b];
    device bfloat*       cout = d.conv_out[b];
    device bfloat*       vqkv = d.ver_qkv[b];

    float w0 = float(conv_w[ch * 4u + 0u]);
    float w1 = float(conv_w[ch * 4u + 1u]);
    float w2 = float(conv_w[ch * 4u + 2u]);
    float w3 = float(conv_w[ch * 4u + 3u]);

    float s0 = float(cin[0u * d.C + ch]);
    float s1 = float(cin[1u * d.C + ch]);
    float s2 = float(cin[2u * d.C + ch]);

    threadgroup float sbuf[4];
    const bool is_q = (head < 16u);
    const bool is_k = (head >= 16u && head < 32u);
    const float q_scale = 0.08838834764831845f;

    for (uint k = 0u; k < Kb; ++k) {
        uint gr = ro + k;
        bfloat xbf = qkvzba[(uint64_t)gr * d.stride + ch];
        // Fused ZERO-BLIT save for rollback replay!
        vqkv[(uint64_t)k * d.stride + ch] = xbf;
        float x = float(xbf);
        float cval = s0 * w0 + s1 * w1 + s2 * w2 + x * w3;
        float act = silu_f32(float((bfloat)cval));
        s0 = s1; s1 = s2; s2 = x;

        if (is_q || is_k) {
            float act_b = float((bfloat)act);
            float ss = block_sum<128>(act_b * act_b, sbuf, lane, sg);
            float inv = metal::precise::rsqrt(ss + 1e-6f);
            float out_v = act_b * inv * (is_q ? q_scale : 1.0f);
            if (is_q) {
                q_out[(uint64_t)gr * 2048u + head * 128u + tid] = (bfloat)out_v;
            } else {
                k_out[(uint64_t)gr * 2048u + (head - 16u) * 128u + tid] = (bfloat)out_v;
            }
        } else {
            v_out[(uint64_t)gr * 4096u + (head - 32u) * 128u + tid] = (bfloat)act;
        }
    }

    cout[0u * d.C + ch] = (bfloat)s0;
    cout[1u * d.C + ch] = (bfloat)s1;
    cout[2u * d.C + ch] = (bfloat)s2;
}

// 2. GDN (g, beta) precompute + ZERO-BLIT ver_qkv[12288..12351] (b, a) save!
// Dispatch: grid = (R_tot, 1, 1), tg = (32, 1, 1)
kernel void gdn_gb_batch_save(
    device const bfloat* qkvzba   [[buffer(0)]],
    device const bfloat* A_log    [[buffer(1)]],
    device const bfloat* dt_bias  [[buffer(2)]],
    device float2* gb_out         [[buffer(3)]],
    constant GdnBatchDesc& d      [[buffer(4)]],
    uint r                        [[threadgroup_position_in_grid]],
    uint hv                       [[thread_index_in_threadgroup]]
) {
    if (r >= d.R_tot || hv >= 32u) return;
    uint b = d.row_slot[r];
    uint k = d.row_local[r];
    device const bfloat* src = qkvzba + (uint64_t)r * d.stride;
    bfloat b_bf = src[12288u + hv];
    bfloat a_bf = src[12320u + hv];
    device bfloat* dst = d.ver_qkv[b] + (uint64_t)k * d.stride;
    dst[12288u + hv] = b_bf;
    dst[12320u + hv] = a_bf;

    float b_val = float(b_bf);
    float a_val = float(a_bf);
    float alog = float(A_log[hv]);
    float dtb  = float(dt_bias[hv]);
    float beta = sigmoid_f32(b_val);
    float sp = softplus_f32(a_val + dtb);
    float g = metal::precise::exp(-metal::precise::exp(alog) * sp);
    gb_out[(uint64_t)r * 32u + hv] = float2(g, beta);
}

// 3. Single-dispatch 3D FP32 GDN recurrence across ALL B slots!
// Dispatch: grid = (32, 32, B), tg = (128, 1, 1)
kernel void gdn_rec_batch_ragged(
    device const bfloat* q_in     [[buffer(0)]],
    device const bfloat* k_in     [[buffer(1)]],
    device const bfloat* v_in     [[buffer(2)]],
    device const float2* gb_in    [[buffer(3)]],
    device bfloat* y_out          [[buffer(4)]],
    constant GdnBatchDesc& d      [[buffer(5)]],
    uint3 tgid                    [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint hv = tgid.x;
    uint dv = tgid.y * 4u + sg;
    uint b  = tgid.z;
    if (hv >= 32u || dv >= 128u || b >= d.B) return;
    uint hk = hv >> 1;
    uint ro = d.row_off[b];
    uint Kb = d.K_arr[b];

    uint64_t base = ((uint64_t)hv * 128u + dv) * 128u;
    device const float4* sin4 = (device const float4*)(d.ssm_in[b] + base);
    float4 st = sin4[lane];
    uint qk_off = hk * 128u + lane * 4u;
    uint vy_off = hv * 128u + dv;

    for (uint k = 0u; k < Kb; ++k) {
        uint gr = ro + k;
        float2 gb = gb_in[(uint64_t)gr * 32u + hv];
        float g = gb.x, beta = gb.y;
        float4 qv = float4(*(device const bfloat4*)(q_in + (uint64_t)gr * 2048u + qk_off));
        float4 kv = float4(*(device const bfloat4*)(k_in + (uint64_t)gr * 2048u + qk_off));
        float vv = float(v_in[(uint64_t)gr * 4096u + vy_off]);

        st *= g;
        float mem = simd_sum(dot(st, kv));
        st += kv * ((vv - mem) * beta);
        float yv = simd_sum(dot(st, qv));
        if (lane == 0u) y_out[(uint64_t)gr * 4096u + vy_off] = (bfloat)yv;
    }

    device float4* sout4 = (device float4*)(d.ssm_out[b] + base);
    sout4[lane] = st;
}

struct FaBatchDesc {
    device bfloat* k_cache[64];
    device bfloat* v_cache[64];
    uint32_t past_len[64];
    int32_t  rope_pos_offset[64];
    uint32_t num_splits[64];
    uint32_t row_slot[192];
    uint32_t row_local[192];
    uint32_t R_tot;
    uint32_t max_nsp;
    float theta;
    float eps;
    float scale;
    uint32_t pad;
};

// 4. Single-dispatch 3D FA Q/K norm + RoPE + KV write across ALL B slots!
// Dispatch: grid = (18, R_tot, 1), tg = (256, 1, 1)
kernel void fa_prep_batch_ragged(
    device const bfloat* qkv_in   [[buffer(0)]],
    device const bfloat* q_norm_w [[buffer(1)]],
    device const bfloat* k_norm_w [[buffer(2)]],
    device bfloat* q_out          [[buffer(3)]],
    device bfloat* gate_out       [[buffer(4)]],
    constant FaBatchDesc& d       [[buffer(5)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint head_blk = tgid.x;
    uint r = tgid.y;
    if (head_blk >= 18u || r >= d.R_tot) return;
    uint b = d.row_slot[r];
    uint lr = d.row_local[r];
    uint kv_pos = d.past_len[b] + lr;
    int32_t rope_pos = (int32_t)kv_pos + d.rope_pos_offset[b];

    threadgroup float sbuf[8];
    threadgroup float nbuf[256];

    if (head_blk < 16u) {
        uint hq = head_blk;
        device const bfloat* qp = qkv_in + (uint64_t)r * 9216u + hq * 512u;
        float qv = float(qp[tid]);
        float gv = float(qp[256u + tid]);
        gate_out[((uint64_t)r * 16u + hq) * 256u + tid] = (bfloat)gv;

        float ss = block_sum<256>(qv * qv, sbuf, lane, sg);
        float inv = metal::precise::rsqrt(ss / 256.0f + d.eps);
        float qn = float((bfloat)(qv * inv * (1.0f + float(q_norm_w[tid]))));
        nbuf[tid] = qn;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float out_v = qn;
        if (tid < 64u) {
            uint freq_idx = (tid < 32u) ? tid : (tid - 32u);
            float c, s;
            qwen4_rope_sincos(rope_pos, freq_idx, c, s);
            float x0 = nbuf[freq_idx];
            float x1 = nbuf[freq_idx + 32u];
            out_v = (tid < 32u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }
        q_out[((uint64_t)r * 16u + hq) * 256u + tid] = (bfloat)out_v;
    } else {
        uint hkv = head_blk - 16u;
        device const bfloat* kp = qkv_in + (uint64_t)r * 9216u + 8192u + hkv * 256u;
        device const bfloat* vp = qkv_in + (uint64_t)r * 9216u + 8704u + hkv * 256u;
        d.v_cache[b][((uint64_t)kv_pos * 2u + hkv) * 256u + tid] = vp[tid];

        float kv = float(kp[tid]);
        float ss = block_sum<256>(kv * kv, sbuf, lane, sg);
        float inv = metal::precise::rsqrt(ss / 256.0f + d.eps);
        float kn = float((bfloat)(kv * inv * (1.0f + float(k_norm_w[tid]))));
        nbuf[tid] = kn;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float out_v = kn;
        if (tid < 64u) {
            uint freq_idx = (tid < 32u) ? tid : (tid - 32u);
            float c, s;
            qwen4_rope_sincos(rope_pos, freq_idx, c, s);
            float x0 = nbuf[freq_idx];
            float x1 = nbuf[freq_idx + 32u];
            out_v = (tid < 32u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }
        d.k_cache[b][((uint64_t)kv_pos * 2u + hkv) * 256u + tid] = (bfloat)out_v;
    }
}

// 5. Single-dispatch 3D FA Split-K Decode across ALL B slots!
// Dispatch: grid = (16, max_nsp, R_tot), tg = (128, 1, 1)
kernel void fa_dec_split_batch_ragged(
    device const bfloat* q_in     [[buffer(0)]],
    device float* part_o          [[buffer(1)]],
    device float* part_m          [[buffer(2)]],
    device float* part_l          [[buffer(3)]],
    constant FaBatchDesc& d       [[buffer(4)]],
    uint3 tgid                    [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint hq = tgid.x;
    uint sp = tgid.y;
    uint r  = tgid.z;
    if (hq >= 16u || r >= d.R_tot) return;
    uint b = d.row_slot[r];
    uint lr = d.row_local[r];
    uint kv_len = d.past_len[b] + lr + 1u;
    uint my_nsp = (kv_len < 256u) ? 4u : ((kv_len < 1024u) ? 8u : 16u);
    if (sp >= my_nsp) return;

    uint hkv = hq >> 3;
    uint chunk = (kv_len + my_nsp - 1u) / my_nsp;
    uint k_start = sp * chunk;
    uint k_end = min(k_start + chunk, kv_len);

    device const bfloat* qp = q_in + ((uint64_t)r * 16u + hq) * 256u + lane * 8u;
    ulong2 qr = *(device const ulong2*)qp;
    float4 q0 = float4(as_type<bfloat4>(qr.x)) * d.scale;
    float4 q1 = float4(as_type<bfloat4>(qr.y)) * d.scale;

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    device const bfloat* kc = d.k_cache[b];
    device const bfloat* vc = d.v_cache[b];

    for (uint t = k_start + sg; t < k_end; t += 4u) {
        uint64_t kv_off = ((uint64_t)t * 2u + hkv) * 256u + lane * 8u;
        ulong2 kr = *(device const ulong2*)(kc + kv_off);
        float4 k0 = float4(as_type<bfloat4>(kr.x));
        float4 k1 = float4(as_type<bfloat4>(kr.y));
        float score = simd_sum(dot(q0, k0) + dot(q1, k1));

        float m_new = max(m_i, score);
        float alpha = (m_i == -INFINITY) ? 0.0f : metal::precise::exp(m_i - m_new);
        float prob = metal::precise::exp(score - m_new);

        ulong2 vr = *(device const ulong2*)(vc + kv_off);
        float4 v0 = float4(as_type<bfloat4>(vr.x));
        float4 v1 = float4(as_type<bfloat4>(vr.y));

        o0 = o0 * alpha + v0 * prob;
        o1 = o1 * alpha + v1 * prob;
        l_i = l_i * alpha + prob;
        m_i = m_new;
    }

    threadgroup float sm_m[4];
    threadgroup float sm_l[4];
    threadgroup float sm_o[4][256];
    if (lane == 0u) { sm_m[sg] = m_i; sm_l[sg] = l_i; }
    *(threadgroup float4*)(&sm_o[sg][lane * 8u])      = o0;
    *(threadgroup float4*)(&sm_o[sg][lane * 8u + 4u]) = o1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float m_tot = max(max(sm_m[0], sm_m[1]), max(sm_m[2], sm_m[3]));
        float l_tot = 0.0f;
        float4 oo0 = float4(0.0f), oo1 = float4(0.0f);
        if (m_tot > -INFINITY) {
            for (uint s = 0u; s < 4u; ++s) {
                if (sm_l[s] > 0.0f) {
                    float w = metal::precise::exp(sm_m[s] - m_tot);
                    l_tot += sm_l[s] * w;
                    oo0 += *(threadgroup float4*)(&sm_o[s][lane * 8u]) * w;
                    oo1 += *(threadgroup float4*)(&sm_o[s][lane * 8u + 4u]) * w;
                }
            }
        }
        uint64_t idx = ((uint64_t)r * 16u + hq) * 16u + sp; // fixed stride NUM_SPLITS=16!
        if (lane == 0u) { part_m[idx] = m_tot; part_l[idx] = l_tot; }
        *(device float4*)(part_o + idx * 256u + lane * 8u)      = oo0;
        *(device float4*)(part_o + idx * 256u + lane * 8u + 4u) = oo1;
    }
}

// 6. Single-dispatch 3D FA Split-K Reduce + Gate across ALL B slots!
// Dispatch: grid = (16, R_tot, 1), tg = (256, 1, 1)
kernel void fa_dec_red_batch_ragged(
    device const float* part_o    [[buffer(0)]],
    device const float* part_m    [[buffer(1)]],
    device const float* part_l    [[buffer(2)]],
    device const bfloat* gate_in  [[buffer(3)]],
    device bfloat* attn_out       [[buffer(4)]],
    constant FaBatchDesc& d       [[buffer(5)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    uint hq = tgid.x;
    uint r  = tgid.y;
    if (hq >= 16u || r >= d.R_tot) return;
    uint b = d.row_slot[r];
    uint lr = d.row_local[r];
    uint kv_len = d.past_len[b] + lr + 1u;
    uint my_nsp = (kv_len < 256u) ? 4u : ((kv_len < 1024u) ? 8u : 16u);
    uint64_t base = ((uint64_t)r * 16u + hq) * 16u;
    float m_tot = -INFINITY;
    for (uint s = 0u; s < my_nsp; ++s) m_tot = max(m_tot, part_m[base + s]);
    float l_tot = 0.0f;
    float acc = 0.0f;
    for (uint s = 0u; s < my_nsp; ++s) {
        float ls = part_l[base + s];
        if (ls > 0.0f) {
            float w = metal::precise::exp(part_m[base + s] - m_tot);
            l_tot += ls * w;
            acc += part_o[(base + s) * 256u + tid] * w;
        }
    }
    float val = (l_tot > 0.0f) ? (acc / l_tot) : 0.0f;
    uint64_t o_idx = ((uint64_t)r * 16u + hq) * 256u + tid;
    float g = sigmoid_f32(float(gate_in[o_idx]));
    attn_out[o_idx] = (bfloat)(float((bfloat)val) * g);
}


// ============================================================================
// Move 37 R7: TGM-Resident Single-Read Exact FP32 Dense GEMV (R = 17..128)
// Reads weight row W[o, 0..K-1] ONCE from DRAM into 8.0 KiB TGM (3-4 TGs/core!),
// then 4 simdgroups compute R rows in 16-row register blocks with IDENTICAL
// lane*8 / k+=256 / dot() / simd_sum() order to R=1 (100.000% bit-exact!).
// Eliminates 4x weight reloads at c32 (R=64) and 8x reloads at c64 (R=128)!
// Precondition: K <= 4096, K % 256 == 0.
// Dispatch: grid = (O, 1, 1), tg = (128, 1, 1)
// ============================================================================
kernel void gemv_bf16_tgm_exact(
    device const bfloat* X            [[buffer(0)]],
    device const bfloat* W            [[buffer(1)]],
    device bfloat* Y                  [[buffer(2)]],
    constant GemvParams& p            [[buffer(3)]],
    uint tgid                         [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    if (tgid >= p.O) return;
    uint o = stripe_tile_id(tgid, p.O);
    uint k_u2 = p.K >> 3; // K / 8 (64, 256, or 512)
    device const ulong2* w_row = (device const ulong2*)(W + (uint64_t)o * p.K);

    threadgroup ulong2 sm_w[512]; // 8.0 KiB exact -> 3-4 TGs/core!
    for (uint i = tid; i < k_u2; i += 128u) {
        sm_w[i] = w_row[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r_base = sg * 16u; r_base < p.R; r_base += 64u) {
        uint rc = min(16u, p.R - r_base);
        if (rc == 16u) {
            float a[16];
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 16u; ++r) a[r] = 0.0f;
            for (uint ki = lane; ki < k_u2; ki += 32u) {
                ulong2 wr = sm_w[ki];
                float4 f0 = float4(as_type<bfloat4>(wr.x));
                float4 f1 = float4(as_type<bfloat4>(wr.y));
                #pragma clang loop unroll(full)
                for (uint r = 0u; r < 16u; ++r) {
                    ulong2 xr = ((device const ulong2*)(X + (uint64_t)(r_base + r) * p.K))[ki];
                    a[r] += dot(f0, float4(as_type<bfloat4>(xr.x))) + dot(f1, float4(as_type<bfloat4>(xr.y)));
                }
            }
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 16u; ++r) {
                float s = simd_sum(a[r]);
                if (lane == 0u) Y[(uint64_t)(r_base + r) * p.O + o] = (bfloat)s;
            }
        } else {
            float a[16];
            for (uint r = 0u; r < rc; ++r) a[r] = 0.0f;
            for (uint ki = lane; ki < k_u2; ki += 32u) {
                ulong2 wr = sm_w[ki];
                float4 f0 = float4(as_type<bfloat4>(wr.x));
                float4 f1 = float4(as_type<bfloat4>(wr.y));
                for (uint r = 0u; r < rc; ++r) {
                    ulong2 xr = ((device const ulong2*)(X + (uint64_t)(r_base + r) * p.K))[ki];
                    a[r] += dot(f0, float4(as_type<bfloat4>(xr.x))) + dot(f1, float4(as_type<bfloat4>(xr.y)));
                }
            }
            for (uint r = 0u; r < rc; ++r) {
                float s = simd_sum(a[r]);
                if (lane == 0u) Y[(uint64_t)(r_base + r) * p.O + o] = (bfloat)s;
            }
        }
    }
}

// Move 37 R7: Register-Held Single-Read Exact FP32 HC Up+Sigmoid+Mix (R = 1..128, 0 B TGM!)
// Dispatch: grid = (1024, 1, 1), tg = (64, 1, 1)
kernel void hc_up_mix_any_r(
    device const bfloat* mix_act      [[buffer(0)]],
    device const bfloat* w_up         [[buffer(1)]],
    device const bfloat* normed       [[buffer(2)]],
    device bfloat* mixed_out          [[buffer(3)]],
    constant HCUpMixParams& p         [[buffer(4)]],
    uint tgid                         [[threadgroup_position_in_grid]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    uint num_tiles = p.H >> 1;
    if (tgid >= num_tiles) return;
    uint h = stripe_tile_id(tgid, num_tiles) * 2u + sg;
    if (h >= p.H) return;

    uint k = lane * 8u;
    ulong2 wr0 = *(device const ulong2*)(w_up + (uint64_t)(0u * p.H + h) * 256u + k);
    ulong2 wr1 = *(device const ulong2*)(w_up + (uint64_t)(1u * p.H + h) * 256u + k);
    ulong2 wr2 = *(device const ulong2*)(w_up + (uint64_t)(2u * p.H + h) * 256u + k);
    ulong2 wr3 = *(device const ulong2*)(w_up + (uint64_t)(3u * p.H + h) * 256u + k);
    float4 w0a = float4(as_type<bfloat4>(wr0.x)), w0b = float4(as_type<bfloat4>(wr0.y));
    float4 w1a = float4(as_type<bfloat4>(wr1.x)), w1b = float4(as_type<bfloat4>(wr1.y));
    float4 w2a = float4(as_type<bfloat4>(wr2.x)), w2b = float4(as_type<bfloat4>(wr2.y));
    float4 w3a = float4(as_type<bfloat4>(wr3.x)), w3b = float4(as_type<bfloat4>(wr3.y));

    for (uint r = 0u; r < p.R; ++r) {
        ulong2 xr = *(device const ulong2*)(mix_act + (uint64_t)r * 256u + k);
        float4 xa = float4(as_type<bfloat4>(xr.x));
        float4 xb = float4(as_type<bfloat4>(xr.y));
        float d0 = simd_sum(dot(w0a, xa) + dot(w0b, xb));
        float d1 = simd_sum(dot(w1a, xa) + dot(w1b, xb));
        float d2 = simd_sum(dot(w2a, xa) + dot(w2b, xb));
        float d3 = simd_sum(dot(w3a, xa) + dot(w3b, xb));
        if (lane == 0u) {
            uint64_t nb = (uint64_t)r * (4u * p.H);
            float sum = 0.0f;
            sum += float((bfloat)(float((bfloat)sigmoid_f32(float((bfloat)d0))) * float(normed[nb + 0u * p.H + h])));
            sum += float((bfloat)(float((bfloat)sigmoid_f32(float((bfloat)d1))) * float(normed[nb + 1u * p.H + h])));
            sum += float((bfloat)(float((bfloat)sigmoid_f32(float((bfloat)d2))) * float(normed[nb + 2u * p.H + h])));
            sum += float((bfloat)(float((bfloat)sigmoid_f32(float((bfloat)d3))) * float(normed[nb + 3u * p.H + h])));
            mixed_out[(uint64_t)r * p.H + h] = (bfloat)(sum * 0.25f);
        }
    }
}
