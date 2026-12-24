#include "common.metal"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace mpp::tensor_ops;

// ============================================================================
// kernels_prefill.metal — Metal 4.1 NAX BF16 GEMM (120.8 TFLOPS) & Prefill Ops
// ============================================================================

struct GemmNaxParams {
    int32_t M;
    int32_t N;
    int32_t K;
    uint32_t flags;
};

// 1. gemm_bf16_nax: C[M, N] = A[M, K] @ B[N, K]^T (64x64 NAX BF16xBF16->FP32->BF16)
// Dispatch: grid = (ceil(N/64), ceil(M/64), 1), tg = (128, 1, 1)
kernel void gemm_bf16_nax(
    device bfloat* A          [[buffer(0)]],
    device bfloat* B          [[buffer(1)]],
    device bfloat* C          [[buffer(2)]],
    constant GemmNaxParams& p [[buffer(3)]],
    uint2 tgid                [[threadgroup_position_in_grid]]
) {
    int32_t m0 = (int32_t)(tgid.y * 64u);
    uint num_n = (uint)((p.N + 63) >> 6);
    int32_t n0 = (int32_t)(stripe_tile_id(tgid.x, num_n) * 64u);
    if (m0 >= p.M || n0 >= p.N) return;

    constexpr auto desc = matmul2d_descriptor(
        64, 64, static_cast<int>(dynamic_extent),
        false, true, false
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(p.K, p.M));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(p.K, p.N));
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);

    auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }
    op.run(mA, mB, cT);

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0];
            int32_t row = m0 + (int32_t)idx[1];
            if (row < p.M && col < p.N) {
                C[(uint64_t)row * (uint64_t)p.N + (uint64_t)col] = (bfloat)cT[i];
            }
        }
    }
}

// 1B. Move 37 R3: 8-SG BM=128, BN=64 NAX BF16 GEMM (2x fewer weight reads for M >= 256!)
// Dispatch: grid = (ceil(N/64), ceil(M/128), 1), tg = (256, 1, 1)
kernel void gemm_bf16_nax_m128(
    device bfloat* A          [[buffer(0)]],
    device bfloat* B          [[buffer(1)]],
    device bfloat* C          [[buffer(2)]],
    constant GemmNaxParams& p [[buffer(3)]],
    uint2 tgid                [[threadgroup_position_in_grid]]
) {
    int32_t m0 = (int32_t)(tgid.y * 128u);
    uint num_n = (uint)((p.N + 63) >> 6);
    int32_t n0 = (int32_t)(stripe_tile_id(tgid.x, num_n) * 64u);
    if (m0 >= p.M || n0 >= p.N) return;

    constexpr auto desc = matmul2d_descriptor(
        128, 64, static_cast<int>(dynamic_extent),
        false, true, false
    );
    matmul2d<desc, execution_simdgroups<8>> op;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(p.K, p.M));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(p.K, p.N));
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);

    auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }
    op.run(mA, mB, cT);

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0];
            int32_t row = m0 + (int32_t)idx[1];
            if (row < p.M && col < p.N) {
                C[(uint64_t)row * (uint64_t)p.N + (uint64_t)col] = (bfloat)cT[i];
            }
        }
    }
}

// 1B-2. Move 37 R4 A/B: 8-SG BM=64, BN=128 & BM=128, BN=128 NAX BF16 GEMM (2x/4x fewer reads!)
// Dispatch: grid = (ceil(N/128), ceil(M/64), 1), tg = (256, 1, 1)
kernel void gemm_bf16_nax_64x128(
    device bfloat* A          [[buffer(0)]],
    device bfloat* B          [[buffer(1)]],
    device bfloat* C          [[buffer(2)]],
    constant GemmNaxParams& p [[buffer(3)]],
    uint2 tgid                [[threadgroup_position_in_grid]]
) {
    int32_t m0 = (int32_t)(tgid.y * 64u);
    uint num_n = (uint)((p.N + 127) >> 7);
    int32_t n0 = (int32_t)(stripe_tile_id(tgid.x, num_n) * 128u);
    if (m0 >= p.M || n0 >= p.N) return;

    constexpr auto desc = matmul2d_descriptor(
        64, 128, static_cast<int>(dynamic_extent),
        false, true, false
    );
    matmul2d<desc, execution_simdgroups<8>> op;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(p.K, p.M));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(p.K, p.N));
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);

    auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }
    op.run(mA, mB, cT);

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0];
            int32_t row = m0 + (int32_t)idx[1];
            if (row < p.M && col < p.N) {
                C[(uint64_t)row * (uint64_t)p.N + (uint64_t)col] = (bfloat)cT[i];
            }
        }
    }
}

// Dispatch: grid = (ceil(N/128), ceil(M/128), 1), tg = (256, 1, 1)
kernel void gemm_bf16_nax_128x128(
    device bfloat* A          [[buffer(0)]],
    device bfloat* B          [[buffer(1)]],
    device bfloat* C          [[buffer(2)]],
    constant GemmNaxParams& p [[buffer(3)]],
    uint2 tgid                [[threadgroup_position_in_grid]]
) {
    int32_t m0 = (int32_t)(tgid.y * 128u);
    uint num_n = (uint)((p.N + 127) >> 7);
    int32_t n0 = (int32_t)(stripe_tile_id(tgid.x, num_n) * 128u);
    if (m0 >= p.M || n0 >= p.N) return;

    constexpr auto desc = matmul2d_descriptor(
        128, 128, static_cast<int>(dynamic_extent),
        false, true, false
    );
    matmul2d<desc, execution_simdgroups<8>> op;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(p.K, p.M));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(p.K, p.N));
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);

    auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }
    op.run(mA, mB, cT);

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0];
            int32_t row = m0 + (int32_t)idx[1];
            if (row < p.M && col < p.N) {
                C[(uint64_t)row * (uint64_t)p.N + (uint64_t)col] = (bfloat)cT[i];
            }
        }
    }
}

// 1C. Move 37 R3: Small-M BM=16, BN=32 4-SG NAX BF16 GEMM (for R=6..16 verify & c4 batching!)
// Dispatch: grid = (ceil(N/32), 1, 1), tg = (128, 1, 1)
kernel void gemm_bf16_nax_m16n32(
    device bfloat* A          [[buffer(0)]],
    device bfloat* B          [[buffer(1)]],
    device bfloat* C          [[buffer(2)]],
    constant GemmNaxParams& p [[buffer(3)]],
    uint tgid                 [[threadgroup_position_in_grid]]
) {
    uint num_n = (uint)((p.N + 31) >> 5);
    if (tgid >= num_n) return;
    int32_t n0 = (int32_t)(stripe_tile_id(tgid, num_n) * 32u);
    if (n0 >= p.N) return;

    constexpr auto desc = matmul2d_descriptor(
        16, 32, static_cast<int>(dynamic_extent),
        false, true, false
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(p.K, p.M));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(p.K, p.N));
    auto mB = tB.slice(0, n0);

    auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(mB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }
    op.run(tA, mB, cT);

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0];
            int32_t row = (int32_t)idx[1];
            if (row < p.M && col < p.N) {
                C[(uint64_t)row * (uint64_t)p.N + (uint64_t)col] = (bfloat)cT[i];
            }
        }
    }
}

// 2. Move 37 R4 Fused HC Prefill NAX Kernels (100% bit-exact, eliminates 10.8+ GB DRAM + 162 barriers!)
struct HCDownNaxParams {
    int32_t M;        // R
    int32_t K;        // 8192
    uint32_t lowrank; // 256
    uint32_t has_inj; // 0 or 1
};

// Dispatch: grid = (ceil(o_tot/64)=5, ceil(R/64), 1), tg = (128, 1, 1)
kernel void hc_down_act_nax(
    device bfloat* normed            [[buffer(0)]], // [R, 8192]
    device bfloat* w_down_inj        [[buffer(1)]], // [o_tot, 8192]
    device bfloat* mix_act           [[buffer(2)]], // [R, 256]
    device bfloat* inj_out           [[buffer(3)]], // [R, 4]
    constant HCDownNaxParams& p      [[buffer(4)]],
    uint2 tgid                       [[threadgroup_position_in_grid]]
) {
    int32_t o_tot = (int32_t)(p.lowrank + (p.has_inj ? 4u : 0u));
    int32_t m0 = (int32_t)(tgid.y * 64u);
    int32_t n0 = (int32_t)(tgid.x * 64u);
    if (m0 >= p.M || n0 >= o_tot) return;

    constexpr auto desc = matmul2d_descriptor(
        64, 64, static_cast<int>(dynamic_extent),
        false, true, false
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(normed, dextents<int32_t, 2>(p.K, p.M));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(w_down_inj, dextents<int32_t, 2>(p.K, o_tot));
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);

    auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }
    op.run(mA, mB, cT);

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0];
            int32_t row = m0 + (int32_t)idx[1];
            if (row < p.M && col < o_tot) {
                float v = float((bfloat)cT[i]);
                if (col < (int32_t)p.lowrank) {
                    mix_act[(uint64_t)row * p.lowrank + (uint)col] = (bfloat)silu_f32(v * 0.25f);
                } else {
                    inj_out[(uint64_t)row * 4u + (uint)(col - (int32_t)p.lowrank)] = (bfloat)(2.0f * sigmoid_f32(v * 0.25f));
                }
            }
        }
    }
}

struct HCUpMixNaxParams {
    int32_t M; // R
    int32_t H; // 2048
    int32_t K; // 256
    uint32_t pad;
};

// Fused HC up_proj [8192, 256] + sigmoid + 4-stream mean mix -> mixed_out [R, 2048]!
// Reuses mix_act[64, 256] 4x across all 4 streams, eliminates 10.8 GB sc_hc_up_raw DRAM traffic!
// Dispatch: grid = (32, ceil(R/64), 1), tg = (128, 1, 1)
kernel void hc_up_mix_nax(
    device bfloat* mix_act           [[buffer(0)]], // [R, 256]
    device bfloat* w_up              [[buffer(1)]], // [8192, 256] = [4, 2048, 256]
    device const bfloat* normed      [[buffer(2)]], // [R, 8192]
    device bfloat* mixed_out         [[buffer(3)]], // [R, 2048]
    constant HCUpMixNaxParams& p     [[buffer(4)]],
    uint2 tgid                       [[threadgroup_position_in_grid]]
) {
    int32_t m0 = (int32_t)(tgid.y * 64u);
    uint num_n = (uint)((p.H + 63) >> 6);
    int32_t h0 = (int32_t)(stripe_tile_id(tgid.x, num_n) * 64u);
    if (m0 >= p.M || h0 >= p.H) return;

    constexpr auto desc = matmul2d_descriptor(
        64, 64, 256,
        false, true, false
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(mix_act, dextents<int32_t, 2>(256, p.M));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(w_up,    dextents<int32_t, 2>(256, p.H * 4));
    auto mA = tA.slice(0, m0);
    auto mB0 = tB.slice(0, h0);

    auto cT   = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB0), float>();
    auto cAcc = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cAcc.get_capacity(); ++i) {
        if (cAcc.is_valid_element(i)) cAcc[i] = 0.0f;
    }

    #pragma clang loop unroll(full)
    for (int32_t s = 0; s < 4; ++s) {
        auto mB = tB.slice(0, s * p.H + h0);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cT[i] = 0.0f;
        }
        op.run(mA, mB, cT);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                int32_t col = h0 + (int32_t)idx[0];
                int32_t row = m0 + (int32_t)idx[1];
                if (row < p.M && col < p.H) {
                    float u = float((bfloat)cT[i]);
                    float n = float(normed[((uint64_t)row * 4u + (uint)s) * (uint)p.H + (uint)col]);
                    float sg = float((bfloat)sigmoid_f32(u));
                    cAcc[i] += float((bfloat)(sg * n));
                }
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cAcc.get_capacity(); ++i) {
        if (cAcc.is_valid_element(i)) {
            auto idx = cAcc.get_multidimensional_index(i);
            int32_t col = h0 + (int32_t)idx[0];
            int32_t row = m0 + (int32_t)idx[1];
            if (row < p.M && col < p.H) {
                mixed_out[(uint64_t)row * (uint)p.H + (uint)col] = (bfloat)(cAcc[i] * 0.25f);
            }
        }
    }
}

// 2A-8sg. Move 37 R4 A/B: 8-SG Fused HC up_mix_nax (ZERO reg spill: 16+16=32 acc regs/thr!)
// Dispatch: grid = (32, ceil(R/64), 1), tg = (256, 1, 1)
kernel void hc_up_mix_nax_8sg(
    device bfloat* mix_act           [[buffer(0)]], // [R, 256]
    device bfloat* w_up              [[buffer(1)]], // [8192, 256] = [4, 2048, 256]
    device const bfloat* normed      [[buffer(2)]], // [R, 8192]
    device bfloat* mixed_out         [[buffer(3)]], // [R, 2048]
    constant HCUpMixNaxParams& p     [[buffer(4)]],
    uint2 tgid                       [[threadgroup_position_in_grid]]
) {
    int32_t m0 = (int32_t)(tgid.y * 64u);
    uint num_n = (uint)((p.H + 63) >> 6);
    int32_t h0 = (int32_t)(stripe_tile_id(tgid.x, num_n) * 64u);
    if (m0 >= p.M || h0 >= p.H) return;

    constexpr auto desc = matmul2d_descriptor(64, 64, 256, false, true, false);
    matmul2d<desc, execution_simdgroups<8>> op;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(mix_act, dextents<int32_t, 2>(256, p.M));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(w_up,    dextents<int32_t, 2>(256, p.H * 4));
    auto mA = tA.slice(0, m0);
    auto mB0 = tB.slice(0, h0);

    auto cT   = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB0), float>();
    auto cAcc = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cAcc.get_capacity(); ++i) {
        if (cAcc.is_valid_element(i)) cAcc[i] = 0.0f;
    }

    #pragma clang loop unroll(full)
    for (int32_t s = 0; s < 4; ++s) {
        auto mB = tB.slice(0, s * p.H + h0);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cT[i] = 0.0f;
        }
        op.run(mA, mB, cT);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                int32_t col = h0 + (int32_t)idx[0];
                int32_t row = m0 + (int32_t)idx[1];
                if (row < p.M && col < p.H) {
                    float u = float((bfloat)cT[i]);
                    float n = float(normed[((uint64_t)row * 4u + (uint)s) * (uint)p.H + (uint)col]);
                    float sg = float((bfloat)sigmoid_f32(u));
                    cAcc[i] += float((bfloat)(sg * n));
                }
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cAcc.get_capacity(); ++i) {
        if (cAcc.is_valid_element(i)) {
            auto idx = cAcc.get_multidimensional_index(i);
            int32_t col = h0 + (int32_t)idx[0];
            int32_t row = m0 + (int32_t)idx[1];
            if (row < p.M && col < p.H) {
                mixed_out[(uint64_t)row * (uint)p.H + (uint)col] = (bfloat)(cAcc[i] * 0.25f);
            }
        }
    }
}

// 2B. HC prefill elementwise epilogues (kept for compatibility)
struct HCPrefillActParams {
    uint32_t R;
    uint32_t lowrank;     // 256
    uint32_t has_inject;  // 0 or 1
};

kernel void hc_prefill_down_act(
    device const bfloat* down_inj     [[buffer(0)]], // [R, 260] (or 256)
    device bfloat* mix_act            [[buffer(1)]], // [R, 256]
    device bfloat* inj_out            [[buffer(2)]], // [R, 4]
    constant HCPrefillActParams& p    [[buffer(3)]],
    uint2 gid                         [[thread_position_in_grid]]
) {
    uint o = gid.x;
    uint r = gid.y;
    uint o_tot = p.lowrank + (p.has_inject ? 4u : 0u);
    if (r >= p.R || o >= o_tot) return;
    float v = float(down_inj[(uint64_t)r * o_tot + o]);
    if (o < p.lowrank) {
        mix_act[(uint64_t)r * p.lowrank + o] = (bfloat)silu_f32(v * 0.25f);
    } else {
        inj_out[(uint64_t)r * 4u + (o - p.lowrank)] = (bfloat)(2.0f * sigmoid_f32(v * 0.25f));
    }
}

struct HCPrefillMixParams {
    uint32_t R;
    uint32_t H; // 2048
};

kernel void hc_prefill_up_mix(
    device const bfloat* up_raw       [[buffer(0)]], // [R, 8192]
    device const bfloat* normed       [[buffer(1)]], // [R, 8192]
    device bfloat* mixed_out          [[buffer(2)]], // [R, 2048]
    constant HCPrefillMixParams& p    [[buffer(3)]],
    uint2 gid                         [[thread_position_in_grid]]
) {
    uint h4 = gid.x * 4u;
    uint r = gid.y;
    if (r >= p.R || h4 >= p.H) return;
    float4 acc = float4(0.0f);
    #pragma clang loop unroll(full)
    for (uint s = 0u; s < 4u; ++s) {
        uint64_t idx = ((uint64_t)r * 4u + s) * p.H + h4;
        float4 u = float4(*(device const bfloat4*)(up_raw + idx));
        float4 n = float4(*(device const bfloat4*)(normed + idx));
        float4 sg = float4(float((bfloat)sigmoid_f32(u.x)), float((bfloat)sigmoid_f32(u.y)),
                           float((bfloat)sigmoid_f32(u.z)), float((bfloat)sigmoid_f32(u.w)));
        acc += float4(float((bfloat)(sg.x * n.x)), float((bfloat)(sg.y * n.y)),
                      float((bfloat)(sg.z * n.z)), float((bfloat)(sg.w * n.w)));
    }
    acc *= 0.25f;
    *(device bfloat4*)(mixed_out + (uint64_t)r * p.H + h4) =
        bfloat4((bfloat)acc.x, (bfloat)acc.y, (bfloat)acc.z, (bfloat)acc.w);
}

// 3. FlashPrefill D=256 (Causal Multi-Query + Fused Sigmoid Gate Epilogue)
//    Each TG computes 1 query head & 4 query rows (4 simdgroups, 1 row per simdgroup, 32 lanes * 8 = 256 dims)!
// Dispatch: grid = (16, ceil(R/4), 1), tg = (128, 1, 1)
struct FlashPrefillParams {
    uint32_t R;
    uint32_t past_len;
    float scale; // 0.0625f
};

kernel void flash_prefill_d256_gate(
    device const bfloat* q_in         [[buffer(0)]], // [R, 16, 256]
    device const bfloat* k_cache      [[buffer(1)]], // [max_ctx, 2, 256]
    device const bfloat* v_cache      [[buffer(2)]], // [max_ctx, 2, 256]
    device const bfloat* gate_in      [[buffer(3)]], // [R, 16, 256]
    device bfloat* attn_out           [[buffer(4)]], // [R, 4096]
    constant FlashPrefillParams& p    [[buffer(5)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    uint hq = tgid.x;
    uint r = tgid.y * 4u + sg;
    if (hq >= 16u || r >= p.R) return;
    uint hkv = hq >> 3;
    uint kv_end = p.past_len + r + 1u;

    uint64_t q_off = ((uint64_t)r * 16u + hq) * 256u + lane * 8u;
    ulong2 qr = *(device const ulong2*)(q_in + q_off);
    float4 q0 = float4(as_type<bfloat4>(qr.x)) * p.scale;
    float4 q1 = float4(as_type<bfloat4>(qr.y)) * p.scale;

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f);

    for (uint t = 0u; t < kv_end; ++t) {
        uint64_t kv_off = ((uint64_t)t * 2u + hkv) * 256u + lane * 8u;
        ulong2 kr = *(device const ulong2*)(k_cache + kv_off);
        float4 k0 = float4(as_type<bfloat4>(kr.x));
        float4 k1 = float4(as_type<bfloat4>(kr.y));
        float score = simd_sum(dot(q0, k0) + dot(q1, k1));

        float m_new = max(m_i, score);
        float alpha = (m_i == -INFINITY) ? 0.0f : metal::precise::exp(m_i - m_new);
        float prob = metal::precise::exp(score - m_new);

        ulong2 vr = *(device const ulong2*)(v_cache + kv_off);
        o0 = o0 * alpha + float4(as_type<bfloat4>(vr.x)) * prob;
        o1 = o1 * alpha + float4(as_type<bfloat4>(vr.y)) * prob;
        l_i = l_i * alpha + prob;
        m_i = m_new;
    }

    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    o0 *= inv_l; o1 *= inv_l;

    ulong2 gr = *(device const ulong2*)(gate_in + q_off);
    float4 g0 = float4(as_type<bfloat4>(gr.x));
    float4 g1 = float4(as_type<bfloat4>(gr.y));
    float4 r0 = float4(
        float((bfloat)o0.x) * sigmoid_f32(g0.x),
        float((bfloat)o0.y) * sigmoid_f32(g0.y),
        float((bfloat)o0.z) * sigmoid_f32(g0.z),
        float((bfloat)o0.w) * sigmoid_f32(g0.w)
    );
    float4 r1 = float4(
        float((bfloat)o1.x) * sigmoid_f32(g1.x),
        float((bfloat)o1.y) * sigmoid_f32(g1.y),
        float((bfloat)o1.z) * sigmoid_f32(g1.z),
        float((bfloat)o1.w) * sigmoid_f32(g1.w)
    );
    *(device bfloat4*)(attn_out + q_off)      = bfloat4((bfloat)r0.x, (bfloat)r0.y, (bfloat)r0.z, (bfloat)r0.w);
    *(device bfloat4*)(attn_out + q_off + 4u) = bfloat4((bfloat)r1.x, (bfloat)r1.y, (bfloat)r1.z, (bfloat)r1.w);
}

// 3B. Move 37 R4: Zero-Spill 8-SG BQ=32 BK=128 2-Barrier fast::exp2 Direct-Device NAX FlashPrefill D=256!
//     - BQ=32 (4 query tokens x 8 Q heads = 32 Q rows -> HALF acc regs on cO0/cO1 = ZERO register spill!)
//     - BK=128 (2x fewer KV blocks, 2x NAX K-dim on PV!)
//     - ONLY 2 barriers per 128 keys (3x fewer barriers/key vs R3's 3 barriers/64 keys!)
//     - fast::exp2 + 8 threads/row online softmax (16 cols/thr)
// Dispatch: grid = (2, ceil(R/4), 1), tg = (256, 1, 1)
kernel void flash_prefill_d256_nax(
    device bfloat* q_in               [[buffer(0)]], // [2, R * 8, 256]
    device const bfloat* k_cache      [[buffer(1)]], // [max_ctx, 2, 256]
    device const bfloat* v_cache      [[buffer(2)]], // [max_ctx, 2, 256]
    device const bfloat* gate_in      [[buffer(3)]], // [R, 16, 256]
    device bfloat* attn_out           [[buffer(4)]], // [R, 4096]
    constant FlashPrefillParams& p    [[buffer(5)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]]
) {
    uint hkv = tgid.x;       // 0 or 1
    uint r0  = tgid.y * 4u;  // 4 query tokens (= 32 Q vectors) per TG!
    if (hkv >= 2u || r0 >= p.R) return;
    uint rc = min(4u, p.R - r0);
    uint q_rows = rc * 8u;   // <= 32
    uint max_kv_end = p.past_len + r0 + rc;
    constexpr float LOG2E = 1.4426950408889634f;
    float scale_log2 = p.scale * LOG2E;

    threadgroup float  sm_s[32 * 128];    // 16 KB: [32, 128] scores
    threadgroup bfloat sm_p[32 * 128];    //  8 KB: [32, 128] probs (separate -> 2 barriers total!)
    threadgroup float  sm_m[32];
    threadgroup float  sm_l[32];
    threadgroup float  sm_alpha[32];
    threadgroup uint   sm_any_rescale;

    if (tid < 32u) { sm_m[tid] = -INFINITY; sm_l[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // QK: [32, 256] @ [128, 256]^T -> [32, 128]
    constexpr auto qk_desc = matmul2d_descriptor(32, 128, 256, false, true, false);
    matmul2d<qk_desc, execution_simdgroups<8>> op_qk;
    // PV: [32, 128] @ [128, 128] -> [32, 128] (2 chunks covering D=256!)
    constexpr auto pv_desc = matmul2d_descriptor(32, 128, 128, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroups<8>> op_pv;

    device bfloat* q_base = q_in + ((uint64_t)hkv * p.R + r0) * 8ull * 256ull;
    auto tQ     = tensor<device bfloat,      dextents<int32_t, 2>, tensor_inline>(q_base, dextents<int32_t, 2>(256, (int32_t)q_rows));
    auto tK_all = tensor<device bfloat,      dextents<int32_t, 2>, tensor_inline>((device bfloat*)k_cache, dextents<int32_t, 2>(512, (int32_t)max_kv_end));
    auto tV_all = tensor<device bfloat,      dextents<int32_t, 2>, tensor_inline>((device bfloat*)v_cache, dextents<int32_t, 2>(512, (int32_t)max_kv_end));
    auto tP     = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(sm_p,   dextents<int32_t, 2>(128, 32));

    auto mV0_init = tV_all.slice<128, 128>((int32_t)(hkv * 256u), 0);
    auto cO0 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(mV0_init), float>();
    auto cO1 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(mV0_init), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
        if (cO0.is_valid_element(i)) { cO0[i] = 0.0f; cO1[i] = 0.0f; }
    }

    uint qr = tid >> 3;             // 0..31 (8 threads per row!)
    uint col0 = (tid & 7u) * 16u;   // 0, 16, ..., 112
    uint ro = qr >> 3;
    uint causal_lim = p.past_len + r0 + ro + 1u;

    for (uint t_base = 0u; t_base < max_kv_end; t_base += 128u) {
        if (tid == 0u) sm_any_rescale = 0u;
        // 1. Direct-device NAX Q[32, 256] @ K[128, 256]^T -> sm_s[32, 128]
        //    (does NOT touch sm_p, so Barrier #1 below synchronizes both prev PV and cur QK!)
        auto mK = tK_all.slice<256, 128>((int32_t)(hkv * 256u), (int32_t)t_base);
        auto cS = op_qk.get_destination_cooperative_tensor<decltype(tQ), decltype(mK), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) cS[i] = 0.0f;
        }
        op_qk.run(tQ, mK, cS);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                auto idx = cS.get_multidimensional_index(i);
                sm_s[(uint)idx[1] * 128u + (uint)idx[0]] = cS[i] * scale_log2;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier #1: sm_s ready & prev PV done with sm_p!

        // 2. Online causal softmax over 128 keys (8 threads/row x 16 cols/thread -> sm_p[32, 128])
        {
            bool full_unmasked = (t_base + 128u <= p.past_len + r0 + 1u) && (qr < q_rows);
            float vals[16];
            float m_loc = -INFINITY;
            if (full_unmasked) {
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 16u; ++j) {
                    float s = sm_s[qr * 128u + col0 + j];
                    vals[j] = s;
                    m_loc = max(m_loc, s);
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 16u; ++j) {
                    float s = (t_base + col0 + j < causal_lim && qr < q_rows) ? sm_s[qr * 128u + col0 + j] : -INFINITY;
                    vals[j] = s;
                    m_loc = max(m_loc, s);
                }
            }
            float m_blk = max(m_loc, simd_shuffle_xor(m_loc, 1));
            m_blk = max(m_blk, simd_shuffle_xor(m_blk, 2));
            m_blk = max(m_blk, simd_shuffle_xor(m_blk, 4));
            float m_old = sm_m[qr];
            float m_new = max(m_old, m_blk);
            float alpha = (m_old == -INFINITY) ? 0.0f : ((m_new == m_old) ? 1.0f : metal::fast::exp2(m_old - m_new));
            float l_loc = 0.0f;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 16u; ++j) {
                float s = vals[j];
                float pr = (s == -INFINITY) ? 0.0f : metal::fast::exp2(s - m_new);
                sm_p[qr * 128u + col0 + j] = (bfloat)pr;
                l_loc += pr;
            }
            float l_blk = l_loc + simd_shuffle_xor(l_loc, 1);
            l_blk += simd_shuffle_xor(l_blk, 2);
            l_blk += simd_shuffle_xor(l_blk, 4);
            if ((tid & 7u) == 0u) {
                sm_m[qr] = m_new;
                sm_l[qr] = sm_l[qr] * alpha + l_blk;
                sm_alpha[qr] = alpha;
                if (alpha != 1.0f && t_base > 0u) sm_any_rescale = 1u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier #2: sm_p & sm_alpha ready & sm_s free!

        if (sm_any_rescale != 0u) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
                if (cO0.is_valid_element(i)) {
                    auto idx = cO0.get_multidimensional_index(i);
                    float a = sm_alpha[(uint)idx[1]];
                    cO0[i] *= a; cO1[i] *= a;
                }
            }
        }

        // 3. Direct-device NAX P[32, 128] @ V[128, 256] -> 2x 32x128x128 ops!
        auto mV0 = tV_all.slice<128, 128>((int32_t)(hkv * 256u),        (int32_t)t_base);
        auto mV1 = tV_all.slice<128, 128>((int32_t)(hkv * 256u + 128u), (int32_t)t_base);
        op_pv.run(tP, mV0, cO0);
        op_pv.run(tP, mV1, cO1);
    }

    // 4. Epilogue: normalize by 1/l[qr], multiply sigmoid(gate), write attn_out!
    auto store_chunk = [&](auto& cO, uint col_base) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
            if (cO.is_valid_element(i)) {
                auto idx = cO.get_multidimensional_index(i);
                uint qrow = (uint)idx[1];
                uint ro_i = qrow >> 3;
                if (ro_i < rc) {
                    uint hq = hkv * 8u + (qrow & 7u);
                    uint col = col_base + (uint)idx[0];
                    float inv_l = (sm_l[qrow] > 0.0f) ? (1.0f / sm_l[qrow]) : 0.0f;
                    float o_val = float((bfloat)(cO[i] * inv_l));
                    uint64_t o_idx = ((uint64_t)(r0 + ro_i) * 16u + hq) * 256u + col;
                    float g_val = float(gate_in[o_idx]);
                    attn_out[o_idx] = (bfloat)(o_val * sigmoid_f32(g_val));
                }
            }
        }
    };
    store_chunk(cO0, 0u);
    store_chunk(cO1, 128u);
}

// 3B-alt. Move 37 R4 A/B: BQ=64 BK=64 8-SG 2-Barrier fast::exp2 Direct-Device NAX FlashPrefill D=256!
//         (Half the KV DRAM traffic of BQ=32, removes R3's redundant 3rd barrier, uses fast::exp2!)
// Dispatch: grid = (2, ceil(R/8), 1), tg = (256, 1, 1)
kernel void flash_prefill_d256_nax_bq64(
    device bfloat* q_in               [[buffer(0)]],
    device const bfloat* k_cache      [[buffer(1)]],
    device const bfloat* v_cache      [[buffer(2)]],
    device const bfloat* gate_in      [[buffer(3)]],
    device bfloat* attn_out           [[buffer(4)]],
    constant FlashPrefillParams& p    [[buffer(5)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]]
) {
    uint hkv = tgid.x;
    uint r0  = tgid.y * 8u;
    if (hkv >= 2u || r0 >= p.R) return;
    uint rc = min(8u, p.R - r0);
    uint q_rows = rc * 8u;
    uint max_kv_end = p.past_len + r0 + rc;
    constexpr float LOG2E = 1.4426950408889634f;
    float scale_log2 = p.scale * LOG2E;

    threadgroup float  sm_s[64 * 64];
    threadgroup bfloat sm_p[64 * 64];
    threadgroup float  sm_m[64];
    threadgroup float  sm_l[64];
    threadgroup float  sm_alpha[64];
    threadgroup uint   sm_any_rescale;

    if (tid < 64u) { sm_m[tid] = -INFINITY; sm_l[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto qk_desc = matmul2d_descriptor(64, 64, 256, false, true, false);
    matmul2d<qk_desc, execution_simdgroups<8>> op_qk;
    constexpr auto pv_desc = matmul2d_descriptor(64, 128, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroups<8>> op_pv;

    device bfloat* q_base = q_in + ((uint64_t)hkv * p.R + r0) * 8ull * 256ull;
    auto tQ     = tensor<device bfloat,      dextents<int32_t, 2>, tensor_inline>(q_base, dextents<int32_t, 2>(256, (int32_t)q_rows));
    auto tK_all = tensor<device bfloat,      dextents<int32_t, 2>, tensor_inline>((device bfloat*)k_cache, dextents<int32_t, 2>(512, (int32_t)max_kv_end));
    auto tV_all = tensor<device bfloat,      dextents<int32_t, 2>, tensor_inline>((device bfloat*)v_cache, dextents<int32_t, 2>(512, (int32_t)max_kv_end));
    auto tP     = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(sm_p,   dextents<int32_t, 2>(64,  64));

    auto mV0_init = tV_all.slice<128, 64>((int32_t)(hkv * 256u), 0);
    auto cO0 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(mV0_init), float>();
    auto cO1 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(mV0_init), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
        if (cO0.is_valid_element(i)) { cO0[i] = 0.0f; cO1[i] = 0.0f; }
    }

    uint qr = tid >> 2;
    uint col0 = (tid & 3u) * 16u;
    uint ro = qr >> 3;
    uint causal_lim = p.past_len + r0 + ro + 1u;

    for (uint t_base = 0u; t_base < max_kv_end; t_base += 64u) {
        if (tid == 0u) sm_any_rescale = 0u;
        auto mK = tK_all.slice<256, 64>((int32_t)(hkv * 256u), (int32_t)t_base);
        auto cS = op_qk.get_destination_cooperative_tensor<decltype(tQ), decltype(mK), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) cS[i] = 0.0f;
        }
        op_qk.run(tQ, mK, cS);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                auto idx = cS.get_multidimensional_index(i);
                sm_s[(uint)idx[1] * 64u + (uint)idx[0]] = cS[i] * scale_log2;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier #1

        {
            bool full_unmasked = (t_base + 64u <= p.past_len + r0 + 1u) && (qr < q_rows);
            float vals[16];
            float m_loc = -INFINITY;
            if (full_unmasked) {
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 16u; ++j) {
                    float s = sm_s[qr * 64u + col0 + j];
                    vals[j] = s;
                    m_loc = max(m_loc, s);
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 16u; ++j) {
                    float s = (t_base + col0 + j < causal_lim && qr < q_rows) ? sm_s[qr * 64u + col0 + j] : -INFINITY;
                    vals[j] = s;
                    m_loc = max(m_loc, s);
                }
            }
            float m_blk = max(m_loc, simd_shuffle_xor(m_loc, 1));
            m_blk = max(m_blk, simd_shuffle_xor(m_blk, 2));
            float m_old = sm_m[qr];
            float m_new = max(m_old, m_blk);
            float alpha = (m_old == -INFINITY) ? 0.0f : ((m_new == m_old) ? 1.0f : metal::fast::exp2(m_old - m_new));
            float l_loc = 0.0f;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 16u; ++j) {
                float s = vals[j];
                float pr = (s == -INFINITY) ? 0.0f : metal::fast::exp2(s - m_new);
                sm_p[qr * 64u + col0 + j] = (bfloat)pr;
                l_loc += pr;
            }
            float l_blk = l_loc + simd_shuffle_xor(l_loc, 1);
            l_blk += simd_shuffle_xor(l_blk, 2);
            if ((tid & 3u) == 0u) {
                sm_m[qr] = m_new;
                sm_l[qr] = sm_l[qr] * alpha + l_blk;
                sm_alpha[qr] = alpha;
                if (alpha != 1.0f && t_base > 0u) sm_any_rescale = 1u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier #2

        if (sm_any_rescale != 0u) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
                if (cO0.is_valid_element(i)) {
                    auto idx = cO0.get_multidimensional_index(i);
                    float a = sm_alpha[(uint)idx[1]];
                    cO0[i] *= a; cO1[i] *= a;
                }
            }
        }

        auto mV0 = tV_all.slice<128, 64>((int32_t)(hkv * 256u),        (int32_t)t_base);
        auto mV1 = tV_all.slice<128, 64>((int32_t)(hkv * 256u + 128u), (int32_t)t_base);
        op_pv.run(tP, mV0, cO0);
        op_pv.run(tP, mV1, cO1);
    }

    auto store_chunk = [&](auto& cO, uint col_base) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
            if (cO.is_valid_element(i)) {
                auto idx = cO.get_multidimensional_index(i);
                uint qrow = (uint)idx[1];
                uint ro_i = qrow >> 3;
                if (ro_i < rc) {
                    uint hq = hkv * 8u + (qrow & 7u);
                    uint col = col_base + (uint)idx[0];
                    float inv_l = (sm_l[qrow] > 0.0f) ? (1.0f / sm_l[qrow]) : 0.0f;
                    float o_val = float((bfloat)(cO[i] * inv_l));
                    uint64_t o_idx = ((uint64_t)(r0 + ro_i) * 16u + hq) * 256u + col;
                    float g_val = float(gate_in[o_idx]);
                    attn_out[o_idx] = (bfloat)(o_val * sigmoid_f32(g_val));
                }
            }
        }
    };
    store_chunk(cO0, 0u);
    store_chunk(cO1, 128u);
}

// 3C. Move 37 R4: Zero-Spill 8-SG BQ=32 BK=128 2-Barrier fast::exp2 Split-KV NAX FlashPrefill for Warm Prefix Tails!
struct FlashPrefillSplitKVParams {
    uint32_t R;
    uint32_t past_len;
    uint32_t num_splits;
    float scale;
};

// Dispatch: grid = (2, ceil(R/4), num_splits), tg = (256, 1, 1)
kernel void flash_prefill_d256_nax_splitkv(
    device bfloat* q_in                   [[buffer(0)]], // [2, R * 8, 256]
    device const bfloat* k_cache          [[buffer(1)]], // [max_ctx, 2, 256]
    device const bfloat* v_cache          [[buffer(2)]], // [max_ctx, 2, 256]
    device float* part_o                  [[buffer(3)]], // [R, 16, num_splits, 256]
    device float* part_m                  [[buffer(4)]], // [R, 16, num_splits]
    device float* part_l                  [[buffer(5)]], // [R, 16, num_splits]
    constant FlashPrefillSplitKVParams& p [[buffer(6)]],
    uint3 tgid                            [[threadgroup_position_in_grid]],
    uint tid                              [[thread_index_in_threadgroup]]
) {
    uint hkv = tgid.x;
    uint r0  = tgid.y * 4u;
    uint sp  = tgid.z;
    if (hkv >= 2u || r0 >= p.R || sp >= p.num_splits) return;
    uint rc = min(4u, p.R - r0);
    uint q_rows = rc * 8u;
    uint max_kv_end = p.past_len + r0 + rc;
    uint num_blks = (max_kv_end + 127u) >> 7;
    uint blks_per_sp = (num_blks + p.num_splits - 1u) / p.num_splits;
    uint b0 = sp * blks_per_sp;
    uint b1 = min(b0 + blks_per_sp, num_blks);
    uint t_start = b0 * 128u;
    uint t_end = min(b1 * 128u, max_kv_end);

    constexpr float LOG2E = 1.4426950408889634f;
    float scale_log2 = p.scale * LOG2E;

    threadgroup float  sm_s[32 * 128];
    threadgroup bfloat sm_p[32 * 128];
    threadgroup float  sm_m[32];
    threadgroup float  sm_l[32];
    threadgroup float  sm_alpha[32];
    threadgroup uint   sm_any_rescale;

    if (tid < 32u) { sm_m[tid] = -INFINITY; sm_l[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto qk_desc = matmul2d_descriptor(32, 128, 256, false, true, false);
    matmul2d<qk_desc, execution_simdgroups<8>> op_qk;
    constexpr auto pv_desc = matmul2d_descriptor(32, 128, 128, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroups<8>> op_pv;

    device bfloat* q_base = q_in + ((uint64_t)hkv * p.R + r0) * 8ull * 256ull;
    auto tQ     = tensor<device bfloat,      dextents<int32_t, 2>, tensor_inline>(q_base, dextents<int32_t, 2>(256, (int32_t)q_rows));
    auto tK_all = tensor<device bfloat,      dextents<int32_t, 2>, tensor_inline>((device bfloat*)k_cache, dextents<int32_t, 2>(512, (int32_t)max_kv_end));
    auto tV_all = tensor<device bfloat,      dextents<int32_t, 2>, tensor_inline>((device bfloat*)v_cache, dextents<int32_t, 2>(512, (int32_t)max_kv_end));
    auto tP     = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(sm_p,   dextents<int32_t, 2>(128, 32));

    auto mV0_init = tV_all.slice<128, 128>((int32_t)(hkv * 256u), 0);
    auto cO0 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(mV0_init), float>();
    auto cO1 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(mV0_init), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
        if (cO0.is_valid_element(i)) { cO0[i] = 0.0f; cO1[i] = 0.0f; }
    }

    uint qr = tid >> 3;
    uint col0 = (tid & 7u) * 16u;
    uint ro = qr >> 3;
    uint causal_lim = p.past_len + r0 + ro + 1u;

    for (uint t_base = t_start; t_base < t_end; t_base += 128u) {
        if (tid == 0u) sm_any_rescale = 0u;
        auto mK = tK_all.slice<256, 128>((int32_t)(hkv * 256u), (int32_t)t_base);
        auto cS = op_qk.get_destination_cooperative_tensor<decltype(tQ), decltype(mK), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) cS[i] = 0.0f;
        }
        op_qk.run(tQ, mK, cS);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                auto idx = cS.get_multidimensional_index(i);
                sm_s[(uint)idx[1] * 128u + (uint)idx[0]] = cS[i] * scale_log2;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            bool full_unmasked = (t_base + 128u <= p.past_len + r0 + 1u) && (qr < q_rows);
            float vals[16];
            float m_loc = -INFINITY;
            if (full_unmasked) {
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 16u; ++j) {
                    float s = sm_s[qr * 128u + col0 + j];
                    vals[j] = s;
                    m_loc = max(m_loc, s);
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 16u; ++j) {
                    float s = (t_base + col0 + j < causal_lim && qr < q_rows) ? sm_s[qr * 128u + col0 + j] : -INFINITY;
                    vals[j] = s;
                    m_loc = max(m_loc, s);
                }
            }
            float m_blk = max(m_loc, simd_shuffle_xor(m_loc, 1));
            m_blk = max(m_blk, simd_shuffle_xor(m_blk, 2));
            m_blk = max(m_blk, simd_shuffle_xor(m_blk, 4));
            float m_old = sm_m[qr];
            float m_new = max(m_old, m_blk);
            float alpha = (m_old == -INFINITY) ? 0.0f : ((m_new == m_old) ? 1.0f : metal::fast::exp2(m_old - m_new));
            float l_loc = 0.0f;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 16u; ++j) {
                float s = vals[j];
                float pr = (s == -INFINITY) ? 0.0f : metal::fast::exp2(s - m_new);
                sm_p[qr * 128u + col0 + j] = (bfloat)pr;
                l_loc += pr;
            }
            float l_blk = l_loc + simd_shuffle_xor(l_loc, 1);
            l_blk += simd_shuffle_xor(l_blk, 2);
            l_blk += simd_shuffle_xor(l_blk, 4);
            if ((tid & 7u) == 0u) {
                sm_m[qr] = m_new;
                sm_l[qr] = sm_l[qr] * alpha + l_blk;
                sm_alpha[qr] = alpha;
                if (alpha != 1.0f && t_base > t_start) sm_any_rescale = 1u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sm_any_rescale != 0u) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
                if (cO0.is_valid_element(i)) {
                    auto idx = cO0.get_multidimensional_index(i);
                    float a = sm_alpha[(uint)idx[1]];
                    cO0[i] *= a; cO1[i] *= a;
                }
            }
        }

        auto mV0 = tV_all.slice<128, 128>((int32_t)(hkv * 256u),        (int32_t)t_base);
        auto mV1 = tV_all.slice<128, 128>((int32_t)(hkv * 256u + 128u), (int32_t)t_base);
        op_pv.run(tP, mV0, cO0);
        op_pv.run(tP, mV1, cO1);
    }

    auto store_part = [&](auto& cO, uint col_base) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
            if (cO.is_valid_element(i)) {
                auto idx = cO.get_multidimensional_index(i);
                uint qrow = (uint)idx[1];
                uint ro_i = qrow >> 3;
                if (ro_i < rc) {
                    uint hq = hkv * 8u + (qrow & 7u);
                    uint col = col_base + (uint)idx[0];
                    uint64_t o_idx = (((uint64_t)(r0 + ro_i) * 16u + hq) * p.num_splits + sp) * 256u + col;
                    part_o[o_idx] = cO[i];
                }
            }
        }
    };
    store_part(cO0, 0u);
    store_part(cO1, 128u);
    if (tid < q_rows) {
        uint ro_i = tid >> 3;
        uint hq = hkv * 8u + (tid & 7u);
        uint64_t ml_idx = ((uint64_t)(r0 + ro_i) * 16u + hq) * p.num_splits + sp;
        part_m[ml_idx] = sm_m[tid];
        part_l[ml_idx] = sm_l[tid];
    }
}

// Dispatch: grid = (16, R, 1), tg = (256, 1, 1)
kernel void flash_prefill_splitkv_reduce(
    device const float* part_o            [[buffer(0)]], // [R, 16, num_splits, 256]
    device const float* part_m            [[buffer(1)]], // [R, 16, num_splits]
    device const float* part_l            [[buffer(2)]], // [R, 16, num_splits]
    device const bfloat* gate_in          [[buffer(3)]], // [R, 16, 256]
    device bfloat* attn_out               [[buffer(4)]], // [R, 4096]
    constant FlashPrefillSplitKVParams& p [[buffer(5)]],
    uint2 tgid                            [[threadgroup_position_in_grid]],
    uint tid                              [[thread_index_in_threadgroup]]
) {
    uint hq = tgid.x;
    uint r  = tgid.y;
    if (hq >= 16u || r >= p.R || tid >= 256u) return;

    uint64_t ml_base = ((uint64_t)r * 16u + hq) * p.num_splits;
    float m_max = -INFINITY;
    for (uint sp = 0u; sp < p.num_splits; ++sp) {
        m_max = max(m_max, part_m[ml_base + sp]);
    }
    float l_tot = 0.0f;
    float o_tot = 0.0f;
    for (uint sp = 0u; sp < p.num_splits; ++sp) {
        float ms = part_m[ml_base + sp];
        if (ms > -INFINITY) {
            float w = metal::exp2(ms - m_max);
            l_tot += w * part_l[ml_base + sp];
            o_tot += w * part_o[(ml_base + sp) * 256u + tid];
        }
    }
    float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    float o_val = float((bfloat)(o_tot * inv_l));
    uint64_t o_idx = ((uint64_t)r * 16u + hq) * 256u + tid;
    attn_out[o_idx] = (bfloat)(o_val * sigmoid_f32(float(gate_in[o_idx])));
}

// ============================================================================
// 4. Grouped Metal 4.1 NAX MoE Prefill (BM=32, BN=64, 16x less DRAM traffic!)
// ============================================================================
struct MoePfSortParams {
    uint32_t R;
    uint32_t topk;   // 8
    uint32_t tile_m; // 64 or 128
    uint32_t up_nt;  // 0 -> 8 (BN=64), 16 -> BN=32
    uint32_t dn_nt;  // 0 -> 32 (BN=64), 16 -> BN=128
};

// 4A. Count + prefix-sum + sort + build BM=64/128 M-tile worklist & indirect dispatch args
// Dispatch: grid = (1, 1, 1), tg = (256, 1, 1) (1 thread per expert 0..255!)
kernel void moe_pf_sort(
    device const uint32_t* indices    [[buffer(0)]], // [R * 8]
    device uint32_t* sorted_tok       [[buffer(1)]], // [R * 8]
    device uint32_t* inv_pos          [[buffer(2)]], // [R * 8] (slot -> packed row index)
    device uint32_t* tile_exp         [[buffer(3)]], // [max_tiles]
    device uint32_t* tile_m0          [[buffer(4)]], // [max_tiles]
    device uint32_t* tile_mc          [[buffer(5)]], // [max_tiles]
    device uint32_t* ind_up           [[buffer(6)]], // [3] (grid x, y, z)
    device uint32_t* ind_dn           [[buffer(7)]], // [3]
    constant MoePfSortParams& p       [[buffer(8)]],
    uint tid                          [[thread_index_in_threadgroup]]
) {
    threadgroup atomic_uint cnt[256];
    threadgroup uint off[256];
    threadgroup uint t_cnt[256];
    threadgroup uint t_off[256];

    atomic_store_explicit(&cnt[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint total = p.R * p.topk;
    for (uint i = tid; i < total; i += 256u) {
        uint e = indices[i];
        atomic_fetch_add_explicit(&cnt[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint tm = (p.tile_m > 0u) ? p.tile_m : 64u;
    // Prefix sums over 256 experts (done by thread 0 in <2 us)
    if (tid == 0u) {
        uint sum_m = 0u;
        uint sum_t = 0u;
        for (uint e = 0u; e < 256u; ++e) {
            uint c = atomic_load_explicit(&cnt[e], memory_order_relaxed);
            off[e] = sum_m;
            sum_m += c;
            uint nt = (c + tm - 1u) / tm;
            t_cnt[e] = nt;
            t_off[e] = sum_t;
            sum_t += nt;
            atomic_store_explicit(&cnt[e], off[e], memory_order_relaxed);
        }
        uint unt = (p.up_nt > 0u) ? p.up_nt : 8u;
        uint dnt = (p.dn_nt > 0u) ? p.dn_nt : 32u;
        ind_up[0] = sum_t * unt; ind_up[1] = 1u; ind_up[2] = 1u;
        ind_dn[0] = sum_t * dnt; ind_dn[1] = 1u; ind_dn[2] = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Emit M-tile descriptors for expert tid
    uint my_nt = t_cnt[tid];
    uint my_m0 = off[tid];
    uint my_c  = (tid < 255u ? off[tid + 1u] : total) - my_m0;
    uint my_t0 = t_off[tid];
    for (uint ti = 0u; ti < my_nt; ++ti) {
        uint m_start = my_m0 + ti * tm;
        uint m_rem = min(tm, my_c - ti * tm);
        tile_exp[my_t0 + ti] = tid;
        tile_m0[my_t0 + ti]  = m_start;
        tile_mc[my_t0 + ti]  = m_rem;
    }

    // Scatter sorted_tok & inv_pos
    for (uint i = tid; i < total; i += 256u) {
        uint e = indices[i];
        uint dst = atomic_fetch_add_explicit(&cnt[e], 1u, memory_order_relaxed);
        sorted_tok[dst] = i / p.topk;
        inv_pos[i] = dst;
    }
}

// 4B. Gather x[sorted_tok[i], 0..2047] -> x_packed[i, 0..2047]
// Dispatch: grid = (R * 8, 1, 1), tg = (256, 1, 1)
kernel void moe_pf_gather_x(
    device const bfloat* x            [[buffer(0)]], // [R, 2048]
    device const uint32_t* sorted_tok [[buffer(1)]], // [R * 8]
    device bfloat* x_packed           [[buffer(2)]], // [R * 8, 2048]
    uint row                          [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]]
) {
    uint tok = sorted_tok[row];
    device const ulong2* src = (device const ulong2*)(x + (uint64_t)tok * 2048u);
    device ulong2* dst       = (device ulong2*)(x_packed + (uint64_t)row * 2048u);
    dst[tid] = src[tid]; // 256 threads * 8 bfloats = 2048 bfloats in ONE load+store!
}

// 4C. Move 37 R4 Fused Gate+Up+SwiGLU NAX (BM=64, BN=64, 4-SG): 2x x_packed L1 reuse + 0 gu_packed DRAM!
// Dispatch: indirect ind_up = (num_tiles * 8, 1, 1), tg = (128, 1, 1)
kernel void moe_pf_up_nax(
    device bfloat* x_packed           [[buffer(0)]], // [R * 8, 2048]
    device bfloat* w_gate_up          [[buffer(1)]], // [256, 1024, 2048]
    device const uint32_t* tile_exp   [[buffer(2)]],
    device const uint32_t* tile_m0    [[buffer(3)]],
    device const uint32_t* tile_mc    [[buffer(4)]],
    device bfloat* act_packed         [[buffer(5)]], // [R * 8, 512]
    uint tgid                         [[threadgroup_position_in_grid]],
    uint num_tgs                      [[threadgroups_per_grid]]
) {
    uint flat = stripe_tile_id(tgid, num_tgs);
    uint m_tile = flat >> 3;
    uint n_tile = flat & 7u;
    uint e  = tile_exp[m_tile];
    uint m0 = tile_m0[m_tile];
    int32_t mc = (int32_t)tile_mc[m_tile];
    int32_t n0 = (int32_t)(n_tile * 64u);

    threadgroup bfloat sm_g[64 * 64]; // 8 KB: zero extra reg pressure!

    constexpr auto desc = matmul2d_descriptor(
        64, 64, static_cast<int>(dynamic_extent),
        false, true, false
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
                  x_packed + (uint64_t)m0 * 2048u, dextents<int32_t, 2>(2048, mc));
    device bfloat* we = w_gate_up + (uint64_t)e * 1024ull * 2048ull;
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(we, dextents<int32_t, 2>(2048, 1024));
    auto mBg = tB.slice(0, n0);
    auto mBu = tB.slice(0, 512 + n0);

    auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(mBg), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }
    op.run(tA, mBg, cT);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            sm_g[(uint)idx[1] * 64u + (uint)idx[0]] = (bfloat)cT[i];
            cT[i] = 0.0f;
        }
    }
    op.run(tA, mBu, cT);

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int32_t row = (int32_t)idx[1];
            int32_t col = n0 + (int32_t)idx[0];
            if (row < mc && col < 512) {
                float gv = float(sm_g[(uint)row * 64u + (uint)idx[0]]);
                float uv = float((bfloat)cT[i]);
                act_packed[(uint64_t)(m0 + (uint)row) * 512u + (uint)col] = (bfloat)(silu_f32(gv) * uv);
            }
        }
    }
}

// 4C-dg. Move 37 R4 Direct-Gather 8-SG BM=64 BN=64 BK=64 Fused Gate+Up+SwiGLU NAX!
//        Eliminates moe_pf_gather_x (14.4 ms @ 4K, 5.1 GB DRAM) + gu_packed (5.1 GB DRAM)!
//        8.25 KB TGM, 32 FP32 acc regs/thr (ZERO spill!), 2x TGM reuse of sm_x across Gate & Up!
// Dispatch: indirect ind_up = (num_tiles * 8, 1, 1), tg = (256, 1, 1)
kernel void moe_pf_up_nax_dg(
    device const bfloat* x            [[buffer(0)]], // [R, 2048] (SLC-resident 16 MB!)
    device bfloat* w_gate_up          [[buffer(1)]], // [256, 1024, 2048]
    device const uint32_t* sorted_tok [[buffer(2)]], // [R * 8]
    device const uint32_t* tile_exp   [[buffer(3)]],
    device const uint32_t* tile_m0    [[buffer(4)]],
    device const uint32_t* tile_mc    [[buffer(5)]],
    device bfloat* act_packed         [[buffer(6)]], // [R * 8, 512]
    uint tgid                         [[threadgroup_position_in_grid]],
    uint num_tgs                      [[threadgroups_per_grid]],
    uint tid                          [[thread_index_in_threadgroup]]
) {
    uint flat = stripe_tile_id(tgid, num_tgs);
    uint m_tile = flat >> 3;
    uint n_tile = flat & 7u;
    uint e  = tile_exp[m_tile];
    uint m0 = tile_m0[m_tile];
    uint mc = tile_mc[m_tile];
    int32_t n0 = (int32_t)(n_tile * 64u);

    threadgroup bfloat sm_x[64 * 64]; // 8 KB: K=64 slice gathered directly from SLC-resident x!
    threadgroup uint   sm_tok[64];    // 256 B: cached token indices
    if (tid < 64u) {
        sm_tok[tid] = (tid < mc) ? sorted_tok[m0 + tid] : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc = matmul2d_descriptor(
        64, 64, 64, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<8>> op;

    auto tX = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(sm_x, dextents<int32_t, 2>(64, 64));
    device bfloat* we = w_gate_up + (uint64_t)e * 1024ull * 2048ull;
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(we, dextents<int32_t, 2>(2048, 1024));
    auto mBg0 = tB.slice<64, 64>(0, n0);

    auto cGate = op.get_destination_cooperative_tensor<decltype(tX), decltype(mBg0), float>();
    auto cUp   = op.get_destination_cooperative_tensor<decltype(tX), decltype(mBg0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cGate.get_capacity(); ++i) {
        if (cGate.is_valid_element(i)) { cGate[i] = 0.0f; cUp[i] = 0.0f; }
    }

    // 256 threads load 64x64 bfloats = 1024 bfloat4s = 4 bfloat4 loads/thread!
    uint l_col4 = (tid & 15u) * 4u; // 0, 4, ..., 60
    uint l_row0 = tid >> 4;         // 0..15

    for (int32_t k0 = 0; k0 < 2048; k0 += 64) {
        #pragma clang loop unroll(full)
        for (uint ri = 0u; ri < 4u; ++ri) {
            uint row = l_row0 + ri * 16u;
            bfloat4 v = (row < mc)
                ? *(device const bfloat4*)(x + (uint64_t)sm_tok[row] * 2048u + (uint)k0 + l_col4)
                : bfloat4(0.0bf);
            *(threadgroup bfloat4*)(sm_x + row * 64u + l_col4) = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto mBg = tB.slice<64, 64>(k0, n0);
        auto mBu = tB.slice<64, 64>(k0, 512 + n0);
        op.run(tX, mBg, cGate);
        op.run(tX, mBu, cUp);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cGate.get_capacity(); ++i) {
        if (cGate.is_valid_element(i)) {
            auto idx = cGate.get_multidimensional_index(i);
            uint row = (uint)idx[1];
            int32_t col = n0 + (int32_t)idx[0];
            if (row < mc && col < 512) {
                float gv = float((bfloat)cGate[i]);
                float uv = float((bfloat)cUp[i]);
                act_packed[(uint64_t)(m0 + row) * 512u + (uint)col] = (bfloat)(silu_f32(gv) * uv);
            }
        }
    }
}

// 4C-dg-bk128. Move 37 R4 A/B: Direct-Gather 8-SG BM=64 BN=64 BK=128 (HALF barriers, 2x NAX K-dim!)
// Dispatch: indirect ind_up = (num_tiles * 8, 1, 1), tg = (256, 1, 1)
kernel void moe_pf_up_nax_dg_bk128(
    device const bfloat* x            [[buffer(0)]],
    device bfloat* w_gate_up          [[buffer(1)]],
    device const uint32_t* sorted_tok [[buffer(2)]],
    device const uint32_t* tile_exp   [[buffer(3)]],
    device const uint32_t* tile_m0    [[buffer(4)]],
    device const uint32_t* tile_mc    [[buffer(5)]],
    device bfloat* act_packed         [[buffer(6)]],
    uint tgid                         [[threadgroup_position_in_grid]],
    uint num_tgs                      [[threadgroups_per_grid]],
    uint tid                          [[thread_index_in_threadgroup]]
) {
    uint flat = stripe_tile_id(tgid, num_tgs);
    uint m_tile = flat >> 3;
    uint n_tile = flat & 7u;
    uint e  = tile_exp[m_tile];
    uint m0 = tile_m0[m_tile];
    uint mc = tile_mc[m_tile];
    int32_t n0 = (int32_t)(n_tile * 64u);

    threadgroup bfloat sm_x[64 * 128]; // 16 KB
    threadgroup uint   sm_tok[64];
    if (tid < 64u) sm_tok[tid] = (tid < mc) ? sorted_tok[m0 + tid] : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc = matmul2d_descriptor(
        64, 64, 128, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<8>> op;

    auto tX = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(sm_x, dextents<int32_t, 2>(128, 64));
    device bfloat* we = w_gate_up + (uint64_t)e * 1024ull * 2048ull;
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(we, dextents<int32_t, 2>(2048, 1024));
    auto mBg0 = tB.slice<128, 64>(0, n0);

    auto cGate = op.get_destination_cooperative_tensor<decltype(tX), decltype(mBg0), float>();
    auto cUp   = op.get_destination_cooperative_tensor<decltype(tX), decltype(mBg0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cGate.get_capacity(); ++i) {
        if (cGate.is_valid_element(i)) { cGate[i] = 0.0f; cUp[i] = 0.0f; }
    }

    // 256 threads load 64x128 bfloats = 2048 bfloat4s = 8 bfloat4 loads/thread!
    uint l_col4 = (tid & 31u) * 4u; // 0..124
    uint l_row0 = tid >> 5;         // 0..7
    for (int32_t k0 = 0; k0 < 2048; k0 += 128) {
        #pragma clang loop unroll(full)
        for (uint ri = 0u; ri < 8u; ++ri) {
            uint row = l_row0 + ri * 8u;
            bfloat4 v = (row < mc)
                ? *(device const bfloat4*)(x + (uint64_t)sm_tok[row] * 2048u + (uint)k0 + l_col4)
                : bfloat4(0.0bf);
            *(threadgroup bfloat4*)(sm_x + row * 128u + l_col4) = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mBg = tB.slice<128, 64>(k0, n0);
        auto mBu = tB.slice<128, 64>(k0, 512 + n0);
        op.run(tX, mBg, cGate);
        op.run(tX, mBu, cUp);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cGate.get_capacity(); ++i) {
        if (cGate.is_valid_element(i)) {
            auto idx = cGate.get_multidimensional_index(i);
            uint row = (uint)idx[1];
            int32_t col = n0 + (int32_t)idx[0];
            if (row < mc && col < 512) {
                float gv = float((bfloat)cGate[i]);
                float uv = float((bfloat)cUp[i]);
                act_packed[(uint64_t)(m0 + row) * 512u + (uint)col] = (bfloat)(silu_f32(gv) * uv);
            }
        }
    }
}

// 4D-bn128. Move 37 R4 A/B: 8-SG BM=64 BN=128 Grouped NAX Down Projection (2x fewer act_packed reads!)
// Dispatch: indirect (num_tiles * 16, 1, 1), tg = (256, 1, 1)
kernel void moe_pf_dn_nax_bn128(
    device bfloat* act_packed         [[buffer(0)]], // [R * 8, 512]
    device bfloat* w_down             [[buffer(1)]], // [256, 2048, 512]
    device const uint32_t* tile_exp   [[buffer(2)]],
    device const uint32_t* tile_m0    [[buffer(3)]],
    device const uint32_t* tile_mc    [[buffer(4)]],
    device bfloat* y_packed           [[buffer(5)]], // [R * 8, 2048]
    uint tgid                         [[threadgroup_position_in_grid]],
    uint num_tgs                      [[threadgroups_per_grid]]
) {
    uint flat = stripe_tile_id(tgid, num_tgs);
    uint m_tile = flat >> 4;
    uint n_tile = flat & 15u;
    uint e  = tile_exp[m_tile];
    uint m0 = tile_m0[m_tile];
    int32_t mc = (int32_t)tile_mc[m_tile];
    int32_t h0 = (int32_t)(n_tile * 128u);

    constexpr auto desc = matmul2d_descriptor(
        64, 128, static_cast<int>(dynamic_extent),
        false, true, false
    );
    matmul2d<desc, execution_simdgroups<8>> op;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
                  act_packed + (uint64_t)m0 * 512u, dextents<int32_t, 2>(512, mc));
    device bfloat* wd = w_down + (uint64_t)e * 2048ull * 512ull;
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(wd, dextents<int32_t, 2>(512, 2048));
    auto mB = tB.slice(0, h0);

    auto cD = op.get_destination_cooperative_tensor<decltype(tA), decltype(mB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cD.get_capacity(); ++i) {
        if (cD.is_valid_element(i)) cD[i] = 0.0f;
    }
    op.run(tA, mB, cD);

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cD.get_capacity(); ++i) {
        if (cD.is_valid_element(i)) {
            auto idx = cD.get_multidimensional_index(i);
            int32_t col = h0 + (int32_t)idx[0];
            int32_t row = (int32_t)idx[1];
            if (row < mc && col < 2048) {
                y_packed[(uint64_t)(m0 + (uint)row) * 2048u + (uint)col] = (bfloat)cD[i];
            }
        }
    }
}

// 4C-act. Fast vectorized SwiGLU over packed [R*8, 1024] -> [R*8, 512] (< 0.01 ms/layer!)
// Dispatch: grid = (R * 8, 1, 1), tg = (128, 1, 1) (4 elems/thread = 512!)
kernel void moe_pf_swiglu(
    device const bfloat* gu_packed    [[buffer(0)]], // [R * 8, 1024]
    device bfloat* act_packed         [[buffer(1)]], // [R * 8, 512]
    uint row                          [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]]
) {
    uint col = tid * 4u;
    device const bfloat* src = gu_packed + (uint64_t)row * 1024u;
    float4 g = float4(*(device const bfloat4*)(src + col));
    float4 u = float4(*(device const bfloat4*)(src + 512u + col));
    *(device bfloat4*)(act_packed + (uint64_t)row * 512u + col) =
        bfloat4((bfloat)(silu_f32(g.x) * u.x), (bfloat)(silu_f32(g.y) * u.y),
                (bfloat)(silu_f32(g.z) * u.z), (bfloat)(silu_f32(g.w) * u.w));
}

// 4D. Move 37 Grouped NAX Down Projection (BM=64, BN=64, 4 simdgroups, 2x fewer weight reads!)
// Dispatch: indirect ind_dn = (num_tiles * 32, 1, 1), tg = (128, 1, 1)
kernel void moe_pf_dn_nax(
    device bfloat* act_packed         [[buffer(0)]], // [R * 8, 512]
    device bfloat* w_down             [[buffer(1)]], // [256, 2048, 512]
    device const uint32_t* tile_exp   [[buffer(2)]],
    device const uint32_t* tile_m0    [[buffer(3)]],
    device const uint32_t* tile_mc    [[buffer(4)]],
    device bfloat* y_packed           [[buffer(5)]], // [R * 8, 2048]
    uint tgid                         [[threadgroup_position_in_grid]],
    uint num_tgs                      [[threadgroups_per_grid]]
) {
    uint flat = stripe_tile_id(tgid, num_tgs);
    uint m_tile = flat >> 5;
    uint n_tile = flat & 31u;
    uint e  = tile_exp[m_tile];
    uint m0 = tile_m0[m_tile];
    int32_t mc = (int32_t)tile_mc[m_tile];
    int32_t h0 = (int32_t)(n_tile * 64u);

    constexpr auto desc = matmul2d_descriptor(
        64, 64, static_cast<int>(dynamic_extent),
        false, true, false
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
                  act_packed + (uint64_t)m0 * 512u, dextents<int32_t, 2>(512, mc));
    device bfloat* wd = w_down + (uint64_t)e * 2048ull * 512ull;
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(wd, dextents<int32_t, 2>(512, 2048));
    auto mB = tB.slice(0, h0);

    auto cD = op.get_destination_cooperative_tensor<decltype(tA), decltype(mB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cD.get_capacity(); ++i) {
        if (cD.is_valid_element(i)) cD[i] = 0.0f;
    }
    op.run(tA, mB, cD);

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cD.get_capacity(); ++i) {
        if (cD.is_valid_element(i)) {
            auto idx = cD.get_multidimensional_index(i);
            int32_t col = h0 + (int32_t)idx[0];
            int32_t row = (int32_t)idx[1];
            if (row < mc && col < 2048) {
                y_packed[(uint64_t)(m0 + (uint)row) * 2048u + (uint)col] = (bfloat)cD[i];
            }
        }
    }
}

// 4C-m128. Move 37 R4: 8-SG BM=128, BN=64 Fused Gate+Up+SwiGLU NAX (2x x_packed L1 reuse, 0 gu_packed DRAM!)
// Dispatch: indirect ind_up = (num_tiles * 8, 1, 1), tg = (256, 1, 1)
kernel void moe_pf_up_nax_m128(
    device bfloat* x_packed           [[buffer(0)]],
    device bfloat* w_gate_up          [[buffer(1)]],
    device const uint32_t* tile_exp   [[buffer(2)]],
    device const uint32_t* tile_m0    [[buffer(3)]],
    device const uint32_t* tile_mc    [[buffer(4)]],
    device bfloat* act_packed         [[buffer(5)]],
    uint tgid                         [[threadgroup_position_in_grid]],
    uint num_tgs                      [[threadgroups_per_grid]]
) {
    uint flat = stripe_tile_id(tgid, num_tgs);
    uint m_tile = flat >> 3;
    uint n_tile = flat & 7u;
    uint e  = tile_exp[m_tile];
    uint m0 = tile_m0[m_tile];
    int32_t mc = (int32_t)tile_mc[m_tile];
    int32_t n0 = (int32_t)(n_tile * 64u);

    threadgroup bfloat sm_g[128 * 64]; // 16 KB: zero extra reg pressure!

    constexpr auto desc = matmul2d_descriptor(
        128, 64, static_cast<int>(dynamic_extent),
        false, true, false
    );
    matmul2d<desc, execution_simdgroups<8>> op;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
                  x_packed + (uint64_t)m0 * 2048u, dextents<int32_t, 2>(2048, mc));
    device bfloat* we = w_gate_up + (uint64_t)e * 1024ull * 2048ull;
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(we, dextents<int32_t, 2>(2048, 1024));
    auto mBg = tB.slice(0, n0);
    auto mBu = tB.slice(0, 512 + n0);

    auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(mBg), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }
    op.run(tA, mBg, cT);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            sm_g[(uint)idx[1] * 64u + (uint)idx[0]] = (bfloat)cT[i];
            cT[i] = 0.0f;
        }
    }
    op.run(tA, mBu, cT);

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int32_t row = (int32_t)idx[1];
            int32_t col = n0 + (int32_t)idx[0];
            if (row < mc && col < 512) {
                float gv = float(sm_g[(uint)row * 64u + (uint)idx[0]]);
                float uv = float((bfloat)cT[i]);
                act_packed[(uint64_t)(m0 + (uint)row) * 512u + (uint)col] = (bfloat)(silu_f32(gv) * uv);
            }
        }
    }
}

// 4D-m128. Move 37 R3: 8-SG BM=128, BN=64 Grouped NAX Down Projection
// Dispatch: indirect ind_dn = (num_tiles * 32, 1, 1), tg = (256, 1, 1)
kernel void moe_pf_dn_nax_m128(
    device bfloat* act_packed         [[buffer(0)]],
    device bfloat* w_down             [[buffer(1)]],
    device const uint32_t* tile_exp   [[buffer(2)]],
    device const uint32_t* tile_m0    [[buffer(3)]],
    device const uint32_t* tile_mc    [[buffer(4)]],
    device bfloat* y_packed           [[buffer(5)]],
    uint tgid                         [[threadgroup_position_in_grid]],
    uint num_tgs                      [[threadgroups_per_grid]]
) {
    uint flat = stripe_tile_id(tgid, num_tgs);
    uint m_tile = flat >> 5;
    uint n_tile = flat & 31u;
    uint e  = tile_exp[m_tile];
    uint m0 = tile_m0[m_tile];
    int32_t mc = (int32_t)tile_mc[m_tile];
    int32_t h0 = (int32_t)(n_tile * 64u);

    constexpr auto desc = matmul2d_descriptor(
        128, 64, static_cast<int>(dynamic_extent),
        false, true, false
    );
    matmul2d<desc, execution_simdgroups<8>> op;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
                  act_packed + (uint64_t)m0 * 512u, dextents<int32_t, 2>(512, mc));
    device bfloat* wd = w_down + (uint64_t)e * 2048ull * 512ull;
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(wd, dextents<int32_t, 2>(512, 2048));
    auto mB = tB.slice(0, h0);

    auto cD = op.get_destination_cooperative_tensor<decltype(tA), decltype(mB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cD.get_capacity(); ++i) {
        if (cD.is_valid_element(i)) cD[i] = 0.0f;
    }
    op.run(tA, mB, cD);

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cD.get_capacity(); ++i) {
        if (cD.is_valid_element(i)) {
            auto idx = cD.get_multidimensional_index(i);
            int32_t col = h0 + (int32_t)idx[0];
            int32_t row = (int32_t)idx[1];
            if (row < mc && col < 2048) {
                y_packed[(uint64_t)(m0 + (uint)row) * 2048u + (uint)col] = (bfloat)cD[i];
            }
        }
    }
}


kernel void moe_pf_combine(
    device const bfloat* y_packed     [[buffer(0)]], // [R * 8, 2048]
    device const uint32_t* inv_pos    [[buffer(1)]], // [R * 8]
    device const bfloat* scores       [[buffer(2)]], // [R * 8]
    device const bfloat* sh_out       [[buffer(3)]], // [R, 2048]
    device const bfloat* sh_gate      [[buffer(4)]], // [R]
    device bfloat* out                [[buffer(5)]], // [R, 2048]
    uint r                            [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]]
) {
    uint base_slot = r * 8u;
    float sg_val = float(sh_gate[r]);
    ulong2 sh_raw = ((device const ulong2*)(sh_out + (uint64_t)r * 2048u))[tid];
    float4 acc0 = float4(as_type<bfloat4>(sh_raw.x)) * sg_val;
    float4 acc1 = float4(as_type<bfloat4>(sh_raw.y)) * sg_val;

    for (uint k = 0u; k < 8u; ++k) {
        uint p_row = inv_pos[base_slot + k];
        float sc = float(scores[base_slot + k]);
        ulong2 yr = ((device const ulong2*)(y_packed + (uint64_t)p_row * 2048u))[tid];
        acc0 += float4(as_type<bfloat4>(yr.x)) * sc;
        acc1 += float4(as_type<bfloat4>(yr.y)) * sc;
    }
    device bfloat* dst = out + (uint64_t)r * 2048u + tid * 8u;
    *(device bfloat4*)(dst)      = bfloat4((bfloat)acc0.x, (bfloat)acc0.y, (bfloat)acc0.z, (bfloat)acc0.w);
    *(device bfloat4*)(dst + 4u) = bfloat4((bfloat)acc1.x, (bfloat)acc1.y, (bfloat)acc1.z, (bfloat)acc1.w);
}

// ============================================================================
// 5. Move 37 R4: Chunkwise Parallel WY Hardware NAX Gated DeltaNet Prefill (C=64)
//    Mathematically equivalent to sequential gdn_recurrence_f32_2dv!
//    Converts 4096-step scalar FP32 loop into 64-step 120.8-TFLOPS NAX GEMMs!
// ============================================================================
struct GdnChunkParams {
    uint32_t R;          // total tokens in chunked prefill pass
    uint32_t num_chunks; // ceil(R / 64)
    uint32_t chk_chunk;  // optional mid-pass prefix checkpoint chunk (0 = disabled, else saves state after chk_chunk chunks!)
    uint32_t pad;
};

// 5A. Parallel WY Prep across ALL (num_chunks x 32 heads) TGs!
//     Computes: A = (I + strict_lower(beta * exp(gamma_i - gamma_j) * K K^T))^{-1} in exact FP32,
//               W = A * (beta * G * K) [64, 128],
//               U = A * (beta * V)     [64, 128],
//               P = causal(exp(gamma_i - gamma_j) * Q K^T) [64, 64],
//               gamma_out [num_chunks, 32, 64] FP32
// Dispatch: grid = (32, num_chunks, 1), tg = (128, 1, 1)
kernel void gdn_chunk_wy_prep(
    device const bfloat* q_in         [[buffer(0)]], // [R, 16, 128]
    device const bfloat* k_in         [[buffer(1)]], // [R, 16, 128]
    device const bfloat* v_in         [[buffer(2)]], // [R, 32, 128]
    device const float2* gb_in        [[buffer(3)]], // [R, 32]
    device bfloat* W_out              [[buffer(4)]], // [num_chunks, 32, 64, 128]
    device bfloat* U_out              [[buffer(5)]], // [num_chunks, 32, 64, 128]
    device bfloat* P_out              [[buffer(6)]], // [num_chunks, 32, 64, 64]
    device float* gamma_out           [[buffer(7)]], // [num_chunks, 32, 64]
    constant GdnChunkParams& p        [[buffer(8)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]]
) {
    uint hv = tgid.x;
    uint c  = tgid.y;
    if (hv >= 32u || c >= p.num_chunks) return;
    uint hk = hv >> 1;
    uint r0 = c * 64u;
    uint clen = min(64u, p.R - r0);

    // Total TGM = 16 KB (union sm_work) + 8 KB (sm_M) + 0.75 KB = 24.75 KB <= 32 KB!
    union WorkTGM {
        struct {
            float L[2016]; // strictly lower triangle (i*(i-1)/2 + j) FP32 (8,064 B)
            float A[2016]; // strictly lower triangle of L^{-1} FP32 (8,064 B)
        } tri;
        bfloat X[64 * 128]; // staged [64, 128] BF16 (16,384 B)
    };
    threadgroup WorkTGM sm_w;
    threadgroup bfloat  sm_M[64 * 64];   // 8 KB: A[64, 64] BF16
    threadgroup float   sm_gamma[64];
    threadgroup float   sm_G[64];
    threadgroup float   sm_beta[64];

    // 1. Load gb, compute cumulative log-decay gamma[0..63] & G[0..63]
    if (tid == 0u) {
        float acc = 0.0f;
        for (uint t = 0u; t < 64u; ++t) {
            if (t < clen) {
                float2 gb = gb_in[(uint64_t)(r0 + t) * 32u + hv];
                acc += metal::log(max(gb.x, 1e-30f));
                sm_gamma[t] = acc;
                sm_G[t] = metal::exp(acc);
                sm_beta[t] = gb.y;
            } else {
                sm_gamma[t] = acc;
                sm_G[t] = metal::exp(acc);
                sm_beta[t] = 0.0f;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
        gamma_out[((uint64_t)c * 32u + hv) * 64u + tid] = sm_gamma[tid];
    }

    // 2. Compute K K^T [64, 64] using Hardware NAX directly from k_in!
    constexpr auto kk_desc = matmul2d_descriptor(64, 64, 128, false, true, false);
    matmul2d<kk_desc, execution_simdgroups<4>> op_kk;
    auto tK_all = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat*)k_in, dextents<int32_t, 2>(2048, (int32_t)p.R));
    auto mK = tK_all.slice<128, 64>((int32_t)(hk * 128u), (int32_t)r0);

    auto cKK = op_kk.get_destination_cooperative_tensor<decltype(mK), decltype(mK), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cKK.get_capacity(); ++i) {
        if (cKK.is_valid_element(i)) cKK[i] = 0.0f;
    }
    op_kk.run(mK, mK, cKK);

    // Store strictly lower triangle L[i, j] = beta[i] * exp(gamma[i] - gamma[j]) * (k_i . k_j)
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cKK.get_capacity(); ++i) {
        if (cKK.is_valid_element(i)) {
            auto idx = cKK.get_multidimensional_index(i);
            uint row = (uint)idx[1];
            uint col = (uint)idx[0];
            if (col < row) {
                float val = (row < clen) ? (sm_beta[row] * metal::exp(sm_gamma[row] - sm_gamma[col]) * cKK[i]) : 0.0f;
                sm_w.tri.L[((row * (row - 1u)) >> 1) + col] = val;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Exact FP32 Inversion A = (I + L)^{-1}: 64 threads invert 64 columns independently (ZERO barriers!)
    if (tid < 64u) {
        uint j = tid;
        for (uint i = j + 1u; i < 64u; ++i) {
            uint row_i = (i * (i - 1u)) >> 1;
            float sum = sm_w.tri.L[row_i + j];
            for (uint m = j + 1u; m < i; ++m) {
                sum += sm_w.tri.L[row_i + m] * sm_w.tri.A[((m * (m - 1u)) >> 1) + j];
            }
            sm_w.tri.A[row_i + j] = -sum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Copy unit lower-triangular A into sm_M[64, 64] BF16 (64*64 / 128 = 32 elems/thread)
    for (uint k = tid; k < 4096u; k += 128u) {
        uint row = k >> 6;
        uint col = k & 63u;
        float v = 0.0f;
        if (row == col) v = 1.0f;
        else if (col < row) v = sm_w.tri.A[((row * (row - 1u)) >> 1) + col];
        sm_M[k] = (bfloat)v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Now sm_w.tri is DEAD -> reuse sm_w.X[64, 128] for scaled K & V!
    // 4. Stage X_k[t, d] = (beta[t] * G[t]) * k_in[r0+t, hk, d] -> W = sm_M @ X_k!
    constexpr auto aw_desc = matmul2d_descriptor(64, 128, 64, false, false, false);
    matmul2d<aw_desc, execution_simdgroups<4>> op_aw;
    auto tM = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(sm_M, dextents<int32_t, 2>(64, 64));
    auto tX = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(sm_w.X, dextents<int32_t, 2>(128, 64));

    for (uint idx4 = tid; idx4 < 2048u; idx4 += 128u) {
        uint t = idx4 >> 5;
        uint d4 = (idx4 & 31u) * 4u;
        if (t < clen) {
            float sc = sm_beta[t] * sm_G[t];
            float4 kv = float4(*(device const bfloat4*)(k_in + (uint64_t)(r0 + t) * 2048u + hk * 128u + d4));
            *(threadgroup bfloat4*)(sm_w.X + t * 128u + d4) = bfloat4((bfloat)(kv.x * sc), (bfloat)(kv.y * sc), (bfloat)(kv.z * sc), (bfloat)(kv.w * sc));
        } else {
            *(threadgroup bfloat4*)(sm_w.X + t * 128u + d4) = bfloat4(0.0bf);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto cW = op_aw.get_destination_cooperative_tensor<decltype(tM), decltype(tX), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cW.get_capacity(); ++i) {
        if (cW.is_valid_element(i)) cW[i] = 0.0f;
    }
    op_aw.run(tM, tX, cW);
    uint64_t wu_base = ((uint64_t)c * 32u + hv) * 64ull * 128ull;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cW.get_capacity(); ++i) {
        if (cW.is_valid_element(i)) {
            auto idx = cW.get_multidimensional_index(i);
            W_out[wu_base + (uint)idx[1] * 128u + (uint)idx[0]] = (bfloat)cW[i];
            cW[i] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 5. Stage X_v[t, d] = beta[t] * v_in[r0+t, hv, d] -> U = sm_M @ X_v!
    for (uint idx4 = tid; idx4 < 2048u; idx4 += 128u) {
        uint t = idx4 >> 5;
        uint d4 = (idx4 & 31u) * 4u;
        if (t < clen) {
            float sc = sm_beta[t];
            float4 vv = float4(*(device const bfloat4*)(v_in + (uint64_t)(r0 + t) * 4096u + hv * 128u + d4));
            *(threadgroup bfloat4*)(sm_w.X + t * 128u + d4) = bfloat4((bfloat)(vv.x * sc), (bfloat)(vv.y * sc), (bfloat)(vv.z * sc), (bfloat)(vv.w * sc));
        } else {
            *(threadgroup bfloat4*)(sm_w.X + t * 128u + d4) = bfloat4(0.0bf);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    op_aw.run(tM, tX, cW);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cW.get_capacity(); ++i) {
        if (cW.is_valid_element(i)) {
            auto idx = cW.get_multidimensional_index(i);
            U_out[wu_base + (uint)idx[1] * 128u + (uint)idx[0]] = (bfloat)cW[i];
        }
    }

    // 6. Compute causal intra-chunk P[i, j] = (j <= i) ? exp(gamma[i] - gamma[j]) * (q_i . k_j) : 0
    auto tQ_all = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat*)q_in, dextents<int32_t, 2>(2048, (int32_t)p.R));
    auto mQ = tQ_all.slice<128, 64>((int32_t)(hk * 128u), (int32_t)r0);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cKK.get_capacity(); ++i) {
        if (cKK.is_valid_element(i)) cKK[i] = 0.0f;
    }
    op_kk.run(mQ, mK, cKK);
    uint64_t p_base = ((uint64_t)c * 32u + hv) * 64ull * 64ull;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cKK.get_capacity(); ++i) {
        if (cKK.is_valid_element(i)) {
            auto idx = cKK.get_multidimensional_index(i);
            uint row = (uint)idx[1];
            uint col = (uint)idx[0];
            float pv = (col <= row && row < clen) ? (metal::exp(sm_gamma[row] - sm_gamma[col]) * cKK[i]) : 0.0f;
            P_out[p_base + row * 64u + col] = (bfloat)pv;
        }
    }
}

// 5B. Register-Resident FP32 Inter-Chunk State Recurrence + Output using Hardware NAX!
//     64 TGs (32 V-heads x 2 dv-halves of 64), 8 SGs (256 thr):
//     Holds entire S_half [64(dv), 128(dk)] in FP32 cooperative tensor cS (32 regs/thr -> ZERO spill!)
//     64 chunks for R=4096 (64x shorter sequential chain, 4 NAX ops/chunk!)
// Dispatch: grid = (32, 2, 1), tg = (256, 1, 1)
kernel void gdn_chunk_state_nax(
    device const bfloat* q_in         [[buffer(0)]], // [R, 16, 128]
    device const bfloat* k_in         [[buffer(1)]], // [R, 16, 128]
    device const bfloat* W_in         [[buffer(2)]], // [num_chunks, 32, 64, 128]
    device const bfloat* U_in         [[buffer(3)]], // [num_chunks, 32, 64, 128]
    device const bfloat* P_in         [[buffer(4)]], // [num_chunks, 32, 64, 64]
    device const float* gamma_in      [[buffer(5)]], // [num_chunks, 32, 64]
    device const float* ssm_in        [[buffer(6)]], // [32, 128, 128] FP32
    device float* ssm_out             [[buffer(7)]], // [32, 128, 128] FP32
    device float* ssm_chk_out         [[buffer(8)]], // [32, 128, 128] FP32 (optional mid-pass checkpoint)
    device bfloat* y_out              [[buffer(9)]], // [R, 32, 128]
    constant GdnChunkParams& p        [[buffer(10)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]]
) {
    uint hv = tgid.x;
    uint dv_half = tgid.y; // 0 or 1
    if (hv >= 32u || dv_half >= 2u) return;
    uint hk = hv >> 1;
    uint dv0 = dv_half * 64u;

    // Total TGM = 16 KB (union sm_B0 / sm_Y) + 8 KB (sm_Ucorr) + 0.5 KB = 24.5 KB <= 32 KB!
    union StateTGM {
        bfloat B0[64 * 128]; // holds S_half[64, 128], then reused for K_end[64, 128]!
        float  Y[64 * 64];   // holds FP32 Y_inter[64, 64] between Q@S^T and P@U_corr!
    };
    threadgroup StateTGM sm_s;
    threadgroup bfloat sm_Ucorr[64 * 64]; // [64(t), 64(dv)]
    threadgroup float  sm_gamma[64];
    threadgroup float  sm_G[64];

    constexpr auto ws_desc  = matmul2d_descriptor(64, 64, 128, false, true, false);
    constexpr auto pu_desc  = matmul2d_descriptor(64, 64, 64,  false, false, false);
    constexpr auto upd_desc = matmul2d_descriptor(64, 128, 64, true,  false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<ws_desc,  execution_simdgroups<8>> op_ws;
    matmul2d<pu_desc,  execution_simdgroups<8>> op_pu;
    matmul2d<upd_desc, execution_simdgroups<8>> op_upd;

    auto tB0    = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(sm_s.B0,  dextents<int32_t, 2>(128, 64));
    auto tUcorr = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(sm_Ucorr, dextents<int32_t, 2>(64,  64));
    auto tQ_all = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>((device bfloat*)q_in, dextents<int32_t, 2>(2048, (int32_t)p.R));

    // Load initial FP32 state S_half [64(dv), 128(dk)] into register-resident cS!
    auto cS = op_upd.get_destination_cooperative_tensor<decltype(tUcorr), decltype(tB0), float>();
    uint64_t s_base = ((uint64_t)hv * 128u + dv0) * 128u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
        if (cS.is_valid_element(i)) {
            auto idx = cS.get_multidimensional_index(i);
            cS[i] = ssm_in[s_base + (uint)idx[1] * 128u + (uint)idx[0]];
        }
    }

    for (uint c = 0u; c < p.num_chunks; ++c) {
        uint r0 = c * 64u;
        uint clen = min(64u, p.R - r0);
        uint64_t ch_idx = (uint64_t)c * 32u + hv;

        // 1. Load gamma[0..63] & stage S_half -> sm_s.B0[64, 128] BF16
        if (tid < 64u) {
            float gm = gamma_in[ch_idx * 64u + tid];
            sm_gamma[tid] = gm;
            sm_G[tid] = metal::fast::exp(gm);
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                auto idx = cS.get_multidimensional_index(i);
                sm_s.B0[(uint)idx[1] * 128u + (uint)idx[0]] = (bfloat)cS[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. U_corr = U_half - W @ S_half^T -> sm_Ucorr[64, 64]
        device bfloat* w_ptr = (device bfloat*)(W_in + ch_idx * 64ull * 128ull);
        device const bfloat* u_ptr = U_in + ch_idx * 64ull * 128ull;
        auto tW = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(w_ptr, dextents<int32_t, 2>(128, 64));
        auto cWS = op_ws.get_destination_cooperative_tensor<decltype(tW), decltype(tB0), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cWS.get_capacity(); ++i) {
            if (cWS.is_valid_element(i)) cWS[i] = 0.0f;
        }
        op_ws.run(tW, tB0, cWS);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cWS.get_capacity(); ++i) {
            if (cWS.is_valid_element(i)) {
                auto idx = cWS.get_multidimensional_index(i);
                uint t = (uint)idx[1];
                uint d = (uint)idx[0];
                float uc = (t < clen) ? (float(u_ptr[t * 128u + dv0 + d]) - cWS[i]) : 0.0f;
                sm_Ucorr[t * 64u + d] = (bfloat)uc;
            }
        }

        // 3. Y_inter = diag(G) * (Q @ S_half^T) into cY_inter!
        auto mQ = tQ_all.slice<128, 64>((int32_t)(hk * 128u), (int32_t)r0);
        auto cY_inter = op_ws.get_destination_cooperative_tensor<decltype(mQ), decltype(tB0), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cY_inter.get_capacity(); ++i) {
            if (cY_inter.is_valid_element(i)) cY_inter[i] = 0.0f;
        }
        op_ws.run(mQ, tB0, cY_inter);
        threadgroup_barrier(mem_flags::mem_threadgroup); // sm_Ucorr ready & sm_s.B0 free!

        // Stage FP32 Y_inter into sm_s.Y[64, 64]
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cY_inter.get_capacity(); ++i) {
            if (cY_inter.is_valid_element(i)) {
                auto idx = cY_inter.get_multidimensional_index(i);
                uint t = (uint)idx[1];
                uint d = (uint)idx[0];
                sm_s.Y[t * 64u + d] = cY_inter[i] * sm_G[t];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. Y_intra = P_causal @ sm_Ucorr; combine Y_inter + Y_intra -> y_out!
        device bfloat* p_ptr = (device bfloat*)(P_in + ch_idx * 64ull * 64ull);
        auto tP = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(p_ptr, dextents<int32_t, 2>(64, 64));
        auto cY_intra = op_pu.get_destination_cooperative_tensor<decltype(tP), decltype(tUcorr), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cY_intra.get_capacity(); ++i) {
            if (cY_intra.is_valid_element(i)) cY_intra[i] = 0.0f;
        }
        op_pu.run(tP, tUcorr, cY_intra);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cY_intra.get_capacity(); ++i) {
            if (cY_intra.is_valid_element(i)) {
                auto idx = cY_intra.get_multidimensional_index(i);
                uint t = (uint)idx[1];
                uint d = (uint)idx[0];
                if (t < clen) {
                    y_out[(uint64_t)(r0 + t) * 4096u + hv * 128u + dv0 + d] = (bfloat)(sm_s.Y[t * 64u + d] + cY_intra[i]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup); // sm_s.Y done -> reuse sm_s.B0 for K_end!

        // 5. Stage K_end[t, dk] = exp(gamma_end - gamma[t]) * k_in[r0+t, hk, dk] into sm_s.B0[64, 128]!
        float g_end = sm_gamma[63];
        for (uint idx4 = tid; idx4 < 2048u; idx4 += 256u) {
            uint t = idx4 >> 5;
            uint d4 = (idx4 & 31u) * 4u;
            if (t < clen) {
                float sc = metal::fast::exp(g_end - sm_gamma[t]);
                float4 kv = float4(*(device const bfloat4*)(k_in + (uint64_t)(r0 + t) * 2048u + hk * 128u + d4));
                *(threadgroup bfloat4*)(sm_s.B0 + t * 128u + d4) = bfloat4((bfloat)(kv.x * sc), (bfloat)(kv.y * sc), (bfloat)(kv.z * sc), (bfloat)(kv.w * sc));
            } else {
                *(threadgroup bfloat4*)(sm_s.B0 + t * 128u + d4) = bfloat4(0.0bf);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 6. State update: cS = G_end * cS + sm_Ucorr^T @ K_end (Hardware NAX!)
        float G_end = sm_G[63];
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) cS[i] *= G_end;
        }
        op_upd.run(tUcorr, tB0, cS);

        // Optional mid-pass prefix checkpoint dump!
        if (p.chk_chunk != 0u && (c + 1u) == p.chk_chunk) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
                if (cS.is_valid_element(i)) {
                    auto idx = cS.get_multidimensional_index(i);
                    ssm_chk_out[s_base + (uint)idx[1] * 128u + (uint)idx[0]] = cS[i];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store final FP32 state S_half -> ssm_out!
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
        if (cS.is_valid_element(i)) {
            auto idx = cS.get_multidimensional_index(i);
            ssm_out[s_base + (uint)idx[1] * 128u + (uint)idx[0]] = cS[i];
        }
    }
}


// ============================================================================
// 6. Move 37 R5: Count-Split Small-Batch MoE (R=4..64) & Tail-Split Prefill MoE
//    Splits active unique experts into:
//      - LO bucket (1 <= c <= split_c): zero-padding scalar GEMV (reads W ONCE per expert!)
//      - HI bucket (c > split_c): BM=16 (or BM=64) 4-SG/8-SG NAX matmul2d (2-4 KB TGM, ZERO spill!)
// ============================================================================
struct MoeSbSortParams {
    uint32_t R;
    uint32_t topk;     // 8
    uint32_t split_c;  // e.g. 4 (lo: 1..4, hi: >=5)
    uint32_t hi_tm;    // 16 (small-batch) or 64 (prefill)
};

kernel void moe_sb_sort(
    device const uint32_t* indices    [[buffer(0)]], // [R * 8]
    device uint32_t* sorted_tok       [[buffer(1)]], // [R * 8]
    device uint32_t* inv_pos          [[buffer(2)]], // [R * 8]
    device uint32_t* lo_exp           [[buffer(3)]], // [256]
    device uint32_t* lo_m0            [[buffer(4)]], // [256]
    device uint32_t* lo_mc            [[buffer(5)]], // [256]
    device uint32_t* hi_exp           [[buffer(6)]], // [max_tiles]
    device uint32_t* hi_m0            [[buffer(7)]], // [max_tiles]
    device uint32_t* hi_mc            [[buffer(8)]], // [max_tiles]
    device uint32_t* ind_lo_up        [[buffer(9)]], // [3]
    device uint32_t* ind_lo_dn        [[buffer(10)]],// [3]
    device uint32_t* ind_hi_up        [[buffer(11)]],// [3]
    device uint32_t* ind_hi_dn        [[buffer(12)]],// [3]
    constant MoeSbSortParams& p       [[buffer(13)]],
    uint tid                          [[thread_index_in_threadgroup]]
) {
    threadgroup atomic_uint cnt[256];
    threadgroup uint off[256];
    threadgroup uint lo_off[256];
    threadgroup uint hi_off[256];
    threadgroup uint hi_nt[256];

    atomic_store_explicit(&cnt[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint total = p.R * p.topk;
    for (uint i = tid; i < total; i += 256u) {
        uint e = indices[i];
        atomic_fetch_add_explicit(&cnt[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint tm = (p.hi_tm > 0u) ? p.hi_tm : 16u;
    if (tid == 0u) {
        uint sum_m = 0u, sum_lo = 0u, sum_hi = 0u;
        for (uint e = 0u; e < 256u; ++e) {
            uint c = atomic_load_explicit(&cnt[e], memory_order_relaxed);
            off[e] = sum_m;
            sum_m += c;
            lo_off[e] = sum_lo;
            hi_off[e] = sum_hi;
            hi_nt[e] = 0u;
            if (c > 0u) {
                if (c <= p.split_c) {
                    sum_lo += 1u;
                } else {
                    uint nt = (c + tm - 1u) / tm;
                    // For prefill tail-split (tm==64, split_c==16): route trailing <=split_c tail tile to lo!
                    uint rem = c - (nt - 1u) * tm;
                    if (tm >= 64u && nt >= 2u && rem <= p.split_c) {
                        hi_nt[e] = nt - 1u;
                        sum_hi += (nt - 1u);
                        sum_lo += 1u;
                    } else {
                        hi_nt[e] = nt;
                        sum_hi += nt;
                    }
                }
            }
            atomic_store_explicit(&cnt[e], off[e], memory_order_relaxed);
        }
        ind_lo_up[0] = sum_lo * 128u; ind_lo_up[1] = 1u; ind_lo_up[2] = 1u;
        ind_lo_dn[0] = sum_lo * 512u; ind_lo_dn[1] = 1u; ind_lo_dn[2] = 1u;
        ind_hi_up[0] = sum_hi * 8u;   ind_hi_up[1] = 1u; ind_hi_up[2] = 1u;
        ind_hi_dn[0] = sum_hi * 32u;  ind_hi_dn[1] = 1u; ind_hi_dn[2] = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint my_m0 = off[tid];
    uint my_c  = (tid < 255u ? off[tid + 1u] : total) - my_m0;
    if (my_c > 0u) {
        if (my_c <= p.split_c) {
            uint li = lo_off[tid];
            lo_exp[li] = tid;
            lo_m0[li]  = my_m0;
            lo_mc[li]  = my_c;
        } else {
            uint nt = hi_nt[tid];
            uint t0 = hi_off[tid];
            for (uint ti = 0u; ti < nt; ++ti) {
                uint ms = my_m0 + ti * tm;
                hi_exp[t0 + ti] = tid;
                hi_m0[t0 + ti]  = ms;
                hi_mc[t0 + ti]  = min(tm, my_c - ti * tm);
            }
            uint covered = nt * tm;
            if (covered < my_c) {
                uint li = lo_off[tid];
                lo_exp[li] = tid;
                lo_m0[li]  = my_m0 + covered;
                lo_mc[li]  = my_c - covered;
            }
        }
    }

    for (uint i = tid; i < total; i += 256u) {
        uint e = indices[i];
        uint dst = atomic_fetch_add_explicit(&cnt[e], 1u, memory_order_relaxed);
        sorted_tok[dst] = i / p.topk;
        inv_pos[i] = dst;
    }
}

template <uint CNT>
static inline void moe_sb_up_lo_impl(
    device const bfloat* x,
    device const bfloat* g0,
    device const bfloat* u0,
    device const uint32_t* sorted_tok,
    uint m0, uint n0, uint lane,
    device bfloat* act_packed
) {
    uint tl[CNT];
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < CNT; ++c) tl[c] = sorted_tok[m0 + c];
    float ag[CNT], au[CNT];
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < CNT; ++c) { ag[c] = 0.0f; au[c] = 0.0f; }

    for (uint k = lane * 8u; k < 2048u; k += 256u) {
        ulong2 wg = *(device const ulong2*)(g0 + k);
        ulong2 wu = *(device const ulong2*)(u0 + k);
        float4 fg0 = float4(as_type<bfloat4>(wg.x)), fg1 = float4(as_type<bfloat4>(wg.y));
        float4 fu0 = float4(as_type<bfloat4>(wu.x)), fu1 = float4(as_type<bfloat4>(wu.y));
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < CNT; ++c) {
            ulong2 xr = *(device const ulong2*)(x + (uint64_t)tl[c] * 2048u + k);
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
            act_packed[(uint64_t)(m0 + c) * 512u + n0] = (bfloat)(silu_f32(float((bfloat)gs)) * float((bfloat)us));
        }
    }
}

// Dispatch: indirect ind_lo_up = (n_lo * 128, 1, 1), tg = (128, 1, 1) (SG=4, TM=1)
kernel void moe_sb_up_lo(
    device const bfloat* x            [[buffer(0)]],
    device const bfloat* w_gate_up    [[buffer(1)]],
    device const uint32_t* sorted_tok [[buffer(2)]],
    device const uint32_t* lo_exp     [[buffer(3)]],
    device const uint32_t* lo_m0      [[buffer(4)]],
    device const uint32_t* lo_mc      [[buffer(5)]],
    device bfloat* act_packed         [[buffer(6)]],
    uint tgid                         [[threadgroup_position_in_grid]],
    uint num_tgs                      [[threadgroups_per_grid]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    uint flat = stripe_tile_id(tgid, num_tgs);
    uint u = flat >> 7;
    uint n_tile = flat & 127u;
    uint e  = lo_exp[u];
    uint m0 = lo_m0[u];
    uint mc = lo_mc[u];
    uint n0 = n_tile * 4u + sg;
    device const bfloat* we = w_gate_up + (uint64_t)e * 1024ull * 2048ull;
    device const bfloat* g0 = we + (uint64_t)n0 * 2048u;
    device const bfloat* u0 = we + (uint64_t)(512u + n0) * 2048u;

    if (mc == 1u)      moe_sb_up_lo_impl<1u>(x, g0, u0, sorted_tok, m0, n0, lane, act_packed);
    else if (mc == 2u) moe_sb_up_lo_impl<2u>(x, g0, u0, sorted_tok, m0, n0, lane, act_packed);
    else if (mc == 3u) moe_sb_up_lo_impl<3u>(x, g0, u0, sorted_tok, m0, n0, lane, act_packed);
    else if (mc == 4u) moe_sb_up_lo_impl<4u>(x, g0, u0, sorted_tok, m0, n0, lane, act_packed);
    else if (mc == 5u) moe_sb_up_lo_impl<5u>(x, g0, u0, sorted_tok, m0, n0, lane, act_packed);
    else if (mc == 6u) moe_sb_up_lo_impl<6u>(x, g0, u0, sorted_tok, m0, n0, lane, act_packed);
    else if (mc == 7u)  moe_sb_up_lo_impl<7u>(x, g0, u0, sorted_tok, m0, n0, lane, act_packed);
    else if (mc == 8u)  moe_sb_up_lo_impl<8u>(x, g0, u0, sorted_tok, m0, n0, lane, act_packed);
    else if (mc == 9u)  moe_sb_up_lo_impl<9u>(x, g0, u0, sorted_tok, m0, n0, lane, act_packed);
    else if (mc == 10u) moe_sb_up_lo_impl<10u>(x, g0, u0, sorted_tok, m0, n0, lane, act_packed);
    else if (mc == 11u) moe_sb_up_lo_impl<11u>(x, g0, u0, sorted_tok, m0, n0, lane, act_packed);
    else if (mc == 12u) moe_sb_up_lo_impl<12u>(x, g0, u0, sorted_tok, m0, n0, lane, act_packed);
    else {
        uint off = 0u;
        while (off + 12u <= mc) { moe_sb_up_lo_impl<12u>(x, g0, u0, sorted_tok, m0 + off, n0, lane, act_packed); off += 12u; }
        uint rem = mc - off;
        if (rem >= 8u) { moe_sb_up_lo_impl<8u>(x, g0, u0, sorted_tok, m0 + off, n0, lane, act_packed); off += 8u; rem = mc - off; }
        if (rem == 7u)      moe_sb_up_lo_impl<7u>(x, g0, u0, sorted_tok, m0 + off, n0, lane, act_packed);
        else if (rem == 6u) moe_sb_up_lo_impl<6u>(x, g0, u0, sorted_tok, m0 + off, n0, lane, act_packed);
        else if (rem == 5u) moe_sb_up_lo_impl<5u>(x, g0, u0, sorted_tok, m0 + off, n0, lane, act_packed);
        else if (rem == 4u) moe_sb_up_lo_impl<4u>(x, g0, u0, sorted_tok, m0 + off, n0, lane, act_packed);
        else if (rem == 3u) moe_sb_up_lo_impl<3u>(x, g0, u0, sorted_tok, m0 + off, n0, lane, act_packed);
        else if (rem == 2u) moe_sb_up_lo_impl<2u>(x, g0, u0, sorted_tok, m0 + off, n0, lane, act_packed);
        else if (rem == 1u) moe_sb_up_lo_impl<1u>(x, g0, u0, sorted_tok, m0 + off, n0, lane, act_packed);
    }
}

// Dispatch: indirect ind_lo_dn = (n_lo * 512, 1, 1), tg = (128, 1, 1) (SG=4, TM=1, reads W_down ONCE!)
kernel void moe_sb_dn_lo(
    device const bfloat* act_packed   [[buffer(0)]],
    device const bfloat* w_down       [[buffer(1)]],
    device const uint32_t* lo_exp     [[buffer(2)]],
    device const uint32_t* lo_m0      [[buffer(3)]],
    device const uint32_t* lo_mc      [[buffer(4)]],
    device bfloat* y_packed           [[buffer(5)]],
    uint tgid                         [[threadgroup_position_in_grid]],
    uint num_tgs                      [[threadgroups_per_grid]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    uint flat = stripe_tile_id(tgid, num_tgs);
    uint u = flat >> 9;
    uint h_tile = flat & 511u;
    uint e  = lo_exp[u];
    uint m0 = lo_m0[u];
    uint mc = lo_mc[u];
    uint h0 = h_tile * 4u + sg;
    device const bfloat* d0 = w_down + (uint64_t)e * 2048ull * 512ull + (uint64_t)h0 * 512u;

    uint k0 = lane * 8u;
    uint k1 = k0 + 256u;
    ulong2 w0_0 = *(device const ulong2*)(d0 + k0);
    ulong2 w0_1 = *(device const ulong2*)(d0 + k1);
    float4 f0_0a = float4(as_type<bfloat4>(w0_0.x)), f0_0b = float4(as_type<bfloat4>(w0_0.y));
    float4 f0_1a = float4(as_type<bfloat4>(w0_1.x)), f0_1b = float4(as_type<bfloat4>(w0_1.y));

    for (uint c = 0u; c < mc; ++c) {
        device const bfloat* ap = act_packed + (uint64_t)(m0 + c) * 512u;
        ulong2 a_0 = *(device const ulong2*)(ap + k0);
        ulong2 a_1 = *(device const ulong2*)(ap + k1);
        float4 x0a = float4(as_type<bfloat4>(a_0.x)), x0b = float4(as_type<bfloat4>(a_0.y));
        float4 x1a = float4(as_type<bfloat4>(a_1.x)), x1b = float4(as_type<bfloat4>(a_1.y));
        float s0 = simd_sum(dot(f0_0a, x0a) + dot(f0_0b, x0b) + dot(f0_1a, x1a) + dot(f0_1b, x1b));
        if (lane == 0u) y_packed[(uint64_t)(m0 + c) * 2048u + h0] = (bfloat)s0;
    }
}


// Bit-exact small-batch MoE combine (shared expert added LAST -> identical FP32 sum order to moe_dn_combine_uf!)
kernel void moe_sb_combine_exact(
    device const bfloat* y_packed     [[buffer(0)]], // [R * 8, 2048]
    device const uint32_t* inv_pos    [[buffer(1)]], // [R * 8]
    device const bfloat* scores       [[buffer(2)]], // [R * 8]
    device const bfloat* sh_out       [[buffer(3)]], // [R, 2048]
    device const bfloat* sh_gate      [[buffer(4)]], // [R]
    device bfloat* out                [[buffer(5)]], // [R, 2048]
    uint r                            [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]]
) {
    uint base_slot = r * 8u;
    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);
    for (uint k = 0u; k < 8u; ++k) {
        uint p_row = inv_pos[base_slot + k];
        float sc = float(scores[base_slot + k]);
        ulong2 yr = ((device const ulong2*)(y_packed + (uint64_t)p_row * 2048u))[tid];
        acc0 += float4(as_type<bfloat4>(yr.x)) * sc;
        acc1 += float4(as_type<bfloat4>(yr.y)) * sc;
    }
    float sg_val = float(sh_gate[r]);
    ulong2 sh_raw = ((device const ulong2*)(sh_out + (uint64_t)r * 2048u))[tid];
    acc0 += float4(as_type<bfloat4>(sh_raw.x)) * sg_val;
    acc1 += float4(as_type<bfloat4>(sh_raw.y)) * sg_val;
    device bfloat* dst = out + (uint64_t)r * 2048u + tid * 8u;
    *(device bfloat4*)(dst)      = bfloat4((bfloat)acc0.x, (bfloat)acc0.y, (bfloat)acc0.z, (bfloat)acc0.w);
    *(device bfloat4*)(dst + 4u) = bfloat4((bfloat)acc1.x, (bfloat)acc1.y, (bfloat)acc1.z, (bfloat)acc1.w);
}


// ============================================================================
// Move 37 R6 Proven Winners:
//   1. 8.125 KB 3-TG/Core 4-SG BM=32 BN=32 BK=128 Direct-Gather BF16 MoE (-16.2ms @ 4K)
//   2. Lean 16.25 KB (2-TG/Core) GDN WY c32 Stage 1 + dv=32 Stage 2 (-18.9ms @ 4K, arbitrary chk_r!)
// ============================================================================

// R6-3. Lean 16.25 KB (2-TG/core) Chunkwise C=32 WY GDN Stage 1 & Stage 2 (arbitrary exact chk_r!)
struct GdnWyC32Params {
    uint32_t B;
    uint32_t num_chunks;
    uint32_t chk_r;
    uint32_t pad;
};

static inline void gdn_wy_chunk_bounds(uint c, constant GdnWyC32Params& p, thread uint& t0, thread uint& len) {
    uint c_chk = (p.chk_r > 0u) ? ((p.chk_r + 31u) >> 5) : 0xFFFFFFFFu;
    uint t1;
    if (p.chk_r == 0u || c < c_chk) {
        t0 = c * 32u;
        t1 = min(t0 + 32u, (p.chk_r > 0u) ? p.chk_r : p.B);
    } else {
        t0 = p.chk_r + (c - c_chk) * 32u;
        t1 = min(t0 + 32u, p.B);
    }
    len = (t1 > t0) ? (t1 - t0) : 0u;
}

kernel void gdn_wy_stage1_c32(
    device const bfloat* q_in  [[buffer(0)]],
    device const bfloat* k_in  [[buffer(1)]],
    device const bfloat* v_in  [[buffer(2)]],
    device const float2* gb_in [[buffer(3)]],
    device bfloat* w_out       [[buffer(4)]],
    device bfloat* u_out       [[buffer(5)]],
    device bfloat* qs_out      [[buffer(6)]],
    device bfloat* ks_out      [[buffer(7)]],
    device bfloat* p_out       [[buffer(8)]],
    device float*  gend_out    [[buffer(9)]],
    constant GdnWyC32Params& p [[buffer(10)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint hv = tgid.x, c = tgid.y;
    if (hv >= 32u || c >= p.num_chunks) return;
    uint hk = hv >> 1;
    uint t0 = 0u, len = 0u;
    gdn_wy_chunk_bounds(c, p, t0, len);
    uint64_t ch_idx = (uint64_t)c * 32u + hv;

    threadgroup uint  smK_raw[2048];
    threadgroup uint  smB_raw[2048];
    threadgroup float smL[32];
    threadgroup float smBeta[32];
    threadgroup bfloat* smK = (threadgroup bfloat*)smK_raw;
    threadgroup bfloat* smB = (threadgroup bfloat*)smB_raw;

    if (sg == 0u) {
        float lg = 0.0f, bt = 0.0f;
        if (lane < len) {
            float2 gb = gb_in[(uint64_t)(t0 + lane) * 32u + hv];
            lg = metal::fast::log2(max(gb.x, 1e-30f));
            bt = gb.y;
        }
        float cum_l = simd_prefix_inclusive_sum(lg);
        smL[lane] = cum_l;
        smBeta[lane] = bt;
        if (lane == len - 1u) gend_out[ch_idx] = metal::fast::exp2(cum_l);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float l_end = smL[len - 1u];
    device bfloat* qsdst = qs_out + ch_idx * 4096u;
    device bfloat* ksdst = ks_out + ch_idx * 4096u;
    for (uint r = sg; r < 32u; r += 4u) {
        float rl = smL[r];
        threadgroup bfloat4* dk = (threadgroup bfloat4*)(smK + r * 128u);
        threadgroup bfloat4* dq = (threadgroup bfloat4*)(smB + r * 128u);
        if (r < len) {
            uint64_t qk_off = (uint64_t)(t0 + r) * 2048u + hk * 128u;
            bfloat4 kv = ((device const bfloat4*)(k_in + qk_off))[lane];
            bfloat4 qv = ((device const bfloat4*)(q_in + qk_off))[lane];
            dk[lane] = kv;
            dq[lane] = qv;
            ((device bfloat4*)(qsdst + r * 128u))[lane] = bfloat4(float4(qv) * metal::fast::exp2(rl));
            ((device bfloat4*)(ksdst + r * 128u))[lane] = bfloat4(float4(kv) * metal::fast::exp2(l_end - rl));
        } else {
            dk[lane] = bfloat4(float4(0.0f));
            dq[lane] = bfloat4(float4(0.0f));
            ((device bfloat4*)(qsdst + r * 128u))[lane] = bfloat4(float4(0.0f));
            ((device bfloat4*)(ksdst + r * 128u))[lane] = bfloat4(float4(0.0f));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tK = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(smK, extents<int32_t, 128, 32>());
    auto tB = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(smB, extents<int32_t, 128, 32>());
    constexpr auto desc32 = matmul2d_descriptor(32, 32, 128, false, true, false);
    matmul2d<desc32, execution_simdgroups<4>> op32;

    {
        auto cQK = op32.get_destination_cooperative_tensor<decltype(tB), decltype(tK), float>();
        op32.run(tB, tK, cQK);
        device bfloat* pdst = p_out + ch_idx * 1024u;
        #pragma clang loop unroll(full)
        for (uint16_t k = 0; k < cQK.get_capacity(); ++k) {
            if (cQK.is_valid_element(k)) {
                auto idx = cQK.get_multidimensional_index(k);
                uint j = (uint)idx[0], i = (uint)idx[1];
                float val = (j <= i && i < len) ? (cQK[k] * metal::fast::exp2(smL[i] - smL[j])) : 0.0f;
                pdst[i * 32u + j] = (bfloat)val;
            }
        }
    }
    auto cKK = op32.get_destination_cooperative_tensor<decltype(tK), decltype(tK), float>();
    op32.run(tK, tK, cKK);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float*  smA = (threadgroup float*)smB_raw;
    threadgroup bfloat* smM = (threadgroup bfloat*)(smB_raw + 1024);
    #pragma clang loop unroll(full)
    for (uint16_t k = 0; k < cKK.get_capacity(); ++k) {
        if (cKK.is_valid_element(k)) {
            auto idx = cKK.get_multidimensional_index(k);
            uint j = (uint)idx[0], i = (uint)idx[1];
            smA[i * 32u + j] = (j < i && i < len) ? (smBeta[i] * metal::fast::exp2(smL[i] - smL[j]) * cKK[k]) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        uint j = lane;
        float m_col[32];
        for (uint i = 0u; i < 32u; ++i) m_col[i] = 0.0f;
        m_col[j] = 1.0f;
        for (uint i = j + 1u; i < 32u; ++i) {
            float acc = 0.0f;
            for (uint m = j; m < i; ++m) acc = fma(smA[i * 32u + m], m_col[m], acc);
            m_col[i] = -acc;
        }
        for (uint i = 0u; i < 32u; ++i) smM[i * 32u + j] = (bfloat)m_col[i];
    }
    for (uint r = sg; r < 32u; r += 4u) {
        float wk = smBeta[r] * metal::fast::exp2(smL[r]);
        threadgroup bfloat4* dk = (threadgroup bfloat4*)(smK + r * 128u);
        dk[lane] = bfloat4(float4(dk[lane]) * wk);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tM = tensor<threadgroup bfloat, extents<int32_t, 32, 32>, tensor_inline>(smM, extents<int32_t, 32, 32>());
    constexpr auto descMU = matmul2d_descriptor(32, 128, 32, false, false, false);
    matmul2d<descMU, execution_simdgroups<4>> opMU;

    {
        auto cW = opMU.get_destination_cooperative_tensor<decltype(tM), decltype(tK), float>();
        opMU.run(tM, tK, cW);
        device bfloat* wdst = w_out + ch_idx * 4096u;
        #pragma clang loop unroll(full)
        for (uint16_t k = 0; k < cW.get_capacity(); ++k) {
            if (cW.is_valid_element(k)) {
                auto idx = cW.get_multidimensional_index(k);
                wdst[(uint)idx[1] * 128u + (uint)idx[0]] = (bfloat)cW[k];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = sg; r < 32u; r += 4u) {
        float br = smBeta[r];
        threadgroup bfloat4* dv = (threadgroup bfloat4*)(smK + r * 128u);
        if (r < len) {
            uint64_t v_off = (uint64_t)(t0 + r) * 4096u + hv * 128u;
            dv[lane] = bfloat4(float4(((device const bfloat4*)(v_in + v_off))[lane]) * br);
        } else {
            dv[lane] = bfloat4(float4(0.0f));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        auto cU = opMU.get_destination_cooperative_tensor<decltype(tM), decltype(tK), float>();
        opMU.run(tM, tK, cU);
        device bfloat* udst = u_out + ch_idx * 4096u;
        #pragma clang loop unroll(full)
        for (uint16_t k = 0; k < cU.get_capacity(); ++k) {
            if (cU.is_valid_element(k)) {
                auto idx = cU.get_multidimensional_index(k);
                udst[(uint)idx[1] * 128u + (uint)idx[0]] = (bfloat)cU[k];
            }
        }
    }
}

kernel void gdn_wy_stage2_c32(
    device bfloat* w_in        [[buffer(0)]],
    device const bfloat* u_in  [[buffer(1)]],
    device bfloat* qs_in       [[buffer(2)]],
    device bfloat* ks_in       [[buffer(3)]],
    device bfloat* p_in        [[buffer(4)]],
    device const float* gend_in[[buffer(5)]],
    device const float* ssm_in [[buffer(6)]],
    device float* ssm_out      [[buffer(7)]],
    device float* ssm_chk_out  [[buffer(8)]],
    device bfloat* y_out       [[buffer(9)]],
    constant GdnWyC32Params& p [[buffer(10)]],
    uint2 tgid                 [[threadgroup_position_in_grid]]
) {
    uint dv_tile = tgid.x;
    uint hv = tgid.y;
    if (dv_tile >= 4u || hv >= 32u) return;
    uint dv0 = dv_tile * 32u;
    uint c_chk = (p.chk_r > 0u) ? ((p.chk_r + 31u) >> 5) : 0u;

    uint64_t s_off = ((uint64_t)hv * 128u + dv0) * 128u;
    device const float* sin_sub = ssm_in + s_off;
    device float* sout_sub = ssm_out + s_off;
    device float* schk_sub = ssm_chk_out + s_off;

    threadgroup bfloat smS[32 * 128];
    threadgroup bfloat smUt[32 * 32];
    auto tSmS  = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(smS,  extents<int32_t, 128, 32>());
    auto tSmUt = tensor<threadgroup bfloat, extents<int32_t, 32,  32>, tensor_inline>(smUt, extents<int32_t, 32,  32>());

    constexpr auto descWS  = matmul2d_descriptor(32, 32,  128, false, true,  false);
    constexpr auto descPU  = matmul2d_descriptor(32, 32,  32,  false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto descUpd = matmul2d_descriptor(32, 128, 32,  true,  false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descWS,  execution_simdgroups<4>> opWS;
    matmul2d<descPU,  execution_simdgroups<4>> opPU;
    matmul2d<descUpd, execution_simdgroups<4>> opUpd;

    auto tDummyK = tensor<device bfloat, extents<int32_t, 128, 32>, tensor_inline>(ks_in, extents<int32_t, 128, 32>());
    auto cS = opUpd.get_destination_cooperative_tensor<decltype(tSmUt), decltype(tDummyK), float>();
    #pragma clang loop unroll(full)
    for (uint16_t k = 0; k < cS.get_capacity(); ++k) {
        if (cS.is_valid_element(k)) {
            auto idx = cS.get_multidimensional_index(k);
            cS[k] = sin_sub[(uint)idx[1] * 128u + (uint)idx[0]];
        }
    }

    for (uint c = 0u; c < p.num_chunks; ++c) {
        uint t0 = 0u, len = 0u;
        gdn_wy_chunk_bounds(c, p, t0, len);
        uint64_t ch_idx = (uint64_t)c * 32u + hv;

        #pragma clang loop unroll(full)
        for (uint16_t k = 0; k < cS.get_capacity(); ++k) {
            if (cS.is_valid_element(k)) {
                auto idx = cS.get_multidimensional_index(k);
                smS[(uint)idx[1] * 128u + (uint)idx[0]] = (bfloat)cS[k];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tW = tensor<device bfloat, extents<int32_t, 128, 32>, tensor_inline>(w_in + ch_idx * 4096u, extents<int32_t, 128, 32>());
        auto cWS = opWS.get_destination_cooperative_tensor<decltype(tW), decltype(tSmS), float>();
        opWS.run(tW, tSmS, cWS);
        device const bfloat* u_ptr = u_in + ch_idx * 4096u;
        #pragma clang loop unroll(full)
        for (uint16_t k = 0; k < cWS.get_capacity(); ++k) {
            if (cWS.is_valid_element(k)) {
                auto idx = cWS.get_multidimensional_index(k);
                uint dvl = (uint)idx[0], i = (uint)idx[1];
                float ut = (i < len) ? ((float)u_ptr[i * 128u + dv0 + dvl] - cWS[k]) : 0.0f;
                smUt[i * 32u + dvl] = (bfloat)ut;
            }
        }

        auto tQs = tensor<device bfloat, extents<int32_t, 128, 32>, tensor_inline>(qs_in + ch_idx * 4096u, extents<int32_t, 128, 32>());
        auto cQS = opWS.get_destination_cooperative_tensor<decltype(tQs), decltype(tSmS), float>();
        opWS.run(tQs, tSmS, cQS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tP = tensor<device bfloat, extents<int32_t, 32, 32>, tensor_inline>(p_in + ch_idx * 1024u, extents<int32_t, 32, 32>());
        auto cY = opPU.get_destination_cooperative_tensor<decltype(tP), decltype(tSmUt), float>();
        #pragma clang loop unroll(full)
        for (uint16_t k = 0; k < cY.get_capacity(); ++k) if (cY.is_valid_element(k)) cY[k] = cQS[k];
        opPU.run(tP, tSmUt, cY);
        #pragma clang loop unroll(full)
        for (uint16_t k = 0; k < cY.get_capacity(); ++k) {
            if (cY.is_valid_element(k)) {
                auto idx = cY.get_multidimensional_index(k);
                uint dvl = (uint)idx[0], i = (uint)idx[1];
                if (i < len) y_out[(uint64_t)(t0 + i) * 4096u + hv * 128u + dv0 + dvl] = (bfloat)cY[k];
            }
        }

        float g_end = gend_in[ch_idx];
        #pragma clang loop unroll(full)
        for (uint16_t k = 0; k < cS.get_capacity(); ++k) if (cS.is_valid_element(k)) cS[k] *= g_end;
        auto tKs = tensor<device bfloat, extents<int32_t, 128, 32>, tensor_inline>(ks_in + ch_idx * 4096u, extents<int32_t, 128, 32>());
        opUpd.run(tSmUt, tKs, cS);

        if (c_chk != 0u && (c + 1u) == c_chk) {
            #pragma clang loop unroll(full)
            for (uint16_t k = 0; k < cS.get_capacity(); ++k) {
                if (cS.is_valid_element(k)) {
                    auto idx = cS.get_multidimensional_index(k);
                    schk_sub[(uint)idx[1] * 128u + (uint)idx[0]] = cS[k];
                }
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint16_t k = 0; k < cS.get_capacity(); ++k) {
        if (cS.is_valid_element(k)) {
            auto idx = cS.get_multidimensional_index(k);
            sout_sub[(uint)idx[1] * 128u + (uint)idx[0]] = cS[k];
        }
    }
}



// Move 37 R6: Direct-Gather 8-SG BM=128 BN=64 BK=64 Fused Gate+Up+SwiGLU NAX BF16 MoE!
// HALVES BF16 MoE weight DRAM reads (128.8 GB -> ~68 GB) vs BM=64 on 4K/16K prefill (avg 128-192 tok/expert)!
// 16.5 KB TGM (sm_x[128*64] = 16KB + sm_tok[128] = 512B -> 2 TG/core), ZERO gather pass, ZERO gu_packed DRAM!
// Dispatch: indirect ind_up = (num_tiles_m128 * 8, 1, 1), tg = (256, 1, 1)
kernel void moe_pf_up_nax_dg_m128(
    device const bfloat* x            [[buffer(0)]],
    device bfloat* w_gate_up          [[buffer(1)]],
    device const uint32_t* sorted_tok [[buffer(2)]],
    device const uint32_t* tile_exp   [[buffer(3)]],
    device const uint32_t* tile_m0    [[buffer(4)]],
    device const uint32_t* tile_mc    [[buffer(5)]],
    device bfloat* act_packed         [[buffer(6)]],
    uint tgid                         [[threadgroup_position_in_grid]],
    uint num_tgs                      [[threadgroups_per_grid]],
    uint tid                          [[thread_index_in_threadgroup]]
) {
    uint flat = stripe_tile_id(tgid, num_tgs);
    uint m_tile = flat >> 3;
    uint n_tile = flat & 7u;
    uint e  = tile_exp[m_tile];
    uint m0 = tile_m0[m_tile];
    uint mc = tile_mc[m_tile];
    int32_t n0 = (int32_t)(n_tile * 64u);

    threadgroup bfloat sm_x[128 * 64]; // 16.000 KiB EXACT -> 2 TGs/core on M5 Ultra (eliminated 512B sm_tok cliff!)
    uint l_col8 = (tid & 7u) * 8u; // 0, 8, ..., 56
    uint l_row0 = tid >> 3;        // 0..31
    uint64_t x_row_off[4];
    bool     row_valid[4];
    #pragma clang loop unroll(full)
    for (uint ri = 0u; ri < 4u; ++ri) {
        uint row = l_row0 + ri * 32u;
        bool ok = (row < mc);
        row_valid[ri] = ok;
        x_row_off[ri] = ok ? ((uint64_t)sorted_tok[m0 + row] * 2048ull + (uint64_t)l_col8) : 0ull;
    }

    constexpr auto desc = matmul2d_descriptor(
        128, 64, 64, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<8>> op;

    auto tX = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(sm_x, dextents<int32_t, 2>(64, 128));
    device bfloat* we = w_gate_up + (uint64_t)e * 1024ull * 2048ull;
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(we, dextents<int32_t, 2>(2048, 1024));
    auto mBg0 = tB.slice<64, 64>(0, n0);

    auto cGate = op.get_destination_cooperative_tensor<decltype(tX), decltype(mBg0), float>();
    auto cUp   = op.get_destination_cooperative_tensor<decltype(tX), decltype(mBg0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cGate.get_capacity(); ++i) {
        if (cGate.is_valid_element(i)) { cGate[i] = 0.0f; cUp[i] = 0.0f; }
    }

    // 256 threads load 128x64 bfloats = 1024 ulong2s = 4 ulong2 loads/thread using register-cached row offsets!
    for (int32_t k0 = 0; k0 < 2048; k0 += 64) {
        #pragma clang loop unroll(full)
        for (uint ri = 0u; ri < 4u; ++ri) {
            uint row = l_row0 + ri * 32u;
            ulong2 v = row_valid[ri]
                ? *(device const ulong2*)(x + x_row_off[ri] + (uint64_t)(uint)k0)
                : ulong2(0ull, 0ull);
            *(threadgroup ulong2*)(sm_x + row * 64u + l_col8) = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto mBg = tB.slice<64, 64>(k0, n0);
        auto mBu = tB.slice<64, 64>(k0, 512 + n0);
        op.run(tX, mBg, cGate);
        op.run(tX, mBu, cUp);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cGate.get_capacity(); ++i) {
        if (cGate.is_valid_element(i)) {
            auto idx = cGate.get_multidimensional_index(i);
            uint row = (uint)idx[1];
            int32_t col = n0 + (int32_t)idx[0];
            if (row < mc && col < 512) {
                float gv = float((bfloat)cGate[i]);
                float uv = float((bfloat)cUp[i]);
                act_packed[(uint64_t)(m0 + row) * 512u + (uint)col] = (bfloat)(silu_f32(gv) * uv);
            }
        }
    }
}


// ============================================================================
// Move 37 R7 Prefill Rockets:
//   1. gdn_wy_stage2_c32_dv16: 256 TGs (8 x 32 heads) = Full 80-Core Saturation, 5.0 KiB TGM!
//   2. flash_prefill_d256_nax_16k: 16.000 KiB exact (2 TGs/core!) BQ=32 BK=128 FA!
//   3. flash_prefill_d256_nax_bq64_16k: 16.000 KiB exact (2 TGs/core!) BQ=64 BK=64 FA!
// ============================================================================

// Dispatch: grid = (8, 32, 1), tg = (128, 1, 1) (256 TGs, 5.0 KiB TGM -> 3+ TGs/core!)
kernel void gdn_wy_stage2_c32_dv16(
    device bfloat* w_in        [[buffer(0)]],
    device const bfloat* u_in  [[buffer(1)]],
    device bfloat* qs_in       [[buffer(2)]],
    device bfloat* ks_in       [[buffer(3)]],
    device bfloat* p_in        [[buffer(4)]],
    device const float* gend_in[[buffer(5)]],
    device const float* ssm_in [[buffer(6)]],
    device float* ssm_out      [[buffer(7)]],
    device float* ssm_chk_out  [[buffer(8)]],
    device bfloat* y_out       [[buffer(9)]],
    constant GdnWyC32Params& p [[buffer(10)]],
    uint2 tgid                 [[threadgroup_position_in_grid]]
) {
    uint dv_tile = tgid.x;
    uint hv = tgid.y;
    if (dv_tile >= 8u || hv >= 32u) return;
    uint dv0 = dv_tile * 16u;
    uint c_chk = (p.chk_r > 0u) ? ((p.chk_r + 31u) >> 5) : 0u;

    uint64_t s_off = ((uint64_t)hv * 128u + dv0) * 128u;
    device const float* sin_sub = ssm_in + s_off;
    device float* sout_sub = ssm_out + s_off;
    device float* schk_sub = ssm_chk_out + s_off;

    threadgroup bfloat smS[16 * 128];  // 4.0 KiB
    threadgroup bfloat smUt[32 * 16];  // 1.0 KiB -> Total = 5.0 KiB!
    auto tSmS  = tensor<threadgroup bfloat, extents<int32_t, 128, 16>, tensor_inline>(smS,  extents<int32_t, 128, 16>());
    auto tSmUt = tensor<threadgroup bfloat, extents<int32_t, 16,  32>, tensor_inline>(smUt, extents<int32_t, 16,  32>());

    constexpr auto descWS  = matmul2d_descriptor(32, 16,  128, false, true,  false);
    constexpr auto descPU  = matmul2d_descriptor(32, 16,  32,  false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto descUpd = matmul2d_descriptor(16, 128, 32,  true,  false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descWS,  execution_simdgroups<4>> opWS;
    matmul2d<descPU,  execution_simdgroups<4>> opPU;
    matmul2d<descUpd, execution_simdgroups<4>> opUpd;

    auto tDummyK = tensor<device bfloat, extents<int32_t, 128, 32>, tensor_inline>(ks_in, extents<int32_t, 128, 32>());
    auto cS = opUpd.get_destination_cooperative_tensor<decltype(tSmUt), decltype(tDummyK), float>();
    #pragma clang loop unroll(full)
    for (uint16_t k = 0; k < cS.get_capacity(); ++k) {
        if (cS.is_valid_element(k)) {
            auto idx = cS.get_multidimensional_index(k);
            cS[k] = sin_sub[(uint)idx[1] * 128u + (uint)idx[0]];
        }
    }

    for (uint c = 0u; c < p.num_chunks; ++c) {
        uint t0 = 0u, len = 0u;
        gdn_wy_chunk_bounds(c, p, t0, len);
        uint64_t ch_idx = (uint64_t)c * 32u + hv;

        #pragma clang loop unroll(full)
        for (uint16_t k = 0; k < cS.get_capacity(); ++k) {
            if (cS.is_valid_element(k)) {
                auto idx = cS.get_multidimensional_index(k);
                smS[(uint)idx[1] * 128u + (uint)idx[0]] = (bfloat)cS[k];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tW = tensor<device bfloat, extents<int32_t, 128, 32>, tensor_inline>(w_in + ch_idx * 4096u, extents<int32_t, 128, 32>());
        auto cWS = opWS.get_destination_cooperative_tensor<decltype(tW), decltype(tSmS), float>();
        opWS.run(tW, tSmS, cWS);
        device const bfloat* u_ptr = u_in + ch_idx * 4096u;
        #pragma clang loop unroll(full)
        for (uint16_t k = 0; k < cWS.get_capacity(); ++k) {
            if (cWS.is_valid_element(k)) {
                auto idx = cWS.get_multidimensional_index(k);
                uint dvl = (uint)idx[0], i = (uint)idx[1];
                float ut = (i < len) ? ((float)u_ptr[i * 128u + dv0 + dvl] - cWS[k]) : 0.0f;
                smUt[i * 16u + dvl] = (bfloat)ut;
            }
        }

        auto tQs = tensor<device bfloat, extents<int32_t, 128, 32>, tensor_inline>(qs_in + ch_idx * 4096u, extents<int32_t, 128, 32>());
        auto cQS = opWS.get_destination_cooperative_tensor<decltype(tQs), decltype(tSmS), float>();
        opWS.run(tQs, tSmS, cQS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tP = tensor<device bfloat, extents<int32_t, 32, 32>, tensor_inline>(p_in + ch_idx * 1024u, extents<int32_t, 32, 32>());
        auto cY = opPU.get_destination_cooperative_tensor<decltype(tP), decltype(tSmUt), float>();
        #pragma clang loop unroll(full)
        for (uint16_t k = 0; k < cY.get_capacity(); ++k) if (cY.is_valid_element(k)) cY[k] = cQS[k];
        opPU.run(tP, tSmUt, cY);
        #pragma clang loop unroll(full)
        for (uint16_t k = 0; k < cY.get_capacity(); ++k) {
            if (cY.is_valid_element(k)) {
                auto idx = cY.get_multidimensional_index(k);
                uint dvl = (uint)idx[0], i = (uint)idx[1];
                if (i < len) y_out[(uint64_t)(t0 + i) * 4096u + hv * 128u + dv0 + dvl] = (bfloat)cY[k];
            }
        }

        float g_end = gend_in[ch_idx];
        #pragma clang loop unroll(full)
        for (uint16_t k = 0; k < cS.get_capacity(); ++k) if (cS.is_valid_element(k)) cS[k] *= g_end;
        auto tKs = tensor<device bfloat, extents<int32_t, 128, 32>, tensor_inline>(ks_in + ch_idx * 4096u, extents<int32_t, 128, 32>());
        opUpd.run(tSmUt, tKs, cS);

        if (c_chk != 0u && (c + 1u) == c_chk) {
            #pragma clang loop unroll(full)
            for (uint16_t k = 0; k < cS.get_capacity(); ++k) {
                if (cS.is_valid_element(k)) {
                    auto idx = cS.get_multidimensional_index(k);
                    schk_sub[(uint)idx[1] * 128u + (uint)idx[0]] = cS[k];
                }
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint16_t k = 0; k < cS.get_capacity(); ++k) {
        if (cS.is_valid_element(k)) {
            auto idx = cS.get_multidimensional_index(k);
            sout_sub[(uint)idx[1] * 128u + (uint)idx[0]] = cS[k];
        }
    }
}

// 16.000 KiB EXACT (2 TGs/core!) BQ=32 BK=128 8-SG NAX FlashPrefill D=256!
// Union aliases sm.s[32*128] (16 KB) with sm.d.{p[32*128], alpha[32], l_out[32], any_rescale} (8.45 KB)!
// m_i and l_i are 100% register-resident per thread!
// Dispatch: grid = (2, ceil(R/4), 1), tg = (256, 1, 1)
kernel void flash_prefill_d256_nax_16k(
    device bfloat* q_in               [[buffer(0)]],
    device const bfloat* k_cache      [[buffer(1)]],
    device const bfloat* v_cache      [[buffer(2)]],
    device const bfloat* gate_in      [[buffer(3)]],
    device bfloat* attn_out           [[buffer(4)]],
    constant FlashPrefillParams& p    [[buffer(5)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]]
) {
    uint hkv = tgid.x;
    uint r0  = tgid.y * 4u;
    if (hkv >= 2u || r0 >= p.R) return;
    uint rc = min(4u, p.R - r0);
    uint q_rows = rc * 8u;
    uint max_kv_end = p.past_len + r0 + rc;
    constexpr float LOG2E = 1.4426950408889634f;
    float scale_log2 = p.scale * LOG2E;

    union Fa16K {
        float s[32 * 128]; // 16,384 B exact!
        struct {
            bfloat p[32 * 128]; // 8,192 B
            float  alpha[32];   // 128 B
            float  l_out[32];   // 128 B
            uint   any_rescale; // 4 B
        } d;
    };
    threadgroup Fa16K sm;

    constexpr auto qk_desc = matmul2d_descriptor(32, 128, 256, false, true, false);
    matmul2d<qk_desc, execution_simdgroups<8>> op_qk;
    constexpr auto pv_desc = matmul2d_descriptor(32, 128, 128, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroups<8>> op_pv;

    device bfloat* q_base = q_in + ((uint64_t)hkv * p.R + r0) * 8ull * 256ull;
    auto tQ     = tensor<device bfloat,      dextents<int32_t, 2>, tensor_inline>(q_base, dextents<int32_t, 2>(256, (int32_t)q_rows));
    auto tK_all = tensor<device bfloat,      dextents<int32_t, 2>, tensor_inline>((device bfloat*)k_cache, dextents<int32_t, 2>(512, (int32_t)max_kv_end));
    auto tV_all = tensor<device bfloat,      dextents<int32_t, 2>, tensor_inline>((device bfloat*)v_cache, dextents<int32_t, 2>(512, (int32_t)max_kv_end));
    auto tP     = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(sm.d.p, dextents<int32_t, 2>(128, 32));

    auto mV0_init = tV_all.slice<128, 128>((int32_t)(hkv * 256u), 0);
    auto cO0 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(mV0_init), float>();
    auto cO1 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(mV0_init), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
        if (cO0.is_valid_element(i)) { cO0[i] = 0.0f; cO1[i] = 0.0f; }
    }

    uint qr = tid >> 3;
    uint col0 = (tid & 7u) * 16u;
    uint ro = qr >> 3;
    uint causal_lim = p.past_len + r0 + ro + 1u;
    float m_old = -INFINITY;
    float l_old = 0.0f;

    for (uint t_base = 0u; t_base < max_kv_end; t_base += 128u) {
        auto mK = tK_all.slice<256, 128>((int32_t)(hkv * 256u), (int32_t)t_base);
        auto cS = op_qk.get_destination_cooperative_tensor<decltype(tQ), decltype(mK), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) cS[i] = 0.0f;
        }
        op_qk.run(tQ, mK, cS);
        if (t_base > 0u) threadgroup_barrier(mem_flags::mem_threadgroup); // prev PV done reading sm.d.p!
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                auto idx = cS.get_multidimensional_index(i);
                sm.s[(uint)idx[1] * 128u + (uint)idx[0]] = cS[i] * scale_log2;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool full_unmasked = (t_base + 128u <= p.past_len + r0 + 1u) && (qr < q_rows);
        float vals[16];
        float m_loc = -INFINITY;
        if (full_unmasked) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 16u; ++j) {
                float s = sm.s[qr * 128u + col0 + j];
                vals[j] = s;
                m_loc = max(m_loc, s);
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 16u; ++j) {
                float s = (t_base + col0 + j < causal_lim && qr < q_rows) ? sm.s[qr * 128u + col0 + j] : -INFINITY;
                vals[j] = s;
                m_loc = max(m_loc, s);
            }
        }
        float m_blk = max(m_loc, simd_shuffle_xor(m_loc, 1));
        m_blk = max(m_blk, simd_shuffle_xor(m_blk, 2));
        m_blk = max(m_blk, simd_shuffle_xor(m_blk, 4));
        float m_new = max(m_old, m_blk);
        float alpha = (m_old == -INFINITY) ? 0.0f : ((m_new == m_old) ? 1.0f : metal::fast::exp2(m_old - m_new));
        float l_loc = 0.0f;
        bfloat pb[16];
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 16u; ++j) {
            float s = vals[j];
            float pr = (s == -INFINITY) ? 0.0f : metal::fast::exp2(s - m_new);
            pb[j] = (bfloat)pr;
            l_loc += pr;
        }
        float l_blk = l_loc + simd_shuffle_xor(l_loc, 1);
        l_blk += simd_shuffle_xor(l_blk, 2);
        l_blk += simd_shuffle_xor(l_blk, 4);
        m_old = m_new;
        l_old = l_old * alpha + l_blk;

        threadgroup_barrier(mem_flags::mem_threadgroup); // All SGs finished reading sm.s -> safe to write sm.d!
        if (tid == 0u) sm.d.any_rescale = 0u;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 16u; ++j) sm.d.p[qr * 128u + col0 + j] = pb[j];
        if ((tid & 7u) == 0u) {
            sm.d.alpha[qr] = alpha;
            if (alpha != 1.0f && t_base > 0u) sm.d.any_rescale = 1u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sm.d.any_rescale != 0u) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
                if (cO0.is_valid_element(i)) {
                    auto idx = cO0.get_multidimensional_index(i);
                    float a = sm.d.alpha[(uint)idx[1]];
                    cO0[i] *= a; cO1[i] *= a;
                }
            }
        }
        auto mV0 = tV_all.slice<128, 128>((int32_t)(hkv * 256u),        (int32_t)t_base);
        auto mV1 = tV_all.slice<128, 128>((int32_t)(hkv * 256u + 128u), (int32_t)t_base);
        op_pv.run(tP, mV0, cO0);
        op_pv.run(tP, mV1, cO1);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((tid & 7u) == 0u) sm.d.l_out[qr] = l_old;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto store_chunk = [&](auto& cO, uint col_base) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
            if (cO.is_valid_element(i)) {
                auto idx = cO.get_multidimensional_index(i);
                uint qrow = (uint)idx[1];
                uint ro_i = qrow >> 3;
                if (ro_i < rc) {
                    uint hq = hkv * 8u + (qrow & 7u);
                    uint col = col_base + (uint)idx[0];
                    float inv_l = (sm.d.l_out[qrow] > 0.0f) ? (1.0f / sm.d.l_out[qrow]) : 0.0f;
                    float o_val = float((bfloat)(cO[i] * inv_l));
                    uint64_t o_idx = ((uint64_t)(r0 + ro_i) * 16u + hq) * 256u + col;
                    float g_val = float(gate_in[o_idx]);
                    attn_out[o_idx] = (bfloat)(o_val * sigmoid_f32(g_val));
                }
            }
        }
    };
    store_chunk(cO0, 0u);
    store_chunk(cO1, 128u);
}

// 16.000 KiB EXACT (2 TGs/core!) BQ=64 BK=64 8-SG NAX FlashPrefill D=256 (Half KV Traffic vs BQ=32!)
// Dispatch: grid = (2, ceil(R/8), 1), tg = (256, 1, 1)
kernel void flash_prefill_d256_nax_bq64_16k(
    device bfloat* q_in               [[buffer(0)]],
    device const bfloat* k_cache      [[buffer(1)]],
    device const bfloat* v_cache      [[buffer(2)]],
    device const bfloat* gate_in      [[buffer(3)]],
    device bfloat* attn_out           [[buffer(4)]],
    constant FlashPrefillParams& p    [[buffer(5)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]]
) {
    uint hkv = tgid.x;
    uint r0  = tgid.y * 8u;
    if (hkv >= 2u || r0 >= p.R) return;
    uint rc = min(8u, p.R - r0);
    uint q_rows = rc * 8u;
    uint max_kv_end = p.past_len + r0 + rc;
    constexpr float LOG2E = 1.4426950408889634f;
    float scale_log2 = p.scale * LOG2E;

    union Fa64_16K {
        float s[64 * 64]; // 16,384 B exact!
        struct {
            bfloat p[64 * 64]; // 8,192 B
            float  alpha[64];  // 256 B
            float  l_out[64];  // 256 B
            uint   any_rescale;// 4 B
        } d;
    };
    threadgroup Fa64_16K sm;

    constexpr auto qk_desc = matmul2d_descriptor(64, 64, 256, false, true, false);
    matmul2d<qk_desc, execution_simdgroups<8>> op_qk;
    constexpr auto pv_desc = matmul2d_descriptor(64, 128, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroups<8>> op_pv;

    device bfloat* q_base = q_in + ((uint64_t)hkv * p.R + r0) * 8ull * 256ull;
    auto tQ     = tensor<device bfloat,      dextents<int32_t, 2>, tensor_inline>(q_base, dextents<int32_t, 2>(256, (int32_t)q_rows));
    auto tK_all = tensor<device bfloat,      dextents<int32_t, 2>, tensor_inline>((device bfloat*)k_cache, dextents<int32_t, 2>(512, (int32_t)max_kv_end));
    auto tV_all = tensor<device bfloat,      dextents<int32_t, 2>, tensor_inline>((device bfloat*)v_cache, dextents<int32_t, 2>(512, (int32_t)max_kv_end));
    auto tP     = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(sm.d.p, dextents<int32_t, 2>(64, 64));

    auto mV0_init = tV_all.slice<128, 64>((int32_t)(hkv * 256u), 0);
    auto cO0 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(mV0_init), float>();
    auto cO1 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(mV0_init), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
        if (cO0.is_valid_element(i)) { cO0[i] = 0.0f; cO1[i] = 0.0f; }
    }

    uint qr = tid >> 2;
    uint col0 = (tid & 3u) * 16u;
    uint ro = qr >> 3;
    uint causal_lim = p.past_len + r0 + ro + 1u;
    float m_old = -INFINITY;
    float l_old = 0.0f;

    for (uint t_base = 0u; t_base < max_kv_end; t_base += 64u) {
        auto mK = tK_all.slice<256, 64>((int32_t)(hkv * 256u), (int32_t)t_base);
        auto cS = op_qk.get_destination_cooperative_tensor<decltype(tQ), decltype(mK), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) cS[i] = 0.0f;
        }
        op_qk.run(tQ, mK, cS);
        if (t_base > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                auto idx = cS.get_multidimensional_index(i);
                sm.s[(uint)idx[1] * 64u + (uint)idx[0]] = cS[i] * scale_log2;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool full_unmasked = (t_base + 64u <= p.past_len + r0 + 1u) && (qr < q_rows);
        float vals[16];
        float m_loc = -INFINITY;
        if (full_unmasked) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 16u; ++j) {
                float s = sm.s[qr * 64u + col0 + j];
                vals[j] = s;
                m_loc = max(m_loc, s);
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 16u; ++j) {
                float s = (t_base + col0 + j < causal_lim && qr < q_rows) ? sm.s[qr * 64u + col0 + j] : -INFINITY;
                vals[j] = s;
                m_loc = max(m_loc, s);
            }
        }
        float m_blk = max(m_loc, simd_shuffle_xor(m_loc, 1));
        m_blk = max(m_blk, simd_shuffle_xor(m_blk, 2));
        float m_new = max(m_old, m_blk);
        float alpha = (m_old == -INFINITY) ? 0.0f : ((m_new == m_old) ? 1.0f : metal::fast::exp2(m_old - m_new));
        float l_loc = 0.0f;
        bfloat pb[16];
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 16u; ++j) {
            float s = vals[j];
            float pr = (s == -INFINITY) ? 0.0f : metal::fast::exp2(s - m_new);
            pb[j] = (bfloat)pr;
            l_loc += pr;
        }
        float l_blk = l_loc + simd_shuffle_xor(l_loc, 1);
        l_blk += simd_shuffle_xor(l_blk, 2);
        m_old = m_new;
        l_old = l_old * alpha + l_blk;

        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) sm.d.any_rescale = 0u;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 16u; ++j) sm.d.p[qr * 64u + col0 + j] = pb[j];
        if ((tid & 3u) == 0u) {
            sm.d.alpha[qr] = alpha;
            if (alpha != 1.0f && t_base > 0u) sm.d.any_rescale = 1u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sm.d.any_rescale != 0u) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
                if (cO0.is_valid_element(i)) {
                    auto idx = cO0.get_multidimensional_index(i);
                    float a = sm.d.alpha[(uint)idx[1]];
                    cO0[i] *= a; cO1[i] *= a;
                }
            }
        }
        auto mV0 = tV_all.slice<128, 64>((int32_t)(hkv * 256u),        (int32_t)t_base);
        auto mV1 = tV_all.slice<128, 64>((int32_t)(hkv * 256u + 128u), (int32_t)t_base);
        op_pv.run(tP, mV0, cO0);
        op_pv.run(tP, mV1, cO1);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((tid & 3u) == 0u) sm.d.l_out[qr] = l_old;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto store_chunk = [&](auto& cO, uint col_base) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
            if (cO.is_valid_element(i)) {
                auto idx = cO.get_multidimensional_index(i);
                uint qrow = (uint)idx[1];
                uint ro_i = qrow >> 3;
                if (ro_i < rc) {
                    uint hq = hkv * 8u + (qrow & 7u);
                    uint col = col_base + (uint)idx[0];
                    float inv_l = (sm.d.l_out[qrow] > 0.0f) ? (1.0f / sm.d.l_out[qrow]) : 0.0f;
                    float o_val = float((bfloat)(cO[i] * inv_l));
                    uint64_t o_idx = ((uint64_t)(r0 + ro_i) * 16u + hq) * 256u + col;
                    float g_val = float(gate_in[o_idx]);
                    attn_out[o_idx] = (bfloat)(o_val * sigmoid_f32(g_val));
                }
            }
        }
    };
    store_chunk(cO0, 0u);
    store_chunk(cO1, 128u);
}


// Move 37 R7 W2: 4-SG (128 thr) BQ=32 BK=64 12.4 KiB (2 TGs/core, ZERO reg spill, 2 barriers!) FlashPrefill D=256
// Dispatch: grid = (2, ceil(R/4), 1), tg = (128, 1, 1)
kernel void flash_prefill_d256_nax_4sg_bk64(
    device bfloat* q_in               [[buffer(0)]],
    device const bfloat* k_cache      [[buffer(1)]],
    device const bfloat* v_cache      [[buffer(2)]],
    device const bfloat* gate_in      [[buffer(3)]],
    device bfloat* attn_out           [[buffer(4)]],
    constant FlashPrefillParams& p    [[buffer(5)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]]
) {
    uint hkv = tgid.x;
    uint r0  = tgid.y * 4u;
    if (hkv >= 2u || r0 >= p.R) return;
    uint rc = min(4u, p.R - r0);
    uint q_rows = rc * 8u;
    uint max_kv_end = p.past_len + r0 + rc;
    constexpr float LOG2E = 1.4426950408889634f;
    float scale_log2 = p.scale * LOG2E;

    threadgroup float  sm_s[32 * 64]; // 8.0 KiB
    threadgroup bfloat sm_p[32 * 64]; // 4.0 KiB
    threadgroup float  sm_m[32];
    threadgroup float  sm_l[32];
    threadgroup float  sm_alpha[32];
    threadgroup uint   sm_any_rescale; // Total = 12.4 KiB -> 2+ TGs/core!

    if (tid < 32u) { sm_m[tid] = -INFINITY; sm_l[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto qk_desc = matmul2d_descriptor(32, 64, 256, false, true, false);
    matmul2d<qk_desc, execution_simdgroups<4>> op_qk;
    constexpr auto pv_desc = matmul2d_descriptor(32, 128, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroups<4>> op_pv;

    device bfloat* q_base = q_in + ((uint64_t)hkv * p.R + r0) * 8ull * 256ull;
    auto tQ     = tensor<device bfloat,      dextents<int32_t, 2>, tensor_inline>(q_base, dextents<int32_t, 2>(256, (int32_t)q_rows));
    auto tK_all = tensor<device bfloat,      dextents<int32_t, 2>, tensor_inline>((device bfloat*)k_cache, dextents<int32_t, 2>(512, (int32_t)max_kv_end));
    auto tV_all = tensor<device bfloat,      dextents<int32_t, 2>, tensor_inline>((device bfloat*)v_cache, dextents<int32_t, 2>(512, (int32_t)max_kv_end));
    auto tP     = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(sm_p, dextents<int32_t, 2>(64, 32));

    auto mV0_init = tV_all.slice<128, 64>((int32_t)(hkv * 256u), 0);
    auto cO0 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(mV0_init), float>();
    auto cO1 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(mV0_init), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
        if (cO0.is_valid_element(i)) { cO0[i] = 0.0f; cO1[i] = 0.0f; }
    }

    uint qr = tid >> 2;            // 0..31 (4 threads per row!)
    uint col0 = (tid & 3u) * 16u;  // 0, 16, 32, 48
    uint ro = qr >> 3;
    uint causal_lim = p.past_len + r0 + ro + 1u;

    for (uint t_base = 0u; t_base < max_kv_end; t_base += 64u) {
        if (tid == 0u) sm_any_rescale = 0u;
        auto mK = tK_all.slice<256, 64>((int32_t)(hkv * 256u), (int32_t)t_base);
        auto cS = op_qk.get_destination_cooperative_tensor<decltype(tQ), decltype(mK), float>();
        op_qk.run(tQ, mK, cS);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                auto idx = cS.get_multidimensional_index(i);
                sm_s[(uint)idx[1] * 64u + (uint)idx[0]] = cS[i] * scale_log2;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            bool full_unmasked = (t_base + 64u <= p.past_len + r0 + 1u) && (qr < q_rows);
            float vals[16];
            float m_loc = -INFINITY;
            if (full_unmasked) {
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 16u; ++j) {
                    float s = sm_s[qr * 64u + col0 + j];
                    vals[j] = s;
                    m_loc = max(m_loc, s);
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 16u; ++j) {
                    float s = (t_base + col0 + j < causal_lim && qr < q_rows) ? sm_s[qr * 64u + col0 + j] : -INFINITY;
                    vals[j] = s;
                    m_loc = max(m_loc, s);
                }
            }
            float m_blk = max(m_loc, simd_shuffle_xor(m_loc, 1));
            m_blk = max(m_blk, simd_shuffle_xor(m_blk, 2));
            float m_old = sm_m[qr];
            float m_new = max(m_old, m_blk);
            float alpha = (m_old == -INFINITY) ? 0.0f : ((m_new == m_old) ? 1.0f : metal::fast::exp2(m_old - m_new));
            float l_loc = 0.0f;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 16u; ++j) {
                float s = vals[j];
                float pr = (s == -INFINITY) ? 0.0f : metal::fast::exp2(s - m_new);
                sm_p[qr * 64u + col0 + j] = (bfloat)pr;
                l_loc += pr;
            }
            float l_blk = l_loc + simd_shuffle_xor(l_loc, 1);
            l_blk += simd_shuffle_xor(l_blk, 2);
            if ((tid & 3u) == 0u) {
                sm_m[qr] = m_new;
                sm_l[qr] = sm_l[qr] * alpha + l_blk;
                sm_alpha[qr] = alpha;
                if (alpha != 1.0f && t_base > 0u) sm_any_rescale = 1u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sm_any_rescale != 0u) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
                if (cO0.is_valid_element(i)) {
                    auto idx = cO0.get_multidimensional_index(i);
                    float a = sm_alpha[(uint)idx[1]];
                    cO0[i] *= a; cO1[i] *= a;
                }
            }
        }
        auto mV0 = tV_all.slice<128, 64>((int32_t)(hkv * 256u),        (int32_t)t_base);
        auto mV1 = tV_all.slice<128, 64>((int32_t)(hkv * 256u + 128u), (int32_t)t_base);
        op_pv.run(tP, mV0, cO0);
        op_pv.run(tP, mV1, cO1);
    }

    auto store_chunk = [&](auto& cO, uint col_base) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
            if (cO.is_valid_element(i)) {
                auto idx = cO.get_multidimensional_index(i);
                uint qrow = (uint)idx[1];
                uint ro_i = qrow >> 3;
                if (ro_i < rc) {
                    uint hq = hkv * 8u + (qrow & 7u);
                    uint col = col_base + (uint)idx[0];
                    float inv_l = (sm_l[qrow] > 0.0f) ? (1.0f / sm_l[qrow]) : 0.0f;
                    float o_val = float((bfloat)(cO[i] * inv_l));
                    uint64_t o_idx = ((uint64_t)(r0 + ro_i) * 16u + hq) * 256u + col;
                    float g_val = float(gate_in[o_idx]);
                    attn_out[o_idx] = (bfloat)(o_val * sigmoid_f32(g_val));
                }
            }
        }
    };
    store_chunk(cO0, 0u);
    store_chunk(cO1, 128u);
}

// Move 37 R7 W2: 4-SG (128 thr) BQ=32 BK=128 24.4 KiB 2-Barrier FlashPrefill D=256 (higher NAX util/SG!)
// Dispatch: grid = (2, ceil(R/4), 1), tg = (128, 1, 1)
kernel void flash_prefill_d256_nax_4sg_bk128(
    device bfloat* q_in               [[buffer(0)]],
    device const bfloat* k_cache      [[buffer(1)]],
    device const bfloat* v_cache      [[buffer(2)]],
    device const bfloat* gate_in      [[buffer(3)]],
    device bfloat* attn_out           [[buffer(4)]],
    constant FlashPrefillParams& p    [[buffer(5)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]]
) {
    uint hkv = tgid.x;
    uint r0  = tgid.y * 4u;
    if (hkv >= 2u || r0 >= p.R) return;
    uint rc = min(4u, p.R - r0);
    uint q_rows = rc * 8u;
    uint max_kv_end = p.past_len + r0 + rc;
    constexpr float LOG2E = 1.4426950408889634f;
    float scale_log2 = p.scale * LOG2E;

    threadgroup float  sm_s[32 * 128];
    threadgroup bfloat sm_p[32 * 128];
    threadgroup float  sm_m[32];
    threadgroup float  sm_l[32];
    threadgroup float  sm_alpha[32];
    threadgroup uint   sm_any_rescale;

    if (tid < 32u) { sm_m[tid] = -INFINITY; sm_l[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto qk_desc = matmul2d_descriptor(32, 128, 256, false, true, false);
    matmul2d<qk_desc, execution_simdgroups<4>> op_qk;
    constexpr auto pv_desc = matmul2d_descriptor(32, 128, 128, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroups<4>> op_pv;

    device bfloat* q_base = q_in + ((uint64_t)hkv * p.R + r0) * 8ull * 256ull;
    auto tQ     = tensor<device bfloat,      dextents<int32_t, 2>, tensor_inline>(q_base, dextents<int32_t, 2>(256, (int32_t)q_rows));
    auto tK_all = tensor<device bfloat,      dextents<int32_t, 2>, tensor_inline>((device bfloat*)k_cache, dextents<int32_t, 2>(512, (int32_t)max_kv_end));
    auto tV_all = tensor<device bfloat,      dextents<int32_t, 2>, tensor_inline>((device bfloat*)v_cache, dextents<int32_t, 2>(512, (int32_t)max_kv_end));
    auto tP     = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(sm_p, dextents<int32_t, 2>(128, 32));

    auto mV0_init = tV_all.slice<128, 128>((int32_t)(hkv * 256u), 0);
    auto cO0 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(mV0_init), float>();
    auto cO1 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(mV0_init), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
        if (cO0.is_valid_element(i)) { cO0[i] = 0.0f; cO1[i] = 0.0f; }
    }

    uint qr = tid >> 2;             // 0..31 (4 threads per row -> 32 cols/thr in 2 passes of 16!)
    uint col0 = (tid & 3u) * 32u;   // 0, 32, 64, 96
    uint ro = qr >> 3;
    uint causal_lim = p.past_len + r0 + ro + 1u;

    for (uint t_base = 0u; t_base < max_kv_end; t_base += 128u) {
        if (tid == 0u) sm_any_rescale = 0u;
        auto mK = tK_all.slice<256, 128>((int32_t)(hkv * 256u), (int32_t)t_base);
        auto cS = op_qk.get_destination_cooperative_tensor<decltype(tQ), decltype(mK), float>();
        op_qk.run(tQ, mK, cS);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                auto idx = cS.get_multidimensional_index(i);
                sm_s[(uint)idx[1] * 128u + (uint)idx[0]] = cS[i] * scale_log2;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            bool full_unmasked = (t_base + 128u <= p.past_len + r0 + 1u) && (qr < q_rows);
            float m_loc = -INFINITY;
            if (full_unmasked) {
                for (uint j = 0u; j < 32u; ++j) m_loc = max(m_loc, sm_s[qr * 128u + col0 + j]);
            } else {
                for (uint j = 0u; j < 32u; ++j) {
                    float s = (t_base + col0 + j < causal_lim && qr < q_rows) ? sm_s[qr * 128u + col0 + j] : -INFINITY;
                    m_loc = max(m_loc, s);
                }
            }
            float m_blk = max(m_loc, simd_shuffle_xor(m_loc, 1));
            m_blk = max(m_blk, simd_shuffle_xor(m_blk, 2));
            float m_old = sm_m[qr];
            float m_new = max(m_old, m_blk);
            float alpha = (m_old == -INFINITY) ? 0.0f : ((m_new == m_old) ? 1.0f : metal::fast::exp2(m_old - m_new));
            float l_loc = 0.0f;
            if (full_unmasked) {
                for (uint j = 0u; j < 32u; ++j) {
                    float pr = metal::fast::exp2(sm_s[qr * 128u + col0 + j] - m_new);
                    sm_p[qr * 128u + col0 + j] = (bfloat)pr;
                    l_loc += pr;
                }
            } else {
                for (uint j = 0u; j < 32u; ++j) {
                    float s = (t_base + col0 + j < causal_lim && qr < q_rows) ? sm_s[qr * 128u + col0 + j] : -INFINITY;
                    float pr = (s == -INFINITY) ? 0.0f : metal::fast::exp2(s - m_new);
                    sm_p[qr * 128u + col0 + j] = (bfloat)pr;
                    l_loc += pr;
                }
            }
            float l_blk = l_loc + simd_shuffle_xor(l_loc, 1);
            l_blk += simd_shuffle_xor(l_blk, 2);
            if ((tid & 3u) == 0u) {
                sm_m[qr] = m_new;
                sm_l[qr] = sm_l[qr] * alpha + l_blk;
                sm_alpha[qr] = alpha;
                if (alpha != 1.0f && t_base > 0u) sm_any_rescale = 1u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sm_any_rescale != 0u) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
                if (cO0.is_valid_element(i)) {
                    auto idx = cO0.get_multidimensional_index(i);
                    float a = sm_alpha[(uint)idx[1]];
                    cO0[i] *= a; cO1[i] *= a;
                }
            }
        }
        auto mV0 = tV_all.slice<128, 128>((int32_t)(hkv * 256u),        (int32_t)t_base);
        auto mV1 = tV_all.slice<128, 128>((int32_t)(hkv * 256u + 128u), (int32_t)t_base);
        op_pv.run(tP, mV0, cO0);
        op_pv.run(tP, mV1, cO1);
    }

    auto store_chunk = [&](auto& cO, uint col_base) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
            if (cO.is_valid_element(i)) {
                auto idx = cO.get_multidimensional_index(i);
                uint qrow = (uint)idx[1];
                uint ro_i = qrow >> 3;
                if (ro_i < rc) {
                    uint hq = hkv * 8u + (qrow & 7u);
                    uint col = col_base + (uint)idx[0];
                    float inv_l = (sm_l[qrow] > 0.0f) ? (1.0f / sm_l[qrow]) : 0.0f;
                    float o_val = float((bfloat)(cO[i] * inv_l));
                    uint64_t o_idx = ((uint64_t)(r0 + ro_i) * 16u + hq) * 256u + col;
                    float g_val = float(gate_in[o_idx]);
                    attn_out[o_idx] = (bfloat)(o_val * sigmoid_f32(g_val));
                }
            }
        }
    };
    store_chunk(cO0, 0u);
    store_chunk(cO1, 128u);
}


// Move 37 R7 W3: 4-SG (128 thr) 16.000 KiB EXACT (2 TGs/core = 256 thr/core, ZERO reg spill!) BQ=32 BK=128 FA!
// Dispatch: grid = (2, ceil(R/4), 1), tg = (128, 1, 1)
kernel void flash_prefill_d256_nax_4sg_bk128_16k(
    device bfloat* q_in               [[buffer(0)]],
    device const bfloat* k_cache      [[buffer(1)]],
    device const bfloat* v_cache      [[buffer(2)]],
    device const bfloat* gate_in      [[buffer(3)]],
    device bfloat* attn_out           [[buffer(4)]],
    constant FlashPrefillParams& p    [[buffer(5)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]]
) {
    uint hkv = tgid.x;
    uint r0  = tgid.y * 4u;
    if (hkv >= 2u || r0 >= p.R) return;
    uint rc = min(4u, p.R - r0);
    uint q_rows = rc * 8u;
    uint max_kv_end = p.past_len + r0 + rc;
    constexpr float LOG2E = 1.4426950408889634f;
    float scale_log2 = p.scale * LOG2E;

    union Fa4Sg16K {
        float s[32 * 128]; // 16,384 B exact!
        struct {
            bfloat p[32 * 128]; // 8,192 B
            float  alpha[32];   // 128 B
            float  l_out[32];   // 128 B
            uint   any_rescale; // 4 B
        } d;
    };
    threadgroup Fa4Sg16K sm;

    constexpr auto qk_desc = matmul2d_descriptor(32, 128, 256, false, true, false);
    matmul2d<qk_desc, execution_simdgroups<4>> op_qk;
    constexpr auto pv_desc = matmul2d_descriptor(32, 128, 128, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroups<4>> op_pv;

    device bfloat* q_base = q_in + ((uint64_t)hkv * p.R + r0) * 8ull * 256ull;
    auto tQ     = tensor<device bfloat,      dextents<int32_t, 2>, tensor_inline>(q_base, dextents<int32_t, 2>(256, (int32_t)q_rows));
    auto tK_all = tensor<device bfloat,      dextents<int32_t, 2>, tensor_inline>((device bfloat*)k_cache, dextents<int32_t, 2>(512, (int32_t)max_kv_end));
    auto tV_all = tensor<device bfloat,      dextents<int32_t, 2>, tensor_inline>((device bfloat*)v_cache, dextents<int32_t, 2>(512, (int32_t)max_kv_end));
    auto tP     = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(sm.d.p, dextents<int32_t, 2>(128, 32));

    auto mV0_init = tV_all.slice<128, 128>((int32_t)(hkv * 256u), 0);
    auto cO0 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(mV0_init), float>();
    auto cO1 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(mV0_init), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
        if (cO0.is_valid_element(i)) { cO0[i] = 0.0f; cO1[i] = 0.0f; }
    }

    uint qr = tid >> 2;
    uint col0 = (tid & 3u) * 32u;
    uint ro = qr >> 3;
    uint causal_lim = p.past_len + r0 + ro + 1u;
    float m_old = -INFINITY;
    float l_old = 0.0f;

    for (uint t_base = 0u; t_base < max_kv_end; t_base += 128u) {
        auto mK = tK_all.slice<256, 128>((int32_t)(hkv * 256u), (int32_t)t_base);
        auto cS = op_qk.get_destination_cooperative_tensor<decltype(tQ), decltype(mK), float>();
        op_qk.run(tQ, mK, cS);
        if (t_base > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                auto idx = cS.get_multidimensional_index(i);
                sm.s[(uint)idx[1] * 128u + (uint)idx[0]] = cS[i] * scale_log2;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool full_unmasked = (t_base + 128u <= p.past_len + r0 + 1u) && (qr < q_rows);
        float m_loc = -INFINITY;
        if (full_unmasked) {
            for (uint j = 0u; j < 32u; ++j) m_loc = max(m_loc, sm.s[qr * 128u + col0 + j]);
        } else {
            for (uint j = 0u; j < 32u; ++j) {
                float s = (t_base + col0 + j < causal_lim && qr < q_rows) ? sm.s[qr * 128u + col0 + j] : -INFINITY;
                m_loc = max(m_loc, s);
            }
        }
        float m_blk = max(m_loc, simd_shuffle_xor(m_loc, 1));
        m_blk = max(m_blk, simd_shuffle_xor(m_blk, 2));
        float m_new = max(m_old, m_blk);
        float alpha = (m_old == -INFINITY) ? 0.0f : ((m_new == m_old) ? 1.0f : metal::fast::exp2(m_old - m_new));
        float l_loc = 0.0f;
        bfloat pb[32];
        if (full_unmasked) {
            for (uint j = 0u; j < 32u; ++j) {
                float pr = metal::fast::exp2(sm.s[qr * 128u + col0 + j] - m_new);
                pb[j] = (bfloat)pr;
                l_loc += pr;
            }
        } else {
            for (uint j = 0u; j < 32u; ++j) {
                float s = (t_base + col0 + j < causal_lim && qr < q_rows) ? sm.s[qr * 128u + col0 + j] : -INFINITY;
                float pr = (s == -INFINITY) ? 0.0f : metal::fast::exp2(s - m_new);
                pb[j] = (bfloat)pr;
                l_loc += pr;
            }
        }
        float l_blk = l_loc + simd_shuffle_xor(l_loc, 1);
        l_blk += simd_shuffle_xor(l_blk, 2);
        m_old = m_new;
        l_old = l_old * alpha + l_blk;

        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0u; j < 32u; ++j) sm.d.p[qr * 128u + col0 + j] = pb[j];
        if ((tid & 3u) == 0u) sm.d.alpha[qr] = alpha;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (t_base > 0u) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
                if (cO0.is_valid_element(i)) {
                    auto idx = cO0.get_multidimensional_index(i);
                    float a = sm.d.alpha[(uint)idx[1]];
                    if (a != 1.0f) { cO0[i] *= a; cO1[i] *= a; }
                }
            }
        }
        auto mV0 = tV_all.slice<128, 128>((int32_t)(hkv * 256u),        (int32_t)t_base);
        auto mV1 = tV_all.slice<128, 128>((int32_t)(hkv * 256u + 128u), (int32_t)t_base);
        op_pv.run(tP, mV0, cO0);
        op_pv.run(tP, mV1, cO1);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((tid & 3u) == 0u) sm.d.l_out[qr] = l_old;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto store_chunk = [&](auto& cO, uint col_base) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
            if (cO.is_valid_element(i)) {
                auto idx = cO.get_multidimensional_index(i);
                uint qrow = (uint)idx[1];
                uint ro_i = qrow >> 3;
                if (ro_i < rc) {
                    uint hq = hkv * 8u + (qrow & 7u);
                    uint col = col_base + (uint)idx[0];
                    float inv_l = (sm.d.l_out[qrow] > 0.0f) ? (1.0f / sm.d.l_out[qrow]) : 0.0f;
                    float o_val = float((bfloat)(cO[i] * inv_l));
                    uint64_t o_idx = ((uint64_t)(r0 + ro_i) * 16u + hq) * 256u + col;
                    float g_val = float(gate_in[o_idx]);
                    attn_out[o_idx] = (bfloat)(o_val * sigmoid_f32(g_val));
                }
            }
        }
    };
    store_chunk(cO0, 0u);
    store_chunk(cO1, 128u);
}

// Move 37 R7 W3: 4-SG Split-KV NAX FlashPrefill D=256 for 4K/16K Warm Prefix Tails!
// Dispatch: grid = (2, ceil(R/4), num_splits), tg = (128, 1, 1)
kernel void flash_prefill_d256_nax_splitkv_4sg(
    device bfloat* q_in                   [[buffer(0)]],
    device const bfloat* k_cache          [[buffer(1)]],
    device const bfloat* v_cache          [[buffer(2)]],
    device float* part_o                  [[buffer(3)]],
    device float* part_m                  [[buffer(4)]],
    device float* part_l                  [[buffer(5)]],
    constant FlashPrefillSplitKVParams& p [[buffer(6)]],
    uint3 tgid                            [[threadgroup_position_in_grid]],
    uint tid                              [[thread_index_in_threadgroup]]
) {
    uint hkv = tgid.x;
    uint r0  = tgid.y * 4u;
    uint sp  = tgid.z;
    if (hkv >= 2u || r0 >= p.R || sp >= p.num_splits) return;
    uint rc = min(4u, p.R - r0);
    uint q_rows = rc * 8u;
    uint max_kv_end = p.past_len + r0 + rc;
    uint num_blks = (max_kv_end + 127u) >> 7;
    uint blks_per_sp = (num_blks + p.num_splits - 1u) / p.num_splits;
    uint b0 = sp * blks_per_sp;
    uint b1 = min(b0 + blks_per_sp, num_blks);
    uint t_start = b0 * 128u;
    uint t_end = min(b1 * 128u, max_kv_end);

    constexpr float LOG2E = 1.4426950408889634f;
    float scale_log2 = p.scale * LOG2E;

    threadgroup float  sm_s[32 * 128];
    threadgroup bfloat sm_p[32 * 128];
    threadgroup float  sm_m[32];
    threadgroup float  sm_l[32];
    threadgroup float  sm_alpha[32];
    threadgroup uint   sm_any_rescale;

    if (tid < 32u) { sm_m[tid] = -INFINITY; sm_l[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto qk_desc = matmul2d_descriptor(32, 128, 256, false, true, false);
    matmul2d<qk_desc, execution_simdgroups<4>> op_qk;
    constexpr auto pv_desc = matmul2d_descriptor(32, 128, 128, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroups<4>> op_pv;

    device bfloat* q_base = q_in + ((uint64_t)hkv * p.R + r0) * 8ull * 256ull;
    auto tQ     = tensor<device bfloat,      dextents<int32_t, 2>, tensor_inline>(q_base, dextents<int32_t, 2>(256, (int32_t)q_rows));
    auto tK_all = tensor<device bfloat,      dextents<int32_t, 2>, tensor_inline>((device bfloat*)k_cache, dextents<int32_t, 2>(512, (int32_t)max_kv_end));
    auto tV_all = tensor<device bfloat,      dextents<int32_t, 2>, tensor_inline>((device bfloat*)v_cache, dextents<int32_t, 2>(512, (int32_t)max_kv_end));
    auto tP     = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(sm_p,   dextents<int32_t, 2>(128, 32));

    auto mV0_init = tV_all.slice<128, 128>((int32_t)(hkv * 256u), 0);
    auto cO0 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(mV0_init), float>();
    auto cO1 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(mV0_init), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
        if (cO0.is_valid_element(i)) { cO0[i] = 0.0f; cO1[i] = 0.0f; }
    }

    uint qr = tid >> 2;
    uint col0 = (tid & 3u) * 32u;
    uint ro = qr >> 3;
    uint causal_lim = p.past_len + r0 + ro + 1u;

    for (uint t_base = t_start; t_base < t_end; t_base += 128u) {
        if (tid == 0u) sm_any_rescale = 0u;
        auto mK = tK_all.slice<256, 128>((int32_t)(hkv * 256u), (int32_t)t_base);
        auto cS = op_qk.get_destination_cooperative_tensor<decltype(tQ), decltype(mK), float>();
        op_qk.run(tQ, mK, cS);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                auto idx = cS.get_multidimensional_index(i);
                sm_s[(uint)idx[1] * 128u + (uint)idx[0]] = cS[i] * scale_log2;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            bool full_unmasked = (t_base + 128u <= p.past_len + r0 + 1u) && (qr < q_rows);
            float m_loc = -INFINITY;
            if (full_unmasked) {
                for (uint j = 0u; j < 32u; ++j) m_loc = max(m_loc, sm_s[qr * 128u + col0 + j]);
            } else {
                for (uint j = 0u; j < 32u; ++j) {
                    float s = (t_base + col0 + j < causal_lim && qr < q_rows) ? sm_s[qr * 128u + col0 + j] : -INFINITY;
                    m_loc = max(m_loc, s);
                }
            }
            float m_blk = max(m_loc, simd_shuffle_xor(m_loc, 1));
            m_blk = max(m_blk, simd_shuffle_xor(m_blk, 2));
            float m_old = sm_m[qr];
            float m_new = max(m_old, m_blk);
            float alpha = (m_old == -INFINITY) ? 0.0f : ((m_new == m_old) ? 1.0f : metal::fast::exp2(m_old - m_new));
            float l_loc = 0.0f;
            if (full_unmasked) {
                for (uint j = 0u; j < 32u; ++j) {
                    float pr = metal::fast::exp2(sm_s[qr * 128u + col0 + j] - m_new);
                    sm_p[qr * 128u + col0 + j] = (bfloat)pr;
                    l_loc += pr;
                }
            } else {
                for (uint j = 0u; j < 32u; ++j) {
                    float s = (t_base + col0 + j < causal_lim && qr < q_rows) ? sm_s[qr * 128u + col0 + j] : -INFINITY;
                    float pr = (s == -INFINITY) ? 0.0f : metal::fast::exp2(s - m_new);
                    sm_p[qr * 128u + col0 + j] = (bfloat)pr;
                    l_loc += pr;
                }
            }
            float l_blk = l_loc + simd_shuffle_xor(l_loc, 1);
            l_blk += simd_shuffle_xor(l_blk, 2);
            if ((tid & 3u) == 0u) {
                sm_m[qr] = m_new;
                sm_l[qr] = sm_l[qr] * alpha + l_blk;
                sm_alpha[qr] = alpha;
                if (alpha != 1.0f && t_base > t_start) sm_any_rescale = 1u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sm_any_rescale != 0u) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
                if (cO0.is_valid_element(i)) {
                    auto idx = cO0.get_multidimensional_index(i);
                    float a = sm_alpha[(uint)idx[1]];
                    cO0[i] *= a; cO1[i] *= a;
                }
            }
        }
        auto mV0 = tV_all.slice<128, 128>((int32_t)(hkv * 256u),        (int32_t)t_base);
        auto mV1 = tV_all.slice<128, 128>((int32_t)(hkv * 256u + 128u), (int32_t)t_base);
        op_pv.run(tP, mV0, cO0);
        op_pv.run(tP, mV1, cO1);
    }

    auto store_part = [&](auto& cO, uint col_base) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
            if (cO.is_valid_element(i)) {
                auto idx = cO.get_multidimensional_index(i);
                uint qrow = (uint)idx[1];
                uint ro_i = qrow >> 3;
                if (ro_i < rc) {
                    uint hq = hkv * 8u + (qrow & 7u);
                    uint col = col_base + (uint)idx[0];
                    uint64_t o_idx = (((uint64_t)(r0 + ro_i) * 16u + hq) * p.num_splits + sp) * 256u + col;
                    part_o[o_idx] = cO[i];
                }
            }
        }
    };
    store_part(cO0, 0u);
    store_part(cO1, 128u);
    if (tid < q_rows) {
        uint ro_i = tid >> 3;
        uint hq = hkv * 8u + (tid & 7u);
        uint64_t ml_idx = ((uint64_t)(r0 + ro_i) * 16u + hq) * p.num_splits + sp;
        part_m[ml_idx] = sm_m[tid];
        part_l[ml_idx] = sm_l[tid];
    }
}
