#ifndef QWEN4_METAL_COMMON_H
#define QWEN4_METAL_COMMON_H

#include <metal_stdlib>
using namespace metal;

inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + metal::precise::exp(-x));
}

inline float silu_f32(float x) {
    return x / (1.0f + metal::precise::exp(-x));
}

inline float softplus_f32(float x) {
    // Numerically stable softplus: log(1 + exp(x))
    return (x > 20.0f) ? x : metal::precise::log(1.0f + metal::precise::exp(x));
}

// Apple M5 Ultra UltraFusion dual-die memory-controller striping bijection (32 bands).
inline uint stripe_tile_id(uint tgid, uint num_tiles) {
    constexpr uint S = 32u;
    if (num_tiles <= S) return tgid;
    uint q = num_tiles / S;
    uint r = num_tiles - q * S;
    uint col = tgid % S;
    uint row = tgid / S;
    return col * q + min(col, r) + row;
}

template <int TG>
inline float block_sum(float v, threadgroup float* buf, uint lane, uint sg) {
    v = simd_sum(v);
    if (TG > 32) {
        if (lane == 0u) buf[sg] = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        v = simd_sum(lane < (uint)(TG / 32) ? buf[lane] : 0.0f);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return v;
}

// 64-bit exact Q0.64 phase steps: round((10000000^(-2*k/64) / (2*pi)) * 2^64) for k = 0..31.
// Wrapping (uint64_t)pos * step modulo 2^64 is exact modulo 1 full turn (2*pi rad),
// immune to -ffast-math, faster than metal::precise::pow(), and preserves full FP32
// sin/cos accuracy (< 3e-7 error) up to pos = 1,048,576+!
constant uint64_t QWEN4_ROPE_PHASE_STEP[32] = {
    0x28be60db9391054aull, 0x189f0a3c85e17ff7ull, 0x0ee0e780ee2a8099ull, 0x08fdb50634ad64e9ull,
    0x056ee9ce86c0d77bull, 0x0348861db6ff0ba2ull, 0x01fbecf10dbdd0deull, 0x0132f00521ab21dbull,
    0x00b97b348cbc83bdull, 0x007015edf6892b10ull, 0x0043bba356e4aa55ull, 0x0028ee47da8a4b27ull,
    0x0018bbfcb87996fdull, 0x000ef265a1ea1cbfull, 0x00090847242ea910ull, 0x0005754d1a81587full,
    0x00034c6251ecf9e5ull, 0x0001fe421c14f77cull, 0x00013458e2f59024ull, 0x0000ba55468e04e5ull,
    0x00007099b56a9540ull, 0x0000440b458d556aull, 0x0000291e672b1bc5ull, 0x000018d9113ceeedull,
    0x00000f03f853d5b6ull, 0x00000912e5afbd9cull, 0x0000057bb7e91a43ull, 0x00000350430ff7cbull,
    0x000002009a05335dull, 0x00000135c3690ec6ull, 0x000000bb3058f1f0ull, 0x000000711e17cd67ull,
};

inline void qwen4_rope_sincos(int32_t pos, uint freq_idx, thread float& c, thread float& s) {
    uint32_t upos = (pos > 0) ? (uint32_t)pos : 0u;
    uint64_t phase = (uint64_t)upos * QWEN4_ROPE_PHASE_STEP[freq_idx];
    // Signed cast maps [0, 0.5) turns -> [0, +pi) and [0.5, 1.0) turns -> [-pi, 0),
    // keeping full 24-bit FP32 mantissa precision near both 0 and 2*pi!
    int64_t sp = as_type<int64_t>(phase);
    float angle = float(sp) * 3.40612167487052259e-19f; // 2*pi / 2^64
    c = metal::precise::cos(angle);
    s = metal::precise::sin(angle);
}

#endif // QWEN4_METAL_COMMON_H
