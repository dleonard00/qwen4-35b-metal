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

#endif // QWEN4_METAL_COMMON_H
