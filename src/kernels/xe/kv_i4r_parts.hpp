// SPDX-FileCopyrightText: 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: 2026 kusuriya-labs
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT AND Apache-2.0
// XeStrata adapted the i4r and i6r row calculations for shared host and device use.
// src/kernels/xe/kv_i4r_parts.hpp - device/host helpers for the rotated low-bit K/V cache (kv_i4r.hpp), shared by
// kv_i4r.cpp, qsa_decode_attn_parts.hpp, attn_parts.hpp, flash_attn.cpp, prompt_attn.cpp and kv_split_decode.cpp;
// after radiance's abi/rad_kv_i4r.h, with the k5v4 format from kusuriya-labs/shelf (MIT).
#pragma once

#include "turboquant.hpp"
#include "strata/kernels/kv_i4r.hpp"
#include "strata/kernels/f16_gpu.hpp"

#include <sycl/sycl.hpp>

#include <cstdint>

namespace strata::kernels::i4r {

/// True when bit `d` of kI4rSigns is set (sign flip in D; masks word index to [0..7] for HD <= 256).
inline bool flip(int d) { return ((kI4rSigns[(d >> 5) & 7] >> (d & 31)) & 1u) != 0u; }

/// Row stride in bytes for one plane (K or V) of one head (4-byte aligned; k5v4's K and V differ).
inline int row_bytes(int head_dim, int bits, bool is_v = false) {
    return (int) kv_i4r_plane_bytes_per_head(head_dim, bits, is_v);
}

/// Two's complement code bounds: -8..7 (4-bit), -32..31 (6-bit).
inline int cmin(int bits) { return -(1 << (bits - 1)); }
inline int cmax(int bits) { return (1 << (bits - 1)) - 1; }

/// Clipping candidate multiplier j (0..15) on absmax: (32 - j) / 240 at 4 bits, (128 - j) / 4032 at 6 bits.
inline float cand(int bits, int j) {
    return bits == 6 ? (float) (128 - j) / 4032.0f : (float) (32 - j) / 240.0f;
}

/// Scale ceiling so the top level (2^(bits-1) - 0.5) * smax stays finite in f16.
inline float smax(int bits) { return bits == 6 ? 2048.0f : 8192.0f; }

/// Element d's byte offset and bit shift inside the i6r high-2-bit plane (1 dword per 16-element chunk).
inline int hi_byte(int d) { return 4 * (d >> 4) + ((d & 7) >> 1); }
inline int hi_shift(int d) { return 4 * ((d >> 3) & 1) + 2 * (d & 1); }

/// Row f16 scale as f32.
inline float row_scale(const uint8_t* r, int head_dim, int bits) {
    return f16_gpu::f32_from_f16(*reinterpret_cast<const uint16_t*>(r + head_dim * bits / 8));
}

/// Row f16 scale as raw uint16_t bits.
inline uint16_t row_scale_bits(const uint8_t* r, int head_dim, int bits) {
    return *reinterpret_cast<const uint16_t*>(r + head_dim * bits / 8);
}

/// Pack 4 consecutive i4r/i6r codes into 4 signed int8 bytes representing exact (2*c + 1):
/// value = (2*c + 1) * (0.5 * scale), with |2*c + 1| <= 63 (exact in int8_t and FP16, zero quantization loss).
/// `lw16`: 16-bit low nibbles for 4 elements; `hw16`: aligned 16-bit high-2-bit slice (bits 0..3 for e0..e1, 8..11 for e2..e3).
template<int BITS>
inline uint32_t unpack_s8_4_raw(uint32_t lw16, uint32_t hw16 = 0u) {
    static_assert(BITS == 4 || BITS == 6);
    const uint32_t b_lo = (lw16 & 0x000Fu) | ((lw16 & 0x00F0u) << 4) | ((lw16 & 0x0F00u) << 8) |
                          ((lw16 & 0xF000u) << 12);
    if constexpr (BITS == 4) {
        const uint32_t mag = ((b_lo & 0x07070707u) << 1) | 0x01010101u;
        const uint32_t sgn = (b_lo & 0x08080808u) * 0x1Eu;   // 0x08 -> 0xF0 per byte, zero cross-byte carry
        return mag | sgn;
    } else {
        const uint32_t u4 = b_lo | ((hw16 & 0x0003u) << 4) | ((hw16 & 0x000Cu) << 10) | ((hw16 & 0x0300u) << 12) |
                            ((hw16 & 0x0C00u) << 18);
        const uint32_t mag = ((u4 & 0x1F1F1F1Fu) << 1) | 0x01010101u;
        const uint32_t sgn = (u4 & 0x20202020u) * 0x06u;     // 0x20 -> 0xC0 per byte, zero cross-byte carry
        return mag | sgn;
    }
}

/// Unpack 8 consecutive elements [dd, dd + 8) (dd a multiple of 8) of row `r` into two uint32_t words of 4 signed int8
/// values each, encoding exact (2*c + 1) so that value = int8 * (0.5 * row_scale).
template<int HD, int BITS>
inline void unpack_s8_8(const uint8_t* r, int dd, uint32_t& w0, uint32_t& w1) {
    static_assert(BITS == 4 || BITS == 6);
    const uint32_t lw = *reinterpret_cast<const uint32_t*>(r + (dd >> 1));
    if constexpr (BITS == 4) {
        w0 = unpack_s8_4_raw<4>(lw & 0xFFFFu);
        w1 = unpack_s8_4_raw<4>(lw >> 16);
    } else {
        uint32_t hw = *reinterpret_cast<const uint32_t*>(r + HD / 2 + (int64_t) 4 * (dd >> 4));
        if ((dd & 8) != 0) hw >>= 4;
        w0 = unpack_s8_4_raw<6>(lw & 0xFFFFu, hw & 0xFFFFu);
        w1 = unpack_s8_4_raw<6>(lw >> 16, hw >> 16);
    }
}

/// Runtime-bits overload for unpack_s8_8.
template<int HD>
inline void unpack_s8_8(const uint8_t* r, int bits, int dd, uint32_t& w0, uint32_t& w1) {
    if (bits == 6) unpack_s8_8<HD, 6>(r, dd, w0, w1);
    else unpack_s8_8<HD, 4>(r, dd, w0, w1);
}

/// Half of row f16 scale as f32: exact companion scale for signed odd int8 codes q = 2 * c + 1.
template<int HD, int BITS>
inline float row_half_scale(const uint8_t* r) {
    static_assert(BITS == 4 || BITS == 6);
    return 0.5f * f16_gpu::f32_from_f16(*reinterpret_cast<const uint16_t*>(r + HD * BITS / 8));
}

inline float row_half_scale(const uint8_t* r, int head_dim, int bits) {
    return 0.5f * row_scale(r, head_dim, bits);
}

// TurboQuant-MSE in the rotated basis. Only 256-wide keys carry a residual.
inline float value(const uint8_t* r, int head_dim, int, int d, bool is_v = false) {
    unsigned c = 0;
    for (int b = 0; b < 3; ++b)
        c |= ((r[b * (head_dim / 8) + d / 8] >> (d & 7)) & 1u) << b;
    float v = *reinterpret_cast<const float*>(r + 3 * (head_dim / 8)) * tq3::centroid(c);
    if (!is_v && head_dim == 256)
        v += *reinterpret_cast<const float*>(r + 132) * tq3::qjl_sum(r[100 + d / 8], d & 7);
    return v;
}

template<int N>
inline void values(const uint8_t* r, int head_dim, int bits, int dd, float* out, bool is_v = false) {
    static_assert(N == 4 || N == 8);
#pragma unroll
    for (int i = 0; i < N; ++i) out[i] = value(r, head_dim, bits, dd+i, is_v);
}

}  // namespace strata::kernels::i4r
