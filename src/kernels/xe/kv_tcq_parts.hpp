// SPDX-FileCopyrightText: 2026 the YASAKANI authors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND Apache-2.0
// XeStrata adapted KV5 sign generation and row decoding to use its cache layout and trellis reader.
// src/kernels/xe/kv_tcq_parts.hpp - a trellis-coded K/V row's values (kv_tcq.hpp) for the attention kernels that read
// the cache (qsa_decode_attn.cpp, prompt_attn.cpp), and the rotation's signs; after YASAKANI's kvx_codec.cuh and
// kvq_attn.cuh (TbLaneDec), rewritten for SYCL.
#pragma once

#include "turboquant.hpp"
#include "strata/kernels/kv_tcq.hpp"

#include <sycl/sycl.hpp>

#include <cstdint>

namespace strata::kernels::tcq {

// The rotation's sign of dimension d (kvx_codec.cuh's kvx_sign: a 32-bit integer hash of d + 1, its lowest bit)
inline float sign_of(int d) {
    uint32_t x = (uint32_t) d + 1u;
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return (x & 1u) ? -1.0f : 1.0f;
}

// State st's value in 1/256 of the row's scale
inline int row_bytes(int head_dim, int bits) { return head_dim * bits / 8 + 4; }

inline float value(const uint8_t* r, int, int, int d, const float* = nullptr) {
    const auto& row = *reinterpret_cast<const tq3::Row*>(r);
    return row.rms * tq3::centroid(tq3::code(row, d));
}

template<int N>
inline void values(const uint8_t* r, int, int, int dd, float* out, const float* = nullptr) {
    static_assert(N == 4 || N == 8);
    const auto& row = *reinterpret_cast<const tq3::Row*>(r);
#pragma unroll
    for (int i = 0; i < N; ++i) out[i] = row.rms * tq3::centroid(tq3::code(row, dd + i));
}

// The ring of deferred coding (kv_tcq_ring_bytes): a plane's row (cell mod kTcqRing, KV head) is plane * kTcqRing *
// n_kv + slot * n_kv + h
inline int ring_row(int plane, int slot, int h, int n_kv) { return (plane * kTcqRing + slot) * n_kv + h; }
inline const int8_t* ring_codes(const uint8_t* ring, int row, int head_dim) {
    return reinterpret_cast<const int8_t*>(ring) + (int64_t) row * head_dim;
}
inline const uint16_t* ring_scales(const uint8_t* ring, int row, int head_dim, int n_kv) {
    return reinterpret_cast<const uint16_t*>(ring + 2ll * kTcqRing * n_kv * head_dim) + (int64_t) row * (head_dim / 64);
}
// the cell below which every cell is coded (the rest are read from the ring)
inline int* ring_coded(uint8_t* ring, int head_dim, int n_kv) {
    return reinterpret_cast<int*>(ring + 2ll * kTcqRing * n_kv * (head_dim + head_dim / 64 * 2));
}
inline int ring_coded(const uint8_t* ring, int head_dim, int n_kv) {
    return *reinterpret_cast<const int*>(ring + 2ll * kTcqRing * n_kv * (head_dim + head_dim / 64 * 2));
}

}  // namespace strata::kernels::tcq
