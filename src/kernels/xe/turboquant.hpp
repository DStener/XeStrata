// SPDX-FileCopyrightText: 2027 XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once
#include <sycl/sycl.hpp>
#include <cstdint>
#include <limits>

namespace strata::kernels::tq3 {
// Experimental TurboQuant-MSE with a Gaussian Lloyd-Max codebook. Inputs and
// outputs use the signed Hadamard basis of the rotated KV kernels.
// Structured one-bit residual sketch in the already rotated basis.
// D is fixed across queries and keys. H is the unnormalised 8-point Walsh matrix.
inline constexpr unsigned qjl_mask(int i) {
    return ((i & 1) ? 0xaa : 0) ^ ((i & 2) ? 0xcc : 0) ^ ((i & 4) ? 0xf0 : 0);
}
inline int qjl_sum(unsigned signs, int i) {
    int v = 2 * int(sycl::popcount(signs ^ qjl_mask(i))) - 8;
    return ((0xb2u >> i) & 1u) ? -v : v;
}
inline unsigned sketch(float (&r)[8], float& magnitude) {
    for (int i = 0; i < 8; ++i) if ((0xb2u >> i) & 1u) r[i] = -r[i];
    for (int m = 1; m < 8; m *= 2)
        for (int i = 0; i < 8; ++i) if (!(i & m)) {
            float a = r[i], b = r[i + m];
            r[i] = a + b;
            r[i + m] = a - b;
        }
    unsigned signs = 0;
    magnitude = 0;
    for (int i = 0; i < 8; ++i) {
        magnitude += sycl::fabs(r[i]);
        signs |= unsigned(r[i] >= 0) << i;
    }
    return signs;
}
struct Row {
    uint32_t plane[3][8];
    float rms;
};
static_assert(sizeof(Row) == 100);

inline float centroid(unsigned c) {
    constexpr float levels[] = {0.245094f, 0.756005f, 1.343909f, 2.151946f};
    return (c & 4 ? -1.f : 1.f) * levels[c & 3];
}

inline unsigned encode(float x, float rms) {
    const float m = sycl::fabs(x);
    return unsigned(x < 0) * 4 + (m > rms * 0.5005495f) + (m > rms * 1.049957f) + (m > rms * 1.7479275f);
}

inline unsigned code(const Row& row, unsigned d) {
    unsigned b = d & 31, w = d >> 5;
    return ((row.plane[0][w] >> b) & 1) | (((row.plane[1][w] >> b) & 1) << 1)
           | (((row.plane[2][w] >> b) & 1) << 2);
}

// One subgroup per row. Each lane owns a byte of codes in each bit plane.
inline sycl::event pack(sycl::queue& q, const float* x, Row* rows, size_t count) {
    return q.parallel_for(sycl::nd_range<1>(count * 32, 32), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        unsigned lane = it.get_local_linear_id();
        size_t r = it.get_group_linear_id();
        const float* p = x + r * 256 + lane * 8;
        float sum = 0;
        for (int j = 0; j < 8; ++j) sum += p[j] * p[j];
        float rms = sycl::sqrt(sycl::reduce_over_group(it.get_sub_group(), sum, sycl::plus<>()) / 256.f);
        if (!lane) rows[r].rms = rms;
        unsigned masks[3] = {};
        for (int j = 0; j < 8; ++j) {
            unsigned c = encode(p[j], rms);
            for (int b = 0; b < 3; ++b) masks[b] |= ((c >> b) & 1) << j;
        }
        for (int b = 0; b < 3; ++b)
            reinterpret_cast<unsigned char*>(rows[r].plane[b])[lane] = static_cast<unsigned char>(masks[b]);
    });
}

// One dense causal prefix per query. Fuse QK, online softmax and weighted V.
// Caller orders the pack events before this kernel. No expanded KV scratch.
inline sycl::event attention(sycl::queue& q, const float* query, const Row* k, const Row* v,
                             size_t tokens, float scale, float* out) {
    return q.parallel_for(sycl::nd_range<1>(32, 32), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        unsigned lane = it.get_local_linear_id();
        float acc[8] = {}, denom = 0, peak = -std::numeric_limits<float>::infinity();
        for (size_t t = 0; t < tokens; ++t) {
            float dot = 0;
            for (unsigned j = 0; j < 8; ++j) {
                unsigned d = lane + 32 * j;
                dot += query[d] * centroid(code(k[t], d));
            }
            float s = sycl::reduce_over_group(it.get_sub_group(), dot, sycl::plus<>()) * k[t].rms * scale;
            float next = sycl::fmax(peak, s), old = sycl::exp(peak - next), w = sycl::exp(s - next);
            denom = denom * old + w;
            for (unsigned j = 0; j < 8; ++j)
                acc[j] = acc[j] * old + w * v[t].rms * centroid(code(v[t], lane + 32 * j));
            peak = next;
        }
        for (unsigned j = 0; j < 8; ++j) out[lane + 32 * j] = tokens ? acc[j] / denom : 0.f;
    });
}
} // namespace strata::kernels::tq3
