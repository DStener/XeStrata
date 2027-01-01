// SPDX-FileCopyrightText: 2026 the YASAKANI authors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND Apache-2.0
// Signed rotation and immediate TurboQuant-MSE encoding for plain 256-wide heads.
#include "strata/kernels/kv_tcq.hpp"
#include "strata/kernels/f16_gpu.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "kv_tcq_parts.hpp"
#include "strata/core/runtime.hpp"
#define STRATA_DEVICE_ARCH_TAG_TU xe_kv_tcq
#include "strata/kernels/device_arch_tag.hpp"

#include <algorithm>
#include <iterator>
#include <string>

namespace strata::kernels {
namespace {

constexpr int WARP = 32;
constexpr int HD = 256;


sycl::queue& queue_for(void* stream) { return core::Runtime::get().stream(stream); }

}  // namespace

void fwht256_signed(float* data, int64_t n_rows, bool inverse, void* stream) {
    if (n_rows <= 0) return;
    constexpr int rows_per_group = 4;
    const size_t groups = (size_t) ((n_rows + rows_per_group - 1) / rows_per_group);
    // one dimension: a prompt's rows (tokens x heads) pass the 65,535 work-groups a GPU's first dimension takes
    const auto e = queue_for(stream).parallel_for(
        sycl::nd_range<1>(groups * rows_per_group * WARP, (size_t) rows_per_group * WARP),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP)]] {
            constexpr int EL = HD / WARP;   // 8
            const sycl::sub_group sg = it.get_sub_group();
            const int64_t r = (int64_t) it.get_group(0) * rows_per_group + (int64_t) sg.get_group_linear_id();
            if (r >= n_rows) return;   // uniform across the row's sub-group
            float* row = data + r * HD;
            const int lane = (int) sg.get_local_linear_id();
            float reg[EL];
            for (int i = 0; i < EL; ++i) {
                const int d = i * WARP + lane;
                reg[i] = row[d] * (inverse ? 1.0f / 16.0f : tcq::sign_of(d) * (1.0f / 16.0f));
            }
            for (int h = 1; h < WARP; h *= 2)
                for (int j = 0; j < EL; ++j) {
                    const float v = reg[j], v2 = sycl::permute_group_by_xor(sg, v, h);
                    reg[j] = (lane & h) == 0 ? v + v2 : v2 - v;
                }
            for (int h = WARP; h < HD; h *= 2) {
                const int step = h / WARP;
                for (int j = 0; j < EL; j += 2 * step)
                    for (int k = 0; k < step; ++k) {
                        const float x = reg[j + k], y = reg[j + k + step];
                        reg[j + k] = x + y;
                        reg[j + k + step] = x - y;
                    }
            }
            for (int i = 0; i < EL; ++i) {
                const int d = i * WARP + lane;
                row[d] = inverse ? reg[i] * tcq::sign_of(d) : reg[i];
            }
        });
    if (!stream) core::Runtime::get().wait(e, "fwht256_signed");
}

namespace {

// A cell's position: step-based (graph-capturable) or from pos0
inline long long pos_of(const KvAppend& p, int64_t j) {
    return p.step ? (long long) p.step[j * p.step_stride + kStepPos] : (long long) (p.pos0 + j);
}

}  // namespace

void kv_append_tcq(const KvAppend& a, const QsaShapes& s, void* stream) {
    if (s.head_dim != HD)
        throw core::DeviceError("kv_append_tcq: TurboQuant wants head_dim 256 (the rotation's size)");
    if (a.tc_bits != 3) throw core::DeviceError("unsupported rotated KV bit width");
    if (a.host != nullptr || a.stage != nullptr)
        throw core::DeviceError("kv_append_tcq: TurboQuant has no host copy (KV streaming)");
    if (a.n_tok < 1) return;
    const int bits = a.tc_bits;
    if (bits == 3) {
        if (a.tc_ring) throw core::DeviceError("TurboQuant requires immediate encoding");
        const int heads = (int) s.n_head_kv, page_size = (int) s.page_size;
        const int planes = a.k_tc == a.v_tc && a.k == a.v ? 1 : 2;
        const int64_t stride = a.cur_stride > 0 ? a.cur_stride : (int64_t) heads * HD;
        const KvAppend p = a;
        // One work-group per rotated row, including graph-captured single steps.
        auto e = queue_for(stream).parallel_for(
            sycl::nd_range<1>((size_t) a.n_tok * planes * heads * 32, 32), [=](sycl::nd_item<1> it) {
                const int64_t id = it.get_group_linear_id();
                const int h = id % heads;
                const bool v = (id / heads) % planes != 0;
                const int64_t j = id / heads / planes;
                const auto pos = pos_of(p, j);
                const int64_t page = p.page_table[pos / page_size];
                if (page < 0) return;
                const auto row = (page * heads + h) * page_size + pos % page_size;
                auto& dst = reinterpret_cast<tq3::Row*>(v ? p.v_tc : p.k_tc)[row];
                const unsigned lane = it.get_local_linear_id();
                const float* x = (v ? p.v : p.k) + j * stride + h * HD + lane * 8;
                float sum = 0;
                for (int i = 0; i < 8; ++i) sum += x[i] * x[i];
                const float rms = sycl::sqrt(sycl::reduce_over_group(it.get_group(), sum, sycl::plus<>()) / HD);
                if (!lane) dst.rms = rms;
                unsigned masks[3] = {};
                for (int i = 0; i < 8; ++i) {
                    const unsigned c = tq3::encode(x[i], rms);
                    for (int b = 0; b < 3; ++b) masks[b] |= ((c >> b) & 1u) << i;
                }
                for (int b = 0; b < 3; ++b)
                    reinterpret_cast<unsigned char*>(dst.plane[b])[lane] = (unsigned char) masks[b];
            });
        if (!stream) core::Runtime::get().wait(e, "kv_append_turboquant");
        return;
    }
}

}  // namespace strata::kernels
