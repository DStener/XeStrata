// SPDX-FileCopyrightText: 2027 XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include "src/kernels/xe/turboquant.hpp"
#include <cmath>
#include <iostream>
#include <random>
#include <vector>

int main() {
    using namespace strata::kernels::tq3;
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
    std::cout << q.get_device().get_info<sycl::info::device::name>() << std::endl;
    constexpr int n = 257;
    auto x = sycl::malloc_shared<float>((2*n+2)*256, q);
    auto rows = sycl::malloc_shared<Row>(2*n, q);
    if (!x || !rows) return 1;
    std::mt19937 gen(42);
    std::normal_distribution<float> dist;
    for (int i = 0; i < (2*n+1)*256; ++i) x[i] = i < 256 ? 0 : dist(gen);
    auto query = x + 2*n*256;
    auto out = query + 256;
    pack(q, x, rows, 2*n).wait_and_throw();
    double err = 0, norm = 0;
    auto value = [&](int r, int d) { return rows[r].rms * centroid(code(rows[r], d)); };
    for (int r = 0; r < 2*n; ++r) for (int d = 0; d < 256; ++d) {
        float a = x[r*256+d];
        if (code(rows[r], d) != encode(a, rows[r].rms)) return 2;
        err += std::pow(a - value(r,d), 2);
        norm += a*a;
    }
    std::cout << "relative MSE " << err/norm << std::endl;
    if (!(err/norm < 0.04)) return 3;
    auto corrected = sycl::malloc_shared<float>(n * 256, q);
    if (!corrected) return 5;
    q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> id) {
        const int r = id[0];
        unsigned signs[32];
        float scale = 0;
        for (int j = 0; j < 32; ++j) {
            float residual[8], gain;
            for (int i = 0; i < 8; ++i) {
                int d = j*8+i;
                residual[i] = x[r*256+d] - rows[r].rms * centroid(code(rows[r], d));
            }
            signs[j] = sketch(residual, gain);
            scale += gain;
        }
        for (int d = 0; d < 256; ++d)
            corrected[r*256+d] = rows[r].rms * centroid(code(rows[r], d))
                                  + scale / 2048.f * qjl_sum(signs[d/8], d%8);
    }).wait_and_throw();
    double before = 0, after = 0, signal = 0;
    for (int r = 0; r < n; ++r) for (int d = 0; d < 256; ++d) {
        const float a = x[r*256+d];
        before += std::pow(a - value(r,d), 2);
        after += std::pow(a - corrected[r*256+d], 2);
        signal += a*a;
    }
    std::cout << "block QJL key relative MSE " << after/signal << std::endl;
    if (!(after < 0.5 * before)) return 6;
    sycl::free(corrected,q);
    for (int len : {0, 1, 17, n}) {
        attention(q, query, rows, rows+n, len, 0.0625f, out).wait_and_throw();
        double z = 0, ref[256] = {};
        for (int r = 0; r < len; ++r) {
            double score = 0;
            for (int d = 0; d < 256; ++d) score += query[d]*value(r,d);
            double w = std::exp(score/16);
            z += w;
            for (int d = 0; d < 256; ++d) ref[d] += w * value(n+r,d);
        }
        for (int d = 0; d < 256; ++d)
            if (!(std::abs(out[d] - (len ? ref[d]/z : 0)) < 1e-5)) return 4;
    }
    sycl::free(rows,q);
    sycl::free(x,q);
    std::cout << "PASS\n";
}
