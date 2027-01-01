// SPDX-FileCopyrightText: 2027 XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include "strata/core/runtime.hpp"
#include "strata/program/split_dflash.hpp"
#include "../kernels/parity_device.hpp"

#include <cstdio>
#include <string>
#include <vector>

int main() {
    using namespace strata;
    if (core::Runtime::count() < 2) return 77;
    constexpr int width = 64, rows = 17;
    for (bool next : {false, true}) {
        program::SplitDflash join;
        std::string err;
        if (!join.init(1, 26, 48, width, {5, 15, 25, 35, 45}, next, err)) {
            std::fprintf(stderr, "split_dflash_test: %s\n", err.c_str());
            return 77;
        }
        if (join.front() != (next ? 2 : 3)) return 1;
        const int front = join.front() * width, back = 5 * width - front;
        std::vector<float> a(rows * front), b(rows * back), result(rows * width * 5);
        for (int i = 0; i < rows; ++i) {
            for (int j = 0; j < front; ++j) a[i * front + j] = float(i * 1000 + j);
            for (int j = 0; j < back; ++j) b[i * back + j] = float(i * 1000 + front + j);
        }
        parity::Device first;
        float* left = first.upload(a);
        join.begin(10000);
        if (!join.send(left, rows, 10003, err)) return 1;
        core::OnDevice on(1);
        core::DeviceArena second(b.size() * sizeof(float), 1);
        auto* right = static_cast<float*>(second.base());
        parity::copy_in(right, b.data(), b.size());
        auto check = [&](int start, int count) {
            parity::copy_out(result.data(), join.data(), count * 5 * width);
            for (int i = 0; i < count; ++i)
                for (int j = 0; j < 5 * width; ++j)
                    if (result[i * 5 * width + j] != float((i + start) * 1000 + j)) return false;
            return true;
        };
        if (!join.join(right, 7, 10003, err) || !check(0, 7) ||
            !join.join(right + 7 * back, 10, 10010, err) || !check(7, 10) ||
            !join.window_rows(left, right, 8, err) || !check(0, 8) ||
            join.join(right, 2, 12047, err) || join.send(left, 1, 9999, err)) return 1;
    }
    std::puts("split_dflash_test: FP32 tap order, chunk offsets and bounds OK");
    return 0;
}
