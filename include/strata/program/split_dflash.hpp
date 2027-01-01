// SPDX-FileCopyrightText: 2027 XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include "strata/core/gpu.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/peer_link.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::program {
// FP32 DFlash taps, in pack order. Only the front stage's columns cross
// PCIe. Prompt chunks overlap, so index the shared window by token position,
// not by chunk number (a hand-off can deliver smaller pieces than it sent).
class SplitDflash {
public:
    static constexpr int window = 2048;
    SplitDflash() = default;
    SplitDflash(const SplitDflash&) = delete;
    SplitDflash& operator=(const SplitDflash&) = delete;
    ~SplitDflash() {
        if (storage_) {
            core::OnDevice on(device_);
            gpu::free(storage_);
        }
    }
    bool init(int device, int split, int layers, int width, const std::vector<int>& taps, bool causal,
              std::string& err) {
        if (taps.empty() || width <= 0 || taps.front() < 0 || taps.back() >= layers - 1 ||
            !std::is_sorted(taps.begin(), taps.end()) || std::adjacent_find(taps.begin(), taps.end()) != taps.end()) {
            err = "split DFlash2: expected distinct ascending tap layers";
            return false;
        }
        front_ = (int) (std::lower_bound(taps.begin(), taps.end(), split - int(causal)) - taps.begin());
        if (!front_ || front_ == (int) taps.size()) {
            err = "split DFlash2: both stages must contribute taps";
            return false;
        }
        device_ = device;
        cols_ = (size_t) width * taps.size();
        left_ = (size_t) width * front_;
        if (!wire_.alloc(window * left_ * sizeof(float), {0, device}, err)) return false;
        core::OnDevice on(device);
        if (!gpu::alloc_device(&storage_, window * (cols_ + left_) * sizeof(float))) {
            err = "split DFlash2: no room for the joined tap window";
            return false;
        }
        return true;
    }
    void begin(int64_t first) { first_ = first; }
    int front() const { return front_; }
    bool window_rows(const float* front, const float* back, int rows, std::string& err) {
        // Verify runs after all prompt hand-offs have drained. Its buffer can
        // reuse the start of the wire, but must not alter the prompt's origin.
        return send(front, rows, first_, err) && join(back, rows, first_, err);
    }
    const float* data() const { return storage_; }
    bool send(const float* src, int64_t rows, int64_t pos, std::string& err) {
        core::OnDevice on(0);
        if (!valid(rows, pos) || !src || !gpu::copy(wire_.data() + (pos - first_) * left_, src,
                                                  (size_t) rows * left_ * sizeof(float))) {
            err = "split DFlash2: front-stage tap transfer failed";
            return false;
        }
        return true;
    }
    bool join(const float* src, int64_t rows, int64_t pos, std::string& err) {
        if (!valid(rows, pos) || !src) { err = "split DFlash2: invalid back-stage taps"; return false; }
        core::OnDevice on(device_);
        float* tmp = storage_ + window * cols_;
        const size_t pitch = cols_ * sizeof(float), left = left_ * sizeof(float), right = pitch - left;
        if (!gpu::copy(tmp, wire_.data() + (pos - first_) * left_, rows * left) ||
            !gpu::copy2d_async(storage_, pitch, tmp, left, left, rows, nullptr) ||
            !gpu::copy2d_async(storage_ + left_, pitch, src, right, right, rows, nullptr) ||
            !gpu::stream_sync(nullptr)) {
            err = std::string("split DFlash2: assembling taps: ") + gpu::last_error();
            return false;
        }
        return true;
    }
private:
    bool valid(int64_t rows, int64_t pos) const {
        return storage_ && rows > 0 && rows <= window && pos >= first_ && pos - first_ <= window - rows;
    }
    int device_ = 0, front_ = 0;
    int64_t first_ = 0;
    size_t cols_ = 0, left_ = 0;
    core::SharedPinned wire_;
    float* storage_ = nullptr;
};
}  // namespace strata::program
