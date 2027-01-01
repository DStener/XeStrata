// SPDX-FileCopyrightText: 2027 XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once
#include <cstddef>
namespace strata::kernels {
// Private, lossless SIMD16 layout, two Q5_K blocks per strip. GGUF remains unchanged.
constexpr int kXveQ5Words = 90;
void xve_q5_pack(const void* weights, void* packed, int rows, void* stream);
void xve_q5_mul(const void* packed, const void* activations, float* logits, int rows, int cols, void* stream);
}  // namespace strata::kernels
