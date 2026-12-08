// SPDX-License-Identifier: GPL-3.0-only
// Robust dominant affine motion between two frames (in the spirit of Odobez/Bouthemy's multiresolution estimator).
#pragma once

#include <array>
#include <vector>

#include "core/kernels.hpp"

namespace sd {

// Row-major 3x3: (x', y', 1) = A (x, y, 1), position in the second frame of pixel (x, y) of the first.
using Affine = std::array<double, 9>;

constexpr Affine kIdentity = {1, 0, 0, 0, 1, 0, 0, 0, 1};

Affine multiply(const Affine& a, const Affine& b);  // a * b
Affine inverse(const Affine& a);                     // affine inverse (last row 0 0 1)

// Model u = c1 + a1 x + a2 y, v = c2 + a3 x + a4 y plus a global brightness offset; Gaussian pyramid,
// Gauss-Newton with IRLS (Tukey biweight, MAD scale) on each level. Images in 8-bit grey levels, row-major w x h.
Affine estimateMotion(const std::vector<double>& f1, const std::vector<double>& f2, int w, int h,
                      const KernelTable& k);

}  // namespace sd
