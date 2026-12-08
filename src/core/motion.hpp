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

// Median of v (the mean of the two middle values for even sizes), exactly the value nth_element selection gives;
// may reorder v.
double median(std::vector<double>& v);

Affine multiply(const Affine& a, const Affine& b);  // a * b
Affine inverse(const Affine& a);                     // affine inverse (last row 0 0 1)

struct MotionImage {
  int w = 0, h = 0;
  std::vector<double> v;
  double at(int x, int y) const { return v[size_t(y) * size_t(w) + size_t(x)]; }
};

// Blurred Gaussian pyramid of one frame (level 0 = full size), the input of estimateMotion. Built once per frame,
// it serves both pairs the frame belongs to.
using MotionPyramid = std::vector<MotionImage>;
MotionPyramid motionPyramid(const std::vector<double>& f, int w, int h, const KernelTable& k);
// The same of f * scale into out, whose storage is reused (f: row-major w x h, not inside out; scaled row by row as
// it is read, the same values as scaling it first).
void motionPyramid(const double* f, int w, int h, double scale, const KernelTable& k, MotionPyramid& out);

// Model u = c1 + a1 x + a2 y, v = c2 + a3 x + a4 y plus a global brightness offset; Gaussian pyramid,
// Gauss-Newton with IRLS (Tukey biweight, MAD scale) on each level. Images in 8-bit grey levels, row-major w x h.
Affine estimateMotion(const MotionPyramid& p1, const MotionPyramid& p2, const KernelTable& k);
Affine estimateMotion(const std::vector<double>& f1, const std::vector<double>& f2, int w, int h,
                      const KernelTable& k);

}  // namespace sd
