// SPDX-License-Identifier: GPL-3.0-only
// Spatial line scratch detection of one frame: pixel criteria, local background model, a contrario grouping.
#pragma once

#include <cmath>
#include <vector>

#include "core/frame.hpp"
#include "core/kernels.hpp"
#include "params.hpp"

namespace sd {

// Grey image in the input's code values (luma, or rounded BT.601 luma of RGB; float: 0..1), into g (resized, every
// element written: a reused buffer needs no clearing).
void greyImage(const Format& f, const ConstPlanes& src, std::vector<double>& g);

// Grey value of RGB samples (Matlab rgb2gray weights; integer formats rounded to code values like rgb2gray).
inline double greyOfRgb(double r, double g, double b, bool fp) {
  const double v = 0.298936021293775 * r + 0.587043074451121 * g + 0.114020904255103 * b;
  return fp ? v : std::nearbyint(v);
}

// Grey value of pixel (x, y), the same as greyImage gives there; T is the sample type of f (uint8_t, uint16_t,
// float). For a few pixels of a frame, without converting all of it.
template <typename T>
double greyAt(const Format& f, const ConstPlanes& src, int x, int y) {
  auto at = [&](int plane) {
    return double(reinterpret_cast<const T*>(src.ptr[plane] + y * src.stride[plane])[x]);
  };
  if (f.family != Family::RGB) return at(0);
  return greyOfRgb(at(0), at(1), at(2), f.fp);
}

// Scratch segments of a grey image (code values of format f).
Segments spatialSegments(const std::vector<double>& grey, const Format& f, const Params& p, const KernelTable& k);

}  // namespace sd
