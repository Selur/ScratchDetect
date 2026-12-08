// SPDX-License-Identifier: GPL-3.0-only
// Scene cuts by Edge Change Ratio (Zabih et al.; Lienhart's survey), Sobel edges.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "core/kernels.hpp"

namespace sd {

// Edges of one frame in 8-bit grey levels (row-major w x h): Sobel magnitudes >= 100, and the same dilated by 3
// pixels. Computed once per frame, they serve the pairs before and after it.
struct EdgeMaps {
  std::vector<uint8_t> edges, dilated;
  size_t count = 0;  // edge pixels
};
EdgeMaps edgeMaps(const std::vector<double>& f, int w, int h, const KernelTable& k);
// The same of f * scale (scaled row by row as it is read) into m, whose storage is reused (dilated is left as it
// was when there are no edges: count 0 is never compared).
void edgeMaps(const double* f, int w, int h, double scale, const KernelTable& k, EdgeMaps& m);

// Edge change ratio between two frames: max of the fractions of entering and exiting edge pixels.
double edgeChangeRatio(const EdgeMaps& m0, const EdgeMaps& m1);
double edgeChangeRatio(const std::vector<double>& f0, const std::vector<double>& f1, int w, int h,
                       const KernelTable& k);

}  // namespace sd
