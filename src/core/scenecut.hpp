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

// Edge change ratio between two frames: max of the fractions of entering and exiting edge pixels.
double edgeChangeRatio(const EdgeMaps& m0, const EdgeMaps& m1);
double edgeChangeRatio(const std::vector<double>& f0, const std::vector<double>& f1, int w, int h,
                       const KernelTable& k);

}  // namespace sd
