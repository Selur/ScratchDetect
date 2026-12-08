// SPDX-License-Identifier: GPL-3.0-only
// Scene cuts by Edge Change Ratio (Zabih et al.; Lienhart's survey), Sobel edges.
#pragma once

#include <vector>

#include "core/kernels.hpp"

namespace sd {

// Edge change ratio between two frames in 8-bit grey levels (row-major w x h): edges are Sobel magnitudes >= 100,
// dilated by 3 pixels; max of the fractions of entering and exiting edge pixels.
double edgeChangeRatio(const std::vector<double>& f0, const std::vector<double>& f1, int w, int h,
                       const KernelTable& k);

}  // namespace sd
