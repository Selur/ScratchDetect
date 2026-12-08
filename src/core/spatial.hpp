// SPDX-License-Identifier: GPL-3.0-only
// Spatial line scratch detection of one frame: pixel criteria, local background model, a contrario grouping.
#pragma once

#include <vector>

#include "core/frame.hpp"
#include "core/kernels.hpp"
#include "params.hpp"

namespace sd {

// Grey image in the input's code values (luma, or rounded BT.601 luma of RGB; float: 0..1).
std::vector<double> greyImage(const Format& f, const ConstPlanes& src);

// Scratch segments of a grey image (code values of format f).
Segments spatialSegments(const std::vector<double>& grey, const Format& f, const Params& p, const KernelTable& k);

}  // namespace sd
