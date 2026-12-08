// SPDX-License-Identifier: GPL-3.0-only
#include "core/detector.hpp"

#include "core/spatial.hpp"

namespace sd {

Detector::Detector(const Params& p, const Format& f) : p_(p), f_(f) {}

Segments Detector::spatial(const ConstPlanes& src) const { return spatialSegments(greyImage(f_, src), f_, p_); }

}  // namespace sd
