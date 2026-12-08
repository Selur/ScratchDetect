// SPDX-License-Identifier: GPL-3.0-only
// Output of the detections: binary mask, marks drawn on the source, masked fraction.
#pragma once

#include "core/frame.hpp"

namespace sd {

// Luma (Gray/YUV) or all planes (RGB) = peak inside the kept segments (estimated width + pad on both sides), 0
// elsewhere; YUV chroma neutral. Rejected segments are not part of the mask.
void renderMask(const Format& f, const Segments& segs, int pad, const Planes& dst);

// dst holds a copy of the source: centre lines of kept segments white, rejected ones black.
void renderMark(const Format& f, const Segments& segs, const Planes& dst);

// Fraction of the frame covered by the mask of renderMask.
double coverage(const Format& f, const Segments& segs, int pad);

}  // namespace sd
