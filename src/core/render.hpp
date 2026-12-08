// SPDX-License-Identifier: GPL-3.0-only
// Output of the detections: binary mask, marks drawn on the source, masked fraction.
#pragma once

#include <cstdint>
#include <vector>

#include "core/frame.hpp"

namespace sd {

struct MaskOptions {
  int pad = 1;       // pixels added on both sides of the masked part of a row
  int mode = 0;      // 0 = band of the estimated width, 1 = only the scratch pixels inside a band around the segment
  double thr = 5.0;  // mode 1: minimum distance of a scratch pixel beyond the block mean (8-bit grey levels)
};

// Binary luma-size mask (1 = scratch) of the kept segments; rejected segments are not part of it. Mode 1 needs the
// grey image of the frame (code values of f, as made by greyImage); mode 0 ignores it.
std::vector<uint8_t> buildMask(const Format& f, const Segments& segs, const MaskOptions& o,
                               const std::vector<double>* grey);

// Luma (Gray/YUV) or all planes (RGB) = peak where the mask is set, 0 elsewhere; YUV chroma neutral.
void renderMask(const Format& f, const std::vector<uint8_t>& mask, const Planes& dst);

// dst holds a copy of the source: centre lines of kept segments white, rejected ones black.
void renderMark(const Format& f, const Segments& segs, const Planes& dst);

// Fraction of the frame covered by the mask.
double coverage(const std::vector<uint8_t>& mask);

}  // namespace sd
