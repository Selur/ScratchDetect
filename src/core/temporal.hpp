// SPDX-License-Identifier: GPL-3.0-only
// Temporal filtering: detections that move with the scene are thin vertical objects of the picture, not scratches.
#pragma once

#include <vector>

#include "core/frame.hpp"
#include "core/motion.hpp"
#include "params.hpp"

namespace sd {

struct Window {
  int lo = 0, hi = 0;     // frames lo..hi (inclusive), all in the shot of ref
  int ref = 0;            // the frame that is decided
  bool wholeShot = false; // lo..hi is the whole shot and it starts and ends at a scene cut (cut rule applies)
};

// Matrix mapping coordinates of frame t to frame r; motions[i - lo] maps frame i to i+1.
Affine toReference(const std::vector<Affine>& motions, int lo, int t, int r);

// Rejection flags for the segments of frame win.ref.
// segs[t - lo]: segments of frame t; motions[t - lo]: motion from frame t to t+1 (t < hi); w: frame width.
std::vector<bool> temporalReject(const std::vector<const Segments*>& segs, const std::vector<Affine>& motions, int w,
                                 const Window& win, const Params& p, const KernelTable& k);

}  // namespace sd
