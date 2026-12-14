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

// Temporal support: a scratch stays at its place on the film for several frames, a chance detection does not. Sets
// rejected[i] for every segment of frame win.ref that has a matching segment in fewer than p.support of the other
// frames within +-p.sradius of it (inside the window; where the shot has fewer frames, all of them). Two segments
// match if their rows overlap by at least half of the shorter one and their centre lines are within 3 pixels at both
// ends of the overlap. Every detection of the other frames counts, whatever the temporal step decides about it.
void supportReject(const std::vector<const Segments*>& segs, const Window& win, const Params& p,
                   std::vector<bool>& rejected);

}  // namespace sd
