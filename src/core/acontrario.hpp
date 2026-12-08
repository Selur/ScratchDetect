// SPDX-License-Identifier: GPL-3.0-only
// A contrario grouping of a binary image into near-vertical segments.
//
// Background model: independent labels, label probability p per pixel (locally estimated). The number of false
// alarms uses Hoeffding's bound; per line only maximal meaningful segments are kept, then the exclusion principle
// gives every pixel (and its horizontal neighbourhood) to the most meaningful segment only.
#pragma once

#include <cstdint>
#include <vector>

#include "core/kernels.hpp"

namespace sd {

struct Grid {
  int w = 0, h = 0;
  std::vector<uint8_t> b;  // 0/1 labels, row-major
  std::vector<double> p;   // label probability, row-major
};

struct LineSegment {
  std::vector<int> ys, xs;  // pixels (one per row, top to bottom; may have holes after exclusion)
  double lnfa = 0;          // natural log of the number of false alarms
};

struct GroupingParams {
  double maxAngle = 10.0;  // degrees from vertical
  double step = 0.5;       // angle step (degrees)
  double logEps = 0.0;     // natural log of the NFA threshold
  int minlen = 0;          // minimum segment span in rows (<= 1: none)
  int exclusion = 3;       // horizontal exclusion distance (pixels)
  bool hough = true;       // analyse only local maxima of the line counts
  int houghMin = 3;        // minimum detected pixels on an analysed line
};

// Background model: label probability = maximum detection density of the four side x side squares that have the
// pixel as a corner, clipped to [1 / side^2, 1 - 1e-9]. Fills g.p from g.b.
void localProbability(Grid& g, int side, const KernelTable& k);

// log of Hoeffding's bound H(l, k) for mean probability pbar (0 where k <= l * pbar).
double logTail(double l, double k, double pbar);

// Meaningful segments, in the order they were accepted (ascending NFA).
std::vector<LineSegment> group(const Grid& g, const GroupingParams& gp, const KernelTable& k);

}  // namespace sd
