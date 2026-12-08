// SPDX-License-Identifier: GPL-3.0-only
// Frame property names and contents, shared by both hosts.
#pragma once

#include <vector>

#include "core/frame.hpp"

namespace sd {

constexpr const char* kPropCount = "ScratchCount";        // int: kept segments
constexpr const char* kPropRejected = "ScratchRejected";  // int: segments rejected by the temporal step
constexpr const char* kPropCoverage = "ScratchCoverage";  // float: fraction of the frame inside the mask
constexpr const char* kPropSegments = "ScratchSegments";  // float array, 6 per kept segment; absent if none
constexpr int kValuesPerSegment = 6;                      // x0, y0, x1, y1, log10 NFA, width

struct PropValues {
  int count = 0;
  int rejected = 0;
  std::vector<double> segments;
};

inline PropValues propValues(const Segments& segs) {
  PropValues v;
  for (const Segment& s : segs) {
    if (s.rejected) {
      v.rejected++;
      continue;
    }
    v.count++;
    v.segments.insert(v.segments.end(), {double(s.x0), double(s.y0), double(s.x1), double(s.y1), double(s.lognfa),
                                         double(s.width)});
  }
  return v;
}

}  // namespace sd
