// SPDX-License-Identifier: GPL-3.0-only
// Host-neutral description of a video format, frame planes and detected scratch segments.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace sd {

enum class Family { Gray, YUV, RGB };

struct Format {
  Family family = Family::Gray;
  int bits = 8;        // 8..16 integer or 32 float
  bool fp = false;
  int width = 0;       // luma / full plane size
  int height = 0;
  int ssw = 0;         // chroma subsampling (log2), YUV only
  int ssh = 0;
  int planes = 1;      // 1 (Gray) or 3 (YUV, RGB); alpha is not touched
  int bytesPerSample() const { return fp ? 4 : (bits > 8 ? 2 : 1); }
  int planeWidth(int i) const { return family == Family::YUV && i > 0 ? width >> ssw : width; }
  int planeHeight(int i) const { return family == Family::YUV && i > 0 ? height >> ssh : height; }
};

struct ConstPlanes {
  const uint8_t* ptr[3] = {nullptr, nullptr, nullptr};
  ptrdiff_t stride[3] = {0, 0, 0};  // bytes
};

struct Planes {
  uint8_t* ptr[3] = {nullptr, nullptr, nullptr};
  ptrdiff_t stride[3] = {0, 0, 0};  // bytes
};

// One detected scratch segment, in luma pixel coordinates (y0 <= y1).
struct Segment {
  float x0 = 0, y0 = 0, x1 = 0, y1 = 0;
  float lognfa = 0;  // log10 of the number of false alarms (more negative = more certain)
  float width = 1;   // estimated scratch width in pixels
  bool rejected = false;  // rejected by the temporal step
  double cx = 0, cy = 0;  // mean position of the segment's pixels (temporal step)
  // Column of the segment in every row from y0 to y1, kNoPixel where the row is not part of it (given to another
  // segment by the exclusion). Only kept for the consensus test; shared by the copies of the segment.
  std::shared_ptr<const std::vector<uint16_t>> px;
};

constexpr uint16_t kNoPixel = 0xFFFF;

using Segments = std::vector<Segment>;

}  // namespace sd
