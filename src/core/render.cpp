// SPDX-License-Identifier: GPL-3.0-only
#include "core/render.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace sd {

namespace {

// Calls fn(y, x_begin, x_end) for every row of a segment, clipped to the frame; x_end is exclusive.
template <typename Fn>
void forEachRow(const Segment& s, int w, int h, float halfwidth, int pad, Fn fn) {
  const int ya = std::max(0, int(std::ceil(s.y0)));
  const int yb = std::min(h - 1, int(std::floor(s.y1)));
  const float dy = s.y1 - s.y0;
  for (int y = ya; y <= yb; y++) {
    const float t = dy > 0 ? (float(y) - s.y0) / dy : 0.0f;
    const float xc = s.x0 + t * (s.x1 - s.x0);
    const int xa = std::max(0, int(std::lround(xc - halfwidth)) - pad);
    const int xb = std::min(w - 1, int(std::lround(xc + halfwidth)) + pad);
    if (xa <= xb) fn(y, xa, xb + 1);
  }
}

float halfWidth(const Segment& s) { return std::max(0.0f, (s.width - 1.0f) * 0.5f); }

struct Values {
  uint32_t peak = 255, zero = 0, neutral = 128;
  float fpeak = 1.0f, fzero = 0.0f, fneutral = 0.0f;
};

Values values(const Format& f) {
  Values v;
  if (!f.fp) {
    v.peak = (1u << f.bits) - 1;
    v.neutral = 1u << (f.bits - 1);
  }
  return v;
}

// Fills x in [xa, xb) of a row with a value.
void fillRow(const Format& f, uint8_t* row, int xa, int xb, bool peak, bool chroma) {
  const Values v = values(f);
  if (f.fp) {
    const float val = chroma ? v.fneutral : (peak ? v.fpeak : v.fzero);
    std::fill(reinterpret_cast<float*>(row) + xa, reinterpret_cast<float*>(row) + xb, val);
  } else if (f.bits > 8) {
    const uint16_t val = uint16_t(chroma ? v.neutral : (peak ? v.peak : v.zero));
    std::fill(reinterpret_cast<uint16_t*>(row) + xa, reinterpret_cast<uint16_t*>(row) + xb, val);
  } else {
    const uint8_t val = uint8_t(chroma ? v.neutral : (peak ? v.peak : v.zero));
    std::fill(row + xa, row + xb, val);
  }
}

}  // namespace

void renderMask(const Format& f, const Segments& segs, int pad, const Planes& dst) {
  const bool rgb = f.family == Family::RGB;
  for (int i = 0; i < f.planes; i++) {
    const bool chroma = f.family == Family::YUV && i > 0;
    const int pw = f.planeWidth(i), ph = f.planeHeight(i);
    for (int y = 0; y < ph; y++) fillRow(f, dst.ptr[i] + y * dst.stride[i], 0, pw, false, chroma);
    if (chroma || (i > 0 && !rgb)) continue;
    for (const Segment& s : segs) {
      if (s.rejected) continue;
      forEachRow(s, pw, ph, halfWidth(s), pad,
                 [&](int y, int xa, int xb) { fillRow(f, dst.ptr[i] + y * dst.stride[i], xa, xb, true, false); });
    }
  }
}

void renderMark(const Format& f, const Segments& segs, const Planes& dst) {
  for (const Segment& s : segs) {
    for (int i = 0; i < f.planes; i++) {
      const bool chroma = f.family == Family::YUV && i > 0;
      const int sx = chroma ? f.ssw : 0, sy = chroma ? f.ssh : 0;
      Segment p = s;
      p.x0 = s.x0 / float(1 << sx);
      p.x1 = s.x1 / float(1 << sx);
      p.y0 = s.y0 / float(1 << sy);
      p.y1 = s.y1 / float(1 << sy);
      forEachRow(p, f.planeWidth(i), f.planeHeight(i), 0.0f, 0, [&](int y, int xa, int xb) {
        fillRow(f, dst.ptr[i] + y * dst.stride[i], xa, xb, !s.rejected, chroma);
      });
    }
  }
}

double coverage(const Format& f, const Segments& segs, int pad) {
  if (f.width <= 0 || f.height <= 0) return 0.0;
  std::vector<uint8_t> m(size_t(f.width) * size_t(f.height), 0);
  for (const Segment& s : segs) {
    if (s.rejected) continue;
    forEachRow(s, f.width, f.height, halfWidth(s), pad, [&](int y, int xa, int xb) {
      std::memset(&m[size_t(y) * size_t(f.width) + size_t(xa)], 1, size_t(xb - xa));
    });
  }
  size_t n = 0;
  for (uint8_t v : m) n += v;
  return double(n) / double(m.size());
}

}  // namespace sd
