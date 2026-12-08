// SPDX-License-Identifier: GPL-3.0-only
#include "core/render.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "core/spatial.hpp"

namespace sd {

namespace {

// Centre column of a segment in row y.
float centreAt(const Segment& s, int y) {
  const float dy = s.y1 - s.y0;
  const float t = dy > 0 ? (float(y) - s.y0) / dy : 0.0f;
  return s.x0 + t * (s.x1 - s.x0);
}

// Calls fn(y, x_begin, x_end) for every row of a segment, clipped to the frame; x_end is exclusive.
template <typename Fn>
void forEachRow(const Segment& s, int w, int h, float halfwidth, int pad, Fn fn) {
  const int ya = std::max(0, int(std::ceil(s.y0)));
  const int yb = std::min(h - 1, int(std::floor(s.y1)));
  for (int y = ya; y <= yb; y++) {
    const float xc = centreAt(s, y);
    const int xa = std::max(0, int(std::lround(xc - halfwidth)) - pad);
    const int xb = std::min(w - 1, int(std::lround(xc + halfwidth)) + pad);
    if (xa <= xb) fn(y, xa, xb + 1);
  }
}

float halfWidth(const Segment& s) { return std::max(0.0f, (s.width - 1.0f) * 0.5f); }

void setRow(std::vector<uint8_t>& m, int w, int y, int xa, int xb) {
  xa = std::max(0, xa);
  xb = std::min(w, xb);
  if (xa < xb) std::memset(&m[size_t(y) * size_t(w) + size_t(xa)], 1, size_t(xb - xa));
}

void bandSegment(const Format& f, const Segment& s, int pad, std::vector<uint8_t>& m) {
  forEachRow(s, f.width, f.height, halfWidth(s), pad, [&](int y, int xa, int xb) { setRow(m, f.width, y, xa, xb); });
}

// Pixel mask of one segment (after Liu, Liu, Yan, Heritage Science 12:5, 2024): the band of half width H around the
// segment is cut into blocks of 2H+1 rows; a pixel belongs to the scratch if its grey value, weighted by
// 1 - a*exp(-d^2 / 2 sigma^2) (d = distance to the segment centre), lies more than thr below the block mean of the
// weighted values (light scratches: the grey values are inverted first). The weight lowers the centre by a = 10% like
// the paper's sigma = 4, so a row where the scratch fades keeps a thin centre line. Per row only the run through the
// lowest weighted pixel near the centre is kept. Blocks on a background too dark (dark scratch) or too bright (light
// scratch) to tell scratch from background fall back to the band.
template <typename T>
void pixelSegment(const Format& f, const Segment& s, const MaskOptions& o, const ConstPlanes& src,
                  std::vector<uint8_t>& m) {
  const int w = f.width, h = f.height;
  const int ya = std::max(0, int(std::ceil(s.y0)));
  const int yb = std::min(h - 1, int(std::floor(s.y1)));
  if (ya > yb) return;
  const double to8 = f.fp ? 255.0 : 1.0 / double(1 << (f.bits - 8));
  auto g1 = [&](int x, int y) { return greyAt<T>(f, src, x, y) * to8; };
  // Grain is much stronger than a faint scratch row by row: smooth 1-2-1 along the (nearly vertical) scratch.
  auto g = [&](int x, int y) {
    return (g1(x, std::max(0, y - 1)) + 2.0 * g1(x, y) + g1(x, std::min(h - 1, y + 1))) * 0.25;
  };

  const float hw = halfWidth(s);
  const int H = std::max(2, int(std::ceil(s.width)));  // band half width
  const int near = int(std::ceil(hw)) + 1;             // the run must pass within this distance of the centre
  const double sigma = std::max(1.0, 0.5 * double(s.width));
  const double a = 1.0 / (4.0 * std::sqrt(2.0 * 3.14159265358979323846));  // paper: 1/(sqrt(2 pi) sigma), sigma 4

  // Polarity: centre line against the band edges.
  double sc = 0, se = 0;
  int nc = 0, ne = 0;
  for (int y = ya; y <= yb; y++) {
    const int xi = int(std::lround(centreAt(s, y)));
    if (xi >= 0 && xi < w) sc += g(xi, y), nc++;
    for (int x : {xi - H - 1, xi + H + 1})
      if (x >= 0 && x < w) se += g(x, y), ne++;
  }
  if (!nc || !ne) {
    bandSegment(f, s, o.pad, m);
    return;
  }
  const bool dark = sc / nc <= se / ne;

  auto weighted = [&](int x, int y, float xc) {
    const double v = dark ? g(x, y) : 255.0 - g(x, y);
    const double d = double(x) - double(xc);
    return v * (1.0 - a * std::exp(-d * d / (2.0 * sigma * sigma)));
  };

  const int side = 2 * H + 1;
  for (int y0 = ya; y0 <= yb; y0 += side) {
    const int y1 = std::min(yb, y0 + side - 1);
    double sum = 0, sumg = 0;
    int n = 0;
    for (int y = y0; y <= y1; y++) {
      const float xc = centreAt(s, y);
      const int xi = int(std::lround(xc));
      for (int x = std::max(0, xi - H); x <= std::min(w - 1, xi + H); x++) {
        sum += weighted(x, y, xc);
        sumg += g(x, y);
        n++;
      }
    }
    if (!n) continue;
    const double mean = sumg / n;
    if (dark ? mean < 35.0 : mean > 220.0) {
      for (int y = y0; y <= y1; y++) {
        const float xc = centreAt(s, y);
        setRow(m, w, y, int(std::lround(xc - hw)) - o.pad, int(std::lround(xc + hw)) + o.pad + 1);
      }
      continue;
    }
    const double t = sum / n - o.thr;
    for (int y = y0; y <= y1; y++) {
      const float xc = centreAt(s, y);
      const int xi = int(std::lround(xc));
      const int lo = std::max(0, xi - H), hi = std::min(w - 1, xi + H);
      int best = -1;
      double bv = 0;
      for (int x = std::max(lo, xi - near); x <= std::min(hi, xi + near); x++) {
        const double v = weighted(x, y, xc);
        if (best < 0 || v < bv) best = x, bv = v;
      }
      if (best < 0 || bv >= t) continue;
      int xa = best, xb = best;
      while (xa > lo && weighted(xa - 1, y, xc) < t) xa--;
      while (xb < hi && weighted(xb + 1, y, xc) < t) xb++;
      setRow(m, w, y, xa - o.pad, xb + o.pad + 1);
    }
  }
}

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

std::vector<uint8_t> buildMask(const Format& f, const Segments& segs, const MaskOptions& o, const ConstPlanes* src) {
  std::vector<uint8_t> m(size_t(f.width) * size_t(f.height), 0);
  for (const Segment& s : segs) {
    if (s.rejected) continue;
    if (o.mode == 1 && src) {
      if (f.fp) {
        pixelSegment<float>(f, s, o, *src, m);
      } else if (f.bits > 8) {
        pixelSegment<uint16_t>(f, s, o, *src, m);
      } else {
        pixelSegment<uint8_t>(f, s, o, *src, m);
      }
    } else {
      bandSegment(f, s, o.pad, m);
    }
  }
  return m;
}

void renderMask(const Format& f, const std::vector<uint8_t>& mask, const Planes& dst) {
  const bool rgb = f.family == Family::RGB;
  for (int i = 0; i < f.planes; i++) {
    const bool chroma = f.family == Family::YUV && i > 0;
    const int pw = f.planeWidth(i), ph = f.planeHeight(i);
    for (int y = 0; y < ph; y++) {
      uint8_t* row = dst.ptr[i] + y * dst.stride[i];
      fillRow(f, row, 0, pw, false, chroma);
      if (chroma || (i > 0 && !rgb)) continue;
      const uint8_t* mr = &mask[size_t(y) * size_t(pw)];
      for (int x = 0; x < pw;) {
        if (!mr[x]) {
          x++;
          continue;
        }
        int e = x;
        while (e < pw && mr[e]) e++;
        fillRow(f, row, x, e, true, false);
        x = e;
      }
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

double coverage(const std::vector<uint8_t>& mask) {
  if (mask.empty()) return 0.0;
  size_t n = 0;
  for (uint8_t v : mask) n += v;
  return double(n) / double(mask.size());
}

}  // namespace sd
