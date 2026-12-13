// SPDX-License-Identifier: GPL-3.0-only
#include "core/spatial.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "core/acontrario.hpp"
#include "core/boxes.hpp"
#include "core/buffers.hpp"
#include "core/prof.hpp"

namespace sd {

namespace {

template <typename T>
const T* row(const ConstPlanes& s, int plane, int y) {
  return reinterpret_cast<const T*>(s.ptr[plane] + y * s.stride[plane]);
}

template <typename T>
void readGrey(const Format& f, const ConstPlanes& src, std::vector<double>& g) {
  const int w = f.width, h = f.height;
  if (f.family != Family::RGB) {
    for (int y = 0; y < h; y++) {
      const T* r = row<T>(src, 0, y);
      for (int x = 0; x < w; x++) g[size_t(y) * size_t(w) + size_t(x)] = double(r[x]);
    }
    return;
  }
  for (int y = 0; y < h; y++) {
    const T* r = row<T>(src, 0, y);
    const T* gg = row<T>(src, 1, y);
    const T* b = row<T>(src, 2, y);
    for (int x = 0; x < w; x++)
      g[size_t(y) * size_t(w) + size_t(x)] = greyOfRgb(double(r[x]), double(gg[x]), double(b[x]), f.fp);
  }
}

struct TagGauss;
struct TagGaussTmp;
struct TagDev;
struct TagC1;
struct TagC2;
struct TagKappaIntegral;
struct TagKappaCols;

// 3x3 Gaussian, sigma 1, edges replicated; horizontal pass first. Produced row by row: the horizontal pass of the
// three input rows in use is kept in a ring (rows -1 .. h, edges replicated).
class Gauss3Rows {
 public:
  Gauss3Rows(const double* in, int w, int h, const KernelTable& kt)
      : in_(in), w_(w), h_(h), kt_(kt), ring_(buffer<double, TagGaussTmp>(3 * size_t(w))) {
    k_[0] = std::exp(-0.5);
    k_[1] = std::exp(0.0);
    k_[2] = std::exp(-0.5);
    const double sum = (k_[0] + k_[1]) + k_[2];
    for (double& v : k_) v /= sum;
  }
  // Row y (rows in increasing order) into o.
  void row(int y, double* o) {
    while (next_ <= y + 1) horizontal(next_++);
    kt_.tap3(slot(y - 1), slot(y), slot(y + 1), o, w_, k_[0], k_[1], k_[2]);
  }

 private:
  double* slot(int j) { return &ring_[size_t((j + 1) % 3) * size_t(w_)]; }
  void horizontal(int j) {
    const int w = w_;
    const double* r = &in_[size_t(std::min(std::max(j, 0), h_ - 1)) * size_t(w)];
    double* t = slot(j);
    auto cx = [w](int x) { return std::min(std::max(x, 0), w - 1); };
    auto px = [&](int x) { t[x] = ((k_[0] * r[cx(x - 1)]) + k_[1] * r[x]) + k_[2] * r[cx(x + 1)]; };
    px(0);
    if (w > 2) kt_.tap3(r, r + 1, r + 2, t + 1, w - 2, k_[0], k_[1], k_[2]);
    if (w > 1) px(w - 1);
  }
  const double* in_;
  int w_, h_;
  const KernelTable& kt_;
  std::vector<double>& ring_;
  double k_[3];
  int next_ = -1;
};

// Horizontal run of c1 pixels through (x, y): its width, 0 if (x, y) is not a c1 pixel.
int runWidth(const std::vector<uint8_t>& c1, int w, int x, int y, int cap) {
  const uint8_t* r = &c1[size_t(y) * size_t(w)];
  if (!r[x]) return 0;
  int a = x, b = x;
  while (a > 0 && r[a - 1] && x - a < cap) a--;
  while (b < w - 1 && r[b + 1] && b - x < cap) b++;
  return b - a + 1;
}

}  // namespace

void greyImage(const Format& f, const ConstPlanes& src, std::vector<double>& g) {
  g.resize(size_t(f.width) * size_t(f.height));
  if (f.fp) {
    readGrey<float>(f, src, g);
  } else if (f.bits > 8) {
    readGrey<uint16_t>(f, src, g);
  } else {
    readGrey<uint8_t>(f, src, g);
  }
}

Segments spatialSegments(const std::vector<double>& grey, const Format& f, const Params& p, const KernelTable& k) {
  const int w = f.width, h = f.height;
  // 8-bit grey level -> code values: bit shift for integer formats (as limited-range depth conversions do), 1/255 for
  // float.
  const double scale = f.fp ? 1.0 / 255.0 : double(1 << (f.bits - 8));
  SD_LAP_START;

  // Gaussian, rounded to whole 8-bit grey levels at every bit depth (Matlab imfilter on 8-bit images; the
  // thresholds are in 8-bit grey levels, and faint scratches of 2-4 levels depend on this quantisation).
  // Each row is used only by the pixel criteria of that row, so it is computed when they need it.
  Gauss3Rows gauss(grey.data(), w, h, k);
  std::vector<double>& g = buffer<double, TagGauss>(size_t(w));

  const int side = std::max(int(std::nearbyint(double(w) / double(p.box))), 1);
  const int hs = side / 2;
  // c1: distance to the median of x-2, x-1, x+1, x+2; c2: left/right means (x-5..x-3, x+3..x+5) alike.
  // The middle two of four values are max(min(a, b), min(c, d)) and min(max(a, b), max(c, d)).
  // Produced row by row ahead of the threshold pass below, which needs rows y .. y + hs of the distances for row y
  // (the later ones through the summed-area table): kept in a ring instead of whole images.
  const int nring = (p.kappa > 0 ? hs : 0) + 2;
  std::vector<double>& dev = buffer<double, TagDev>(size_t(nring) * size_t(w));
  std::vector<uint8_t>& c2 = buffer<uint8_t, TagC2>(size_t(nring) * size_t(w));
  auto devRow = [&](int y) { return &dev[size_t(y % nring) * size_t(w)]; };
  auto c2Row = [&](int y) { return &c2[size_t(y % nring) * size_t(w)]; };
  const double savg = p.savg * scale;
  auto cx = [w](int x) { return std::min(std::max(x, 0), w - 1); };
  int produced = 0;  // rows of dev and c2 computed so far
  auto produce = [&](int last) {  // rows up to last
    for (int y = produced; y <= std::min(last, h - 1); y = ++produced) {
      gauss.row(y, g.data());
      k.round(g.data(), size_t(w), scale);
      SD_LAP(kProfGauss);
      const double* r = g.data();
      double* d = devRow(y);
      uint8_t* c = c2Row(y);
      auto px = [&](int x, double a0, double a1, double a3, double a4, double l0, double l1, double l2, double r0,
                    double r1, double r2) {
        const double lo = std::max(std::min(a0, a1), std::min(a3, a4));
        const double hi = std::min(std::max(a0, a1), std::max(a3, a4));
        const double med = 0.5 * (lo + hi);
        const double left = ((l0 + l1) + l2) / 3.0;
        const double right = ((r0 + r1) + r2) / 3.0;
        d[x] = std::fabs(r[x] - med);
        c[x] = std::fabs(left - right) <= savg;
      };
      auto clamped = [&](int x) {
        px(x, r[cx(x - 2)], r[cx(x - 1)], r[cx(x + 1)], r[cx(x + 2)], r[cx(x - 5)], r[cx(x - 4)], r[cx(x - 3)],
           r[cx(x + 3)], r[cx(x + 4)], r[cx(x + 5)]);
      };
      const int xa = std::min(5, w), xb = std::max(w - 5, xa);
      for (int x = 0; x < xa; x++) clamped(x);
      k.criteria(r, d, c, xa, xb, savg);
      for (int x = xb; x < w; x++) clamped(x);
      SD_LAP(kProfCriteria);
    }
  };
  const double smed = p.smed * scale;
  std::vector<uint8_t>& c1 = buffer<uint8_t, TagC1>(size_t(w) * size_t(h));
  thread_local Grid grid;
  grid.w = w;
  grid.h = h;
  grid.b.resize(size_t(w) * size_t(h));
  if (p.kappa > 0) {
    // Rows y - hs .. y + hs + 1 of the summed-area table are in use for row y.
    IntegralRows<double, double> ii(devRow, w, 2 * hs + 2, buffer<double, TagKappaIntegral>(0),
                                    buffer<double, TagKappaCols>(0));
    const BoxBounds bx(w, -hs, hs + 1), by(h, -hs, hs + 1);
    // Columns whose box is not clipped left or right: constant box width and area within a row, one kernel call.
    const int xa = std::min(hs, w), xb = std::max(xa, w - hs);
    for (int y = 0; y < h; y++) {
      const size_t o = size_t(y) * size_t(w);
      const int y0 = by.a[size_t(y)], y1 = by.b[size_t(y)];
      produce(y + hs);                // the distances the summed-area rows up to y1 = y + hs + 1 need
      const double* r1 = ii.row(y1);  // the higher row first: the lower one is then still in the ring
      const double* r0 = ii.row(y0);
      const double* d = devRow(y);
      auto edge = [&](int x) {
        const int x0 = bx.a[size_t(x)], x1 = bx.b[size_t(x)];
        const double s = r1[x1] - r0[x1] - r1[x0] + r0[x0];
        const double mean = s / double(std::max((y1 - y0) * (x1 - x0), 1));
        c1[o + size_t(x)] = d[x] >= std::max(smed, p.kappa * mean);
      };
      for (int x = 0; x < xa; x++) edge(x);
      k.kappaRow(r0, r1, d, &c1[o], xa, xb, -hs, hs + 1, double(std::max((y1 - y0) * (2 * hs + 1), 1)), p.kappa,
                 smed);
      for (int x = xb; x < w; x++) edge(x);
      const uint8_t* c = c2Row(y);
      for (int x = 0; x < w; x++) grid.b[o + size_t(x)] = c1[o + size_t(x)] & c[x];
      SD_LAP(kProfKappa);
    }
  } else {
    for (int y = 0; y < h; y++) {
      produce(y);
      const size_t o = size_t(y) * size_t(w);
      const double* d = devRow(y);
      const uint8_t* c = c2Row(y);
      for (int x = 0; x < w; x++) {
        c1[o + size_t(x)] = d[x] >= smed;
        grid.b[o + size_t(x)] = c1[o + size_t(x)] & c[x];
      }
      SD_LAP(kProfKappa);
    }
  }

  localProbability(grid, side, k);
  SD_LAP(kProfDensity);

  const double minlen = p.minlen < 1.0 ? p.minlen * h : p.minlen;
  GroupingParams gp;
  gp.maxAngle = p.maxangle;
  gp.logEps = p.eps * std::log(10.0);
  gp.minlen = int(std::ceil(minlen));
  gp.exclusion = p.exclusion;
  const std::vector<LineSegment> segs = group(grid, gp, k);
  SD_LAP_RESET;  // grouping is timed inside group()

  Segments out;
  std::vector<int> widths;
  for (const LineSegment& s : segs) {
    if (double(s.ys.back() - s.ys.front() + 1) < minlen) continue;
    if (p.polarity != 0) {
      // Bright or dark: the segment's pixels against the mean of the pixels 3 columns left and right, summed along
      // the segment (the grey image, not the blurred one).
      double sum = 0.0;
      for (size_t q = 0; q < s.ys.size(); q++) {
        const double* r = &grey[size_t(s.ys[q]) * size_t(w)];
        const int x = s.xs[q];
        sum += r[x] - 0.5 * (r[std::max(x - 3, 0)] + r[std::min(x + 3, w - 1)]);
      }
      if ((sum >= 0.0 ? 1 : -1) != p.polarity) continue;
    }
    Segment o;
    o.x0 = float(s.xs.front());
    o.y0 = float(s.ys.front());
    o.x1 = float(s.xs.back());
    o.y1 = float(s.ys.back());
    o.lognfa = float(s.lnfa / std::log(10.0));
    long long sx = 0, sy = 0;
    for (size_t q = 0; q < s.ys.size(); q++) {
      sx += s.xs[q];
      sy += s.ys[q];
    }
    o.cx = double(sx) / double(s.ys.size());
    o.cy = double(sy) / double(s.ys.size());
    widths.clear();
    for (size_t q = 0; q < s.ys.size(); q++) {
      const int wd = runWidth(c1, w, s.xs[q], s.ys[q], 15);
      if (wd) widths.push_back(wd);
    }
    if (!widths.empty()) {
      std::nth_element(widths.begin(), widths.begin() + (widths.size() - 1) / 2, widths.end());
      o.width = float(widths[(widths.size() - 1) / 2]);
    }
    if (p.consensus > 0 && p.tradius > 0 && w <= int(kNoPixel)) {  // wider frames: columns do not fit, no test
      std::vector<uint16_t> px(size_t(s.ys.back() - s.ys.front() + 1), kNoPixel);
      for (size_t q = 0; q < s.ys.size(); q++) px[size_t(s.ys[q] - s.ys.front())] = uint16_t(s.xs[q]);
      o.px = std::make_shared<const std::vector<uint16_t>>(std::move(px));
    }
    out.push_back(o);
  }
  SD_LAP(kProfWidth);
  return out;
}

}  // namespace sd
