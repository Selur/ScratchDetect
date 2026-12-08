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
  // Matlab rgb2gray weights; integer formats are rounded to code values like rgb2gray on integer images.
  for (int y = 0; y < h; y++) {
    const T* r = row<T>(src, 0, y);
    const T* gg = row<T>(src, 1, y);
    const T* b = row<T>(src, 2, y);
    for (int x = 0; x < w; x++) {
      const double v = 0.298936021293775 * double(r[x]) + 0.587043074451121 * double(gg[x]) +
                       0.114020904255103 * double(b[x]);
      g[size_t(y) * size_t(w) + size_t(x)] = f.fp ? v : std::nearbyint(v);
    }
  }
}

struct TagGauss;
struct TagGaussTmp;
struct TagDev;
struct TagC1;
struct TagC2;
struct TagKappaIntegral;

// 3x3 Gaussian, sigma 1, edges replicated; horizontal pass first. Returns a thread-local buffer.
std::vector<double>& gauss3(const std::vector<double>& in, int w, int h) {
  double k[3] = {std::exp(-0.5), std::exp(0.0), std::exp(-0.5)};
  const double sum = (k[0] + k[1]) + k[2];
  for (double& v : k) v /= sum;
  auto cx = [w](int x) { return std::min(std::max(x, 0), w - 1); };
  auto cy = [h](int y) { return std::min(std::max(y, 0), h - 1); };
  std::vector<double>& tmp = buffer<double, TagGaussTmp>(size_t(w) * size_t(h + 2));
  std::vector<double>& out = buffer<double, TagGauss>(size_t(w) * size_t(h));
  for (int y = -1; y <= h; y++) {
    const double* r = &in[size_t(cy(y)) * size_t(w)];
    double* t = &tmp[size_t(y + 1) * size_t(w)];
    auto px = [&](int x) { t[x] = ((k[0] * r[cx(x - 1)]) + k[1] * r[x]) + k[2] * r[cx(x + 1)]; };
    px(0);
    for (int x = 1; x < w - 1; x++) t[x] = ((k[0] * r[x - 1]) + k[1] * r[x]) + k[2] * r[x + 1];
    if (w > 1) px(w - 1);
  }
  for (int y = 0; y < h; y++) {
    const double* t0 = &tmp[size_t(y) * size_t(w)];
    const double* t1 = t0 + w;
    const double* t2 = t1 + w;
    double* o = &out[size_t(y) * size_t(w)];
    for (int x = 0; x < w; x++) o[x] = ((k[0] * t0[x]) + k[1] * t1[x]) + k[2] * t2[x];
  }
  return out;
}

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

std::vector<double> greyImage(const Format& f, const ConstPlanes& src) {
  std::vector<double> g(size_t(f.width) * size_t(f.height));
  if (f.fp) {
    readGrey<float>(f, src, g);
  } else if (f.bits > 8) {
    readGrey<uint16_t>(f, src, g);
  } else {
    readGrey<uint8_t>(f, src, g);
  }
  return g;
}

Segments spatialSegments(const std::vector<double>& grey, const Format& f, const Params& p) {
  const int w = f.width, h = f.height;
  // 8-bit grey level -> code values: bit shift for integer formats (as limited-range depth conversions do), 1/255 for
  // float.
  const double scale = f.fp ? 1.0 / 255.0 : double(1 << (f.bits - 8));
  SD_LAP_START;

  // Gaussian, rounded to whole 8-bit grey levels at every bit depth (Matlab imfilter on 8-bit images; the
  // thresholds are in 8-bit grey levels, and faint scratches of 2-4 levels depend on this quantisation).
  std::vector<double>& g = gauss3(grey, w, h);
  if (scale == 1.0) {
    for (double& v : g) v = std::nearbyint(v);
  } else {
    for (double& v : g) v = std::nearbyint(v / scale) * scale;
  }
  SD_LAP(kProfGauss);

  // c1: distance to the median of x-2, x-1, x+1, x+2; c2: left/right means (x-5..x-3, x+3..x+5) alike.
  // The middle two of four values are max(min(a, b), min(c, d)) and min(max(a, b), max(c, d)).
  std::vector<double>& dev = buffer<double, TagDev>(size_t(w) * size_t(h));
  std::vector<uint8_t>& c2 = buffer<uint8_t, TagC2>(size_t(w) * size_t(h));
  const double savg = p.savg * scale;
  auto cx = [w](int x) { return std::min(std::max(x, 0), w - 1); };
  for (int y = 0; y < h; y++) {
    const double* r = &g[size_t(y) * size_t(w)];
    double* d = &dev[size_t(y) * size_t(w)];
    uint8_t* c = &c2[size_t(y) * size_t(w)];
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
    for (int x = xa; x < xb; x++)
      px(x, r[x - 2], r[x - 1], r[x + 1], r[x + 2], r[x - 5], r[x - 4], r[x - 3], r[x + 3], r[x + 4], r[x + 5]);
    for (int x = xb; x < w; x++) clamped(x);
  }
  SD_LAP(kProfCriteria);
  const int side = std::max(int(std::nearbyint(double(w) / double(p.box))), 1);
  const double smed = p.smed * scale;
  std::vector<uint8_t>& c1 = buffer<uint8_t, TagC1>(size_t(w) * size_t(h));
  thread_local Grid grid;
  grid.w = w;
  grid.h = h;
  grid.b.resize(size_t(w) * size_t(h));
  if (p.kappa > 0) {
    std::vector<double>& ii = buffer<double, TagKappaIntegral>(0);
    integral(dev, w, h, ii);
    const BoxBounds bx(w, -(side / 2), side / 2 + 1), by(h, -(side / 2), side / 2 + 1);
    for (int y = 0; y < h; y++)
      for (int x = 0; x < w; x++) {
        const double thr = std::max(smed, p.kappa * boxMean(ii, w, by, bx, y, x));
        c1[size_t(y) * size_t(w) + size_t(x)] = dev[size_t(y) * size_t(w) + size_t(x)] >= thr;
      }
  } else {
    for (size_t i = 0; i < dev.size(); i++) c1[i] = dev[i] >= smed;
  }
  for (size_t i = 0; i < c1.size(); i++) grid.b[i] = c1[i] & c2[i];
  SD_LAP(kProfKappa);

  localProbability(grid, side);
  SD_LAP(kProfDensity);

  const double minlen = p.minlen < 1.0 ? p.minlen * h : p.minlen;
  GroupingParams gp;
  gp.maxAngle = p.maxangle;
  gp.logEps = p.eps * std::log(10.0);
  gp.minlen = int(std::ceil(minlen));
  gp.exclusion = p.exclusion;
  const std::vector<LineSegment> segs = group(grid, gp);
  SD_LAP_RESET;  // grouping is timed inside group()

  Segments out;
  std::vector<int> widths;
  for (const LineSegment& s : segs) {
    if (double(s.ys.back() - s.ys.front() + 1) < minlen) continue;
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
    out.push_back(o);
  }
  SD_LAP(kProfWidth);
  return out;
}

}  // namespace sd
