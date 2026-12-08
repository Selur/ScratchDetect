// SPDX-License-Identifier: GPL-3.0-only
#include "core/spatial.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "core/acontrario.hpp"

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

// 3x3 Gaussian, sigma 1, edges replicated; horizontal pass first.
std::vector<double> gauss3(const std::vector<double>& in, int w, int h) {
  double k[3] = {std::exp(-0.5), std::exp(0.0), std::exp(-0.5)};
  const double sum = (k[0] + k[1]) + k[2];
  for (double& v : k) v /= sum;
  auto cx = [w](int x) { return std::min(std::max(x, 0), w - 1); };
  auto cy = [h](int y) { return std::min(std::max(y, 0), h - 1); };
  std::vector<double> tmp(size_t(w) * size_t(h + 2)), out(size_t(w) * size_t(h));
  for (int y = -1; y <= h; y++) {
    const double* r = &in[size_t(cy(y)) * size_t(w)];
    double* t = &tmp[size_t(y + 1) * size_t(w)];
    for (int x = 0; x < w; x++) t[x] = ((k[0] * r[cx(x - 1)]) + k[1] * r[x]) + k[2] * r[cx(x + 1)];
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

// Summed-area table (h+1) x (w+1): column sums first, then row sums.
std::vector<double> integral(const std::vector<double>& v, int w, int h) {
  std::vector<double> col(size_t(w) * size_t(h));
  for (int x = 0; x < w; x++) {
    double s = 0.0;
    for (int y = 0; y < h; y++) {
      s += v[size_t(y) * size_t(w) + size_t(x)];
      col[size_t(y) * size_t(w) + size_t(x)] = s;
    }
  }
  std::vector<double> ii(size_t(w + 1) * size_t(h + 1), 0.0);
  for (int y = 0; y < h; y++) {
    double s = 0.0;
    for (int x = 0; x < w; x++) {
      s += col[size_t(y) * size_t(w) + size_t(x)];
      ii[size_t(y + 1) * size_t(w + 1) + size_t(x + 1)] = s;
    }
  }
  return ii;
}

// Mean over [y0, y1) x [x0, x1), clipped to the image; empty boxes count as area 1.
double boxMean(const std::vector<double>& ii, int w, int h, int y0, int y1, int x0, int x1) {
  y0 = std::min(std::max(y0, 0), h);
  y1 = std::min(std::max(y1, 0), h);
  x0 = std::min(std::max(x0, 0), w);
  x1 = std::min(std::max(x1, 0), w);
  const size_t W = size_t(w) + 1;
  const double s = ii[size_t(y1) * W + size_t(x1)] - ii[size_t(y0) * W + size_t(x1)] - ii[size_t(y1) * W + size_t(x0)] +
                   ii[size_t(y0) * W + size_t(x0)];
  return s / double(std::max((y1 - y0) * (x1 - x0), 1));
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
  const double scale = f.fp ? 1.0 / 255.0 : double((1 << f.bits) - 1) / 255.0;  // 8-bit grey level -> code values

  // Gaussian, rounded to code values for integer formats (Matlab imfilter on integer images).
  std::vector<double> g = gauss3(grey, w, h);
  if (!f.fp)
    for (double& v : g) v = std::nearbyint(v);

  // c1: distance to the median of x-2, x-1, x+1, x+2; c2: left/right means (x-5..x-3, x+3..x+5) alike.
  std::vector<double> dev(size_t(w) * size_t(h));
  std::vector<uint8_t> c2(size_t(w) * size_t(h));
  auto cx = [w](int x) { return std::min(std::max(x, 0), w - 1); };
  for (int y = 0; y < h; y++) {
    const double* r = &g[size_t(y) * size_t(w)];
    for (int x = 0; x < w; x++) {
      double s[4] = {r[cx(x - 2)], r[cx(x - 1)], r[cx(x + 1)], r[cx(x + 2)]};
      std::sort(s, s + 4);
      const double med = 0.5 * (s[1] + s[2]);
      const double left = ((r[cx(x - 5)] + r[cx(x - 4)]) + r[cx(x - 3)]) / 3.0;
      const double right = ((r[cx(x + 3)] + r[cx(x + 4)]) + r[cx(x + 5)]) / 3.0;
      dev[size_t(y) * size_t(w) + size_t(x)] = std::fabs(r[x] - med);
      c2[size_t(y) * size_t(w) + size_t(x)] = std::fabs(left - right) <= p.savg * scale;
    }
  }
  const int side = std::max(int(std::nearbyint(double(w) / double(p.box))), 1);
  const double smed = p.smed * scale;
  std::vector<uint8_t> c1(size_t(w) * size_t(h));
  Grid grid;
  grid.w = w;
  grid.h = h;
  grid.b.resize(size_t(w) * size_t(h));
  if (p.kappa > 0) {
    const std::vector<double> ii = integral(dev, w, h);
    const int r = side / 2;
    for (int y = 0; y < h; y++)
      for (int x = 0; x < w; x++) {
        const double thr = std::max(smed, p.kappa * boxMean(ii, w, h, y - r, y + r + 1, x - r, x + r + 1));
        c1[size_t(y) * size_t(w) + size_t(x)] = dev[size_t(y) * size_t(w) + size_t(x)] >= thr;
      }
  } else {
    for (size_t i = 0; i < dev.size(); i++) c1[i] = dev[i] >= smed;
  }
  for (size_t i = 0; i < c1.size(); i++) grid.b[i] = c1[i] & c2[i];

  // Background model: maximum detection density of the four side x side squares with the pixel as a corner.
  {
    std::vector<double> bd(grid.b.begin(), grid.b.end());
    const std::vector<double> ii = integral(bd, w, h);
    const double floor = 1.0 / double(side * side), ceil = 1.0 - 1e-9;
    grid.p.resize(size_t(w) * size_t(h));
    for (int y = 0; y < h; y++)
      for (int x = 0; x < w; x++) {
        const double d = std::max(std::max(boxMean(ii, w, h, y - side + 1, y + 1, x - side + 1, x + 1),
                                           boxMean(ii, w, h, y - side + 1, y + 1, x, x + side)),
                                  std::max(boxMean(ii, w, h, y, y + side, x - side + 1, x + 1),
                                           boxMean(ii, w, h, y, y + side, x, x + side)));
        grid.p[size_t(y) * size_t(w) + size_t(x)] = std::min(std::max(d, floor), ceil);
      }
  }

  const double minlen = p.minlen < 1.0 ? p.minlen * h : p.minlen;
  GroupingParams gp;
  gp.maxAngle = p.maxangle;
  gp.logEps = p.eps * std::log(10.0);
  gp.minlen = int(std::ceil(minlen));
  gp.exclusion = p.exclusion;
  const std::vector<LineSegment> segs = group(grid, gp);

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
  return out;
}

}  // namespace sd
