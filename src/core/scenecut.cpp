// SPDX-License-Identifier: GPL-3.0-only
#include "core/scenecut.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace sd {

namespace {

std::vector<uint8_t> sobelEdges(const std::vector<double>& g, int w, int h, double thr) {
  auto at = [&](int x, int y) {
    return g[size_t(std::min(std::max(y, 0), h - 1)) * size_t(w) + size_t(std::min(std::max(x, 0), w - 1))];
  };
  std::vector<uint8_t> e(size_t(w) * size_t(h));
  for (int y = 0; y < h; y++)
    for (int x = 0; x < w; x++) {
      const double gx = (at(x + 1, y - 1) + 2 * at(x + 1, y) + at(x + 1, y + 1)) -
                        (at(x - 1, y - 1) + 2 * at(x - 1, y) + at(x - 1, y + 1));
      const double gy = (at(x - 1, y + 1) + 2 * at(x, y + 1) + at(x + 1, y + 1)) -
                        (at(x - 1, y - 1) + 2 * at(x, y - 1) + at(x + 1, y - 1));
      e[size_t(y) * size_t(w) + size_t(x)] = std::hypot(gx, gy) >= thr;
    }
  return e;
}

// Square (2r+1)^2 dilation, separable, no wrap-around.
std::vector<uint8_t> dilate(const std::vector<uint8_t>& m, int w, int h, int r) {
  std::vector<uint8_t> t(m.size()), out(m.size());
  for (int y = 0; y < h; y++)
    for (int x = 0; x < w; x++) {
      uint8_t v = 0;
      for (int d = std::max(x - r, 0); d <= std::min(x + r, w - 1) && !v; d++) v = m[size_t(y) * size_t(w) + size_t(d)];
      t[size_t(y) * size_t(w) + size_t(x)] = v;
    }
  for (int y = 0; y < h; y++)
    for (int x = 0; x < w; x++) {
      uint8_t v = 0;
      for (int d = std::max(y - r, 0); d <= std::min(y + r, h - 1) && !v; d++) v = t[size_t(d) * size_t(w) + size_t(x)];
      out[size_t(y) * size_t(w) + size_t(x)] = v;
    }
  return out;
}

}  // namespace

double edgeChangeRatio(const std::vector<double>& f0, const std::vector<double>& f1, int w, int h) {
  const std::vector<uint8_t> e0 = sobelEdges(f0, w, h, 100.0), e1 = sobelEdges(f1, w, h, 100.0);
  size_t n0 = 0, n1 = 0;
  for (size_t i = 0; i < e0.size(); i++) {
    n0 += e0[i];
    n1 += e1[i];
  }
  if (n0 == 0 || n1 == 0) return n0 == n1 ? 0.0 : 1.0;
  const std::vector<uint8_t> d0 = dilate(e0, w, h, 3), d1 = dilate(e1, w, h, 3);
  size_t in = 0, out = 0;
  for (size_t i = 0; i < e0.size(); i++) {
    in += e1[i] && !d0[i];
    out += e0[i] && !d1[i];
  }
  return std::max(double(in) / double(n1), double(out) / double(n0));
}

}  // namespace sd
