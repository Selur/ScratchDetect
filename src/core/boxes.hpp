// SPDX-License-Identifier: GPL-3.0-only
// Box sums over row-major images via summed-area tables.
#pragma once

#include <algorithm>
#include <vector>

namespace sd {

// Summed-area table (h+1) x (w+1): column sums first, then row sums.
template <typename T>
std::vector<double> integral(const std::vector<T>& v, int w, int h) {
  std::vector<double> col(size_t(w) * size_t(h));
  for (int x = 0; x < w; x++) {
    double s = 0.0;
    for (int y = 0; y < h; y++) {
      s += double(v[size_t(y) * size_t(w) + size_t(x)]);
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
inline double boxMean(const std::vector<double>& ii, int w, int h, int y0, int y1, int x0, int x1) {
  y0 = std::min(std::max(y0, 0), h);
  y1 = std::min(std::max(y1, 0), h);
  x0 = std::min(std::max(x0, 0), w);
  x1 = std::min(std::max(x1, 0), w);
  const size_t W = size_t(w) + 1;
  const double s = ii[size_t(y1) * W + size_t(x1)] - ii[size_t(y0) * W + size_t(x1)] -
                   ii[size_t(y1) * W + size_t(x0)] + ii[size_t(y0) * W + size_t(x0)];
  return s / double(std::max((y1 - y0) * (x1 - x0), 1));
}

}  // namespace sd
