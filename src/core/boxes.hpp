// SPDX-License-Identifier: GPL-3.0-only
// Box sums over row-major images via summed-area tables.
#pragma once

#include <algorithm>
#include <vector>

namespace sd {

// Summed-area table (h+1) x (w+1) into ii: column sums first (top to bottom), then row sums (left to right).
// S = double, or an integer type for integer input whose total fits it (then every sum is exact).
template <typename T, typename S>
void integral(const std::vector<T>& v, int w, int h, std::vector<S>& ii) {
  std::vector<S> col(size_t(w), S(0));
  ii.resize(size_t(w + 1) * size_t(h + 1));
  std::fill(ii.begin(), ii.begin() + (w + 1), S(0));  // row 0
  for (int y = 0; y < h; y++) {
    const T* r = &v[size_t(y) * size_t(w)];
    S* o = &ii[size_t(y + 1) * size_t(w + 1)];
    o[0] = S(0);  // column 0
    S s = S(0);
    for (int x = 0; x < w; x++) {
      col[size_t(x)] += S(r[x]);
      s += col[size_t(x)];
      o[x + 1] = s;
    }
  }
}

template <typename T>
std::vector<double> integral(const std::vector<T>& v, int w, int h) {
  std::vector<double> ii;
  integral(v, w, h, ii);
  return ii;
}

// Clipped box bounds [i + lo, i + hi) for every index i of a dimension of size n.
struct BoxBounds {
  std::vector<int> a, b;
  BoxBounds(int n, int lo, int hi) : a(size_t(n)), b(size_t(n)) {
    for (int i = 0; i < n; i++) {
      a[size_t(i)] = std::min(std::max(i + lo, 0), n);
      b[size_t(i)] = std::min(std::max(i + hi, 0), n);
    }
  }
};

// Mean over the box of (y, x) with precomputed bounds; same arithmetic as boxMean below.
inline double boxMean(const std::vector<double>& ii, int w, const BoxBounds& by, const BoxBounds& bx, int y, int x) {
  const int y0 = by.a[size_t(y)], y1 = by.b[size_t(y)], x0 = bx.a[size_t(x)], x1 = bx.b[size_t(x)];
  const size_t W = size_t(w) + 1;
  const double s = ii[size_t(y1) * W + size_t(x1)] - ii[size_t(y0) * W + size_t(x1)] -
                   ii[size_t(y1) * W + size_t(x0)] + ii[size_t(y0) * W + size_t(x0)];
  return s / double(std::max((y1 - y0) * (x1 - x0), 1));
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
