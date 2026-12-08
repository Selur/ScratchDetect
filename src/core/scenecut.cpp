// SPDX-License-Identifier: GPL-3.0-only
#include "core/scenecut.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include "core/buffers.hpp"
#include "core/prof.hpp"

namespace sd {

namespace {

// Sobel magnitude >= thr of g * scale (compared squared: for integer grey levels the same as hypot >= thr), into e
// (resized, every element written). Rows are scaled as they are read, into a ring of the three in use.
struct TagSobelScaled;
void sobelEdges(const double* g, int w, int h, double scale, double thr, const KernelTable& k,
                std::vector<uint8_t>& e) {
  std::vector<double>& ring = buffer<double, TagSobelScaled>(scale == 1.0 ? 0 : 3 * size_t(w));
  int held[3] = {-1, -1, -1};  // image row in each slot of the ring
  auto row = [&](int y) -> const double* {
    y = std::min(std::max(y, 0), h - 1);
    const double* r = &g[size_t(y) * size_t(w)];
    if (scale == 1.0) return r;
    double* s = &ring[size_t(y % 3) * size_t(w)];
    if (held[y % 3] != y) {
      for (int x = 0; x < w; x++) s[x] = r[x] * scale;
      held[y % 3] = y;
    }
    return s;
  };
  auto at = [&](int x, int y) { return row(y)[std::min(std::max(x, 0), w - 1)]; };
  const double t2 = thr * thr;
  e.resize(size_t(w) * size_t(h));
  for (int y = 0; y < h; y++) {
    const double* r0 = row(y - 1);
    const double* r1 = row(y);
    const double* r2 = row(y + 1);
    uint8_t* o = &e[size_t(y) * size_t(w)];
    auto clamped = [&](int x) {
      const double gx = (at(x + 1, y - 1) + 2 * at(x + 1, y) + at(x + 1, y + 1)) -
                        (at(x - 1, y - 1) + 2 * at(x - 1, y) + at(x - 1, y + 1));
      const double gy = (at(x - 1, y + 1) + 2 * at(x, y + 1) + at(x + 1, y + 1)) -
                        (at(x - 1, y - 1) + 2 * at(x, y - 1) + at(x + 1, y - 1));
      o[x] = gx * gx + gy * gy >= t2;
    };
    clamped(0);
    if (w > 2) k.sobel(r0, r1, r2, o, 1, w - 1, t2);
    if (w > 1) clamped(w - 1);
  }
}

// Square (2r+1)^2 dilation, separable, no wrap-around: running counts over the window. out: resized, every element
// written.
struct TagDilateTmp;
void dilate(const std::vector<uint8_t>& m, int w, int h, int r, std::vector<uint8_t>& out) {
  std::vector<uint8_t>& t = buffer<uint8_t, TagDilateTmp>(m.size());
  out.resize(m.size());
  for (int y = 0; y < h; y++) {
    const uint8_t* in = &m[size_t(y) * size_t(w)];
    uint8_t* o = &t[size_t(y) * size_t(w)];
    int c = 0;
    for (int x = 0; x < std::min(r, w); x++) c += in[x];
    for (int x = 0; x < w; x++) {
      if (x + r < w) c += in[x + r];
      if (x - r - 1 >= 0) c -= in[x - r - 1];
      o[x] = c > 0;
    }
  }
  std::vector<int> c(size_t(w), 0);
  for (int y = 0; y < std::min(r, h); y++)
    for (int x = 0; x < w; x++) c[size_t(x)] += t[size_t(y) * size_t(w) + size_t(x)];
  for (int y = 0; y < h; y++) {
    if (y + r < h)
      for (int x = 0; x < w; x++) c[size_t(x)] += t[size_t(y + r) * size_t(w) + size_t(x)];
    if (y - r - 1 >= 0)
      for (int x = 0; x < w; x++) c[size_t(x)] -= t[size_t(y - r - 1) * size_t(w) + size_t(x)];
    uint8_t* o = &out[size_t(y) * size_t(w)];
    for (int x = 0; x < w; x++) o[x] = c[size_t(x)] > 0;
  }
}

}  // namespace

void edgeMaps(const double* f, int w, int h, double scale, const KernelTable& k, EdgeMaps& m) {
  SD_PROF(kProfEcr);
  sobelEdges(f, w, h, scale, 100.0, k, m.edges);
  m.count = 0;
  for (uint8_t e : m.edges) m.count += e;
  if (m.count) dilate(m.edges, w, h, 3, m.dilated);  // not needed by a frame without edges
}

EdgeMaps edgeMaps(const std::vector<double>& f, int w, int h, const KernelTable& k) {
  EdgeMaps m;
  edgeMaps(f.data(), w, h, 1.0, k, m);
  return m;
}

double edgeChangeRatio(const EdgeMaps& m0, const EdgeMaps& m1) {
  SD_PROF(kProfEcr);
  const size_t n0 = m0.count, n1 = m1.count;
  if (n0 == 0 || n1 == 0) return n0 == n1 ? 0.0 : 1.0;
  const std::vector<uint8_t>&e0 = m0.edges, &e1 = m1.edges, &d0 = m0.dilated, &d1 = m1.dilated;
  size_t in = 0, out = 0;
  for (size_t i = 0; i < e0.size(); i++) {
    in += e1[i] && !d0[i];
    out += e0[i] && !d1[i];
  }
  return std::max(double(in) / double(n1), double(out) / double(n0));
}

double edgeChangeRatio(const std::vector<double>& f0, const std::vector<double>& f1, int w, int h,
                       const KernelTable& k) {
  return edgeChangeRatio(edgeMaps(f0, w, h, k), edgeMaps(f1, w, h, k));
}

}  // namespace sd
