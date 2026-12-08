// SPDX-License-Identifier: GPL-3.0-only
#include "core/motion.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include "core/prof.hpp"

namespace sd {

namespace {

using Image = MotionImage;

// Binomial 5-tap blur [1 4 6 4 1] / 16, edges replicated, horizontal pass first; with step 2 only the pixels of
// even rows and columns are computed (the blur of the next pyramid level; same values as blurring everything).
Image blur(const Image& in, const KernelTable& kt, int step = 1) {
  static const double k[5] = {1 / 16.0, 4 / 16.0, 6 / 16.0, 4 / 16.0, 1 / 16.0};
  const int w = in.w, h = in.h;
  const int ow = (w + step - 1) / step, oh = (h + step - 1) / step;
  auto cx = [w](int x) { return std::min(std::max(x, 0), w - 1); };
  auto cy = [h](int y) { return std::min(std::max(y, 0), h - 1); };
  // horizontal pass: all rows (the vertical pass needs them), output columns only
  std::vector<double> t(size_t(ow) * size_t(h + 4));
  for (int y = -2; y < h + 2; y++) {
    const double* r = &in.v[size_t(cy(y)) * size_t(w)];
    double* o = &t[size_t(y + 2) * size_t(ow)];
    // inside: 2 <= j * step <= w - 3 (kernel); outside: replicated edges
    const int ja = std::min((2 + step - 1) / step, ow), jb = std::max(std::min(w >= 3 ? (w - 3) / step + 1 : 0, ow), ja);
    auto edge = [&](int j) {
      const int x = j * step;
      double s = 0.0;
      for (int i = 0; i < 5; i++) s += k[i] * r[cx(x + i - 2)];
      o[j] = s;
    };
    for (int j = 0; j < ja; j++) edge(j);
    kt.tap5h(r, o, ja, jb, step, k);
    for (int j = jb; j < ow; j++) edge(j);
  }
  Image out{ow, oh, std::vector<double>(size_t(ow) * size_t(oh))};
  for (int jy = 0; jy < oh; jy++) {
    const int y = jy * step;
    const double* rows[5];
    for (int i = 0; i < 5; i++) rows[i] = &t[size_t(y + i) * size_t(ow)];
    kt.tap5v(rows, &out.v[size_t(jy) * size_t(ow)], ow, k);
  }
  return out;
}

std::vector<Image> pyramid(const Image& img, const KernelTable& kt, int minSize = 48) {
  std::vector<Image> levels{img};
  while (std::min(levels.back().w, levels.back().h) >= 2 * minSize) levels.push_back(blur(levels.back(), kt, 2));
  return levels;
}

// numpy.gradient: central differences inside, one-sided at the borders.
// (h >= 2 rows: interior rows divide by 2, edge rows by 1, which is exact.)
void gradient(const Image& img, Image& gx, Image& gy, const KernelTable& kt) {
  const int w = img.w, h = img.h;
  gx = gy = Image{w, h, std::vector<double>(size_t(w) * size_t(h))};
  for (int y = 0; y < h; y++) {
    const double* r = &img.v[size_t(y) * size_t(w)];
    const double* up = y > 0 ? r - w : r;
    const double* dn = y < h - 1 ? r + w : r;
    double* ox = &gx.v[size_t(y) * size_t(w)];
    double* oy = &gy.v[size_t(y) * size_t(w)];
    if (w < 2 || h < 2) {
      for (int x = 0; x < w; x++) {
        ox[x] = w < 2 ? 0.0 : x == 0 ? r[1] - r[0] : x == w - 1 ? r[w - 1] - r[w - 2] : (r[x + 1] - r[x - 1]) / 2.0;
        oy[x] = h < 2 ? 0.0 : (y == 0 || y == h - 1) ? dn[x] - up[x] : (dn[x] - up[x]) / 2.0;
      }
      continue;
    }
    kt.gradRow(up, r, dn, ox, oy, w, (y == 0 || y == h - 1) ? 1.0 : 2.0);
    ox[0] = r[1] - r[0];
    ox[w - 1] = r[w - 1] - r[w - 2];
  }
}

double bilinear(const Image& img, double x, double y) {
  x = std::min(std::max(x, 0.0), img.w - 1.001);
  y = std::min(std::max(y, 0.0), img.h - 1.001);
  const int x0 = int(std::floor(x)), y0 = int(std::floor(y));
  const double fx = x - x0, fy = y - y0;
  return (1 - fy) * ((1 - fx) * img.at(x0, y0) + fx * img.at(x0 + 1, y0)) +
         fy * ((1 - fx) * img.at(x0, y0 + 1) + fx * img.at(x0 + 1, y0 + 1));
}

double median(std::vector<double>& v) {
  const size_t n = v.size(), m = n / 2;
  std::nth_element(v.begin(), v.begin() + std::ptrdiff_t(m), v.end());
  const double hi = v[m];
  if (n % 2) return hi;
  return 0.5 * (*std::max_element(v.begin(), v.begin() + std::ptrdiff_t(m)) + hi);
}

// Solves H d = g (7x7, symmetric positive definite up to the regularisation) by Gaussian elimination with pivoting.
bool solve7(double H[7][7], double g[7], double d[7]) {
  double a[7][8];
  for (int i = 0; i < 7; i++) {
    for (int j = 0; j < 7; j++) a[i][j] = H[i][j];
    a[i][7] = g[i];
  }
  for (int c = 0; c < 7; c++) {
    int piv = c;
    for (int r = c + 1; r < 7; r++)
      if (std::fabs(a[r][c]) > std::fabs(a[piv][c])) piv = r;
    if (a[piv][c] == 0.0) return false;
    if (piv != c)
      for (int j = 0; j < 8; j++) std::swap(a[c][j], a[piv][j]);
    for (int r = c + 1; r < 7; r++) {
      const double f = a[r][c] / a[c][c];
      for (int j = c; j < 8; j++) a[r][j] -= f * a[c][j];
    }
  }
  for (int i = 6; i >= 0; i--) {
    double s = a[i][7];
    for (int j = i + 1; j < 7; j++) s -= a[i][j] * d[j];
    d[i] = s / a[i][i];
  }
  return true;
}

}  // namespace

Affine multiply(const Affine& a, const Affine& b) {
  Affine c{};
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++) c[size_t(3 * i + j)] = a[size_t(3 * i)] * b[size_t(j)] + a[size_t(3 * i + 1)] * b[size_t(3 + j)] + a[size_t(3 * i + 2)] * b[size_t(6 + j)];
  return c;
}

Affine inverse(const Affine& a) {
  const double det = a[0] * a[4] - a[1] * a[3];
  const double i00 = a[4] / det, i01 = -a[1] / det, i10 = -a[3] / det, i11 = a[0] / det;
  return {i00, i01, -(i00 * a[2] + i01 * a[5]), i10, i11, -(i10 * a[2] + i11 * a[5]), 0, 0, 1};
}

MotionPyramid motionPyramid(const std::vector<double>& f, int w, int h, const KernelTable& kt) {
  SD_PROF(kProfPyramid);
  return pyramid(blur(Image{w, h, f}, kt), kt);
}

Affine estimateMotion(const std::vector<double>& f1, const std::vector<double>& f2, int w, int h,
                      const KernelTable& kt) {
  return estimateMotion(motionPyramid(f1, w, h, kt), motionPyramid(f2, w, h, kt), kt);
}

Affine estimateMotion(const MotionPyramid& p1, const MotionPyramid& p2, const KernelTable& kt) {
  constexpr double kMaxPoints = 65536.0;
  const int iters = 8;
  const double margin = 0.05;
  SD_LAP_START;
  double theta[6] = {0, 0, 0, 0, 0, 0};  // c1 a1 a2 c2 a3 a4 at the current level's scale
  double beta = 0.0;
  std::vector<double> r, wt, rin;
  Image gx, gy;
  for (int lev = int(p1.size()) - 1; lev >= 0; lev--) {
    const Image& I1 = p1[size_t(lev)];
    const Image& I2 = p2[size_t(lev)];
    const int lw = I1.w, lh = I1.h;
    const int my = int(lh * margin) + 2, mx = int(lw * margin) + 2;
    SD_LAP(kProfIrls);
    gradient(I2, gx, gy, kt);
    SD_LAP(kProfPyramid);
    // Regular grid of at most ~kMaxPoints points: precision far below a pixel needs no more.
    const int nx0 = std::max(lw - 2 * mx, 0), ny0 = std::max(lh - 2 * my, 0);
    const int step = std::max(1, int(std::ceil(std::sqrt(double(nx0) * double(ny0) / kMaxPoints))));
    const int nx = (nx0 + step - 1) / step, ny = (ny0 + step - 1) / step;
    const size_t n = size_t(nx) * size_t(ny);
    if (n == 0) continue;
    r.resize(n);
    wt.resize(n);
    std::vector<double> ix(n), iy(n);
    std::vector<uint8_t> inside(n);
    for (int it = 0; it < iters; it++) {
      size_t q = 0;
      rin.clear();
      for (int y = my; y < lh - my; y += step)
        for (int x = mx; x < lw - mx; x += step, q++) {
          const double u = theta[0] + theta[1] * x + theta[2] * y;
          const double v = theta[3] + theta[4] * x + theta[5] * y;
          const double xw = x + u, yw = y + v;
          inside[q] = xw >= 0 && xw <= lw - 1 && yw >= 0 && yw <= lh - 1;
          ix[q] = bilinear(gx, xw, yw);
          iy[q] = bilinear(gy, xw, yw);
          r[q] = bilinear(I2, xw, yw) - I1.at(x, y) + beta;
          if (inside[q]) rin.push_back(r[q]);
        }
      if (rin.empty()) break;
      const double med = median(rin);
      for (double& v : rin) v = std::fabs(v - med);
      const double s = 1.4826 * median(rin) + 1e-3;
      const double c = 4.685 * s;
      double H[7][7] = {}, g[7] = {};
      q = 0;
      for (int y = my; y < lh - my; y += step)
        for (int x = mx; x < lw - mx; x += step, q++) {
          if (!inside[q] || !(std::fabs(r[q]) < c)) continue;
          const double t = r[q] / c, wq = (1 - t * t) * (1 - t * t);
          const double J[7] = {ix[q], ix[q] * x, ix[q] * y, iy[q], iy[q] * x, iy[q] * y, 1.0};
          for (int i = 0; i < 7; i++) {
            const double wj = J[i] * wq;
            g[i] += wj * r[q];
            for (int j = 0; j <= i; j++) H[i][j] += wj * J[j];
          }
        }
      for (int i = 0; i < 7; i++) {
        H[i][i] += 1e-6;
        for (int j = i + 1; j < 7; j++) H[i][j] = H[j][i];
      }
      double d[7];
      if (!solve7(H, g, d)) break;
      for (int i = 0; i < 6; i++) theta[i] -= d[i];
      beta -= d[6];
      const double dt = std::max(std::fabs(d[0]), std::fabs(d[3]));
      const double dl = std::max(std::max(std::fabs(d[1]), std::fabs(d[2])), std::max(std::fabs(d[4]), std::fabs(d[5])));
      if (dt < 1e-3 && dl < 1e-6) break;
    }
    if (lev > 0) {
      theta[0] *= 2;
      theta[3] *= 2;
    }
  }
  SD_LAP(kProfIrls);
  return {1 + theta[1], theta[2], theta[0], theta[4], 1 + theta[5], theta[3], 0, 0, 1};
}

}  // namespace sd
