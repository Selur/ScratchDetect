// SPDX-License-Identifier: GPL-3.0-only
#include "core/motion.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "core/buffers.hpp"
#include "core/prof.hpp"

namespace sd {

namespace {

using Image = MotionImage;

// Binomial 5-tap blur [1 4 6 4 1] / 16, edges replicated, horizontal pass first; with step 2 only the pixels of
// even rows and columns are computed (the blur of the next pyramid level; same values as blurring everything).
// in: row-major w x h, its values multiplied by scale as they are read (1: as they are); out is resized and every
// element written, so its storage is reused.
struct TagBlurTmp;
struct TagBlurScaled;
void blur(const double* in, int w, int h, double scale, const KernelTable& kt, int step, Image& out) {
  static const double k[5] = {1 / 16.0, 4 / 16.0, 6 / 16.0, 4 / 16.0, 1 / 16.0};
  const int ow = (w + step - 1) / step, oh = (h + step - 1) / step;
  auto cx = [w](int x) { return std::min(std::max(x, 0), w - 1); };
  auto cy = [h](int y) { return std::min(std::max(y, 0), h - 1); };
  // horizontal pass of all rows -2 .. h + 1 (the vertical pass needs them), output columns only; an output row uses
  // five consecutive ones, so the last five are kept in a ring
  std::vector<double>& t = buffer<double, TagBlurTmp>(size_t(ow) * 5);
  std::vector<double>& scaled = buffer<double, TagBlurScaled>(scale == 1.0 ? 0 : size_t(w));
  auto slot = [&](int y) { return &t[size_t((y + 2) % 5) * size_t(ow)]; };
  int next = -2;
  auto horizontal = [&](int y) {
    const double* r = &in[size_t(cy(y)) * size_t(w)];
    if (scale != 1.0) {
      for (int x = 0; x < w; x++) scaled[size_t(x)] = r[x] * scale;
      r = scaled.data();
    }
    double* o = slot(y);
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
  };
  out.w = ow;
  out.h = oh;
  out.v.resize(size_t(ow) * size_t(oh));
  for (int jy = 0; jy < oh; jy++) {
    const int y = jy * step;  // rows y - 2 .. y + 2
    while (next <= y + 2) horizontal(next++);
    const double* rows[5];
    for (int i = 0; i < 5; i++) rows[i] = slot(y + i - 2);
    kt.tap5v(rows, &out.v[size_t(jy) * size_t(ow)], ow, k);
  }
}

// numpy.gradient at pixel (x, y): central differences inside, one-sided at the borders (h >= 2 rows: interior rows
// divide by 2, edge rows by 1). Computed where it is sampled instead of for the whole image.
inline double gradX(const Image& img, int x, int y) {
  const int w = img.w;
  if (w < 2) return 0.0;
  const double* r = &img.v[size_t(y) * size_t(w)];
  if (x == 0) return r[1] - r[0];
  if (x == w - 1) return r[w - 1] - r[w - 2];
  return (r[x + 1] - r[x - 1]) / 2.0;
}

inline double gradY(const Image& img, int x, int y) {
  const int w = img.w, h = img.h;
  if (h < 2) return 0.0;
  const double* r = &img.v[size_t(y) * size_t(w)];
  const double* up = y > 0 ? r - w : r;
  const double* dn = y < h - 1 ? r + w : r;
  return (y == 0 || y == h - 1) ? dn[x] - up[x] : (dn[x] - up[x]) / 2.0;
}

// Bilinear interpolation at (x, y) of the w x h image whose pixels at(x, y) gives.
template <typename At>
double interpolate(int w, int h, double x, double y, const At& at) {
  x = std::min(std::max(x, 0.0), w - 1.001);
  y = std::min(std::max(y, 0.0), h - 1.001);
  const int x0 = int(std::floor(x)), y0 = int(std::floor(y));
  const double fx = x - x0, fy = y - y0;
  return (1 - fy) * ((1 - fx) * at(x0, y0) + fx * at(x0 + 1, y0)) +
         fy * ((1 - fx) * at(x0, y0 + 1) + fx * at(x0 + 1, y0 + 1));
}

struct TagMedianSample;
struct TagMedianBand;

// Median of v[0, n) by selection (reorders v): the middle value, or the mean of the two middle values.
double medianSelect(double* v, size_t n) {
  const size_t m = n / 2;
  std::nth_element(v, v + m, v + n);
  const double hi = v[m];
  if (n % 2) return hi;
  return 0.5 * (*std::max_element(v, v + m) + hi);
}

}  // namespace

double median(std::vector<double>& v) {
  const size_t n = v.size(), m = n / 2;
  if (n < 8192) return medianSelect(v.data(), n);
  // The middle values lie between two quantiles of a regular sample with high probability: one pass keeps the
  // values of that band, and only the band is selected in. The ranks are exact, so the result is the same as
  // selecting in all of v; if the band misses a middle value, the whole of v is selected.
  const size_t k0 = n % 2 ? m : m - 1;  // ranks k0 .. m are needed
  const size_t stride = std::max<size_t>(8, n / 4096), ns = n / stride;
  std::vector<double>& s = buffer<double, TagMedianSample>(ns);
  for (size_t i = 0; i < ns; i++) s[i] = v[i * stride];
  const double dev = 2.0 * std::sqrt(double(ns)) + 1.0;  // about four standard deviations of a sample rank
  const double r0 = double(k0) / double(n) * double(ns) - dev, r1 = double(m) / double(n) * double(ns) + dev;
  const size_t ia = r0 > 0 ? size_t(r0) : 0, ib = std::max(ia, std::min(ns - 1, size_t(r1)));
  std::nth_element(s.begin(), s.begin() + std::ptrdiff_t(ia), s.end());
  const double lo = s[ia];
  std::nth_element(s.begin() + std::ptrdiff_t(ia), s.begin() + std::ptrdiff_t(ib), s.end());
  const double hi = s[ib];
  std::vector<double>& band = buffer<double, TagMedianBand>(n);
  size_t below = 0, nb = 0;
  for (size_t i = 0; i < n; i++) {
    const double x = v[i];
    band[nb] = x;
    nb += (x >= lo) & (x <= hi);
    below += x < lo;
  }
  if (below > k0 || below + nb <= m) return medianSelect(v.data(), n);
  // ranks below .. below + nb - 1 of v are the band in order: rank m is rank m - below of the band
  const size_t j = m - below;
  std::nth_element(band.begin(), band.begin() + std::ptrdiff_t(j), band.begin() + std::ptrdiff_t(nb));
  const double mid = band[j];
  if (n % 2) return mid;
  return 0.5 * (*std::max_element(band.begin(), band.begin() + std::ptrdiff_t(j)) + mid);  // j >= 1: rank m - 1
}

namespace {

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

void motionPyramid(const double* f, int w, int h, double scale, const KernelTable& kt, MotionPyramid& out) {
  SD_PROF(kProfPyramid);
  // Level 0 is the blurred frame; each further level, while the smaller side is >= 2 * 48, the step-2 blur of the
  // level before.
  constexpr int kMinSize = 48;
  size_t n = 1;
  for (int lw = w, lh = h; std::min(lw, lh) >= 2 * kMinSize; lw = (lw + 1) / 2, lh = (lh + 1) / 2) n++;
  out.resize(n);
  blur(f, w, h, scale, kt, 1, out[0]);
  for (size_t i = 1; i < n; i++) blur(out[i - 1].v.data(), out[i - 1].w, out[i - 1].h, 1.0, kt, 2, out[i]);
}

MotionPyramid motionPyramid(const std::vector<double>& f, int w, int h, const KernelTable& kt) {
  MotionPyramid p;
  motionPyramid(f.data(), w, h, 1.0, kt, p);
  return p;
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
  // Work storage of this thread, reused from pair to pair.
  thread_local std::vector<double> r, rin, ix, iy;
  thread_local std::vector<uint8_t> inside;
  for (int lev = int(p1.size()) - 1; lev >= 0; lev--) {
    const Image& I1 = p1[size_t(lev)];
    const Image& I2 = p2[size_t(lev)];
    const int lw = I1.w, lh = I1.h;
    const int my = int(lh * margin) + 2, mx = int(lw * margin) + 2;
    auto gx = [&](int a, int b) { return gradX(I2, a, b); };
    auto gy = [&](int a, int b) { return gradY(I2, a, b); };
    auto i2 = [&](int a, int b) { return I2.at(a, b); };
    // Regular grid of at most ~kMaxPoints points: precision far below a pixel needs no more.
    const int nx0 = std::max(lw - 2 * mx, 0), ny0 = std::max(lh - 2 * my, 0);
    const int step = std::max(1, int(std::ceil(std::sqrt(double(nx0) * double(ny0) / kMaxPoints))));
    const int nx = (nx0 + step - 1) / step, ny = (ny0 + step - 1) / step;
    const size_t n = size_t(nx) * size_t(ny);
    if (n == 0) continue;
    r.resize(n);  // every point is written in each iteration
    ix.resize(n);
    iy.resize(n);
    inside.resize(n);
    for (int it = 0; it < iters; it++) {
      SD_LAP_START2;
      size_t q = 0;
      rin.resize(n);
      size_t nin = 0;
      // Warped position of grid point (x, y).
      auto warpX = [&](int x, int y) { return x + (theta[0] + theta[1] * x + theta[2] * y); };
      auto warpY = [&](int x, int y) { return y + (theta[3] + theta[4] * x + theta[5] * y); };
      for (int y = my; y < lh - my; y += step) {
        // A row whose two ends are warped well inside the image is inside as a whole (the warp is affine): then no
        // sample or gradient touches a border, and the same values come from straight arithmetic.
        const int xl = mx + (nx - 1) * step;
        auto deep = [&](int x) {
          const double xw = warpX(x, y), yw = warpY(x, y);
          return xw >= 1.001 && xw <= lw - 2.001 && yw >= 1.001 && yw <= lh - 2.001;
        };
        if (deep(mx) && deep(xl)) {
          kt.irlsSample(I2.v.data(), lw, &I1.v[size_t(y) * size_t(lw)], mx, step, nx, y, theta, beta, &ix[q], &iy[q],
                        &r[q]);
          std::memset(&inside[q], 1, size_t(nx));
          std::memcpy(&rin[nin], &r[q], size_t(nx) * sizeof(double));
          nin += size_t(nx);
          q += size_t(nx);
          continue;
        }
        for (int x = mx; x < lw - mx; x += step, q++) {
          const double xw = warpX(x, y), yw = warpY(x, y);
          inside[q] = xw >= 0 && xw <= lw - 1 && yw >= 0 && yw <= lh - 1;
          ix[q] = interpolate(I2.w, I2.h, xw, yw, gx);
          iy[q] = interpolate(I2.w, I2.h, xw, yw, gy);
          r[q] = interpolate(I2.w, I2.h, xw, yw, i2) - I1.at(x, y) + beta;
          if (inside[q]) rin[nin++] = r[q];
        }
      }
      rin.resize(nin);
      SD_LAP2(kProfIrlsSample);
      if (rin.empty()) break;
      const double med = median(rin);
      for (double& v : rin) v = std::fabs(v - med);
      const double s = 1.4826 * median(rin) + 1e-3;
      const double c = 4.685 * s;
      SD_LAP2(kProfIrlsMedian);
      // Normal equations: row i of A sums (J[i] w) x (J[0..6], r) over the points in order. Whole rows, so that the
      // eight sums of a row are one vector; only the lower triangle and the last column are used. A point outside
      // or beyond the cut-off gets the weight 0 and adds zeros.
      double A[7 * 8] = {};
      q = 0;
      for (int y = my; y < lh - my; y += step, q += size_t(nx))
        kt.irlsSums(&ix[q], &iy[q], &r[q], &inside[q], mx, step, nx, y, c, A);
      double H[7][7] = {}, g[7] = {};
      for (int i = 0; i < 7; i++) {
        g[i] = A[i * 8 + 7];
        for (int j = 0; j <= i; j++) H[i][j] = A[i * 8 + j];
      }
      SD_LAP2(kProfIrlsSums);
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
