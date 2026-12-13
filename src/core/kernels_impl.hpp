// SPDX-License-Identifier: GPL-3.0-only
// The kernels of kernels.hpp, included by one source file per instruction set. Everything here has internal linkage
// (anonymous namespace, no std:: templates): code compiled for a wider instruction set must never be merged with the
// code of another tier by the linker.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "core/kernels.hpp"

namespace sd {
namespace {

// Same results as std::min / std::max (first argument on ties).
inline double kmin(double a, double b) { return b < a ? b : a; }
inline double kmax(double a, double b) { return a < b ? b : a; }

void tap3(const double* a, const double* b, const double* c, double* o, int n, double k0, double k1, double k2) {
  for (int x = 0; x < n; x++) o[x] = ((k0 * a[x]) + k1 * b[x]) + k2 * c[x];
}

void roundRow(double* v, size_t n, double s) {
  if (s == 1.0) {
    for (size_t i = 0; i < n; i++) v[i] = std::nearbyint(v[i]);
  } else {
    for (size_t i = 0; i < n; i++) v[i] = std::nearbyint(v[i] / s) * s;
  }
}

void criteria(const double* r, double* d, uint8_t* c, int xa, int xb, double savg) {
  for (int x = xa; x < xb; x++) {
    const double lo = kmax(kmin(r[x - 2], r[x - 1]), kmin(r[x + 1], r[x + 2]));
    const double hi = kmin(kmax(r[x - 2], r[x - 1]), kmax(r[x + 1], r[x + 2]));
    const double med = 0.5 * (lo + hi);
    const double left = ((r[x - 5] + r[x - 4]) + r[x - 3]) / 3.0;
    const double right = ((r[x + 3] + r[x + 4]) + r[x + 5]) / 3.0;
    d[x] = std::fabs(r[x] - med);
    c[x] = std::fabs(left - right) <= savg;
  }
}

void addRow(int* acc, const uint8_t* row, int n) {
  for (int i = 0; i < n; i++) acc[i] += row[i];
}

void scan(const LineRef& l, LineRuns& out) {
  out.nstarts = out.nends = 0;
  out.n = 0;
  out.y0 = -1;
  double pmin = 1.0, pmax = 0.0, cp = 0.0;
  int ck = 0, prev = 0, n = 0;
  for (int y = 0; y < l.h; y++) {
    const int x = l.ties[y] ? int(std::nearbyint(double(l.base) + l.slope * (double(y) - l.yc))) : l.base + l.offs[y];
    if (unsigned(x) >= unsigned(l.w)) continue;  // inside rows are contiguous (x is monotonic in y)
    if (out.y0 < 0) out.y0 = y;
    const size_t o = size_t(y) * size_t(l.w) + size_t(x);
    const int bv = l.b[o];
    const double pv = l.p[o];
    if (bv && !prev) out.starts[out.nstarts++] = {n, ck, cp};
    if (!bv && prev) out.ends[out.nends++] = {n - 1, ck, cp};
    ck += bv;
    cp += pv;
    pmin = kmin(pmin, pv);
    pmax = kmax(pmax, pv);
    prev = bv;
    n++;
  }
  if (prev) out.ends[out.nends++] = {n - 1, ck, cp};
  out.n = n;
  out.pmin = pmin;
  out.pmax = pmax;
}

// Column of a line in row y (may be outside the image).
inline int lineColumn(const LineRef& l, int y) {
  return l.ties[y] ? int(std::nearbyint(double(l.base) + l.slope * (double(y) - l.yc))) : l.base + l.offs[y];
}

// First pass of scanLines: the labels and probabilities of the line's rows inside the image, in row order, and the
// smallest and largest probability. The rows inside are contiguous (the column is monotonic in the row).
inline void lineGather(const LineRef& l, LineRuns& out) {
  int ya = 0, yb = l.h;
  while (ya < yb && unsigned(lineColumn(l, ya)) >= unsigned(l.w)) ya++;
  while (yb > ya && unsigned(lineColumn(l, yb - 1)) >= unsigned(l.w)) yb--;
  const int n = yb - ya;
  out.n = n;
  out.y0 = n ? ya : -1;
  uint8_t* bb = out.labels;
  double* pp = out.probs;
  bool tie = false;
  for (int y = ya; y < yb; y++) tie |= l.ties[y] != 0;
  if (tie) {
    for (int i = 0; i < n; i++) {
      const size_t o = size_t(ya + i) * size_t(l.w) + size_t(lineColumn(l, ya + i));
      bb[i] = l.b[o];
      pp[i] = l.p[o];
    }
  } else {
    const uint8_t* b = l.b + ptrdiff_t(ya) * l.w + l.base;
    const double* p = l.p + ptrdiff_t(ya) * l.w + l.base;
    const int* offs = l.offs + ya;
    const ptrdiff_t w = l.w;
    for (int i = 0; i < n; i++) {
      const ptrdiff_t o = i * w + offs[i];
      bb[i] = b[o];
      pp[i] = p[o];
    }
  }
  // Minimum and maximum do not depend on the order: four at a time.
  double mn[4] = {1.0, 1.0, 1.0, 1.0}, mx[4] = {0.0, 0.0, 0.0, 0.0};
  int i = 0;
  for (; i + 4 <= n; i += 4)
    for (int k = 0; k < 4; k++) {
      mn[k] = kmin(mn[k], pp[i + k]);
      mx[k] = kmax(mx[k], pp[i + k]);
    }
  for (; i < n; i++) {
    mn[0] = kmin(mn[0], pp[i]);
    mx[0] = kmax(mx[0], pp[i]);
  }
  out.pmin = kmin(kmin(mn[0], mn[1]), kmin(mn[2], mn[3]));
  out.pmax = kmax(kmax(mx[0], mx[1]), kmax(mx[2], mx[3]));
}

// Second pass: p[i] becomes the sum of the probabilities before i, added in row order (p[n]: all of them).
inline void linePrefix(double* p, int from, int n, double s) {
  for (int i = from; i < n; i++) {
    const double t = p[i];
    p[i] = s;
    s += t;
  }
  p[n] = s;
}

// Third pass: the runs of detected pixels with the sums before and after them. Stretches without a detected pixel
// are skipped eight rows at a time.
inline void lineMarks(LineRuns& out) {
  const uint8_t* bb = out.labels;
  const double* cp = out.probs;
  const int n = out.n;
  int ns = 0, ne = 0, ck = 0, prev = 0, i = 0;
  while (i < n) {
    if (!prev && i + 8 <= n) {
      uint64_t word;
      std::memcpy(&word, bb + i, 8);
      if (word == 0) {
        i += 8;
        continue;
      }
    }
    const int bv = bb[i];
    if (bv && !prev) out.starts[ns++] = {i, ck, cp[i]};
    if (!bv && prev) out.ends[ne++] = {i - 1, ck, cp[i]};
    ck += bv;
    prev = bv;
    i++;
  }
  if (prev) out.ends[ne++] = {n - 1, ck, cp[n]};
  out.nstarts = ns;
  out.nends = ne;
}

// The same results as scan for every line, in three passes per line instead of one loop that carries every sum from
// row to row: the sum of the probabilities must be added in row order, so one line is as slow as the latency of an
// addition per row, but four lines' sums are independent and overlap.
void scanLines(const LineRef* l, LineRuns* out, int n) {
  for (int j0 = 0; j0 < n; j0 += 4) {
    const int m = n - j0 < 4 ? n - j0 : 4;
    for (int j = 0; j < m; j++) lineGather(l[j0 + j], out[j0 + j]);
    if (m == 4) {
      double *p0 = out[j0].probs, *p1 = out[j0 + 1].probs, *p2 = out[j0 + 2].probs, *p3 = out[j0 + 3].probs;
      const int n0 = out[j0].n, n1 = out[j0 + 1].n, n2 = out[j0 + 2].n, n3 = out[j0 + 3].n;
      int common = n0 < n1 ? n0 : n1;
      common = n2 < common ? n2 : common;
      common = n3 < common ? n3 : common;
      double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
      for (int i = 0; i < common; i++) {
        const double t0 = p0[i], t1 = p1[i], t2 = p2[i], t3 = p3[i];
        p0[i] = s0;
        p1[i] = s1;
        p2[i] = s2;
        p3[i] = s3;
        s0 += t0;
        s1 += t1;
        s2 += t2;
        s3 += t3;
      }
      linePrefix(p0, common, n0, s0);
      linePrefix(p1, common, n1, s1);
      linePrefix(p2, common, n2, s2);
      linePrefix(p3, common, n3, s3);
    } else {
      for (int j = 0; j < m; j++) linePrefix(out[j0 + j].probs, 0, out[j0 + j].n, 0.0);
    }
    for (int j = 0; j < m; j++) lineMarks(out[j0 + j]);
  }
}

void sobel(const double* r0, const double* r1, const double* r2, uint8_t* o, int xa, int xb, double t2) {
  for (int x = xa; x < xb; x++) {
    const double gx = (r0[x + 1] + 2 * r1[x + 1] + r2[x + 1]) - (r0[x - 1] + 2 * r1[x - 1] + r2[x - 1]);
    const double gy = (r2[x - 1] + 2 * r2[x] + r2[x + 1]) - (r0[x - 1] + 2 * r0[x] + r0[x + 1]);
    o[x] = gx * gx + gy * gy >= t2;
  }
}

void tap5h(const double* r, double* o, int ja, int jb, int step, const double* k) {
  if (step == 1) {
    for (int j = ja; j < jb; j++)
      o[j] = ((((0.0 + k[0] * r[j - 2]) + k[1] * r[j - 1]) + k[2] * r[j]) + k[3] * r[j + 1]) + k[4] * r[j + 2];
  } else {
    for (int j = ja; j < jb; j++) {
      const double* p = r + j * step;
      o[j] = ((((0.0 + k[0] * p[-2]) + k[1] * p[-1]) + k[2] * p[0]) + k[3] * p[1]) + k[4] * p[2];
    }
  }
}

void tap5v(const double* const* rows, double* o, int n, const double* k) {
  const double *a = rows[0], *b = rows[1], *c = rows[2], *d = rows[3], *e = rows[4];
  for (int j = 0; j < n; j++) o[j] = ((((0.0 + k[0] * a[j]) + k[1] * b[j]) + k[2] * c[j]) + k[3] * d[j]) + k[4] * e[j];
}

void kappaRow(const double* r0, const double* r1, const double* dev, uint8_t* c, int xa, int xb, int a, int b,
              double area, double kappa, double smed) {
  for (int x = xa; x < xb; x++) {
    const double s = ((r1[x + b] - r0[x + b]) - r1[x + a]) + r0[x + a];
    c[x] = dev[x] >= kmax(smed, kappa * (s / area));
  }
}

inline int32_t imax(int32_t a, int32_t b) { return a < b ? b : a; }

// Box sums are exact integers, so their order does not matter; dividing two sums by the same positive area keeps
// their order, so the larger mean is the larger sum divided once.
void densityRow(const int32_t* ua, const int32_t* ub, const int32_t* da, const int32_t* db, double* p, int xa, int xb,
                int side, double aUp, double aDown, double lo, double hi) {
  for (int x = xa; x < xb; x++) {
    const int l = x - side + 1, r = x + side;
    const int32_t ul = (ub[x + 1] - ua[x + 1]) - (ub[l] - ua[l]), ur = (ub[r] - ua[r]) - (ub[x] - ua[x]);
    const int32_t dl = (db[x + 1] - da[x + 1]) - (db[l] - da[l]), dr = (db[r] - da[r]) - (db[x] - da[x]);
    const double d = kmax(double(imax(ul, ur)) / aUp, double(imax(dl, dr)) / aDown);
    p[x] = kmin(kmax(d, lo), hi);
  }
}

void irlsSample(const double* img, int w, const double* i1, int xa, int step, int n, int y, const double* th,
                double beta, double* ix, double* iy, double* r) {
  for (int j = 0; j < n; j++) {
    const int x = xa + j * step;
    const double xw = x + ((th[0] + th[1] * x) + th[2] * y);
    const double yw = y + ((th[3] + th[4] * x) + th[5] * y);
    const int x0 = int(xw), y0 = int(yw);
    const double fx = xw - x0, fy = yw - y0;
    const double* r0 = img + ptrdiff_t(y0) * w + x0;
    const double* rm = r0 - w;
    const double* r1 = r0 + w;
    const double* r2 = r1 + w;
    const double gx0 = (1 - fx) * ((r0[1] - r0[-1]) / 2.0) + fx * ((r0[2] - r0[0]) / 2.0);
    const double gx1 = (1 - fx) * ((r1[1] - r1[-1]) / 2.0) + fx * ((r1[2] - r1[0]) / 2.0);
    const double gy0 = (1 - fx) * ((r1[0] - rm[0]) / 2.0) + fx * ((r1[1] - rm[1]) / 2.0);
    const double gy1 = (1 - fx) * ((r2[0] - r0[0]) / 2.0) + fx * ((r2[1] - r0[1]) / 2.0);
    const double v0 = (1 - fx) * r0[0] + fx * r0[1];
    const double v1 = (1 - fx) * r1[0] + fx * r1[1];
    ix[j] = (1 - fy) * gx0 + fy * gx1;
    iy[j] = (1 - fy) * gy0 + fy * gy1;
    r[j] = (((1 - fy) * v0 + fy * v1) - i1[x]) + beta;
  }
}

void irlsSums(const double* ix, const double* iy, const double* r, const uint8_t* inside, int xa, int step, int n,
              int y, double c, double* a) {
  double s[7][8];
  for (int i = 0; i < 7; i++)
    for (int k = 0; k < 8; k++) s[i][k] = a[i * 8 + k];
  // In blocks: first J and the weight of the points that count, packed in order (a point without weight would add
  // zeros), then the sums from the packed rows, eight per row of s at once.
  constexpr int kBlock = 64;
  double jb[kBlock * 8], wb[kBlock];
  for (int j0 = 0; j0 < n; j0 += kBlock) {
    const int j1 = j0 + kBlock < n ? j0 + kBlock : n;
    int m = 0;
    for (int j = j0; j < j1; j++) {
      const int x = xa + j * step;
      const double t = r[j] / c;
      double* J = jb + m * 8;
      J[0] = ix[j];
      J[1] = ix[j] * x;
      J[2] = ix[j] * y;
      J[3] = iy[j];
      J[4] = iy[j] * x;
      J[5] = iy[j] * y;
      J[6] = 1.0;
      J[7] = r[j];
      wb[m] = (1 - t * t) * (1 - t * t);
      m += (inside[j] != 0) & (std::fabs(r[j]) < c);
    }
    for (int q = 0; q < m; q++) {
      const double* J = jb + q * 8;
      const double wq = wb[q];
      for (int i = 0; i < 7; i++) {
        const double wj = J[i] * wq;
        for (int k = 0; k < 8; k++) s[i][k] += wj * J[k];
      }
    }
  }
  for (int i = 0; i < 7; i++)
    for (int k = 0; k < 8; k++) a[i * 8 + k] = s[i][k];
}

const KernelTable& table() {
  static const KernelTable t = {tap3,  roundRow, criteria, addRow,   scan,       scanLines,
                                sobel, tap5h,    tap5v,    kappaRow, densityRow, irlsSample, irlsSums};
  return t;
}

}  // namespace
}  // namespace sd
