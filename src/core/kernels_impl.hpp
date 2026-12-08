// SPDX-License-Identifier: GPL-3.0-only
// The kernels of kernels.hpp, included by one source file per instruction set. Everything here has internal linkage
// (anonymous namespace, no std:: templates): code compiled for a wider instruction set must never be merged with the
// code of another tier by the linker.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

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
    const size_t o = size_t(x) * size_t(l.h) + size_t(y);
    const int bv = l.bT[o];
    const double pv = l.pT[o];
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

void gradRow(const double* up, const double* r, const double* dn, double* gx, double* gy, int w, double ydiv) {
  for (int x = 1; x < w - 1; x++) gx[x] = (r[x + 1] - r[x - 1]) / 2.0;
  for (int x = 0; x < w; x++) gy[x] = (dn[x] - up[x]) / ydiv;
}

const KernelTable& table() {
  static const KernelTable t = {tap3, roundRow, criteria, addRow, scan, sobel, tap5h, tap5v, gradRow};
  return t;
}

}  // namespace
}  // namespace sd
