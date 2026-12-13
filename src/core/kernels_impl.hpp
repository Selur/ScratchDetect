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

// State of one line in scan4: the same steps as scan, kept in locals so that four lines can be interleaved.
struct ScanState {
  const int* offs;
  const uint8_t* ties;
  const uint8_t* b;
  const double* p;
  Mark* starts;
  Mark* ends;
  int base, w, h;
  double slope, yc;
  double pmin, pmax, cp;
  int ck, prev, n, nstarts, nends, y0;
};

inline ScanState scanStart(const LineRef& l, const LineRuns& out) {
  ScanState s;
  s.offs = l.offs;
  s.ties = l.ties;
  s.b = l.b;
  s.p = l.p;
  s.starts = out.starts;
  s.ends = out.ends;
  s.base = l.base;
  s.w = l.w;
  s.h = l.h;
  s.slope = l.slope;
  s.yc = l.yc;
  s.pmin = 1.0;
  s.pmax = 0.0;
  s.cp = 0.0;
  s.ck = s.prev = s.n = s.nstarts = s.nends = 0;
  s.y0 = -1;
  return s;
}

inline void scanRow(ScanState& s, int y) {
  const int x = s.ties[y] ? int(std::nearbyint(double(s.base) + s.slope * (double(y) - s.yc))) : s.base + s.offs[y];
  if (unsigned(x) >= unsigned(s.w)) return;
  if (s.y0 < 0) s.y0 = y;
  const size_t o = size_t(y) * size_t(s.w) + size_t(x);
  const int bv = s.b[o];
  const double pv = s.p[o];
  if (bv && !s.prev) s.starts[s.nstarts++] = {s.n, s.ck, s.cp};
  if (!bv && s.prev) s.ends[s.nends++] = {s.n - 1, s.ck, s.cp};
  s.ck += bv;
  s.cp += pv;
  s.pmin = kmin(s.pmin, pv);
  s.pmax = kmax(s.pmax, pv);
  s.prev = bv;
  s.n++;
}

inline void scanEnd(ScanState& s, LineRuns& out) {
  if (s.prev) s.ends[s.nends++] = {s.n - 1, s.ck, s.cp};
  out.nstarts = s.nstarts;
  out.nends = s.nends;
  out.n = s.n;
  out.y0 = s.y0;
  out.pmin = s.pmin;
  out.pmax = s.pmax;
}

// Four lines of one image at once: each line's running sums are serial (the time of scan is the latency of one
// addition per row), but the four are independent, so they overlap. Same results as scan on each line.
void scan4(const LineRef* l, LineRuns* out) {
  ScanState s0 = scanStart(l[0], out[0]), s1 = scanStart(l[1], out[1]), s2 = scanStart(l[2], out[2]),
            s3 = scanStart(l[3], out[3]);
  const int h = l[0].h;
  for (int y = 0; y < h; y++) {
    scanRow(s0, y);
    scanRow(s1, y);
    scanRow(s2, y);
    scanRow(s3, y);
  }
  scanEnd(s0, out[0]);
  scanEnd(s1, out[1]);
  scanEnd(s2, out[2]);
  scanEnd(s3, out[3]);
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
  static const KernelTable t = {tap3,  roundRow, criteria, addRow,   scan,       scan4,
                                sobel, tap5h,    tap5v,    kappaRow, densityRow, irlsSample, irlsSums};
  return t;
}

}  // namespace
}  // namespace sd
