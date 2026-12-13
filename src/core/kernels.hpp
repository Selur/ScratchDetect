// SPDX-License-Identifier: GPL-3.0-only
// Inner loops compiled once per instruction set (one static library each) and chosen at runtime. All tiers share one
// source (kernels_impl.hpp): the compiler vectorises the element-wise loops, and since nothing is contracted (no FMA)
// or reordered, every tier gives the same bits as the scalar C kernels.
#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__x86_64__) || defined(_M_X64)
#define SD_X86 1
#elif defined(__aarch64__) || defined(_M_ARM64)
#define SD_NEON 1
#endif

namespace sd {

enum class Isa { C, SSE2, SSE41, AVX, AVX2, NEON };

// Position along a line with the label count and probability sum of the pixels before it (prefix sums).
struct Mark {
  int i, k;
  double p;
};

// One line of the a contrario search, as offsets per row: column(y) = base + offs[y] unless ties[y] (then
// nearbyint(base + slope * (y - yc))). Labels/probabilities are row-major (index y * w + x).
struct LineRef {
  const int* offs;
  const uint8_t* ties;
  int base, w, h;
  double slope, yc;
  const uint8_t* b;
  const double* p;
};

// Result of a line scan: starts carry the prefix before a run of detected pixels, ends the prefix after it.
// starts/ends need room for h / 2 + 1 entries.
struct LineRuns {
  Mark* starts;
  Mark* ends;
  int nstarts, nends;
  int n, y0;  // pixels inside the image, first row inside (-1: none)
  double pmin, pmax;
  // Work storage of scanLines: the line's labels (h + 8 bytes) and probabilities (h + 1 values).
  uint8_t* labels;
  double* probs;
};

struct KernelTable {
  // o[x] = ((k0 * a[x]) + k1 * b[x]) + k2 * c[x], x in [0, n)
  void (*tap3)(const double* a, const double* b, const double* c, double* o, int n, double k0, double k1, double k2);
  // v[i] = nearbyint(v[i]) (s == 1) or nearbyint(v[i] / s) * s
  void (*round)(double* v, size_t n, double s);
  // pixel criteria for x in [xa, xb) (needs 5 valid samples on both sides): d = |r - median(x-2, x-1, x+1, x+2)|,
  // c = |mean(x-5..x-3) - mean(x+3..x+5)| <= savg
  void (*criteria)(const double* r, double* d, uint8_t* c, int xa, int xb, double savg);
  // acc[i] += row[i], i in [0, n)
  void (*addRow)(int* acc, const uint8_t* row, int n);
  // one pass along a line, see LineRuns
  void (*scan)(const LineRef& line, LineRuns& out);
  // scan of n lines of the same image; out[j] as scan(lines[j], out[j]), using out[j].labels and out[j].probs
  void (*scanLines)(const LineRef* lines, LineRuns* out, int n);
  // Sobel magnitude^2 >= t2 for x in [xa, xb) of the row between r0 and r2
  void (*sobel)(const double* r0, const double* r1, const double* r2, uint8_t* o, int xa, int xb, double t2);
  // o[j] = sum_i k[i] * r[j * step + i - 2], j in [ja, jb)   (5 taps, left to right)
  void (*tap5h)(const double* r, double* o, int ja, int jb, int step, const double* k);
  // o[j] = sum_i k[i] * rows[i][j], j in [0, n)   (5 taps, top to bottom)
  void (*tap5v)(const double* const* rows, double* o, int n, const double* k);
  // kappa threshold of one row from summed-area rows r0 (top) and r1 (bottom), box columns [x + a, x + b) inside
  // the row for x in [xa, xb): s = ((r1[x+b] - r0[x+b]) - r1[x+a]) + r0[x+a], c[x] = dev[x] >= max(smed, kappa *
  // (s / area))
  void (*kappaRow)(const double* r0, const double* r1, const double* dev, uint8_t* c, int xa, int xb, int a, int b,
                   double area, double kappa, double smed);
  // label density of one row from integer summed-area rows (ua, ub: rows of the upper boxes, da, db: of the lower
  // ones), for x in [xa, xb) with all four boxes inside the row: left box columns [x - side + 1, x + 1), right box
  // [x, x + side); p[x] = min(max(max(max(sUL, sUR) / aUp, max(sDL, sDR) / aDown), lo), hi)
  void (*densityRow)(const int32_t* ua, const int32_t* ub, const int32_t* da, const int32_t* db, double* p, int xa,
                     int xb, int side, double aUp, double aDown, double lo, double hi);
  // Motion estimate, one grid row y of n points x = xa + j * step that are all warped at least one pixel inside the
  // w-wide image img: (xw, yw) = (x + ((th[0] + th[1] x) + th[2] y), y + ((th[3] + th[4] x) + th[5] y)); bilinear
  // samples there of the image (r[j] = (sample - i1[x]) + beta) and of its central-difference gradients (ix, iy).
  void (*irlsSample)(const double* img, int w, const double* i1, int xa, int step, int n, int y, const double* th,
                     double beta, double* ix, double* iy, double* r);
  // Normal equations of the same row: a[i * 8 + k] += (J[i] wq) * J[k] for i < 7, k < 8, over the points in order,
  // with J = (ix, ix x, ix y, iy, iy x, iy y, 1, r) and the Tukey weight wq = (1 - (r/c)^2)^2, of the points with
  // inside[j] and |r| < c.
  void (*irlsSums)(const double* ix, const double* iy, const double* r, const uint8_t* inside, int xa, int step,
                   int n, int y, double c, double* a);
};

const KernelTable& kernelsC();
#if defined(SD_X86)
const KernelTable& kernelsSSE2();
const KernelTable& kernelsSSE41();
const KernelTable& kernelsAVX();
const KernelTable& kernelsAVX2();
#elif defined(SD_NEON)
const KernelTable& kernelsNEON();
#endif

// The kernels for opt (-1 = best available, 0 C, 1 SSE2, 2 SSE4.1, 3 AVX, 4 AVX2, 5 NEON); false if the CPU lacks
// the instruction set or it is not built for this architecture.
bool selectKernels(int opt, const KernelTable** table, Isa* isa);

const char* isaName(Isa isa);

}  // namespace sd
