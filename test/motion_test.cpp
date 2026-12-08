// SPDX-License-Identifier: GPL-3.0-only
// Affine motion estimator checks.
//   motion_test                         known affine warps of a synthetic texture (noise, brightness offset);
//                                       median against a sorted copy
//   motion_test <grey.raw> <w> <h>       motion of every consecutive pair of 8-bit grey frames, one line each
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "core/kernels.hpp"
#include "core/motion.hpp"

using namespace sd;

namespace {
const KernelTable& best() {
  const KernelTable* k = nullptr;
  Isa isa;
  selectKernels(-1, &k, &isa);
  return *k;
}
}  // namespace

namespace {

struct Rng {  // xorshift64*, deterministic on every platform
  uint64_t s;
  double uniform() {
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    return double((s * 2685821657736338717ULL) >> 11) / 9007199254740992.0;
  }
  double normal() {
    const double u1 = uniform() + 1e-300, u2 = uniform();
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
  }
};

// Smooth texture with detail at several scales, in grey levels.
double texture(double x, double y) {
  return 128 + 40 * std::sin(x / 23.0 + 0.3 * std::cos(y / 31.0)) * std::cos(y / 19.0) +
         25 * std::sin((x + 2 * y) / 7.0) + 15 * std::cos((3 * x - y) / 5.0) * std::sin(y / 11.0);
}

int synthetic() {
  const int w = 640, h = 480;
  Rng rng{12345};
  double worst = 0;
  std::vector<double> f1(size_t(w) * h), f2(size_t(w) * h);
  for (int y = 0; y < h; y++)
    for (int x = 0; x < w; x++) f1[size_t(y) * w + x] = texture(x, y) + rng.normal() * 3;
  for (int c = 0; c < 8; c++) {
    const double c1 = rng.uniform() * 12 - 6, c2 = rng.uniform() * 12 - 6;
    double a[4];
    for (double& v : a) v = rng.uniform() * 0.02 - 0.01;
    const Affine A = {1 + a[0], a[1], c1, a[2], 1 + a[3], c2, 0, 0, 1};
    const Affine Ai = inverse(A);
    // second frame at position A(x) shows the first frame's content at x, plus brightness offset and new noise
    for (int y = 0; y < h; y++)
      for (int x = 0; x < w; x++) {
        const double sx = Ai[0] * x + Ai[1] * y + Ai[2], sy = Ai[3] * x + Ai[4] * y + Ai[5];
        f2[size_t(y) * w + x] = texture(sx, sy) + 7 + rng.normal() * 3;
      }
    const Affine E = estimateMotion(f1, f2, w, h, best());
    double err = 0;
    const double pts[5][2] = {{0.05 * w, 0.05 * h}, {0.95 * w, 0.05 * h}, {0.05 * w, 0.95 * h}, {0.95 * w, 0.95 * h},
                              {w / 2.0, h / 2.0}};
    for (const auto& p : pts)
      for (int k = 0; k < 2; k++) {
        const double e = E[size_t(3 * k)] * p[0] + E[size_t(3 * k + 1)] * p[1] + E[size_t(3 * k + 2)];
        const double t = A[size_t(3 * k)] * p[0] + A[size_t(3 * k + 1)] * p[1] + A[size_t(3 * k + 2)];
        err = std::fmax(err, std::fabs(e - t));
      }
    std::printf("case %d: shift (%+.2f, %+.2f) max position error %.4f px\n", c, c1, c2, err);
    worst = std::fmax(worst, err);
  }
  std::printf("worst %.4f px (limit 0.1)\n", worst);
  return worst <= 0.1 ? 0 : 1;
}

// median() against a sorted copy, bit for bit: sizes around the band threshold, ties, sorted input, and samples
// that miss the middle (the whole-array fallback).
int medians() {
  Rng rng{777};
  int failures = 0, cases = 0;
  const size_t sizes[] = {1, 2, 3, 100, 8191, 8192, 8193, 20000, 65535, 65536, 65537, 100001};
  for (size_t n : sizes)
    for (int kind = 0; kind < 6; kind++) {
      std::vector<double> v(n);
      for (size_t i = 0; i < n; i++) {
        const double g = rng.normal();
        switch (kind) {
          case 0: v[i] = g * 5; break;                                       // continuous
          case 1: v[i] = double(int(rng.uniform() * 6)); break;             // few distinct values
          case 2: v[i] = 3.25; break;                                       // all equal
          case 3: v[i] = double(i) * 0.5 - 7; break;                        // sorted
          case 4: v[i] = i % 8 == 0 ? 1e6 + g : g; break;                   // the regular sample sees outliers only
          default: v[i] = i < n / 2 ? 1.0 + 1e-9 * double(i % 3) : g; break;  // half nearly tied, half noise
        }
      }
      std::vector<double> sorted = v;
      std::sort(sorted.begin(), sorted.end());
      const size_t m = n / 2;
      const double want = n % 2 ? sorted[m] : 0.5 * (sorted[m - 1] + sorted[m]);
      const double got = median(v);
      cases++;
      if (std::memcmp(&want, &got, sizeof(double)) != 0) {
        failures++;
        std::printf("FAIL median n=%zu kind %d: %.17g, expected %.17g\n", n, kind, got, want);
      }
    }
  std::printf("median: %d cases, %d failures\n", cases, failures);
  return failures ? 1 : 0;
}

int pairs(const char* path, int w, int h) {
  std::FILE* f = std::fopen(path, "rb");
  if (!f) return 2;
  std::vector<uint8_t> buf(size_t(w) * h);
  std::vector<double> prev, cur(size_t(w) * h);
  while (std::fread(buf.data(), 1, buf.size(), f) == buf.size()) {
    for (size_t i = 0; i < buf.size(); i++) cur[i] = buf[i];
    if (!prev.empty()) {
      const Affine A = estimateMotion(prev, cur, w, h, best());
      std::printf("%.9f %.9f %.9f %.9f %.9f %.9f\n", A[0], A[1], A[2], A[3], A[4], A[5]);
    }
    prev = cur;
  }
  std::fclose(f);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 4) return pairs(argv[1], std::atoi(argv[2]), std::atoi(argv[3]));
  const int s = synthetic();
  return medians() | s;
}
