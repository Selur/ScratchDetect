// SPDX-License-Identifier: GPL-3.0-only
// Single-thread timing of the analysis steps with a phase breakdown (built with SD_PROFILE).
//   bench <grey8.raw> <w> <h> [radius]
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "core/kernels.hpp"
#include "core/motion.hpp"
#include "core/prof.hpp"
#include "core/scenecut.hpp"
#include "core/spatial.hpp"
#include "core/temporal.hpp"

using namespace sd;

namespace {

const char* const kNames[kProfCount] = {"gauss+round", "criteria", "kappa+c1", "density", "hough", "lines",
                                        "exclusion", "width", "pyramid+grad", "irls", "ecr", "temporal", "  gather", "  maximal", "wait", "compute", "consensus", "  sample", "  median", "  sums"};

void report(const char* title, int n, double wall) {
  std::printf("%s: %.2f ms per item (%d items)\n", title, wall / n, n);
  for (int i = 0; i < kProfCount; i++) {
    const int64_t ns = profSlot(i).exchange(0);
    if (ns) std::printf("  %-13s %8.2f ms\n", kNames[i], double(ns) / 1e6 / n);
  }
}

double now() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) return 2;
  const int w = std::atoi(argv[2]), h = std::atoi(argv[3]);
  const int radius = argc > 4 ? std::atoi(argv[4]) : 25;
  const int opt = argc > 5 ? std::atoi(argv[5]) : -1;
  const KernelTable* kt = nullptr;
  Isa isa;
  if (!selectKernels(opt, &kt, &isa)) return 3;
  std::printf("kernels %s\n", isaName(isa));
  std::FILE* f = std::fopen(argv[1], "rb");
  if (!f) return 2;
  std::vector<std::vector<double>> frames;
  std::vector<uint8_t> buf(size_t(w) * h);
  while (std::fread(buf.data(), 1, buf.size(), f) == buf.size()) frames.emplace_back(buf.begin(), buf.end());
  std::fclose(f);
  const int n = int(frames.size());
  Format fmt;
  fmt.width = w;
  fmt.height = h;
  Params p;
  p.tradius = radius;

  for (int i = 0; i < kProfCount; i++) profSlot(i) = 0;
  double t0 = now();
  std::vector<Segments> segs;
  size_t total = 0;
  for (const auto& g : frames) {
    segs.push_back(spatialSegments(g, fmt, p, *kt));
    total += segs.back().size();
  }
  report("spatial", n, now() - t0);
  std::printf("  (%zu segments)\n", total);

  t0 = now();
  std::vector<Affine> motions;
  {  // one pyramid per frame, each serving the pair before and after it (as the analysis does inside a block)
    MotionPyramid prev = motionPyramid(frames[0], w, h, *kt);
    for (int i = 0; i + 1 < n; i++) {
      MotionPyramid next = motionPyramid(frames[size_t(i) + 1], w, h, *kt);
      motions.push_back(estimateMotion(prev, next, *kt));
      prev = std::move(next);
    }
  }
  report("motion", n - 1, now() - t0);

  t0 = now();
  {  // edge maps once per frame, as along a chain
    EdgeMaps prev = edgeMaps(frames[0], w, h, *kt);
    for (int i = 0; i + 1 < n; i++) {
      EdgeMaps next = edgeMaps(frames[size_t(i) + 1], w, h, *kt);
      edgeChangeRatio(prev, next);
      prev = std::move(next);
    }
  }
  report("ecr", n - 1, now() - t0);

  t0 = now();
  int decided = 0;
  for (int ref = 0; ref < n; ref++) {
    Window win;
    win.ref = ref;
    win.lo = std::max(0, std::min(ref - radius, n - 1 - 2 * radius));
    win.hi = std::min(n - 1, std::max(ref + radius, 2 * radius));
    std::vector<const Segments*> ptrs;
    for (int t = win.lo; t <= win.hi; t++) ptrs.push_back(&segs[size_t(t)]);
    std::vector<Affine> ms(motions.begin() + win.lo, motions.begin() + win.hi);
    temporalReject(ptrs, ms, w, win, p, *kt);
    decided++;
  }
  report("temporal decision", decided, now() - t0);
  return 0;
}
