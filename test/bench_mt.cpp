// SPDX-License-Identifier: GPL-3.0-only
// Whole analysis (spatial + temporal) over 8-bit grey frames held in memory, with N threads taking frames in order
// (like a host prefetching N frames): bench_mt <grey8.raw> <w> <h> <threads> [tradius] [opt] [consensus]
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
#endif

#include "core/analysis.hpp"
#include "core/prof.hpp"

using namespace sd;

namespace {

class MemSource : public FrameSource {
 public:
  MemSource(const std::vector<std::vector<uint8_t>>& f, int w) : f_(f), w_(w) {}
  ConstPlanes planes(int t) override {
    ConstPlanes p;
    p.ptr[0] = f_[size_t(t)].data();
    p.stride[0] = w_;
    return p;
  }
  int sceneChange(int) override { return -1; }

 private:
  const std::vector<std::vector<uint8_t>>& f_;
  int w_;
};

}  // namespace

int main(int argc, char** argv) {
  if (argc < 5) return 2;
  const int w = std::atoi(argv[2]), h = std::atoi(argv[3]), threads = std::atoi(argv[4]);
  Params p;
  p.tradius = argc > 5 ? std::atoi(argv[5]) : 25;
  p.opt = argc > 6 ? std::atoi(argv[6]) : -1;
  if (argc > 7) p.consensus = std::atof(argv[7]);
  std::FILE* fp = std::fopen(argv[1], "rb");
  if (!fp) return 2;
  std::vector<std::vector<uint8_t>> frames;
  std::vector<uint8_t> buf(size_t(w) * h);
  while (std::fread(buf.data(), 1, buf.size(), fp) == buf.size()) frames.push_back(buf);
  std::fclose(fp);
  Format f;
  f.width = w;
  f.height = h;
  Analysis a(p, f, int(frames.size()));
  std::atomic<int> next{0};
  std::atomic<long long> segs{0};
  const auto t0 = std::chrono::steady_clock::now();
  std::vector<std::thread> pool;
  for (int i = 0; i < threads; i++)
    pool.emplace_back([&] {
      MemSource src(frames, w);
      for (int n; (n = next++) < int(frames.size());) segs += static_cast<long long>(a.process(n, src).size());
    });
  for (auto& t : pool) t.join();
  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  std::printf("threads %2d tradius %d: %.1f ms/frame (%zu frames, %lld segments)\n", threads, p.tradius,
              ms / double(frames.size()), frames.size(), segs.load());
#ifdef SD_PROFILE
  std::printf("  wall x threads %.0f ms, computing %.0f ms, waiting %.0f ms, decisions %.0f ms\n", ms * threads,
              double(profSlot(kProfCompute)) / 1e6, double(profSlot(kProfWait)) / 1e6,
              double(profSlot(kProfTemporal)) / 1e6);
  // Thread time per frame of each phase: a phase that grows with the thread count is limited by shared resources.
  static const char* const names[kProfCount] = {"gauss",  "criteria", "kappa",  "density", "hough",   "lines",
                                                "exclusion", "width", "pyramid", "irls", "ecr",    "temporal",
                                                "gather", "maximal",  "wait",   "compute", "consensus", "sample", "median", "sums"};
  std::printf("  per frame:");
  for (int i = 0; i < kProfCount; i++)
    if (i != kProfWait && i != kProfCompute && profSlot(i) > 0)
      std::printf(" %s %.1f", names[i], double(profSlot(i)) / 1e6 / double(frames.size()));
  std::printf("\n");
#endif
#ifdef _WIN32
  // Large blocks allocated per frame fault on every page at first touch; Windows serialises those per process.
  PROCESS_MEMORY_COUNTERS pmc{};
  if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof pmc))
    std::printf("  page faults %lu (%.0f per frame, loading included), peak working set %.0f MB\n", pmc.PageFaultCount,
                double(pmc.PageFaultCount) / double(frames.size()), double(pmc.PeakWorkingSetSize) / 1048576.0);
#endif
  return 0;
}
