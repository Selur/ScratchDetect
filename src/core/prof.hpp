// SPDX-License-Identifier: GPL-3.0-only
// Phase timing for the benchmark build (SD_PROFILE); compiles to nothing otherwise.
#pragma once

#ifdef SD_PROFILE
#include <atomic>
#include <chrono>
#include <cstdint>

namespace sd {

enum ProfPhase {
  kProfGauss,
  kProfCriteria,
  kProfKappa,
  kProfDensity,
  kProfHough,
  kProfLines,
  kProfExclusion,
  kProfWidth,
  kProfPyramid,
  kProfIrls,
  kProfEcr,
  kProfTemporal,
  kProfGather,
  kProfMaximal,
  kProfWait,
  kProfCompute,
  kProfConsensus,
  kProfIrlsSample,
  kProfIrlsMedian,
  kProfIrlsSums,
  kProfCount
};

inline std::atomic<int64_t>& profSlot(int i) {
  static std::atomic<int64_t> slots[kProfCount];
  return slots[i];
}

struct ProfScope {
  int phase;
  std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
  explicit ProfScope(int p) : phase(p) {}
  ~ProfScope() {
    profSlot(phase) += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
  }
};

// Charges the time since the previous lap (or construction) to a phase.
struct ProfLap {
  std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
  void lap(int phase) {
    const auto t = std::chrono::steady_clock::now();
    profSlot(phase) += std::chrono::duration_cast<std::chrono::nanoseconds>(t - t0).count();
    t0 = t;
  }
};

}  // namespace sd

#define SD_PROF(phase) ::sd::ProfScope sd_prof_scope_##__LINE__(::sd::phase)
#define SD_LAP_START ::sd::ProfLap sd_prof_lap
#define SD_LAP(phase) sd_prof_lap.lap(::sd::phase)
#define SD_LAP_RESET sd_prof_lap = ::sd::ProfLap()
#define SD_LAP_START2 ::sd::ProfLap sd_prof_lap2
#define SD_LAP2(phase) sd_prof_lap2.lap(::sd::phase)
#else
#define SD_PROF(phase)
#define SD_LAP_START
#define SD_LAP(phase)
#define SD_LAP_RESET
#define SD_LAP_START2
#define SD_LAP2(phase)
#endif
