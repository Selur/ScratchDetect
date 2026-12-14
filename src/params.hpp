// SPDX-License-Identifier: GPL-3.0-only
// Parameters of ScratchDetect, shared by the AviSynth+ and VapourSynth interfaces.
#pragma once

#include <cmath>
#include <stdexcept>
#include <string>

namespace sd {

// Named argument access of a host.
class Args {
 public:
  virtual ~Args() = default;
  virtual bool has(const char* name) const = 0;
  virtual int i(const char* name, int def) const = 0;
  virtual double f(const char* name, double def) const = 0;
};

struct Params {
  int mode = 0;            // 0 = mask, 1 = mark detections on the source, 2 = source unchanged (properties only)
  int tradius = 25;        // temporal window +-tradius frames; 0 = spatial detection only
  double eps = 0.0;        // log10 of the NFA threshold (paper: eps = 1)
  double smed = 3.0;       // c1: minimum difference to the horizontal median (8-bit grey levels)
  double savg = 20.0;      // c2: maximum difference of the left and right averages (8-bit grey levels)
  double kappa = 1.5;      // c1 threshold raised to kappa x local mean deviation; 0 = paper
  int box = 30;            // background model: square side = width / box
  double maxangle = 10.0;  // maximum deviation of a scratch from vertical (degrees)
  double minlen = 0.1;     // minimum scratch length: < 1 fraction of the height, >= 1 pixels
  int exclusion = 3;       // pixels within this distance belong to one scratch only
  double mthresh = 10.0;   // temporal: reject only if the scene moved at least this far (pixels)
  double tmaxangle = 5.0;  // temporal: maximum trajectory slope in the x-t map (degrees)
  int scenecut = 4;        // temporal: scene cut rule distance in frames, -1 = no rule
  double ecr = 0.6;        // built-in scene cut detector: edge change ratio threshold
  int maskpad = 1;         // mask: horizontal padding around the estimated scratch width (pixels)
  int maskmode = 0;        // mask: 0 = band of the estimated width, 1 = only the scratch pixels inside the band
  double maskthr = 5.0;    // maskmode 1: minimum distance of a scratch pixel beyond the block mean (8-bit levels)
  double consensus = 0.0;  // temporal: reject a detection whose grey level, followed with the scene, never falls by
                           // consensus x its own contrast inside the window; 0 = no such test
  int polarity = 0;        // 0 = bright and dark scratches, 1 = only bright ones, -1 = only dark ones
  int support = 0;         // temporal: a detection needs a detection at its place in this many other frames within
                           // +-sradius frames of its shot; 0 = no such test
  int sradius = 6;         // temporal: frames before and after that are searched for support (at most tradius)
  int opt = -1;            // -1 = best, 0 = C, 1 = SSE2, 2 = SSE4.1, 3 = AVX, 4 = AVX2, 5 = NEON
};

inline Params buildParams(const Args& a) {
  Params p;
  p.mode = a.i("mode", p.mode);
  p.tradius = a.i("tradius", p.tradius);
  p.eps = a.f("eps", p.eps);
  p.smed = a.f("smed", p.smed);
  p.savg = a.f("savg", p.savg);
  p.kappa = a.f("kappa", p.kappa);
  p.box = a.i("box", p.box);
  p.maxangle = a.f("maxangle", p.maxangle);
  p.minlen = a.f("minlen", p.minlen);
  p.exclusion = a.i("exclusion", p.exclusion);
  p.mthresh = a.f("mthresh", p.mthresh);
  p.tmaxangle = a.f("tmaxangle", p.tmaxangle);
  p.scenecut = a.i("scenecut", p.scenecut);
  p.ecr = a.f("ecr", p.ecr);
  p.maskpad = a.i("maskpad", p.maskpad);
  p.maskmode = a.i("maskmode", p.maskmode);
  p.maskthr = a.f("maskthr", p.maskthr);
  p.consensus = a.f("consensus", p.consensus);
  p.polarity = a.i("polarity", p.polarity);
  p.support = a.i("support", p.support);
  p.sradius = a.i("sradius", p.sradius);
  p.opt = a.i("opt", p.opt);

  auto bad = [](const std::string& m) { throw std::runtime_error("ScratchDetect: " + m); };
  if (p.mode < 0 || p.mode > 2) bad("mode must be 0, 1 or 2.");
  if (p.tradius < 0 || p.tradius > 100) bad("tradius must be between 0..100.");
  if (!(std::isfinite(p.eps) && p.eps >= -100.0 && p.eps <= 10.0)) bad("eps must be between -100..10 (log10).");
  if (!(p.smed > 0.0 && p.smed <= 255.0)) bad("smed must be greater than 0 and at most 255.");
  if (!(p.savg >= 0.0 && p.savg <= 255.0)) bad("savg must be between 0..255.");
  if (!(p.kappa >= 0.0 && p.kappa <= 10.0)) bad("kappa must be between 0..10.");
  if (p.box < 2 || p.box > 1000) bad("box must be between 2..1000.");
  if (!(p.maxangle >= 0.0 && p.maxangle <= 45.0)) bad("maxangle must be between 0..45.");
  if (!(p.minlen > 0.0)) bad("minlen must be greater than 0.");
  if (p.exclusion < 0 || p.exclusion > 50) bad("exclusion must be between 0..50.");
  if (!(p.mthresh > 0.0)) bad("mthresh must be greater than 0.");
  if (!(p.tmaxangle >= 0.0 && p.tmaxangle <= 45.0)) bad("tmaxangle must be between 0..45.");
  if (p.scenecut < -1 || p.scenecut > 100) bad("scenecut must be between -1..100.");
  if (!(p.ecr > 0.0 && p.ecr <= 1.0)) bad("ecr must be greater than 0 and at most 1.");
  if (p.maskpad < 0 || p.maskpad > 50) bad("maskpad must be between 0..50.");
  if (p.maskmode < 0 || p.maskmode > 1) bad("maskmode must be 0 or 1.");
  if (!(p.maskthr >= -255.0 && p.maskthr <= 255.0)) bad("maskthr must be between -255..255.");
  if (!(p.consensus >= 0.0 && p.consensus <= 10.0)) bad("consensus must be between 0..10.");
  if (p.polarity < -1 || p.polarity > 1) bad("polarity must be -1, 0 or 1.");
  if (p.support < 0 || p.support > 100) bad("support must be between 0..100.");
  if (p.sradius < 1 || p.sradius > 100) bad("sradius must be between 1..100.");
  if (p.opt < -1 || p.opt > 5) bad("opt must be between -1..5.");
  return p;
}

// Error text for an opt the CPU or this build cannot run.
inline std::string optError(int opt) {
  static const char* const need[6] = {"", "an x86-64 CPU", "SSE4.1", "AVX", "AVX2", "an ARM64 CPU (NEON)"};
  return "ScratchDetect: opt=" + std::to_string(opt) + " requires " + need[opt > 0 && opt < 6 ? opt : 0] + ".";
}

}  // namespace sd
