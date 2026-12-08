// SPDX-License-Identifier: GPL-3.0-only
#include "core/detector.hpp"

namespace sd {

Detector::Detector(const Params& p, const Format& f) : p_(p), f_(f) {}

Segments Detector::spatial(const ConstPlanes& src) const {
  (void)src;
  return {};  // the spatial algorithm follows in the next step
}

}  // namespace sd
