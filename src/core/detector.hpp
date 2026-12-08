// SPDX-License-Identifier: GPL-3.0-only
// Line scratch detection (Newson, Almansa, Gousseau, Perez, IEEE TIP 2014): per-frame spatial detection.
#pragma once

#include "core/frame.hpp"
#include "params.hpp"

namespace sd {

class Detector {
 public:
  Detector(const Params& p, const Format& f);

  // Scratch segments of one frame (spatial step only).
  Segments spatial(const ConstPlanes& src) const;

 private:
  Params p_;
  Format f_;
};

}  // namespace sd
