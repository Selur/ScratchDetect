// SPDX-License-Identifier: GPL-3.0-only
// Minimum consensus test, an optional addition to the temporal step: a scratch flickers, so somewhere in the window
// the picture at its place (followed with the scene) is clearly less bright (dark scratches: less dark) than in the
// decided frame. A detection whose grey level never falls by a given share of its own contrast is there in every
// frame: structure of the scene, even where the scene does not move.
#pragma once

#include <vector>

#include "core/frame.hpp"
#include "core/motion.hpp"

namespace sd {

class Consensus {
 public:
  // Candidates are the segments of the decided frame that are not rejected yet; src is that frame.
  Consensus(const Format& f, const Segments& segs, const ConstPlanes& src);
  bool empty() const { return cand_.empty(); }
  // Another frame of the window; m maps positions of the decided frame to that frame.
  void add(const ConstPlanes& src, const Affine& m);
  // Rejects the candidates whose level never fell by r x their own contrast.
  void reject(double r, Segments& segs) const;

 private:
  struct Candidate {
    size_t index;    // in the segments
    double s;        // polarity: 1 bright, -1 dark
    double contrast; // s x mean of grey(x) - (grey(x-3) + grey(x+3)) / 2 along the segment, 8-bit grey levels
    double own;      // level in the decided frame
    double low;      // lowest level in the window
  };
  template <typename T>
  double level(const Segment& seg, double s, const ConstPlanes& src, const Affine& m) const;
  template <typename T>
  double contrastOf(const Segment& seg, const ConstPlanes& src) const;
  double levelOf(const Segment& seg, double s, const ConstPlanes& src, const Affine& m) const;

  Format f_;
  const Segments& segs_;
  double to8_;  // code values to 8-bit grey levels
  std::vector<Candidate> cand_;
};

}  // namespace sd
