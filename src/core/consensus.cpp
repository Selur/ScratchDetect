// SPDX-License-Identifier: GPL-3.0-only
#include "core/consensus.hpp"

#include <algorithm>
#include <cmath>

#include "core/prof.hpp"
#include "core/spatial.hpp"

namespace sd {

namespace {

constexpr int kSide = 3;  // the contrast compares a pixel with those 3 columns left and right

}  // namespace

// Mean grey value along the segment as it lies in another frame (rows to the nearest, columns interpolated), the
// largest of the positions one pixel left, at and one pixel right of it: the scratch may weave. Signed by s.
template <typename T>
double Consensus::level(const Segment& seg, double s, const ConstPlanes& src, const Affine& m) const {
  const int w = f_.width, h = f_.height;
  const std::vector<uint16_t>& px = *seg.px;
  const int y0 = int(seg.y0);
  const double xmax = double(w) - 1.001;
  double sum[3] = {0.0, 0.0, 0.0};
  int n = 0;
  for (size_t q = 0; q < px.size(); q++) {
    if (px[q] == kNoPixel) continue;
    const double x = double(px[q]), y = double(y0 + int(q));
    const double xt = m[0] * x + m[1] * y + m[2];
    const double yt = m[3] * x + m[4] * y + m[5];
    const int yi = int(std::min(std::max(std::nearbyint(yt), 0.0), double(h - 1)));
    for (int k = 0; k < 3; k++) {
      const double xx = std::max(std::min(xt + double(k - 1), xmax), 0.0);
      const int xi = int(std::floor(xx));
      const double a = xx - double(xi);
      sum[k] += (1.0 - a) * (greyAt<T>(f_, src, xi, yi) * to8_) + a * (greyAt<T>(f_, src, xi + 1, yi) * to8_);
    }
    n++;
  }
  double best = s * (sum[0] / double(n));
  for (int k = 1; k < 3; k++) best = std::max(best, s * (sum[k] / double(n)));
  return best;
}

template <typename T>
double Consensus::contrastOf(const Segment& seg, const ConstPlanes& src) const {
  const int w = f_.width;
  const std::vector<uint16_t>& px = *seg.px;
  const int y0 = int(seg.y0);
  double sum = 0.0;
  int n = 0;
  for (size_t q = 0; q < px.size(); q++) {
    if (px[q] == kNoPixel) continue;
    const int x = px[q], y = y0 + int(q);
    const double left = greyAt<T>(f_, src, std::max(x - kSide, 0), y) * to8_;
    const double right = greyAt<T>(f_, src, std::min(x + kSide, w - 1), y) * to8_;
    sum += greyAt<T>(f_, src, x, y) * to8_ - 0.5 * (left + right);
    n++;
  }
  return sum / double(n);
}

double Consensus::levelOf(const Segment& seg, double s, const ConstPlanes& src, const Affine& m) const {
  if (f_.fp) return level<float>(seg, s, src, m);
  if (f_.bits > 8) return level<uint16_t>(seg, s, src, m);
  return level<uint8_t>(seg, s, src, m);
}

Consensus::Consensus(const Format& f, const Segments& segs, const ConstPlanes& src)
    : f_(f), segs_(segs), to8_(f.fp ? 255.0 : 1.0 / double(1 << (f.bits - 8))) {
  SD_PROF(kProfConsensus);
  if (f.width < 2) return;
  for (size_t i = 0; i < segs.size(); i++) {
    const Segment& seg = segs[i];
    if (seg.rejected || !seg.px) continue;
    const double d = f.fp ? contrastOf<float>(seg, src)
                          : (f.bits > 8 ? contrastOf<uint16_t>(seg, src) : contrastOf<uint8_t>(seg, src));
    Candidate c;
    c.index = i;
    c.s = d >= 0.0 ? 1.0 : -1.0;
    c.contrast = c.s * d;
    c.own = c.low = levelOf(seg, c.s, src, kIdentity);
    cand_.push_back(c);
  }
}

void Consensus::add(const ConstPlanes& src, const Affine& m) {
  SD_PROF(kProfConsensus);
  for (Candidate& c : cand_) c.low = std::min(c.low, levelOf(segs_[c.index], c.s, src, m));
}

void Consensus::reject(double r, Segments& segs) const {
  for (const Candidate& c : cand_)
    if (c.own - c.low < r * c.contrast) segs[c.index].rejected = true;
}

}  // namespace sd
