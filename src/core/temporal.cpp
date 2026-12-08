// SPDX-License-Identifier: GPL-3.0-only
#include "core/temporal.hpp"

#include <algorithm>
#include <cmath>
#include <map>

#include "core/acontrario.hpp"
#include "core/prof.hpp"

namespace sd {

namespace {

// Matrix mapping coordinates of frame t to frame r; motions[i - lo] maps frame i to i+1.
Affine toReference(const std::vector<Affine>& motions, int lo, int t, int r) {
  Affine m = kIdentity;
  if (t < r) {
    for (int i = t; i < r; i++) m = multiply(motions[size_t(i - lo)], m);
  } else {
    for (int i = t - 1; i >= r; i--) m = multiply(inverse(motions[size_t(i - lo)]), m);
  }
  return m;
}

struct Point {
  int t, i;       // frame, segment index
  double xr, xo;  // column realigned to the reference frame, original column
};

}  // namespace

std::vector<bool> temporalReject(const std::vector<const Segments*>& segs, const std::vector<Affine>& motions, int w,
                                 const Window& win, const Params& p, const KernelTable& k) {
  SD_PROF(kProfTemporal);
  const Segments& own = *segs[size_t(win.ref - win.lo)];
  std::vector<bool> rejected(own.size(), false);
  std::vector<Point> pts;
  for (int t = win.lo; t <= win.hi; t++) {
    const Segments& s = *segs[size_t(t - win.lo)];
    if (s.empty()) continue;
    const Affine m = toReference(motions, win.lo, t, win.ref);
    for (size_t i = 0; i < s.size(); i++)
      pts.push_back({t, int(i), m[0] * s[i].cx + m[1] * s[i].cy + m[2], s[i].cx});
  }
  if (pts.empty() || own.empty()) return rejected;

  // x-t map of the realigned detections, dilated horizontally by one pixel.
  double lo = pts[0].xr, hi = pts[0].xr;
  for (const Point& q : pts) {
    lo = std::min(lo, q.xr);
    hi = std::max(hi, q.xr);
  }
  const int margin = int(std::ceil(std::max(0.0, std::max(-lo, hi - (w - 1))))) + 2;
  Grid g;
  g.w = w + 2 * margin;
  g.h = win.hi - win.lo + 1;
  std::vector<uint8_t> src(size_t(g.w) * size_t(g.h), 0);
  for (const Point& q : pts) src[size_t(q.t - win.lo) * size_t(g.w) + size_t(std::nearbyint(q.xr) + margin)] = 1;
  g.b = src;
  for (int y = 0; y < g.h; y++)
    for (int x = 0; x < g.w; x++) {
      const size_t o = size_t(y) * size_t(g.w) + size_t(x);
      if (src[o]) continue;
      g.b[o] = (x > 0 && src[o - 1]) || (x < g.w - 1 && src[o + 1]);
    }
  const int side = std::max(int(std::nearbyint(double(g.w) / double(p.box))), 1);
  localProbability(g, side, k);

  // Trajectories of detections that follow the scene motion: near-vertical lines in the x-t map.
  GroupingParams gp;
  gp.maxAngle = p.tmaxangle;
  gp.logEps = p.eps * std::log(10.0);
  gp.minlen = 0;
  gp.exclusion = 1;
  gp.hough = false;
  gp.houghMin = 2;
  const std::vector<LineSegment> trajs = group(g, gp, k);

  const double near = 1.0;
  std::vector<size_t> members;
  for (const LineSegment& tr : trajs) {
    std::map<int, double> tx;  // row -> trajectory column (image coordinates)
    for (size_t q = 0; q < tr.ys.size(); q++) tx[tr.ys[q]] = double(tr.xs[q] - margin);
    members.clear();
    for (size_t k = 0; k < pts.size(); k++) {
      const auto it = tx.find(pts[k].t - win.lo);
      if (it != tx.end() && std::fabs(pts[k].xr - it->second) <= near) members.push_back(k);
    }
    if (members.size() < 2) continue;
    double xmin = pts[members[0]].xo, xmax = xmin;
    int tmin = pts[members[0]].t, tmax = tmin;
    for (size_t k : members) {
      xmin = std::min(xmin, pts[k].xo);
      xmax = std::max(xmax, pts[k].xo);
      tmin = std::min(tmin, pts[k].t);
      tmax = std::max(tmax, pts[k].t);
    }
    // Scene cut rule: a trajectory that spans the whole shot belongs to the scene.
    const bool wholeShot = win.wholeShot && p.scenecut >= 0 && tmin - win.lo <= p.scenecut &&
                           win.hi - tmax <= p.scenecut;
    if (!wholeShot && !(xmax - xmin >= p.mthresh)) continue;
    for (size_t k : members)
      if (pts[k].t == win.ref) rejected[size_t(pts[k].i)] = true;
  }
  return rejected;
}

}  // namespace sd
