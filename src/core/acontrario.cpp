// SPDX-License-Identifier: GPL-3.0-only
#include "core/acontrario.hpp"

#include <algorithm>
#include <cmath>
#include <queue>
#include <tuple>

#include "core/boxes.hpp"

namespace sd {

namespace {

constexpr double kPi = 3.14159265358979323846;

// Near-vertical digital lines x(y) = xc + tan(angle) * (y - yc), one pixel per row.
struct Lines {
  int w, h;
  double yc;
  std::vector<double> slopes;
  int reach;   // xc runs from -reach to w + reach - 1
  double ntests;

  Lines(int w_, int h_, double maxAngle, double step) : w(w_), h(h_) {
    const int n = int(std::nearbyint(maxAngle / step));
    yc = (h - 1) / 2.0;
    double maxSlope = 0;
    for (int i = -n; i <= n; i++) {
      const double s = std::tan(double(i) * step * (kPi / 180.0));
      slopes.push_back(s);
      maxSlope = std::max(maxSlope, std::fabs(s));
    }
    reach = n ? int(std::ceil(maxSlope * yc)) : 0;
    ntests = double(w) * h * h * double(slopes.size());
  }
  int positions() const { return w + 2 * reach; }

  // Pixels of line (angle index ai, position index xi) inside the image.
  void coords(int ai, int xi, std::vector<int>& ys, std::vector<int>& xs) const {
    ys.clear();
    xs.clear();
    const double xc = double(xi - reach), s = slopes[size_t(ai)];
    for (int y = 0; y < h; y++) {
      const int x = int(std::nearbyint(xc + s * (double(y) - yc)));
      if (x >= 0 && x < w) {
        ys.push_back(y);
        xs.push_back(x);
      }
    }
  }
};

struct Candidate {
  double lnfa;
  int i, j;
};

// Maximal meaningful segments [i, j] of one line.
void maximalOnLine(const std::vector<uint8_t>& bl, const std::vector<double>& pl, double logNtests, double logEps,
                   int minlen, std::vector<Candidate>& kept) {
  kept.clear();
  const int n = int(bl.size());
  std::vector<int> starts, ends;
  for (int i = 0; i < n; i++) {
    if (!bl[size_t(i)]) continue;
    if (i == 0 || !bl[size_t(i - 1)]) starts.push_back(i);
    if (i == n - 1 || !bl[size_t(i + 1)]) ends.push_back(i);
  }
  if (starts.empty()) return;
  std::vector<int> ck(size_t(n) + 1, 0);
  std::vector<double> cp(size_t(n) + 1, 0.0);
  for (int i = 0; i < n; i++) {
    ck[size_t(i) + 1] = ck[size_t(i)] + bl[size_t(i)];
    cp[size_t(i) + 1] = cp[size_t(i)] + pl[size_t(i)];
  }
  std::vector<Candidate> cand;
  for (int I : starts) {
    for (int J : ends) {
      if (J < I) continue;
      const int l = J - I + 1;
      if (minlen > 1 && l < minlen) continue;
      const int k = ck[size_t(J) + 1] - ck[size_t(I)];
      const double pbar = (cp[size_t(J) + 1] - cp[size_t(I)]) / double(l);
      const double lnfa = logNtests + logTail(double(l), double(k), pbar);
      if (lnfa <= logEps) cand.push_back({lnfa, I, J});
    }
  }
  std::stable_sort(cand.begin(), cand.end(), [](const Candidate& a, const Candidate& b) { return a.lnfa < b.lnfa; });
  for (const Candidate& c : cand) {
    bool nested = false;
    for (const Candidate& k : kept) {
      if ((k.i <= c.i && c.j <= k.j) || (c.i <= k.i && k.j <= c.j)) {
        nested = true;
        break;
      }
    }
    if (!nested) kept.push_back(c);
  }
}

// Exclusion principle over all lines: best segment first; a segment that lost pixels is re-evaluated.
std::vector<LineSegment> exclude(std::vector<LineSegment>& segs, const Grid& g, double logNtests,
                                 const GroupingParams& gp) {
  using Entry = std::tuple<double, size_t, int>;  // lnfa, index, version
  std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> heap;
  for (size_t i = 0; i < segs.size(); i++) heap.emplace(segs[i].lnfa, i, 0);
  std::vector<uint8_t> owned(size_t(g.w) * size_t(g.h), 0);
  int version = 0;
  std::vector<LineSegment> out;
  while (!heap.empty()) {
    auto [f, idx, ver] = heap.top();
    heap.pop();
    LineSegment& s = segs[idx];
    if (ver != version) {
      size_t keep = 0;
      for (size_t q = 0; q < s.ys.size(); q++) keep += !owned[size_t(s.ys[q]) * size_t(g.w) + size_t(s.xs[q])];
      if (keep != s.ys.size()) {
        if (keep == 0) continue;
        std::vector<int> ys, xs;
        ys.reserve(keep);
        xs.reserve(keep);
        int k = 0;
        double psum = 0.0;
        for (size_t q = 0; q < s.ys.size(); q++) {
          const size_t o = size_t(s.ys[q]) * size_t(g.w) + size_t(s.xs[q]);
          if (owned[o]) continue;
          ys.push_back(s.ys[q]);
          xs.push_back(s.xs[q]);
          k += g.b[o];
          psum += g.p[o];
        }
        s.ys.swap(ys);
        s.xs.swap(xs);
        const double l = double(s.ys.size());
        f = logNtests + logTail(l, double(k), psum / l);
        s.lnfa = f;
        if (f > gp.logEps || (gp.minlen > 1 && s.ys.back() - s.ys.front() + 1 < gp.minlen)) continue;
      }
      heap.emplace(f, idx, version);
      continue;
    }
    for (size_t q = 0; q < s.ys.size(); q++) {
      for (int d = -gp.exclusion; d <= gp.exclusion; d++) {
        const int x = s.xs[q] + d;
        if (x >= 0 && x < g.w) owned[size_t(s.ys[q]) * size_t(g.w) + size_t(x)] = 1;
      }
    }
    out.push_back(std::move(s));
    version++;
  }
  return out;
}

}  // namespace

void localProbability(Grid& g, int side) {
  const int w = g.w, h = g.h;
  const std::vector<double> ii = integral(g.b, w, h);
  const double floor = 1.0 / double(side * side), ceil = 1.0 - 1e-9;
  g.p.resize(size_t(w) * size_t(h));
  for (int y = 0; y < h; y++)
    for (int x = 0; x < w; x++) {
      const double d = std::max(std::max(boxMean(ii, w, h, y - side + 1, y + 1, x - side + 1, x + 1),
                                         boxMean(ii, w, h, y - side + 1, y + 1, x, x + side)),
                                std::max(boxMean(ii, w, h, y, y + side, x - side + 1, x + 1),
                                         boxMean(ii, w, h, y, y + side, x, x + side)));
      g.p[size_t(y) * size_t(w) + size_t(x)] = std::min(std::max(d, floor), ceil);
    }
}

double logTail(double l, double k, double pbar) {
  pbar = std::min(std::max(pbar, 1e-12), 1.0 - 1e-12);
  if (!(k > l * pbar)) return 0.0;
  const double r = k / l;
  const double t1 = r > 0 ? r * std::log(r / pbar) : 0.0;
  const double t2 = r < 1 ? (1 - r) * std::log((1 - r) / (1 - pbar)) : 0.0;
  return -l * (t1 + t2);
}

std::vector<LineSegment> group(const Grid& g, const GroupingParams& gp) {
  const Lines lines(g.w, g.h, gp.maxAngle, gp.step);
  const int na = int(lines.slopes.size()), nx = lines.positions();
  const double logNtests = std::log(lines.ntests);

  // Detected pixels per line.
  std::vector<int> acc(size_t(na) * size_t(nx), 0);
  std::vector<int> ys, xs;
  for (int ai = 0; ai < na; ai++) {
    for (int xi = 0; xi < nx; xi++) {
      lines.coords(ai, xi, ys, xs);
      int c = 0;
      for (size_t q = 0; q < ys.size(); q++) c += g.b[size_t(ys[q]) * size_t(g.w) + size_t(xs[q])];
      acc[size_t(ai) * size_t(nx) + size_t(xi)] = c;
    }
  }
  auto at = [&](int ai, int xi) { return ai < 0 || ai >= na || xi < 0 || xi >= nx ? -1 : acc[size_t(ai) * size_t(nx) + size_t(xi)]; };

  std::vector<LineSegment> segs;
  std::vector<uint8_t> bl;
  std::vector<double> pl;
  std::vector<Candidate> kept;
  for (int ai = 0; ai < na; ai++) {
    for (int xi = 0; xi < nx; xi++) {
      const int a = at(ai, xi);
      if (a < gp.houghMin) continue;
      if (gp.hough) {
        bool peak = true;
        for (int da = -1; da <= 1 && peak; da++)
          for (int dx = -1; dx <= 1; dx++)
            if ((da || dx) && at(ai + da, xi + dx) > a) {
              peak = false;
              break;
            }
        if (!peak) continue;
      }
      lines.coords(ai, xi, ys, xs);
      bl.resize(ys.size());
      pl.resize(ys.size());
      for (size_t q = 0; q < ys.size(); q++) {
        const size_t o = size_t(ys[q]) * size_t(g.w) + size_t(xs[q]);
        bl[q] = g.b[o];
        pl[q] = g.p[o];
      }
      maximalOnLine(bl, pl, logNtests, gp.logEps, gp.minlen, kept);
      for (const Candidate& c : kept) {
        LineSegment s;
        s.ys.assign(ys.begin() + c.i, ys.begin() + c.j + 1);
        s.xs.assign(xs.begin() + c.i, xs.begin() + c.j + 1);
        s.lnfa = c.lnfa;
        segs.push_back(std::move(s));
      }
    }
  }
  return exclude(segs, g, logNtests, gp);
}

}  // namespace sd
