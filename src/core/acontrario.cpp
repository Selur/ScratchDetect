// SPDX-License-Identifier: GPL-3.0-only
#include "core/acontrario.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <queue>
#include <tuple>
#include <utility>

#include "core/boxes.hpp"
#include "core/buffers.hpp"
#include "core/prof.hpp"

namespace sd {

namespace {

struct TagOwned;
struct TagAcc;
struct TagDensityIntegral;
struct TagDensityCols;

constexpr double kPi = 3.14159265358979323846;

// Runs of detected pixels on one line (LineRuns with its storage).
struct LineScan {
  std::vector<Mark> starts, ends;
  std::vector<uint8_t> labels;
  std::vector<double> probs;
  LineRuns runs{};
  explicit LineScan(int h)
      : starts(size_t(h) / 2 + 1), ends(size_t(h) / 2 + 1), labels(size_t(h) + 8), probs(size_t(h) + 1) {
    runs.starts = starts.data();
    runs.ends = ends.data();
    runs.labels = labels.data();
    runs.probs = probs.data();
  }
};

// Near-vertical digital lines x(y) = xc + tan(angle) * (y - yc), one pixel per row.
//
// round(xc + d) with integer xc equals xc + round(d) unless d is (almost) exactly halfway between two integers, so
// every angle keeps a per-row offset table; the few rows near a tie keep the direct computation.
struct Lines {
  int w, h;
  double yc;
  std::vector<double> slopes;
  int reach;   // xc runs from -reach to w + reach - 1
  double ntests;
  std::vector<int> off;       // [ai * h + y]: round(slope * (y - yc))
  std::vector<uint8_t> tie;   // [ai * h + y]: fractional part within 1e-6 of 0.5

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
    off.resize(slopes.size() * size_t(h));
    tie.resize(slopes.size() * size_t(h));
    for (size_t ai = 0; ai < slopes.size(); ai++)
      for (int y = 0; y < h; y++) {
        const double d = slopes[ai] * (double(y) - yc);
        off[ai * size_t(h) + size_t(y)] = int(std::nearbyint(d));
        tie[ai * size_t(h) + size_t(y)] = std::fabs(std::fabs(d - std::floor(d)) - 0.5) < 1e-6;
      }
  }
  int positions() const { return w + 2 * reach; }

  // Column of line (ai, xi) in row y (may be outside the image).
  int column(int ai, int xi, int y) const {
    const size_t k = size_t(ai) * size_t(h) + size_t(y);
    if (tie[k]) return int(std::nearbyint(double(xi - reach) + slopes[size_t(ai)] * (double(y) - yc)));
    return xi - reach + off[k];
  }

  // Line (ai, xi) for the scan kernel over the labels and probabilities of g.
  LineRef ref(int ai, int xi, const Grid& g) const {
    return {&off[size_t(ai) * size_t(h)], &tie[size_t(ai) * size_t(h)], xi - reach, w, h, slopes[size_t(ai)], yc,
            g.b.data(), g.p.data()};
  }

  // acc[xi] = detected pixels on line (ai, xi), for all positions: row-wise shifted sums.
  void count(int ai, const std::vector<uint8_t>& b, int* acc, const KernelTable& kt) const {
    const int nx = positions();
    std::fill(acc, acc + nx, 0);
    for (int y = 0; y < h; y++) {
      const size_t k = size_t(ai) * size_t(h) + size_t(y);
      const uint8_t* row = &b[size_t(y) * size_t(w)];
      if (tie[k]) {
        for (int xi = 0; xi < nx; xi++) {
          const int x = column(ai, xi, y);
          if (x >= 0 && x < w) acc[xi] += row[x];
        }
        continue;
      }
      const int shift = off[k] - reach;  // x = xi + shift
      const int xa = std::max(0, -shift), xb = std::min(nx, w - shift);
      if (xb > xa) kt.addRow(acc + xa, row + xa + shift, xb - xa);
    }
  }
};

struct Candidate {
  double lnfa;
  int i, j;
};

// Maximal meaningful segments [i, j] of one scanned line.
void maximalOnLine(const LineRuns& ls, double logNtests, double logEps, int minlen, std::vector<Candidate>& cand,
                   std::vector<Candidate>& kept) {
  kept.clear();
  if (ls.nstarts == 0) return;
  // Pairs that cannot be meaningful are skipped without the logarithms of logTail. With r = k / l,
  // l * KL(r || pbar) <= k * log(1 / pbar) + (l - k) * log(1 / (1 - pbar)) <= k * a + (l - k) * c, where a and c use
  // the smallest and largest probability on the line (pbar of every pair lies between them).
  double pmin = ls.pmin, pmax = ls.pmax;
  pmin = std::min(std::max(pmin, 1e-12), 1.0 - 1e-12);
  pmax = std::min(std::max(pmax, 1e-12), 1.0 - 1e-12);
  const double a = -std::log(pmin), c = -std::log(1.0 - pmax);
  const double need = logNtests - logEps - 1e-9;  // a pair needs -logTail >= need (margin for rounding)
  const bool emptyTailFails = logNtests > logEps;  // logTail = 0 can never be meaningful
  cand.clear();
  for (const Mark* st = ls.starts; st != ls.starts + ls.nstarts; st++) {
    for (const Mark* en = ls.ends; en != ls.ends + ls.nends; en++) {
      const int I = st->i, J = en->i;
      if (J < I) continue;
      const int l = J - I + 1;
      if (minlen > 1 && l < minlen) continue;
      const int k = en->k - st->k;
      if (double(k) * a + double(l - k) * c < need) continue;
      const double pbar = (en->p - st->p) / double(l);
      if (emptyTailFails && !(double(k) > double(l) * std::min(std::max(pbar, 1e-12), 1.0 - 1e-12))) continue;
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
  std::vector<uint8_t>& owned = buffer<uint8_t, TagOwned>(size_t(g.w) * size_t(g.h));
  std::fill(owned.begin(), owned.end(), uint8_t(0));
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

void localProbability(Grid& g, int side, const KernelTable& k) {
  const int w = g.w, h = g.h;
  // Label counts: integer sums are exact, so they equal the double sums of any order.
  // Rows y - side + 1 .. y + side of the summed-area table are in use for row y.
  IntegralRows<uint8_t, int32_t> ii([&](int y) { return &g.b[size_t(y) * size_t(w)]; }, w, 2 * side + 1, buffer<int32_t, TagDensityIntegral>(0),
                                    buffer<int32_t, TagDensityCols>(0));
  const double floor = 1.0 / double(side * side), ceil = 1.0 - 1e-9;
  const BoxBounds up(h, -side + 1, 1), down(h, 0, side), left(w, -side + 1, 1), right(w, 0, side);
  auto mean = [&](const BoxBounds& by, const BoxBounds& bx, int y, int x) {
    const int y0 = by.a[size_t(y)], y1 = by.b[size_t(y)], x0 = bx.a[size_t(x)], x1 = bx.b[size_t(x)];
    const int32_t* r1 = ii.row(y1);
    const int32_t* r0 = ii.row(y0);
    const int32_t s = (r1[x1] - r0[x1]) - (r1[x0] - r0[x0]);
    return double(s) / double(std::max((y1 - y0) * (x1 - x0), 1));
  };
  // Columns whose four boxes are not clipped left or right: one kernel call per row.
  const int xa = std::min(side - 1, w), xb = std::max(xa, w - side + 1);
  g.p.resize(size_t(w) * size_t(h));
  for (int y = 0; y < h; y++) {
    double* p = &g.p[size_t(y) * size_t(w)];
    auto edge = [&](int x) {
      const double d = std::max(std::max(mean(up, left, y, x), mean(up, right, y, x)),
                                std::max(mean(down, left, y, x), mean(down, right, y, x)));
      p[x] = std::min(std::max(d, floor), ceil);
    };
    const int ua = up.a[size_t(y)], ub = up.b[size_t(y)], da = down.a[size_t(y)], db = down.b[size_t(y)];
    ii.row(db);  // the highest row of this y first: the lower ones are then still in the ring
    for (int x = 0; x < xa; x++) edge(x);
    k.densityRow(ii.row(ua), ii.row(ub), ii.row(da), ii.row(db), p, xa, xb,
                 side, double(std::max((ub - ua) * side, 1)), double(std::max((db - da) * side, 1)), floor, ceil);
    for (int x = xb; x < w; x++) edge(x);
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

std::vector<LineSegment> group(const Grid& g, const GroupingParams& gp, const KernelTable& k) {
  SD_LAP_START;
  const Lines lines(g.w, g.h, gp.maxAngle, gp.step);
  const int na = int(lines.slopes.size()), nx = lines.positions();
  const double logNtests = std::log(lines.ntests);

  // Detected pixels per line.
  std::vector<int>& acc = buffer<int, TagAcc>(size_t(na) * size_t(nx));  // count() fills every entry
  for (int ai = 0; ai < na; ai++) lines.count(ai, g.b, &acc[size_t(ai) * size_t(nx)], k);
  SD_LAP(kProfHough);
  auto at = [&](int ai, int xi) { return ai < 0 || ai >= na || xi < 0 || xi >= nx ? -1 : acc[size_t(ai) * size_t(nx) + size_t(xi)]; };

  std::vector<LineSegment> segs;
  std::vector<Candidate> cand, kept;
  constexpr size_t kBatch = 4;  // lines scanned together: their running sums overlap
  std::vector<LineScan> scans;
  for (size_t j = 0; j < kBatch; j++) scans.emplace_back(g.h);
  SD_LAP(kProfLines);
  // Lines to analyse, in the order of the search (angle, then position).
  std::vector<std::pair<int, int>> todo;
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
      todo.emplace_back(ai, xi);
    }
  }
  SD_LAP(kProfLines);
  // Scanned by position, then angle: lines near one position share most of their pixels, so their labels and
  // probabilities stay in cache (in the order of the search every angle streams the whole image again). Each line is
  // independent; its segments are joined below in the order of the search, which the exclusion depends on.
  std::vector<uint32_t> order(todo.size());
  for (size_t q = 0; q < order.size(); q++) order[q] = uint32_t(q);
  std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
    return std::make_pair(todo[a].second, todo[a].first) < std::make_pair(todo[b].second, todo[b].first);
  });
  struct Found {
    uint32_t line;  // index in todo
    int y0;         // first row of the line inside the image
    Candidate c;
  };
  std::vector<Found> found;
  for (size_t q0 = 0; q0 < order.size(); q0 += kBatch) {
    const size_t nb = std::min(kBatch, order.size() - q0);
    LineRef refs[kBatch];
    LineRuns runs[kBatch];
    for (size_t j = 0; j < nb; j++) {
      refs[j] = lines.ref(todo[order[q0 + j]].first, todo[order[q0 + j]].second, g);
      runs[j] = scans[j].runs;
    }
    k.scanLines(refs, runs, int(nb));
    for (size_t j = 0; j < nb; j++) scans[j].runs = runs[j];
    SD_LAP(kProfGather);
    for (size_t j = 0; j < nb; j++) {
      const LineRuns& ls = scans[j].runs;
      maximalOnLine(ls, logNtests, gp.logEps, gp.minlen, cand, kept);
      for (const Candidate& c : kept) found.push_back({order[q0 + j], ls.y0, c});
    }
    SD_LAP(kProfMaximal);
  }
  // In the order of the search; a line's own segments keep their order.
  std::stable_sort(found.begin(), found.end(), [](const Found& a, const Found& b) { return a.line < b.line; });
  for (const Found& f : found) {
    const int ai = todo[f.line].first, xi = todo[f.line].second;
    LineSegment s;
    for (int q = f.c.i; q <= f.c.j; q++) {
      const int y = f.y0 + q;
      s.ys.push_back(y);
      s.xs.push_back(lines.column(ai, xi, y));
    }
    s.lnfa = f.c.lnfa;
    segs.push_back(std::move(s));
  }
  SD_LAP(kProfLines);
  std::vector<LineSegment> out = exclude(segs, g, logNtests, gp);
  SD_LAP(kProfExclusion);
  return out;
}

}  // namespace sd
