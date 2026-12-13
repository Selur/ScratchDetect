// SPDX-License-Identifier: GPL-3.0-only
// Every kernel tier this CPU runs against the scalar C kernels on random data: the results must be bit-identical.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "core/kernels.hpp"

using namespace sd;

namespace {

struct Rng {  // xorshift64*, deterministic on every platform
  uint64_t s;
  uint64_t next() {
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    return s * 2685821657736338717ULL;
  }
  double uniform() { return double(next() >> 11) / 9007199254740992.0; }
  int below(int n) { return int(next() % uint64_t(n)); }
};

int failures = 0;

template <typename T>
void same(const std::vector<T>& a, const std::vector<T>& b, const char* isa, const char* what, int round) {
  if (a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0)) return;
  failures++;
  std::printf("FAIL %s %s (round %d)\n", isa, what, round);
}

// Grey-like values: integers (many ties for min/max), halves (rounding ties), or arbitrary doubles.
std::vector<double> values(Rng& r, size_t n, int kind) {
  std::vector<double> v(n);
  for (double& x : v) {
    if (kind == 0) x = double(r.below(256));
    if (kind == 1) x = double(r.below(64)) + 0.5 * double(r.below(2)) - 0.25 * double(r.below(2) * 0);
    if (kind == 2) x = r.uniform() * 4095.0;
  }
  return v;
}

void run(const KernelTable& c, const KernelTable& k, const char* isa) {
  Rng r{0x5eed1234abcdULL};
  for (int round = 0; round < 40; round++) {
    const int n = 1 + r.below(700);
    const int kind = round % 3;
    const std::vector<double> a = values(r, size_t(n) + 16, kind), b = values(r, size_t(n) + 16, kind),
                              cc = values(r, size_t(n) + 16, kind);
    const double k5[5] = {1 / 16.0, 4 / 16.0, 6 / 16.0, 4 / 16.0, 1 / 16.0};

    {  // tap3
      std::vector<double> o1(static_cast<size_t>(n)), o2(static_cast<size_t>(n));
      c.tap3(a.data(), b.data(), cc.data(), o1.data(), n, 0.27901, 0.44198, 0.27901);
      k.tap3(a.data(), b.data(), cc.data(), o2.data(), n, 0.27901, 0.44198, 0.27901);
      same(o1, o2, isa, "tap3", round);
    }
    for (double s : {1.0, 16.0, 1.0 / 255.0}) {  // round
      std::vector<double> v1 = a, v2 = a;
      if (s != 1.0)
        for (size_t i = 0; i < v1.size(); i++) v1[i] = v2[i] = a[i] * s;
      c.round(v1.data(), v1.size(), s);
      k.round(v2.data(), v2.size(), s);
      same(v1, v2, isa, "round", round);
    }
    {  // criteria on [5, n + 5)
      std::vector<double> d1(a.size()), d2(a.size());
      std::vector<uint8_t> c1(a.size()), c2(a.size());
      c.criteria(a.data(), d1.data(), c1.data(), 5, n + 5 < int(a.size()) - 5 ? n + 5 : int(a.size()) - 5, 20.0);
      k.criteria(a.data(), d2.data(), c2.data(), 5, n + 5 < int(a.size()) - 5 ? n + 5 : int(a.size()) - 5, 20.0);
      same(d1, d2, isa, "criteria dev", round);
      same(c1, c2, isa, "criteria c2", round);
    }
    {  // addRow
      std::vector<int> acc1(static_cast<size_t>(n)), acc2(static_cast<size_t>(n));
      std::vector<uint8_t> row(static_cast<size_t>(n));
      for (int i = 0; i < n; i++) acc1[size_t(i)] = acc2[size_t(i)] = r.below(1000), row[size_t(i)] = uint8_t(r.below(2));
      c.addRow(acc1.data(), row.data(), n);
      k.addRow(acc2.data(), row.data(), n);
      same(acc1, acc2, isa, "addRow", round);
    }
    {  // sobel
      std::vector<uint8_t> o1(size_t(n) + 2), o2(size_t(n) + 2);
      c.sobel(a.data(), b.data(), cc.data(), o1.data(), 1, n + 1, 10000.0);
      k.sobel(a.data(), b.data(), cc.data(), o2.data(), 1, n + 1, 10000.0);
      same(o1, o2, isa, "sobel", round);
    }
    for (int step : {1, 2}) {  // tap5h
      const int ow = (int(a.size()) + step - 1) / step;
      const int ja = (2 + step - 1) / step, jb = (int(a.size()) - 3) / step + 1;
      std::vector<double> o1(static_cast<size_t>(ow)), o2(static_cast<size_t>(ow));
      c.tap5h(a.data(), o1.data(), ja, jb, step, k5);
      k.tap5h(a.data(), o2.data(), ja, jb, step, k5);
      same(o1, o2, isa, "tap5h", round);
    }
    {  // tap5v
      const double* rows[5] = {a.data(), b.data(), cc.data(), b.data() + 3, a.data() + 7};
      std::vector<double> o1(static_cast<size_t>(n)), o2(static_cast<size_t>(n));
      c.tap5v(rows, o1.data(), n, k5);
      k.tap5v(rows, o2.data(), n, k5);
      same(o1, o2, isa, "tap5v", round);
    }
    {  // kappaRow: summed-area rows of arbitrary doubles (thresholds near the deviations give ties)
      const int a = -r.below(20), b = 1 + r.below(20), xa = -a, xb = xa + n;
      const std::vector<double> r0 = values(r, size_t(xb + b) + 1, 2), r1 = values(r, size_t(xb + b) + 1, kind);
      std::vector<double> dev = values(r, size_t(xb), kind);
      const double area = double(1 + r.below(400)), kappa = 0.5 + r.uniform(), smed = double(r.below(8));
      std::vector<uint8_t> o1(size_t(xb), 7), o2(size_t(xb), 7);
      c.kappaRow(r0.data(), r1.data(), dev.data(), o1.data(), xa, xb, a, b, area, kappa, smed);
      k.kappaRow(r0.data(), r1.data(), dev.data(), o2.data(), xa, xb, a, b, area, kappa, smed);
      same(o1, o2, isa, "kappaRow", round);
    }
    {  // densityRow: integer summed-area rows (increasing, as real ones are)
      const int side = 1 + r.below(40), xa = side - 1, xb = xa + n, len = xb + side + 1;
      std::vector<int32_t> rows[4];
      for (auto& row : rows) {
        row.resize(size_t(len));
        int32_t s = 0;
        for (int32_t& e : row) e = (s += r.below(3) == 0 ? r.below(40) : 0);
      }
      std::vector<double> o1(size_t(xb), -1.0), o2(size_t(xb), -1.0);
      const double aUp = double(side * (1 + r.below(side))), aDown = double(side * (1 + r.below(side)));
      const double lo = 1.0 / double(side * side), hi = 1.0 - 1e-9;
      c.densityRow(rows[0].data(), rows[1].data(), rows[2].data(), rows[3].data(), o1.data(), xa, xb, side, aUp,
                   aDown, lo, hi);
      k.densityRow(rows[0].data(), rows[1].data(), rows[2].data(), rows[3].data(), o2.data(), xa, xb, side, aUp,
                   aDown, lo, hi);
      same(o1, o2, isa, "densityRow", round);
      // the C kernel against four means with std::max, as before (one division of the larger sum)
      std::vector<double> o0(size_t(xb), -1.0);
      for (int x = xa; x < xb; x++) {
        auto box = [&](int ra, int rb, int x0, int x1) {
          return double((rows[rb][size_t(x1)] - rows[ra][size_t(x1)]) - (rows[rb][size_t(x0)] - rows[ra][size_t(x0)]));
        };
        const double d = std::max(std::max(box(0, 1, x - side + 1, x + 1) / aUp, box(0, 1, x, x + side) / aUp),
                                  std::max(box(2, 3, x - side + 1, x + 1) / aDown, box(2, 3, x, x + side) / aDown));
        o0[size_t(x)] = std::min(std::max(d, lo), hi);
      }
      same(o0, o1, isa, "densityRow vs four means", round);
    }
    {  // irlsSample: a row of grid points warped inside an image; irlsSums of its results
      const int w = 40 + r.below(200), h = 12 + r.below(40), step = 1 + r.below(3);
      const std::vector<double> img = values(r, size_t(w) * size_t(h), kind), i1 = values(r, size_t(w), kind);
      const int xa = 4 + r.below(4), np = (w - 8 - xa) / step, y = 4 + r.below(h - 8);
      // shifts below 2 pixels and small linear terms: every point stays more than a pixel inside
      const double th[6] = {(r.uniform() - 0.5) * 3, (r.uniform() - 0.5) * 0.01, (r.uniform() - 0.5) * 0.01,
                            (r.uniform() - 0.5) * 3, (r.uniform() - 0.5) * 0.01, (r.uniform() - 0.5) * 0.01};
      const double beta = r.uniform() - 0.5;
      const size_t m = static_cast<size_t>(np);
      std::vector<double> ix1(m), iy1(m), r1(m), ix2(m), iy2(m), r2(m);
      c.irlsSample(img.data(), w, i1.data(), xa, step, np, y, th, beta, ix1.data(), iy1.data(), r1.data());
      k.irlsSample(img.data(), w, i1.data(), xa, step, np, y, th, beta, ix2.data(), iy2.data(), r2.data());
      same(ix1, ix2, isa, "irlsSample ix", round);
      same(iy1, iy2, isa, "irlsSample iy", round);
      same(r1, r2, isa, "irlsSample r", round);
      std::vector<uint8_t> inside(m);
      for (uint8_t& v : inside) v = uint8_t(r.below(8) != 0);
      double cut = 0.0;  // cut-off inside the range of the residuals: some points beyond it
      for (double v : r1) cut = std::max(cut, v < 0 ? -v : v);
      cut = cut * (0.3 + 0.6 * r.uniform()) + 1e-3;
      std::vector<double> a0(56), a1(56), a2(56);
      for (size_t i = 0; i < 56; i++) a0[i] = a1[i] = a2[i] = r.uniform();
      c.irlsSums(ix1.data(), iy1.data(), r1.data(), inside.data(), xa, step, np, y, cut, a1.data());
      k.irlsSums(ix1.data(), iy1.data(), r1.data(), inside.data(), xa, step, np, y, cut, a2.data());
      same(a1, a2, isa, "irlsSums", round);
      // the C kernel against the plain sums, point by point with the points without weight skipped
      for (int j = 0; j < np; j++) {
        const double res = r1[size_t(j)];
        if (!inside[size_t(j)] || !((res < 0 ? -res : res) < cut)) continue;
        const int x = xa + j * step;
        const double t = res / cut, wq = (1 - t * t) * (1 - t * t);
        const double gx = ix1[size_t(j)], gy = iy1[size_t(j)];
        const double J[8] = {gx, gx * x, gx * y, gy, gy * x, gy * y, 1.0, res};
        for (int i = 0; i < 7; i++) {
          const double wj = J[i] * wq;
          for (int q = 0; q < 8; q++) a0[size_t(i * 8 + q)] += wj * J[q];
        }
      }
      same(a0, a1, isa, "irlsSums vs plain sums", round);
    }
    {  // scan: a line over a w x h image, with tie rows
      const int w = 8 + r.below(64), h = 8 + r.below(300);
      std::vector<int> offs(static_cast<size_t>(h));
      std::vector<uint8_t> ties(static_cast<size_t>(h)), bT(size_t(w) * size_t(h));
      std::vector<double> pT(size_t(w) * size_t(h));
      const double slope = (r.uniform() - 0.5) * 0.35, yc = (h - 1) / 2.0;
      for (int y = 0; y < h; y++) {
        offs[size_t(y)] = int(slope * (y - yc) + (slope * (y - yc) >= 0 ? 0.5 : -0.5));
        ties[size_t(y)] = r.below(10) == 0;
      }
      for (size_t i = 0; i < bT.size(); i++) bT[i] = uint8_t(r.below(3) == 0), pT[i] = r.uniform();
      const LineRef line{offs.data(), ties.data(), r.below(w + 10) - 5, w, h, slope, yc, bT.data(), pT.data()};
      std::vector<Mark> s1(size_t(h) / 2 + 1), e1(size_t(h) / 2 + 1), s2(size_t(h) / 2 + 1), e2(size_t(h) / 2 + 1);
      LineRuns l1{s1.data(), e1.data(), 0, 0, 0, 0, 0, 0}, l2{s2.data(), e2.data(), 0, 0, 0, 0, 0, 0};
      c.scan(line, l1);
      k.scan(line, l2);
      const bool ok = l1.nstarts == l2.nstarts && l1.nends == l2.nends && l1.n == l2.n && l1.y0 == l2.y0 &&
                      std::memcmp(&l1.pmin, &l2.pmin, sizeof(double)) == 0 &&
                      std::memcmp(&l1.pmax, &l2.pmax, sizeof(double)) == 0 &&
                      std::memcmp(s1.data(), s2.data(), sizeof(Mark) * size_t(l1.nstarts)) == 0 &&
                      std::memcmp(e1.data(), e2.data(), sizeof(Mark) * size_t(l1.nends)) == 0;
      if (!ok) {
        failures++;
        std::printf("FAIL %s scan (round %d)\n", isa, round);
      }
      // scanLines: lines with their own offsets, ties, base and slope over the same image, against C scan; 1 to 9
      // lines (groups of four and a rest), some of them partly or wholly outside the image
      const int nl = 1 + r.below(9);
      std::vector<LineRef> lines(static_cast<size_t>(nl));
      std::vector<std::vector<int>> offsN(static_cast<size_t>(nl));
      std::vector<std::vector<uint8_t>> tiesN(static_cast<size_t>(nl)), lab(static_cast<size_t>(nl));
      std::vector<std::vector<double>> prob(static_cast<size_t>(nl));
      std::vector<std::vector<Mark>> m1(size_t(nl) * 2), mN(size_t(nl) * 2);
      std::vector<LineRuns> r1(static_cast<size_t>(nl)), rN(static_cast<size_t>(nl));
      for (size_t j = 0; j < size_t(nl); j++) {
        const double sl = (r.uniform() - 0.5) * 0.35;
        const bool anyTie = r.below(3) == 0;
        offsN[j].resize(size_t(h));
        tiesN[j].resize(size_t(h));
        for (int y = 0; y < h; y++) {
          offsN[j][size_t(y)] = int(sl * (y - yc) + (sl * (y - yc) >= 0 ? 0.5 : -0.5));
          tiesN[j][size_t(y)] = anyTie && r.below(10) == 0;
        }
        lines[j] = {offsN[j].data(), tiesN[j].data(), r.below(w + 60) - 30, w, h, sl, yc, bT.data(), pT.data()};
        for (size_t e = 0; e < 2; e++) {
          m1[2 * j + e].assign(size_t(h) / 2 + 1, Mark{-1, -1, -1.0});
          mN[2 * j + e].assign(size_t(h) / 2 + 1, Mark{-2, -2, -2.0});
        }
        lab[j].resize(size_t(h) + 8);
        prob[j].resize(size_t(h) + 1);
        r1[j] = {m1[2 * j].data(), m1[2 * j + 1].data(), 0, 0, 0, 0, 0, 0, nullptr, nullptr};
        rN[j] = {mN[2 * j].data(), mN[2 * j + 1].data(), 0, 0, 0, 0, 0, 0, lab[j].data(), prob[j].data()};
        c.scan(lines[j], r1[j]);
      }
      k.scanLines(lines.data(), rN.data(), nl);
      for (size_t j = 0; j < size_t(nl); j++) {
        const LineRuns &a1 = r1[j], &aN = rN[j];
        const bool okN = a1.nstarts == aN.nstarts && a1.nends == aN.nends && a1.n == aN.n && a1.y0 == aN.y0 &&
                         std::memcmp(&a1.pmin, &aN.pmin, sizeof(double)) == 0 &&
                         std::memcmp(&a1.pmax, &aN.pmax, sizeof(double)) == 0 &&
                         std::memcmp(a1.starts, aN.starts, sizeof(Mark) * size_t(a1.nstarts)) == 0 &&
                         std::memcmp(a1.ends, aN.ends, sizeof(Mark) * size_t(a1.nends)) == 0;
        if (!okN) {
          failures++;
          std::printf("FAIL %s scanLines line %d of %d (round %d)\n", isa, int(j), nl, round);
        }
      }
    }
  }
}

}  // namespace

int main() {
  const KernelTable* c = nullptr;
  Isa isa;
  selectKernels(0, &c, &isa);
  int tested = 0;
  for (int opt = 1; opt <= 5; opt++) {
    const KernelTable* k = nullptr;
    if (!selectKernels(opt, &k, &isa)) continue;
    run(*c, *k, isaName(isa));
    std::printf("%s: checked\n", isaName(isa));
    tested++;
  }
  std::printf("tiers %d, failures %d\n", tested, failures);
  return failures ? 1 : 0;
}
