// SPDX-License-Identifier: GPL-3.0-only
// Box sums over row-major images via summed-area tables.
#pragma once

#include <algorithm>
#include <functional>
#include <utility>
#include <vector>

namespace sd {

// Summed-area table (h+1) x (w+1) of a w x h image: column sums first (top to bottom), then row sums (left to
// right). S = double, or an integer type for integer input whose total fits it (then every sum is exact).
//
// The rows are computed on demand in increasing order and kept in a ring of the last n rows instead of the whole
// table. row(r) is valid for r > (highest row requested so far) - n and stays valid until a row n or more beyond
// it is requested. ring and col are work storage (resized here). The input rows come from rowOf(y), asked for in
// increasing order (y = r - 1 when row r is computed), so they may come from a ring of their own.
template <typename T, typename S>
class IntegralRows {
 public:
  IntegralRows(std::function<const T*(int)> rowOf, int w, int n, std::vector<S>& ring, std::vector<S>& col)
      : rowOf_(std::move(rowOf)), w_(w), n_(n), W_(size_t(w) + 1), ring_(ring), col_(col) {
    ring_.resize(size_t(n) * W_);
    col_.assign(size_t(w), S(0));
  }
  const S* row(int r) {
    while (next_ <= r) produce();
    return &ring_[size_t(r % n_) * W_];
  }

 private:
  void produce() {
    S* o = &ring_[size_t(next_ % n_) * W_];
    if (next_ == 0) {
      std::fill(o, o + W_, S(0));  // row 0
    } else {
      const T* r = rowOf_(next_ - 1);
      o[0] = S(0);  // column 0
      S s = S(0);
      for (int x = 0; x < w_; x++) {
        col_[size_t(x)] += S(r[x]);
        s += col_[size_t(x)];
        o[x + 1] = s;
      }
    }
    next_++;
  }
  std::function<const T*(int)> rowOf_;
  int w_, n_;
  size_t W_;
  std::vector<S>& ring_;
  std::vector<S>& col_;
  int next_ = 0;
};

// Clipped box bounds [i + lo, i + hi) for every index i of a dimension of size n.
struct BoxBounds {
  std::vector<int> a, b;
  BoxBounds(int n, int lo, int hi) : a(size_t(n)), b(size_t(n)) {
    for (int i = 0; i < n; i++) {
      a[size_t(i)] = std::min(std::max(i + lo, 0), n);
      b[size_t(i)] = std::min(std::max(i + hi, 0), n);
    }
  }
};

}  // namespace sd
