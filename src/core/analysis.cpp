// SPDX-License-Identifier: GPL-3.0-only
#include "core/analysis.hpp"

#include <algorithm>
#include <stdexcept>
#include <chrono>
#include <cstdint>

#include "core/consensus.hpp"
#include "core/prof.hpp"
#include "core/scenecut.hpp"
#include "core/spatial.hpp"
#include "core/temporal.hpp"

namespace sd {

namespace {


// Pyramids and edge maps this thread no longer needs, kept so that the next frames reuse their storage (fresh
// blocks of several MB fault on every page). At most two each: a thread holds two at a time.
template <typename T>
std::vector<T>& spares() {
  thread_local std::vector<T> s;
  return s;
}

template <typename T>
T takeSpare() {
  std::vector<T>& s = spares<T>();
  if (s.empty()) return T{};
  T v = std::move(s.back());
  s.pop_back();
  return v;
}

template <typename T>
void giveSpare(T&& v) {
  std::vector<T>& s = spares<T>();
  if (s.size() < 2) s.push_back(std::move(v));
}

}  // namespace

Analysis::Analysis(const Params& p, const Format& f, int numFrames) : p_(p), f_(f), frames_(numFrames) {
  Isa isa;
  if (!selectKernels(p.opt, &k_, &isa)) throw std::runtime_error(optError(p.opt));
  // Results are small (a few KB per frame); keep several windows' worth for out-of-order and parallel requests.
  capacity_ = size_t(8 * (4 * p.tradius + 1) + 64);
}

std::pair<int, int> Analysis::requestRange(int n) const {
  // The window is shifted to stay inside the shot, so it can reach 2R frames on either side.
  const int r = 2 * p_.tradius;
  return {std::max(0, n - r), std::min(frames_ - 1, n + r)};
}

std::vector<int> Analysis::prepare(int n, Pin& pin) {
  if (p_.tradius == 0) return {n};
  const auto [a, b] = requestRange(n);
  std::vector<uint8_t> need(size_t(b - a + 1), 0);
  need[size_t(n - a)] = 1;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    for (int t = a; t <= b; t++) {
      const size_t i = size_t(t - a);
      if (auto it = segs_.map.find(t); it != segs_.map.end()) {
        pin.segs.emplace(t, it->second);
      } else {
        need[i] = 1;
      }
      if (t < b) {
        if (auto it = motion_.map.find(t); it != motion_.map.end()) {
          pin.motion.emplace(t, it->second);
        } else {
          need[i] = need[i + 1] = 1;
        }
      }
      if (t > a) {
        if (auto it = cut_.map.find(t); it != cut_.map.end()) {
          pin.cut.emplace(t, it->second);
        } else {
          need[i - 1] = need[i] = 1;
        }
      }
    }
  }
  if (p_.consensus > 0) {
    // The consensus test reads every frame of the window, unless frame n is known to have no segments. The window
    // follows from the scene cuts; where those are not known yet, every frame it can reach is requested.
    auto ready = [](const auto& map, int t) {
      const auto it = map.find(t);
      return it != map.end() && it->second.wait_for(std::chrono::seconds(0)) == std::future_status::ready ? &it->second
                                                                                                           : nullptr;
    };
    bool none = false;
    std::vector<int8_t> cut(size_t(b - a + 1), -1);  // -1: not known
    try {
      if (const auto* s = ready(pin.segs, n)) none = s->get().empty();
      for (int t = a + 1; t <= b && !none; t++)
        if (const auto* c = ready(pin.cut, t)) cut[size_t(t - a)] = c->get();
    } catch (...) {
      // A failed result: the request that needs it reports the error.
    }
    if (!none) {
      const auto [lo, hi] = reach(n, a, b, cut);
      for (int t = lo; t <= hi; t++) need[size_t(t - a)] = 1;
    }
  }
  std::vector<int> frames;
  for (int t = a; t <= b; t++)
    if (need[size_t(t - a)]) frames.push_back(t);
  return frames;
}

Window Analysis::windowOf(int n, int s0, int s1, bool startCut, bool endCut) const {
  const int R = p_.tradius;
  Window win;
  win.ref = n;
  win.lo = std::max(s0, std::min(n - R, s1 - 2 * R));
  win.hi = std::min(s1, std::max(n + R, s0 + 2 * R));
  win.wholeShot = startCut && endCut && win.lo == s0 && win.hi == s1;
  return win;
}

std::pair<int, int> Analysis::reach(int n, int a, int b, const std::vector<int8_t>& cut) const {
  const int R = p_.tradius;
  // First frame of the shot, or how far down no cut is known for sure.
  int s0 = a, s1 = b, down = n, up = n;
  bool lower = true, upper = true;  // the shot border on that side is known
  for (int t = n; t > a; t--) {
    const int c = cut[size_t(t - a)];
    if (c == 1) s0 = t;
    if (c < 0) lower = false;
    if (c != 0) break;
    down = t - 1;
  }
  for (int t = n + 1; t <= b; t++) {
    const int c = cut[size_t(t - a)];
    if (c == 1) s1 = t - 1;
    if (c < 0) upper = false;
    if (c != 0) break;
    up = t;
  }
  if (lower && upper) {
    const Window win = windowOf(n, s0, s1, false, false);
    return {win.lo, win.hi};
  }
  // No cut within R frames on either side: the window is n - R .. n + R wherever the shot ends.
  if (down <= n - R && up >= n + R) return {n - R, n + R};
  // One border known: the window starts at or after min(n - R, s1 - 2R) and ends at or before max(n + R, s0 + 2R).
  const int lo = lower ? s0 : (upper ? std::max(a, std::min(n - R, s1 - 2 * R)) : a);
  const int hi = upper ? s1 : (lower ? std::min(b, std::max(n + R, s0 + 2 * R)) : b);
  return {lo, hi};
}

template <typename V>
void Analysis::insert(Cache<V>& c, int key, std::shared_future<V> f) {
  c.map.emplace(key, std::move(f));
  c.order.push_back(key);
  while (c.order.size() > capacity_) {
    c.map.erase(c.order.front());  // waiting threads keep their own copy of the future
    c.order.pop_front();
  }
}

template <typename V>
std::optional<V> Analysis::cached(Cache<V>& c, const std::unordered_map<int, std::shared_future<V>>* pinned, int key,
                                  bool wait, const std::function<V()>& compute) {
  auto take = [wait](const std::shared_future<V>& f) -> std::optional<V> {
    if (!wait && f.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return std::nullopt;
    SD_PROF(kProfWait);
    return f.get();
  };
  if (pinned) {
    const auto it = pinned->find(key);
    if (it != pinned->end()) return take(it->second);
  }
  std::promise<V> promise;
  std::unique_lock<std::mutex> lock(mutex_);
  const auto it = c.map.find(key);
  if (it != c.map.end()) {
    const std::shared_future<V> f = it->second;
    lock.unlock();  // wait for the computing thread without holding the lock
    return take(f);
  }
  insert(c, key, promise.get_future().share());
  lock.unlock();
  try {
    SD_PROF(kProfCompute);
    V v = compute();
    promise.set_value(v);
    return v;
  } catch (...) {
    promise.set_exception(std::current_exception());
    throw;
  }
}

Analysis::Greys::Thread& Analysis::Greys::thread() {
  thread_local Thread th;
  return th;
}

Analysis::Greys::Greys() : th_(thread()), id_(++th_.requests) {}

const std::vector<double>& Analysis::Greys::get(int t, const Format& f, FrameSource& src) {
  for (Slot& s : th_.slots)
    if (s.owner == id_ && s.t == t) {
      s.used = ++th_.clock;
      return s.v;
    }
  // Fetch first: a nested request may run here and use the slots.
  const ConstPlanes planes = src.planes(t);
  Slot* lru = &th_.slots[0];
  for (Slot& s : th_.slots)
    if (s.used < lru->used) lru = &s;
  lru->owner = 0;  // until converted
  greyImage(f, planes, lru->v);
  lru->owner = id_;
  lru->t = t;
  lru->used = ++th_.clock;
  return lru->v;
}

const std::vector<double>& Analysis::grey(int t, FrameSource& src, Greys& local) { return local.get(t, f_, src); }

double Analysis::byteScale() const {
  return f_.fp ? 255.0 : 1.0 / double(1 << (f_.bits - 8));  // to 8-bit grey levels, as in spatialSegments
}

void Analysis::pyramidOf(int t, FrameSource& src, Greys& local, MotionPyramid& out) {
  motionPyramid(grey(t, src, local).data(), f_.width, f_.height, byteScale(), *k_, out);
}

void Analysis::edgesOf(int t, FrameSource& src, Greys& local, EdgeMaps& out) {
  edgeMaps(grey(t, src, local).data(), f_.width, f_.height, byteScale(), *k_, out);
}

std::optional<Segments> Analysis::segmentsOf(int t, FrameSource& src, Greys& local, const Pin* pin, bool wait) {
  return cached<Segments>(segs_, pin ? &pin->segs : nullptr, t, wait, [&] { return spatialSegments(grey(t, src, local), f_, p_, *k_); });
}

std::optional<Affine> Analysis::motionOf(int t, FrameSource& src, Greys& local, const Pin* pin, bool wait,
                                         int last) {
  MotionPyramid next;  // pyramid of frame t + 1 if this call computed the pair
  bool computed = false;
  const std::optional<Affine> m = cached<Affine>(motion_, pin ? &pin->motion : nullptr, t, wait, [&] {
    computed = true;
    MotionPyramid p = takeSpare<MotionPyramid>();
    next = takeSpare<MotionPyramid>();
    pyramidOf(t, src, local, p);
    pyramidOf(t + 1, src, local, next);
    const Affine a = estimateMotion(p, next, *k_);
    giveSpare(std::move(p));
    return a;
  });
  // After the result is published: threads waiting for pair t need not wait for the following ones.
  if (computed) {
    chainMotion(t + 1, std::min(last, t + kChain), next, src, local, pin);
    giveSpare(std::move(next));
  }
  return m;
}

void Analysis::chainMotion(int u, int last, MotionPyramid& prev, FrameSource& src, Greys& local, const Pin* pin) {
  for (; u <= last; u++) {
    // A pinned pair was cached when the frames were requested: its frames may not have been fetched.
    if (pin && pin->motion.count(u)) return;
    std::promise<Affine> promise;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (motion_.map.count(u)) return;  // cached or taken by another thread
      insert(motion_, u, promise.get_future().share());
    }
    SD_PROF(kProfCompute);
    try {
      MotionPyramid next = takeSpare<MotionPyramid>();
      pyramidOf(u + 1, src, local, next);
      promise.set_value(estimateMotion(prev, next, *k_));
      std::swap(prev, next);
      giveSpare(std::move(next));
    } catch (...) {
      promise.set_exception(std::current_exception());  // reaches the requests that need this pair
      return;
    }
  }
}

std::optional<bool> Analysis::cutBefore(int t, FrameSource& src, Greys& local, const Pin* pin, bool wait,
                                        int last) {
  EdgeMaps next;  // edge maps of frame t if this call measured the pair
  bool measured = false;
  const std::optional<bool> c = cached<bool>(cut_, pin ? &pin->cut : nullptr, t, wait, [&] {
    const int prop = src.sceneChange(t);
    if (prop >= 0) return prop == 1;
    measured = true;
    EdgeMaps m = takeSpare<EdgeMaps>();
    next = takeSpare<EdgeMaps>();
    edgesOf(t - 1, src, local, m);
    edgesOf(t, src, local, next);
    const bool cut = edgeChangeRatio(m, next) >= p_.ecr;
    giveSpare(std::move(m));
    return cut;
  });
  if (measured) {
    chainCuts(t + 1, std::min(last, t + kChain), next, src, local, pin);
    giveSpare(std::move(next));
  }
  return c;
}

void Analysis::chainCuts(int u, int last, EdgeMaps& prev, FrameSource& src, Greys& local, const Pin* pin) {
  for (; u <= last; u++) {
    if (pin && pin->cut.count(u)) return;  // see chainMotion
    std::promise<bool> promise;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (cut_.map.count(u)) return;
      insert(cut_, u, promise.get_future().share());
    }
    SD_PROF(kProfCompute);
    try {
      const int prop = src.sceneChange(u);
      if (prop >= 0) {  // no edge maps of frame u: the chain ends here
        promise.set_value(prop == 1);
        return;
      }
      EdgeMaps next = takeSpare<EdgeMaps>();
      edgesOf(u, src, local, next);
      promise.set_value(edgeChangeRatio(prev, next) >= p_.ecr);
      std::swap(prev, next);
      giveSpare(std::move(next));
    } catch (...) {
      promise.set_exception(std::current_exception());
      return;
    }
  }
}

Segments Analysis::process(int n, FrameSource& src, const Pin* pin) {
  Greys local;
  if (p_.tradius == 0) return spatialSegments(grey(n, src, local), f_, p_, *k_);

  // Results are computed from n outward, so that parallel requests for neighbouring frames start on different
  // frames; a result another thread is computing is skipped first and waited for only after all free work is done.
  auto outward = [n](int lo, int hi) {
    std::vector<int> order;
    for (int d = 0; n - d >= lo || n + d <= hi; d++) {
      if (n + d <= hi && n + d >= lo) order.push_back(n + d);
      if (d && n - d >= lo && n - d <= hi) order.push_back(n - d);
    }
    return order;
  };

  // Shot of n inside the reachable range [a, b]: scene cuts between all its frames.
  const auto [a, b] = requestRange(n);
  std::vector<uint8_t> cut(size_t(b - a + 1), 0);  // cut[t - a]: cut between t-1 and t
  {
    std::vector<int> later;
    for (int t : outward(a + 1, b)) {
      const std::optional<bool> c = cutBefore(t, src, local, pin, false, b);
      if (c) {
        cut[size_t(t - a)] = *c;
      } else {
        later.push_back(t);
      }
    }
    for (int t : later) cut[size_t(t - a)] = *cutBefore(t, src, local, pin, true, b);
  }
  int s0 = a, s1 = b;
  bool startCut = false, endCut = false;
  for (int t = n; t > a; t--)
    if (cut[size_t(t - a)]) {
      s0 = t;
      startCut = true;
      break;
    }
  for (int t = n + 1; t <= b; t++)
    if (cut[size_t(t - a)]) {
      s1 = t - 1;
      endCut = true;
      break;
    }

  // 2R+1 frames inside the shot, shifted at its borders.
  const Window win = windowOf(n, s0, s1, startCut, endCut);

  std::vector<Segments> segs(size_t(win.hi - win.lo + 1));
  std::vector<Affine> motions(size_t(win.hi - win.lo));
  {
    std::vector<int> segsLater, motionsLater;
    for (int t : outward(win.lo, win.hi)) {
      if (auto s = segmentsOf(t, src, local, pin, false)) {
        segs[size_t(t - win.lo)] = std::move(*s);
      } else {
        segsLater.push_back(t);
      }
      if (t == win.hi) continue;
      if (auto m = motionOf(t, src, local, pin, false, b - 1)) {
        motions[size_t(t - win.lo)] = *m;
      } else {
        motionsLater.push_back(t);
      }
    }
    for (int t : segsLater) segs[size_t(t - win.lo)] = *segmentsOf(t, src, local, pin, true);
    for (int t : motionsLater) motions[size_t(t - win.lo)] = *motionOf(t, src, local, pin, true, b - 1);
  }
  std::vector<const Segments*> ptrs;
  for (const Segments& s : segs) ptrs.push_back(&s);

  Segments out = segs[size_t(n - win.lo)];
  std::vector<bool> rej = temporalReject(ptrs, motions, f_.width, win, p_, *k_);
  if (p_.support > 0) supportReject(ptrs, win, p_, rej);
  for (size_t i = 0; i < out.size(); i++) out[i].rejected = rej[i];
  if (p_.consensus > 0) {
    Consensus c(f_, out, src.planes(n));
    if (!c.empty()) {
      for (int t = win.lo; t <= win.hi; t++)
        if (t != n) c.add(src.planes(t), toReference(motions, win.lo, n, t));
      c.reject(p_.consensus, out);
    }
  }
  return out;
}

}  // namespace sd
