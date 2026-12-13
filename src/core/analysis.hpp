// SPDX-License-Identifier: GPL-3.0-only
// Per-clip analysis: spatial detection of every frame, scene motion and scene cuts between consecutive frames, and
// the temporal decision in a window around each frame. Results per frame and per frame pair are cached (they depend
// only on the source frames), so a frame is analysed once however many windows contain it.
#pragma once

#include <array>
#include <cstdint>
#include <deque>
#include <functional>
#include <future>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/frame.hpp"
#include "core/kernels.hpp"
#include "core/motion.hpp"
#include "core/scenecut.hpp"
#include "core/temporal.hpp"
#include "params.hpp"

namespace sd {

// Access to the source frames of one request. Thread-confined: one instance per getFrame call.
class FrameSource {
 public:
  virtual ~FrameSource() = default;
  virtual ConstPlanes planes(int t) = 0;
  // Scene change before frame t from frame properties (_SceneChangePrev of t, _SceneChangeNext of t-1):
  // 1 = cut, 0 = no cut, -1 = no property.
  virtual int sceneChange(int t) = 0;
};

class Analysis {
 public:
  // Cache entries held for one request: present when its frames were requested, so they cannot be evicted before
  // the request is processed.
  struct Pin {
    std::unordered_map<int, std::shared_future<Segments>> segs;
    std::unordered_map<int, std::shared_future<Affine>> motion;
    std::unordered_map<int, std::shared_future<bool>> cut;
  };

  Analysis(const Params& p, const Format& f, int numFrames);

  // Source frames a request for frame n may need (inclusive).
  std::pair<int, int> requestRange(int n) const;

  // Frames to fetch for frame n: n itself and the frames of every result in requestRange(n) that is not cached;
  // the cached ones are pinned.
  std::vector<int> prepare(int n, Pin& pin);

  // Segments of frame n, with the temporal rejection flags. With a pin, src only needs the frames prepare returned.
  Segments process(int n, FrameSource& src, const Pin* pin = nullptr);

 private:
  // Results by frame; an entry exists from the moment one thread starts computing it, other threads wait for it.
  template <typename V>
  struct Cache {
    std::unordered_map<int, std::shared_future<V>> map;
    std::deque<int> order;
  };

  // Grey images of one request, in a few slots of this thread that are reused from request to request (a fresh
  // 1080p image is 16 MB of new pages, and page faults do not scale over threads); an image whose slot was taken
  // is converted again. A reference stays valid until the next get. Slots name their request: a request nested on
  // the same thread (an upstream instance that AviSynth+ runs while this one fetches a frame) takes slots but never
  // hands out another request's image.
  class Greys {
   public:
    Greys();
    const std::vector<double>& get(int t, const Format& f, FrameSource& src);

   private:
    struct Slot {
      uint64_t owner = 0;  // request; 0: none
      int t = -1;
      uint64_t used = 0;
      std::vector<double> v;
    };
    struct Thread {
      std::array<Slot, 3> slots;
      uint64_t clock = 0, requests = 0;
    };
    static Thread& thread();
    Thread& th_;
    uint64_t id_;
  };
  const std::vector<double>& grey(int t, FrameSource& src, Greys& local);
  // Factor from grey values to 8-bit grey levels (motion and edge maps scale the rows as they read them).
  double byteScale() const;
  void pyramidOf(int t, FrameSource& src, Greys& local, MotionPyramid& out);
  void edgesOf(int t, FrameSource& src, Greys& local, EdgeMaps& out);
  // Without wait, a result another thread is still computing gives nullopt instead of blocking.
  std::optional<Segments> segmentsOf(int t, FrameSource& src, Greys& local, const Pin* pin, bool wait);
  // Motion t -> t+1. A thread that computes it goes on with the following pairs up to last (at most kChain more)
  // while no other thread has taken them: each pyramid then serves the pairs before and after its frame.
  std::optional<Affine> motionOf(int t, FrameSource& src, Greys& local, const Pin* pin, bool wait, int last);
  // prev: pyramid of frame u, replaced by that of the last frame the chain reached.
  void chainMotion(int u, int last, MotionPyramid& prev, FrameSource& src, Greys& local, const Pin* pin);
  static constexpr int kChain = 3;
  // Cut between t-1 and t; chained to the following pairs up to last like motionOf (edge maps once per frame).
  std::optional<bool> cutBefore(int t, FrameSource& src, Greys& local, const Pin* pin, bool wait, int last);
  void chainCuts(int u, int last, EdgeMaps& prev, FrameSource& src, Greys& local, const Pin* pin);

  // Window of frame n in a shot s0..s1 (2R+1 frames inside the shot, shifted at its borders).
  Window windowOf(int n, int s0, int s1, bool startCut, bool endCut) const;
  // Frames the window of n can cover, from the cuts known so far inside a..b (cut[t - a]: cut between t-1 and t,
  // -1 = not known): the window itself where they settle it.
  std::pair<int, int> reach(int n, int a, int b, const std::vector<int8_t>& cut) const;

  // Adds the entry of a result being computed; the oldest entries beyond capacity_ are dropped. Under mutex_.
  template <typename V>
  void insert(Cache<V>& c, int key, std::shared_future<V> f);

  template <typename V>
  std::optional<V> cached(Cache<V>& c, const std::unordered_map<int, std::shared_future<V>>* pinned, int key,
                          bool wait, const std::function<V()>& compute);

  Params p_;
  Format f_;
  const KernelTable* k_ = nullptr;
  int frames_;
  size_t capacity_;
  std::mutex mutex_;
  Cache<Segments> segs_;
  Cache<Affine> motion_;  // t -> t+1
  Cache<bool> cut_;       // cut between t-1 and t
};

}  // namespace sd
