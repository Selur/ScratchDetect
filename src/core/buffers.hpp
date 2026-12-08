// SPDX-License-Identifier: GPL-3.0-only
// Thread-local work buffers, reused from frame to frame. Large blocks freshly allocated for every frame cost a page
// fault per page on first touch, and those do not scale over threads. A buffer is resized, not cleared: callers
// overwrite every element they read, or clear it explicitly.
#pragma once

#include <vector>

namespace sd {

// One buffer per (element type, Tag) and thread; Tag is any unique type naming the use.
template <typename T, typename Tag>
std::vector<T>& buffer(size_t n) {
  thread_local std::vector<T> v;
  v.resize(n);
  return v;
}

}  // namespace sd
