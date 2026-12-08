// SPDX-License-Identifier: GPL-3.0-only
// Kernels for one instruction set: the flags of this file's library decide which (see meson.build).
#include "core/kernels_impl.hpp"

namespace sd {
const KernelTable& kernelsSSE41() { return table(); }
}  // namespace sd
