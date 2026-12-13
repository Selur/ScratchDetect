// SPDX-License-Identifier: GPL-3.0-only
// The scene motion of every pair of consecutive raw grey frames as text, for comparing platforms, instruction sets
// and versions: motion_dump <grey.raw> <w> <h> <bits 8..16> <opt>
// One line per pair: the six affine parameters as their 64-bit patterns in hex.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "core/kernels.hpp"
#include "core/motion.hpp"

using namespace sd;

int main(int argc, char** argv) {
  if (argc != 6) return 2;
  const int w = std::atoi(argv[2]), h = std::atoi(argv[3]), bits = std::atoi(argv[4]);
  const KernelTable* kt = nullptr;
  Isa isa;
  if (!selectKernels(std::atoi(argv[5]), &kt, &isa)) return 3;
  const int bytes = bits > 8 ? 2 : 1;
  std::FILE* fp = std::fopen(argv[1], "rb");
  if (!fp) return 2;
  std::vector<uint8_t> buf(size_t(w) * size_t(h) * size_t(bytes));
  std::vector<double> grey(size_t(w) * size_t(h));
  const double scale = 1.0 / double(1 << (bits - 8));  // to 8-bit grey levels
  MotionPyramid prev, next;
  for (int n = 0; std::fread(buf.data(), 1, buf.size(), fp) == buf.size(); n++) {
    for (size_t i = 0; i < grey.size(); i++) {
      uint16_t v = buf[i * size_t(bytes)];
      if (bytes == 2) v = uint16_t(v | (buf[i * 2 + 1] << 8));
      grey[i] = double(v);
    }
    motionPyramid(grey.data(), w, h, scale, *kt, next);
    if (n > 0) {
      const Affine a = estimateMotion(prev, next, *kt);
      for (int i = 0; i < 6; i++) {
        unsigned long long u;
        std::memcpy(&u, &a[size_t(i)], sizeof u);
        std::printf("%016llx%c", u, i == 5 ? '\n' : ' ');
      }
    }
    std::swap(prev, next);
  }
  std::fclose(fp);
  return 0;
}
