// SPDX-License-Identifier: GPL-3.0-only
// Edge change ratio of every consecutive pair of 8-bit grey frames: ecr_dump <grey.raw> <w> <h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "core/kernels.hpp"
#include "core/scenecut.hpp"

int main(int argc, char** argv) {
  if (argc != 4) return 2;
  const int w = std::atoi(argv[2]), h = std::atoi(argv[3]);
  std::FILE* f = std::fopen(argv[1], "rb");
  if (!f) return 2;
  const sd::KernelTable* k = nullptr;
  sd::Isa isa;
  sd::selectKernels(-1, &k, &isa);
  std::vector<uint8_t> buf(size_t(w) * h);
  std::vector<double> prev, cur(size_t(w) * h);
  while (std::fread(buf.data(), 1, buf.size(), f) == buf.size()) {
    for (size_t i = 0; i < buf.size(); i++) cur[i] = buf[i];
    if (!prev.empty()) std::printf("%.12f\n", sd::edgeChangeRatio(prev, cur, w, h, *k));
    prev = cur;
  }
  std::fclose(f);
  return 0;
}
