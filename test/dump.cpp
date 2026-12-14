// SPDX-License-Identifier: GPL-3.0-only
// Every result of the analysis (spatial and temporal) of raw grey frames as text, for comparing platforms and
// instruction sets: dump <grey.raw> <w> <h> <bits 8..16> <tradius> <opt> [consensus] [polarity] [support] [sradius]
// 8-bit samples are one byte, more bits two bytes (little endian). One line per frame: frame, kept, rejected, then
// x0 y0 x1 y1 log10NFA width rejected for every segment (doubles as their 64-bit patterns in hex: the same
// text on every platform).
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "core/analysis.hpp"

using namespace sd;

namespace {

unsigned long long bits(double v) {
  unsigned long long u;
  std::memcpy(&u, &v, sizeof u);
  return u;
}

class RawSource : public FrameSource {
 public:
  RawSource(const std::vector<std::vector<uint8_t>>& f, int stride) : f_(f), stride_(stride) {}
  ConstPlanes planes(int t) override {
    ConstPlanes p;
    p.ptr[0] = f_[size_t(t)].data();
    p.stride[0] = stride_;
    return p;
  }
  int sceneChange(int) override { return -1; }

 private:
  const std::vector<std::vector<uint8_t>>& f_;
  int stride_;
};

}  // namespace

int main(int argc, char** argv) {
  if (argc < 7 || argc > 11) return 2;
  Format f;
  f.width = std::atoi(argv[2]);
  f.height = std::atoi(argv[3]);
  f.bits = std::atoi(argv[4]);
  Params p;
  p.tradius = std::atoi(argv[5]);
  p.opt = std::atoi(argv[6]);
  if (argc > 7) p.consensus = std::atof(argv[7]);
  if (argc > 8) p.polarity = std::atoi(argv[8]);
  if (argc > 9) p.support = std::atoi(argv[9]);
  if (argc > 10) p.sradius = std::atoi(argv[10]);
  const int bytes = f.bits > 8 ? 2 : 1;
  std::FILE* fp = std::fopen(argv[1], "rb");
  if (!fp) return 2;
  std::vector<std::vector<uint8_t>> frames;
  std::vector<uint8_t> buf(size_t(f.width) * size_t(f.height) * size_t(bytes));
  while (std::fread(buf.data(), 1, buf.size(), fp) == buf.size()) frames.push_back(buf);
  std::fclose(fp);
  try {
    Analysis a(p, f, int(frames.size()));
    RawSource src(frames, f.width * bytes);
    for (int n = 0; n < int(frames.size()); n++) {
      const Segments s = a.process(n, src);
      int rej = 0;
      for (const Segment& g : s) rej += g.rejected;
      std::printf("%d %d %d", n, int(s.size()) - rej, rej);
      for (const Segment& g : s)
        std::printf(" %016llx %016llx %016llx %016llx %016llx %016llx %d", bits(g.x0), bits(g.y0), bits(g.x1),
                    bits(g.y1), bits(g.lognfa), bits(g.width), int(g.rejected));
      std::printf("\n");
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 3;
  }
  return 0;
}
