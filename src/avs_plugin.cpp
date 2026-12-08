// SPDX-License-Identifier: GPL-3.0-only
// AviSynth+ interface: ScratchDetect. Planar Y, YUV(A) and RGB(A), 8-16 bit integer and 32 bit float.
// Needs frame properties (interface version 9). Alpha is passed through.
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>

#include "avisynth.h"
#include "core/detector.hpp"
#include "core/render.hpp"
#include "params.hpp"
#include "props.hpp"
#include "version.hpp"

using namespace sd;

namespace {

const char* const kSignature =
    "c[mode]i[tradius]i[eps]f[smed]f[savg]f[kappa]f[box]i[maxangle]f[minlen]f[exclusion]i[mthresh]f[tmaxangle]f"
    "[scenecut]i[ecr]f[maskpad]i[opt]i";

class ScratchDetectAvs : public GenericVideoFilter {
 public:
  ScratchDetectAvs(PClip child, const Params& p, IScriptEnvironment* env) : GenericVideoFilter(child), p_(p) {
    (void)env;
    f_.family = vi.IsY() ? Family::Gray : (vi.IsRGB() ? Family::RGB : Family::YUV);
    f_.bits = vi.BitsPerComponent();
    f_.fp = f_.bits == 32;
    f_.width = vi.width;
    f_.height = vi.height;
    f_.planes = f_.family == Family::Gray ? 1 : 3;
    if (f_.family == Family::YUV) {
      f_.ssw = vi.GetPlaneWidthSubsampling(PLANAR_U);
      f_.ssh = vi.GetPlaneHeightSubsampling(PLANAR_U);
    }
    static const int yuv[3] = {PLANAR_Y, PLANAR_U, PLANAR_V};
    static const int rgb[3] = {PLANAR_R, PLANAR_G, PLANAR_B};
    for (int i = 0; i < 3; i++) planes_[i] = f_.family == Family::RGB ? rgb[i] : yuv[i];
    detector_ = std::make_unique<Detector>(p_, f_);
  }

  PVideoFrame __stdcall GetFrame(int n, IScriptEnvironment* env) override {
    PVideoFrame src = child->GetFrame(n, env);
    ConstPlanes in;
    for (int i = 0; i < f_.planes; i++) {
      in.ptr[i] = src->GetReadPtr(planes_[i]);
      in.stride[i] = src->GetPitch(planes_[i]);
    }
    const Segments segs = detector_->spatial(in);

    PVideoFrame dst;
    if (p_.mode == 0) {
      dst = env->NewVideoFrameP(vi, &src);
      if (vi.IsYUVA() || vi.IsPlanarRGBA())
        env->BitBlt(dst->GetWritePtr(PLANAR_A), dst->GetPitch(PLANAR_A), src->GetReadPtr(PLANAR_A),
                    src->GetPitch(PLANAR_A), src->GetRowSize(PLANAR_A), src->GetHeight(PLANAR_A));
    } else {
      dst = src;
      if (p_.mode == 1) {
        env->MakeWritable(&dst);
      } else {
        env->MakePropertyWritable(&dst);
      }
    }
    if (p_.mode != 2) {
      Planes out;
      for (int i = 0; i < f_.planes; i++) {
        out.ptr[i] = dst->GetWritePtr(planes_[i]);
        out.stride[i] = dst->GetPitch(planes_[i]);
      }
      if (p_.mode == 0) {
        renderMask(f_, segs, p_.maskpad, out);
      } else {
        renderMark(f_, segs, out);
      }
    }

    const PropValues v = propValues(segs);
    AVSMap* props = env->getFramePropsRW(dst);
    env->propSetInt(props, kPropCount, v.count, PROPAPPENDMODE_REPLACE);
    env->propSetInt(props, kPropRejected, v.rejected, PROPAPPENDMODE_REPLACE);
    env->propSetFloat(props, kPropCoverage, coverage(f_, segs, p_.maskpad), PROPAPPENDMODE_REPLACE);
    env->propDeleteKey(props, kPropSegments);
    if (!v.segments.empty())
      env->propSetFloatArray(props, kPropSegments, v.segments.data(), int(v.segments.size()));
    return dst;
  }

  int __stdcall SetCacheHints(int cachehints, int frame_range) override {
    (void)frame_range;
    return cachehints == CACHE_GET_MTMODE ? MT_NICE_FILTER : 0;
  }

 private:
  Params p_;
  Format f_;
  int planes_[3] = {PLANAR_Y, PLANAR_U, PLANAR_V};
  std::unique_ptr<Detector> detector_;
};

// Named access to the positional AVSValue array, indexed by the signature.
class AvsArgs : public Args {
 public:
  explicit AvsArgs(const AVSValue& a) : a_(a) {}
  bool has(const char* name) const override {
    const int k = index(name);
    return k >= 0 && a_[k].Defined();
  }
  int i(const char* name, int def) const override { return has(name) ? a_[index(name)].AsInt() : def; }
  double f(const char* name, double def) const override { return has(name) ? a_[index(name)].AsFloat() : def; }

 private:
  static int index(const char* name) {
    int k = 0;
    for (const char* c = kSignature; *c; k++) {
      if (*c == '[') {
        const char* e = std::strchr(c, ']');
        if (size_t(e - c - 1) == std::strlen(name) && std::strncmp(c + 1, name, size_t(e - c - 1)) == 0) return k;
        c = e + 2;
        if (*c == '*' || *c == '+') c++;
      } else {
        c++;
        if (*c == '*' || *c == '+') c++;
      }
    }
    return -1;
  }
  const AVSValue& a_;
};

AVSValue __cdecl Create(AVSValue a, void*, IScriptEnvironment* env) {
  try {
    env->CheckVersion(9);
  } catch (const AvisynthError&) {
    env->ThrowError("ScratchDetect: AviSynth+ 3.7.3 or later is required (frame properties).");
  }
  PClip child = a[0].AsClip();
  const VideoInfo& vi = child->GetVideoInfo();
  if (!vi.IsPlanar()) env->ThrowError("ScratchDetect: clip must be in planar format.");
  const int bits = vi.BitsPerComponent();
  if (!((bits >= 8 && bits <= 16) || bits == 32))
    env->ThrowError("ScratchDetect: 8-16 bit integer or 32 bit float required.");
  Params p;
  try {
    p = buildParams(AvsArgs(a));
  } catch (const std::exception& e) {
    env->ThrowError("%s", e.what());
  }
  return new ScratchDetectAvs(child, p, env);
}

}  // namespace

#ifdef _WIN32
#define SD_AVS_EXPORT extern "C" __declspec(dllexport)
#else
#define SD_AVS_EXPORT extern "C" __attribute__((visibility("default")))
#endif

const AVS_Linkage* AVS_linkage = nullptr;

SD_AVS_EXPORT const char* __stdcall AvisynthPluginInit3(IScriptEnvironment* env, const AVS_Linkage* const vectors) {
  AVS_linkage = vectors;
  env->AddFunction("ScratchDetect", kSignature, Create, nullptr);
  return "ScratchDetect " SD_VERSION;
}
