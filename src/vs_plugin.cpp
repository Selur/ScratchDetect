// SPDX-License-Identifier: GPL-3.0-only
// VapourSynth (API 4) interface: scratchdetect.ScratchDetect. Gray, YUV and RGB, 8-16 bit integer and 32 bit float.
#include <memory>
#include <stdexcept>
#include <string>

#include "VSHelper4.h"
#include "VapourSynth4.h"
#include "core/detector.hpp"
#include "core/render.hpp"
#include "params.hpp"
#include "props.hpp"
#include "version.hpp"

using namespace sd;

namespace {

struct FilterData {
  VSNode* node = nullptr;
  Params p;
  Format f;
  std::unique_ptr<Detector> detector;
};

class VsArgs : public Args {
 public:
  VsArgs(const VSMap* in, const VSAPI* vsapi) : in_(in), vsapi_(vsapi) {}
  bool has(const char* name) const override { return vsapi_->mapNumElements(in_, name) > 0; }
  int i(const char* name, int def) const override {
    return has(name) ? int(vsapi_->mapGetInt(in_, name, 0, nullptr)) : def;
  }
  double f(const char* name, double def) const override {
    return has(name) ? vsapi_->mapGetFloat(in_, name, 0, nullptr) : def;
  }

 private:
  const VSMap* in_;
  const VSAPI* vsapi_;
};

const VSFrame* VS_CC getFrame(int n, int reason, void* instance, void**, VSFrameContext* ctx, VSCore* core,
                              const VSAPI* vsapi) {
  auto* d = static_cast<FilterData*>(instance);
  if (reason == arInitial) {
    vsapi->requestFrameFilter(n, d->node, ctx);
    return nullptr;
  }
  if (reason != arAllFramesReady) return nullptr;

  const VSFrame* src = vsapi->getFrameFilter(n, d->node, ctx);
  ConstPlanes in;
  for (int i = 0; i < d->f.planes; i++) {
    in.ptr[i] = vsapi->getReadPtr(src, i);
    in.stride[i] = vsapi->getStride(src, i);
  }
  const Segments segs = d->detector->spatial(in);

  VSFrame* dst;
  if (d->p.mode == 0) {
    dst = vsapi->newVideoFrame(vsapi->getVideoFrameFormat(src), d->f.width, d->f.height, src, core);
  } else {
    dst = vsapi->copyFrame(src, core);
  }
  if (d->p.mode != 2) {
    Planes out;
    for (int i = 0; i < d->f.planes; i++) {
      out.ptr[i] = vsapi->getWritePtr(dst, i);
      out.stride[i] = vsapi->getStride(dst, i);
    }
    if (d->p.mode == 0) {
      renderMask(d->f, segs, d->p.maskpad, out);
    } else {
      renderMark(d->f, segs, out);
    }
  }

  const PropValues v = propValues(segs);
  VSMap* props = vsapi->getFramePropertiesRW(dst);
  vsapi->mapSetInt(props, kPropCount, v.count, maReplace);
  vsapi->mapSetInt(props, kPropRejected, v.rejected, maReplace);
  vsapi->mapSetFloat(props, kPropCoverage, coverage(d->f, segs, d->p.maskpad), maReplace);
  vsapi->mapDeleteKey(props, kPropSegments);
  if (!v.segments.empty())
    vsapi->mapSetFloatArray(props, kPropSegments, v.segments.data(), int(v.segments.size()));
  vsapi->freeFrame(src);
  return dst;
}

void VS_CC freeFilter(void* instance, VSCore*, const VSAPI* vsapi) {
  auto* d = static_cast<FilterData*>(instance);
  vsapi->freeNode(d->node);
  delete d;
}

void VS_CC create(const VSMap* in, VSMap* out, void*, VSCore* core, const VSAPI* vsapi) {
  auto d = std::make_unique<FilterData>();
  d->node = vsapi->mapGetNode(in, "clip", 0, nullptr);
  auto fail = [&](const std::string& msg) {
    vsapi->mapSetError(out, (msg.rfind("ScratchDetect", 0) == 0 ? msg : "ScratchDetect: " + msg).c_str());
    vsapi->freeNode(d->node);
  };

  const VSVideoInfo* vi = vsapi->getVideoInfo(d->node);
  const VSVideoFormat& vf = vi->format;
  if (!vsh::isConstantVideoFormat(vi)) return fail("only constant format input is supported.");
  const bool int_ok = vf.sampleType == stInteger && vf.bitsPerSample >= 8 && vf.bitsPerSample <= 16;
  const bool float_ok = vf.sampleType == stFloat && vf.bitsPerSample == 32;
  if (!int_ok && !float_ok) return fail("8-16 bit integer or 32 bit float samples required.");

  try {
    d->p = buildParams(VsArgs(in, vsapi));
    Format& f = d->f;
    f.family = vf.colorFamily == cfGray ? Family::Gray : (vf.colorFamily == cfRGB ? Family::RGB : Family::YUV);
    f.bits = vf.bitsPerSample;
    f.fp = vf.sampleType == stFloat;
    f.width = vi->width;
    f.height = vi->height;
    f.ssw = vf.subSamplingW;
    f.ssh = vf.subSamplingH;
    f.planes = vf.numPlanes;
    d->detector = std::make_unique<Detector>(d->p, f);
  } catch (const std::exception& ex) {
    return fail(ex.what());
  }

  VSFilterDependency deps[1] = {{d->node, rpStrictSpatial}};
  vsapi->createVideoFilter(out, "ScratchDetect", vi, getFrame, freeFilter, fmParallel, deps, 1, d.release(), core);
}

}  // namespace

VS_EXTERNAL_API(void) VapourSynthPluginInit2(VSPlugin* plugin, const VSPLUGINAPI* vspapi) {
  vspapi->configPlugin("io.github.selur.scratchdetect", "scratchdetect", "ScratchDetect " SD_VERSION,
                       VS_MAKE_VERSION(SD_VERSION_MAJOR, SD_VERSION_MINOR), VAPOURSYNTH_API_VERSION, 0, plugin);
  vspapi->registerFunction("ScratchDetect",
                           "clip:vnode;mode:int:opt;tradius:int:opt;eps:float:opt;smed:float:opt;savg:float:opt;"
                           "kappa:float:opt;box:int:opt;maxangle:float:opt;minlen:float:opt;exclusion:int:opt;"
                           "mthresh:float:opt;tmaxangle:float:opt;scenecut:int:opt;ecr:float:opt;maskpad:int:opt;"
                           "opt:int:opt;",
                           "clip:vnode;", create, nullptr, plugin);
}
