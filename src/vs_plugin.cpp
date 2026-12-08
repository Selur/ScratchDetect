// SPDX-License-Identifier: GPL-3.0-only
// VapourSynth (API 4) interface: scratchdetect.ScratchDetect. Gray, YUV and RGB, 8-16 bit integer and 32 bit float.
#include <algorithm>
#include <memory>
#include <vector>
#include <stdexcept>
#include <string>

#include "VSHelper4.h"
#include "VapourSynth4.h"
#include "core/analysis.hpp"
#include "core/render.hpp"
#include "core/spatial.hpp"
#include "params.hpp"
#include "props.hpp"
#include "version.hpp"

using namespace sd;

namespace {

struct FilterData {
  VSNode* node = nullptr;
  Params p;
  Format f;
  std::unique_ptr<Analysis> analysis;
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

// Frames of the requested range, fetched on first use.
class VsSource : public FrameSource {
 public:
  VsSource(const FilterData* d, int first, int last, std::vector<int> requested, VSFrameContext* ctx,
           const VSAPI* vsapi)
      : d_(d), first_(first), frames_(size_t(last - first + 1), nullptr), requested_(std::move(requested)),
        ctx_(ctx), vsapi_(vsapi) {}
  ~VsSource() override {
    for (const VSFrame* f : frames_) vsapi_->freeFrame(f);
  }
  const VSFrame* frame(int t) {
    if (!std::binary_search(requested_.begin(), requested_.end(), t))
      throw std::runtime_error("internal error: frame " + std::to_string(t) + " was not requested");
    const VSFrame*& f = frames_[size_t(t - first_)];
    if (!f) f = vsapi_->getFrameFilter(t, d_->node, ctx_);
    return f;
  }
  ConstPlanes planes(int t) override {
    const VSFrame* f = frame(t);
    ConstPlanes p;
    for (int i = 0; i < d_->f.planes; i++) {
      p.ptr[i] = vsapi_->getReadPtr(f, i);
      p.stride[i] = vsapi_->getStride(f, i);
    }
    return p;
  }
  int sceneChange(int t) override {
    int err = 0;
    const int64_t prev = vsapi_->mapGetInt(vsapi_->getFramePropertiesRO(frame(t)), "_SceneChangePrev", 0, &err);
    if (!err) return prev ? 1 : 0;
    const int64_t next = vsapi_->mapGetInt(vsapi_->getFramePropertiesRO(frame(t - 1)), "_SceneChangeNext", 0, &err);
    if (!err) return next ? 1 : 0;
    return -1;
  }

 private:
  const FilterData* d_;
  int first_;
  std::vector<const VSFrame*> frames_;
  std::vector<int> requested_;  // sorted
  VSFrameContext* ctx_;
  const VSAPI* vsapi_;
};

// State of one request between arInitial and arAllFramesReady.
struct Request {
  Analysis::Pin pin;
  std::vector<int> frames;  // requested, sorted
};

const VSFrame* VS_CC getFrame(int n, int reason, void* instance, void** frameData, VSFrameContext* ctx,
                              VSCore* core, const VSAPI* vsapi) {
  auto* d = static_cast<FilterData*>(instance);
  if (reason == arInitial) {
    auto* req = new Request;
    req->frames = d->analysis->prepare(n, req->pin);
    for (int t : req->frames) vsapi->requestFrameFilter(t, d->node, ctx);
    *frameData = req;
    return nullptr;
  }
  std::unique_ptr<Request> req(static_cast<Request*>(*frameData));
  *frameData = nullptr;
  if (reason != arAllFramesReady) return nullptr;

  const auto [first, last] = d->analysis->requestRange(n);
  VsSource source(d, first, last, req->frames, ctx, vsapi);
  Segments segs;
  try {
    segs = d->analysis->process(n, source, &req->pin);
  } catch (const std::exception& e) {
    vsapi->setFilterError((std::string("ScratchDetect: ") + e.what()).c_str(), ctx);
    return nullptr;
  }
  const VSFrame* src = vsapi->addFrameRef(source.frame(n));
  std::vector<double> grey;
  if (d->p.maskmode == 1) {
    ConstPlanes in;
    for (int i = 0; i < d->f.planes; i++) {
      in.ptr[i] = vsapi->getReadPtr(src, i);
      in.stride[i] = vsapi->getStride(src, i);
    }
    grey = greyImage(d->f, in);
  }
  const std::vector<uint8_t> mask =
      buildMask(d->f, segs, MaskOptions{d->p.maskpad, d->p.maskmode, d->p.maskthr}, grey.empty() ? nullptr : &grey);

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
      renderMask(d->f, mask, out);
    } else {
      renderMark(d->f, segs, out);
    }
  }

  const PropValues v = propValues(segs);
  VSMap* props = vsapi->getFramePropertiesRW(dst);
  vsapi->mapSetInt(props, kPropCount, v.count, maReplace);
  vsapi->mapSetInt(props, kPropRejected, v.rejected, maReplace);
  vsapi->mapSetFloat(props, kPropCoverage, coverage(mask), maReplace);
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
    d->analysis = std::make_unique<Analysis>(d->p, f, vi->numFrames);
  } catch (const std::exception& ex) {
    return fail(ex.what());
  }

  VSFilterDependency deps[1] = {{d->node, d->p.tradius ? rpGeneral : rpStrictSpatial}};
  vsapi->createVideoFilter(out, "ScratchDetect", vi, getFrame, freeFilter, fmParallel, deps, 1, d.release(), core);
}

}  // namespace

VS_EXTERNAL_API(void) VapourSynthPluginInit2(VSPlugin* plugin, const VSPLUGINAPI* vspapi) {
  vspapi->configPlugin("io.github.selur.scratchdetect", "scratchdetect", "ScratchDetect " SD_VERSION,
                       VS_MAKE_VERSION(SD_VERSION_MAJOR, SD_VERSION_MINOR), VAPOURSYNTH_API_VERSION, 0, plugin);
  vspapi->registerFunction("ScratchDetect",
                           "clip:vnode;mode:int:opt;tradius:int:opt;eps:float:opt;smed:float:opt;savg:float:opt;"
                           "kappa:float:opt;box:int:opt;maxangle:float:opt;minlen:float:opt;exclusion:int:opt;"
                           "mthresh:float:opt;tmaxangle:float:opt;scenecut:int:opt;ecr:float:opt;maskpad:int:opt;maskmode:int:opt;maskthr:float:opt;"
                           "opt:int:opt;",
                           "clip:vnode;", create, nullptr, plugin);
}
