#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""VapourSynth checks of ScratchDetect: formats, output modes, frame properties, invalid arguments.

Usage: python test_scratchdetect.py [path/to/plugin]   (without a path the installed or autoloaded plugin is used)
"""
import sys

import numpy as np
import vapoursynth as vs

core = vs.core
if len(sys.argv) > 1:
    core.std.LoadPlugin(sys.argv[1])

failures = 0


def check(ok, what):
    global failures
    if not ok:
        failures += 1
        print('FAIL', what)


def synthetic(fmt, width=320, height=240, frames=3, seed=1):
    """Smooth random texture with noise."""
    clip = core.std.BlankClip(width=width, height=height, format=fmt, length=frames)

    def fill(n, f):
        out = f.copy()
        for p in range(out.format.num_planes):
            a = np.asarray(out[p])
            h, w = a.shape
            yy, xx = np.mgrid[0:h, 0:w]
            noise = np.random.default_rng(seed + 10 * n + p).normal(0, 0.01, (h, w))
            base = np.clip(0.5 + 0.2 * np.sin(xx / 17.0 + n) * np.cos(yy / 23.0) + noise, 0.0, 1.0)
            if out.format.sample_type == vs.FLOAT:
                a[...] = (base - (0.5 if out.format.color_family == vs.YUV and p > 0 else 0.0)).astype(np.float32)
            else:
                a[...] = np.round(base * ((1 << out.format.bits_per_sample) - 1)).astype(a.dtype)
        return out

    return core.std.ModifyFrame(clip, clip, fill)


def planes(frame):
    return [np.array(frame[p]) for p in range(frame.format.num_planes)]


FORMATS = [vs.GRAY8, vs.GRAY16, vs.GRAYS, vs.YUV420P8, vs.YUV420P10, vs.YUV422P16, vs.YUV444PS, vs.RGB24, vs.RGB48,
           vs.RGBS]


def test_formats_and_modes():
    for fmt in FORMATS:
        src = synthetic(fmt)
        name = vs.core.get_video_format(fmt).name
        ref = [planes(src.get_frame(n)) for n in range(src.num_frames)]
        for mode in (0, 1, 2):
            out = core.scratchdetect.ScratchDetect(src, mode=mode)
            check(out.format.id == src.format.id and out.width == src.width, f'{name} mode {mode}: format kept')
            for n in range(out.num_frames):
                with out.get_frame(n) as f:
                    p = f.props
                    check(p.get('ScratchCount') == 0, f'{name} mode {mode}: ScratchCount')
                    check(p.get('ScratchRejected') == 0, f'{name} mode {mode}: ScratchRejected')
                    check(p.get('ScratchCoverage') == 0.0, f'{name} mode {mode}: ScratchCoverage')
                    check('ScratchSegments' not in p, f'{name} mode {mode}: no ScratchSegments without scratches')
                    got = planes(f)
                if mode in (1, 2):
                    check(all(np.array_equal(a, b) for a, b in zip(got, ref[n])), f'{name} mode {mode}: pixels kept')
                else:
                    fmt_o = out.format
                    for i, a in enumerate(got):
                        chroma = fmt_o.color_family == vs.YUV and i > 0
                        if chroma:
                            want = 0.0 if fmt_o.sample_type == vs.FLOAT else 1 << (fmt_o.bits_per_sample - 1)
                        else:
                            want = 0
                        check(np.all(a == want), f'{name} mode 0: plane {i} empty mask')


def test_properties_kept():
    src = core.std.SetFrameProp(synthetic(vs.YUV420P8), prop='Keep', intval=7)
    for mode in (0, 1, 2):
        with core.scratchdetect.ScratchDetect(src, mode=mode).get_frame(0) as f:
            check(f.props.get('Keep') == 7, f'mode {mode}: source properties kept')


def test_invalid():
    src = synthetic(vs.YUV420P8)
    bad = [dict(mode=3), dict(tradius=-1), dict(eps=20.0), dict(smed=0.0), dict(kappa=-1.0), dict(box=1),
           dict(maxangle=50.0), dict(minlen=0.0), dict(exclusion=-1), dict(mthresh=0.0), dict(scenecut=-2),
           dict(ecr=0.0), dict(maskpad=-1), dict(opt=1)]
    for kw in bad:
        try:
            core.scratchdetect.ScratchDetect(src, **kw)
            check(False, f'invalid {kw} accepted')
        except vs.Error as e:
            check('ScratchDetect' in str(e), f'invalid {kw}: message {e}')
    for fmt in (vs.YUV420PH, vs.RGBH):
        try:
            core.scratchdetect.ScratchDetect(core.std.BlankClip(format=fmt))
            check(False, f'half float {fmt} accepted')
        except vs.Error:
            pass


test_formats_and_modes()
test_properties_kept()
test_invalid()
print('failures:', failures)
sys.exit(1 if failures else 0)
