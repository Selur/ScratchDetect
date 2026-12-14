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


def synthetic(fmt, width=320, height=240, frames=3, seed=1, scratches=()):
    """Smooth random texture with noise. scratches: (x at top, x at bottom, y0, y1, depth) as fractions of the frame;
    a 2 pixel wide line darker (depth > 0) or brighter (depth < 0) by |depth| on luma / all RGB planes."""
    clip = core.std.BlankClip(width=width, height=height, format=fmt, length=frames)

    def fill(n, f):
        out = f.copy()
        for p in range(out.format.num_planes):
            a = np.asarray(out[p])
            h, w = a.shape
            yy, xx = np.mgrid[0:h, 0:w]
            noise = np.random.default_rng(seed + 10 * n + p).normal(0, 0.01, (h, w))
            base = 0.5 + 0.2 * np.sin(xx / 17.0 + n) * np.cos(yy / 23.0) + noise
            if p == 0 or out.format.color_family == vs.RGB:
                for xt, xb, y0, y1, depth in scratches:
                    rows = np.arange(int(y0 * h), int(y1 * h))
                    xc = (xt + (xb - xt) * rows / (h - 1)) * w
                    for dx in (0, 1):
                        base[rows, np.clip(np.round(xc).astype(int) + dx, 0, w - 1)] -= depth
            base = np.clip(base, 0.0, 1.0)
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
           dict(ecr=0.0), dict(maskpad=-1), dict(maskmode=2), dict(maskthr=300.0), dict(consensus=-1.0),
           dict(polarity=2), dict(support=-1), dict(sradius=0), dict(opt=6)]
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


def segments(frame):
    v = list(frame.props.get('ScratchSegments', []))
    return [tuple(v[i:i + 6]) for i in range(0, len(v), 6)]


SCRATCHES = [(0.3, 0.3, 0.0, 1.0, 0.06),     # vertical, full height, dark
             (0.62, 0.70, 0.2, 0.8, -0.05),  # slanted (~10 % of the width over the height), partial, bright
             (0.85, 0.85, 0.5, 1.0, 0.05)]   # lower half, fainter


def test_detection():
    w, h = 320, 240
    for fmt in FORMATS:
        name = vs.core.get_video_format(fmt).name
        src = synthetic(fmt, w, h, scratches=SCRATCHES)
        for n in range(src.num_frames):
            with core.scratchdetect.ScratchDetect(src, mode=2, tradius=0).get_frame(n) as f:
                segs = segments(f)
                check(f.props['ScratchCount'] == len(segs), f'{name}: ScratchCount matches ScratchSegments')
            # Faint scratches over steep texture can be split or partly missed (c2 rejects steps, as in the
            # paper): require that the segments on a scratch cover most of its rows and that none is elsewhere.
            covered = [np.zeros(h, bool) for _ in SCRATCHES]
            for x0, sy0, x1, sy1, lognfa, width in segs:
                ys = np.arange(int(sy0), int(sy1) + 1)
                xs = x0 + (x1 - x0) * (ys - sy0) / max(sy1 - sy0, 1)
                on = None
                for k, (xt, xb, y0, y1, _) in enumerate(SCRATCHES):
                    want = (xt + (xb - xt) * ys / (h - 1)) * w + 0.5
                    if np.all(np.abs(xs - want) <= 3) and ys[0] >= y0 * h - 2 and ys[-1] < y1 * h + 2:
                        on = k
                check(on is not None, f'{name} frame {n}: segment {x0:.0f},{sy0:.0f}-{x1:.0f},{sy1:.0f} on a scratch')
                check(lognfa < 0 and 1 <= width <= 6, f'{name} frame {n}: log10 NFA {lognfa:.1f}, width {width}')
                if on is not None:
                    covered[on][ys] = True
            for k, (xt, xb, y0, y1, _) in enumerate(SCRATCHES):
                frac = covered[k].sum() / ((y1 - y0) * h)
                check(frac >= 0.4, f'{name} frame {n}: scratch at x {xt:.2f}..{xb:.2f} covered {frac:.2f}')


def test_polarity():
    # SCRATCHES: a dark one at x 0.3 and a bright one at x 0.62..0.70 (and a faint dark one, whose flank can count
    # as bright). polarity keeps one kind only; the two kinds together are the segments found without it.
    w, h = 320, 240
    for fmt in (vs.GRAY8, vs.YUV420P10, vs.RGBS):
        name = vs.core.get_video_format(fmt).name
        src = synthetic(fmt, w, h, frames=1, scratches=SCRATCHES)
        got = {}
        for pol in (0, 1, -1):
            with core.scratchdetect.ScratchDetect(src, mode=2, tradius=0, polarity=pol).get_frame(0) as f:
                got[pol] = segments(f)
        dark = lambda segs: near(segs, 0.3 * w + 0.5)
        bright = lambda segs: [s for s in segs if 0.62 * w - 4 <= (s[0] + s[2]) / 2 <= 0.70 * w + 4]
        check(dark(got[0]) and bright(got[0]), f'{name}: bright and dark scratches found')
        check(bright(got[1]) == bright(got[0]) and not dark(got[1]), f'{name}: polarity=1 keeps the bright scratch')
        check(dark(got[-1]) == dark(got[0]) and not bright(got[-1]), f'{name}: polarity=-1 keeps the dark scratch')
        check(not set(got[1]) & set(got[-1]) and [s for s in got[0] if s in got[1] or s in got[-1]] == got[0],
              f'{name}: every segment is of one kind')


def test_mask_and_mark():
    w, h = 320, 240
    for fmt, maskmode in ((vs.GRAY8, 0), (vs.YUV420P10, 0), (vs.RGBS, 0), (vs.GRAY8, 1), (vs.YUV420P10, 1),
                          (vs.RGBS, 1)):
        name = f'{vs.core.get_video_format(fmt).name} maskmode {maskmode}'
        src = synthetic(fmt, w, h, frames=1, scratches=SCRATCHES)
        with core.scratchdetect.ScratchDetect(src, mode=0, tradius=0, maskpad=1, maskmode=maskmode).get_frame(0) as f:
            m = np.array(f[0])
            peak = 1.0 if f.format.sample_type == vs.FLOAT else (1 << f.format.bits_per_sample) - 1
            segs = segments(f)
            check(abs(f.props['ScratchCoverage'] - np.mean(m == peak)) < 1e-9, f'{name}: coverage = mask fraction')
            # every mask pixel near a scratch, every scratch row of the full-height scratch in the mask
            col = int(round(SCRATCHES[0][0] * w))
            check(np.all((m[:, col - 3:col + 5] == peak).any(1)), f'{name}: full-height scratch masked in every row')
            ys, xs = np.nonzero(m == peak)
            near = np.zeros(len(xs), bool)
            for xt, xb, y0, y1, _ in SCRATCHES:
                xc = (xt + (xb - xt) * ys / (h - 1)) * w
                near |= (np.abs(xs - xc) <= 6) & (ys >= y0 * h - 2) & (ys < y1 * h + 2)
            check(near.all(), f'{name}: mask only near scratches')
            check(len(segs) > 0, f'{name}: mask has segments')
        with core.scratchdetect.ScratchDetect(src, mode=1, tradius=0).get_frame(0) as f:
            a = np.array(f[0])
            x0, y0, x1, y1 = (int(round(v)) for v in segments(f)[0][:4])
            peak = 1.0 if f.format.sample_type == vs.FLOAT else (1 << f.format.bits_per_sample) - 1
            check(a[(y0 + y1) // 2, (x0 + x1) // 2] == peak, f'{name}: mark draws the centre line white')


def test_request_order():
    src = synthetic(vs.YUV420P8, frames=6, scratches=SCRATCHES)
    sd = core.scratchdetect.ScratchDetect(src, mode=2, tradius=0)
    forward = [segments(f) for f in sd.frames()]
    backward = [segments(sd.get_frame(n)) for n in reversed(range(6))][::-1]
    check(forward == backward, 'same segments for any request order')


def scene(frames, pan, seed, pole=None, scratch=None, width=320, height=240, blink=0):
    """Gray8 scene panning left by `pan` px per frame; pole: dark line at scene x (moves with the scene);
    scratch: dark line at a fixed frame x (on the film), with blink absent in every blink-th frame."""
    clip = core.std.BlankClip(width=width, height=height, format=vs.GRAY8, length=frames)

    def fill(n, f):
        out = f.copy()
        yy, xx = np.mgrid[0:height, 0:width].astype(np.float64)
        sx = xx + pan * n
        base = 0.5 + 0.15 * np.sin(sx / 17.0 + seed) * np.cos(yy / 23.0) + 0.08 * np.sin(sx / 5.0 + yy / 7.0 + seed)
        base += np.random.default_rng(seed * 1000 + n).normal(0, 0.01, base.shape)
        if pole is not None:
            x = int(round(pole - pan * n))
            base[:, x:x + 2] -= 0.08
        if scratch is not None and not (blink and n % blink == 0):
            base[:, scratch:scratch + 2] -= 0.08
        np.asarray(out[0])[...] = np.round(np.clip(base, 0, 1) * 255).astype(np.uint8)
        return out

    return core.std.ModifyFrame(clip, clip, fill)


def near(segs, x, tol=4):
    return [s for s in segs if abs((s[0] + s[2]) / 2 - x) <= tol]


def test_temporal():
    # Scene pans 1 px per frame: the pole moves with it (rejected once the scene moved 10 px inside the window),
    # the scratch stays (kept).
    src = scene(60, 1, 3, pole=230, scratch=96)
    sd = core.scratchdetect.ScratchDetect(src, mode=2, tradius=25)
    sp = core.scratchdetect.ScratchDetect(src, mode=2, tradius=0)
    for n in (20, 30, 40):
        with sd.get_frame(n) as f, sp.get_frame(n) as g:
            kept, spatial = segments(f), segments(g)
            pole = 230 - n + 0.5
            check(near(spatial, pole) and near(spatial, 96.5), f'frame {n}: pole and scratch detected per frame')
            check(near(kept, 96.5), f'frame {n}: scratch kept by the temporal step')
            check(not near(kept, pole), f'frame {n}: pole moving with the scene rejected')
            check(f.props['ScratchRejected'] >= 1, f'frame {n}: ScratchRejected counts the pole')
            check(f.props['ScratchRejected'] + len(kept) == len(spatial), f'frame {n}: kept + rejected = spatial')

    # Same results for any request order and thread count.
    def run(order, threads):
        old = core.num_threads
        core.num_threads = threads
        sd = core.scratchdetect.ScratchDetect(src, mode=2, tradius=25)
        res = {n: (segments(sd.get_frame(n)), sd.get_frame(n).props['ScratchRejected']) for n in order}
        core.num_threads = old
        return [res[n] for n in range(60)]

    ref = run(range(60), 1)
    check(run(reversed(range(60)), 1) == ref, 'temporal: same result in reverse order')
    check(run(np.random.default_rng(5).permutation(60).tolist(), 1) == ref, 'temporal: same result in random order')
    sd = core.scratchdetect.ScratchDetect(src, mode=2, tradius=25)
    check([(segments(f), f.props['ScratchRejected']) for f in sd.frames()] == ref, 'temporal: same result threaded')


def test_consensus():
    # Static shot: the pole is there in every frame, the scratch is absent in every third. Motion cannot tell them
    # apart; the consensus test rejects the pole only. Read from the source planes: every kind of format.
    grey = scene(40, 0, 3, pole=230, scratch=96, blink=3)
    results = []
    rgb = core.std.ShufflePlanes([grey, grey, grey], [0, 0, 0], vs.RGB)
    sources = ((grey, 'Gray8'), (core.resize.Point(grey, format=vs.YUV420P16), 'YUV420P16'), (rgb, 'RGB24'),
               (core.resize.Point(rgb, format=vs.RGBS), 'RGBS'))
    for src, name in sources:
        off = core.scratchdetect.ScratchDetect(src, mode=2, tradius=12)
        on = core.scratchdetect.ScratchDetect(src, mode=2, tradius=12, consensus=0.5)
        for n in (1, 10, 20, 38):
            with off.get_frame(n) as f, on.get_frame(n) as g:
                before, kept = segments(f), segments(g)
                check(near(before, 230.5) and near(before, 96.5), f'{name} frame {n}: both kept without the test')
                check(near(kept, 96.5), f'{name} frame {n}: flickering scratch kept')
                check(not near(kept, 230.5), f'{name} frame {n}: permanent pole rejected')
                check(g.props['ScratchRejected'] + len(kept) == len(before), f'{name} frame {n}: kept + rejected')
        results.append([(segments(f), f.props['ScratchRejected']) for f in on.frames()])
    check(results[1] == results[0], 'consensus: 16 bit YUV as 8 bit grey')
    # Without a window there is nothing to compare with.
    with core.scratchdetect.ScratchDetect(grey, mode=2, tradius=0, consensus=0.5).get_frame(10) as f:
        check(near(segments(f), 230.5), 'consensus without a temporal window: no effect')
    # Same results for any request order (the frames a request reads depend on what is cached).
    on = core.scratchdetect.ScratchDetect(grey, mode=2, tradius=12, consensus=0.5)
    order = np.random.default_rng(7).permutation(40).tolist()
    res = {n: (segments(on.get_frame(n)), on.get_frame(n).props['ScratchRejected']) for n in order}
    check([res[n] for n in range(40)] == results[0], 'consensus: same result in random order')
    # A panning scene: the scratch, always there, is kept as before.
    src = scene(60, 1, 3, pole=230, scratch=96)
    with core.scratchdetect.ScratchDetect(src, mode=2, tradius=25, consensus=0.5).get_frame(30) as f:
        check(near(segments(f), 96.5), 'consensus: a permanent scratch over a moving scene kept')


def test_support():
    # Static shot with a pole in every frame, a scratch that is absent in every third frame, and a line that is in
    # one frame only. Support in two other frames keeps the first two and removes the single one.
    base = scene(30, 0, 3, pole=230, scratch=96, blink=3)

    def once(n, f):
        out = f.copy()
        if n == 15:
            a = np.asarray(out[0])
            a[:, 160:162] = np.clip(a[:, 160:162].astype(int) - 20, 0, 255).astype(np.uint8)
        return out

    src = core.std.ModifyFrame(base, base, once)
    off = core.scratchdetect.ScratchDetect(src, mode=2, tradius=12)
    on = core.scratchdetect.ScratchDetect(src, mode=2, tradius=12, support=2, sradius=4)
    with off.get_frame(15) as f, on.get_frame(15) as g:
        before, kept = segments(f), segments(g)
        check(near(before, 160.5) and near(before, 230.5), 'support: single line and pole found without the test')
        check(not near(kept, 160.5), 'support: line of one frame removed')
        check(near(kept, 230.5), 'support: pole of every frame kept')
        check(g.props['ScratchRejected'] + len(kept) == len(before), 'support: kept + rejected')
    for n in (1, 10, 28):
        with on.get_frame(n) as g:
            check(near(segments(g), 96.5), f'support frame {n}: scratch that comes and goes kept')
    # The first frame has neighbours on one side only; a clip of one frame has none, and everything stays.
    with on.get_frame(0) as g:
        check(near(segments(g), 230.5), 'support: first frame of the shot')
    with core.scratchdetect.ScratchDetect(src[15], mode=2, tradius=12, support=2).get_frame(0) as g:
        check(near(segments(g), 160.5), 'support: a single frame keeps its detections')
    # Same results in any request order.
    ref = [(segments(f), f.props['ScratchRejected']) for f in on.frames()]
    on2 = core.scratchdetect.ScratchDetect(src, mode=2, tradius=12, support=2, sradius=4)
    order = np.random.default_rng(9).permutation(30).tolist()
    res = {n: (segments(on2.get_frame(n)), on2.get_frame(n).props['ScratchRejected']) for n in order}
    check([res[n] for n in range(30)] == ref, 'support: same result in random order')


def test_scene_cuts():
    # Short static shot with a pole between two cuts (frame properties): the pole does not move, so only the scene
    # cut rule can reject it.
    def mark(c, first):
        head = core.std.SetFrameProps(c[0], _SceneChangePrev=1 if first else 0)
        return head + core.std.SetFrameProps(c[1:], _SceneChangePrev=0)

    a = mark(scene(20, 1, 1), False)
    b = mark(scene(30, 0, 2, pole=150), True)
    c = mark(scene(30, 1, 4), True)
    clip = a + b + c
    for rule, rejected in ((4, True), (-1, False)):
        sd = core.scratchdetect.ScratchDetect(clip, mode=2, tradius=25, scenecut=rule)
        for n in (22, 35, 47):
            with sd.get_frame(n) as f:
                kept = near(segments(f), 150.5)
                check(bool(kept) != rejected, f'scenecut={rule} frame {n}: static pole in a short shot '
                                              f'{"rejected" if rejected else "kept"}')
    # Without properties the edge change ratio finds the same cuts.
    plain = core.std.RemoveFrameProps(clip, '_SceneChangePrev')
    sd = core.scratchdetect.ScratchDetect(plain, mode=2, tradius=25)
    with sd.get_frame(35) as f:
        check(not near(segments(f), 150.5), 'cuts from the edge change ratio: static pole rejected')


def test_instruction_sets():
    # Every instruction set this CPU runs gives the same properties as the C kernels (opt=0), with the temporal step.
    src = scene(40, 1, 3, pole=230, scratch=96)
    def props(opt):
        sd = core.scratchdetect.ScratchDetect(src, mode=2, tradius=12, consensus=0.5, support=1, opt=opt)
        return [(segments(f), f.props['ScratchRejected'], f.props['ScratchCoverage']) for f in sd.frames()]
    ref = props(0)
    tested = 0
    for opt in range(1, 6):
        try:
            got = props(opt)
        except vs.Error as e:
            check('requires' in str(e), f'opt={opt}: refused with a reason ({e})')
            continue
        tested += 1
        check(got == ref, f'opt={opt}: same results as opt=0')
    check(tested >= 1, 'at least one instruction set besides C')


test_formats_and_modes()
test_properties_kept()
test_invalid()
test_detection()
test_polarity()
test_mask_and_mark()
test_request_order()
test_temporal()
test_consensus()
test_support()
test_scene_cuts()
test_instruction_sets()
print('failures:', failures)
sys.exit(1 if failures else 0)
