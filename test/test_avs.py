#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""AviSynth+ checks of ScratchDetect through avs2yuv: formats, output modes, frame properties, invalid arguments.

Usage: python test_avs.py <avs2yuv64.exe> <path/to/ScratchDetect.dll>
"""
import os
import subprocess
import sys
import tempfile

import numpy as np

AVS2YUV, PLUGIN = sys.argv[1], os.path.abspath(sys.argv[2]).replace('\\', '/')
WORK = tempfile.mkdtemp(prefix='sd_avs_')
failures = 0

# (name, conversion, bits, float, chroma subsampling (w, h) or None for Gray/RGB, rgb)
FORMATS = [
    ('Y8', 'ConvertToY8()', 8, False, None, False),
    ('Y16', 'ConvertToY(); ConvertBits(16)', 16, False, None, False),
    ('YV12', 'ConvertToYV12()', 8, False, (1, 1), False),
    ('YUV420P10', 'ConvertToYV12().ConvertBits(10)', 10, False, (1, 1), False),
    ('YUV444PS', 'ConvertToYV24().ConvertBits(32)', 32, True, (0, 0), False),
    ('YUVA420P8', 'ConvertToYV12().AddAlphaPlane(200)', 8, False, (1, 1), False),
    ('RGBP8', 'ConvertToPlanarRGB()', 8, False, None, True),
    ('RGBAP16', 'ConvertToPlanarRGBA().ConvertBits(16)', 16, False, None, True),
]
W, H, FRAMES = 320, 240, 3


def check(ok, what):
    global failures
    if not ok:
        failures += 1
        print('FAIL', what)


def viewable(rgb, part='colour'):
    """What avs2yuv can write: planar RGB stacked as one grey frame (lossless), alpha removed or extracted."""
    if part == 'alpha':
        return 'ExtractA()\n'
    if rgb:
        return 'StackVertical(ExtractR(), ExtractG(), ExtractB())\n'
    return 'HasAlpha() ? RemoveAlphaPlane() : last\n'


def run(body, name):
    script = os.path.join(WORK, name + '.avs')
    with open(script, 'w', encoding='utf-8') as f:
        f.write(f'LoadPlugin("{PLUGIN}")\n{body}\n')
    out = os.path.join(WORK, name + '.raw')
    r = subprocess.run([AVS2YUV, '-nstdr', '-raw', script, '-o', out], capture_output=True)
    data = open(out, 'rb').read() if os.path.exists(out) else b''
    return r, data


def source(conv):
    return (f'ColorBars({W}, {H}).Trim(0, {FRAMES - 1}).KillAudio()\n{conv.replace(";", chr(10))}\n'
            f'propSet("Keep", 7)\n')


def expected_mask(bits, fp, sub, rgb):
    """Raw bytes of one empty-mask frame (RGB stacked as grey, no alpha)."""
    dt = np.float32 if fp else (np.uint16 if bits > 8 else np.uint8)
    if rgb:
        return np.zeros(3 * W * H, dt).tobytes()
    luma = np.zeros(W * H, dt)
    if sub is None:
        return luma.tobytes()
    cw, ch = W >> sub[0], H >> sub[1]
    neutral = 0.0 if fp else 1 << (bits - 1)
    return luma.tobytes() + np.full(2 * cw * ch, neutral, dt).tobytes()


def test_formats_and_modes():
    for name, conv, bits, fp, sub, rgb in FORMATS:
        r, ref = run(source(conv) + viewable(rgb), f'{name}_src')
        check(r.returncode == 0 and len(ref) > 0, f'{name}: source renders ({r.stderr[-200:]!r})')
        for mode in (0, 1, 2):
            props = os.path.join(WORK, f'{name}_{mode}.txt').replace('\\', '/')
            body = (source(conv) + f'ScratchDetect(mode={mode})\n'
                    f'WriteFile("{props}", """String(propGetInt("ScratchCount")) + " " + '
                    f'String(propGetInt("ScratchRejected")) + " " + String(propGetFloat("ScratchCoverage")) + " " + '
                    f'String(propGetType("ScratchSegments")) + " " + String(propGetInt("Keep"))""")\n'
                    + viewable(rgb))
            r, out = run(body, f'{name}_{mode}')
            check(r.returncode == 0, f'{name} mode {mode}: runs ({r.stderr[-300:]!r})')
            check(len(out) == len(ref), f'{name} mode {mode}: frame size')
            if mode in (1, 2):
                check(out == ref, f'{name} mode {mode}: pixels kept')
            else:
                check(out == expected_mask(bits, fp, sub, rgb) * FRAMES, f'{name} mode 0: empty mask')
            if 'Alpha' in conv or 'RGBA' in conv:
                _, a_ref = run(source(conv) + viewable(rgb, 'alpha'), f'{name}_alpha_src')
                _, a_out = run(source(conv) + f'ScratchDetect(mode={mode})\n' + viewable(rgb, 'alpha'),
                               f'{name}_alpha_{mode}')
                check(len(a_ref) > 0 and a_out == a_ref, f'{name} mode {mode}: alpha passed through')
            rows = open(props).read().split('\n') if os.path.exists(props) else []
            rows = [row.split() for row in rows if row.strip()]
            check(len(rows) >= FRAMES, f'{name} mode {mode}: properties of every frame')  # RGB: 3 requests per frame
            for row in rows:
                check(row == ['0', '0', '0.000000', '0', '7'], f'{name} mode {mode}: properties {row}')


def test_invalid():
    for args in ('mode=3', 'tradius=-1', 'eps=20.0', 'smed=0.0', 'kappa=-1.0', 'box=1', 'maxangle=50.0',
                 'minlen=0.0', 'exclusion=-1', 'mthresh=0.0', 'scenecut=-2', 'ecr=0.0', 'maskpad=-1',
                 'maskmode=2', 'maskthr=300.0', 'consensus=-1.0', 'polarity=2', 'support=-1', 'sradius=0', 'opt=6'):
        r, _ = run(source('ConvertToYV12()') + f'ScratchDetect({args})', 'invalid')
        msg = (r.stdout + r.stderr).decode(errors='replace')
        check(r.returncode != 0 and 'ScratchDetect' in msg, f'invalid {args} refused ({msg[-200:]!r})')
    r, _ = run(source('ConvertToYUY2()') + 'ScratchDetect()', 'packed')
    check(r.returncode != 0, 'packed YUY2 refused')


test_formats_and_modes()
test_invalid()
print('failures:', failures)
sys.exit(1 if failures else 0)
