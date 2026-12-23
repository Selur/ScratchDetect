# ScratchDetect — line scratch detection in films for AviSynth+ and VapourSynth

> **Status: in development (0.3.0).** Spatial detection and the temporal step work; SIMD for SSE2 to AVX2 and NEON;
> results are identical bit for bit on Windows, Linux and macOS and for every instruction set. Speed at 1080p
> (Ryzen 9 7950X): ~36 ms per frame on one thread spatial only, ~76 ms with the temporal window (±25); 16 threads:
> ~5 / ~14 ms. Memory: about 70 MB per thread spatial only, 130 MB with the temporal window.

ScratchDetect finds vertical line scratches in old film scans: thin bright or dark lines that run roughly vertically
and stay in place for several frames. It reports each scratch as a segment (start, end, certainty, width) in frame
properties and can output a mask of the scratches for a restoration filter, or mark them on the source.

Based on Alasdair Newson, Andrés Almansa, Yann Gousseau and Patrick Pérez: "Robust Automatic Line Scratch Detection
in Films", IEEE Transactions on Image Processing 23(3), 2014
([HAL hal-00927007](https://hal.science/hal-00927007)):

- **Spatial step, per frame:** pixels that stand out from their horizontal neighbourhood are grouped into
  near-vertical segments with an *a contrario* test against a locally estimated background, so that noise and
  texture do not produce detections. Slanted, partial and faint scratches are found without being told whether they
  are bright or dark.
- **Temporal step:** the dominant (affine) scene motion is estimated; detections that move with the scene are thin
  vertical objects of the picture (ropes, poles, edges), not scratches, and are rejected.

The temporal window stays inside the shot (it never crosses a scene cut and is shifted at shot borders), and
results per frame are cached, so each source frame is analysed once however many windows contain it.

Dotted lines show which parameter controls which step (`tradius=0` skips the temporal steps; `box` also sets the
area `kappa` averages over):

```mermaid
flowchart TD
    P1(["smed, savg, kappa"]) -.-> PIX
    IN["Luma of each frame<br/>in the window"] --> PIX["Find pixels that stand out"]
    PIX --> SEG["Group them into<br/>near-vertical segments"]
    IN --> MOT["Estimate the scene motion"]
    SEG --> REJ["Reject segments that<br/>move with the scene"]
    MOT --> REJ
    REJ --> SUP["Reject segments without<br/>support in nearby frames<br/>(off by default)"]
    SUP --> CON["Reject segments that<br/>never change<br/>(off by default)"]
    CON --> OUT["Mask, marked source or<br/>frame properties only"]

    P0(["tradius, ecr"]) -.-> IN
    P2(["maxangle, minlen,<br/>exclusion, polarity"]) -.-> SEG
    P3(["eps, box"]) -.-> SEG
    P3 -.-> REJ
    P4(["mthresh, tmaxangle,<br/>scenecut"]) -.-> REJ
    P5(["support, sradius"]) -.-> SUP
    P6(["consensus"]) -.-> CON
    P7(["mode, maskpad,<br/>maskmode, maskthr"]) -.-> OUT
```

This is an independent implementation written from the paper; it differs from it in these places: a noise-aware pixel
threshold (`kappa`), optional tests for detections that never change (`consensus`) or that appear in one frame only
(`support`), and a temporal window of ±`tradius` frames around each frame instead of one pass over the whole
sequence, so the filter works with seeking and chunked encoding.

One plugin binary serves both AviSynth+ and VapourSynth on Windows, Linux and macOS.

## Formats

| Host | Formats |
|---|---|
| AviSynth+ (3.7.3+) | planar Y, YUV(A), RGB(A): 8, 10, 12, 14, 16 bit, 32 bit float |
| VapourSynth (API 4, R55+) | Gray, YUV, RGB: 8-16 bit, 32 bit float |

Detection uses the luma (Gray, YUV) or a luma computed from RGB. Thresholds are in 8-bit grey levels; integer
input of higher bit depths is scaled by bit shift (as limited-range depth conversions do), float by 1/255, so the
same picture gives the same detections at every bit depth. Packed formats (YUY2, RGB24/32 in AviSynth+) and
16 bit half float are not supported. Alpha is passed through.

## Usage

```avs
# AviSynth+
ScratchDetect()           # mask of the scratches (same format as the input)
ScratchDetect(mode=1)     # source with the scratches marked
ScratchDetect(mode=2)     # source unchanged, frame properties only
```

```python
# VapourSynth
mask = core.scratchdetect.ScratchDetect(clip)
p = core.scratchdetect.ScratchDetect(clip, mode=2).get_frame(0).props
print(p['ScratchCount'], p.get('ScratchSegments'))
```

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `mode` | int | 0 | 0 = mask, 1 = mark the scratches on the source (kept white, rejected black), 2 = source unchanged |
| `tradius` | int | 25 | temporal window ±frames; 0 = spatial detection only. The scene must move `mthresh` pixels inside the window before a detection is rejected, so slow pans need a large window |
| `eps` | float | 0 | log10 of the number of false alarms allowed per frame under the background model (paper: ε = 1) |
| `smed` | float | 3 | minimum difference of a pixel to the median of its horizontal neighbours (8-bit grey levels) |
| `savg` | float | 20 | maximum difference between the averages left and right of a pixel (8-bit grey levels); rejects edges |
| `kappa` | float | 1.5 | raises `smed` to `kappa` × the local mean deviation in busy areas; 0 = as in the paper |
| `box` | int | 30 | background model: square side = width / `box` |
| `maxangle` | float | 10 | maximum deviation of a scratch from vertical (degrees) |
| `minlen` | float | 0.1 | minimum scratch length: below 1 a fraction of the height, else pixels |
| `exclusion` | int | 3 | pixels within this distance belong to one scratch only |
| `mthresh` | float | 10 | temporal: a detection is rejected only if the scene moved at least this far (pixels) |
| `tmaxangle` | float | 5 | temporal: maximum drift of a detection against the scene motion (degrees in the x-t map) |
| `scenecut` | int | 4 | temporal: detections that start and end within this many frames of scene cuts are rejected; -1 = off |
| `ecr` | float | 0.6 | built-in scene cut detection (edge change ratio) threshold; used where the frames carry no `_SceneChangePrev`/`_SceneChangeNext` |
| `maskpad` | int | 1 | mask: pixels added on both sides of the estimated scratch width |
| `maskmode` | int | 0 | mask: 0 = band of the estimated scratch width; 1 = only the scratch pixels inside a band around each scratch (block-wise threshold against a Gaussian-weighted local mean, after Liu, Liu, Yan, Heritage Science 12:5, 2024) |
| `maskthr` | float | 5 | `maskmode=1`: a pixel belongs to the scratch if it is darker (light scratches: brighter) than the local block mean by more than this (8-bit grey levels) |
| `consensus` | float | 0 | temporal, optional: rejects a detection that is there in every frame of the window. A scratch flickers: somewhere in the window the picture at its place, followed with the scene, is less bright (dark scratches: less dark). A detection is rejected if this difference never reaches `consensus` × its own contrast against its surroundings. This also removes thin vertical objects in shots without motion, which the motion test cannot; it costs time (every frame of the window is read) and removes scratches that stay unchanged through the whole window. 0 = off; 0.5 is a careful value |
| `polarity` | int | 0 | 0 = bright and dark scratches, 1 = only bright ones, -1 = only dark ones. Where the scratches of a film are all of one kind, this removes the detections of the other kind |
| `support` | int | 0 | temporal, optional: a detection is kept only if detections lie at the same place of the frame in at least this many other frames within ±`sradius` frames of its shot (where the shot has fewer frames, in all of them). A scratch stays at its place on the film for several frames; a chance detection does not. Removes scratches that last one frame. 0 = off; 2 is a careful value |
| `sradius` | int | 6 | temporal: frames before and after that are searched for `support` (at most `tradius`) |
| `opt` | int | -1 | instruction set: -1 = best available, 0 = C, 1 = SSE2, 2 = SSE4.1, 3 = AVX, 4 = AVX2, 5 = NEON (arm64); all give the same results |

## Frame properties

| Name | Type | Meaning |
|---|---|---|
| `ScratchCount` | int | detected scratch segments (after the temporal step) |
| `ScratchRejected` | int | segments rejected by the temporal step |
| `ScratchCoverage` | float | fraction of the frame inside the mask |
| `ScratchSegments` | float array | 6 values per segment: x0, y0, x1, y1, log10 NFA, width; absent if there are none |

## Building

```
meson setup build
meson compile -C build
```

Windows: `build.bat` (clang-cl or MSVC, static runtime). Wheels: `pip wheel .` (meson-python).
Tests: `meson test -C build` (motion estimator, every SIMD tier against C),
`python test/test_scratchdetect.py build/ScratchDetect.dll` (VapourSynth, needs numpy),
`python test/test_avs.py <avs2yuv64.exe> build/ScratchDetect.dll` (AviSynth+, Windows).

## License

GPL-3.0-only, see [LICENSE](LICENSE).
