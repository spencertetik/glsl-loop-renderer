# glsl-loop-renderer

A headless GPU renderer for **seamless 4K motion loops** written in GLSL. It renders frames offscreen (Python +
moderngl, OpenGL 4.1), streams them into **FFmpeg** as 16-bit RGB, and writes delivery masters: **ProRes 422 HQ
10-bit** `.mov` or **H.264 constant-bitrate** `.mp4`, tagged BT.709. Then it **proves the loop is seamless**.

This is the renderer behind the shader loop packs I sell through my motion template store, LaunchFrame. Those
packs are private, so this repo includes two example loops written for it.

| Reeded Glass (`PAL=0`) | Reeded Glass (`PAL=1`) |
|---|---|
| ![](docs/01_reeded_glass.jpg) | ![](docs/01_reeded_glass_tide.jpg) |
| **Reeded Glass (`PAL=2 RIBS=24`)** | **Silk Gradient** |
| ![](docs/01_reeded_glass_mono_24ribs.jpg) | ![](docs/02_silk_gradient.jpg) |

## Quick start

```bash
pip install -r requirements.txt          # moderngl, numpy, Pillow; FFmpeg with zscale on your PATH

python3 render_loops.py list
python3 render_loops.py look 01                                   # quarter-res look-dev frames -> out/lookdev/
python3 render_loops.py master 01                                 # 4K ProRes 422 HQ master -> out/masters/
python3 render_loops.py master 02 --codec h264 --mbps 40          # 4K H.264 at a constant 40 Mbps
python3 render_loops.py master 01 --define PAL=1 --define RIBS=32.0 --scale 0.5   # a 1080p variant
```

## What drives the output

- **The loop's shader.** Each `loops/NN_name.glsl` has up to two passes. The optional `paint` pass renders the
  colour field to a float texture with a margin around the frame. The `image` pass samples that texture through
  lenses, glass or dispersion, with rotated-grid supersampling. A JSON header (`//@ {...}`) sets supersampling,
  margin, the still frame and default parameters.
- **Parameters as `#define`s.** `--define NAME=VALUE` overrides a loop's defaults at compile time: palette, rib
  count, squeeze, dispersion, fold strength, detail speed. Each variant gets its own output name, so
  `--define PAL=1` writes `01_Reeded_Glass_PAL1.mov` and never overwrites the default render.
- **Format.** `--size` (default 3840x2160), `--fps` (30) and `--loop-frames` (600 = 20 s). Because every motion is
  driven by the loop phase, `--loop-frames 1200` gives the same loop at exactly half speed, and it still closes.

## The time rule: why the loops are seamless

No shader ever sees the time or the frame number. The renderer passes only

```
uCS[k] = (cos k·φ, sin k·φ),   φ = 2π·t / T,   k = 0..7
```

computed in double precision on the CPU. Everything that moves is built from these values: points on circles,
4D simplex noise walked around a circle in its two extra dimensions, and phases advanced by whole turns. Floating-point
residue at whole turns is rounded to exactly 0, so frame N gets *the same uniforms* as frame 0.

`master` and `seam` check this instead of assuming it. They render frame N as well as frames 0..N-1, require its
float buffer to be **bit-identical** to frame 0, and measure the wrap step (N-1 → N) against every normal
frame-to-frame step. The result for the 4K Reeded Glass master ([full JSON](docs/seam_proof_example.json)):

```json
{"float_bitwise_identical_last_first": true, "max_abs_diff_16bit_last_first": 0,
 "wrap_step": 0.3565, "normal_steps_median": 0.4509, "wrap_over_median": 0.791}
```

## Export pipeline

1. Render each frame to a 32-bit float framebuffer, drawn in horizontal strips so a heavy 4K frame never trips the
   GPU watchdog.
2. Convert to 16-bit RGB and pipe raw frames (`rgb48le`) to FFmpeg's stdin. No intermediate image sequence is written.
3. FFmpeg converts to BT.709 limited-range Y′CbCr with `zscale` and tags primaries, transfer and matrix, so NLEs and
   players show the shader's colours:
   - `--codec prores` (default): ProRes 422 HQ, 10-bit 4:2:2. Uses VideoToolbox on macOS and `prores_ks` elsewhere.
   - `--codec h264`: libx264 High at a true constant bitrate (`nal-hrd=cbr`, min = max = target), `+faststart`.
4. Write the master to a `.partial` file, rename it only on success, and save 16-bit PNG stills plus the seam-proof
   JSON.

## QC commands

| command | what it does |
|---|---|
| `look` | 8-bit PNGs of chosen frames at low res, for fast look-dev |
| `png` | 16-bit full-size PNGs of chosen frames |
| `seam` | frames 0, 1, N-1, N and the bit-identical proof, without rendering the whole loop |
| `motion` | measures every frame-to-frame step (catches speed jumps and stalls) and writes a 6-frame strip |
| `blobs` | scans the loop for small, isolated round shapes (stray dots, droplets, "orbs") and exits 1 if it finds any, so it can gate a batch render |
| `sheet` | one frame of every loop, tiled |

## Writing a loop

```glsl
//@ {"id": "03_My_Loop", "name": "My Loop", "ss": 3, "still": 300, "defines": ["PAL=0"]}
//== common          shared by both passes
//== paint           optional: vec4 paint(vec2 uv), rendered to a texture with a margin
//== image           vec3 shade(vec2 uv, vec2 px), then vec3 post(vec3 srgb, vec2 uv, vec2 px)
```

Build motion only from `uCS`, `orbit()`, `wave()`, `loopNoise()` and `loopFbm()` in [`lib.glsl`](lib.glsl), and the
loop will close by construction. `lib.glsl` also has integer hashing (exact at any resolution), 4D simplex noise,
OKLab mixing, spectral weights for dispersion, and static film grain. The grain is static on purpose: moving grain
pulses at every H.264 keyframe.

## License

MIT. See [LICENSE](LICENSE).
