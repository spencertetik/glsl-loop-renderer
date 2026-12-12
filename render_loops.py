#!/usr/bin/env python3
"""Render seamless GLSL motion loops on the GPU, headless, and encode them to video with FFmpeg.

    python3 render_loops.py list
    python3 render_loops.py look   <loop> [--scale 0.25] [--frames 0,150,300,450]     8-bit PNG frames for look-dev
    python3 render_loops.py png    <loop> --frames 0,600                              16-bit PNG frames, full size
    python3 render_loops.py master <loop> [--codec prores|h264] [--still F]           the video master + seam proof
    python3 render_loops.py seam   <loop>                                             frames 0, 1, N-1, N and the proof
    python3 render_loops.py motion <loop> [--scale 0.25] [--grain 0]                  frame-step speed + a contact strip
    python3 render_loops.py blobs  <loop> [--scale 0.25] [--every 5]                  scan for stray dots / orbs
    python3 render_loops.py sheet  all    [--frames auto]                             one frame of every loop, tiled

<loop> is a number (01), an id (01_Reeded_Glass) or "all". Loops are NN_name.glsl files in --loops (default ./loops).

Defaults: 3840x2160, 30 fps, 600 frames per loop (T = 20 s). Change them with --size, --fps and --loop-frames.

THE TIME RULE. Time reaches the shaders only as uCS[k] = (cos k*phi, sin k*phi), k = 0..7, phi = 2*pi*t/T, computed
here in double precision. Everything that moves is built from those (points on circles, noise walked around a circle
in two extra dimensions), so frame N is the same picture as frame 0 and the loop has no seam to hide. `master` and
`seam` prove it: frame N is rendered too and compared with frame 0 (the float buffers must be bit-identical), and the
wrap step (N-1 -> N) is measured against every normal frame-to-frame step.

Each loop has two passes: an optional `paint` pass rendered to a float texture with a margin around the frame, and an
`image` pass that samples it (lenses, glass, dispersion) with rotated-grid supersampling. Pass parameters come from
the loop's //@ JSON header and from `--define NAME=VALUE`, which become #defines and override the loop's defaults.

Needs Python 3.9+, moderngl, numpy, Pillow and FFmpeg (built with zscale for the colour conversion).
"""
import argparse, json, math, os, platform, re, shutil, subprocess, sys, time
from pathlib import Path

import numpy as np
import moderngl

HERE = Path(__file__).resolve().parent
W, H, FPS, N = 3840, 2160, 30, 600          # set from the command line in main()
LOOPS_DIR = HERE / "loops"
OUT_DIR = HERE / "out"
FFMPEG = os.environ.get("FFMPEG") or shutil.which("ffmpeg") or "ffmpeg"

VS = """#version 410
in vec2 p;
void main() { gl_Position = vec4(p, 0.0, 1.0); }
"""

PAINT_MAIN = """
uniform vec2 uPaintRes;
out vec4 fragColor;
void main() {
    vec2 uv = mix(uPaintRect.xy, uPaintRect.zw, gl_FragCoord.xy / uPaintRes);
    fragColor = paint(uv);
}
"""

IMAGE_MAIN = """
uniform int uSS;
out vec4 fragColor;
void main() {
    vec2 px = gl_FragCoord.xy;
    vec3 acc = vec3(0.0);
    float n = float(uSS);
    mat2 rg = rot2(0.4636476);   // rotated grid: no two samples share a row or a column
    for (int j = 0; j < 8; j++) {
        if (j >= uSS) break;
        for (int i = 0; i < 8; i++) {
            if (i >= uSS) break;
            vec2 o = rg * ((vec2(float(i), float(j)) + 0.5) / n - 0.5);
            acc += shade((px + o) / uRes, px);
        }
    }
    acc /= n * n;
    fragColor = vec4(post(toSrgb(acc), px / uRes, px), 1.0);
}
"""


# ---------------------------------------------------------------------------------------------------- loops on disk
def loops():
    out = {}
    for f in sorted(LOOPS_DIR.glob("[0-9][0-9]_*.glsl")):
        src = f.read_text()
        m = re.search(r"^//@\s*(\{.*\})\s*$", src, re.M)
        meta = json.loads(m.group(1)) if m else {}
        meta.setdefault("id", f.stem)
        meta["file"] = f
        out[meta["id"]] = meta
    return out


def pick(arg):
    L = loops()
    if arg == "all":
        return list(L.values())
    hits = [v for k, v in L.items() if k == arg or k.startswith(arg + "_") or k.split("_")[0] == arg]
    if not hits:
        sys.exit(f"no loop {arg!r}; have {', '.join(L) or 'none'} in {LOOPS_DIR}")
    return hits


def sections(src):
    """Split a loop file at its //== common / paint / image markers."""
    parts, cur = {"common": [], "paint": [], "image": []}, "common"
    for line in src.splitlines():
        m = re.match(r"^//==\s*(\w+)", line)
        if m:
            cur = m.group(1)
            continue
        parts[cur].append(line)
    return {k: "\n".join(v) for k, v in parts.items()}


def phase_uniforms(t):
    """(cos k*phi, sin k*phi) for k = 0..7, phi = 2*pi*t/T. Values within 1e-12 of 0 are the floating-point residue of
    sin/cos at whole or half turns (exactly 0 in real arithmetic) and are set to 0, so t = T gives exactly t = 0."""
    phi = 2.0 * math.pi * (t / (N / FPS))
    vals = []
    for k in range(8):
        c, s = math.cos(k * phi), math.sin(k * phi)
        vals += [0.0 if abs(c) < 1e-12 else c, 0.0 if abs(s) < 1e-12 else s]
    return vals


# ---------------------------------------------------------------------------------------------------- the renderer
class Renderer:
    def __init__(self, meta, scale=1.0, defines=()):
        self.meta = meta
        self.w, self.h = int(round(W * scale)), int(round(H * scale))
        self.ctx = moderngl.create_standalone_context(require=410)
        lib = (HERE / "lib.glsl").read_text()
        sec = sections(meta["file"].read_text())
        defs = "".join(f"#define {d.replace('=', ' ', 1)}\n" for d in defines)
        # the loop's own defaults ("defines": ["NAME=VALUE"] in its //@ header) come after the command line's, guarded,
        # so --define overrides them
        for d in meta.get("defines", []):
            k, v = d.split("=", 1)
            defs += f"#ifndef {k}\n#define {k} {v}\n#endif\n"
        head = "#version 410\n" + f"#define SCALE {scale * W / 3840.0:.6f}\n" + defs + lib + "\n" + sec["common"] + "\n"
        try:
            self.p_paint = (self.ctx.program(vertex_shader=VS, fragment_shader=head + sec["paint"] + PAINT_MAIN)
                            if sec["paint"].strip() else None)
            self.p_img = self.ctx.program(vertex_shader=VS, fragment_shader=head + sec["image"] + IMAGE_MAIN)
        except moderngl.Error as e:
            sys.exit(f"{meta['id']}: shader error\n{e}")
        quad = self.ctx.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], "f4"))
        self.vao_img = self.ctx.vertex_array(self.p_img, [(quad, "2f", "p")])
        # the paint pass covers the frame plus a margin, so lenses near the edge have something to look at
        m = float(meta.get("margin", 0.08))
        self.rect = (-m, -m, 1 + m, 1 + m)
        if self.p_paint:
            ps = float(meta.get("paintScale", 1.0))
            self.pw, self.ph = int(round(self.w * (1 + 2 * m) * ps)), int(round(self.h * (1 + 2 * m) * ps))
            self.vao_paint = self.ctx.vertex_array(self.p_paint, [(quad, "2f", "p")])
            self.tex = self.ctx.texture((self.pw, self.ph), 4, dtype="f4")
            self.mips = bool(meta.get("mips", False))   # a mip chain, rebuilt every frame, for blurred lookups
            self.tex.filter = ((moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR) if self.mips
                               else (moderngl.LINEAR, moderngl.LINEAR))
            self.tex.repeat_x = self.tex.repeat_y = False
            self.fbo_paint = self.ctx.framebuffer(color_attachments=[self.tex])
        else:
            self.tex = self.ctx.texture((4, 4), 4, dtype="f4")
        self.out = self.ctx.texture((self.w, self.h), 4, dtype="f4")
        self.fbo = self.ctx.framebuffer(color_attachments=[self.out])
        self.ss = int(meta.get("ss", 3))
        self.strips = int(meta.get("strips", 8))
        self.grain = float(meta.get("grain", 1.0))

    def _set(self, prog, name, val):
        if name in prog:
            prog[name].value = val

    def frame(self, f):
        """Display-encoded float RGB for frame f, top row first, shape (h, w, 3), float32."""
        cs = phase_uniforms(f / FPS)
        pairs = [(cs[2 * k], cs[2 * k + 1]) for k in range(8)]
        for prog in filter(None, (self.p_paint, self.p_img)):
            if "uCS" in prog:   # the compiler trims the array to the highest index a pass uses
                prog["uCS"].value = pairs[:prog["uCS"].array_length]
            self._set(prog, "uRes", (float(self.w), float(self.h)))
            self._set(prog, "uPaintRect", self.rect)
            self._set(prog, "uGrain", self.grain)
            self._set(prog, "uPaint", 0)
        if self.p_paint:
            self._set(self.p_paint, "uPaintRes", (float(self.pw), float(self.ph)))
            self.fbo_paint.use()
            self.ctx.viewport = (0, 0, self.pw, self.ph)
            self._strips(self.vao_paint, self.pw, self.ph, self.fbo_paint)
            if self.mips:
                self.tex.build_mipmaps()
        self.tex.use(0)
        self._set(self.p_img, "uSS", self.ss)
        self.fbo.use()
        self.ctx.viewport = (0, 0, self.w, self.h)
        self._strips(self.vao_img, self.w, self.h, self.fbo)
        a = np.frombuffer(self.fbo.read(components=4, dtype="f4"), dtype=np.float32).reshape(self.h, self.w, 4)
        return a[::-1, :, :3].copy()

    def _strips(self, vao, w, h, fbo):
        """Draw in horizontal strips with a finish() after each, so a heavy 4K frame never trips the GPU watchdog."""
        n = self.strips
        for i in range(n):
            y0, y1 = h * i // n, h * (i + 1) // n
            fbo.scissor = (0, y0, w, y1 - y0)
            vao.render(moderngl.TRIANGLE_STRIP)
            self.ctx.finish()
        fbo.scissor = None


# ---------------------------------------------------------------------------------------------------- output helpers
def to16(rgb):
    return (np.clip(rgb, 0.0, 1.0) * 65535.0 + 0.5).astype(np.uint16)


def save_png16(path, rgb16):
    h, w, _ = rgb16.shape
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb48le", "-s", f"{w}x{h}",
                    "-i", "-", "-frames:v", "1", str(path)], input=rgb16.astype("<u2").tobytes(), check=True)


def save_png8(path, rgb):
    from PIL import Image
    Image.fromarray((np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)).save(path)


def luma8(rgb):
    """BT.709 luma of the display-encoded image in 8-bit levels (0-255)."""
    return (rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722) * 255.0


def out_id(meta, a):
    """Output name: the loop id plus --tag, or (with --define and no --tag) a suffix made from the defines, e.g.
    --define PAL=1 -> 01_Reeded_Glass_PAL1, so a variant never overwrites the default render."""
    tag = a.tag or "".join("_" + d.replace("=", "") for d in a.define)
    return meta["id"] + tag


def encoder_args(codec, mbps):
    """FFmpeg output arguments. The 16-bit RGB frames are converted to BT.709 limited-range Y'CbCr with zscale and
    tagged, so players and NLEs show the colours the shader made."""
    tags = ["-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv"]
    conv = "zscale=m=709:r=limited:d=none,format={},setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv"
    if codec == "prores":
        # ProRes 422 HQ, 10-bit: hardware (VideoToolbox) on a Mac, FFmpeg's own encoder elsewhere
        enc = ["-c:v", "prores_videotoolbox", "-profile:v", "hq"] if platform.system() == "Darwin" else \
              ["-c:v", "prores_ks", "-profile:v", "3", "-vendor", "apl0"]
        return ["-vf", conv.format("yuv422p10le"), *enc, *tags, "-movflags", "+write_colr"], ".mov"
    # H.264 delivery: constant bitrate (the minimum is guaranteed), a keyframe at frame 0 so the wrap starts clean
    b = f"{mbps}M"
    return ["-vf", conv.format("yuv420p"), "-c:v", "libx264", "-preset", "slow", "-profile:v", "high",
            "-b:v", b, "-minrate", b, "-maxrate", b, "-bufsize", f"{mbps * 2}M", "-x264-params", "nal-hrd=cbr",
            "-g", str(FPS * 2), *tags, "-movflags", "+faststart+write_colr"], ".mp4"


# ---------------------------------------------------------------------------------------------------- commands
def cmd_look(meta, a):
    out = Path(a.out or OUT_DIR / "lookdev")
    out.mkdir(parents=True, exist_ok=True)
    r = Renderer(meta, a.scale, defines=a.define)
    for f in [int(x) for x in a.frames.split(",")]:
        t0 = time.time()
        p = out / f"{out_id(meta, a)}_f{f:04d}.png"
        save_png8(p, r.frame(f))
        print(f"{p}  {time.time() - t0:.2f} s")


def cmd_png(meta, a):
    out = Path(a.out or OUT_DIR / "frames")
    out.mkdir(parents=True, exist_ok=True)
    r = Renderer(meta, a.scale, defines=a.define)
    for f in [int(x) for x in a.frames.split(",")]:
        p = out / f"{out_id(meta, a)}_f{f:04d}.png"
        save_png16(p, to16(r.frame(f)))
        print(p)


def step_stats(prev, cur):
    d = np.abs(luma8(cur) - luma8(prev))
    return float(d.mean()), float(np.percentile(d, 99.9))


def cmd_seam(meta, a):
    """Frames 0, 1, N-2, N-1 and N at full size, and the proof that frame N is frame 0."""
    out = Path(a.out or OUT_DIR / "seam")
    out.mkdir(parents=True, exist_ok=True)
    r = Renderer(meta, a.scale, defines=a.define)
    f = {k: r.frame(k) for k in (0, 1, N - 2, N - 1, N)}
    a16, b16 = to16(f[0]), to16(f[N])
    proof = {
        "float_bitwise_identical_last_first": bool(np.array_equal(f[0].view(np.uint32), f[N].view(np.uint32))),
        "max_abs_diff_16bit_last_first": int(np.abs(a16.astype(np.int32) - b16.astype(np.int32)).max()),
        "step_0_1": round(step_stats(f[0], f[1])[0], 4),
        f"step_{N - 2}_{N - 1}": round(step_stats(f[N - 2], f[N - 1])[0], 4),
        f"step_{N - 1}_{N}_wrap": round(step_stats(f[N - 1], f[N])[0], 4),
    }
    for k in (0, 1, N - 1, N):
        save_png16(out / f"{out_id(meta, a)}_f{k:04d}.png", to16(f[k]))
    print(out_id(meta, a), json.dumps(proof))


def cmd_master(meta, a):
    """Render frames 0..N, stream 0..N-1 into FFmpeg, keep N to prove the loop closes, and write the proof JSON."""
    build = Path(a.out or OUT_DIR)
    for d in ("masters", "seam", "stills"):
        (build / d).mkdir(parents=True, exist_ok=True)
    name = out_id(meta, a)
    args, ext = encoder_args(a.codec, a.mbps)
    if a.scale != 1.0:
        name += f"_x{a.scale:g}"
    vid = build / "masters" / f"{name}{ext}"
    part = vid.with_name(vid.stem + ".partial" + ext)
    still = int(a.still if a.still is not None else meta.get("still", N // 2))
    r = Renderer(meta, a.scale, defines=a.define)
    enc = subprocess.Popen([FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb48le",
                            "-s", f"{r.w}x{r.h}", "-r", str(FPS), "-i", "-", *args, str(part)], stdin=subprocess.PIPE)
    steps, t0, first, last, prev = [], time.time(), None, None, None
    for f in range(N + 1):
        img = r.frame(f)
        if f == 0:
            first = img
        if prev is not None:
            steps.append(step_stats(prev, img))
        if f < N:
            enc.stdin.write(to16(img).astype("<u2").tobytes())
        if f in (0, 1, N - 1, N):
            save_png16(build / "seam" / f"{name}_f{f:04d}.png", to16(img))
        if f == still:
            save_png16(build / "stills" / f"{name}.png", to16(img))
        if f == N:
            last = img
        prev = img
        if f % 50 == 0:
            el = time.time() - t0
            print(f"  {name} frame {f}/{N}  {el:.0f} s  ({el / (f + 1):.2f} s/frame)", flush=True)
    enc.stdin.close()
    if enc.wait() != 0:
        sys.exit(f"{name}: encode failed")
    part.replace(vid)
    a16, b16 = to16(first), to16(last)
    means = np.array([s[0] for s in steps])
    normal = means[:-1]
    proof = {
        "id": name, "file": str(vid), "codec": a.codec, "size": f"{r.w}x{r.h}", "frames": N, "fps": FPS,
        "seconds": N / FPS, "render_s": round(time.time() - t0, 1),
        "float_bitwise_identical_last_first": bool(np.array_equal(first.view(np.uint32), last.view(np.uint32))),
        "max_abs_diff_16bit_last_first": int(np.abs(a16.astype(np.int32) - b16.astype(np.int32)).max()),
        "wrap_step": round(float(means[-1]), 4),
        "normal_steps_min": round(float(normal.min()), 4),
        "normal_steps_median": round(float(np.median(normal)), 4),
        "normal_steps_max": round(float(normal.max()), 4),
        "wrap_over_median": round(float(means[-1] / np.median(normal)), 3),
        "steps_mean_abs_luma_8bit": [round(float(x), 4) for x in means],
        "steps_p999": [round(float(s[1]), 3) for s in steps],
    }
    if a.define:
        proof["defines"] = list(a.define)
    (build / "seam" / f"{name}.json").write_text(json.dumps(proof, indent=1))
    print(json.dumps({k: v for k, v in proof.items() if not k.startswith("steps_")}))


def cmd_motion(meta, a):
    """Low-res pass over the whole loop: frame-to-frame steps (speed), the wrap step, and a strip of 6 frames."""
    from PIL import Image
    out = Path(a.out or OUT_DIR / "lookdev")
    out.mkdir(parents=True, exist_ok=True)
    r = Renderer(meta, a.scale, defines=a.define)
    if a.grain is not None:
        r.grain = a.grain
    prev, steps, strip = None, [], []
    for f in range(N + 1):
        img = r.frame(f)
        if prev is not None:
            steps.append(float(np.abs(luma8(img) - luma8(prev)).mean()))
        if f % (N // 6) == 0 and f < N and len(strip) < 6:
            strip.append(Image.fromarray((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)).resize((480, 270)))
        prev = img
    s = np.array(steps)
    sheet = Image.new("RGB", (480 * 3, 270 * 2))
    for i, im in enumerate(strip):
        sheet.paste(im, ((i % 3) * 480, (i // 3) * 270))
    p = out / f"{out_id(meta, a)}_strip.png"
    sheet.save(p)
    print(f"{out_id(meta, a)}: step mean {s[:-1].mean():.3f} min {s[:-1].min():.3f} max {s[:-1].max():.3f}"
          f" | wrap {s[-1]:.3f} | strip {p}")


def components(mask):
    """8-connected components of a boolean image: list of (area, x0, y0, x1, y1). Runs per row + union-find."""
    parent, runs, prev = [], [], []

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for y in range(mask.shape[0]):
        d = np.diff(np.concatenate(([0], mask[y].astype(np.int8), [0])))
        starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)   # [start, end)
        cur, j = [], 0
        for s, e in zip(starts, ends):
            rid = len(parent)
            parent.append(rid)
            while j < len(prev) and prev[j][1] < s - 1:
                j += 1
            k = j
            while k < len(prev) and prev[k][0] <= e:      # overlap with 8-connectivity: [s-1, e]
                x, z = find(rid), find(prev[k][2])
                if x != z:
                    parent[max(x, z)] = min(x, z)
                k += 1
            cur.append((s, e, rid))
            runs.append((y, s, e, rid))
        prev = cur
    comp = {}
    for y, s, e, rid in runs:
        r = find(rid)
        c = comp.get(r)
        if c is None:
            comp[r] = [e - s, s, y, e - 1, y]
        else:
            c[0] += e - s; c[1] = min(c[1], s); c[2] = min(c[2], y); c[3] = max(c[3], e - 1); c[4] = max(c[4], y)
    return [tuple(v) for v in comp.values()]


def box_blur(img, r):
    """Three passes of a (2r+1) box filter in x and y (close to a Gaussian, sigma ~ r), edges clamped."""
    out = img.astype(np.float64)
    for _ in range(3):
        for ax in (0, 1):
            pad = [(0, 0), (0, 0)]
            pad[ax] = (r + 1, r)
            c = np.cumsum(np.pad(out, pad, mode="edge"), axis=ax)
            hi = np.take(c, np.arange(2 * r + 1, c.shape[ax]), axis=ax)
            lo = np.take(c, np.arange(0, c.shape[ax] - 2 * r - 1), axis=ax)
            out = (hi - lo) / (2 * r + 1)
    return out


def small_blobs(rgb, max_frac=0.045, levels=(0.25, 0.40, 0.55, 0.70), min_contrast=0.06):
    """Small, round, isolated shapes: what reads as a dot, a droplet, a ring or an orb. A region brighter (or darker)
    than a level counts when it doesn't touch the frame edge, its box is at most max_frac of the frame width each way,
    it is compact (fills >= 45% of its box, aspect <= 2.5) and it stands out from a ~2.5%-of-width blur of its
    surroundings by at least min_contrast. Returns [(level, polarity, area, x0, y0, x1, y1)]."""
    y = rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722
    h, w = y.shape
    lim = max_frac * w
    dog = y - box_blur(y, max(2, int(round(w * 0.025 / 1.7))))
    hits = []
    for lv in levels:
        for pol, m in (("bright", y > lv), ("dark", y < lv)):
            for area, x0, y0, x1, y1 in components(m):
                if x0 == 0 or y0 == 0 or x1 == w - 1 or y1 == h - 1:
                    continue
                bw, bh = x1 - x0 + 1, y1 - y0 + 1
                if bw > lim or bh > lim or area < 9:
                    continue
                if area / (bw * bh) < 0.45 or max(bw, bh) / min(bw, bh) > 2.5:
                    continue
                c = float(dog[y0:y1 + 1, x0:x1 + 1][m[y0:y1 + 1, x0:x1 + 1]].mean())
                if (c if pol == "bright" else -c) >= min_contrast:
                    hits.append((lv, pol, area, x0, y0, x1, y1))
    return hits


def cmd_blobs(meta, a):
    """Scan the loop (every --every frames, grain off) for small isolated shapes; write a sheet of the frames with hits
    boxed. Exit status 1 if any frame has one, so it can gate a batch render."""
    from PIL import Image, ImageDraw
    out = Path(a.out or OUT_DIR / "checks")
    out.mkdir(parents=True, exist_ok=True)
    r = Renderer(meta, a.scale, defines=a.define)
    r.grain = 0.0
    total, flagged = 0, []
    for f in range(0, N, a.every):
        img = r.frame(f)
        hits = small_blobs(img, a.blob_frac)
        total += len(hits)
        if hits:
            flagged.append((f, img, hits))
    print(f"{out_id(meta, a)}: {len(range(0, N, a.every))} frames scanned at {r.w}x{r.h}, {total} small shapes in "
          f"{len(flagged)} frames" + (f"; first: {[(f, len(h)) for f, _, h in flagged[:12]]}" if flagged else ""))
    if flagged:
        tiles = []
        for f, img, hits in flagged[:12]:
            im = Image.fromarray((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8))
            dr = ImageDraw.Draw(im)
            for lv, pol, area, x0, y0, x1, y1 in hits:
                dr.rectangle([x0 - 4, y0 - 4, x1 + 4, y1 + 4], outline=(255, 40, 40) if pol == "bright" else (40, 200, 255), width=2)
            dr.text((6, 6), f"f{f}", fill=(255, 255, 0))
            tiles.append(im.resize((480, 270)))
        sheet = Image.new("RGB", (480 * 3, 270 * ((len(tiles) + 2) // 3)))
        for i, im in enumerate(tiles):
            sheet.paste(im, ((i % 3) * 480, (i // 3) * 270))
        p = out / f"{out_id(meta, a)}_blobs.png"
        sheet.save(p)
        print(f"  sheet {p}")
    return 1 if flagged else 0


def cmd_sheet(metas, a):
    """One frame of every loop (its still frame with --frames auto), tiled two across."""
    from PIL import Image
    out = Path(a.out or OUT_DIR / "lookdev")
    out.mkdir(parents=True, exist_ok=True)
    tiles = []
    for meta in metas:
        f = int(meta.get("still", N // 2)) if a.frames == "auto" else int(a.frames.split(",")[0])
        img = Renderer(meta, a.scale, defines=a.define).frame(f)
        tiles.append(Image.fromarray((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)).resize((960, 540), Image.LANCZOS))
    rows = (len(tiles) + 1) // 2
    sheet = Image.new("RGB", (960 * 2 + 12, 552 * rows - 12), (12, 12, 13))
    for i, im in enumerate(tiles):
        sheet.paste(im, ((i % 2) * 972, (i // 2) * 552))
    p = out / f"contact_sheet{a.tag}.png"
    sheet.save(p)
    print(p)


def main():
    global W, H, FPS, N, LOOPS_DIR, OUT_DIR
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["list", "look", "png", "master", "seam", "motion", "blobs", "sheet"])
    ap.add_argument("loop", nargs="?", default="all")
    ap.add_argument("--loops", default=str(LOOPS_DIR), help="folder of NN_name.glsl loops (default ./loops)")
    ap.add_argument("--out", help="output folder (default ./out/...)")
    ap.add_argument("--size", default="3840x2160", help="output size at scale 1 (default 3840x2160)")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--loop-frames", type=int, default=600,
                    help="frames per loop (default 600 = 20 s at 30 fps); 1200 is the same loop at half speed")
    ap.add_argument("--scale", type=float, help="render at this fraction of --size (default 0.25 for look-dev "
                                                "commands, 1 for png, seam and master)")
    ap.add_argument("--frames", default="0,150,300,450")
    ap.add_argument("--tag", default="")
    ap.add_argument("--still", type=int, help="master: which frame to save as the still (default the loop's)")
    ap.add_argument("--codec", choices=["prores", "h264"], default="prores",
                    help="master: ProRes 422 HQ 10-bit .mov (default) or H.264 CBR .mp4")
    ap.add_argument("--mbps", type=int, default=40, help="master with --codec h264: constant bitrate in Mbps (default 40)")
    ap.add_argument("--grain", type=float, help="motion: grain multiplier (0 = measure the picture alone)")
    ap.add_argument("--define", action="append", default=[], metavar="NAME=VALUE",
                    help="add a #define (repeatable); outputs get a _NAMEVALUE suffix unless --tag is given")
    ap.add_argument("--every", type=int, default=5, help="blobs: scan every Nth frame")
    ap.add_argument("--blob-frac", type=float, default=0.045, help="blobs: largest box (fraction of width) that counts as small")
    a = ap.parse_args()
    W, H = (int(v) for v in a.size.lower().split("x"))
    FPS, N = a.fps, a.loop_frames
    LOOPS_DIR = Path(a.loops).resolve()
    if a.scale is None:
        a.scale = 1.0 if a.cmd in ("png", "seam", "master") else 0.25
    if a.cmd == "list":
        for k, v in loops().items():
            print(f"{k:24s} {v.get('name', '')}")
        return
    if a.cmd == "sheet":
        return cmd_sheet(pick(a.loop), a)
    if a.cmd == "blobs":
        sys.exit(max(cmd_blobs(meta, a) for meta in pick(a.loop)))
    for meta in pick(a.loop):
        {"look": cmd_look, "png": cmd_png, "master": cmd_master, "seam": cmd_seam, "motion": cmd_motion}[a.cmd](meta, a)


if __name__ == "__main__":
    main()
