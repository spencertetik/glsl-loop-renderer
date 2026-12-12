//@ {"id": "01_Reeded_Glass", "name": "Reeded Glass", "ss": 3, "margin": 0.08, "still": 300, "defines": ["RIBS=48.0", "PAL=0"]}
// Vertical reeded glass in front of slow, warped colour. Every rib is a small cylinder lens: it squeezes and mirrors
// the paint behind it, splits it into a spectrum at its steep edges and catches its own highlight. A soft band of
// light crosses the ribs once per loop.
//
// Parameters (--define NAME=VALUE):
//   RIBS     ribs across the frame width (default 48)
//   SQUEEZE  how many rib widths of paint each rib shows (default 3.2)
//   DISP     dispersion at the rib edges, 0 = none (default 0.16)
//   PAL      0 = ember (plum, coral, amber), 1 = tide (navy, teal, mint), 2 = mono (graphite and silver)

//== common
const float ASPECT = 16.0 / 9.0;
vec2 centered(vec2 uv) { return (uv - 0.5) * vec2(ASPECT, 1.0); }

#ifndef SQUEEZE
#define SQUEEZE 3.2
#endif
#ifndef DISP
#define DISP 0.16
#endif

//== paint
// Five soft colour masses on slow orbits, blended in OKLab so the mixes stay saturated, over a dark ground.
void palette(out vec3 bg, out vec3 c[5]) {
#if PAL == 1
    bg = hexc(0x030b16);
    c = vec3[5](hexc(0x0b3d91), hexc(0x00a6a6), hexc(0x9cf6d2), hexc(0x1f6fff), hexc(0x053c4f));
#elif PAL == 2
    bg = hexc(0x060607);
    c = vec3[5](hexc(0x3a3d42), hexc(0xb8bcc4), hexc(0xf2f2ee), hexc(0x6b7078), hexc(0x1c1d20));
#else
    bg = hexc(0x12061a);
    c = vec3[5](hexc(0xd81b60), hexc(0xff6b4a), hexc(0xffd29a), hexc(0x6a2bd9), hexc(0xff9e2c));
#endif
}

vec4 paint(vec2 uv) {
    vec2 p = centered(uv);
    // domain warp from noise walked once around a circle per loop
    vec2 w = vec2(loopFbm(p * 0.85, 0.55, 3, 0.5, vec2(2.3, 8.1)),
                  loopFbm(p * 0.85 + 4.7, 0.55, 3, 0.5, vec2(-5.9, 2.6)));
    vec2 q = p + 0.36 * w;
    vec3 bg, cols[5];
    palette(bg, cols);
    vec2 base[5] = vec2[5](vec2(-0.50, 0.12), vec2(0.36, -0.18), vec2(0.20, 0.22), vec2(-0.18, -0.32), vec2(0.66, 0.08));
    float rad[5] = float[5](0.42, 0.38, 0.18, 0.40, 0.26);
    vec3 ok = vec3(0.0);
    float wsum = 0.0, cover = 0.0;
    for (int i = 0; i < 5; i++) {
        float fi = float(i);
        // each mass turns once per loop on its own circle, plus a smaller twice-per-loop wobble
        vec2 c = base[i] + orbit(1, 0.14 + 0.03 * fi, fi * 1.9) * (i % 2 == 0 ? vec2(1.0) : vec2(1.0, -1.0));
        c += orbit(2, 0.04, fi * 1.1);
        float d = length(q - c) / rad[i];
        float k = exp(-d * d * 1.8);
        ok += linToOk(cols[i]) * k;
        wsum += k;
        cover = max(cover, k);
    }
    vec3 o = ok / max(wsum, 1e-4);
    o.yz *= 1.15;
    vec3 col = mix(bg, okToLin(o), smoothstep(0.0, 0.85, cover));
    col *= 0.8 + 0.35 * smoothstep(1.2, -0.6, p.x * 0.6 - p.y);   // light from the top left
    return vec4(col, 1.0);
}

//== image
const int NS = 7;   // spectral samples per rib lookup

vec3 shade(vec2 uv, vec2 px) {
    float x = uv.x * RIBS;
    float cell = floor(x);
    float s = (fract(x) - 0.5) * 2.0;              // -1 .. 1 across the rib
    float prof = s * (0.70 + 0.30 * s * s);        // flatter in the middle, steeper at the edges
    vec3 acc = vec3(0.0), wsum = vec3(0.0);
    for (int i = 0; i < NS; i++) {
        float wl = (float(i) + 0.5) / float(NS);
        float k = SQUEEZE * (1.0 + DISP * (wl - 0.5) * 2.0 * (0.4 + 0.6 * abs(s)));
        vec3 sw = spectral(wl);
        acc += paintAt(vec2((cell + 0.5 - prof * 0.5 * k) / RIBS, uv.y)).rgb * sw;
        wsum += sw;
    }
    vec3 col = acc / wsum;
    // glass shading: the rib's normal, light from the upper left
    vec3 n = normalize(vec3(s * 0.9, 0.0, sqrt(max(1.0 - 0.85 * s * s, 0.0))));
    vec3 r = reflect(-normalize(vec3(-0.55, 0.35, 0.75)), n);
    float spec = pow(max(r.z, 0.0), 90.0);
    float sheen = pow(max(r.z, 0.0), 8.0);
    col *= 1.0 - 0.28 * pow(abs(s), 7.0);          // edges reflect more, transmit less
    col *= 1.0 - 0.10 * smoothstep(0.1, 1.0, s);   // the side away from the light sits in shade
    // one soft band of light, crossing the frame once per loop
    float band = pow(0.5 + 0.5 * wave(TAU * (uv.x * 0.6 - uv.y * 0.22), 1), 10.0);
    vec3 lum = vec3(1.0, 0.94, 0.87);
    col += lum * (spec * (0.22 + 0.9 * band) + sheen * 0.03 * (0.4 + band) + band * 0.035);
    col *= 1.0 - 0.35 * smoothstep(0.93, 1.0, abs(s));   // a hairline groove between ribs
    return col;
}

vec3 post(vec3 c, vec2 uv, vec2 px) {
    return finish(c * vignette(uv, 0.32), px, 0.016);
}
