//@ {"id": "02_Silk_Gradient", "name": "Silk Gradient", "ss": 2, "still": 200, "defines": ["PAL=0"]}
// A single-pass loop (no paint pass): a four-colour gradient in OKLab folded by layered, looping noise into soft
// silk-like ridges, with a slow sheen running along the folds. A small example of building every motion from the
// loop phase: the noise walks around circles, so the last frame is the first.
//
// Parameters (--define NAME=VALUE):
//   FOLDS   how strongly the noise folds the gradient (default 1.6)
//   SPEED   whole turns of the fine detail per loop, an integer 1..3 (default 1)
//   PAL     0 = dusk (indigo, rose, peach, cream), 1 = forest (pine, moss, gold, linen)

//== common
const float ASPECT = 16.0 / 9.0;
vec2 centered(vec2 uv) { return (uv - 0.5) * vec2(ASPECT, 1.0); }

#ifndef FOLDS
#define FOLDS 1.6
#endif
#ifndef SPEED
#define SPEED 1
#endif

//== image
vec3 ramp(float t) {
#if PAL == 1
    vec3 a = hexc(0x0d2418), b = hexc(0x3f6b3a), c = hexc(0xd9a441), d = hexc(0xf3ead6);
#else
    vec3 a = hexc(0x1a1446), b = hexc(0xc2416b), c = hexc(0xf7a072), d = hexc(0xfff1dc);
#endif
    t = clamp(t, 0.0, 1.0);
    if (t < 0.4) return mixOk(a, b, smoothstep(0.0, 0.4, t));
    if (t < 0.75) return mixOk(b, c, smoothstep(0.4, 0.75, t));
    return mixOk(c, d, smoothstep(0.75, 1.0, t));
}

// The silk: a coordinate across the cloth, bent by slow looping noise. Its level lines are the folds.
float across(vec2 p) {
    vec2 q = rot2(-0.5) * p;
    float warp = loopFbm(p * 0.55, 0.5, 3, 0.5, vec2(4.2, -1.3));
    warp += 0.25 * loopNoise(p * 1.3, 0.8, SPEED, vec2(-7.7, 3.4));
    return q.y + 0.22 * FOLDS * warp;
}

vec3 shade(vec2 uv, vec2 px) {
    vec2 p = centered(uv);
    float a = across(p);
    // folds: a soft wave over the bent coordinate; its slope, taken numerically, lights the cloth like a height field
    const float F = 7.0;
    float h = sin(a * F);
    float e = 0.003;
    vec2 g = vec2(sin(across(p + vec2(e, 0.0)) * F) - h, sin(across(p + vec2(0.0, e)) * F) - h) / e;
    vec3 n = normalize(vec3(-g * 0.045, 1.0));
    vec3 L = normalize(vec3(-0.45, 0.55, 0.7));
    float diff = 0.78 + 0.22 * dot(n, L);
    float sheen = pow(max(reflect(-L, n).z, 0.0), 18.0);
    float run = 0.5 + 0.5 * wave(TAU * (uv.x * 0.45 + uv.y * 0.25), 1);   // the sheen travels across once per loop
    vec3 col = ramp(0.5 + 0.55 * a + 0.06 * h) * diff;
    col += vec3(1.0, 0.95, 0.88) * sheen * (0.06 + 0.22 * run * run);
    return col;
}

vec3 post(vec3 c, vec2 uv, vec2 px) {
    return finish(c * vignette(uv, 0.25), px, 0.012);
}
