// Shared code for every loop: render_loops.py prepends it to both passes.
//
// THE TIME RULE. No shader ever sees the time or the frame number. The renderer passes only
//   uCS[k] = (cos(k * phi), sin(k * phi)),  phi = 2 * pi * t / T,  k = 0..7
// computed in double precision on the CPU. Everything that moves is built from these: points on circles, noise
// walked around a circle in two extra noise dimensions, phases advanced by whole turns. So the picture at t + T is
// the picture at t, and the loop has no seam to hide.

uniform vec2 uRes;          // output size in pixels
uniform vec2 uCS[8];        // (cos k*phi, sin k*phi)
uniform sampler2D uPaint;   // the paint pass, linear RGB(A)
uniform vec4 uPaintRect;    // the paint texture covers uv [xy .. zw]
uniform float uGrain;       // grain strength multiplier (1 = default)

#define TAU 6.283185307179586
#define PI  3.141592653589793

vec2 cs(int k) { return uCS[k]; }

// A point on a circle of radius r that turns k whole times per loop, starting at angle a0 (radians).
vec2 orbit(int k, float r, float a0) {
    vec2 c = uCS[k];
    float ca = cos(a0), sa = sin(a0);
    return r * vec2(c.x * ca - c.y * sa, c.y * ca + c.x * sa);
}
// sin(w + k*phi) without ever forming k*phi: sin(w)cos(k phi) + cos(w)sin(k phi).
float wave(float w, int k) { vec2 c = uCS[k]; return sin(w) * c.x + cos(w) * c.y; }
float wavec(float w, int k) { vec2 c = uCS[k]; return cos(w) * c.x - sin(w) * c.y; }

mat2 rot2(float a) { float c = cos(a), s = sin(a); return mat2(c, s, -s, c); }

// ---------------------------------------------------------------- hashing (integer: exact at any resolution)
uint hx(uint x) {
    x += 0x9e3779b9u;
    x ^= x >> 15; x *= 0x2c1b3c6du;
    x ^= x >> 12; x *= 0x297a2d39u;
    x ^= x >> 15;
    return x;
}
uint hx2(ivec2 c) { return hx(uint(c.x) ^ hx(uint(c.y) + 0x51ed270bu)); }
uint hx3(ivec3 c) { return hx(uint(c.x) ^ hx(uint(c.y) ^ hx(uint(c.z) + 0x7f4a7c15u))); }
uint hx4(ivec4 c) { return hx(uint(c.x) ^ hx(uint(c.y) ^ hx(uint(c.z) ^ hx(uint(c.w) + 0x2545f491u)))); }
float u01(uint h) { return float(h >> 8) * (1.0 / 16777216.0); }

// ---------------------------------------------------------------- 4D simplex noise (own implementation)
vec4 grad4(uint h) {
    // 32 directions: one component 0, the other three +-1
    vec3 s = vec3((h & 4u) != 0u ? -1.0 : 1.0, (h & 8u) != 0u ? -1.0 : 1.0, (h & 16u) != 0u ? -1.0 : 1.0);
    uint z = h & 3u;
    if (z == 0u) return vec4(0.0, s);
    if (z == 1u) return vec4(s.x, 0.0, s.yz);
    if (z == 2u) return vec4(s.xy, 0.0, s.z);
    return vec4(s, 0.0);
}
float simplexCorner(vec4 d, ivec4 c) {
    float t = 0.5 - dot(d, d);   // 0.5, not 0.6: in 4D a larger kernel reaches past its simplex (seams)
    if (t <= 0.0) return 0.0;
    t *= t;
    return t * t * dot(grad4(hx4(c)), d);
}
float simplex4(vec4 p) {
    const float F = 0.309016994374947;   // (sqrt(5) - 1) / 4
    const float G = 0.138196601125011;   // (5 - sqrt(5)) / 20
    vec4 i0 = floor(p + (p.x + p.y + p.z + p.w) * F);
    vec4 d0 = p - i0 + (i0.x + i0.y + i0.z + i0.w) * G;
    // rank of each component (how many others it beats); the simplex steps along the largest first
    vec4 r = vec4(0.0);
    if (d0.x > d0.y) r.x += 1.0; else r.y += 1.0;
    if (d0.x > d0.z) r.x += 1.0; else r.z += 1.0;
    if (d0.x > d0.w) r.x += 1.0; else r.w += 1.0;
    if (d0.y > d0.z) r.y += 1.0; else r.z += 1.0;
    if (d0.y > d0.w) r.y += 1.0; else r.w += 1.0;
    if (d0.z > d0.w) r.z += 1.0; else r.w += 1.0;
    vec4 o1 = step(2.5, r), o2 = step(1.5, r), o3 = step(0.5, r);
    ivec4 c0 = ivec4(i0);
    float n = simplexCorner(d0, c0);
    n += simplexCorner(d0 - o1 + G, c0 + ivec4(o1));
    n += simplexCorner(d0 - o2 + 2.0 * G, c0 + ivec4(o2));
    n += simplexCorner(d0 - o3 + 3.0 * G, c0 + ivec4(o3));
    n += simplexCorner(d0 - 1.0 + 4.0 * G, c0 + ivec4(1));
    return 73.6 * n;   // std 0.30, range about -1.2 .. 1.2
}

// Noise at 2D point p that evolves around a circle of radius R (k turns per loop) in the extra two dimensions.
float loopNoise(vec2 p, float R, int k, vec2 seed) {
    return simplex4(vec4(p, seed + R * uCS[k]));
}
// fBm of loopNoise: each octave on its own circle; finer octaves walk a bigger circle (they change faster).
float loopFbm(vec2 p, float R, int oct, float gain, vec2 seed) {
    float a = 0.5, s = 0.0, norm = 0.0;
    const mat2 m = mat2(0.80, 0.60, -0.60, 0.80);
    for (int i = 0; i < 8; i++) {
        if (i >= oct) break;
        s += a * simplex4(vec4(p, seed + vec2(float(i) * 31.7, float(i) * -17.3) + R * uCS[1]));
        norm += a;
        p = m * p * 2.02 + vec2(7.31, -3.17);
        R *= 1.45;
        a *= gain;
    }
    return s / norm;
}

// ---------------------------------------------------------------- colour
vec3 toLin(vec3 c) { return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), step(0.04045, c)); }
vec3 toSrgb(vec3 c) { c = max(c, 0.0); return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(0.0031308, c)); }
vec3 hexs(int h) { return vec3(float((h >> 16) & 255), float((h >> 8) & 255), float(h & 255)) / 255.0; }   // display (sRGB) colour
vec3 hexc(int h) { return toLin(vec3(float((h >> 16) & 255), float((h >> 8) & 255), float(h & 255)) / 255.0); }

// OKLab (Ottosson's published matrices), for gradients that stay saturated through the middle.
vec3 linToOk(vec3 c) {
    vec3 l = mat3(0.4122214708, 0.2119034982, 0.0883024619,
                  0.5363325363, 0.6806995451, 0.2817188376,
                  0.0514459929, 0.1073969566, 0.6299787005) * c;
    l = sign(l) * pow(abs(l), vec3(1.0 / 3.0));
    return mat3(0.2104542553, 1.9779984951, 0.0259040371,
                0.7936177850, -2.4285922050, 0.7827717662,
                -0.0040720468, 0.4505937099, -0.8086757660) * l;
}
vec3 okToLin(vec3 c) {
    vec3 l = mat3(1.0, 1.0, 1.0,
                  0.3963377774, -0.1055613458, -0.0894841775,
                  0.2158037573, -0.0638541728, -1.2914855480) * c;
    l = l * l * l;
    return mat3(4.0767416621, -1.2684380046, -0.0041960863,
                -3.3077115913, 2.6097574011, -0.7034186147,
                0.2309699292, -0.3413193965, 1.7076147010) * l;
}
vec3 mixOk(vec3 a, vec3 b, float t) { return okToLin(mix(linToOk(a), linToOk(b), t)); }

// A smooth spectral weight for dispersion: w in 0..1 runs red -> green -> blue. Summed over evenly spaced samples
// (w = (i + 0.5) / n) it gives about (1, 1, 1) * n / 3; spectralNorm divides that out exactly.
vec3 spectral(float w) {
    return clamp(vec3(1.5 - abs(w * 3.0 - 0.5) * 1.5 - 0.25,
                      1.5 - abs(w * 3.0 - 1.5) * 1.5 - 0.25,
                      1.5 - abs(w * 3.0 - 2.5) * 1.5 - 0.25), 0.0, 1.0);
}

// ---------------------------------------------------------------- paint lookup
vec4 paintAt(vec2 uv) { return texture(uPaint, (uv - uPaintRect.xy) / (uPaintRect.zw - uPaintRect.xy)); }

// ---------------------------------------------------------------- finishing
// Gaussian-ish value from a hash: sum of 4 uniforms, zero mean, unit variance.
float gauss(uint h) {
    float a = u01(h), b = u01(hx(h)), c = u01(hx(h ^ 0x68e31da4u)), d = u01(hx(h ^ 0xb5297a4du));
    return (a + b + c + d - 2.0) * 1.7320508;
}
// Static grain: a fixed per-pixel texture, like the grain of frosted glass or paper. It dithers the gradients for
// the 8-bit delivery and costs almost nothing to encode, because it never moves.
// Why no moving grain: a first master carried moving grain too (seeded by the loop's position on its circle, so it
// still looped exactly). At 40 Mbps x264 dropped most of it in P/B frames (encoded frame steps 0.54 against the
// master's 1.4) and rebuilt it at every keyframe, so the grain pulsed every 2 s and the wrap, itself a keyframe,
// failed the encoded wrap check (2.27 against keyframe steps up to 2.19). Static grain removes the pulse.
float grainStatic(vec2 px) { return gauss(hx2(ivec2(px))); }
// Grain in display space, strongest in the mid tones (like film).
vec3 finish(vec3 srgb, vec2 px, float staticAmt) {
    float l = dot(srgb, vec3(0.2126, 0.7152, 0.0722));
    float mid = 0.35 + 0.65 * smoothstep(0.0, 0.25, l) * (1.0 - 0.55 * smoothstep(0.6, 1.0, l));
    return srgb + staticAmt * grainStatic(px) * mid * uGrain;
}
float vignette(vec2 uv, float amt) {
    vec2 d = (uv - 0.5) * vec2(1.0, 0.85);
    return 1.0 - amt * smoothstep(0.25, 0.85, length(d) * 1.25);
}
