// Per-(sub)sample shading of one GS draw, shared by gs_tile_raster.comp (compute) and gs_hw.frag (the GPU's raster,
// ficha gs-hibrido-b): the draw records, then the PS2 color, Z and fog of one sample and its texture fetch.
// Expects gs_common.glsl and binding staging[] (deferred uploads) before it.

struct SpriteDraw
{
    int drawX0, drawY0, drawW, drawH;
    int unclippedX0, unclippedY0, uBaseFixed, uStepFixed;
    float v0f, v1f, invH;
    uint zVal;
    uint rgba;
    uint fogAndColor;
    uint frameInfo;   // fbpBlock(14) | fbw(6) | fpsm(6) | tme(1) | abe(1) | pabe(1) | fba(1) | fge(1) | linear(1)
    uint fbmsk;
    uint depthInfo;   // zbpBlock(14) | zpsm(6) | zmask(1)
    uint testLo;
    uint alphaLo;
    uint alphaFix;
    uint tbp0;
    uint texMeta;     // tbw(6) | tpsm(6) | tfx(2) | tcc(1) | csm(1) | csa(5) | cpsm(6)
    uint texDim;      // texW(16) | texH(16)
    uint clampLo;
    uint clampHi;
    uint texaPacked;
    uint stagingTexOff;
    uint stagingTexRect;
};

struct TriangleDraw
{
    ivec4 bounds;     // minX, minY, width, height
    ivec4 vx, vy;     // x0, x1, x2, winding
    vec4 s, t, q;
    vec4 uv01;
    vec4 uv2_pad;
    double z0, z1, z2, invArea;
    uvec4 rgba;       // c0, c1, c2, fog0|fog1|fog2
    uint fogColor;
    uint frameInfo;
    uint fbmsk;
    uint depthInfo;   // zbpBlock(14) | zpsm(6) | zmask(1) | iip(1) | fst(1)
    uint testLo;
    uint alphaLo;
    uint alphaFix;
    uint tbp0;
    uint texMeta;
    uint texDim;
    uint clampLo;
    uint clampHi;
    uint texaPacked;
    uint pad0, pad1, hdSubRect;
    double invAreaSample; // mode B: invArea / S^2, divided on the CPU
};

// One shaded sample: what writeGsPixel (compute) or the ROP output (fragment) needs, plus the texture request that
// gsTexture() resolves once for both primitive kinds (one texel sampler in the shader, not one per kind).
struct GsShade
{
    uint zVal;
    ivec4 color;
    uint fog;
    ivec3 fogColor;
    uint frameInfo, fbmsk, depthInfo, testLo, alphaLo, alphaFix;
    uint tbp0, texMeta, texDim, clampLo, clampHi, texaPacked, stagingTexOff, stagingTexRect;
    int u0, v0, vField;
    uint fx4, fy4;
    float fx, fy;
    int texMode; // 0 point, 1 sprite bilinear (fixed point), 2 triangle bilinear (float), 3 field blend
};

// Edge values in exact integers: vertices are 12.4 (< 2^16), times S <= 8, so both operands stay below 2^20 and the
// value below 2^41, where the double math was exact too. Same values, without the fp64 unit in every iteration.
int64_t cross2d(ivec2 a, ivec2 b)
{
    return int64_t(a.x) * int64_t(b.y) - int64_t(a.y) * int64_t(b.x);
}

bool covered(int64_t value, ivec2 edge)
{
    return value > int64_t(0) || (value == int64_t(0) && (edge.y < 0 || (edge.y == 0 && edge.x > 0)));
}

// Single unified texel sampler so the compiler emits readVram/lookupClut only once instead of 9x.
uint sampleUnifiedTexel(uint tbp0, uint tbw, uint tpsm, int texW, int texH,
                        uint clampLo, uint clampHi, uint texaPacked,
                        uint cpsm, uint csm, uint csa,
                        uint stagingTexOff, uint stagingTexRect, int u, int v)
{
    uint wrapU = clampLo & 3u;
    uint wrapV = (clampLo >> 2u) & 3u;
    uint minU = (clampLo >> 4u) & 0x3FFu;
    uint maxU = (clampLo >> 14u) & 0x3FFu;
    uint minV = ((clampLo >> 24u) & 0xFFu) | ((clampHi & 3u) << 8u);
    uint maxV = (clampHi >> 2u) & 0x3FFu;
    int su = wrapTexCoord(u, texW, wrapU, minU, maxU);
    int sv = wrapTexCoord(v, texH, wrapV, minV, maxV);

    if ((stagingTexOff & 0x80000000u) != 0u)
    {
        uint baseWord = (stagingTexOff & 0x7FFFFFFFu) >> 2u;
        uint dsax = stagingTexRect & 0x7FFu;
        uint dsay = (stagingTexRect >> 11u) & 0x7FFu;
        uint rrw  = (stagingTexRect >> 22u) & 0x3FFu;
        return staging[baseWord + (uint(sv) - dsay) * rrw + (uint(su) - dsax)];
    }

#if defined(GS_SAMPLE) && defined(GS_STUDY_FBTEX) // estudo 18, medida 3 (a study build only, mode B): a page with a plane
    uint raw = readSampleFb(tpsm, tbp0, max(tbw, 1u), uint(su), uint(sv)); // gives this subsample's copy, not the 1x word
#else
    uint raw = readVram(tpsm, tbp0, max(tbw, 1u), uint(su), uint(sv));
#endif
    if (tpsm == PSM_CT32 || tpsm == PSM_Z32 || tpsm == PSM_CT24 || tpsm == PSM_Z24)
        return applyTexa(texaPacked, tpsm, raw);
    if (tpsm == PSM_CT16 || tpsm == PSM_CT16S || tpsm == PSM_Z16 || tpsm == PSM_Z16S)
        return applyTexa(texaPacked, tpsm, rgba5551To8888(raw));
    if (tpsm == PSM_T8 || tpsm == PSM_T8H || tpsm == PSM_T4 || tpsm == PSM_T4HL || tpsm == PSM_T4HH)
        return lookupClut(texaPacked, raw, cpsm, csm, csa, tpsm);
    return 0xFFFF00FFu;
}

// Mode B sprite coverage of subsample (si, sj) of 1x pixel (lx, ly) of the span (relative to drawX0/drawY0). Edge
// fractions (alphaLo bits 8..23, 1/16 px): f0 > 0 adds the pixel left/above the 1x span, which only its later
// subsamples reach; f1 > 0 trims the span's last pixel. Clamps lx/ly to the span: texture coordinates stay the 1x
// pixel's.
bool gsSpriteSampleCovers(uint alphaLo, int drawW, int drawH, int si, int sj, int S, inout int lx, inout int ly)
{
    uint edges = alphaLo >> 8u;
    int f0x = int(edges & 15u), f0y = int((edges >> 4u) & 15u);
    int f1x = int((edges >> 8u) & 15u), f1y = int((edges >> 12u) & 15u);
    int lastX = drawW - 1, lastY = drawH - 1;
    bool inX = (lx >= 0 && lx < lastX) || (lx == lastX && (f1x == 0 || 16 * si < f1x * S)) ||
               (lx == -1 && f0x != 0 && f0x * S <= 16 * si);
    bool inY = (ly >= 0 && ly < lastY) || (ly == lastY && (f1y == 0 || 16 * sj < f1y * S)) ||
               (ly == -1 && f0y != 0 && f0y * S <= 16 * sj);
    lx = clamp(lx, 0, lastX);
    ly = clamp(ly, 0, lastY);
    return inX && inY;
}

void gsShadeSpriteTex(SpriteDraw d, int lx, int row, bool linear, bool fieldBlend, inout GsShade s)
{
    float ty = (float(row - d.unclippedY0) + 0.5) * d.invH;
    float texVf = d.v0f + (d.v1f - d.v0f) * ty;
    int vFixed = int((texVf - (linear ? 0.5 : 0.0)) * 65536.0);
    int uCur = d.uBaseFixed + lx * d.uStepFixed;
    s.u0 = uCur >> 16;
    s.v0 = vFixed >> 16;
    s.fx4 = uint((uCur >> 12) & 15);
    s.fy4 = uint((vFixed >> 12) & 15);
    if (linear && (s.fx4 != 0u || s.fy4 != 0u))
        s.texMode = 1;
    // Field blend (game option, texMeta bit 27, nearest only): also the row the other interlace field
    // shows, half a line toward the lower v (a flipped sprite stays inside itself).
    if (fieldBlend)
    {
        float tyField = float(row - d.unclippedY0 + (d.v1f < d.v0f ? 1 : 0)) * d.invH;
        s.vField = int((d.v0f + (d.v1f - d.v0f) * tyField) * 65536.0) >> 16;
        if (s.vField != s.v0)
            s.texMode = 3;
    }
}

// Sprite pixel (lx, ly) of the span; row = the 1x screen row the texture v is taken at.
void gsShadeSprite(SpriteDraw d, int lx, int ly, int row, inout GsShade s)
{
    s.zVal = d.zVal;
    s.color = unpackRgba(d.rgba);
    s.fog = d.fogAndColor & 0xFFu;
    s.fogColor = ivec3((d.fogAndColor >> 8u) & 0xFFu, (d.fogAndColor >> 16u) & 0xFFu, (d.fogAndColor >> 24u) & 0xFFu);
    s.frameInfo = d.frameInfo;
    s.fbmsk = d.fbmsk;
    s.depthInfo = d.depthInfo;
    s.testLo = d.testLo;
    s.alphaLo = d.alphaLo;
    s.alphaFix = d.alphaFix;

    if (((s.frameInfo >> 26u) & 1u) != 0u)
    {
        bool linear = ((s.frameInfo >> 31u) & 1u) != 0u;
        s.tbp0 = d.tbp0;
        s.texMeta = d.texMeta;
        s.texDim = d.texDim;
        s.clampLo = d.clampLo;
        s.clampHi = d.clampHi;
        s.texaPacked = d.texaPacked;
        s.stagingTexOff = d.stagingTexOff;
        s.stagingTexRect = d.stagingTexRect;
        gsShadeSpriteTex(d, lx, row, linear, ((s.texMeta >> 27u) & 1u) != 0u, s);
    }
}

#ifdef GS_SHADE_FP32_WEIGHTS
// float(cross2d(a, b) * invArea) in fp32 only: each product of two grid coordinates (< 2^24) is exact as a pair by fma,
// the edge is their exact sum, and the weight carries the product error, so it rounds like the compute's fp64 weight.
float gsWeightPair(ivec2 a, ivec2 b, float ih, float il)
{
    precise float p1 = float(a.x) * float(b.y), q1 = fma(float(a.x), float(b.y), -p1);
    precise float p2 = -float(a.y) * float(b.x), q2 = fma(-float(a.y), float(b.x), -p2);
    precise float s = p1 + p2, t = s - p1, se = (p1 - (s - t)) + (p2 - t); // two-sum
    precise float lo = se + (q1 + q2);
    precise float eh = s + lo, el = lo - (eh - s);
    precise float w = eh * ih, err = fma(eh, ih, -w);
    return w + (err + (eh * il + el * ih));
}

#ifdef GS_SHADE_Z_PAIRS
// gsWeightPair before its last rounding: the weight as an fp32 pair (hi, lo), about 48 bits.
vec2 gsWeightPair2(ivec2 a, ivec2 b, float ih, float il)
{
    precise float p1 = float(a.x) * float(b.y), q1 = fma(float(a.x), float(b.y), -p1);
    precise float p2 = -float(a.y) * float(b.x), q2 = fma(-float(a.y), float(b.x), -p2);
    precise float s = p1 + p2, t = s - p1, se = (p1 - (s - t)) + (p2 - t);
    precise float lo = se + (q1 + q2);
    precise float eh = s + lo, el = lo - (eh - s);
    precise float w = eh * ih, err = fma(eh, ih, -w);
    return vec2(w, err + (eh * il + el * ih));
}

vec2 gsPairMul(vec2 a, vec2 b)
{
    precise float p = a.x * b.x;
    precise float e = fma(a.x, b.x, -p) + (a.x * b.y + a.y * b.x);
    precise float s = p + e;
    return vec2(s, e - (s - p));
}

vec2 gsPairAdd(vec2 a, vec2 b)
{
    precise float s = a.x + b.x, t = s - a.x;
    precise float e = ((a.x - (s - t)) + (b.x - t)) + (a.y + b.y);
    precise float h = s + e;
    return vec2(h, e - (h - s));
}

// The fp64 path's uint(clamp(z2 + (z0 - z2) * w0 + (z1 - z2) * w1)) from fp32 pairs (vZ, vZ1: gs_hw.vert), about
// 2^-13 off at 2^32: sure = false within 1/256 of an integer, where the floor may differ from fp64's (the caller
// then takes fp64). A flat Z (z0 = z1 = z2) is z2 itself, as in fp64.
uint gsZPairs(vec2 w0, vec2 w1, out bool sure)
{
    vec2 z = gsPairAdd(gsPairAdd(vZ.xy, gsPairMul(vZ.zw, w0)), gsPairMul(vZ1, w1));
    float r = round(z.x);
    precise float off = (z.x - r) + z.y; // z - r; z.x - r is exact this close
    sure = abs(off) >= 1.0 / 256.0 || (vZ.zw == vec2(0.0) && vZ1 == vec2(0.0));
    const int64_t f = int64_t(r) + (off < 0.0 ? -1 : 0);
    return uint(clamp(f, int64_t(0), int64_t(4294967295u)));
}
#endif
#endif

// Exact PS2 integer Z only (Estudo 19 passo 2): flat-Z skips weights entirely; sloped-Z uses fp32 pairs when
// available and only touches int64/fp64 on the <0.5% boundary samples where !zSure.
uint gsExactTriangleZ(TriangleDraw d, ivec2 p, ivec2 a, ivec2 b, ivec2 c, double invArea, vec2 inv)
{
    int winding = d.vx.w;
    ivec2 d0 = (c - b) * winding;
    ivec2 d1 = (a - c) * winding;
#if defined(GS_SHADE_FP32_WEIGHTS) && defined(GS_SHADE_Z_PAIRS)
    if (vZ.zw == vec2(0.0) && vZ1 == vec2(0.0))
        return uint(clamp(d.z2, 0.0lf, 4294967295.0lf));
    bool zSure;
    uint zv = gsZPairs(gsWeightPair2(d0, p - b, inv.x, inv.y), gsWeightPair2(d1, p - c, inv.x, inv.y), zSure);
    if (zSure)
        return zv;
#endif
    precise double weight0 = double(cross2d(d0, p - b)) * invArea;
    precise double weight1 = double(cross2d(d1, p - c)) * invArea;
    precise double z = d.z2 + (d.z0 - d.z2) * weight0 + (d.z1 - d.z2) * weight1;
    return uint(clamp(z, 0.0lf, 4294967295.0lf));
}

// Triangle sample at p (1/16 px of the sample grid) with vertices a, b, c on the same grid and invArea matching it.
// False when testCoverage and the sample is outside (the compute's coverage; the fragment path takes the raster's,
// which matches it, and does not discard: a shader that may discard loses the early depth test).
#ifdef GS_SHADE_FP32_WEIGHTS
// inv: invArea as an fp32 pair (hi, lo), made once per triangle by gs_hw.vert; invArea itself only feeds Z.
bool gsShadeTriangle(TriangleDraw d, ivec2 p, ivec2 a, ivec2 b, ivec2 c, double invArea, vec2 inv, bool testCoverage,
                     inout GsShade s)
#else
bool gsShadeTriangle(TriangleDraw d, ivec2 p, ivec2 a, ivec2 b, ivec2 c, double invArea, bool testCoverage, inout GsShade s)
#endif
{
    int winding = d.vx.w;
    ivec2 d0 = (c - b) * winding;
    ivec2 d1 = (a - c) * winding;
    ivec2 d2 = (b - a) * winding;
#ifdef GS_SHADE_FP32_WEIGHTS // gs_hw.frag: fp32 weights rounded like fp64 (ataque 1.9-2.7 ms, fp64 3.8-4.0)
    if (testCoverage)
    {
        int64_t e0i = cross2d(d0, p - b);
        int64_t e1i = cross2d(d1, p - c);
        int64_t e2i = cross2d(d2, p - a);
        if (!covered(e0i, d0) || !covered(e1i, d1) || !covered(e2i, d2))
            return false;
    }
    // Texel and alpha-test edges then flip where the compute's do.
    precise float ih = inv.x, il = inv.y;
    precise float w0 = gsWeightPair(d0, p - b, ih, il);
    precise float w1 = gsWeightPair(d1, p - c, ih, il);
    precise float w2 = gsWeightPair(d2, p - a, ih, il);
#ifdef GS_SHADE_Z_PAIRS
    s.zVal = gsExactTriangleZ(d, p, a, b, c, invArea, inv);
#else
    precise double weight0 = double(cross2d(d0, p - b)) * invArea;
    precise double weight1 = double(cross2d(d1, p - c)) * invArea;
    precise double z = d.z2 + (d.z0 - d.z2) * weight0 + (d.z1 - d.z2) * weight1;
    s.zVal = uint(clamp(z, 0.0lf, 4294967295.0lf));
#endif
#else
    int64_t e0i = cross2d(d0, p - b);
    int64_t e1i = cross2d(d1, p - c);
    int64_t e2i = cross2d(d2, p - a);
    if (testCoverage && (!covered(e0i, d0) || !covered(e1i, d1) || !covered(e2i, d2)))
        return false;
    precise double e0 = double(e0i);
    precise double e1 = double(e1i);
    precise double e2 = double(e2i);

    precise double weight0 = e0 * invArea;
    precise double weight1 = e1 * invArea;
    precise float w0 = float(weight0);
    precise float w1 = float(weight1);
    precise float w2 = float(e2 * invArea);
    precise double z = d.z2 + (d.z0 - d.z2) * weight0 + (d.z1 - d.z2) * weight1;
    s.zVal = uint(clamp(z, 0.0lf, 4294967295.0lf));
#endif

    s.frameInfo = d.frameInfo;
    s.fbmsk = d.fbmsk;
    s.depthInfo = d.depthInfo;
    s.testLo = d.testLo;
    s.alphaLo = d.alphaLo;
    s.alphaFix = d.alphaFix;

    bool iip = ((s.depthInfo >> 21u) & 1u) != 0u;
    bool fst = ((s.depthInfo >> 22u) & 1u) != 0u;
    ivec4 c0 = unpackRgba(d.rgba.x);
    ivec4 c1 = unpackRgba(d.rgba.y);
    ivec4 c2 = unpackRgba(d.rgba.z);
    if (iip)
    {
        precise vec4 cf = vec4(c2) + vec4(c0 - c2) * w0 + vec4(c1 - c2) * w1;
        s.color = clamp(ivec4(cf), 0, 255);
    }
    else
    {
        s.color = c2;
    }
    s.fog = uint(clamp(int(float((d.rgba.w >> 16u) & 255u) +
                           float(int(d.rgba.w & 255u) - int((d.rgba.w >> 16u) & 255u)) * w0 +
                           float(int((d.rgba.w >> 8u) & 255u) - int((d.rgba.w >> 16u) & 255u)) * w1), 0, 255));
    s.fogColor = ivec3(d.fogColor & 255u, (d.fogColor >> 8u) & 255u, (d.fogColor >> 16u) & 255u);

    if (((s.frameInfo >> 26u) & 1u) != 0u)
    {
        bool linear = ((s.frameInfo >> 31u) & 1u) != 0u;
        s.tbp0 = d.tbp0;
        s.texMeta = d.texMeta;
        s.texDim = d.texDim;
        s.clampLo = d.clampLo;
        s.clampHi = d.clampHi;
        s.texaPacked = d.texaPacked;
        int texW = int(s.texDim & 0xFFFFu);
        int texH = int(s.texDim >> 16u);

        precise float texUf, texVf;
        if (fst)
        {
            uint iu = uint(d.uv01.x * w0 + d.uv01.z * w1 + d.uv2_pad.x * w2) & 0xFFFFu;
            uint iv = uint(d.uv01.y * w0 + d.uv01.w * w1 + d.uv2_pad.y * w2) & 0xFFFFu;
            texUf = float(iu) / 16.0;
            texVf = float(iv) / 16.0;
        }
        else
        {
            precise float is = d.s.x * w0 + d.s.y * w1 + d.s.z * w2;
            precise float it = d.t.x * w0 + d.t.y * w1 + d.t.z * w2;
            precise float iq = d.q.x * w0 + d.q.y * w1 + d.q.z * w2;
            precise float invQ = 1.0 / (abs(iq) > 1.0e-8 ? iq : 1.0);
            texUf = is * invQ * float(texW);
            texVf = it * invQ * float(texH);
        }

        if (!linear)
        {
            s.u0 = int(floor(texUf)); // floor, not toward zero: negative STQ coordinates
            s.v0 = int(floor(texVf));
        }
        else
        {
            precise float su = texUf - 0.5;
            precise float sv = texVf - 0.5;
            s.u0 = int(floor(su));
            s.v0 = int(floor(sv));
            s.fx = su - float(s.u0);
            s.fy = sv - float(s.v0);
            s.texMode = 2;
        }
    }
    return true;
}

#ifdef GS_HW_TEXCACHE
// The cached texture's atlas rect (set by gs_hw.frag per draw); the wrap stays here, the rect holds
// texels (0..w-1, 0..h-1) already through CLUT and TEXA.
ivec2 gsTexOrigin;
uint gsCachedTexel(GsShade s, int texW, int texH, int u, int v)
{
    uint wrapU = s.clampLo & 3u, wrapV = (s.clampLo >> 2u) & 3u;
    uint minU = (s.clampLo >> 4u) & 0x3FFu, maxU = (s.clampLo >> 14u) & 0x3FFu;
    uint minV = ((s.clampLo >> 24u) & 0xFFu) | ((s.clampHi & 3u) << 8u), maxV = (s.clampHi >> 2u) & 0x3FFu;
    ivec2 t = ivec2(wrapTexCoord(u, texW, wrapU, minU, maxU), wrapTexCoord(v, texH, wrapV, minV, maxV));
#ifdef GS_HW_SAMPLER
    return packUnorm4x8(texelFetch(gsTexSmp, gsTexOrigin + t, 0));
#else
    return packUnorm4x8(imageLoad(gsTexImg, gsTexOrigin + t));
#endif
}
#ifdef GS_HW_SAMPLER
// The sampler's bilinear reads texels u0..u0+1 x v0..v0+1 of the atlas as they are: only where the wrap maps them to
// themselves inside the texture's rect (past it the atlas holds another texture).
bool gsTapsInside(GsShade s, int texW, int texH)
{
    uint wrapU = s.clampLo & 3u, wrapV = (s.clampLo >> 2u) & 3u;
    if (wrapU == 3u || wrapV == 3u)
        return false;
    int loU = wrapU == 2u ? int((s.clampLo >> 4u) & 0x3FFu) : 0;
    int hiU = wrapU == 2u ? min(int((s.clampLo >> 14u) & 0x3FFu), texW - 1) : texW - 1;
    int loV = wrapV == 2u ? int(((s.clampLo >> 24u) & 0xFFu) | ((s.clampHi & 3u) << 8u)) : 0;
    int hiV = wrapV == 2u ? min(int((s.clampHi >> 2u) & 0x3FFu), texH - 1) : texH - 1;
    return s.u0 >= loU && s.u0 + 1 <= hiU && s.v0 >= loV && s.v0 + 1 <= hiV;
}
#endif
#endif

// Texture fetch, filter and TFX combine of a shaded sample (when its draw has TME).
void gsTexture(inout GsShade s)
{
    if (((s.frameInfo >> 26u) & 1u) == 0u)
        return;
    uint tbw = max(s.texMeta & 0x3Fu, 1u);
    uint tpsm = (s.texMeta >> 6u) & 0x3Fu;
    uint tfx = (s.texMeta >> 12u) & 3u;
    uint tcc = (s.texMeta >> 14u) & 1u;
    uint csm = (s.texMeta >> 15u) & 1u;
    uint csa = (s.texMeta >> 16u) & 0x1Fu;
    uint cpsm = (s.texMeta >> 21u) & 0x3Fu;
    int texW = int(s.texDim & 0xFFFFu);
    int texH = int(s.texDim >> 16u);

    ivec4 texColor;
    int tapCount = (s.texMode == 1 || s.texMode == 2) ? 4 : (s.texMode == 3 ? 2 : 1);
#if defined(GS_HW_SAMPLER) && defined(GS_HW_TEXCACHE)
    const bool smp = (s.texMode == 1 || s.texMode == 2) && gsTapsInside(s, texW, texH);
    if (smp)
        tapCount = 0; // the sampler's one fetch below
#endif
    uint taps[4];
    for (int tap = 0; tap < tapCount; ++tap)
    {
        int du = tap & 1;
        int dv = tap >> 1;
#if defined(GS_HW_TEXCACHE) // the texel from the texture atlas (decoded by gs_hw_texdecode)
        taps[tap] = gsCachedTexel(s, texW, texH, s.texMode == 3 ? s.u0 : s.u0 + du,
                                  s.texMode == 3 ? (tap == 0 ? s.v0 : s.vField) : s.v0 + dv);
#elif defined(GS_HW_TEXIMG) // bench only (estudo C): the texel from an RGBA8 image; cost only, the image holds raw VRAM words
        taps[tap] = packUnorm4x8(imageLoad(gsTexImg, ivec2(s.texMode == 3 ? s.u0 : s.u0 + du,
                                                            s.texMode == 3 ? (tap == 0 ? s.v0 : s.vField) : s.v0 + dv) & 1023));
#else
        taps[tap] = sampleUnifiedTexel(s.tbp0, tbw, tpsm, texW, texH,
                                       s.clampLo, s.clampHi, s.texaPacked,
                                       cpsm, csm, csa,
                                       s.stagingTexOff, s.stagingTexRect,
                                       s.texMode == 3 ? s.u0 : s.u0 + du,
                                       s.texMode == 3 ? (tap == 0 ? s.v0 : s.vField) : s.v0 + dv);
#endif
    }

#if defined(GS_HW_SAMPLER) && defined(GS_HW_TEXCACHE)
    // Ficha imagem-autoridade passo 5: the hardware's bilinear (its weight precision, not the PS2's 4 bits); the taps
    // past the rect take the PS2's taps and weights below.
    if (smp)
    {
        const vec2 f = s.texMode == 1 ? vec2(s.fx4, s.fy4) * 0.0625 : vec2(s.fx, s.fy);
#ifdef GS_HW_GAME
        const vec2 invAtlas = vec2(1.0 / 4096.0);
#else
        const vec2 invAtlas = 1.0 / vec2(textureSize(gsTexSmp, 0));
#endif
        texColor = ivec4(textureLod(gsTexSmp, (vec2(gsTexOrigin) + vec2(s.u0, s.v0) + f + 0.5) * invAtlas, 0.0) * 255.0 + 0.5);
    }
    else
#endif
    if (s.texMode == 1)
    {
        uint ifx4 = 16u - s.fx4;
        uint ify4 = 16u - s.fy4;
        uint w00 = ifx4 * ify4, w10 = s.fx4 * ify4, w01 = ifx4 * s.fy4, w11 = s.fx4 * s.fy4;
        uint tr = ((taps[0] & 0xFFu) * w00 + (taps[1] & 0xFFu) * w10 + (taps[2] & 0xFFu) * w01 + (taps[3] & 0xFFu) * w11 + 128u) >> 8u;
        uint tg = (((taps[0] >> 8u) & 0xFFu) * w00 + ((taps[1] >> 8u) & 0xFFu) * w10 + ((taps[2] >> 8u) & 0xFFu) * w01 + ((taps[3] >> 8u) & 0xFFu) * w11 + 128u) >> 8u;
        uint tb = (((taps[0] >> 16u) & 0xFFu) * w00 + ((taps[1] >> 16u) & 0xFFu) * w10 + ((taps[2] >> 16u) & 0xFFu) * w01 + ((taps[3] >> 16u) & 0xFFu) * w11 + 128u) >> 8u;
        uint ta = (((taps[0] >> 24u) & 0xFFu) * w00 + ((taps[1] >> 24u) & 0xFFu) * w10 + ((taps[2] >> 24u) & 0xFFu) * w01 + ((taps[3] >> 24u) & 0xFFu) * w11 + 128u) >> 8u;
        texColor = ivec4(int(tr), int(tg), int(tb), int(ta));
    }
    else if (s.texMode == 3)
    {
        // Same integer rule as blendFieldTexels() in ps2_gs_common.h.
        ivec4 fa = unpackRgba(taps[0]);
        ivec4 fb = unpackRgba(taps[1]);
        int ws = fa.a + fb.a;
        if (tcc != 0u && ws != 0)
            texColor = ivec4((fa.rgb * fa.a + fb.rgb * fb.a + ivec3(ws >> 1)) / ws, (ws + 1) >> 1);
        else
            texColor = (fa + fb + ivec4(1)) >> 1;
    }
    else if (s.texMode == 2)
    {
        vec4 c00 = vec4(unpackRgba(taps[0]));
        vec4 c10 = vec4(unpackRgba(taps[1]));
        vec4 c01 = vec4(unpackRgba(taps[2]));
        vec4 c11 = vec4(unpackRgba(taps[3]));
        precise vec4 top = c00 + (c10 - c00) * s.fx;
        precise vec4 bottom = c01 + (c11 - c01) * s.fx;
        precise vec4 filtered = top + (bottom - top) * s.fy + vec4(0.5);
        texColor = clamp(ivec4(filtered), 0, 255);
    }
    else
    {
        texColor = unpackRgba(taps[0]);
    }
    s.color = combineTex(tfx, tcc, s.color, texColor);
}

#ifdef GS_HW_FRAG_FILTERS
vec4 gsFetchAtlasTexelF(GsShade s, int texW, int texH, int u, int v)
{
    return vec4(unpackRgba(gsCachedTexel(s, texW, texH, u, v)));
}

bool gsIsBinaryMask4(float a0, float a1, float a2, float a3)
{
    return (a0 <= 1.0 || a0 >= 120.0) && (a1 <= 1.0 || a1 >= 120.0) &&
           (a2 <= 1.0 || a2 >= 120.0) && (a3 <= 1.0 || a3 >= 120.0) &&
           min(min(a0, a1), min(a2, a3)) <= 1.0 && max(max(a0, a1), max(a2, a3)) >= 120.0;
}

bool gsTryHardwareBilinear(int texW, int texH, vec2 sampleUv, vec2 gradX, vec2 gradY, bool useGrad,
                           bool useAlpha, uint wrapU, uint wrapV, out ivec4 outColor)
{
    outColor = ivec4(0);
    if (wrapU > 1u || wrapV > 1u)
        return false;
    vec2 footprint = useGrad ? (abs(gradX) + abs(gradY)) : vec2(1.0);
    if (useAlpha && (footprint.x > 1.0 || footprint.y > 1.0))
        return false;
    vec2 margin = max(vec2(1.0), footprint * 0.5 + 0.5);
    if (sampleUv.x < margin.x || sampleUv.x > float(texW) - margin.x ||
        sampleUv.y < margin.y || sampleUv.y > float(texH) - margin.y)
        return false;
    vec2 sz = vec2(textureSize(gsTexSmp, 0));
    vec2 normUv = (vec2(gsTexOrigin) + sampleUv) / sz;
    if (useAlpha)
    {
        vec4 a4 = textureGather(gsTexSmp, normUv, 3);
        float minA = min(min(a4.x, a4.y), min(a4.z, a4.w));
        float maxA = max(max(a4.x, a4.y), max(a4.z, a4.w));
        if (maxA - minA >= 0.002)
            return false;
    }
    vec4 smp = useGrad ? textureGrad(gsTexSmp, normUv, gradX / sz, gradY / sz)
                       : textureLod(gsTexSmp, normUv, 0.0);
    outColor = clamp(ivec4(smp * 255.0 + 0.5), 0, 255);
    return true;
}

ivec4 gsAlphaWeighted2x2(vec4 c00, vec4 c10, vec4 c01, vec4 c11, vec2 f, bool useAlpha, bool snapCutout)
{
    float ifx = 1.0 - f.x, ify = 1.0 - f.y;
    float w00 = ifx * ify, w10 = f.x * ify, w01 = ifx * f.y, w11 = f.x * f.y;
    float a = c00.a * w00 + c10.a * w10 + c01.a * w01 + c11.a * w11;
    vec3 rgb;
    if (useAlpha)
    {
        float wa00 = w00 * c00.a, wa10 = w10 * c10.a, wa01 = w01 * c01.a, wa11 = w11 * c11.a;
        float swa = wa00 + wa10 + wa01 + wa11;
        rgb = swa > 1.0e-4 ? (c00.rgb * wa00 + c10.rgb * wa10 + c01.rgb * wa01 + c11.rgb * wa11) / swa
                           : (c00.rgb * w00 + c10.rgb * w10 + c01.rgb * w01 + c11.rgb * w11);
        if (snapCutout && gsIsBinaryMask4(c00.a, c10.a, c01.a, c11.a))
        {
            float maxA = max(max(c00.a, c10.a), max(c01.a, c11.a));
            a = (a >= 0.5 * maxA) ? maxA : 0.0;
        }
    }
    else
    {
        rgb = c00.rgb * w00 + c10.rgb * w10 + c01.rgb * w01 + c11.rgb * w11;
    }
    return clamp(ivec4(vec4(rgb, a) + 0.5), 0, 255);
}

ivec4 gsFilterBilinear(GsShade s, int texW, int texH, vec2 uv, vec2 gradX, vec2 gradY, bool useAlpha, bool snapCutout)
{
    uint wrapU = s.clampLo & 3u, wrapV = (s.clampLo >> 2u) & 3u;
    ivec4 hwColor;
    if (gsTryHardwareBilinear(texW, texH, uv, gradX, gradY, true, useAlpha, wrapU, wrapV, hwColor))
        return hwColor;
    vec2 su = uv - 0.5;
    ivec2 i0 = ivec2(floor(su));
    vec2 f = su - vec2(i0);
    vec4 c00 = gsFetchAtlasTexelF(s, texW, texH, i0.x, i0.y);
    vec4 c10 = gsFetchAtlasTexelF(s, texW, texH, i0.x + 1, i0.y);
    vec4 c01 = gsFetchAtlasTexelF(s, texW, texH, i0.x, i0.y + 1);
    vec4 c11 = gsFetchAtlasTexelF(s, texW, texH, i0.x + 1, i0.y + 1);
    return gsAlphaWeighted2x2(c00, c10, c01, c11, f, useAlpha, snapCutout);
}

ivec4 gsFilterSharpBilinear(GsShade s, int texW, int texH, vec2 uv, vec2 uvDeriv, bool useAlpha, bool snapCutout)
{
    uint wrapU = s.clampLo & 3u, wrapV = (s.clampLo >> 2u) & 3u;
    vec2 scale = max(vec2(1.0) / max(uvDeriv, vec2(1.0e-4)), vec2(1.0));
    vec2 su = uv - 0.5;
    ivec2 i0 = ivec2(floor(su));
    vec2 f = su - vec2(i0);
    vec2 sf = clamp((f - 0.5) * scale + 0.5, 0.0, 1.0);
    ivec4 hwColor;
    if (gsTryHardwareBilinear(texW, texH, vec2(i0) + sf + 0.5, vec2(0.0), vec2(0.0), false, useAlpha, wrapU, wrapV, hwColor))
        return hwColor;
    vec4 c00 = gsFetchAtlasTexelF(s, texW, texH, i0.x, i0.y);
    vec4 c10 = gsFetchAtlasTexelF(s, texW, texH, i0.x + 1, i0.y);
    vec4 c01 = gsFetchAtlasTexelF(s, texW, texH, i0.x, i0.y + 1);
    vec4 c11 = gsFetchAtlasTexelF(s, texW, texH, i0.x + 1, i0.y + 1);
    return gsAlphaWeighted2x2(c00, c10, c01, c11, sf, useAlpha, snapCutout);
}

vec4 gsCatmullRomWeights(float t)
{
    float t2 = t * t, t3 = t2 * t;
    return vec4(
        -0.5 * t + t2 - 0.5 * t3,
        1.0 - 2.5 * t2 + 1.5 * t3,
        0.5 * t + 2.0 * t2 - 1.5 * t3,
        -0.5 * t2 + 0.5 * t3);
}

ivec4 gsFilterBicubic(GsShade s, int texW, int texH, vec2 uv, bool useAlpha, bool snapCutout)
{
    vec2 su = uv - 0.5;
    ivec2 i0 = ivec2(floor(su));
    vec2 f = su - vec2(i0);
    vec4 wx = gsCatmullRomWeights(f.x);
    vec4 wy = gsCatmullRomWeights(f.y);
    vec3 rgbAcc = vec3(0.0);
    float aAcc = 0.0;
    vec3 minRgb = vec3(255.0), maxRgb = vec3(0.0);
    float minA = 255.0, maxA = 0.0;
    bool centerBinary = true;
    for (int dy = -1; dy <= 2; ++dy)
    {
        float wyi = (dy == -1) ? wy.x : (dy == 0 ? wy.y : (dy == 1 ? wy.z : wy.w));
        for (int dx = -1; dx <= 2; ++dx)
        {
            float wxi = (dx == -1) ? wx.x : (dx == 0 ? wx.y : (dx == 1 ? wx.z : wx.w));
            float w = wxi * wyi;
            vec4 c = gsFetchAtlasTexelF(s, texW, texH, i0.x + dx, i0.y + dy);
            if (dx >= 0 && dx <= 1 && dy >= 0 && dy <= 1)
            {
                minRgb = min(minRgb, c.rgb);
                maxRgb = max(maxRgb, c.rgb);
                minA = min(minA, c.a);
                maxA = max(maxA, c.a);
                if (c.a > 1.0 && c.a < 120.0)
                    centerBinary = false;
            }
            aAcc += w * c.a;
            rgbAcc += w * (useAlpha ? c.rgb * c.a : c.rgb);
        }
    }
    float a = clamp(aAcc, minA, maxA);
    if (useAlpha && snapCutout && centerBinary && minA <= 1.0 && maxA >= 120.0)
        a = (a >= 0.5 * maxA) ? maxA : 0.0;
    vec3 rgb;
    if (useAlpha)
    {
        if (aAcc > 1.0e-3)
            rgb = rgbAcc / aAcc;
        else
            rgb = gsAlphaWeighted2x2(
                gsFetchAtlasTexelF(s, texW, texH, i0.x, i0.y),
                gsFetchAtlasTexelF(s, texW, texH, i0.x + 1, i0.y),
                gsFetchAtlasTexelF(s, texW, texH, i0.x, i0.y + 1),
                gsFetchAtlasTexelF(s, texW, texH, i0.x + 1, i0.y + 1), f, false, false).rgb;
    }
    else
    {
        rgb = rgbAcc;
    }
    rgb = clamp(rgb, minRgb, maxRgb);
    return clamp(ivec4(vec4(rgb, a) + 0.5), 0, 255);
}

float gsJincWeight(float r)
{
    if (r >= 2.0)
        return 0.0;
    if (r < 1.0e-4)
        return 1.0;
    float p = 3.14159265 * r;
    float hp = 0.5 * p;
    return (sin(p) / p) * (sin(hp) / hp);
}

ivec4 gsFilterJinc2(GsShade s, int texW, int texH, vec2 uv, bool useAlpha, bool snapCutout)
{
    vec2 su = uv - 0.5;
    ivec2 i0 = ivec2(floor(su));
    vec2 f = su - vec2(i0);
    vec3 rgbAcc = vec3(0.0);
    float aAcc = 0.0, sw = 0.0;
    vec3 minRgb = vec3(255.0), maxRgb = vec3(0.0);
    float minA = 255.0, maxA = 0.0;
    bool centerBinary = true;
    for (int dy = -1; dy <= 2; ++dy)
    {
        for (int dx = -1; dx <= 2; ++dx)
        {
            float w = gsJincWeight(length(vec2(float(dx), float(dy)) - f));
            vec4 c = gsFetchAtlasTexelF(s, texW, texH, i0.x + dx, i0.y + dy);
            if (dx >= 0 && dx <= 1 && dy >= 0 && dy <= 1)
            {
                minRgb = min(minRgb, c.rgb);
                maxRgb = max(maxRgb, c.rgb);
                minA = min(minA, c.a);
                maxA = max(maxA, c.a);
                if (c.a > 1.0 && c.a < 120.0)
                    centerBinary = false;
            }
            sw += w;
            aAcc += w * c.a;
            rgbAcc += w * (useAlpha ? c.rgb * c.a : c.rgb);
        }
    }
    float a = clamp(abs(sw) > 1.0e-5 ? (aAcc / sw) : 0.0, minA, maxA);
    if (useAlpha && snapCutout && centerBinary && minA <= 1.0 && maxA >= 120.0)
        a = (a >= 0.5 * maxA) ? maxA : 0.0;
    vec3 rgb;
    if (useAlpha)
    {
        if (aAcc > 1.0e-3)
            rgb = rgbAcc / aAcc;
        else
            rgb = gsAlphaWeighted2x2(
                gsFetchAtlasTexelF(s, texW, texH, i0.x, i0.y),
                gsFetchAtlasTexelF(s, texW, texH, i0.x + 1, i0.y),
                gsFetchAtlasTexelF(s, texW, texH, i0.x, i0.y + 1),
                gsFetchAtlasTexelF(s, texW, texH, i0.x + 1, i0.y + 1), f, false, false).rgb;
    }
    else
    {
        rgb = abs(sw) > 1.0e-5 ? (rgbAcc / sw) : vec3(0.0);
    }
    return clamp(ivec4(vec4(clamp(rgb, minRgb, maxRgb), a) + 0.5), 0, 255);
}

float gsXbrDist(vec4 a, vec4 b, bool useAlpha)
{
    vec3 d = abs(a.rgb - b.rgb);
    float yuv = dot(d, vec3(0.299, 0.587, 0.114));
    return useAlpha ? (yuv + 2.0 * abs(a.a - b.a)) : yuv;
}

ivec4 gsFilterXbr(GsShade s, int texW, int texH, vec2 uv, vec2 uvDeriv, bool useAlpha, bool snapCutout)
{
    ivec2 p = ivec2(floor(uv));
    vec2 f = uv - vec2(p) - 0.5;
    int sx = f.x >= 0.0 ? 1 : -1;
    int sy = f.y >= 0.0 ? 1 : -1;
    vec2 qf = abs(f);

    vec4 E  = gsFetchAtlasTexelF(s, texW, texH, p.x, p.y);
    vec4 F  = gsFetchAtlasTexelF(s, texW, texH, p.x + sx, p.y);
    vec4 H  = gsFetchAtlasTexelF(s, texW, texH, p.x, p.y + sy);
    vec4 B  = gsFetchAtlasTexelF(s, texW, texH, p.x, p.y - sy);
    vec4 D  = gsFetchAtlasTexelF(s, texW, texH, p.x - sx, p.y);
    vec4 C  = gsFetchAtlasTexelF(s, texW, texH, p.x + sx, p.y - sy);
    vec4 G  = gsFetchAtlasTexelF(s, texW, texH, p.x - sx, p.y + sy);
    vec4 I  = gsFetchAtlasTexelF(s, texW, texH, p.x + sx, p.y + sy);
    vec4 F1 = gsFetchAtlasTexelF(s, texW, texH, p.x + 2 * sx, p.y);
    vec4 H1 = gsFetchAtlasTexelF(s, texW, texH, p.x, p.y + 2 * sy);
    vec4 I4 = gsFetchAtlasTexelF(s, texW, texH, p.x + sx, p.y + 2 * sy);
    vec4 I5 = gsFetchAtlasTexelF(s, texW, texH, p.x + 2 * sx, p.y + sy);

    // Evaluate F-H diagonal strength across the reflected quadrant corner.
    float e_fh = gsXbrDist(E, C, useAlpha) + gsXbrDist(E, G, useAlpha) +
                 gsXbrDist(I, I4, useAlpha) + gsXbrDist(I, I5, useAlpha) + 4.0 * gsXbrDist(F, H, useAlpha);
    float e_ei = gsXbrDist(F, D, useAlpha) + gsXbrDist(F, F1, useAlpha) +
                 gsXbrDist(H, B, useAlpha) + gsXbrDist(H, H1, useAlpha) + 4.0 * gsXbrDist(E, I, useAlpha);

    vec4 outC = E;
    if (e_fh < e_ei && (qf.x + qf.y) > 0.5)
    {
        vec4 target = gsXbrDist(E, F, useAlpha) <= gsXbrDist(E, H, useAlpha) ? F : H;
        float slope = clamp(1.0 / max(max(uvDeriv.x, uvDeriv.y), 1.0e-3), 1.0, 16.0);
        float fw = clamp(0.5 / slope, 0.02, 0.25);
        float blend = smoothstep(0.0, fw, (qf.x + qf.y) - 0.5);
        float t = blend * 0.5;
        if (useAlpha)
        {
            float wa = (1.0 - t) * E.a + t * target.a;
            vec3 rgb = wa > 1.0e-4 ? ((1.0 - t) * E.rgb * E.a + t * target.rgb * target.a) / wa : mix(E.rgb, target.rgb, t);
            float a = wa;
            if (snapCutout && gsIsBinaryMask4(E.a, target.a, E.a, target.a))
            {
                float maxA = max(E.a, target.a);
                a = (a >= 0.5 * maxA) ? maxA : 0.0;
            }
            outC = vec4(rgb, a);
        }
        else
        {
            outC = mix(E, target, t);
        }
    }
    return clamp(ivec4(outC + 0.5), 0, 255);
}

void gsTextureFiltered(inout GsShade s, vec2 uv, vec2 gradX, vec2 gradY, uint filterMode, bool snapCutout)
{
    if (((s.frameInfo >> 26u) & 1u) == 0u)
        return;
    uint tfx = (s.texMeta >> 12u) & 3u;
    uint tcc = (s.texMeta >> 14u) & 1u;
    int texW = max(int(s.texDim & 0xFFFFu), 1);
    int texH = max(int(s.texDim >> 16u), 1);
    bool useAlpha = (tcc != 0u);
    vec2 uvDeriv = max(abs(gradX) + abs(gradY), vec2(1.0e-4));

    ivec4 texColor;
    if (filterMode == 1u)
    {
        ivec2 p = ivec2(floor(uv));
        texColor = unpackRgba(gsCachedTexel(s, texW, texH, p.x, p.y));
    }
    else if (filterMode == 2u)
        texColor = gsFilterBilinear(s, texW, texH, uv, gradX, gradY, useAlpha, snapCutout);
    else if (filterMode == 3u)
        texColor = gsFilterSharpBilinear(s, texW, texH, uv, uvDeriv, useAlpha, snapCutout);
    else if (filterMode == 4u)
        texColor = gsFilterBicubic(s, texW, texH, uv, useAlpha, snapCutout);
    else if (filterMode == 5u)
        texColor = gsFilterJinc2(s, texW, texH, uv, useAlpha, snapCutout);
    else
        texColor = gsFilterXbr(s, texW, texH, uv, uvDeriv, useAlpha, snapCutout);
    s.color = combineTex(tfx, tcc, s.color, texColor);
}

float gsWrapFloat(float coord, float size, uint mode, uint rMin, uint rMax)
{
    uint m = mode & 3u;
    if (m == 0u)
        return mod(coord, max(size, 1.0));
    if (m == 1u)
        return clamp(coord, 0.0, size);
    if (m == 2u)
        return clamp(coord, float(rMin), float(rMax) + 1.0);
    return float((uint(int(floor(coord))) & rMin) | rMax) + fract(coord);
}

float gsWrapFloatFast(float coord, float size, float invSize, uint mode, uint rMin, uint rMax)
{
    uint m = mode & 3u;
    if (m == 0u)
        return coord - floor(coord * invSize) * size;
    if (m == 1u)
        return clamp(coord, 0.0, size);
    if (m == 2u)
        return clamp(coord, float(rMin), float(rMax) + 1.0);
    return float((uint(int(floor(coord))) & rMin) | rMax) + fract(coord);
}

vec4 gsSampleHdNearest(vec2 wrapped, vec2 scale2, vec2 hdSize, vec2 hdOrigin, float invPoolDim, float layer,
                       bool regionClamp, uint wrapU, uint wrapV, uint minU, uint maxU, uint minV, uint maxV, bool isBc7)
{
    vec2 loNear = vec2(0.5);
    vec2 hiNear = max(hdSize - 0.5, vec2(0.5));
    if (regionClamp)
    {
        loNear = vec2(wrapU == 2u ? float(minU) * scale2.x + 0.5 : 0.5,
                      wrapV == 2u ? float(minV) * scale2.y + 0.5 : 0.5);
        hiNear = vec2(wrapU == 2u ? float(maxU + 1u) * scale2.x - 0.5 : hdSize.x - 0.5,
                      wrapV == 2u ? float(maxV + 1u) * scale2.y - 0.5 : hdSize.y - 0.5);
        loNear = clamp(loNear, vec2(0.5), max(hdSize - 0.5, vec2(0.5)));
        hiNear = clamp(hiNear, loNear, max(hdSize - 0.5, vec2(0.5)));
    }
    vec2 nearCoord = clamp(floor(wrapped * scale2) + 0.5, loNear, hiNear);
    vec3 nearUvw = vec3((hdOrigin + nearCoord) * invPoolDim, layer);
    return isBc7 ? textureLod(gsHdBc7Smp, nearUvw, 0.0) : textureLod(gsHdRgbaSmp, nearUvw, 0.0);
}

void gsTextureHd(inout GsShade s, vec2 uv, vec2 gradX, vec2 gradY,
                 vec4 hd0, vec4 hd1, vec4 hd2, uvec4 hd3,
                 uint filterMode, bool linear, bool allowCutout, bool allowNearest, int bc7Mode)
{
    if (((s.frameInfo >> 26u) & 1u) == 0u || hd1.z <= 0.0)
        return;
    uint tfx = (s.texMeta >> 12u) & 3u;
    uint tcc = (s.texMeta >> 14u) & 1u;

    vec2 hdOrigin = hd0.xy;
    vec2 hdSize = hd0.zw;
    vec2 scale2 = hd1.xy;
    float invPoolDim = hd1.z;
    float layer = hd1.w;
    vec2 origSize = hd2.xy;
    vec2 invOrigSize = hd2.zw;
    uint mW = hd3.x;
    int layerI = int(mW & 0xFFu);
    bool isBc7 = (bc7Mode == 1) ? true : ((bc7Mode == 0) ? false : (((mW >> 8u) & 1u) != 0u));
    bool alphaFull255 = ((mW >> 9u) & 1u) != 0u;
    bool hasCutout = ((mW >> 10u) & 1u) != 0u;
    float maxLod = float((mW >> 16u) & 0xFFu);
    float maxAllowedPx = uintBitsToFloat(hd3.y);
    float maxAlphaNorm = uintBitsToFloat(hd3.w);

    uint wrapU = s.clampLo & 3u;
    uint wrapV = (s.clampLo >> 2u) & 3u;
    uint minU = (s.clampLo >> 4u) & 0x3FFu;
    uint maxU = (s.clampLo >> 14u) & 0x3FFu;
    uint minV = ((s.clampLo >> 24u) & 0xFFu) | ((s.clampHi & 3u) << 8u);
    uint maxV = (s.clampHi >> 2u) & 0x3FFu;
    vec2 wrapped = vec2(gsWrapFloatFast(uv.x, origSize.x, invOrigSize.x, wrapU, minU, maxU),
                        gsWrapFloatFast(uv.y, origSize.y, invOrigSize.y, wrapV, minV, maxV));

    vec2 hdCoord = wrapped * scale2;
    vec4 smp;
    if (allowNearest && (filterMode == 1u || (filterMode == 0u && !linear && hdSize.x <= origSize.x && hdSize.y <= origSize.y)))
    {
        smp = gsSampleHdNearest(wrapped, scale2, hdSize, hdOrigin, invPoolDim, layer,
                                true, wrapU, wrapV, minU, maxU, minV, maxV, isBc7);
    }
    else
    {
        vec2 gXhd = gradX * scale2;
        vec2 gYhd = gradY * scale2;
        float maxGradSq = max(dot(gXhd, gXhd), dot(gYhd, gYhd));
        vec2 gX = gXhd * invPoolDim;
        vec2 gY = gYhd * invPoolDim;
        float lod = 0.0;
        float halfTex = 0.5;
        if (maxGradSq > 1.0)
        {
            float maxGhd = sqrt(maxGradSq);
            if (maxGhd > maxAllowedPx)
            {
                float shrink = maxAllowedPx / maxGhd;
                gX *= shrink;
                gY *= shrink;
                lod = maxLod;
            }
            else if (maxLod > 0.0)
            {
                lod = min(log2(maxGhd), maxLod);
            }
            // Trilinear samples ceil(lod); clamp to that mip's half-texel inset so pad=0 tiles never bleed.
            if (lod > 0.0)
                halfTex = 0.5 * exp2(min(ceil(lod), maxLod));
        }
        vec2 loClamp = vec2(halfTex);
        vec2 hiClamp = hdSize - halfTex;
        if (wrapU == 2u)
        {
            loClamp.x = max(loClamp.x, float(minU) * scale2.x + halfTex);
            hiClamp.x = min(hiClamp.x, float(maxU + 1u) * scale2.x - halfTex);
        }
        if (wrapV == 2u)
        {
            loClamp.y = max(loClamp.y, float(minV) * scale2.y + halfTex);
            hiClamp.y = min(hiClamp.y, float(maxV + 1u) * scale2.y - halfTex);
        }
        loClamp = min(loClamp, hdSize * 0.5);
        hiClamp = max(hiClamp, loClamp);
        // shortcut: atlas sub-rect clamps at REPEAT/REGION borders; upgrade to 2-tap wrap if tile seams appear
        hdCoord = clamp(hdCoord, loClamp, hiClamp);
        vec3 uvw = vec3((hdOrigin + hdCoord) * invPoolDim, layer);
        smp = isBc7 ? textureGrad(gsHdBc7Smp, uvw, gX, gY) : textureGrad(gsHdRgbaSmp, uvw, gX, gY);
        if (allowCutout && hasCutout && filterMode != 1u && tcc != 0u &&
            smp.a > 0.001 && smp.a < maxAlphaNorm - 0.002 && (lod < 1.0 || !linear))
        {
            vec2 su = clamp(wrapped * scale2, vec2(0.0), hdSize) - 0.5;
            ivec2 i0 = ivec2(floor(su));
            vec2 f = su - vec2(i0);
            ivec2 loI = ivec2(wrapU == 2u ? int(round(float(minU) * scale2.x)) : 0,
                              wrapV == 2u ? int(round(float(minV) * scale2.y)) : 0);
            ivec2 hiI = ivec2(wrapU == 2u ? int(round(float(maxU + 1u) * scale2.x)) - 1 : int(hdSize.x) - 1,
                              wrapV == 2u ? int(round(float(maxV + 1u) * scale2.y)) - 1 : int(hdSize.y) - 1);
            loI = clamp(loI, ivec2(0), ivec2(hdSize) - 1);
            hiI = clamp(hiI, loI, ivec2(hdSize) - 1);
            vec2 gatherLo = vec2(loI) + 0.5;
            vec2 gatherHi = max(gatherLo, vec2(hiI) + 0.49);
            vec2 gatherCoord = clamp(wrapped * scale2, gatherLo, gatherHi);
            vec3 gatherUvw = vec3((hdOrigin + gatherCoord) * invPoolDim, layer);
            vec4 a4 = isBc7 ? textureGather(gsHdBc7Smp, gatherUvw, 3) : textureGather(gsHdRgbaSmp, gatherUvw, 3);
            float gMinA = min(min(a4.x, a4.y), min(a4.z, a4.w));
            float gMaxA = max(max(a4.x, a4.y), max(a4.z, a4.w));
            if (gMinA < 0.05 && (gMaxA - gMinA >= 0.002 || lod > 0.0))
            {
                ivec2 p0 = clamp(i0, loI, hiI);
                ivec2 p1 = clamp(i0 + 1, loI, hiI);
                ivec2 orgI = ivec2(hdOrigin);
                vec4 c00, c10, c01, c11;
                if (isBc7)
                {
                    c00 = texelFetch(gsHdBc7Smp, ivec3(orgI + p0, layerI), 0);
                    c10 = texelFetch(gsHdBc7Smp, ivec3(orgI + ivec2(p1.x, p0.y), layerI), 0);
                    c01 = texelFetch(gsHdBc7Smp, ivec3(orgI + ivec2(p0.x, p1.y), layerI), 0);
                    c11 = texelFetch(gsHdBc7Smp, ivec3(orgI + p1, layerI), 0);
                }
                else
                {
                    c00 = texelFetch(gsHdRgbaSmp, ivec3(orgI + p0, layerI), 0);
                    c10 = texelFetch(gsHdRgbaSmp, ivec3(orgI + ivec2(p1.x, p0.y), layerI), 0);
                    c01 = texelFetch(gsHdRgbaSmp, ivec3(orgI + ivec2(p0.x, p1.y), layerI), 0);
                    c11 = texelFetch(gsHdRgbaSmp, ivec3(orgI + p1, layerI), 0);
                }
                float minA = min(min(c00.a, c10.a), min(c01.a, c11.a));
                float maxA = max(max(c00.a, c10.a), max(c01.a, c11.a));
                if (lod < 1.0)
                {
                    float w00 = (1.0 - f.x) * (1.0 - f.y);
                    float w10 = f.x * (1.0 - f.y);
                    float w01 = (1.0 - f.x) * f.y;
                    float w11 = f.x * f.y;
                    float wa00 = w00 * c00.a, wa10 = w10 * c10.a, wa01 = w01 * c01.a, wa11 = w11 * c11.a;
                    float swa = wa00 + wa10 + wa01 + wa11;
                    float aOut = w00 * c00.a + w10 * c10.a + w01 * c01.a + w11 * c11.a;
                    if (!linear && minA < 0.05)
                        aOut = (aOut >= 0.5 * maxA) ? maxA : 0.0;
                    vec3 rgbOut = swa > 1.0e-4 ? (c00.rgb * wa00 + c10.rgb * wa10 + c01.rgb * wa01 + c11.rgb * wa11) / swa : smp.rgb;
                    smp = vec4(rgbOut, aOut);
                }
                else if (minA < 0.05)
                {
                    smp = gsSampleHdNearest(wrapped, scale2, hdSize, hdOrigin, invPoolDim, layer,
                                            true, wrapU, wrapV, minU, maxU, minV, maxV, isBc7);
                }
            }
        }
    }

    ivec3 rgb = clamp(ivec3(smp.rgb * 255.0 + 0.5), 0, 255);
    int a = alphaFull255 ? clamp(int(smp.a * 255.0 + 0.5), 0, 255) : clamp(int(smp.a * 128.0 + 0.5), 0, 128);
    s.color = combineTex(tfx, tcc, s.color, ivec4(rgb, a));
}
#endif

GsShade gsShadeZero()
{
    GsShade s;
    s.zVal = 0u;
    s.color = ivec4(0);
    s.fog = 0u;
    s.fogColor = ivec3(0);
    s.frameInfo = 0u; s.fbmsk = 0u; s.depthInfo = 0u; s.testLo = 0u; s.alphaLo = 0u; s.alphaFix = 0u;
    s.tbp0 = 0u; s.texMeta = 0u; s.texDim = 0u; s.clampLo = 0u; s.clampHi = 0u; s.texaPacked = 0u;
    s.stagingTexOff = 0u; s.stagingTexRect = 0u;
    s.u0 = 0; s.v0 = 0; s.vField = 0;
    s.fx4 = 0u; s.fy4 = 0u;
    s.fx = 0.0; s.fy = 0.0;
    s.texMode = 0;
    return s;
}
