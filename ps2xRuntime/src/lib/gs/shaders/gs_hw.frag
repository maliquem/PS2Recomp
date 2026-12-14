#version 450
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
// Mode B on the GPU's raster (ficha gs-hibrido-b): the compute's shading of one subsample (gs_shade.glsl), then the
// PS2 blend through the ROP. Variant (c) (ficha gs-hibrido-a step 5): the PS2 color in the shader and the blend
// (Cs - Cd) * A' + Cd as dual-source SRC1 x INV_SRC1 with Cs moved down 0.496 / A' levels, so the ROP's rounding
// lands on the PS2's floor; Cs * A' + Cd (additive) is exact: the product is floored here and the ROP adds integers.
// Draws the CPU did not mark eligible go to the compute; here the state is trusted (see the backend's hwKey).

layout(binding = 0, std430) readonly buffer LocalMemory { uint vram[]; };
layout(binding = 1, std430) readonly buffer ClutMemory { uint clut[]; };
layout(binding = 2, std430) readonly buffer StagingMemory { uint staging[]; };

#ifdef GS_HW_GAME_EXACT_Z_SINGLE
#define GS_HW_GAME_EXACT_Z
#define GS_HW_SINGLE
#endif
#ifdef GS_HW_GAME_SINGLE
#define GS_HW_GAME
#define GS_HW_SINGLE
#endif
#ifdef GS_HW_GAME_EXACT_Z // two-pass AFAIL pipelines: exact PS2 integer Z (Estudo 19 passo 2: GPU-interpolated color/fog/UV)
#define GS_HW_GAME
#define GS_HW_EXACT_Z
#endif
#ifdef GS_HW_GAME // the backend's variant: GPU-interpolated color, fog and texture coordinates (ficha imagem-autoridade
#define GS_HW_HWINTERP // passo 5, decision hers 2026-11-30), textures from the backend's atlas, bilinear by its sampler
#define GS_HW_TEXCACHE
#define GS_HW_SAMPLER
#define GS_HW_SMP_BINDING 11 // set 0's binding 9 is the scale pool there
#define GS_HW_FRAG_FILTERS
#endif
#define GS_NO_WRITE
#ifndef GS_HW_FP64 // bench only: the compute's fp64 weights
#define GS_SHADE_FP32_WEIGHTS // decision (c): the weights in fp32 pairs, not fp64 (ficha gs-hibrido-b step 1)
#ifdef GS_HW_EXACT_Z // and the exact Z from fp32 pairs too (ficha gpu-modo-c passo 5; gs_hw.vert makes them)
#define GS_SHADE_Z_PAIRS
layout(location = 5) flat in vec4 vZ;
layout(location = 6) flat in vec2 vZ1;
#endif
#endif
#if !defined(GS_HW_GAME) && (defined(GS_HW_TEXIMG) || defined(GS_HW_TEXCACHE))
layout(binding = 7, rgba8) readonly uniform image2D gsTexImg;
#endif
#ifdef GS_HW_SAMPLER // the atlas through a linear sampler (gsTexture: bilinear taps inside the texture's rect)
#ifndef GS_HW_SMP_BINDING
#define GS_HW_SMP_BINDING 9 // the bench's
#endif
layout(binding = GS_HW_SMP_BINDING) uniform sampler2D gsTexSmp;
#endif
#ifdef GS_HW_GAME
layout(binding = 12) uniform sampler2DArray gsHdRgbaSmp;
layout(binding = 13) uniform sampler2DArray gsHdBc7Smp;
layout(binding = 14, std430) readonly buffer HdMetaBuf { uvec4 hdMeta[]; };
layout(binding = 15) uniform sampler2D gsHwTargets[4];
#endif
#if defined(GS_HW_TEXCACHE) && !defined(GS_HW_GAME)
layout(binding = 8, std430) readonly buffer TexSlots { uint texSlot[]; }; // sprites at idx, triangles at 2^20 + idx
#endif
#include "gs_common.glsl"
#include "gs_shade.glsl"

layout(binding = 3, std430) readonly buffer SpriteList   { SpriteDraw sprites[]; };
layout(binding = 4, std430) readonly buffer TriangleList { TriangleDraw tris[]; };
#ifdef GS_HW_COUNT
// Bench only: [0] samples shaded, [1] dual blend with Cs - 0.496/A' < 0 (the UNORM output clips it to 0),
// [2] dual blend with A' > 1 (the ROP clamps the factor), [3] alpha test failures (discarded).
layout(binding = 6, std430) buffer HwCount { uint hwCount[]; };
#endif

layout(push_constant, std430) uniform HwPush
{
    vec2 ndcScale;
    uint firstEntry;
    uint scale;
} pc;

// Pipelines of draws without an alpha test have no discard, so the early depth test stays on.
layout(constant_id = 0) const bool kAlphaTest = true;
layout(constant_id = 1) const bool kTex = true; // false: the draw has no TME, the texture code drops out
// The dual blend (Cs - Cd) * As + Cd as one source (SRC_ALPHA x INV_SRC_ALPHA, A' out in the alpha, the written alpha
// As/255 by CONSTANT_ALPHA 128/255): C = As, no FBA, no PABE and As <= 128 (the CPU's key bit 11).
layout(constant_id = 2) const bool kSingle = false;
// Second pass of an AFAIL draw (FB_ONLY, ZB_ONLY, RGB_ONLY): the failing samples, with the pipeline's AFAIL writes.
layout(constant_id = 3) const bool kAlphaFail = false;
// Partial FBMSK (gs_hw_key.h kHwKeyMsk), blending off: 1 the logic-op AND pass writes the mask, 2 the OR pass the color
// outside it, so the target keeps (Cd & FBMSK) | (Cs & ~FBMSK) as writeGsPixel does.
layout(constant_id = 4) const uint kMskPass = 0u;
// Etapa E separated premultiplied UI target: 0 normal GS scene, 1 UI opaque/alpha-over/fade, 2 UI additive/sub.
layout(constant_id = 5) const uint kUiMode = 0u;
layout(constant_id = 6) const uint kTexFilter = 0u;
#ifdef GS_HW_EARLY // bench only (ficha gpu-modo-c passo 6): the raster's Z tested before the shader, every pass
layout(early_fragment_tests) in;
#endif
#ifndef GS_HW_BIAS
#define GS_HW_BIAS 0.49609375
#endif

#ifdef GS_HW_GAME // Estudo 19 passo 4: packed flat draw state from gs_hw.vert (zero SSBO reads on triangles & untextured sprites)
layout(location = 0) flat in uvec4 vDraw0; // x: entry, y: flags/test/alpha/tfx/tcc/fst/zpsm, z: fogColor|alphaFix, w: fbmsk
layout(location = 1) flat in uvec4 vDraw1; // x: texDim, y: clampLo, z: clampHi, w: texSlot
layout(location = 2) noperspective in vec4 vCol;
layout(location = 3) noperspective in vec4 vTex; // xyz: U/V or S/T/Q, w: fog
#ifdef GS_HW_EXACT_Z
layout(location = 4) flat in vec4 vInv;
#endif
#else
layout(location = 0) flat in uint vEntry;
layout(location = 1) flat in vec4 vInv; // triangles: invArea and invAreaSample as fp32 pairs
#ifdef GS_HW_HWINTERP
layout(location = 2) noperspective in vec4 vCol;
#ifndef GS_HW_HYBRID // the hybrid's textured triangles take the exact weights (main), so it has no vTex
layout(location = 3) noperspective in vec4 vTex; // FST: U, V (1/16 texel); else S, T, Q
#endif
layout(location = 4) noperspective in float vFog;
// Estudo C (the game's GS_HW_GAME): gsShadeTriangle with the GPU's interpolation of the vertex values, not the exact weights.
void gsShadeTriangleHw(TriangleDraw d, inout GsShade s)
{
    s.frameInfo = d.frameInfo;
    s.fbmsk = d.fbmsk;
    s.depthInfo = d.depthInfo;
    s.testLo = d.testLo;
    s.alphaLo = d.alphaLo;
    s.alphaFix = d.alphaFix;
    bool iip = ((s.depthInfo >> 21u) & 1u) != 0u;
    bool fst = ((s.depthInfo >> 22u) & 1u) != 0u;
    s.color = iip ? clamp(ivec4(vCol), 0, 255) : unpackRgba(d.rgba.z);
    s.fog = uint(clamp(int(vFog), 0, 255));
    s.fogColor = ivec3(d.fogColor & 255u, (d.fogColor >> 8u) & 255u, (d.fogColor >> 16u) & 255u);
#ifndef GS_HW_HYBRID
    if (((s.frameInfo >> 26u) & 1u) == 0u)
        return;
    bool linear = ((s.frameInfo >> 31u) & 1u) != 0u;
    s.tbp0 = d.tbp0;
    s.texMeta = d.texMeta;
    s.texDim = d.texDim;
    s.clampLo = d.clampLo;
    s.clampHi = d.clampHi;
    s.texaPacked = d.texaPacked;
    int texW = int(s.texDim & 0xFFFFu), texH = int(s.texDim >> 16u);
    float texUf, texVf;
    if (fst)
    {
        texUf = float(uint(vTex.x) & 0xFFFFu) / 16.0;
        texVf = float(uint(vTex.y) & 0xFFFFu) / 16.0;
    }
    else
    {
        float invQ = 1.0 / (abs(vTex.z) > 1.0e-8 ? vTex.z : 1.0);
        texUf = vTex.x * invQ * float(texW);
        texVf = vTex.y * invQ * float(texH);
    }
    if (!linear)
    {
        s.u0 = int(floor(texUf));
        s.v0 = int(floor(texVf));
    }
    else
    {
        float su = texUf - 0.5, sv = texVf - 0.5;
        s.u0 = int(floor(su));
        s.v0 = int(floor(sv));
        s.fx = su - float(s.u0);
        s.fy = sv - float(s.v0);
        s.texMode = 2;
    }
#endif
}
#endif
#endif
#ifdef GS_HW_BMIN
// Bench only (estudo B mínimo): gsShadeTriangle for draws without a texture: the same exact w0, w1 (pairs) and the
// same color and fog math, without the third weight, the fp64 Z (the raster's) and the texture coordinates.
void gsShadeTriangleMin(TriangleDraw d, ivec2 p, ivec2 a, ivec2 b, ivec2 c, vec2 inv, inout GsShade s)
{
    int winding = d.vx.w;
    precise float w0 = gsWeightPair((c - b) * winding, p - b, inv.x, inv.y);
    precise float w1 = gsWeightPair((a - c) * winding, p - c, inv.x, inv.y);
    s.frameInfo = d.frameInfo;
    s.fbmsk = d.fbmsk;
    s.depthInfo = d.depthInfo;
    s.testLo = d.testLo;
    s.alphaLo = d.alphaLo;
    s.alphaFix = d.alphaFix;
    bool iip = ((s.depthInfo >> 21u) & 1u) != 0u;
    ivec4 c0 = unpackRgba(d.rgba.x);
    ivec4 c1 = unpackRgba(d.rgba.y);
    ivec4 c2 = unpackRgba(d.rgba.z);
    if (iip)
    {
        precise vec4 cf = vec4(c2) + vec4(c0 - c2) * w0 + vec4(c1 - c2) * w1;
        s.color = clamp(ivec4(cf), 0, 255);
    }
    else
        s.color = c2;
    s.fog = uint(clamp(int(float((d.rgba.w >> 16u) & 255u) +
                           float(int(d.rgba.w & 255u) - int((d.rgba.w >> 16u) & 255u)) * w0 +
                           float(int((d.rgba.w >> 8u) & 255u) - int((d.rgba.w >> 16u) & 255u)) * w1), 0, 255));
    s.fogColor = ivec3(d.fogColor & 255u, (d.fogColor >> 8u) & 255u, (d.fogColor >> 16u) & 255u);
}
#endif
#ifdef GS_HW_GAME
bool gsSpriteSubRect(SpriteDraw d, out ivec2 subOrigin, out uvec2 subSize)
{
    if ((d.stagingTexOff & 0x80000000u) != 0u)
    {
        uint rrw = (d.stagingTexRect >> 22u) & 0x3FFu;
        subOrigin = ivec2(int(d.stagingTexRect & 0x7FFu), int((d.stagingTexRect >> 11u) & 0x7FFu));
        subSize = uvec2(rrw != 0u ? rrw : 1024u, ((d.depthInfo >> 21u) & 0x7FFu) + 1u);
        return true;
    }
    if ((d.stagingTexOff & 0x40000000u) != 0u)
    {
        subOrigin = ivec2(int(d.stagingTexRect & 0x7FFu), int((d.stagingTexRect >> 11u) & 0x7FFu));
        subSize = uvec2((d.stagingTexOff & 0x3FFu) + 1u, ((d.stagingTexOff >> 10u) & 0x3FFu) + 1u);
        return true;
    }
    subOrigin = ivec2(0);
    subSize = uvec2(0u);
    return false;
}
#endif

layout(location = 0, index = 0) out vec4 o0;
#ifndef GS_HW_SINGLE
layout(location = 0, index = 1) out vec4 o1;
#endif

#ifdef GS_HW_GAME
void gsTextureHwTarget(inout GsShade s, vec2 uv, uint slotWord, int S, bool linear)
{
    if (((s.frameInfo >> 26u) & 1u) == 0u)
        return;
    uint tSlot = slotWord & 3u;
    uint validCols = (slotWord >> 4u) & 0x1Fu;
    uint validRows = (slotWord >> 9u) & 0x1Fu;
    uint tfx = (s.texMeta >> 12u) & 3u;
    uint tcc = (s.texMeta >> 14u) & 1u;
    int texW = max(int(s.texDim & 0xFFFFu), 1);
    int texH = max(int(s.texDim >> 16u), 1);
    uint wrapU = s.clampLo & 3u;
    uint wrapV = (s.clampLo >> 2u) & 3u;
    uint minU = (s.clampLo >> 4u) & 0x3FFu;
    uint maxU = (s.clampLo >> 14u) & 0x3FFu;
    uint minV = ((s.clampLo >> 24u) & 0xFFu) | ((s.clampHi & 3u) << 8u);
    uint maxV = (s.clampHi >> 2u) & 0x3FFu;
    vec2 wrapped = vec2(gsWrapFloat(uv.x, float(texW), wrapU, minU, maxU),
                        gsWrapFloat(uv.y, float(texH), wrapV, minV, maxV));
    float Sf = float(S);
    vec2 sc = wrapped * Sf;
    ivec2 sz;
    if (tSlot == 0u) sz = ivec2(textureSize(gsHwTargets[0], 0));
    else if (tSlot == 1u) sz = ivec2(textureSize(gsHwTargets[1], 0));
    else if (tSlot == 2u) sz = ivec2(textureSize(gsHwTargets[2], 0));
    else sz = ivec2(textureSize(gsHwTargets[3], 0));
    vec2 loC = vec2(wrapU == 2u ? float(minU) * Sf : 0.0, wrapV == 2u ? float(minV) * Sf : 0.0);
    float hiU = (wrapU == 2u) ? float(maxU + 1u) : ((wrapU == 3u) ? float((minU | maxU) + 1u) : float(texW));
    float hiV = (wrapV == 2u) ? float(maxV + 1u) : ((wrapV == 3u) ? float((minV | maxV) + 1u) : float(texH));
    vec2 hiC = vec2(hiU, hiV) * Sf;
    vec2 lim = vec2(validCols != 0u ? float(validCols * 64u) * Sf : float(sz.x),
                    validRows != 0u ? float(validRows * 32u) * Sf : float(sz.y));
    hiC = min(hiC, min(lim, vec2(sz)));
    vec4 smp;
    if (!linear)
    {
        ivec2 tc = clamp(ivec2(floor(sc)), ivec2(loC), max(ivec2(loC), ivec2(hiC) - 1));
        if (tSlot == 0u) smp = texelFetch(gsHwTargets[0], tc, 0);
        else if (tSlot == 1u) smp = texelFetch(gsHwTargets[1], tc, 0);
        else if (tSlot == 2u) smp = texelFetch(gsHwTargets[2], tc, 0);
        else smp = texelFetch(gsHwTargets[3], tc, 0);
    }
    else
    {
        vec2 cSc = clamp(sc, loC + 0.5, max(loC + 0.5, hiC - 0.5));
        vec2 nuv = cSc / vec2(sz);
        if (tSlot == 0u) smp = textureLod(gsHwTargets[0], nuv, 0.0);
        else if (tSlot == 1u) smp = textureLod(gsHwTargets[1], nuv, 0.0);
        else if (tSlot == 2u) smp = textureLod(gsHwTargets[2], nuv, 0.0);
        else smp = textureLod(gsHwTargets[3], nuv, 0.0);
    }
    ivec4 texColor = clamp(ivec4(smp * 255.0 + 0.5), 0, 255);
    s.color = combineTex(tfx, tcc, s.color, texColor);
}
#endif

void main()
{
#ifdef GS_HW_GAME
    uint entry = vDraw0.x;
    uint idx = entry & 0x7FFFFFFFu;
    uint flags = vDraw0.y;
    GsShade s = gsShadeZero();
    s.frameInfo = flags & 0xFC000000u;
    s.fbmsk = vDraw0.w;
    s.depthInfo = ((flags >> 24u) & 3u) << 14u;
    s.testLo = flags & 0xFFFu;
    s.alphaLo = (flags >> 12u) & 0xFFu;
    s.alphaFix = vDraw0.z >> 24u;
    s.color = clamp(ivec4(vCol), 0, 255);
    s.fog = uint(clamp(int(vTex.w), 0, 255));
    s.fogColor = ivec3(vDraw0.z & 255u, (vDraw0.z >> 8u) & 255u, (vDraw0.z >> 16u) & 255u);
    if (kTex)
    {
        s.texMeta = ((flags >> 20u) & 7u) << 12u;
        s.texDim = vDraw1.x;
        s.clampLo = vDraw1.y;
        s.clampHi = vDraw1.z;
        gsTexOrigin = ivec2(vDraw1.w & 0x0FFFu, (vDraw1.w >> 16u) & 0x0FFFu);
        bool linear = ((s.frameInfo >> 31u) & 1u) != 0u;
        if ((vDraw1.w & 0x80000000u) != 0u)
        {
            vec2 texUV;
            int texW = int(s.texDim & 0xFFFFu), texH = int(s.texDim >> 16u);
            if ((entry & 0x80000000u) != 0u)
            {
                if (((flags >> 23u) & 1u) != 0u)
                    texUV = vec2(vTex.x, vTex.y) / 16.0;
                else
                {
                    float invQ = 1.0 / (abs(vTex.z) > 1.0e-8 ? vTex.z : 1.0);
                    texUV = vec2(vTex.x, vTex.y) * invQ * vec2(texW, texH);
                }
                if ((vDraw1.w & 0x40000000u) != 0u)
                {
                    uint triSub = tris[idx].hdSubRect;
                    texUV.x -= float(triSub & 0x7FFu);
                    texUV.y -= float((triSub >> 11u) & 0x7FFu);
                }
            }
            else
            {
                SpriteDraw d = sprites[idx];
                float S = float(pc.scale);
                float sx = gl_FragCoord.x / S;
                float sy = gl_FragCoord.y / S;
                float uStart = float(d.uBaseFixed) / 65536.0 + (linear ? 0.5 : 0.0);
                float texUf = uStart + (sx - float(d.drawX0) - 0.5) * (float(d.uStepFixed) / 65536.0);
                float texVf = d.v0f + (d.v1f - d.v0f) * ((sy - float(d.unclippedY0)) * d.invH);
                if ((d.stagingTexOff & 0xC0000000u) != 0u)
                {
                    texUf -= float(d.stagingTexRect & 0x7FFu);
                    texVf -= float((d.stagingTexRect >> 11u) & 0x7FFu);
                }
                texUV = vec2(texUf, texVf);
            }
            vec2 gradX = dFdx(texUV);
            vec2 gradY = dFdy(texUV);
            gsTextureHd(s, texUV, gradX, gradY, vDraw1.w & 0x3FFFFFFFu, kTexFilter, linear);
        }
        else if ((vDraw1.w & 0x40000000u) != 0u)
        {
            int S = int(pc.scale);
            vec2 texUV;
            int texW = int(s.texDim & 0xFFFFu), texH = int(s.texDim >> 16u);
            if ((entry & 0x80000000u) != 0u)
            {
                if (((flags >> 23u) & 1u) != 0u)
                    texUV = vec2(vTex.x, vTex.y) / 16.0;
                else
                {
                    float invQ = 1.0 / (abs(vTex.z) > 1.0e-8 ? vTex.z : 1.0);
                    texUV = vec2(vTex.x, vTex.y) * invQ * vec2(texW, texH);
                }
            }
            else
            {
                SpriteDraw d = sprites[idx];
                float Sf = float(S);
                float sx = gl_FragCoord.x / Sf;
                float sy = gl_FragCoord.y / Sf;
                float uStart = float(d.uBaseFixed) / 65536.0 + (linear ? 0.5 : 0.0);
                float texUf = uStart + (sx - float(d.drawX0) - 0.5) * (float(d.uStepFixed) / 65536.0);
                float texVf = d.v0f + (d.v1f - d.v0f) * ((sy - float(d.unclippedY0)) * d.invH);
                texUV = vec2(texUf, texVf);
            }
            gsTextureHwTarget(s, texUV, vDraw1.w, S, linear);
        }
        else if (kTexFilter == 0u || ((entry & 0x80000000u) == 0u && ((flags >> 23u) & 1u) != 0u))
        {
            if ((entry & 0x80000000u) != 0u)
            {
                int texW = int(s.texDim & 0xFFFFu), texH = int(s.texDim >> 16u);
                float texUf, texVf;
                if (((flags >> 23u) & 1u) != 0u)
                {
                    texUf = float(uint(vTex.x) & 0xFFFFu) / 16.0;
                    texVf = float(uint(vTex.y) & 0xFFFFu) / 16.0;
                }
                else
                {
                    float invQ = 1.0 / (abs(vTex.z) > 1.0e-8 ? vTex.z : 1.0);
                    texUf = vTex.x * invQ * float(texW);
                    texVf = vTex.y * invQ * float(texH);
                }
                if (!linear)
                {
                    s.u0 = int(floor(texUf));
                    s.v0 = int(floor(texVf));
                }
                else
                {
                    float su = texUf - 0.5, sv = texVf - 0.5;
                    s.u0 = int(floor(su));
                    s.v0 = int(floor(sv));
                    s.fx = su - float(s.u0);
                    s.fy = sv - float(s.v0);
                    s.texMode = 2;
                }
            }
            else
            {
                int S = int(pc.scale);
                ivec2 px = ivec2(gl_FragCoord.xy) / S;
                SpriteDraw d = sprites[idx];
                ivec2 l = clamp(px - ivec2(d.drawX0, d.drawY0), ivec2(0), ivec2(d.drawW - 1, d.drawH - 1));
                gsShadeSpriteTex(d, l.x, d.drawY0 + l.y, linear, ((flags >> 23u) & 1u) != 0u, s);
                ivec2 subOrigin;
                uvec2 subSize;
                if (gsSpriteSubRect(d, subOrigin, subSize))
                {
                    s.u0 -= subOrigin.x;
                    s.v0 -= subOrigin.y;
                    s.texDim = subSize.x | (subSize.y << 16u);
                }
            }
            gsTexture(s);
        }
        else
        {
            vec2 texUV;
            int texW = int(s.texDim & 0xFFFFu), texH = int(s.texDim >> 16u);
            if ((entry & 0x80000000u) != 0u)
            {
                if (((flags >> 23u) & 1u) != 0u)
                    texUV = vec2(vTex.x, vTex.y) / 16.0;
                else
                {
                    float invQ = 1.0 / (abs(vTex.z) > 1.0e-8 ? vTex.z : 1.0);
                    texUV = vec2(vTex.x, vTex.y) * invQ * vec2(texW, texH);
                }
                if ((vDraw1.w & 0x00008000u) != 0u)
                {
                    uint triSub = tris[idx].hdSubRect;
                    texUV -= vec2(float(triSub & 0x7FFu), float((triSub >> 11u) & 0x7FFu));
                    s.texDim = floatBitsToUint(tris[idx].uv2_pad.z);
                }
            }
            else
            {
                SpriteDraw d = sprites[idx];
                float S = float(pc.scale);
                float sx = gl_FragCoord.x / S;
                float sy = gl_FragCoord.y / S;
                float uStart = float(d.uBaseFixed) / 65536.0 + (linear ? 0.5 : 0.0);
                float texUf = uStart + (sx - float(d.drawX0) - 0.5) * (float(d.uStepFixed) / 65536.0);
                float texVf = d.v0f + (d.v1f - d.v0f) * ((sy - float(d.unclippedY0)) * d.invH);
                ivec2 subOrigin;
                uvec2 subSize;
                if (gsSpriteSubRect(d, subOrigin, subSize))
                {
                    texUf -= float(subOrigin.x);
                    texVf -= float(subOrigin.y);
                    s.texDim = subSize.x | (subSize.y << 16u);
                }
                texUV = vec2(texUf, texVf);
            }
            vec2 gradX = dFdx(texUV);
            vec2 gradY = dFdy(texUV);
            gsTextureFiltered(s, texUV, gradX, gradY, kTexFilter, !linear && kUiMode == 0u);
        }
    }
#ifdef GS_HW_EXACT_Z
    if ((entry & 0x80000000u) == 0u || (vZ.zw == vec2(0.0) && vZ1 == vec2(0.0)))
        s.zVal = uint(clamp(double(vZ.x) + double(vZ.y), 0.0lf, 4294967295.0lf));
    else
    {
        int S = int(pc.scale);
        ivec2 X = ivec2(gl_FragCoord.xy);
        ivec2 px = X / S;
        ivec2 sub = X - px * S;
        bool first = sub.x == 0 && sub.y == 0;
        int St = first ? 1 : S;
        TriangleDraw d = tris[idx];
        ivec2 p = (px * St + (first ? ivec2(0) : sub)) * 16;
        ivec2 a = ivec2(d.vx.x, d.vy.x) * St;
        ivec2 b = ivec2(d.vx.y, d.vy.y) * St;
        ivec2 c = ivec2(d.vx.z, d.vy.z) * St;
        s.zVal = gsExactTriangleZ(d, p, a, b, c, first ? d.invArea : d.invAreaSample, first ? vInv.xy : vInv.zw);
    }
    gl_FragDepth = float(clampDepth((s.depthInfo >> 14u) & 0x3Fu, s.zVal)) * exp2(-32.0);
#endif
#else
#ifdef GS_HW_TRIVIAL // bench only: the raster's floor (no shading)
    o0 = vec4(float(vEntry & 255u) / 255.0);
#ifndef GS_HW_SINGLE
    o1 = vec4(0.5);
#endif
    return;
#endif
    ivec2 X = ivec2(gl_FragCoord.xy);
#ifdef GS_HW_S8 // bench only: the scale as a constant (X / S a shift, not an integer division)
    const int S = 8;
#else
    int S = int(pc.scale);
#endif
#ifdef GS_HW_EXACTMIN // bench only: the floor of an exact FS (weights in pairs and the gouraud color, nothing else)
    if ((vEntry & 0x80000000u) != 0u)
    {
        TriangleDraw t = tris[vEntry & 0x7FFFFFFFu];
        ivec2 q = X * 16, ta = ivec2(t.vx.x, t.vy.x) * S, tb = ivec2(t.vx.y, t.vy.y) * S, tc = ivec2(t.vx.z, t.vy.z) * S;
        int wd = t.vx.w;
        float m0 = gsWeightPair((tc - tb) * wd, q - tb, vInv.z, vInv.w);
        float m1 = gsWeightPair((ta - tc) * wd, q - tc, vInv.z, vInv.w);
        vec4 k0 = vec4(unpackRgba(t.rgba.x)), k1 = vec4(unpackRgba(t.rgba.y)), k2 = vec4(unpackRgba(t.rgba.z));
        o0 = vec4(clamp(ivec4(k2 + (k0 - k2) * m0 + (k1 - k2) * m1), 0, 255)) / 255.0;
    }
    else
        o0 = vec4(0.5);
#ifndef GS_HW_SINGLE
    o1 = vec4(0.5);
#endif
    return;
#endif
    uint idx = vEntry & 0x7FFFFFFFu;
    GsShade s = gsShadeZero();
#ifdef GS_HW_TEXCLASS
#if defined(GS_HW_COUNT) && !(defined(GS_HW_HWINTERP) && !defined(GS_HW_HYBRID) && defined(GS_HW_TEXCACHE))
#error GS_HW_TEXCLASS counts only with GS_HW_HWINTERP and GS_HW_TEXCACHE, without GS_HW_HYBRID (inert without GS_HW_COUNT)
#endif
    GsShade exact = gsShadeZero(); // the exact weights' texel choice, when it differs from the GPU's interpolation
    bool swapped = false;
#endif
    if ((vEntry & 0x80000000u) != 0u)
    {
        TriangleDraw d = tris[idx];
#if defined(GS_HW_BMIN) || !defined(GS_HW_HWINTERP) || defined(GS_HW_HYBRID) || defined(GS_HW_TEXCLASS)
        ivec2 px = X / S;
        ivec2 sub = X - px * S;
        // Subsample 0 is the 1x sample point: the 1x math, as the compute does (exact at any S).
#ifdef GS_HW_NOFIRST // bench only: every subsample on the S grid (cost of the 1x rule)
        const bool first = false;
#else
        bool first = sub.x == 0 && sub.y == 0;
#endif
        int St = first ? 1 : S;
        ivec2 p = (px * St + (first ? ivec2(0) : sub)) * 16;
        ivec2 a = ivec2(d.vx.x, d.vy.x) * St;
        ivec2 b = ivec2(d.vx.y, d.vy.y) * St;
        ivec2 c = ivec2(d.vx.z, d.vy.z) * St;
#endif
#if defined(GS_HW_BMIN)
        if (kTex)
            gsShadeTriangle(d, p, a, b, c, first ? d.invArea : d.invAreaSample, first ? vInv.xy : vInv.zw, false, s);
        else
            gsShadeTriangleMin(d, p, a, b, c, first ? vInv.xy : vInv.zw, s);
#elif defined(GS_HW_HWINTERP) && defined(GS_HW_HYBRID) // estudo C hybrid: exact weights only where a texel is chosen
#ifdef GS_HW_EXACT_Z
        const bool exact = true; // its Z needs the weights; the alpha test then sees the compute's alpha too
#else
        const bool exact = kTex;
#endif
        if (exact)
            gsShadeTriangle(d, p, a, b, c, first ? d.invArea : d.invAreaSample, first ? vInv.xy : vInv.zw, false, s);
        else
            gsShadeTriangleHw(d, s);
#elif defined(GS_HW_HWINTERP)
        gsShadeTriangleHw(d, s);
#ifdef GS_HW_EXACT_Z
        if (vZ.zw == vec2(0.0) && vZ1 == vec2(0.0))
            s.zVal = uint(clamp(d.z2, 0.0lf, 4294967295.0lf));
        else
        {
#ifndef GS_HW_TEXCLASS
            ivec2 px = X / S;
            ivec2 sub = X - px * S;
#ifdef GS_HW_NOFIRST
            const bool first = false;
#else
            bool first = sub.x == 0 && sub.y == 0;
#endif
            int St = first ? 1 : S;
            ivec2 p = (px * St + (first ? ivec2(0) : sub)) * 16;
            ivec2 a = ivec2(d.vx.x, d.vy.x) * St;
            ivec2 b = ivec2(d.vx.y, d.vy.y) * St;
            ivec2 c = ivec2(d.vx.z, d.vy.z) * St;
#endif
            s.zVal = gsExactTriangleZ(d, p, a, b, c, first ? d.invArea : d.invAreaSample, first ? vInv.xy : vInv.zw);
        }
#endif
#ifdef GS_HW_TEXCLASS // bench only (estudo 18, medida 2): with GS_HW_COUNT, which texel the GPU's interpolation swaps
        if (kTex && ((s.frameInfo >> 26u) & 1u) != 0u)
        {
            GsShade e = gsShadeZero();
            gsShadeTriangle(d, p, a, b, c, first ? d.invArea : d.invAreaSample, first ? vInv.xy : vInv.zw, false, e);
            exact = e;
            swapped = e.u0 != s.u0 || e.v0 != s.v0 || e.fx != s.fx || e.fy != s.fy || e.fx4 != s.fx4 || e.fy4 != s.fy4;
        }
#endif
#else
        gsShadeTriangle(d, p, a, b, c, first ? d.invArea : d.invAreaSample, first ? vInv.xy : vInv.zw, false, s);
#endif
    }
    else
    {
        ivec2 px = X / S;
        SpriteDraw d = sprites[idx];
        ivec2 l = clamp(px - ivec2(d.drawX0, d.drawY0), ivec2(0), ivec2(d.drawW - 1, d.drawH - 1));
        gsShadeSprite(d, l.x, l.y, d.drawY0 + l.y, s);
    }
#ifndef GS_HW_NOTEX // bench only: cost without the texture fetch
#ifdef GS_HW_TEXCACHE
    uint slot = texSlot[(vEntry & 0x80000000u) != 0u ? 0x100000u + idx : idx];
    gsTexOrigin = ivec2(slot & 0xFFFFu, slot >> 16u);
#endif
#if defined(GS_HW_TEXCLASS) && defined(GS_HW_COUNT) && defined(GS_HW_TEXCACHE)
    // Samples whose textured color moves more than 8 levels (the same gouraud color under both): [1] the GPU's texel
    // is the exact one's neighbor (u0, v0 within 1) and every tap is inside the texture, [2] a tap past the texture's
    // rect (the wrap picks it; without the wrap it would be the atlas neighbor's) or a texel farther than a neighbor;
    // [3] the largest channel step.
    if (kTex && swapped)
    {
        GsShade hw = s, ex = s;
        ex.u0 = exact.u0; ex.v0 = exact.v0; ex.vField = exact.vField; ex.fx = exact.fx; ex.fy = exact.fy;
        ex.fx4 = exact.fx4; ex.fy4 = exact.fy4; ex.texMode = exact.texMode;
        gsTexture(hw);
        gsTexture(ex);
        ivec4 dd = abs(hw.color - ex.color);
        int m = max(max(dd.r, dd.g), max(dd.b, dd.a));
        if (m > 8)
        {
            int tw = int(s.texDim & 0xFFFFu), th = int(s.texDim >> 16u), k = s.texMode == 0 ? 0 : 1;
            bool past = s.u0 < 0 || s.v0 < 0 || s.u0 + k >= tw || s.v0 + k >= th;
            bool far = abs(s.u0 - exact.u0) > 1 || abs(s.v0 - exact.v0) > 1;
            atomicAdd(hwCount[past || far ? 2 : 1], 1u);
            atomicMax(hwCount[3], uint(m));
        }
    }
#endif
    if (kTex)
        gsTexture(s);
#endif
#ifdef GS_HW_EXACT_Z
    // The PS2's integer Z (D32_SFLOAT holds it exactly below 2^24) instead of the raster's interpolation.
    gl_FragDepth = float(clampDepth((s.depthInfo >> 14u) & 0x3Fu, s.zVal)) * exp2(-32.0);
#endif
#endif // GS_HW_GAME
#ifdef GS_HW_COUNT
    atomicAdd(hwCount[0], 1u);
#endif

    ivec4 color = s.color;
    if (((s.frameInfo >> 30u) & 1u) != 0u) // FGE: same integer fog as writeGsPixel
    {
        uint invFog = 255u - s.fog;
        color.r = int(((s.fog * uint(color.r)) >> 8u) + ((invFog * uint(s.fogColor.r)) >> 8u));
        color.g = int(((s.fog * uint(color.g)) >> 8u) + ((invFog * uint(s.fogColor.g)) >> 8u));
        color.b = int(((s.fog * uint(color.b)) >> 8u) + ((invFog * uint(s.fogColor.b)) >> 8u));
    }
    if (kAlphaTest && passesAlphaTest(s.testLo, color.a) == kAlphaFail) // AFAIL KEEP drops; a two-pass key splits
    {
#if defined(GS_HW_COUNT) && !defined(GS_HW_TEXCLASS)
        atomicAdd(hwCount[3], 1u);
#endif
        discard;
    }

    bool abe = ((s.frameInfo >> 27u) & 1u) != 0u;
    bool pabe = ((s.frameInfo >> 28u) & 1u) != 0u;
    bool fba = ((s.frameInfo >> 29u) & 1u) != 0u;
    if (kUiMode != 0u)
    {
        const bool uiBlend = abe && !(pabe && (color.a & 0x80) == 0);
        float uiA = 1.0;
        if (uiBlend)
        {
            const uint csel = (s.alphaLo >> 4u) & 3u;
            const int uiC = (csel == 0u) ? color.a : int(s.alphaFix);
            uiA = clamp(float(uiC) / 128.0, 0.0, 1.0);
        }
        o0 = vec4((vec3(color.rgb) / 255.0) * uiA, kUiMode == 2u ? 0.0 : uiA);
#ifndef GS_HW_SINGLE
        o1 = vec4(uiA);
#endif
        return;
    }
    int outA = fba ? (color.a | 0x80) : color.a;
    vec3 rgb = vec3(color.rgb);
    float factor = 1.0;
    bool alphaFactor = false; // GS_HW_ALPHA_FACTOR: A' goes out in the alpha (PS2X_HW_PIPE asconst)
    if (abe && !(pabe && (color.a & 0x80) == 0))
    {
        uint csel = (s.alphaLo >> 4u) & 3u;
        int cAlpha = csel == 0u ? color.a : int(s.alphaFix); // C = Ad is not eligible
        if ((s.alphaLo & 3u) == 2u)
        {
            // A = 0, B = Cs: Cd + ((0 - Cs) * C >> 7) = Cd - ceil(Cs * C / 128); the ROP subtracts it (REVERSE_SUBTRACT,
            // ONE, ONE) and the UNORM target clamps at 0 like COLCLAMP.
            rgb = vec3((color.rgb * cAlpha + 127) >> 7);
        }
        else if (((s.alphaLo >> 2u) & 3u) == 2u)
        {
            // B = 0: Cs * C >> 7 + Cd, the ROP adds two integers (ONE, ONE); a sum over 255 clamps like COLCLAMP.
            rgb = vec3((color.rgb * cAlpha) >> 7);
        }
        else
        {
            factor = float(cAlpha) / 128.0;
            alphaFactor = csel == 0u;
            if (factor > 0.0 && factor != 1.0) // C = 128 is exact in the ROP; the bias would cost a level there
                rgb -= GS_HW_BIAS / factor;
#if defined(GS_HW_COUNT) && !defined(GS_HW_TEXCLASS)
            if (any(lessThan(rgb, vec3(0.0))))
                atomicAdd(hwCount[1], 1u);
            if (factor > 1.0)
                atomicAdd(hwCount[2], 1u);
#endif
        }
    }
    // Blending off (or PABE skipping it): the dual pipeline still runs, so factor 1 and the exact color give Cs.
#ifdef GS_HW_ALPHA_FACTOR // bench: every dual draw as one source
    const bool single = true;
#else
    const bool single = kSingle;
#endif
#ifdef GS_HW_SINGLE
    o0 = vec4(rgb / 255.0, single ? factor : float(outA) / 255.0);
#else
    o0 = vec4(rgb / 255.0, single && alphaFactor ? factor : float(outA) / 255.0);
    o1 = vec4(factor);
#endif
    if (kMskPass != 0u)
    {
        uvec4 m = uvec4(s.fbmsk, s.fbmsk >> 8u, s.fbmsk >> 16u, s.fbmsk >> 24u) & 255u;
        o0 = vec4(kMskPass == 1u ? m : uvec4(ivec4(color.rgb, outA)) & ~m) / 255.0;
    }
}
