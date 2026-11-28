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

#define GS_NO_WRITE
#ifndef GS_HW_FP64 // bench only: the compute's fp64 weights
#define GS_SHADE_FP32_WEIGHTS // decision (c): the weights in fp32 pairs, not fp64 (ficha gs-hibrido-b step 1)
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
#ifndef GS_HW_BIAS
#define GS_HW_BIAS 0.49609375
#endif

layout(location = 0) flat in uint vEntry;
layout(location = 1) flat in vec4 vInv; // triangles: invArea and invAreaSample as fp32 pairs
layout(location = 0, index = 0) out vec4 o0;
layout(location = 0, index = 1) out vec4 o1;

void main()
{
#ifdef GS_HW_TRIVIAL // bench only: the raster's floor (no shading)
    o0 = vec4(float(vEntry & 255u) / 255.0);
    o1 = vec4(0.5);
    return;
#endif
    ivec2 X = ivec2(gl_FragCoord.xy);
    int S = int(pc.scale);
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
    o1 = vec4(0.5);
    return;
#endif
    ivec2 px = X / S;
    ivec2 sub = X - px * S;
    uint idx = vEntry & 0x7FFFFFFFu;
    GsShade s = gsShadeZero();
    if ((vEntry & 0x80000000u) != 0u)
    {
        TriangleDraw d = tris[idx];
        // Subsample 0 is the 1x sample point: the 1x math, as the compute does (exact at any S).
        bool first = sub.x == 0 && sub.y == 0;
        int St = first ? 1 : S;
        ivec2 p = (px * St + (first ? ivec2(0) : sub)) * 16;
        ivec2 a = ivec2(d.vx.x, d.vy.x) * St;
        ivec2 b = ivec2(d.vx.y, d.vy.y) * St;
        ivec2 c = ivec2(d.vx.z, d.vy.z) * St;
        gsShadeTriangle(d, p, a, b, c, first ? d.invArea : d.invAreaSample, first ? vInv.xy : vInv.zw, false, s);
    }
    else
    {
        SpriteDraw d = sprites[idx];
        ivec2 l = clamp(px - ivec2(d.drawX0, d.drawY0), ivec2(0), ivec2(d.drawW - 1, d.drawH - 1));
        gsShadeSprite(d, l.x, l.y, d.drawY0 + l.y, s);
    }
#ifndef GS_HW_NOTEX // bench only: cost without the texture fetch
    gsTexture(s);
#endif
#ifdef GS_HW_EXACT_Z
    // The PS2's integer Z (D32_SFLOAT holds it exactly below 2^24) instead of the raster's interpolation.
    gl_FragDepth = float(clampDepth((s.depthInfo >> 14u) & 0x3Fu, s.zVal)) * exp2(-32.0);
#endif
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
    if (kAlphaTest && !passesAlphaTest(s.testLo, color.a)) // AFAIL = KEEP (the CPU's key turns kAlphaTest off for the rest)
    {
#ifdef GS_HW_COUNT
        atomicAdd(hwCount[3], 1u);
#endif
        discard;
    }

    bool abe = ((s.frameInfo >> 27u) & 1u) != 0u;
    bool pabe = ((s.frameInfo >> 28u) & 1u) != 0u;
    bool fba = ((s.frameInfo >> 29u) & 1u) != 0u;
    int outA = fba ? (color.a | 0x80) : color.a;
    vec3 rgb = vec3(color.rgb);
    float factor = 1.0;
    if (abe && !(pabe && (color.a & 0x80) == 0))
    {
        uint csel = (s.alphaLo >> 4u) & 3u;
        int cAlpha = csel == 0u ? color.a : int(s.alphaFix); // C = Ad is not eligible
        if (((s.alphaLo >> 2u) & 3u) == 2u)
        {
            // B = 0: Cs * C >> 7 + Cd, the ROP adds two integers (ONE, ONE); a sum over 255 clamps like COLCLAMP.
            rgb = vec3((color.rgb * cAlpha) >> 7);
        }
        else
        {
            factor = float(cAlpha) / 128.0;
            if (factor > 0.0 && factor != 1.0) // C = 128 is exact in the ROP; the bias would cost a level there
                rgb -= GS_HW_BIAS / factor;
#ifdef GS_HW_COUNT
            if (any(lessThan(rgb, vec3(0.0))))
                atomicAdd(hwCount[1], 1u);
            if (factor > 1.0)
                atomicAdd(hwCount[2], 1u);
#endif
        }
    }
    // Blending off (or PABE skipping it): the dual pipeline still runs, so factor 1 and the exact color give Cs.
    o0 = vec4(rgb / 255.0, float(outA) / 255.0);
    o1 = vec4(factor);
}
