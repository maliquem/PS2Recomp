#version 450
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
// Mode B on the GPU's raster (ficha gs-hibrido-b): vertex pulling from the compute's draw records. Six vertices per
// draw entry: a sprite's two triangles, or a triangle and a degenerate one. Positions are on the sample grid (S x),
// where pixel X of the target is subsample X % S of 1x pixel X / S, sampled at X / S (the GPU samples X + 0.5).

layout(binding = 0, std430) readonly buffer LocalMemory { uint vram[]; };
layout(binding = 1, std430) readonly buffer ClutMemory { uint clut[]; };
layout(binding = 2, std430) readonly buffer StagingMemory { uint staging[]; };

#ifdef GS_HW_GAME_EXACT_Z
#define GS_HW_GAME
#define GS_HW_EXACT_Z
#endif
#ifdef GS_HW_GAME // the backend's variant: packed flat draw state + GPU-interpolated color/UV/fog (Estudo 19 passo 4)
#define GS_HW_HWINTERP
#endif
#define GS_NO_WRITE
#undef GS_HW_TEXIMG // fragment only (bench)
#undef GS_HW_TEXCACHE
#include "gs_common.glsl"
#include "gs_shade.glsl"

layout(binding = 3, std430) readonly buffer SpriteList   { SpriteDraw sprites[]; };
layout(binding = 4, std430) readonly buffer TriangleList { TriangleDraw tris[]; };
layout(binding = 5, std430) readonly buffer HwList       { uint hwEntries[]; };
#ifdef GS_HW_GAME
layout(binding = 8, std430) readonly buffer TexSlots     { uint texSlot[]; };
layout(binding = 14, std430) readonly buffer HdMetaBuf   { uvec4 hdMeta[]; };
#endif

layout(push_constant, std430) uniform HwPush
{
    vec2 ndcScale;   // 2 / target size in samples
    uint firstEntry;
    uint scale;
} pc;

#ifdef GS_HW_GAME
layout(location = 0) flat out uvec4 vDraw0; // x: entry, y: flags/test/alpha/tfx/tcc/fst/zpsm, z: fogColor|alphaFix, w: fbmsk
layout(location = 1) flat out uvec4 vDraw1; // x: texDim, y: clampLo, z: clampHi, w: texSlot
layout(location = 2) noperspective out vec4 vCol;
layout(location = 3) noperspective out vec4 vTex; // xyz: U/V or S/T/Q, w: fog
layout(location = 7) flat out vec4 vHd0;    // xy: hdOrigin, zw: hdSize
layout(location = 8) flat out vec4 vHd1;    // xy: scale2 (hdSize/origSize), z: invPoolDim, w: layer
layout(location = 9) flat out vec4 vHd2;    // xy: origSize, zw: invOrigSize
layout(location = 10) flat out uvec4 vHd3;  // x: m.w, y: floatBitsToUint(exp2(maxLod)), z: triSub, w: floatBitsToUint(maxAlphaNorm)
void fillHdVaryings(uint slotVal, uint triSub)
{
    uint hdId = slotVal & 0x3FFFFFFFu;
    if (hdId == 0u)
        return;
    uvec4 m = hdMeta[hdId];
    vec2 hdOrigin = vec2(float(m.x & 0xFFFFu), float(m.x >> 16u));
    vec2 hdSize = max(vec2(float(m.y & 0xFFFFu), float(m.y >> 16u)), vec2(1.0));
    vec2 origSize = max(vec2(float(m.z & 0xFFFFu), float(m.z >> 16u)), vec2(1.0));
    bool isBc7 = ((m.w >> 8u) & 1u) != 0u;
    float invPoolDim = 1.0 / float(max(isBc7 ? hdMeta[0].y : hdMeta[0].x, 4096u));
    float layer = float(int(m.w & 0xFFu));
    float maxLod = float((m.w >> 16u) & 0xFFu);
    uint rawMaxA = (m.w >> 24u) & 0xFFu;
    float maxAlphaNorm = float(rawMaxA != 0u ? rawMaxA : 255u) / 255.0;
    vHd0 = vec4(hdOrigin, hdSize);
    vHd1 = vec4(hdSize / origSize, invPoolDim, layer);
    vHd2 = vec4(origSize, 1.0 / origSize);
    vHd3 = uvec4(m.w, floatBitsToUint(exp2(maxLod)), triSub, floatBitsToUint(maxAlphaNorm));
}
#ifdef GS_HW_EXACT_Z
layout(location = 4) flat out vec4 vInv; // invArea and invAreaSample as fp32 pairs
layout(location = 5) flat out vec4 vZ;   // z2 and z0 - z2 as fp32 pairs
layout(location = 6) flat out vec2 vZ1;  // z1 - z2 as fp32 pair
vec2 pairOf(double x)
{
    float h = float(x);
    return vec2(h, float(x - double(h)));
}
#endif
#else
layout(location = 0) flat out uint vEntry;
layout(location = 1) flat out vec4 vInv; // gs_hw.frag: the fp64 inverse areas as fp32 pairs, once per vertex
// gs_hw.frag's exact Z without fp64 (ficha gpu-modo-c passo 5): z2 and z0 - z2, then z1 - z2, as fp32 pairs.
layout(location = 5) flat out vec4 vZ;
layout(location = 6) flat out vec2 vZ1;

vec2 pairOf(double x)
{
    float h = float(x);
    return vec2(h, float(x - double(h)));
}
#ifdef GS_HW_HWINTERP // estudo C: the vertex values for the GPU's interpolation
layout(location = 2) noperspective out vec4 vCol;
layout(location = 3) noperspective out vec4 vTex;
layout(location = 4) noperspective out float vFog;
#endif
#endif

void main()
{
    uint entry = hwEntries[pc.firstEntry + uint(gl_VertexIndex) / 6u];
    uint corner = uint(gl_VertexIndex) % 6u;
    uint idx = entry & 0x7FFFFFFFu;
    int S = int(pc.scale);
    vec2 pos;
    float z;
#ifdef GS_HW_GAME
    vDraw0 = uvec4(entry, 0u, 0u, 0u);
    vDraw1 = uvec4(0u);
    vCol = vec4(0.0);
    vTex = vec4(0.0);
    vHd0 = vec4(0.0);
    vHd1 = vec4(0.0);
    vHd2 = vec4(0.0);
    vHd3 = uvec4(0u);
#ifdef GS_HW_EXACT_Z
    vInv = vec4(0.0);
    vZ = vec4(0.0);
    vZ1 = vec2(0.0);
#endif
    if ((entry & 0x80000000u) != 0u)
    {
        uint v = min(corner, 2u);
        ivec2 p = ivec2(tris[idx].vx[v], tris[idx].vy[v]) * S;
        pos = vec2(p) / 16.0 + 0.5;
        uint depthInfo = tris[idx].depthInfo;
        uint zpsm = (depthInfo >> 14u) & 0x3Fu;
        double zd = v == 0u ? tris[idx].z0 : (v == 1u ? tris[idx].z1 : tris[idx].z2);
        z = float(clampDepth(zpsm, uint(clamp(zd, 0.0lf, 4294967295.0lf)))) * exp2(-32.0);
        uint frameInfo = tris[idx].frameInfo;
        uint texMeta = tris[idx].texMeta;
        bool iip = ((depthInfo >> 21u) & 1u) != 0u;
        bool fst = ((depthInfo >> 22u) & 1u) != 0u;
        vDraw0.y = (tris[idx].testLo & 0xFFFu) |
                   ((tris[idx].alphaLo & 0xFFu) << 12u) |
                   (((texMeta >> 12u) & 7u) << 20u) |
                   ((fst ? 1u : 0u) << 23u) |
                   ((zpsm & 3u) << 24u) |
                   (frameInfo & 0xFC000000u);
        vDraw0.z = (tris[idx].fogColor & 0xFFFFFFu) | ((tris[idx].alphaFix & 0xFFu) << 24u);
        vDraw0.w = tris[idx].fbmsk;
        if (((frameInfo >> 26u) & 1u) != 0u)
        {
            uint slotVal = texSlot[0x100000u + idx];
            uint triSub = 0u;
            if ((slotVal & 0x80000000u) != 0u)
            {
                uint rawSub = tris[idx].hdSubRect;
                if ((rawSub & 0x40000000u) != 0u)
                {
                    slotVal |= 0x40000000u;
                    triSub = rawSub;
                }
                fillHdVaryings(slotVal, triSub);
            }
            vDraw1 = uvec4(tris[idx].texDim, tris[idx].clampLo, tris[idx].clampHi, slotVal);
        }
        vCol = vec4(unpackRgba(iip ? tris[idx].rgba[v] : tris[idx].rgba.z));
        vec2 uv = v == 0u ? tris[idx].uv01.xy : (v == 1u ? tris[idx].uv01.zw : tris[idx].uv2_pad.xy);
        float fog = float((tris[idx].rgba.w >> (8u * v)) & 255u);
        vTex = fst ? vec4(uv, 0.0, fog) : vec4(tris[idx].s[v], tris[idx].t[v], tris[idx].q[v], fog);
#ifdef GS_HW_EXACT_Z
        double ia = tris[idx].invArea, is = tris[idx].invAreaSample;
        float iah = float(ia), ish = float(is);
        vInv = vec4(iah, float(ia - double(iah)), ish, float(is - double(ish)));
        vZ = vec4(pairOf(tris[idx].z2), pairOf(tris[idx].z0 - tris[idx].z2));
        vZ1 = pairOf(tris[idx].z1 - tris[idx].z2);
#endif
    }
    else
    {
        SpriteDraw d = sprites[idx];
        uint edges = d.alphaLo >> 8u;
        int f0x = int(edges & 15u), f0y = int((edges >> 4u) & 15u);
        int f1x = int((edges >> 8u) & 15u), f1y = int((edges >> 12u) & 15u);
        int x0 = f0x != 0 ? (d.drawX0 - 1) * S + (f0x * S + 15) / 16 : d.drawX0 * S;
        int y0 = f0y != 0 ? (d.drawY0 - 1) * S + (f0y * S + 15) / 16 : d.drawY0 * S;
        int x1 = (d.drawX0 + d.drawW - 1) * S + (f1x != 0 ? (f1x * S + 15) / 16 : S);
        int y1 = (d.drawY0 + d.drawH - 1) * S + (f1y != 0 ? (f1y * S + 15) / 16 : S);
        const ivec2 quad[6] = ivec2[6](ivec2(0, 0), ivec2(1, 0), ivec2(0, 1), ivec2(1, 0), ivec2(1, 1), ivec2(0, 1));
        ivec2 q = quad[corner];
        pos = vec2(q.x != 0 ? x1 : x0, q.y != 0 ? y1 : y0);
        uint zpsm = (d.depthInfo >> 14u) & 0x3Fu;
        z = float(clampDepth(zpsm, d.zVal)) * exp2(-32.0);
        vDraw0.y = (d.testLo & 0xFFFu) |
                   ((d.alphaLo & 0xFFu) << 12u) |
                   (((d.texMeta >> 12u) & 7u) << 20u) |
                   (((d.texMeta >> 27u) & 1u) << 23u) |
                   ((zpsm & 3u) << 24u) |
                   (d.frameInfo & 0xFC000000u);
        vDraw0.z = (d.fogAndColor >> 8u) | ((d.alphaFix & 0xFFu) << 24u);
        vDraw0.w = d.fbmsk;
        if (((d.frameInfo >> 26u) & 1u) != 0u)
        {
            uint slotVal = texSlot[idx];
            vDraw1 = uvec4(d.texDim, d.clampLo, d.clampHi, slotVal);
            float Sf = float(S);
            bool linear = ((d.frameInfo >> 31u) & 1u) != 0u;
            float uStart = float(d.uBaseFixed) / 65536.0 + (linear ? 0.5 : 0.0);
            float texUf = uStart + (pos.x / Sf - float(d.drawX0) - 0.5) * (float(d.uStepFixed) / 65536.0);
            float texVf = d.v0f + (d.v1f - d.v0f) * ((pos.y / Sf - float(d.unclippedY0)) * d.invH);
            if ((slotVal & 0x80000000u) != 0u)
            {
                if ((d.stagingTexOff & 0xC0000000u) != 0u)
                {
                    texUf -= float(d.stagingTexRect & 0x7FFu);
                    texVf -= float((d.stagingTexRect >> 11u) & 0x7FFu);
                }
                fillHdVaryings(slotVal, 0u);
            }
            vTex = vec4(texUf, texVf, 0.0, float(d.fogAndColor & 255u));
        }
        else
        {
            vTex = vec4(0.0, 0.0, 0.0, float(d.fogAndColor & 255u));
        }
        vCol = vec4(unpackRgba(d.rgba));
#ifdef GS_HW_EXACT_Z
        vZ = vec4(pairOf(double(d.zVal)), 0.0, 0.0);
#endif
    }
    gl_Position = vec4(pos * pc.ndcScale - 1.0, z, 1.0);
#else
    vInv = vec4(0.0);
    vZ = vec4(0.0);
    vZ1 = vec2(0.0);
#ifdef GS_HW_HWINTERP
    vCol = vec4(0.0);
    vTex = vec4(0.0);
    vFog = 0.0;
#endif
    if ((entry & 0x80000000u) != 0u)
    {
        // Triangle: vertices at (v * S / 16) + 0.5, so the GPU's center X + 0.5 is the sample X / S. Corners 3..5
        // repeat vertex 2 (zero area, no fragments).
        uint v = min(corner, 2u);
        ivec2 p = ivec2(tris[idx].vx[v], tris[idx].vy[v]) * S;
        pos = vec2(p) / 16.0 + 0.5;
        double zd = v == 0u ? tris[idx].z0 : (v == 1u ? tris[idx].z1 : tris[idx].z2);
        uint zpsm = (tris[idx].depthInfo >> 14u) & 0x3Fu;
        z = float(clampDepth(zpsm, uint(clamp(zd, 0.0lf, 4294967295.0lf)))) * exp2(-32.0);
        double ia = tris[idx].invArea, is = tris[idx].invAreaSample;
        float iah = float(ia), ish = float(is);
        vInv = vec4(iah, float(ia - double(iah)), ish, float(is - double(ish)));
        vZ = vec4(pairOf(tris[idx].z2), pairOf(tris[idx].z0 - tris[idx].z2));
        vZ1 = pairOf(tris[idx].z1 - tris[idx].z2);
#ifdef GS_HW_HWINTERP
        vCol = vec4(unpackRgba(tris[idx].rgba[v]));
        vFog = float((tris[idx].rgba.w >> (8u * v)) & 255u);
        vec2 uv = v == 0u ? tris[idx].uv01.xy : (v == 1u ? tris[idx].uv01.zw : tris[idx].uv2_pad.xy);
        vTex = ((tris[idx].depthInfo >> 22u) & 1u) != 0u ? vec4(uv, 0.0, 0.0)
                                                         : vec4(tris[idx].s[v], tris[idx].t[v], tris[idx].q[v], 0.0);
#endif
    }
    else
    {
        // Sprite: the exact sample span of gsSpriteSampleCovers as integer pixel edges of the sample grid.
        SpriteDraw d = sprites[idx];
        uint edges = d.alphaLo >> 8u;
        int f0x = int(edges & 15u), f0y = int((edges >> 4u) & 15u);
        int f1x = int((edges >> 8u) & 15u), f1y = int((edges >> 12u) & 15u);
        int x0 = f0x != 0 ? (d.drawX0 - 1) * S + (f0x * S + 15) / 16 : d.drawX0 * S;
        int y0 = f0y != 0 ? (d.drawY0 - 1) * S + (f0y * S + 15) / 16 : d.drawY0 * S;
        int x1 = (d.drawX0 + d.drawW - 1) * S + (f1x != 0 ? (f1x * S + 15) / 16 : S);
        int y1 = (d.drawY0 + d.drawH - 1) * S + (f1y != 0 ? (f1y * S + 15) / 16 : S);
        const ivec2 quad[6] = ivec2[6](ivec2(0, 0), ivec2(1, 0), ivec2(0, 1), ivec2(1, 0), ivec2(1, 1), ivec2(0, 1));
        ivec2 q = quad[corner];
        pos = vec2(q.x != 0 ? x1 : x0, q.y != 0 ? y1 : y0);
        uint zpsm = (d.depthInfo >> 14u) & 0x3Fu;
        z = float(clampDepth(zpsm, d.zVal)) * exp2(-32.0);
    }
    gl_Position = vec4(pos * pc.ndcScale - 1.0, z, 1.0);
    vEntry = entry;
#endif
}
