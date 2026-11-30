#version 450
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
// Mode B on the GPU's raster (ficha gs-hibrido-b): vertex pulling from the compute's draw records. Six vertices per
// draw entry: a sprite's two triangles, or a triangle and a degenerate one. Positions are on the sample grid (S x),
// where pixel X of the target is subsample X % S of 1x pixel X / S, sampled at X / S (the GPU samples X + 0.5).

layout(binding = 0, std430) readonly buffer LocalMemory { uint vram[]; };
layout(binding = 1, std430) readonly buffer ClutMemory { uint clut[]; };
layout(binding = 2, std430) readonly buffer StagingMemory { uint staging[]; };

#ifdef GS_HW_GAME // the backend's variant: the vertex values for the GPU's interpolation (gs_hw.frag)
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

layout(push_constant, std430) uniform HwPush
{
    vec2 ndcScale;   // 2 / target size in samples
    uint firstEntry;
    uint scale;
} pc;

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
#ifndef GS_HW_GAME // the game's hybrid reads no vTex (gs_hw.frag)
layout(location = 3) noperspective out vec4 vTex;
#endif
layout(location = 4) noperspective out float vFog;
#endif

void main()
{
    uint entry = hwEntries[pc.firstEntry + uint(gl_VertexIndex) / 6u];
    uint corner = uint(gl_VertexIndex) % 6u;
    uint idx = entry & 0x7FFFFFFFu;
    int S = int(pc.scale);
    vec2 pos;
    float z;
    vInv = vec4(0.0);
    vZ = vec4(0.0);
    vZ1 = vec2(0.0);
#ifdef GS_HW_HWINTERP
    vCol = vec4(0.0);
#ifndef GS_HW_GAME
    vTex = vec4(0.0);
#endif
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
#ifndef GS_HW_GAME
        vec2 uv = v == 0u ? tris[idx].uv01.xy : (v == 1u ? tris[idx].uv01.zw : tris[idx].uv2_pad.xy);
        vTex = ((tris[idx].depthInfo >> 22u) & 1u) != 0u ? vec4(uv, 0.0, 0.0)
                                                         : vec4(tris[idx].s[v], tris[idx].t[v], tris[idx].q[v], 0.0);
#endif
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
}
