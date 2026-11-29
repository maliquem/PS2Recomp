#version 450
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
// Ficha gs-hibrido-b: the target image and its depth from mode B's planes, one subsample per fragment (pixel X of
// the image is subsample X % S of 1x pixel X / S); a page without a plane gives its 1x word.
layout(binding = 0, std430) readonly buffer LocalMemory { uint vram[]; };
layout(binding = 1, std430) readonly buffer ClutMemory { uint clut[]; };
layout(binding = 6, std430) readonly buffer ScalePages { uint scalePages[]; };
layout(binding = 9, std430) readonly buffer ScalePool { uint scalePool[]; };
// Push block shared by gs_hw_load and gs_hw_store (pc.scale: the GS_SAMPLE addressing reads it).
layout(push_constant, std430) uniform HwSyncPush
{
    vec2 ndcScale; // 2 / viewport size in subsamples (load only)
    uint pad;
    uint scale;
    ivec4 rect; // subsamples x0, y0, x1, y1 (end exclusive)
    uint fbp, fbw, fpsm, zbp, zpsm;
    uint flags; // 1: Z, 2: color (gshw::kSyncZ / kSyncColor)
} pc;

#define GS_NO_WRITE
#define GS_SAMPLE
#define GS_SAMPLE_READONLY
#include "gs_common.glsl"

layout(location = 0) out vec4 o;

void main()
{
    ivec2 X = ivec2(gl_FragCoord.xy);
    int S = int(pc.scale);
    ivec2 px = X / S;
    ivec2 sub = X - px * S;
    gsSampleK = uint(sub.y * S + sub.x);
    // The pipeline masks what the flags leave out (color-only: no depth write; Z-only: no color write).
    o = (pc.flags & 2u) != 0u ? unpackUnorm4x8(readSampleFb(pc.fpsm, pc.fbp, pc.fbw, uint(px.x), uint(px.y))) : vec4(0.0);
    uint z = (pc.flags & 1u) != 0u ? readSampleFb(pc.zpsm, pc.zbp, pc.fbw, uint(px.x), uint(px.y)) : 0u;
    gl_FragDepth = float(z) * exp2(-32.0); // exact below 2^24 (Z32 is not eligible when tested or written)
}
