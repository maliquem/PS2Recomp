#version 450
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
// Texture cache decode (ficha gs-hibrido-b, banco): texel (u, v) of one cached texture with the compute's own
// sampler (sampleUnifiedTexel: swizzle, CLUT, TEXA), so a draw reading the atlas gets the texels the compute reads.
layout(binding = 0, std430) readonly buffer LocalMemory { uint vram[]; };
layout(binding = 1, std430) readonly buffer ClutMemory { uint clut[]; };
layout(binding = 2, std430) readonly buffer StagingMemory { uint staging[]; };

#define GS_NO_WRITE
#undef GS_HW_TEXCACHE // the decode reads VRAM, not the atlas
#include "gs_common.glsl"
#include "gs_shade.glsl"

layout(push_constant, std430) uniform DecodePush
{
    ivec2 origin, size;
    uint tbp0, texMeta, texDim, texaPacked;
} pc;

layout(location = 0) out vec4 o;

void main()
{
    ivec2 t = ivec2(gl_FragCoord.xy) - pc.origin;
    uint tbw = max(pc.texMeta & 0x3Fu, 1u);
    uint tpsm = (pc.texMeta >> 6u) & 0x3Fu;
    uint csm = (pc.texMeta >> 15u) & 1u;
    uint csa = (pc.texMeta >> 16u) & 0x1Fu;
    uint cpsm = (pc.texMeta >> 21u) & 0x3Fu;
    // REGION_CLAMP to the decoded rect: the identity inside it (the draw wraps before reading the atlas).
    uint clampLo = 2u | (2u << 2u) | (uint(pc.size.x - 1) << 14u);
    uint clampHi = uint(pc.size.y - 1) << 2u;
    o = unpackUnorm4x8(sampleUnifiedTexel(pc.tbp0, tbw, tpsm, int(pc.texDim & 0xFFFFu), int(pc.texDim >> 16u), clampLo,
                                          clampHi, pc.texaPacked, cpsm, csm, csa, 0u, 0u, t.x, t.y));
}
