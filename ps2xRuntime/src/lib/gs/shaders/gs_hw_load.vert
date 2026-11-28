#version 450
// Ficha gs-hibrido-b: the batch rect as two triangles, drawn first in the target's render pass (gs_hw_load.frag).
// Push block shared by gs_hw_load and gs_hw_store (pc.scale: the GS_SAMPLE addressing reads it).
layout(push_constant, std430) uniform HwSyncPush
{
    vec2 ndcScale; // 2 / viewport size in subsamples (load only)
    uint pad;
    uint scale;
    ivec4 rect; // subsamples x0, y0, x1, y1 (end exclusive)
    uint fbp, fbw, fpsm, zbp, zpsm;
    uint flags; // 1: Z too
} pc;

void main()
{
    const vec2 q[6] = vec2[6](vec2(0, 0), vec2(1, 0), vec2(0, 1), vec2(1, 0), vec2(1, 1), vec2(0, 1));
    vec2 p = mix(vec2(pc.rect.xy), vec2(pc.rect.zw), q[gl_VertexIndex]);
    gl_Position = vec4(p * pc.ndcScale - 1.0, 0.0, 1.0);
}
