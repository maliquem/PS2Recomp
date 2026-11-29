#version 450
// Texture cache decode (ficha gs-hibrido-b, banco): one rect of the 8192x8192 atlas per cached texture.
layout(push_constant, std430) uniform DecodePush
{
    ivec2 origin, size;
    uint tbp0, texMeta, texDim, texaPacked;
} pc;

void main()
{
    const vec2 q[6] = vec2[6](vec2(0, 0), vec2(1, 0), vec2(0, 1), vec2(1, 0), vec2(1, 1), vec2(0, 1));
    vec2 p = vec2(pc.origin) + q[gl_VertexIndex] * vec2(pc.size);
    gl_Position = vec4(p / 4096.0 - 1.0, 0.0, 1.0);
}
