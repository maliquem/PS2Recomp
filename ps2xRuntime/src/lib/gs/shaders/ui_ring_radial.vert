#version 450

layout(push_constant, std430) uniform RingPush
{
    vec4 rectNdc;    // (ndcMinX, ndcMinY, ndcMaxX, ndcMaxY)
    vec4 centerRad;  // (cxPx, cyPx, radiusPx, pitchDeg)
    vec4 anim;       // (pointerDeg, trailDeg, timeSec, rotRad)
    uvec4 flagsMisc; // (flags, numZones, pad0, pad1)
    uvec4 zones0;    // zones 0..3 packed
    uvec4 zones1;    // zones 4..7 packed
    uvec2 zones2;    // zones 8..9 packed
} pc;

layout(location = 0) out vec2 vLocal;

void main()
{
    const vec2 corners[6] = vec2[6](
        vec2(0.0, 0.0), vec2(1.0, 0.0), vec2(1.0, 1.0),
        vec2(0.0, 0.0), vec2(1.0, 1.0), vec2(0.0, 1.0)
    );
    vec2 c = corners[gl_VertexIndex];
    vec2 ndc = mix(pc.rectNdc.xy, pc.rectNdc.zw, c);
    gl_Position = vec4(ndc, 0.0, 1.0);
    // Quad spans [-1.18, +1.18] in normalized screen space around center (allowing shadow & 8 spikes).
    vLocal = (c * 2.0 - 1.0) * 1.18;
}
