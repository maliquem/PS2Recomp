#version 450
// Etapa N: Present scene (SDR RGBA8 or linear HDR RGBA16F) + paper-white ImGui overlay to scRGB or HDR10 ST.2084.

layout(location = 0) in vec2 vUv;
layout(location = 0) out vec4 outColor;

layout(binding = 0) uniform sampler2D uScene;
layout(binding = 1) uniform sampler2D uOverlay;

layout(push_constant, std430) uniform Params
{
    vec4 rectNorm;     // letterbox (x0, y0, w, h) in swapchain normalized coordinates
    vec4 sceneUvScale; // (activeW / texW, activeH / texH, 0.5 / texW, 0.5 / texH)
    float paper;       // paper white in scRGB units (nits / 80.0)
    float shoulderPeak;// soft shoulder peak in scRGB units (0 = disabled)
    uint flags;        // bit 0: gamma22, bit 1: sceneIsLinearHdr, bit 2: hdr10Output, bit 3: hasOverlay, bit 4: nearestFilter
    uint pad;
} pc;

vec3 hdrEotf(vec3 c, bool gamma22)
{
    c = max(c, vec3(0.0));
    if (gamma22)
        return pow(c, vec3(2.2));
    vec3 lo = c / 12.92;
    vec3 hi = pow((c + 0.055) / 1.055, vec3(2.4));
    return mix(lo, hi, step(vec3(0.04045), c));
}

vec3 rec709ToRec2020(vec3 c)
{
    return vec3(
        0.6274040 * c.r + 0.3292830 * c.g + 0.0433130 * c.b,
        0.0690970 * c.r + 0.9195400 * c.g + 0.0113630 * c.b,
        0.0163910 * c.r + 0.0880130 * c.g + 0.8955960 * c.b);
}

vec3 linearToPq(vec3 norm10k)
{
    const float m1 = 2610.0 / 16384.0;
    const float m2 = 2523.0 / 32.0;
    const float c1 = 3424.0 / 4096.0;
    const float c2 = 2413.0 / 128.0;
    const float c3 = 2392.0 / 128.0;
    vec3 lm1 = pow(clamp(norm10k, 0.0, 1.0), vec3(m1));
    vec3 pq = pow((c1 + c2 * lm1) / (1.0 + c3 * lm1), vec3(m2));
    return mix(vec3(0.0), pq, greaterThan(norm10k, vec3(0.0)));
}

void main()
{
    bool gamma22 = (pc.flags & 1u) != 0u;
    bool sceneLinear = (pc.flags & 2u) != 0u;
    bool hdr10Out = (pc.flags & 4u) != 0u;
    bool hasOverlay = (pc.flags & 8u) != 0u;
    bool nearestFilter = (pc.flags & 16u) != 0u;

    vec3 sceneHdr = vec3(0.0);
    vec2 rectEnd = pc.rectNorm.xy + pc.rectNorm.zw;
    if (all(greaterThanEqual(vUv, pc.rectNorm.xy)) && all(lessThanEqual(vUv, rectEnd)))
    {
        vec2 localUv = (vUv - pc.rectNorm.xy) / max(pc.rectNorm.zw, vec2(1e-5));
        vec2 uvMin = pc.sceneUvScale.zw;
        vec2 uvMax = max(pc.sceneUvScale.xy - pc.sceneUvScale.zw, uvMin);
        vec2 sceneUv = clamp(localUv * pc.sceneUvScale.xy, uvMin, uvMax);
        if (nearestFilter)
        {
            vec2 texDim = max(vec2(textureSize(uScene, 0)), vec2(1.0));
            vec2 activePx = max(pc.sceneUvScale.xy * texDim, vec2(1.0));
            vec2 pxIdx = clamp(floor(localUv * activePx), vec2(0.0), activePx - vec2(1.0));
            sceneUv = (pxIdx + 0.5) / texDim;
        }
        vec3 s = textureLod(uScene, sceneUv, 0.0).rgb;
        if (sceneLinear)
            sceneHdr = max(s, vec3(0.0));
        else
            sceneHdr = hdrEotf(clamp(s, 0.0, 1.0), gamma22) * pc.paper;
    }

    if (pc.shoulderPeak > pc.paper + 1e-4)
    {
        float ks = max(pc.paper, 0.8 * pc.shoulderPeak);
        float mx = max(sceneHdr.r, max(sceneHdr.g, sceneHdr.b));
        if (mx > ks)
        {
            float span = max(pc.shoulderPeak - ks, 1e-4);
            sceneHdr *= (ks + span * tanh((mx - ks) / span)) / mx;
        }
    }

    vec3 hdrRgb = sceneHdr;
    if (hasOverlay)
    {
        vec4 ov = textureLod(uOverlay, clamp(vUv, vec2(0.0), vec2(1.0)), 0.0);
        if (ov.a > 1e-4)
        {
            vec3 ovLin = hdrEotf(clamp(ov.rgb / ov.a, 0.0, 1.0), gamma22) * ov.a * pc.paper;
            hdrRgb = ovLin + sceneHdr * clamp(1.0 - ov.a, 0.0, 1.0);
        }
        else if (any(greaterThan(ov.rgb, vec3(1e-4))))
        {
            vec3 ovLin = hdrEotf(clamp(ov.rgb, 0.0, 1.0), gamma22) * pc.paper;
            hdrRgb = ovLin + sceneHdr;
        }
    }

    hdrRgb = max(hdrRgb, vec3(0.0));
    if (hdr10Out)
    {
        vec3 rec2020Nits = max(rec709ToRec2020(hdrRgb) * 80.0, vec3(0.0));
        outColor = vec4(linearToPq(rec2020Nits / 10000.0), 1.0);
    }
    else
    {
        outColor = vec4(hdrRgb, 1.0);
    }
}
