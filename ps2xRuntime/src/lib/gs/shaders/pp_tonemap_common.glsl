// Shared display-resolution supersampled sampling and tone-mapping curves for pp_tonemap.comp and pp_lut.comp.

vec4 ppSampleSrc(sampler2D img, ivec2 q, ivec2 srcSize, ivec2 dstSize)
{
    if (srcSize == dstSize)
        return texelFetch(img, q, 0);
    vec2 scale = vec2(srcSize) / vec2(dstSize);
    vec2 invTexDim = 1.0 / max(vec2(textureSize(img, 0)), vec2(1.0));
    vec2 uvMin = vec2(0.5);
    vec2 uvMax = max(vec2(srcSize) - vec2(0.5), uvMin);
    vec2 center = (vec2(q) + 0.5) * scale;
    if (scale.x > 1.5 || scale.y > 1.5)
    {
        vec2 d = 0.25 * scale;
        vec4 s0 = textureLod(img, clamp(center + vec2(-d.x, -d.y), uvMin, uvMax) * invTexDim, 0.0);
        vec4 s1 = textureLod(img, clamp(center + vec2( d.x, -d.y), uvMin, uvMax) * invTexDim, 0.0);
        vec4 s2 = textureLod(img, clamp(center + vec2(-d.x,  d.y), uvMin, uvMax) * invTexDim, 0.0);
        vec4 s3 = textureLod(img, clamp(center + vec2( d.x,  d.y), uvMin, uvMax) * invTexDim, 0.0);
        return 0.25 * (s0 + s1 + s2 + s3);
    }
    return textureLod(img, clamp(center, uvMin, uvMax) * invTexDim, 0.0);
}

vec3 srgbToLinear(vec3 c)
{
    bvec3 cutoff = lessThanEqual(c, vec3(0.04045));
    vec3 higher = pow(max((c + 0.055) / 1.055, vec3(0.0)), vec3(2.4));
    vec3 lower = c / 12.92;
    return mix(higher, lower, cutoff);
}

vec3 linearToSrgb(vec3 c)
{
    c = clamp(c, 0.0, 1.0);
    bvec3 cutoff = lessThanEqual(c, vec3(0.0031308));
    vec3 higher = 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055;
    vec3 lower = c * 12.92;
    return mix(higher, lower, cutoff);
}

vec3 acesCurve(vec3 x)
{
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

vec3 reinhardCurve(vec3 x)
{
    return x / (1.0 + x);
}

vec3 hablePartial(vec3 x)
{
    const float A = 0.15;
    const float B = 0.50;
    const float C = 0.10;
    const float D = 0.20;
    const float E = 0.02;
    const float F = 0.30;
    return ((x * (A * x + C * B) + D * E) / (x * (A * x + B) + D * F)) - E / F;
}

vec3 applyTonemap(vec3 rgb, uint mode, float exposure)
{
    vec3 lin = srgbToLinear(rgb) * max(exposure, 0.01);
    vec3 mapped = lin;
    if (mode == 1u)
    {
        const float kPre = 1.35;
        vec3 whiteScale = 1.0 / max(acesCurve(vec3(kPre)), vec3(1e-5));
        mapped = acesCurve(lin * kPre) * whiteScale;
    }
    else if (mode == 2u)
    {
        mapped = reinhardCurve(lin) * 2.0;
    }
    else if (mode == 3u)
    {
        const float kPre = 2.2;
        vec3 whiteScale = 1.0 / max(hablePartial(vec3(kPre)), vec3(1e-5));
        mapped = max(hablePartial(lin * kPre) * whiteScale, vec3(0.0));
    }
    return linearToSrgb(mapped);
}
