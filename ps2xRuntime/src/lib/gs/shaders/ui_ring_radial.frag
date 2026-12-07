#version 450

layout(location = 0) in vec2 vLocal;
layout(location = 0) out vec4 outColor;

layout(set = 0, binding = 0) uniform sampler2D uDialTex;
layout(set = 1, binding = 0) uniform sampler2D uHubTex;

layout(push_constant, std430) uniform RingPush
{
    vec4 rectNdc;    // (ndcMinX, ndcMinY, ndcMaxX, ndcMaxY)
    vec4 centerRad;  // (cxPx, cyPx, radiusPx, pitchDeg)
    vec4 anim;       // (pointerDeg, trailDeg, timeSec, rotRad)
    uvec4 flagsMisc; // (flags: bit0=rotating, bit1=hitFlash, bit2=missFlash, bit3=colorblind, bit4=highContrast; numZones)
    uvec4 zones0;    // zones 0..3 packed
    uvec4 zones1;    // zones 4..7 packed
    uvec2 zones2;    // zones 8..9 packed
} pc;

uint getPackedZone(uint idx)
{
    if (idx < 4u) return pc.zones0[idx];
    if (idx < 8u) return pc.zones1[idx - 4u];
    return pc.zones2[idx - 8u];
}

vec2 unprojectDial(vec2 screenPt, float cosR, float sinR, float cosP, float sinP, float camDist)
{
    // Un-rotate screen cant (-8 deg) then invert tilted plane perspective.
    vec2 p = vec2(screenPt.x * cosR + screenPt.y * sinR,
                  -screenPt.x * sinR + screenPt.y * cosR);
    float denom = cosP - (p.y / camDist) * sinP;
    if (denom <= 0.18)
        return vec2(99.0);
    float dy = p.y / denom;
    float dx = p.x * (camDist + dy * sinP) / camDist;
    return vec2(dx, dy);
}

float hash21(vec2 p)
{
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}

float angularDist(float a, float b)
{
    float d = mod(a - b + 540.0, 360.0) - 180.0;
    return d;
}

void main()
{
    const float rotRad = pc.anim.w;
    const float cosR = cos(rotRad);
    const float sinR = sin(rotRad);
    const float pitchRad = radians(pc.centerRad.w);
    const float cosP = cos(pitchRad);
    const float sinP = sin(pitchRad);
    const float camDist = 3.2;

    const bool rotating = (pc.flagsMisc.x & 1u) != 0u;
    const bool hitFlash = (pc.flagsMisc.x & 2u) != 0u;
    const bool missFlash = (pc.flagsMisc.x & 4u) != 0u;
    const bool colorblind = (pc.flagsMisc.x & 8u) != 0u;
    const bool highContrast = (pc.flagsMisc.x & 16u) != 0u;
    const float timeSec = pc.anim.z;

    // Sample soft drop shadow beneath tilted dial
    vec2 dialShadow = unprojectDial(vLocal - vec2(0.015, 0.085), cosR, sinR, cosP, sinP, camDist);
    float shadowA = 0.0;
    if (all(lessThanEqual(abs(dialShadow), vec2(1.02))))
    {
        vec2 suv = dialShadow * 0.5 + 0.5;
        float s0 = textureLod(uDialTex, suv, 0.0).a;
        float s1 = textureLod(uDialTex, suv + vec2(0.012, 0.012), 0.0).a;
        float s2 = textureLod(uDialTex, suv - vec2(0.012, 0.012), 0.0).a;
        float s3 = textureLod(uDialTex, suv + vec2(-0.012, 0.012), 0.0).a;
        float s4 = textureLod(uDialTex, suv + vec2(0.012, -0.012), 0.0).a;
        shadowA = 0.58 * (s0 * 0.4 + (s1 + s2 + s3 + s4) * 0.15);
    }

    vec2 dial = unprojectDial(vLocal, cosR, sinR, cosP, sinP, camDist);
    float r = length(dial);
    // Compute screen-space derivative unconditionally outside branches per GLSL/SPIR-V rules
    float pxScale = max(0.004, fwidth(r));
    vec2 dialUv = dial * 0.5 + 0.5;

    vec4 dialTex = (all(greaterThanEqual(dialUv, vec2(0.0))) && all(lessThanEqual(dialUv, vec2(1.0))))
                       ? textureLod(uDialTex, dialUv, 0.0)
                       : vec4(0.0);

    // Subtle dark outer aura behind ring when active so spikes pop over bright 3D scenes
    float auraMask = smoothstep(1.08, 0.72, r) * (rotating ? 0.35 : 0.25);
    float bgAlpha = clamp(shadowA + auraMask * (1.0 - shadowA), 0.0, 0.80);
    vec3 col = vec3(0.01, 0.01, 0.015);
    float alpha = bgAlpha;

    if (dialTex.a > 0.005)
    {
        // Angle clockwise from top (12 o'clock = 0 deg)
        float deg = mod(degrees(atan(dial.x, -dial.y)) + 360.0, 360.0);

        // Base metallic/rune texture with subtle directional light & specular glint
        vec3 baseRgb = dialTex.rgb;
        float ptrRad = radians(pc.anim.x - 90.0);
        vec2 lightDir = rotating ? vec2(cos(ptrRad), sin(ptrRad)) : normalize(vec2(-0.55, -0.83));
        float sheen = 0.5 + 0.5 * dot(normalize(dial + vec2(1e-4)), lightDir);
        float metalMask = smoothstep(0.76, 0.84, r) + smoothstep(0.49, 0.44, r) * smoothstep(0.36, 0.40, r);
        baseRgb *= mix(vec3(0.92), vec3(1.08, 1.03, 0.94), clamp(sheen * metalMask, 0.0, 1.0));

        // Idle arcane mint-jade illumination (matches PS2 command-selection ring aura)
        if (!rotating)
        {
            float pulse = 0.72 + 0.28 * sin(timeSec * 3.1);
            float runeBand = smoothstep(0.37, 0.40, r) * smoothstep(0.51, 0.48, r);
            float innerSeal = smoothstep(0.14, 0.19, r) * smoothstep(0.36, 0.31, r);
            float luma = dot(baseRgb, vec3(0.3, 0.59, 0.11));
            float glowAmt = (runeBand * 0.65 + innerSeal * 0.55) * smoothstep(0.15, 0.65, luma) * pulse;
            baseRgb = mix(baseRgb, vec3(0.72, 0.98, 0.76), glowAmt * 0.85);
            baseRgb += vec3(0.18, 0.45, 0.24) * glowAmt * 0.45;
        }

        // Recessed dial track (r = 0.505 .. 0.695): Hit & Strike (Critical) luminous arcs
        float trackMask = smoothstep(0.505 - pxScale, 0.505 + pxScale, r) *
                          smoothstep(0.695 + pxScale, 0.695 - pxScale, r);
        if (trackMask > 0.001)
        {
            float rMid = (r - 0.505) / (0.695 - 0.505);
            float radialProfile = sin(clamp(rMid, 0.0, 1.0) * 3.14159265);
            float tickPreservation = mix(0.62, 1.15, smoothstep(0.12, 0.55, dot(baseRgb, vec3(0.3, 0.59, 0.11))));

            uint nZones = min(pc.flagsMisc.y, 10u);
            for (uint zi = 0u; zi < nZones; ++zi)
            {
                uint packed = getPackedZone(zi);
                float zStart = float(packed >> 17u) * (1.0 / 32.0);
                float zSweep = float((packed >> 1u) & 0xFFFFu) * (1.0 / 32.0);
                if (zSweep <= 0.1)
                    continue;
                bool isStrike = (packed & 1u) != 0u;

                float halfSweep = 0.5 * zSweep;
                float rel = halfSweep - abs(angularDist(deg, zStart + halfSweep));
                // Analytical angular anti-aliasing (avoids atan 0/360 seam spike from fwidth(deg)).
                float aaDeg = clamp(degrees(0.006 / max(r, 0.2)), 0.35, 2.5);
                float sector = ((zSweep >= 359.9) ? 1.0 : smoothstep(-aaDeg, aaDeg, rel)) * trackMask;

                if (sector > 0.001)
                {
                    // Dark engraved rim around zone boundary
                    float edgeDist = (zSweep >= 359.9)
                                         ? min(rMid, 1.0 - rMid)
                                         : min(rel * 0.12, min(rMid, 1.0 - rMid));
                    float borderMask = 1.0 - smoothstep(0.02, 0.10, edgeDist);

                    vec3 arcCol;
                    if (isStrike)
                    {
                        vec3 outerC = colorblind ? vec3(0.95, 0.22, 0.58) : vec3(0.84, 0.14, 0.09);
                        vec3 coreC  = colorblind ? vec3(1.00, 0.72, 0.90) : vec3(1.00, 0.52, 0.26);
                        float pulse = 0.88 + 0.12 * sin(timeSec * 9.0);
                        arcCol = mix(outerC, coreC, pow(radialProfile, 1.25)) * pulse;
                        if (colorblind)
                        {
                            float relArc = mod(deg - zStart + 360.0, 360.0);
                            float hatch = step(0.5, fract((relArc * 0.45 + rMid * 3.0)));
                            arcCol = mix(arcCol * 0.72, vec3(1.0, 0.95, 0.98), hatch * 0.35);
                        }
                    }
                    else
                    {
                        vec3 outerC = colorblind ? vec3(0.18, 0.62, 0.96) : vec3(0.86, 0.52, 0.16);
                        vec3 coreC  = colorblind ? vec3(0.68, 0.94, 1.00) : vec3(1.00, 0.93, 0.66);
                        arcCol = mix(outerC, coreC, pow(radialProfile, 1.35));
                    }

                    arcCol *= tickPreservation;
                    arcCol = mix(arcCol, vec3(0.08, 0.04, 0.02), borderMask * 0.78);
                    float blendW = sector * (highContrast ? 0.97 : 0.92);
                    baseRgb = mix(baseRgb, arcCol, blendW);
                }
            }
        }

        // Dynamic sweeping comet trail while rotating; pointer needle itself always visible once ring opens
        if (rotating)
        {
            float trailDeg = clamp(pc.anim.y, 6.0, 95.0);
            float behind = mod(pc.anim.x - deg + 360.0, 360.0);
            float rTrail = smoothstep(0.16, 0.24, r) * smoothstep(0.90, 0.80, r);
            if (behind > 0.6 && behind <= trailDeg && rTrail > 0.001)
            {
                float t = 1.0 - (behind / trailDeg);
                float falloff = pow(t, 2.3);
                vec3 trailCol = missFlash ? vec3(1.0, 0.24, 0.20)
                              : hitFlash  ? vec3(0.95, 1.0, 0.72)
                                          : vec3(0.18, 0.96, 0.52);
                float runeBoost = smoothstep(0.38, 0.49, r) * smoothstep(0.52, 0.46, r) * 0.35;
                baseRgb += trailCol * falloff * rTrail * (0.44 + runeBoost);
            }
        }

        // Razor-sharp emerald needle with dark rim and luminous filament core across entire dial (hub to outer spikes)
        {
            float dPtr = angularDist(deg, pc.anim.x);
            float arcPx = abs(radians(dPtr)) * max(r, 0.16);
            float minVisHalf = pxScale * 1.55;
            float halfW = max(mix(0.034, 0.019, clamp(r, 0.0, 1.0)), minVisHalf);
            float rNeedle = smoothstep(0.13, 0.16, r) * smoothstep(0.98, 0.92, r);
            float needleCasing = (1.0 - smoothstep(halfW + pxScale * 0.9, halfW + pxScale * 2.3, arcPx)) * rNeedle;
            float needleRim = (1.0 - smoothstep(halfW * 0.78, halfW + pxScale * 0.75, arcPx)) * rNeedle;
            float needleCore = (1.0 - smoothstep(halfW * 0.28, halfW * 0.68, arcPx)) * rNeedle;
            vec3 nGlowCol = missFlash ? vec3(1.0, 0.28, 0.22)
                          : hitFlash  ? vec3(1.0, 0.98, 0.72)
                                      : vec3(0.24, 1.0, 0.54);
            vec3 nCoreCol = missFlash ? vec3(1.0, 0.90, 0.88) : vec3(0.96, 1.0, 0.97);
            baseRgb = mix(baseRgb, vec3(0.01, 0.04, 0.015), needleCasing * 0.88);
            baseRgb = mix(baseRgb, nGlowCol, needleRim * 0.97);
            baseRgb = mix(baseRgb, nCoreCol, needleCore);
            // Outer radial corona around pointer
            float needleHalo = exp(-arcPx * 17.0) * rNeedle * (rotating ? 0.50 : 0.34);
            baseRgb += nGlowCol * needleHalo;
        }

        // Hit impact shockwave & rune flash
        if (hitFlash)
        {
            float runeIgnite = smoothstep(0.37, 0.43, r) * smoothstep(0.52, 0.46, r);
            float ringPulse = exp(-pow((r - 0.62) * 7.5, 2.0));
            baseRgb += vec3(1.0, 0.92, 0.56) * (0.55 * runeIgnite + 0.45 * ringPulse);
        }

        // Miss / crack shatter fracture lines across the dial
        if (missFlash)
        {
            float angJitter = sin(deg * 0.35 + floor(r * 10.0) * 1.7) * 0.6;
            float crackGrid = abs(sin(radians(deg * 7.0 + angJitter * 25.0))) * abs(sin(r * 22.0 + deg * 0.11));
            float crackLine = smoothstep(0.08, 0.005, crackGrid) * smoothstep(0.18, 0.24, r) * smoothstep(0.86, 0.78, r);
            float n = hash21(floor(dial * 32.0));
            baseRgb = mix(baseRgb * vec3(0.75, 0.45, 0.42), vec3(1.0, 0.32, 0.24), crackLine * (0.65 + 0.35 * n));
            baseRgb += vec3(0.55, 0.06, 0.06) * 0.32;
        }

        // Center ornate brass & amber-jewel hub (uHubTex sampled cleanly in r <= 0.21)
        if (r < 0.225)
        {
            vec2 hubUv = (dial / 0.215) * 0.5 + 0.5;
            if (all(greaterThanEqual(hubUv, vec2(0.0))) && all(lessThanEqual(hubUv, vec2(1.0))))
            {
                vec4 hubTex = textureLod(uHubTex, hubUv, 0.0);
                vec3 hubCol = hubTex.rgb;
                if (hitFlash)
                    hubCol += vec3(0.45, 0.38, 0.15);
                else if (missFlash)
                    hubCol = mix(hubCol, vec3(0.75, 0.14, 0.14), 0.45);
                baseRgb = mix(baseRgb, hubCol, hubTex.a);
            }
        }

        col = mix(col, baseRgb, dialTex.a);
        alpha = max(alpha, dialTex.a);
    }

    outColor = vec4(clamp(col, 0.0, 1.0), clamp(alpha, 0.0, 1.0));
}
