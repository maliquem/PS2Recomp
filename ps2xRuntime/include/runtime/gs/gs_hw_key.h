// Eligibility of a GS draw for the GPU raster path (gs_hw.vert/.frag, ficha gs-hibrido-b) and its pipeline key.
// One rule for the bench (ps2xTest hw_bench.cpp), the PS2X_GS_STATS counters and the backend.
#pragma once

#include "runtime/gs/gs_types.h"

#include <cstdint>

// Reasons a draw stays in the compute (returned negated by gsHwKey).
enum GsHwReason
{
    kHwPrim = 1,  // not a triangle or sprite
    kHwFpsm,      // framebuffer not CT32/CT24
    kHwZ32,       // Z32 tested or written (D32_SFLOAT holds z * 2^-32 exactly only below 2^24)
    kHwDate,      // destination alpha test
    kHwFbmsk,     // partial FBMSK byte worth more than kHwMaskIgnored levels, with blending or a two-pass AFAIL
    kHwBlend,     // blend other than (Cs - Cd) * C + Cd or Cs * C + Cd, or C = Ad
    kHwPabe,      // PABE with the additive blend
    kHwDither,    // DTHE
    kHwWrap,      // COLCLAMP off with blending (the UNORM target clamps)
    kHwTexFb,     // the texture is the framebuffer
    kHwReasons
};
inline const char *const kHwReasonName[kHwReasons] = {"",      "prim",  "fpsm",   "z32",  "date", "fbmsk",
                                                      "blend", "pabe",  "dither", "wrap", "tex-fb"};

// Key bits: 0-1 blend (0 off, 1 dual (Cs-Cd)*A'+Cd, 2 add Cs*A'+Cd, 3 subtract Cd-Cs*A'), 2-5 color write mask RGBA, 6-7 ztst, 8 zwrite,
// 9 alpha test with AFAIL KEEP (the fragment shader's discard), 12-13 AFAIL of a two-pass draw (1 FB_ONLY, 2 ZB_ONLY,
// 3 RGB_ONLY: the passing samples first with bit 9, then the failing ones with AFAIL's writes, gs_vulkan_hw.h kKeyFail),
// 15 partial FBMSK byte without blending or a two-pass AFAIL: two logic-op passes, AND the mask, then OR the color
// outside it (the second pass is kKeyFail too; the device needs the logicOp feature).
constexpr int kHwKeyMsk = 1 << 15;
constexpr uint32_t kHwMaskIgnored = 4u; // her rule for the 8x image: at most 4 levels off
// primOk: a triangle or sprite with its vertices.
inline int gsHwKey(const GSDrawState &st, bool primOk)
{
    const GSContext &c = st.context;
    const uint64_t t = c.test;
    if (!primOk)
        return -kHwPrim;
    if (c.frame.psm != GS_PSM_CT32 && c.frame.psm != GS_PSM_CT24)
        return -kHwFpsm;
    const uint32_t ztst = uint32_t((t >> 17) & 3u);
    const bool zwrite = !c.zbuf.zmask && ztst != 0u;
    if ((c.zbuf.psm & 0xFu) == 0u && (zwrite || ztst >= 2u))
        return -kHwZ32;
    if ((t >> 14) & 1u)
        return -kHwDate;
    uint32_t mask = c.frame.psm == GS_PSM_CT24 ? 0x7u : 0xFu;
    uint32_t partialBytes = 0u;
    for (int k = 0; k < 4; ++k)
    {
        const uint32_t byte = (c.frame.fbmsk >> (k * 8)) & 0xFFu;
        if (byte == 0xFFu)
            mask &= ~(1u << k);
        else if (byte != 0u)
            partialBytes |= 1u << k;
    }
    // Alpha test: a failed sample is dropped (AFAIL KEEP, or ZB_ONLY without a Z write), FB_ONLY / RGB_ONLY on CT24
    // without a Z write are the same as passing, and the rest write what AFAIL keeps in a second pass.
    bool atest = false;
    uint32_t twoPass = 0u;
    bool zw = zwrite;
    if ((t & 1u) && ((t >> 1) & 7u) == 0u)
    {
        // ATST NEVER: every sample fails, so it is one pass without the test that writes what AFAIL keeps
        // (gs_cpu_backend.cpp classifyAlphaTest; RGB_ONLY on CT24 is FB_ONLY, its mask has no A already).
        const uint32_t afail = uint32_t((t >> 12) & 3u);
        if (afail == 0u || afail == 2u)
            mask = 0u;
        if (afail == 3u)
            mask &= 0x7u;
        if (afail != 2u)
            zw = false;
    }
    else if ((t & 1u) && ((t >> 1) & 7u) != 1u)
    {
        const uint32_t afail = uint32_t((t >> 12) & 3u);
        const bool asPass = (afail == 1u || (afail == 3u && c.frame.psm == GS_PSM_CT24)) && !zwrite;
        atest = !asPass;
        if (afail != 0u && !asPass && !(afail == 2u && !zwrite))
            twoPass = afail;
    }
    int blend = 0;
    if (st.prim.abe)
    {
        const uint32_t a = c.alpha & 3u, bb = (c.alpha >> 2) & 3u, cc = (c.alpha >> 4) & 3u, d = (c.alpha >> 6) & 3u;
        // (Cs - Cd) * C + Cd, Cs * C + Cd, or (0 - Cs) * C + Cd (gs_hw.frag: the ROP subtracts the integer Cs * C >> 7)
        const bool sub = a == 2u && bb == 0u;
        if ((a != 0u && !sub) || d != 1u || cc == 1u || (!sub && bb != 1u && bb != 2u))
            return -kHwBlend;
        blend = sub ? 3 : bb == 1u ? 1 : 2;
        if (blend >= 2 && st.pabe)
            return -kHwPabe;
        if (!(st.colclamp & 1u))
            return -kHwWrap;
    }
    if (st.dthe & 1u)
        return -kHwDither;
    if (st.prim.tme && c.tex0.tbp0 == c.frame.fbp * 32u)
        return -kHwTexFb;
    bool partial = (partialBytes & mask) != 0u; // a channel the draw does not write (CT24 A) does not matter
    if (partial && (blend != 0 || twoPass != 0u))
    {
        // No logic op with blending or two passes. Her decision (ficha gpu-modo-c, 2026-11-30): masked bits worth at
        // most kHwMaskIgnored levels in every partial byte are written at 8x; a draw leaves each such channel at most
        // the byte's value off in the 8x image, but blended draws over it read that and add up (no bound in general;
        // max 1 in the bench captures). The 1x pass keeps the bits.
        for (int k = 0; k < 4; ++k)
            if (((partialBytes & mask) >> k) & 1u && ((c.frame.fbmsk >> (k * 8)) & 0xFFu) > kHwMaskIgnored)
                return -kHwFbmsk;
        partial = false;
    }
    return blend | int(mask) << 2 | int(ztst) << 6 | int(zw) << 8 | int(atest) << 9 | int(twoPass) << 12 | (partial ? kHwKeyMsk : 0);
}
