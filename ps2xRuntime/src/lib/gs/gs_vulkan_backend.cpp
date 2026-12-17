#include "runtime/gs/gs_vulkan_backend.h"
#include "runtime/gs/ps2_gif_arbiter.h"
#include "runtime/gs/gs_vulkan_shaders.h"
#include "runtime/gs/ps2_gs_common.h"
#include "ps2_prof.h"
#include "runtime/gs/ps2_gs_memory.h"
#include "runtime/gs/gs_hw_key.h"
#include "runtime/gs/gs_texture_key.h"
#include "ps2_postprocess.h"
#if PS2X_GS_HW
#include "runtime/gs/gs_hd_texture_manager.h"
#endif
#include "ps2_postprocess.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <map>
#include <new>
#include <stdexcept>
#include <type_traits>
#include <atomic>
#include <bitset>
#include <unordered_map>
#include <unordered_set>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <Windows.h>
#else
#include <dlfcn.h>
#endif

namespace
{
constexpr uint32_t kVramBytes = GSMem::MEMORY_SIZE;
constexpr uint32_t kClutBytes = 512u * sizeof(uint16_t);
constexpr uint32_t kStagingBytes = 16u * 1024u * 1024u;
constexpr uint32_t kMaxSprites = 32768u;
constexpr uint32_t kMaxTriangles = 32768u;
constexpr uint32_t kMaxTileHeaders = 61440u + 128u * 128u; // a batch reserves a whole grid; flushes as with 64x64
constexpr uint32_t kMaxTileIndices = 1048576u; // 4 MiB
constexpr uint32_t kTileShift = 4u;            // 16x16 tiles
constexpr uint32_t kTileSize = 1u << kTileShift;
constexpr uint32_t kTileGridW = 128u;          // 2048 px: the whole scissor range, so no draw falls to the CPU
constexpr uint32_t kTileGridH = 128u;
constexpr uint32_t kTileGridSize = kTileGridW * kTileGridH;
// Guest default when DISPLAY is unset; frames are packed (stride = width) and bounded only by the GS coordinate
// range, as in the CPU backend.
constexpr uint32_t kDefaultDisplayWidth = 640u;
constexpr uint32_t kDefaultDisplayHeight = 448u;
constexpr uint32_t kMaxDisplayWidth = 2048u;
constexpr uint32_t kMaxDisplayHeight = 2048u;
constexpr uint32_t kInitialPresentBytes = 640u * 512u * 4u; // grows on demand
// Etapa C2 (render scale): 512 pages of 2048 words; a page's scaled plane is S*S copies of its words.
constexpr uint32_t kScalePageCount = 512u;
constexpr uint32_t kPageWords = 2048u;
constexpr uint64_t kPageBytes = kPageWords * 4u;
constexpr uint32_t kNoScaleSlot = 0xFFFFFFFFu;
constexpr uint32_t kInitialScaleSlots = 64u;
// GSScaleMode::Hardware: the 1x area of the raster's target image (draws past it stay in the compute), and the
// textures a submission's batches decode.
constexpr uint32_t kHwImageW = 1024u;
constexpr uint32_t kHwImageH = 512u;
constexpr uint32_t kMaxHwDecodes = 16384u;
constexpr uint32_t kHwSlotWords = 0x100000u + kMaxTriangles;

// PS2X_GS_STATS=1 (diagnosis, estudo 12): once a second, stderr gets how batches close, the barriers, the
// primitives per tile, the sprite/triangle mix and the GPU time of the raster submissions (a timestamp at the start
// and end of each). Off by default; the image is untouched.
enum StatClose { kCloseUpload, kCloseClut, kCloseCopy, kCloseTex, kCloseFrame, kCloseFlush, kCloseSync, kCloseFull, kCloseHw, kCloseAtlas, kCloseSubmit, kCloseCount };
// Why a page is reduced to 1x without the 1x pass (ficha imagem-autoridade passo 2; PS2X_GS_STATS [gs:reduce]).
enum ReduceWhy { kRTex, kRClut, kRCopy, kRUpload, kRExpand, kRPass, kRReadback, kRPresent, kRScale, kRCount };


// PS2X_GS_STATS, ficha gs-hibrido-a (passos 1 e 2): what a hardware raster path would see. "hw" = framebuffer
// PSMCT32/24 without FBMSK, DATE, FBA, PABE, dither or color wrap, texture not the framebuffer, any Z;
// "s1" = state 1 of estudo 13 (gouraud, no texture, (Cs-Cd)*As+Cd, Z GEQUAL read-only). Per frame (closed at present):
// runs of the state key, of the target and of Z writes; hw passes (a run of hw draws on one target with no texture
// read of a page the run drew); targets; pages seen with two target layouts or sampled with another layout; and which
// pages the draws wrote are read later by textures, CLUT loads, copies, readbacks or the display.
struct GsHw
{
    using Pages = std::bitset<512>;
    uint64_t prevKey = ~0ull, prevTarget = ~0ull;
    int prevHw = -1, prevS1 = -1, prevZw = -1;
    uint16_t tgtLayout[512] = {};
    Pages runPages, drawn, wroteF, multiF, convF, readF[5];
    std::unordered_set<uint64_t> targetsF;
    std::vector<std::array<uint32_t, 4>> convNow, convLast; // page, target layout, texture layout, TBP0
    // Counters printed and cleared once a second.
    uint64_t frames = 0, draws = 0, keyRuns = 0, tgtRuns = 0, zwSwitch = 0, hwSwitch = 0, s1Switch = 0, passes = 0, passesS1 = 0;
    uint64_t hwDraws = 0, hwPx = 0, s1Px = 0, s1HighA = 0, areaS = 0, covS = 0, lines = 0, clears = 0, cpu = 0;
    uint64_t zPx[5] = {}; // hw px by Z: 32, 24, 16, 16S, unused
    uint64_t tgtSum = 0, tgtMax = 0, multiSum = 0, convSum = 0, wroteSum = 0, readSum[5] = {}, readAny = 0;

    static void mark(Pages &p, uint32_t a, uint32_t b)
    {
        for (uint32_t i = a; i <= std::min(b, 511u); ++i)
            p.set(i);
    }
    void layout(uint32_t a, uint32_t b, uint16_t lay)
    {
        for (uint32_t i = a; i <= std::min(b, 511u); ++i)
        {
            if (tgtLayout[i] && tgtLayout[i] != lay)
                multiF.set(i);
            tgtLayout[i] = lay;
        }
    }
    // An upload or copy replaced pages [a, b]: they are no longer a target nor drawn.
    void overwrite(uint32_t a, uint32_t b)
    {
        for (uint32_t i = a; i <= std::min(b, 511u); ++i)
        {
            tgtLayout[i] = 0u;
            drawn.reset(i);
        }
    }
    // kind: 0 texture, 1 CLUT, 2 copy source, 3 readback, 4 display.
    void read(int kind, uint32_t a, uint32_t b)
    {
        Pages r;
        mark(r, a, b);
        readF[kind] |= r & drawn;
    }
    void draw(bool sprite, uint64_t key, uint64_t px, uint64_t cov, uint32_t maxA, const GSDrawState &st, const GSContext &c,
              uint32_t fb0, uint32_t fb1, uint32_t z0, uint32_t z1, bool tex, uint32_t t0, uint32_t t1)
    {
        const uint64_t t = c.test;
        const uint32_t fpsm = c.frame.psm, zpsm = c.zbuf.psm, fbw = std::max<uint32_t>(c.frame.fbw, 1u);
        const bool zread = ((t >> 16) & 1u) && ((t >> 17) & 3u) >= 2u, zw = !c.zbuf.zmask, zUsed = zread || zw;
        const bool texIsFb = tex && c.tex0.tbp0 == c.frame.fbp * 32u;
        const bool hw = (fpsm == GS_PSM_CT32 || fpsm == GS_PSM_CT24) && c.frame.fbmsk == 0u && !((t >> 14) & 1u) &&
                        !(c.fba & 1u) && !st.pabe && !(st.dthe & 1u) && (st.colclamp & 1u) && !texIsFb;
        const bool s1 = hw && !sprite && st.prim.abe && (c.alpha & 0xFFu) == 0x44u && !tex && st.prim.iip && !st.prim.fge &&
                        ((t >> 16) & 7u) == 5u && c.zbuf.zmask && !(t & 1u);
        const uint64_t target = uint64_t(c.frame.fbp & 0x1FFu) | uint64_t(fbw & 0x3Fu) << 9 | uint64_t(fpsm & 0x3Fu) << 15 |
                                (zUsed ? (uint64_t(c.zbuf.zbp & 0x1FFu) << 21 | uint64_t(zpsm & 0x3Fu) << 30 | 1ull << 36) : 0ull);
        ++draws;
        keyRuns += key != prevKey;
        tgtRuns += target != prevTarget;
        zwSwitch += prevZw >= 0 && int(zw) != prevZw;
        hwSwitch += prevHw >= 0 && int(hw) != prevHw;
        s1Switch += prevS1 >= 0 && int(s1) != prevS1;
        if (hw)
        {
            Pages tp;
            if (tex)
                mark(tp, t0, t1);
            if (prevHw != 1 || target != prevTarget || (runPages & tp).any())
            {
                ++passes;
                runPages.reset();
            }
            mark(runPages, fb0, fb1);
            if (zw)
                mark(runPages, z0, z1);
            ++hwDraws;
            hwPx += px;
            zPx[!zUsed ? 4 : zpsm == GS_PSM_Z32 ? 0 : zpsm == GS_PSM_Z24 ? 1 : zpsm == GS_PSM_Z16 ? 2 : 3] += px;
        }
        if (s1)
        {
            passesS1 += prevS1 != 1 || target != prevTarget;
            s1Px += px;
            s1HighA += maxA > 128u ? px : 0u;
        }
        areaS += px;
        covS += cov;
        prevKey = key;
        prevTarget = target;
        prevZw = zw;
        prevHw = hw;
        prevS1 = s1;
        targetsF.insert(target);
        layout(fb0, fb1, uint16_t(0x8000u | (fpsm & 0x3Fu) | (fbw & 0x3Fu) << 6));
        if (zUsed)
            layout(z0, z1, uint16_t(0x8000u | (zpsm & 0x3Fu) | (fbw & 0x3Fu) << 6));
        if (tex)
        {
            const uint16_t lay = uint16_t(0x8000u | (c.tex0.psm & 0x3Fu) | (std::max<uint32_t>(c.tex0.tbw, 1u) & 0x3Fu) << 6);
            for (uint32_t i = t0; i <= std::min(t1, 511u); ++i)
                if (tgtLayout[i] && tgtLayout[i] != lay)
                {
                    if (!convF.test(i) && convNow.size() < 6u)
                        convNow.push_back({i, tgtLayout[i], lay, c.tex0.tbp0});
                    convF.set(i);
                }
            read(0, t0, t1);
        }
        Pages w;
        mark(w, fb0, fb1);
        if (zw)
            mark(w, z0, z1);
        wroteF |= w;
        drawn |= w;
    }
    void frameEnd()
    {
        ++frames;
        tgtSum += targetsF.size();
        tgtMax = std::max<uint64_t>(tgtMax, targetsF.size());
        multiSum += multiF.count();
        convSum += convF.count();
        wroteSum += wroteF.count();
        Pages any;
        for (int k = 0; k < 5; ++k)
        {
            readSum[k] += readF[k].count();
            if (k < 4) // the display reads the scaled planes at S > 1, not the 1x words
                any |= readF[k];
            readF[k].reset();
        }
        convLast = convNow;
        convNow.clear();
        readAny += any.count();
        targetsF.clear();
        multiF.reset();
        convF.reset();
        wroteF.reset();
        prevHw = prevS1 = -1; // a frame ends any pass
    }
    void print()
    {
        std::fprintf(stderr,
                     "[gs:hw] frames %llu draws %llu keyRuns %llu tgtRuns %llu zwSwitch %llu hwSwitch %llu s1Switch %llu passes %llu passesS1 %llu"
                     " | hwDraws %llu hwPx %llu z32 %llu z24 %llu z16 %llu z16s %llu znone %llu s1Px %llu s1HighA %llu areaS %llu covS %llu | lines %llu clears %llu cpu %llu"
                     " | targets %llu max %llu multi %llu conv %llu | wrote %llu read tex %llu clut %llu copy %llu host %llu disp %llu any %llu\n",
                     (unsigned long long)frames, (unsigned long long)draws, (unsigned long long)keyRuns, (unsigned long long)tgtRuns,
                     (unsigned long long)zwSwitch, (unsigned long long)hwSwitch, (unsigned long long)s1Switch, (unsigned long long)passes,
                     (unsigned long long)passesS1, (unsigned long long)hwDraws, (unsigned long long)hwPx, (unsigned long long)zPx[0], (unsigned long long)zPx[1],
                     (unsigned long long)zPx[2], (unsigned long long)zPx[3], (unsigned long long)zPx[4], (unsigned long long)s1Px,
                     (unsigned long long)s1HighA, (unsigned long long)areaS, (unsigned long long)covS, (unsigned long long)lines,
                     (unsigned long long)clears, (unsigned long long)cpu, (unsigned long long)tgtSum, (unsigned long long)tgtMax,
                     (unsigned long long)multiSum, (unsigned long long)convSum, (unsigned long long)wroteSum,
                     (unsigned long long)readSum[0], (unsigned long long)readSum[1], (unsigned long long)readSum[2],
                     (unsigned long long)readSum[3], (unsigned long long)readSum[4], (unsigned long long)readAny);
        std::fprintf(stderr, "[gs:hw] conv (page tgt psm/bw -> tex psm/bw, tbp0):");
        for (const auto &e : convLast)
            std::fprintf(stderr, " %u %x/%u->%x/%u %x", e[0], e[1] & 0x3Fu, (e[1] >> 6) & 0x3Fu, e[2] & 0x3Fu, (e[2] >> 6) & 0x3Fu, e[3]);
        std::fputc('\n', stderr);
        frames = draws = keyRuns = tgtRuns = zwSwitch = hwSwitch = s1Switch = passes = passesS1 = 0;
        hwDraws = hwPx = s1Px = s1HighA = areaS = covS = lines = clears = cpu = 0;
        tgtSum = tgtMax = multiSum = convSum = wroteSum = readAny = 0;
        std::fill(std::begin(readSum), std::end(readSum), 0ull);
        std::fill(std::begin(zPx), std::end(zPx), 0ull);
    }
};
GsHw g_hw;

// PS2X_GS_STATS, ficha gs-hibrido-b passo 2: per present, the hardware path's share (gs_hw_key.h, in samples covered,
// by reason; a second column with AFAIL RGB_ONLY / FB_ONLY with Z taken), the targets, and three simulations of a 1x
// pass that runs only when its blocks (256 bytes) are read. Sims: 0 every cause; 1 inputs frozen (an upload or CLUT
// load over a pending draw's texture/CLUT does not flush: staging and versioned CLUT); 2 frozen and the compute's
// draws pending too (the 1x pass does not depend on which path drew the 8x samples).
// shortcut: triangles write and read by their bounding box; only sprites drop pending writes; the display, save
// states and scale changes are not causes (8x display reads the planes); lines, points and CPU draws are not counted.
// Upgrade if a sim number decides something.
struct GsHwB
{
    using Blocks = std::bitset<16384>;
    enum Cause { kTex, kClut, kCopy, kHost, kInput, kOver, kCompute, kCap, kCauses };
    static constexpr const char *kCauseName[kCauses] = {"tex", "clut", "copy", "host", "input", "over", "compute", "cap"};
    static constexpr size_t kQueueCap = 4096;

    struct Pending
    {
        std::vector<uint16_t> color, z; // blocks still written by this draw
        uint64_t px = 0;
    };
    struct Sim
    {
        bool frozen = false, computePending = false;
        std::vector<Pending> q;
        Blocks w, r; // blocks written / read by pending draws (w rebuilt on drops)
        uint64_t flush[kCauses] = {}, depthSum = 0, depthMax = 0, flushes = 0, ranPx = 0, droppedPx = 0, allPx = 0;

        void run(Cause c)
        {
            if (q.empty())
                return;
            ++flush[c];
            ++flushes;
            depthSum += q.size();
            depthMax = std::max<uint64_t>(depthMax, q.size());
            for (const Pending &p : q)
                ranPx += p.px;
            q.clear();
            w.reset();
            r.reset();
        }
        // Blocks wholly replaced: pending writes there are dead; a draw with none left never runs.
        void drop(const Blocks &full, bool color, bool z)
        {
            if (q.empty() || full.none() || !(full & w).any())
                return;
            w.reset();
            size_t k = 0;
            auto cut = [&](std::vector<uint16_t> &v) {
                v.erase(std::remove_if(v.begin(), v.end(), [&](uint16_t b) { return full.test(b); }), v.end());
            };
            for (Pending &p : q)
            {
                if (color)
                    cut(p.color);
                if (z)
                    cut(p.z);
                if (p.color.empty() && p.z.empty())
                {
                    droppedPx += p.px;
                    continue;
                }
                for (uint16_t b : p.color)
                    w.set(b);
                for (uint16_t b : p.z)
                    w.set(b);
                q[k++] = std::move(p);
            }
            q.resize(k);
        }
    };

    // Estudo 18 (medida 1): the blocks a draw wrote (color or Z) that no upload or copy has touched since, and each
    // texture, CLUT load, copy or readback that reads them, by the buffer read: one [gs:fbread] line per present.
    struct FbRead
    {
        uint64_t n = 0, px = 0;
        size_t blocks = 0, cur = 0; // most drawn blocks one read reached; of them, drawn in this present
        uint16_t lay = 0;           // psm | bw << 6 of the target that drew the first block read
        int box[4] = {INT32_MAX, INT32_MAX, -1, -1};
    };
    Blocks drawnB, drawnNow;
    uint16_t drawnLay[16384] = {};
    std::map<std::array<uint32_t, 5>, FbRead> fbReads; // kind, base block, psm, bw, reader's target page (tex, copy)
    uint64_t fbEv[4] = {}, presentNo = 0;

    // kind: 0 texture, 1 CLUT, 2 copy source, 3 readback; [x0, x1] x [y0, y1] the rect read.
    void fbRead(int kind, const Blocks &r, uint32_t base, uint32_t psm, uint32_t bw, uint32_t dst, uint64_t px, int x0, int y0,
                int x1, int y1)
    {
        const Blocks hit = r & drawnB;
        if (hit.none())
            return;
        ++fbEv[kind];
        FbRead &e = fbReads[{uint32_t(kind), base, psm, bw, dst}];
        ++e.n;
        e.px += px;
        e.blocks = std::max(e.blocks, hit.count());
        e.cur = std::max(e.cur, (hit & drawnNow).count());
        for (size_t i = 0; i < hit.size(); ++i)
            if (hit.test(i))
            {
                e.lay = drawnLay[i];
                break;
            }
        e.box[0] = std::min(e.box[0], x0);
        e.box[1] = std::min(e.box[1], y0);
        e.box[2] = std::max(e.box[2], x1);
        e.box[3] = std::max(e.box[3], y1);
    }
    Sim sim[3];
    uint64_t presents = 0, cov = 0, covOk = 0, covWhy[kHwReasons] = {};
    uint64_t presPages[2] = {}; // a scaled present's display pages: read from a target image [0], stored to the planes [1]
    uint64_t tgtSum = 0, tgtMax = 0, tgtSwitch = 0, tgtTopSum = 0, prevTarget = ~0ull;
    std::unordered_map<uint64_t, uint64_t> tgtCov; // this present: samples by target

    GsHwB()
    {
        sim[1].frozen = sim[2].frozen = true;
        sim[2].computePending = true;
    }

    // Blocks of rect [x0, x1] x [y0, y1] of a buffer (psm, bp, bw); full: the blocks the rect covers whole.
    static void rect(uint32_t psm, uint32_t bp, uint32_t bw, int x0, int y0, int x1, int y1, Blocks *any, Blocks *full)
    {
        x0 = std::max(x0, 0);
        y0 = std::max(y0, 0);
        x1 = std::min(x1, 2047);
        y1 = std::min(y1, 2047);
        if (x1 < x0 || y1 < y0)
            return;
        const uint32_t p = psm & 0x3Fu;
        const bool b16 = p == GS_PSM_CT16 || p == GS_PSM_CT16S || p == GS_PSM_Z16 || p == GS_PSM_Z16S;
        const int bwid = p == GS_PSM_T4 ? 32 : (p == GS_PSM_T8 || b16) ? 16 : 8;
        const int bhgt = (p == GS_PSM_T4 || p == GS_PSM_T8) ? 16 : 8;
        bw = std::max<uint32_t>(bw, 1u);
        for (int by = y0 - y0 % bhgt; by <= y1; by += bhgt)
            for (int bx = x0 - x0 % bwid; bx <= x1; bx += bwid)
            {
                const uint32_t b = GSMem::BlockOf(p, bp, bw, uint32_t(bx), uint32_t(by));
                if (any)
                    any->set(b);
                if (full && bx >= x0 && by >= y0 && bx + bwid - 1 <= x1 && by + bhgt - 1 <= y1)
                    full->set(b);
            }
    }
    static std::vector<uint16_t> list(const Blocks &b)
    {
        std::vector<uint16_t> v;
        for (size_t i = 0; i < b.size(); ++i)
            if (b.test(i))
                v.push_back(uint16_t(i));
        return v;
    }

    // Texel box of the vertices, one texel wider for bilinear, clamped to the texture.
    // shortcut: REGION clamps and wrap ignored (a wrapped box is the whole texture side); upgrade if tex flushes matter.
    static void uvBox(const GSDrawState &st, std::initializer_list<const GSVertex *> vs, int &u0, int &v0, int &u1, int &v1)
    {
        const int tw = std::max(int(st.textureWidth), 1), th = std::max(int(st.textureHeight), 1);
        float a = 1e30f, b = -1e30f, c = 1e30f, d = -1e30f;
        for (const GSVertex *v : vs)
        {
            float u, w;
            if (st.prim.fst)
            {
                u = float(v->u) / 16.0f;
                w = float(v->v) / 16.0f;
            }
            else
            {
                const float q = std::fabs(v->q) > 0.0f ? std::fabs(v->q) : 1.0f;
                u = v->s / q * float(tw);
                w = v->t / q * float(th);
            }
            a = std::min(a, u);
            b = std::max(b, u);
            c = std::min(c, w);
            d = std::max(d, w);
        }
        const bool wrapU = !(a >= 0.0f && b <= float(tw)), wrapV = !(c >= 0.0f && d <= float(th)); // NaN too
        u0 = wrapU ? 0 : std::clamp(int(std::floor(a)) - 1, 0, tw - 1);
        u1 = wrapU ? tw - 1 : std::clamp(int(std::ceil(b)), 0, tw - 1);
        v0 = wrapV ? 0 : std::clamp(int(std::floor(c)) - 1, 0, th - 1);
        v1 = wrapV ? th - 1 : std::clamp(int(std::ceil(d)), 0, th - 1);
    }

    // A draw: target rect [x0, x1] x [y0, y1] (inclusive, 1x), texture box [u0, u1] x [v0, v1] when tex.
    void draw(bool sprite, bool primOk, uint64_t covered, uint64_t px, const GSDrawState &st, int x0, int y0, int x1, int y1,
              bool tex, int u0, int v0, int u1, int v1)
    {
        const GSContext &c = st.context;
        const int key = gsHwKey(st, primOk);
        cov += covered;
        if (key >= 0)
            covOk += covered;
        else
            covWhy[-key] += covered;
        const uint64_t t = c.test;
        const uint32_t fbw = std::max<uint32_t>(c.frame.fbw, 1u), ztst = uint32_t((t >> 17) & 3u);
        const bool zread = ((t >> 16) & 1u) && ztst >= 2u, zw = !c.zbuf.zmask && ((t >> 16) & 1u) && ztst != 0u;
        const uint64_t target = uint64_t(c.frame.fbp & 0x1FFu) | uint64_t(fbw & 0x3Fu) << 9 | uint64_t(c.frame.psm & 0x3Fu) << 15 |
                                ((zread || zw) ? (uint64_t(c.zbuf.zbp & 0x1FFu) << 21 | uint64_t(c.zbuf.psm & 0x3Fu) << 30 | 1ull << 36) : 0ull);
        tgtCov[target] += covered;
        tgtSwitch += prevTarget != ~0ull && target != prevTarget;
        prevTarget = target;

        Blocks cw, cfull, zwb, zfull, zr, tr;
        uint32_t fbmask = c.frame.fbmsk;
        if (c.frame.psm == GS_PSM_CT24)
            fbmask |= 0xFF000000u;
        if (fbmask != 0xFFFFFFFFu)
            rect(c.frame.psm, c.frame.fbp * 32u, fbw, x0, y0, x1, y1, &cw, sprite ? &cfull : nullptr);
        if (zw)
            rect(c.zbuf.psm, c.zbuf.zbp * 32u, fbw, x0, y0, x1, y1, &zwb, sprite ? &zfull : nullptr);
        if (zread)
            rect(c.zbuf.psm, c.zbuf.zbp * 32u, fbw, x0, y0, x1, y1, &zr, nullptr);
        if (tex)
            rect(c.tex0.psm, c.tex0.tbp0, c.tex0.tbw, u0, v0, u1, v1, &tr, nullptr);
        const bool atest = (t & 1u) && ((t >> 1) & 7u) != 1u;
        const bool opaque = !st.prim.abe && fbmask == (c.frame.psm == GS_PSM_CT24 ? 0xFF000000u : 0u) && !atest && !((t >> 14) & 1u);
        const bool zAlways = zw && ztst == 1u;
        const std::vector<uint16_t> listC = list(cw), listZ = list(zwb);
        if (tex)
            fbRead(0, tr, c.tex0.tbp0, c.tex0.psm, c.tex0.tbw, c.frame.fbp, px, u0, v0, u1, v1);
        drawnB |= cw | zwb;
        drawnNow |= cw | zwb;
        for (uint16_t b : listC)
            drawnLay[b] = uint16_t((c.frame.psm & 0x3Fu) | (fbw & 0x3Fu) << 6);
        for (uint16_t b : listZ)
            drawnLay[b] = uint16_t((c.zbuf.psm & 0x3Fu) | (fbw & 0x3Fu) << 6);

        for (Sim &s : sim)
        {
            s.allPx += px;
            if (tex && (tr & s.w).any())
                s.run(kTex);
            const bool pending = key >= 0 || s.computePending;
            // The compute's 8x path writes and reads the target where the 1x of pending draws must land first.
            if (!pending && ((cw | zwb | zr) & s.w).any())
                s.run(kCompute);
            if (pending && s.q.size() >= kQueueCap)
                s.run(kCap);
            if (sprite)
            {
                if (opaque)
                    s.drop(cfull, true, false);
                if (zAlways)
                    s.drop(zfull, false, true);
            }
            if (!pending)
            {
                s.ranPx += px;
                continue;
            }
            Pending p;
            p.color = listC;
            p.z = listZ;
            p.px = px;
            s.w |= cw | zwb;
            if (tex && !s.frozen)
                s.r |= tr;
            s.q.push_back(std::move(p));
        }
    }
    // A CLUT load reads (psm, bp, bw) [x0, x1] x [y0, y1].
    void clut(uint32_t psm, uint32_t bp, uint32_t bw, int x0, int y0, int x1, int y1)
    {
        Blocks b;
        rect(psm, bp, bw, x0, y0, x1, y1, &b, nullptr);
        fbRead(1, b, bp, psm, bw, 0u, uint64_t(x1 - x0 + 1) * uint64_t(y1 - y0 + 1), x0, y0, x1, y1);
        for (Sim &s : sim)
            if ((b & s.w).any())
                s.run(kClut);
            else if (!s.frozen && (b & s.r).any()) // the CLUT a pending draw read changes
                s.run(kInput);
    }
    // A transfer: dir 0 host -> local writes dst; 2 local -> local reads src and writes dst; 1 local -> host reads src.
    void transfer(int dir, uint32_t spsm, uint32_t sbp, uint32_t sbw, int sx, int sy, uint32_t dpsm, uint32_t dbp, uint32_t dbw,
                  int dx, int dy, int w, int h)
    {
        Blocks src, dst, dstFull;
        if (dir != 0)
            rect(spsm, sbp, sbw, sx, sy, sx + w - 1, sy + h - 1, &src, nullptr);
        if (dir != 1)
            rect(dpsm, dbp, dbw, dx, dy, dx + w - 1, dy + h - 1, &dst, &dstFull);
        if (dir != 0)
            fbRead(dir == 1 ? 3 : 2, src, sbp, spsm, std::max<uint32_t>(sbw, 1u), dir == 2 ? dbp >> 5u : 0u, uint64_t(w) * uint64_t(h),
                   sx, sy, sx + w - 1, sy + h - 1);
        drawnB &= ~dstFull; // only a block the upload or copy covers whole counts as replaced: a partial one may keep drawn
        drawnNow &= ~dstFull; // bytes (a CLUT in the last Z16S page row), so the census errs toward counting a read
        for (Sim &s : sim)
        {
            if ((src & s.w).any())
                s.run(dir == 1 ? kHost : kCopy);
            if (dir == 1)
                continue;
            s.drop(dstFull, true, true);
            if (((dst & ~dstFull) & s.w).any()) // a partial block over a pending write: that write lands first
                s.run(kOver);
            else if (!s.frozen && (dst & s.r).any())
                s.run(kInput);
        }
    }
    void present()
    {
        ++presents;
        tgtSum += tgtCov.size();
        tgtMax = std::max<uint64_t>(tgtMax, tgtCov.size());
        uint64_t top = 0;
        for (const auto &e : tgtCov)
            top = std::max(top, e.second);
        tgtTopSum += top;
        tgtCov.clear();
        prevTarget = ~0ull;
        if (!fbReads.empty())
        {
            static constexpr const char *kName[4] = {"tex", "clut", "copy", "host"};
            std::fprintf(stderr, "[gs:fbread] present %llu tex %llu clut %llu copy %llu host %llu", (unsigned long long)presentNo,
                         (unsigned long long)fbEv[0], (unsigned long long)fbEv[1], (unsigned long long)fbEv[2], (unsigned long long)fbEv[3]);
            size_t shown = 0;
            for (const auto &[k, e] : fbReads)
                if (shown++ < 24u)
                    std::fprintf(stderr, " | %s %x/%x/%u dst %x n %llu px %llu blocks %zu cur %zu tgt %x/%u box %d,%d-%d,%d", kName[k[0]],
                                 k[1], k[2], k[3], k[4], (unsigned long long)e.n, (unsigned long long)e.px, e.blocks, e.cur,
                                 e.lay & 0x3Fu, (e.lay >> 6u) & 0x3Fu, e.box[0], e.box[1], e.box[2], e.box[3]);
            if (shown > 24u)
                std::fprintf(stderr, " | +%zu", shown - 24u);
            std::fputc('\n', stderr);
            fbReads.clear();
            std::fill(std::begin(fbEv), std::end(fbEv), 0ull);
        }
        drawnNow.reset();
        ++presentNo;
    }
    void print()
    {
        if (!presents)
            return;
        const double n = double(presents);
        std::fprintf(stderr, "[gs:hwb] presents %llu | cobertura %.1f M/present: elegivel %.1f%% | fora:",
                     (unsigned long long)presents, cov / (1e6 * n), cov ? 100.0 * covOk / cov : 0.0);
        for (int k = 1; k < kHwReasons; ++k)
            if (covWhy[k])
                std::fprintf(stderr, " %s %.1f%%", kHwReasonName[k], 100.0 * covWhy[k] / cov);
        std::fprintf(stderr, " | alvos/present %.2f max %llu, trocas %.1f, maior alvo %.1f%%\n", tgtSum / n,
                     (unsigned long long)tgtMax, tgtSwitch / n, cov ? 100.0 * tgtTopSum / cov : 0.0);
        std::fprintf(stderr, "[gs:hwb] present paginas da imagem %.1f gravadas %.1f por present\n", presPages[0] / n,
                     presPages[1] / n);
        std::memset(presPages, 0, sizeof(presPages));
        for (int i = 0; i < 3; ++i)
        {
            Sim &s = sim[i];
            std::fprintf(stderr, "[gs:hwb] sim%d descargas/present %.1f:", i, s.flushes / n);
            for (int k = 0; k < kCauses; ++k)
                if (s.flush[k])
                    std::fprintf(stderr, " %s %.1f", kCauseName[k], s.flush[k] / n);
            std::fprintf(stderr, " | fila media %.1f max %llu | px 1x rodados %.1f%% caidos %.1f%% (pendentes %zu)\n",
                         s.flushes ? double(s.depthSum) / s.flushes : 0.0, (unsigned long long)s.depthMax,
                         s.allPx ? 100.0 * s.ranPx / s.allPx : 0.0, s.allPx ? 100.0 * s.droppedPx / s.allPx : 0.0, s.q.size());
            std::fill(std::begin(s.flush), std::end(s.flush), 0ull);
            s.depthSum = s.depthMax = s.flushes = s.ranPx = s.droppedPx = s.allPx = 0;
        }
        presents = cov = covOk = tgtSum = tgtMax = tgtSwitch = tgtTopSum = 0;
        std::fill(std::begin(covWhy), std::end(covWhy), 0ull);
    }
};
GsHwB g_hwb;

// PS2X_GS_CAPTURE="file;first;count" (ficha gs-hibrido-a, banco do passo 4): from present #first, count frames of the
// draw stream as submitted (Submit and ClearFramebuffer batches, raw GSPrimitiveBatch), each frame opened by the 1x
// eDRAM at its first draw. Records: 'V' u32 size + bytes, 'B' u32 size + batch, 'P' (present). Off by default.
struct GsCapture
{
    FILE *f = nullptr;
    uint64_t first = 0, end = 0, frame = 0;
    bool snapped = false;
    GsCapture()
    {
        const char *v = std::getenv("PS2X_GS_CAPTURE");
        if (!v || !*v)
            return;
        std::string arg(v);
        const size_t a = arg.find(';'), b = a == std::string::npos ? a : arg.find(';', a + 1);
        if (b == std::string::npos)
            return;
        first = std::strtoull(arg.c_str() + a + 1, nullptr, 10);
        end = first + std::strtoull(arg.c_str() + b + 1, nullptr, 10);
        f = std::fopen(arg.substr(0, a).c_str(), "wb");
    }
    bool active() const { return f && frame >= first && frame < end; }
    void record(char tag, const void *data, uint32_t size)
    {
        std::fputc(tag, f);
        std::fwrite(&size, 4, 1, f);
        if (size)
            std::fwrite(data, 1, size, f);
    }
    void present()
    {
        if (!f)
            return;
        if (active())
            record('P', nullptr, 0u);
        ++frame;
        snapped = false;
        if (frame >= end)
        {
            std::fclose(f);
            f = nullptr;
        }
    }
};
GsCapture g_cap;

struct GsStats
{
    bool on = false;
    std::chrono::steady_clock::time_point last{};
    int closeReason = kCloseSubmit;
    uint64_t presents = 0, submits = 0, batches[kCloseCount] = {}, barriers = 0, barExp = 0, barClut = 0, barRaw = 0, barWaw = 0,
             barWar = 0, emitted = 0, draws = 0, tiles = 0, pairs = 0, maxPairs = 0, worstTile = 0, hist[7] = {};
    uint64_t hwBatches = 0, hwSplits = 0, hwDraws = 0, hwDecodes = 0, hwTexHits = 0, hwRect = 0; // GSScaleMode::Hardware: batches and draws on the raster
    uint64_t hwTexMiss[5] = {}, hwTexFlush = 0, hwTexDrop = 0; // misses: staging, new key, stale by upload/batch/copy
    uint64_t hwLoad = 0, hwStore = 0, hwSync = 0, hwStoreWhy[5] = {}, hwDropWhy[4] = {}; // subsamples loaded into / stored from the target images (hwSync: scratch)
    uint64_t hdHit = 0, hdPending = 0, hdMiss = 0, hdGpuSkip = 0, hdEvict = 0;
    size_t hdResident = 0, hdQueued = 0, hdCompleted = 0, hdFailed = 0;
    bool hdActive = false;
    uint64_t reduceCmds = 0, reducePages[kRCount] = {}, reduceLost = 0, reduceLostInv = 0; // without the 1x pass: pages reduced per ReduceWhy
    uint64_t spr = 0, sprPx = 0, sprAligned = 0, sprBlend = 0, sprZtest = 0, sprZwrite = 0, sprDate = 0;
    uint64_t tri = 0, triPx = 0, triBlend = 0, triZtest = 0, triZwrite = 0, triDate = 0;
    // State mix (estudo 12/13): which GS pixel states the drawn pixels use, keyed by the bits a hardware path cares about.
    std::unordered_map<uint64_t, std::pair<uint64_t, uint64_t>> mix;

    uint64_t state(bool sprite, uint64_t px, const GSDrawState &st, const GSContext &c)
    {
        const uint64_t t = c.test;
        const bool texIsFb = st.prim.tme && c.tex0.tbp0 == c.frame.fbp * 32u;
        const uint64_t k = uint64_t(sprite) | uint64_t(st.prim.abe) << 1 | (c.alpha & 0xFFu) << 2 | ((c.alpha >> 32) & 0xFFu) << 10 |
                           uint64_t(st.prim.tme) << 18 | uint64_t(c.tex0.tfx & 3u) << 19 | uint64_t(c.tex0.tcc & 1u) << 21 |
                           uint64_t(c.tex0.psm & 0x3Fu) << 22 | uint64_t(c.frame.psm & 0x3Fu) << 28 | ((t >> 16) & 7u) << 34 |
                           (t & 0xFu) << 38 | ((t >> 12) & 3u) << 42 | ((t >> 14) & 3u) << 44 | uint64_t(c.frame.fbmsk != 0) << 46 |
                           uint64_t(c.zbuf.zmask) << 47 | uint64_t(c.fba & 1u) << 48 | uint64_t(st.pabe) << 49 |
                           uint64_t(st.colclamp & 1u) << 50 | uint64_t(st.dthe & 1u) << 51 | uint64_t(st.prim.fge) << 52 |
                           uint64_t(texIsFb) << 53 | uint64_t(st.prim.iip) << 54 | ((t >> 4) & 0xFFu) << 55; // 55-62: AREF (estudo 17)
        auto &e = mix[k];
        ++e.first;
        e.second += px;
        return k;
    }
    uint64_t gpuTimed = 0;
    // CPU time blocked on fences (estudo 13): 0 previous submit in flight, 1 present, 2 synchronous copy/fill.
    double waitMs[3] = {};
    uint64_t waits[3] = {};
    double gpuMs = 0.0, gpuMaxMs = 0.0;

    void draw(bool sprite, uint64_t px, bool aligned, bool blend, uint64_t test, bool zmask)
    {
        const bool ztest = ((test >> 16u) & 1u) && ((test >> 17u) & 3u) >= 2u, date = (test >> 14u) & 1u;
        if (sprite) { ++spr; sprPx += px; sprAligned += aligned; sprBlend += blend; sprZtest += ztest; sprZwrite += !zmask; sprDate += date; }
        else { ++tri; triPx += px; triBlend += blend; triZtest += ztest; triZwrite += !zmask; triDate += date; }
    }
    void tick()
    {
        const auto now = std::chrono::steady_clock::now();
        if (last.time_since_epoch().count() == 0) last = now;
        if (now - last < std::chrono::seconds(1)) return;
        last = now;
        uint64_t nb = 0;
        for (uint64_t b : batches) nb += b;
        std::fprintf(stderr,
                     "[gs:stats] presents %llu submits %llu | batches %llu (upload %llu clut %llu copy %llu tex %llu frame %llu flush %llu sync %llu full %llu hw %llu atlas %llu other %llu)"
                     " | barriers %llu (expand %llu clut %llu raw %llu waw %llu war %llu) emitted %llu"
                     " | draws %llu tiles %llu pairs %llu sumMaxPairs %llu worstTile %llu"
                     " | tilesByPairs 1:%llu 2-4:%llu 5-16:%llu 17-64:%llu 65-256:%llu 257-1024:%llu >1024:%llu"
                     " | spr %llu px %llu aligned %llu blend %llu ztest %llu zwrite %llu date %llu"
                     " | tri %llu px %llu blend %llu ztest %llu zwrite %llu date %llu"
                     " | gpu %.2f ms in %llu submits, max %.2f ms"
                     " | wait inflight %.2f ms/%llu present %.2f ms/%llu sync %.2f ms/%llu"
                     " | raster batches %llu split %llu draws %llu textures %llu (cache %llu, miss %llu/%llu/%llu/%llu/%llu, flush %llu drop %llu) rect1x %llu load %llu store %llu\n",
                     (unsigned long long)presents, (unsigned long long)submits, (unsigned long long)nb, (unsigned long long)batches[0],
                     (unsigned long long)batches[1], (unsigned long long)batches[2], (unsigned long long)batches[3], (unsigned long long)batches[4],
                     (unsigned long long)batches[5], (unsigned long long)batches[6], (unsigned long long)batches[7], (unsigned long long)batches[8],
                     (unsigned long long)batches[9], (unsigned long long)batches[10],
                     (unsigned long long)barriers, (unsigned long long)barExp, (unsigned long long)barClut, (unsigned long long)barRaw,
                     (unsigned long long)barWaw, (unsigned long long)barWar, (unsigned long long)emitted, (unsigned long long)draws,
                     (unsigned long long)tiles, (unsigned long long)pairs, (unsigned long long)maxPairs, (unsigned long long)worstTile,
                     (unsigned long long)hist[0], (unsigned long long)hist[1], (unsigned long long)hist[2], (unsigned long long)hist[3],
                     (unsigned long long)hist[4], (unsigned long long)hist[5], (unsigned long long)hist[6],
                     (unsigned long long)spr, (unsigned long long)sprPx, (unsigned long long)sprAligned, (unsigned long long)sprBlend,
                     (unsigned long long)sprZtest, (unsigned long long)sprZwrite, (unsigned long long)sprDate,
                     (unsigned long long)tri, (unsigned long long)triPx, (unsigned long long)triBlend, (unsigned long long)triZtest,
                     (unsigned long long)triZwrite, (unsigned long long)triDate,
                     gpuMs, (unsigned long long)gpuTimed, gpuMaxMs, waitMs[0], (unsigned long long)waits[0], waitMs[1],
                     (unsigned long long)waits[1], waitMs[2], (unsigned long long)waits[2], (unsigned long long)hwBatches,
                     (unsigned long long)hwSplits, (unsigned long long)hwDraws, (unsigned long long)hwDecodes, (unsigned long long)hwTexHits, (unsigned long long)hwTexMiss[0],
                     (unsigned long long)hwTexMiss[1], (unsigned long long)hwTexMiss[2], (unsigned long long)hwTexMiss[3],
                     (unsigned long long)hwTexMiss[4], (unsigned long long)hwTexFlush, (unsigned long long)hwTexDrop,
                     (unsigned long long)hwRect,
                     (unsigned long long)hwLoad, (unsigned long long)hwStore);
        std::vector<std::pair<uint64_t, std::pair<uint64_t, uint64_t>>> top(mix.begin(), mix.end());
        std::sort(top.begin(), top.end(), [](const auto &a, const auto &b) { return a.second.second > b.second.second; });
        std::fprintf(stderr, "[gs:mix] keys %zu", top.size());
        for (size_t i = 0; i < top.size() && i < 24; ++i)
            std::fprintf(stderr, " | %llx %llu %llu", (unsigned long long)top[i].first, (unsigned long long)top[i].second.first,
                         (unsigned long long)top[i].second.second);
        std::fputc('\n', stderr);
        if (hwBatches)
            std::fprintf(stderr, "[gs:hwsync] store compute %llu evict %llu evictz %llu other %llu submit/present %llu | fresh pages dropped compute %llu expand %llu upload %llu other %llu\n",
                         (unsigned long long)hwStoreWhy[0], (unsigned long long)hwStoreWhy[1], (unsigned long long)hwStoreWhy[2],
                         (unsigned long long)hwStoreWhy[3], (unsigned long long)hwStoreWhy[4], (unsigned long long)hwDropWhy[0],
                         (unsigned long long)hwDropWhy[1], (unsigned long long)hwDropWhy[2], (unsigned long long)hwDropWhy[3]);
        if (reduceCmds || reduceLost || reduceLostInv)
            std::fprintf(stderr, "[gs:reduce] cmds %llu | pages tex %llu clut %llu copy %llu upload %llu expand %llu pass %llu readback %llu present %llu scale %llu | lost %llu (invalidated %llu)\n",
                         (unsigned long long)reduceCmds, (unsigned long long)reducePages[kRTex], (unsigned long long)reducePages[kRClut],
                         (unsigned long long)reducePages[kRCopy], (unsigned long long)reducePages[kRUpload], (unsigned long long)reducePages[kRExpand],
                         (unsigned long long)reducePages[kRPass], (unsigned long long)reducePages[kRReadback], (unsigned long long)reducePages[kRPresent],
                         (unsigned long long)reducePages[kRScale], (unsigned long long)reduceLost, (unsigned long long)reduceLostInv);
        if (hdActive || hdHit || hdPending || hdMiss || hdGpuSkip || hdEvict)
            std::fprintf(stderr, "[gs:hd] hit %llu pending %llu miss %llu gpuskip %llu evict %llu | resident %zu queue %zu ready %zu failed %zu\n",
                         (unsigned long long)hdHit, (unsigned long long)hdPending, (unsigned long long)hdMiss,
                         (unsigned long long)hdGpuSkip, (unsigned long long)hdEvict,
                         hdResident, hdQueued, hdCompleted, hdFailed);
        g_hw.print();
        g_hwb.print();
        const bool keep = on;
        *this = GsStats{};
        on = keep;
        last = now;
    }
};
GsStats g_stats{[] { const char *v = std::getenv("PS2X_GS_STATS"); return v && *v == '1'; }()};
// Records why the next closeTileBatchUnlocked() happens.
void statClose(int reason) { g_stats.closeReason = reason; }
// PS2X_GS_GPU=1 (pedido dela, 2026-11-29): once a second, the GPU time per frame by part, from timestamps written
// at every change of part (bottom of pipe, so a part owns the time until its work ends), and the GPU's busy share.
// The C raster's parts (decode, load, runs) come from gshw::g_partHook. Off by default; the image is untouched.
enum GpuPart { kPOther, kPDecode, kPLoad, kPRuns, kPStore, kPExpand, kPSamples, kP1x, kPReadback, kPPresent1x,
               kPPresentS, kPPresentCopy, kPCount };
static_assert(kPDecode == gshw::kPartDecode && kPLoad == gshw::kPartLoad && kPRuns == gshw::kPartRuns);
constexpr uint32_t kPartCap = 4096u;
constexpr int kElemSrc = 11, kElemState = 6;
static_assert(kElemSrc * kElemState == kGsElemCells);
const char *const kElemSrcName[kElemSrc] = {"ModelA", "ModelB", "ModelC", "ModelD", "StdPoly", "CpSciPoly", "FEFF",
                                            "PATH1-outro", "PATH2", "PATH3", "sem-caminho"};
const char *const kElemStateName[kElemState] = {"transp-e1", "transp-outro", "aditivo", "sprite-peq", "sprite-grande",
                                                "tri-opaco"};
// The current packet's source (estudo 10, 2.2: entry PCs of the VU1 programs).
// shortcut: Shadow Hearts' VU1 program PCs and names; move to a per-game table if another recomp times elements.
int elemSource()
{
    const GsSource s = g_gsSource;
    if (s.path == 2u)
        return 8;
    if (s.path == 3u)
        return 9;
    if (s.path != 1u)
        return 10;
    const uint32_t pc = s.vu1Pc;
    return pc < 0x02d8u ? 0 : pc < 0x0620u ? 1 : pc < 0x08d0u ? 2 : pc <= 0x0d20u ? 3
         : pc >= 0x1700u && pc < 0x1800u ? 5 : pc >= 0x1800u && pc < 0x1c00u ? 4 : pc >= 0x2000u && pc < 0x3000u ? 6 : 7;
}
// State class: estudo 13's state 1 (gouraud, no texture, (Cs-Cd)*As+Cd, Z GEQUAL read-only), other blends, additive
// (Cs*X + Cd), opaque sprites under / from 64x64, opaque triangles.
int elemState(bool sprite, const GSDrawState &st, uint64_t area)
{
    const GSContext &c = st.context;
    const uint64_t t = c.test;
    const uint32_t a = static_cast<uint32_t>(c.alpha & 0xFFu);
    if (st.prim.abe)
    {
        if (!sprite && a == 0x44u && !st.prim.tme && st.prim.iip && !st.prim.fge && ((t >> 16) & 7u) == 5u && c.zbuf.zmask &&
            !(t & 1u))
            return 0;
        return (((a >> 2) & 3u) == 2u && ((a >> 6) & 3u) == 1u) ? 2 : 1;
    }
    return sprite ? (area >= 4096u ? 4 : 3) : 5;
}
struct GsGpu
{
    bool on = false;
    std::mutex m; // the submission thread reads its parts, the present thread its own
    double ms[kPCount] = {};
    double cellMs[kGsElemCells] = {}, cellSub[kGsElemCells] = {};
    uint64_t frames = 0u;
    std::atomic<uint64_t> cut{0u}; // the emulation and present threads count cuts outside m
    std::chrono::steady_clock::time_point last{};
    void add(const double *partMs, const double *elemMs, const double *elemSub)
    {
        std::lock_guard<std::mutex> g(m);
        for (int i = 0; i < kPCount; ++i)
            ms[i] += partMs[i];
        for (int i = 0; elemMs && i < kGsElemCells; ++i)
            cellMs[i] += elemMs[i], cellSub[i] += elemSub[i];
    }
    void frame()
    {
        std::lock_guard<std::mutex> g(m);
        ++frames;
        const auto now = std::chrono::steady_clock::now();
        if (last.time_since_epoch().count() == 0)
            last = now;
        const double wall = std::chrono::duration<double, std::milli>(now - last).count();
        if (wall < 1000.0)
            return;
        double total = 0.0;
        for (const double v : ms)
            total += v;
        const double f = 1.0 / double(frames);
        std::fprintf(stderr, "[gs:gpu] quadros %llu | ms/quadro %.2f: outros %.2f decod %.2f carregar %.2f raster %.2f gravar %.2f"
                             " expandir %.2f amostras %.2f 1x %.2f leitura %.2f present1x %.2f presentS %.2f copiaS %.2f |"
                             " uso %.0f%% | cortes %llu\n",
                     (unsigned long long)frames, total * f, ms[kPOther] * f, ms[kPDecode] * f, ms[kPLoad] * f, ms[kPRuns] * f,
                     ms[kPStore] * f, ms[kPExpand] * f, ms[kPSamples] * f, ms[kP1x] * f, ms[kPReadback] * f,
                     ms[kPPresent1x] * f, ms[kPPresentS] * f, ms[kPPresentCopy] * f, 100.0 * total / wall,
                     (unsigned long long)cut.exchange(0u));
        std::string e;
        char buf[96];
        for (int i = 0; i < kGsElemCells; ++i)
            if (cellSub[i] > 0.0 || cellMs[i] > 0.0)
            {
                std::snprintf(buf, sizeof(buf), " %s/%s %.3f %.3f", kElemSrcName[i / kElemState], kElemStateName[i % kElemState],
                              cellMs[i] * f, cellSub[i] * f * 1.0e-6);
                e += buf;
            }
        std::fprintf(stderr, "[gs:elem] quadros %llu | ms e M subamostras por quadro:%s\n", (unsigned long long)frames, e.c_str());
        std::fill(std::begin(ms), std::end(ms), 0.0);
        std::fill(std::begin(cellMs), std::end(cellMs), 0.0);
        std::fill(std::begin(cellSub), std::end(cellSub), 0.0);
        frames = 0u;
        last = now;
    }
};
GsGpu g_gpu{[] { const char *v = std::getenv("PS2X_GS_GPU"); return v && (*v == '1' || *v == '2'); }()};
// PS2X_GS_GPU=2: only the first and last timestamp of each command buffer (all in "outros"), to bound what the
// timestamps between parts cost.
const bool g_gpuCoarse = [] { const char *v = std::getenv("PS2X_GS_GPU"); return v && *v == '2'; }();
// PS2X_GS_GPUDROP=<source bits> and PS2X_GS_GPUDROPST=<state bits> (timing only, the image is wrong): with PS2X_GS_GPU,
// draws whose source and state are both in the masks are not drawn (an unset mask is every bit). Neither set: none.
struct GpuDrop
{
    uint32_t src = ~0u, st = ~0u;
    bool on = false;
};
const GpuDrop g_gpuDrop = [] {
    GpuDrop d;
    const char *a = std::getenv("PS2X_GS_GPUDROP"), *b = std::getenv("PS2X_GS_GPUDROPST");
    if (a && *a)
        d.src = uint32_t(std::strtoul(a, nullptr, 0)), d.on = true;
    if (b && *b)
        d.st = uint32_t(std::strtoul(b, nullptr, 0)), d.on = true;
    return d;
}();
const GSVulkanBackend *g_partSelf = nullptr; // shortcut: one backend per process, upgrade if tests time two at once
// PS2X_GS_STATS=t (ficha gs-hibrido-c passo 4): once a second, only the time the emulation thread spends in the
// backend (entry to exit, the lock wait, the command recording), the fence waits and the GPU time, without the
// counters of =1. shortcut: the sums race with the present thread's print (diagnosis only).
enum { kTSubmit, kTUpload, kTTransfer, kTClut, kTRecord, kTLock, kTCount };
struct GsTimes
{
    bool on = false;
    double ms[kTCount] = {};
    uint64_t n[kTCount] = {};
    std::chrono::steady_clock::time_point last{};
};
GsTimes g_times{[] { const char *v = std::getenv("PS2X_GS_STATS"); return v && *v == 't'; }()};
struct TimeIn
{
    int slot;
    std::chrono::steady_clock::time_point t0 = g_times.on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    void locked() const // the lock is taken: the wait so far goes to kTLock
    {
        if (g_times.on)
            g_times.ms[kTLock] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    ~TimeIn()
    {
        if (!g_times.on)
            return;
        g_times.ms[slot] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        ++g_times.n[slot];
    }
};
void timesTick()
{
    const auto now = std::chrono::steady_clock::now();
    if (g_times.last.time_since_epoch().count() == 0)
        g_times.last = now;
    if (now - g_times.last < std::chrono::seconds(1))
        return;
    g_times.last = now;
    const double *m = g_times.ms;
    std::fprintf(stderr, "[gs:times] presents %llu submits %llu | ms/s: submit %.1f (%llu) upload %.1f (%llu) transfer %.1f clut %.1f"
                         " record %.1f lock %.1f | wait inflight %.1f present %.1f sync %.1f | gpu %.1f in %llu\n",
                 (unsigned long long)g_stats.presents, (unsigned long long)g_stats.submits, m[kTSubmit],
                 (unsigned long long)g_times.n[kTSubmit], m[kTUpload], (unsigned long long)g_times.n[kTUpload], m[kTTransfer],
                 m[kTClut], m[kTRecord], m[kTLock], g_stats.waitMs[0], g_stats.waitMs[1], g_stats.waitMs[2], g_stats.gpuMs,
                 (unsigned long long)g_stats.gpuTimed);
    g_times = GsTimes{true, {}, {}, now};
    g_stats.presents = g_stats.submits = g_stats.gpuTimed = 0u;
    g_stats.gpuMs = 0.0;
    for (int i = 0; i < 3; ++i)
        g_stats.waitMs[i] = 0.0, g_stats.waits[i] = 0u;
}
// Times a fence wait into g_stats.waitMs[site] when PS2X_GS_STATS is on.
struct StatWait
{
    int site;
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    ~StatWait()
    {
        if (!g_stats.on && !g_times.on)
            return;
        g_stats.waitMs[site] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        ++g_stats.waits[site];
    }
};

// Mode B: invArea / S^2 must round like the division the raster shader did, not as x * (1/S^2), which /fp:fast allows.
// Not inlined, so the precise mode stays with the division under /GL.
#if defined(_MSC_VER)
#pragma float_control(precise, on, push)
__declspec(noinline)
#endif
double divideBySampleArea(double invArea, uint32_t scale)
{
    return invArea / static_cast<double>(scale * scale);
}
#if defined(_MSC_VER)
#pragma float_control(pop)
#endif

float fabsQ(float q)
{
    return (std::fabs(q) > 1.0e-8f) ? q : 1.0f;
}

bool isFourBitIndexedPsm(uint8_t psm)
{
    return psm == GS_PSM_T4 || psm == GS_PSM_T4HL || psm == GS_PSM_T4HH;
}

bool isEightBitIndexedPsm(uint8_t psm)
{
    return psm == GS_PSM_T8 || psm == GS_PSM_T8H;
}

bool isIndexedPsm(uint8_t psm)
{
    return isFourBitIndexedPsm(psm) || isEightBitIndexedPsm(psm);
}

uint32_t packTexa(const GSTexaReg &texa)
{
    return static_cast<uint32_t>(texa.ta0) |
           (static_cast<uint32_t>(texa.ta1) << 8u) |
           (texa.aem ? (1u << 16u) : 0u);
}

uint32_t packTexMeta(const GSTex0Reg &tex)
{
    return (static_cast<uint32_t>(tex.tbw) & 0x3Fu) |
           ((static_cast<uint32_t>(tex.psm) & 0x3Fu) << 6u) |
           ((static_cast<uint32_t>(tex.tfx) & 0x3u) << 12u) |
           ((static_cast<uint32_t>(tex.tcc) & 0x1u) << 14u) |
           ((static_cast<uint32_t>(tex.csm) & 0x1u) << 15u) |
           ((static_cast<uint32_t>(tex.csa) & 0x1Fu) << 16u) |
           ((static_cast<uint32_t>(tex.cpsm) & 0x3Fu) << 21u);
}

uint32_t bytesForPixels(uint8_t psm, uint32_t pixels)
{
    switch (psm)
    {
    case GS_PSM_CT32:
    case GS_PSM_Z32:
        return pixels * 4u;
    case GS_PSM_CT24:
    case GS_PSM_Z24:
        return pixels * 3u;
    case GS_PSM_CT16:
    case GS_PSM_CT16S:
    case GS_PSM_Z16:
    case GS_PSM_Z16S:
        return pixels * 2u;
    case GS_PSM_T8:
    case GS_PSM_T8H:
        return pixels;
    case GS_PSM_T4:
    case GS_PSM_T4HL:
    case GS_PSM_T4HH:
        return (pixels + 1u) / 2u;
    default:
        return 0u;
    }
}

uint64_t mix64(uint64_t x) // splitmix64's finalizer (the texture cache's CLUT signatures)
{
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27u)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31u);
}

void computePsmPageRange(uint32_t psm, uint32_t baseBlock, uint32_t bw,
                         uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1,
                         uint32_t &firstPage, uint32_t &lastPage)
{
    const uint32_t basePage = baseBlock >> 5u;
    uint32_t pageWShift = 6u;
    uint32_t pageHShift = 5u;
    uint32_t pagesPerRow = std::max<uint32_t>(bw, 1u);
    if (psm == GS_PSM_CT16 || psm == GS_PSM_CT16S || psm == GS_PSM_Z16 || psm == GS_PSM_Z16S)
    {
        pageWShift = 6u;
        pageHShift = 6u;
    }
    else if (psm == GS_PSM_T8)
    {
        pageWShift = 7u;
        pageHShift = 6u;
        pagesPerRow = std::max<uint32_t>(bw >> 1u, 1u);
    }
    else if (psm == GS_PSM_T4)
    {
        pageWShift = 7u;
        pageHShift = 7u;
        pagesPerRow = std::max<uint32_t>(bw >> 1u, 1u);
    }
    firstPage = basePage + (y0 >> pageHShift) * pagesPerRow + (x0 >> pageWShift);
    lastPage = basePage + (y1 >> pageHShift) * pagesPerRow + (x1 >> pageWShift) + ((baseBlock & 31u) != 0u ? 1u : 0u);
}

// The pages a draw's rect touches in its frame or Z buffer, one per page cell: computePsmPageRange's range also holds
// the pages between the rect's rows, where a texture upload would close the batch (ficha gpu-modo-c 3b). false for an
// unaligned base or a rect past the buffer's width (the caller keeps the range).
bool computeTargetPageMask(uint32_t psm, uint32_t baseBlock, uint32_t bw, uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1,
                           std::array<uint64_t, 8> &out)
{
    const bool b16 = psm == GS_PSM_CT16 || psm == GS_PSM_CT16S || psm == GS_PSM_Z16 || psm == GS_PSM_Z16S;
    const bool b8 = psm == GS_PSM_T8 || psm == GS_PSM_T4;
    const uint32_t ws = b8 ? 7u : 6u, hs = psm == GS_PSM_T4 ? 7u : (b16 || psm == GS_PSM_T8) ? 6u : 5u; // as computePsmPageRange
    const uint32_t perRow = std::max<uint32_t>(b8 ? bw >> 1u : bw, 1u);
    if ((baseBlock & 31u) || x0 > x1 || y0 > y1 || (x1 >> ws) >= perRow)
        return false;
    const uint32_t px0 = x0 >> ws, px1 = x1 >> ws;
    const uint32_t count = px1 - px0 + 1u;
    const uint32_t basePage = baseBlock >> 5u;
    for (uint32_t py = y0 >> hs; py <= (y1 >> hs); ++py)
    {
        uint32_t p = (basePage + py * perRow + px0) & 511u;
        uint32_t rem = count;
        while (rem > 0u)
        {
            const uint32_t w = p >> 6u;
            const uint32_t bit = p & 63u;
            const uint32_t take = std::min<uint32_t>(rem, 64u - bit);
            out[w] |= (take == 64u) ? ~0ull : (((1ull << take) - 1ull) << bit);
            p = (p + take) & 511u;
            rem -= take;
        }
    }
    return true;
}

// The pages a rect of a buffer touches, by the blocks it reaches (computePsmPageRange's range also holds the gaps
// between rows, and a whole page more past an unaligned base); false for a rect past 2047, which wraps (the caller
// keeps the range).
bool computePsmPageMask(uint32_t psm, uint32_t baseBlock, uint32_t bw, uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1,
                        std::array<uint64_t, 8> &out)
{
    if (x0 > x1 || y0 > y1 || x1 > 2047u || y1 > 2047u)
        return false;
    const bool b16 = psm == GS_PSM_CT16 || psm == GS_PSM_CT16S || psm == GS_PSM_Z16 || psm == GS_PSM_Z16S;
    const uint32_t bwid = psm == GS_PSM_T4 ? 32u : (psm == GS_PSM_T8 || b16) ? 16u : 8u;
    const uint32_t bhgt = (psm == GS_PSM_T4 || psm == GS_PSM_T8) ? 16u : 8u;
    bw = std::max<uint32_t>(bw, 1u);
    for (uint32_t by = y0 - y0 % bhgt; by <= y1; by += bhgt)
        for (uint32_t bx = x0 - x0 % bwid; bx <= x1; bx += bwid)
        {
            const uint32_t page = (GSMem::BlockOf(psm, baseBlock, bw, bx, by) >> 5u) & 511u;
            out[page >> 6u] |= 1ull << (page & 63u);
        }
    return true;
}

void decodeDisplaySize(uint64_t display64, uint32_t &outWidth, uint32_t &outHeight)
{
    const uint32_t dw = static_cast<uint32_t>((display64 >> 32u) & 0x0FFFu);
    const uint32_t dh = static_cast<uint32_t>((display64 >> 44u) & 0x07FFu);
    const uint32_t magh = static_cast<uint32_t>((display64 >> 23u) & 0x0Fu);

    outWidth = (dw + 1u) / (magh + 1u);
    outHeight = dh + 1u;
    if (outWidth < 64u || outHeight < 64u)
    {
        outWidth = kDefaultDisplayWidth;
        outHeight = kDefaultDisplayHeight;
    }
    outWidth = std::min<uint32_t>(outWidth, kMaxDisplayWidth);
    outHeight = std::min<uint32_t>(outHeight, kMaxDisplayHeight);
}

GSFrameReg decodeDisplayFrame(uint64_t dispfb64)
{
    GSFrameReg frame{};
    frame.fbp = static_cast<uint32_t>(dispfb64 & 0x1FFu);
    frame.fbw = static_cast<uint32_t>((dispfb64 >> 9u) & 0x3Fu);
    frame.psm = static_cast<uint8_t>((dispfb64 >> 15u) & 0x1Fu);
    return frame;
}

bool hasDisplaySetup(uint64_t display64, const GSFrameReg &frame)
{
    const uint32_t dw = static_cast<uint32_t>((display64 >> 32u) & 0x0FFFu);
    const uint32_t dh = static_cast<uint32_t>((display64 >> 44u) & 0x07FFu);
    const uint32_t magh = static_cast<uint32_t>((display64 >> 23u) & 0x0Fu);
    return frame.fbw != 0u || dw != 0u || dh != 0u || magh != 0u;
}

bool isPresentablePsm(uint8_t psm)
{
    return psm == GS_PSM_CT32 || psm == GS_PSM_CT24 || psm == GS_PSM_CT16 || psm == GS_PSM_CT16S;
}

std::vector<std::string> &hostInstanceExtensions()
{
    static std::vector<std::string> s_extensions;
    return s_extensions;
}

template <typename Handle>
uint64_t handleBits(Handle h)
{
    if constexpr (std::is_pointer_v<Handle>)
        return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(h));
    else
        return static_cast<uint64_t>(h);
}

bool loadVulkanLibrary(ps2vk::Dispatch &vk, std::string *outReason)
{
#if defined(_WIN32)
    HMODULE lib = LoadLibraryA("vulkan-1.dll");
    if (!lib)
    {
        if (outReason) *outReason = "vulkan-1.dll not found";
        return false;
    }
    vk.library = lib;
    vk.vkGetInstanceProcAddr = reinterpret_cast<ps2vk::PFN_vkGetInstanceProcAddr>(
        GetProcAddress(lib, "vkGetInstanceProcAddr"));
#else
    void *lib = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!lib)
        lib = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
    if (!lib)
    {
        if (outReason) *outReason = "libvulkan.so.1 not found";
        return false;
    }
    vk.library = lib;
    vk.vkGetInstanceProcAddr = reinterpret_cast<ps2vk::PFN_vkGetInstanceProcAddr>(
        dlsym(lib, "vkGetInstanceProcAddr"));
#endif
    if (!vk.vkGetInstanceProcAddr)
    {
        if (outReason) *outReason = "vkGetInstanceProcAddr missing";
        return false;
    }
    vk.vkCreateInstance = reinterpret_cast<ps2vk::PFN_vkCreateInstance>(
        vk.vkGetInstanceProcAddr(nullptr, "vkCreateInstance"));
    return vk.vkCreateInstance != nullptr;
}

void unloadVulkanLibrary(ps2vk::Dispatch &vk)
{
    if (!vk.library)
        return;
#if defined(_WIN32)
    FreeLibrary(static_cast<HMODULE>(vk.library));
#else
    dlclose(vk.library);
#endif
    vk = {};
}
void writeDescriptorSet(const ps2vk::Dispatch &vk, ps2vk::VkDevice device, ps2vk::VkDescriptorSet ds,
                        const ps2vk::VkDescriptorBufferInfo *infos, uint32_t count)
{
    ps2vk::VkWriteDescriptorSet writes[9]{};
    for (uint32_t i = 0u; i < count; ++i)
    {
        writes[i].sType = ps2vk::VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = ds;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1u;
        writes[i].descriptorType = ps2vk::VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &infos[i];
    }
    vk.vkUpdateDescriptorSets(device, count, writes, 0u, nullptr);
}

constexpr ps2vk::VkFlags kHostVisibleCoherent =
    ps2vk::VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | ps2vk::VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
constexpr ps2vk::VkFlags kHostVisibleCached = kHostVisibleCoherent | ps2vk::VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
} // namespace

// Outside the namespace: ps2x_hwbench (ficha gs-hibrido-a) counts with the same function.
// Subsample centers of a triangle inside the scissor at scale S (mode B grid: pixel p, offsets i/S; S = 1 is the 1x
// pixel count). Vertices in 12.4 after the offset. Only for PS2X_GS_STATS: ties on edges count as inside.
uint64_t gsCoveredSamples(const int32_t (&x)[3], const int32_t (&y)[3], const GSScissorReg &sc, uint32_t S)
{
    double vx[3], vy[3];
    for (int i = 0; i < 3; ++i) { vx[i] = x[i] * double(S) / 16.0; vy[i] = y[i] * double(S) / 16.0; }
    const int64_t sx0 = int64_t(sc.x0) * S, sx1 = int64_t(sc.x1) * S + S - 1, sy0 = int64_t(sc.y0) * S, sy1 = int64_t(sc.y1) * S + S - 1;
    const int64_t r0 = std::max<int64_t>(int64_t(std::ceil(std::min({vy[0], vy[1], vy[2]}))), sy0);
    const int64_t r1 = std::min<int64_t>(int64_t(std::floor(std::max({vy[0], vy[1], vy[2]}))), sy1);
    uint64_t n = 0;
    for (int64_t r = r0; r <= r1; ++r)
    {
        double lo = 1e30, hi = -1e30;
        for (int e = 0; e < 3; ++e)
        {
            const double ay = vy[e], by = vy[(e + 1) % 3], ax = vx[e], bx = vx[(e + 1) % 3];
            if ((r < ay && r < by) || (r > ay && r > by))
                continue;
            const double xi = ay == by ? std::min(ax, bx) : ax + (bx - ax) * (r - ay) / (by - ay);
            const double xj = ay == by ? std::max(ax, bx) : xi;
            lo = std::min(lo, xi);
            hi = std::max(hi, xj);
        }
        const int64_t c0 = std::max<int64_t>(int64_t(std::ceil(lo)), sx0), c1 = std::min<int64_t>(int64_t(std::floor(hi)), sx1);
        if (c1 >= c0)
            n += uint64_t(c1 - c0 + 1);
    }
    return n;
}

GSVulkanBackend::GSVulkanBackend()
{
    static_assert(sizeof(TransferPush) == 80u);
    static_assert(sizeof(GpuSpriteDraw) == 112u);
    static_assert(sizeof(GpuTriangleDraw) == 256u);
    static_assert(offsetof(GpuTriangleDraw, invAreaSample) == 240u);
    static_assert(offsetof(GpuTriangleDraw, z0) == 128u);
    static_assert(offsetof(GpuTriangleDraw, rgba) == 160u);
    static_assert(sizeof(GpuTileHeader) == 16u);
    static_assert(sizeof(PresentPush) == 76u);
    m_cmds.reserve(512u);
    m_batchDraws.reserve(4096u);
    m_deferredUploads.reserve(16u);
    m_tileCounts.assign(kTileGridSize, 0u);
    m_tileCursor.assign(kTileGridSize, 0u);
}

namespace ps2gs_internal
{
    void stopAsyncForBackend(const GSRasterBackend *backend);
    void drainAsyncForBackend(const GSRasterBackend *backend);
}

GSVulkanBackend::~GSVulkanBackend()
{
    ps2gs_internal::stopAsyncForBackend(this);
    destroyVulkan();
}

void GSVulkanBackend::SetHostInstanceExtensions(std::vector<std::string> extensions)
{
    hostInstanceExtensions() = std::move(extensions);
}

const std::vector<std::string> &GSVulkanBackend::GetHostInstanceExtensions()
{
    return hostInstanceExtensions();
}

const std::vector<std::string> &ps2gsGetHostVulkanInstanceExtensions()
{
    return hostInstanceExtensions();
}

std::unique_ptr<GSVulkanBackend> GSVulkanBackend::CreateIfAvailable(std::string *outReason)
{
    auto backend = std::make_unique<GSVulkanBackend>();
    if (!backend->initVulkan(outReason))
        return nullptr;
    return backend;
}

void GSVulkanBackend::setPageRange(PageMask &mask, uint32_t firstPage, uint32_t lastPage)
{
    if (lastPage < firstPage)
        return;
    const uint32_t span = lastPage - firstPage + 1u;
    if (span >= 512u)
    {
        mask.fill(~0ull);
        return;
    }
    auto setLinear = [&mask](uint32_t lo, uint32_t hi) {
        const uint32_t w0 = lo >> 6u, w1 = hi >> 6u;
        const uint64_t m0 = ~0ull << (lo & 63u);
        const uint64_t m1 = ~0ull >> (63u - (hi & 63u));
        if (w0 == w1)
        {
            mask[w0] |= (m0 & m1);
            return;
        }
        mask[w0] |= m0;
        for (uint32_t w = w0 + 1u; w < w1; ++w)
            mask[w] = ~0ull;
        mask[w1] |= m1;
    };
    const uint32_t lo = firstPage & 511u;
    const uint32_t end = lo + span - 1u;
    if (end < 512u)
        setLinear(lo, end);
    else
    {
        setLinear(lo, 511u);
        setLinear(0u, end - 512u);
    }
}

bool GSVulkanBackend::masksOverlap(const PageMask &a, const PageMask &b)
{
    for (size_t i = 0u; i < a.size(); ++i)
        if ((a[i] & b[i]) != 0ull)
            return true;
    return false;
}

bool GSVulkanBackend::maskOverlapsRange(const PageMask &mask, uint32_t firstPage, uint32_t lastPage)
{
    if (lastPage < firstPage)
        return false;
    const uint32_t span = lastPage - firstPage + 1u;
    if (span >= 512u)
    {
        for (uint64_t w : mask)
            if (w != 0ull)
                return true;
        return false;
    }
    auto testLinear = [&mask](uint32_t lo, uint32_t hi) -> bool {
        const uint32_t w0 = lo >> 6u, w1 = hi >> 6u;
        const uint64_t m0 = ~0ull << (lo & 63u);
        const uint64_t m1 = ~0ull >> (63u - (hi & 63u));
        if (w0 == w1)
            return (mask[w0] & (m0 & m1)) != 0ull;
        if ((mask[w0] & m0) != 0ull)
            return true;
        for (uint32_t w = w0 + 1u; w < w1; ++w)
            if (mask[w] != 0ull)
                return true;
        return (mask[w1] & m1) != 0ull;
    };
    const uint32_t lo = firstPage & 511u;
    const uint32_t end = lo + span - 1u;
    if (end < 512u)
        return testLinear(lo, end);
    return testLinear(lo, 511u) || testLinear(0u, end - 512u);
}

void GSVulkanBackend::mergeMasks(PageMask &dst, const PageMask &src)
{
    for (size_t i = 0u; i < dst.size(); ++i)
        dst[i] |= src[i];
}

bool GSVulkanBackend::initVulkan(std::string *outReason)
{
    if (!loadVulkanLibrary(m_vk, outReason))
        return false;

    uint32_t instApiVersion = ps2vk::VK_API_VERSION_1_0;
    if (const auto enumInstVer = reinterpret_cast<ps2vk::VkResult(PS2_VKAPI_PTR *)(uint32_t *)>(
            m_vk.vkGetInstanceProcAddr(nullptr, "vkEnumerateInstanceVersion")))
    {
        uint32_t ver = 0u;
        if (enumInstVer(&ver) == ps2vk::VK_SUCCESS && ver >= 0x00401000u)
            instApiVersion = std::min<uint32_t>(ver, 0x00403000u);
    }

    ps2vk::VkApplicationInfo app{};
    app.sType = ps2vk::VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "PS2Recomp GS Vulkan";
    app.apiVersion = instApiVersion;

    std::vector<const char *> instExts;
    for (const std::string &ext : hostInstanceExtensions())
        instExts.push_back(ext.c_str());

    bool hostSurfaceExts = !instExts.empty();
    if (hostSurfaceExts)
    {
        using PFN_vkEnumInstExt = ps2vk::VkResult(PS2_VKAPI_PTR *)(const char *, uint32_t *, void *);
        const auto enumInstExt = reinterpret_cast<PFN_vkEnumInstExt>(
            m_vk.vkGetInstanceProcAddr(nullptr, "vkEnumerateInstanceExtensionProperties"));
        if (enumInstExt)
        {
            struct VkExtProp
            {
                char extensionName[256];
                uint32_t specVersion;
            };
            uint32_t extCount = 0u;
            if (enumInstExt(nullptr, &extCount, nullptr) == ps2vk::VK_SUCCESS && extCount > 0u)
            {
                std::vector<VkExtProp> props(extCount);
                if (enumInstExt(nullptr, &extCount, props.data()) == ps2vk::VK_SUCCESS)
                {
                    for (uint32_t i = 0u; i < extCount; ++i)
                    {
                        if (std::strcmp(props[i].extensionName, "VK_EXT_swapchain_colorspace") == 0)
                        {
                            instExts.push_back("VK_EXT_swapchain_colorspace");
                            break;
                        }
                    }
                }
            }
        }
    }

    ps2vk::VkInstanceCreateInfo instInfo{};
    instInfo.sType = ps2vk::VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    instInfo.pApplicationInfo = &app;
    instInfo.enabledExtensionCount = static_cast<uint32_t>(instExts.size());
    instInfo.ppEnabledExtensionNames = instExts.empty() ? nullptr : instExts.data();

    if (m_vk.vkCreateInstance(&instInfo, nullptr, &m_instance) != ps2vk::VK_SUCCESS)
    {
        // Retry with just the surface extensions before dropping swapchain support completely.
        instExts.clear();
        for (const std::string &ext : hostInstanceExtensions())
            instExts.push_back(ext.c_str());
        instInfo.enabledExtensionCount = static_cast<uint32_t>(instExts.size());
        instInfo.ppEnabledExtensionNames = instExts.empty() ? nullptr : instExts.data();
        if (instExts.empty() || m_vk.vkCreateInstance(&instInfo, nullptr, &m_instance) != ps2vk::VK_SUCCESS)
        {
            // The GS still runs without surface extensions; the host then uses its CPU-upload presenter.
            hostSurfaceExts = false;
            instInfo.enabledExtensionCount = 0u;
            instInfo.ppEnabledExtensionNames = nullptr;
            if (m_vk.vkCreateInstance(&instInfo, nullptr, &m_instance) != ps2vk::VK_SUCCESS)
            {
                instApiVersion = ps2vk::VK_API_VERSION_1_0;
                app.apiVersion = instApiVersion;
                if (m_vk.vkCreateInstance(&instInfo, nullptr, &m_instance) != ps2vk::VK_SUCCESS)
                {
                    if (outReason) *outReason = "vkCreateInstance failed";
                    destroyVulkan();
                    return false;
                }
            }
        }
    }

#define LOAD_INST(fn) \
    m_vk.fn = reinterpret_cast<ps2vk::PFN_##fn>(m_vk.vkGetInstanceProcAddr(m_instance, #fn)); \
    if (!m_vk.fn) { if (outReason) *outReason = "Missing " #fn; destroyVulkan(); return false; }

    LOAD_INST(vkDestroyInstance);
    LOAD_INST(vkEnumeratePhysicalDevices);
    LOAD_INST(vkGetPhysicalDeviceProperties);
    LOAD_INST(vkGetPhysicalDeviceFeatures);
    LOAD_INST(vkGetPhysicalDeviceQueueFamilyProperties);
    LOAD_INST(vkGetPhysicalDeviceMemoryProperties);
    LOAD_INST(vkCreateDevice);
    LOAD_INST(vkGetDeviceProcAddr);
#undef LOAD_INST

    uint32_t devCount = 0u;
    if (m_vk.vkEnumeratePhysicalDevices(m_instance, &devCount, nullptr) != ps2vk::VK_SUCCESS || devCount == 0u)
    {
        if (outReason) *outReason = "No Vulkan physical devices";
        destroyVulkan();
        return false;
    }
    std::vector<ps2vk::VkPhysicalDevice> devices(devCount);
    if (m_vk.vkEnumeratePhysicalDevices(m_instance, &devCount, devices.data()) != ps2vk::VK_SUCCESS)
    {
        if (outReason) *outReason = "vkEnumeratePhysicalDevices failed";
        destroyVulkan();
        return false;
    }

    ps2vk::VkPhysicalDevice selected = nullptr;
    uint32_t selectedFamily = 0u;
    uint32_t selectedTsBits = 0u;
    uint32_t selectedQueueCount = 1u;
    ps2vk::VkPhysicalDeviceProperties selectedProps{};
    bool selectedRaster = false; // dualSrcBlend and graphics in the family: GSScaleMode::Hardware
    ps2vk::VkBool32 selectedLogicOp = ps2vk::VK_FALSE;
    ps2vk::VkBool32 selectedAniso = ps2vk::VK_FALSE;
    ps2vk::VkBool32 selectedBc = ps2vk::VK_FALSE;
    for (ps2vk::VkPhysicalDevice cand : devices)
    {
        ps2vk::VkPhysicalDeviceProperties props{};
        m_vk.vkGetPhysicalDeviceProperties(cand, &props);
        if (props.deviceType == ps2vk::VK_PHYSICAL_DEVICE_TYPE_CPU)
            continue;
        ps2vk::VkPhysicalDeviceFeatures feats{};
        m_vk.vkGetPhysicalDeviceFeatures(cand, &feats);
        if (!feats.shaderFloat64 || !feats.shaderInt64) // the raster uses both
            continue;

        uint32_t famCount = 0u;
        m_vk.vkGetPhysicalDeviceQueueFamilyProperties(cand, &famCount, nullptr);
        std::vector<ps2vk::VkQueueFamilyProperties> fams(famCount);
        m_vk.vkGetPhysicalDeviceQueueFamilyProperties(cand, &famCount, fams.data());
        for (uint32_t i = 0u; i < famCount; ++i)
        {
            if ((fams[i].queueFlags & ps2vk::VK_QUEUE_COMPUTE_BIT) == 0u)
                continue;
            if (!selected ||
                (selectedProps.deviceType != ps2vk::VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU &&
                 props.deviceType == ps2vk::VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU))
            {
                selected = cand;
                selectedFamily = i;
                selectedTsBits = fams[i].timestampValidBits;
                selectedQueueCount = fams[i].queueCount;
                selectedProps = props;
                selectedRaster = feats.dualSrcBlend && (fams[i].queueFlags & 0x1u) != 0u; // VK_QUEUE_GRAPHICS_BIT
                selectedLogicOp = selectedRaster && feats.logicOp;
                selectedAniso = feats.samplerAnisotropy;
                selectedBc = feats.textureCompressionBC;
            }
            break;
        }
    }

    if (!selected)
    {
        if (outReason) *outReason = "No hardware Vulkan compute device with shaderFloat64 and shaderInt64";
        destroyVulkan();
        return false;
    }

    m_physicalDevice = selected;
    m_queueFamily = selectedFamily;
    m_deviceName = selectedProps.deviceName;
    // VkPhysicalDeviceLimits is raw bytes in the loader: maxImageDimension2D at 4, maxStorageBufferRange at 28.
    {
        uint32_t dim2D = 0u, storageRange = 0u;
        std::memcpy(&dim2D, selectedProps.limits.raw + 4, sizeof(dim2D));
        std::memcpy(&storageRange, selectedProps.limits.raw + 28, sizeof(storageRange));
        if (dim2D != 0u)
            m_maxImageDim2D = dim2D;
        if (storageRange != 0u)
            m_maxStorageBufferRange = storageRange;
    }
    m_vk.vkGetPhysicalDeviceMemoryProperties(selected, &m_memProps);

    // A second queue in the family lets the host present without taking the GS lock.
    const float prios[2] = {1.0f, 1.0f};
    const uint32_t queueCount = (hostSurfaceExts && selectedQueueCount >= 2u) ? 2u : 1u;
    ps2vk::VkDeviceQueueCreateInfo qInfo{};
    qInfo.sType = ps2vk::VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qInfo.queueFamilyIndex = m_queueFamily;
    qInfo.queueCount = queueCount;
    qInfo.pQueuePriorities = prios;

    ps2vk::VkPhysicalDeviceFeatures enabledFeats{};
    enabledFeats.shaderFloat64 = ps2vk::VK_TRUE;
    enabledFeats.shaderInt64 = ps2vk::VK_TRUE;
    enabledFeats.dualSrcBlend = selectedRaster ? ps2vk::VK_TRUE : ps2vk::VK_FALSE;
    enabledFeats.logicOp = selectedLogicOp; // the raster's partial FBMSK (gs_hw_key.h kHwKeyMsk)
    enabledFeats.samplerAnisotropy = selectedAniso;
    enabledFeats.textureCompressionBC = selectedBc;
    m_hwCapable = selectedRaster;
    m_anisotropyCapable = (selectedAniso != ps2vk::VK_FALSE);
    m_bcCapable = (selectedBc != ps2vk::VK_FALSE);

    ps2vk::VkDeviceCreateInfo devInfo{};
    devInfo.sType = ps2vk::VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    devInfo.queueCreateInfoCount = 1u;
    devInfo.pQueueCreateInfos = &qInfo;
    devInfo.pEnabledFeatures = &enabledFeats;

    gshw::DynamicStateSupport eds{};
    if (selectedRaster && instApiVersion >= 0x00401000u && selectedProps.apiVersion >= 0x00401000u)
        eds = gshw::queryDynamicStateSupport(reinterpret_cast<void *>(m_vk.vkGetInstanceProcAddr), m_instance, selected);

    gshw::DynamicStateFeatureChain dynChain{};
    auto buildDevExts = [&](bool withSwapchain, bool withEds1, bool withEds3, std::vector<const char *> &outExts) {
        outExts.clear();
        if (withSwapchain)
            outExts.push_back("VK_KHR_swapchain");
        if (withEds1)
            outExts.push_back("VK_EXT_extended_dynamic_state");
        if (withEds3)
            outExts.push_back("VK_EXT_extended_dynamic_state3");
        gshw::buildDynamicStateFeatureChain(withEds1, withEds3, dynChain);
        devInfo.pNext = dynChain.pNext;
        devInfo.enabledExtensionCount = static_cast<uint32_t>(outExts.size());
        devInfo.ppEnabledExtensionNames = outExts.empty() ? nullptr : outExts.data();
    };

    std::vector<const char *> devExts;
    bool swapchainEnabled = false;
    bool created = false;
    if (eds.eds1 || eds.eds3)
    {
        swapchainEnabled = hostSurfaceExts;
        buildDevExts(swapchainEnabled, eds.eds1, eds.eds3, devExts);
        created = m_vk.vkCreateDevice(selected, &devInfo, nullptr, &m_device) == ps2vk::VK_SUCCESS;
    }
    if (!created)
    {
        eds = {};
        if (hostSurfaceExts)
        {
            swapchainEnabled = true;
            buildDevExts(true, false, false, devExts);
            created = m_vk.vkCreateDevice(selected, &devInfo, nullptr, &m_device) == ps2vk::VK_SUCCESS;
        }
        if (!created)
        {
            swapchainEnabled = false;
            buildDevExts(false, false, false, devExts);
            created = m_vk.vkCreateDevice(selected, &devInfo, nullptr, &m_device) == ps2vk::VK_SUCCESS;
        }
    }
    if (!created)
    {
        if (outReason) *outReason = "vkCreateDevice failed";
        destroyVulkan();
        return false;
    }
    m_extDynState1 = eds.eds1;
    m_extDynState3 = eds.eds3;

#define LOAD_DEV(fn) \
    m_vk.fn = reinterpret_cast<ps2vk::PFN_##fn>(m_vk.vkGetDeviceProcAddr(m_device, #fn)); \
    if (!m_vk.fn) { if (outReason) *outReason = "Missing device " #fn; destroyVulkan(); return false; }

    LOAD_DEV(vkDestroyDevice);
    LOAD_DEV(vkGetDeviceQueue);
    LOAD_DEV(vkDeviceWaitIdle);
    LOAD_DEV(vkQueueSubmit);
    LOAD_DEV(vkCreateBuffer);
    LOAD_DEV(vkDestroyBuffer);
    LOAD_DEV(vkGetBufferMemoryRequirements);
    LOAD_DEV(vkAllocateMemory);
    LOAD_DEV(vkFreeMemory);
    LOAD_DEV(vkBindBufferMemory);
    LOAD_DEV(vkMapMemory);
    LOAD_DEV(vkUnmapMemory);
    LOAD_DEV(vkCreateDescriptorSetLayout);
    LOAD_DEV(vkDestroyDescriptorSetLayout);
    LOAD_DEV(vkCreatePipelineLayout);
    LOAD_DEV(vkDestroyPipelineLayout);
    LOAD_DEV(vkCreateShaderModule);
    LOAD_DEV(vkDestroyShaderModule);
    LOAD_DEV(vkCreateComputePipelines);
    LOAD_DEV(vkDestroyPipeline);
    LOAD_DEV(vkCreateDescriptorPool);
    LOAD_DEV(vkDestroyDescriptorPool);
    LOAD_DEV(vkAllocateDescriptorSets);
    LOAD_DEV(vkUpdateDescriptorSets);
    LOAD_DEV(vkCreateCommandPool);
    LOAD_DEV(vkDestroyCommandPool);
    LOAD_DEV(vkResetCommandPool);
    LOAD_DEV(vkAllocateCommandBuffers);
    LOAD_DEV(vkBeginCommandBuffer);
    LOAD_DEV(vkEndCommandBuffer);
    LOAD_DEV(vkCmdBindPipeline);
    LOAD_DEV(vkCmdBindDescriptorSets);
    LOAD_DEV(vkCmdPushConstants);
    LOAD_DEV(vkCmdDispatch);
    LOAD_DEV(vkCmdPipelineBarrier);
    LOAD_DEV(vkCmdCopyBuffer);
    LOAD_DEV(vkCmdFillBuffer);
    LOAD_DEV(vkCreateFence);
    LOAD_DEV(vkDestroyFence);
    LOAD_DEV(vkWaitForFences);
    LOAD_DEV(vkResetFences);
    LOAD_DEV(vkCreateQueryPool);
    LOAD_DEV(vkDestroyQueryPool);
    LOAD_DEV(vkCmdResetQueryPool);
    LOAD_DEV(vkCmdWriteTimestamp);
    LOAD_DEV(vkGetQueryPoolResults);
#undef LOAD_DEV

    m_vk.vkGetDeviceQueue(m_device, m_queueFamily, 0u, &m_queue);

    m_hostContext.instance = m_instance;
    m_hostContext.physicalDevice = m_physicalDevice;
    m_hostContext.device = m_device;
    m_hostContext.queueFamily = m_queueFamily;
    m_hostContext.getInstanceProcAddr = reinterpret_cast<void *>(m_vk.vkGetInstanceProcAddr);
    m_hostContext.swapchainEnabled = swapchainEnabled;
    if (queueCount >= 2u)
    {
        ps2vk::VkQueue hostQueue = nullptr;
        m_vk.vkGetDeviceQueue(m_device, m_queueFamily, 1u, &hostQueue);
        m_hostContext.queue = hostQueue;
    }
    else
    {
        m_hostContext.queue = m_queue;
        m_hostContext.queueLock = &m_mutex;
    }

    constexpr ps2vk::VkFlags kHostVisCoh = kHostVisibleCoherent;
    constexpr ps2vk::VkFlags kHostCached = kHostVisibleCached;

    if (!createBuffer(m_vramGpu, kVramBytes,
                      ps2vk::VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | ps2vk::VK_BUFFER_USAGE_TRANSFER_SRC_BIT | ps2vk::VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                      ps2vk::VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) ||
        !createBuffer(m_clutGpu, kClutBytes,
                      ps2vk::VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | ps2vk::VK_BUFFER_USAGE_TRANSFER_SRC_BIT | ps2vk::VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                      ps2vk::VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) ||
        !createBuffer(m_redrawClutRing, ps2vk::VkDeviceSize(kRedrawClutRingSlots) * kClutBytes,
                      ps2vk::VK_BUFFER_USAGE_TRANSFER_DST_BIT | ps2vk::VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                      ps2vk::VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) ||
        !createBuffer(m_presentOut, kInitialPresentBytes,
                      ps2vk::VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | ps2vk::VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                      kHostVisCoh, kHostCached) ||
        !createBuffer(m_vramReadback, kVramBytes,
                      ps2vk::VK_BUFFER_USAGE_TRANSFER_DST_BIT, kHostVisCoh, kHostCached))
    {
        if (outReason) *outReason = "Vulkan buffer allocation failed";
        destroyVulkan();
        return false;
    }
    // PS2X_GS_BUFMEM=1 (estudo 17, A/B): the per-frame draw buffers in device-local host-visible memory.
    const ps2vk::VkFlags kFrameMem = std::getenv("PS2X_GS_BUFMEM") ? (kHostVisCoh | ps2vk::VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) : kHostCached;
    FrameSlot *const slots[2] = {&m_cur, &m_spare};
    for (FrameSlot *slot : slots)
    {
        if (!createBuffer(slot->uploadStaging, kStagingBytes,
                          ps2vk::VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | ps2vk::VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                          kHostVisCoh, kFrameMem) ||
            !createBuffer(slot->spriteBuf, static_cast<ps2vk::VkDeviceSize>(kMaxSprites) * sizeof(GpuSpriteDraw),
                          ps2vk::VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, kHostVisCoh, kFrameMem) ||
            !createBuffer(slot->triangleBuf, static_cast<ps2vk::VkDeviceSize>(kMaxTriangles) * sizeof(GpuTriangleDraw),
                          ps2vk::VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, kHostVisCoh, kFrameMem) ||
            !createBuffer(slot->tileHeaderBuf, static_cast<ps2vk::VkDeviceSize>(kMaxTileHeaders) * sizeof(GpuTileHeader),
                          ps2vk::VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, kHostVisCoh, kFrameMem) ||
            !createBuffer(slot->tileIndexBuf, static_cast<ps2vk::VkDeviceSize>(kMaxTileIndices) * sizeof(uint32_t),
                          ps2vk::VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, kHostVisCoh, kFrameMem) ||
            !createBuffer(slot->hwEntryBuf, static_cast<ps2vk::VkDeviceSize>(kMaxSprites + kMaxTriangles) * 4u,
                          ps2vk::VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, kHostVisCoh, kFrameMem) ||
            !createBuffer(slot->hwSlotBuf, static_cast<ps2vk::VkDeviceSize>(kHwSlotWords) * 4u,
                          ps2vk::VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, kHostVisCoh, kFrameMem) ||
            !createBuffer(slot->hwDecodeBuf, static_cast<ps2vk::VkDeviceSize>(kMaxHwDecodes) * sizeof(gshw::Decode),
                          ps2vk::VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, kHostVisCoh, kFrameMem))
        {
            if (outReason) *outReason = "Vulkan buffer allocation failed";
            destroyVulkan();
            return false;
        }
    }

    ps2vk::VkDescriptorSetLayoutBinding bindings7[7]{};
    for (uint32_t i = 0u; i < 7u; ++i)
        bindings7[i] = {i, ps2vk::VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, ps2vk::VK_SHADER_STAGE_COMPUTE_BIT, nullptr};

    ps2vk::VkDescriptorSetLayoutCreateInfo dsl3{};
    dsl3.sType = ps2vk::VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dsl3.bindingCount = 3u;
    dsl3.pBindings = bindings7;
    ps2vk::VkDescriptorSetLayoutCreateInfo dsl7{};
    dsl7.sType = ps2vk::VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dsl7.bindingCount = 7u;
    dsl7.pBindings = bindings7;

    if (m_vk.vkCreateDescriptorSetLayout(m_device, &dsl3, nullptr, &m_descLayout3) != ps2vk::VK_SUCCESS ||
        m_vk.vkCreateDescriptorSetLayout(m_device, &dsl7, nullptr, &m_descLayout7) != ps2vk::VK_SUCCESS)
    {
        if (outReason) *outReason = "vkCreateDescriptorSetLayout failed";
        destroyVulkan();
        return false;
    }

    if (!createComputePipeline(ps2vk_shaders::kGsUploadSpv, std::size(ps2vk_shaders::kGsUploadSpv), sizeof(TransferPush), m_descLayout3, m_uploadLayout, m_uploadPipeline) ||
        !createComputePipeline(ps2vk_shaders::kGsTileRasterSpv, std::size(ps2vk_shaders::kGsTileRasterSpv), sizeof(uint32_t), m_descLayout7, m_tileLayout, m_tilePipeline) ||
        !createComputePipeline(ps2vk_shaders::kGsPresentSpv, std::size(ps2vk_shaders::kGsPresentSpv), sizeof(PresentPush), m_descLayout3, m_presentLayout, m_presentPipeline))
    {
        if (outReason) *outReason = "Vulkan compute pipeline creation failed";
        destroyVulkan();
        return false;
    }

    // Per slot: upload set (3) + tile set (7); plus one shared present set (3).
    const ps2vk::VkDescriptorPoolSize poolSize{ps2vk::VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2u * (3u + 7u) + 3u};
    ps2vk::VkDescriptorPoolCreateInfo poolInfo{};
    poolInfo.sType = ps2vk::VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    poolInfo.maxSets = 5u;
    poolInfo.poolSizeCount = 1u;
    poolInfo.pPoolSizes = &poolSize;
    if (m_vk.vkCreateDescriptorPool(m_device, &poolInfo, nullptr, &m_descPool) != ps2vk::VK_SUCCESS)
    {
        if (outReason) *outReason = "vkCreateDescriptorPool failed";
        destroyVulkan();
        return false;
    }

    const ps2vk::VkDescriptorSetLayout layouts[5] = {m_descLayout3, m_descLayout7, m_descLayout3, m_descLayout7, m_descLayout3};
    ps2vk::VkDescriptorSet sets[5]{};
    ps2vk::VkDescriptorSetAllocateInfo allocInfo{};
    allocInfo.sType = ps2vk::VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    allocInfo.descriptorPool = m_descPool;
    allocInfo.descriptorSetCount = 5u;
    allocInfo.pSetLayouts = layouts;
    if (m_vk.vkAllocateDescriptorSets(m_device, &allocInfo, sets) != ps2vk::VK_SUCCESS)
    {
        if (outReason) *outReason = "vkAllocateDescriptorSets failed";
        destroyVulkan();
        return false;
    }
    m_cur.uploadDescSet = sets[0];
    m_cur.tileDescSet = sets[1];
    m_spare.uploadDescSet = sets[2];
    m_spare.tileDescSet = sets[3];
    m_presentDescSet = sets[4];

    auto bindSet = [&](ps2vk::VkDescriptorSet ds, const ps2vk::VkDescriptorBufferInfo *infos, uint32_t count)
    {
        ps2vk::VkWriteDescriptorSet writes[7]{};
        for (uint32_t i = 0u; i < count; ++i)
        {
            writes[i].sType = ps2vk::VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = ds;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1u;
            writes[i].descriptorType = ps2vk::VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &infos[i];
        }
        m_vk.vkUpdateDescriptorSets(m_device, count, writes, 0u, nullptr);
    };

    for (const FrameSlot *slot : slots)
    {
        const ps2vk::VkDescriptorBufferInfo uploadInfos[3] = {
            {m_vramGpu.buffer, 0u, m_vramGpu.size},
            {m_clutGpu.buffer, 0u, m_clutGpu.size},
            {slot->uploadStaging.buffer, 0u, slot->uploadStaging.size},
        };
        const ps2vk::VkDescriptorBufferInfo tileInfos[7] = {
            {m_vramGpu.buffer, 0u, m_vramGpu.size},
            {m_clutGpu.buffer, 0u, m_clutGpu.size},
            {slot->uploadStaging.buffer, 0u, slot->uploadStaging.size},
            {slot->spriteBuf.buffer, 0u, slot->spriteBuf.size},
            {slot->triangleBuf.buffer, 0u, slot->triangleBuf.size},
            {slot->tileHeaderBuf.buffer, 0u, slot->tileHeaderBuf.size},
            {slot->tileIndexBuf.buffer, 0u, slot->tileIndexBuf.size},
        };
        bindSet(slot->uploadDescSet, uploadInfos, 3u);
        bindSet(slot->tileDescSet, tileInfos, 7u);
    }
    const ps2vk::VkDescriptorBufferInfo presentInfos[3] = {
        {m_vramGpu.buffer, 0u, m_vramGpu.size},
        {m_clutGpu.buffer, 0u, m_clutGpu.size},
        {m_presentOut.buffer, 0u, m_presentOut.size},
    };
    bindSet(m_presentDescSet, presentInfos, 3u);

    // RESET_COMMAND_BUFFER_BIT: vkBeginCommandBuffer resets each buffer on its own, so one slot can be
    // re-recorded while the other is still executing (vkResetCommandPool would reset both).
    ps2vk::VkCommandPoolCreateInfo cpInfo{};
    cpInfo.sType = ps2vk::VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpInfo.flags = ps2vk::VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpInfo.queueFamilyIndex = m_queueFamily;
    if (m_vk.vkCreateCommandPool(m_device, &cpInfo, nullptr, &m_cmdPool) != ps2vk::VK_SUCCESS)
    {
        if (outReason) *outReason = "vkCreateCommandPool failed";
        destroyVulkan();
        return false;
    }

    ps2vk::VkCommandBuffer cmdBufs[3]{};
    ps2vk::VkCommandBufferAllocateInfo cbInfo{};
    cbInfo.sType = ps2vk::VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbInfo.commandPool = m_cmdPool;
    cbInfo.level = ps2vk::VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbInfo.commandBufferCount = 3u;
    if (m_vk.vkAllocateCommandBuffers(m_device, &cbInfo, cmdBufs) != ps2vk::VK_SUCCESS)
    {
        if (outReason) *outReason = "vkAllocateCommandBuffers failed";
        destroyVulkan();
        return false;
    }
    m_cur.cmdBuf = cmdBufs[0];
    m_spare.cmdBuf = cmdBufs[1];
    m_presentCmdBuf = cmdBufs[2];

    ps2vk::VkFenceCreateInfo fenceInfo{};
    fenceInfo.sType = ps2vk::VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (m_vk.vkCreateFence(m_device, &fenceInfo, nullptr, &m_cur.fence) != ps2vk::VK_SUCCESS ||
        m_vk.vkCreateFence(m_device, &fenceInfo, nullptr, &m_spare.fence) != ps2vk::VK_SUCCESS ||
        m_vk.vkCreateFence(m_device, &fenceInfo, nullptr, &m_presentFence) != ps2vk::VK_SUCCESS)
    {
        if (outReason) *outReason = "vkCreateFence failed";
        destroyVulkan();
        return false;
    }

    // VkPhysicalDeviceLimits::timestampPeriod is at byte 424. Without a pool the stats line just shows 0 GPU ms.
    float tsPeriod = 0.0f;
    std::memcpy(&tsPeriod, selectedProps.limits.raw + 424, sizeof(tsPeriod));
    if (g_stats.on && selectedTsBits != 0u && tsPeriod > 0.0f)
    {
        ps2vk::VkQueryPoolCreateInfo queryInfo{};
        queryInfo.sType = ps2vk::VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
        queryInfo.queryType = ps2vk::VK_QUERY_TYPE_TIMESTAMP;
        queryInfo.queryCount = 4u;
        if (m_vk.vkCreateQueryPool(m_device, &queryInfo, nullptr, &m_tsPool) == ps2vk::VK_SUCCESS)
        {
            m_tsPeriodNs = tsPeriod;
            m_tsMask = selectedTsBits >= 64u ? ~0ull : (1ull << selectedTsBits) - 1ull;
            m_cur.tsQuery = 0u;
            m_spare.tsQuery = 2u;
        }
        else
            m_tsPool = nullptr;
    }
    if (g_gpu.on && selectedTsBits != 0u && tsPeriod > 0.0f)
    {
        ps2vk::VkQueryPoolCreateInfo partInfo{};
        partInfo.sType = ps2vk::VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
        partInfo.queryType = ps2vk::VK_QUERY_TYPE_TIMESTAMP;
        partInfo.queryCount = 3u * kPartCap;
        if (m_vk.vkCreateQueryPool(m_device, &partInfo, nullptr, &m_partPool) == ps2vk::VK_SUCCESS)
        {
            m_tsPeriodNs = tsPeriod;
            m_tsMask = selectedTsBits >= 64u ? ~0ull : (1ull << selectedTsBits) - 1ull;
            m_cur.parts.base = 0u;
            m_spare.parts.base = kPartCap;
            m_presentParts.base = 2u * kPartCap;
        }
        else
            m_partPool = nullptr;
    }

    return true;
}

void GSVulkanBackend::destroyVulkan()
{
#if PS2X_GS_HW
    if (m_hdMgr)
        m_hdMgr->shutdown();
    std::vector<uint8_t>().swap(m_hdShadowVram);
    hdClearUploadRectsUnlocked();
    hdResetShadowCacheUnlocked();
#endif
    FrameSlot *const slots[2] = {&m_cur, &m_spare};
    m_hwRaster.reset();
    m_uiRaster.reset();
    if (m_device)
    {
        if (m_vk.vkDeviceWaitIdle)
            m_vk.vkDeviceWaitIdle(m_device);
        for (FrameSlot *slot : slots)
            if (slot->fence) m_vk.vkDestroyFence(m_device, slot->fence, nullptr);
        if (m_presentFence) m_vk.vkDestroyFence(m_device, m_presentFence, nullptr);
        if (m_depthDescPool) m_vk.vkDestroyDescriptorPool(m_device, m_depthDescPool, nullptr);
        if (m_depthResolve1xPipeline) m_vk.vkDestroyPipeline(m_device, m_depthResolve1xPipeline, nullptr);
        if (m_depthResolve1xLayout) m_vk.vkDestroyPipelineLayout(m_device, m_depthResolve1xLayout, nullptr);
        if (m_depthResolveScaledPipeline) m_vk.vkDestroyPipeline(m_device, m_depthResolveScaledPipeline, nullptr);
        if (m_depthResolveScaledLayout) m_vk.vkDestroyPipelineLayout(m_device, m_depthResolveScaledLayout, nullptr);
        if (m_tsPool) m_vk.vkDestroyQueryPool(m_device, m_tsPool, nullptr);
        m_tsPool = nullptr;
        if (m_partPool) m_vk.vkDestroyQueryPool(m_device, m_partPool, nullptr);
        m_partPool = nullptr;
        gshw::g_partHook = nullptr;
        if (m_cmdPool) m_vk.vkDestroyCommandPool(m_device, m_cmdPool, nullptr);
        releaseScaleResourcesUnlocked();
        if (m_scaleDescPool) m_vk.vkDestroyDescriptorPool(m_device, m_scaleDescPool, nullptr);
        if (m_presentScaledPipeline) m_vk.vkDestroyPipeline(m_device, m_presentScaledPipeline, nullptr);
        if (m_presentScaledLayout) m_vk.vkDestroyPipelineLayout(m_device, m_presentScaledLayout, nullptr);
        if (m_tileScaledPipeline) m_vk.vkDestroyPipeline(m_device, m_tileScaledPipeline, nullptr);
        if (m_tileScaledLayout) m_vk.vkDestroyPipelineLayout(m_device, m_tileScaledLayout, nullptr);
        if (m_tileSamplePipeline) m_vk.vkDestroyPipeline(m_device, m_tileSamplePipeline, nullptr);
        if (m_tileSampleLayout) m_vk.vkDestroyPipelineLayout(m_device, m_tileSampleLayout, nullptr);
        if (m_expandPipeline) m_vk.vkDestroyPipeline(m_device, m_expandPipeline, nullptr);
        if (m_expandLayout) m_vk.vkDestroyPipelineLayout(m_device, m_expandLayout, nullptr);
        if (m_descLayout9) m_vk.vkDestroyDescriptorSetLayout(m_device, m_descLayout9, nullptr);
        if (m_descLayout6) m_vk.vkDestroyDescriptorSetLayout(m_device, m_descLayout6, nullptr);
        for (std::vector<GpuBuffer> *list : {&m_presentGarbage, &m_presentGarbagePrev})
        {
            for (GpuBuffer &b : *list)
                destroyBuffer(b);
            list->clear();
        }
        for (gshw::PresentImage &img : m_presentImgs)
            gshw::destroyPresentImage(m_hostContext.getInstanceProcAddr, m_instance, m_device, img);
        for (std::vector<gshw::PresentImage> *list : {&m_presentImgGarbage, &m_presentImgGarbagePrev})
        {
            for (gshw::PresentImage &img : *list)
                gshw::destroyPresentImage(m_hostContext.getInstanceProcAddr, m_instance, m_device, img);
            list->clear();
        }
        if (m_descPool) m_vk.vkDestroyDescriptorPool(m_device, m_descPool, nullptr);
        if (m_presentPipeline) m_vk.vkDestroyPipeline(m_device, m_presentPipeline, nullptr);
        if (m_presentLayout) m_vk.vkDestroyPipelineLayout(m_device, m_presentLayout, nullptr);
        if (m_tilePipeline) m_vk.vkDestroyPipeline(m_device, m_tilePipeline, nullptr);
        if (m_tileLayout) m_vk.vkDestroyPipelineLayout(m_device, m_tileLayout, nullptr);
        if (m_uploadPipeline) m_vk.vkDestroyPipeline(m_device, m_uploadPipeline, nullptr);
        if (m_uploadLayout) m_vk.vkDestroyPipelineLayout(m_device, m_uploadLayout, nullptr);
        if (m_descLayout7) m_vk.vkDestroyDescriptorSetLayout(m_device, m_descLayout7, nullptr);
        if (m_descLayout3) m_vk.vkDestroyDescriptorSetLayout(m_device, m_descLayout3, nullptr);
        destroyBuffer(m_vramReadback);
        destroyBuffer(m_fallbackVram);
        destroyBuffer(m_presentOut);
        destroyBuffer(m_presentUi);
        destroyBuffer(m_presentDepth);
        destroyBuffer(m_depthImagePages);
        invalidateDepthSnapsUnlocked(true);
        m_zOwners.clear();
    m_lastFbpStateKey = UINT32_MAX;
    m_lastFbpStatePtr = nullptr;
    m_lastZOwnerKey = UINT32_MAX;
    m_lastZOwnerPtr = nullptr;
        m_zSnapCmds.clear();
        m_presentSnapBufBits.store(0u, std::memory_order_relaxed);
        for (uint32_t i = 0u; i < kRedrawBufCount; ++i)
        {
            destroyBuffer(m_redrawClut[i]);
            destroyBuffer(m_redrawVram[i]);
            m_redrawSlotLeases[i].reset();
        }
        destroyBuffer(m_redrawClutRing);
        for (FrameSlot *slot : slots)
        {
            destroyBuffer(slot->hwDecodeBuf);
            destroyBuffer(slot->hwSlotBuf);
            destroyBuffer(slot->hwEntryBuf);
            destroyBuffer(slot->tileIndexBuf);
            destroyBuffer(slot->tileHeaderBuf);
            destroyBuffer(slot->triangleBuf);
            destroyBuffer(slot->spriteBuf);
            destroyBuffer(slot->uploadStaging);
        }
        destroyBuffer(m_clutGpu);
        destroyBuffer(m_vramGpu);
        m_vk.vkDestroyDevice(m_device, nullptr);
    }
    if (m_instance && m_vk.vkDestroyInstance)
        m_vk.vkDestroyInstance(m_instance, nullptr);

    m_cur = {};
    m_spare = {};
    m_presentFence = nullptr;
    m_presentCmdBuf = nullptr;
    m_cmdPool = nullptr;
    m_descPool = nullptr;
    m_presentPipeline = nullptr;
    m_presentLayout = nullptr;
    m_tilePipeline = nullptr;
    m_tileLayout = nullptr;
    m_uploadPipeline = nullptr;
    m_uploadLayout = nullptr;
    m_descLayout7 = nullptr;
    m_descLayout3 = nullptr;
    m_scaleDescPool = nullptr;
    m_presentScaledDescSet = nullptr;
    m_presentScaledPipeline = nullptr;
    m_presentScaledLayout = nullptr;
    m_depthDescPool = nullptr;
    m_depthResolve1xSet = nullptr;
    m_depthResolveScaledSet = nullptr;
    m_depthResolve1xPipeline = nullptr;
    m_depthResolve1xLayout = nullptr;
    m_depthResolveScaledPipeline = nullptr;
    m_depthResolveScaledLayout = nullptr;
    m_depthResolveImagePipeline = nullptr;
    m_depthResolveImageLayout = nullptr;
    m_depthImageTried = false;
    m_depthBound1xBuf = nullptr;
    m_depthBoundScaledBuf = nullptr;
    m_depthBoundPagesBuf = nullptr;
    m_depthScaledSetGen = 0xFFFFFFFFu;
    m_tileScaledPipeline = nullptr;
    m_tileScaledLayout = nullptr;
    m_tileSamplePipeline = nullptr;
    m_tileSampleLayout = nullptr;
    m_sampleMode = false;
    m_expandPipeline = nullptr;
    m_expandLayout = nullptr;
    m_descLayout9 = nullptr;
    m_descLayout6 = nullptr;
    m_scale.store(1u, std::memory_order_relaxed);
    m_device = nullptr;
    m_instance = nullptr;
    m_physicalDevice = nullptr;
    m_queue = nullptr;
    m_gpuInFlight = false;
    unloadVulkanLibrary(m_vk);
}

bool GSVulkanBackend::createBuffer(GpuBuffer &buf, ps2vk::VkDeviceSize size, ps2vk::VkFlags usage,
                                   ps2vk::VkFlags requiredProps, ps2vk::VkFlags preferredProps)
{
    ps2vk::VkBufferCreateInfo info{};
    info.sType = ps2vk::VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    info.size = size;
    info.usage = usage;
    info.sharingMode = ps2vk::VK_SHARING_MODE_EXCLUSIVE;
    if (m_vk.vkCreateBuffer(m_device, &info, nullptr, &buf.buffer) != ps2vk::VK_SUCCESS)
        return false;

    ps2vk::VkMemoryRequirements req{};
    m_vk.vkGetBufferMemoryRequirements(m_device, buf.buffer, &req);

    auto findType = [&](ps2vk::VkFlags props) -> uint32_t
    {
        for (uint32_t i = 0u; i < m_memProps.memoryTypeCount; ++i)
        {
            if ((req.memoryTypeBits & (1u << i)) != 0u &&
                (m_memProps.memoryTypes[i].propertyFlags & props) == props)
                return i;
        }
        return UINT32_MAX;
    };

    uint32_t memType = preferredProps ? findType(preferredProps) : UINT32_MAX;
    if (memType == UINT32_MAX)
        memType = findType(requiredProps);
    if (memType == UINT32_MAX)
    {
        m_vk.vkDestroyBuffer(m_device, buf.buffer, nullptr);
        buf.buffer = nullptr;
        return false;
    }

    ps2vk::VkMemoryAllocateInfo alloc{};
    alloc.sType = ps2vk::VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    alloc.allocationSize = req.size;
    alloc.memoryTypeIndex = memType;
    if (m_vk.vkAllocateMemory(m_device, &alloc, nullptr, &buf.memory) != ps2vk::VK_SUCCESS)
    {
        m_vk.vkDestroyBuffer(m_device, buf.buffer, nullptr);
        buf.buffer = nullptr;
        return false;
    }
    if (m_vk.vkBindBufferMemory(m_device, buf.buffer, buf.memory, 0u) != ps2vk::VK_SUCCESS)
    {
        destroyBuffer(buf);
        return false;
    }
    if ((requiredProps & ps2vk::VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0u)
    {
        if (m_vk.vkMapMemory(m_device, buf.memory, 0u, size, 0u, &buf.mapped) != ps2vk::VK_SUCCESS)
        {
            destroyBuffer(buf);
            return false;
        }
    }
    buf.size = size;
    return true;
}

void GSVulkanBackend::destroyBuffer(GpuBuffer &buf)
{
    if (!m_device)
        return;
    if (buf.mapped)
    {
        m_vk.vkUnmapMemory(m_device, buf.memory);
        buf.mapped = nullptr;
    }
    if (buf.buffer)
    {
        m_vk.vkDestroyBuffer(m_device, buf.buffer, nullptr);
        buf.buffer = nullptr;
    }
    if (buf.memory)
    {
        m_vk.vkFreeMemory(m_device, buf.memory, nullptr);
        buf.memory = nullptr;
    }
    buf.size = 0u;
}

bool GSVulkanBackend::createComputePipeline(const uint32_t *spv, size_t wordCount, uint32_t pushBytes,
                                            ps2vk::VkDescriptorSetLayout descLayout,
                                            ps2vk::VkPipelineLayout &outLayout, ps2vk::VkPipeline &outPipeline,
                                            ps2vk::VkDescriptorSetLayout extraLayout, uint32_t extraCount)
{
    const ps2vk::VkPushConstantRange range{ps2vk::VK_SHADER_STAGE_COMPUTE_BIT, 0u, pushBytes};
    // Sets 1..extraCount: extraLayout each.
    const ps2vk::VkDescriptorSetLayout setLayouts[3] = {descLayout, extraLayout, extraLayout};
    ps2vk::VkPipelineLayoutCreateInfo layoutInfo{};
    layoutInfo.sType = ps2vk::VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layoutInfo.setLayoutCount = 1u + std::min(extraCount, 2u);
    layoutInfo.pSetLayouts = setLayouts;
    layoutInfo.pushConstantRangeCount = 1u;
    layoutInfo.pPushConstantRanges = &range;
    if (m_vk.vkCreatePipelineLayout(m_device, &layoutInfo, nullptr, &outLayout) != ps2vk::VK_SUCCESS)
        return false;

    ps2vk::VkShaderModuleCreateInfo modInfo{};
    modInfo.sType = ps2vk::VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    modInfo.codeSize = wordCount * sizeof(uint32_t);
    modInfo.pCode = spv;
    ps2vk::VkShaderModule module = nullptr;
    if (m_vk.vkCreateShaderModule(m_device, &modInfo, nullptr, &module) != ps2vk::VK_SUCCESS)
        return false;

    ps2vk::VkComputePipelineCreateInfo pipeInfo{};
    pipeInfo.sType = ps2vk::VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pipeInfo.stage.sType = ps2vk::VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    pipeInfo.stage.stage = ps2vk::VK_SHADER_STAGE_COMPUTE_BIT;
    pipeInfo.stage.module = module;
    pipeInfo.stage.pName = "main";
    pipeInfo.layout = outLayout;

    const ps2vk::VkResult res = m_vk.vkCreateComputePipelines(m_device, nullptr, 1u, &pipeInfo, nullptr, &outPipeline);
    m_vk.vkDestroyShaderModule(m_device, module, nullptr);
    return res == ps2vk::VK_SUCCESS;
}

// Waits for the previous submission (m_spare). m_cur is never in flight, so this drains the GPU slots.
void GSVulkanBackend::waitForInFlightUnlocked() const
{
    if (!m_gpuInFlight)
        return;
    if (StatWait w{0}; m_vk.vkWaitForFences(m_device, 1u, &m_spare.fence, ps2vk::VK_TRUE, UINT64_MAX) == ps2vk::VK_SUCCESS)
        m_vk.vkResetFences(m_device, 1u, &m_spare.fence);
    m_gpuInFlight = false;
    if (m_spare.parts.n)
        partReadUnlocked(m_spare.parts);
    if (m_spare.tsPending)
    {
        m_spare.tsPending = false;
        uint64_t t[2] = {};
        if (m_vk.vkGetQueryPoolResults(m_device, m_tsPool, m_spare.tsQuery, 2u, sizeof(t), t, sizeof(uint64_t),
                                       ps2vk::VK_QUERY_RESULT_64_BIT) == ps2vk::VK_SUCCESS)
        {
            const double ms = static_cast<double>((t[1] - t[0]) & m_tsMask) * m_tsPeriodNs * 1.0e-6;
            g_stats.gpuMs += ms;
            g_stats.gpuMaxMs = std::max(g_stats.gpuMaxMs, ms);
            ++g_stats.gpuTimed;
        }
    }
}

// Begins a one-shot command buffer whose first command orders it after everything submitted before it
// (queue submission order + this barrier), since submissions no longer wait for each other on the host.
bool GSVulkanBackend::beginCmdUnlocked(ps2vk::VkCommandBuffer cmd) const
{
    ps2vk::VkCommandBufferBeginInfo beginInfo{};
    beginInfo.sType = ps2vk::VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    beginInfo.flags = ps2vk::VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (m_vk.vkBeginCommandBuffer(cmd, &beginInfo) != ps2vk::VK_SUCCESS)
        return false;
    ps2vk::VkMemoryBarrier barrier{};
    barrier.sType = ps2vk::VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = ps2vk::VK_ACCESS_SHADER_WRITE_BIT | ps2vk::VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = ps2vk::VK_ACCESS_SHADER_READ_BIT | ps2vk::VK_ACCESS_SHADER_WRITE_BIT |
                            ps2vk::VK_ACCESS_TRANSFER_READ_BIT | ps2vk::VK_ACCESS_TRANSFER_WRITE_BIT;
    const ps2vk::VkFlags stages = ps2vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | ps2vk::VK_PIPELINE_STAGE_TRANSFER_BIT;
    m_vk.vkCmdPipelineBarrier(cmd, stages, stages, 0u, 1u, &barrier, 0u, nullptr, 0u, nullptr);
    return true;
}

// The wait releases m_mutex inside the caller, which may have staged data on m_cur for this submission: a parked
// submission resumes before anyone else submits (m_presentHoldParked), and the hold owner never submits on m_cur.
void GSVulkanBackend::waitPresentHoldUnlocked() const
{
    if (m_presentHold && std::this_thread::get_id() != m_presentHoldOwner)
    {
        const auto t0 = std::chrono::steady_clock::now();
        ++m_presentHoldParked;
        while (m_presentHold)
            m_presentHoldCv.wait(m_mutex);
        --m_presentHoldParked;
        m_presentHoldCv.notify_all();
        ps2x::prof::count(ps2x::prof::CntPresentHoldPark);
        ps2x::prof::g_counters[ps2x::prof::CntPresentHoldParkUs].fetch_add(
            static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count()),
            std::memory_order_relaxed);
        return;
    }
    while (m_presentHoldParked != 0u && !m_presentHold)
        m_presentHoldCv.wait(m_mutex);
}

void GSVulkanBackend::submitBufferCopyUnlocked(ps2vk::VkBuffer src, ps2vk::VkBuffer dst, ps2vk::VkDeviceSize size) const
{
    const ps2vk::VkBufferCopy copy{0u, 0u, size};
    submitBufferCopyRegionsUnlocked(src, dst, &copy, 1u);
}

void GSVulkanBackend::clearCurCountersUnlocked() const
{
    m_stagingOffset = 0u;
    m_spriteCount = 0u;
    m_triangleCount = 0u;
    m_tileHeaderCount = 0u;
    m_tileIndexCount = 0u;
    hwClearSubmissionUnlocked();
}

void GSVulkanBackend::resetPendingSubmissionUnlocked() const
{
    for (const DepthSnapCmd &sc : m_zSnapCmds)
        m_zSnapSlots[sc.slotIdx].pendingSubmit = false;
    m_zSnapCmds.clear();
    m_cmds.clear();
    m_reduceCopies.clear();
    m_cmdWritePages.fill(0ull);
    m_gpuWritePages.fill(0ull);
    m_gpuReadPages.fill(0ull);
    m_gpuClutDirty = false;
    clearCurCountersUnlocked();
}

void GSVulkanBackend::submitBufferCopyRegionsUnlocked(ps2vk::VkBuffer src, ps2vk::VkBuffer dst,
                                                      const ps2vk::VkBufferCopy *regions, uint32_t regionCount) const
{
    if (!regions || regionCount == 0u)
        return;
    waitPresentHoldUnlocked();
    if (beginCmdUnlocked(m_cur.cmdBuf))
    {
        m_vk.vkCmdCopyBuffer(m_cur.cmdBuf, src, dst, regionCount, regions);
        if (m_vk.vkEndCommandBuffer(m_cur.cmdBuf) == ps2vk::VK_SUCCESS)
        {
            ps2vk::VkSubmitInfo submitInfo{};
            submitInfo.sType = ps2vk::VK_STRUCTURE_TYPE_SUBMIT_INFO;
            submitInfo.commandBufferCount = 1u;
            submitInfo.pCommandBuffers = &m_cur.cmdBuf;
            if (m_vk.vkQueueSubmit(m_queue, 1u, &submitInfo, m_cur.fence) == ps2vk::VK_SUCCESS)
            {
                // Synchronous: m_cur must be free again before the caller records into it.
                if (StatWait w{2}; m_vk.vkWaitForFences(m_device, 1u, &m_cur.fence, ps2vk::VK_TRUE, UINT64_MAX) == ps2vk::VK_SUCCESS)
                    m_vk.vkResetFences(m_device, 1u, &m_cur.fence);
            }
        }
    }
    clearCurCountersUnlocked();
}

void GSVulkanBackend::uploadCpuVramPagesUnlocked(const PageMask &pages) const
{
    if (!m_vram || !m_cur.uploadStaging.mapped)
        return;
    std::vector<ps2vk::VkBufferCopy> regions;
    ps2vk::VkDeviceSize stagingOff = 0u;
    for (uint32_t p = 0u; p < kScalePageCount;)
    {
        if (((pages[p >> 6u] >> (p & 63u)) & 1ull) == 0ull)
        {
            ++p;
            continue;
        }
        const uint32_t lo = p;
        while (p < kScalePageCount && ((pages[p >> 6u] >> (p & 63u)) & 1ull) != 0ull)
            ++p;
        const ps2vk::VkDeviceSize byteOff = static_cast<ps2vk::VkDeviceSize>(lo) * kPageBytes;
        const ps2vk::VkDeviceSize bytes = static_cast<ps2vk::VkDeviceSize>(p - lo) * kPageBytes;
        std::memcpy(static_cast<uint8_t *>(m_cur.uploadStaging.mapped) + stagingOff,
                    m_vram + byteOff, static_cast<size_t>(bytes));
        regions.push_back({stagingOff, byteOff, bytes});
        stagingOff += bytes;
    }
    if (!regions.empty())
        submitBufferCopyRegionsUnlocked(m_cur.uploadStaging.buffer, m_vramGpu.buffer,
                                        regions.data(), static_cast<uint32_t>(regions.size()));
}

// Stamps 256B blocks touched by [x0, x1] x [y0, y1] of buffer (psm, bp, bw) into anyOut (and wholly-covered full-word blocks into fullOut).
void stampBlockRect(uint32_t psm, uint32_t bp, uint32_t bw, int32_t x0, int32_t y0, int32_t x1, int32_t y1,
                    std::array<uint32_t, 512> *anyOut, std::array<uint32_t, 512> *fullOut = nullptr)
{
    if (x1 < x0 || y1 < y0)
        return;
    const bool inRange = x0 >= 0 && y0 >= 0 && x1 <= 2047 && y1 <= 2047;
    if (!inRange && !anyOut)
        return; // wrapped coords cannot safely assert full-block overwrites
    x0 = std::max<int32_t>(x0, 0);
    y0 = std::max<int32_t>(y0, 0);
    x1 = std::min<int32_t>(x1, 2047);
    y1 = std::min<int32_t>(y1, 2047);
    if (x1 < x0 || y1 < y0)
        return;
    const uint32_t p = psm & 0x3Fu;
    const bool b16 = p == GS_PSM_CT16 || p == GS_PSM_CT16S || p == GS_PSM_Z16 || p == GS_PSM_Z16S;
    const bool fullWordPsm = p == GS_PSM_CT32 || p == GS_PSM_Z32 || b16 || p == GS_PSM_T8 || p == GS_PSM_T4;
    const int32_t bwid = p == GS_PSM_T4 ? 32 : (p == GS_PSM_T8 || b16) ? 16 : 8;
    const int32_t bhgt = (p == GS_PSM_T4 || p == GS_PSM_T8) ? 16 : 8;
    bw = std::max<uint32_t>(bw, 1u);
    for (int32_t by = y0 - y0 % bhgt; by <= y1; by += bhgt)
        for (int32_t bx = x0 - x0 % bwid; bx <= x1; bx += bwid)
        {
            const uint32_t b = GSMem::BlockOf(p, bp, bw, static_cast<uint32_t>(bx), static_cast<uint32_t>(by)) & 0x3FFFu;
            const uint32_t pg = b >> 5u, bit = 1u << (b & 31u);
            if (anyOut)
                (*anyOut)[pg] |= bit;
            if (fullOut && inRange && fullWordPsm && bx >= x0 && by >= y0 && bx + bwid - 1 <= x1 && by + bhgt - 1 <= y1)
                (*fullOut)[pg] |= bit;
        }
}

void collectBlockRectPages(uint32_t psm, uint32_t bp, uint32_t bw, int32_t x0, int32_t y0, int32_t x1, int32_t y1,
                           std::vector<std::pair<uint16_t, uint32_t>> &out)
{
    out.clear();
    if (x1 < x0 || y1 < y0 || x0 < 0 || y0 < 0 || x1 > 2047 || y1 > 2047)
        return;
    std::array<uint32_t, 512> blocks{};
    std::array<uint64_t, 8> touched{};
    const uint32_t p = psm & 0x3Fu;
    const bool b16 = p == GS_PSM_CT16 || p == GS_PSM_CT16S || p == GS_PSM_Z16 || p == GS_PSM_Z16S;
    const int32_t bwid = p == GS_PSM_T4 ? 32 : (p == GS_PSM_T8 || b16) ? 16 : 8;
    const int32_t bhgt = (p == GS_PSM_T4 || p == GS_PSM_T8) ? 16 : 8;
    bw = std::max<uint32_t>(bw, 1u);
    for (int32_t by = y0 - y0 % bhgt; by <= y1; by += bhgt)
        for (int32_t bx = x0 - x0 % bwid; bx <= x1; bx += bwid)
        {
            const uint32_t b = GSMem::BlockOf(p, bp, bw, static_cast<uint32_t>(bx), static_cast<uint32_t>(by)) & 0x3FFFu;
            const uint32_t pg = b >> 5u;
            blocks[pg] |= 1u << (b & 31u);
            touched[pg >> 6u] |= 1ull << (pg & 63u);
        }
    for (uint32_t w = 0u; w < 8u; ++w)
        for (uint64_t bits = touched[w]; bits; bits &= bits - 1ull)
        {
            const uint32_t pg = w * 64u + static_cast<uint32_t>(std::countr_zero(bits));
            out.emplace_back(static_cast<uint16_t>(pg), blocks[pg]);
        }
}

// Filters coarse dirty pages to only those whose dirty 256B blocks actually overlap [x0, x1] x [y0, y1].
std::array<uint64_t, 8> filterPagesByBlockRect(const std::array<uint64_t, 8> &coarse,
                                               const std::array<uint32_t, 512> &dirtyBlocks,
                                               uint32_t psm, uint32_t bp, uint32_t bw,
                                               int32_t x0, int32_t y0, int32_t x1, int32_t y1, bool &any)
{
    std::array<uint64_t, 8> out{};
    any = false;
    if (x1 < x0 || y1 < y0)
        return out;
    if (x0 < 0 || y0 < 0 || x1 > 2047 || y1 > 2047)
    {
        for (uint64_t w : coarse)
            any = any || w != 0ull;
        return coarse;
    }
    const uint32_t p = psm & 0x3Fu;
    const bool b16 = p == GS_PSM_CT16 || p == GS_PSM_CT16S || p == GS_PSM_Z16 || p == GS_PSM_Z16S;
    const int32_t bwid = p == GS_PSM_T4 ? 32 : (p == GS_PSM_T8 || b16) ? 16 : 8;
    const int32_t bhgt = (p == GS_PSM_T4 || p == GS_PSM_T8) ? 16 : 8;
    bw = std::max<uint32_t>(bw, 1u);
    for (int32_t by = y0 - y0 % bhgt; by <= y1; by += bhgt)
        for (int32_t bx = x0 - x0 % bwid; bx <= x1; bx += bwid)
        {
            const uint32_t b = GSMem::BlockOf(p, bp, bw, static_cast<uint32_t>(bx), static_cast<uint32_t>(by)) & 0x3FFFu;
            const uint32_t pg = b >> 5u;
            if (((coarse[pg >> 6u] >> (pg & 63u)) & 1ull) == 0ull)
                continue;
            if ((dirtyBlocks[pg] & (1u << (b & 31u))) != 0u)
            {
                out[pg >> 6u] |= 1ull << (pg & 63u);
                any = true;
            }
        }
    return out;
}

template <typename Entry, size_t N>
std::array<uint64_t, 8> filterPagesByBlockRectCached(std::array<Entry, N> &cache,
                                                     const std::array<uint64_t, 8> &coarse,
                                                     const std::array<uint32_t, 512> &dirtyBlocks,
                                                     uint32_t psm, uint32_t bp, uint32_t bw,
                                                     int32_t x0, int32_t y0, int32_t x1, int32_t y1, bool &any)
{
    std::array<uint64_t, 8> out{};
    any = false;
    if (x1 < x0 || y1 < y0)
        return out;
    if (x0 < 0 || y0 < 0 || x1 > 2047 || y1 > 2047)
    {
        for (uint64_t w : coarse)
            any = any || w != 0ull;
        return coarse;
    }
    const uint32_t p = psm & 0x3Fu;
    bw = std::max<uint32_t>(bw, 1u);
    uint32_t h = (bp * 2654435761u) ^ (p * 2246822519u) ^ (bw * 3266489917u) ^
                 (static_cast<uint32_t>(x0) * 668265263u) ^ (static_cast<uint32_t>(y0) * 374761393u) ^
                 (static_cast<uint32_t>(x1) * 2654435761u) ^ (static_cast<uint32_t>(y1) * 2246822519u);
    h ^= h >> 16u;
    auto &e = cache[(h ^ (h >> 8u)) & (N - 1u)];
    if (!e.valid || e.psm != p || e.bp != bp || e.bw != bw ||
        e.x0 != x0 || e.y0 != y0 || e.x1 != x1 || e.y1 != y1)
    {
        collectBlockRectPages(p, bp, bw, x0, y0, x1, y1, e.pageBlocks);
        e.pageMask.fill(0ull);
        for (const auto &[pg, _] : e.pageBlocks)
            e.pageMask[pg >> 6u] |= 1ull << (pg & 63u);
        e.valid = true;
        e.psm = p;
        e.bp = bp;
        e.bw = bw;
        e.x0 = x0;
        e.y0 = y0;
        e.x1 = x1;
        e.y1 = y1;
    }
    uint64_t overlap = 0ull;
    for (size_t w = 0u; w < 8u; ++w)
        overlap |= coarse[w] & e.pageMask[w];
    if (overlap == 0ull)
        return out;
    for (const auto &[pg, blkMask] : e.pageBlocks)
    {
        const uint32_t w = pg >> 6u;
        const uint64_t pbit = 1ull << (pg & 63u);
        if ((coarse[w] & pbit) != 0ull && (dirtyBlocks[pg] & blkMask) != 0u)
        {
            out[w] |= pbit;
            any = true;
        }
    }
    return out;
}

void texBlockExtent(const GSDrawState &st, int32_t &w, int32_t &h)
{
    gsTexClampExtent(st.textureWidth, st.textureHeight, static_cast<uint32_t>(st.context.clamp),
                     static_cast<uint32_t>(st.context.clamp >> 32u), w, h);
}

void GSVulkanBackend::addBatchBoxUnlocked(BatchBlockBox &box, uint32_t psm, uint32_t bp, uint32_t bw,
                                          int32_t x0, int32_t y0, int32_t x1, int32_t y1) const
{
    if (x1 < x0 || y1 < y0)
        return;
    const uint32_t p = psm & 0x3Fu;
    if ((box.stamped || box.valid) && box.psm == p && box.bp == bp && box.bw == bw)
    {
        if (box.stamped && x0 >= box.sx0 && y0 >= box.sy0 && x1 <= box.sx1 && y1 <= box.sy1)
            return;
        if (box.valid)
        {
            box.x0 = std::min(box.x0, x0);
            box.y0 = std::min(box.y0, y0);
            box.x1 = std::max(box.x1, x1);
            box.y1 = std::max(box.y1, y1);
        }
        else
        {
            // Expand from already-stamped rect so the next flush stamps one bounding rectangle.
            box.x0 = std::min(box.sx0, x0);
            box.y0 = std::min(box.sy0, y0);
            box.x1 = std::max(box.sx1, x1);
            box.y1 = std::max(box.sy1, y1);
            box.valid = true;
        }
        return;
    }
    if (box.valid)
    {
        stampBlockRect(box.psm, box.bp, box.bw, box.x0, box.y0, box.x1, box.y1, &m_batchWriteBlocks);
        m_batchWriteBlocksUsed = true;
    }
    box = {true, false, p, bp, bw, x0, y0, x1, y1, 0, 0, -1, -1};
}

void GSVulkanBackend::flushBatchBoxesUnlocked() const
{
    if (m_batchFbBox.valid)
    {
        stampBlockRect(m_batchFbBox.psm, m_batchFbBox.bp, m_batchFbBox.bw,
                       m_batchFbBox.x0, m_batchFbBox.y0, m_batchFbBox.x1, m_batchFbBox.y1, &m_batchWriteBlocks);
        m_batchFbBox.sx0 = m_batchFbBox.x0;
        m_batchFbBox.sy0 = m_batchFbBox.y0;
        m_batchFbBox.sx1 = m_batchFbBox.x1;
        m_batchFbBox.sy1 = m_batchFbBox.y1;
        m_batchFbBox.stamped = true;
        m_batchFbBox.valid = false;
        m_batchWriteBlocksUsed = true;
    }
    if (m_batchZBox.valid)
    {
        stampBlockRect(m_batchZBox.psm, m_batchZBox.bp, m_batchZBox.bw,
                       m_batchZBox.x0, m_batchZBox.y0, m_batchZBox.x1, m_batchZBox.y1, &m_batchWriteBlocks);
        m_batchZBox.sx0 = m_batchZBox.x0;
        m_batchZBox.sy0 = m_batchZBox.y0;
        m_batchZBox.sx1 = m_batchZBox.x1;
        m_batchZBox.sy1 = m_batchZBox.y1;
        m_batchZBox.stamped = true;
        m_batchZBox.valid = false;
        m_batchWriteBlocksUsed = true;
    }
}

void GSVulkanBackend::clearBatchBoxesUnlocked() const
{
    m_batchFbBox.valid = false;
    m_batchFbBox.stamped = false;
    m_batchZBox.valid = false;
    m_batchZBox.stamped = false;
    if (m_batchWriteBlocksUsed)
    {
        m_batchWriteBlocks.fill(0u);
        m_batchWriteBlocksUsed = false;
    }
}

void GSVulkanBackend::emitUploadCmdUnlocked(const TransferPush &tr, uint32_t groupsX, uint32_t firstPage, uint32_t lastPage) const
{
    // The pages the upload's rows touch; the range [first, last] also holds the gaps between them (a narrow rect in
    // a wide buffer), whose fresh image content and planes must survive.
    PageMask pages{};
    if (!tr.rrw ||
        !computePsmPageMask(tr.dpsm, tr.dbp, tr.dbw, tr.dsax, tr.dsay + tr.startPixel / tr.rrw, tr.dsax + tr.rrw - 1u,
                            tr.dsay + (tr.startPixel + std::max(tr.pixelCount, 1u) - 1u) / tr.rrw, pages))
        setPageRange(pages, firstPage, lastPage);

    const bool noPass1x = noPass1xUnlocked();
    const bool trackBlocks = noPass1x || uploadRectTrackingUnlocked();
    BlockMask upAny{}, upFull{};
    bool hasUpBlocks = false;
    if (trackBlocks && tr.pixelCount > 0u && tr.rrw > 0u)
    {
        const int32_t x0 = static_cast<int32_t>(tr.dsax);
        const int32_t x1 = static_cast<int32_t>(tr.dsax + tr.rrw - 1u);
        const int32_t y0 = static_cast<int32_t>(tr.dsay + tr.startPixel / tr.rrw);
        const int32_t y1 = static_cast<int32_t>(tr.dsay + (tr.startPixel + tr.pixelCount - 1u) / tr.rrw);
        if (x0 >= 0 && y0 >= 0 && x1 <= 2047 && y1 <= 2047)
        {
            hasUpBlocks = true;
            stampBlockRect(tr.dpsm, tr.dbp, tr.dbw, x0, y0, x1, y1, &upAny);
            if (noPass1x)
            {
                const int32_t fy0 = y0 + (tr.startPixel % tr.rrw != 0u ? 1 : 0);
                const int32_t fy1 = y1 - ((tr.startPixel + tr.pixelCount) % tr.rrw != 0u ? 1 : 0);
                if (fy0 <= fy1)
                    stampBlockRect(tr.dpsm, tr.dbp, tr.dbw, x0, fy0, x1, fy1, nullptr, &upFull);
            }
        }
    }

    // Any upload that touches pages written or read by the open tile batch must close the batch first.
    // Under noPass1x + raster, uploads into unused 256B blocks of a batch-written page do not collide with the batch's
    // writes; draws that only textured from them split instead (ficha gpu-modo-c 3b).
    bool batchWriteOverlap = masksOverlap(m_batchWritePages, pages);
    if (batchWriteOverlap && hasUpBlocks && m_batchHw == 1)
    {
        flushBatchBoxesUnlocked();
        if (m_batchWriteBlocksUsed)
        {
            batchWriteOverlap = false;
            for (uint32_t w = 0u; w < pages.size() && !batchWriteOverlap; ++w)
                for (uint64_t bits = m_batchWritePages[w] & pages[w]; bits; bits &= bits - 1ull)
                {
                    const uint32_t page = w * 64u + static_cast<uint32_t>(std::countr_zero(bits));
                    if ((m_batchWriteBlocks[page] & upAny[page]) != 0u)
                    {
                        batchWriteOverlap = true;
                        break;
                    }
                }
        }
    }
    const bool batchReadOverlap = masksOverlap(m_batchReadPages, pages);
    if ((!m_batchDraws.empty() || m_hwSplit || m_batchHw == 2) && (batchWriteOverlap || batchReadOverlap))
    {
        statClose(kCloseUpload);
        if (batchWriteOverlap || masksOverlap(m_batchZReadPages, pages) || !hwSplitUnlocked())
            closeTileBatchUnlocked();
    }

    // Estudo 19 passo 5: uploads into unused 256B blocks of a plane-less target page keep the target fresh and mark
    // only the uploaded blocks stale in the target (gs_hw_store skips stale blocks), avoiding false reduces and reloads.
    PageMask invPages = pages;
    if (hasUpBlocks && m_hwRaster)
    {
        for (uint32_t w = 0u; w < pages.size(); ++w)
            for (uint64_t bits = pages[w]; bits; bits &= bits - 1ull)
            {
                const uint32_t page = w * 64u + static_cast<uint32_t>(std::countr_zero(bits));
                const uint64_t pbit = 1ull << (page & 63u);
                if (m_scalePages[page].valid || (m_dirty1xBlocks[page] & upAny[page]) != 0u)
                    continue;
                bool anyFresh = false, conflict = false;
                for (const HwTarget &t : m_hwTargets)
                    if (t.used && (t.fresh[w] & pbit))
                    {
                        anyFresh = true;
                        if ((t.usedBlocks[page] & upAny[page]) != 0u)
                        {
                            conflict = true;
                            break;
                        }
                    }
                if (anyFresh && !conflict)
                {
                    for (HwTarget &t : m_hwTargets)
                        if (t.used && (t.fresh[w] & pbit))
                        {
                            t.staleBlocks[page] |= upAny[page];
                            if (t.staleBlocks[page] != 0u)
                                t.stalePages[w] |= pbit;
                        }
                    invPages[w] &= ~pbit;
                }
            }
    }

    if (m_hwRaster && !m_deferredClutCmds.empty() && masksOverlap(m_deferredClutReadPages, pages))
        flushDeferredClutsUnlocked(true);
    if (noPass1x && masksOverlap(m_dirty1x, invPages)) // an upload may cover part of a page: preserve uncovered dirty blocks
    {
        PageMask needReduce{};
        if (hasUpBlocks)
        {
            for (uint32_t w = 0u; w < invPages.size(); ++w)
                for (uint64_t bits = invPages[w] & m_dirty1x[w]; bits; bits &= bits - 1ull)
                {
                    const uint32_t page = w * 64u + static_cast<uint32_t>(std::countr_zero(bits));
                    if ((m_dirty1xBlocks[page] & ~upFull[page]) != 0u)
                        needReduce[w] |= 1ull << (page & 63u);
                    else
                    {
                        m_dirty1x[w] &= ~(1ull << (page & 63u));
                        m_dirty1xBlocks[page] = 0u;
                    }
                }
        }
        else
            for (size_t w = 0u; w < invPages.size(); ++w)
                needReduce[w] = invPages[w] & m_dirty1x[w];
        reduceUnlocked(needReduce, kRUpload);
    }

    const bool needBarrier = masksOverlap(m_gpuWritePages, pages) || masksOverlap(m_gpuReadPages, pages);
    if (needBarrier)
    {
        m_gpuWritePages.fill(0ull);
        m_gpuReadPages.fill(0ull);
        m_gpuClutDirty = false;
    }

    PendingCmd cmd{};
    cmd.kind = CmdKind::Upload;
    cmd.barrierBefore = needBarrier;
    cmd.groupsX = groupsX;
    cmd.transfer = tr;
    m_cmds.push_back(cmd);
    mergeMasks(m_gpuWritePages, pages);
    mergeMasks(m_cmdWritePages, pages);
    invalidateScaledPagesUnlocked(invPages);
    if (m_hwRaster || m_uiRaster || !m_drawTagHashes.empty() || m_uiFallbackHeuristic)
        hwPagesWrittenUnlocked(pages, 0u, hasUpBlocks ? &upAny : nullptr);
}

void GSVulkanBackend::materializeDeferredUploadsUnlocked(uint32_t firstPage, uint32_t lastPage, bool all) const
{
    if (m_deferredUploads.empty())
        return;
    size_t writePos = 0u;
    for (size_t i = 0u; i < m_deferredUploads.size(); ++i)
    {
        const DeferredUpload u = m_deferredUploads[i];
        const bool overlaps = all || ((u.firstPage <= lastPage) && (firstPage <= u.lastPage));
        if (overlaps)
        {
            TransferPush tr{};
            tr.mode = 0u;
            tr.dbp = u.dbp;
            tr.dbw = std::max<uint32_t>(u.dbw, 1u);
            tr.dpsm = u.dpsm;
            tr.dsax = u.dsax;
            tr.dsay = u.dsay;
            tr.rrw = u.rrw;
            tr.rrh = u.rrh;
            tr.startPixel = 0u;
            tr.pixelCount = u.totalPixels;
            tr.stagingByteOffset = u.stagingByteOffset;
            emitUploadCmdUnlocked(tr, (u.totalPixels + 63u) / 64u, u.firstPage, u.lastPage);
        }
        else
        {
            m_deferredUploads[writePos++] = u;
        }
    }
    m_deferredUploads.resize(writePos);
}

void GSVulkanBackend::flushPartialContiguousTransferUnlocked() const
{
    if (!m_activeTransferContiguous)
        return;
    m_activeTransferContiguous = false;
    if (m_activeTransferStagingBytes == 0u || m_transferState.copiedPixels == 0u)
        return;
    const uint32_t rrw = m_transfer.trxreg.rrw;
    const uint32_t rrh = m_transfer.trxreg.rrh;
    if (rrw == 0u || rrh == 0u)
        return;
    const uint32_t dsax = m_transfer.trxpos.dsax;
    const uint32_t dsay = m_transfer.trxpos.dsay;
    const uint32_t y1 = dsay + ((m_transferState.copiedPixels - 1u) / rrw);
    uint32_t firstPage = 0u, lastPage = 0u;
    computePsmPageRange(m_transfer.bitbltbuf.dpsm, m_transfer.bitbltbuf.dbp, m_transfer.bitbltbuf.dbw,
                        dsax, dsay, dsax + rrw - 1u, y1, firstPage, lastPage);
    hdMirrorHostUploadUnlocked(m_transfer.bitbltbuf.dpsm, m_transfer.bitbltbuf.dbp,
                               std::max<uint32_t>(m_transfer.bitbltbuf.dbw, 1u),
                               dsax, dsay, rrw, rrh, 0u, m_transferState.copiedPixels,
                               static_cast<const uint8_t *>(m_cur.uploadStaging.mapped) + m_activeTransferStagingOff);
    trackHostUploadRectsUnlocked(m_transfer.bitbltbuf.dpsm, m_transfer.bitbltbuf.dbp,
                                 std::max<uint32_t>(m_transfer.bitbltbuf.dbw, 1u),
                                 dsax, dsay, rrw, rrh, 0u, m_transferState.copiedPixels);
    redrawNoteTransferWriteUnlocked(m_transfer.bitbltbuf.dpsm, m_transfer.bitbltbuf.dbp,
                                    std::max<uint32_t>(m_transfer.bitbltbuf.dbw, 1u),
                                    dsax, dsay, rrw, rrh, 0u, m_transferState.copiedPixels, false);
    materializeDeferredUploadsUnlocked(firstPage, lastPage, false);
    TransferPush tr{};
    tr.mode = 0u;
    tr.dbp = m_transfer.bitbltbuf.dbp;
    tr.dbw = std::max<uint32_t>(m_transfer.bitbltbuf.dbw, 1u);
    tr.dpsm = m_transfer.bitbltbuf.dpsm;
    tr.dsax = dsax;
    tr.dsay = dsay;
    tr.rrw = rrw;
    tr.rrh = rrh;
    tr.startPixel = 0u;
    tr.pixelCount = m_transferState.copiedPixels;
    tr.stagingByteOffset = m_activeTransferStagingOff;
    emitUploadCmdUnlocked(tr, (m_transferState.copiedPixels + 63u) / 64u, firstPage, lastPage);
}

void GSVulkanBackend::closeTileBatchUnlocked() const
{
    if (m_batchHw == 2)
    {
        closeUiBatchUnlocked();
        return;
    }
    const int closeReason = g_stats.closeReason;
    g_stats.closeReason = kCloseSubmit;
    if (m_batchDraws.empty() && !m_hwSplit)
    {
        hwDropOpenUnlocked();
        return;
    }

    // 2-pass counting sort of m_batchDraws into 8x8 screen tiles over the batch's tight tile bbox.
    uint32_t activeTileCount = 0u;
    uint32_t minTx = kTileGridW, minTy = kTileGridH, maxTx = 0u, maxTy = 0u;
    for (const BinnedDraw &d : m_batchDraws)
    {
        if (d.tx0 < minTx) minTx = d.tx0;
        if (d.ty0 < minTy) minTy = d.ty0;
        if (d.tx1 > maxTx) maxTx = d.tx1;
        if (d.ty1 > maxTy) maxTy = d.ty1;
        for (uint32_t ty = d.ty0; ty <= d.ty1; ++ty)
        {
            const uint32_t rowBase = ty * kTileGridW;
            for (uint32_t tx = d.tx0; tx <= d.tx1; ++tx)
            {
                if (m_tileCounts[rowBase + tx]++ == 0u)
                    ++activeTileCount;
            }
        }
    }

    // A split raster batch still closes with its runs (and no 1x tiles left).
    if (activeTileCount == 0u && !m_hwSplit && !m_hwSplitting)
    {
        hwDropOpenUnlocked();
        m_batchDraws.clear();
        m_batchScaleExpand.fill(0ull);
        m_batchWritePages.fill(0ull);
        m_batchReadPages.fill(0ull);
        m_batchZReadPages.fill(0ull);
        m_batchOwnWritePages.fill(0ull);
        m_batchPlanePages.fill(0ull);
        m_batchFrameKey = 0xFFFFFFFFu;
        m_batchReadsClut = false;
        m_batchEstimatedIndices = 0u;
        m_batchCells.fill(0.0f);
        clearBatchBoxesUnlocked();
        return;
    }

    const uint32_t firstTile = m_tileHeaderCount;
    GpuTileHeader *headers = static_cast<GpuTileHeader *>(m_cur.tileHeaderBuf.mapped);
    uint32_t *indices = static_cast<uint32_t *>(m_cur.tileIndexBuf.mapped);
    uint32_t curIndexOff = m_tileIndexCount;
    uint64_t batchMax = 0u;

    for (uint32_t ty = minTy; ty <= maxTy; ++ty)
    {
        const uint32_t rowBase = ty * kTileGridW;
        for (uint32_t tx = minTx; tx <= maxTx; ++tx)
        {
            const uint32_t c = m_tileCounts[rowBase + tx];
            if (c == 0u)
                continue;
            m_tileCounts[rowBase + tx] = 0u;
            if (g_stats.on)
            {
                g_stats.pairs += c;
                batchMax = std::max<uint64_t>(batchMax, c);
                ++g_stats.hist[c == 1u ? 0 : c <= 4u ? 1 : c <= 16u ? 2 : c <= 64u ? 3 : c <= 256u ? 4 : c <= 1024u ? 5 : 6];
            }
            headers[m_tileHeaderCount++] = {tx, ty, curIndexOff, c};
            m_tileCursor[rowBase + tx] = curIndexOff;
            curIndexOff += c;
        }
    }
    m_tileIndexCount = curIndexOff;

    for (const BinnedDraw &d : m_batchDraws)
    {
        for (uint32_t ty = d.ty0; ty <= d.ty1; ++ty)
        {
            const uint32_t rowBase = ty * kTileGridW;
            for (uint32_t tx = d.tx0; tx <= d.tx1; ++tx)
                indices[m_tileCursor[rowBase + tx]++] = d.encodedIdx;
        }
    }

    // Scaled planes the batch writes that are stale or reinterpreted get rebuilt from 1x first; the expansions sit
    // behind a barrier and the batch behind another, since it reads the page table they publish.
    const bool expanded = m_scale.load(std::memory_order_relaxed) > 1u && pushScaleExpandsUnlocked();
    // C hybrid: the subsample pass of a compute batch reads and writes the planes of its pages, so the target images'
    // newer pages there go back first, and the images forget them after.
    if (m_hwRaster && m_batchHw != 1)
    {
        hwStoreUnlocked(m_batchPlanePages, -1, -1, 0);
        hwPlanesChangedUnlocked(m_batchWritePages, -1, 0); // the pages it only reads (a tested Z) stay fresh
    }
    // Ficha imagem-autoridade: without the 1x pass, a batch that writes a page with no plane (a full pool) still runs
    // its 1x pass, which reads the 1x pages: the ones behind their planes catch up first.
    const bool noPass1x = noPass1xUnlocked();
    const bool raster = m_batchHw == 1;
    PageMask withPlane{};
    bool everyPlane = true;
    for (uint32_t w = 0; noPass1x && w < m_batchWritePages.size(); ++w)
        for (uint64_t bits = m_batchWritePages[w]; bits; bits &= bits - 1ull)
        {
            const uint32_t page = w * 64u + static_cast<uint32_t>(std::countr_zero(bits));
            // A raster batch draws into the target images, which carry the 1x pages (passo 4): a page there needs no plane.
            // shortcut: if record() fails, its compute fallback writes nowhere on a page without a plane; plain draws
            // there would need the 1x pass back (none seen in the bank or the game).
            if (raster || m_scalePages[page].valid)
                withPlane[w] |= 1ull << (page & 63u);
            else
                everyPlane = false;
        }
    // Flush deferred CLUT uploads BEFORE emitting this batch if either:
    // - this is a non-HW (1x/compute fallback) batch that reads CLUT, OR
    // - this batch writes VRAM pages that a deferred CLUT upload still needs to read.
    if (!m_deferredClutCmds.empty() &&
        ((!m_hwSplitting && m_batchHw != 1 && m_batchReadsClut) ||
         masksOverlap(m_deferredClutReadPages, m_batchWritePages)))
    {
        flushDeferredClutsUnlocked(false);
    }
    if (noPass1x && !everyPlane)
    {
        PageMask touched = m_batchWritePages;
        mergeMasks(touched, m_batchReadPages);
        mergeMasks(touched, m_batchZReadPages);
        reduceUnlocked(touched, kRPass);
    }
    const bool needBarrier =
        expanded ||
        (m_batchReadsClut && m_gpuClutDirty) ||
        masksOverlap(m_batchReadPages, m_gpuWritePages) ||
        masksOverlap(m_batchWritePages, m_gpuWritePages) ||
        masksOverlap(m_batchWritePages, m_gpuReadPages);
    if (g_stats.on)
    {
        ++g_stats.batches[closeReason];
        g_stats.draws += m_batchDraws.size();
        g_stats.tiles += activeTileCount;
        g_stats.maxPairs += batchMax;
        g_stats.worstTile = std::max(g_stats.worstTile, batchMax);
        if (needBarrier)
        {
            ++g_stats.barriers;
            g_stats.barExp += expanded;
            g_stats.barClut += m_batchReadsClut && m_gpuClutDirty;
            g_stats.barRaw += masksOverlap(m_batchReadPages, m_gpuWritePages);
            g_stats.barWaw += masksOverlap(m_batchWritePages, m_gpuWritePages);
            g_stats.barWar += masksOverlap(m_batchWritePages, m_gpuReadPages);
        }
        if (m_hdMgr && m_hdMgr->active())
        {
            const ps2gs::HdStatsSnapshot snap = m_hdMgr->statsSnapshot();
            g_stats.hdActive = true;
            g_stats.hdResident = snap.resident;
            g_stats.hdQueued = snap.queued;
            g_stats.hdCompleted = snap.completed;
            g_stats.hdFailed = snap.failed;
        }
        g_stats.tick();
    }
    if (needBarrier)
    {
        m_gpuWritePages.fill(0ull);
        m_gpuReadPages.fill(0ull);
        m_gpuClutDirty = false;
    }

    PendingCmd cmd{};
    cmd.kind = CmdKind::TileBatch;
    cmd.barrierBefore = needBarrier;
    // A full pool leaves pages without a plane: mode B's subsamples then read their 1x words, which the 1x pass writes.
    cmd.readsOwnWrites = masksOverlap(m_batchReadPages, m_batchOwnWritePages) ||
                         (m_sampleMode && (m_scaleSlotsUsed >= m_scaleMaxSlots || m_scaleSlotsUsed > m_scalePoolSlots));
    cmd.firstTile = firstTile;
    cmd.tileCount = activeTileCount;
    cmd.skip1x = noPass1x && everyPlane;
    if (m_batchHw == 1 && m_hwSplitting)
    {
        // The draws so far keep their runs in the open batch; their textures go into the atlas now, before the upload
        // or the CLUT load that ends this segment changes the words they decode from. The batch's barrier goes before.
        const uint32_t n = static_cast<uint32_t>(m_hwDecodes.size()) - m_hwOpen.firstDecode;
        if (n)
        {
            PendingCmd dec{};
            dec.kind = CmdKind::HwDecode;
            dec.barrierBefore = cmd.barrierBefore;
            dec.firstTile = m_hwOpen.firstDecode;
            dec.tileCount = n;
            m_cmds.push_back(dec);
            cmd.barrierBefore = false;
        }
        m_hwOpen.firstDecode += n;
        cmd.only1x = true;
        m_hwSplit = true;
        m_hwDrawsTotal += m_batchDraws.size();
        if (g_stats.on)
        {
            ++g_stats.hwSplits;
            g_stats.hwDraws += m_batchDraws.size();
            g_stats.hwDecodes += n;
        }
    }
    else if (m_batchHw == 1)
    {
        m_hwSplit = false;
        m_hwOpen.runCount = static_cast<uint32_t>(m_hwRuns.size()) - m_hwOpen.firstRun;
        m_hwOpen.decodeCount = static_cast<uint32_t>(m_hwDecodes.size()) - m_hwOpen.firstDecode;
        hwPrepareBatchUnlocked(); // may queue stores, which go before the batch
        cmd.hwBatch = static_cast<int32_t>(m_hwBatches.size());
        m_hwBatches.push_back(m_hwOpen);
        ++m_hwBatchesTotal;
        m_hwDrawsTotal += m_batchDraws.size();
        if (g_stats.on)
        {
            ++g_stats.hwBatches;
            g_stats.hwDraws += m_batchDraws.size();
            g_stats.hwDecodes += m_hwOpen.decodeCount;
            g_stats.hwRect += uint64_t(std::max(m_hwOpen.x1 - m_hwOpen.x0, 0)) * uint64_t(std::max(m_hwOpen.y1 - m_hwOpen.y0, 0));
        }
    }
    if (!m_hwSplitting)
        m_batchHw = -1;
    m_hwTexSeen.clear(); // a split's next draws see the new words or CLUT
    m_hwTexLastValid = false;
    m_hwTexNew.clear();
    if (m_partPool)
    {
        cmd.cellIdx = static_cast<int32_t>(m_cur.parts.cells.size());
        m_cur.parts.cells.push_back(m_batchCells);
        m_batchCells.fill(0.0f);
    }
    m_cmds.push_back(cmd);

    mergeMasks(m_gpuWritePages, m_batchWritePages);
    mergeMasks(m_cmdWritePages, m_batchWritePages);
    // A raster page without a plane is ahead of 1x only where an image now holds it newer: a masked write, or a split
    // segment (its draws reach the image with the batch's last segment, which marks them), leaves it current in 1x.
    for (uint32_t w = 0; raster && w < withPlane.size(); ++w)
        for (uint64_t bits = withPlane[w]; bits; bits &= bits - 1ull)
        {
            const uint32_t page = w * 64u + static_cast<uint32_t>(std::countr_zero(bits));
            if (!m_scalePages[page].valid && !hwHeldUnlocked(page))
                withPlane[w] &= ~(1ull << (page & 63u));
        }
    if (noPass1x || hdActiveUnlocked())
        flushBatchBoxesUnlocked();
    if (noPass1x)
    {
        for (uint32_t w = 0u; w < withPlane.size(); ++w)
            for (uint64_t bits = withPlane[w]; bits; bits &= bits - 1ull)
            {
                const uint32_t page = w * 64u + static_cast<uint32_t>(std::countr_zero(bits));
                const uint32_t bm = m_batchWriteBlocksUsed ? m_batchWriteBlocks[page] : 0xFFFFFFFFu;
                if (bm != 0u)
                {
                    m_dirty1xBlocks[page] |= bm;
                    m_dirty1x[w] |= 1ull << (page & 63u);
                }
            }
    }
    if (m_hwRaster || m_uiRaster || !m_drawTagHashes.empty() || m_uiFallbackHeuristic)
        hwPagesWrittenUnlocked(m_batchWritePages, 1u, m_batchWriteBlocksUsed ? &m_batchWriteBlocks : nullptr);
    redrawNoteGpuBatchUnlocked(m_batchWritePages, m_batchWriteBlocksUsed ? &m_batchWriteBlocks : nullptr);
    mergeMasks(m_gpuReadPages, m_batchReadPages);

    m_batchDraws.clear();
    m_batchWritePages.fill(0ull);
    m_batchReadPages.fill(0ull);
    m_batchZReadPages.fill(0ull);
    m_batchOwnWritePages.fill(0ull);
    m_batchPlanePages.fill(0ull);
    m_batchFrameKey = 0xFFFFFFFFu;
    m_batchReadsClut = false;
    m_batchEstimatedIndices = 0u;
    if (!m_hwSplitting)
        clearBatchBoxesUnlocked();
}

void GSVulkanBackend::partBeginUnlocked(ps2vk::VkCommandBuffer cb, GpuParts &p) const
{
    p.n = 0u;
    if (!m_partPool)
        return;
    p.cur = kPOther;
    p.curCell = -1;
    p.cat.resize(kPartCap);
    p.seg.resize(kPartCap);
    m_vk.vkCmdResetQueryPool(cb, m_partPool, p.base, kPartCap);
    m_vk.vkCmdWriteTimestamp(cb, ps2vk::VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, m_partPool, p.base);
    p.n = 1u;
}

void GSVulkanBackend::partSwitchUnlocked(ps2vk::VkCommandBuffer cb, GpuParts &p, int cat, int32_t cell) const
{
    if (p.n == 0u || (p.cur == cat && p.curCell == cell) || g_gpuCoarse)
        return;
    if (p.n + 1u < kPartCap) // the last query is kept for partEndUnlocked
    {
        p.cat[p.n - 1u] = p.cur;
        p.seg[p.n - 1u] = p.curCell;
        m_vk.vkCmdWriteTimestamp(cb, ps2vk::VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, m_partPool, p.base + p.n);
        ++p.n;
    }
    else
        ++g_gpu.cut; // the rest of the buffer goes to the part before the cut
    p.cur = static_cast<uint8_t>(cat);
    p.curCell = cell;
}

void GSVulkanBackend::partEndUnlocked(ps2vk::VkCommandBuffer cb, GpuParts &p) const
{
    if (p.n == 0u)
        return;
    p.cat[p.n - 1u] = p.cur;
    p.seg[p.n - 1u] = p.curCell;
    m_vk.vkCmdWriteTimestamp(cb, ps2vk::VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, m_partPool, p.base + p.n);
    ++p.n;
}

// After the command buffer's fence: its parts into g_gpu.
void GSVulkanBackend::partReadUnlocked(GpuParts &p) const
{
    const uint32_t n = p.n;
    p.n = 0u;
    thread_local uint64_t t[kPartCap]; // the emulation thread reads submissions, the present thread its own
    if (n < 2u || m_vk.vkGetQueryPoolResults(m_device, m_partPool, p.base, n, n * sizeof(uint64_t), t, sizeof(uint64_t),
                                             ps2vk::VK_QUERY_RESULT_64_BIT) != ps2vk::VK_SUCCESS)
    {
        p.cells.clear();
        return;
    }
    double ms[kPCount] = {}, elemMs[kElemCells] = {}, elemSub[kElemCells] = {};
    for (uint32_t i = 0; i + 1u < n; ++i)
    {
        const double d = static_cast<double>((t[i + 1u] - t[i]) & m_tsMask) * m_tsPeriodNs * 1.0e-6;
        ms[p.cat[i]] += d;
        // A batch's GPU time goes to its elements by their share of its subsamples.
        if (p.seg[i] < 0 || static_cast<size_t>(p.seg[i]) >= p.cells.size())
            continue;
        const auto &cl = p.cells[p.seg[i]];
        double sum = 0.0;
        for (const float v : cl)
            sum += v;
        for (int k = 0; sum > 0.0 && k < kElemCells; ++k)
            elemMs[k] += d * cl[k] / sum;
    }
    for (const auto &cl : p.cells)
        for (int k = 0; k < kElemCells; ++k)
            elemSub[k] += cl[k];
    p.cells.clear();
    g_gpu.add(ms, elemMs, elemSub);
}


// Records and submits the present dispatch on its own command buffer and fence. Does not wait: the
// caller waits on m_presentFence after releasing m_mutex. Caller holds m_presentMutex and m_mutex.
// scale > 1 writes the (width*scale)x(height*scale) frame into m_presentScaled (read back into
// m_presentScaledReadback when readbackScaled); the 1x frame goes to m_presentOut when scale == 1 or also1x.
bool usePresentImage()
{
    static const bool on = [] { const char *v = std::getenv("PS2X_GS_PRESENT_IMAGE"); return !v || *v != '0'; }();
    return on;
}

bool GSVulkanBackend::submitPresentUnlocked(const PresentPush &presentPush, uint32_t width, uint32_t height,
                                            uint32_t scale, bool also1x, bool readbackScaled, bool countFrame,
                                            const UiCopyRequest *uiCopy, bool captureRedraw,
                                            const DepthResolveRequest *depthReq,
                                            const std::vector<uint64_t> *redrawClutIds,
                                            int directImgSlot, gshw::PresentImage *outDirectImg) const
{
    if (!beginCmdUnlocked(m_presentCmdBuf))
        return false;
    if (countFrame)
    {
        ++g_stats.presents;
        if (g_times.on)
            timesTick();
        if (g_gpu.on)
            g_gpu.frame();
    }
    partBeginUnlocked(m_presentCmdBuf, m_presentParts);
    if (countFrame)
    {
        if (g_stats.on)
        {
            g_hw.frameEnd();
            g_hwb.present();
        }
        g_cap.present();
    }

    auto hostBarrier = [&](ps2vk::VkBuffer buffer, ps2vk::VkDeviceSize size, ps2vk::VkFlags srcStage, ps2vk::VkFlags srcAccess,
                           ps2vk::VkFlags dstStage = ps2vk::VK_PIPELINE_STAGE_HOST_BIT,
                           ps2vk::VkFlags dstAccess = ps2vk::VK_ACCESS_HOST_READ_BIT)
    {
        ps2vk::VkBufferMemoryBarrier b{};
        b.sType = ps2vk::VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        b.srcAccessMask = srcAccess;
        b.dstAccessMask = dstAccess;
        b.srcQueueFamilyIndex = ps2vk::VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = ps2vk::VK_QUEUE_FAMILY_IGNORED;
        b.buffer = buffer;
        b.offset = 0u;
        b.size = size;
        m_vk.vkCmdPipelineBarrier(m_presentCmdBuf, srcStage, dstStage,
                                  0u, 0u, nullptr, 1u, &b, 0u, nullptr);
    };

    if (scale <= 1u || also1x)
    {
        PresentPush push1 = presentPush;
        push1.scale = 1u;
        partSwitchUnlocked(m_presentCmdBuf, m_presentParts, kPPresent1x);
        m_vk.vkCmdBindPipeline(m_presentCmdBuf, ps2vk::VK_PIPELINE_BIND_POINT_COMPUTE, m_presentPipeline);
        m_vk.vkCmdBindDescriptorSets(m_presentCmdBuf, ps2vk::VK_PIPELINE_BIND_POINT_COMPUTE, m_presentLayout, 0u, 1u, &m_presentDescSet, 0u, nullptr);
        m_vk.vkCmdPushConstants(m_presentCmdBuf, m_presentLayout, ps2vk::VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(PresentPush), &push1);
        m_vk.vkCmdDispatch(m_presentCmdBuf, (width + 15u) / 16u, (height + 7u) / 8u, 1u);
        hostBarrier(m_presentOut.buffer, static_cast<ps2vk::VkDeviceSize>(width) * height * 4u,
                    ps2vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, ps2vk::VK_ACCESS_SHADER_WRITE_BIT,
                    ps2vk::VK_PIPELINE_STAGE_HOST_BIT | ps2vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
                    ps2vk::VK_ACCESS_HOST_READ_BIT | ps2vk::VK_ACCESS_TRANSFER_READ_BIT);
    }
    if (scale > 1u)
    {
        partSwitchUnlocked(m_presentCmdBuf, m_presentParts, kPPresentS);
        const uint32_t outW = width * scale, outH = height * scale;
        if (directImgSlot >= 0 && m_hwRaster)
        {
            gshw::PresentImage &dstImg = m_presentImgs[m_presentImgIdx & 1u];
            if (!m_hwRaster->copyColorToPresentImage(
                    m_presentCmdBuf, directImgSlot, dstImg,
                    presentPush.crt1.originX * scale, presentPush.crt1.originY * scale,
                    outW, outH, m_presentImgGarbage))
            {
                m_vk.vkEndCommandBuffer(m_presentCmdBuf);
                return false;
            }
            m_presentImgIdx ^= 1u;
            if (outDirectImg)
                *outDirectImg = dstImg;
        }
        else
        {
            PresentPush pushS = presentPush;
            pushS.scale = scale;
            const ps2vk::VkDeviceSize outBytes = static_cast<ps2vk::VkDeviceSize>(outW) * outH * 4u;
            constexpr ps2vk::VkDeviceSize kNonBlackBytes = 32u * sizeof(uint32_t);
            // Zero the 128-byte device-local nonBlack tail right after the frame pixels so shader atomics stay in GPU L2.
            m_vk.vkCmdFillBuffer(m_presentCmdBuf, m_presentScaled.buffer, outBytes, kNonBlackBytes, 0u);
            {
                ps2vk::VkMemoryBarrier toShader{};
                toShader.sType = ps2vk::VK_STRUCTURE_TYPE_MEMORY_BARRIER;
                toShader.srcAccessMask = ps2vk::VK_ACCESS_TRANSFER_WRITE_BIT;
                toShader.dstAccessMask = ps2vk::VK_ACCESS_SHADER_READ_BIT | ps2vk::VK_ACCESS_SHADER_WRITE_BIT;
                m_vk.vkCmdPipelineBarrier(m_presentCmdBuf, ps2vk::VK_PIPELINE_STAGE_TRANSFER_BIT, ps2vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                          0u, 1u, &toShader, 0u, nullptr, 0u, nullptr);
            }
            // A circuit read from a color image (presentImpl): sets 1-2 are the circuits' images, an unused one the other's.
            // The raster's batches end in a full barrier, so their image writes are visible here.
            const bool fromImage = m_presentImageSlot[0] >= 0 || m_presentImageSlot[1] >= 0;
            const ps2vk::VkPipelineLayout layoutS = fromImage ? m_presentImageLayout : m_presentScaledLayout;
            m_vk.vkCmdBindPipeline(m_presentCmdBuf, ps2vk::VK_PIPELINE_BIND_POINT_COMPUTE,
                                   fromImage ? m_presentImagePipeline : m_presentScaledPipeline);
            m_vk.vkCmdBindDescriptorSets(m_presentCmdBuf, ps2vk::VK_PIPELINE_BIND_POINT_COMPUTE, layoutS, 0u, 1u, &m_presentScaledDescSet, 0u, nullptr);
            if (fromImage)
            {
                const int s0 = m_presentImageSlot[0] >= 0 ? m_presentImageSlot[0] : m_presentImageSlot[1];
                const int s1 = m_presentImageSlot[1] >= 0 ? m_presentImageSlot[1] : s0;
                m_hwRaster->prepareColorRead(m_presentCmdBuf, s0);
                if (s1 != s0)
                    m_hwRaster->prepareColorRead(m_presentCmdBuf, s1);
                const ps2vk::VkDescriptorSet imageSets[2] = {reinterpret_cast<ps2vk::VkDescriptorSet>(m_hwRaster->colorSet(s0)),
                                                             reinterpret_cast<ps2vk::VkDescriptorSet>(m_hwRaster->colorSet(s1))};
                m_vk.vkCmdBindDescriptorSets(m_presentCmdBuf, ps2vk::VK_PIPELINE_BIND_POINT_COMPUTE, layoutS, 1u, 2u, imageSets, 0u, nullptr);
            }
            m_vk.vkCmdPushConstants(m_presentCmdBuf, layoutS, ps2vk::VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(PresentPush), &pushS);
            m_vk.vkCmdDispatch(m_presentCmdBuf, (outW + 15u) / 16u, (outH + 7u) / 8u, 1u);
            if (m_presentImagePages.buffer || readbackScaled)
            {
                ps2vk::VkMemoryBarrier toCopy{};
                toCopy.sType = ps2vk::VK_STRUCTURE_TYPE_MEMORY_BARRIER;
                toCopy.srcAccessMask = ps2vk::VK_ACCESS_SHADER_WRITE_BIT;
                toCopy.dstAccessMask = ps2vk::VK_ACCESS_TRANSFER_READ_BIT;
                m_vk.vkCmdPipelineBarrier(m_presentCmdBuf, ps2vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, ps2vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
                                          0u, 1u, &toCopy, 0u, nullptr, 0u, nullptr);
            }
            if (m_presentImagePages.buffer)
            {
                const ps2vk::VkBufferCopy nbCopy{outBytes, 32u * sizeof(uint32_t), kNonBlackBytes};
                m_vk.vkCmdCopyBuffer(m_presentCmdBuf, m_presentScaled.buffer, m_presentImagePages.buffer, 1u, &nbCopy);
                hostBarrier(m_presentImagePages.buffer, m_presentImagePages.size,
                            ps2vk::VK_PIPELINE_STAGE_TRANSFER_BIT, ps2vk::VK_ACCESS_TRANSFER_WRITE_BIT);
            }
            if (readbackScaled)
            {
                partSwitchUnlocked(m_presentCmdBuf, m_presentParts, kPPresentCopy);
                const ps2vk::VkBufferCopy copy{0u, 0u, outBytes};
                m_vk.vkCmdCopyBuffer(m_presentCmdBuf, m_presentScaled.buffer, m_presentScaledReadback.buffer, 1u, &copy);
                hostBarrier(m_presentScaledReadback.buffer, outBytes, ps2vk::VK_PIPELINE_STAGE_TRANSFER_BIT, ps2vk::VK_ACCESS_TRANSFER_WRITE_BIT);
            }
        }
    }
    // Extension point: post-processing passes over the scaled output go here, on this present-only command buffer.
    if (depthReq && depthReq->valid && m_presentDepth.buffer)
    {
        const DepthResolvePush &dp = depthReq->push;
        const uint32_t dScale = std::max(dp.scale, 1u);
        const int partSlot = (dScale <= 1u) ? kPPresent1x : kPPresentS;
        if (depthReq->copyFromBuffer)
        {
            const ps2vk::VkDeviceSize outBytes =
                static_cast<ps2vk::VkDeviceSize>(dp.width * dScale) * (dp.height * dScale) * sizeof(float);
            partSwitchUnlocked(m_presentCmdBuf, m_presentParts, partSlot);
            ps2vk::VkBufferMemoryBarrier srcReady{};
            srcReady.sType = ps2vk::VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
            srcReady.srcAccessMask = ps2vk::VK_ACCESS_SHADER_WRITE_BIT;
            srcReady.dstAccessMask = ps2vk::VK_ACCESS_TRANSFER_READ_BIT;
            srcReady.srcQueueFamilyIndex = ps2vk::VK_QUEUE_FAMILY_IGNORED;
            srcReady.dstQueueFamilyIndex = ps2vk::VK_QUEUE_FAMILY_IGNORED;
            srcReady.buffer = depthReq->copyFromBuffer;
            srcReady.offset = 0u;
            srcReady.size = outBytes;
            m_vk.vkCmdPipelineBarrier(m_presentCmdBuf,
                                      ps2vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                      ps2vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
                                      0u, 0u, nullptr, 1u, &srcReady, 0u, nullptr);
            const ps2vk::VkBufferCopy copy{0u, 0u, outBytes};
            m_vk.vkCmdCopyBuffer(m_presentCmdBuf, depthReq->copyFromBuffer, m_presentDepth.buffer, 1u, &copy);
            hostBarrier(m_presentDepth.buffer, outBytes,
                        ps2vk::VK_PIPELINE_STAGE_TRANSFER_BIT, ps2vk::VK_ACCESS_TRANSFER_WRITE_BIT,
                        ps2vk::VK_PIPELINE_STAGE_TRANSFER_BIT | ps2vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        ps2vk::VK_ACCESS_TRANSFER_READ_BIT | ps2vk::VK_ACCESS_SHADER_READ_BIT);
        }
        else
        {
            ps2vk::VkPipeline unusedBound = nullptr;
            dispatchDepthResolveCmdUnlocked(m_presentCmdBuf, dp, depthReq->zslot, m_presentDepth.buffer,
                                            m_depthResolve1xSet, m_depthResolveScaledSet, partSlot, false, unusedBound);
        }
    }
    if (uiCopy && uiCopy->raster && uiCopy->buffer)
        uiCopy->raster->copyColorToBuffer(m_presentCmdBuf, uiCopy->slot, reinterpret_cast<uint64_t>(uiCopy->buffer),
                                          uiCopy->srcX, uiCopy->srcY, uiCopy->width, uiCopy->height);
    const uint32_t rIdx = m_redrawBufIdx % kRedrawBufCount;
    if (captureRedraw && m_redrawVram[rIdx].buffer && m_redrawClut[rIdx].buffer &&
        ps2post::smoothMotion.load(std::memory_order_relaxed) && countFrame)
    {
        ps2vk::VkMemoryBarrier redrawBarrier{};
        redrawBarrier.sType = ps2vk::VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        redrawBarrier.srcAccessMask = ps2vk::VK_ACCESS_SHADER_WRITE_BIT | ps2vk::VK_ACCESS_TRANSFER_WRITE_BIT;
        redrawBarrier.dstAccessMask = ps2vk::VK_ACCESS_TRANSFER_READ_BIT;
        m_vk.vkCmdPipelineBarrier(m_presentCmdBuf,
                                  ps2vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | ps2vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
                                  ps2vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
                                  0u, 1u, &redrawBarrier, 0u, nullptr, 0u, nullptr);
        const ps2vk::VkBufferCopy vramSnap{0u, 0u, kVramBytes};
        const ps2vk::VkBufferCopy clutSnap{0u, 0u, kClutBytes};
        m_vk.vkCmdCopyBuffer(m_presentCmdBuf, m_vramGpu.buffer, m_redrawVram[rIdx].buffer, 1u, &vramSnap);
        m_vk.vkCmdCopyBuffer(m_presentCmdBuf, m_clutGpu.buffer, m_redrawClut[rIdx].buffer, 1u, &clutSnap);
        if (redrawClutIds && !redrawClutIds->empty() && m_redrawClutRing.buffer)
        {
            std::vector<ps2vk::VkBufferCopy> ringCopies;
            ringCopies.reserve(redrawClutIds->size());
            for (size_t i = 0u; i < redrawClutIds->size(); ++i)
            {
                const uint64_t id = (*redrawClutIds)[i];
                const uint32_t ringSlot = static_cast<uint32_t>((id - 1u) % kRedrawClutRingSlots);
                ringCopies.push_back({static_cast<ps2vk::VkDeviceSize>(ringSlot) * kClutBytes,
                                      static_cast<ps2vk::VkDeviceSize>(1u + i) * kClutBytes, kClutBytes});
            }
            m_vk.vkCmdCopyBuffer(m_presentCmdBuf, m_redrawClutRing.buffer, m_redrawClut[rIdx].buffer,
                                 static_cast<uint32_t>(ringCopies.size()), ringCopies.data());
        }
    }
    partEndUnlocked(m_presentCmdBuf, m_presentParts);

    if (m_vk.vkEndCommandBuffer(m_presentCmdBuf) != ps2vk::VK_SUCCESS)
        return false;

    ps2vk::VkSubmitInfo submitInfo{};
    submitInfo.sType = ps2vk::VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submitInfo.commandBufferCount = 1u;
    submitInfo.pCommandBuffers = &m_presentCmdBuf;
    return m_vk.vkQueueSubmit(m_queue, 1u, &submitInfo, m_presentFence) == ps2vk::VK_SUCCESS;
}

void GSVulkanBackend::submitPendingUnlocked(bool copyVramToReadback, bool waitForCompletion) const
{
    if (!m_deferredClutCmds.empty())
        flushDeferredClutsUnlocked(true);
    const TimeIn timed{kTRecord};
    waitPresentHoldUnlocked();
    // Flush any partial contiguous transfer, deferred scratch uploads, and open tile batch before submitting.
    flushPartialContiguousTransferUnlocked();
    materializeDeferredUploadsUnlocked(0u, 511u, true);
    closeTileBatchUnlocked();
    if (copyVramToReadback && noPass1xUnlocked()) // the CPU reads every page
        reduceAllUnlocked(kRReadback);
    // C hybrid: when present reads from target images (default), color images stay on GPU until evicted,
    // overwritten by compute, reduced to 1x (kSync1x), or flushed by presentImpl for non-image display pages.
    if (!usePresentImage() && m_hwRaster && m_scale.load(std::memory_order_relaxed) > 1u)
    {
        PageMask all;
        all.fill(~0ull);
        hwStoreUnlocked(all, -1, -1, 4, true);
    }

    if (m_cmds.empty() && !copyVramToReadback && !m_cpuVramDirtyForGpu)
    {
        if (waitForCompletion)
            waitForInFlightUnlocked();
        return;
    }

    const ps2vk::VkCommandBuffer cb = m_cur.cmdBuf;
    if (!beginCmdUnlocked(cb))
    {
        resetPendingSubmissionUnlocked();
        return;
    }
    ++g_stats.submits;
    if (m_tsPool)
    {
        m_vk.vkCmdResetQueryPool(cb, m_tsPool, m_cur.tsQuery, 2u);
        m_vk.vkCmdWriteTimestamp(cb, ps2vk::VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, m_tsPool, m_cur.tsQuery);
    }
    if (m_partPool)
    {
        partBeginUnlocked(cb, m_cur.parts);
        g_partSelf = this;
        gshw::g_partHook = [](void *c, int k) {
            g_partSelf->partSwitchUnlocked(static_cast<ps2vk::VkCommandBuffer>(c), g_partSelf->m_cur.parts, k,
                                           g_partSelf->m_cur.parts.curCell);
        };
    }
    auto part = [&](int k, int32_t cell = -1) { partSwitchUnlocked(cb, m_cur.parts, k, cell); };

    const uint32_t scale = m_scale.load(std::memory_order_relaxed);
    const bool scaled = scale > 1u && m_scaleTable.buffer != nullptr;
    bool pendingHdEvict = false;
    bool pendingHdEvictBc7 = false;
    bool pendingHdGrow8k = false;
    bool pendingHdGrowBc7 = false;
#if PS2X_GS_HW
    if (scaled && m_hwRaster && hdActiveUnlocked())
    {
        std::vector<ps2gs::CompletedHdImage> completed;
        m_hdMgr->drainCompleted(completed, 128u, 8u * 1024u * 1024u);
        if (!completed.empty())
        {
            const uint32_t maxDim = m_hwRaster->maxHdTextureDim();
            std::vector<gshw::HdUpload> uploads;
            std::vector<std::vector<gshw::HdMip>> mipStorage;
            uploads.reserve(completed.size());
            mipStorage.reserve(completed.size());
            const bool bcOk = m_hwRaster->bcCompressionAvailable();
            for (const ps2gs::CompletedHdImage &c : completed)
            {
                const bool isBc7 = (c.image.format == ps2gs::HdTexFormat::DdsBc7);
                if ((isBc7 && !bcOk) || c.image.width > maxDim || c.image.height > maxDim || c.image.data.empty())
                {
                    m_hdMgr->markFailed(c.key, c.isWidescreen);
                    continue;
                }
                gshw::HdUpload u{};
                u.key = c.key;
                u.origW = c.origW;
                u.origH = c.origH;
                u.hdW = c.image.width;
                u.hdH = c.image.height;
                u.mipCount = std::max(1u, c.image.mipCount);
                u.isBc7 = isBc7;
                u.alphaFull255 = (c.image.alphaMode == ps2gs::HdAlphaMode::Full_255);
                u.isWidescreen = c.isWidescreen;
                u.rawMinAlpha = c.image.rawMinAlpha;
                u.rawMaxAlpha = c.image.rawMaxAlpha;
                u.hasLinearAlphaBleed = c.image.hasLinearAlphaBleed;
                u.data = c.image.data.data();
                u.dataBytes = c.image.data.size();
                if (isBc7 && !c.image.mips.empty())
                {
                    mipStorage.emplace_back();
                    auto &ms = mipStorage.back();
                    ms.reserve(c.image.mips.size());
                    for (const auto &s : c.image.mips)
                        ms.push_back(gshw::HdMip{s.width, s.height, s.offset, s.size});
                    u.mips = ms.data();
                }
                uploads.push_back(u);
            }
            // Match each upload entry back to its CompletedHdImage in case any need requeue.
            std::vector<size_t> uploadToCompletedIdx;
            uploadToCompletedIdx.reserve(uploads.size());
            for (size_t ci = 0u; ci < completed.size(); ++ci)
            {
                const auto &c = completed[ci];
                const bool isBc7 = (c.image.format == ps2gs::HdTexFormat::DdsBc7);
                if (!((isBc7 && !bcOk) || c.image.width > maxDim || c.image.height > maxDim || c.image.data.empty()))
                    uploadToCompletedIdx.push_back(ci);
            }
            if (!uploads.empty())
            {
                gshw::HdUploadBatchResult batchRes;
                m_hwRaster->uploadHdTextures(cb, m_hdStageParity, uploads.data(),
                                             static_cast<uint32_t>(uploads.size()), batchRes);
                m_hdStageParity ^= 1u;
                for (const gshw::HdUploaded &done : batchRes.uploaded)
                {
                    uint16_t alphaBounds = 0xFF00u;
                    bool hasLinearBleed = true;
                    for (const ps2gs::CompletedHdImage &c : completed)
                    {
                        if (c.key == done.key && c.isWidescreen == done.isWidescreen)
                        {
                            alphaBounds = static_cast<uint16_t>(c.image.minPs2Alpha) |
                                          (static_cast<uint16_t>(c.image.maxPs2Alpha) << 8u);
                            hasLinearBleed = c.image.hasLinearAlphaBleed;
                            break;
                        }
                    }
                    m_hdMgr->markResident(done.key, done.hdId, done.layer, done.isBc7, done.isWidescreen,
                                          alphaBounds, hasLinearBleed);
                }
                std::vector<ps2gs::CompletedHdImage> retry;
                for (size_t ui = 0u; ui < batchRes.statuses.size(); ++ui)
                {
                    const auto st = batchRes.statuses[ui];
                    if (st == gshw::HdUploadStatus::Failed)
                        m_hdMgr->markFailed(uploads[ui].key, uploads[ui].isWidescreen);
                    else if (st == gshw::HdUploadStatus::Retry)
                        retry.push_back(std::move(completed[uploadToCompletedIdx[ui]]));
                }
                if (!retry.empty())
                    m_hdMgr->requeueCompleted(retry);
                pendingHdEvict = batchRes.needsEvict;
                pendingHdEvictBc7 = batchRes.evictBc7;
                pendingHdGrow8k = batchRes.needsGrow8k;
                pendingHdGrowBc7 = batchRes.growBc7;
            }
        }
    }
#endif
    if (scaled)
    {
        growScalePoolUnlocked(cb);
        if (m_cur.scaleGen != m_scaleGen)
            updateScaledSlotSetsUnlocked(m_cur);
        for (const DepthSnapCmd &sc : m_zSnapCmds)
        {
            DepthSnapSlot &slot = m_zSnapSlots[sc.slotIdx];
            if (sc.push.scale > 1u && slot.setScaled && slot.scaledGen != m_scaleGen &&
                slot.buf.buffer && slot.pages.buffer && m_scaleTable.buffer && m_scalePool.buffer)
            {
                const ps2vk::VkDescriptorBufferInfo infos[6] = {
                    {m_vramGpu.buffer, 0u, m_vramGpu.size},
                    {m_clutGpu.buffer, 0u, m_clutGpu.size},
                    {slot.buf.buffer, 0u, slot.buf.size},
                    {m_scaleTable.buffer, 0u, m_scaleTable.size},
                    {m_scalePool.buffer, 0u, m_scalePool.size},
                    {slot.pages.buffer, 0u, slot.pages.size},
                };
                writeDescriptorSet(m_vk, m_device, slot.setScaled, infos, 6u);
                slot.scaledGen = m_scaleGen;
                slot.boundScaledBuf = slot.buf.buffer;
                slot.boundPagesBuf = slot.pages.buffer;
            }
        }
    }

    // At S > 1 the stream also has page-table fills (transfer), so barriers order transfer work too.
    auto emitComputeBarrier = [&]()
    {
        ++g_stats.emitted;
        ps2vk::VkMemoryBarrier barrier{};
        barrier.sType = ps2vk::VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        barrier.srcAccessMask = ps2vk::VK_ACCESS_SHADER_WRITE_BIT | ps2vk::VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = ps2vk::VK_ACCESS_SHADER_READ_BIT | ps2vk::VK_ACCESS_SHADER_WRITE_BIT;
        ps2vk::VkFlags dstStages = ps2vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        if (scaled)
        {
            barrier.dstAccessMask |= ps2vk::VK_ACCESS_TRANSFER_WRITE_BIT;
            dstStages |= ps2vk::VK_PIPELINE_STAGE_TRANSFER_BIT;
        }
        m_vk.vkCmdPipelineBarrier(cb,
                                  ps2vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | ps2vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
                                  dstStages,
                                  0u, 1u, &barrier, 0u, nullptr, 0u, nullptr);
    };

    if (m_cpuVramDirtyForGpu && m_vram)
    {
        const uint32_t copyOffset = (m_stagingOffset + kVramBytes <= kStagingBytes) ? m_stagingOffset : 0u;
        std::memcpy(static_cast<uint8_t *>(m_cur.uploadStaging.mapped) + copyOffset, m_vram, kVramBytes);
        const ps2vk::VkBufferCopy copy{copyOffset, 0u, kVramBytes};
        m_vk.vkCmdCopyBuffer(cb, m_cur.uploadStaging.buffer, m_vramGpu.buffer, 1u, &copy);
        if (scaled && m_scaleFillAllPending)
            m_vk.vkCmdFillBuffer(cb, m_scaleTable.buffer, 0u, m_scaleTable.size, kNoScaleSlot);
        m_scaleFillAllPending = false;
        emitComputeBarrier();
        m_cpuVramDirtyForGpu = false;
        hdClearUploadRectsUnlocked();
#if PS2X_GS_HW
        if (hdActiveUnlocked())
        {
            std::memcpy(m_hdShadowVram.data(), m_vram, kVramBytes);
            hdClearAllGpuWrittenUnlocked();
            hdResetShadowCacheUnlocked();
        }
#endif
    }

    if (!m_hwDecodes.empty())
        std::memcpy(m_cur.hwDecodeBuf.mapped, m_hwDecodes.data(), m_hwDecodes.size() * sizeof(gshw::Decode));
    const ps2vk::VkBuffer safeTable = m_scaleTable.buffer ? m_scaleTable.buffer : m_vramGpu.buffer;
    const ps2vk::VkBuffer safePool = m_scalePool.buffer ? m_scalePool.buffer : m_vramGpu.buffer;
    const gshw::Buffers hwBufs{
        reinterpret_cast<uint64_t>(m_vramGpu.buffer), reinterpret_cast<uint64_t>(m_clutGpu.buffer),
        reinterpret_cast<uint64_t>(m_cur.uploadStaging.buffer), reinterpret_cast<uint64_t>(m_cur.spriteBuf.buffer),
        reinterpret_cast<uint64_t>(m_cur.triangleBuf.buffer), reinterpret_cast<uint64_t>(m_cur.hwEntryBuf.buffer),
        reinterpret_cast<uint64_t>(m_cur.hwSlotBuf.buffer), reinterpret_cast<uint64_t>(m_cur.hwDecodeBuf.buffer),
        reinterpret_cast<uint64_t>(safeTable), reinterpret_cast<uint64_t>(safePool)};

    ps2vk::VkPipeline boundPipeline = nullptr;
    for (const PendingCmd &cmd : m_cmds)
    {
        part(cmd.kind == CmdKind::HwStore || cmd.kind == CmdKind::Reduce ? kPStore
             : cmd.kind == CmdKind::ScaleExpand ? kPExpand
             : cmd.kind == CmdKind::HwDecode    ? kPDecode
             : cmd.kind == CmdKind::UiBatch     ? kPOther
             : cmd.kind == CmdKind::TileBatch && !scaled ? kP1x
             : cmd.kind == CmdKind::TileBatch   ? (cmd.hwBatch >= 0 && m_hwRaster && m_sampleMode ? kPDecode : kPSamples)
                                                : kPOther,
             cmd.kind == CmdKind::TileBatch ? cmd.cellIdx : -1);
        // A raster batch's closing barrier waits to here, past its 1x pass; a raster batch opens with its own.
        const bool hwBatch = cmd.kind == CmdKind::TileBatch && scaled && m_sampleMode && cmd.hwBatch >= 0;
        if (m_hwRaster && !hwBatch && cmd.kind != CmdKind::UiBatch)
            m_hwRaster->settle(cb);
        if (m_uiRaster && cmd.kind != CmdKind::UiBatch)
            m_uiRaster->settle(cb);
        if (cmd.barrierBefore)
            emitComputeBarrier();

        if (cmd.kind == CmdKind::ScaleFill)
        {
            if (scaled)
                m_vk.vkCmdFillBuffer(cb, m_scaleTable.buffer, static_cast<ps2vk::VkDeviceSize>(cmd.firstTile) * 4u,
                                     static_cast<ps2vk::VkDeviceSize>(cmd.tileCount) * 4u, kNoScaleSlot);
        }
        else if (cmd.kind == CmdKind::HwStore)
        {
            if (scaled && m_hwRaster)
                m_hwRaster->store(cb, hwBufs, m_hwSyncs.data(), cmd.firstTile, cmd.tileCount);
            boundPipeline = nullptr;
        }
        else if (cmd.kind == CmdKind::HwCopyColor)
        {
            if (scaled && m_hwRaster)
                m_hwRaster->copyColorTarget(cb, cmd.hwBatch & 0xFFFF, (cmd.hwBatch >> 16) & 0xFFFF,
                                            m_hwCopyRects.data() + cmd.firstTile, cmd.tileCount);
            boundPipeline = nullptr;
        }
        else if (cmd.kind == CmdKind::HwDecode)
        {
            if (scaled && m_hwRaster)
                m_hwRaster->decode(cb, hwBufs, m_hwDecodes.data(), cmd.firstTile, cmd.tileCount);
            boundPipeline = nullptr;
        }
        else if (cmd.kind == CmdKind::Reduce)
        {
            // Ficha imagem-autoridade passo 2: each plane's subsample 0 into its 1x page (a slot past a pool that failed
            // to grow keeps its page as it is).
            std::vector<ps2vk::VkBufferCopy> regions;
            regions.reserve(cmd.tileCount);
            for (uint32_t i = cmd.firstTile; scaled && i < cmd.firstTile + cmd.tileCount; ++i)
            {
                const uint32_t page = m_reduceCopies[i] & 0xFFFFu, slot = m_reduceCopies[i] >> 16u;
                if (slot < m_scalePoolSlots)
                    regions.push_back({static_cast<ps2vk::VkDeviceSize>(slot) * scale * scale * kPageBytes,
                                       static_cast<ps2vk::VkDeviceSize>(page) * kPageBytes, kPageBytes});
            }
            // The barrier is there even with no copy: reduceUnlocked forgot the pages written so far on its word.
            ps2vk::VkMemoryBarrier mb{};
            mb.sType = ps2vk::VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            mb.srcAccessMask = ps2vk::VK_ACCESS_MEMORY_WRITE_BIT;
            mb.dstAccessMask = ps2vk::VK_ACCESS_MEMORY_READ_BIT | ps2vk::VK_ACCESS_MEMORY_WRITE_BIT;
            m_vk.vkCmdPipelineBarrier(cb, ps2vk::VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, ps2vk::VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                      0u, 1u, &mb, 0u, nullptr, 0u, nullptr);
            if (!regions.empty())
            {
                m_vk.vkCmdCopyBuffer(cb, m_scalePool.buffer, m_vramGpu.buffer, static_cast<uint32_t>(regions.size()), regions.data());
                m_vk.vkCmdPipelineBarrier(cb, ps2vk::VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, ps2vk::VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                          0u, 1u, &mb, 0u, nullptr, 0u, nullptr);
            }
        }
        else if (cmd.kind == CmdKind::ScaleExpand)
        {
            // A slot past the pool (growth failed) keeps its page stale: Present then reads the 1x page.
            if (scaled && cmd.tileCount < m_scalePoolSlots)
            {
                if (boundPipeline != m_expandPipeline)
                {
                    m_vk.vkCmdBindPipeline(cb, ps2vk::VK_PIPELINE_BIND_POINT_COMPUTE, m_expandPipeline);
                    m_vk.vkCmdBindDescriptorSets(cb, ps2vk::VK_PIPELINE_BIND_POINT_COMPUTE, m_expandLayout, 0u, 1u, &m_cur.expandDescSet, 0u, nullptr);
                    boundPipeline = m_expandPipeline;
                }
                const uint32_t push[3] = {cmd.firstTile, cmd.tileCount, scale * scale};
                m_vk.vkCmdPushConstants(cb, m_expandLayout, ps2vk::VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(push), push);
                m_vk.vkCmdDispatch(cb, (scale * scale * kPageWords) / 256u, 1u, 1u);
            }
        }
        else if (cmd.kind == CmdKind::TileBatch && scaled && m_sampleMode)
        {
            // Mode B: the subsamples (one per workgroup row), then the unchanged 1x pass. Samples go first so a batch
            // that textures from pages it draws reads them as its 1x pass does, before they are drawn.
            // PS2X_GS_SKIP=1x|samples (ficha gs-hibrido-a passo 2, timing only: the image is wrong) drops one of the two.
            static const int skip = [] {
                const char *v = std::getenv("PS2X_GS_SKIP");
                return !v ? 0 : std::strcmp(v, "1x") == 0 ? 1 : std::strcmp(v, "samples") == 0 ? 2 : 0;
            }();
            // C hybrid: the batch's subsamples on the GPU raster (planes in and out of the target image); it binds its
            // own pipelines and sets, with barriers on both sides. false (a pipeline failed): the compute draws it.
            // shortcut: a failed record() of a split batch draws only its last segment's subsamples here (its earlier
            // draws stay 1x only); record() fails only without memory for a target, already logged; upgrade if it shows.
            if (cmd.only1x || skip == 2)
            {
            }
            else if (cmd.hwBatch >= 0 && m_hwRaster &&
                m_hwRaster->record(cb, hwBufs, m_hwBatches[cmd.hwBatch], m_hwRuns.data(), m_hwDecodes.data(),
                                   m_hwSyncs.data()))
            {
                boundPipeline = nullptr;
            }
            else
            {
                if (m_hwRaster)
                    m_hwRaster->settle(cb); // record() failed before its opening barrier
                part(kPSamples, cmd.cellIdx);
                if (cmd.hwBatch >= 0 && m_hwRaster) // its textures were never decoded
                    hwTexFlushUnlocked(); // shortcut: later batches of this submission may still hit them; the
                                          // failure is already logged (no memory, a pipeline), upgrade if it happens
                m_vk.vkCmdBindPipeline(cb, ps2vk::VK_PIPELINE_BIND_POINT_COMPUTE, m_tileSamplePipeline);
                m_vk.vkCmdBindDescriptorSets(cb, ps2vk::VK_PIPELINE_BIND_POINT_COMPUTE, m_tileSampleLayout, 0u, 1u, &m_cur.tileScaledDescSet, 0u, nullptr);
                const uint32_t push[2] = {cmd.firstTile, scale};
                m_vk.vkCmdPushConstants(cb, m_tileSampleLayout, ps2vk::VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(push), push);
                m_vk.vkCmdDispatch(cb, cmd.tileCount, scale * scale, 1u);
                boundPipeline = m_tileSamplePipeline;
            }
            if (skip == 1 || cmd.tileCount == 0u || cmd.skip1x)
                continue;
            part(kP1x, cmd.cellIdx);
            if (cmd.readsOwnWrites)
                emitComputeBarrier();
            m_vk.vkCmdBindPipeline(cb, ps2vk::VK_PIPELINE_BIND_POINT_COMPUTE, m_tilePipeline);
            m_vk.vkCmdBindDescriptorSets(cb, ps2vk::VK_PIPELINE_BIND_POINT_COMPUTE, m_tileLayout, 0u, 1u, &m_cur.tileDescSet, 0u, nullptr);
            m_vk.vkCmdPushConstants(cb, m_tileLayout, ps2vk::VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(uint32_t), &cmd.firstTile);
            m_vk.vkCmdDispatch(cb, cmd.tileCount, 1u, 1u);
            boundPipeline = m_tilePipeline;
        }
        else if (cmd.kind == CmdKind::TileBatch && scaled)
        {
            if (boundPipeline != m_tileScaledPipeline)
            {
                m_vk.vkCmdBindPipeline(cb, ps2vk::VK_PIPELINE_BIND_POINT_COMPUTE, m_tileScaledPipeline);
                m_vk.vkCmdBindDescriptorSets(cb, ps2vk::VK_PIPELINE_BIND_POINT_COMPUTE, m_tileScaledLayout, 0u, 1u, &m_cur.tileScaledDescSet, 0u, nullptr);
                boundPipeline = m_tileScaledPipeline;
            }
            const uint32_t push[2] = {cmd.firstTile, scale};
            m_vk.vkCmdPushConstants(cb, m_tileScaledLayout, ps2vk::VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(push), push);
            m_vk.vkCmdDispatch(cb, cmd.tileCount, 1u, 1u);
        }
        else if (cmd.kind == CmdKind::Upload)
        {
            if (boundPipeline != m_uploadPipeline)
            {
                m_vk.vkCmdBindPipeline(cb, ps2vk::VK_PIPELINE_BIND_POINT_COMPUTE, m_uploadPipeline);
                m_vk.vkCmdBindDescriptorSets(cb, ps2vk::VK_PIPELINE_BIND_POINT_COMPUTE, m_uploadLayout, 0u, 1u, &m_cur.uploadDescSet, 0u, nullptr);
                boundPipeline = m_uploadPipeline;
            }
            m_vk.vkCmdPushConstants(cb, m_uploadLayout, ps2vk::VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(TransferPush), &cmd.transfer);
            m_vk.vkCmdDispatch(cb, cmd.groupsX, 1u, 1u);
        }
        else if (cmd.kind == CmdKind::TileBatch)
        {
            if (boundPipeline != m_tilePipeline)
            {
                m_vk.vkCmdBindPipeline(cb, ps2vk::VK_PIPELINE_BIND_POINT_COMPUTE, m_tilePipeline);
                m_vk.vkCmdBindDescriptorSets(cb, ps2vk::VK_PIPELINE_BIND_POINT_COMPUTE, m_tileLayout, 0u, 1u, &m_cur.tileDescSet, 0u, nullptr);
                boundPipeline = m_tilePipeline;
            }
            m_vk.vkCmdPushConstants(cb, m_tileLayout, ps2vk::VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(uint32_t), &cmd.firstTile);
            m_vk.vkCmdDispatch(cb, cmd.tileCount, 1u, 1u);
        }
        else if (cmd.kind == CmdKind::UiBatch)
        {
#if PS2X_GS_HW
            if (gshw::Raster *uiR = uiRasterUnlocked(); uiR && cmd.hwBatch >= 0)
            {
                if (uiR->record(cb, hwBufs, m_hwBatches[cmd.hwBatch], m_hwRuns.data(), m_hwDecodes.data(), m_hwSyncs.data()))
                    boundPipeline = nullptr;
                else
                    uiR->settle(cb);
            }
#endif
        }
        else if (cmd.kind == CmdKind::SnapshotDepth)
        {
            if (cmd.firstTile < m_zSnapCmds.size())
            {
                const DepthSnapCmd &sc = m_zSnapCmds[cmd.firstTile];
                DepthSnapSlot &slot = m_zSnapSlots[sc.slotIdx];
                dispatchDepthResolveCmdUnlocked(cb, sc.push, sc.zslot, slot.buf.buffer,
                                                slot.set1x, slot.setScaled, -1, true, boundPipeline);
            }
        }
        else if (cmd.kind == CmdKind::RedrawClutSnap)
        {
            if (m_redrawClutRing.buffer && m_clutGpu.buffer)
            {
                ps2vk::VkMemoryBarrier preBarrier{};
                preBarrier.sType = ps2vk::VK_STRUCTURE_TYPE_MEMORY_BARRIER;
                preBarrier.srcAccessMask = ps2vk::VK_ACCESS_SHADER_WRITE_BIT | ps2vk::VK_ACCESS_TRANSFER_WRITE_BIT;
                preBarrier.dstAccessMask = ps2vk::VK_ACCESS_TRANSFER_READ_BIT;
                m_vk.vkCmdPipelineBarrier(cb,
                                          ps2vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | ps2vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
                                          ps2vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
                                          0u, 1u, &preBarrier, 0u, nullptr, 0u, nullptr);
                const ps2vk::VkBufferCopy cp{0u, static_cast<ps2vk::VkDeviceSize>(cmd.firstTile) * kClutBytes, kClutBytes};
                m_vk.vkCmdCopyBuffer(cb, m_clutGpu.buffer, m_redrawClutRing.buffer, 1u, &cp);
                ps2vk::VkMemoryBarrier postBarrier{};
                postBarrier.sType = ps2vk::VK_STRUCTURE_TYPE_MEMORY_BARRIER;
                postBarrier.srcAccessMask = ps2vk::VK_ACCESS_TRANSFER_READ_BIT | ps2vk::VK_ACCESS_TRANSFER_WRITE_BIT;
                postBarrier.dstAccessMask = ps2vk::VK_ACCESS_SHADER_READ_BIT | ps2vk::VK_ACCESS_SHADER_WRITE_BIT |
                                            ps2vk::VK_ACCESS_TRANSFER_READ_BIT | ps2vk::VK_ACCESS_TRANSFER_WRITE_BIT;
                m_vk.vkCmdPipelineBarrier(cb,
                                          ps2vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
                                          ps2vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | ps2vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
                                          0u, 1u, &postBarrier, 0u, nullptr, 0u, nullptr);
            }
        }
    }
    if (m_hwRaster) // the present and the next submission read the images
        m_hwRaster->settle(cb);
    if (m_uiRaster)
        m_uiRaster->settle(cb);

    const bool hadCmds = !m_cmds.empty();

    if (copyVramToReadback)
    {
        part(kPReadback);
        ps2vk::VkBufferMemoryBarrier vramToTransfer{};
        vramToTransfer.sType = ps2vk::VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        vramToTransfer.srcAccessMask = ps2vk::VK_ACCESS_SHADER_WRITE_BIT | ps2vk::VK_ACCESS_TRANSFER_WRITE_BIT;
        vramToTransfer.dstAccessMask = ps2vk::VK_ACCESS_TRANSFER_READ_BIT;
        vramToTransfer.srcQueueFamilyIndex = ps2vk::VK_QUEUE_FAMILY_IGNORED;
        vramToTransfer.dstQueueFamilyIndex = ps2vk::VK_QUEUE_FAMILY_IGNORED;
        vramToTransfer.buffer = m_vramGpu.buffer;
        vramToTransfer.offset = 0u;
        vramToTransfer.size = kVramBytes;
        m_vk.vkCmdPipelineBarrier(cb,
                                  ps2vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | ps2vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
                                  ps2vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
                                  0u, 0u, nullptr, 1u, &vramToTransfer, 0u, nullptr);

        const ps2vk::VkBufferCopy copy{0u, 0u, kVramBytes};
        m_vk.vkCmdCopyBuffer(cb, m_vramGpu.buffer, m_vramReadback.buffer, 1u, &copy);

        ps2vk::VkBufferMemoryBarrier readbackHost{};
        readbackHost.sType = ps2vk::VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        readbackHost.srcAccessMask = ps2vk::VK_ACCESS_TRANSFER_WRITE_BIT;
        readbackHost.dstAccessMask = ps2vk::VK_ACCESS_HOST_READ_BIT;
        readbackHost.srcQueueFamilyIndex = ps2vk::VK_QUEUE_FAMILY_IGNORED;
        readbackHost.dstQueueFamilyIndex = ps2vk::VK_QUEUE_FAMILY_IGNORED;
        readbackHost.buffer = m_vramReadback.buffer;
        readbackHost.offset = 0u;
        readbackHost.size = kVramBytes;
        m_vk.vkCmdPipelineBarrier(cb,
                                  ps2vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
                                  ps2vk::VK_PIPELINE_STAGE_HOST_BIT,
                                  0u, 0u, nullptr, 1u, &readbackHost, 0u, nullptr);
    }

    partEndUnlocked(cb, m_cur.parts);
    if (m_tsPool)
        m_vk.vkCmdWriteTimestamp(cb, ps2vk::VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, m_tsPool, m_cur.tsQuery + 1u);
    if (m_vk.vkEndCommandBuffer(cb) != ps2vk::VK_SUCCESS)
    {
        resetPendingSubmissionUnlocked();
        return;
    }

    ps2vk::VkSubmitInfo submitInfo{};
    submitInfo.sType = ps2vk::VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submitInfo.commandBufferCount = 1u;
    submitInfo.pCommandBuffers = &m_cur.cmdBuf;
    const ps2vk::VkResult submitRes = m_vk.vkQueueSubmit(m_queue, 1u, &submitInfo, m_cur.fence);
    if (submitRes == ps2vk::VK_SUCCESS)
    {
        if (hadCmds)
            m_gpuVramDirtyForCpu = true;
        ++m_submitSerial;
        for (const DepthSnapCmd &sc : m_zSnapCmds)
            m_zSnapSlots[sc.slotIdx].lastSubmitSerial = m_submitSerial;
    }
    resetPendingSubmissionUnlocked();
    if (submitRes == ps2vk::VK_SUCCESS)
    {
        m_cur.tsPending = m_tsPool != nullptr;
        // Double buffering: retire the submission before this one, then record into its slot
        // while the GPU runs the one just submitted.
        waitForInFlightUnlocked();
        std::swap(m_cur, m_spare);
        m_gpuInFlight = true;
        if (waitForCompletion)
            waitForInFlightUnlocked();
        // Every submission before this one is done now; a pool retired while recording an earlier one is free.
        if (!m_scaleGarbage.empty() && (m_scaleGarbageSerial < m_submitSerial || !m_gpuInFlight))
        {
            auto *self = const_cast<GSVulkanBackend *>(this);
            for (GpuBuffer &b : m_scaleGarbage)
                self->destroyBuffer(b);
            m_scaleGarbage.clear();
        }
    }
#if PS2X_GS_HW
    if (scaled && m_hwRaster && m_hdMgr && (m_hdTouchedBc7Mask | m_hdTouchedRgbaMask) != 0u)
    {
        m_hdMgr->touchLayersMask(m_hdTouchedBc7Mask, m_hdTouchedRgbaMask);
        m_hdTouchedBc7Mask = 0u;
        m_hdTouchedRgbaMask = 0u;
    }
    if ((pendingHdEvict || pendingHdGrow8k) && m_hwRaster && m_hdMgr)
    {
        waitForInFlightUnlocked();
        bool flushedAll = false;
        if (pendingHdGrow8k && m_hwRaster->growHdPoolTo8k(pendingHdGrowBc7))
        {
            m_hdMgr->resetResident();
            hwTexFlushUnlocked();
            flushedAll = true;
        }
        if (pendingHdEvict)
        {
            bool evictBc7 = pendingHdEvictBc7;
            uint32_t nonEmptyMask = m_hwRaster->hdPoolNonEmptyMask(evictBc7);
            if (nonEmptyMask == 0u)
            {
                evictBc7 = !evictBc7;
                nonEmptyMask = m_hwRaster->hdPoolNonEmptyMask(evictBc7);
            }
            if (nonEmptyMask != 0u)
            {
                const uint32_t layerCount = m_hwRaster->hdPoolLayerCount(evictBc7);
                const uint32_t curLayer = m_hwRaster->hdPoolCurLayer(evictBc7);
                const uint32_t targetLayer = m_hdMgr->pickEvictionLayer(evictBc7, layerCount, curLayer, nonEmptyMask);
                if (m_hwRaster->evictHdLayer(evictBc7, targetLayer))
                {
                    m_hdMgr->evictLayer(targetLayer, evictBc7);
                    if (g_stats.on)
                        ++g_stats.hdEvict;
                    if (!flushedAll)
                    {
                        const uint8_t matchTag =
                            static_cast<uint8_t>(0x80u | (evictBc7 ? 0x40u : 0u) | (targetLayer & 0x0Fu));
                        for (auto it = m_hwTexCache.begin(); it != m_hwTexCache.end(); )
                            it = (it->second.hdId > 0 && (it->second.hdLayerTag & 0xCFu) == matchTag)
                                     ? m_hwTexCache.erase(it)
                                     : std::next(it);
                        m_hwTexSeen.clear();
                        m_hwTexLastValid = false;
                    }
                }
            }
        }
    }
#else
    (void)pendingHdEvict;
    (void)pendingHdEvictBc7;
    (void)pendingHdGrow8k;
    (void)pendingHdGrowBc7;
#endif
}

void GSVulkanBackend::syncGpuToCpuUnlocked() const
{
    if (!m_vram)
        return;
    if (!m_gpuVramDirtyForCpu && m_cmds.empty() && m_batchDraws.empty() && m_batchHw != 2 &&
        m_deferredUploads.empty() && !m_activeTransferContiguous && !m_gpuInFlight &&
        std::all_of(m_dirty1x.begin(), m_dirty1x.end(), [](uint64_t w) { return w == 0ull; }))
        return;
    submitPendingUnlocked(true, true);
    ++m_cpuSyncs;
    std::memcpy(m_vram, m_vramReadback.mapped, kVramBytes);
    m_gpuVramDirtyForCpu = false;
    m_cpuFallback.TextureFlush();
}

void GSVulkanBackend::syncCpuToGpuUnlocked()
{
    if (!m_vram || !m_cpuVramDirtyForGpu)
        return;
    if (!m_cmds.empty() || !m_batchDraws.empty() || m_batchHw == 2 || !m_deferredUploads.empty() ||
        m_activeTransferContiguous)
        submitPendingUnlocked(false, true);
    std::memcpy(m_cur.uploadStaging.mapped, m_vram, kVramBytes);
    submitBufferCopyUnlocked(m_cur.uploadStaging.buffer, m_vramGpu.buffer, kVramBytes);
    if (m_scaleFillAllPending && m_scaleTable.buffer)
        submitFillUnlocked(m_scaleTable.buffer, 0u, m_scaleTable.size, kNoScaleSlot);
    m_scaleFillAllPending = false;
    m_cpuVramDirtyForGpu = false;
    m_gpuWritePages.fill(0ull);
    m_gpuReadPages.fill(0ull);
    m_gpuClutDirty = false;
    if (hdActiveUnlocked())
    {
        std::memcpy(m_hdShadowVram.data(), m_vram, kVramBytes);
        hdResetShadowCacheUnlocked();
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Etapa C2 (render scale, mode A). See the header for the plane layout.

bool GSVulkanBackend::ensureHostBuffer(GpuBuffer &buf, ps2vk::VkDeviceSize bytes, ps2vk::VkFlags usage, bool hostVisible)
{
    if (buf.buffer && buf.size >= bytes)
        return true;
    // The previous present and the host's copy of it are done; the old buffer goes when the next present starts.
    if (buf.buffer)
        m_presentGarbage.push_back(buf);
    buf = {};
    const bool ok = hostVisible ? createBuffer(buf, bytes, usage, kHostVisibleCoherent, kHostVisibleCached)
                                : createBuffer(buf, bytes, usage, ps2vk::VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (!ok)
    {
        destroyBuffer(buf);
        static bool logged = false;
        if (!logged)
        {
            logged = true;
            std::cerr << "[gs:vulkan] present output of " << bytes << " bytes could not be allocated" << std::endl;
        }
    }
    return ok;
}

bool GSVulkanBackend::ensurePresentOutUnlocked(size_t bytes)
{
    const ps2vk::VkBuffer old = m_presentOut.buffer;
    if (!ensureHostBuffer(m_presentOut, std::max<ps2vk::VkDeviceSize>(bytes, kInitialPresentBytes),
                          ps2vk::VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | ps2vk::VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true))
        return false;
    if (m_presentOut.buffer != old)
    {
        const ps2vk::VkDescriptorBufferInfo infos[3] = {
            {m_vramGpu.buffer, 0u, m_vramGpu.size},
            {m_clutGpu.buffer, 0u, m_clutGpu.size},
            {m_presentOut.buffer, 0u, m_presentOut.size},
        };
        writeDescriptorSet(m_vk, m_device, m_presentDescSet, infos, 3u);
    }
    return true;
}

// The scaled present that reads the raster's color images and its pages buffer, built once per raster (false: the
// present stores the images into the planes as before).
bool GSVulkanBackend::presentImagePipelineUnlocked()
{
    if (!m_presentImageTried)
    {
        m_presentImageTried = true;
        if (!createComputePipeline(ps2vk_shaders::kGsPresentImageSpv, std::size(ps2vk_shaders::kGsPresentImageSpv),
                                   sizeof(PresentPush), m_descLayout6, m_presentImageLayout, m_presentImagePipeline,
                                   reinterpret_cast<ps2vk::VkDescriptorSetLayout>(m_hwRaster->colorSetLayout()), 2u))
        {
            if (m_presentImageLayout)
                m_vk.vkDestroyPipelineLayout(m_device, m_presentImageLayout, nullptr);
            m_presentImageLayout = nullptr;
            m_presentImagePipeline = nullptr;
            std::cerr << "[gs:scale] present from the target images failed; it reads the planes" << std::endl;
        }
    }
    return m_presentImagePipeline &&
           ensureHostBuffer(m_presentImagePages, 64u * sizeof(uint32_t),
                            ps2vk::VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | ps2vk::VK_BUFFER_USAGE_TRANSFER_DST_BIT, true) &&
           m_presentImagePages.mapped;
}

bool GSVulkanBackend::ensureDepthResolveUnlocked(uint32_t scale, bool wantImage)
{
    if (!m_depthDescPool)
    {
        const ps2vk::VkDescriptorPoolSize poolSize{ps2vk::VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 9u * (1u + kMaxZSnapSlots)};
        ps2vk::VkDescriptorPoolCreateInfo pi{};
        pi.sType = ps2vk::VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        pi.maxSets = 2u + 2u * kMaxZSnapSlots;
        pi.poolSizeCount = 1u;
        pi.pPoolSizes = &poolSize;
        if (m_vk.vkCreateDescriptorPool(m_device, &pi, nullptr, &m_depthDescPool) != ps2vk::VK_SUCCESS)
            return false;
    }
    if (scale <= 1u)
    {
        if (!m_depthResolve1xPipeline &&
            !createComputePipeline(ps2vk_shaders::kGsDepthResolve1xSpv,
                                   std::size(ps2vk_shaders::kGsDepthResolve1xSpv),
                                   sizeof(DepthResolvePush), m_descLayout3,
                                   m_depthResolve1xLayout, m_depthResolve1xPipeline))
            return false;
        return true;
    }

    if (!m_descLayout6)
        return false;
    if (!m_depthResolveScaledPipeline &&
        !createComputePipeline(ps2vk_shaders::kGsDepthResolveScaledSpv,
                               std::size(ps2vk_shaders::kGsDepthResolveScaledSpv),
                               sizeof(DepthResolvePush), m_descLayout6,
                               m_depthResolveScaledLayout, m_depthResolveScaledPipeline))
        return false;
    if (wantImage && m_hwRaster && !m_depthImageTried)
    {
        m_depthImageTried = true;
        if (!createComputePipeline(ps2vk_shaders::kGsDepthResolveImageSpv,
                                   std::size(ps2vk_shaders::kGsDepthResolveImageSpv),
                                   sizeof(DepthResolvePush), m_descLayout6,
                                   m_depthResolveImageLayout, m_depthResolveImagePipeline,
                                   reinterpret_cast<ps2vk::VkDescriptorSetLayout>(m_hwRaster->colorSetLayout()), 1u))
        {
            if (m_depthResolveImageLayout)
                m_vk.vkDestroyPipelineLayout(m_device, m_depthResolveImageLayout, nullptr);
            m_depthResolveImageLayout = nullptr;
            m_depthResolveImagePipeline = nullptr;
        }
    }
    return true;
}

int GSVulkanBackend::findCleanHwDepthSlotUnlocked(uint32_t zbp, uint32_t fbw, uint32_t zpsm,
                                                  uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1,
                                                  const PageMask &zPages, PageMask &outFromImage) const
{
    outFromImage.fill(0ull);
    const uint32_t s = m_scale.load(std::memory_order_relaxed);
    if (s <= 1u || !m_hwRaster)
        return -1;
    const bool exactBlocks = (x0 <= x1 && y0 <= y1 && x1 < 2048u && y1 < 2048u);
    BlockMask zBlocks{};
    if (exactBlocks)
        stampBlockRect(zpsm, zbp, fbw, static_cast<int32_t>(x0), static_cast<int32_t>(y0),
                       static_cast<int32_t>(x1), static_cast<int32_t>(y1), &zBlocks);
    for (int zi = 0; zi < gshw::kZTargets; ++zi)
    {
        const HwTarget &t = m_hwTargets[gshw::kTargets + zi];
        if (!t.used || t.bp != zbp || t.fbw != fbw ||
            ((t.psm & 0x0Fu) | 0x30u) != zpsm || !m_hwRaster->depthReady(zi))
            continue;
        PageMask clean{};
        for (uint32_t w = 0u; w < clean.size(); ++w)
        {
            uint64_t m = t.fresh[w] & zPages[w];
            for (uint64_t bits = m; bits; bits &= bits - 1ull)
            {
                const uint32_t page = w * 64u + static_cast<uint32_t>(std::countr_zero(bits));
                const uint32_t mask = exactBlocks ? zBlocks[page] : 0xFFFFFFFFu;
                if ((t.staleBlocks[page] & mask) != 0u)
                    m &= ~(1ull << (page & 63u));
            }
            clean[w] = m;
        }
        bool anyClean = false;
        for (uint64_t w : clean)
            if (w != 0ull)
                anyClean = true;
        if (anyClean)
        {
            outFromImage = clean;
            return zi;
        }
    }
    return -1;
}

bool GSVulkanBackend::bindDepthResolveBuffersUnlocked(
    ps2vk::VkDescriptorSet &ioSet1x, ps2vk::VkDescriptorSet &ioSetScaled,
    ps2vk::VkBuffer &ioBound1x, ps2vk::VkBuffer &ioBoundScaled,
    ps2vk::VkBuffer &ioBoundPages, uint32_t &ioScaledGen,
    const GpuBuffer &dstBuf, GpuBuffer &ioPagesBuf,
    const PageMask &fromImage, uint32_t scale)
{
    if (!m_depthDescPool || !dstBuf.buffer)
        return false;
    if (scale <= 1u)
    {
        if (!ioSet1x)
        {
            ps2vk::VkDescriptorSetAllocateInfo ai{};
            ai.sType = ps2vk::VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
            ai.descriptorPool = m_depthDescPool;
            ai.descriptorSetCount = 1u;
            ai.pSetLayouts = &m_descLayout3;
            if (m_vk.vkAllocateDescriptorSets(m_device, &ai, &ioSet1x) != ps2vk::VK_SUCCESS)
                return false;
        }
        if (ioBound1x != dstBuf.buffer)
        {
            const ps2vk::VkDescriptorBufferInfo infos[3] = {
                {m_vramGpu.buffer, 0u, m_vramGpu.size},
                {m_clutGpu.buffer, 0u, m_clutGpu.size},
                {dstBuf.buffer, 0u, dstBuf.size},
            };
            writeDescriptorSet(m_vk, m_device, ioSet1x, infos, 3u);
            ioBound1x = dstBuf.buffer;
        }
        return true;
    }

    if (!m_descLayout6)
        return false;
    if (!ioSetScaled)
    {
        ps2vk::VkDescriptorSetAllocateInfo ai{};
        ai.sType = ps2vk::VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool = m_depthDescPool;
        ai.descriptorSetCount = 1u;
        ai.pSetLayouts = &m_descLayout6;
        if (m_vk.vkAllocateDescriptorSets(m_device, &ai, &ioSetScaled) != ps2vk::VK_SUCCESS)
            return false;
    }
    if (!ensureHostBuffer(ioPagesBuf, 16u * sizeof(uint32_t),
                          ps2vk::VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | ps2vk::VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                          true) ||
        !ioPagesBuf.mapped)
        return false;
    uint32_t *bits = static_cast<uint32_t *>(ioPagesBuf.mapped);
    for (size_t w = 0u; w < fromImage.size(); ++w)
    {
        bits[2u * w] = static_cast<uint32_t>(fromImage[w]);
        bits[2u * w + 1u] = static_cast<uint32_t>(fromImage[w] >> 32u);
    }
    if (ioScaledGen != m_scaleGen || ioBoundScaled != dstBuf.buffer || ioBoundPages != ioPagesBuf.buffer)
    {
        const ps2vk::VkBuffer tblBuf = m_scaleTable.buffer ? m_scaleTable.buffer : m_vramGpu.buffer;
        const ps2vk::VkDeviceSize tblSize = m_scaleTable.buffer ? m_scaleTable.size : m_vramGpu.size;
        const ps2vk::VkBuffer poolBuf = m_scalePool.buffer ? m_scalePool.buffer : m_vramGpu.buffer;
        const ps2vk::VkDeviceSize poolSize = m_scalePool.buffer ? m_scalePool.size : m_vramGpu.size;
        const ps2vk::VkDescriptorBufferInfo infos[6] = {
            {m_vramGpu.buffer, 0u, m_vramGpu.size},
            {m_clutGpu.buffer, 0u, m_clutGpu.size},
            {dstBuf.buffer, 0u, dstBuf.size},
            {tblBuf, 0u, tblSize},
            {poolBuf, 0u, poolSize},
            {ioPagesBuf.buffer, 0u, ioPagesBuf.size},
        };
        writeDescriptorSet(m_vk, m_device, ioSetScaled, infos, 6u);
        ioScaledGen = m_scaleGen;
        ioBoundScaled = dstBuf.buffer;
        ioBoundPages = ioPagesBuf.buffer;
    }
    return true;
}

void GSVulkanBackend::dispatchDepthResolveCmdUnlocked(
    ps2vk::VkCommandBuffer cb, const DepthResolvePush &dp, int zslot,
    ps2vk::VkBuffer dstBuf, ps2vk::VkDescriptorSet set1x,
    ps2vk::VkDescriptorSet setScaled, int partSlot,
    bool preBarrier, ps2vk::VkPipeline &ioBoundPipe) const
{
    const uint32_t dScale = std::max(dp.scale, 1u);
    const uint32_t outW = dp.width * dScale;
    const uint32_t outH = dp.height * dScale;
    const ps2vk::VkDeviceSize outBytes = static_cast<ps2vk::VkDeviceSize>(outW) * outH * sizeof(float);
    const bool fromDepthImage = (dScale > 1u && zslot >= 0 && dp.hasImage != 0u &&
                                 m_depthResolveImagePipeline && m_hwRaster && m_hwRaster->depthReady(zslot));
    const ps2vk::VkPipeline pipeD =
        dScale <= 1u ? m_depthResolve1xPipeline
                     : (fromDepthImage ? m_depthResolveImagePipeline : m_depthResolveScaledPipeline);
    const ps2vk::VkPipelineLayout layD =
        dScale <= 1u ? m_depthResolve1xLayout
                     : (fromDepthImage ? m_depthResolveImageLayout : m_depthResolveScaledLayout);
    const ps2vk::VkDescriptorSet setD = dScale <= 1u ? set1x : setScaled;
    if (!pipeD || !layD || !setD || !dstBuf)
        return;

    if (partSlot >= 0)
        partSwitchUnlocked(cb, m_presentParts, partSlot);
    if (preBarrier)
    {
        ps2vk::VkMemoryBarrier mb{};
        mb.sType = ps2vk::VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = ps2vk::VK_ACCESS_SHADER_WRITE_BIT | ps2vk::VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = ps2vk::VK_ACCESS_SHADER_READ_BIT | ps2vk::VK_ACCESS_SHADER_WRITE_BIT;
        m_vk.vkCmdPipelineBarrier(cb,
                                  ps2vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | ps2vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
                                  ps2vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                  0u, 1u, &mb, 0u, nullptr, 0u, nullptr);
    }
    if (fromDepthImage)
        m_hwRaster->prepareDepthRead(cb, zslot);
    if (ioBoundPipe != pipeD)
    {
        m_vk.vkCmdBindPipeline(cb, ps2vk::VK_PIPELINE_BIND_POINT_COMPUTE, pipeD);
        ioBoundPipe = pipeD;
    }
    m_vk.vkCmdBindDescriptorSets(cb, ps2vk::VK_PIPELINE_BIND_POINT_COMPUTE, layD, 0u, 1u, &setD, 0u, nullptr);
    if (fromDepthImage)
    {
        const ps2vk::VkDescriptorSet dSet = reinterpret_cast<ps2vk::VkDescriptorSet>(m_hwRaster->depthSet(zslot));
        m_vk.vkCmdBindDescriptorSets(cb, ps2vk::VK_PIPELINE_BIND_POINT_COMPUTE, layD, 1u, 1u, &dSet, 0u, nullptr);
    }
    DepthResolvePush dpRun = dp;
    dpRun.hasImage = fromDepthImage ? 1u : 0u;
    m_vk.vkCmdPushConstants(cb, layD, ps2vk::VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(DepthResolvePush), &dpRun);
    m_vk.vkCmdDispatch(cb, (outW + 15u) / 16u, (outH + 7u) / 8u, 1u);

    ps2vk::VkBufferMemoryBarrier outBarrier{};
    outBarrier.sType = ps2vk::VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    outBarrier.srcAccessMask = ps2vk::VK_ACCESS_SHADER_WRITE_BIT;
    outBarrier.dstAccessMask = ps2vk::VK_ACCESS_TRANSFER_READ_BIT | ps2vk::VK_ACCESS_SHADER_READ_BIT;
    outBarrier.srcQueueFamilyIndex = ps2vk::VK_QUEUE_FAMILY_IGNORED;
    outBarrier.dstQueueFamilyIndex = ps2vk::VK_QUEUE_FAMILY_IGNORED;
    outBarrier.buffer = dstBuf;
    outBarrier.offset = 0u;
    outBarrier.size = outBytes;
    m_vk.vkCmdPipelineBarrier(cb,
                              ps2vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                              ps2vk::VK_PIPELINE_STAGE_TRANSFER_BIT | ps2vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                              0u, 0u, nullptr, 1u, &outBarrier, 0u, nullptr);
}

void GSVulkanBackend::queueDepthSnapshotUnlocked(const ZBufferOwner &prev)
{
    closeTileBatchUnlocked();
    const uint32_t w = std::max(m_lastPresentW, 64u);
    const uint32_t h = std::max(m_lastPresentH, 64u);
    const uint32_t s = std::clamp(m_scale.load(std::memory_order_relaxed), 1u, 8u);
    const uint32_t ox = m_lastPresentOx;
    const uint32_t oy = m_lastPresentOy;
    const size_t depthBytes = static_cast<size_t>(w) * h * s * s * sizeof(float);

    uint32_t zp0 = 0u, zp1 = 0u;
    computePsmPageRange(prev.zpsm, prev.zbp, prev.fbw, ox, oy, ox + w - 1u, oy + h - 1u, zp0, zp1);
    PageMask zPages{};
    setPageRange(zPages, zp0, zp1);
    PageMask fromImage{};
    const int ziRaw = findCleanHwDepthSlotUnlocked(prev.zbp, prev.fbw, prev.zpsm,
                                                   ox, oy, ox + w - 1u, oy + h - 1u, zPages, fromImage);

    if (!ensureDepthResolveUnlocked(s, s > 1u))
        return;

    const int useZslot = (ziRaw >= 0 && m_depthResolveImagePipeline) ? ziRaw : -1;
    PageMask zStorePages = zPages;
    if (useZslot >= 0)
        for (size_t wi = 0u; wi < zStorePages.size(); ++wi)
            zStorePages[wi] &= ~fromImage[wi];
    if (s > 1u && m_hwRaster)
        hwStoreUnlocked(zStorePages, -1, -1, 4);

    const uint64_t presInFlight = m_presentSnapBufBits.load(std::memory_order_acquire);
    int chosen = -1;
    for (uint32_t i = 0u; i < kMaxZSnapSlots; ++i)
    {
        const DepthSnapSlot &slot = m_zSnapSlots[i];
        if (!slot.pendingSubmit && slot.lastSubmitSerial != m_submitSerial &&
            handleBits(slot.buf.buffer) != presInFlight &&
            slot.fbpBlock == prev.fbpBlock && slot.zbp == prev.zbp)
        {
            chosen = static_cast<int>(i);
            break;
        }
    }
    if (chosen < 0)
    {
        uint64_t oldestSeq = UINT64_MAX;
        for (uint32_t i = 0u; i < kMaxZSnapSlots; ++i)
        {
            const DepthSnapSlot &slot = m_zSnapSlots[i];
            if (slot.pendingSubmit || slot.lastSubmitSerial == m_submitSerial ||
                (slot.buf.buffer && handleBits(slot.buf.buffer) == presInFlight))
                continue;
            if (!slot.valid)
            {
                chosen = static_cast<int>(i);
                break;
            }
            if (slot.seq < oldestSeq)
            {
                oldestSeq = slot.seq;
                chosen = static_cast<int>(i);
            }
        }
    }
    if (chosen < 0)
        return;

    DepthSnapSlot &slot = m_zSnapSlots[static_cast<size_t>(chosen)];
    if (!ensureHostBuffer(slot.buf, depthBytes,
                          ps2vk::VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | ps2vk::VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                          false))
        return;
    if (!bindDepthResolveBuffersUnlocked(slot.set1x, slot.setScaled, slot.bound1xBuf, slot.boundScaledBuf,
                                         slot.boundPagesBuf, slot.scaledGen, slot.buf, slot.pages,
                                         fromImage, s))
        return;

    const DepthResolvePush push{
        w, h, prev.zbp, prev.fbw, prev.zpsm,
        ox, oy, m_lastPresentField, m_lastPresentParity,
        s, useZslot >= 0 ? 1u : 0u, 0u};

    slot.fbpBlock = prev.fbpBlock;
    slot.zbp = prev.zbp;
    slot.fbw = prev.fbw;
    slot.zpsm = prev.zpsm;
    slot.width = w;
    slot.height = h;
    slot.scale = s;
    slot.isReverseZ = true;
    slot.valid = true;
    slot.pendingSubmit = true;
    slot.seq = ++m_zSnapSeq;

    DepthSnapCmd sc{};
    sc.slotIdx = static_cast<uint32_t>(chosen);
    sc.push = push;
    sc.zslot = useZslot;
    const uint32_t cmdIdx = static_cast<uint32_t>(m_zSnapCmds.size());
    m_zSnapCmds.push_back(sc);

    PendingCmd cmd{};
    cmd.kind = CmdKind::SnapshotDepth;
    cmd.barrierBefore = true;
    cmd.firstTile = cmdIdx;
    m_cmds.push_back(cmd);
}

const GSVulkanBackend::DepthSnapSlot *GSVulkanBackend::findValidDepthSnapUnlocked(
    uint32_t fbpBlock, uint32_t zbp, uint32_t width, uint32_t height, uint32_t scale) const
{
    const DepthSnapSlot *best = nullptr;
    for (const DepthSnapSlot &slot : m_zSnapSlots)
    {
        if (slot.valid && slot.fbpBlock == fbpBlock && slot.zbp == zbp &&
            slot.width == width && slot.height == height && slot.scale == scale && slot.buf.buffer)
        {
            if (!best || slot.seq > best->seq)
                best = &slot;
        }
    }
    return best;
}

void GSVulkanBackend::invalidateDepthSnapsUnlocked(bool destroyBufs)
{
    for (DepthSnapSlot &slot : m_zSnapSlots)
    {
        if (destroyBufs)
        {
            destroyBuffer(slot.buf);
            destroyBuffer(slot.pages);
            slot.set1x = nullptr;
            slot.setScaled = nullptr;
        }
        else
        {
            if (slot.buf.buffer)
                m_presentGarbage.push_back(slot.buf);
            if (slot.pages.buffer)
                m_presentGarbage.push_back(slot.pages);
            slot.buf = {};
            slot.pages = {};
        }
        slot.bound1xBuf = nullptr;
        slot.boundScaledBuf = nullptr;
        slot.boundPagesBuf = nullptr;
        slot.scaledGen = 0xFFFFFFFFu;
        slot.fbpBlock = UINT32_MAX;
        slot.valid = false;
        slot.pendingSubmit = false;
        slot.seq = 0u;
        slot.lastSubmitSerial = 0u;
    }
    if (destroyBufs)
        m_zSnapSeq = 0u;
}

GSVulkanBackend::DepthResolveRequest GSVulkanBackend::prepareDepthResolveUnlocked(
    uint32_t fbpBlock, uint32_t width, uint32_t height, uint32_t originX, uint32_t originY,
    uint32_t field, uint32_t parity, uint32_t scale,
    SceneZTarget &ioZTarget, bool &ioPendingSubmitted)
{
    DepthResolveRequest req{};
    if (!ioZTarget.valid || width == 0u || height == 0u)
        return req;
    const uint32_t s = std::max(scale, 1u);
    const size_t depthBytes = static_cast<size_t>(width) * height * s * s * sizeof(float);

    const auto ownerIt = m_zOwners.find(ioZTarget.zbp);
    const bool isLiveOwner =
        (ownerIt != m_zOwners.end() && ownerIt->second.fbpBlock == fbpBlock &&
         ownerIt->second.sawZTest && !ownerIt->second.snapped);
    if (!isLiveOwner)
    {
        const DepthSnapSlot *snap = findValidDepthSnapUnlocked(fbpBlock, ioZTarget.zbp, width, height, s);
        if (snap)
        {
            if (snap->pendingSubmit && !ioPendingSubmitted)
            {
                submitPendingUnlocked(false, false);
                ioPendingSubmitted = true;
            }
            if (snap->valid && snap->buf.buffer)
            {
                if (!ensureHostBuffer(m_presentDepth, depthBytes,
                                      ps2vk::VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                          ps2vk::VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                          ps2vk::VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                      false))
                    return req;
                ioZTarget.isReverseZ = snap->isReverseZ;
                ioZTarget.zpsm = snap->zpsm;
                ioZTarget.fbw = snap->fbw;
                req.push = DepthResolvePush{
                    width, height, snap->zbp, snap->fbw, snap->zpsm,
                    originX, originY, field, parity, s, 0u, 0u};
                req.copyFromBuffer = snap->buf.buffer;
                req.isReverseZ = snap->isReverseZ;
                req.valid = true;
                return req;
            }
        }
    }

    uint32_t zp0 = 0u, zp1 = 0u;
    computePsmPageRange(ioZTarget.zpsm, ioZTarget.zbp, ioZTarget.fbw, originX, originY,
                        originX + width - 1u, originY + height - 1u, zp0, zp1);
    PageMask zPages{};
    setPageRange(zPages, zp0, zp1);

    if (m_batchHw == 2 || ((!m_batchDraws.empty() || m_hwSplit) && masksOverlap(m_batchWritePages, zPages)))
        closeTileBatchUnlocked();

    if (!ensureDepthResolveUnlocked(s, s > 1u))
        return req;

    PageMask fromImage{};
    int zslot = findCleanHwDepthSlotUnlocked(ioZTarget.zbp, ioZTarget.fbw, ioZTarget.zpsm,
                                             originX, originY, originX + width - 1u, originY + height - 1u,
                                             zPages, fromImage);
    const int effectiveZslot = (zslot >= 0 && m_depthResolveImagePipeline) ? zslot : -1;
    PageMask zStorePages = zPages;
    if (effectiveZslot >= 0)
        for (size_t wi = 0u; wi < zStorePages.size(); ++wi)
            zStorePages[wi] &= ~fromImage[wi];

    const bool zHwStored = (s > 1u) && hwFlushImagesUnlocked(zStorePages, false);
    bool zDirty = zHwStored ||
                  masksOverlap(zPages, m_batchWritePages) ||
                  masksOverlap(zPages, m_gpuWritePages) ||
                  masksOverlap(zPages, m_cmdWritePages);
    if (!zDirty)
    {
        for (const DeferredUpload &u : m_deferredUploads)
        {
            if (maskOverlapsRange(zPages, u.firstPage, u.lastPage))
            {
                zDirty = true;
                break;
            }
        }
    }
    if (zDirty)
    {
        submitPendingUnlocked(false, false);
        ioPendingSubmitted = true;
        if (effectiveZslot < 0)
            zslot = findCleanHwDepthSlotUnlocked(ioZTarget.zbp, ioZTarget.fbw, ioZTarget.zpsm,
                                                 originX, originY, originX + width - 1u, originY + height - 1u,
                                                 zPages, fromImage);
    }

    if (!ensureHostBuffer(m_presentDepth, depthBytes,
                          ps2vk::VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                              ps2vk::VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                              ps2vk::VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                          false))
        return req;

    if (!bindDepthResolveBuffersUnlocked(m_depthResolve1xSet, m_depthResolveScaledSet,
                                         m_depthBound1xBuf, m_depthBoundScaledBuf,
                                         m_depthBoundPagesBuf, m_depthScaledSetGen,
                                         m_presentDepth, m_depthImagePages,
                                         fromImage, s))
        return req;

    req.push = DepthResolvePush{
        width,
        height,
        ioZTarget.zbp,
        ioZTarget.fbw,
        ioZTarget.zpsm,
        originX,
        originY,
        field,
        parity,
        s,
        (zslot >= 0 && m_depthResolveImagePipeline) ? 1u : 0u,
        0u};
    req.zslot = (zslot >= 0 && m_depthResolveImagePipeline) ? zslot : -1;
    req.isReverseZ = ioZTarget.isReverseZ;
    req.valid = true;
    return req;
}

// Scaled pipelines, layouts and sets, built the first time S > 1 so a 1x run creates none of it.
bool GSVulkanBackend::ensureScalePipelinesUnlocked()
{
    if (m_scaleDescPool)
        return true;
    auto fail = [](const char *what)
    {
        std::cerr << "[gs:scale] " << what << " failed" << std::endl;
        return false;
    };
    ps2vk::VkDescriptorSetLayoutBinding bindings[9]{}; // the present's set: the first 6 (gs_present.comp binding 5: GS_PRESENT_IMAGE)
    for (uint32_t i = 0u; i < 9u; ++i)
        bindings[i] = {i, ps2vk::VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, ps2vk::VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    ps2vk::VkDescriptorSetLayoutCreateInfo dsl{};
    dsl.sType = ps2vk::VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dsl.pBindings = bindings;
    dsl.bindingCount = 9u;
    if (!m_descLayout9 && m_vk.vkCreateDescriptorSetLayout(m_device, &dsl, nullptr, &m_descLayout9) != ps2vk::VK_SUCCESS)
        return fail("scaled descriptor layout");
    dsl.bindingCount = 6u;
    if (!m_descLayout6 && m_vk.vkCreateDescriptorSetLayout(m_device, &dsl, nullptr, &m_descLayout6) != ps2vk::VK_SUCCESS)
        return fail("scaled present descriptor layout");
    if (!m_tileScaledPipeline &&
        !createComputePipeline(ps2vk_shaders::kGsTileRasterScaledSpv, std::size(ps2vk_shaders::kGsTileRasterScaledSpv),
                               2u * sizeof(uint32_t), m_descLayout9, m_tileScaledLayout, m_tileScaledPipeline))
        return fail("scaled raster pipeline");
    if (!m_tileSamplePipeline &&
        !createComputePipeline(ps2vk_shaders::kGsTileRasterSampleSpv, std::size(ps2vk_shaders::kGsTileRasterSampleSpv),
                               2u * sizeof(uint32_t), m_descLayout9, m_tileSampleLayout, m_tileSamplePipeline))
        return fail("sample raster pipeline");
    if (!m_presentScaledPipeline &&
        !createComputePipeline(ps2vk_shaders::kGsPresentScaledSpv, std::size(ps2vk_shaders::kGsPresentScaledSpv),
                               sizeof(PresentPush), m_descLayout6, m_presentScaledLayout, m_presentScaledPipeline))
        return fail("scaled present pipeline");
    if (!m_expandPipeline &&
        !createComputePipeline(ps2vk_shaders::kGsScaleExpandSpv, std::size(ps2vk_shaders::kGsScaleExpandSpv),
                               3u * sizeof(uint32_t), m_descLayout3, m_expandLayout, m_expandPipeline))
        return fail("scale expand pipeline");

    // Per slot: scaled tile set (9) + expand set (3); plus the scaled present set (6).
    const ps2vk::VkDescriptorPoolSize poolSize{ps2vk::VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2u * (9u + 3u) + 6u};
    ps2vk::VkDescriptorPoolCreateInfo poolInfo{};
    poolInfo.sType = ps2vk::VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    poolInfo.maxSets = 5u;
    poolInfo.poolSizeCount = 1u;
    poolInfo.pPoolSizes = &poolSize;
    ps2vk::VkDescriptorPool pool = nullptr;
    if (m_vk.vkCreateDescriptorPool(m_device, &poolInfo, nullptr, &pool) != ps2vk::VK_SUCCESS)
        return fail("scaled descriptor pool");
    const ps2vk::VkDescriptorSetLayout layouts[5] = {m_descLayout9, m_descLayout3, m_descLayout9, m_descLayout3, m_descLayout6};
    ps2vk::VkDescriptorSet sets[5]{};
    ps2vk::VkDescriptorSetAllocateInfo allocInfo{};
    allocInfo.sType = ps2vk::VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    allocInfo.descriptorPool = pool;
    allocInfo.descriptorSetCount = 5u;
    allocInfo.pSetLayouts = layouts;
    if (m_vk.vkAllocateDescriptorSets(m_device, &allocInfo, sets) != ps2vk::VK_SUCCESS)
    {
        m_vk.vkDestroyDescriptorPool(m_device, pool, nullptr);
        return fail("scaled descriptor sets");
    }
    m_scaleDescPool = pool;
    m_cur.tileScaledDescSet = sets[0];
    m_cur.expandDescSet = sets[1];
    m_spare.tileScaledDescSet = sets[2];
    m_spare.expandDescSet = sets[3];
    m_presentScaledDescSet = sets[4];
    return true;
}

void GSVulkanBackend::updateScaledSlotSetsUnlocked(FrameSlot &slot) const
{
    const ps2vk::VkDescriptorBufferInfo tileInfos[9] = {
        {m_vramGpu.buffer, 0u, m_vramGpu.size},
        {m_clutGpu.buffer, 0u, m_clutGpu.size},
        {slot.uploadStaging.buffer, 0u, slot.uploadStaging.size},
        {slot.spriteBuf.buffer, 0u, slot.spriteBuf.size},
        {slot.triangleBuf.buffer, 0u, slot.triangleBuf.size},
        {slot.tileHeaderBuf.buffer, 0u, slot.tileHeaderBuf.size},
        {slot.tileIndexBuf.buffer, 0u, slot.tileIndexBuf.size},
        {m_scaleTable.buffer, 0u, m_scaleTable.size},
        {m_scalePool.buffer, 0u, m_scalePool.size},
    };
    const ps2vk::VkDescriptorBufferInfo expandInfos[3] = {
        {m_vramGpu.buffer, 0u, m_vramGpu.size},
        {m_scaleTable.buffer, 0u, m_scaleTable.size},
        {m_scalePool.buffer, 0u, m_scalePool.size},
    };
    writeDescriptorSet(m_vk, m_device, slot.tileScaledDescSet, tileInfos, 9u);
    writeDescriptorSet(m_vk, m_device, slot.expandDescSet, expandInfos, 3u);
    slot.scaleGen = m_scaleGen;
}

// One-shot fill on m_cur, synchronous like submitBufferCopyUnlocked (callers have drained the recorded stream).
void GSVulkanBackend::submitFillUnlocked(ps2vk::VkBuffer buffer, ps2vk::VkDeviceSize offset, ps2vk::VkDeviceSize size,
                                         uint32_t value) const
{
    waitPresentHoldUnlocked();
    if (!beginCmdUnlocked(m_cur.cmdBuf))
        return;
    m_vk.vkCmdFillBuffer(m_cur.cmdBuf, buffer, offset, size, value);
    if (m_vk.vkEndCommandBuffer(m_cur.cmdBuf) != ps2vk::VK_SUCCESS)
        return;
    ps2vk::VkSubmitInfo submitInfo{};
    submitInfo.sType = ps2vk::VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submitInfo.commandBufferCount = 1u;
    submitInfo.pCommandBuffers = &m_cur.cmdBuf;
    if (StatWait w{2}; m_vk.vkQueueSubmit(m_queue, 1u, &submitInfo, m_cur.fence) == ps2vk::VK_SUCCESS &&
        m_vk.vkWaitForFences(m_device, 1u, &m_cur.fence, ps2vk::VK_TRUE, UINT64_MAX) == ps2vk::VK_SUCCESS)
        m_vk.vkResetFences(m_device, 1u, &m_cur.fence);
}

bool GSVulkanBackend::createScaleResourcesUnlocked(uint32_t scale)
{
    const uint64_t slotBytes = kPageBytes * scale * scale;
    m_scaleMaxSlots = static_cast<uint32_t>(std::min<uint64_t>(kScalePageCount, m_maxStorageBufferRange / slotBytes));
    if (m_scaleMaxSlots == 0u)
        std::cerr << "[gs:scale] maxStorageBufferRange " << m_maxStorageBufferRange << " holds no " << scale << "x page" << std::endl;
    if (m_scaleMaxSlots == 0u || !ensureScalePipelinesUnlocked())
        return false;
    const uint32_t slots = std::min(kInitialScaleSlots, m_scaleMaxSlots);
    if (!createBuffer(m_scaleTable, kScalePageCount * 4u,
                      ps2vk::VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | ps2vk::VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                      ps2vk::VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) ||
        !createBuffer(m_scalePool, slotBytes * slots,
                      ps2vk::VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | ps2vk::VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                          ps2vk::VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                      ps2vk::VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
    {
        std::cerr << "[gs:scale] page table or " << (slotBytes * slots) / (1024u * 1024u) << " MB pool allocation failed" << std::endl;
        return false;
    }
    submitFillUnlocked(m_scaleTable.buffer, 0u, m_scaleTable.size, kNoScaleSlot);
    m_scalePoolSlots = slots;
    ++m_scaleGen;
    updateScaledSlotSetsUnlocked(m_cur);
    updateScaledSlotSetsUnlocked(m_spare);
    return true;
}

// Caller has drained the GPU (or the device is idle).
void GSVulkanBackend::releaseScaleResourcesUnlocked()
{
    m_hwRaster.reset(); // its images are sized by the scale
    m_uiRaster.reset();
    resetUiTargetsUnlocked();
    if (m_presentImagePipeline)
        m_vk.vkDestroyPipeline(m_device, m_presentImagePipeline, nullptr);
    if (m_presentImageLayout)
        m_vk.vkDestroyPipelineLayout(m_device, m_presentImageLayout, nullptr);
    m_presentImagePipeline = nullptr;
    m_presentImageLayout = nullptr;
    m_presentImageTried = false;
    if (m_depthResolveImagePipeline)
        m_vk.vkDestroyPipeline(m_device, m_depthResolveImagePipeline, nullptr);
    if (m_depthResolveImageLayout)
        m_vk.vkDestroyPipelineLayout(m_device, m_depthResolveImageLayout, nullptr);
    m_depthResolveImagePipeline = nullptr;
    m_depthResolveImageLayout = nullptr;
    m_depthImageTried = false;
    hwResetTargetsUnlocked();
    for (GpuBuffer &b : m_scaleGarbage)
        destroyBuffer(b);
    m_scaleGarbage.clear();
    destroyBuffer(m_scalePool);
    destroyBuffer(m_scaleTable);
    destroyBuffer(m_scaleCpuCopy);
    destroyBuffer(m_presentImagePages);
    // The host may still be copying the last scaled frame; the outputs go after the next present (presentImpl).
    for (GpuBuffer *b : {&m_presentScaled, &m_presentScaledReadback, &m_presentUi, &m_presentDepth, &m_depthImagePages})
        if (b->buffer)
            m_presentGarbage.push_back(*b);
    for (gshw::PresentImage &img : m_presentImgs)
    {
        if (img.image)
            m_presentImgGarbage.push_back(img);
        img = {};
    }
    m_presentScaled = {};
    m_presentScaledReadback = {};
    m_presentUi = {};
    m_presentDepth = {};
    m_depthImagePages = {};
    m_depthBoundScaledBuf = nullptr;
    m_depthBoundPagesBuf = nullptr;
    m_depthScaledSetGen = 0xFFFFFFFFu;
    invalidateDepthSnapsUnlocked(false);
    m_zSnapCmds.clear();
    m_zOwners.clear();
    m_lastFbpStateKey = UINT32_MAX;
    m_lastFbpStatePtr = nullptr;
    m_lastZOwnerKey = UINT32_MAX;
    m_lastZOwnerPtr = nullptr;
    m_scalePages.fill(ScalePage{});
    m_batchScaleExpand.fill(0ull);
    m_dirty1x.fill(0ull); // the caller reduced them (SetRenderScale)
    m_dirty1xBlocks.fill(0u);
    m_scaleSlotsUsed = 0u;
    m_scalePoolSlots = 0u;
    m_scaleMaxSlots = 0u;
    m_scaleLoggedSlots = 0u;
    m_scalePoolCapped = false;
    m_scaleFillAllPending = false;
    ++m_scaleGen;
}

// Grows the pool to hold every slot handed out so far, copying the old planes at the start of cb (the leading
// barrier of beginCmdUnlocked orders the copy after all earlier work). The old pool is freed once cb is done.
void GSVulkanBackend::growScalePoolUnlocked(ps2vk::VkCommandBuffer cb) const
{
    if (m_scaleSlotsUsed <= m_scalePoolSlots || m_scalePoolCapped)
        return;
    auto *self = const_cast<GSVulkanBackend *>(this);
    const uint32_t scale = m_scale.load(std::memory_order_relaxed);
    const uint64_t slotBytes = kPageBytes * scale * scale;
    uint32_t slots = std::max(m_scalePoolSlots, 1u);
    while (slots < m_scaleSlotsUsed)
        slots *= 2u;
    slots = std::min(slots, m_scaleMaxSlots);
    GpuBuffer grown{};
    if (!self->createBuffer(grown, slotBytes * slots,
                            ps2vk::VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | ps2vk::VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                ps2vk::VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                            ps2vk::VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
    {
        self->destroyBuffer(grown);
        // Out of memory: slots past the pool stay stale (their Expand is skipped and Present reads 1x).
        m_scalePoolCapped = true;
        std::cerr << "[gs:scale] pool growth to " << slots << " pages failed; staying at " << m_scalePoolSlots
                  << " pages, the rest present at 1x" << std::endl;
        return;
    }
    const ps2vk::VkBufferCopy copy{0u, 0u, m_scalePool.size};
    m_vk.vkCmdCopyBuffer(cb, m_scalePool.buffer, grown.buffer, 1u, &copy);
    ps2vk::VkMemoryBarrier barrier{};
    barrier.sType = ps2vk::VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = ps2vk::VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = ps2vk::VK_ACCESS_SHADER_READ_BIT | ps2vk::VK_ACCESS_SHADER_WRITE_BIT;
    m_vk.vkCmdPipelineBarrier(cb, ps2vk::VK_PIPELINE_STAGE_TRANSFER_BIT, ps2vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                              0u, 1u, &barrier, 0u, nullptr, 0u, nullptr);
    m_scaleGarbage.push_back(m_scalePool);
    m_scaleGarbageSerial = m_submitSerial + 1u; // the submission being recorded
    m_scalePool = grown;
    m_scalePoolSlots = slots;
    ++m_scaleGen;
}

void GSVulkanBackend::noteScaledTargetUnlocked(uint32_t firstPage, uint32_t lastPage, uint32_t key) const
{
    lastPage = std::min(lastPage, kScalePageCount - 1u);
    for (uint32_t page = firstPage; page <= lastPage; ++page)
    {
        ScalePage &sp = m_scalePages[page];
        if (sp.valid && sp.key == key)
            continue;
        sp.pendingKey = key; // reinterpretation (invariant 5): a new psm/fbw/color-Z use rebuilds the plane
        // Ficha imagem-autoridade passo 4: a raster batch's page without a plane needs none to draw: its image loads
        // the 1x words (the page table has no slot there) and a store makes the plane (hwEnsurePlanesUnlocked).
        if (!sp.valid && m_batchHw == 1 && noPass1xUnlocked())
            continue;
        m_batchScaleExpand[page >> 6u] |= 1ull << (page & 63u);
    }
}

// Pushes one Expand per noted page (all behind one barrier); true when any was pushed.
bool GSVulkanBackend::pushScaleExpandsUnlocked() const
{
    if (noPass1xUnlocked()) // a reinterpreted page is rebuilt from its 1x words: they catch up with its plane first
        reduceUnlocked(m_batchScaleExpand, kRExpand);
    bool pushed = false;
    PageMask expandedPages{}, held{};
    for (uint32_t w = 0u; w < m_batchScaleExpand.size(); ++w)
    {
        uint64_t bits = m_batchScaleExpand[w];
        while (bits)
        {
            const uint32_t page = w * 64u + static_cast<uint32_t>(std::countr_zero(bits));
            bits &= bits - 1ull;
            ScalePage &sp = m_scalePages[page];
            if (!sp.valid && hwHeldUnlocked(page))
            {
                held[page >> 6u] |= 1ull << (page & 63u); // an image's raster page: stored below, not rebuilt from 1x
                continue;
            }
            if (!scaleSlotUnlocked(sp))
                continue; // no room: this page keeps presenting from 1x
            expandedPages[page >> 6u] |= 1ull << (page & 63u);
            PendingCmd cmd{};
            cmd.kind = CmdKind::ScaleExpand;
            cmd.barrierBefore = !pushed;
            cmd.firstTile = page;
            cmd.tileCount = sp.slot;
            m_cmds.push_back(cmd);
            sp.key = sp.pendingKey;
            sp.valid = true;
            pushed = true;
        }
    }
    m_batchScaleExpand.fill(0ull);
    mergeMasks(m_cmdWritePages, expandedPages);
    if (m_hwRaster)
        hwPlanesChangedUnlocked(expandedPages, -1, 1); // rebuilt from 1x: mode B drops their subsamples the same way
    if (m_hwRaster && hwStoreUnlocked(held, -1, -1, 0)) // their plane made from the image (hwEnsurePlanesUnlocked)
        pushed = true;
    if (pushed)
    {
        m_gpuWritePages.fill(0ull);
        m_gpuReadPages.fill(0ull);
        m_gpuClutDirty = false;
    }
    return pushed;
}

bool GSVulkanBackend::scaleSlotUnlocked(ScalePage &sp) const
{
    if (sp.slot != kNoScaleSlot)
        return true;
    if (m_scaleSlotsUsed >= m_scaleMaxSlots)
        return false;
    sp.slot = m_scaleSlotsUsed++;
    if (m_scaleSlotsUsed >= m_scaleLoggedSlots + 32u || m_scaleSlotsUsed == m_scaleMaxSlots)
    {
        m_scaleLoggedSlots = m_scaleSlotsUsed;
        const uint32_t scale = m_scale.load(std::memory_order_relaxed);
        std::cout << "[gs:scale] " << scale << "x planes: " << m_scaleSlotsUsed << " pages, "
                  << (m_scaleSlotsUsed * kPageBytes * scale * scale) / (1024u * 1024u) << " MB" << std::endl;
    }
    return true;
}

// Ficha imagem-autoridade passo 4: the expand publishes the page's slot (and fills its subsamples from 1x), the store
// that follows overwrites them (an image holds whole pages). The images keep the page: no hwPlanesChangedUnlocked.
void GSVulkanBackend::hwEnsurePlanesUnlocked(const PageMask &pages) const
{
    bool first = true;
    PageMask made{};
    for (uint32_t w = 0u; w < pages.size(); ++w)
        for (uint64_t bits = pages[w]; bits; bits &= bits - 1ull)
        {
            const uint32_t page = w * 64u + static_cast<uint32_t>(std::countr_zero(bits));
            ScalePage &sp = m_scalePages[page];
            if (sp.valid || !scaleSlotUnlocked(sp))
                continue; // shortcut: a full pool loses the page's subsamples (the store writes nowhere), as mode B
            PendingCmd cmd{};
            cmd.kind = CmdKind::ScaleExpand;
            cmd.barrierBefore = first;
            cmd.firstTile = page;
            cmd.tileCount = sp.slot;
            m_cmds.push_back(cmd);
            sp.key = sp.pendingKey;
            sp.valid = true;
            first = false;
            made[w] |= 1ull << (page & 63u);
        }
    mergeMasks(m_cmdWritePages, made);
}

bool GSVulkanBackend::hwHeldUnlocked(uint32_t page) const
{
    for (const HwTarget &t : m_hwTargets)
        if (t.used && ((t.newer[page >> 6u] >> (page & 63u)) & 1ull))
            return true;
    return false;
}

// A writer outside the raster changed pages [first, last] in 1x: their planes go stale until re-expanded.
void GSVulkanBackend::invalidateScaledRangeUnlocked(uint32_t firstPage, uint32_t lastPage) const
{
    PageMask range{};
    setPageRange(range, firstPage, std::min(lastPage, kScalePageCount - 1u));
    invalidateScaledPagesUnlocked(range);
}

// The same for any set of pages: one fill per run of them (a run bridges pages already stale, never a valid one
// outside the set).
void GSVulkanBackend::invalidateScaledPagesUnlocked(const PageMask &pages) const
{
    if (m_scale.load(std::memory_order_relaxed) <= 1u)
        return;
    for (size_t w = 0; w < pages.size(); ++w) // the writer reduced them first (reduceUnlocked); a page here is lost
    {
        const uint64_t cleared = pages[w] & m_dirty1x[w];
        g_stats.reduceLostInv += g_stats.on ? static_cast<uint64_t>(std::popcount(cleared)) : 0u;
        for (uint64_t bits = cleared; bits; bits &= bits - 1ull)
            m_dirty1xBlocks[w * 64u + static_cast<uint32_t>(std::countr_zero(bits))] = 0u;
        m_dirty1x[w] &= ~pages[w];
    }
    if (m_hwRaster) // stale planes too: an image may hold a plane-less page's old 1x words
        hwPlanesChangedUnlocked(pages, -1, 2);
    bool first = true;
    auto fill = [&](uint32_t lo, uint32_t hi) {
        PendingCmd cmd{};
        cmd.kind = CmdKind::ScaleFill;
        cmd.barrierBefore = first; // ordered after earlier expands of these pages (write-after-write on the table)
        cmd.firstTile = lo;
        cmd.tileCount = hi - lo + 1u;
        m_cmds.push_back(cmd);
        first = false;
    };
    uint32_t lo = kScalePageCount, hi = 0u;
    for (uint32_t page = 0; page < kScalePageCount; ++page)
    {
        const bool in = (pages[page >> 6u] >> (page & 63u)) & 1ull;
        if (!m_scalePages[page].valid)
            continue;
        if (!in)
        {
            if (lo <= hi)
                fill(lo, hi);
            lo = kScalePageCount, hi = 0u;
            continue;
        }
        m_scalePages[page].valid = false;
        lo = std::min(lo, page);
        hi = page;
    }
    if (lo <= hi)
        fill(lo, hi);
    // The page masks stay as they are: the caller's write is still pending for presentImpl's flush check.
}

void GSVulkanBackend::markCpuVramDirtyUnlocked() const
{
    m_deferredClutCmds.clear();
    m_deferredClutReadPages.fill(0ull);
    m_hwClutSig.fill(mix64(++m_hwClutResets));
    m_cpuVramDirtyForGpu = true;
    m_dirty1x.fill(0ull); // the CPU's VRAM is the whole truth now (it synced first, or it loads a state)
    m_dirty1xBlocks.fill(0u);
    clearBatchBoxesUnlocked();
    for (HwTarget &t : m_hwTargets) // the images keep their slots; every page is reloaded
    {
        t.fresh = t.newer = t.stalePages = PageMask{};
        t.usedBlocks.fill(0u);
        t.staleBlocks.fill(0u);
        t.usedRectValid = false;
    }
    hwTexFlushUnlocked(); // any page may change
    if (m_scale.load(std::memory_order_relaxed) > 1u)
    {
        for (ScalePage &sp : m_scalePages)
            sp.valid = false;
        m_scaleFillAllPending = true;
    }
}

bool GSVulkanBackend::Pass1xAbove1x()
{
    static const bool on = [] { const char *v = std::getenv("PS2X_GS_PASS1X"); return v && *v == '1'; }();
    return on;
}

// Ficha imagem-autoridade passo 2, the reduction: the pages ahead of their 1x page get their subsample 0 (a compute
// page's is the 1x math already), so whatever reads the 1x pages next (a texture, a CLUT load, a copy, a readback, the
// 1x present) sees what was drawn. Passo 4: the planes' subsample 0 first, then the pages an image holds newer straight
// from the image (kSync1x); the image stays newer, so its 64 subsamples are not stored to the planes for a 1x read.
void GSVulkanBackend::reduceUnlocked(const PageMask &pages, int why) const
{
    PageMask p{};
    bool any = false;
    for (size_t w = 0; w < p.size(); ++w)
    {
        p[w] = pages[w] & m_dirty1x[w];
        for (uint64_t bits = p[w]; bits; bits &= bits - 1ull)
            m_dirty1xBlocks[w * 64u + static_cast<uint32_t>(std::countr_zero(bits))] = 0u;
        m_dirty1x[w] &= ~pages[w];
        any = any || p[w] != 0ull;
    }
    if (!any)
        return;
    PageMask held{}; // pages some image holds newer than the planes (images hold whole pages: hwRectsUnlocked)
    for (int i = 0; m_hwRaster && i < static_cast<int>(m_hwTargets.size()); ++i)
        if (m_hwTargets[i].used)
            for (size_t w = 0; w < held.size(); ++w)
                held[w] |= m_hwTargets[i].newer[w] & p[w];
    const uint32_t first = static_cast<uint32_t>(m_reduceCopies.size());
    for (uint32_t w = 0; w < p.size(); ++w)
        for (uint64_t bits = p[w]; bits; bits &= bits - 1ull)
        {
            const uint32_t page = w * 64u + static_cast<uint32_t>(std::countr_zero(bits));
            const ScalePage &sp = m_scalePages[page];
            if ((held[w] >> (page & 63u)) & 1ull)
                continue; // the image's store below covers the whole page
            if (sp.valid && sp.slot != kNoScaleSlot)
                m_reduceCopies.push_back(page | (sp.slot << 16u));
            else
                g_stats.reduceLost += g_stats.on; // dirty implies a valid plane or a newer image: a missed reduction
        }
    const uint32_t reduceCount = static_cast<uint32_t>(m_reduceCopies.size()) - first;
    if (reduceCount != 0u)
    {
        PendingCmd cmd{};
        cmd.kind = CmdKind::Reduce;
        cmd.firstTile = first;
        cmd.tileCount = reduceCount;
        m_cmds.push_back(cmd);
    }
    const uint32_t firstSync = static_cast<uint32_t>(m_hwSyncs.size());
    const uint64_t syncBefore = g_stats.hwSync;
    for (int i = 0; m_hwRaster && i < static_cast<int>(m_hwTargets.size()); ++i)
    {
        PageMask m{};
        bool hit = false;
        for (size_t w = 0; w < m.size(); ++w)
        {
            m[w] = m_hwTargets[i].used ? m_hwTargets[i].newer[w] & p[w] : 0ull;
            hit = hit || m[w] != 0ull;
        }
        if (hit)
            hwRectsUnlocked(i, m);
    }
    const uint64_t ss = uint64_t(m_scale.load(std::memory_order_relaxed)) * m_scale.load(std::memory_order_relaxed);
    g_stats.hwSync = syncBefore + (g_stats.hwSync - syncBefore) / ss; // kSync1x writes one sample per 1x pixel
    const uint32_t n = static_cast<uint32_t>(m_hwSyncs.size()) - firstSync;
    if (n != 0u)
    {
        for (uint32_t i = firstSync; i < firstSync + n; ++i)
            m_hwSyncs[i].flags |= gshw::kSync1x;
        PendingCmd st{};
        st.kind = CmdKind::HwStore;
        st.firstTile = firstSync;
        st.tileCount = n;
        m_cmds.push_back(st);
    }
    mergeMasks(m_cmdWritePages, p);
    // Reduce and HwStore both emit full barriers on both sides; only clear tracking when one was queued.
    if (reduceCount != 0u || n != 0u)
    {
        m_gpuWritePages.fill(0ull);
        m_gpuReadPages.fill(0ull);
        m_gpuClutDirty = false;
    }
    if (g_stats.on)
    {
        ++g_stats.reduceCmds;
        for (uint64_t w : p)
            g_stats.reducePages[why] += static_cast<uint64_t>(std::popcount(w));
    }
}

void GSVulkanBackend::reduceAllUnlocked(int why) const
{
    PageMask all;
    all.fill(~0ull);
    reduceUnlocked(all, why);
}

bool GSVulkanBackend::HardwareRasterAvailable() const
{
#if PS2X_GS_HW
    return m_hwCapable;
#else
    return false;
#endif
}

void GSVulkanBackend::SetRenderScale(uint32_t scale, GSScaleMode mode)
{
    scale = std::clamp(scale, 1u, 8u);
    std::lock_guard<std::mutex> presentLock(m_presentMutex);
    std::lock_guard<std::mutex> lock(m_mutex);
    ps2x::prof::Scope profLock(ps2x::prof::PhaseGsLocked);
    if (!m_device)
        return;
    // The scaled output of a 640x512 display must fit one image on the host.
    while (scale > 1u && (640u * scale > m_maxImageDim2D || 512u * scale > m_maxImageDim2D))
        --scale;
    const bool sample = scale > 1u && mode != GSScaleMode::Replicate;
#if PS2X_GS_HW
    const bool hw = sample && mode == GSScaleMode::Hardware && m_hwCapable;
    if (sample && mode == GSScaleMode::Hardware && !m_hwCapable)
        std::cerr << "[gs:scale] the device has no dual-source blend or graphics queue; hardware mode runs as B" << std::endl;
#else
    const bool hw = false;
#endif
    if (scale == m_scale.load(std::memory_order_relaxed) && sample == m_sampleMode && hw == (m_hwRaster != nullptr))
        return;

    // Drain: everything recorded lands with the current planes, then they are dropped (without the 1x pass, the 1x
    // pages catch up with them first).
    if (noPass1xUnlocked())
    {
        flushPartialContiguousTransferUnlocked();
        materializeDeferredUploadsUnlocked(0u, 511u, true);
        closeTileBatchUnlocked();
        reduceAllUnlocked(kRScale);
    }
    submitPendingUnlocked(false, true);
    waitForInFlightUnlocked();
    releaseScaleResourcesUnlocked();
    m_scale.store(scale, std::memory_order_relaxed);
    m_sampleMode = sample;
    if (scale > 1u)
    {
        if (!createScaleResourcesUnlocked(scale))
        {
            std::cerr << "[gs:scale] could not set up " << scale << "x planes; staying at 1x" << std::endl;
            releaseScaleResourcesUnlocked();
            m_scale.store(1u, std::memory_order_relaxed);
            m_sampleMode = false;
            return;
        }
#if PS2X_GS_HW
        if (hw)
        {
            std::string why;
            m_hwRaster = gshw::Raster::Create(reinterpret_cast<void *>(m_vk.vkGetInstanceProcAddr), m_instance,
                                              m_physicalDevice, m_device, scale, kHwImageW, kHwImageH, why,
                                              m_anisotropyCapable, m_bcCapable, m_extDynState1, m_extDynState3,
                                              static_cast<uint32_t>(m_texFilter), m_texAnisotropy);
            if (!m_hwRaster)
                std::cerr << "[gs:scale] hardware raster: " << why << "; running as B" << std::endl;
            else
                m_hwRaster->setTextureFilter(static_cast<uint32_t>(m_texFilter), m_texAnisotropy);
            if (m_hdMgr)
                m_hdMgr->resetResident();
            hdClearUploadRectsUnlocked();
            if (m_hwRaster && m_hdMgr && m_hdMgr->active() && m_vram)
            {
                GSMem::InitLookupTables();
                m_hdShadowVram.resize(kVramBytes);
                std::memcpy(m_hdShadowVram.data(), m_vram, kVramBytes);
                readClutUnlocked(m_hdShadowClut.data());
                hdClearAllGpuWrittenUnlocked();
                hdResetShadowCacheUnlocked();
            }
            else if (!m_hwRaster)
            {
                std::vector<uint8_t>().swap(m_hdShadowVram);
                hdClearAllGpuWrittenUnlocked();
                hdResetShadowCacheUnlocked();
            }
            hwResetTargetsUnlocked(); // a new atlas: the texture cache starts empty
        }
#endif
        // Every page starts stale; the raster expands the ones it draws to.
        std::cout << "[gs:scale] render scale " << scale << "x (mode "
                  << (m_hwRaster ? "C, hybrid" : sample ? "B, sample" : "A, replicate") << "), up to "
                  << m_scaleMaxSlots << " pages" << std::endl;
    }
    else
    {
#if PS2X_GS_HW
        std::vector<uint8_t>().swap(m_hdShadowVram);
        hdClearUploadRectsUnlocked();
        hdClearAllGpuWrittenUnlocked();
        hdResetShadowCacheUnlocked();
#endif
        std::cout << "[gs:scale] render scale 1x" << std::endl;
    }
}

void gshw::clearRedrawSubRect(bool isTriangle, void *gpuDraw)
{
    if (!gpuDraw)
        return;
    if (isTriangle)
    {
        reinterpret_cast<GSVulkanBackend::GpuTriangleDraw *>(gpuDraw)->hdSubRect = 0u;
        return;
    }
    auto *spr = reinterpret_cast<GSVulkanBackend::GpuSpriteDraw *>(gpuDraw);
    spr->stagingTexOff = 0u;
    spr->stagingTexRect = 0u;
    spr->depthInfo &= 0x001FFFFFu;
}

void GSVulkanBackend::SetTextureFilter(GSTexFilter filter, uint32_t anisotropy)
{
    std::lock_guard<std::mutex> lock(m_mutex);
    const uint32_t clampedAniso = gsClampAnisotropy(static_cast<int>(anisotropy));
    if (filter == m_texFilter && clampedAniso == m_texAnisotropy)
        return;
    if (m_device && filter != m_texFilter &&
        (!m_cmds.empty() || !m_batchDraws.empty() || !m_deferredUploads.empty() || m_activeTransferContiguous))
    {
        submitPendingUnlocked(false, false);
    }
    m_texFilter = filter;
    m_texAnisotropy = clampedAniso;
#if PS2X_GS_HW
    if (m_hwRaster)
        m_hwRaster->setTextureFilter(static_cast<uint32_t>(m_texFilter), m_texAnisotropy);
    if (m_uiRaster)
        m_uiRaster->setTextureFilter(static_cast<uint32_t>(m_texFilter), m_texAnisotropy);
#endif
}

void GSVulkanBackend::SetHdTextures(bool enabled, const std::string &packDir, const std::string &gameId)
{
    std::lock_guard<std::mutex> presentLock(m_presentMutex);
    std::lock_guard<std::mutex> lock(m_mutex);
#if PS2X_GS_HW
    if (enabled && m_hdEnabled && m_hdMgr && m_hdMgr->isSameLoadedPack(packDir, gameId))
    {
        m_hdPackDir = ps2gs::GsHdTextureManager::resolvePackDir(packDir, gameId).string();
        if (!gameId.empty())
            m_hdGameId = gameId;
        return;
    }
#endif
    m_hdEnabled = enabled;
    m_hdPackDir = packDir;
    m_hdGameId = gameId;
#if PS2X_GS_HW
    if (m_device)
    {
        if (!m_cmds.empty() || !m_batchDraws.empty() || !m_deferredUploads.empty() || m_activeTransferContiguous)
            submitPendingUnlocked(false, true);
        waitForInFlightUnlocked();
    }
    if (!m_hdMgr)
        m_hdMgr = std::make_unique<ps2gs::GsHdTextureManager>();
    const bool active = m_hdMgr->configure(enabled, packDir, gameId);
    m_hdEnabled = active;
    if (active)
        m_hdPackDir = ps2gs::GsHdTextureManager::resolvePackDir(packDir, gameId).string();
    if (active && m_hwRaster && m_scale.load(std::memory_order_relaxed) > 1u)
    {
        GSMem::InitLookupTables();
        m_hdShadowVram.resize(kVramBytes);
        if (m_device && m_vram)
        {
            syncGpuToCpuUnlocked();
            waitForInFlightUnlocked();
            std::memcpy(m_hdShadowVram.data(), m_vram, kVramBytes);
            readClutUnlocked(m_hdShadowClut.data());
        }
        else if (m_vram)
        {
            std::memcpy(m_hdShadowVram.data(), m_vram, kVramBytes);
            m_hdShadowClut.fill(0u);
        }
        hdClearUploadRectsUnlocked();
        hdClearAllGpuWrittenUnlocked();
        hdResetShadowCacheUnlocked();
    }
    else
    {
        std::vector<uint8_t>().swap(m_hdShadowVram);
        m_hdShadowClut.fill(0u);
        hdClearUploadRectsUnlocked();
        hdClearAllGpuWrittenUnlocked();
        hdResetShadowCacheUnlocked();
    }
    if (m_hwRaster)
    {
        m_hwRaster->resetHdCache();
        hwTexFlushUnlocked();
    }
#else
    m_hdEnabled = false;
#endif
}

size_t GSVulkanBackend::HdTextureCount() const
{
    std::lock_guard<std::mutex> lock(m_mutex);
#if PS2X_GS_HW
    return m_hdMgr ? m_hdMgr->entryCount() : 0u;
#else
    return 0u;
#endif
}

void GSVulkanBackend::SetPromptVariant(const std::string &variant)
{
    std::lock_guard<std::mutex> lock(m_mutex);
#if PS2X_GS_HW
    if (!m_hdMgr)
        m_hdMgr = std::make_unique<ps2gs::GsHdTextureManager>();
    std::vector<uint64_t> invalidated;
    if (!m_hdMgr->setPromptVariant(variant, &invalidated) || invalidated.empty())
        return;
    std::unordered_set<uint64_t> invSet(invalidated.begin(), invalidated.end());
    for (auto it = m_hwTexCache.begin(); it != m_hwTexCache.end();)
    {
        if (it->second.canonicalKey != 0u && invSet.find(it->second.canonicalKey) != invSet.end())
            it = m_hwTexCache.erase(it);
        else
            ++it;
    }
    m_hwTexSeen.clear();
    m_hwTexLastValid = false;
#else
    (void)variant;
#endif
}

bool GSVulkanBackend::uploadRectTrackingUnlocked() const
{
#if PS2X_GS_HW
    return m_hwRaster != nullptr && m_scale.load(std::memory_order_relaxed) > 1u;
#else
    return false;
#endif
}

bool GSVulkanBackend::hdActiveUnlocked() const
{
#if PS2X_GS_HW
    return m_hwRaster != nullptr && m_scale.load(std::memory_order_relaxed) > 1u &&
           m_hdMgr && m_hdMgr->active() && m_hdShadowVram.size() == kVramBytes;
#else
    return false;
#endif
}

void GSVulkanBackend::hdRecordUploadRectUnlocked(uint32_t dbp, uint8_t dpsm, uint32_t bw,
                                                 uint32_t dsax, uint32_t dsay, uint32_t rrw, uint32_t rrh,
                                                 uint32_t firstPage, uint32_t lastPage) const
{
    if (!uploadRectTrackingUnlocked() || rrw == 0u || rrh == 0u || dsax + rrw > 1024u || dsay + rrh > 1024u)
        return;
    auto &vec = m_hdUploadRects[dbp];
    const uint32_t rx1 = dsax + rrw;
    const uint32_t ry1 = dsay + rrh;
    for (auto it = vec.begin(); it != vec.end();)
    {
        const uint32_t ex1 = static_cast<uint32_t>(it->dsax) + it->w;
        const uint32_t ey1 = static_cast<uint32_t>(it->dsay) + it->h;
        if (dsax < ex1 && it->dsax < rx1 && dsay < ey1 && it->dsay < ry1)
            it = vec.erase(it);
        else
            ++it;
    }
    // shortcut: keep up to 32 disjoint sub-rects per tbp0; raise if a tiled atlas exceeds 32.
    if (vec.size() >= 32u)
        vec.erase(vec.begin());
    HdUploadRect rec{static_cast<uint16_t>(dsax), static_cast<uint16_t>(dsay),
                     static_cast<uint16_t>(rrw), static_cast<uint16_t>(rrh),
                     static_cast<uint16_t>(firstPage), static_cast<uint16_t>(lastPage),
                     static_cast<uint16_t>(std::max<uint32_t>(bw, 1u)), dpsm, {}};
    collectBlockRectPages(dpsm, dbp, std::max<uint32_t>(bw, 1u),
                          static_cast<int32_t>(dsax), static_cast<int32_t>(dsay),
                          static_cast<int32_t>(dsax + rrw) - 1, static_cast<int32_t>(dsay + rrh) - 1,
                          rec.pageBlocks);
    vec.push_back(std::move(rec));
    ++m_hdUploadRectsGen;
}

void GSVulkanBackend::hdInvalidateUploadRectsRangeUnlocked(uint32_t firstPage, uint32_t lastPage) const
{
    if (lastPage < firstPage)
        return;
    bool removedAny = false;
    for (auto it = m_hdUploadRects.begin(); it != m_hdUploadRects.end();)
    {
        auto &vec = it->second;
        for (auto rit = vec.begin(); rit != vec.end();)
        {
            if (!(rit->lastPage < firstPage || rit->firstPage > lastPage))
            {
                rit = vec.erase(rit);
                removedAny = true;
            }
            else
                ++rit;
        }
        it = vec.empty() ? m_hdUploadRects.erase(it) : std::next(it);
    }
    if (removedAny)
        ++m_hdUploadRectsGen;
    for (auto *m : {&m_hdRmwFallback, &m_hdLastMatchedByTbp})
    {
        for (auto it = m->begin(); it != m->end();)
            it = !(it->second.lastPage < firstPage || it->second.firstPage > lastPage) ? m->erase(it) : std::next(it);
    }
}

void GSVulkanBackend::hdInvalidateUploadRectsUnlocked(const PageMask &pages, const BlockMask *blocks) const
{
    bool removedAny = false;
    for (auto it = m_hdUploadRects.begin(); it != m_hdUploadRects.end();)
    {
        auto &vec = it->second;
        for (auto rit = vec.begin(); rit != vec.end();)
        {
            bool hit = maskOverlapsRange(pages, rit->firstPage, rit->lastPage);
            if (hit && blocks)
            {
                if (!rit->pageBlocks.empty())
                {
                    hit = false;
                    for (const auto &[pg, bm] : rit->pageBlocks)
                    {
                        if (((pages[pg >> 6u] >> (pg & 63u)) & 1ull) != 0ull && ((*blocks)[pg] & bm) != 0u)
                        {
                            hit = true;
                            break;
                        }
                    }
                }
                else
                {
                    (void)filterPagesByBlockRect(pages, *blocks, rit->psm, it->first,
                                                 std::max<uint16_t>(rit->bw, 1u),
                                                 static_cast<int32_t>(rit->dsax), static_cast<int32_t>(rit->dsay),
                                                 static_cast<int32_t>(rit->dsax + rit->w) - 1,
                                                 static_cast<int32_t>(rit->dsay + rit->h) - 1, hit);
                }
            }
            if (hit)
            {
                rit = vec.erase(rit);
                removedAny = true;
            }
            else
                ++rit;
        }
        it = vec.empty() ? m_hdUploadRects.erase(it) : std::next(it);
    }
    if (removedAny)
        ++m_hdUploadRectsGen;
}

void GSVulkanBackend::hdInvalidatePatchCacheUnlocked(const PageMask &pages, const BlockMask *blocks) const
{
    for (auto *m : {&m_hdRmwFallback, &m_hdLastMatchedByTbp})
    {
        for (auto it = m->begin(); it != m->end();)
        {
            bool hit = maskOverlapsRange(pages, it->second.firstPage, it->second.lastPage);
            if (hit && blocks && it->second.origW > 0u && it->second.origH > 0u)
            {
                if (!it->second.pageBlocks.empty())
                {
                    hit = false;
                    for (const auto &[pg, bm] : it->second.pageBlocks)
                    {
                        if (((pages[pg >> 6u] >> (pg & 63u)) & 1ull) != 0ull && ((*blocks)[pg] & bm) != 0u)
                        {
                            hit = true;
                            break;
                        }
                    }
                }
                else
                {
                    (void)filterPagesByBlockRect(pages, *blocks, it->second.psm, it->first,
                                                 std::max<uint32_t>(it->second.tbw, 1u), 0, 0,
                                                 static_cast<int32_t>(it->second.origW) - 1,
                                                 static_cast<int32_t>(it->second.origH) - 1, hit);
                }
            }
            it = hit ? m->erase(it) : std::next(it);
        }
    }
}

bool GSVulkanBackend::shadowMirrorActiveUnlocked() const
{
    return (hdActiveUnlocked() || !m_drawTagHashes.empty()) && m_hdShadowVram.size() == kVramBytes;
}

void GSVulkanBackend::hdClearGpuWrittenRangeUnlocked(uint32_t firstPage, uint32_t lastPage) const
{
    for (uint32_t p = firstPage; p <= lastPage; ++p)
    {
        const uint32_t page = p & 511u;
        const uint64_t pbit = 1ull << (page & 63u);
        m_hdGpuWrittenPages[page >> 6u] &= ~pbit;
        m_hdGpuWrittenBlocks[page] = 0u;
        m_drawTagGpuWrittenPages[page >> 6u] &= ~pbit;
    }
}

void GSVulkanBackend::hdMarkGpuWrittenBlocksUnlocked(const PageMask &pages, const BlockMask *blocks) const
{
    for (uint32_t w = 0u; w < pages.size(); ++w)
    {
        for (uint64_t bits = pages[w]; bits; bits &= bits - 1ull)
        {
            const uint32_t page = w * 64u + static_cast<uint32_t>(std::countr_zero(bits));
            const uint32_t blkMask = blocks ? (*blocks)[page] : 0xFFFFFFFFu;
            if (blkMask != 0u)
            {
                m_hdGpuWrittenBlocks[page] |= blkMask;
                m_hdGpuWrittenPages[w] |= 1ull << (page & 63u);
            }
        }
    }
}

void GSVulkanBackend::hdClearGpuWrittenBlocksUnlocked(const BlockMask &clearBlocks) const
{
    for (uint32_t w = 0u; w < m_hdGpuWrittenPages.size(); ++w)
    {
        for (uint64_t bits = m_hdGpuWrittenPages[w]; bits; bits &= bits - 1ull)
        {
            const uint32_t page = w * 64u + static_cast<uint32_t>(std::countr_zero(bits));
            m_hdGpuWrittenBlocks[page] &= ~clearBlocks[page];
            if (m_hdGpuWrittenBlocks[page] == 0u)
                m_hdGpuWrittenPages[w] &= ~(1ull << (page & 63u));
        }
    }
}

void GSVulkanBackend::hdClearAllGpuWrittenUnlocked() const
{
    m_hdGpuWrittenPages.fill(0ull);
    m_hdGpuWrittenBlocks.fill(0u);
    m_hdGpuWrittenClutMask = 0u;
}

size_t GSVulkanBackend::HdKeyCacheKeyHash::operator()(const HdKeyCacheKey &k) const noexcept
{
    uint64_t h = mix64(static_cast<uint64_t>(k.tbp0) | (static_cast<uint64_t>(k.tbw) << 16u) |
                       (static_cast<uint64_t>(k.origW) << 32u) | (static_cast<uint64_t>(k.origH) << 48u));
    h = mix64(h ^ (static_cast<uint64_t>(k.srcX) | (static_cast<uint64_t>(k.srcY) << 16u)));
    h = mix64(h ^ (static_cast<uint64_t>(k.psm) | (static_cast<uint64_t>(k.cpsm) << 8u) |
                   (static_cast<uint64_t>(k.csm) << 16u) | (static_cast<uint64_t>(k.csa) << 24u)));
    return static_cast<size_t>(mix64(h ^ k.clutHash));
}

void GSVulkanBackend::hdTouchShadowPagesUnlocked(uint32_t firstPage, uint32_t lastPage) const
{
    const uint64_t gen = ++m_hdShadowVramGen;
    for (uint32_t p = firstPage; p <= lastPage && p - firstPage < 512u; ++p)
        m_hdShadowPageGen[p & 511u] = gen;
}

void GSVulkanBackend::hdResetShadowCacheUnlocked() const
{
    m_hdKeyCache.clear();
    m_hdReadbackCount = 0u;
    m_hdReadbackNext = 0u;
    m_hdLastMatchedByTbp.clear();
    m_hdRmwFallback.clear();
    m_hdTransferRmwActive = false;
    m_hdTouchedBc7Mask = 0u;
    m_hdTouchedRgbaMask = 0u;
    m_hdShadowClutGroupSrcSig.fill(0ull);
    const uint64_t gen = ++m_hdShadowVramGen;
    m_hdShadowPageGen.fill(gen);
    m_hdMirrorUploadMemo.fill({});
    m_hdMirrorUploadMemoNext = 0u;
    hdRefreshShadowClutHashUnlocked(0xFFFFFFFFu);
}

void GSVulkanBackend::hdRefreshShadowClutHashUnlocked(uint32_t groupMask) const
{
    for (uint32_t m = groupMask; m; m &= m - 1u)
    {
        const uint32_t g = static_cast<uint32_t>(std::countr_zero(m));
        const uint8_t *grp = m_hdShadowClut.data() + static_cast<size_t>(g) * 32u;
        m_hdShadowClutGroupHash[g] = ps2gs::xxh3_64(grp, 32u);
        uint8_t flags16 = 0u;
        for (uint32_t i = 0u; i < 16u; ++i)
        {
            uint16_t v = 0u;
            std::memcpy(&v, grp + i * 2u, 2u);
            if ((v & 0x8000u) != 0u)
                flags16 |= 1u;
            else if (v != 0u)
                flags16 |= 2u;
            else
                flags16 |= 4u;
        }
        m_hdShadowClut16Flags[g] = flags16;
    }
    const uint32_t mask32 = (groupMask | (groupMask >> 16u)) & 0xFFFFu;
    for (uint32_t m = mask32; m; m &= m - 1u)
    {
        const uint32_t g = static_cast<uint32_t>(std::countr_zero(m));
        const uint8_t *loGrp = m_hdShadowClut.data() + static_cast<size_t>(g) * 32u;
        const uint8_t *hiGrp = m_hdShadowClut.data() + static_cast<size_t>(g + 16u) * 32u;
        uint8_t mn = 255u, mx = 0u, hasZeroRgb = 0u;
        for (uint32_t i = 0u; i < 16u; ++i)
        {
            uint16_t lo16 = 0u, hi16 = 0u;
            std::memcpy(&lo16, loGrp + i * 2u, 2u);
            std::memcpy(&hi16, hiGrp + i * 2u, 2u);
            const uint8_t a = static_cast<uint8_t>(hi16 >> 8u);
            if (a < mn) mn = a;
            if (a > mx) mx = a;
            if (lo16 == 0u && (hi16 & 0x00FFu) == 0u)
                hasZeroRgb = 1u;
        }
        m_hdShadowClut32MinA[g] = mn;
        m_hdShadowClut32MaxA[g] = mx;
        m_hdShadowClut24HasZero[g] = hasZeroRgb;
    }
}

uint16_t GSVulkanBackend::computePs2TexAlphaBoundsUnlocked(const GSDrawState &st) const
{
    const GSContext &c = st.context;
    const uint8_t psm = c.tex0.psm;
    const uint8_t ta0 = st.texa.ta0;
    const uint8_t ta1 = st.texa.ta1;
    const bool aem = st.texa.aem;
    auto pack = [](uint8_t mn, uint8_t mx) -> uint16_t {
        return static_cast<uint16_t>(mn) | (static_cast<uint16_t>(mx) << 8u);
    };

    if (psm == GS_PSM_CT24 || psm == GS_PSM_Z24)
        return pack(aem ? uint8_t{0u} : ta0, ta0);
    if (psm == GS_PSM_CT16 || psm == GS_PSM_CT16S || psm == GS_PSM_Z16 || psm == GS_PSM_Z16S)
    {
        uint8_t mn = std::min(ta0, ta1);
        const uint8_t mx = std::max(ta0, ta1);
        if (aem)
            mn = 0u;
        return pack(mn, mx);
    }

    const bool four = isFourBitIndexedPsm(psm);
    const bool eight = isEightBitIndexedPsm(psm);
    if (!four && !eight)
        return 0xFF00u;
    if (!shadowMirrorActiveUnlocked())
        return 0xFF00u;

    const uint32_t cpsm = c.tex0.cpsm;
    const uint32_t csa = c.tex0.csa;
    const uint32_t csm = c.tex0.csm;
    const uint32_t groupMask = hwClutGroupMask(psm, cpsm, csa);
    if (groupMask == 0u || (m_hdGpuWrittenClutMask & groupMask) != 0u)
        return 0xFF00u;

    if (cpsm == GS_PSM_CT32)
    {
        uint8_t mn = 255u, mx = 0u;
        if (four)
        {
            const uint32_t g = csa & 0x0Fu;
            mn = m_hdShadowClut32MinA[g];
            mx = m_hdShadowClut32MaxA[g];
        }
        else
        {
            const uint32_t g0 = (csm == 0u) ? (csa & 0x0Fu) : 0u;
            for (uint32_t g = g0; g < 16u; ++g)
            {
                mn = std::min(mn, m_hdShadowClut32MinA[g]);
                mx = std::max(mx, m_hdShadowClut32MaxA[g]);
            }
        }
        return pack(mn, mx);
    }
    if (cpsm == GS_PSM_CT24)
    {
        if (!aem)
            return pack(ta0, ta0);
        uint8_t hasZero = 0u;
        if (four)
            hasZero = m_hdShadowClut24HasZero[csa & 0x0Fu];
        else
        {
            const uint32_t g0 = (csm == 0u) ? (csa & 0x0Fu) : 0u;
            for (uint32_t g = g0; g < 16u; ++g)
                hasZero |= m_hdShadowClut24HasZero[g];
        }
        return pack(hasZero ? uint8_t{0u} : ta0, ta0);
    }
    if (cpsm == GS_PSM_CT16 || cpsm == GS_PSM_CT16S)
    {
        uint8_t flags = 0u;
        const uint32_t count = four ? 1u : 16u;
        for (uint32_t k = 0u; k < count; ++k)
            flags |= m_hdShadowClut16Flags[(csa + k) & 31u];
        if (flags == 0u)
            return 0xFF00u;
        uint8_t mn = 255u, mx = 0u;
        auto add = [&](uint8_t a) { mn = std::min(mn, a); mx = std::max(mx, a); };
        if ((flags & 1u) != 0u) add(ta1);
        if ((flags & 2u) != 0u) add(ta0);
        if ((flags & 4u) != 0u) add(aem ? uint8_t{0u} : ta0);
        return pack(mn, mx);
    }
    return 0xFF00u;
}

uint64_t GSVulkanBackend::hdShadowClutHashUnlocked(uint32_t tpsm, uint32_t cpsm, uint32_t csm, uint32_t csa) const
{
    const uint32_t mask = hwClutGroupMask(tpsm, cpsm, csa);
    if (mask == 0u)
        return 0u;
    uint64_t h = mix64(uint64_t(cpsm) | (uint64_t(csm) << 8u) | (uint64_t(csa) << 16u));
    for (uint32_t m = mask; m; m &= m - 1u)
    {
        const uint32_t g = static_cast<uint32_t>(std::countr_zero(m));
        h = mix64(h ^ m_hdShadowClutGroupHash[g] ^ (uint64_t(g) << 56u));
    }
    return h;
}

void GSVulkanBackend::hdSyncShadowStateOnLoadUnlocked(const uint8_t *clut1024) const
{
    if (!shadowMirrorActiveUnlocked())
        return;
    if (m_vram)
        std::memcpy(m_hdShadowVram.data(), m_vram, kVramBytes);
    if (clut1024)
        std::memcpy(m_hdShadowClut.data(), clut1024, m_hdShadowClut.size());
    hdClearUploadRectsUnlocked();
    hdClearAllGpuWrittenUnlocked();
    hdResetShadowCacheUnlocked();
    if (m_hwRaster)
        hwTexFlushUnlocked();
}

namespace
{
    using GsVramReadFn = uint32_t (*)(uint8_t *, uint32_t, uint32_t, uint32_t, uint32_t);
    using GsVramWriteFn = void (*)(uint8_t *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t);

    GsVramReadFn hdReadFnForPsm(uint8_t psm)
    {
        switch (psm)
        {
        case GS_PSM_CT32:  return &GSMem::ReadCT32;
        case GS_PSM_Z32:   return &GSMem::ReadZ32;
        case GS_PSM_CT24:  return &GSMem::ReadCT24;
        case GS_PSM_Z24:   return &GSMem::ReadZ24;
        case GS_PSM_CT16:  return &GSMem::ReadCT16;
        case GS_PSM_CT16S: return &GSMem::ReadCT16S;
        case GS_PSM_Z16:   return &GSMem::ReadZ16;
        case GS_PSM_Z16S:  return &GSMem::ReadZ16S;
        case GS_PSM_T8:    return &GSMem::ReadP8;
        case GS_PSM_T8H:   return &GSMem::ReadP8H;
        case GS_PSM_T4:    return &GSMem::ReadP4;
        case GS_PSM_T4HL:  return &GSMem::ReadP4HL;
        case GS_PSM_T4HH:  return &GSMem::ReadP4HH;
        default:           return &GSMem::ReadNull;
        }
    }

    GsVramWriteFn hdWriteFnForPsm(uint8_t psm)
    {
        switch (psm)
        {
        case GS_PSM_CT32:  return &GSMem::WriteCT32;
        case GS_PSM_Z32:   return &GSMem::WriteZ32;
        case GS_PSM_CT24:  return &GSMem::WriteCT24;
        case GS_PSM_Z24:   return &GSMem::WriteZ24;
        case GS_PSM_CT16:  return &GSMem::WriteCT16;
        case GS_PSM_CT16S: return &GSMem::WriteCT16S;
        case GS_PSM_Z16:   return &GSMem::WriteZ16;
        case GS_PSM_Z16S:  return &GSMem::WriteZ16S;
        case GS_PSM_T8:    return &GSMem::WriteP8;
        case GS_PSM_T8H:   return &GSMem::WriteP8H;
        case GS_PSM_T4:    return &GSMem::WriteP4;
        case GS_PSM_T4HL:  return &GSMem::WriteP4HL;
        case GS_PSM_T4HH:  return &GSMem::WriteP4HH;
        default:           return nullptr;
        }
    }
}

void GSVulkanBackend::hdMirrorHostUploadUnlocked(uint8_t dpsm, uint32_t dbp, uint32_t dbw,
                                                 uint32_t dsax, uint32_t dsay, uint32_t rrw, uint32_t rrh,
                                                 uint32_t startPixel, uint32_t pixelCount, const uint8_t *bytes) const
{
    if (!shadowMirrorActiveUnlocked() || !bytes || rrw == 0u || rrh == 0u || pixelCount == 0u)
        return;

    const uint32_t strideBw = std::max(dbw, 1u);
    uint8_t *vram = m_hdShadowVram.data();
    const bool rmwActive = m_hdTransferRmwActive && hdActiveUnlocked();

    uint32_t firstPage = 0u, lastPage = 0u;
    const uint32_t yStart = dsay + (startPixel / rrw);
    const uint32_t yEnd = dsay + ((startPixel + pixelCount - 1u) / rrw);
    computePsmPageRange(dpsm, dbp, strideBw, dsax, yStart, dsax + rrw - 1u, yEnd, firstPage, lastPage);

    // Identical repeated host uploads into untouched shadow pages skip the full swizzle walk via linear XXH3.
    uint64_t uploadDescKey = 0u;
    uint64_t uploadDataHash = 0u;
    bool memoChecked = false;
    bool skippedByMemo = false;
    size_t payloadBytes = 0u;
    switch (dpsm)
    {
    case GS_PSM_CT32: case GS_PSM_Z32: payloadBytes = static_cast<size_t>(pixelCount) * 4u; break;
    case GS_PSM_CT24: case GS_PSM_Z24: payloadBytes = static_cast<size_t>(pixelCount) * 3u; break;
    case GS_PSM_CT16: case GS_PSM_CT16S: case GS_PSM_Z16: case GS_PSM_Z16S: payloadBytes = static_cast<size_t>(pixelCount) * 2u; break;
    case GS_PSM_T8: case GS_PSM_T8H: payloadBytes = static_cast<size_t>(pixelCount); break;
    case GS_PSM_T4: case GS_PSM_T4HL: case GS_PSM_T4HH: payloadBytes = static_cast<size_t>(pixelCount + 1u) >> 1u; break;
    default: break;
    }
    if (!rmwActive && payloadBytes >= 256u && lastPage >= firstPage && lastPage - firstPage < 512u)
    {
        uploadDescKey = mix64(static_cast<uint64_t>(dbp) | (static_cast<uint64_t>(strideBw) << 16u) |
                              (static_cast<uint64_t>(dpsm) << 32u) | (static_cast<uint64_t>(dsax) << 40u));
        uploadDescKey = mix64(uploadDescKey ^ (static_cast<uint64_t>(dsay) | (static_cast<uint64_t>(rrw) << 16u) |
                                               (static_cast<uint64_t>(rrh) << 32u)));
        uploadDescKey = mix64(uploadDescKey ^ (static_cast<uint64_t>(startPixel) |
                                               (static_cast<uint64_t>(pixelCount) << 32u))) | 1ull;
        uploadDataHash = ps2gs::xxh3_64(bytes, payloadBytes);
        memoChecked = true;
        for (const HdMirrorUploadMemo &memo : m_hdMirrorUploadMemo)
        {
            if (memo.descKey == uploadDescKey && memo.dataHash == uploadDataHash &&
                memo.firstPage == firstPage && memo.lastPage == lastPage)
            {
                bool untouched = true;
                for (uint32_t p = firstPage; p <= lastPage; ++p)
                {
                    if (m_hdShadowPageGen[p & 511u] > memo.shadowGen)
                    {
                        untouched = false;
                        break;
                    }
                }
                if (untouched)
                {
                    skippedByMemo = true;
                    break;
                }
            }
        }
    }

    uint32_t changedPx = 0u;
    const bool anyChanged = skippedByMemo
                                ? false
                                : GSMem::WriteHostUploadRect(
                                      vram, dpsm, dbp, strideBw, dsax, dsay, rrw, rrh, startPixel, pixelCount, bytes,
                                      rmwActive ? &changedPx : nullptr);
    if (rmwActive)
        m_hdTransferRmwChangedPx += changedPx;
    if (anyChanged)
        hdTouchShadowPagesUnlocked(firstPage, lastPage);
    if (memoChecked && !skippedByMemo)
    {
        HdMirrorUploadMemo *target = nullptr;
        for (HdMirrorUploadMemo &memo : m_hdMirrorUploadMemo)
        {
            if (memo.descKey == uploadDescKey)
            {
                target = &memo;
                break;
            }
        }
        if (!target)
            target = &m_hdMirrorUploadMemo[m_hdMirrorUploadMemoNext++ & 15u];
        *target = HdMirrorUploadMemo{uploadDescKey, uploadDataHash, m_hdShadowVramGen,
                                     static_cast<uint16_t>(firstPage), static_cast<uint16_t>(lastPage)};
    }

    const bool gpuOverlaps = maskOverlapsRange(m_hdGpuWrittenPages, firstPage, lastPage);
    const bool tagOverlaps = maskOverlapsRange(m_drawTagGpuWrittenPages, firstPage, lastPage);
    const bool needPatchInv = anyChanged && !m_hdTransferRmwActive &&
                              (!m_hdRmwFallback.empty() || !m_hdLastMatchedByTbp.empty());
    if (gpuOverlaps || tagOverlaps || needPatchInv)
    {
        const bool inRange = dsax < 2048u && yStart < 2048u && dsax + rrw - 1u < 2048u && yEnd < 2048u;
        if (inRange)
        {
            PageMask upPages{};
            BlockMask upBlocks{};
            setPageRange(upPages, firstPage, lastPage);
            if (gpuOverlaps || needPatchInv)
                stampBlockRect(dpsm, dbp, strideBw, static_cast<int32_t>(dsax), static_cast<int32_t>(yStart),
                               static_cast<int32_t>(dsax + rrw - 1u), static_cast<int32_t>(yEnd), &upBlocks);
            if (gpuOverlaps)
                hdClearGpuWrittenBlocksUnlocked(upBlocks);
            if (tagOverlaps)
            {
                for (uint32_t p = firstPage; p <= lastPage; ++p)
                    m_drawTagGpuWrittenPages[(p & 511u) >> 6u] &= ~(1ull << (p & 63u));
            }
            if (needPatchInv)
                hdInvalidatePatchCacheUnlocked(upPages, &upBlocks);
        }
        else
        {
            if (gpuOverlaps || tagOverlaps)
                hdClearGpuWrittenRangeUnlocked(firstPage, lastPage);
            if (needPatchInv)
            {
                PageMask upPages{};
                setPageRange(upPages, firstPage, lastPage);
                hdInvalidatePatchCacheUnlocked(upPages, nullptr);
            }
        }
    }

    const bool finished = startPixel + pixelCount >= rrw * rrh;
    if (rmwActive && finished)
    {
        const uint32_t newAccum = m_hdTransferRmwBase.accumChanged + m_hdTransferRmwChangedPx;
        if (m_hdTransferRmwTotalPx > 0u &&
            static_cast<uint64_t>(m_hdTransferRmwChangedPx) * 20ull <= m_hdTransferRmwTotalPx &&
            static_cast<uint64_t>(newAccum) * 7ull <= m_hdTransferRmwTotalPx)
        {
            m_hdTransferRmwBase.accumChanged = newAccum;
            m_hdRmwFallback[dbp] = m_hdTransferRmwBase;
        }
        else
        {
            m_hdRmwFallback.erase(dbp);
            m_hdLastMatchedByTbp.erase(dbp);
        }
        m_hdTransferRmwActive = false;
    }
}

void GSVulkanBackend::trackHostUploadRectsUnlocked(uint8_t dpsm, uint32_t dbp, uint32_t dbw,
                                                   uint32_t dsax, uint32_t dsay, uint32_t rrw, uint32_t rrh,
                                                   uint32_t startPixel, uint32_t pixelCount) const
{
    if (!uploadRectTrackingUnlocked() || rrw == 0u || rrh == 0u || pixelCount == 0u)
        return;
    const uint32_t strideBw = std::max(dbw, 1u);
    uint32_t firstPage = 0u, lastPage = 0u;
    const uint32_t yStart = dsay + (startPixel / rrw);
    const uint32_t yEnd = dsay + ((startPixel + pixelCount - 1u) / rrw);
    computePsmPageRange(dpsm, dbp, strideBw, dsax, yStart, dsax + rrw - 1u, yEnd, firstPage, lastPage);
    if (dsax < 2048u && yStart < 2048u && dsax + rrw - 1u < 2048u && yEnd < 2048u)
    {
        PageMask upPages{};
        BlockMask upBlocks{};
        setPageRange(upPages, firstPage, lastPage);
        stampBlockRect(dpsm, dbp, strideBw, static_cast<int32_t>(dsax), static_cast<int32_t>(yStart),
                       static_cast<int32_t>(dsax + rrw - 1u), static_cast<int32_t>(yEnd), &upBlocks);
        hdInvalidateUploadRectsUnlocked(upPages, &upBlocks);
    }
    else
    {
        hdInvalidateUploadRectsRangeUnlocked(firstPage, lastPage);
    }
    if (startPixel + pixelCount >= rrw * rrh)
    {
        uint32_t rectFirst = firstPage, rectLast = lastPage;
        if (startPixel > 0u)
            computePsmPageRange(dpsm, dbp, strideBw, dsax, dsay, dsax + rrw - 1u, dsay + rrh - 1u, rectFirst, rectLast);
        hdRecordUploadRectUnlocked(dbp, dpsm, strideBw, dsax, dsay, rrw, rrh, rectFirst, rectLast);
    }
}

void GSVulkanBackend::trackLocalCopyUploadRectsUnlocked(const GSTransferCommand &cmd) const
{
    if (!uploadRectTrackingUnlocked() || cmd.trxreg.rrw == 0u || cmd.trxreg.rrh == 0u)
        return;
    const uint32_t dbp = cmd.bitbltbuf.dbp;
    const uint32_t dbw = std::max<uint32_t>(cmd.bitbltbuf.dbw, 1u);
    const uint8_t dpsm = cmd.bitbltbuf.dpsm;
    const uint32_t rrw = cmd.trxreg.rrw, rrh = cmd.trxreg.rrh;
    uint32_t firstPage = 0u, lastPage = 0u;
    computePsmPageRange(dpsm, dbp, dbw, cmd.trxpos.dsax, cmd.trxpos.dsay,
                        cmd.trxpos.dsax + rrw - 1u, cmd.trxpos.dsay + rrh - 1u, firstPage, lastPage);
    if (cmd.trxpos.dsax + rrw <= 2048u && cmd.trxpos.dsay + rrh <= 2048u)
    {
        PageMask dstPages{};
        BlockMask dstBlocks{};
        setPageRange(dstPages, firstPage, lastPage);
        stampBlockRect(dpsm, dbp, dbw, static_cast<int32_t>(cmd.trxpos.dsax), static_cast<int32_t>(cmd.trxpos.dsay),
                       static_cast<int32_t>(cmd.trxpos.dsax + rrw - 1u), static_cast<int32_t>(cmd.trxpos.dsay + rrh - 1u),
                       &dstBlocks);
        hdInvalidateUploadRectsUnlocked(dstPages, &dstBlocks);
    }
    else
    {
        hdInvalidateUploadRectsRangeUnlocked(firstPage, lastPage);
    }
    hdRecordUploadRectUnlocked(dbp, dpsm, dbw, cmd.trxpos.dsax, cmd.trxpos.dsay, rrw, rrh, firstPage, lastPage);
}

void GSVulkanBackend::hdMirrorLocalCopyUnlocked(const GSTransferCommand &cmd) const
{
    if (!shadowMirrorActiveUnlocked() || cmd.trxreg.rrw == 0u || cmd.trxreg.rrh == 0u)
        return;

    const uint32_t sbp = cmd.bitbltbuf.sbp;
    const uint32_t sbw = std::max<uint32_t>(cmd.bitbltbuf.sbw, 1u);
    const uint8_t spsm = cmd.bitbltbuf.spsm;
    const uint32_t dbp = cmd.bitbltbuf.dbp;
    const uint32_t dbw = std::max<uint32_t>(cmd.bitbltbuf.dbw, 1u);
    const uint8_t dpsm = cmd.bitbltbuf.dpsm;
    const uint32_t rrw = cmd.trxreg.rrw;
    const uint32_t rrh = cmd.trxreg.rrh;

    uint32_t srcFirst = 0u, srcLast = 0u, firstPage = 0u, lastPage = 0u;
    computePsmPageRange(spsm, sbp, sbw, cmd.trxpos.ssax, cmd.trxpos.ssay,
                        cmd.trxpos.ssax + rrw - 1u, cmd.trxpos.ssay + rrh - 1u, srcFirst, srcLast);
    computePsmPageRange(dpsm, dbp, dbw, cmd.trxpos.dsax, cmd.trxpos.dsay,
                        cmd.trxpos.dsax + rrw - 1u, cmd.trxpos.dsay + rrh - 1u, firstPage, lastPage);
    const bool dstInRange = (cmd.trxpos.dsax + rrw <= 2048u && cmd.trxpos.dsay + rrh <= 2048u);
    PageMask dstPages{};
    BlockMask dstBlocks{};
    setPageRange(dstPages, firstPage, lastPage);
    if (dstInRange)
    {
        stampBlockRect(dpsm, dbp, dbw, static_cast<int32_t>(cmd.trxpos.dsax), static_cast<int32_t>(cmd.trxpos.dsay),
                       static_cast<int32_t>(cmd.trxpos.dsax + rrw - 1u), static_cast<int32_t>(cmd.trxpos.dsay + rrh - 1u),
                       &dstBlocks);
        hdInvalidatePatchCacheUnlocked(dstPages, &dstBlocks);
    }
    else
    {
        hdInvalidatePatchCacheUnlocked(dstPages, nullptr);
    }

    bool srcFromGpu = false;
    if (maskOverlapsRange(m_hdGpuWrittenPages, srcFirst, srcLast))
        (void)filterPagesByBlockRectCached(m_blockFootprintCache,
                                           m_hdGpuWrittenPages, m_hdGpuWrittenBlocks, spsm, sbp, sbw,
                                           static_cast<int32_t>(cmd.trxpos.ssax), static_cast<int32_t>(cmd.trxpos.ssay),
                                           static_cast<int32_t>(cmd.trxpos.ssax + rrw - 1u),
                                           static_cast<int32_t>(cmd.trxpos.ssay + rrh - 1u), srcFromGpu);
    if (srcFromGpu)
    {
        hdMarkGpuWrittenBlocksUnlocked(dstPages, dstInRange ? &dstBlocks : nullptr);
        return;
    }

    uint8_t *vram = m_hdShadowVram.data();
    const GsVramReadFn readFn = hdReadFnForPsm(spsm);
    if (const GsVramWriteFn writeFn = hdWriteFnForPsm(dpsm))
    {
        for (uint32_t row = 0u; row < rrh; ++row)
        {
            const uint32_t sy = cmd.trxpos.ssay + ((cmd.trxpos.dir & 1u) ? (rrh - row - 1u) : row);
            const uint32_t dy = cmd.trxpos.dsay + ((cmd.trxpos.dir & 1u) ? (rrh - row - 1u) : row);
            for (uint32_t col = 0u; col < rrw; ++col)
            {
                const uint32_t sx = cmd.trxpos.ssax + ((cmd.trxpos.dir & 2u) ? (rrw - col - 1u) : col);
                const uint32_t dx = cmd.trxpos.dsax + ((cmd.trxpos.dir & 2u) ? (rrw - col - 1u) : col);
                writeFn(vram, dbp, dbw, dx, dy, readFn(vram, sbp, sbw, sx, sy));
            }
        }
    }

    hdTouchShadowPagesUnlocked(firstPage, lastPage);
    if (dstInRange)
    {
        hdClearGpuWrittenBlocksUnlocked(dstBlocks);
        for (uint32_t p = firstPage; p <= lastPage; ++p)
            m_drawTagGpuWrittenPages[(p & 511u) >> 6u] &= ~(1ull << (p & 63u));
    }
    else
        hdClearGpuWrittenRangeUnlocked(firstPage, lastPage);
}

void GSVulkanBackend::hdMirrorLoadClutUnlocked(const GSTex0Reg &tex0, const GSTexClutReg &texclut, uint32_t groupMask) const
{
    if (!shadowMirrorActiveUnlocked())
        return;

    const bool fourBit = (tex0.psm == GS_PSM_T4 || tex0.psm == GS_PSM_T4HL || tex0.psm == GS_PSM_T4HH);
    const bool sixteenBit = (tex0.cpsm == GS_PSM_CT16 || tex0.cpsm == GS_PSM_CT16S);
    const bool thirtyTwoBit = (tex0.cpsm == GS_PSM_CT32 || tex0.cpsm == GS_PSM_CT24);
    if (!sixteenBit && !thirtyTwoBit)
        return;

    const uint32_t entryCount = fourBit ? 16u : 256u;
    const uint32_t csaMask = sixteenBit ? 0x1Fu : 0x0Fu;
    const uint32_t destinationBase = (static_cast<uint32_t>(tex0.csa) & csaMask) << 4u;
    const bool loadCsm1Suffix = (tex0.csm == 0u && thirtyTwoBit && !fourBit);
    const uint32_t firstEntry = loadCsm1Suffix ? destinationBase : 0u;

    const uint8_t *vram = m_hdShadowVram.data();
    auto writeClutU16 = [&](uint32_t idx, uint16_t val) {
        const uint32_t clamped = idx & 0x1FFu;
        std::memcpy(m_hdShadowClut.data() + clamped * 2u, &val, sizeof(val));
    };

    for (uint32_t entry = firstEntry; entry < entryCount; ++entry)
    {
        uint32_t sourceX = 0u, sourceY = 0u, sourceWidth = 1u;
        if (tex0.csm == 0u)
        {
            const uint32_t sourceIndex = (entry & ~0x18u) | ((entry & 0x08u) << 1u) | ((entry & 0x10u) >> 1u);
            sourceX = sourceIndex & 0x0Fu;
            sourceY = sourceIndex >> 4u;
        }
        else
        {
            sourceWidth = texclut.cbw != 0u ? static_cast<uint32_t>(texclut.cbw) : 1u;
            sourceX = (static_cast<uint32_t>(texclut.cou) << 4u) + entry;
            sourceY = static_cast<uint32_t>(texclut.cov);
        }
        const uint32_t raw = GSMem::ReadTextureDirect(vram, tex0.cpsm, tex0.cbp, sourceWidth, sourceX, sourceY);
        const uint32_t destination = (loadCsm1Suffix ? entry : destinationBase + entry) & (sixteenBit ? 0x1FFu : 0x0FFu);
        if (sixteenBit)
        {
            writeClutU16(destination, static_cast<uint16_t>(raw));
        }
        else
        {
            writeClutU16(destination, static_cast<uint16_t>(raw & 0xFFFFu));
            writeClutU16(destination + 256u, static_cast<uint16_t>(raw >> 16u));
        }
    }
    hdRefreshShadowClutHashUnlocked(groupMask);
}

// Banco (ficha gs-hibrido-a): the (w*S)x(h*S) words of a buffer (psm, base block, bw) as the scaled planes hold
// them, subsample (i, j) of pixel (x, y) at out[(y*S + j) * w*S + x*S + i]; pages without a plane give their 1x word.
bool GSVulkanBackend::ReadScaledForTests(uint32_t psm, uint32_t base, uint32_t bw, uint32_t w, uint32_t h, std::vector<uint32_t> &out)
{
    ps2gs_internal::drainAsyncForBackend(this);
    std::lock_guard<std::mutex> lock(m_mutex);
    PageMask all;
    all.fill(~0ull);
    hwFlushImagesUnlocked(all, true); // the target images' newer pages into the planes read here
    ps2x::prof::Scope profLock(ps2x::prof::PhaseGsLocked);
    syncGpuToCpuUnlocked();
    const uint32_t scale = m_scale.load(std::memory_order_relaxed);
    const uint32_t n = scale * scale;
    const uint64_t slotBytes = static_cast<uint64_t>(kPageBytes) * n;
    const uint32_t slots = std::min(m_scaleSlotsUsed, m_scalePoolSlots);
    if (scale <= 1u || slots == 0u || !m_scalePool.buffer ||
        !ensureHostBuffer(m_scaleCpuCopy, slotBytes * slots, ps2vk::VK_BUFFER_USAGE_TRANSFER_DST_BIT, true))
        return false;
    submitBufferCopyUnlocked(m_scalePool.buffer, m_scaleCpuCopy.buffer, slotBytes * slots);
    const uint8_t *pool = static_cast<const uint8_t *>(m_scaleCpuCopy.mapped);
    std::vector<uint8_t> view(m_vram, m_vram + kVramBytes);
    GSCpuBackend viewBackend;
    viewBackend.Initialize(view.data(), static_cast<uint32_t>(view.size()));
    out.assign(static_cast<size_t>(w) * h * n, 0u);
    for (uint32_t k = 0u; k < n; ++k)
    {
        for (uint32_t page = 0u; page < kScalePageCount; ++page)
        {
            const ScalePage &sp = m_scalePages[page];
            if (sp.valid && sp.slot < slots)
                std::memcpy(view.data() + static_cast<size_t>(page) * kPageBytes,
                            pool + (static_cast<size_t>(sp.slot) * n + k) * kPageBytes, kPageBytes);
        }
        const uint32_t si = k % scale, sj = k / scale;
        for (uint32_t y = 0u; y < h; ++y)
            for (uint32_t x = 0u; x < w; ++x)
                out[(static_cast<size_t>(y) * scale + sj) * w * scale + static_cast<size_t>(x) * scale + si] =
                    viewBackend.ReadVram(psm, base, bw, x, y);
    }
    return true;
}

uint32_t GSVulkanBackend::ScaledPagesForTests() const
{
    std::lock_guard<std::mutex> lock(m_mutex);
    ps2x::prof::Scope profLock(ps2x::prof::PhaseGsLocked);
    return m_scaleSlotsUsed;
}

// Every valid scaled page must hold the 1x page in all S*S subsamples (mode A), or in subsample 0 (mode B, whose
// sample 0 sits on the 1x sample point and runs the 1x math). Returns the mismatched words.
uint32_t GSVulkanBackend::ScaledPlaneMismatchesForTests()
{
    std::lock_guard<std::mutex> lock(m_mutex);
    ps2x::prof::Scope profLock(ps2x::prof::PhaseGsLocked);
    const uint32_t scale = m_scale.load(std::memory_order_relaxed);
    if (scale <= 1u || !m_scalePool.buffer || !m_vram)
        return 0u;
    PageMask all;
    all.fill(~0ull);
    hwFlushImagesUnlocked(all, true);
    syncGpuToCpuUnlocked();
    GpuBuffer copy{};
    if (!createBuffer(copy, m_scalePool.size, ps2vk::VK_BUFFER_USAGE_TRANSFER_DST_BIT, kHostVisibleCoherent, kHostVisibleCached))
    {
        destroyBuffer(copy);
        return 0xFFFFFFFFu;
    }
    submitBufferCopyUnlocked(m_scalePool.buffer, copy.buffer, m_scalePool.size);
    const uint32_t *pool = static_cast<const uint32_t *>(copy.mapped);
    const uint32_t *vram = reinterpret_cast<const uint32_t *>(m_vram);
    const uint32_t n = scale * scale;
    uint32_t bad = 0u;
    for (uint32_t page = 0u; page < kScalePageCount; ++page)
    {
        const ScalePage &sp = m_scalePages[page];
        if (!sp.valid || sp.slot >= m_scalePoolSlots)
            continue;
        for (uint32_t k = 0u; k < (m_sampleMode ? 1u : n); ++k)
            for (uint32_t w = 0u; w < kPageWords; ++w)
                bad += pool[(static_cast<size_t>(sp.slot) * n + k) * kPageWords + w] != vram[static_cast<size_t>(page) * kPageWords + w];
    }
    destroyBuffer(copy);
    return bad;
}

void GSVulkanBackend::Initialize(uint8_t *vram, uint32_t vramSize)
{
    if (vram && vramSize < kVramBytes)
        throw std::invalid_argument("GS Vulkan backend requires at least 4 MiB of VRAM");

    std::lock_guard<std::mutex> lock(m_mutex);
    ps2x::prof::Scope profLock(ps2x::prof::PhaseGsLocked);
    waitForInFlightUnlocked();
    m_vram = vram;
    m_vramSize = vramSize;
    m_cpuFallback.Initialize(vram, vramSize);
    m_cmds.clear();
    m_reduceCopies.clear();
    m_cmdWritePages.fill(0ull);
    m_batchDraws.clear();
    m_deferredUploads.clear();
    m_stagingOffset = 0u;
    m_spriteCount = 0u;
    m_triangleCount = 0u;
    m_tileHeaderCount = 0u;
    m_tileIndexCount = 0u;
    hwClearSubmissionUnlocked();
    m_clutCbp.fill(0u);
    m_transfer = {};
    m_transfer.direction = 3u;
    m_transferState = {};
    m_transferState.direction = 3u;
    m_activeTransferContiguous = false;
    m_gpuVramDirtyForCpu = false;
    m_cpuVramDirtyForGpu = false;
    m_batchScaleExpand.fill(0ull);
    if (vram)
        markCpuVramDirtyUnlocked();
    m_gpuWritePages.fill(0ull);
    m_gpuReadPages.fill(0ull);
    m_gpuClutDirty = false;
    m_batchWritePages.fill(0ull);
    m_batchReadPages.fill(0ull);
    m_batchZReadPages.fill(0ull);
    m_batchOwnWritePages.fill(0ull);
    m_batchPlanePages.fill(0ull);
    m_batchFrameKey = 0xFFFFFFFFu;
    m_batchReadsClut = false;
    m_batchEstimatedIndices = 0u;
    clearBatchBoxesUnlocked();

    if (m_vram)
    {
        syncCpuToGpuUnlocked();
        std::memset(m_cur.uploadStaging.mapped, 0, kClutBytes);
        submitBufferCopyUnlocked(m_cur.uploadStaging.buffer, m_clutGpu.buffer, kClutBytes);
        m_hwClutSig.fill(mix64(++m_hwClutResets));
    }
    m_hdShadowClut.fill(0u);
    hdClearUploadRectsUnlocked();
    m_fbpSceneState.clear();
    m_zOwners.clear();
    m_lastFbpStateKey = UINT32_MAX;
    m_lastFbpStatePtr = nullptr;
    m_lastZOwnerKey = UINT32_MAX;
    m_lastZOwnerPtr = nullptr;
    m_zSnapCmds.clear();
    invalidateDepthSnapsUnlocked(true);
    m_sceneZTarget = {};
    m_redrawDraws.clear();
    m_redrawUnsupported = false;
    m_redrawOverflow = false;
    m_redrawGpuWrittenBlocks.fill(0u);
    if (!m_redrawBlockGen.empty())
        std::fill(m_redrawBlockGen.begin(), m_redrawBlockGen.end(), 0u);
    m_redrawClutGen.fill(0u);
    m_redrawClutDirty = true;
    m_redrawClutCurrentId = 0u;
    hdClearAllGpuWrittenUnlocked();
    m_drawTagHashCache.clear();
    m_drawTagGpuWrittenPages.fill(0ull);
    if (!m_drawTagHashes.empty() && m_hdShadowVram.size() != kVramBytes)
        m_hdShadowVram.assign(kVramBytes, 0u);
    if (shadowMirrorActiveUnlocked() && m_vram)
        std::memcpy(m_hdShadowVram.data(), m_vram, kVramBytes);
    hdResetShadowCacheUnlocked();
}

void GSVulkanBackend::Reset()
{
    std::lock_guard<std::mutex> presentLock(m_presentMutex);
    std::lock_guard<std::mutex> lock(m_mutex);
    ps2x::prof::Scope profLock(ps2x::prof::PhaseGsLocked);
    if (!m_cmds.empty() || !m_batchDraws.empty() || m_batchHw == 2 || !m_deferredUploads.empty() ||
        m_activeTransferContiguous || m_gpuInFlight)
        submitPendingUnlocked(false, true);
    resetUiTargetsUnlocked();
    m_frameDrawTagMask = 0u;
    m_lastDrawTagMask = 0u;
    m_fbpSceneState.clear();
    m_zOwners.clear();
    m_lastFbpStateKey = UINT32_MAX;
    m_lastFbpStatePtr = nullptr;
    m_lastZOwnerKey = UINT32_MAX;
    m_lastZOwnerPtr = nullptr;
    m_zSnapCmds.clear();
    invalidateDepthSnapsUnlocked(false);
    m_sceneZTarget = {};
    m_frameHasWidescreen2d = false;
    m_frameBgPs2tKeys.clear();
    m_hdrLights.clear();
    m_prevFrameBgSetKey.store(0u, std::memory_order_relaxed);
    m_cpuFallback.Reset();
    m_clutCbp.fill(0u);
    m_transfer = {};
    m_transfer.direction = 3u;
    m_transferState = {};
    m_transferState.direction = 3u;
    m_activeTransferContiguous = false;
    if (m_vram)
    {
        std::memset(m_cur.uploadStaging.mapped, 0, kClutBytes);
        submitBufferCopyUnlocked(m_cur.uploadStaging.buffer, m_clutGpu.buffer, kClutBytes);
        m_hwClutSig.fill(mix64(++m_hwClutResets));
    }
    m_hdShadowClut.fill(0u);
    hdClearUploadRectsUnlocked();
    m_redrawDraws.clear();
    m_redrawUnsupported = false;
    m_redrawOverflow = false;
    m_redrawGpuWrittenBlocks.fill(0u);
    if (!m_redrawBlockGen.empty())
        std::fill(m_redrawBlockGen.begin(), m_redrawBlockGen.end(), 0u);
    m_redrawClutGen.fill(0u);
    m_redrawClutDirty = true;
    m_redrawClutCurrentId = 0u;
    hdClearAllGpuWrittenUnlocked();
    m_drawTagHashCache.clear();
    m_drawTagGpuWrittenPages.fill(0ull);
    if (shadowMirrorActiveUnlocked() && m_vram)
        std::memcpy(m_hdShadowVram.data(), m_vram, kVramBytes);
    hdResetShadowCacheUnlocked();
}

void GSVulkanBackend::LoadClut(const GSTex0Reg &tex0, const GSTexClutReg &texclut)
{
    const TimeIn timed{kTClut};
    std::lock_guard<std::mutex> lock(m_mutex);
    timed.locked();
    ps2x::prof::Scope profLock(ps2x::prof::PhaseGsLocked);
    if (g_cap.active())
    {
        uint8_t regs[sizeof(tex0) + sizeof(texclut)];
        std::memcpy(regs, &tex0, sizeof(tex0));
        std::memcpy(regs + sizeof(tex0), &texclut, sizeof(texclut));
        captureEventUnlocked('C', regs, static_cast<uint32_t>(sizeof(regs)));
    }
    if (!m_vram || (!isFourBitIndexedPsm(tex0.psm) && !isEightBitIndexedPsm(tex0.psm)))
        return;

    switch (tex0.cld)
    {
    case 0u:
    case 6u:
    case 7u:
        return;
    case 1u:
        break;
    case 2u:
        m_clutCbp[0] = tex0.cbp;
        break;
    case 3u:
        m_clutCbp[1] = tex0.cbp;
        break;
    case 4u:
        if (m_clutCbp[0] == tex0.cbp)
            return;
        m_clutCbp[0] = tex0.cbp;
        break;
    case 5u:
        if (m_clutCbp[1] == tex0.cbp)
            return;
        m_clutCbp[1] = tex0.cbp;
        break;
    default:
        return;
    }

    const bool fourBit = isFourBitIndexedPsm(tex0.psm);
    const bool sixteenBit = tex0.cpsm == GS_PSM_CT16 || tex0.cpsm == GS_PSM_CT16S;
    const bool thirtyTwoBit = tex0.cpsm == GS_PSM_CT32 || tex0.cpsm == GS_PSM_CT24;
    if (!sixteenBit && !thirtyTwoBit)
        return;

    if (m_cpuVramDirtyForGpu)
        syncCpuToGpuUnlocked();
    if (m_activeTransferContiguous)
        flushPartialContiguousTransferUnlocked();

    const uint32_t entryCount = fourBit ? 16u : 256u;
    const uint32_t csaMask = sixteenBit ? 0x1Fu : 0x0Fu;
    const uint32_t destinationBase = (static_cast<uint32_t>(tex0.csa) & csaMask) << 4u;
    const bool loadCsm1Suffix = (tex0.csm == 0u && thirtyTwoBit && !fourBit);
    const uint32_t firstEntry = loadCsm1Suffix ? destinationBase : 0u;

    uint32_t clutFirst = tex0.cbp >> 5u;
    uint32_t clutLast = (tex0.cbp + 4u) >> 5u;
    if (tex0.csm != 0u)
    {
        const uint32_t cbw = std::max<uint32_t>(texclut.cbw, 1u);
        computePsmPageRange(tex0.cpsm, tex0.cbp, cbw,
                            static_cast<uint32_t>(texclut.cou) << 4u, texclut.cov,
                            (static_cast<uint32_t>(texclut.cou) << 4u) + entryCount - 1u, texclut.cov,
                            clutFirst, clutLast);
    }

    materializeDeferredUploadsUnlocked(clutFirst, clutLast, false);
    if (g_stats.on)
    {
        g_hw.read(1, clutFirst, clutLast);
        if (tex0.csm != 0u)
            g_hwb.clut(tex0.cpsm, tex0.cbp, std::max<uint32_t>(texclut.cbw, 1u), int(texclut.cou) << 4, int(texclut.cov),
                       (int(texclut.cou) << 4) + int(entryCount) - 1, int(texclut.cov));
        else // CSM1: 8x2 (4-bit) or 16x16 entries at CBP
            g_hwb.clut(tex0.cpsm, tex0.cbp, 1u, 0, 0, fourBit ? 7 : 15, fourBit ? 1 : 15);
    }
    // The CLUT groups (16 u16 entries) the load writes, as gs_upload.comp's dstIdx.
    uint32_t clutWritten = 0u;
    for (uint32_t k = 0, g0 = destinationBase >> 4u; k < (entryCount >> 4u); ++k)
        if (sixteenBit)
            clutWritten |= 1u << ((g0 + k) & 31u);
        else if (const uint32_t g = loadCsm1Suffix ? g0 + k : (g0 + k) & 15u; g < 16u)
            clutWritten |= (1u << g) | (1u << (g + 16u));
    const bool noPass1x = noPass1xUnlocked();
    const uint32_t clutBw = tex0.csm != 0u ? std::max<uint32_t>(texclut.cbw, 1u) : 1u;
    const int32_t clutX0 = tex0.csm != 0u ? (static_cast<int32_t>(texclut.cou) << 4) : 0;
    const int32_t clutY0 = tex0.csm != 0u ? static_cast<int32_t>(texclut.cov) : 0;
    const int32_t clutX1 = tex0.csm != 0u ? (clutX0 + static_cast<int32_t>(entryCount) - 1) : (fourBit ? 7 : 15);
    const int32_t clutY1 = tex0.csm != 0u ? clutY0 : (fourBit ? 1 : 15);
    bool clutWriteOverlap = maskOverlapsRange(m_batchWritePages, clutFirst, clutLast);
    if (clutWriteOverlap && noPass1x && m_batchHw == 1)
    {
        flushBatchBoxesUnlocked();
        if (m_batchWriteBlocksUsed)
            (void)filterPagesByBlockRectCached(m_blockFootprintCache,
                                               m_batchWritePages, m_batchWriteBlocks, tex0.cpsm, tex0.cbp, clutBw,
                                               clutX0, clutY0, clutX1, clutY1, clutWriteOverlap);
    }

    // Compute CLUT signature up front so reloading an identical palette from unmodified VRAM pages is a pure no-op.
    const uint64_t clutKeyBase =
        mix64(uint64_t(tex0.cbp) | uint64_t(tex0.cpsm) << 14u | uint64_t(tex0.csm) << 20u |
              uint64_t(destinationBase) << 21u | uint64_t(fourBit) << 30u |
              uint64_t(texclut.cbw & 0x3Fu) << 31u | uint64_t(texclut.cou & 0x3Fu) << 37u |
              uint64_t(texclut.cov & 0x3FFu) << 43u);
    const bool trackClutSig = (m_hwRaster || m_uiRaster || !m_drawTagHashes.empty());
    if (trackClutSig && !clutWriteOverlap && !(noPass1x && maskOverlapsRange(m_dirty1x, clutFirst, clutLast)))
    {
        uint32_t gen = 0u;
        for (uint32_t p = clutFirst; p <= clutLast && p - clutFirst < 512u; ++p)
            gen = std::max(gen, m_hwPageGen[p & 511u]);
        bool clutFromGpuPre = false;
        if (hdActiveUnlocked() && maskOverlapsRange(m_hdGpuWrittenPages, clutFirst, clutLast))
            (void)filterPagesByBlockRectCached(m_blockFootprintCache,
                                               m_hdGpuWrittenPages, m_hdGpuWrittenBlocks, tex0.cpsm, tex0.cbp,
                                               clutBw, clutX0, clutY0, clutX1, clutY1, clutFromGpuPre);
        const uint64_t clutLoadSig = clutKeyBase ^ mix64(uint64_t(gen) | (uint64_t(clutFromGpuPre) << 32u));
        bool identical = true;
        for (uint32_t m = clutWritten; m; m &= m - 1u)
        {
            const uint32_t g = static_cast<uint32_t>(std::countr_zero(m));
            if (m_hwClutSig[g] != mix64(clutLoadSig ^ (uint64_t(g) << 56u)))
            {
                identical = false;
                break;
            }
        }
        if (identical)
            return;
    }

    const bool deferClut = noPass1x && m_hwRaster && m_batchHw == 1 && !clutWriteOverlap &&
                           !ps2post::smoothMotion.load(std::memory_order_relaxed);
    if (!deferClut && (!m_batchDraws.empty() || m_hwSplit || m_batchHw == 2) && (m_batchReadsClut || clutWriteOverlap))
    {
        statClose(kCloseClut);
        if (clutWriteOverlap || !hwSplitUnlocked())
            closeTileBatchUnlocked();
    }
    if (noPass1x && maskOverlapsRange(m_dirty1x, clutFirst, clutLast)) // the load reads the 1x pages
    {
        bool any = false;
        const PageMask clut = filterPagesByBlockRectCached(m_blockFootprintCache,
                                                           m_dirty1x, m_dirty1xBlocks, tex0.cpsm, tex0.cbp, clutBw,
                                                           clutX0, clutY0, clutX1, clutY1, any);
        if (any)
            reduceUnlocked(clut, kRClut);
    }

    PendingCmd cmd{};
    cmd.kind = CmdKind::Upload;
    cmd.barrierBefore = false;
    cmd.groupsX = (entryCount + 63u) / 64u;
    cmd.transfer.mode = 2u;
    cmd.transfer.dbp = tex0.cbp;
    cmd.transfer.dpsm = tex0.cpsm;
    cmd.transfer.startPixel = firstEntry;
    cmd.transfer.pixelCount = entryCount;
    cmd.transfer.csm = tex0.csm;
    cmd.transfer.csa = tex0.csa;
    cmd.transfer.texclutPacked = (static_cast<uint32_t>(texclut.cbw) & 0x3Fu) |
                                 ((static_cast<uint32_t>(texclut.cou) & 0x3Fu) << 6u) |
                                 ((static_cast<uint32_t>(texclut.cov) & 0x3FFu) << 12u);
    if (deferClut)
    {
        for (auto it = m_deferredClutCmds.begin(); it != m_deferredClutCmds.end();)
        {
            it->writtenMask &= ~clutWritten;
            it = (it->writtenMask == 0u) ? m_deferredClutCmds.erase(it) : std::next(it);
        }
        m_deferredClutCmds.push_back(DeferredClutCmd{cmd, clutWritten, clutFirst, clutLast});
        setPageRange(m_deferredClutReadPages, clutFirst, clutLast);
        m_hwTexSeen.clear();
        m_hwTexLastValid = false;
    }
    else
    {
        if (!m_deferredClutCmds.empty())
            flushDeferredClutsUnlocked(false);
        const bool needBarrier = !m_cmds.empty();
        if (needBarrier)
        {
            m_gpuWritePages.fill(0ull);
            m_gpuReadPages.fill(0ull);
        }
        cmd.barrierBefore = needBarrier;
        m_cmds.push_back(cmd);
        setPageRange(m_gpuReadPages, clutFirst, clutLast);
        m_gpuClutDirty = true;
    }
    redrawNoteClutWriteUnlocked(clutWritten);
    if (!m_drawTagHashes.empty() && shadowMirrorActiveUnlocked() && maskOverlapsRange(m_drawTagGpuWrittenPages, clutFirst, clutLast) && m_vram)
    {
        syncGpuToCpuUnlocked();
        std::memcpy(m_hdShadowVram.data(), m_vram, kVramBytes);
        m_drawTagGpuWrittenPages.fill(0ull);
        hdClearAllGpuWrittenUnlocked();
        hdResetShadowCacheUnlocked();
    }
    bool clutFromGpu = false;
    if (shadowMirrorActiveUnlocked() && maskOverlapsRange(m_hdGpuWrittenPages, clutFirst, clutLast))
        (void)filterPagesByBlockRectCached(m_blockFootprintCache,
                                           m_hdGpuWrittenPages, m_hdGpuWrittenBlocks, tex0.cpsm, tex0.cbp,
                                           clutBw, clutX0, clutY0, clutX1, clutY1, clutFromGpu);
    if (shadowMirrorActiveUnlocked())
    {
        for (uint32_t m = clutWritten; m; m &= m - 1u)
        {
            const uint32_t g = static_cast<uint32_t>(std::countr_zero(m));
            if (clutFromGpu)
            {
                m_hdGpuWrittenClutMask |= (1u << g);
                m_hdShadowClutGroupSrcSig[g] = 0ull;
            }
            else
            {
                m_hdGpuWrittenClutMask &= ~(1u << g);
            }
        }
    }
    if (trackClutSig)
    {
        // Compute post-close generation so a GPU write to the CLUT page always invalidates cached HD/atlas signatures.
        uint32_t postGen = 0u;
        for (uint32_t p = clutFirst; p <= clutLast && p - clutFirst < 512u; ++p)
            postGen = std::max(postGen, m_hwPageGen[p & 511u]);
        const uint64_t postSig = clutKeyBase ^ mix64(uint64_t(postGen) | (uint64_t(clutFromGpu) << 32u));
        for (uint32_t m = clutWritten; m; m &= m - 1u)
        {
            const uint32_t g = static_cast<uint32_t>(std::countr_zero(m));
            m_hwClutSig[g] = mix64(postSig ^ (uint64_t(g) << 56u));
        }
    }
    if (!clutFromGpu && shadowMirrorActiveUnlocked())
    {
        uint64_t sgen = 0u;
        for (uint32_t p = clutFirst; p <= clutLast && p - clutFirst < 512u; ++p)
            sgen = std::max(sgen, m_hdShadowPageGen[p & 511u]);
        const uint64_t srcSig =
            mix64(uint64_t(tex0.cbp) | (uint64_t(tex0.cpsm) << 14u) | (uint64_t(tex0.csm) << 20u) |
                  (uint64_t(destinationBase) << 21u) | (uint64_t(fourBit) << 30u) |
                  (uint64_t(texclut.cbw & 0x3Fu) << 31u) | (uint64_t(texclut.cou & 0x3Fu) << 37u) |
                  (uint64_t(texclut.cov & 0x3FFu) << 43u)) ^
            mix64(sgen) | 1ull;
        bool sameClut = (clutWritten != 0u);
        for (uint32_t m = clutWritten; sameClut && m; m &= m - 1u)
            sameClut = m_hdShadowClutGroupSrcSig[static_cast<uint32_t>(std::countr_zero(m))] == srcSig;
        if (!sameClut)
        {
            hdMirrorLoadClutUnlocked(tex0, texclut, clutWritten);
            for (uint32_t m = clutWritten; m; m &= m - 1u)
                m_hdShadowClutGroupSrcSig[static_cast<uint32_t>(std::countr_zero(m))] = srcSig;
        }
    }
}

void GSVulkanBackend::BeginTransfer(const GSTransferCommand &command)
{
    const TimeIn timed{kTTransfer};
    std::lock_guard<std::mutex> lock(m_mutex);
    timed.locked();
    ps2x::prof::Scope profLock(ps2x::prof::PhaseGsLocked);
    captureEventUnlocked('T', &command, static_cast<uint32_t>(sizeof(command)));
    flushPartialContiguousTransferUnlocked();
    if (m_hdTransferRmwActive)
    {
        m_hdRmwFallback.erase(m_transfer.bitbltbuf.dbp);
        m_hdLastMatchedByTbp.erase(m_transfer.bitbltbuf.dbp);
        m_hdTransferRmwActive = false;
    }
    m_transfer = command;
    m_transferState.x = command.trxpos.dsax;
    m_transferState.y = command.trxpos.dsay;
    m_transferState.totalPixels = static_cast<uint32_t>(command.trxreg.rrw) * static_cast<uint32_t>(command.trxreg.rrh);
    m_transferState.copiedPixels = 0u;
    m_transferState.direction = command.direction;
    m_transferState.localToHostPendingBytes = 0u;
    m_activeTransferContiguous = false;

    if (!m_vram)
        return;

    if (command.direction == 0u)
    {
        const uint32_t dbp = command.bitbltbuf.dbp;
        const uint32_t dbw = std::max<uint32_t>(command.bitbltbuf.dbw, 1u);
        const uint8_t dpsm = command.bitbltbuf.dpsm;
        bool readbackSeen = false;
        for (uint32_t ri = 0u; ri < m_hdReadbackCount;)
        {
            const HdReadbackRec &rb = m_hdReadbacks[ri];
            if (rb.sbp == dbp)
            {
                if (rb.sbw == dbw && rb.spsm == dpsm &&
                    rb.rrw == command.trxreg.rrw && rb.rrh == command.trxreg.rrh)
                    readbackSeen = true;
                m_hdReadbacks[ri] = m_hdReadbacks[--m_hdReadbackCount];
                m_hdReadbackNext = std::min(m_hdReadbackNext, m_hdReadbackCount);
            }
            else
                ++ri;
        }
        if (hdActiveUnlocked() && readbackSeen && command.trxpos.dsax == 0u && command.trxpos.dsay == 0u &&
            command.trxreg.rrw > 0u && command.trxreg.rrh > 0u &&
            command.trxreg.rrw <= 1024u && command.trxreg.rrh <= 1024u)
        {
            const HdPatchBase *base = nullptr;
            if (auto fbIt = m_hdRmwFallback.find(dbp); fbIt != m_hdRmwFallback.end())
                base = &fbIt->second;
            else if (auto lmIt = m_hdLastMatchedByTbp.find(dbp); lmIt != m_hdLastMatchedByTbp.end())
                base = &lmIt->second;
            if (base && base->tbw == dbw && base->psm == dpsm &&
                base->origW == command.trxreg.rrw && base->origH == command.trxreg.rrh)
            {
                m_hdTransferRmwActive = true;
                m_hdTransferRmwChangedPx = 0u;
                m_hdTransferRmwTotalPx = static_cast<uint32_t>(command.trxreg.rrw) * command.trxreg.rrh;
                m_hdTransferRmwBase = *base;
            }
        }
        if (g_stats.on && m_transferState.totalPixels != 0u)
        {
            uint32_t p0 = 0u, p1 = 0u;
            computePsmPageRange(command.bitbltbuf.dpsm, command.bitbltbuf.dbp, std::max<uint32_t>(command.bitbltbuf.dbw, 1u),
                                command.trxpos.dsax, command.trxpos.dsay, command.trxpos.dsax + command.trxreg.rrw - 1u,
                                command.trxpos.dsay + command.trxreg.rrh - 1u, p0, p1);
            g_hw.overwrite(p0, p1);
            g_hwb.transfer(0, 0u, 0u, 0u, 0, 0, command.bitbltbuf.dpsm, command.bitbltbuf.dbp, command.bitbltbuf.dbw,
                           int(command.trxpos.dsax), int(command.trxpos.dsay), int(command.trxreg.rrw), int(command.trxreg.rrh));
        }
        // Reserve contiguous staging space for PSMCT32 transfers so multi-chunk uploads
        // can be coalesced and sampled directly by sprites without VRAM barriers.
        const uint32_t totalBytes = bytesForPixels(command.bitbltbuf.dpsm, m_transferState.totalPixels);
        const uint32_t alignedBytes = (totalBytes + 3u) & ~3u;
        if (command.bitbltbuf.dpsm == GS_PSM_CT32 &&
            alignedBytes > 0u && alignedBytes <= kStagingBytes / 4u &&
            command.trxreg.rrw > 0u && command.trxreg.rrw <= 1023u &&
            command.trxreg.rrh > 0u && command.trxreg.rrh <= 1023u &&
            command.trxpos.dsax < 2048u && command.trxpos.dsay < 2048u)
        {
            if (m_cpuVramDirtyForGpu)
                syncCpuToGpuUnlocked();
            if (m_stagingOffset + alignedBytes > kStagingBytes)
                submitPendingUnlocked(false, false);
            m_activeTransferStagingOff = m_stagingOffset;
            m_activeTransferStagingBytes = 0u;
            m_stagingOffset += alignedBytes;
            m_activeTransferContiguous = true;
        }
        return;
    }

    if (command.direction == 2u)
    {
        const uint32_t total = m_transferState.totalPixels;
        if (total == 0u)
        {
            m_transferState.direction = 3u;
            return;
        }
        const uint32_t sbw = std::max<uint32_t>(command.bitbltbuf.sbw, 1u);
        const uint32_t dbw = std::max<uint32_t>(command.bitbltbuf.dbw, 1u);
        const uint32_t rrw = command.trxreg.rrw;
        const uint32_t rrh = command.trxreg.rrh;
        uint32_t srcFirst = 0u, srcLast = 0u, dstFirst = 0u, dstLast = 0u;
        computePsmPageRange(command.bitbltbuf.spsm, command.bitbltbuf.sbp, sbw,
                            command.trxpos.ssax, command.trxpos.ssay,
                            command.trxpos.ssax + rrw - 1u, command.trxpos.ssay + rrh - 1u,
                            srcFirst, srcLast);
        computePsmPageRange(command.bitbltbuf.dpsm, command.bitbltbuf.dbp, dbw,
                            command.trxpos.dsax, command.trxpos.dsay,
                            command.trxpos.dsax + rrw - 1u, command.trxpos.dsay + rrh - 1u,
                            dstFirst, dstLast);
        PageMask srcRange{}, dstRange{};
        setPageRange(srcRange, srcFirst, srcLast);
        setPageRange(dstRange, dstFirst, dstLast);
        bool overlaps = masksOverlap(srcRange, dstRange);
        if (overlaps &&
            hdWriteFnForPsm(command.bitbltbuf.spsm) != nullptr &&
            hdWriteFnForPsm(command.bitbltbuf.dpsm) != nullptr &&
            command.trxpos.ssax + rrw <= 2048u && command.trxpos.ssay + rrh <= 2048u &&
            command.trxpos.dsax + rrw <= 2048u && command.trxpos.dsay + rrh <= 2048u)
        {
            BlockMask srcBlocks{}, dstBlocks{};
            stampBlockRect(command.bitbltbuf.spsm, command.bitbltbuf.sbp, sbw,
                           static_cast<int32_t>(command.trxpos.ssax), static_cast<int32_t>(command.trxpos.ssay),
                           static_cast<int32_t>(command.trxpos.ssax + rrw - 1u), static_cast<int32_t>(command.trxpos.ssay + rrh - 1u),
                           &srcBlocks);
            stampBlockRect(command.bitbltbuf.dpsm, command.bitbltbuf.dbp, dbw,
                           static_cast<int32_t>(command.trxpos.dsax), static_cast<int32_t>(command.trxpos.dsay),
                           static_cast<int32_t>(command.trxpos.dsax + rrw - 1u), static_cast<int32_t>(command.trxpos.dsay + rrh - 1u),
                           &dstBlocks);
            overlaps = false;
            for (size_t i = 0u; i < srcBlocks.size(); ++i)
            {
                if ((srcBlocks[i] & dstBlocks[i]) != 0u)
                {
                    overlaps = true;
                    break;
                }
            }
        }
        if (g_stats.on)
        {
            g_hw.read(2, srcFirst, srcLast);
            g_hw.overwrite(dstFirst, dstLast);
            g_hwb.transfer(2, command.bitbltbuf.spsm, command.bitbltbuf.sbp, command.bitbltbuf.sbw, int(command.trxpos.ssax),
                           int(command.trxpos.ssay), command.bitbltbuf.dpsm, command.bitbltbuf.dbp, command.bitbltbuf.dbw,
                           int(command.trxpos.dsax), int(command.trxpos.dsay), int(rrw), int(rrh));
        }
        if (m_cpuVramDirtyForGpu)
            syncCpuToGpuUnlocked();
        auto noteLocalCopyHazard = [&]() {
            if (!ps2post::smoothMotion.load(std::memory_order_relaxed))
                return;
            bool srcFromGpu = false;
            if (command.trxpos.ssax + rrw <= 2048u && command.trxpos.ssay + rrh <= 2048u)
            {
                BlockMask sBlk{};
                stampBlockRect(command.bitbltbuf.spsm, command.bitbltbuf.sbp, sbw,
                               static_cast<int32_t>(command.trxpos.ssax), static_cast<int32_t>(command.trxpos.ssay),
                               static_cast<int32_t>(command.trxpos.ssax + rrw - 1u),
                               static_cast<int32_t>(command.trxpos.ssay + rrh - 1u), &sBlk);
                for (uint32_t p = srcFirst; p <= srcLast && p < 512u && !srcFromGpu; ++p)
                    srcFromGpu = (m_redrawGpuWrittenBlocks[p] & sBlk[p]) != 0u;
            }
            else
            {
                for (uint32_t p = srcFirst; p <= srcLast && p < 512u && !srcFromGpu; ++p)
                    srcFromGpu = m_redrawGpuWrittenBlocks[p] != 0u;
            }
            redrawNoteTransferWriteUnlocked(command.bitbltbuf.dpsm, command.bitbltbuf.dbp, dbw,
                                            command.trxpos.dsax, command.trxpos.dsay, rrw, rrh, 0u,
                                            rrw * rrh, srcFromGpu);
        };
        if (overlaps)
        {
            PageMask dst{};
            if (!computePsmPageMask(command.bitbltbuf.dpsm, command.bitbltbuf.dbp, dbw, command.trxpos.dsax,
                                    command.trxpos.dsay, command.trxpos.dsax + rrw - 1u,
                                    command.trxpos.dsay + rrh - 1u, dst))
                setPageRange(dst, dstFirst, dstLast);
            syncGpuToCpuUnlocked();
            m_cpuFallback.BeginTransfer(command);
            m_transferState = m_cpuFallback.GetTransferSnapshot();
            // Upload only the modified destination pages so unrelated HW targets and caches stay scaled.
            uploadCpuVramPagesUnlocked(dst);
            const size_t cmdsBefore = m_cmds.size();
            invalidateScaledPagesUnlocked(dst);
            if (m_cmds.size() > cmdsBefore)
            {
                mergeMasks(m_cmdWritePages, dst);
                mergeMasks(m_gpuWritePages, dst);
            }
            if (m_hwRaster || m_uiRaster || !m_drawTagHashes.empty())
                hwPagesWrittenUnlocked(dst, 2u);
            noteLocalCopyHazard();
            trackLocalCopyUploadRectsUnlocked(command);
            if (shadowMirrorActiveUnlocked())
            {
                const bool dstInRange = (command.trxpos.dsax + rrw <= 2048u && command.trxpos.dsay + rrh <= 2048u);
                if (dstInRange)
                {
                    BlockMask dstBlk{};
                    stampBlockRect(command.bitbltbuf.dpsm, command.bitbltbuf.dbp, dbw,
                                   static_cast<int32_t>(command.trxpos.dsax), static_cast<int32_t>(command.trxpos.dsay),
                                   static_cast<int32_t>(command.trxpos.dsax + rrw - 1u), static_cast<int32_t>(command.trxpos.dsay + rrh - 1u),
                                   &dstBlk);
                    hdInvalidatePatchCacheUnlocked(dst, &dstBlk);
                }
                else
                {
                    hdInvalidatePatchCacheUnlocked(dst, nullptr);
                }
                for (uint32_t w = 0u; w < dst.size(); ++w)
                    for (uint64_t bits = dst[w]; bits; bits &= bits - 1ull)
                    {
                        const uint32_t p = w * 64u + static_cast<uint32_t>(std::countr_zero(bits));
                        const size_t off = static_cast<size_t>(p) * kPageBytes;
                        std::memcpy(m_hdShadowVram.data() + off, m_vram + off, kPageBytes);
                        hdTouchShadowPagesUnlocked(p, p);
                        hdClearGpuWrittenRangeUnlocked(p, p);
                    }
            }
            return;
        }

        materializeDeferredUploadsUnlocked(srcFirst, srcLast, false);
        materializeDeferredUploadsUnlocked(dstFirst, dstLast, false);
        if ((!m_batchDraws.empty() || m_hwSplit || m_batchHw == 2) &&
            (maskOverlapsRange(m_batchWritePages, srcFirst, srcLast) ||
             maskOverlapsRange(m_batchWritePages, dstFirst, dstLast) ||
             maskOverlapsRange(m_batchReadPages, dstFirst, dstLast)))
        {
            statClose(kCloseCopy);
            closeTileBatchUnlocked();
        }
        PageMask dst{}; // the rows' pages, not the gaps between them (see emitUploadCmdUnlocked)
        if (!computePsmPageMask(command.bitbltbuf.dpsm, command.bitbltbuf.dbp, command.bitbltbuf.dbw, command.trxpos.dsax,
                                command.trxpos.dsay, command.trxpos.dsax + command.trxreg.rrw - 1u,
                                command.trxpos.dsay + command.trxreg.rrh - 1u, dst))
            setPageRange(dst, dstFirst, dstLast);
        if (tryHwLocalCopyUnlocked(command, dst))
        {
            noteLocalCopyHazard();
            trackLocalCopyUploadRectsUnlocked(command);
            hdMirrorLocalCopyUnlocked(command);
            m_transferState.copiedPixels = total;
            m_transferState.direction = 3u;
            return;
        }
        if (noPass1xUnlocked()) // the copy reads the source's 1x pages and keeps uncovered blocks of the destination's
        {
            PageMask needReduce{};
            bool any = false;
            if (maskOverlapsRange(m_dirty1x, srcFirst, srcLast))
                needReduce = filterPagesByBlockRectCached(m_blockFootprintCache, m_dirty1x, m_dirty1xBlocks, command.bitbltbuf.spsm,
                                                          command.bitbltbuf.sbp, std::max<uint32_t>(command.bitbltbuf.sbw, 1u),
                                                          static_cast<int32_t>(command.trxpos.ssax),
                                                          static_cast<int32_t>(command.trxpos.ssay),
                                                          static_cast<int32_t>(command.trxpos.ssax + command.trxreg.rrw - 1u),
                                                          static_cast<int32_t>(command.trxpos.ssay + command.trxreg.rrh - 1u), any);
            if (masksOverlap(m_dirty1x, dst))
            {
                BlockMask dstFull{};
                stampBlockRect(command.bitbltbuf.dpsm, command.bitbltbuf.dbp, std::max<uint32_t>(command.bitbltbuf.dbw, 1u),
                               static_cast<int32_t>(command.trxpos.dsax), static_cast<int32_t>(command.trxpos.dsay),
                               static_cast<int32_t>(command.trxpos.dsax + command.trxreg.rrw - 1u),
                               static_cast<int32_t>(command.trxpos.dsay + command.trxreg.rrh - 1u), nullptr, &dstFull);
                for (uint32_t w = 0u; w < dst.size(); ++w)
                    for (uint64_t bits = dst[w] & m_dirty1x[w]; bits; bits &= bits - 1ull)
                    {
                        const uint32_t page = w * 64u + static_cast<uint32_t>(std::countr_zero(bits));
                        if ((m_dirty1xBlocks[page] & ~dstFull[page]) != 0u)
                        {
                            needReduce[w] |= 1ull << (page & 63u);
                            any = true;
                        }
                        else
                        {
                            m_dirty1x[w] &= ~(1ull << (page & 63u));
                            m_dirty1xBlocks[page] = 0u;
                        }
                    }
            }
            if (any)
                reduceUnlocked(needReduce, kRCopy);
        }

        if (!m_deferredClutCmds.empty() && maskOverlapsRange(m_deferredClutReadPages, dstFirst, dstLast))
            flushDeferredClutsUnlocked(true);

        const bool needBarrier = maskOverlapsRange(m_gpuWritePages, srcFirst, srcLast) ||
                                 maskOverlapsRange(m_gpuWritePages, dstFirst, dstLast) ||
                                 maskOverlapsRange(m_gpuReadPages, dstFirst, dstLast);
        if (needBarrier)
        {
            m_gpuWritePages.fill(0ull);
            m_gpuReadPages.fill(0ull);
            m_gpuClutDirty = false;
        }

        PendingCmd cmd{};
        cmd.kind = CmdKind::Upload;
        cmd.barrierBefore = needBarrier;
        cmd.groupsX = (total + 63u) / 64u;
        cmd.transfer.mode = 1u;
        cmd.transfer.dbp = command.bitbltbuf.dbp;
        cmd.transfer.dbw = std::max<uint32_t>(command.bitbltbuf.dbw, 1u);
        cmd.transfer.dpsm = command.bitbltbuf.dpsm;
        cmd.transfer.dsax = command.trxpos.dsax;
        cmd.transfer.dsay = command.trxpos.dsay;
        cmd.transfer.rrw = command.trxreg.rrw;
        cmd.transfer.rrh = command.trxreg.rrh;
        cmd.transfer.pixelCount = total;
        cmd.transfer.dir = command.trxpos.dir;
        cmd.transfer.sbp = command.bitbltbuf.sbp;
        cmd.transfer.sbw = std::max<uint32_t>(command.bitbltbuf.sbw, 1u);
        cmd.transfer.spsm = command.bitbltbuf.spsm;
        cmd.transfer.ssax = command.trxpos.ssax;
        cmd.transfer.ssay = command.trxpos.ssay;
        m_cmds.push_back(cmd);
        setPageRange(m_gpuReadPages, srcFirst, srcLast);
        mergeMasks(m_gpuWritePages, dst);
        mergeMasks(m_cmdWritePages, dst);
        invalidateScaledPagesUnlocked(dst);
        if (m_hwRaster || m_uiRaster || !m_drawTagHashes.empty())
            hwPagesWrittenUnlocked(dst, 2u);
        noteLocalCopyHazard();
        trackLocalCopyUploadRectsUnlocked(command);
        hdMirrorLocalCopyUnlocked(command);

        m_transferState.copiedPixels = total;
        m_transferState.direction = 3u;
    }
    else if (command.direction == 1u)
    {
        if (hdActiveUnlocked() && command.trxpos.ssax == 0u && command.trxpos.ssay == 0u &&
            command.trxreg.rrw > 0u && command.trxreg.rrh > 0u &&
            command.trxreg.rrw <= 1024u && command.trxreg.rrh <= 1024u)
        {
            const HdReadbackRec rec{command.bitbltbuf.sbp, std::max<uint32_t>(command.bitbltbuf.sbw, 1u),
                                    command.trxreg.rrw, command.trxreg.rrh, command.bitbltbuf.spsm};
            bool updated = false;
            for (uint32_t i = 0u; i < m_hdReadbackCount; ++i)
            {
                if (m_hdReadbacks[i].sbp == rec.sbp && m_hdReadbacks[i].sbw == rec.sbw &&
                    m_hdReadbacks[i].spsm == rec.spsm && m_hdReadbacks[i].rrw == rec.rrw &&
                    m_hdReadbacks[i].rrh == rec.rrh)
                {
                    updated = true;
                    break;
                }
            }
            if (!updated)
            {
                m_hdReadbacks[m_hdReadbackNext] = rec;
                m_hdReadbackNext = (m_hdReadbackNext + 1u) % static_cast<uint32_t>(m_hdReadbacks.size());
                if (m_hdReadbackCount < static_cast<uint32_t>(m_hdReadbacks.size()))
                    ++m_hdReadbackCount;
            }
        }
        if (g_stats.on)
        {
            uint32_t p0 = 0u, p1 = 0u;
            computePsmPageRange(command.bitbltbuf.spsm, command.bitbltbuf.sbp, std::max<uint32_t>(command.bitbltbuf.sbw, 1u),
                                command.trxpos.ssax, command.trxpos.ssay, command.trxpos.ssax + command.trxreg.rrw - 1u,
                                command.trxpos.ssay + command.trxreg.rrh - 1u, p0, p1);
            g_hw.read(3, p0, p1);
            g_hwb.transfer(1, command.bitbltbuf.spsm, command.bitbltbuf.sbp, command.bitbltbuf.sbw, int(command.trxpos.ssax),
                           int(command.trxpos.ssay), 0u, 0u, 0u, 0, 0, int(command.trxreg.rrw), int(command.trxreg.rrh));
        }
        syncGpuToCpuUnlocked();
        m_cpuFallback.BeginTransfer(command);
        m_transferState = m_cpuFallback.GetTransferSnapshot();
    }
}

void GSVulkanBackend::UploadImage(const uint8_t *data, uint32_t sizeBytes)
{
    const TimeIn timed{kTUpload};
    std::lock_guard<std::mutex> lock(m_mutex);
    timed.locked();
    ps2x::prof::Scope profLock(ps2x::prof::PhaseGsLocked);
    if (data)
        captureEventUnlocked('U', data, sizeBytes);
    if (!data || sizeBytes == 0u || !m_vram || m_transferState.direction != 0u)
        return;
    const uint32_t rrw = m_transfer.trxreg.rrw;
    const uint32_t rrh = m_transfer.trxreg.rrh;
    const uint32_t totalPixels = m_transferState.totalPixels;
    if (rrw == 0u || rrh == 0u || totalPixels == 0u)
        return;

    const uint8_t dpsm = m_transfer.bitbltbuf.dpsm;
    const uint32_t remainingPixels = (m_transferState.copiedPixels < totalPixels)
                                         ? (totalPixels - m_transferState.copiedPixels)
                                         : 0u;
    if (remainingPixels == 0u)
        return;

    uint32_t pixelsInChunk = 0u;
    uint32_t bytesConsumed = 0u;
    switch (dpsm)
    {
    case GS_PSM_CT32:
    case GS_PSM_Z32:
        pixelsInChunk = std::min(remainingPixels, sizeBytes / 4u);
        bytesConsumed = pixelsInChunk * 4u;
        break;
    case GS_PSM_CT24:
    case GS_PSM_Z24:
        pixelsInChunk = std::min(remainingPixels, sizeBytes / 3u);
        bytesConsumed = pixelsInChunk * 3u;
        break;
    case GS_PSM_CT16:
    case GS_PSM_CT16S:
    case GS_PSM_Z16:
    case GS_PSM_Z16S:
        pixelsInChunk = std::min(remainingPixels, sizeBytes / 2u);
        bytesConsumed = pixelsInChunk * 2u;
        break;
    case GS_PSM_T8:
    case GS_PSM_T8H:
        pixelsInChunk = std::min(remainingPixels, sizeBytes);
        bytesConsumed = pixelsInChunk;
        break;
    case GS_PSM_T4:
    case GS_PSM_T4HL:
    case GS_PSM_T4HH:
        pixelsInChunk = std::min(remainingPixels, sizeBytes * 2u);
        bytesConsumed = (pixelsInChunk + 1u) / 2u;
        break;
    default:
        return;
    }

    if (pixelsInChunk == 0u)
        return;

    if (m_cpuVramDirtyForGpu)
        syncCpuToGpuUnlocked();

    const uint32_t startPixel = m_transferState.copiedPixels;
    const uint32_t copied = startPixel + pixelsInChunk;
    const uint32_t dsax = m_transfer.trxpos.dsax;
    const uint32_t dsay = m_transfer.trxpos.dsay;

    if (m_activeTransferContiguous)
    {
        std::memcpy(static_cast<uint8_t *>(m_cur.uploadStaging.mapped) + m_activeTransferStagingOff + m_activeTransferStagingBytes,
                    data, bytesConsumed);
        m_activeTransferStagingBytes += bytesConsumed;

        if (copied >= totalPixels)
        {
            m_activeTransferContiguous = false;
            const uint32_t dbp = m_transfer.bitbltbuf.dbp;
            const uint32_t dbw = std::max<uint32_t>(m_transfer.bitbltbuf.dbw, 1u);
            hdMirrorHostUploadUnlocked(dpsm, dbp, dbw, dsax, dsay, rrw, rrh, 0u, totalPixels,
                                       static_cast<const uint8_t *>(m_cur.uploadStaging.mapped) + m_activeTransferStagingOff);
            trackHostUploadRectsUnlocked(dpsm, dbp, dbw, dsax, dsay, rrw, rrh, 0u, totalPixels);
            redrawNoteTransferWriteUnlocked(dpsm, dbp, dbw, dsax, dsay, rrw, rrh, 0u, totalPixels, false);
            uint32_t firstPage = 0u, lastPage = 0u;
            computePsmPageRange(dpsm, dbp, dbw, dsax, dsay, dsax + rrw - 1u, dsay + rrh - 1u, firstPage, lastPage);

            // Defer small PSMCT32 scratch uploads (e.g., 16x8 / 16x16 foreground tiles) so sprites
            // sample directly from staging[] without VRAM WAR/RAW pipeline barriers.
            // Large uploads (e.g., FMV frames) go straight to VRAM.
            if (totalPixels <= 4096u)
            {
                // The words' hash, so a sprite drawn from them hits the texture cache while they repeat (the raster's
                // cache only: 0 is 'no hash').
                uint64_t hash = 0u;
                if (m_hwRaster)
                {
                    const uint8_t *words = static_cast<const uint8_t *>(m_cur.uploadStaging.mapped) + m_activeTransferStagingOff;
                    hash = mix64(m_activeTransferStagingBytes | uint64_t(dpsm) << 32u);
                    for (uint32_t i = 0; i + 8u <= m_activeTransferStagingBytes; i += 8u)
                    {
                        uint64_t w;
                        std::memcpy(&w, words + i, 8u);
                        hash = mix64(hash ^ w);
                    }
                    for (uint32_t i = m_activeTransferStagingBytes & ~7u; i < m_activeTransferStagingBytes; ++i)
                        hash = mix64(hash ^ words[i]);
                    hash |= 1u;
                }
                bool replaced = false;
                for (size_t i = 0u; i < m_deferredUploads.size(); )
                {
                    DeferredUpload &u = m_deferredUploads[i];
                    if (u.dbp == dbp && u.dbw == dbw && u.dpsm == dpsm &&
                        u.dsax == dsax && u.dsay == dsay && u.rrw == rrw && u.rrh == rrh)
                    {
                        u.stagingByteOffset = m_activeTransferStagingOff;
                        u.hash = hash;
                        replaced = true;
                        ++i;
                    }
                    else if (u.dbp == dbp && u.dbw == dbw && u.dpsm == dpsm &&
                             (dsax + rrw <= u.dsax || u.dsax + u.rrw <= dsax ||
                              dsay + rrh <= u.dsay || u.dsay + u.rrh <= dsay))
                    {
                        // Disjoint rectangle in the same texture buffer: keep both deferred!
                        ++i;
                    }
                    else if (u.firstPage <= lastPage && firstPage <= u.lastPage)
                    {
                        // Partially overlapping rect/page: materialize older upload first.
                        TransferPush tr{};
                        tr.mode = 0u;
                        tr.dbp = u.dbp; tr.dbw = u.dbw; tr.dpsm = u.dpsm;
                        tr.dsax = u.dsax; tr.dsay = u.dsay; tr.rrw = u.rrw; tr.rrh = u.rrh;
                        tr.startPixel = 0u; tr.pixelCount = u.totalPixels;
                        tr.stagingByteOffset = u.stagingByteOffset;
                        emitUploadCmdUnlocked(tr, (u.totalPixels + 63u) / 64u, u.firstPage, u.lastPage);
                        m_deferredUploads.erase(m_deferredUploads.begin() + static_cast<ptrdiff_t>(i));
                    }
                    else
                    {
                        ++i;
                    }
                }
                if (!replaced)
                {
                    if (m_deferredUploads.size() >= 16u)
                        materializeDeferredUploadsUnlocked(0u, 511u, true);
                    m_deferredUploads.push_back({dbp, dbw, dpsm, dsax, dsay, rrw, rrh,
                                                 m_activeTransferStagingOff, totalPixels, firstPage, lastPage, hash});
                }
            }
            else
            {
                materializeDeferredUploadsUnlocked(firstPage, lastPage, false);
                TransferPush tr{};
                tr.mode = 0u;
                tr.dbp = dbp; tr.dbw = dbw; tr.dpsm = dpsm;
                tr.dsax = dsax; tr.dsay = dsay; tr.rrw = rrw; tr.rrh = rrh;
                tr.startPixel = 0u; tr.pixelCount = totalPixels;
                tr.stagingByteOffset = m_activeTransferStagingOff;
                emitUploadCmdUnlocked(tr, (totalPixels + 63u) / 64u, firstPage, lastPage);
            }
        }
    }
    else
    {
        const uint32_t alignedBytes = (bytesConsumed + 3u) & ~3u;
        if (m_stagingOffset + alignedBytes > kStagingBytes)
        {
            submitPendingUnlocked(false, false);
            if (alignedBytes > kStagingBytes)
                return;
        }
        const uint32_t stagingOff = m_stagingOffset;
        std::memcpy(static_cast<uint8_t *>(m_cur.uploadStaging.mapped) + stagingOff, data, bytesConsumed);
        if (alignedBytes > bytesConsumed)
            std::memset(static_cast<uint8_t *>(m_cur.uploadStaging.mapped) + stagingOff + bytesConsumed, 0, alignedBytes - bytesConsumed);
        m_stagingOffset += alignedBytes;

        const uint32_t endPixel = copied - 1u;
        const uint32_t y0 = dsay + (startPixel / rrw);
        const uint32_t y1 = dsay + (endPixel / rrw);
        uint32_t firstPage = 0u, lastPage = 0u;
        computePsmPageRange(dpsm, m_transfer.bitbltbuf.dbp, m_transfer.bitbltbuf.dbw,
                            dsax, y0, dsax + rrw - 1u, y1, firstPage, lastPage);
        materializeDeferredUploadsUnlocked(firstPage, lastPage, false);

        TransferPush tr{};
        tr.mode = 0u;
        tr.dbp = m_transfer.bitbltbuf.dbp;
        tr.dbw = std::max<uint32_t>(m_transfer.bitbltbuf.dbw, 1u);
        tr.dpsm = dpsm;
        tr.dsax = dsax;
        tr.dsay = dsay;
        tr.rrw = rrw;
        tr.rrh = rrh;
        tr.startPixel = startPixel;
        tr.pixelCount = pixelsInChunk;
        tr.stagingByteOffset = stagingOff;
        emitUploadCmdUnlocked(tr, (pixelsInChunk + 63u) / 64u, firstPage, lastPage);
        hdMirrorHostUploadUnlocked(dpsm, m_transfer.bitbltbuf.dbp,
                                   std::max<uint32_t>(m_transfer.bitbltbuf.dbw, 1u),
                                   dsax, dsay, rrw, rrh, startPixel, pixelsInChunk, data);
        trackHostUploadRectsUnlocked(dpsm, m_transfer.bitbltbuf.dbp,
                                     std::max<uint32_t>(m_transfer.bitbltbuf.dbw, 1u),
                                     dsax, dsay, rrw, rrh, startPixel, pixelsInChunk);
        redrawNoteTransferWriteUnlocked(dpsm, m_transfer.bitbltbuf.dbp,
                                        std::max<uint32_t>(m_transfer.bitbltbuf.dbw, 1u),
                                        dsax, dsay, rrw, rrh, startPixel, pixelsInChunk, false);
    }

    m_transferState.copiedPixels = copied;
    if (copied >= totalPixels)
    {
        m_transferState.direction = 3u;
        m_transferState.totalPixels = 0u;
    }
    else
    {
        m_transferState.x = dsax + (copied % rrw);
        m_transferState.y = dsay + (copied / rrw);
    }
}

// Capture (PS2X_GS_CAPTURE): per frame the 1x VRAM ('V') and CLUT state ('K': 1024 bytes + CBP cache) at the first
// event, then CLUT loads ('C': TEX0 + TEXCLUT), transfers ('T' command, 'U' data) and draws ('B') in order.
void GSVulkanBackend::captureEventUnlocked(char tag, const void *data, uint32_t size) const
{
    if (!g_cap.active())
        return;
    if (!g_cap.snapped)
    {
        syncGpuToCpuUnlocked();
        waitForInFlightUnlocked();
        g_cap.record('V', m_vram, kVramBytes);
        std::array<uint8_t, 1024 + 8> clut{};
        readClutUnlocked(clut.data());
        std::memcpy(clut.data() + 1024, m_clutCbp.data(), 8);
        g_cap.record('K', clut.data(), static_cast<uint32_t>(clut.size()));
        g_cap.snapped = true;
    }
    g_cap.record(tag, data, size);
}

void GSVulkanBackend::SetSeparateUiMode(GSSeparateUiMode mode)
{
    m_separateUiMode.store(mode, std::memory_order_relaxed);
}

void GSVulkanBackend::SetSeparateUiChecker(bool (*fn)())
{
    m_separateUiChecker.store(fn, std::memory_order_relaxed);
}

void GSVulkanBackend::SetMovieActiveChecker(bool (*fn)())
{
    m_movieActiveChecker.store(fn, std::memory_order_relaxed);
}

void GSVulkanBackend::SetUiFallbackHeuristic(bool enabled)
{
    std::lock_guard<std::mutex> lock(m_mutex);
    m_uiFallbackHeuristic = enabled;
}

void GSVulkanBackend::RegisterDrawTagTextureHash(uint64_t hash, GSDrawTag tag)
{
    if (hash == 0u)
        return;
    std::lock_guard<std::mutex> lock(m_mutex);
    if (m_hdShadowVram.size() != kVramBytes)
    {
        m_hdShadowVram.assign(kVramBytes, 0u);
        if (m_vram)
        {
            if (!m_cmds.empty() || !m_batchDraws.empty() || m_batchHw == 2 || !m_deferredUploads.empty() ||
                m_activeTransferContiguous)
                submitPendingUnlocked(false, true);
            waitForInFlightUnlocked();
            syncGpuToCpuUnlocked();
            std::memcpy(m_hdShadowVram.data(), m_vram, kVramBytes);
            if (m_clutGpu.buffer)
                readClutUnlocked(m_hdShadowClut.data());
        }
        m_drawTagGpuWrittenPages.fill(0ull);
        hdResetShadowCacheUnlocked();
    }
    m_drawTagHashes[hash] = tag;
}

void GSVulkanBackend::ClearDrawTagTextureHashes()
{
    std::lock_guard<std::mutex> lock(m_mutex);
    m_drawTagHashes.clear();
    m_drawTagHashCache.clear();
}

ps2gs::HdWidescreenResidency GSVulkanBackend::QueryWidescreenBackdrop(uint64_t canonicalKey, bool requestIfMissing) const
{
    if (canonicalKey == 0u)
        return {};
    std::lock_guard<std::mutex> lock(m_mutex);
    if (!hdActiveUnlocked() || m_scale.load(std::memory_order_relaxed) <= 1u || !m_hwRaster || !m_hdMgr)
        return {};
    return requestIfMissing ? m_hdMgr->widescreenLookupOrRequest(canonicalKey)
                            : m_hdMgr->widescreenLookupResident(canonicalKey);
}

std::shared_ptr<const GSEteDepthMap> GSVulkanBackend::QueryEteDepth(uint64_t canonicalKey) const
{
    if (canonicalKey == 0u)
        return nullptr;
    std::lock_guard<std::mutex> lock(m_mutex);
    if (!m_hdMgr || !m_hdMgr->active())
        return nullptr;
    return m_hdMgr->depthLookupOrRequest(canonicalKey);
}

bool GSVulkanBackend::HasEteDepthEntry(uint64_t canonicalKey) const
{
    if (canonicalKey == 0u)
        return false;
    std::lock_guard<std::mutex> lock(m_mutex);
    if (!m_hdMgr || !m_hdMgr->active())
        return false;
    return m_hdMgr->hasDepthEntry(canonicalKey);
}

void GSVulkanBackend::QueryEteLights(uint64_t canonicalKey, std::vector<GSSceneLight> &out) const
{
    if (canonicalKey == 0u)
        return;
    std::lock_guard<std::mutex> lock(m_mutex);
    if (!m_hdMgr || !m_hdMgr->active())
        return;
    m_hdMgr->queryLights(canonicalKey, out);
}

void GSVulkanBackend::TouchHdLayerTag(uint8_t layerTag)
{
    if ((layerTag & 0x80u) == 0u)
        return;
    std::lock_guard<std::mutex> lock(m_mutex);
    const uint32_t bit = 1u << (layerTag & 0x0Fu);
    if ((layerTag & 0x40u) != 0u)
        m_hdTouchedBc7Mask |= bit;
    else
        m_hdTouchedRgbaMask |= bit;
}

bool GSVulkanBackend::movieActiveUnlocked() const
{
    bool (*const checker)() = m_movieActiveChecker.load(std::memory_order_relaxed);
    return checker ? checker() : false;
}

bool GSVulkanBackend::uiSeparationActiveUnlocked() const
{
#if PS2X_GS_HW
    if (!m_device || !m_hwCapable)
    {
        if (m_device && m_separateUiMode.load(std::memory_order_relaxed) == GSSeparateUiMode::On)
        {
            static bool warned = false;
            if (!warned)
            {
                warned = true;
                std::cerr << "[gs:ui] Separate UI = On unavailable: device lacks dual-source blend / HW raster capability"
                          << std::endl;
            }
        }
        return false;
    }
    if (movieActiveUnlocked())
        return false;
    const GSSeparateUiMode mode = m_separateUiMode.load(std::memory_order_relaxed);
    if (mode == GSSeparateUiMode::Off)
        return false;
    if (mode == GSSeparateUiMode::On)
        return true;
    bool (*const checker)() = m_separateUiChecker.load(std::memory_order_relaxed);
    return checker ? checker() : false;
#else
    return false;
#endif
}

gshw::Raster *GSVulkanBackend::ensureUiRasterUnlocked() const
{
#if PS2X_GS_HW
    if (m_hwRaster)
        return m_hwRaster.get();
    if (!m_hwCapable || !m_device)
        return nullptr;
    if (!m_uiRaster)
    {
        std::string why;
        const uint32_t scale = std::clamp(m_scale.load(std::memory_order_relaxed), 1u, 8u);
        m_uiRaster = gshw::Raster::Create(reinterpret_cast<void *>(m_vk.vkGetInstanceProcAddr), m_instance,
                                          m_physicalDevice, m_device, scale, kHwImageW, kHwImageH, why,
                                          m_anisotropyCapable, m_bcCapable, m_extDynState1, m_extDynState3,
                                          static_cast<uint32_t>(m_texFilter), m_texAnisotropy);
        if (!m_uiRaster)
        {
            static bool warned = false;
            if (!warned)
            {
                warned = true;
                std::cerr << "[gs:ui] UI rasterizer unavailable: " << why << std::endl;
            }
            return nullptr;
        }
        m_uiRaster->setTextureFilter(static_cast<uint32_t>(m_texFilter), m_texAnisotropy);
    }
    return m_uiRaster.get();
#else
    return nullptr;
#endif
}

void GSVulkanBackend::noteHdrDrawUnlocked(const GSPrimitiveBatch &batch,
                                          uint32_t fbpBlock,
                                          int32_t x0,
                                          int32_t y0,
                                          int32_t x1,
                                          int32_t y1) const
{
    if (!ps2post::hdrActive.load(std::memory_order_relaxed) || ps2post::hdrLightsValue() <= 0.0f)
        return;
    if (x1 <= x0 || y1 <= y0 || batch.vertexCount == 0u)
        return;

    const GSDrawState &st = batch.state;
    const GSContext &ctx = st.context;
    const GSDrawTag tag = st.drawTag;
    if (tag == GSDrawTag::Ui)
        return;

    // GS sprites and non-IIP primitives are flat-shaded from their provoking last vertex.
    const bool flatShade = !st.prim.iip || st.prim.type == GS_PRIM_SPRITE;
    const uint8_t firstVert = flatShade ? static_cast<uint8_t>(batch.vertexCount - 1u) : 0u;

    // An opaque or heavy-alpha Background/Transition cover hides additive lights previously drawn on this target.
    if (tag == GSDrawTag::Background || tag == GSDrawTag::Transition)
    {
        const uint32_t a = static_cast<uint32_t>(ctx.alpha & 3u);
        const uint32_t b = static_cast<uint32_t>((ctx.alpha >> 2u) & 3u);
        const uint32_t c = static_cast<uint32_t>((ctx.alpha >> 4u) & 3u);
        const uint32_t d = static_cast<uint32_t>((ctx.alpha >> 6u) & 3u);
        bool opaqueCover = !st.prim.abe;
        if (!opaqueCover && a == 0u && b == 1u && d == 1u)
        {
            uint8_t minAlpha = 255u;
            if (c == 2u)
            {
                minAlpha = static_cast<uint8_t>((ctx.alpha >> 32u) & 0xFFu);
            }
            else if (c == 0u)
            {
                for (uint8_t i = firstVert; i < batch.vertexCount; ++i)
                    minAlpha = std::min(minAlpha, batch.vertices[i].a);
            }
            opaqueCover = (minAlpha >= 112u);
        }
        if (opaqueCover)
        {
            std::erase_if(m_hdrLights, [&](const PendingHdrLight &l) {
                return l.fbpBlock == fbpBlock && l.x0 >= x0 && l.y0 >= y0 && l.x1 <= x1 && l.y1 <= y1;
            });
        }
        return;
    }

    if (tag != GSDrawTag::Scene || !st.prim.abe)
        return;

    // Additive blend in PS2 GS: ((A - B) * C >> 7) + D with A=Cs(0), B=0(2), D=Cd(1).
    const uint32_t a = static_cast<uint32_t>(ctx.alpha & 3u);
    const uint32_t b = static_cast<uint32_t>((ctx.alpha >> 2u) & 3u);
    const uint32_t c = static_cast<uint32_t>((ctx.alpha >> 4u) & 3u);
    const uint32_t d = static_cast<uint32_t>((ctx.alpha >> 6u) & 3u);
    if (a != 0u || b != 2u || d != 1u)
        return;

    // Exclude full-screen framebuffer self-samples (e.g. screen-wide capture blur passes).
    const int32_t spanW = x1 - x0;
    const int32_t spanH = y1 - y0;
    if (st.prim.tme && isKnownDisplayFbpUnlocked(ctx.tex0.tbp0) && spanW >= 320 && spanH >= 180)
        return;

    uint8_t maxA = 0u;
    uint8_t maxR = 0u, maxG = 0u, maxB = 0u;
    uint8_t minR = 255u, minG = 255u, minB = 255u;
    for (uint8_t i = firstVert; i < batch.vertexCount; ++i)
    {
        const GSVertex &v = batch.vertices[i];
        maxA = std::max(maxA, v.a);
        maxR = std::max(maxR, v.r);
        maxG = std::max(maxG, v.g);
        maxB = std::max(maxB, v.b);
        minR = std::min(minR, v.r);
        minG = std::min(minG, v.g);
        minB = std::min(minB, v.b);
    }

    float factor = 1.0f;
    if (c == 0u)
    {
        if (st.pabe && (maxA & 0x80u) == 0u)
            return;
        factor = static_cast<float>(maxA) / 128.0f;
    }
    else if (c == 2u)
    {
        const uint32_t fix = static_cast<uint32_t>((ctx.alpha >> 32u) & 0xFFu);
        factor = static_cast<float>(fix) / 128.0f;
    }
    if (factor <= 0.01f)
        return;

    const bool decalTex = st.prim.tme && ctx.tex0.tfx == 1u;
    const float rgbDenom = st.prim.tme ? 128.0f : 255.0f;
    const float rf = decalTex ? 1.0f : std::clamp(static_cast<float>(maxR) / rgbDenom, 0.0f, 1.0f);
    const float gf = decalTex ? 1.0f : std::clamp(static_cast<float>(maxG) / rgbDenom, 0.0f, 1.0f);
    const float bf = decalTex ? 1.0f : std::clamp(static_cast<float>(maxB) / rgbDenom, 0.0f, 1.0f);
    const float mx = std::max({rf, gf, bf});
    if (mx * factor < 0.04f)
        return; // near-black additive draw adds nothing

    if (!decalTex)
    {
        const float rMin = std::clamp(static_cast<float>(minR) / rgbDenom, 0.0f, 1.0f);
        const float gMin = std::clamp(static_cast<float>(minG) / rgbDenom, 0.0f, 1.0f);
        const float bMin = std::clamp(static_cast<float>(minB) / rgbDenom, 0.0f, 1.0f);
        const float mn = std::min({rMin, gMin, bMin});
        if (mx * factor < 0.4f && (mx - mn) < 0.5f * mx)
            return; // dim grey dust/smoke (matches BoF4 emit_dim_grey)
    }

    if (m_hdrLights.size() >= 1024u)
        return;
    m_hdrLights.push_back({fbpBlock, x0, y0, x1, y1});
}

std::vector<GSHdrLightBox> GSVulkanBackend::collectHdrLightsUnlocked(uint32_t srcBlock,
                                                                     uint32_t dispBlock,
                                                                     int32_t originX,
                                                                     int32_t originY,
                                                                     uint32_t width,
                                                                     uint32_t height) const
{
    std::vector<GSHdrLightBox> out;
    if (m_hdrLights.empty() || width == 0u || height == 0u)
        return out;

    struct Box
    {
        float x0, y0, x1, y1;
    };
    std::vector<Box> clusters;
    clusters.reserve(64u);
    const float fw = static_cast<float>(width);
    const float fh = static_cast<float>(height);
    constexpr size_t kMaxClusters = 128u;

    for (const PendingHdrLight &l : m_hdrLights)
    {
        if (l.fbpBlock != srcBlock && l.fbpBlock != dispBlock)
            continue;
        const float x0 = std::clamp(static_cast<float>(l.x0 - originX), 0.0f, fw);
        const float y0 = std::clamp(static_cast<float>(l.y0 - originY), 0.0f, fh);
        const float x1 = std::clamp(static_cast<float>(l.x1 - originX), 0.0f, fw);
        const float y1 = std::clamp(static_cast<float>(l.y1 - originY), 0.0f, fh);
        if (x1 <= x0 || y1 <= y0)
            continue;

        bool merged = false;
        for (Box &c : clusters)
        {
            if (x0 <= c.x1 + 2.0f && x1 >= c.x0 - 2.0f &&
                y0 <= c.y1 + 2.0f && y1 >= c.y0 - 2.0f)
            {
                c.x0 = std::min(c.x0, x0);
                c.y0 = std::min(c.y0, y0);
                c.x1 = std::max(c.x1, x1);
                c.y1 = std::max(c.y1, y1);
                merged = true;
                break;
            }
        }
        if (!merged && clusters.size() < kMaxClusters)
            clusters.push_back({x0, y0, x1, y1});
    }

    for (bool again = true; again;)
    {
        again = false;
        for (size_t a = 0u; a < clusters.size(); ++a)
        {
            for (size_t b = a + 1u; b < clusters.size(); ++b)
            {
                if (clusters[b].x0 > clusters[a].x1 + 2.0f || clusters[b].x1 < clusters[a].x0 - 2.0f ||
                    clusters[b].y0 > clusters[a].y1 + 2.0f || clusters[b].y1 < clusters[a].y0 - 2.0f)
                    continue;
                clusters[a].x0 = std::min(clusters[a].x0, clusters[b].x0);
                clusters[a].y0 = std::min(clusters[a].y0, clusters[b].y0);
                clusters[a].x1 = std::max(clusters[a].x1, clusters[b].x1);
                clusters[a].y1 = std::max(clusters[a].y1, clusters[b].y1);
                clusters[b] = clusters.back();
                clusters.pop_back();
                again = true;
                --b;
            }
        }
    }

    const float invW = 1.0f / fw;
    const float invH = 1.0f / fh;
    out.reserve(clusters.size());
    for (const Box &c : clusters)
        out.push_back({c.x0 * invW, c.y0 * invH, c.x1 * invW, c.y1 * invH});
    return out;
}

GSDrawTag GSVulkanBackend::classifyBatchDrawTagUnlocked(const GSPrimitiveBatch &batch) const
{
    const GSDrawState &st = batch.state;
    // Signal 1: Game profile explicit hook.
    if (st.drawTagExplicit)
        return st.drawTag;
    if (m_drawTagHashes.empty() && !m_uiFallbackHeuristic)
        return GSDrawTag::Scene;

    const GSContext &ctx = st.context;
    // Signal 2: Registered font/UI atlas texture hash.
    if (st.prim.tme && !m_drawTagHashes.empty() && m_vram)
    {
        const uint32_t origW = std::max<uint32_t>(st.textureWidth, 1u);
        const uint32_t origH = std::max<uint32_t>(st.textureHeight, 1u);
        const uint64_t clutSig = hwClutReadSigUnlocked(ctx.tex0.psm, ctx.tex0.cpsm, ctx.tex0.csa);
        const HwTexKey ck{ctx.tex0.tbp0, packTexMeta(ctx.tex0) & 0x07FF8FFFu,
                          origW | (origH << 16u), packTexa(st.texa),
                          origW, origH, static_cast<uint32_t>(clutSig), static_cast<uint32_t>(clutSig >> 32u)};
        uint32_t first = 0u, last = 0u;
        computePsmPageRange(ctx.tex0.psm, ctx.tex0.tbp0, std::max<uint32_t>(ctx.tex0.tbw, 1u), 0u, 0u,
                            origW - 1u, origH - 1u, first, last);
        uint64_t texHash = 0u;
        bool cacheHit = false;
        if (auto it = m_drawTagHashCache.find(ck); it != m_drawTagHashCache.end())
        {
            bool fresh = true;
            for (uint32_t p = first; fresh && p <= last && p - first < 512u; ++p)
                fresh = m_hwPageGen[p & 511u] <= it->second.first;
            if (fresh)
            {
                texHash = it->second.second;
                cacheHit = true;
            }
        }
        if (!cacheHit)
        {
            const uint8_t *vramSrc = shadowMirrorActiveUnlocked() ? m_hdShadowVram.data() : m_vram;
            if (maskOverlapsRange(m_drawTagGpuWrittenPages, first, last))
            {
                syncGpuToCpuUnlocked();
                vramSrc = m_vram;
            }
            const uint8_t *clutSrc = shadowMirrorActiveUnlocked() ? m_hdShadowClut.data() : nullptr;
            std::array<uint8_t, 1024> clut{};
            if (!clutSrc)
            {
                readClutUnlocked(clut.data());
                clutSrc = clut.data();
            }
            texHash = ps2gs::computeCanonicalTextureKeyFromVram(
                vramSrc, clutSrc, ctx.tex0.tbp0, std::max<uint32_t>(ctx.tex0.tbw, 1u), ctx.tex0.psm,
                origW, origH, ctx.tex0.cpsm, ctx.tex0.csm, ctx.tex0.csa, m_hdScratchRgba);
            m_drawTagHashCache[ck] = {m_hwGenTick, texHash};
        }
        if (texHash != 0u)
        {
            if (const auto tagIt = m_drawTagHashes.find(texHash); tagIt != m_drawTagHashes.end())
                return tagIt->second;
        }
    }

    // Signal 3: Conservative generic GS heuristic for untagged 2D textured HUD sprites when active.
    const uint32_t fbpBlock = GSInternal::framePageBaseToBlock(ctx.frame.fbp);
    if (m_uiFallbackHeuristic && st.prim.type == GS_PRIM_SPRITE && st.prim.tme && !st.prim.iip && st.prim.fst &&
        batch.vertexCount >= 2u && canRouteToUiPlaneUnlocked(st, fbpBlock))
    {
        const uint64_t t = ctx.test;
        const bool zte = ((t >> 16u) & 1u) != 0u;
        const uint32_t ztst = zte ? static_cast<uint32_t>((t >> 17u) & 3u) : 1u;
        const bool nonDepth = ctx.zbuf.zmask || !zte || ztst == 1u;
        bool samplesRenderTarget = isKnownDisplayFbpUnlocked(ctx.tex0.tbp0);
        if (!samplesRenderTarget && m_hwRaster)
        {
            for (int i = 0; i < gshw::kTargets; ++i)
            {
                if (m_hwTargets[i].used && m_hwTargets[i].bp == ctx.tex0.tbp0)
                {
                    samplesRenderTarget = true;
                    break;
                }
            }
        }
        if (!samplesRenderTarget)
        {
            uint32_t t0 = 0u, t1 = 0u;
            int32_t texExtW = 0, texExtH = 0;
            texBlockExtent(st, texExtW, texExtH);
            computePsmPageRange(ctx.tex0.psm, ctx.tex0.tbp0, std::max<uint32_t>(ctx.tex0.tbw, 1u), 0u, 0u,
                                static_cast<uint32_t>(std::max(texExtW - 1, 0)),
                                static_cast<uint32_t>(std::max(texExtH - 1, 0)), t0, t1);
            if (maskOverlapsRange(m_drawTagGpuWrittenPages, t0, t1) || maskOverlapsRange(m_batchWritePages, t0, t1))
                samplesRenderTarget = true;
        }
        if (nonDepth && !samplesRenderTarget)
        {
            const int x0 = GSInternal::spriteEdge(batch.vertices[0].x, ctx.xyoffset.ofx);
            const int y0 = GSInternal::spriteEdge(batch.vertices[0].y, ctx.xyoffset.ofy);
            const int x1 = GSInternal::spriteEdge(batch.vertices[1].x, ctx.xyoffset.ofx);
            const int y1 = GSInternal::spriteEdge(batch.vertices[1].y, ctx.xyoffset.ofy);
            const int spanX = std::abs(x1 - x0);
            const int spanY = std::abs(y1 - y0);
            // Exclude full-screen quads (FMV video plates, fades, backdrop layers) from heuristic UI tagging.
            if (spanX > 0 && spanY > 0 && (spanX < 320 || spanY < 180))
                return GSDrawTag::Ui;
        }
    }
    return GSDrawTag::Scene;
}

void GSVulkanBackend::Submit(const GSPrimitiveBatch &batch)
{
    const TimeIn timed{kTSubmit};
    std::lock_guard<std::mutex> lock(m_mutex);
    timed.locked();
    ps2x::prof::Scope profLock(ps2x::prof::PhaseGsLocked);
    if (!m_vram || batch.vertexCount == 0u)
        return;

    static_assert(std::is_trivially_copyable_v<GSPrimitiveBatch>);
    alignas(GSPrimitiveBatch) unsigned char localBatchStorage[sizeof(GSPrimitiveBatch)];
    const GSPrimitiveBatch *submitBatch = &batch;
    const GSDrawTag resolvedTag = classifyBatchDrawTagUnlocked(batch);
    m_frameDrawTagMask |= drawTagBit(resolvedTag);
    if (resolvedTag != batch.state.drawTag)
    {
        auto *localBatch = std::launder(static_cast<GSPrimitiveBatch *>(
            std::memcpy(localBatchStorage, &batch, sizeof(GSPrimitiveBatch))));
        localBatch->state.drawTag = resolvedTag;
        submitBatch = localBatch;
    }

    captureEventUnlocked('B', submitBatch, static_cast<uint32_t>(sizeof(*submitBatch)));

    switch (submitBatch->state.prim.type)
    {
    case GS_PRIM_SPRITE:
        recordSpriteUnlocked(*submitBatch);
        break;
    case GS_PRIM_TRIANGLE:
    case GS_PRIM_TRISTRIP:
    case GS_PRIM_TRIFAN:
        recordTriangleUnlocked(*submitBatch);
        break;
    case GS_PRIM_POINT:
    case GS_PRIM_LINE:
    case GS_PRIM_LINESTRIP:
        recordLineUnlocked(*submitBatch);
        break;
    default:
        onSceneDrawToFbpUnlocked(GSInternal::framePageBaseToBlock(submitBatch->state.context.frame.fbp));
        syncGpuToCpuUnlocked();
        g_hw.cpu += g_stats.on;
        m_cpuFallback.Submit(*submitBatch);
        markCpuVramDirtyUnlocked();
        break;
    }
}

// Ficha gs-hibrido-b, C hybrid (GSScaleMode::Hardware). A batch runs on the GPU raster when every draw in it is
// eligible and draws one target; the textures it reads are decoded into the atlas at its start, which is where the
// compute reads them too (an upload or CLUT load over them closes the batch first).
namespace
{
int hwOptimizeKeyWithAlphaBounds(const GSDrawState &st, int baseKey, uint32_t minVertAlpha, uint32_t maxVertAlpha,
                                 uint16_t texAlphaBounds, bool isHdSlot, GSTexFilter texFilter)
{
    const GSContext &c = st.context;
    uint32_t fragMinA = minVertAlpha;
    uint32_t fragMaxA = maxVertAlpha;
    if (st.prim.tme && c.tex0.tcc != 0u)
    {
        uint32_t tMinA = texAlphaBounds & 0xFFu;
        uint32_t tMaxA = (texAlphaBounds >> 8u) & 0xFFu;
        if (!isHdSlot && texFilter != GSTexFilter::Ps2)
        {
            if ((texFilter == GSTexFilter::Bicubic || texFilter == GSTexFilter::Jinc2) && tMinA != tMaxA)
            {
                tMinA = 0u;
                tMaxA = 255u;
            }
            else if (tMinA <= 12u)
            {
                tMinA = 0u;
            }
        }
        const uint32_t tfx = c.tex0.tfx;
        if (tfx == 0u)
        {
            fragMinA = std::min(255u, (tMinA * minVertAlpha) >> 7u);
            fragMaxA = std::min(255u, (tMaxA * maxVertAlpha) >> 7u);
        }
        else if (tfx == 2u)
        {
            fragMinA = std::min(255u, tMinA + minVertAlpha);
            fragMaxA = std::min(255u, tMaxA + maxVertAlpha);
        }
        else
        {
            fragMinA = tMinA;
            fragMaxA = tMaxA;
        }
    }

    int key = baseKey;
    GSDrawState stOpt = st;
    bool optChanged = false;
    if ((c.test & 1ull) != 0ull)
    {
        const uint32_t atst = static_cast<uint32_t>((c.test >> 1u) & 7u);
        const uint32_t aref = static_cast<uint32_t>((c.test >> 4u) & 0xFFu);
        bool alwaysPass = false, alwaysFail = false;
        switch (atst)
        {
        case 2u: alwaysPass = fragMaxA < aref; alwaysFail = fragMinA >= aref; break;                                           // LESS
        case 3u: alwaysPass = fragMaxA <= aref; alwaysFail = fragMinA > aref; break;                                           // LEQUAL
        case 4u: alwaysPass = (fragMinA == aref && fragMaxA == aref); alwaysFail = (fragMaxA < aref || fragMinA > aref); break; // EQUAL
        case 5u: alwaysPass = fragMinA >= aref; alwaysFail = fragMaxA < aref; break;                                           // GEQUAL
        case 6u: alwaysPass = fragMinA > aref; alwaysFail = fragMaxA <= aref; break;                                           // GREATER
        case 7u: alwaysPass = (fragMaxA < aref || fragMinA > aref); alwaysFail = (fragMinA == aref && fragMaxA == aref); break; // NOTEQUAL
        default: break;
        }
        if (alwaysPass)
        {
            stOpt.context.test &= ~1ull;
            optChanged = true;
        }
        else if (alwaysFail)
        {
            stOpt.context.test &= ~(7ull << 1u); // ATST = NEVER (0)
            optChanged = true;
        }
    }
    if ((key & 3) == 1)
    {
        const uint32_t cc = static_cast<uint32_t>((c.alpha >> 4u) & 3u);
        const uint32_t fix = static_cast<uint32_t>((c.alpha >> 32u) & 0xFFu);
        if ((cc == 0u && fragMinA == 128u && fragMaxA == 128u) ||
            (cc == 2u && fix == 128u) ||
            (st.pabe && fragMaxA < 128u))
        {
            stOpt.prim.abe = false;
            optChanged = true;
        }
    }
    if (optChanged)
    {
        const int optKey = gsHwKey(stOpt, true);
        if (optKey >= 0 && ((optKey & gshw::kKeyMsk) == 0 || (key & gshw::kKeyMsk) != 0))
            key = optKey;
    }

    if (st.prim.tme)
        key |= gshw::kKeyTex;
    if ((key & 3) == 1 && ((c.alpha >> 4u) & 3u) == 0u && !(c.fba & 1u) && !st.pabe && fragMaxA <= 128u)
        key |= gshw::kKeySingle; // (Cs - Cd) * As + Cd with As <= 128 as one source (gs_hw.frag kSingle)
    return key;
}

int hwSpecializeKey(int key, const GSDrawState &st, uint32_t slot, uint16_t texAlphaBounds,
                    uint8_t hdLayerTag, GSTexFilter texFilter, bool isSprite)
{
    if (key < 0 || (key & gshw::kKeyTex) == 0 || (key & gshw::kKeyUi) != 0)
        return key;
    uint32_t texKind = 4u; // PS2 atlas
    if ((slot & 0x80000000u) != 0u)
    {
        const uint32_t minA = texAlphaBounds & 0xFFu;
        const uint32_t maxA = (texAlphaBounds >> 8u) & 0xFFu;
        const bool nearestPossible = (texFilter == GSTexFilter::Nearest) ||
                                     (texFilter == GSTexFilter::Ps2 && !st.linearFilter);
        if ((hdLayerTag & 0x80u) != 0u)
        {
            const bool isBc7 = (hdLayerTag & 0x40u) != 0u;
            const bool hasLinearBleed = (hdLayerTag & 0x20u) != 0u;
            const bool cutoutPossible = (st.context.tex0.tcc != 0u) && (minA <= 12u) && (maxA > minA) &&
                                        (!st.linearFilter || hasLinearBleed);
            const bool fastHd = !cutoutPossible && !nearestPossible;
            texKind = isBc7 ? (fastHd ? 1u : 2u) : (fastHd ? 5u : 6u);
        }
        else
        {
            texKind = 0u; // overrideHdId: unknown BC7/RGBA format -> dynamic generic HD path
        }
    }
    else if ((slot & 0x40000000u) != 0u)
    {
        texKind = 3u; // Direct HW target
    }
    const uint32_t primKind = isSprite ? 2u : 1u;
    key &= ~(gshw::kKeyTexKindMask | gshw::kKeyPrimKindMask);
    key |= (static_cast<int>(texKind) << gshw::kKeyTexKindShift) |
           (static_cast<int>(primKind) << gshw::kKeyPrimKindShift);
    return key;
}
} // namespace

int GSVulkanBackend::hwBeginDrawUnlocked(const GSDrawState &st, uint32_t minVertAlpha, uint32_t maxVertAlpha,
                                         int x1, int y1, uint32_t stagingTexOff, uint32_t stagingTexRect,
                                         uint64_t stagingHash, uint32_t stagingRrh, bool isSprite, uint32_t &slot,
                                         const HdUvRect *uvRect, uint32_t *outHdSubRect,
                                         uint64_t *outCanonicalKey, uint32_t *outSubDim,
                                         const HdUvRect *directUv) const
{
    slot = 0u;
    m_redrawLastHdKey = 0u;
    m_redrawLastHdOrigW = 0u;
    m_redrawLastHdOrigH = 0u;
    if (outHdSubRect)
        *outHdSubRect = 0u;
    if (outCanonicalKey)
        *outCanonicalKey = 0u;
    if (outSubDim)
        *outSubDim = 0u;
    if (!m_hwRaster)
        return -1;
    const GSContext &c = st.context;
    int key = gsHwKey(st, true);
    const uint32_t fbp = GSInternal::framePageBaseToBlock(c.frame.fbp), fbw = std::max<uint32_t>(c.frame.fbw, 1u);
    // shortcut: past the raster's 1024x512 image, or past the frame width (its pages wrap to the next row, which the
    // target image's page masks do not map), the draw stays in the compute; upgrade if such targets matter.
    if (x1 >= static_cast<int>(kHwImageW) || y1 >= static_cast<int>(kHwImageH) || x1 >= static_cast<int>(fbw * 64u))
        key = -1;
    // Reject partial-FBMSK draws without ATE on devices lacking logicOp before opening/decoding into the HW atlas.
    if (key >= 0 && (key & gshw::kKeyMsk) != 0 && (c.test & 1ull) == 0ull)
    {
        const int probeKey = key | (st.prim.tme ? gshw::kKeyTex : 0);
        if (!m_hwRaster->pipeline(probeKey) || !m_hwRaster->pipeline(probeKey | gshw::kKeyFail))
            key = -1;
    }
    const uint32_t zbp = GSInternal::framePageBaseToBlock(c.zbuf.zbp);
    const uint32_t fpsm = c.frame.psm & 0x3Fu, zpsm = c.zbuf.psm & 0x3Fu;
    const bool sameTarget = m_batchHw == 1 && m_hwOpen.fbp == fbp && m_hwOpen.fbw == fbw && m_hwOpen.fpsm == fpsm &&
                            m_hwOpen.zbp == zbp && m_hwOpen.zpsm == zpsm;
    if (m_batchHw == 2)
        closeTileBatchUnlocked();
    if (m_batchDraws.empty() && !m_hwSplit)
        hwDropOpenUnlocked();
    else if (key >= 0 ? !sameTarget : m_batchHw == 1)
    {
        statClose(kCloseHw);
        closeTileBatchUnlocked();
    }
    if (key < 0)
    {
        m_batchHw = 0;
        return -1;
    }

    if (m_batchHw != 1)
        hwOpenBatchUnlocked(st, false);
    const size_t prevDecodes = m_hwDecodes.size();
    const size_t prevTexNew = m_hwTexNew.size();
    const uint32_t prevReadMask = m_hwOpen.readTargetMask;
    uint16_t texAlphaBounds = 0xFF00u;
    uint8_t hdLayerTag = 0u;
    key = hwResolveTextureUnlocked(st, stagingTexOff, stagingTexRect, stagingHash, stagingRrh, key, false, slot,
                                   uvRect, outHdSubRect, outCanonicalKey, outSubDim, &texAlphaBounds, directUv,
                                   &hdLayerTag);
    key = hwOptimizeKeyWithAlphaBounds(st, key, minVertAlpha, maxVertAlpha, texAlphaBounds,
                                       (slot & 0x80000000u) != 0u, m_texFilter);
    key = hwSpecializeKey(key, st, slot, texAlphaBounds, hdLayerTag, m_texFilter, isSprite);
    if (!m_hwRaster->pipeline(key) ||
        ((((key >> 12) & 3) || (key & gshw::kKeyMsk)) && !m_hwRaster->pipeline(key | gshw::kKeyFail)))
    {
        // Roll back any decode/cache entry added by this draw so the previous batch does not carry an orphan decode.
        m_hwOpen.readTargetMask = prevReadMask;
        if (m_hwDecodes.size() > prevDecodes)
            m_hwDecodes.resize(prevDecodes);
        if (m_hwTexNew.size() > prevTexNew)
        {
            for (size_t i = prevTexNew; i < m_hwTexNew.size(); ++i)
                m_hwTexCache.erase(m_hwTexNew[i]);
            m_hwTexNew.resize(prevTexNew);
        }
        m_hwTexSeen.clear();
        m_hwTexLastValid = false;
        if (m_batchDraws.empty() && !m_hwSplit)
            hwDropOpenUnlocked();
        else
            closeTileBatchUnlocked();
        m_batchHw = 0;
        return -1; // a pipeline that fails keeps the draw in the compute (logged once)
    }
    return key;
}

namespace
{
template <size_t N>
void pushUniqueRing(std::array<uint32_t, N> &arr, uint32_t &count, uint32_t val)
{
    for (uint32_t i = 0u; i < count; ++i)
    {
        if (arr[i] == val)
            return;
    }
    if (count < N)
    {
        arr[count++] = val;
        return;
    }
    for (size_t i = 1u; i < N; ++i)
        arr[i - 1u] = arr[i];
    arr.back() = val;
}
} // namespace

void GSVulkanBackend::NotifyDisplayFbp(uint32_t fbpBlock)
{
    std::lock_guard<std::mutex> lock(m_mutex);
    recordDisplayFbpUnlocked(fbpBlock);
}

void GSVulkanBackend::recordDisplayFbpUnlocked(uint32_t fbpBlock) const
{
    pushUniqueRing(m_displayFbpBlocks, m_displayFbpCount, fbpBlock);
}

bool GSVulkanBackend::isKnownDisplayFbpUnlocked(uint32_t fbpBlock) const
{
    for (uint32_t i = 0u; i < m_displayFbpCount; ++i)
    {
        if (m_displayFbpBlocks[i] == fbpBlock)
            return true;
    }
    return false;
}

bool GSVulkanBackend::canRouteToUiPlaneUnlocked(const GSDrawState &st, uint32_t fbpBlock) const
{
    const GSContext &c = st.context;
    const uint32_t fpsm = c.frame.psm & 0x3Fu;
    if (fpsm != GS_PSM_CT32 && fpsm != GS_PSM_CT24)
        return false;
    if (c.frame.fbw == 0u || c.frame.fbmsk == 0xFFFFFFFFu)
        return false;
    if (st.prim.tme)
    {
        if (c.tex0.tbp0 == fbpBlock || isKnownDisplayFbpUnlocked(c.tex0.tbp0))
            return false;
        // Full-frame RTT post-passes (e.g. Busin 0's Local->Local copy to 0x3000 + 2-pass deflicker)
        // sample a live GPU render-target copy of the scene and must stay on the scene plane so they
        // never overwrite separated UI draws on m_uiTargets.
        if (m_hwRaster && (c.tex0.psm == GS_PSM_CT32 || c.tex0.psm == GS_PSM_CT24))
        {
            const uint32_t texPage = (c.tex0.tbp0 >> 5u) & 511u;
            const uint64_t pageBit = 1ull << (texPage & 63u);
            for (int i = 0; i < gshw::kTargets; ++i)
            {
                const HwTarget &t = m_hwTargets[i];
                if (t.used && t.bp == c.tex0.tbp0 && (t.fresh[texPage >> 6u] & pageBit) != 0ull)
                    return false;
            }
        }
    }
    const uint32_t minAllowlist = st.drawTagExplicit ? 2u : 1u;
    if (m_displayFbpCount >= minAllowlist && !isKnownDisplayFbpUnlocked(fbpBlock))
        return false;
    return true;
}

int GSVulkanBackend::uiTargetForFbpUnlocked(uint32_t fbpBlock, bool allocate) const
{
    int best = -1;
    uint32_t oldest = UINT32_MAX;
    for (int i = 0; i < gshw::kUiTargets; ++i)
    {
        if (m_uiTargets[i].used && m_uiTargets[i].fbp == fbpBlock)
            return i;
        if (!allocate)
            continue;
        if (!m_uiTargets[i].used)
        {
            best = i;
            oldest = 0u;
        }
        else if (oldest != 0u && m_uiTargets[i].stamp < oldest)
        {
            oldest = m_uiTargets[i].stamp;
            best = i;
        }
    }
    if (!allocate || best < 0)
        return -1;
    if (m_uiTargets[best].used && m_batchHw == 2 && m_activeUiTarget == best)
    {
        statClose(kCloseHw);
        closeTileBatchUnlocked();
    }
    m_uiTargets[best] = {};
    m_uiTargets[best].used = true;
    m_uiTargets[best].fbp = fbpBlock;
    m_uiTargets[best].stamp = ++m_uiLruTick;
    for (uint32_t i = 0u; i < m_sceneSeenFbpCount; ++i)
    {
        if (m_sceneSeenFbpBlocks[i] == fbpBlock)
        {
            m_uiTargets[best].hadScene = true;
            m_uiTargets[best].sceneHasDraws = true;
            break;
        }
    }
    return best;
}

void GSVulkanBackend::onSceneDrawToFbpUnlocked(uint32_t fbpBlock) const
{
    m_sceneFrameHasDraws = true;
    pushUniqueRing(m_sceneSeenFbpBlocks, m_sceneSeenFbpCount, fbpBlock);
    const int idx = uiTargetForFbpUnlocked(fbpBlock, false);
    if (idx < 0)
        return;
    UiTarget &t = m_uiTargets[idx];
    if (t.presented || (t.hasDraws && m_lastUiFbpBlock != fbpBlock))
    {
        if (m_batchHw == 2 && m_activeUiTarget == idx)
        {
            statClose(kCloseHw);
            closeTileBatchUnlocked();
        }
        t.hasDraws = false;
        t.sceneHasDraws = false;
        t.needsClear = true;
        t.presented = false;
        t.valid = false;
    }
    t.sceneHasDraws = true;
    t.hadScene = true;
    t.uiOnlyPresents = 0u;
}

bool GSVulkanBackend::onNonUiDrawToFbpUnlocked(GSDrawTag tag, uint32_t fbpBlock) const
{
    if (tag != GSDrawTag::Transition)
    {
        onSceneDrawToFbpUnlocked(fbpBlock);
        return false;
    }
    m_sceneFrameHasDraws = true;
    const int tidx = uiTargetForFbpUnlocked(fbpBlock, false);
    if (tidx < 0)
        return false;
    UiTarget &ut = m_uiTargets[tidx];
    const bool fadeUi = uiSeparationActiveUnlocked() && (ut.hasDraws || (!ut.sceneHasDraws && ut.valid));
    if (!fadeUi)
        ut.sceneHasDraws = true;
    return fadeUi;
}

void GSVulkanBackend::resetUiTargetsUnlocked(bool clearDisplayFbps) const
{
    m_uiTargets.fill({});
    if (clearDisplayFbps)
    {
        m_displayFbpBlocks.fill(0u);
        m_displayFbpCount = 0u;
    }
    m_sceneSeenFbpBlocks.fill(0u);
    m_sceneSeenFbpCount = 0u;
    m_lastUiFbpBlock = UINT32_MAX;
    m_activeUiTarget = -1;
    m_uiLruTick = 0u;
    m_sceneFrameHasDraws = false;
    m_lastUiValid = false;
    m_uiPendingSubmit = false;
}

void GSVulkanBackend::commitUiPresentStateUnlocked(bool uiSepActive, bool hasUiDraws, int uiSlot, int uiIdx,
                                                   bool uiCopied) const
{
    gshw::Raster *const uiR = uiRasterUnlocked();
    const bool curUiValid = uiCopied || (uiSepActive && hasUiDraws && uiSlot >= 0 && uiR && uiR->colorReady(uiSlot));
    m_lastUiValid = curUiValid;
    if (uiIdx >= 0 && uiIdx < gshw::kUiTargets)
    {
        UiTarget &uiTgt = m_uiTargets[uiIdx];
        // Two consecutive complete UI-only frames with no Scene draws means this target left Scene+UI mode.
        if (uiTgt.hasDraws)
        {
            if (uiTgt.sceneHasDraws)
                uiTgt.uiOnlyPresents = 0u;
            else if (++uiTgt.uiOnlyPresents >= 2u)
            {
                uiTgt.hadScene = false;
                for (uint32_t i = 0u; i < m_sceneSeenFbpCount; ++i)
                {
                    if (m_sceneSeenFbpBlocks[i] == uiTgt.fbp)
                    {
                        m_sceneSeenFbpBlocks[i] = m_sceneSeenFbpBlocks[--m_sceneSeenFbpCount];
                        break;
                    }
                }
            }
        }
        uiTgt.valid = curUiValid;
        uiTgt.hasDraws = false;
        uiTgt.sceneHasDraws = false;
        uiTgt.presented = true;
    }
    m_lastDrawTagMask = m_frameDrawTagMask;
    m_sceneFrameHasDraws = false;
    m_uiPendingSubmit = false;
    m_frameDrawTagMask = 0u;
    m_frameHasWidescreen2d = false;
    m_frameBgPs2tKeys.clear();
}

void GSVulkanBackend::recordSceneDepthAndFogDrawUnlocked(const GSPrimitiveBatch &batch, uint32_t fbpBlock, uint64_t area)
{
    const GSDrawState &st = batch.state;
    if (st.drawTag == GSDrawTag::Ui || st.overrideHdId != 0u)
        return;
    const uint64_t weight = std::max<uint64_t>(area, 1ull);
    FbpSceneState &fbpSt = (m_lastFbpStateKey == fbpBlock && m_lastFbpStatePtr)
                               ? *m_lastFbpStatePtr
                               : *(m_lastFbpStatePtr = &m_fbpSceneState[m_lastFbpStateKey = fbpBlock]);
    if (st.drawTag != GSDrawTag::Transition)
        fbpSt.hasNonUiDraw = true;

    const GSContext &ctx = st.context;
    const bool zte = ((ctx.test >> 16u) & 1ull) != 0ull;
    const uint32_t ztst = static_cast<uint32_t>((ctx.test >> 17u) & 3u);
    const bool writesDepth = !ctx.zbuf.zmask && (!zte || ztst != 0u);
    if (writesDepth)
    {
        const uint32_t zbp = GSInternal::framePageBaseToBlock(ctx.zbuf.zbp);
        const uint32_t zbw = std::max<uint32_t>(ctx.frame.fbw, 1u);
        const uint32_t zpsm = (static_cast<uint32_t>(ctx.zbuf.psm) & 0x0Fu) | 0x30u;
        const bool zTestRev = zte && ztst >= 2u;

        ZBufferOwner &owner = (m_lastZOwnerKey == zbp && m_lastZOwnerPtr)
                                  ? *m_lastZOwnerPtr
                                  : *(m_lastZOwnerPtr = &m_zOwners[m_lastZOwnerKey = zbp]);
        if (owner.fbpBlock != fbpBlock)
        {
            if (owner.fbpBlock != UINT32_MAX && owner.sawZTest && !owner.snapped)
            {
                if (ps2post::isDepthEffectActive())
                    queueDepthSnapshotUnlocked(owner);
                owner.snapped = true;
            }
            owner.fbpBlock = fbpBlock;
            owner.zbp = zbp;
            owner.fbw = zbw;
            owner.zpsm = zpsm;
            owner.sawZTest = zTestRev;
            owner.snapped = false;
        }
        else
        {
            const uint64_t presArea = static_cast<uint64_t>(std::max(m_lastPresentW, 64u)) * std::max(m_lastPresentH, 64u);
            const bool isFullClear = !st.prim.tme && !zTestRev && area >= (presArea / 2u);
            if (isFullClear && owner.sawZTest && !owner.snapped)
            {
                if (ps2post::isDepthEffectActive())
                    queueDepthSnapshotUnlocked(owner);
                owner.snapped = true;
                owner.sawZTest = false;
            }
            owner.fbw = zbw;
            owner.zpsm = zpsm;
            if (zTestRev)
            {
                owner.sawZTest = true;
                owner.snapped = false;
            }
        }
        if (zTestRev)
        {
            for (DepthSnapSlot &s : m_zSnapSlots)
            {
                if (s.valid && s.fbpBlock == fbpBlock && s.zbp == zbp)
                    s.valid = false;
            }
        }

        uint32_t match = UINT32_MAX;
        for (uint32_t i = 0u; i < fbpSt.zCandCount; ++i)
        {
            const auto &c = fbpSt.zCands[i];
            if (c.zbp == zbp && c.fbw == zbw && c.zpsm == zpsm)
            {
                match = i;
                break;
            }
        }
        if (match == UINT32_MAX)
        {
            if (fbpSt.zCandCount < fbpSt.zCands.size())
            {
                match = fbpSt.zCandCount++;
            }
            else
            {
                match = 0u;
                for (uint32_t i = 1u; i < fbpSt.zCands.size(); ++i)
                    if (fbpSt.zCands[i].areaWeight < fbpSt.zCands[match].areaWeight)
                        match = i;
            }
            fbpSt.zCands[match] = FbpSceneState::ZCandidate{zbp, zbw, zpsm, 0u, false};
        }
        fbpSt.zCands[match].areaWeight += weight;
        fbpSt.zCands[match].sawZTest = fbpSt.zCands[match].sawZTest || zTestRev;
    }

    if (st.drawTag == GSDrawTag::Scene && st.prim.fge)
    {
        if (writesDepth)
        {
            fbpSt.fogZWeight += weight;
            fbpSt.fogZr += static_cast<uint64_t>(st.fogR) * weight;
            fbpSt.fogZg += static_cast<uint64_t>(st.fogG) * weight;
            fbpSt.fogZb += static_cast<uint64_t>(st.fogB) * weight;
        }
        else
        {
            fbpSt.fogNzWeight += weight;
            fbpSt.fogNzr += static_cast<uint64_t>(st.fogR) * weight;
            fbpSt.fogNzg += static_cast<uint64_t>(st.fogG) * weight;
            fbpSt.fogNzb += static_cast<uint64_t>(st.fogB) * weight;
        }
    }
}

GSVulkanBackend::SceneZTarget GSVulkanBackend::resolveFbpZTargetBlockUnlocked(uint32_t fbpBlock, bool commit) const
{
    const auto it = m_fbpSceneState.find(fbpBlock);
    if (it == m_fbpSceneState.end())
        return {};
    FbpSceneState &st = it->second;
    SceneZTarget out{};
    if (st.zCandCount > 0u)
    {
        uint32_t best = 0u;
        uint64_t bestScore = 0u;
        for (uint32_t i = 0u; i < st.zCandCount; ++i)
        {
            const auto &c = st.zCands[i];
            const uint64_t score = c.sawZTest ? (c.areaWeight <= (UINT64_MAX >> 4u) ? (c.areaWeight << 4u) : UINT64_MAX)
                                              : c.areaWeight;
            if (score > bestScore)
            {
                bestScore = score;
                best = i;
            }
        }
        const auto &b = st.zCands[best];
        out = SceneZTarget{b.zbp, b.fbw, b.zpsm, b.sawZTest, b.areaWeight > 0u};
        if (commit)
        {
            st.committedZ = out;
            st.zCandCount = 0u;
        }
        return out;
    }
    if (st.hasNonUiDraw)
    {
        if (commit)
            st.committedZ = {};
        return {};
    }
    return st.committedZ;
}

GSVulkanBackend::SceneFogState GSVulkanBackend::resolveFbpFogBlockUnlocked(uint32_t fbpBlock, bool commit) const
{
    const auto it = m_fbpSceneState.find(fbpBlock);
    if (it == m_fbpSceneState.end())
        return {};
    FbpSceneState &st = it->second;
    SceneFogState out{};
    if (st.fogZWeight > 0u)
    {
        const double inv = 1.0 / (255.0 * static_cast<double>(st.fogZWeight));
        out = {static_cast<float>(st.fogZr * inv),
               static_cast<float>(st.fogZg * inv),
               static_cast<float>(st.fogZb * inv),
               true};
    }
    else if (st.fogNzWeight > 0u)
    {
        const double inv = 1.0 / (255.0 * static_cast<double>(st.fogNzWeight));
        out = {static_cast<float>(st.fogNzr * inv),
               static_cast<float>(st.fogNzg * inv),
               static_cast<float>(st.fogNzb * inv),
               true};
    }
    else if (!st.hasNonUiDraw)
    {
        out = st.committedFog;
    }
    if (commit)
    {
        st.committedFog = out;
        st.fogZWeight = st.fogZr = st.fogZg = st.fogZb = 0u;
        st.fogNzWeight = st.fogNzr = st.fogNzg = st.fogNzb = 0u;
        st.hasNonUiDraw = false;
    }
    return out;
}
void GSVulkanBackend::hwOpenBatchUnlocked(const GSDrawState &st, bool ui, int uiIdx) const
{
    const GSContext &c = st.context;
    const uint32_t fbp = GSInternal::framePageBaseToBlock(c.frame.fbp);
    const uint32_t fbw = std::max<uint32_t>(c.frame.fbw, 1u);
    const uint32_t fpsm = c.frame.psm & 0x3Fu;
    const uint32_t zbp = GSInternal::framePageBaseToBlock(c.zbuf.zbp);
    const uint32_t zpsm = c.zbuf.psm & 0x3Fu;
    if (ui && uiIdx < 0)
        uiIdx = uiTargetForFbpUnlocked(fbp, true);
    m_batchHw = ui ? 2 : 1;
    m_activeUiTarget = ui ? uiIdx : -1;
    m_hwOpen = {fbp, fbw, fpsm, zbp, zpsm, false, false, INT32_MAX, INT32_MAX, 0, 0,
                static_cast<uint32_t>(m_hwRuns.size()), 0u,
                static_cast<uint32_t>(m_hwDecodes.size()), 0u,
                (ui && uiIdx >= 0) ? (gshw::kUiColorSlot + uiIdx) : -1,
                (ui && uiIdx >= 0) ? (gshw::kUiDepthSlot + uiIdx) : -1, 0u, 0u};
    m_hwTexSeen.clear();
    m_hwTexLastValid = false;
    m_hwTexNew.clear();
    m_hwShelf[1] = {};
    ++m_hwBatchId;
}

int GSVulkanBackend::hwBeginUiDrawUnlocked(const GSDrawState &st, bool isFade, int x1, int y1, uint32_t stagingTexOff,
                                           uint32_t stagingTexRect, uint64_t stagingHash, uint32_t stagingRrh,
                                           bool &outUsesVramTex, uint32_t &outTexFirst, uint32_t &outTexLast,
                                           uint32_t &slot, const HdUvRect *uvRect, uint32_t *outHdSubRect,
                                           uint32_t *outSubDim) const
{
    slot = 0u;
    m_redrawLastHdKey = 0u;
    m_redrawLastHdOrigW = 0u;
    m_redrawLastHdOrigH = 0u;
    if (outHdSubRect)
        *outHdSubRect = 0u;
    if (outSubDim)
        *outSubDim = 0u;
    outUsesVramTex = false;
    outTexFirst = 0u;
    outTexLast = 0u;
#if PS2X_GS_HW
    const GSContext &c = st.context;
    if (x1 >= static_cast<int>(kHwImageW) || y1 >= static_cast<int>(kHwImageH))
        return -1;

    const uint32_t fbpBlock = GSInternal::framePageBaseToBlock(c.frame.fbp);
    if (!canRouteToUiPlaneUnlocked(st, fbpBlock))
        return -1;
    const int uiIdx = uiTargetForFbpUnlocked(fbpBlock, true);
    if (uiIdx < 0)
        return -1;
    UiTarget &uiTgt = m_uiTargets[uiIdx];
    uiTgt.stamp = ++m_uiLruTick;
    // Scene+UI targets clear on their next Scene/clear transition so mid-frame async presents never wipe late UI draws.
    if (!isFade && uiTgt.presented && !uiTgt.hadScene)
    {
        if (m_batchHw == 2 && m_activeUiTarget == uiIdx)
        {
            statClose(kCloseHw);
            closeTileBatchUnlocked();
        }
        uiTgt.hasDraws = false;
        uiTgt.sceneHasDraws = false;
        uiTgt.needsClear = true;
        uiTgt.presented = false;
        uiTgt.valid = false;
    }

    gshw::Raster *const uiR = ensureUiRasterUnlocked();
    if (!uiR || !uiR->target(gshw::kUiColorSlot + uiIdx, false) || !uiR->target(gshw::kUiDepthSlot + uiIdx, true))
        return -1;

    int key = gsHwKey(st, true);
    if (key < 0)
    {
        // UI draws outside gsHwKey (e.g. partial fbmsk / colclamp=0 / Ad / dthe / z32) still route to the UI layer.
        const uint64_t t = c.test;
        const bool zte = ((t >> 16u) & 1u) != 0u;
        const uint32_t ztst = zte ? static_cast<uint32_t>((t >> 17u) & 3u) : 1u;
        const bool zwrt = !c.zbuf.zmask && ztst != 0u;
        uint32_t mask = (c.frame.psm == GS_PSM_CT24) ? 0x7u : 0xFu;
        bool ate = false;
        uint32_t afail = 0u;
        bool zw = zwrt;
        if ((t & 1u) != 0u)
        {
            const uint32_t atst = static_cast<uint32_t>((t >> 1u) & 7u);
            const uint32_t rawAfail = static_cast<uint32_t>((t >> 12u) & 3u);
            if (atst == 0u) // ATST NEVER
            {
                if (rawAfail == 0u || rawAfail == 2u)
                    mask = 0u;
                if (rawAfail == 3u)
                    mask &= 0x7u;
                if (rawAfail != 2u)
                    zw = false;
            }
            else if (atst != 1u) // not ALWAYS
            {
                // On the premultiplied UI plane, RGB_ONLY without Z write writes RGBA just like FB_ONLY.
                const bool asPass = (rawAfail == 1u || rawAfail == 3u) && !zwrt;
                ate = !asPass;
                if (rawAfail != 0u && !asPass && !(rawAfail == 2u && !zwrt))
                    afail = rawAfail;
            }
        }
        const uint32_t a = c.alpha & 3u, b = (c.alpha >> 2u) & 3u, d = (c.alpha >> 6u) & 3u;
        const int blend = st.prim.abe ? ((b == 2u && d == 1u) ? 2 : (a == 2u && b == 0u && d == 1u) ? 3 : 1) : 0;
        key = blend | (static_cast<int>(mask) << 2) | (static_cast<int>(ztst) << 6) | ((zw ? 1 : 0) << 8) |
              ((ate ? 1 : 0) << 9) | (static_cast<int>(afail) << 12);
    }
    key &= ~(gshw::kKeyMsk | gshw::kKeyFail);
    // On the premultiplied UI plane, AFAIL RGB_ONLY without Z write preserves color+alpha like a normal pass.
    if (((key >> 12) & 3) == 3 && ((key >> 8) & 1) == 0)
        key &= ~((1 << 9) | (3 << 12));
    key |= gshw::kKeyUi;
    if ((key & 3) == 2 && ((c.alpha >> 2u) & 3u) == 2u && ((c.alpha >> 6u) & 3u) == 1u)
    {
        key |= gshw::kKeyUiAdd;
    }
    else if ((key & 3) == 3 && (c.alpha & 3u) == 2u && ((c.alpha >> 6u) & 3u) == 1u)
    {
        key |= gshw::kKeyUiSub;
    }
    else if ((key & 3) >= 2)
    {
        key = (key & ~3) | 1;
    }
    if (isFade)
        key |= gshw::kKeyUiFade;
    if (st.prim.tme)
        key |= gshw::kKeyTex;
    if (!uiR->pipeline(key) || (((key >> 12) & 3) != 0 && !uiR->pipeline(key | gshw::kKeyFail)))
        return -1;

    if (m_batchHw != 2 || m_activeUiTarget != uiIdx)
    {
        if (!m_batchDraws.empty() || m_hwSplit || m_batchHw >= 1)
        {
            statClose(kCloseHw);
            closeTileBatchUnlocked();
        }
    }

    if (st.prim.tme && (stagingTexOff & 0x80000000u) == 0u)
    {
        outUsesVramTex = true;
        int32_t texExtW = 0, texExtH = 0;
        texBlockExtent(st, texExtW, texExtH);
        const uint32_t maxU = static_cast<uint32_t>(std::max(texExtW - 1, 0));
        const uint32_t maxV = static_cast<uint32_t>(std::max(texExtH - 1, 0));
        computePsmPageRange(c.tex0.psm, c.tex0.tbp0, std::max<uint32_t>(c.tex0.tbw, 1u), 0u, 0u,
                            maxU, maxV, outTexFirst, outTexLast);
        materializeDeferredUploadsUnlocked(outTexFirst, outTexLast, false);
        if (noPass1xUnlocked() && maskOverlapsRange(m_dirty1x, outTexFirst, outTexLast))
        {
            bool any = false;
            const PageMask tex = filterPagesByBlockRectCached(m_blockFootprintCache,
                                                              m_dirty1x, m_dirty1xBlocks, c.tex0.psm, c.tex0.tbp0,
                                                              std::max<uint32_t>(c.tex0.tbw, 1u), 0, 0, texExtW - 1, texExtH - 1, any);
            if (any)
            {
                if (m_batchHw == 2)
                    closeTileBatchUnlocked();
                reduceUnlocked(tex, kRTex);
            }
        }
    }

    if (m_batchHw != 2)
        hwOpenBatchUnlocked(st, true, uiIdx);

    return hwResolveTextureUnlocked(st, stagingTexOff, stagingTexRect, stagingHash, stagingRrh, key, true, slot,
                                    uvRect, outHdSubRect, nullptr, outSubDim);
#else
    (void)st; (void)isFade; (void)x1; (void)y1; (void)stagingTexOff;
    (void)stagingTexRect; (void)stagingHash; (void)stagingRrh; (void)uvRect; (void)outHdSubRect; (void)outSubDim;
    return -1;
#endif
}

void GSVulkanBackend::hwEmitUiDrawUnlocked(uint32_t encodedIdx, int key, uint32_t slot, const GSDrawState &st,
                                           int x0, int y0, int x1, int y1, const HwShape &shape,
                                           bool usesVramTex, uint32_t texFirst, uint32_t texLast) const
{
    if (m_activeUiTarget < 0 || m_activeUiTarget >= gshw::kUiTargets)
        return;
    UiTarget &uiTgt = m_uiTargets[m_activeUiTarget];
    if (uiTgt.needsClear)
    {
        m_hwOpen.clearUi = true;
        uiTgt.needsClear = false;
    }
    hwAddDrawUnlocked(encodedIdx, key, slot, st, x0, y0, x1, y1, shape);
    if (usesVramTex)
    {
        setPageRange(m_batchReadPages, texFirst, texLast);
        if (isIndexedPsm(st.context.tex0.psm))
            m_batchReadsClut = true;
    }
    uiTgt.hasDraws = true;
    uiTgt.valid = true;
    m_lastUiFbpBlock = uiTgt.fbp;
    m_uiPendingSubmit = true;
}

void GSVulkanBackend::closeUiBatchUnlocked() const
{
    if (m_hwRuns.size() <= m_hwOpen.firstRun)
    {
        m_batchHw = -1;
        m_activeUiTarget = -1;
        m_hwOpen = {};
        m_hwTexSeen.clear();
        m_hwTexLastValid = false;
        m_hwTexNew.clear();
        m_hwGroup.clear();
        m_batchReadPages.fill(0ull);
        m_batchReadsClut = false;
        return;
    }

    m_hwOpen.runCount = static_cast<uint32_t>(m_hwRuns.size()) - m_hwOpen.firstRun;
    m_hwOpen.decodeCount = static_cast<uint32_t>(m_hwDecodes.size()) - m_hwOpen.firstDecode;

    const bool needBarrier = (m_batchReadsClut && m_gpuClutDirty) || masksOverlap(m_batchReadPages, m_gpuWritePages);
    if (needBarrier)
    {
        m_gpuWritePages.fill(0ull);
        m_gpuReadPages.fill(0ull);
        m_gpuClutDirty = false;
    }

    PendingCmd cmd{};
    cmd.kind = CmdKind::UiBatch;
    cmd.barrierBefore = needBarrier;
    cmd.hwBatch = static_cast<int32_t>(m_hwBatches.size());
    m_hwBatches.push_back(m_hwOpen);
    m_cmds.push_back(cmd);

    mergeMasks(m_gpuReadPages, m_batchReadPages);
    m_batchHw = -1;
    m_activeUiTarget = -1;
    m_hwOpen = {};
    m_hwTexSeen.clear();
    m_hwTexLastValid = false;
    m_hwTexNew.clear();
    m_hwGroup.clear();
    m_batchReadPages.fill(0ull);
    m_batchReadsClut = false;
}

int GSVulkanBackend::hwResolveTextureUnlocked(const GSDrawState &st, uint32_t stagingTexOff, uint32_t stagingTexRect,
                                              uint64_t stagingHash, uint32_t stagingRrh, int key,
                                              bool uiBatch, uint32_t &slot,
                                              const HdUvRect *uvRect, uint32_t *outHdSubRect,
                                              uint64_t *outCanonicalKey, uint32_t *outSubDim,
                                              uint16_t *outAlphaBounds,
                                              const HdUvRect *directUv,
                                              uint8_t *outHdLayerTag) const
{
    m_redrawLastHdKey = 0u;
    m_redrawLastHdOrigW = 0u;
    m_redrawLastHdOrigH = 0u;
    if (outHdSubRect)
        *outHdSubRect = 0u;
    if (outCanonicalKey)
        *outCanonicalKey = 0u;
    if (outSubDim)
        *outSubDim = 0u;
    if (outAlphaBounds)
        *outAlphaBounds = 0xFF00u;
    if (outHdLayerTag)
        *outHdLayerTag = 0u;
    const GSContext &c = st.context;
    if (!st.prim.tme)
        return key;
    if (st.overrideHdId != 0u)
    {
        slot = 0x80000000u | st.overrideHdId;
        return key;
    }

    // The decoded rect: the texture, or the region a REGION_CLAMP / REGION_REPEAT reaches (as the bench).
    int32_t w = 0, h = 0;
    texBlockExtent(st, w, h);
    const bool staging = (stagingTexOff & 0x80000000u) != 0u;
    if (!uiBatch && !staging && noPass1xUnlocked())
    {
        uint32_t slotWord = 0u;
        const int directSlot = hwDirectTargetSlotUnlocked(st, w, h, nullptr, directUv, &slotWord);
        if (directSlot >= 0)
        {
            slot = slotWord;
            m_hwOpen.readTargetMask |= 1u << static_cast<uint32_t>(directSlot);
            m_hwTargets[directSlot].lastUse = ++m_hwUse;
            return key;
        }
    }
    const bool isPs2 = (m_texFilter == GSTexFilter::Ps2);
#if PS2X_GS_HW
    const bool hdActive = hdActiveUnlocked();
#else
    const bool hdActive = false;
#endif
    const uint32_t wrapU = static_cast<uint32_t>(c.clamp & 3u);
    const uint32_t wrapV = static_cast<uint32_t>((c.clamp >> 2u) & 3u);
    const bool allowNonHdSub = staging || (wrapU <= 1u && wrapV <= 1u);
    const uint32_t texMetaMasked = packTexMeta(c.tex0) & 0x07FF8FFFu;
    const uint32_t texDim = (static_cast<uint32_t>(st.textureWidth) & 0xFFFFu) | (static_cast<uint32_t>(st.textureHeight) << 16u);
    const uint32_t texaPacked = packTexa(st.texa);
    if (!staging && m_hwTexLastValid && m_hwTexLastUploadGen == m_hdUploadRectsGen &&
        m_hwTexLastAllowNonHdSub == allowNonHdSub && m_hwTexLastIsPs2 == isPs2 &&
        m_hwTexLastHdActive == hdActive &&
        m_hwTexLastKey[0] == c.tex0.tbp0 && m_hwTexLastKey[1] == texMetaMasked &&
        m_hwTexLastKey[2] == texDim && m_hwTexLastKey[3] == texaPacked &&
        m_hwTexLastKey[4] == static_cast<uint32_t>(w) && m_hwTexLastKey[5] == static_cast<uint32_t>(h))
    {
        const bool uvFitsSingle =
            m_hwTexLastUploadSingle &&
            ((uvRect && uvRect->valid)
                 ? (uvRect->minU >= static_cast<int32_t>(m_hwTexLastSubX) &&
                    uvRect->maxU < static_cast<int32_t>(m_hwTexLastSubX + m_hwTexLastOrigW) &&
                    uvRect->minV >= static_cast<int32_t>(m_hwTexLastSubY) &&
                    uvRect->maxV < static_cast<int32_t>(m_hwTexLastSubY + m_hwTexLastOrigH))
                 : (m_hwTexLastSubX == 0u && m_hwTexLastSubY == 0u && (hdActive || allowNonHdSub)));
        if (m_hwTexLastUploadNone || uvFitsSingle)
        {
            slot = m_hwTexLastVal.slot;
            const bool isHd = (slot & 0x80000000u) != 0u;
            if (isHd && m_hwTexLastVal.canonicalKey != 0u)
            {
                m_redrawLastHdKey = m_hwTexLastVal.canonicalKey;
                m_redrawLastHdOrigW = m_hwTexLastOrigW;
                m_redrawLastHdOrigH = m_hwTexLastOrigH;
            }
            if (outCanonicalKey)
                *outCanonicalKey = m_hwTexLastVal.canonicalKey;
            if (outAlphaBounds)
                *outAlphaBounds = m_hwTexLastVal.alphaBounds;
            if (outHdLayerTag)
                *outHdLayerTag = m_hwTexLastVal.hdLayerTag;
            if (isHd || (!isPs2 && allowNonHdSub && (m_hwTexLastSubPacked & 0x40000000u) != 0u))
            {
                if (outHdSubRect)
                    *outHdSubRect = m_hwTexLastSubPacked;
                if (outSubDim && !isHd)
                    *outSubDim = (m_hwTexLastOrigW & 0xFFFFu) | (m_hwTexLastOrigH << 16u);
            }
            return key;
        }
    }
    uint32_t origW = std::max<uint32_t>(st.textureWidth, 1u);
    uint32_t origH = std::max<uint32_t>(st.textureHeight, 1u);
    uint32_t subX = 0u, subY = 0u, subRectPacked = 0u;
    bool uploadNone = true;
    bool uploadSingle = false;
#if PS2X_GS_HW
    if (staging)
    {
        subX = stagingTexRect & 0x7FFu;
        subY = (stagingTexRect >> 11u) & 0x7FFu;
        const uint32_t rrwBits = (stagingTexRect >> 22u) & 0x3FFu;
        origW = rrwBits ? rrwBits : 1024u;
        origH = std::max<uint32_t>(stagingRrh, 1u);
        if ((subX | subY) != 0u)
            subRectPacked = 0x40000000u | (subX & 0x7FFu) | ((subY & 0x7FFu) << 11u);
    }
    else if (hdActiveUnlocked() || !isPs2)
    {
        const uint32_t tbw = std::max<uint32_t>(c.tex0.tbw, 1u);
        if (const auto rIt = m_hdUploadRects.find(c.tex0.tbp0); rIt != m_hdUploadRects.end())
        {
            uploadNone = false;
            const auto &vec = rIt->second;
            if (uvRect && uvRect->valid)
            {
                for (auto rit = vec.rbegin(); rit != vec.rend(); ++rit)
                {
                    if (rit->psm == c.tex0.psm && rit->bw == tbw &&
                        static_cast<uint32_t>(rit->dsax) + rit->w <= origW &&
                        static_cast<uint32_t>(rit->dsay) + rit->h <= origH &&
                        uvRect->minU >= static_cast<int32_t>(rit->dsax) &&
                        uvRect->maxU < static_cast<int32_t>(rit->dsax + rit->w) &&
                        uvRect->minV >= static_cast<int32_t>(rit->dsay) &&
                        uvRect->maxV < static_cast<int32_t>(rit->dsay + rit->h))
                    {
                        subX = rit->dsax;
                        subY = rit->dsay;
                        origW = rit->w;
                        origH = rit->h;
                        uploadSingle = (vec.size() == 1u);
                        break;
                    }
                }
            }
            else if (vec.size() == 1u && vec[0].dsax == 0u && vec[0].dsay == 0u &&
                     vec[0].psm == c.tex0.psm && vec[0].bw == tbw &&
                     vec[0].w <= origW && vec[0].h <= origH &&
                     (hdActiveUnlocked() || allowNonHdSub))
            {
                origW = vec[0].w;
                origH = vec[0].h;
                uploadSingle = true;
            }
        }
        if ((subX | subY) != 0u ||
            (!isPs2 && allowNonHdSub && (origW < static_cast<uint32_t>(w) || origH < static_cast<uint32_t>(h))))
            subRectPacked = 0x40000000u | (subX & 0x7FFu) | ((subY & 0x7FFu) << 11u);
    }
#endif
    const bool atlasSubShift = staging || (!isPs2 && allowNonHdSub && (subRectPacked & 0x40000000u) != 0u);
    const uint32_t subDimPacked = (origW & 0xFFFFu) | (origH << 16u);
    auto writeSubOutputs = [&](uint32_t resolvedSlot) {
        const bool isHd = (resolvedSlot & 0x80000000u) != 0u;
        if (isHd || (!staging && !isPs2 && allowNonHdSub && (subRectPacked & 0x40000000u) != 0u))
        {
            if (outHdSubRect)
                *outHdSubRect = subRectPacked;
            if (outSubDim && !isHd)
                *outSubDim = subDimPacked;
        }
    };
    const uint32_t f6 = staging ? stagingTexOff : (subRectPacked | (atlasSubShift ? 0x20000000u : 0u));
    const uint32_t f7 = staging ? stagingTexRect
                                : ((atlasSubShift || (subX | subY) != 0u ||
                                    origW != static_cast<uint32_t>(w) || origH != static_cast<uint32_t>(h))
                                       ? subDimPacked
                                       : 0u);
    const std::array<uint32_t, 8> f{c.tex0.tbp0, texMetaMasked, texDim, texaPacked,
                                    static_cast<uint32_t>(w), static_cast<uint32_t>(h), f6, f7};
    auto recordLastMeta = [&]() {
        m_hwTexLastUploadGen = m_hdUploadRectsGen;
        m_hwTexLastOrigW = origW;
        m_hwTexLastOrigH = origH;
        m_hwTexLastSubX = subX;
        m_hwTexLastSubY = subY;
        m_hwTexLastSubPacked = subRectPacked;
        m_hwTexLastAllowNonHdSub = allowNonHdSub;
        m_hwTexLastUploadNone = !staging && uploadNone;
        m_hwTexLastUploadSingle = !staging && uploadSingle;
        m_hwTexLastIsPs2 = isPs2;
        m_hwTexLastHdActive = hdActive;
    };
    if (m_hwTexLastValid && m_hwTexLastKey == f)
    {
        slot = m_hwTexLastVal.slot;
        if ((slot & 0x80000000u) != 0u && m_hwTexLastVal.canonicalKey != 0u)
        {
            m_redrawLastHdKey = m_hwTexLastVal.canonicalKey;
            m_redrawLastHdOrigW = origW;
            m_redrawLastHdOrigH = origH;
        }
        if (outCanonicalKey)
            *outCanonicalKey = m_hwTexLastVal.canonicalKey;
        if (outAlphaBounds)
            *outAlphaBounds = m_hwTexLastVal.alphaBounds;
        if (outHdLayerTag)
            *outHdLayerTag = m_hwTexLastVal.hdLayerTag;
        writeSubOutputs(slot);
        return key;
    }
    if (auto it = m_hwTexSeen.find(f); it != m_hwTexSeen.end())
    {
        m_hwTexLastValid = true;
        m_hwTexLastKey = f;
        m_hwTexLastVal = it->second;
        recordLastMeta();
        slot = it->second.slot;
        if ((slot & 0x80000000u) != 0u && it->second.canonicalKey != 0u)
        {
            m_redrawLastHdKey = it->second.canonicalKey;
            m_redrawLastHdOrigW = origW;
            m_redrawLastHdOrigH = origH;
        }
        if (outCanonicalKey)
            *outCanonicalKey = it->second.canonicalKey;
        if (outAlphaBounds)
            *outAlphaBounds = it->second.alphaBounds;
        if (outHdLayerTag)
            *outHdLayerTag = it->second.hdLayerTag;
        writeSubOutputs(slot);
        return key;
    }
    // The texture cache: a VRAM texture by its CLUT and page versions, a staging texture (a deferred upload's words,
    // CT32, at a new offset every submission) by its words' hash and rect, with no pages to go stale.
    // PS2X_GS_HWTEXCACHE=0: every texture decoded again in each batch (the check that the cache changes no image).
    static const bool kCacheOn = [] { const char *v = std::getenv("PS2X_GS_HWTEXCACHE"); return !v || *v != '0'; }();
    const bool cacheable = kCacheOn && (!staging || stagingHash != 0u);
    HwTexKey ck = f;
    uint32_t first = 0u, last = 0u;
    if (cacheable && staging)
    {
        const uint64_t sig = mix64(stagingHash ^ (uint64_t(stagingTexRect) << 32u));
        ck[6] = static_cast<uint32_t>(sig);
        ck[7] = static_cast<uint32_t>(sig >> 32u);
        first = 1u; // empty range: only the words matter
    }
    else if (cacheable)
    {
        const uint64_t subSig = (f6 != 0u || f7 != 0u) ? mix64(uint64_t(f6) | (uint64_t(f7) << 32u)) : 0ull;
        const uint64_t clut = hwClutReadSigUnlocked(c.tex0.psm, c.tex0.cpsm, c.tex0.csa) ^ subSig;
        ck[6] = static_cast<uint32_t>(clut);
        ck[7] = static_cast<uint32_t>(clut >> 32u);
        computePsmPageRange(c.tex0.psm, c.tex0.tbp0, c.tex0.tbw, 0u, 0u, static_cast<uint32_t>(w - 1),
                            static_cast<uint32_t>(h - 1), first, last);
    }
    int miss = 1;
    if (cacheable)
    {
        if (auto it = m_hwTexCache.find(ck); it != m_hwTexCache.end())
        {
            bool fresh = true;
            for (uint32_t p = it->second.first; fresh && p <= it->second.last && p - it->second.first < 512u; ++p)
            {
                fresh = m_hwPageGen[p & 511u] <= it->second.stamp;
                miss = 2 + m_hwPageWhy[p & 511u];
            }
            if (fresh)
            {
#if PS2X_GS_HW
                if (hdActiveUnlocked())
                {
                    if (it->second.hdId == 0 && it->second.canonicalKey != 0u)
                    {
                        uint16_t hdBounds = 0xFF00u;
                        const int32_t resId = m_hdMgr->lookupResident(it->second.canonicalKey, &it->second.hdLayerTag, &hdBounds);
                        if (resId > 0)
                        {
                            it->second.hdId = resId;
                            it->second.slot = 0x80000000u | static_cast<uint32_t>(resId);
                            it->second.alphaBounds = hdBounds;
                        }
                    }
                    else if (it->second.hdId > 0 && (it->second.hdLayerTag & 0x80u) != 0u)
                    {
                        const uint32_t bit = 1u << (it->second.hdLayerTag & 0x0Fu);
                        if ((it->second.hdLayerTag & 0x40u) != 0u)
                            m_hdTouchedBc7Mask |= bit;
                        else
                            m_hdTouchedRgbaMask |= bit;
                    }
                    if (it->second.hdId > 0)
                    {
                        g_stats.hdHit += g_stats.on;
                        m_redrawLastHdKey = it->second.canonicalKey;
                        m_redrawLastHdOrigW = origW;
                        m_redrawLastHdOrigH = origH;
                        if (outHdSubRect)
                            *outHdSubRect = subRectPacked;
                    }
                    else if (it->second.hdId == 0)
                        g_stats.hdPending += g_stats.on;
                    else
                        g_stats.hdMiss += g_stats.on;
                }
#endif
                it->second.lastBatchId = m_hwBatchId;
                slot = it->second.slot;
                if (outCanonicalKey)
                    *outCanonicalKey = it->second.canonicalKey;
                if (outAlphaBounds)
                    *outAlphaBounds = it->second.alphaBounds;
                if (outHdLayerTag)
                    *outHdLayerTag = it->second.hdLayerTag;
                writeSubOutputs(slot);
                const HwTexSeenVal seenVal{slot, it->second.canonicalKey, it->second.alphaBounds, it->second.hdLayerTag};
                m_hwTexSeen.emplace(f, seenVal);
                m_hwTexLastValid = true;
                m_hwTexLastKey = f;
                m_hwTexLastVal = seenVal;
                recordLastMeta();
                ++m_hwTexHitsTotal;
                if (g_stats.on)
                    ++g_stats.hwTexHits;
                return key;
            }
        }
        g_stats.hwTexMiss[miss] += g_stats.on;
    }
    else
        g_stats.hwTexMiss[0] += g_stats.on;

    int32_t hdStatus = -1;
    uint64_t hdCanonicalKey = 0u;
    uint8_t hdLayerTag = 0u;
    uint16_t hdAlphaBounds = 0xFF00u;
    bool texDynamicGpu = (miss == 3);
#if PS2X_GS_HW
    if (hdActiveUnlocked())
    {
        const uint32_t tbwSafe = std::max<uint32_t>(c.tex0.tbw, 1u);
        uint32_t hdFirst = first, hdLast = last;
        if (!staging && (!cacheable || subX != 0u || subY != 0u ||
                         origW != static_cast<uint32_t>(w) || origH != static_cast<uint32_t>(h)))
            computePsmPageRange(c.tex0.psm, c.tex0.tbp0, tbwSafe, subX, subY,
                                subX + origW - 1u, subY + origH - 1u, hdFirst, hdLast);
        const bool clutGpuOverwritten =
            (m_hdGpuWrittenClutMask != 0u) && ((m_hdGpuWrittenClutMask & hwClutGroupMask(c.tex0.psm, c.tex0.cpsm, c.tex0.csa)) != 0u);
        bool texGpuOverwritten = false;
        if (!staging && cacheable && maskOverlapsRange(m_hdGpuWrittenPages, hdFirst, hdLast))
            (void)filterPagesByBlockRectCached(m_blockFootprintCache,
                                               m_hdGpuWrittenPages, m_hdGpuWrittenBlocks, c.tex0.psm, c.tex0.tbp0,
                                               tbwSafe,
                                               static_cast<int32_t>(subX), static_cast<int32_t>(subY),
                                               static_cast<int32_t>(subX + origW) - 1, static_cast<int32_t>(subY + origH) - 1,
                                               texGpuOverwritten);
        const bool vramGpuOverwritten = !staging && cacheable && (clutGpuOverwritten || texGpuOverwritten);
        if (vramGpuOverwritten)
            texDynamicGpu = true;
        if (vramGpuOverwritten)
        {
            g_stats.hdGpuSkip += g_stats.on;
        }
        else
        {
            if (staging && stagingRrh > 0u)
            {
                const uint32_t rrw = (stagingTexRect >> 22u) & 0x3FFu;
                const uint8_t *words = static_cast<const uint8_t *>(m_cur.uploadStaging.mapped) +
                                       (stagingTexOff & 0x7FFFFFFFu);
                hdCanonicalKey = ps2gs::computeCanonicalTextureKey(rrw, stagingRrh, words);
                hdStatus = m_hdMgr->lookupOrRequest(hdCanonicalKey, &hdLayerTag, &hdAlphaBounds);
                if (hdStatus < 0 && (stagingTexRect & 0x3FFFFFu) == 0u)
                {
                    if (const auto fbIt = m_hdRmwFallback.find(c.tex0.tbp0); fbIt != m_hdRmwFallback.end())
                    {
                        const HdPatchBase &fb = fbIt->second;
                        if (fb.tbw == std::max<uint32_t>(c.tex0.tbw, 1u) && fb.psm == c.tex0.psm &&
                            fb.origW == rrw && fb.origH == stagingRrh)
                        {
                            hdCanonicalKey = fb.canonicalKey;
                            hdStatus = m_hdMgr->lookupOrRequest(hdCanonicalKey, &hdLayerTag, &hdAlphaBounds);
                        }
                    }
                }
            }
            else
            {
                const bool indexed = isFourBitIndexedPsm(c.tex0.psm) || isEightBitIndexedPsm(c.tex0.psm);
                const HdKeyCacheKey hk{
                    c.tex0.tbp0,
                    tbwSafe,
                    static_cast<uint16_t>(subX),
                    static_cast<uint16_t>(subY),
                    static_cast<uint16_t>(std::min<uint32_t>(origW, 0xFFFFu)),
                    static_cast<uint16_t>(std::min<uint32_t>(origH, 0xFFFFu)),
                    static_cast<uint8_t>(c.tex0.psm),
                    indexed ? static_cast<uint8_t>(c.tex0.cpsm) : uint8_t{0u},
                    indexed ? static_cast<uint8_t>(c.tex0.csm) : uint8_t{0u},
                    indexed ? static_cast<uint8_t>(c.tex0.csa) : uint8_t{0u},
                    indexed ? hdShadowClutHashUnlocked(c.tex0.psm, c.tex0.cpsm, c.tex0.csm, c.tex0.csa) : 0ull};
                bool hit = false;
                if (auto kIt = m_hdKeyCache.find(hk); kIt != m_hdKeyCache.end())
                {
                    bool fresh = (kIt->second.vramGen == m_hdShadowVramGen);
                    if (!fresh)
                    {
                        fresh = true;
                        for (uint32_t p = kIt->second.firstPage;
                             fresh && p <= kIt->second.lastPage && p - kIt->second.firstPage < 512u; ++p)
                            fresh = m_hdShadowPageGen[p & 511u] <= kIt->second.vramGen;
                        if (fresh)
                            kIt->second.vramGen = m_hdShadowVramGen;
                    }
                    if (fresh)
                    {
                        hit = true;
                        hdCanonicalKey = kIt->second.canonicalKey;
                        hdStatus = kIt->second.inPack ? m_hdMgr->lookupOrRequest(hdCanonicalKey, &hdLayerTag, &hdAlphaBounds) : -1;
                        if (hdStatus >= 0 && subX == 0u && subY == 0u)
                        {
                            const auto fbIt = m_hdRmwFallback.find(c.tex0.tbp0);
                            if (fbIt == m_hdRmwFallback.end() || fbIt->second.canonicalKey != hdCanonicalKey)
                            {
                                HdPatchBase pb{
                                    hdCanonicalKey, hk.clutHash, tbwSafe, origW, origH, 0u,
                                    kIt->second.firstPage, kIt->second.lastPage,
                                    static_cast<uint8_t>(c.tex0.psm), hk.cpsm, hk.csm, hk.csa, {}};
                                collectBlockRectPages(c.tex0.psm, c.tex0.tbp0, tbwSafe, 0, 0,
                                                      static_cast<int32_t>(origW) - 1, static_cast<int32_t>(origH) - 1,
                                                      pb.pageBlocks);
                                m_hdLastMatchedByTbp[c.tex0.tbp0] = std::move(pb);
                                m_hdRmwFallback.erase(c.tex0.tbp0);
                            }
                        }
                    }
                }
                if (!hit)
                {
                    hdCanonicalKey = ps2gs::computeCanonicalTextureKeyFromVram(
                        m_hdShadowVram.data(), m_hdShadowClut.data(), c.tex0.tbp0, tbwSafe,
                        c.tex0.psm, origW, origH, c.tex0.cpsm, c.tex0.csm, c.tex0.csa, m_hdScratchRgba,
                        subX, subY);
                    hdStatus = m_hdMgr->lookupOrRequest(hdCanonicalKey, &hdLayerTag, &hdAlphaBounds);
                    if (hdStatus >= 0 && subX == 0u && subY == 0u)
                    {
                        HdPatchBase pb{
                            hdCanonicalKey, hk.clutHash, tbwSafe, origW, origH, 0u,
                            static_cast<uint16_t>(hdFirst), static_cast<uint16_t>(hdLast),
                            static_cast<uint8_t>(c.tex0.psm), hk.cpsm, hk.csm, hk.csa, {}};
                        collectBlockRectPages(c.tex0.psm, c.tex0.tbp0, tbwSafe, 0, 0,
                                              static_cast<int32_t>(origW) - 1, static_cast<int32_t>(origH) - 1,
                                              pb.pageBlocks);
                        m_hdLastMatchedByTbp[c.tex0.tbp0] = std::move(pb);
                        m_hdRmwFallback.erase(c.tex0.tbp0);
                    }
                    else if (hdStatus < 0 && subX == 0u && subY == 0u)
                    {
                        if (const auto fbIt = m_hdRmwFallback.find(c.tex0.tbp0); fbIt != m_hdRmwFallback.end())
                        {
                            const HdPatchBase &fb = fbIt->second;
                            if (fb.tbw == tbwSafe && fb.psm == c.tex0.psm &&
                                fb.origW == origW && fb.origH == origH &&
                                fb.cpsm == hk.cpsm && fb.csm == hk.csm && fb.csa == hk.csa &&
                                fb.clutHash == hk.clutHash)
                            {
                                hdCanonicalKey = fb.canonicalKey;
                                hdStatus = m_hdMgr->lookupOrRequest(hdCanonicalKey, &hdLayerTag, &hdAlphaBounds);
                            }
                        }
                    }
                    if (m_hdKeyCache.size() >= 16384u)
                        m_hdKeyCache.clear();
                    m_hdKeyCache[hk] = HdKeyCacheEntry{hdCanonicalKey, m_hdShadowVramGen,
                                                       static_cast<uint16_t>(hdFirst),
                                                       static_cast<uint16_t>(hdLast), hdStatus >= 0};
                }
            }
            if (hdStatus > 0)
            {
                g_stats.hdHit += g_stats.on;
                m_redrawLastHdKey = hdCanonicalKey;
                m_redrawLastHdOrigW = origW;
                m_redrawLastHdOrigH = origH;
                slot = 0x80000000u | static_cast<uint32_t>(hdStatus);
                if (outHdSubRect)
                    *outHdSubRect = subRectPacked;
                if (outCanonicalKey)
                    *outCanonicalKey = hdCanonicalKey;
                if (outAlphaBounds)
                    *outAlphaBounds = hdAlphaBounds;
                if (outHdLayerTag)
                    *outHdLayerTag = hdLayerTag;
                const HwTexSeenVal seenVal{slot, hdCanonicalKey, hdAlphaBounds, hdLayerTag};
                m_hwTexSeen.emplace(f, seenVal);
                m_hwTexLastValid = true;
                m_hwTexLastKey = f;
                m_hwTexLastVal = seenVal;
                recordLastMeta();
                if (cacheable)
                {
                    m_hwTexCache[ck] = HwTex{slot, staging ? first : hdFirst, staging ? last : hdLast,
                                             m_hwGenTick, hdStatus, hdCanonicalKey, hdLayerTag,
                                             0u, 0u, hdAlphaBounds, m_hwBatchId};
                    m_hwTexNew.push_back(ck);
                }
                return key;
            }
            if (outCanonicalKey)
                *outCanonicalKey = hdCanonicalKey;
            if (hdStatus == 0)
                g_stats.hdPending += g_stats.on;
            else
                g_stats.hdMiss += g_stats.on;
        }
    }
#endif

    // Materialize deferred CLUT uploads only when an actual indexed texture decode needs m_clutGpu.
    const bool needsClutDecode = isFourBitIndexedPsm(c.tex0.psm) || isEightBitIndexedPsm(c.tex0.psm);
    if (needsClutDecode && !m_deferredClutCmds.empty())
    {
        const int prevUiTarget = m_activeUiTarget;
        flushDeferredClutsUnlocked(true);
        if (m_batchHw != (uiBatch ? 2 : 1))
            hwOpenBatchUnlocked(st, uiBatch, uiBatch ? prevUiTarget : -1);
        // flushDeferredClutsUnlocked may split/close the batch and clear m_batchReadsClut; restore it so the
        // following HwDecode gets a compute barrier after the flushed CLUT upload.
        m_batchReadsClut = true;
    }

    const int32_t decW = atlasSubShift ? std::clamp<int32_t>(static_cast<int32_t>(origW), 1, 1024) : w;
    const int32_t decH = atlasSubShift ? std::clamp<int32_t>(static_cast<int32_t>(origH), 1, 1024) : h;
    const uint32_t decStagingOff = staging ? (stagingTexOff | 0x40000000u) : (atlasSubShift ? 0x40000000u : 0u);
    const uint32_t decStagingRect = staging ? stagingTexRect : (atlasSubShift ? (subRectPacked & 0x003FFFFFu) : 0u);

    constexpr int32_t kHalf = gshw::kAtlasSize / 2; // textures are at most 1024 high: either half takes any
    // Reuse a stale cacheable top-half atlas slot in-place when no draw in the current open/split batch reads it,
    // and route GPU-written dynamic textures without a cache slot to the per-batch scratch half so they never overflow
    // m_hwShelf[0] and trigger global hwTexFlushUnlocked() wipes.
    int32_t ax = 0, ay = 0;
    bool reusedTopSlot = false;
    bool storeInCache = cacheable;
    if (cacheable && !m_hwSplit)
    {
        if (auto reuseIt = m_hwTexCache.find(ck);
            reuseIt != m_hwTexCache.end() &&
            (reuseIt->second.slot & 0x80000000u) == 0u &&
            reuseIt->second.lastBatchId != m_hwBatchId &&
            reuseIt->second.decW == static_cast<uint16_t>(decW) &&
            reuseIt->second.decH == static_cast<uint16_t>(decH) &&
            static_cast<int32_t>(reuseIt->second.slot >> 16u) < kHalf)
        {
            ax = static_cast<int32_t>(reuseIt->second.slot & 0xFFFFu);
            ay = static_cast<int32_t>(reuseIt->second.slot >> 16u);
            reusedTopSlot = true;
        }
    }
    if (!reusedTopSlot)
    {
        const bool useScratch = !cacheable || texDynamicGpu;
        if (useScratch)
        {
            storeInCache = false;
            if (cacheable)
            {
                if (auto oldIt = m_hwTexCache.find(ck);
                    oldIt != m_hwTexCache.end() && (oldIt->second.slot & 0x80000000u) != 0u)
                    m_hwTexCache.erase(oldIt);
            }
        }
        HwShelf &shelf = m_hwShelf[useScratch ? 1 : 0];
        auto fits = [&] {
            if (shelf.x + decW > gshw::kAtlasSize)
                shelf = {0, shelf.y + shelf.h, 0};
            return shelf.y + decH <= kHalf;
        };
        if (!fits()) // full: the batch closes first, the batches before it still read the old texels
        {
            const int prevUiTarget = m_activeUiTarget;
            statClose(kCloseAtlas);
            closeTileBatchUnlocked();
            if (!useScratch)
            {
                hwTexFlushUnlocked(); // shortcut: no LRU, the whole cache goes; upgrade if kCloseAtlas shows up per field
                shelf = {};
            }
            hwOpenBatchUnlocked(st, uiBatch, uiBatch ? prevUiTarget : -1); // the scratch half starts over
        }
        ax = shelf.x;
        ay = shelf.y + (useScratch ? kHalf : 0);
        shelf.x += decW;
        shelf.h = std::max(shelf.h, decH);
    }
    const uint16_t ps2AlphaBounds = computePs2TexAlphaBoundsUnlocked(st);
    slot = static_cast<uint32_t>(ax) | (static_cast<uint32_t>(ay) << 16u);
    m_hwDecodes.push_back({ax, ay, decW, decH, f[0], f[1], texDim, f[3], decStagingOff, decStagingRect});
    writeSubOutputs(slot);
    if (outAlphaBounds)
        *outAlphaBounds = ps2AlphaBounds;
    const HwTexSeenVal seenVal{slot, hdCanonicalKey, ps2AlphaBounds, 0u};
    m_hwTexSeen.emplace(f, seenVal);
    m_hwTexLastValid = true;
    m_hwTexLastKey = f;
    m_hwTexLastVal = seenVal;
    recordLastMeta();
    if (storeInCache)
    {
        m_hwTexCache[ck] = HwTex{slot, first, last, m_hwGenTick, hdStatus, hdCanonicalKey, 0u,
                                 static_cast<uint16_t>(decW), static_cast<uint16_t>(decH), ps2AlphaBounds, m_hwBatchId};
        m_hwTexNew.push_back(ck);
    }
    return key;
}

namespace
{
    bool hwShapesOverlapSat(const GSVulkanBackend::HwShape &a, const GSVulkanBackend::HwShape &b)
    {
        auto separated = [](const GSVulkanBackend::HwShape &p, const GSVulkanBackend::HwShape &q) {
            for (int i = 0; i < p.n; ++i)
            {
                const int j = (i + 1) % p.n;
                const int64_t nx = int64_t(p.y[j]) - p.y[i], ny = int64_t(p.x[i]) - p.x[j];
                if (nx == 0 && ny == 0)
                    continue;
                int64_t pLo = INT64_MAX, pHi = INT64_MIN, qLo = INT64_MAX, qHi = INT64_MIN;
                for (int k = 0; k < p.n; ++k)
                {
                    const int64_t d = nx * p.x[k] + ny * p.y[k];
                    pLo = std::min(pLo, d);
                    pHi = std::max(pHi, d);
                }
                for (int k = 0; k < q.n; ++k)
                {
                    const int64_t d = nx * q.x[k] + ny * q.y[k];
                    qLo = std::min(qLo, d);
                    qHi = std::max(qHi, d);
                }
                if (pHi <= qLo || qHi <= pLo) // touching edges share no pixel center
                    return true;
            }
            return false;
        };
        return !separated(a, b) && !separated(b, a);
    }
}

// Two convex outlines share an inner point: no edge of either separates them. Touching does not count: the raster
// gives a sample on a shared edge to one side only, so the strips of a mesh stay in one two-pass run.
bool GSVulkanBackend::hwShapesOverlap(const HwShape &a, const HwShape &b)
{
    auto bounds = [](const HwShape &p, int32_t &loX, int32_t &loY, int32_t &hiX, int32_t &hiY) {
        loX = hiX = p.x[0];
        loY = hiY = p.y[0];
        for (int i = 1; i < p.n; ++i)
        {
            loX = std::min(loX, p.x[i]);
            hiX = std::max(hiX, p.x[i]);
            loY = std::min(loY, p.y[i]);
            hiY = std::max(hiY, p.y[i]);
        }
    };
    int32_t aLoX, aLoY, aHiX, aHiY, bLoX, bLoY, bHiX, bHiY;
    bounds(a, aLoX, aLoY, aHiX, aHiY);
    bounds(b, bLoX, bLoY, bHiX, bHiY);
    if (aHiX <= bLoX || bHiX <= aLoX || aHiY <= bLoY || bHiY <= aLoY)
        return false;
    return hwShapesOverlapSat(a, b);
}

// The draw just recorded (encodedIdx: record index | triangle bit) into the open raster batch; [x0, x1] x [y0, y1]:
// the 1x pixels it can reach (its bins); shape: its outline, for the runs of two-pass keys.
void GSVulkanBackend::hwAddDrawUnlocked(uint32_t encodedIdx, int key, uint32_t slot, const GSDrawState &st, int x0,
                                        int y0, int x1, int y1, const HwShape &shape) const
{
    const int32_t S = static_cast<int32_t>(m_scale.load(std::memory_order_relaxed));
    const GSContext &c = st.context;
    const uint32_t idx = encodedIdx & 0x7FFFFFFFu;
    static_cast<uint32_t *>(m_cur.hwEntryBuf.mapped)[m_hwEntryCount] = encodedIdx;
    static_cast<uint32_t *>(m_cur.hwSlotBuf.mapped)[(encodedIdx & 0x80000000u) ? 0x100000u + idx : idx] = slot;
    const int32_t sx0 = static_cast<int32_t>(c.scissor.x0) * S, sy0 = static_cast<int32_t>(c.scissor.y0) * S;
    const int32_t sx1 = (static_cast<int32_t>(c.scissor.x1) + 1) * S, sy1 = (static_cast<int32_t>(c.scissor.y1) + 1) * S;
    gshw::Run *last = m_hwRuns.size() > m_hwOpen.firstRun ? &m_hwRuns.back() : nullptr;
    // A two-pass run draws all its passing samples before its failing ones (or a partial FBMSK all its AND passes
    // before its OR passes): exact while none of its draws overlap.
    const bool twoPass = ((key >> 12) & 3) != 0 || (key & gshw::kKeyMsk) != 0;
    bool join = last && last->key == key && last->x0 == sx0 && last->y0 == sy0 && last->x1 == sx1 && last->y1 == sy1 &&
                last->first + last->count == m_hwEntryCount;
    constexpr size_t kMaxGroup = 64; // shortcut: the overlap test is O(n^2) per run, a grid when longer runs pay
    int32_t sMinX = 0, sMinY = 0, sMaxX = 0, sMaxY = 0;
    if (twoPass)
    {
        sMinX = sMaxX = shape.x[0];
        sMinY = sMaxY = shape.y[0];
        for (int k = 1; k < shape.n; ++k)
        {
            sMinX = std::min(sMinX, shape.x[k]);
            sMaxX = std::max(sMaxX, shape.x[k]);
            sMinY = std::min(sMinY, shape.y[k]);
            sMaxY = std::max(sMaxY, shape.y[k]);
        }
        if (join)
        {
            if (m_hwGroup.size() >= kMaxGroup)
                join = false;
            else
            {
                for (size_t i = 0; i < m_hwGroup.size(); ++i)
                {
                    const HwGroupEntry &g = m_hwGroup[i];
                    if (g.maxX > sMinX && sMaxX > g.minX && g.maxY > sMinY && sMaxY > g.minY &&
                        hwShapesOverlapSat(g.shape, shape))
                    {
                        join = false;
                        break;
                    }
                }
            }
        }
    }
    if (join)
        ++last->count;
    else
    {
        m_hwRuns.push_back({key, m_hwEntryCount, 1u, sx0, sy0, sx1, sy1});
        m_hwGroup.clear();
    }
    if (twoPass)
        m_hwGroup.push_back({shape, sMinX, sMinY, sMaxX, sMaxY});
    ++m_hwEntryCount;
    m_hwOpen.x0 = std::min(m_hwOpen.x0, x0);
    m_hwOpen.y0 = std::min(m_hwOpen.y0, y0);
    m_hwOpen.x1 = std::max(m_hwOpen.x1, x1 + 1);
    m_hwOpen.y1 = std::max(m_hwOpen.y1, y1 + 1);
    m_hwOpen.z = m_hwOpen.z || ((key >> 6) & 3) >= 2 || ((key >> 8) & 1) != 0;
}

// Ficha gpu-modo-c 3b: an upload or a CLUT load that changes only what the open raster batch's draws textured from
// splits the batch instead of closing it: the draws' decodes and 1x pass go now, their runs stay in the batch, whose
// render pass goes on until its target changes. Only while every page of the batch's rect is fresh in its images: the
// loads at the batch's start would otherwise read 1x words the split's 1x pass has already drawn.
// PS2X_GS_HWSPLIT=0: every such point closes the batch (the check that the split changes no image).
bool GSVulkanBackend::hwSplitUnlocked() const
{
    static const bool kOn = [] { const char *v = std::getenv("PS2X_GS_HWSPLIT"); return !v || *v != '0'; }();
    if (!kOn || m_batchHw != 1 || m_batchDraws.empty() || m_hwOpen.readTargetMask != 0u)
        return false;
    const gshw::Batch &bt = m_hwOpen;
    for (int k = 0; k < (bt.z ? 2 : 1); ++k)
    {
        const bool z = k == 1;
        const uint32_t bp = z ? bt.zbp : bt.fbp, psm = z ? bt.zpsm : bt.fpsm;
        const int lo = z ? gshw::kTargets : 0, hi = z ? gshw::kTargets + gshw::kZTargets : gshw::kTargets;
        int idx = -1;
        for (int i = lo; i < hi && idx < 0; ++i) // as hwImageUnlocked, without taking an image
            if (m_hwTargets[i].used && m_hwTargets[i].bp == bp && m_hwTargets[i].fbw == bt.fbw && m_hwTargets[i].psm == psm)
                idx = i;
        if (idx < 0)
            return false;
        PageMask pages{};
        hwPagesUnlocked(m_hwTargets[idx], bt.x0, bt.y0, bt.x1, bt.y1, pages);
        bool anyStale = false;
        for (uint32_t w = 0u; w < pages.size(); ++w)
        {
            if (pages[w] & ~m_hwTargets[idx].fresh[w])
                return false;
            anyStale = anyStale || ((pages[w] & m_hwTargets[idx].stalePages[w]) != 0ull);
        }
        if (anyStale)
        {
            BlockMask batchBlocks{};
            stampBlockRect(m_hwTargets[idx].psm, m_hwTargets[idx].bp, m_hwTargets[idx].fbw, bt.x0, bt.y0, bt.x1 - 1, bt.y1 - 1,
                           &batchBlocks);
            for (uint32_t w = 0u; w < pages.size(); ++w)
                for (uint64_t bits = pages[w] & m_hwTargets[idx].stalePages[w]; bits; bits &= bits - 1ull)
                {
                    const uint32_t page = w * 64u + static_cast<uint32_t>(std::countr_zero(bits));
                    if ((m_hwTargets[idx].staleBlocks[page] & batchBlocks[page]) != 0u)
                        return false;
                }
        }
    }
    const PageMask writes = m_batchWritePages, zReads = m_batchZReadPages;
    const uint32_t frameKey = m_batchFrameKey;
    m_hwSplitting = true;
    closeTileBatchUnlocked();
    m_hwSplitting = false;
    // The batch still draws its target: uploads, copies and draws check against it as before.
    m_batchWritePages = writes;
    m_batchReadPages = m_batchZReadPages = zReads;
    m_batchFrameKey = frameKey;
    return true;
}

// The open batch closes empty: its runs and textures go.
void GSVulkanBackend::hwDropOpenUnlocked() const
{
    if (m_batchHw == 1)
    {
        m_hwRuns.resize(m_hwOpen.firstRun);
        m_hwDecodes.resize(m_hwOpen.firstDecode);
    }
    for (const HwTexKey &k : m_hwTexNew) // never decoded
        m_hwTexCache.erase(k);
    g_stats.hwTexDrop += g_stats.on ? m_hwTexNew.size() : 0u;
    m_hwTexNew.clear();
    m_batchHw = -1;
    m_hwSplit = false;
    m_hwTexSeen.clear();
    m_hwTexLastValid = false;
}

void GSVulkanBackend::hwClearSubmissionUnlocked() const
{
    m_batchHw = -1;
    m_hwSplit = false;
    m_hwTexSeen.clear();
    m_hwTexLastValid = false;
    m_hwBatches.clear();
    m_hwRuns.clear();
    m_hwDecodes.clear();
    m_hwSyncs.clear();
    m_hwCopyRects.clear();
    m_hwEntryCount = 0u;
}

// Target images (ficha gs-hibrido-c passo 1). Each raster target keeps its color image, and each Z buffer its depth
// image (shared by the color images that use it), across batches and submissions; per page of VRAM it knows whether its image holds what the planes hold (fresh) and whether the planes
// are behind it (newer, a subset of fresh). The planes are read only by the subsample pass of compute batches, the
// raster's loads, the scaled present and the tests (textures and readbacks read the 1x VRAM, which the 1x pass keeps
// exact), so a store is queued only before those; a load only for the pages a batch reaches that are not fresh.
// Invariant: a page newer in one image is fresh in no other. Everything here runs in m_cmds order.
void GSVulkanBackend::hwPagesUnlocked(const HwTarget &t, int32_t x0, int32_t y0, int32_t x1, int32_t y1,
                                      PageMask &out) const
{
    const uint32_t base = t.bp >> 5u;
    const int32_t ph = (t.psm & 2u) ? 64 : 32; // 16-bit pages (CT16*, Z16*) are 64x64, the 32-bit ones 64x32
    x1 = std::min<int32_t>(x1, static_cast<int32_t>(std::min(t.fbw * 64u, kHwImageW)));
    y1 = std::min<int32_t>(y1, static_cast<int32_t>(kHwImageH));
    for (int32_t cy = std::max(y0, 0) / ph; cy * ph < y1; ++cy)
        for (int32_t cx = std::max(x0, 0) / 64; cx * 64 < x1; ++cx)
        {
            const uint32_t page = (base + static_cast<uint32_t>(cy) * t.fbw + static_cast<uint32_t>(cx)) & 511u;
            out[page >> 6u] |= 1ull << (page & 63u);
        }
}

// Appends to m_hwSyncs one rect per row run of image i's pages in pages; returns how many.
uint32_t GSVulkanBackend::hwRectsUnlocked(int i, const PageMask &pages) const
{
    const HwTarget &t = m_hwTargets[i];
    const bool z = i >= gshw::kTargets;
    const int32_t slot = z ? i - gshw::kTargets : i;
    const uint32_t base = t.bp >> 5u;
    const int32_t ph = (t.psm & 2u) ? 64 : 32;
    const int32_t cols = static_cast<int32_t>(std::min(t.fbw, kHwImageW / 64u));
    const int32_t rows = static_cast<int32_t>(kHwImageH) / ph;
    const uint32_t S = m_scale.load(std::memory_order_relaxed);
    uint32_t n = 0;
    for (int32_t cy = 0; cy < rows; ++cy)
        for (int32_t cx = 0; cx < cols;)
        {
            auto pageOf = [&](int32_t c) {
                return (base + static_cast<uint32_t>(cy) * t.fbw + static_cast<uint32_t>(c)) & 511u;
            };
            auto has = [&](int32_t c) {
                const uint32_t page = pageOf(c);
                return ((pages[page >> 6u] >> (page & 63u)) & 1ull) != 0ull;
            };
            if (!has(cx))
            {
                ++cx;
                continue;
            }
            const uint32_t firstMask = ~t.staleBlocks[pageOf(cx)];
            int32_t end = cx + 1;
            if (firstMask == 0xFFFFFFFFu)
                while (end < cols && has(end) && t.staleBlocks[pageOf(end)] == 0u)
                    ++end;
            if (firstMask != 0u)
            {
                m_hwSyncs.push_back({slot, z ? gshw::kSyncZ : gshw::kSyncColor, cx * 64, cy * ph, end * 64, (cy + 1) * ph,
                                     t.bp, t.fbw, t.psm, t.bp, t.psm, firstMask});
                if (g_stats.on)
                    g_stats.hwSync += uint64_t(end - cx) * 64u * uint64_t(ph) * S * S;
                ++n;
            }
            cx = end;
        }
    return n;
}

// Queues the store of every image's (or color image's) newer pages among pages (one image: only); true when queued.
bool GSVulkanBackend::hwStoreUnlocked(const PageMask &pages, int only, int except, int why, bool colorOnly) const
{
    const uint32_t first = static_cast<uint32_t>(m_hwSyncs.size());
    const uint64_t before = g_stats.hwSync;
    PageMask stored{};
    for (int i = 0; i < (colorOnly ? gshw::kTargets : static_cast<int>(m_hwTargets.size())); ++i)
    {
        HwTarget &t = m_hwTargets[i];
        if (!t.used || (only >= 0 && i != only) || i == except)
            continue;
        PageMask m{};
        bool any = false;
        for (size_t w = 0; w < m.size(); ++w)
        {
            m[w] = t.newer[w] & pages[w];
            t.newer[w] &= ~pages[w];
            any = any || m[w];
        }
        if (any)
            hwRectsUnlocked(i, m);
        if (any)
            mergeMasks(stored, m);
    }
    hwEnsurePlanesUnlocked(stored); // a raster page without a plane (passo 4) gets one before the store
    mergeMasks(m_cmdWritePages, stored);
    const uint32_t count = static_cast<uint32_t>(m_hwSyncs.size()) - first;
    if (g_stats.on)
    {
        g_stats.hwStore += g_stats.hwSync - before;
        g_stats.hwStoreWhy[why] += g_stats.hwSync - before;
    }
    if (!count)
        return false;
    PendingCmd cmd{};
    cmd.kind = CmdKind::HwStore;
    cmd.firstTile = first;
    cmd.tileCount = count;
    m_cmds.push_back(cmd);
    return true;
}

// Something other than an image's store rewrote the planes of pages (or the 1x pages a plane-less page shows):
// no image holds them any more. A newer page here was the planes' content that mode B discards too.
void GSVulkanBackend::hwPlanesChangedUnlocked(const PageMask &pages, int except, int why) const
{
    for (int i = 0; i < static_cast<int>(m_hwTargets.size()); ++i)
    {
        if (i == except)
            continue;
        for (uint32_t w = 0u; w < pages.size(); ++w)
        {
            const uint64_t dropped = m_hwTargets[i].fresh[w] & pages[w];
            if (g_stats.on)
                g_stats.hwDropWhy[why] += static_cast<uint64_t>(std::popcount(dropped));
            for (uint64_t bits = dropped; bits; bits &= bits - 1ull)
            {
                const uint32_t page = w * 64u + static_cast<uint32_t>(std::countr_zero(bits));
                m_hwTargets[i].usedBlocks[page] = 0u;
                m_hwTargets[i].staleBlocks[page] = 0u;
            }
            if (dropped != 0ull)
                m_hwTargets[i].usedRectValid = false;
            m_hwTargets[i].fresh[w] &= ~pages[w];
            m_hwTargets[i].newer[w] &= ~pages[w];
            m_hwTargets[i].stalePages[w] &= ~pages[w];
        }
    }
}

// The image (color, or depth: z) that holds buffer (bp, fbw, psm): a free one when none does, else the least recently
// used of its kind, whose newer pages go back first.
int GSVulkanBackend::hwImageUnlocked(bool z, uint32_t bp, uint32_t fbw, uint32_t psm, int protectSlot) const
{
    const int lo = z ? gshw::kTargets : 0, hi = z ? gshw::kTargets + gshw::kZTargets : gshw::kTargets;
    int slot = -1;
    for (int i = lo; i < hi && slot < 0; ++i)
    {
        const HwTarget &t = m_hwTargets[i];
        if (t.used && t.bp == bp && t.fbw == fbw && t.psm == psm)
            slot = i;
    }
    if (slot < 0)
    {
        for (int i = lo; i < hi && slot < 0; ++i)
            if (!m_hwTargets[i].used && m_hwRaster->target(i - lo, z))
                slot = i;
        if (slot < 0) // slot 0 of each kind always exists, so some image of the kind is in use
        {
            const uint32_t readMask = (!z && m_batchHw == 1) ? m_hwOpen.readTargetMask : 0u;
            for (int i = lo; i < hi; ++i)
            {
                if (!m_hwTargets[i].used || i == protectSlot ||
                    (!z && m_batchHw == 1 && (i == m_hwOpen.slot || (readMask & (1u << i)) != 0u)))
                    continue;
                if (slot < 0 || m_hwTargets[i].lastUse < m_hwTargets[slot].lastUse)
                    slot = i;
            }
            if (slot < 0)
                return -1;
            PageMask all;
            all.fill(~0ull);
            hwStoreUnlocked(all, slot, -1, z ? 2 : 1);
        }
        m_hwTargets[slot] = HwTarget{true, bp, fbw, psm};
    }
    m_hwTargets[slot].lastUse = ++m_hwUse;
    return slot;
}

int GSVulkanBackend::hwDirectTargetSlotUnlocked(const GSDrawState &st, int32_t texExtW, int32_t texExtH,
                                                const PageMask *excludePages,
                                                const HdUvRect *sampleUv,
                                                uint32_t *outSlotWord) const
{
    if (!noPass1xUnlocked() || !st.prim.tme || st.overrideHdId != 0u)
        return -1;
    const GSContext &c = st.context;
    if (c.tex0.psm != GS_PSM_CT32)
        return -1;
    const uint32_t tbw = std::max<uint32_t>(c.tex0.tbw, 1u);
    const uint32_t fbpBlock = GSInternal::framePageBaseToBlock(c.frame.fbp);
    if (c.tex0.tbp0 == fbpBlock)
        return -1;
    const uint32_t maxW = std::min(tbw * 64u, kHwImageW);
    const int32_t rx0 = (sampleUv && sampleUv->valid) ? sampleUv->minU : 0;
    const int32_t ry0 = (sampleUv && sampleUv->valid) ? sampleUv->minV : 0;
    const int32_t rx1 = (sampleUv && sampleUv->valid) ? (sampleUv->maxU + 1) : texExtW;
    const int32_t ry1 = (sampleUv && sampleUv->valid) ? (sampleUv->maxV + 1) : texExtH;
    if (rx0 < 0 || ry0 < 0 || rx1 <= rx0 || ry1 <= ry0 ||
        static_cast<uint32_t>(rx1) > maxW || static_cast<uint32_t>(ry1) > kHwImageH)
        return -1;
    for (int i = 0; i < gshw::kTargets; ++i)
    {
        const HwTarget &t = m_hwTargets[i];
        if (!t.used || t.psm != GS_PSM_CT32 || t.bp != c.tex0.tbp0 || t.fbw != tbw)
            continue;
        if (m_batchHw == 1 && (m_hwOpen.readTargetMask & (1u << static_cast<uint32_t>(i))) == 0u &&
            std::popcount(m_hwOpen.readTargetMask) >= gshw::kTargets - 1)
        {
            // Keep at least one evictable color slot if the open batch's destination target is not yet resident.
            bool dstResident = false;
            for (int j = 0; j < gshw::kTargets; ++j)
            {
                const HwTarget &d = m_hwTargets[j];
                if (d.used && d.bp == m_hwOpen.fbp && d.fbw == m_hwOpen.fbw && d.psm == m_hwOpen.fpsm)
                {
                    dstResident = true;
                    break;
                }
            }
            if (!dstResident)
                continue;
        }
        PageMask texPages{};
        hwPagesUnlocked(t, rx0, ry0, rx1, ry1, texPages);
        if (excludePages && masksOverlap(texPages, *excludePages))
            continue;
        if (m_batchHw == 1 && masksOverlap(texPages, m_batchWritePages))
            continue;
        bool ok = true;
        bool partialBlocks = false;
        for (size_t w = 0u; w < texPages.size() && ok; ++w)
        {
            const uint64_t tp = texPages[w];
            if ((tp & ~t.fresh[w]) != 0ull || (tp & t.stalePages[w]) != 0ull)
            {
                ok = false;
                break;
            }
            for (uint64_t bits = tp; bits; bits &= bits - 1ull)
            {
                const uint32_t page = static_cast<uint32_t>(w * 64u) + static_cast<uint32_t>(std::countr_zero(bits));
                if (t.usedBlocks[page] != 0xFFFFFFFFu)
                {
                    partialBlocks = true;
                    break;
                }
            }
        }
        if (ok && partialBlocks)
        {
            BlockMask texBlocks{};
            stampBlockRect(GS_PSM_CT32, c.tex0.tbp0, tbw, rx0, ry0, rx1 - 1, ry1 - 1, &texBlocks);
            for (size_t w = 0u; w < texPages.size() && ok; ++w)
                for (uint64_t bits = texPages[w]; bits; bits &= bits - 1ull)
                {
                    const uint32_t page = static_cast<uint32_t>(w * 64u) + static_cast<uint32_t>(std::countr_zero(bits));
                    if ((texBlocks[page] & ~t.usedBlocks[page]) != 0u)
                    {
                        ok = false;
                        break;
                    }
                }
        }
        if (ok)
        {
            if (outSlotWord)
            {
                const uint32_t validCols = std::min<uint32_t>(t.fbw, kHwImageW / 64u);
                const uint32_t maxRows = kHwImageH / 32u;
                const uint32_t basePage = t.bp >> 5u;
                uint32_t validRows = static_cast<uint32_t>((ry1 + 31) / 32);
                while (validRows < maxRows)
                {
                    bool rowFresh = true;
                    for (uint32_t col = 0u; col < validCols; ++col)
                    {
                        const uint32_t p = (basePage + validRows * t.fbw + col) & 511u;
                        const uint64_t bit = 1ull << (p & 63u);
                        if ((t.fresh[p >> 6u] & bit) == 0ull || (t.stalePages[p >> 6u] & bit) != 0ull)
                        {
                            rowFresh = false;
                            break;
                        }
                    }
                    if (!rowFresh)
                        break;
                    ++validRows;
                }
                *outSlotWord = 0x40000000u | static_cast<uint32_t>(i & 3) |
                               ((validCols & 0x1Fu) << 4u) | ((validRows & 0x1Fu) << 9u);
            }
            return i;
        }
    }
    return -1;
}

bool GSVulkanBackend::tryHwLocalCopyUnlocked(const GSTransferCommand &command, const PageMask &dst) const
{
    if (!noPass1xUnlocked())
        return false;
    const uint8_t spsm = command.bitbltbuf.spsm;
    const uint8_t dpsm = command.bitbltbuf.dpsm;
    if (spsm != GS_PSM_CT32 || dpsm != GS_PSM_CT32 || command.trxpos.dir != 0u)
        return false;
    const uint32_t sbp = command.bitbltbuf.sbp;
    const uint32_t dbp = command.bitbltbuf.dbp;
    const uint32_t sbw = std::max<uint32_t>(command.bitbltbuf.sbw, 1u);
    const uint32_t dbw = std::max<uint32_t>(command.bitbltbuf.dbw, 1u);
    const uint32_t ssax = command.trxpos.ssax, ssay = command.trxpos.ssay;
    const uint32_t dsax = command.trxpos.dsax, dsay = command.trxpos.dsay;
    const uint32_t rrw = command.trxreg.rrw, rrh = command.trxreg.rrh;
    if ((sbp & 31u) != 0u || (dbp & 31u) != 0u || rrw == 0u || rrh == 0u)
        return false;

    int srcSlot = -1;
    uint32_t dstBp = 0u, dstFbw = 0u;
    std::vector<gshw::CopyRect> rects;

    // Form B: linear whole-page copy (sbw=dbw=1, 64 x 32*N pages, e.g. Busin 0's 4x 64x896 RTT copies).
    if (sbw == 1u && dbw == 1u && ssax == 0u && dsax == 0u && (ssay & 31u) == 0u && (dsay & 31u) == 0u &&
        rrw == 64u && (rrh & 31u) == 0u)
    {
        const uint32_t srcPage0 = (sbp >> 5u) + (ssay >> 5u);
        const uint32_t dstPage0 = (dbp >> 5u) + (dsay >> 5u);
        const uint32_t pageCount = rrh >> 5u;
        if (srcPage0 + pageCount > 512u || dstPage0 + pageCount > 512u ||
            (srcPage0 < dstPage0 + pageCount && dstPage0 < srcPage0 + pageCount))
            return false;
        for (int i = 0; i < gshw::kTargets; ++i)
        {
            const HwTarget &t = m_hwTargets[i];
            if (!t.used || t.psm != GS_PSM_CT32 || t.fbw == 0u || (t.bp & 31u) != 0u)
                continue;
            const uint32_t tBasePage = t.bp >> 5u;
            if (srcPage0 < tBasePage)
                continue;
            const uint32_t rel0 = srcPage0 - tBasePage;
            if (dstPage0 < rel0)
                continue;
            const uint32_t candDstBase = dstPage0 - rel0;
            if (candDstBase == tBasePage || candDstBase + rel0 + pageCount > 512u)
                continue;
            bool ok = true;
            for (uint32_t k = 0u; k < pageCount && ok; ++k)
            {
                const uint32_t sp = srcPage0 + k;
                const uint32_t w = sp >> 6u;
                const uint64_t bit = 1ull << (sp & 63u);
                const uint32_t rel = rel0 + k;
                const uint32_t px = rel % t.fbw;
                const uint32_t py = rel / t.fbw;
                if ((t.fresh[w] & bit) == 0ull || (t.stalePages[w] & bit) != 0ull ||
                    (px + 1u) * 64u > kHwImageW || (py + 1u) * 32u > kHwImageH)
                    ok = false;
            }
            if (!ok)
                continue;
            srcSlot = i;
            dstBp = candDstBase << 5u;
            dstFbw = t.fbw;
            for (uint32_t k = 0u; k < pageCount;)
            {
                const uint32_t rel = rel0 + k;
                const uint32_t px0 = rel % dstFbw;
                const uint32_t py = rel / dstFbw;
                uint32_t run = 1u;
                while (k + run < pageCount && px0 + run < dstFbw)
                    ++run;
                const int32_t sx = static_cast<int32_t>(px0 * 64u);
                const int32_t sy = static_cast<int32_t>(py * 32u);
                const int32_t rw = static_cast<int32_t>(run * 64u);
                if (!rects.empty() && rects.back().sx == sx && rects.back().w == rw &&
                    rects.back().sy + rects.back().h == sy)
                    rects.back().h += 32;
                else
                    rects.push_back({sx, sy, sx, sy, rw, 32});
                k += run;
            }
            break;
        }
    }
    // Form A: page-aligned 2D rect copy between same-stride CT32 targets.
    else if (dbw == sbw && sbp != dbp &&
             (ssax & 63u) == 0u && (ssay & 31u) == 0u && (dsax & 63u) == 0u && (dsay & 31u) == 0u &&
             (rrw & 63u) == 0u && (rrh & 31u) == 0u &&
             ssax + rrw <= std::min(sbw * 64u, kHwImageW) && ssay + rrh <= kHwImageH &&
             dsax + rrw <= std::min(dbw * 64u, kHwImageW) && dsay + rrh <= kHwImageH)
    {
        for (int i = 0; i < gshw::kTargets; ++i)
        {
            const HwTarget &t = m_hwTargets[i];
            if (!t.used || t.psm != GS_PSM_CT32 || t.bp != sbp || t.fbw != sbw)
                continue;
            PageMask srcPages{};
            hwPagesUnlocked(t, static_cast<int32_t>(ssax), static_cast<int32_t>(ssay),
                            static_cast<int32_t>(ssax + rrw), static_cast<int32_t>(ssay + rrh), srcPages);
            if (masksOverlap(srcPages, dst))
                continue;
            bool ok = true;
            for (size_t w = 0u; w < srcPages.size() && ok; ++w)
                if ((srcPages[w] & ~t.fresh[w]) != 0ull || (srcPages[w] & t.stalePages[w]) != 0ull)
                    ok = false;
            if (!ok)
                continue;
            srcSlot = i;
            dstBp = dbp;
            dstFbw = dbw;
            rects.push_back({static_cast<int32_t>(ssax), static_cast<int32_t>(ssay),
                             static_cast<int32_t>(dsax), static_cast<int32_t>(dsay),
                             static_cast<int32_t>(rrw), static_cast<int32_t>(rrh)});
            break;
        }
    }

    if (srcSlot < 0 || rects.empty())
        return false;

    if (!m_deferredClutCmds.empty() && masksOverlap(m_deferredClutReadPages, dst))
        flushDeferredClutsUnlocked(true);

    m_hwTargets[srcSlot].lastUse = ++m_hwUse;
    const int dstSlot = hwImageUnlocked(false, dstBp, dstFbw, GS_PSM_CT32, srcSlot);
    if (dstSlot < 0 || dstSlot == srcSlot)
        return false;

    for (uint32_t w = 0u; w < dst.size(); ++w)
    {
        for (uint64_t bits = dst[w] & m_dirty1x[w]; bits; bits &= bits - 1ull)
            m_dirty1xBlocks[w * 64u + static_cast<uint32_t>(std::countr_zero(bits))] = 0u;
        m_dirty1x[w] &= ~dst[w];
    }
    invalidateScaledPagesUnlocked(dst);
    const int32_t copyKey = (dstSlot << 16) | srcSlot;
    bool coalesced = false;
    if (!m_cmds.empty() && m_cmds.back().kind == CmdKind::HwCopyColor && m_cmds.back().hwBatch == copyKey &&
        static_cast<size_t>(m_cmds.back().firstTile) + m_cmds.back().tileCount == m_hwCopyRects.size())
    {
        const size_t baseIdx = m_cmds.back().firstTile;
        bool overlap = false;
        for (const gshw::CopyRect &nr : rects)
        {
            for (size_t i = baseIdx; i < m_hwCopyRects.size(); ++i)
            {
                const gshw::CopyRect &er = m_hwCopyRects[i];
                if (nr.dx < er.dx + er.w && er.dx < nr.dx + nr.w && nr.dy < er.dy + er.h && er.dy < nr.dy + nr.h)
                {
                    overlap = true;
                    break;
                }
            }
            if (overlap)
                break;
        }
        if (!overlap)
        {
            m_hwCopyRects.insert(m_hwCopyRects.end(), rects.begin(), rects.end());
            // Greedily merge adjacent rectangles with matching (dx-sx, dy-sy) offset (e.g. Busin 0's 4x 64x896 strips -> 1 512x448 copy).
            bool merged = true;
            while (merged)
            {
                merged = false;
                for (size_t i = baseIdx; i < m_hwCopyRects.size() && !merged; ++i)
                {
                    gshw::CopyRect &a = m_hwCopyRects[i];
                    for (size_t j = i + 1u; j < m_hwCopyRects.size(); ++j)
                    {
                        const gshw::CopyRect &b = m_hwCopyRects[j];
                        if ((a.dx - a.sx) != (b.dx - b.sx) || (a.dy - a.sy) != (b.dy - b.sy))
                            continue;
                        if (a.sx == b.sx && a.w == b.w && (a.sy + a.h == b.sy || b.sy + b.h == a.sy))
                        {
                            if (b.sy < a.sy)
                            {
                                a.sy = b.sy;
                                a.dy = b.dy;
                            }
                            a.h += b.h;
                            m_hwCopyRects.erase(m_hwCopyRects.begin() + static_cast<std::ptrdiff_t>(j));
                            merged = true;
                            break;
                        }
                        if (a.sy == b.sy && a.h == b.h && (a.sx + a.w == b.sx || b.sx + b.w == a.sx))
                        {
                            if (b.sx < a.sx)
                            {
                                a.sx = b.sx;
                                a.dx = b.dx;
                            }
                            a.w += b.w;
                            m_hwCopyRects.erase(m_hwCopyRects.begin() + static_cast<std::ptrdiff_t>(j));
                            merged = true;
                            break;
                        }
                    }
                }
            }
            m_cmds.back().tileCount = static_cast<uint32_t>(m_hwCopyRects.size() - baseIdx);
            coalesced = true;
        }
    }
    if (!coalesced)
    {
        const uint32_t firstRect = static_cast<uint32_t>(m_hwCopyRects.size());
        m_hwCopyRects.insert(m_hwCopyRects.end(), rects.begin(), rects.end());
        PendingCmd cmd{};
        cmd.kind = CmdKind::HwCopyColor;
        cmd.firstTile = firstRect;
        cmd.tileCount = static_cast<uint32_t>(rects.size());
        cmd.hwBatch = copyKey;
        m_cmds.push_back(cmd);
    }

    HwTarget &dstTgt = m_hwTargets[dstSlot];
    const uint32_t pKey = (GS_PSM_CT32 & 0x3Fu) | ((dstFbw & 0x3Fu) << 6u);
    for (uint32_t w = 0u; w < dst.size(); ++w)
    {
        const uint64_t bits = dst[w];
        if (bits == 0ull)
            continue;
        dstTgt.fresh[w] |= bits;
        dstTgt.newer[w] |= bits;
        dstTgt.stalePages[w] &= ~bits;
        m_dirty1x[w] |= bits;
        for (uint64_t b = bits; b; b &= b - 1ull)
        {
            const uint32_t page = w * 64u + static_cast<uint32_t>(std::countr_zero(b));
            dstTgt.staleBlocks[page] = 0u;
            dstTgt.usedBlocks[page] = 0xFFFFFFFFu;
            m_dirty1xBlocks[page] = 0xFFFFFFFFu;
            m_scalePages[page].pendingKey = pKey;
        }
    }
    dstTgt.usedRectValid = false;
    mergeMasks(m_cmdWritePages, dst);
    hwPagesWrittenUnlocked(dst, 2u);
    return true;
}

// The open raster batch takes its color image and, when it tests or writes Z, its depth image; the other images'
// newer pages it loads are stored first, then its stale pages are loaded at its start.
void GSVulkanBackend::hwPrepareBatchUnlocked() const
{
    gshw::Batch &bt = m_hwOpen;
    const int idx[2] = {hwImageUnlocked(false, bt.fbp, bt.fbw, bt.fpsm),
                        bt.z ? hwImageUnlocked(true, bt.zbp, bt.fbw, bt.zpsm) : -1};
    bool writes[2] = {false, false};
    for (uint32_t i = bt.firstRun; i < m_hwRuns.size(); ++i)
    {
        writes[0] = writes[0] || ((m_hwRuns[i].key >> 2) & 0xF) != 0;
        writes[1] = writes[1] || ((m_hwRuns[i].key >> 8) & 1) != 0;
    }
    PageMask pages[2]{}, stale[2]{};
    BlockMask batchBlocks[2]{};
    bool hasBatchBlocks[2] = {false, false};
    for (int k = 0; k < 2; ++k)
    {
        if (idx[k] < 0)
            continue;
        HwTarget &t = m_hwTargets[idx[k]];
        hwPagesUnlocked(t, bt.x0, bt.y0, bt.x1, bt.y1, pages[k]);
        bool anyStale = false;
        for (uint32_t w = 0u; w < pages[k].size(); ++w)
            anyStale = anyStale || ((pages[k][w] & t.fresh[w] & t.stalePages[w]) != 0ull);
        const bool needUsed = !(t.usedRectValid && bt.x0 >= t.usedX0 && bt.y0 >= t.usedY0 &&
                                (bt.x1 - 1) <= t.usedX1 && (bt.y1 - 1) <= t.usedY1);
        if (anyStale || needUsed)
        {
            stampBlockRect(t.psm, t.bp, t.fbw, bt.x0, bt.y0, bt.x1 - 1, bt.y1 - 1, &batchBlocks[k]);
            hasBatchBlocks[k] = true;
        }
        // If any fresh page has stale blocks (overwritten by uploads) that this batch now reaches, flush non-stale
        // blocks first and drop the page from fresh so it reloads cleanly from 1x/planes.
        PageMask reload{};
        bool anyReload = false;
        if (anyStale)
        {
            for (uint32_t w = 0u; w < pages[k].size(); ++w)
                for (uint64_t bits = pages[k][w] & t.fresh[w] & t.stalePages[w]; bits; bits &= bits - 1ull)
                {
                    const uint32_t page = w * 64u + static_cast<uint32_t>(std::countr_zero(bits));
                    if ((t.staleBlocks[page] & batchBlocks[k][page]) != 0u)
                    {
                        reload[w] |= 1ull << (page & 63u);
                        anyReload = true;
                    }
                }
        }
        if (anyReload)
        {
            hwStoreUnlocked(reload, idx[k], -1, 3);
            for (uint32_t w = 0u; w < reload.size(); ++w)
                for (uint64_t bits = reload[w]; bits; bits &= bits - 1ull)
                {
                    const uint32_t page = w * 64u + static_cast<uint32_t>(std::countr_zero(bits));
                    t.fresh[w] &= ~(1ull << (page & 63u));
                    t.newer[w] &= ~(1ull << (page & 63u));
                    t.stalePages[w] &= ~(1ull << (page & 63u));
                    t.usedBlocks[page] = 0u;
                    t.staleBlocks[page] = 0u;
                }
            t.usedRectValid = false;
        }
        for (size_t w = 0; w < stale[k].size(); ++w)
            stale[k][w] = pages[k][w] & ~t.fresh[w];
        hwStoreUnlocked(stale[k], -1, idx[k], 3);
    }
    bt.slot = idx[0];
    bt.zslot = idx[1] < 0 ? -1 : idx[1] - gshw::kTargets;
    bt.firstLoad = static_cast<uint32_t>(m_hwSyncs.size());
    const uint64_t before = g_stats.hwSync;
    for (int k = 0; k < 2; ++k)
        if (idx[k] >= 0)
            hwRectsUnlocked(idx[k], stale[k]);
    bt.loadCount = static_cast<uint32_t>(m_hwSyncs.size()) - bt.firstLoad;
    if (g_stats.on)
        g_stats.hwLoad += g_stats.hwSync - before;
    for (int k = 0; k < 2; ++k)
    {
        if (idx[k] < 0)
            continue;
        HwTarget &t = m_hwTargets[idx[k]];
        if (writes[k])
            hwPlanesChangedUnlocked(pages[k], idx[k], 3);
        for (uint32_t w = 0u; w < t.fresh.size(); ++w)
        {
            if (hasBatchBlocks[k])
            {
                for (uint64_t bits = pages[k][w]; bits; bits &= bits - 1ull)
                {
                    const uint32_t page = w * 64u + static_cast<uint32_t>(std::countr_zero(bits));
                    t.usedBlocks[page] |= batchBlocks[k][page];
                }
            }
            t.fresh[w] |= pages[k][w];
            if (writes[k])
                t.newer[w] |= pages[k][w];
        }
        if (hasBatchBlocks[k] && bt.x0 <= bt.x1 - 1 && bt.y0 <= bt.y1 - 1)
        {
            if (!t.usedRectValid || (bt.x0 <= t.usedX0 && bt.y0 <= t.usedY0 && (bt.x1 - 1) >= t.usedX1 && (bt.y1 - 1) >= t.usedY1))
            {
                t.usedRectValid = true;
                t.usedX0 = bt.x0;
                t.usedY0 = bt.y0;
                t.usedX1 = bt.x1 - 1;
                t.usedY1 = bt.y1 - 1;
            }
        }
    }
}

// Everything drawn so far (the open batch too) reaches the planes of pages; true when a store was queued. full (tests):
// the pending transfers and uploads go in first too. The present needs only the open raster batch closed: what comes
// after the store in m_cmds (uploads it materializes later) came after those draws.
bool GSVulkanBackend::hwFlushImagesUnlocked(const PageMask &pages, bool full) const
{
    if (!m_hwRaster)
        return false;
    if (full)
    {
        flushPartialContiguousTransferUnlocked();
        materializeDeferredUploadsUnlocked(0u, 511u, true);
        closeTileBatchUnlocked();
    }
    else if (m_batchHw == 1 && masksOverlap(m_batchWritePages, pages))
        closeTileBatchUnlocked();
    return hwStoreUnlocked(pages, -1, -1, 4);
}

void GSVulkanBackend::hwResetTargetsUnlocked() const
{
    m_hwTargets.fill(HwTarget{});
    hwTexFlushUnlocked(); // the raster and its atlas go too
    m_hwShelf = {};
}

void GSVulkanBackend::scanRedrawTexBlocksUnlocked(const GSRedrawDraw &rd, uint32_t &outGen, bool &outGpuWritten) const
{
    outGen = 0u;
    outGpuWritten = false;
    const uint32_t tbw = std::max<uint32_t>(rd.texMeta & 0x3Fu, 1u);
    const uint32_t tpsm = (rd.texMeta >> 6u) & 0x3Fu;
    int32_t tw = 1, th = 1;
    gsRedrawTexExtent(rd, tw, th);
    if (tw <= 2048 && th <= 2048)
    {
        BlockMask texBlk{};
        stampBlockRect(tpsm, rd.tbp0, tbw, 0, 0, tw - 1, th - 1, &texBlk);
        for (uint32_t p = 0u; p < 512u; ++p)
        {
            uint32_t bm = texBlk[p];
            if (bm == 0u)
                continue;
            if ((m_redrawGpuWrittenBlocks[p] & bm) != 0u)
                outGpuWritten = true;
            if (!m_redrawBlockGen.empty())
            {
                const uint32_t base = p * 32u;
                for (; bm; bm &= bm - 1u)
                    outGen = std::max(outGen, m_redrawBlockGen[base + static_cast<uint32_t>(std::countr_zero(bm))]);
            }
        }
        return;
    }
    for (uint32_t p = rd.texFirst; p <= rd.texLast && p < 512u; ++p)
    {
        if (m_redrawGpuWrittenBlocks[p] != 0u)
            outGpuWritten = true;
        if (!m_redrawBlockGen.empty())
        {
            const uint32_t base = p * 32u;
            for (uint32_t k = 0u; k < 32u; ++k)
                outGen = std::max(outGen, m_redrawBlockGen[base + k]);
        }
    }
}

void GSVulkanBackend::redrawNoteTransferWriteUnlocked(uint8_t dpsm, uint32_t dbp, uint32_t dbw,
                                                      uint32_t dsax, uint32_t dsay, uint32_t rrw, uint32_t rrh,
                                                      uint32_t startPixel, uint32_t pixelCount, bool markGpuWritten) const
{
    if (!ps2post::smoothMotion.load(std::memory_order_relaxed) || rrw == 0u || rrh == 0u || pixelCount == 0u)
        return;
    if (m_redrawBlockGen.empty())
        m_redrawBlockGen.assign(16384u, 0u);
    const uint32_t strideBw = std::max(dbw, 1u);
    const uint32_t yStart = dsay + (startPixel / rrw);
    const uint32_t yEnd = dsay + ((startPixel + pixelCount - 1u) / rrw);
    if (dsax < 2048u && yStart < 2048u && dsax + rrw <= 2048u && yEnd < 2048u)
    {
        BlockMask blk{};
        stampBlockRect(dpsm, dbp, strideBw, static_cast<int32_t>(dsax), static_cast<int32_t>(yStart),
                       static_cast<int32_t>(dsax + rrw - 1u), static_cast<int32_t>(yEnd), &blk);
        for (uint32_t p = 0u; p < 512u; ++p)
        {
            uint32_t bm = blk[p];
            if (bm == 0u)
                continue;
            if (markGpuWritten)
                m_redrawGpuWrittenBlocks[p] |= bm;
            else
                m_redrawGpuWrittenBlocks[p] &= ~bm;
            const uint32_t base = p * 32u;
            for (; bm; bm &= bm - 1u)
                ++m_redrawBlockGen[base + static_cast<uint32_t>(std::countr_zero(bm))];
        }
        return;
    }
    uint32_t firstPage = 0u, lastPage = 0u;
    computePsmPageRange(dpsm, dbp, strideBw, dsax, yStart, dsax + rrw - 1u, yEnd, firstPage, lastPage);
    for (uint32_t p = firstPage; p <= lastPage && p < 512u; ++p)
    {
        m_redrawGpuWrittenBlocks[p] = markGpuWritten ? 0xFFFFFFFFu : 0u;
        const uint32_t base = p * 32u;
        for (uint32_t k = 0u; k < 32u; ++k)
            ++m_redrawBlockGen[base + k];
    }
}

void GSVulkanBackend::redrawNoteGpuBatchUnlocked(const PageMask &pages, const BlockMask *blocks) const
{
    if (!ps2post::smoothMotion.load(std::memory_order_relaxed))
        return;
    if (m_redrawBlockGen.empty())
        m_redrawBlockGen.assign(16384u, 0u);
    for (uint32_t w = 0u; w < pages.size(); ++w)
    {
        for (uint64_t bits = pages[w]; bits; bits &= bits - 1ull)
        {
            const uint32_t p = w * 64u + static_cast<uint32_t>(std::countr_zero(bits));
            if (p >= 512u)
                continue;
            uint32_t bm = blocks ? (*blocks)[p] : 0xFFFFFFFFu;
            if (bm == 0u)
                continue;
            m_redrawGpuWrittenBlocks[p] |= bm;
            const uint32_t base = p * 32u;
            for (; bm; bm &= bm - 1u)
                ++m_redrawBlockGen[base + static_cast<uint32_t>(std::countr_zero(bm))];
        }
    }
}

void GSVulkanBackend::pushRedrawDrawUnlocked(GSRedrawDraw rd) const
{
    // Redraw replays draws against snapshot textures whose residency may differ from capture time; keep generic FS.
    rd.hwKey &= ~(gshw::kKeyTexKindMask | gshw::kKeyPrimKindMask);
    const int blend = rd.hwKey & 3;
    const int rgbMask = (rd.hwKey >> 2) & 7;
    const bool msk = (rd.hwKey & gshw::kKeyMsk) != 0;
    const bool hasTex = (rd.hwKey & gshw::kKeyTex) != 0;
    const bool alphaTest = ((rd.hwKey >> 9) & 1) != 0;
    const int ztst = (rd.hwKey >> 6) & 3;
    const bool zwrt = ((rd.hwKey >> 8) & 1) != 0;
    const bool isOpaqueFullClear =
        !rd.isTriangle && blend == 0 && rgbMask == 7 && !msk && !hasTex && !alphaTest && ztst == 1 && zwrt &&
        rd.scissorX0 <= 0 && rd.scissorY0 <= 0 &&
        rd.scissorX1 + 1 >= std::min<int32_t>(int32_t(std::max<uint32_t>(rd.fbw, 1u) * 64u), 512) &&
        rd.scissorY1 + 1 >= 200 &&
        rd.binX0 <= rd.scissorX0 && rd.binY0 <= rd.scissorY0 &&
        rd.binX1 >= rd.scissorX1 && rd.binY1 >= rd.scissorY1;
    if (isOpaqueFullClear && !m_redrawDraws.empty())
    {
        // Prune stale unconsumed frames targeting this same FBP once an unconditional full clear overwrites it.
        m_redrawDraws.erase(
            std::remove_if(m_redrawDraws.begin(), m_redrawDraws.end(),
                           [&](const GSRedrawDraw &prev) { return prev.fbp == rd.fbp; }),
            m_redrawDraws.end());
        if (m_redrawDraws.empty())
            m_redrawOverflow = false;
    }
    if (m_redrawDraws.size() >= 65536u)
    {
        if (rd.drawTag == GSDrawTag::Scene)
            m_redrawOverflow = true;
        return;
    }
    captureRedrawTexStateUnlocked(rd);
    m_redrawDraws.push_back(std::move(rd));
}

static uint32_t resolveClutSnapSlot(uint64_t clutSnapId, const std::vector<uint64_t> *snapClutIds)
{
    if (!snapClutIds || clutSnapId == 0u)
        return 0u;
    auto it = std::lower_bound(snapClutIds->begin(), snapClutIds->end(), clutSnapId);
    return (it != snapClutIds->end() && *it == clutSnapId)
               ? static_cast<uint32_t>(1u + (it - snapClutIds->begin()))
               : 0u;
}

std::shared_ptr<GSRedrawSnapshot> GSVulkanBackend::consumeRedrawSnapUnlocked(
    uint32_t displayFbp, uint32_t sourceFbp, uint32_t fbw, uint32_t width, uint32_t height,
    uint32_t psm, uint32_t originX, uint32_t originY, uint32_t scale,
    const std::vector<uint32_t> &candBlocks, std::vector<GSRedrawDraw> *heldCandOut,
    uint32_t &outRedrawEpoch, bool attachGpuBuffers,
    const std::vector<uint64_t> *snapClutIds) const
{
    auto snap = std::make_shared<GSRedrawSnapshot>();
    snap->displayFbp = displayFbp;
    snap->sourceFbp = sourceFbp;
    snap->fbw = fbw;
    snap->psm = psm;
    snap->width = width;
    snap->height = height;
    snap->originX = originX;
    snap->originY = originY;
    snap->scale = scale;
    snap->drawSequence = ++m_redrawSeq;
    snap->hasUnsupportedDraws = m_redrawUnsupported;
    snap->hasTruncatedDraws = m_redrawOverflow;
    m_redrawOverflow = false;
    outRedrawEpoch = ++m_redrawEpoch;
    const uint32_t rIdx = m_redrawBufIdx % kRedrawBufCount;
    snap->clutSlotCount = 1u + (snapClutIds ? static_cast<uint32_t>(snapClutIds->size()) : 0u);
    if (attachGpuBuffers)
    {
        snap->vramBuffer = handleBits(m_redrawVram[rIdx].buffer);
        snap->clutBuffer = handleBits(m_redrawClut[rIdx].buffer);
        if (const std::shared_ptr<std::atomic<uint32_t>> &lease = m_redrawSlotLeases[rIdx])
        {
            lease->fetch_add(1u, std::memory_order_acq_rel);
            snap->memoryLease = std::shared_ptr<const void>(
                lease.get(), [lease](const void *) { lease->fetch_sub(1u, std::memory_order_release); });
        }
    }
    snap->hdPackDir = m_hdPackDir;
    snap->hdGameId = m_hdGameId;
    const uint32_t srcBlock = GSInternal::framePageBaseToBlock(sourceFbp);
    const uint32_t dispBlock = GSInternal::framePageBaseToBlock(displayFbp);
    snap->draws.reserve(m_redrawDraws.size());
    size_t keep = 0u;
    for (size_t i = 0u; i < m_redrawDraws.size(); ++i)
    {
        const GSRedrawDraw &rd = m_redrawDraws[i];
        const bool isCand = !candBlocks.empty() &&
                            std::find(candBlocks.begin(), candBlocks.end(), rd.fbp) != candBlocks.end();
        if (isCand && heldCandOut)
            heldCandOut->push_back(rd);
        if (rd.fbp == srcBlock || rd.fbp == dispBlock)
        {
            GSRedrawDraw copy = rd;
            copy.clutSnapSlot = resolveClutSnapSlot(copy.clutSnapId, snapClutIds);
            snap->draws.push_back(std::move(copy));
        }
        else if (!isCand && (outRedrawEpoch - rd.frameEpoch) <= 2u)
        {
            if (keep != i)
                m_redrawDraws[keep] = rd;
            ++keep;
        }
    }
    m_redrawDraws.resize(keep);
    redrawRefreshDrawHazardsUnlocked(*snap);
    m_redrawUnsupported = false;
    return snap;
}

std::shared_ptr<GSRedrawSnapshot> GSVulkanBackend::ConsumeRedrawSnapshotForTests(uint32_t displayFbp, uint32_t sourceFbp)
{
    uint32_t epoch = 0u;
    return consumeRedrawSnapUnlocked(displayFbp, sourceFbp, 10u, 640u, 224u, 0u, 0u, 0u, 1u, {}, nullptr, epoch, false);
}

void GSVulkanBackend::NoteRedrawTransferForTests(uint32_t dbp, uint32_t dbw, uint32_t dpsm,
                                                 uint32_t dsax, uint32_t dsay, uint32_t rrw, uint32_t rrh,
                                                 uint32_t startPixel, uint32_t pixelCount, bool markGpuWritten)
{
    redrawNoteTransferWriteUnlocked(static_cast<uint8_t>(dpsm), dbp, dbw,
                                    dsax, dsay, rrw, rrh, startPixel, pixelCount, markGpuWritten);
}

void GSVulkanBackend::NoteRedrawGpuBatchForTests(uint32_t page, uint32_t blockMask)
{
    if (page >= 512u)
        return;
    PageMask pages{};
    pages[page >> 6u] = 1ull << (page & 63u);
    BlockMask blocks{};
    blocks[page] = blockMask;
    redrawNoteGpuBatchUnlocked(pages, &blocks);
}

void GSVulkanBackend::redrawNoteClutWriteUnlocked(uint32_t groupMask) const
{
    if (!ps2post::smoothMotion.load(std::memory_order_relaxed))
        return;
    m_redrawClutDirty = true;
    for (uint32_t m = groupMask; m; m &= m - 1u)
        ++m_redrawClutGen[static_cast<uint32_t>(std::countr_zero(m))];
}

uint64_t GSVulkanBackend::scanRedrawClutGenUnlocked(uint32_t texMeta) const
{
    const uint32_t tpsm = (texMeta >> 6u) & 0x3Fu;
    const uint32_t csa = (texMeta >> 16u) & 0x1Fu;
    const uint32_t cpsm = (texMeta >> 21u) & 0x3Fu;
    uint32_t mask = hwClutGroupMask(tpsm, cpsm, csa);
    uint64_t sum = 0u;
    for (; mask; mask &= mask - 1u)
        sum += m_redrawClutGen[static_cast<uint32_t>(std::countr_zero(mask))];
    return sum;
}

void GSVulkanBackend::captureRedrawTexStateUnlocked(GSRedrawDraw &rd) const
{
    rd.frameEpoch = m_redrawEpoch;
    rd.texWriteGen = 0u;
    rd.clutWriteGen = 0u;
    rd.clutSnapId = 0u;
    rd.clutSnapSlot = 0u;
    rd.texFromGpuFb = false;
    rd.vramTexInvalidated = false;
    if (!rd.usesVramTex)
        return;
    scanRedrawTexBlocksUnlocked(rd, rd.texWriteGen, rd.texFromGpuFb);
    rd.clutWriteGen = scanRedrawClutGenUnlocked(rd.texMeta);
    const uint32_t clutMask = hwClutGroupMask((rd.texMeta >> 6u) & 0x3Fu,
                                              (rd.texMeta >> 21u) & 0x3Fu,
                                              (rd.texMeta >> 16u) & 0x1Fu);
    if (clutMask != 0u && m_redrawClutRing.buffer &&
        m_clutGpu.buffer && ps2post::smoothMotion.load(std::memory_order_relaxed))
    {
        if (m_redrawClutDirty || m_redrawClutCurrentId == 0u)
        {
            const uint64_t nextId = ++m_redrawClutRingNext;
            const uint32_t ringSlot = static_cast<uint32_t>((nextId - 1u) % kRedrawClutRingSlots);
            PendingCmd snapCmd{};
            snapCmd.kind = CmdKind::RedrawClutSnap;
            snapCmd.firstTile = ringSlot;
            m_cmds.push_back(snapCmd);
            m_redrawClutCurrentId = nextId;
            m_redrawClutDirty = false;
        }
        rd.clutSnapId = m_redrawClutCurrentId;
    }
}

void GSVulkanBackend::redrawRefreshDrawHazardsUnlocked(GSRedrawSnapshot &snap) const
{
    uint32_t prevTbp = UINT32_MAX, prevMeta = 0u, prevDim = 0u, prevFirst = 0u, prevLast = 0u;
    uint32_t curGen = 0u;
    uint64_t curClutGen = 0u;
    bool curGpu = false;
    for (GSRedrawDraw &rd : snap.draws)
    {
        if (!rd.usesVramTex)
            continue;
        if (rd.texFromGpuFb)
        {
            rd.vramTexInvalidated = true;
            continue;
        }
        if (rd.tbp0 != prevTbp || rd.texMeta != prevMeta || rd.texDim != prevDim ||
            rd.texFirst != prevFirst || rd.texLast != prevLast)
        {
            prevTbp = rd.tbp0;
            prevMeta = rd.texMeta;
            prevDim = rd.texDim;
            prevFirst = rd.texFirst;
            prevLast = rd.texLast;
            scanRedrawTexBlocksUnlocked(rd, curGen, curGpu);
            curClutGen = scanRedrawClutGenUnlocked(rd.texMeta);
        }
        const bool clutInvalidated = (rd.clutSnapSlot == 0u) && (curClutGen != rd.clutWriteGen);
        if (curGpu || curGen != rd.texWriteGen || clutInvalidated)
        {
            rd.vramTexInvalidated = true;
        }
    }
}

void GSVulkanBackend::hwPagesWrittenUnlocked(const PageMask &pages, uint8_t why, const BlockMask *blocks) const
{
    ++m_hwGenTick; // shortcut: wraps after 2^32 writes, a stale hit then needs an entry that old; reset it when it matters
    for (uint32_t w = 0; w < pages.size(); ++w)
        for (uint64_t bits = pages[w]; bits; bits &= bits - 1u)
        {
            m_hwPageGen[w * 64u + static_cast<uint32_t>(std::countr_zero(bits))] = m_hwGenTick;
            m_hwPageWhy[w * 64u + static_cast<uint32_t>(std::countr_zero(bits))] = why;
        }
    if (why == 1u)
    {
        hdInvalidateUploadRectsUnlocked(pages, blocks);
        hdInvalidatePatchCacheUnlocked(pages, blocks);
        mergeMasks(m_drawTagGpuWrittenPages, pages);
        hdMarkGpuWrittenBlocksUnlocked(pages, blocks);
    }
    else if (why == 0u)
    {
        for (size_t w = 0u; w < m_drawTagGpuWrittenPages.size(); ++w)
            m_drawTagGpuWrittenPages[w] &= ~pages[w];
        if (blocks)
            hdClearGpuWrittenBlocksUnlocked(*blocks);
        else
        {
            for (uint32_t w = 0u; w < pages.size(); ++w)
            {
                m_hdGpuWrittenPages[w] &= ~pages[w];
                for (uint64_t bits = pages[w]; bits; bits &= bits - 1ull)
                    m_hdGpuWrittenBlocks[w * 64u + static_cast<uint32_t>(std::countr_zero(bits))] = 0u;
            }
        }
    }
}

void GSVulkanBackend::flushDeferredClutsUnlocked(bool splitOpenHwBatch) const
{
    if (m_deferredClutCmds.empty())
        return;
    if (splitOpenHwBatch && m_batchHw == 1 && !m_batchDraws.empty())
    {
        statClose(kCloseClut);
        if (!hwSplitUnlocked())
            closeTileBatchUnlocked();
    }
    for (DeferredClutCmd &dc : m_deferredClutCmds)
    {
        const bool needBarrier = !m_cmds.empty();
        if (needBarrier)
        {
            m_gpuWritePages.fill(0ull);
            m_gpuReadPages.fill(0ull);
        }
        dc.cmd.barrierBefore = needBarrier;
        m_cmds.push_back(dc.cmd);
        setPageRange(m_gpuReadPages, dc.firstPage, dc.lastPage);
        m_gpuClutDirty = true;
    }
    m_deferredClutCmds.clear();
    m_deferredClutReadPages.fill(0ull);
}

// Only the map: entries of the open batch keep their atlas rects, and the allocator moves on (it restarts only with
// the open batch closed, on a full atlas).
void GSVulkanBackend::hwTexFlushUnlocked() const
{
    g_stats.hwTexFlush += g_stats.on && !m_hwTexCache.empty();
    m_hwTexCache.clear();
    m_hwTexNew.clear();
    m_drawTagHashCache.clear();
    // The CLUT may have changed without a LoadClut (a state load, a CPU draw): new textures go under a fresh signature.
    m_hwClutSig.fill(mix64(++m_hwClutResets));
}

uint32_t GSVulkanBackend::hwClutGroupMask(uint32_t tpsm, uint32_t cpsm, uint32_t csa)
{
    const bool four = isFourBitIndexedPsm(static_cast<uint8_t>(tpsm));
    if (!four && !isEightBitIndexedPsm(static_cast<uint8_t>(tpsm)))
        return 0u;
    uint32_t mask = 0u;
    if (cpsm == GS_PSM_CT16 || cpsm == GS_PSM_CT16S)
        for (uint32_t k = 0; k < (four ? 1u : 16u); ++k)
            mask |= 1u << ((csa + k) & 31u);
    else if (four)
        mask |= (1u << (csa & 0x0Fu)) | (1u << ((csa & 0x0Fu) + 16u));
    else
        mask = 0xFFFFFFFFu;
    return mask;
}

// The same groups hashed with their load signatures (the texture cache's CLUT identity).
uint64_t GSVulkanBackend::hwClutReadSigUnlocked(uint32_t tpsm, uint32_t cpsm, uint32_t csa) const
{
    const bool four = isFourBitIndexedPsm(static_cast<uint8_t>(tpsm));
    if (!four && !isEightBitIndexedPsm(static_cast<uint8_t>(tpsm)))
        return 0u;
    uint64_t h = 0u;
    auto add = [&](uint32_t g) { h = mix64(h ^ m_hwClutSig[g & 31u]); };
    if (cpsm == GS_PSM_CT16 || cpsm == GS_PSM_CT16S)
        for (uint32_t k = 0; k < (four ? 1u : 16u); ++k)
            add((csa & 0x1Fu) + k);
    else if (four)
    {
        add(csa & 0x0Fu);
        add((csa & 0x0Fu) + 16u);
    }
    else
        for (uint32_t g = 0; g < 32u; ++g)
            add(g);
    return h;
}


// Points and lines draw as flat sprites, one per run of the CPU backend's own line walk. Sent to the CPU instead, each
// line cost a whole-VRAM readback and upload (Shadow Hearts skill effects draw ~900 lines per 250 ms).
void GSVulkanBackend::recordLineUnlocked(const GSPrimitiveBatch &batch)
{
    GSPrimitiveBatch sprite{};
    sprite.vertexCount = 2u;
    sprite.state = batch.state;
    sprite.state.prim.type = GS_PRIM_SPRITE;
    sprite.state.prim.tme = false; // the CPU line and point do not sample the texture either
    g_hw.lines += g_stats.on;
    const int ofx = batch.state.context.xyoffset.ofx >> 4;
    const int ofy = batch.state.context.xyoffset.ofy >> 4;
    auto emit = [&](const GSInternal::LineRun &run)
    {
        GSVertex v{};
        v.z = static_cast<double>(run.z);
        v.r = run.r;
        v.g = run.g;
        v.b = run.b;
        v.a = run.a;
        v.fog = run.fog;
        sprite.vertices[0] = v;
        sprite.vertices[1] = v;
        // The whole offset, fraction included: the sprite edges land on whole pixels (no partial mode B edges).
        const float fx = batch.state.context.xyoffset.ofx / 16.0f, fy = batch.state.context.xyoffset.ofy / 16.0f;
        sprite.vertices[0].x = static_cast<float>(run.x0) + fx;
        sprite.vertices[0].y = static_cast<float>(run.y0) + fy;
        sprite.vertices[1].x = static_cast<float>(run.x1 + 1) + fx;
        sprite.vertices[1].y = static_cast<float>(run.y1 + 1) + fy;
        recordSpriteUnlocked(sprite);
    };
    if (batch.state.prim.type == GS_PRIM_POINT)
    {
        const GSVertex &v = batch.vertices[0];
        const int x = static_cast<int>(v.x) - ofx, y = static_cast<int>(v.y) - ofy;
        emit({x, y, x, y, static_cast<uint32_t>(v.z), v.r, v.g, v.b, v.a, v.fog});
        return;
    }
    GSInternal::lineRuns(batch, emit);
}

bool GSVulkanBackend::hasBatchHazardUnlocked(uint32_t frameKey, bool texHazard,
                                             uint32_t fbFirst, uint32_t fbLast,
                                             uint32_t zFirst, uint32_t zLast, bool zmask) const
{
    return (!m_batchDraws.empty() || m_hwSplit) &&
           (texHazard ||
            (m_batchFrameKey != frameKey &&
             (maskOverlapsRange(m_batchWritePages, fbFirst, fbLast) ||
              maskOverlapsRange(m_batchWritePages, zFirst, zLast) ||
              maskOverlapsRange(m_batchReadPages, fbFirst, fbLast) ||
              (!zmask && maskOverlapsRange(m_batchReadPages, zFirst, zLast)))));
}

void GSVulkanBackend::recordSpriteUnlocked(const GSPrimitiveBatch &batch)
{
    const GSDrawState &state = batch.state;
    const GSVertex &v0 = batch.vertices[0];
    const GSVertex &v1 = batch.vertices[1];
    const auto &ctx = state.context;

    int x0 = GSInternal::spriteEdge(v0.x, ctx.xyoffset.ofx);
    int y0 = GSInternal::spriteEdge(v0.y, ctx.xyoffset.ofy);
    int x1 = GSInternal::spriteEdge(v1.x, ctx.xyoffset.ofx);
    int y1 = GSInternal::spriteEdge(v1.y, ctx.xyoffset.ofy);
    // Edges in 1/16 px (spriteEdge rounds these up), for mode B's partial edge pixels.
    int ex0 = static_cast<int>(v0.x * 16.0f) - ctx.xyoffset.ofx, ex1 = static_cast<int>(v1.x * 16.0f) - ctx.xyoffset.ofx;
    int ey0 = static_cast<int>(v0.y * 16.0f) - ctx.xyoffset.ofy, ey1 = static_cast<int>(v1.y * 16.0f) - ctx.xyoffset.ofy;
    if (x0 > x1) { std::swap(x0, x1); std::swap(ex0, ex1); }
    if (y0 > y1) { std::swap(y0, y1); std::swap(ey0, ey1); }
    // shortcut: a sprite thinner than one 1x pixel center is dropped in mode B too; its subsamples would need bounds of
    // their own. Upgrade if thin sprites show gaps at S > 1.
    if (x0 == x1 || y0 == y1)
        return;

    const int unclippedX0 = x0;
    const int unclippedY0 = y0;
    const int spanX = x1 - x0;
    const int spanY = y1 - y0;
    const int unclippedX1 = unclippedX0 + spanX - 1;
    const int unclippedY1 = unclippedY0 + spanY - 1;
    if (unclippedX1 < ctx.scissor.x0 || unclippedX0 > ctx.scissor.x1 ||
        unclippedY1 < ctx.scissor.y0 || unclippedY0 > ctx.scissor.y1)
        return;

    const int drawX0 = GSInternal::clampInt(unclippedX0, ctx.scissor.x0, ctx.scissor.x1);
    const int drawY0 = GSInternal::clampInt(unclippedY0, ctx.scissor.y0, ctx.scissor.y1);
    const int drawX1 = GSInternal::clampInt(unclippedX1, ctx.scissor.x0, ctx.scissor.x1);
    const int drawY1 = GSInternal::clampInt(unclippedY1, ctx.scissor.y0, ctx.scissor.y1);
    const int drawW = drawX1 - drawX0 + 1;
    const int drawH = drawY1 - drawY0 + 1;
    if (drawW <= 0 || drawH <= 0)
        return;

    // Mode B: a fractional left/top edge adds the pixel before the span (inside the scissor), which later subsamples
    // reach; a fractional right/bottom edge trims the span's last pixel. Edge fractions ride in alphaLo bits 8..23,
    // which the 1x pass masks off. binX0/binY0 is where the subsamples start.
    uint32_t sampleEdges = 0u;
    int binX0 = drawX0, binY0 = drawY0;
    if (m_sampleMode)
    {
        const uint32_t f0x = (drawX0 == unclippedX0 && drawX0 - 1 >= ctx.scissor.x0) ? (ex0 & 15) : 0u;
        const uint32_t f0y = (drawY0 == unclippedY0 && drawY0 - 1 >= ctx.scissor.y0) ? (ey0 & 15) : 0u;
        const uint32_t f1x = (drawX1 == unclippedX1) ? (ex1 & 15) : 0u;
        const uint32_t f1y = (drawY1 == unclippedY1) ? (ey1 & 15) : 0u;
        sampleEdges = (f0x | (f0y << 4u) | (f1x << 8u) | (f1y << 12u)) << 8u;
        binX0 -= f0x != 0u;
        binY0 -= f0y != 0u;
    }

    // Unreachable since the grid covers the scissor (0..2047); kept as a guard.
    if (drawX0 < 0 || drawY0 < 0 || drawX1 >= static_cast<int>(kTileGridW * kTileSize) ||
        drawY1 >= static_cast<int>(kTileGridH * kTileSize))
    {
        syncGpuToCpuUnlocked();
        g_hw.cpu += g_stats.on;
        m_cpuFallback.Submit(batch);
        markCpuVramDirtyUnlocked();
        return;
    }

    if (m_cpuVramDirtyForGpu)
        syncCpuToGpuUnlocked();
    if (m_activeTransferContiguous)
        flushPartialContiguousTransferUnlocked();

    const uint16_t tx0 = static_cast<uint16_t>(binX0 >> kTileShift);
    const uint16_t ty0 = static_cast<uint16_t>(binY0 >> kTileShift);
    const uint16_t tx1 = static_cast<uint16_t>(drawX1 >> kTileShift);
    const uint16_t ty1 = static_cast<uint16_t>(drawY1 >> kTileShift);
    const uint32_t tileSpan = static_cast<uint32_t>(tx1 - tx0 + 1u) * static_cast<uint32_t>(ty1 - ty0 + 1u);

    if (m_spriteCount + 1u >= kMaxSprites || m_hwEntryCount + 2u >= kMaxSprites + kMaxTriangles ||
        m_hwDecodes.size() >= kMaxHwDecodes ||
        m_tileHeaderCount + kTileGridSize > kMaxTileHeaders ||
        m_tileIndexCount + m_batchEstimatedIndices + tileSpan > kMaxTileIndices)
    {
        statClose(kCloseFull);
        submitPendingUnlocked(false, false);
    }

    const uint32_t fbpBlock = GSInternal::framePageBaseToBlock(ctx.frame.fbp);
    const uint32_t fbw = std::max<uint32_t>(ctx.frame.fbw, 1u);
    const uint32_t zbpBlock = GSInternal::framePageBaseToBlock(ctx.zbuf.zbp);
    bool linear = state.linearFilter;

    float u0f = 0.0f, v0f = 0.0f, u1f = 0.0f, v1f = 0.0f;
    int texW = state.textureWidth;
    int texH = state.textureHeight;
    if (state.prim.tme)
    {
        if (state.prim.fst)
        {
            u0f = static_cast<float>(v0.u) / 16.0f;
            v0f = static_cast<float>(v0.v) / 16.0f;
            u1f = static_cast<float>(v1.u) / 16.0f;
            v1f = static_cast<float>(v1.v) / 16.0f;
        }
        else
        {
            const float q0 = fabsQ(v0.q);
            const float q1 = fabsQ(v1.q);
            u0f = (v0.s / q0) * static_cast<float>(texW);
            v0f = (v0.t / q0) * static_cast<float>(texH);
            u1f = (v1.s / q1) * static_cast<float>(texW);
            v1f = (v1.t / q1) * static_cast<float>(texH);
        }
    }

    const float invW = 1.0f / static_cast<float>(spanX);
    const float invH = 1.0f / static_cast<float>(spanY);
    const bool fieldBlend = state.spriteFieldBlend && state.prim.tme && !linear &&
                            std::fabs(v1f - v0f) > static_cast<float>(spanY);
    const float duPerPx = (u1f - u0f) * invW;
    const float uStart = u0f + (static_cast<float>(drawX0 - unclippedX0) + 0.5f) * duPerPx;
    const int32_t uBaseFixed = static_cast<int32_t>((uStart - (linear ? 0.5f : 0.0f)) * 65536.0f);
    const int32_t uStepFixed = static_cast<int32_t>(duPerPx * 65536.0f);

    uint32_t fbFirst = 0u, fbLast = 0u, zFirst = 0u, zLast = 0u;
    computePsmPageRange(ctx.frame.psm, fbpBlock, fbw, static_cast<uint32_t>(binX0), static_cast<uint32_t>(binY0),
                        static_cast<uint32_t>(drawX1), static_cast<uint32_t>(drawY1), fbFirst, fbLast);
    computePsmPageRange(ctx.zbuf.psm, zbpBlock, fbw, static_cast<uint32_t>(binX0), static_cast<uint32_t>(binY0),
                        static_cast<uint32_t>(drawX1), static_cast<uint32_t>(drawY1), zFirst, zLast);
    PageMask fbPages{}, zPages{};
    if (!computeTargetPageMask(ctx.frame.psm, fbpBlock, fbw, static_cast<uint32_t>(binX0), static_cast<uint32_t>(binY0),
                               static_cast<uint32_t>(drawX1), static_cast<uint32_t>(drawY1), fbPages))
        setPageRange(fbPages, fbFirst, fbLast);
    if (!ctx.zbuf.zmask || ((ctx.test >> 17u) & 3u) >= 2u)
    {
        if (!computeTargetPageMask(ctx.zbuf.psm, zbpBlock, fbw, static_cast<uint32_t>(binX0), static_cast<uint32_t>(binY0),
                                   static_cast<uint32_t>(drawX1), static_cast<uint32_t>(drawY1), zPages))
            setPageRange(zPages, zFirst, zLast);
    }

    uint32_t stagingTexOff = 0u;
    uint32_t stagingTexRect = 0u;
    uint32_t stagingRrh = 0u;
    uint64_t stagingHash = 0u;
    bool usesVramTex = false;
    uint32_t texFirst = 0u, texLast = 0u;
    int32_t texExtW = 0, texExtH = 0;
    const bool uiSepActive = uiSeparationActiveUnlocked();
    const bool wantsUiOnly =
        uiSepActive && state.drawTag == GSDrawTag::Ui && canRouteToUiPlaneUnlocked(state, fbpBlock);

    if (!wantsUiOnly)
    {
        // If a framebuffer/Z write touches any deferred upload page, materialize it first.
        materializeDeferredUploadsUnlocked(fbFirst, fbLast, false);
        if (!ctx.zbuf.zmask)
            materializeDeferredUploadsUnlocked(zFirst, zLast, false);
    }

    HdUvRect spriteUv{};
    if (state.prim.tme && state.overrideHdId == 0u)
    {
        const uint8_t wrapU = static_cast<uint8_t>(ctx.clamp & 3u);
        const uint8_t wrapV = static_cast<uint8_t>((ctx.clamp >> 2u) & 3u);
        if (!fieldBlend && (wrapU == 0u || wrapU == 1u) && (wrapV == 0u || wrapV == 1u))
        {
            const int linBias = linear ? 32768 : 0;
            const int uA = (uBaseFixed + linBias) >> 16;
            const int uB = (uBaseFixed + linBias + (drawW - 1) * uStepFixed) >> 16;
            const int vA = static_cast<int>((v0f + (v1f - v0f) * ((static_cast<float>(drawY0 - unclippedY0) + 0.5f) * invH)) * 65536.0f) >> 16;
            const int vB = static_cast<int>((v0f + (v1f - v0f) * ((static_cast<float>(drawY1 - unclippedY0) + 0.5f) * invH)) * 65536.0f) >> 16;
            if (uA >= 0 && uA < texW && uB >= 0 && uB < texW && vA >= 0 && vA < texH && vB >= 0 && vB < texH)
            {
                spriteUv.valid = true;
                spriteUv.minU = std::clamp(std::min(uA, uB), 0, std::max(texW - 1, 0));
                spriteUv.maxU = std::clamp(std::max(uA, uB), 0, std::max(texW - 1, 0));
                spriteUv.minV = std::clamp(std::min(vA, vB), 0, std::max(texH - 1, 0));
                spriteUv.maxV = std::clamp(std::max(vA, vB), 0, std::max(texH - 1, 0));
            }
        }
        // Check if this sprite can read directly from a deferred linear PSMCT32 upload in staging[].
        if (spriteUv.valid && ctx.tex0.psm == GS_PSM_CT32 && !linear && !m_deferredUploads.empty())
        {
            const uint32_t tbw = std::max<uint32_t>(ctx.tex0.tbw, 1u);
            for (const DeferredUpload &u : m_deferredUploads)
            {
                if (u.dbp == ctx.tex0.tbp0 && u.dbw == tbw && u.dpsm == GS_PSM_CT32 &&
                    spriteUv.minU >= static_cast<int>(u.dsax) && spriteUv.maxU < static_cast<int>(u.dsax + u.rrw) &&
                    spriteUv.minV >= static_cast<int>(u.dsay) && spriteUv.maxV < static_cast<int>(u.dsay + u.rrh))
                {
                    stagingTexOff = u.stagingByteOffset | 0x80000000u;
                    stagingHash = u.hash;
                    stagingTexRect = (u.dsax & 0x7FFu) | ((u.dsay & 0x7FFu) << 11u) | ((u.rrw & 0x3FFu) << 22u);
                    stagingRrh = u.rrh;
                    break;
                }
            }
        }

        if ((stagingTexOff & 0x80000000u) == 0u && state.overrideHdId == 0u)
        {
            usesVramTex = true;
            texBlockExtent(state, texExtW, texExtH);
            computePsmPageRange(ctx.tex0.psm, ctx.tex0.tbp0, ctx.tex0.tbw, 0u, 0u,
                                static_cast<uint32_t>(std::max(texExtW - 1, 0)),
                                static_cast<uint32_t>(std::max(texExtH - 1, 0)), texFirst, texLast);
            materializeDeferredUploadsUnlocked(texFirst, texLast, false);
        }
    }

    uint32_t hwSlot = 0u;
    uint32_t hdSubRect = 0u;
    uint32_t hdSubDim = 0u;
    uint64_t hdCanonKey = 0u;
    int hwKey = -1;
    bool routedUi = false;
    if (wantsUiOnly)
    {
        bool uiUsesVram = false;
        uint32_t uiT0 = 0u, uiT1 = 0u;
        hwKey = hwBeginUiDrawUnlocked(state, false, drawX1, drawY1, stagingTexOff, stagingTexRect, stagingHash, stagingRrh,
                                      uiUsesVram, uiT0, uiT1, hwSlot, &spriteUv, &hdSubRect, &hdSubDim);
        if (hwKey >= 0)
            routedUi = true;
    }

    const uint32_t frameKey = (ctx.frame.fbp & 0x1FFu) | ((fbw & 0x3Fu) << 9u) | ((ctx.zbuf.zbp & 0x1FFu) << 15u);
    // Without the 1x pass the split draws' pages are not in 1x either (ficha imagem-autoridade): the texture waits for
    // the whole batch, then for the reduction of its pages.
    const bool noPass1x = noPass1xUnlocked();

    if (!routedUi)
    {
        if (m_batchHw == 2)
            closeTileBatchUnlocked();
        if (wantsUiOnly)
        {
            materializeDeferredUploadsUnlocked(fbFirst, fbLast, false);
            if (!ctx.zbuf.zmask)
                materializeDeferredUploadsUnlocked(zFirst, zLast, false);
        }
        bool texHazard =
            usesVramTex && maskOverlapsRange(noPass1x ? m_batchWritePages : m_batchOwnWritePages, texFirst, texLast);
        if (texHazard && noPass1x && m_batchHw == 1)
        {
            flushBatchBoxesUnlocked();
            if (m_batchWriteBlocksUsed)
                (void)filterPagesByBlockRectCached(m_blockFootprintCache,
                                                   m_batchWritePages, m_batchWriteBlocks, ctx.tex0.psm, ctx.tex0.tbp0,
                                                   std::max<uint32_t>(ctx.tex0.tbw, 1u), 0, 0, texExtW - 1, texExtH - 1, texHazard);
        }
        const bool batchHazard =
            hasBatchHazardUnlocked(frameKey, texHazard, fbFirst, fbLast, zFirst, zLast, ctx.zbuf.zmask);
        if (batchHazard)
        {
            statClose(texHazard ? kCloseTex : kCloseFrame);
            closeTileBatchUnlocked();
        }
        HdUvRect directUv{};
        if (noPass1x && usesVramTex && ctx.tex0.psm == GS_PSM_CT32 && !fieldBlend)
        {
            const uint8_t wu = static_cast<uint8_t>(ctx.clamp & 3u);
            const uint8_t wv = static_cast<uint8_t>((ctx.clamp >> 2u) & 3u);
            if (wu <= 2u && wv <= 2u)
            {
                const float uA = u0f + static_cast<float>(binX0 - unclippedX0) * duPerPx;
                const float uB = u0f + static_cast<float>(drawX1 + 1 - unclippedX0) * duPerPx;
                const float vA = v0f + (v1f - v0f) * (static_cast<float>(binY0 - unclippedY0) * invH);
                const float vB = v0f + (v1f - v0f) * (static_cast<float>(drawY1 + 1 - unclippedY0) * invH);
                float uLo = std::min(uA, uB), uHi = std::max(uA, uB);
                float vLo = std::min(vA, vB), vHi = std::max(vA, vB);
                if (wu == 2u)
                {
                    const float minU = static_cast<float>((ctx.clamp >> 4u) & 0x3FFu);
                    const float maxU = static_cast<float>(((ctx.clamp >> 14u) & 0x3FFu) + 1u);
                    uLo = std::clamp(uLo, minU, maxU);
                    uHi = std::clamp(uHi, minU, maxU);
                }
                else if (wu == 1u)
                {
                    uLo = std::clamp(uLo, 0.0f, static_cast<float>(texW));
                    uHi = std::clamp(uHi, 0.0f, static_cast<float>(texW));
                }
                if (wv == 2u)
                {
                    const float minV = static_cast<float>((ctx.clamp >> 24u) & 0x3FFu);
                    const float maxV = static_cast<float>(((ctx.clamp >> 34u) & 0x3FFu) + 1u);
                    vLo = std::clamp(vLo, minV, maxV);
                    vHi = std::clamp(vHi, minV, maxV);
                }
                else if (wv == 1u)
                {
                    vLo = std::clamp(vLo, 0.0f, static_cast<float>(texH));
                    vHi = std::clamp(vHi, 0.0f, static_cast<float>(texH));
                }
                if (uLo >= 0.0f && vLo >= 0.0f && uHi <= static_cast<float>(texW) && vHi <= static_cast<float>(texH))
                {
                    directUv.valid = true;
                    directUv.minU = static_cast<int32_t>(std::floor(uLo + 1e-4f));
                    directUv.maxU = std::max(directUv.minU, static_cast<int32_t>(std::ceil(uHi - 1e-4f)) - 1);
                    directUv.minV = static_cast<int32_t>(std::floor(vLo + 1e-4f));
                    directUv.maxV = std::max(directUv.minV, static_cast<int32_t>(std::ceil(vHi - 1e-4f)) - 1);
                }
            }
        }
        const int directTexSlot =
            (noPass1x && usesVramTex) ? hwDirectTargetSlotUnlocked(state, texExtW, texExtH, &fbPages, &directUv) : -1;
        if (directTexSlot >= 0)
            m_hwTargets[directTexSlot].lastUse = ++m_hwUse;
        PageMask deferredTexReduce{};
        bool hasDeferredTexReduce = false;
        if (noPass1x && usesVramTex && maskOverlapsRange(m_dirty1x, texFirst, texLast))
        {
            bool any = false;
            const PageMask tex = filterPagesByBlockRectCached(m_blockFootprintCache,
                                                              m_dirty1x, m_dirty1xBlocks, ctx.tex0.psm, ctx.tex0.tbp0,
                                                              std::max<uint32_t>(ctx.tex0.tbw, 1u), 0, 0, texExtW - 1, texExtH - 1, any);
            if (any)
            {
                if (directTexSlot >= 0)
                {
                    deferredTexReduce = tex;
                    hasDeferredTexReduce = true;
                }
                else
                {
                    reduceUnlocked(tex, kRTex);
                }
            }
        }
        recordSceneDepthAndFogDrawUnlocked(batch, fbpBlock, static_cast<uint64_t>(std::max(drawW, 1)) * std::max(drawH, 1));
        hwKey = hwBeginDrawUnlocked(state, v1.a, v1.a, drawX1, drawY1, stagingTexOff, stagingTexRect, stagingHash, stagingRrh,
                                    true, hwSlot, &spriteUv, &hdSubRect, &hdCanonKey, &hdSubDim, &directUv);
        if (hasDeferredTexReduce && (hwKey < 0 || (hwSlot & 0xC0000000u) != 0x40000000u))
            reduceUnlocked(deferredTexReduce, kRTex);
    }

    auto resolveSpriteSubRect = [&](uint32_t slotVal, uint32_t subRect, uint32_t subDim,
                                    uint32_t &outOff, uint32_t &outRect, uint32_t &outDepthInfo) {
        if ((stagingTexOff & 0x80000000u) != 0u)
        {
            outOff = stagingTexOff;
            outRect = stagingTexRect;
            outDepthInfo |= ((std::clamp<uint32_t>(stagingRrh, 1u, 2048u) - 1u) & 0x7FFu) << 21u;
            return;
        }
        if ((subRect & 0x40000000u) != 0u && ((slotVal & 0x80000000u) != 0u || subDim != 0u))
        {
            if ((slotVal & 0x80000000u) == 0u && subDim != 0u)
            {
                const uint32_t subW = std::clamp<uint32_t>(subDim & 0xFFFFu, 1u, 1024u);
                const uint32_t subH = std::clamp<uint32_t>(subDim >> 16u, 1u, 1024u);
                outOff = 0x40000000u | ((subW - 1u) & 0x3FFu) | (((subH - 1u) & 0x3FFu) << 10u);
            }
            else
            {
                outOff = 0x40000000u;
            }
            outRect = subRect & 0x003FFFFFu;
            return;
        }
        outOff = stagingTexOff;
        outRect = stagingTexRect;
    };

    uint32_t spriteStagingOff = stagingTexOff;
    uint32_t spriteStagingRect = stagingTexRect;
    uint32_t spriteExtraDepth = 0u;
    if (state.overrideHdId != 0u)
        linear = true;
    resolveSpriteSubRect(hwSlot, hdSubRect, hdSubDim, spriteStagingOff, spriteStagingRect, spriteExtraDepth);

    int32_t finalUBaseFixed = uBaseFixed;
    int32_t finalUStepFixed = uStepFixed;
    float finalV0f = v0f;
    float finalV1f = v1f;
    float finalInvH = invH;
    uint32_t finalClampLo = static_cast<uint32_t>(ctx.clamp & 0xFFFFFFFFull);
    uint32_t finalClampHi = static_cast<uint32_t>(ctx.clamp >> 32u);
    uint64_t redrawHdKey = m_redrawLastHdKey;
    uint32_t redrawHdOrigW = m_redrawLastHdOrigW;
    uint32_t redrawHdOrigH = m_redrawLastHdOrigH;
    bool redrawIsWs = false;
    const bool wantWide2d = ps2post::resolveTargetAspect() > (4.0f / 3.0f) + 0.01f;
    if (state.overrideHdId != 0u && state.overrideHdKey != 0u)
    {
        redrawHdKey = state.overrideHdKey;
        redrawHdOrigW = state.textureWidth;
        redrawHdOrigH = state.textureHeight;
        redrawIsWs = true;
        if (wantWide2d)
            m_frameHasWidescreen2d = true;
    }
    if (state.overrideHdId == 0u && state.drawTag == GSDrawTag::Background && hdCanonKey != 0u &&
        m_frameBgPs2tKeys.size() < 16u &&
        std::find(m_frameBgPs2tKeys.begin(), m_frameBgPs2tKeys.end(), hdCanonKey) == m_frameBgPs2tKeys.end())
    {
        m_frameBgPs2tKeys.push_back(hdCanonKey);
    }

    if (hwKey >= 0 && state.overrideHdId == 0u && state.prim.tme && !routedUi &&
        (state.drawTag == GSDrawTag::Scene || state.drawTag == GSDrawTag::Background) &&
        m_hdMgr && hdActiveUnlocked() && m_hwRaster &&
        (wantWide2d || (hwSlot & 0x80000000u) == 0u) &&
        drawX0 <= 2 && drawY0 <= 2 &&
        drawW >= std::max<int>(static_cast<int>(ctx.frame.fbw) * 64 - 8, 316) && drawH >= 220 &&
        texW >= 128 && texH >= 128 && hdCanonKey != 0u)
    {
        const ps2gs::HdWidescreenResidency ws = m_hdMgr->widescreenLookupOrRequest(hdCanonKey);
        if (ws.hdId > 0 && ws.wideW > ws.origW && ws.origH > 0u)
        {
            if ((ws.layerTag & 0x80u) != 0u)
            {
                const uint32_t bit = 1u << (ws.layerTag & 0x0Fu);
                if ((ws.layerTag & 0x40u) != 0u)
                    m_hdTouchedBc7Mask |= bit;
                else
                    m_hdTouchedRgbaMask |= bit;
            }
            const float subY = ((hdSubRect & 0x40000000u) != 0u)
                                   ? static_cast<float>((hdSubRect >> 11u) & 0x7FFu)
                                   : 0.0f;
            hwSlot = 0x80000000u | static_cast<uint32_t>(ws.hdId);
            // Re-evaluate ATE/ABE elision against the widescreen replacement's actual alpha bounds.
            if (const int wsBaseKey = gsHwKey(state, true); wsBaseKey >= 0)
            {
                const int wsOptKey = hwOptimizeKeyWithAlphaBounds(state, wsBaseKey, v1.a, v1.a, ws.alphaBounds, true, m_texFilter);
                const int wsKey = hwSpecializeKey(wsOptKey, state, hwSlot, ws.alphaBounds, ws.layerTag, m_texFilter, true);
                if (m_hwRaster->pipeline(wsKey) &&
                    (!(((wsKey >> 12) & 3) || (wsKey & gshw::kKeyMsk)) || m_hwRaster->pipeline(wsKey | gshw::kKeyFail)))
                    hwKey = wsKey;
            }
            spriteStagingOff = 0u;
            spriteStagingRect = 0u;
            spriteExtraDepth = 0u;
            linear = true;
            texW = static_cast<int>(ws.wideW);
            texH = static_cast<int>(ws.origH);
            const float sampleW = wantWide2d ? static_cast<float>(ws.wideW) : static_cast<float>(ws.origW);
            const float sampleBaseU = wantWide2d ? 0.0f : static_cast<float>(ws.anchorX);
            const float wsDuPerPx = sampleW / static_cast<float>(std::max(spanX, 1));
            const float wsUStart = sampleBaseU + (static_cast<float>(drawX0 - unclippedX0) + 0.5f) * wsDuPerPx;
            finalUBaseFixed = static_cast<int32_t>((wsUStart - 0.5f) * 65536.0f);
            finalUStepFixed = static_cast<int32_t>(wsDuPerPx * 65536.0f);
            finalV0f = v0f - subY;
            finalV1f = v1f - subY;
            finalInvH = 1.0f / static_cast<float>(std::max(spanY, 1));
            finalClampLo = 0x5u; // CLAMP U & V: override any 4:3 REGION_CLAMP/REPEAT bounds
            finalClampHi = 0u;
            redrawHdKey = hdCanonKey;
            redrawHdOrigW = ws.wideW;
            redrawHdOrigH = ws.origH;
            redrawIsWs = true;
            if (wantWide2d)
                m_frameHasWidescreen2d = true;
        }
    }

    GpuSpriteDraw d{};
    d.drawX0 = drawX0;
    d.drawY0 = drawY0;
    d.drawW = drawW;
    d.drawH = drawH;
    d.unclippedX0 = unclippedX0;
    d.unclippedY0 = unclippedY0;
    d.uBaseFixed = finalUBaseFixed;
    d.uStepFixed = finalUStepFixed;
    d.v0f = finalV0f;
    d.v1f = finalV1f;
    d.invH = finalInvH;
    d.zVal = static_cast<uint32_t>(v1.z);
    d.rgba = static_cast<uint32_t>(v1.r) |
             (static_cast<uint32_t>(v1.g) << 8u) |
             (static_cast<uint32_t>(v1.b) << 16u) |
             (static_cast<uint32_t>(v1.a) << 24u);
    d.fogAndColor = static_cast<uint32_t>(v1.fog) |
                    (static_cast<uint32_t>(state.fogR) << 8u) |
                    (static_cast<uint32_t>(state.fogG) << 16u) |
                    (static_cast<uint32_t>(state.fogB) << 24u);
    d.frameInfo = (fbpBlock & 0x3FFFu) |
                  ((fbw & 0x3Fu) << 14u) |
                  ((static_cast<uint32_t>(ctx.frame.psm) & 0x3Fu) << 20u) |
                  (state.prim.tme ? (1u << 26u) : 0u) |
                  (state.prim.abe ? (1u << 27u) : 0u) |
                  (state.pabe ? (1u << 28u) : 0u) |
                  ((ctx.fba & 1ull) ? (1u << 29u) : 0u) |
                  (state.prim.fge ? (1u << 30u) : 0u) |
                  (linear ? (1u << 31u) : 0u);
    d.fbmsk = ctx.frame.fbmsk;
    d.depthInfo = (zbpBlock & 0x3FFFu) |
                  ((static_cast<uint32_t>(ctx.zbuf.psm) & 0x3Fu) << 14u) |
                  (ctx.zbuf.zmask ? (1u << 20u) : 0u) |
                  spriteExtraDepth;
    d.testLo = static_cast<uint32_t>(ctx.test & 0xFFFFFFFFull);
    d.alphaLo = static_cast<uint32_t>(ctx.alpha & 0xFFu) | sampleEdges;
    d.alphaFix = static_cast<uint32_t>((ctx.alpha >> 32u) & 0xFFu);
    d.tbp0 = ctx.tex0.tbp0;
    d.texMeta = packTexMeta(ctx.tex0) | (fieldBlend ? (1u << 27u) : 0u); // bit 27: shader field blend
    d.texDim = (static_cast<uint32_t>(texW) & 0xFFFFu) | (static_cast<uint32_t>(texH) << 16u);
    d.clampLo = finalClampLo;
    d.clampHi = finalClampHi;
    d.texaPacked = packTexa(state.texa);
    d.stagingTexOff = spriteStagingOff;
    d.stagingTexRect = spriteStagingRect;

    const uint32_t idx = m_spriteCount++;
    static_cast<GpuSpriteDraw *>(m_cur.spriteBuf.mapped)[idx] = d;
    if (!routedUi && ps2post::smoothMotion.load(std::memory_order_relaxed) &&
        (m_redrawDraws.size() < 65536u || (!state.prim.tme && !state.prim.abe)))
    {
        static_assert(sizeof(GpuSpriteDraw) <= sizeof(GSRedrawDraw::gpuDraw), "GpuSpriteDraw fits in GSRedrawDraw");
        int rKey = hwKey;
        bool isTexFb = false;
        if (rKey < 0)
        {
            rKey = gsHwKey(state, true);
            if (rKey == -kHwTexFb)
            {
                GSDrawState stNoFb = state;
                stNoFb.context.tex0.tbp0 = stNoFb.context.frame.fbp * 32u + 1u;
                rKey = gsHwKey(stNoFb, true);
                isTexFb = (rKey >= 0);
            }
            if (rKey >= 0)
            {
                if (state.prim.tme)
                    rKey |= gshw::kKeyTex;
                else if ((rKey & 3) == 1 && ((ctx.alpha >> 4u) & 3u) == 0u && !(ctx.fba & 1u) && !state.pabe && v1.a <= 128u)
                    rKey |= gshw::kKeySingle;
            }
        }
        if (rKey >= 0)
        {
            GSRedrawDraw rd{};
            rd.isTriangle = false;
            rd.drawTag = state.drawTag;
            rd.gsPath = g_gsSource.path;
            rd.isTexFb = isTexFb;
            rd.fst = state.prim.fst;
            rd.hwKey = rKey;
            rd.fbp = fbpBlock;
            rd.fbw = fbw;
            rd.fpsm = ctx.frame.psm & 0x3Fu;
            rd.zbp = zbpBlock;
            rd.zpsm = ctx.zbuf.psm & 0x3Fu;
            rd.binX0 = binX0;
            rd.binY0 = binY0;
            rd.binX1 = drawX1;
            rd.binY1 = drawY1;
            rd.scissorX0 = ctx.scissor.x0;
            rd.scissorY0 = ctx.scissor.y0;
            rd.scissorX1 = ctx.scissor.x1;
            rd.scissorY1 = ctx.scissor.y1;
            rd.hdKey = redrawHdKey;
            rd.hdOrigW = redrawHdOrigW;
            rd.hdOrigH = redrawHdOrigH;
            rd.hdSubRect = hdSubRect;
            rd.isWidescreen = redrawIsWs;
            rd.texDim = d.texDim;
            rd.texMeta = d.texMeta;
            rd.texaPacked = d.texaPacked;
            rd.tbp0 = d.tbp0;
            rd.texFirst = texFirst;
            rd.texLast = texLast;
            rd.usesVramTex = usesVramTex;
            rd.origX[0] = v0.x - static_cast<float>(ctx.xyoffset.ofx) * (1.0f / 16.0f);
            rd.origY[0] = v0.y - static_cast<float>(ctx.xyoffset.ofy) * (1.0f / 16.0f);
            rd.origX[1] = v1.x - static_cast<float>(ctx.xyoffset.ofx) * (1.0f / 16.0f);
            rd.origY[1] = v1.y - static_cast<float>(ctx.xyoffset.ofy) * (1.0f / 16.0f);
            rd.s[0] = u0f; rd.t[0] = v0f;
            rd.s[1] = u1f; rd.t[1] = v1f;
            std::memcpy(rd.gpuDraw, &d, sizeof(d));
            pushRedrawDrawUnlocked(std::move(rd));
        }
        else if (state.drawTag == GSDrawTag::Scene)
        {
            m_redrawUnsupported = true;
        }
    }
    else if (!routedUi && ps2post::smoothMotion.load(std::memory_order_relaxed) && state.drawTag == GSDrawTag::Scene)
    {
        m_redrawOverflow = true;
    }
    if (m_keepRecords)
    {
        m_keptRecords.push_back(0u);
        m_keptRecords.insert(m_keptRecords.end(), reinterpret_cast<const uint8_t *>(&d), reinterpret_cast<const uint8_t *>(&d + 1));
    }

    if (m_partPool)
    {
        const uint64_t area = uint64_t(std::max(drawX1 - drawX0, 0)) * uint64_t(std::max(drawY1 - drawY0, 0));
        const uint32_t s = m_scale.load(std::memory_order_relaxed);
        const int src = elemSource(), st = elemState(true, state, area);
        if (g_gpuDrop.on && ((g_gpuDrop.src >> src) & 1u) && ((g_gpuDrop.st >> st) & 1u))
            return;
        m_batchCells[src * kElemState + st] += float(area * s * s);
    }
    if (routedUi)
    {
        hwEmitUiDrawUnlocked(idx, hwKey, hwSlot, state, binX0, binY0, drawX1, drawY1,
                             HwShape{{ex0, ex1, ex1, ex0}, {ey0, ey0, ey1, ey1}, 4},
                             usesVramTex, texFirst, texLast);
        return;
    }
    noteHdrDrawUnlocked(batch, fbpBlock, binX0, binY0, drawX1 + 1, drawY1 + 1);
    const bool fadeUiDraws = onNonUiDrawToFbpUnlocked(state.drawTag, fbpBlock);
    m_batchDraws.push_back({idx, tx0, ty0, tx1, ty1});
    if (hwKey >= 0)
        hwAddDrawUnlocked(idx, hwKey, hwSlot, state, binX0, binY0, drawX1, drawY1,
                          HwShape{{ex0, ex1, ex1, ex0}, {ey0, ey0, ey1, ey1}, 4});
    if (g_stats.on)
    {
        g_stats.draw(true, static_cast<uint64_t>(drawW) * drawH, ((ex0 | ex1 | ey0 | ey1) & 15) == 0, state.prim.abe,
                     ctx.test, ctx.zbuf.zmask);
        const uint64_t key = g_stats.state(true, static_cast<uint64_t>(drawW) * drawH, state, ctx);
        const uint32_t S = m_sampleMode ? m_scale.load(std::memory_order_relaxed) : 1u;
        g_hw.draw(true, key, static_cast<uint64_t>(drawW) * drawH, static_cast<uint64_t>(drawW) * drawH * S * S,
                  std::max(v0.a, v1.a), state, ctx, fbFirst, fbLast, zFirst, zLast, usesVramTex, texFirst, texLast);
        int bu0 = 0, bv0 = 0, bu1 = 0, bv1 = 0;
        if (state.prim.tme)
            GsHwB::uvBox(state, {&v0, &v1}, bu0, bv0, bu1, bv1);
        g_hwb.draw(true, true, static_cast<uint64_t>(drawW) * drawH * S * S, static_cast<uint64_t>(drawW) * drawH, state, drawX0,
                   drawY0, drawX1, drawY1, state.prim.tme, bu0, bv0, bu1, bv1);
    }
    m_batchEstimatedIndices += tileSpan;
    m_batchFrameKey = frameKey;
    mergeMasks(m_batchWritePages, fbPages);
    mergeMasks(m_batchOwnWritePages, fbPages);
    if (noPass1x || hdActiveUnlocked())
        addBatchBoxUnlocked(m_batchFbBox, ctx.frame.psm, fbpBlock, fbw, binX0, binY0, drawX1, drawY1);
    setPageRange(m_batchPlanePages, fbFirst, fbLast);
    if (!ctx.zbuf.zmask || ((ctx.test >> 17u) & 3u) >= 2u)
        setPageRange(m_batchPlanePages, zFirst, zLast);
    if (!ctx.zbuf.zmask)
    {
        mergeMasks(m_batchWritePages, zPages);
        mergeMasks(m_batchOwnWritePages, zPages);
        if (noPass1x || hdActiveUnlocked())
            addBatchBoxUnlocked(m_batchZBox, ctx.zbuf.psm, zbpBlock, fbw, binX0, binY0, drawX1, drawY1);
    }
    else if (((ctx.test >> 17u) & 3u) >= 2u)
    {
        mergeMasks(m_batchReadPages, zPages);
        mergeMasks(m_batchZReadPages, zPages);
    }
    if (m_scale.load(std::memory_order_relaxed) > 1u)
    {
        noteScaledTargetUnlocked(fbFirst, fbLast, (ctx.frame.psm & 0x3Fu) | ((fbw & 0x3Fu) << 6u));
        if (!ctx.zbuf.zmask)
            noteScaledTargetUnlocked(zFirst, zLast, (ctx.zbuf.psm & 0x3Fu) | ((fbw & 0x3Fu) << 6u) | (1u << 12u));
    }
    if (usesVramTex)
    {
        setPageRange(m_batchReadPages, texFirst, texLast);
        if (isIndexedPsm(ctx.tex0.psm))
            m_batchReadsClut = true;
    }
    if (fadeUiDraws)
    {
        bool uiUsesVram = false;
        uint32_t uiT0 = 0u, uiT1 = 0u, uiFadeSlot = 0u, uiHdSubRect = 0u, uiHdSubDim = 0u;
        const int uiFadeKey = hwBeginUiDrawUnlocked(state, true, drawX1, drawY1, stagingTexOff, stagingTexRect,
                                                    stagingHash, stagingRrh, uiUsesVram, uiT0, uiT1, uiFadeSlot,
                                                    &spriteUv, &uiHdSubRect, &uiHdSubDim);
        if (uiFadeKey >= 0 && m_spriteCount < kMaxSprites && m_hwEntryCount < kMaxSprites + kMaxTriangles)
        {
            d.depthInfo &= 0x001FFFFFu;
            resolveSpriteSubRect(uiFadeSlot, uiHdSubRect, uiHdSubDim, d.stagingTexOff, d.stagingTexRect, d.depthInfo);
            const uint32_t uiFadeIdxGpu = m_spriteCount++;
            static_cast<GpuSpriteDraw *>(m_cur.spriteBuf.mapped)[uiFadeIdxGpu] = d;
            hwEmitUiDrawUnlocked(uiFadeIdxGpu, uiFadeKey, uiFadeSlot, state, binX0, binY0, drawX1, drawY1,
                                 HwShape{{ex0, ex1, ex1, ex0}, {ey0, ey0, ey1, ey1}, 4},
                                 uiUsesVram, uiT0, uiT1);
        }
    }
}

void GSVulkanBackend::recordTriangleUnlocked(const GSPrimitiveBatch &batch)
{
    const GSDrawState &state = batch.state;
    const GSVertex &v0 = batch.vertices[0];
    const GSVertex &v1 = batch.vertices[1];
    const GSVertex &v2 = batch.vertices[2];
    const auto &ctx = state.context;

    const int32_t x0 = static_cast<int32_t>(v0.x * 16.0f) - ctx.xyoffset.ofx;
    const int32_t y0 = static_cast<int32_t>(v0.y * 16.0f) - ctx.xyoffset.ofy;
    const int32_t x1 = static_cast<int32_t>(v1.x * 16.0f) - ctx.xyoffset.ofx;
    const int32_t y1 = static_cast<int32_t>(v1.y * 16.0f) - ctx.xyoffset.ofy;
    const int32_t x2 = static_cast<int32_t>(v2.x * 16.0f) - ctx.xyoffset.ofx;
    const int32_t y2 = static_cast<int32_t>(v2.y * 16.0f) - ctx.xyoffset.ofy;
    const auto ceilPixel = [](int32_t fixed) { return (fixed + 15) >> 4; };
    const int minX = std::max<int>(ceilPixel(std::min({x0, x1, x2})), ctx.scissor.x0);
    const int maxX = std::min<int>(ceilPixel(std::max({x0, x1, x2})) - 1, ctx.scissor.x1);
    const int minY = std::max<int>(ceilPixel(std::min({y0, y1, y2})), ctx.scissor.y0);
    const int maxY = std::min<int>(ceilPixel(std::max({y0, y1, y2})) - 1, ctx.scissor.y1);
    // Mode B: subsamples of the pixel left of / above the first 1x pixel center can be inside, so the bins (and a
    // triangle too thin for any 1x center) start there; the 1x pass keeps the tight bounds.
    const int binX0 = m_sampleMode ? std::max<int>(std::min({x0, x1, x2}) >> 4, ctx.scissor.x0) : minX;
    const int binY0 = m_sampleMode ? std::max<int>(std::min({y0, y1, y2}) >> 4, ctx.scissor.y0) : minY;
    if (binX0 > maxX || binY0 > maxY)
        return;

    const int64_t area = static_cast<int64_t>(x1 - x0) * (y2 - y0) - static_cast<int64_t>(y1 - y0) * (x2 - x0);
    if (area == 0)
        return;
    const int32_t winding = area > 0 ? 1 : -1;
    const double invArea = 1.0 / static_cast<double>(area * winding);

    if (binX0 < 0 || binY0 < 0 || maxX >= static_cast<int>(kTileGridW * kTileSize) ||
        maxY >= static_cast<int>(kTileGridH * kTileSize))
    {
        syncGpuToCpuUnlocked();
        g_hw.cpu += g_stats.on;
        m_cpuFallback.Submit(batch);
        markCpuVramDirtyUnlocked();
        return;
    }

    if (m_cpuVramDirtyForGpu)
        syncCpuToGpuUnlocked();
    if (m_activeTransferContiguous)
        flushPartialContiguousTransferUnlocked();

    const uint16_t tx0 = static_cast<uint16_t>(binX0 >> kTileShift);
    const uint16_t ty0 = static_cast<uint16_t>(binY0 >> kTileShift);
    const uint16_t tx1 = static_cast<uint16_t>(maxX >> kTileShift);
    const uint16_t ty1 = static_cast<uint16_t>(maxY >> kTileShift);
    const uint32_t tileSpan = static_cast<uint32_t>(tx1 - tx0 + 1u) * static_cast<uint32_t>(ty1 - ty0 + 1u);

    if (m_triangleCount + 1u >= kMaxTriangles || m_hwEntryCount + 2u >= kMaxSprites + kMaxTriangles ||
        m_hwDecodes.size() >= kMaxHwDecodes ||
        m_tileHeaderCount + kTileGridSize > kMaxTileHeaders ||
        m_tileIndexCount + m_batchEstimatedIndices + tileSpan > kMaxTileIndices)
    {
        statClose(kCloseFull);
        submitPendingUnlocked(false, false);
    }

    const uint32_t fbpBlock = GSInternal::framePageBaseToBlock(ctx.frame.fbp);
    const uint32_t fbw = std::max<uint32_t>(ctx.frame.fbw, 1u);
    const uint32_t zbpBlock = GSInternal::framePageBaseToBlock(ctx.zbuf.zbp);
    const int drawW = maxX - minX + 1;
    const int drawH = maxY - minY + 1;

    uint32_t fbFirst = 0u, fbLast = 0u, zFirst = 0u, zLast = 0u;
    computePsmPageRange(ctx.frame.psm, fbpBlock, fbw, static_cast<uint32_t>(binX0), static_cast<uint32_t>(binY0),
                        static_cast<uint32_t>(maxX), static_cast<uint32_t>(maxY), fbFirst, fbLast);
    computePsmPageRange(ctx.zbuf.psm, zbpBlock, fbw, static_cast<uint32_t>(binX0), static_cast<uint32_t>(binY0),
                        static_cast<uint32_t>(maxX), static_cast<uint32_t>(maxY), zFirst, zLast);
    PageMask fbPages{}, zPages{};
    if (!computeTargetPageMask(ctx.frame.psm, fbpBlock, fbw, static_cast<uint32_t>(binX0), static_cast<uint32_t>(binY0),
                               static_cast<uint32_t>(maxX), static_cast<uint32_t>(maxY), fbPages))
        setPageRange(fbPages, fbFirst, fbLast);
    if (!ctx.zbuf.zmask || ((ctx.test >> 17u) & 3u) >= 2u)
    {
        if (!computeTargetPageMask(ctx.zbuf.psm, zbpBlock, fbw, static_cast<uint32_t>(binX0), static_cast<uint32_t>(binY0),
                                   static_cast<uint32_t>(maxX), static_cast<uint32_t>(maxY), zPages))
            setPageRange(zPages, zFirst, zLast);
    }
    const bool uiSepActive = uiSeparationActiveUnlocked();
    const bool wantsUiOnly =
        uiSepActive && state.drawTag == GSDrawTag::Ui && canRouteToUiPlaneUnlocked(state, fbpBlock);

    if (!wantsUiOnly)
    {
        materializeDeferredUploadsUnlocked(fbFirst, fbLast, false);
        if (!ctx.zbuf.zmask)
            materializeDeferredUploadsUnlocked(zFirst, zLast, false);
    }

    HdUvRect triUv{};
    if (state.prim.tme && (hdActiveUnlocked() || (m_texFilter != GSTexFilter::Ps2 && !m_hdUploadRects.empty())))
    {
        const uint8_t wrapU = static_cast<uint8_t>(ctx.clamp & 3u);
        const uint8_t wrapV = static_cast<uint8_t>((ctx.clamp >> 2u) & 3u);
        const int texW = state.textureWidth, texH = state.textureHeight;
        if ((wrapU == 0u || wrapU == 1u) && (wrapV == 0u || wrapV == 1u) && texW > 0 && texH > 0)
        {
            const GSVertex *vs[3] = {&v0, &v1, &v2};
            float uVals[3]{}, vVals[3]{};
            for (size_t vi = 0u; vi < 3u; ++vi)
            {
                if (state.prim.fst)
                {
                    uVals[vi] = static_cast<float>(vs[vi]->u) / 16.0f;
                    vVals[vi] = static_cast<float>(vs[vi]->v) / 16.0f;
                }
                else
                {
                    const float q = fabsQ(vs[vi]->q);
                    uVals[vi] = (vs[vi]->s / q) * static_cast<float>(texW);
                    vVals[vi] = (vs[vi]->t / q) * static_cast<float>(texH);
                }
            }
            const float loU = std::min({uVals[0], uVals[1], uVals[2]});
            const float hiU = std::max({uVals[0], uVals[1], uVals[2]});
            const float loV = std::min({vVals[0], vVals[1], vVals[2]});
            const float hiV = std::max({vVals[0], vVals[1], vVals[2]});
            const int minU = static_cast<int>(std::floor(loU));
            const int maxU = static_cast<int>(std::floor(hiU > loU ? std::nextafter(hiU, loU) : hiU));
            const int minV = static_cast<int>(std::floor(loV));
            const int maxV = static_cast<int>(std::floor(hiV > loV ? std::nextafter(hiV, loV) : hiV));
            if (minU >= 0 && maxU < texW && minV >= 0 && maxV < texH)
            {
                triUv.valid = true;
                triUv.minU = minU;
                triUv.maxU = maxU;
                triUv.minV = minV;
                triUv.maxV = maxV;
            }
        }
    }

    uint32_t texFirst = 0u, texLast = 0u;
    int32_t texExtW = 0, texExtH = 0;
    if (state.prim.tme)
    {
        texBlockExtent(state, texExtW, texExtH);
        computePsmPageRange(ctx.tex0.psm, ctx.tex0.tbp0, ctx.tex0.tbw, 0u, 0u,
                            static_cast<uint32_t>(std::max(texExtW - 1, 0)),
                            static_cast<uint32_t>(std::max(texExtH - 1, 0)), texFirst, texLast);
        materializeDeferredUploadsUnlocked(texFirst, texLast, false);
    }

    uint32_t hwSlot = 0u;
    uint32_t triSubRect = 0u;
    uint32_t triSubDim = 0u;
    int hwKey = -1;
    bool routedUi = false;
    if (wantsUiOnly)
    {
        bool uiUsesVram = false;
        uint32_t uiT0 = 0u, uiT1 = 0u;
        hwKey = hwBeginUiDrawUnlocked(state, false, maxX, maxY, 0u, 0u, 0u, 0u,
                                      uiUsesVram, uiT0, uiT1, hwSlot, &triUv, &triSubRect, &triSubDim);
        if (hwKey >= 0)
            routedUi = true;
    }

    const uint32_t frameKey = (ctx.frame.fbp & 0x1FFu) | ((fbw & 0x3Fu) << 9u) | ((ctx.zbuf.zbp & 0x1FFu) << 15u);
    // As recordSpriteUnlocked (ficha imagem-autoridade): without the 1x pass, the whole batch's pages, split or not.
    const bool noPass1x = noPass1xUnlocked();

    if (!routedUi)
    {
        if (m_batchHw == 2)
            closeTileBatchUnlocked();
        if (wantsUiOnly)
        {
            materializeDeferredUploadsUnlocked(fbFirst, fbLast, false);
            if (!ctx.zbuf.zmask)
                materializeDeferredUploadsUnlocked(zFirst, zLast, false);
        }
        bool texHazard =
            state.prim.tme && maskOverlapsRange(noPass1x ? m_batchWritePages : m_batchOwnWritePages, texFirst, texLast);
        if (texHazard && noPass1x && m_batchHw == 1)
        {
            flushBatchBoxesUnlocked();
            if (m_batchWriteBlocksUsed)
                (void)filterPagesByBlockRectCached(m_blockFootprintCache,
                                                   m_batchWritePages, m_batchWriteBlocks, ctx.tex0.psm, ctx.tex0.tbp0,
                                                   std::max<uint32_t>(ctx.tex0.tbw, 1u), 0, 0, texExtW - 1, texExtH - 1, texHazard);
        }
        const bool batchHazard =
            hasBatchHazardUnlocked(frameKey, texHazard, fbFirst, fbLast, zFirst, zLast, ctx.zbuf.zmask);
        if (batchHazard)
        {
            statClose(texHazard ? kCloseTex : kCloseFrame);
            closeTileBatchUnlocked();
        }
        const int directTexSlot =
            (noPass1x && state.prim.tme) ? hwDirectTargetSlotUnlocked(state, texExtW, texExtH, &fbPages) : -1;
        if (directTexSlot >= 0)
            m_hwTargets[directTexSlot].lastUse = ++m_hwUse;
        PageMask deferredTexReduce{};
        bool hasDeferredTexReduce = false;
        if (noPass1x && state.prim.tme && maskOverlapsRange(m_dirty1x, texFirst, texLast))
        {
            bool any = false;
            const PageMask tex = filterPagesByBlockRectCached(m_blockFootprintCache,
                                                              m_dirty1x, m_dirty1xBlocks, ctx.tex0.psm, ctx.tex0.tbp0,
                                                              std::max<uint32_t>(ctx.tex0.tbw, 1u), 0, 0, texExtW - 1, texExtH - 1, any);
            if (any)
            {
                if (directTexSlot >= 0)
                {
                    deferredTexReduce = tex;
                    hasDeferredTexReduce = true;
                }
                else
                {
                    reduceUnlocked(tex, kRTex);
                }
            }
        }
        uint64_t triCanonKey = 0u;
        recordSceneDepthAndFogDrawUnlocked(
            batch, fbpBlock,
            static_cast<uint64_t>(std::max(maxX - binX0 + 1, 1)) * static_cast<uint64_t>(std::max(maxY - binY0 + 1, 1)));
        uint32_t triMinA = v2.a;
        uint32_t triMaxA = v2.a;
        if (state.prim.iip)
        {
            triMinA = std::min({v0.a, v1.a, v2.a});
            triMaxA = std::max({v0.a, v1.a, v2.a});
            if (triMinA < triMaxA)
            {
                if (triMinA > 0u) --triMinA;
                if (triMaxA < 255u) ++triMaxA;
            }
        }
        hwKey = hwBeginDrawUnlocked(state, triMinA, triMaxA, maxX, maxY, 0u, 0u, 0u, 0u, false, hwSlot,
                                    &triUv, &triSubRect, &triCanonKey, &triSubDim);
        if (hasDeferredTexReduce && (hwKey < 0 || (hwSlot & 0xC0000000u) != 0x40000000u))
            reduceUnlocked(deferredTexReduce, kRTex);
        if (state.overrideHdId == 0u && state.drawTag == GSDrawTag::Background && triCanonKey != 0u &&
            m_frameBgPs2tKeys.size() < 16u &&
            std::find(m_frameBgPs2tKeys.begin(), m_frameBgPs2tKeys.end(), triCanonKey) == m_frameBgPs2tKeys.end())
        {
            m_frameBgPs2tKeys.push_back(triCanonKey);
        }
    }

    auto packVtxColor = [](const GSVertex &v) -> uint32_t
    {
        return static_cast<uint32_t>(v.r) |
               (static_cast<uint32_t>(v.g) << 8u) |
               (static_cast<uint32_t>(v.b) << 16u) |
               (static_cast<uint32_t>(v.a) << 24u);
    };

    GpuTriangleDraw d{};
    d.bounds[0] = minX;
    d.bounds[1] = minY;
    d.bounds[2] = drawW;
    d.bounds[3] = drawH;
    d.vx[0] = x0; d.vx[1] = x1; d.vx[2] = x2; d.vx[3] = winding;
    d.vy[0] = y0; d.vy[1] = y1; d.vy[2] = y2; d.vy[3] = 0;
    d.pad0 = static_cast<uint32_t>(binX0); // mode B: where the subsamples' bounds start
    d.pad1 = static_cast<uint32_t>(binY0);
    d.s[0] = v0.s; d.s[1] = v1.s; d.s[2] = v2.s;
    d.t[0] = v0.t; d.t[1] = v1.t; d.t[2] = v2.t;
    d.q[0] = v0.q; d.q[1] = v1.q; d.q[2] = v2.q;
    d.uv01[0] = static_cast<float>(v0.u);
    d.uv01[1] = static_cast<float>(v0.v);
    d.uv01[2] = static_cast<float>(v1.u);
    d.uv01[3] = static_cast<float>(v1.v);
    d.uv2_pad[0] = static_cast<float>(v2.u);
    d.uv2_pad[1] = static_cast<float>(v2.v);
    d.z0 = v0.z;
    d.z1 = v1.z;
    d.z2 = v2.z;
    d.invArea = invArea;
    // Mode B: the same IEEE division the shader did per subsample and primitive, once here (the scale cannot change
    // while draws are pending: SetRenderScale drains first).
    const uint32_t sampleScale = m_sampleMode ? m_scale.load(std::memory_order_relaxed) : 1u;
    d.invAreaSample = divideBySampleArea(invArea, sampleScale);
    d.rgba[0] = packVtxColor(v0);
    d.rgba[1] = packVtxColor(v1);
    d.rgba[2] = packVtxColor(v2);
    d.rgba[3] = static_cast<uint32_t>(v0.fog) |
                (static_cast<uint32_t>(v1.fog) << 8u) |
                (static_cast<uint32_t>(v2.fog) << 16u);
    d.fogColor = static_cast<uint32_t>(state.fogR) |
                 (static_cast<uint32_t>(state.fogG) << 8u) |
                 (static_cast<uint32_t>(state.fogB) << 16u);
    d.frameInfo = (fbpBlock & 0x3FFFu) |
                  ((fbw & 0x3Fu) << 14u) |
                  ((static_cast<uint32_t>(ctx.frame.psm) & 0x3Fu) << 20u) |
                  (state.prim.tme ? (1u << 26u) : 0u) |
                  (state.prim.abe ? (1u << 27u) : 0u) |
                  (state.pabe ? (1u << 28u) : 0u) |
                  ((ctx.fba & 1ull) ? (1u << 29u) : 0u) |
                  (state.prim.fge ? (1u << 30u) : 0u) |
                  (state.linearFilter ? (1u << 31u) : 0u);
    d.fbmsk = ctx.frame.fbmsk;
    d.depthInfo = (zbpBlock & 0x3FFFu) |
                  ((static_cast<uint32_t>(ctx.zbuf.psm) & 0x3Fu) << 14u) |
                  (ctx.zbuf.zmask ? (1u << 20u) : 0u) |
                  (state.prim.iip ? (1u << 21u) : 0u) |
                  (state.prim.fst ? (1u << 22u) : 0u);
    d.testLo = static_cast<uint32_t>(ctx.test & 0xFFFFFFFFull);
    d.alphaLo = static_cast<uint32_t>(ctx.alpha & 0xFFu);
    d.alphaFix = static_cast<uint32_t>((ctx.alpha >> 32u) & 0xFFu);
    d.tbp0 = ctx.tex0.tbp0;
    d.texMeta = packTexMeta(ctx.tex0);
    d.texDim = (static_cast<uint32_t>(state.textureWidth) & 0xFFFFu) |
               (static_cast<uint32_t>(state.textureHeight) << 16u);
    d.clampLo = static_cast<uint32_t>(ctx.clamp & 0xFFFFFFFFull);
    d.clampHi = static_cast<uint32_t>(ctx.clamp >> 32u);
    d.texaPacked = packTexa(state.texa);
    auto applyTriSubRect = [](uint32_t &slotVal, uint32_t subRect, uint32_t subDim, GpuTriangleDraw &tri) {
        if ((slotVal & 0x80000000u) != 0u)
        {
            tri.hdSubRect = (subRect & 0x40000000u) != 0u ? subRect : 0u;
            return;
        }
        if ((subRect & 0x40000000u) != 0u && subDim != 0u)
        {
            tri.hdSubRect = subRect;
            std::memcpy(&tri.uv2_pad[2], &subDim, sizeof(uint32_t));
            slotVal |= 0x00008000u;
            return;
        }
        tri.hdSubRect = 0u;
    };
    applyTriSubRect(hwSlot, triSubRect, triSubDim, d);

    const uint32_t idx = m_triangleCount++;
    static_cast<GpuTriangleDraw *>(m_cur.triangleBuf.mapped)[idx] = d;
    if (!routedUi && ps2post::smoothMotion.load(std::memory_order_relaxed) &&
        (m_redrawDraws.size() < 65536u || (!state.prim.tme && !state.prim.abe)))
    {
        static_assert(sizeof(GpuTriangleDraw) <= sizeof(GSRedrawDraw::gpuDraw), "GpuTriangleDraw fits in GSRedrawDraw");
        int rKey = hwKey;
        bool isTexFb = false;
        if (rKey < 0)
        {
            rKey = gsHwKey(state, true);
            if (rKey == -kHwTexFb)
            {
                GSDrawState stNoFb = state;
                stNoFb.context.tex0.tbp0 = stNoFb.context.frame.fbp * 32u + 1u;
                rKey = gsHwKey(stNoFb, true);
                isTexFb = (rKey >= 0);
            }
            if (rKey >= 0)
            {
                const uint32_t maxAlpha = std::max({v0.a, v1.a, v2.a});
                if (state.prim.tme)
                    rKey |= gshw::kKeyTex;
                else if ((rKey & 3) == 1 && ((ctx.alpha >> 4u) & 3u) == 0u && !(ctx.fba & 1u) && !state.pabe && maxAlpha <= 128u)
                    rKey |= gshw::kKeySingle;
            }
        }
        if (rKey >= 0)
        {
            GSRedrawDraw rd{};
            rd.isTriangle = true;
            rd.drawTag = state.drawTag;
            rd.gsPath = g_gsSource.path;
            rd.isTexFb = isTexFb;
            rd.fst = state.prim.fst;
            rd.hwKey = rKey;
            rd.fbp = fbpBlock;
            rd.fbw = fbw;
            rd.fpsm = ctx.frame.psm & 0x3Fu;
            rd.zbp = zbpBlock;
            rd.zpsm = ctx.zbuf.psm & 0x3Fu;
            rd.binX0 = binX0;
            rd.binY0 = binY0;
            rd.binX1 = maxX;
            rd.binY1 = maxY;
            rd.scissorX0 = ctx.scissor.x0;
            rd.scissorY0 = ctx.scissor.y0;
            rd.scissorX1 = ctx.scissor.x1;
            rd.scissorY1 = ctx.scissor.y1;
            rd.hdKey = m_redrawLastHdKey;
            rd.hdOrigW = m_redrawLastHdOrigW;
            rd.hdOrigH = m_redrawLastHdOrigH;
            rd.hdSubRect = triSubRect;
            rd.texDim = d.texDim;
            rd.texMeta = d.texMeta;
            rd.texaPacked = d.texaPacked;
            rd.tbp0 = d.tbp0;
            rd.texFirst = texFirst;
            rd.texLast = texLast;
            rd.usesVramTex = state.prim.tme;
            rd.sources = batch.vertexSources;
            const float ofxPx = static_cast<float>(ctx.xyoffset.ofx) * (1.0f / 16.0f);
            const float ofyPx = static_cast<float>(ctx.xyoffset.ofy) * (1.0f / 16.0f);
            for (int vi = 0; vi < 3; ++vi)
            {
                rd.origX[vi] = batch.vertices[vi].x - ofxPx;
                rd.origY[vi] = batch.vertices[vi].y - ofyPx;
                rd.s[vi] = batch.vertices[vi].s;
                rd.t[vi] = batch.vertices[vi].t;
                rd.q[vi] = batch.vertices[vi].q;
            }
            std::memcpy(rd.gpuDraw, &d, sizeof(d));
            pushRedrawDrawUnlocked(std::move(rd));
        }
        else if (state.drawTag == GSDrawTag::Scene)
        {
            m_redrawUnsupported = true;
        }
    }
    else if (!routedUi && ps2post::smoothMotion.load(std::memory_order_relaxed) && state.drawTag == GSDrawTag::Scene)
    {
        m_redrawOverflow = true;
    }
    if (m_keepRecords)
    {
        m_keptRecords.push_back(1u);
        m_keptRecords.insert(m_keptRecords.end(), reinterpret_cast<const uint8_t *>(&d), reinterpret_cast<const uint8_t *>(&d + 1));
    }

    if (m_partPool)
    {
        // 12.4 cross product / 2 in 1x pixels, at most the clipped bounding box.
        const double tri = std::abs(double(x1 - x0) * double(y2 - y0) - double(x2 - x0) * double(y1 - y0)) / 512.0;
        const double box = double(std::max(maxX - minX + 1, 0)) * double(std::max(maxY - minY + 1, 0));
        const uint64_t area = uint64_t(std::min(tri, box));
        const uint32_t s = m_scale.load(std::memory_order_relaxed);
        const int src = elemSource(), st = elemState(false, state, area);
        if (g_gpuDrop.on && ((g_gpuDrop.src >> src) & 1u) && ((g_gpuDrop.st >> st) & 1u))
            return;
        m_batchCells[src * kElemState + st] += float(area * s * s);
    }
    if (routedUi)
    {
        hwEmitUiDrawUnlocked(idx | 0x80000000u, hwKey, hwSlot, state, binX0, binY0, maxX, maxY,
                             HwShape{{x0, x1, x2, 0}, {y0, y1, y2, 0}, 3},
                             state.prim.tme, texFirst, texLast);
        return;
    }
    noteHdrDrawUnlocked(batch, fbpBlock, binX0, binY0, maxX + 1, maxY + 1);
    const bool fadeUiDraws = onNonUiDrawToFbpUnlocked(state.drawTag, fbpBlock);
    m_batchDraws.push_back({idx | 0x80000000u, tx0, ty0, tx1, ty1});
    if (hwKey >= 0)
        hwAddDrawUnlocked(idx | 0x80000000u, hwKey, hwSlot, state, binX0, binY0, maxX, maxY,
                          HwShape{{x0, x1, x2, 0}, {y0, y1, y2, 0}, 3});
    if (g_stats.on)
    {
        g_stats.draw(false, static_cast<uint64_t>(area * winding) / 512u, false, state.prim.abe, ctx.test, ctx.zbuf.zmask);
        const uint64_t key = g_stats.state(false, static_cast<uint64_t>(area * winding) / 512u, state, ctx);
        const int32_t vxs[3] = {x0, x1, x2}, vys[3] = {y0, y1, y2};
        const uint32_t S = m_sampleMode ? m_scale.load(std::memory_order_relaxed) : 1u;
        const uint64_t covered = gsCoveredSamples(vxs, vys, ctx.scissor, S);
        g_hw.draw(false, key, static_cast<uint64_t>(area * winding) / 512u, covered,
                  std::max({v0.a, v1.a, v2.a}), state, ctx, fbFirst, fbLast, zFirst, zLast, state.prim.tme, texFirst, texLast);
        int bu0 = 0, bv0 = 0, bu1 = 0, bv1 = 0;
        if (state.prim.tme)
            GsHwB::uvBox(state, {&v0, &v1, &v2}, bu0, bv0, bu1, bv1);
        g_hwb.draw(false, true, covered, static_cast<uint64_t>(area * winding) / 512u, state, minX, minY, maxX, maxY,
                   state.prim.tme, bu0, bv0, bu1, bv1);
    }
    m_batchEstimatedIndices += tileSpan;
    m_batchFrameKey = frameKey;
    mergeMasks(m_batchWritePages, fbPages);
    mergeMasks(m_batchOwnWritePages, fbPages);
    if (noPass1x || hdActiveUnlocked())
        addBatchBoxUnlocked(m_batchFbBox, ctx.frame.psm, fbpBlock, fbw, binX0, binY0, maxX, maxY);
    setPageRange(m_batchPlanePages, fbFirst, fbLast);
    if (!ctx.zbuf.zmask || ((ctx.test >> 17u) & 3u) >= 2u)
        setPageRange(m_batchPlanePages, zFirst, zLast);
    if (!ctx.zbuf.zmask)
    {
        mergeMasks(m_batchWritePages, zPages);
        mergeMasks(m_batchOwnWritePages, zPages);
        if (noPass1x || hdActiveUnlocked())
            addBatchBoxUnlocked(m_batchZBox, ctx.zbuf.psm, zbpBlock, fbw, binX0, binY0, maxX, maxY);
    }
    else if (((ctx.test >> 17u) & 3u) >= 2u)
    {
        mergeMasks(m_batchReadPages, zPages);
        mergeMasks(m_batchZReadPages, zPages);
    }
    if (m_scale.load(std::memory_order_relaxed) > 1u)
    {
        noteScaledTargetUnlocked(fbFirst, fbLast, (ctx.frame.psm & 0x3Fu) | ((fbw & 0x3Fu) << 6u));
        if (!ctx.zbuf.zmask)
            noteScaledTargetUnlocked(zFirst, zLast, (ctx.zbuf.psm & 0x3Fu) | ((fbw & 0x3Fu) << 6u) | (1u << 12u));
    }
    if (state.prim.tme)
    {
        setPageRange(m_batchReadPages, texFirst, texLast);
        if (isIndexedPsm(ctx.tex0.psm))
            m_batchReadsClut = true;
    }
    if (fadeUiDraws)
    {
        bool uiUsesVram = false;
        uint32_t uiT0 = 0u, uiT1 = 0u, uiFadeSlot = 0u, uiTriSubRect = 0u, uiTriSubDim = 0u;
        const int uiFadeKey = hwBeginUiDrawUnlocked(state, true, maxX, maxY, 0u, 0u, 0u, 0u,
                                                    uiUsesVram, uiT0, uiT1, uiFadeSlot, &triUv, &uiTriSubRect, &uiTriSubDim);
        if (uiFadeKey >= 0 && m_triangleCount < kMaxTriangles && m_hwEntryCount < kMaxSprites + kMaxTriangles)
        {
            applyTriSubRect(uiFadeSlot, uiTriSubRect, uiTriSubDim, d);
            const uint32_t uiFadeTriGpu = m_triangleCount++;
            static_cast<GpuTriangleDraw *>(m_cur.triangleBuf.mapped)[uiFadeTriGpu] = d;
            hwEmitUiDrawUnlocked(uiFadeTriGpu | 0x80000000u, uiFadeKey, uiFadeSlot, state, binX0, binY0, maxX, maxY,
                                 HwShape{{x0, x1, x2, 0}, {y0, y1, y2, 0}, 3},
                                 uiUsesVram, uiT0, uiT1);
        }
    }
}

bool GSVulkanBackend::ClearFramebuffer(const GSContext &context, uint32_t rgba)
{
    std::lock_guard<std::mutex> lock(m_mutex);
    ps2x::prof::Scope profLock(ps2x::prof::PhaseGsLocked);
    if (!m_vram || context.frame.fbw == 0u || !isPresentablePsm(context.frame.psm))
        return false;

    GSPrimitiveBatch batch{};
    batch.vertexCount = 2u;
    batch.state.context = context;
    batch.state.context.xyoffset = {0u, 0u};
    batch.state.context.test = (1ull << 17u);
    batch.state.context.zbuf.zmask = true;
    batch.state.prim.type = GS_PRIM_SPRITE;
    const uint32_t x0 = context.scissor.x0;
    const uint32_t x1 = std::max<uint32_t>(x0, context.scissor.x1);
    const uint32_t y0 = context.scissor.y0;
    const uint32_t y1 = std::max<uint32_t>(y0, context.scissor.y1);
    batch.vertices[0].x = static_cast<float>(x0);
    batch.vertices[0].y = static_cast<float>(y0);
    batch.vertices[1].x = static_cast<float>(x1 + 1u);
    batch.vertices[1].y = static_cast<float>(y1 + 1u);
    batch.vertices[1].r = static_cast<uint8_t>(rgba);
    batch.vertices[1].g = static_cast<uint8_t>(rgba >> 8u);
    batch.vertices[1].b = static_cast<uint8_t>(rgba >> 16u);
    batch.vertices[1].a = static_cast<uint8_t>(rgba >> 24u);
    g_hw.clears += g_stats.on;
    captureEventUnlocked('B', &batch, static_cast<uint32_t>(sizeof(batch)));
    const uint32_t fbpBlock = GSInternal::framePageBaseToBlock(context.frame.fbp);
    std::erase_if(m_hdrLights, [&](const PendingHdrLight &l) { return l.fbpBlock == fbpBlock; });
    if (const int uidx = uiTargetForFbpUnlocked(fbpBlock, false); uidx >= 0)
    {
        if (m_batchHw == 2 && m_activeUiTarget == uidx)
        {
            statClose(kCloseHw);
            closeTileBatchUnlocked();
        }
        UiTarget &ut = m_uiTargets[uidx];
        ut.hasDraws = false;
        ut.sceneHasDraws = true;
        ut.needsClear = true;
        ut.presented = false;
        ut.valid = false;
        ut.uiOnlyPresents = 0u;
    }
    recordSpriteUnlocked(batch);
    return true;
}

void GSVulkanBackend::Flush()
{
    std::lock_guard<std::mutex> lock(m_mutex);
    ps2x::prof::Scope profLock(ps2x::prof::PhaseGsLocked);
    if (!m_cmds.empty() || !m_batchDraws.empty() || m_batchHw == 2 || !m_deferredUploads.empty() ||
        m_activeTransferContiguous || m_cpuVramDirtyForGpu)
    {
        statClose(kCloseFlush);
        submitPendingUnlocked(false, false);
    }
}

void GSVulkanBackend::TextureFlush()
{
    // Authoritative VRAM + exact page barriers keep textures coherent without extra flushes.
}

void GSVulkanBackend::Sync(GSSyncReason reason)
{
    std::lock_guard<std::mutex> lock(m_mutex);
    ps2x::prof::Scope profLock(ps2x::prof::PhaseGsLocked);
    if (reason == GSSyncReason::DebugReadback || reason == GSSyncReason::Reset)
        submitPendingUnlocked(false, true);
    else if (!m_cmds.empty() || !m_batchDraws.empty() || m_batchHw == 2 || !m_deferredUploads.empty() || m_activeTransferContiguous || m_cpuVramDirtyForGpu)
    {
        statClose(kCloseSync);
        submitPendingUnlocked(false, false);
    }
}

PresentationFrame GSVulkanBackend::Present(const GSPresentationRequest &request)
{
    ps2gs_internal::drainAsyncForBackend(this);
    return presentImpl(request, nullptr);
}

bool GSVulkanBackend::PresentGpu(const GSPresentationRequest &request, GSGpuFrame &out)
{
    ps2gs_internal::drainAsyncForBackend(this);
    presentImpl(request, &out);
    return true;
}

PresentationFrame GSVulkanBackend::PresentWithCommit(const GSPresentationRequest &request,
                                                     CommitCallback onCommitted, void *commitCtx)
{
    ps2gs_internal::drainAsyncForBackend(this);
    return presentImpl(request, nullptr, onCommitted, commitCtx);
}

bool GSVulkanBackend::PresentGpuWithCommit(const GSPresentationRequest &request, GSGpuFrame &out,
                                          CommitCallback onCommitted, void *commitCtx)
{
    ps2gs_internal::drainAsyncForBackend(this);
    presentImpl(request, &out, onCommitted, commitCtx);
    return true;
}

const GSHostGpuContext *GSVulkanBackend::HostGpuContext() const
{
    return m_device ? &m_hostContext : nullptr;
}

// Movies and frames past the device's image or storage-buffer limit present at 1x.
uint32_t GSVulkanBackend::presentScaleUnlocked(const GSPresentationRequest &request, uint32_t width, uint32_t height) const
{
    const uint32_t scale = m_scale.load(std::memory_order_relaxed);
    if (scale > 1u && (request.movie || !m_presentScaledPipeline ||
                       width * scale > m_maxImageDim2D || height * scale > m_maxImageDim2D ||
                       uint64_t(width * scale) * (height * scale) * 4u + 32u * sizeof(uint32_t) > m_maxStorageBufferRange))
        return 1u;
    return scale;
}

PresentationFrame GSVulkanBackend::presentCpuFallbackUnlocked(const GSPresentationRequest &request, GSGpuFrame *gpuOut,
                                                             const FallbackView *view)
{
    PresentationFrame frame;
    if (view)
    {
        thread_local GSCpuBackend heldBackend;
        heldBackend.Initialize(view->vram, kVramBytes);
        frame = heldBackend.PresentFromLocalMemory(request);
    }
    else
    {
        if (m_hwRaster && m_sampleMode)
        {
            PageMask all;
            all.fill(~0ull);
            hwFlushImagesUnlocked(all, true); // ensure m_scalePool reflects target images before CPU fallback reads it
        }
        syncGpuToCpuUnlocked();
        frame = m_cpuFallback.Present(request);
    }
    // At S > 1 the output keeps its S x size from one field to the next: each 1x pixel becomes an SxS block (mode A),
    // or subsample k of each pixel is the same CPU present over the VRAM as subsample k sees it (mode B).
    const uint32_t scale = presentScaleUnlocked(request, frame.width, frame.height);
    if (!frame)
        return frame;
    const uint32_t bigW = frame.width * scale;
    const size_t bigBytes = frame.pixels.size() * scale * scale;
    auto expandInto = [&](uint8_t *out)
    {
        if (scale == 1u)
        {
            std::memcpy(out, frame.pixels.data(), frame.pixels.size());
            return;
        }
        if (m_sampleMode && presentSamplesUnlocked(request, frame, scale, reinterpret_cast<uint32_t *>(out), view))
            return;
        for (uint32_t y = 0u; y < frame.height; ++y)
        {
            const uint32_t *src = reinterpret_cast<const uint32_t *>(frame.pixels.data()) + static_cast<size_t>(y) * frame.width;
            uint32_t *row = reinterpret_cast<uint32_t *>(out) + static_cast<size_t>(y) * scale * bigW;
            for (uint32_t x = 0u; x < frame.width; ++x)
                std::fill_n(row + static_cast<size_t>(x) * scale, scale, src[x]);
            for (uint32_t k = 1u; k < scale; ++k)
                std::memcpy(row + static_cast<size_t>(k) * bigW, row, static_cast<size_t>(bigW) * 4u);
        }
    };
    // Stage the CPU-composed field (packed) where the GPU present leaves its output so the host draws both alike.
    // PresentGpu ignores the returned pixels, so the expansion goes straight into the mapped output.
    if (gpuOut)
    {
        if (!ensurePresentOutUnlocked(bigBytes))
            return frame;
        expandInto(static_cast<uint8_t *>(m_presentOut.mapped));
        gpuOut->buffer = handleBits(m_presentOut.buffer);
        gpuOut->image = 0u;
        gpuOut->mapped = static_cast<const uint8_t *>(m_presentOut.mapped);
        gpuOut->rowPixels = bigW;
        gpuOut->width = bigW;
        gpuOut->height = frame.height * scale;
        gpuOut->displayFbp = frame.displayFbp;
        gpuOut->sourceFbp = frame.sourceFbp;
        gpuOut->usedPreferred = frame.usedPreferred;
        gpuOut->movie = request.movie;
        gpuOut->smode2 = request.smode2;
        gpuOut->vsyncTick = request.vsyncTick;
        gpuOut->nativeWidth = frame.width;
        gpuOut->nativeHeight = frame.height;
        gpuOut->scale = scale;
        gpuOut->fieldMode = ((request.smode2 & 0x1ull) != 0ull) && (((request.smode2 >> 1u) & 0x1ull) == 0ull);
        gpuOut->oddField = (request.vsyncTick & 1ull) != 0ull;
        const uint32_t fbBlock = frame.usedPreferred
                                     ? frame.sourceFbp
                                     : GSInternal::framePageBaseToBlock(frame.sourceFbp);
        if (view)
        {
            std::lock_guard<std::mutex> lk(m_mutex);
            m_sceneZTarget = request.movie ? SceneZTarget{} : resolveFbpZTargetBlockUnlocked(fbBlock, true);
            const SceneFogState fog = request.movie ? SceneFogState{} : resolveFbpFogBlockUnlocked(fbBlock, true);
            gpuOut->fogR = fog.r;
            gpuOut->fogG = fog.g;
            gpuOut->fogB = fog.b;
            gpuOut->fogEnabled = fog.enabled;
        }
        else
        {
            m_sceneZTarget = request.movie ? SceneZTarget{} : resolveFbpZTargetBlockUnlocked(fbBlock, true);
            const SceneFogState fog = request.movie ? SceneFogState{} : resolveFbpFogBlockUnlocked(fbBlock, true);
            gpuOut->fogR = fog.r;
            gpuOut->fogG = fog.g;
            gpuOut->fogB = fog.b;
            gpuOut->fogEnabled = fog.enabled;
        }
        gpuOut->depthBuffer = 0u;
        gpuOut->depthWidth = 0u;
        gpuOut->depthHeight = 0u;
        gpuOut->depthZpsm = 0u;
        gpuOut->depthValid = false;
        gpuOut->depthReverseZ = false;
        gpuOut->bgSceneKey = 0u;
        return frame;
    }
    if (scale > 1u)
    {
        std::vector<uint8_t> big(bigBytes);
        expandInto(big.data());
        frame.pixels.swap(big);
        frame.width = bigW;
        frame.height *= scale;
    }
    return frame;
}

// Mode B CPU fallback present: the scaled planes are read back, and each subsample k composes the field with the CPU
// present over the 1x VRAM whose planed pages hold their subsample k. False leaves the output to the 1x expansion.
// shortcut: S*S CPU presents plus a readback of the whole pool per field (tens of ms at 6x and 8x), and the host copy
// (up to the pool size, ~176 MB at 8x) stays until the scale changes; upgrade to a GPU present of the CPU's chosen
// sources if the fallback turns up outside scene changes.
bool GSVulkanBackend::presentSamplesUnlocked(const GSPresentationRequest &request, const PresentationFrame &frame,
                                         uint32_t scale, uint32_t *out, const FallbackView *held)
{
    const uint32_t n = scale * scale;
    const uint64_t slotBytes = static_cast<uint64_t>(kPageBytes) * n;
    // held: the pool is already in m_scaleCpuCopy (presentHeldFallbackUnlocked).
    const uint32_t slots = held ? held->slots : std::min(m_scaleSlotsUsed, m_scalePoolSlots);
    if (slots == 0u || (!held && !m_scalePool.buffer) || (held && !held->pages))
        return false;
    if (!held)
    {
        if (!ensureHostBuffer(m_scaleCpuCopy, slotBytes * slots, ps2vk::VK_BUFFER_USAGE_TRANSFER_DST_BIT, true))
            return false;
        submitBufferCopyUnlocked(m_scalePool.buffer, m_scaleCpuCopy.buffer, slotBytes * slots);
    }
    const uint8_t *pool = static_cast<const uint8_t *>(m_scaleCpuCopy.mapped);
    const ScalePage *pages = held ? held->pages : m_scalePages.data();
    const uint8_t *vram = held ? held->vram : m_vram;
    thread_local std::vector<uint8_t> view;
    thread_local GSCpuBackend viewBackend;
    view.assign(vram, vram + kVramBytes);
    viewBackend.Initialize(view.data(), static_cast<uint32_t>(view.size()));
    const uint32_t w = frame.width, h = frame.height;
    for (uint32_t k = 0u; k < n; ++k)
    {
        for (uint32_t page = 0u; page < kScalePageCount; ++page)
        {
            const ScalePage &sp = pages[page];
            if (sp.valid && sp.slot < slots)
                std::memcpy(view.data() + static_cast<size_t>(page) * kPageBytes,
                            pool + (static_cast<size_t>(sp.slot) * n + k) * kPageBytes, kPageBytes);
        }
        const PresentationFrame fk = viewBackend.PresentFromLocalMemory(request);
        if (fk.width != w || fk.height != h || fk.pixels.size() != frame.pixels.size())
            return false;
        const uint32_t *src = reinterpret_cast<const uint32_t *>(fk.pixels.data());
        const uint32_t si = k % scale, sj = k / scale;
        for (uint32_t y = 0u; y < h; ++y)
        {
            uint32_t *row = out + (static_cast<size_t>(y) * scale + sj) * w * scale + si;
            for (uint32_t x = 0u; x < w; ++x)
                row[static_cast<size_t>(x) * scale] = src[static_cast<size_t>(y) * w + x];
        }
    }
    return true;
}

// The black-output fallback of a present that held the EE's submissions (m_presentHold): first reads back only the
// 4 MiB 1x VRAM to check if any alternate context frame is non-black; skips the full pool copy and S*S CPU presents
// on genuinely black frames, and releases m_presentHold + m_mutex before running the CPU present.
bool GSVulkanBackend::presentHeldFallbackUnlocked(std::unique_lock<std::mutex> &lock, const GSPresentationRequest &request,
                                                  GSGpuFrame *gpuOut, uint32_t scale, bool forceFallback,
                                                  PresentationFrame &out)
{
    auto releaseHold = [&]()
    {
        if (m_presentHold)
        {
            m_presentHold = false;
            lock.unlock();
            m_presentHoldCv.notify_all();
        }
    };
    auto submitAndWait = [&]() -> bool
    {
        ps2vk::VkMemoryBarrier toHost{};
        toHost.sType = ps2vk::VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        toHost.srcAccessMask = ps2vk::VK_ACCESS_TRANSFER_WRITE_BIT;
        toHost.dstAccessMask = ps2vk::VK_ACCESS_HOST_READ_BIT;
        m_vk.vkCmdPipelineBarrier(m_presentCmdBuf, ps2vk::VK_PIPELINE_STAGE_TRANSFER_BIT, ps2vk::VK_PIPELINE_STAGE_HOST_BIT,
                                  0u, 1u, &toHost, 0u, nullptr, 0u, nullptr);
        ps2vk::VkSubmitInfo submitInfo{};
        submitInfo.sType = ps2vk::VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submitInfo.commandBufferCount = 1u;
        submitInfo.pCommandBuffers = &m_presentCmdBuf;
        if (m_vk.vkEndCommandBuffer(m_presentCmdBuf) != ps2vk::VK_SUCCESS ||
            m_vk.vkQueueSubmit(m_queue, 1u, &submitInfo, m_presentFence) != ps2vk::VK_SUCCESS ||
            m_vk.vkWaitForFences(m_device, 1u, &m_presentFence, ps2vk::VK_TRUE, UINT64_MAX) != ps2vk::VK_SUCCESS)
            return false;
        m_vk.vkResetFences(m_device, 1u, &m_presentFence);
        return true;
    };

    const uint32_t renderScale = std::clamp(m_scale.load(std::memory_order_relaxed), 1u, 8u);
    const uint64_t reduceSlotBytes = static_cast<uint64_t>(kPageBytes) * renderScale * renderScale;
    const uint32_t reduceSlots =
        (noPass1xUnlocked() && renderScale > 1u && m_sampleMode) ? std::min(m_fallbackSlots, m_scalePoolSlots) : 0u;
    const uint64_t slotBytes = static_cast<uint64_t>(kPageBytes) * scale * scale;
    const uint32_t slots = scale > 1u && m_sampleMode ? std::min(m_fallbackSlots, m_scalePoolSlots) : 0u;

    // Step 1: copy only 1x VRAM (4 MiB) and test whether any alternate context frame is non-black.
    if (!beginCmdUnlocked(m_presentCmdBuf))
    {
        releaseHold();
        return false;
    }
    if (noPass1xUnlocked())
    {
        // Under noPass1x, reduce any plane-only dirty 1x pages first (subsample 0 -> m_vramGpu), then raster targets.
        if (reduceSlots != 0u && m_scalePool.buffer)
        {
            std::vector<ps2vk::VkBufferCopy> planeCopies;
            for (uint32_t w = 0u; w < m_fallbackDirty1x.size(); ++w)
                for (uint64_t bits = m_fallbackDirty1x[w]; bits; bits &= bits - 1ull)
                {
                    const uint32_t page = w * 64u + static_cast<uint32_t>(std::countr_zero(bits));
                    const ScalePage &sp = m_fallbackPages[page];
                    if (sp.valid && sp.slot < reduceSlots)
                        planeCopies.push_back({static_cast<ps2vk::VkDeviceSize>(sp.slot) * reduceSlotBytes,
                                               static_cast<ps2vk::VkDeviceSize>(page) * kPageBytes, kPageBytes});
                }
            if (!planeCopies.empty())
            {
                m_vk.vkCmdCopyBuffer(m_presentCmdBuf, m_scalePool.buffer, m_vramGpu.buffer,
                                     static_cast<uint32_t>(planeCopies.size()), planeCopies.data());
                ps2vk::VkMemoryBarrier mb{};
                mb.sType = ps2vk::VK_STRUCTURE_TYPE_MEMORY_BARRIER;
                mb.srcAccessMask = ps2vk::VK_ACCESS_TRANSFER_WRITE_BIT;
                mb.dstAccessMask = ps2vk::VK_ACCESS_TRANSFER_READ_BIT | ps2vk::VK_ACCESS_SHADER_WRITE_BIT;
                m_vk.vkCmdPipelineBarrier(m_presentCmdBuf, ps2vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
                                          ps2vk::VK_PIPELINE_STAGE_TRANSFER_BIT | ps2vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                          0u, 1u, &mb, 0u, nullptr, 0u, nullptr);
            }
        }
        if (m_hwRaster && !m_fallbackSyncs.empty())
        {
            std::vector<gshw::Sync> sync1x = m_fallbackSyncs;
            for (gshw::Sync &s : sync1x)
                s.flags |= gshw::kSync1x;
            const gshw::Buffers bufs{
                reinterpret_cast<uint64_t>(m_vramGpu.buffer), reinterpret_cast<uint64_t>(m_clutGpu.buffer),
                reinterpret_cast<uint64_t>(m_cur.uploadStaging.buffer), reinterpret_cast<uint64_t>(m_cur.spriteBuf.buffer),
                reinterpret_cast<uint64_t>(m_cur.triangleBuf.buffer), reinterpret_cast<uint64_t>(m_cur.hwEntryBuf.buffer),
                reinterpret_cast<uint64_t>(m_cur.hwSlotBuf.buffer), reinterpret_cast<uint64_t>(m_cur.hwDecodeBuf.buffer),
                reinterpret_cast<uint64_t>(m_scaleTable.buffer), reinterpret_cast<uint64_t>(m_scalePool.buffer)};
            m_hwRaster->store(m_presentCmdBuf, bufs, sync1x.data(), 0u, static_cast<uint32_t>(sync1x.size()));
        }
    }
    const ps2vk::VkBufferCopy vramCopy{0u, 0u, kVramBytes};
    m_vk.vkCmdCopyBuffer(m_presentCmdBuf, m_vramGpu.buffer, m_fallbackVram.buffer, 1u, &vramCopy);
    if (!submitAndWait())
    {
        releaseHold();
        return false;
    }
    if (!forceFallback)
    {
        thread_local GSCpuBackend checkBackend;
        checkBackend.Initialize(static_cast<uint8_t *>(m_fallbackVram.mapped), kVramBytes);
        const PresentationFrame check1x = checkBackend.PresentFromLocalMemory(request);
        bool checkNonBlack = false;
        if (check1x && check1x.pixels.size() >= 4u)
        {
            const uint32_t *px = reinterpret_cast<const uint32_t *>(check1x.pixels.data());
            const size_t count = check1x.pixels.size() / 4u;
            for (size_t i = 0u; i < count; ++i)
                if ((px[i] & 0x00FFFFFFu) != 0u)
                {
                    checkNonBlack = true;
                    break;
                }
        }
        if (!checkNonBlack)
        {
            releaseHold();
            return false; // genuinely black screen: keep GPU's black output without copying m_scalePool
        }
    }

    // Step 2: an alternate frame was found (or forced by test); copy the scaled pool if needed, then release the hold.
    const bool pool = slots != 0u && m_scalePool.buffer &&
                      ensureHostBuffer(m_scaleCpuCopy, slotBytes * slots, ps2vk::VK_BUFFER_USAGE_TRANSFER_DST_BIT, true);
    if (pool)
    {
        if (!beginCmdUnlocked(m_presentCmdBuf))
        {
            releaseHold();
            return false;
        }
        if (m_hwRaster && !m_fallbackSyncs.empty())
        {
            const gshw::Buffers bufs{
                reinterpret_cast<uint64_t>(m_vramGpu.buffer), reinterpret_cast<uint64_t>(m_clutGpu.buffer),
                reinterpret_cast<uint64_t>(m_cur.uploadStaging.buffer), reinterpret_cast<uint64_t>(m_cur.spriteBuf.buffer),
                reinterpret_cast<uint64_t>(m_cur.triangleBuf.buffer), reinterpret_cast<uint64_t>(m_cur.hwEntryBuf.buffer),
                reinterpret_cast<uint64_t>(m_cur.hwSlotBuf.buffer), reinterpret_cast<uint64_t>(m_cur.hwDecodeBuf.buffer),
                reinterpret_cast<uint64_t>(m_scaleTable.buffer), reinterpret_cast<uint64_t>(m_scalePool.buffer)};
            m_hwRaster->store(m_presentCmdBuf, bufs, m_fallbackSyncs.data(), 0u, static_cast<uint32_t>(m_fallbackSyncs.size()));
        }
        const ps2vk::VkBufferCopy poolCopy{0u, 0u, slotBytes * slots};
        m_vk.vkCmdCopyBuffer(m_presentCmdBuf, m_scalePool.buffer, m_scaleCpuCopy.buffer, 1u, &poolCopy);
        if (!submitAndWait())
        {
            releaseHold();
            return false;
        }
    }
    // Release m_presentHold and m_mutex before the CPU present reads the private copy buffers (guarded by m_presentMutex).
    releaseHold();
    const FallbackView view{static_cast<uint8_t *>(m_fallbackVram.mapped), pool ? m_fallbackPages.data() : nullptr, slots};
    out = presentCpuFallbackUnlocked(request, gpuOut, &view);
    return true;
}

PresentationFrame GSVulkanBackend::presentImpl(const GSPresentationRequest &request, GSGpuFrame *gpuOut,
                                                 CommitCallback onCommitted, void *commitCtx)
{
    if (gpuOut)
        *gpuOut = GSGpuFrame{};
    PresentationFrame result{};
    const bool enableCrt1 = (request.pmode & 0x1ull) != 0ull;
    const bool enableCrt2 = (request.pmode & 0x2ull) != 0ull;
    const GSFrameReg displayFrame1 = decodeDisplayFrame(request.dispfb1);
    const GSFrameReg displayFrame2 = decodeDisplayFrame(request.dispfb2);
    uint32_t width1 = 0u, height1 = 0u, width2 = 0u, height2 = 0u;
    decodeDisplaySize(request.display1, width1, height1);
    decodeDisplaySize(request.display2, width2, height2);
    const bool valid1 = enableCrt1 && hasDisplaySetup(request.display1, displayFrame1);
    const bool valid2 = enableCrt2 && hasDisplaySetup(request.display2, displayFrame2);
    if (!valid1 && !valid2)
        return result;

    const bool interlaced = (request.smode2 & 0x1ull) != 0ull;
    const bool frameMode = ((request.smode2 >> 1u) & 0x1ull) != 0ull;
    const bool fieldMode = interlaced && !frameMode;
    const bool oddField = (request.vsyncTick & 1ull) != 0ull;

    const auto decodeOrigin = [](uint64_t dispfb64, uint32_t &ox, uint32_t &oy)
    {
        ox = static_cast<uint32_t>((dispfb64 >> 32u) & 0x7FFu);
        oy = static_cast<uint32_t>((dispfb64 >> 43u) & 0x7FFu);
    };

    PresentPush push{};
    push.pmode = static_cast<uint32_t>(request.pmode & 0xFFFFu);
    push.background = static_cast<uint32_t>(request.bgcolor & 0x00FFFFFFu) |
                      (static_cast<uint32_t>((request.pmode >> 8u) & 0xFFu) << 24u);
    push.field = fieldMode ? 1u : 0u;
    push.parity = oddField ? 1u : 0u;

    bool fallbackToCpu = false;
    bool usedPreferred = false;
    uint32_t displayFbp = 0u;
    uint32_t sourceFbp = 0u;

    if (valid1 && valid2)
    {
        if (!isPresentablePsm(displayFrame1.psm) || !isPresentablePsm(displayFrame2.psm) ||
            displayFrame1.fbp == 0u || displayFrame2.fbp == 0u)
        {
            fallbackToCpu = true;
        }
        else
        {
            uint32_t ox1 = 0u, oy1 = 0u, ox2 = 0u, oy2 = 0u;
            decodeOrigin(request.dispfb1, ox1, oy1);
            decodeOrigin(request.dispfb2, ox2, oy2);
            push.crt1 = {width1, height1, GSInternal::framePageBaseToBlock(displayFrame1.fbp),
                         displayFrame1.fbw, ox1, oy1, displayFrame1.psm};
            push.crt2 = {width2, height2, GSInternal::framePageBaseToBlock(displayFrame2.fbp),
                         displayFrame2.fbw, ox2, oy2, displayFrame2.psm};
            result.width = std::max(width1, width2);
            result.height = std::max(height1, height2);
            displayFbp = displayFrame1.fbp;
            sourceFbp = displayFrame1.fbp;
        }
    }
    else
    {
        const GSFrameReg &df = valid1 ? displayFrame1 : displayFrame2;
        const uint64_t dispfb64 = valid1 ? request.dispfb1 : request.dispfb2;
        const uint32_t w = valid1 ? width1 : width2;
        const uint32_t h = valid1 ? height1 : height2;
        GSFrameReg selected = df;
        uint32_t ox = 0u, oy = 0u;
        decodeOrigin(dispfb64, ox, oy);
        uint32_t baseBlock = GSInternal::framePageBaseToBlock(df.fbp);

        if (request.hasPreferredSource && request.preferredDestFbp == df.fbp &&
            (request.preferredSource.fbw != 0u || request.preferredSource.fbp != df.fbp) &&
            isPresentablePsm(request.preferredSource.psm))
        {
            selected = request.preferredSource;
            baseBlock = selected.fbp;
            ox = 0u;
            oy = 0u;
            usedPreferred = true;
        }
        else if (!isPresentablePsm(df.psm))
        {
            fallbackToCpu = true;
        }

        if (!fallbackToCpu)
        {
            push.crt1 = {w, h, baseBlock, selected.fbw, ox, oy, selected.psm};
            result.width = w;
            result.height = h;
            displayFbp = df.fbp;
            sourceFbp = selected.fbp;
        }
    }

    // The UI thread holds only m_presentMutex while the GPU runs the present dispatch, so the EE can
    // keep recording into m_cur meanwhile.
    std::lock_guard<std::mutex> presentLock(m_presentMutex);
    std::unique_lock<std::mutex> lock(m_mutex);
    ps2x::prof::Scope profLock(ps2x::prof::PhaseGsLocked);
    if (!m_vram)
    {
        result.pixels.clear();
        return result;
    }

    if (valid1 && isPresentablePsm(displayFrame1.psm))
        recordDisplayFbpUnlocked(GSInternal::framePageBaseToBlock(displayFrame1.fbp));
    if (valid2 && isPresentablePsm(displayFrame2.psm))
        recordDisplayFbpUnlocked(GSInternal::framePageBaseToBlock(displayFrame2.fbp));

    if (fallbackToCpu)
    {
        m_hdrLights.clear();
        m_redrawDraws.clear();
        m_redrawUnsupported = false;
        return presentCpuFallbackUnlocked(request, gpuOut);
    }

    const uint32_t presentWidth = std::clamp(result.width, 1u, kMaxDisplayWidth);
    const uint32_t presentHeight = std::clamp(result.height, 1u, kMaxDisplayHeight);
    if (!request.movie)
    {
        m_lastPresentW = presentWidth;
        m_lastPresentH = presentHeight;
        m_lastPresentOx = push.crt1.originX;
        m_lastPresentOy = push.crt1.originY;
        m_lastPresentField = push.field;
        m_lastPresentParity = push.parity;
    }
    const uint32_t scale = presentScaleUnlocked(request, presentWidth, presentHeight);
    // PS2X_GS_SCALE_CHECK=1 (tests): each scaled present also runs the 1x pass, and every SxS block must equal its 1x
    // pixel (mode A) or have its subsample 0 equal it (mode B). Mode B also counts presents with sub-pixel detail.
    static const bool scaleCheckEnv = []
    {
        const char *v = std::getenv("PS2X_GS_SCALE_CHECK");
        return v && *v == '1';
    }();
    const bool scaleCheck = scaleCheckEnv && scale > 1u;
    PageMask displayPages{}, circuitPages[2]{};
    auto markCircuitPages = [&](const PresentCircuitPush &c, PageMask &mine)
    {
        if (c.width == 0u || c.height == 0u)
            return;
        uint32_t p0 = 0u, p1 = 0u;
        const uint32_t bw = c.pitch != 0u ? c.pitch : 10u;
        computePsmPageRange(c.psm, c.baseBlock, bw, c.originX, c.originY,
                            c.originX + c.width - 1u, c.originY + c.height - 1u, p0, p1);
        setPageRange(mine, p0, p1);
        setPageRange(displayPages, p0, p1);
        if (g_stats.on)
            g_hw.read(4, p0, p1);
    };
    markCircuitPages(push.crt1, circuitPages[0]);
    markCircuitPages(push.crt2, circuitPages[1]);
    // C hybrid: what the target images drew over the display goes back to the planes the scaled present reads, but for
    // the pages a circuit reads straight from its buffer's color image (ficha gpu-modo-c passo 4).
    PageMask storePages = displayPages;
    m_presentImageSlot[0] = m_presentImageSlot[1] = -1;
    const bool kPresentImage = usePresentImage();
    // Fallback only checks request.contextFrames entries that differ from the active single-CRT display frame
    // (matches GSCpuBackend::PresentFromLocalMemory).
    const GSFrameReg &activeDf = valid1 ? displayFrame1 : displayFrame2;
    bool hasAltCandidate = false;
    bool allCandPresentable = true;
    if (!usedPreferred && displayFbp == 0u && !(valid1 && valid2))
    {
        for (const GSFrameReg &c : request.contextFrames)
        {
            if (c.fbp == activeDf.fbp && c.fbw == activeDf.fbw && c.psm == activeDf.psm)
                continue;
            hasAltCandidate = true;
            if (!isPresentablePsm(c.psm))
                allCandPresentable = false;
        }
    }
    const bool mayFallback = hasAltCandidate;
    // PS2X_GS_FALLBACK_CHECK=old|new (tests): every possible fallback is taken, by the old path (m_mutex kept through
    // the fence) or the held one; the two runs must hash alike.
    static const int fallbackCheck = []
    {
        const char *v = std::getenv("PS2X_GS_FALLBACK_CHECK");
        return !v ? 0 : std::strcmp(v, "old") == 0 ? 1 : std::strcmp(v, "new") == 0 ? 2 : 0;
    }();
    const bool holdable = mayFallback && fallbackCheck != 1 &&
                          ensureHostBuffer(m_fallbackVram, kVramBytes, ps2vk::VK_BUFFER_USAGE_TRANSFER_DST_BIT, true);
    const bool useGpuBlackCheck = scale > 1u && !scaleCheck && fallbackCheck == 0;
    const bool also1x = scaleCheck || (mayFallback && !useGpuBlackCheck);
    auto cleanImagePages = [](const HwTarget &t, const PageMask &want)
    {
        PageMask out{};
        for (uint32_t w = 0u; w < out.size(); ++w)
        {
            uint64_t m = t.fresh[w] & want[w];
            for (uint64_t bits = m; bits; bits &= bits - 1ull)
            {
                const uint32_t page = w * 64u + static_cast<uint32_t>(std::countr_zero(bits));
                if (t.staleBlocks[page] != 0u)
                    m &= ~(1ull << (page & 63u));
            }
            out[w] = m;
        }
        return out;
    };
    const bool useImagePresent = kPresentImage && !(mayFallback && !holdable) && scale > 1u && m_hwRaster && presentImagePipelineUnlocked();
    // The old fallback (no hold) reads the planes as they are: such a present stores its pages as before.
    if (useImagePresent)
    {
        if ((!m_batchDraws.empty() || m_hwSplit) && masksOverlap(m_batchWritePages, displayPages))
            closeTileBatchUnlocked(); // raster: its pages turn fresh in the image; compute: they stop being fresh
        // Uploads still held (a transfer in progress, deferred ones) drop the image pages they write only once queued.
        flushPartialContiguousTransferUnlocked();
        for (const DeferredUpload &u : m_deferredUploads)
            if (maskOverlapsRange(displayPages, u.firstPage, u.lastPage))
            {
                materializeDeferredUploadsUnlocked(0u, 511u, true);
                break;
            }
        uint32_t *bits = static_cast<uint32_t *>(m_presentImagePages.mapped);
        const PresentCircuitPush *circuits[2] = {&push.crt1, &push.crt2};
        PageMask fromImage[2]{};
        for (int ci = 0; ci < 2; ++ci)
        {
            const PresentCircuitPush &c = *circuits[ci];
            const uint32_t bw = c.pitch != 0u ? c.pitch : 10u;
            for (int i = 0; i < gshw::kTargets && c.width && (c.psm == GS_PSM_CT32 || c.psm == GS_PSM_CT24); ++i)
            {
                const HwTarget &t = m_hwTargets[i];
                // The image holds the buffer the circuit reads (a CT24 circuit may read a CT32 image: its A is not shown).
                if (!t.used || t.bp != c.baseBlock || t.fbw != bw || !(t.psm == c.psm || t.psm == GS_PSM_CT32) ||
                    !m_hwRaster->colorSet(i))
                    continue;
                fromImage[ci] = cleanImagePages(t, circuitPages[ci]);
                m_presentImageSlot[ci] = i;
                break;
            }
            for (size_t w = 0; w < fromImage[ci].size(); ++w)
            {
                bits[ci * 16 + 2 * w] = static_cast<uint32_t>(fromImage[ci][w]);
                bits[ci * 16 + 2 * w + 1] = static_cast<uint32_t>(fromImage[ci][w] >> 32u);
            }
        }
        for (size_t w = 0; w < storePages.size(); ++w)
            storePages[w] = (circuitPages[0][w] & ~fromImage[0][w]) | (circuitPages[1][w] & ~fromImage[1][w]);
    }
    if (g_stats.on && scale > 1u && m_hwRaster)
        for (size_t w = 0; w < storePages.size(); ++w)
        {
            g_hwb.presPages[0] += static_cast<uint64_t>(std::popcount(displayPages[w] & ~storePages[w]));
            g_hwb.presPages[1] += static_cast<uint64_t>(std::popcount(storePages[w]));
        }
    const bool hwStored = scale > 1u && hwFlushImagesUnlocked(storePages, false);
    // Ficha imagem-autoridade: reduce display pages to 1x whenever a 1x present actually runs (scale == 1u, scaleCheck, or CPU fallback check).
    if ((scale == 1u || also1x) && noPass1xUnlocked())
    {
        if ((!m_batchDraws.empty() || m_hwSplit) && masksOverlap(m_batchWritePages, displayPages))
            closeTileBatchUnlocked();
        reduceUnlocked(displayPages, kRPresent);
    }

    if (m_batchHw == 2)
        closeTileBatchUnlocked();

    bool displayDirtyInPending = hwStored || m_uiPendingSubmit || m_cpuVramDirtyForGpu ||
                                 m_activeTransferContiguous ||
                                 masksOverlap(displayPages, m_batchWritePages) ||
                                 masksOverlap(displayPages, m_gpuWritePages) ||
                                 masksOverlap(displayPages, m_cmdWritePages); // m_gpuWritePages forgets them at a barrier
    if (!displayDirtyInPending)
    {
        for (const DeferredUpload &u : m_deferredUploads)
        {
            if (maskOverlapsRange(displayPages, u.firstPage, u.lastPage))
            {
                displayDirtyInPending = true;
                break;
            }
        }
    }

    // Pending work that touches the display goes first; queue order puts the present after it.
    bool pendingSubmitted = false;
    if (displayDirtyInPending)
    {
        submitPendingUnlocked(false, false);
        pendingSubmitted = true;
    }
    const auto resolvePresentedZ = [&](bool commit, uint32_t *outFbp = nullptr) -> SceneZTarget
    {
        if (request.movie)
            return {};
        uint32_t zf = push.crt1.baseBlock;
        SceneZTarget z = resolveFbpZTargetBlockUnlocked(push.crt1.baseBlock, commit);
        if (!z.valid && valid2 && push.crt2.baseBlock != push.crt1.baseBlock)
        {
            SceneZTarget z2 = resolveFbpZTargetBlockUnlocked(push.crt2.baseBlock, commit);
            if (z2.valid)
            {
                z = z2;
                zf = push.crt2.baseBlock;
            }
        }
        else if (commit && valid2 && push.crt2.baseBlock != push.crt1.baseBlock)
        {
            (void)resolveFbpZTargetBlockUnlocked(push.crt2.baseBlock, true);
        }
        if (outFbp)
            *outFbp = zf;
        return z;
    };
    const auto resolvePresentedFog = [&](bool commit) -> SceneFogState
    {
        if (request.movie)
            return {};
        SceneFogState f = resolveFbpFogBlockUnlocked(push.crt1.baseBlock, commit);
        if (!f.enabled && valid2 && push.crt2.baseBlock != push.crt1.baseBlock)
        {
            SceneFogState f2 = resolveFbpFogBlockUnlocked(push.crt2.baseBlock, commit);
            if (f2.enabled)
                f = f2;
        }
        else if (commit && valid2 && push.crt2.baseBlock != push.crt1.baseBlock)
        {
            (void)resolveFbpFogBlockUnlocked(push.crt2.baseBlock, true);
        }
        return f;
    };
    uint32_t frameZFbp = push.crt1.baseBlock;
    SceneZTarget frameZ = resolvePresentedZ(false, &frameZFbp);
    SceneFogState frameFog = resolvePresentedFog(false);
    const bool wantDepthResolve = !request.movie && gpuOut && ps2post::isDepthEffectActive();
    // The black-output fallback below must read this field's VRAM: m_presentHold keeps the EE's submissions out
    // until it is decided.
    const size_t bytes1x = static_cast<size_t>(presentWidth) * presentHeight * 4u;
    const size_t bytesScaled = bytes1x * scale * scale;
    // Outputs replaced or dropped (scale change) before the previous present may still be read by the host's copy
    // of the field before last, which it waits for only after this latch; they go one present later.
    for (GpuBuffer &b : m_presentGarbagePrev)
        destroyBuffer(b);
    m_presentGarbagePrev.swap(m_presentGarbage);
    m_presentGarbage.clear();
    for (gshw::PresentImage &img : m_presentImgGarbagePrev)
        gshw::destroyPresentImage(m_hostContext.getInstanceProcAddr, m_instance, m_device, img);
    m_presentImgGarbagePrev.swap(m_presentImgGarbage);
    m_presentImgGarbage.clear();
    const ps2vk::VkBuffer oldScaledOut = m_presentScaled.buffer;
    const bool readbackScaled = !gpuOut || scaleCheck;
    static const bool directImgEnv = []
    {
        const char *v = std::getenv("PS2X_GS_PRESENT_DIRECT_IMAGE");
        return !v || *v != '0';
    }();
    bool storePagesZero = true;
    for (uint64_t w : storePages)
        if (w != 0ull)
        {
            storePagesZero = false;
            break;
        }
    const uint32_t crt1Bw = push.crt1.pitch != 0u ? push.crt1.pitch : 10u;
    const bool swapchainAlphaSafe =
        ps2post::swapchainOpaqueAlpha.load(std::memory_order_relaxed) ||
        ps2post::hdrActive.load(std::memory_order_relaxed);
    const bool directImgEligible =
        directImgEnv && swapchainAlphaSafe && gpuOut != nullptr && scale > 1u && !also1x && !readbackScaled && !mayFallback &&
        !request.movie && useImagePresent && m_hwRaster != nullptr && push.field == 0u &&
        push.crt1.width == presentWidth && push.crt1.height == presentHeight && push.crt2.width == 0u &&
        m_presentImageSlot[0] >= 0 && storePagesZero &&
        m_hwRaster->colorReady(m_presentImageSlot[0]) &&
        push.crt1.originX + presentWidth <= kHwImageW &&
        push.crt1.originY + presentHeight <= kHwImageH &&
        push.crt1.originX + presentWidth <= crt1Bw * 64u;
    bool outputsReady = (scale > 1u && !also1x) || ensurePresentOutUnlocked(bytes1x);
    if (scale > 1u && !directImgEligible)
    {
        constexpr size_t kNonBlackBytes = 32u * sizeof(uint32_t);
        outputsReady = outputsReady &&
                       ensureHostBuffer(m_presentImagePages, 64u * sizeof(uint32_t),
                                        ps2vk::VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | ps2vk::VK_BUFFER_USAGE_TRANSFER_DST_BIT, true) &&
                       m_presentImagePages.mapped != nullptr &&
                       ensureHostBuffer(m_presentScaled, bytesScaled + kNonBlackBytes,
                                        ps2vk::VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | ps2vk::VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                            ps2vk::VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                        false) &&
                       (!readbackScaled || ensureHostBuffer(m_presentScaledReadback, bytesScaled, ps2vk::VK_BUFFER_USAGE_TRANSFER_DST_BIT, true));
        if (outputsReady)
        {
            uint32_t *bits = static_cast<uint32_t *>(m_presentImagePages.mapped);
            std::memset(bits + 32, 0, 32u * sizeof(uint32_t)); // reset GPU nonBlack flags
        }
        if (outputsReady && (m_presentScaledSetGen != m_scaleGen || m_presentScaled.buffer != oldScaledOut ||
                             m_presentImagePages.buffer != m_presentImagePagesSet))
        {
            const ps2vk::VkDescriptorBufferInfo infos[6] = {
                {m_vramGpu.buffer, 0u, m_vramGpu.size},
                {m_clutGpu.buffer, 0u, m_clutGpu.size},
                {m_presentScaled.buffer, 0u, m_presentScaled.size},
                {m_scaleTable.buffer, 0u, m_scaleTable.size},
                {m_scalePool.buffer, 0u, m_scalePool.size},
                {m_presentImagePages.buffer, 0u, m_presentImagePages.size},
            };
            writeDescriptorSet(m_vk, m_device, m_presentScaledDescSet, infos, 6u);
            m_presentScaledSetGen = m_scaleGen;
            m_presentImagePagesSet = m_presentImagePages.buffer;
        }
    }
    if (request.movie)
    {
        bool anyUiTarget = m_lastUiValid;
        for (int i = 0; !anyUiTarget && i < gshw::kUiTargets; ++i)
            anyUiTarget = m_uiTargets[i].used;
        if (anyUiTarget)
            resetUiTargetsUnlocked(false);
    }
    const bool uiSepActive = !request.movie && uiSeparationActiveUnlocked();
    const uint32_t displayFbpBlock = GSInternal::framePageBaseToBlock(activeDf.fbp);
    int uiIdx = uiTargetForFbpUnlocked(displayFbpBlock, false);
    if (uiIdx < 0 && usedPreferred && push.crt1.baseBlock != displayFbpBlock)
        uiIdx = uiTargetForFbpUnlocked(push.crt1.baseBlock, false);
    const UiTarget *const uiTgt = (uiIdx >= 0) ? &m_uiTargets[uiIdx] : nullptr;
    const int uiSlot = (uiIdx >= 0) ? (gshw::kUiColorSlot + uiIdx) : -1;
    const bool hasUiDraws = uiTgt && (uiTgt->hasDraws || (!uiTgt->sceneHasDraws && uiTgt->valid));
    gshw::Raster *const uiR = uiRasterUnlocked();
    const bool wantUiCopy = uiSepActive && gpuOut && hasUiDraws && uiSlot >= 0 && uiR && uiR->colorReady(uiSlot);
    const uint32_t uiScale = std::clamp(m_scale.load(std::memory_order_relaxed), 1u, 8u);
    const size_t uiBytes = bytes1x * uiScale * uiScale;
    UiCopyRequest uiCopy{};
    if (outputsReady && wantUiCopy &&
        ensureHostBuffer(m_presentUi, uiBytes,
                         ps2vk::VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | ps2vk::VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                             ps2vk::VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                         false))
    {
        uiCopy = {uiR, m_presentUi.buffer, push.crt1.originX * uiScale, push.crt1.originY * uiScale,
                  presentWidth * uiScale, presentHeight * uiScale, uiSlot};
    }
    bool wantRedrawSnap = gpuOut && !request.movie && ps2post::smoothMotion.load(std::memory_order_relaxed);
    std::vector<uint64_t> snapClutIds;
    if (wantRedrawSnap)
    {
        const bool anyTexFb = std::any_of(m_redrawDraws.begin(), m_redrawDraws.end(),
                                          [](const GSRedrawDraw &d) { return d.isTexFb; });
        if (anyTexFb && noPass1xUnlocked() && !m_dirty1x.empty())
            reduceUnlocked(m_dirty1x, kRTex);
        (void)ensureHostBuffer(m_redrawClutRing,
                               ps2vk::VkDeviceSize(kRedrawClutRingSlots) * kClutBytes,
                               ps2vk::VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                   ps2vk::VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                               false);
        for (const GSRedrawDraw &rd : m_redrawDraws)
        {
            if (rd.clutSnapId != 0u && m_redrawClutRingNext >= rd.clutSnapId &&
                (m_redrawClutRingNext - rd.clutSnapId) < kRedrawClutRingSlots)
            {
                snapClutIds.push_back(rd.clutSnapId);
            }
        }
        std::sort(snapClutIds.begin(), snapClutIds.end());
        snapClutIds.erase(std::unique(snapClutIds.begin(), snapClutIds.end()), snapClutIds.end());
        if (snapClutIds.size() > kRedrawMaxSnapCluts)
            snapClutIds.resize(kRedrawMaxSnapCluts);
        const ps2vk::VkDeviceSize clutBytes =
            (1u + static_cast<ps2vk::VkDeviceSize>(snapClutIds.size())) * kClutBytes;
        uint32_t rIdx = kRedrawBufCount;
        for (uint32_t step = 0u; step < kRedrawBufCount; ++step)
        {
            const uint32_t cand = (m_redrawBufIdx + 1u + step) % kRedrawBufCount;
            if (!m_redrawSlotLeases[cand])
                m_redrawSlotLeases[cand] = std::make_shared<std::atomic<uint32_t>>(0u);
            if (m_redrawSlotLeases[cand]->load(std::memory_order_acquire) == 0u)
            {
                rIdx = cand;
                break;
            }
        }
        wantRedrawSnap = (rIdx < kRedrawBufCount);
        if (wantRedrawSnap)
        {
            m_redrawBufIdx = rIdx;
            wantRedrawSnap = ensureHostBuffer(m_redrawVram[rIdx], kVramBytes,
                                              ps2vk::VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                                  ps2vk::VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                                  ps2vk::VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                              false) &&
                             ensureHostBuffer(m_redrawClut[rIdx], clutBytes,
                                              ps2vk::VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                                  ps2vk::VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                                  ps2vk::VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                              false);
        }
        // Materialize and submit any pending GS work once per present so m_redrawVram has it
        // without disabling stagingTexOff mid-frame.
        if (wantRedrawSnap && (!m_cmds.empty() || !m_batchDraws.empty() || m_batchHw == 2 ||
                               !m_deferredUploads.empty() || m_activeTransferContiguous || m_cpuVramDirtyForGpu))
        {
            submitPendingUnlocked(false, false);
            pendingSubmitted = true;
        }
    }
    DepthResolveRequest depthReq{};
    if (wantDepthResolve && frameZ.valid && outputsReady)
        depthReq = prepareDepthResolveUnlocked(frameZFbp, presentWidth, presentHeight,
                                               push.crt1.originX, push.crt1.originY,
                                               push.field, push.parity, scale, frameZ, pendingSubmitted);
    gshw::PresentImage directPresentImg{};
    const bool submitted = outputsReady &&
                           submitPresentUnlocked(push, presentWidth, presentHeight, scale, also1x, readbackScaled,
                                                 true, uiCopy.buffer ? &uiCopy : nullptr, wantRedrawSnap,
                                                 depthReq.valid ? &depthReq : nullptr,
                                                 wantRedrawSnap ? &snapClutIds : nullptr,
                                                 directImgEligible ? m_presentImageSlot[0] : -1,
                                                 directImgEligible ? &directPresentImg : nullptr);
    if (submitted)
        ps2x::prof::count(mayFallback ? ps2x::prof::CntMayFallback : ps2x::prof::CntPresent);
    const bool hold = holdable && submitted;
    bool gpuCandFallback = hold && useGpuBlackCheck && allCandPresentable && (!m_hwRaster || useImagePresent);
    struct TargetSnap
    {
        bool used = false;
        uint32_t bp = 0u, fbw = 0u, psm = 0u;
        PageMask fresh{};
    };
    TargetSnap targetSnap[gshw::kTargets]{};
    if (hold)
    {
        // What the fallback would read: everything recorded before the present goes to the queue now.
        submitPendingUnlocked(false, false);
        if (gpuCandFallback && m_hwRaster)
        {
            // Verify upfront (under m_mutex) that no candidate needs cross-format image-to-plane stores.
            for (const GSFrameReg &candidate : request.contextFrames)
            {
                if (candidate.fbp == activeDf.fbp && candidate.fbw == activeDf.fbw && candidate.psm == activeDf.psm)
                    continue;
                const uint32_t baseBlock = GSInternal::framePageBaseToBlock(candidate.fbp);
                const uint32_t bw = candidate.fbw != 0u ? candidate.fbw : 10u;
                uint32_t p0 = 0u, p1 = 0u;
                computePsmPageRange(candidate.psm, baseBlock, bw, 0u, 0u,
                                    presentWidth - 1u, presentHeight - 1u, p0, p1);
                PageMask candPages{}, candFromImage{}, candStorePages{};
                setPageRange(candPages, p0, p1);
                if (candidate.psm == GS_PSM_CT32 || candidate.psm == GS_PSM_CT24)
                {
                    for (int i = 0; i < gshw::kTargets; ++i)
                    {
                        const HwTarget &t = m_hwTargets[i];
                        if (!t.used || t.bp != baseBlock || t.fbw != bw || !(t.psm == candidate.psm || t.psm == GS_PSM_CT32) ||
                            !m_hwRaster->colorSet(i))
                            continue;
                        candFromImage = cleanImagePages(t, candPages);
                        break;
                    }
                }
                for (size_t w = 0; w < candStorePages.size(); ++w)
                    candStorePages[w] = candPages[w] & ~candFromImage[w];
                for (int i = 0; i < gshw::kTargets; ++i)
                    if (m_hwTargets[i].used && masksOverlap(candStorePages, m_hwTargets[i].newer))
                        gpuCandFallback = false;
            }
        }
        if (noPass1xUnlocked() || (scale > 1u && m_sampleMode))
        {
            m_fallbackPages = m_scalePages;
            m_fallbackDirty1x = m_dirty1x;
            m_fallbackSlots = m_scaleSlotsUsed;
            if (gpuCandFallback)
            {
                for (int i = 0; m_hwRaster && i < gshw::kTargets; ++i)
                {
                    const HwTarget &t = m_hwTargets[i];
                    if (t.used && m_hwRaster->colorSet(i))
                        targetSnap[i] = {true, t.bp, t.fbw, t.psm, cleanImagePages(t, t.fresh)};
                }
            }
            else
            {
                // Nothing is pending now: the images hold what their newer pages show at this present.
                const size_t first = m_hwSyncs.size();
                for (int i = 0; m_hwRaster && i < gshw::kTargets; ++i)
                    if (m_hwTargets[i].used)
                        hwRectsUnlocked(i, m_hwTargets[i].newer);
                m_fallbackSyncs.assign(m_hwSyncs.begin() + static_cast<ptrdiff_t>(first), m_hwSyncs.end());
                m_hwSyncs.resize(first);
            }
        }
        m_presentHold = true;
        m_presentHoldOwner = std::this_thread::get_id();
    }
    const uint32_t frameTagMask = m_frameDrawTagMask;
    const bool frameWidescreen2d = m_frameHasWidescreen2d;
    uint64_t bgSetKey = 0u;
    if (!frameWidescreen2d && !m_frameBgPs2tKeys.empty())
    {
        std::sort(m_frameBgPs2tKeys.begin(), m_frameBgPs2tKeys.end());
        std::string sceneTag = "set:";
        for (size_t ki = 0u; ki < m_frameBgPs2tKeys.size(); ++ki)
        {
            if (ki > 0u)
                sceneTag.push_back('+');
            char buf[17]{};
            std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(m_frameBgPs2tKeys[ki]));
            sceneTag.append(buf, 16u);
        }
        bgSetKey = ps2gs::computeCanonicalWidescreenSceneKey(sceneTag);
    }
    m_prevFrameBgSetKey.store(bgSetKey, std::memory_order_relaxed);
    const bool uiCopied = (uiCopy.buffer != nullptr);
    std::vector<GSHdrLightBox> frameHdrLights;
    if (gpuOut && submitted && !request.movie && !m_hdrLights.empty())
    {
        frameHdrLights = collectHdrLightsUnlocked(
            GSInternal::framePageBaseToBlock(sourceFbp), displayFbpBlock,
            static_cast<int32_t>(push.crt1.originX), static_cast<int32_t>(push.crt1.originY),
            presentWidth, presentHeight);
    }
    auto consumeHdrLights = [&]() {
        const uint32_t srcBlk = GSInternal::framePageBaseToBlock(sourceFbp);
        std::erase_if(m_hdrLights, [&](const PendingHdrLight &l) {
            return l.fbpBlock == srcBlk || l.fbpBlock == displayFbpBlock;
        });
    };
    std::shared_ptr<GSRedrawSnapshot> frameRedrawSnap;
    std::vector<GSRedrawDraw> heldCandDraws;
    uint32_t redrawEpochAtConsume = 0u;
    auto restoreHeldCandUnlocked = [&](uint32_t skipBlock) {
        if (heldCandDraws.empty())
            return;
        std::vector<GSRedrawDraw> restore;
        restore.reserve(heldCandDraws.size());
        for (const GSRedrawDraw &rd : heldCandDraws)
        {
            if (rd.fbp != skipBlock && (redrawEpochAtConsume - rd.frameEpoch) <= 2u)
                restore.push_back(rd);
        }
        if (!restore.empty() && m_redrawDraws.size() < 65536u)
        {
            const size_t room = 65536u - m_redrawDraws.size();
            if (restore.size() > room)
                restore.resize(room);
            m_redrawDraws.insert(m_redrawDraws.begin(), restore.begin(), restore.end());
        }
        heldCandDraws.clear();
    };
    auto consumeRedrawSnap = [&]() {
        if (wantRedrawSnap)
        {
            std::vector<uint32_t> candBlocks;
            if (gpuCandFallback)
            {
                for (const GSFrameReg &candidate : request.contextFrames)
                {
                    if (candidate.fbp == activeDf.fbp && candidate.fbw == activeDf.fbw && candidate.psm == activeDf.psm)
                        continue;
                    const uint32_t cb = GSInternal::framePageBaseToBlock(candidate.fbp);
                    if (std::find(candBlocks.begin(), candBlocks.end(), cb) == candBlocks.end())
                        candBlocks.push_back(cb);
                }
            }
            const uint32_t fbw = push.crt1.pitch ? push.crt1.pitch : 10u;
            frameRedrawSnap = consumeRedrawSnapUnlocked(
                displayFbp, sourceFbp, fbw, presentWidth, presentHeight, push.crt1.psm,
                push.crt1.originX, push.crt1.originY, scale,
                candBlocks, &heldCandDraws, redrawEpochAtConsume, true,
                wantRedrawSnap ? &snapClutIds : nullptr);
        }
        else
        {
            m_redrawDraws.clear();
            m_redrawUnsupported = false;
            m_redrawOverflow = false;
        }
    };
    if (hold || !mayFallback)
    {
        if (submitted)
        {
            if (!mayFallback)
            {
                frameZ = resolvePresentedZ(true);
                frameFog = resolvePresentedFog(true);
                m_sceneZTarget = request.movie ? SceneZTarget{} : frameZ;
            }
            consumeHdrLights();
            consumeRedrawSnap();
            commitUiPresentStateUnlocked(uiSepActive, hasUiDraws, uiSlot, uiIdx, uiCopied);
        }
        if (submitted && depthReq.copyFromBuffer)
            m_presentSnapBufBits.store(handleBits(depthReq.copyFromBuffer), std::memory_order_release);
        lock.unlock();
        if (onCommitted)
            onCommitted(commitCtx);
        ps2x::prof::t_phase.phase = profLock.prev;
    }

    if (StatWait w{1}; submitted &&
        m_vk.vkWaitForFences(m_device, 1u, &m_presentFence, ps2vk::VK_TRUE, UINT64_MAX) == ps2vk::VK_SUCCESS)
        m_vk.vkResetFences(m_device, 1u, &m_presentFence);
    m_presentSnapBufBits.store(0u, std::memory_order_release);
    if (submitted && m_presentParts.n)
        partReadUnlocked(m_presentParts);

    if (!gpuOut && submitted)
    {
        const void *src = scale > 1u ? m_presentScaledReadback.mapped : m_presentOut.mapped;
        const size_t copyBytes = scale > 1u ? bytesScaled : bytes1x;
        result.pixels.resize(copyBytes);
        std::memcpy(result.pixels.data(), src, copyBytes);
    }
    if (scaleCheck && submitted)
    {
        static uint64_t checked = 0u, mismatched = 0u, detailed = 0u, badTotal = 0u;
        const uint32_t *one = static_cast<const uint32_t *>(m_presentOut.mapped);
        const uint32_t *big = static_cast<const uint32_t *>(m_presentScaledReadback.mapped);
        const uint32_t bigW = presentWidth * scale;
        uint64_t badPixels = 0u;
        bool detail = false;
        for (uint32_t y = 0u; y < presentHeight * scale; ++y)
            for (uint32_t x = 0u; x < bigW; ++x)
            {
                const uint32_t px = big[static_cast<size_t>(y) * bigW + x];
                if (!m_sampleMode || (y % scale == 0u && x % scale == 0u))
                    badPixels += px != one[static_cast<size_t>(y / scale) * presentWidth + x / scale];
                else
                    detail = detail || px != big[static_cast<size_t>(y - y % scale) * bigW + (x - x % scale)];
            }
        ++checked;
        detailed += detail;
        badTotal += badPixels;
        if (badPixels != 0u && ++mismatched <= 5u)
            std::fprintf(stderr, "[gs:scale] check: present %llu (%ux%u at %ux) does not reduce to 1x (%llu pixels)\n",
                         static_cast<unsigned long long>(checked), presentWidth, presentHeight, scale,
                         static_cast<unsigned long long>(badPixels));
        if (checked % 600u == 0u)
            std::fprintf(stderr, "[gs:scale] check: %llu presents, %llu mismatched, %llu with sub-pixel detail, %llu pixels off\n",
                         static_cast<unsigned long long>(checked), static_cast<unsigned long long>(mismatched),
                         static_cast<unsigned long long>(detailed), static_cast<unsigned long long>(badTotal));
    }
    result.displayFbp = displayFbp;
    result.sourceFbp = sourceFbp;
    result.usedPreferred = usedPreferred;

    if (mayFallback && submitted)
    {
        bool anyNonBlack = false;
        if (useGpuBlackCheck && m_presentImagePages.mapped)
        {
            const uint32_t *nb = static_cast<const uint32_t *>(m_presentImagePages.mapped) + 32;
            for (int i = 0; i < 32; ++i)
                if (nb[i] != 0u)
                {
                    anyNonBlack = true;
                    break;
                }
        }
        else
        {
            const uint32_t *px = static_cast<const uint32_t *>(m_presentOut.mapped);
            for (uint32_t y = 0u; y < presentHeight && !anyNonBlack; ++y)
            {
                const uint32_t *row = px + static_cast<size_t>(y) * presentWidth;
                for (uint32_t x = 0u; x < presentWidth; ++x)
                {
                    if ((row[x] & 0x00FFFFFFu) != 0u)
                    {
                        anyNonBlack = true;
                        break;
                    }
                }
            }
        }
        anyNonBlack = (anyNonBlack || uiCopied) && fallbackCheck == 0;
        if (!anyNonBlack)
            ps2x::prof::count(ps2x::prof::CntFallbackTaken);
        if (!hold)
        {
            if (submitted)
            {
                consumeHdrLights();
                consumeRedrawSnap();
                commitUiPresentStateUnlocked(uiSepActive, hasUiDraws, uiSlot, uiIdx, uiCopied);
            }
            // m_mutex was kept through the fence (no copy buffer, or the old path under test).
            if (!anyNonBlack)
            {
                restoreHeldCandUnlocked(UINT32_MAX);
                PresentationFrame fb = presentCpuFallbackUnlocked(request, gpuOut);
                if (gpuOut)
                {
                    gpuOut->drawTagMask = frameTagMask;
                    gpuOut->widescreen2dBackdrop = frameWidescreen2d;
                    gpuOut->hdrLights = std::move(frameHdrLights);
                }
                return fb;
            }
        }
        else if (anyNonBlack)
        {
            lock.lock();
            restoreHeldCandUnlocked(UINT32_MAX);
            if (submitted)
            {
                frameZ = resolvePresentedZ(true);
                frameFog = resolvePresentedFog(true);
                m_sceneZTarget = request.movie ? SceneZTarget{} : frameZ;
            }
            m_presentHold = false;
            lock.unlock();
            m_presentHoldCv.notify_all();
        }
        else if (gpuCandFallback)
        {
            // Try alternate context frames directly on the GPU (~0.1 ms) instead of copying m_scalePool and running S*S CPU presents.
            lock.lock();
            // Re-sync descriptor set if the hold's submitPendingUnlocked grew m_scalePool after the primary present.
            if (m_presentScaledSetGen != m_scaleGen || m_presentImagePages.buffer != m_presentImagePagesSet)
            {
                const ps2vk::VkDescriptorBufferInfo infos[6] = {
                    {m_vramGpu.buffer, 0u, m_vramGpu.size},
                    {m_clutGpu.buffer, 0u, m_clutGpu.size},
                    {m_presentScaled.buffer, 0u, m_presentScaled.size},
                    {m_scaleTable.buffer, 0u, m_scaleTable.size},
                    {m_scalePool.buffer, 0u, m_scalePool.size},
                    {m_presentImagePages.buffer, 0u, m_presentImagePages.size},
                };
                writeDescriptorSet(m_vk, m_device, m_presentScaledDescSet, infos, 6u);
                m_presentScaledSetGen = m_scaleGen;
                m_presentImagePagesSet = m_presentImagePages.buffer;
            }
            // Single-CRT presents always place the active circuit in push.crt1 (push.crt2.width == 0).
            uint32_t *bits = static_cast<uint32_t *>(m_presentImagePages.mapped);
            uint32_t consumedCandBlock = UINT32_MAX;
            for (const GSFrameReg &candidate : request.contextFrames)
            {
                if (candidate.fbp == activeDf.fbp && candidate.fbw == activeDf.fbw && candidate.psm == activeDf.psm)
                    continue;
                PresentPush candPush = push;
                candPush.crt1.baseBlock = GSInternal::framePageBaseToBlock(candidate.fbp);
                candPush.crt1.pitch = candidate.fbw;
                candPush.crt1.originX = 0u;
                candPush.crt1.originY = 0u;
                candPush.crt1.psm = candidate.psm;
                uint32_t p0 = 0u, p1 = 0u;
                const uint32_t bw = candPush.crt1.pitch != 0u ? candPush.crt1.pitch : 10u;
                computePsmPageRange(candPush.crt1.psm, candPush.crt1.baseBlock, bw, 0u, 0u,
                                    presentWidth - 1u, presentHeight - 1u, p0, p1);
                PageMask candPages{}, candFromImage{};
                setPageRange(candPages, p0, p1);
                m_presentImageSlot[0] = m_presentImageSlot[1] = -1;
                if (useImagePresent && (candPush.crt1.psm == GS_PSM_CT32 || candPush.crt1.psm == GS_PSM_CT24))
                {
                    for (int i = 0; i < gshw::kTargets; ++i)
                    {
                        const TargetSnap &t = targetSnap[i];
                        if (!t.used || t.bp != candPush.crt1.baseBlock || t.fbw != bw ||
                            !(t.psm == candPush.crt1.psm || t.psm == GS_PSM_CT32))
                            continue;
                        for (size_t w = 0; w < candFromImage.size(); ++w)
                            candFromImage[w] = t.fresh[w] & candPages[w];
                        m_presentImageSlot[0] = i;
                        break;
                    }
                }
                std::memset(bits, 0, 64u * sizeof(uint32_t));
                for (size_t w = 0; w < candFromImage.size(); ++w)
                {
                    bits[2 * w] = static_cast<uint32_t>(candFromImage[w]);
                    bits[2 * w + 1] = static_cast<uint32_t>(candFromImage[w] >> 32u);
                }
                DepthResolveRequest candDepthReq{};
                if (wantDepthResolve)
                {
                    SceneZTarget candZ = resolveFbpZTargetBlockUnlocked(candPush.crt1.baseBlock, false);
                    if (candZ.valid)
                    {
                        bool candSub = true;
                        candDepthReq = prepareDepthResolveUnlocked(candPush.crt1.baseBlock, presentWidth, presentHeight, 0u, 0u,
                                                                   candPush.field, candPush.parity, scale, candZ, candSub);
                    }
                }
                const bool candOk = submitPresentUnlocked(candPush, presentWidth, presentHeight, scale, false,
                                                          readbackScaled, false, nullptr, false,
                                                          candDepthReq.valid ? &candDepthReq : nullptr);
                if (candOk && candDepthReq.copyFromBuffer)
                    m_presentSnapBufBits.store(handleBits(candDepthReq.copyFromBuffer), std::memory_order_release);
                lock.unlock();
                if (StatWait w{1}; candOk &&
                    m_vk.vkWaitForFences(m_device, 1u, &m_presentFence, ps2vk::VK_TRUE, UINT64_MAX) == ps2vk::VK_SUCCESS)
                    m_vk.vkResetFences(m_device, 1u, &m_presentFence);
                m_presentSnapBufBits.store(0u, std::memory_order_release);
                lock.lock();
                if (!candOk)
                    continue;
                bool candNonBlack = false;
                for (int i = 0; i < 32; ++i)
                    if (bits[32 + i] != 0u)
                    {
                        candNonBlack = true;
                        break;
                    }
                if (candNonBlack)
                {
                    sourceFbp = candidate.fbp;
                    result.sourceFbp = sourceFbp;
                    frameZ = resolveFbpZTargetBlockUnlocked(candPush.crt1.baseBlock, true);
                    frameFog = resolveFbpFogBlockUnlocked(candPush.crt1.baseBlock, true);
                    m_sceneZTarget = request.movie ? SceneZTarget{} : frameZ;
                    depthReq = candDepthReq;
                    consumedCandBlock = candPush.crt1.baseBlock;
                    if (frameRedrawSnap)
                    {
                        frameRedrawSnap->sourceFbp = candidate.fbp;
                        frameRedrawSnap->fbw = bw;
                        frameRedrawSnap->psm = candidate.psm;
                        std::vector<GSRedrawDraw> candDraws;
                        const uint32_t dispBlock = GSInternal::framePageBaseToBlock(displayFbp);
                        for (const GSRedrawDraw &rd : heldCandDraws)
                        {
                            if (rd.fbp == consumedCandBlock || rd.fbp == dispBlock)
                            {
                                GSRedrawDraw copy = rd;
                                if (wantRedrawSnap)
                                    copy.clutSnapSlot = resolveClutSnapSlot(copy.clutSnapId, &snapClutIds);
                                candDraws.push_back(std::move(copy));
                            }
                        }
                        frameRedrawSnap->draws = std::move(candDraws);
                        redrawRefreshDrawHazardsUnlocked(*frameRedrawSnap);
                    }
                    if (gpuOut && !request.movie && !m_hdrLights.empty())
                    {
                        frameHdrLights = collectHdrLightsUnlocked(
                            candPush.crt1.baseBlock, displayFbpBlock, 0, 0, presentWidth, presentHeight);
                    }
                    std::erase_if(m_hdrLights, [&](const PendingHdrLight &l) {
                        return l.fbpBlock == candPush.crt1.baseBlock || l.fbpBlock == displayFbpBlock;
                    });
                    if (!gpuOut)
                    {
                        result.pixels.resize(bytesScaled);
                        std::memcpy(result.pixels.data(), m_presentScaledReadback.mapped, bytesScaled);
                    }
                    break;
                }
            }
            restoreHeldCandUnlocked(consumedCandBlock);
            m_presentHold = false;
            lock.unlock();
            m_presentHoldCv.notify_all();
        }
        else
        {
            lock.lock();
            restoreHeldCandUnlocked(UINT32_MAX);
            PresentationFrame fallback;
            if (presentHeldFallbackUnlocked(lock, request, gpuOut, scale, fallbackCheck != 0, fallback))
            {
                if (gpuOut)
                {
                    gpuOut->drawTagMask = frameTagMask;
                    gpuOut->widescreen2dBackdrop = frameWidescreen2d;
                    gpuOut->hdrLights = std::move(frameHdrLights);
                }
                return fallback;
            }
            if (submitted)
            {
                std::lock_guard<std::mutex> stateLk(m_mutex);
                frameZ = resolvePresentedZ(true);
                frameFog = resolvePresentedFog(true);
                m_sceneZTarget = request.movie ? SceneZTarget{} : frameZ;
            }
        }
    }

    if (scale > 1u)
    {
        result.width = presentWidth * scale;
        result.height = presentHeight * scale;
    }
    if (gpuOut && submitted)
    {
        if (frameRedrawSnap)
            gpuOut->redraw = std::move(frameRedrawSnap);
        // Packed rows. The scaled frame stays device-local, so it has no mapped pointer.
        if (directPresentImg.image != 0u)
        {
            gpuOut->buffer = 0u;
            gpuOut->image = directPresentImg.image;
            gpuOut->imageView = directPresentImg.view;
            gpuOut->imageCapW = directPresentImg.capW;
            gpuOut->imageCapH = directPresentImg.capH;
            gpuOut->mapped = nullptr;
        }
        else
        {
            gpuOut->buffer = handleBits(scale > 1u ? m_presentScaled.buffer : m_presentOut.buffer);
            gpuOut->image = 0u;
            gpuOut->imageView = 0u;
            gpuOut->imageCapW = 0u;
            gpuOut->imageCapH = 0u;
            gpuOut->mapped = scale > 1u ? nullptr : static_cast<const uint8_t *>(m_presentOut.mapped);
        }
        gpuOut->rowPixels = presentWidth * scale;
        gpuOut->width = presentWidth * scale;
        gpuOut->height = presentHeight * scale;
        gpuOut->displayFbp = displayFbp;
        gpuOut->sourceFbp = sourceFbp;
        gpuOut->usedPreferred = usedPreferred;
        gpuOut->movie = request.movie;
        gpuOut->smode2 = request.smode2;
        gpuOut->vsyncTick = request.vsyncTick;
        gpuOut->nativeWidth = presentWidth;
        gpuOut->nativeHeight = presentHeight;
        gpuOut->scale = scale;
        gpuOut->fieldMode = fieldMode;
        gpuOut->oddField = oddField;
        gpuOut->drawTagMask = frameTagMask;
        gpuOut->widescreen2dBackdrop = frameWidescreen2d;
        gpuOut->bgSceneKey = request.movie ? 0u : bgSetKey;
        gpuOut->fogR = (!request.movie && frameFog.enabled) ? frameFog.r : 0.0f;
        gpuOut->fogG = (!request.movie && frameFog.enabled) ? frameFog.g : 0.0f;
        gpuOut->fogB = (!request.movie && frameFog.enabled) ? frameFog.b : 0.0f;
        gpuOut->fogEnabled = !request.movie && frameFog.enabled;
        gpuOut->depthValid = !request.movie && depthReq.valid && m_presentDepth.buffer != nullptr;
        if (gpuOut->depthValid)
        {
            gpuOut->depthBuffer = handleBits(m_presentDepth.buffer);
            gpuOut->depthWidth = presentWidth * scale;
            gpuOut->depthHeight = presentHeight * scale;
            gpuOut->depthZpsm = depthReq.push.zpsm;
            gpuOut->depthReverseZ = depthReq.isReverseZ;
        }
        else
        {
            gpuOut->depthBuffer = 0u;
            gpuOut->depthWidth = 0u;
            gpuOut->depthHeight = 0u;
            gpuOut->depthZpsm = 0u;
            gpuOut->depthReverseZ = false;
        }
        gpuOut->hdrLights = std::move(frameHdrLights);
        gpuOut->uiValid = uiCopied;
        if (gpuOut->uiValid)
        {
            gpuOut->uiBuffer = handleBits(m_presentUi.buffer);
            gpuOut->uiWidth = uiCopy.width;
            gpuOut->uiHeight = uiCopy.height;
            gpuOut->uiFormat = 37u; // VK_FORMAT_R8G8B8A8_UNORM
        }
        else
        {
            gpuOut->uiBuffer = 0u;
            gpuOut->uiWidth = 0u;
            gpuOut->uiHeight = 0u;
            gpuOut->uiFormat = 0u;
        }
    }
    return result;
}

uint32_t GSVulkanBackend::ConsumeLocalToHostBytes(uint8_t *dst, uint32_t maxBytes)
{
    std::lock_guard<std::mutex> lock(m_mutex);
    ps2x::prof::Scope profLock(ps2x::prof::PhaseGsLocked);
    const uint32_t n = m_cpuFallback.ConsumeLocalToHostBytes(dst, maxBytes);
    m_transferState.localToHostPendingBytes = m_cpuFallback.GetTransferSnapshot().localToHostPendingBytes;
    return n;
}

uint32_t GSVulkanBackend::ReadVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y) const
{
    ps2gs_internal::drainAsyncForBackend(this);
    std::lock_guard<std::mutex> lock(m_mutex);
    ps2x::prof::Scope profLock(ps2x::prof::PhaseGsLocked);
    syncGpuToCpuUnlocked();
    return m_cpuFallback.ReadVram(psm, base, bw, x, y);
}

void GSVulkanBackend::WriteVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y, uint32_t value)
{
    ps2gs_internal::drainAsyncForBackend(this);
    std::lock_guard<std::mutex> lock(m_mutex);
    ps2x::prof::Scope profLock(ps2x::prof::PhaseGsLocked);
    syncGpuToCpuUnlocked();
    m_cpuFallback.WriteVram(psm, base, bw, x, y, value);
    markCpuVramDirtyUnlocked();
    const uint32_t page = (GSMem::BlockOf(psm, base, std::max<uint32_t>(bw, 1u), x, y) >> 5u) & 511u;
    if (hdActiveUnlocked())
    {
        const size_t off = static_cast<size_t>(page) * 8192u;
        std::memcpy(m_hdShadowVram.data() + off, m_vram + off, 8192u);
        hdTouchShadowPagesUnlocked(page, page);
        hdInvalidateUploadRectsRangeUnlocked(page, page);
    }
    if (hdActiveUnlocked() || !m_drawTagHashes.empty() || m_uiFallbackHeuristic)
        hdClearGpuWrittenRangeUnlocked(page, page);
}

void GSVulkanBackend::SnapshotVram(std::vector<uint8_t> &out) const
{
    ps2gs_internal::drainAsyncForBackend(this);
    std::lock_guard<std::mutex> lock(m_mutex);
    ps2x::prof::Scope profLock(ps2x::prof::PhaseGsLocked);
    syncGpuToCpuUnlocked();
    if (!m_vram || m_vramSize == 0u)
    {
        out.clear();
        return;
    }
    out.assign(m_vram, m_vram + m_vramSize);
}

GSTransferSnapshot GSVulkanBackend::GetTransferSnapshot() const
{
    std::lock_guard<std::mutex> lock(m_mutex);
    ps2x::prof::Scope profLock(ps2x::prof::PhaseGsLocked);
    return m_transferState;
}
