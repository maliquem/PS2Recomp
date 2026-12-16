// Save state for the GS: frontend registers, GIF arbiter queue and each backend's VRAM, CLUT and
// transfer state. Kept out of the backend sources so it merges independently of render work.
// The Vulkan backend and GIF arbiter parts are in gs_vulkan_state.cpp (the gs_cache tests build without Vulkan).

#include "runtime/gs/gs_cpu_backend.h"
#include "runtime/gs/gs_frontend.h"
#include "runtime/gs/ps2_gs_common.h"
#include "runtime/gs/ps2_gs_memory.h"
#include "ps2x/state_archive.h"
#include "runtime/ps2_memory.h"
#include "runtime/ps2_pacing.h"

#include <algorithm>
#include <iostream>
#include <cstring>
#include <stdexcept>

namespace
{
    constexpr uint32_t kVramBytes = GSMem::MEMORY_SIZE;
}

void GSRasterBackend::stateIo(ps2x::state::Archive &)
{
    throw std::runtime_error("GS backend does not support save states");
}

void GSCpuBackend::stateIo(ps2x::state::Archive &ar)
{
    std::lock_guard<std::mutex> lock(m_mutex);
    if (!m_vram || m_vramSize < kVramBytes)
        throw std::runtime_error("GS CPU backend has no VRAM");
    ar.raw(m_vram, kVramBytes);
    ar(m_clut, m_clutCbp, m_transfer, m_transferState, m_localToHostBuffer, m_localToHostReadPos);
    if (ar.loading())
    {
        m_clutLutValid = false;
        m_texturePageCache.Invalidate();
    }
}

void GSCpuBackend::SetClutStateForTests(const uint8_t *clut, uint32_t cbp0, uint32_t cbp1)
{
    std::lock_guard<std::mutex> lock(m_mutex);
    std::memcpy(m_clut.data(), clut, sizeof(m_clut));
    m_clutCbp = {cbp0, cbp1};
    m_clutLutValid = false;
}

namespace ps2gs_internal
{
    void clearCommittedDisplay(const GS *gs);
    void drainAsync(const GS *gs);
    struct ScopedStateLockMark
    {
        const GS *prev;
        explicit ScopedStateLockMark(const GS *gs) noexcept;
        ~ScopedStateLockMark() noexcept;
    };
}

void GS::stateIo(ps2x::state::Archive &ar)
{
    ps2gs_internal::drainAsync(this);
    std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
    ps2gs_internal::ScopedStateLockMark lockMark(this);
    ps2gs_internal::clearCommittedDisplay(this);
    ar(m_ctx, m_prim, m_primRegister, m_prmodeRegister,
       m_curR, m_curG, m_curB, m_curA, m_curQ, m_curS, m_curT, m_curU, m_curV, m_curFog, m_fogR, m_fogG, m_fogB,
       m_prmodecont, m_pabe, m_scanmsk, m_dimx, m_dthe, m_colclamp, m_texa, m_texclut,
       m_bitbltbuf, m_trxpos, m_trxreg, m_trxdir, m_vtxQueue, m_vtxCount, m_vtxIndex,
       m_lastDisplayBaseBytes, m_preferredDisplaySourceFrame, m_preferredDisplayDestFbp, m_hasPreferredDisplaySource);
    {
        std::unique_lock<std::shared_mutex> backendLock(m_backendLifetimeMutex);
        if (!m_backend)
            throw std::runtime_error("GS has no backend");
        m_backend->stateIo(ar);
    }
    if (ar.loading())
    {
        m_image24 = m_trxdir == 0u && (m_bitbltbuf.dpsm == GS_PSM_CT24 || m_bitbltbuf.dpsm == GS_PSM_Z24);
        m_imageCarryLen = 0u;
        m_frameContentAspect = 0.0f;
        m_frameCamera = {};
        m_drawTagScaleX = {1.0f, 1.0f, 1.0f, 1.0f};
        m_drawTagCenterX = {320.0f, 320.0f, 320.0f, 320.0f};
        snapshotVRAM();
        if (m_backend && m_privRegs)
        {
            uint64_t pmode = 0u, dispfb1 = 0u, dispfb2 = 0u;
            {
                std::unique_lock<std::mutex> regLock;
                if (m_privRegsMutex)
                    regLock = std::unique_lock<std::mutex>(*m_privRegsMutex);
                pmode = m_privRegs->pmode;
                dispfb1 = m_privRegs->dispfb1;
                dispfb2 = m_privRegs->dispfb2;
            }
            if ((pmode & 1ull) != 0ull && ((dispfb1 >> 9u) & 0x3Fu) != 0u)
                m_backend->NotifyDisplayFbp(GSInternal::framePageBaseToBlock(static_cast<uint32_t>(dispfb1 & 0x1FFu)));
            if ((pmode & 2ull) != 0ull && ((dispfb2 >> 9u) & 0x3Fu) != 0u)
                m_backend->NotifyDisplayFbp(GSInternal::framePageBaseToBlock(static_cast<uint32_t>(dispfb2 & 0x1FFu)));
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Turbo frameskip level 2+: drop the drawing of frames the host will never show.
//
// A buffer swap is a change of the displayed FBP. At each swap the GS decides whether the frame that
// starts in the back buffer (the buffer that just left the display) is drawn. Only draws into that
// back buffer are dropped: render targets, the front buffer, CLUT and transfers always run. The host
// latches only while the displayed frame was drawn, so a dropped frame is never shown, and when turbo
// ends drops stop at the next swap.
// ---------------------------------------------------------------------------------------------

namespace
{
    enum class SkipPhase
    {
        Drawing,    // every frame drawn; waiting for the host to latch the one on display
        Dropping,   // back-buffer draws dropped until the host asks for a frame
        DrawWanted, // the frame being drawn is the one the host asked for
    };

    struct SkipState
    {
        bool known = false;
        uint32_t displayFbp = 0;
        uint32_t backFbp = 0;
        bool dropCurrent = false;
        bool hadDrops = false;            // the frame in the back buffer lost draws
        bool readsBack = false;           // the game reads the back buffer (texture or transfer): never drop into it again
        bool backClearedThisSwap = false; // backFbp was 100% overwritten (clear or opaque sprites) in this swap
        uint64_t backClearTiles[16]{};    // 32x32 tiles covering [0..backFbw*64, 0..backRows]
        uint32_t backRows = 512;          // rows of the displayed frame buffer (DISPLAY height)
        uint32_t backFbw = 10;            // width of the displayed frame buffer (DISPFB FBW, 64-pixel units)
        SkipPhase phase = SkipPhase::Drawing;
    };

    SkipState g_skip; // guarded by GS::m_stateMutex (vertexKick and TRXDIR run under it)

    void resetBackClear() noexcept
    {
        g_skip.backClearedThisSwap = false;
        std::memset(g_skip.backClearTiles, 0, sizeof(g_skip.backClearTiles));
    }

    bool alphaTestPasses(uint32_t atst, uint8_t aref, uint8_t a) noexcept
    {
        switch (atst & 7u)
        {
        case 0u: return false;
        case 1u: return true;
        case 2u: return a < aref;
        case 3u: return a <= aref;
        case 4u: return a == aref;
        case 5u: return a >= aref;
        case 6u: return a > aref;
        default: return a != aref;
        }
    }

    void markBackClearRect(int x0, int y0, int x1, int y1) noexcept
    {
        if (g_skip.backClearedThisSwap)
            return;
        const uint32_t backW = std::max<uint32_t>(g_skip.backFbw, 1u) * 64u;
        const uint32_t backH = std::max<uint32_t>(g_skip.backRows, 1u);
        const uint32_t cx0 = static_cast<uint32_t>(std::clamp(x0, 0, static_cast<int>(backW)));
        const uint32_t cy0 = static_cast<uint32_t>(std::clamp(y0, 0, static_cast<int>(backH)));
        const uint32_t cx1 = static_cast<uint32_t>(std::clamp(x1, 0, static_cast<int>(backW)));
        const uint32_t cy1 = static_cast<uint32_t>(std::clamp(y1, 0, static_cast<int>(backH)));
        if (cx0 >= cx1 || cy0 >= cy1)
            return;

        const uint32_t stepX = std::max<uint32_t>(32u, (backW + 31u) / 32u);
        const uint32_t stepY = std::max<uint32_t>(32u, (backH + 31u) / 32u);
        const uint32_t cols = std::min<uint32_t>((backW + stepX - 1u) / stepX, 32u);
        const uint32_t rows = std::min<uint32_t>((backH + stepY - 1u) / stepY, 32u);

        const uint32_t c0 = (cx0 + stepX - 1u) / stepX;
        const uint32_t c1 = (cx1 >= backW) ? cols : (cx1 / stepX);
        const uint32_t r0 = (cy0 + stepY - 1u) / stepY;
        const uint32_t r1 = (cy1 >= backH) ? rows : (cy1 / stepY);
        if (c0 >= c1 || r0 >= r1)
            return;

        const uint32_t rowBits = ((c1 - c0) >= 32u) ? 0xFFFFFFFFu : (((1u << (c1 - c0)) - 1u) << c0);
        for (uint32_t r = r0; r < r1; ++r)
        {
            const uint32_t wordIdx = r >> 1u;
            const uint32_t shift = (r & 1u) ? 32u : 0u;
            g_skip.backClearTiles[wordIdx] |= (static_cast<uint64_t>(rowBits) << shift);
        }

        const uint32_t fullRow = (cols >= 32u) ? 0xFFFFFFFFu : ((1u << cols) - 1u);
        for (uint32_t r = 0u; r < rows; ++r)
        {
            const uint32_t wordIdx = r >> 1u;
            const uint32_t shift = (r & 1u) ? 32u : 0u;
            const uint32_t cur = static_cast<uint32_t>((g_skip.backClearTiles[wordIdx] >> shift) & 0xFFFFFFFFu);
            if ((cur & fullRow) != fullRow)
                return;
        }
        g_skip.backClearedThisSwap = true;
    }

    void noteOpaqueClearSprite(const GSPrimitiveBatch &batch) noexcept
    {
        if (g_skip.backClearedThisSwap || batch.vertexCount < 2u)
            return;
        const GSDrawState &st = batch.state;
        const GSContext &ctx = st.context;
        if (st.prim.type != GS_PRIM_SPRITE || st.prim.tme || st.prim.abe || st.prim.aa1 || st.pabe)
            return;
        const bool fullMask = (ctx.frame.fbmsk == 0u) ||
                              (ctx.frame.fbmsk == 0xFF000000u && ctx.frame.psm == GS_PSM_CT24);
        if (!fullMask)
            return;
        const uint64_t test = ctx.test;
        const bool ate = (test & 1ull) != 0ull;
        const uint32_t atst = static_cast<uint32_t>((test >> 1) & 7ull);
        const uint8_t aref = static_cast<uint8_t>((test >> 4) & 0xFFull);
        const uint32_t afail = static_cast<uint32_t>((test >> 12) & 3ull);
        const bool date = ((test >> 14) & 1ull) != 0ull;
        const bool zte = ((test >> 16) & 1ull) != 0ull;
        const uint32_t ztst = static_cast<uint32_t>((test >> 17) & 3ull);
        if (date || (zte && ztst != 1u))
            return;
        if (ate && afail != 1u && !alphaTestPasses(atst, aref, batch.vertices[1].a))
            return;

        int x0 = GSInternal::spriteEdge(batch.vertices[0].x, ctx.xyoffset.ofx);
        int y0 = GSInternal::spriteEdge(batch.vertices[0].y, ctx.xyoffset.ofy);
        int x1 = GSInternal::spriteEdge(batch.vertices[1].x, ctx.xyoffset.ofx);
        int y1 = GSInternal::spriteEdge(batch.vertices[1].y, ctx.xyoffset.ofy);
        if (x0 > x1)
            std::swap(x0, x1);
        if (y0 > y1)
            std::swap(y0, y1);
        if (ctx.scissor.x0 != 0u || ctx.scissor.x1 != 0u || ctx.scissor.y0 != 0u || ctx.scissor.y1 != 0u)
        {
            if (ctx.scissor.x0 > ctx.scissor.x1 || ctx.scissor.y0 > ctx.scissor.y1)
                return;
            x0 = std::max<int>(x0, static_cast<int>(ctx.scissor.x0));
            y0 = std::max<int>(y0, static_cast<int>(ctx.scissor.y0));
            x1 = std::min<int>(x1, static_cast<int>(ctx.scissor.x1) + 1);
            y1 = std::min<int>(y1, static_cast<int>(ctx.scissor.y1) + 1);
        }
        if (x0 < x1 && y0 < y1)
            markBackClearRect(x0, y0, x1, y1);
    }

    // Rows of the displayed frame buffer: DISPLAY height over the vertical magnification. With SMODE2 INT=1, FFMD=0
    // DISPLAY holds one field of a full frame buffer twice as tall (the FMV player); with FFMD=1 (Shadow Hearts'
    // game mode, DH 223) the buffer is DH+1 rows, as the Present reads it.
    uint32_t displayRows(const GSRegisters &regs)
    {
        const uint64_t display = (regs.pmode & 2u) ? regs.display2 : regs.display1;
        uint32_t rows = static_cast<uint32_t>(((display >> 44) & 0x7FFu) + 1u) / static_cast<uint32_t>(((display >> 27) & 3u) + 1u);
        if ((regs.smode2 & 3u) == 1u)
            rows *= 2u;
        return std::clamp<uint32_t>(rows, 1u, 2048u);
    }

    // Once per run: which read stopped the drops (turbo stats on stdout). The read is only seen when it happens, so
    // the draws dropped before it in that frame are lost; keeping readsBack for the whole run limits that to once.
    void noteReadsBack(int why, uint32_t blockAddress)
    {
        if (!g_skip.readsBack)
            std::cout << "[frameskip] back buffer read (" << (why == 1 ? "texture" : "transfer") << "): block " << blockAddress
                      << ", back fbp " << g_skip.backFbp << ", fbw " << g_skip.backFbw << ", rows " << g_skip.backRows << std::endl;
        g_skip.readsBack = true;
        ps2x::pacing::g_frameskipReadsBack.store(why, std::memory_order_relaxed);
    }

    // Counts PSMCT32 pages (32 rows): a 16-bit buffer is covered twice over, which only stops more drops.
    // shortcut: only reads of the back buffer are caught; a game that reads the buffer on display (feedback, screen
    // capture) after a swap of a frame that lost draws would see them missing. Widen it if a game does that.
    bool readsBackBuffer(uint32_t blockAddress)
    {
        const uint32_t start = g_skip.backFbp * 32u;
        const uint32_t pages = std::max<uint32_t>(g_skip.backFbw, 1u) * ((g_skip.backRows + 31u) / 32u);
        return g_skip.known && blockAddress >= start && blockAddress < start + pages * 32u;
    }

    bool updateSkipSwap(const GSRegisters *privRegs, bool &outEnabled)
    {
        using namespace ps2x::pacing;
        outEnabled = false;
        if (!privRegs)
            return false;
        const bool enabled = g_frameskipDraws.load(std::memory_order_relaxed);
        outEnabled = enabled;
        if (!enabled)
        {
            // Turbo ended: draw everything now. Keep tracking swaps while a frame that lost draws is in the back buffer
            // or on display; the swap after it (or the host's fallback) marks the display drawn again.
            g_skip.dropCurrent = false;
            g_skip.phase = SkipPhase::Drawing;
            if (!g_skip.hadDrops && g_frameskipDisplayDrawn.load(std::memory_order_acquire))
            {
                g_skip.known = false;
                resetBackClear();
                return false;
            }
        }

        const uint64_t pmode = privRegs->pmode;
        const uint64_t dispfb = (pmode & 2u) ? privRegs->dispfb2 : privRegs->dispfb1;
        const uint32_t displayFbp = static_cast<uint32_t>(dispfb & 0x1FFu);
        if (!g_skip.known)
        {
            g_skip.known = true;
            g_skip.displayFbp = displayFbp;
            g_skip.backFbp = displayFbp;
            g_skip.backRows = displayRows(*privRegs);
            g_skip.backFbw = static_cast<uint32_t>((dispfb >> 9) & 0x3Fu);
            g_skip.dropCurrent = false;
            g_skip.phase = SkipPhase::Drawing;
            resetBackClear();
        }
        else if (displayFbp != g_skip.displayFbp)
        {
            // The frame that just went on display is complete; the old display buffer becomes the back buffer.
            g_frameskipDisplayDrawn.store(!g_skip.hadDrops, std::memory_order_release);
            g_skip.backFbp = g_skip.displayFbp;
            g_skip.displayFbp = displayFbp;
            g_skip.backRows = displayRows(*privRegs);
            g_skip.backFbw = static_cast<uint32_t>((dispfb >> 9) & 0x3Fu);
            resetBackClear();
            if (enabled)
            {
                g_frameskipSwaps.fetch_add(1u, std::memory_order_relaxed);
                switch (g_skip.phase)
                {
                case SkipPhase::Drawing:
                    // Keep drawing until the host took the drawn frame now on display.
                    if (g_frameskipLatched.exchange(false, std::memory_order_acq_rel))
                        g_skip.phase = SkipPhase::Dropping;
                    break;
                case SkipPhase::Dropping:
                    if (g_frameskipWant.exchange(false, std::memory_order_acq_rel))
                        g_skip.phase = SkipPhase::DrawWanted;
                    break;
                case SkipPhase::DrawWanted:
                    // The wanted frame is on display now; draw on until the host has latched it.
                    g_skip.phase = SkipPhase::Drawing;
                    break;
                }
                g_skip.dropCurrent = g_skip.phase == SkipPhase::Dropping;
                if (g_skip.dropCurrent)
                    g_frameskipDropFrames.fetch_add(1u, std::memory_order_relaxed);
            }
            g_skip.hadDrops = false;
        }
        return true;
    }
}

void GS::frameskipReset() const
{
    g_skip = SkipState{};
    ps2x::pacing::g_frameskipReadsBack.store(0, std::memory_order_relaxed);
    ps2x::pacing::g_frameskipDisplayDrawn.store(true, std::memory_order_release);
}

void GS::frameskipNoteTransfer(const GSTransferCommand &command) const
{
    bool enabled = false;
    if (g_skip.known || ps2x::pacing::g_frameskipDraws.load(std::memory_order_relaxed))
        (void)updateSkipSwap(m_privRegs, enabled);
    // Direction 1 (local to host): CPU readback always stops dropping.
    // Direction 2 (local to local): only stops dropping before backFbp is overwritten this swap (temporal feedback).
    if (command.direction == 1u && readsBackBuffer(command.bitbltbuf.sbp))
        noteReadsBack(2, command.bitbltbuf.sbp);
    else if (command.direction == 2u && readsBackBuffer(command.bitbltbuf.sbp) && !g_skip.backClearedThisSwap)
        noteReadsBack(2, command.bitbltbuf.sbp);
}

bool GS::frameskipDropsTransfer(const GSTransferCommand &command) const
{
    if (!g_skip.known || !g_skip.dropCurrent || g_skip.readsBack || !g_skip.backClearedThisSwap)
        return false;
    if (command.direction == 2u && readsBackBuffer(command.bitbltbuf.sbp))
    {
        g_skip.hadDrops = true;
        return true;
    }
    return false;
}

bool GS::frameskipDropsClear(const GSContext &context) const
{
    bool enabled = false;
    if (!updateSkipSwap(m_privRegs, enabled))
        return false;
    if (context.frame.fbp != g_skip.backFbp)
        return false;
    const uint32_t backW = std::max<uint32_t>(g_skip.backFbw, 1u) * 64u;
    const uint32_t backH = std::max<uint32_t>(g_skip.backRows, 1u);
    const bool fullMask = (context.frame.fbmsk == 0u) ||
                          (context.frame.fbmsk == 0xFF000000u && context.frame.psm == GS_PSM_CT24);
    const bool fullScissor = (context.scissor.x0 == 0u && context.scissor.y0 == 0u &&
                              (context.scissor.x1 == 0u || static_cast<uint32_t>(context.scissor.x1) + 1u >= backW) &&
                              (context.scissor.y1 == 0u || static_cast<uint32_t>(context.scissor.y1) + 1u >= backH));
    if (fullMask && fullScissor)
        g_skip.backClearedThisSwap = true;
    const bool drop = g_skip.dropCurrent && !g_skip.readsBack;
    g_skip.hadDrops = g_skip.hadDrops || drop;
    return drop;
}

bool GS::frameskipDropsDraw(const GSPrimitiveBatch &batch) const
{
    using namespace ps2x::pacing;
    bool enabled = false;
    if (!updateSkipSwap(m_privRegs, enabled))
        return false;

    const GSContext &context = batch.state.context;
    if (!g_skip.backClearedThisSwap && context.frame.fbp == g_skip.backFbp)
        noteOpaqueClearSprite(batch);

    if (batch.state.prim.tme && readsBackBuffer(context.tex0.tbp0))
    {
        const bool temporalFeedback = !g_skip.backClearedThisSwap;
        const bool externalReadOfDropped = (context.frame.fbp != g_skip.backFbp) && g_skip.hadDrops;
        if (temporalFeedback || externalReadOfDropped)
            noteReadsBack(1, context.tex0.tbp0);
    }
    const bool drop = g_skip.dropCurrent && !g_skip.readsBack && context.frame.fbp == g_skip.backFbp;
    g_skip.hadDrops = g_skip.hadDrops || drop;
    if (enabled)
        (drop ? g_frameskipDropped : g_frameskipSubmitted).fetch_add(1u, std::memory_order_relaxed);
    return drop;
}
