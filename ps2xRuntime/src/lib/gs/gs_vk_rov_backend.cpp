#ifdef VK_NO_PROTOTYPES
#undef VK_NO_PROTOTYPES
#endif
#include "runtime/gs/gs_vk_rov_backend.h"
#include "ps2x/state_archive.h"

#if defined(PS2X_HAS_RECOMP_ENGINE)
#include "common/spsc_queue.hpp"
#include "gs_vk/vk_gs_renderer.hpp"
#include "gs_vk/vram_page_tracker.hpp"
#else
namespace ps2::gs_vk
{
    class VkGsRenderer
    {
    };
}
#endif

#if defined(__SSE2__) || defined(_M_X64) || defined(_M_IX86)
#include <immintrin.h>
#endif

const std::vector<std::string> &ps2gsGetHostVulkanInstanceExtensions();
namespace ps2gs_internal
{
    void drainAsyncForBackend(const GSRasterBackend *backend);
}

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <type_traits>

namespace
{
    uint32_t bytesPerPixelNumDen(uint32_t psm, uint32_t &den)
    {
        den = 1u;
        switch (psm & 0x3Fu)
        {
        case GS_PSM_CT32:
        case GS_PSM_Z32:
            return 4u;
        case GS_PSM_CT24:
        case GS_PSM_Z24:
            return 3u;
        case GS_PSM_CT16:
        case GS_PSM_CT16S:
        case GS_PSM_Z16:
        case GS_PSM_Z16S:
            return 2u;
        case GS_PSM_T8:
        case GS_PSM_T8H:
            return 1u;
        case GS_PSM_T4:
        case GS_PSM_T4HL:
        case GS_PSM_T4HH:
            den = 2u;
            return 1u;
        default:
            return 4u;
        }
    }

    std::bitset<512> allVramPages() noexcept
    {
        std::bitset<512> bits;
        bits.set();
        return bits;
    }

    std::bitset<512> rectVramPages(uint32_t bp, uint32_t bw, uint32_t psm,
                                   uint32_t ax, uint32_t ay, uint32_t rrw, uint32_t rrh) noexcept
    {
        std::bitset<512> bits;
        if (rrw == 0u || rrh == 0u)
            return bits;
#if defined(PS2X_HAS_RECOMP_ENGINE)
        const auto range = ps2::gs::VramBlockTracker::compute_surface_range(
            bp, std::max<uint32_t>(bw, 1u), psm, ax + rrw, ay + rrh);
        if (range.block_count == 0u)
            return bits;
        const uint32_t count = std::min<uint32_t>(range.block_count, 16384u);
        for (uint32_t i = 0u; i < count; i += 32u)
            bits.set(((static_cast<uint32_t>(range.first_block) + i) >> 5u) & 511u);
        bits.set(((static_cast<uint32_t>(range.first_block) + count - 1u) >> 5u) & 511u);
#else
        (void)bp; (void)bw; (void)psm; (void)ax; (void)ay;
        bits.set();
#endif
        return bits;
    }

    bool isLinearPageStreamCt32(const GSTransferCommand &cmd) noexcept
    {
        const auto &bb = cmd.bitbltbuf;
        const auto &tp = cmd.trxpos;
        const auto &tr = cmd.trxreg;
        if (bb.sbw != 1u || bb.dbw != 1u || tp.ssax != 0u || tp.ssay != 0u || tp.dsax != 0u || tp.dsay != 0u)
            return false;
        if (tr.rrw != 64u || tr.rrh < 32u || (tr.rrh % 32u) != 0u)
            return false;
        if ((bb.spsm & 0x3Fu) != GS_PSM_CT32 || (bb.dpsm & 0x3Fu) != GS_PSM_CT32)
            return false;
        if ((bb.sbp & 31u) != 0u || (bb.dbp & 31u) != 0u)
            return false;
        const uint32_t np = tr.rrh / 32u;
        if (np == 0u || np > 256u)
            return false;
        const uint32_t sp = (bb.sbp >> 5u) & 511u;
        const uint32_t dp = (bb.dbp >> 5u) & 511u;
        return ((dp - sp) & 511u) >= np && ((sp - dp) & 511u) >= np;
    }

    bool isNoopLocalToLocal(const GSTransferCommand &cmd) noexcept
    {
        const auto &bb = cmd.bitbltbuf;
        const auto &tp = cmd.trxpos;
        return bb.sbp == bb.dbp && bb.sbw == bb.dbw && bb.spsm == bb.dpsm &&
               tp.ssax == tp.dsax && tp.ssay == tp.dsay;
    }

    void decodeDisplayMode(const GSPresentationRequest &req,
                           uint32_t &outFbp, uint32_t &outFbw, uint32_t &outPsm,
                           uint32_t &outW, uint32_t &outH)
    {
        const bool en1 = (req.pmode & 1ull) != 0ull;
        const bool en2 = (req.pmode & 2ull) != 0ull;
        const uint64_t dispfb = en2 ? req.dispfb2 : (en1 ? req.dispfb1 : req.dispfb2);
        const uint64_t display = en2 ? req.display2 : (en1 ? req.display1 : req.display2);

        outFbp = static_cast<uint32_t>(dispfb & 0x1FFull) * 32u;
        outFbw = static_cast<uint32_t>((dispfb >> 9) & 0x3Full);
        outPsm = static_cast<uint32_t>((dispfb >> 15) & 0x1Full);

        const uint32_t magh = static_cast<uint32_t>((display >> 23) & 0xFull) + 1u;
        const uint32_t magv = static_cast<uint32_t>((display >> 27) & 0x3ull) + 1u;
        const uint32_t dw = static_cast<uint32_t>((display >> 32) & 0xFFFull) + 1u;
        const uint32_t dh = static_cast<uint32_t>((display >> 44) & 0x7FFull) + 1u;

        uint32_t w = (dw > 1u && magh > 0u) ? (dw / magh) : (outFbw > 0u ? outFbw * 64u : 512u);
        uint32_t h = (dh > 1u && magv > 0u) ? (dh / magv) : 448u;
        const bool interlaced = (req.smode2 & 1ull) != 0ull;
        const bool ffmd = (req.smode2 & 2ull) != 0ull;
        if (interlaced && ffmd && h <= 256u)
            h *= 2u;

        outW = std::clamp(w, 64u, 1024u);
        outH = std::clamp(h, 64u, 1024u);
    }

#if defined(PS2X_HAS_RECOMP_ENGINE) && PS2_HAS_VULKAN_HEADERS
    ps2::gs_vk::GsContextRegs translateDrawState(const GSDrawState &st)
    {
        ps2::gs_vk::GsContextRegs r{};
        const auto &c = st.context;
        r.tfx = c.tex0.tfx & 3u;
        r.tcc = c.tex0.tcc != 0u;
        r.tme = st.prim.tme;
        r.fge = st.prim.fge;
        r.iip = st.prim.iip;

        r.abe_enabled = st.prim.abe;
        r.pabe_enabled = st.pabe;
        r.colclamp_enabled = (st.colclamp & 1ull) != 0ull;
        r.fba_enabled = (c.fba & 1ull) != 0ull;
        r.alpha_a = static_cast<uint8_t>(c.alpha & 3ull);
        r.alpha_b = static_cast<uint8_t>((c.alpha >> 2) & 3ull);
        r.alpha_c = static_cast<uint8_t>((c.alpha >> 4) & 3ull);
        r.alpha_d = static_cast<uint8_t>((c.alpha >> 6) & 3ull);
        r.alpha_fix = static_cast<uint8_t>((c.alpha >> 32) & 0xFFull);

        r.ate_enabled = (c.test & 1ull) != 0ull;
        r.atst = static_cast<uint8_t>((c.test >> 1) & 7ull);
        r.aref = static_cast<uint8_t>((c.test >> 4) & 0xFFull);
        r.afail = static_cast<uint8_t>((c.test >> 12) & 3ull);
        r.date_enabled = ((c.test >> 14) & 1ull) != 0ull;
        r.datm = static_cast<uint8_t>((c.test >> 15) & 1ull);
        r.zte_enabled = ((c.test >> 16) & 1ull) != 0ull;
        r.ztst = static_cast<uint8_t>((c.test >> 17) & 3ull);

        r.fb_mask = c.frame.fbmsk;
        if (c.frame.psm == GS_PSM_CT24)
            r.fb_mask |= 0xFF000000u;
        r.zmsk = c.zbuf.zmask;
        r.fog_color_rgb = static_cast<uint32_t>(st.fogR) |
                          (static_cast<uint32_t>(st.fogG) << 8) |
                          (static_cast<uint32_t>(st.fogB) << 16);

        const uint32_t wms = static_cast<uint32_t>(c.clamp & 3ull);
        const uint32_t wmt = static_cast<uint32_t>((c.clamp >> 2) & 3ull);
        const uint32_t minu = static_cast<uint32_t>((c.clamp >> 4) & 0x3FFull);
        const uint32_t maxu = static_cast<uint32_t>((c.clamp >> 14) & 0x3FFull);
        const uint32_t minv = static_cast<uint32_t>((c.clamp >> 24) & 0x3FFull);
        const uint32_t maxv = static_cast<uint32_t>((c.clamp >> 34) & 0x3FFull);
        r.clamp_region[0] = wms | (wmt << 2) | (minu << 4) | (maxu << 14);
        r.clamp_region[1] = minv | (maxv << 10);
        r.clamp_region[2] = static_cast<uint32_t>(c.scissor.x0 & 0x7FFu) |
                            (static_cast<uint32_t>(c.scissor.x1 & 0x7FFu) << 16);
        r.clamp_region[3] = static_cast<uint32_t>(c.scissor.y0 & 0x7FFu) |
                            (static_cast<uint32_t>(c.scissor.y1 & 0x7FFu) << 16);
        return r;
    }

    ps2::gs_vk::GsVertexHighRes translateVertex(const GSVertex &v, const GSVertexSource &src,
                                                const GSPrimReg &prim, bool useShadowFloat)
    {
        ps2::gs_vk::GsVertexHighRes out{};
        if (useShadowFloat && src.kind == GSVertexSourceKind::Vu1ShadowFloat &&
            std::fabs(src.pos[0] - v.x) <= 0.125f &&
            std::fabs(src.pos[1] - v.y) <= 0.125f)
        {
            out.pos_xy[0] = src.pos[0];
            out.pos_xy[1] = src.pos[1];
            out.pos_z = static_cast<float>(v.z);
        }
        else
        {
            out.pos_xy[0] = v.x;
            out.pos_xy[1] = v.y;
            out.pos_z = static_cast<float>(v.z);
        }

        if (prim.fst)
        {
            out.st[0] = static_cast<float>(v.u) * (1.0f / 16.0f);
            out.st[1] = static_cast<float>(v.v) * (1.0f / 16.0f);
            out.q = 1.0f;
        }
        else
        {
            out.st[0] = v.s;
            out.st[1] = v.t;
            out.q = v.q;
        }
        out.rgba = static_cast<uint32_t>(v.r) |
                   (static_cast<uint32_t>(v.g) << 8) |
                   (static_cast<uint32_t>(v.b) << 16) |
                   (static_cast<uint32_t>(v.a) << 24);
        out.fog_flags = static_cast<uint32_t>(v.fog) |
                        (prim.iip ? (1u << 8) : 0u) |
                        (prim.fst ? (1u << 9) : 0u);
        return out;
    }
#endif

    inline void cpuPause() noexcept
    {
#if defined(__SSE2__) || defined(_M_X64) || defined(_M_IX86)
        _mm_pause();
#else
        std::this_thread::yield();
#endif
    }
} // namespace

struct GSVkRovBackend::AsyncState
{
#if defined(PS2X_HAS_RECOMP_ENGINE)
    static constexpr std::size_t kQueueCap = 8192u;
    static constexpr uint32_t kArenaSize = 16u * 1024u * 1024u;
    static constexpr uint32_t kArenaMask = kArenaSize - 1u;
    static constexpr int kMaxSpin = 128;
    static constexpr std::size_t kBatchFlushThreshold = 128u;

    enum class CmdKind : uint8_t
    {
        Submit = 0,
        LoadClut,
        BeginTransfer,
        UploadImage,
        ClearFramebuffer,
        TextureFlush,
    };

    struct ClutPayload
    {
        GSTex0Reg tex0;
        GSTexClutReg texclut;
    };

    struct AsyncCmd
    {
        CmdKind kind = CmdKind::Submit;
        uint32_t u0 = 0u;
        uint32_t u1 = 0u;
        union Payload
        {
            uint8_t empty;
            GSPrimitiveBatch batch;
            GSTransferCommand transfer;
            ClutPayload clut;
            GSContext clearCtx;
            Payload() noexcept : empty(0u) {}
        } p;
    };
    static_assert(std::is_trivially_copyable_v<AsyncCmd>,
                  "AsyncCmd must be trivially copyable for lock-free SpscRingQueue");

    std::unique_ptr<ps2::runtime::SpscRingQueue<AsyncCmd, kQueueCap>> queue;
    std::vector<uint8_t> arena;
    std::vector<uint8_t> wrapScratch;

    alignas(64) std::atomic<uint64_t> arenaWrite{0u};
    alignas(64) std::atomic<uint64_t> arenaRead{0u};
    alignas(64) std::atomic<uint64_t> published{0u};

    std::mutex wakeMtx;
    std::condition_variable wakeCv;

    alignas(64) std::atomic<uint32_t> producerWaiting{0u};
    std::mutex spaceMtx;
    std::condition_variable spaceCv;

    // Control mailbox for sync/host calls (keeps SPSC strictly single-producer EE -> GS)
    alignas(64) std::atomic<uint32_t> ctrlPending{0u};
    std::mutex ctrlCallMtx;
    std::mutex ctrlMtx;
    std::condition_variable ctrlDoneCv;
    const std::function<void()> *ctrlFn = nullptr;
    uint64_t ctrlTarget = 0u;
    std::exception_ptr ctrlException;
    bool ctrlDone = false;

    std::atomic<bool> stop{false};
    std::thread worker;

    alignas(64) std::atomic<uint64_t> wakeups{0u};
    alignas(64) std::atomic<uint64_t> backpressure{0u};
#ifndef NDEBUG
    std::atomic<uint32_t> producerActive{0u};
    struct ProducerGuard
    {
        std::atomic<uint32_t> &flag;
        explicit ProducerGuard(std::atomic<uint32_t> &f) noexcept : flag(f)
        {
            const uint32_t prev = flag.exchange(1u, std::memory_order_acq_rel);
            assert(prev == 0u && "GSVkRovBackend SPSC single-producer contract violated");
            (void)prev;
        }
        ~ProducerGuard() noexcept { flag.store(0u, std::memory_order_release); }
    };
#endif

    void wakeWorkerIfSleeping() noexcept
    {
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (queue->consumer_sleeping())
        {
            std::lock_guard<std::mutex> lk(wakeMtx);
            wakeCv.notify_one();
            wakeups.fetch_add(1u, std::memory_order_relaxed);
        }
    }

    void wakeProducerIfWaiting() noexcept
    {
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (producerWaiting.load(std::memory_order_relaxed) != 0u)
        {
            std::lock_guard<std::mutex> lk(spaceMtx);
            spaceCv.notify_one();
        }
    }

    void flushPublished() noexcept
    {
        const std::size_t n = queue->publish();
        if (n == 0u)
            return;
        const uint64_t total = published.load(std::memory_order_relaxed) + n;
        published.store(total, std::memory_order_release);
        wakeWorkerIfSleeping();
    }

    void enqueueCmd(const AsyncCmd &cmd)
    {
#ifndef NDEBUG
        ProducerGuard pg(producerActive);
#endif
        if (queue->try_push_staged(cmd))
        {
            if (queue->pending_staged() >= kBatchFlushThreshold)
                flushPublished();
            return;
        }
        flushPublished();
        backpressure.fetch_add(1u, std::memory_order_relaxed);
        wakeWorkerIfSleeping();
        int spins = 0;
        while (!queue->try_push_staged(cmd))
        {
            if (stop.load(std::memory_order_acquire))
                return;
            if (spins < kMaxSpin)
            {
                cpuPause();
                ++spins;
            }
            else
            {
                std::unique_lock<std::mutex> lk(spaceMtx);
                producerWaiting.store(1u, std::memory_order_relaxed);
                std::atomic_thread_fence(std::memory_order_seq_cst);
                if (!queue->try_push_staged(cmd))
                {
                    spaceCv.wait_for(lk, std::chrono::microseconds(200), [this] {
                        return queue->size_approx() < (kQueueCap - 64u) ||
                               stop.load(std::memory_order_acquire);
                    });
                }
                else
                {
                    producerWaiting.store(0u, std::memory_order_relaxed);
                    flushPublished();
                    return;
                }
                producerWaiting.store(0u, std::memory_order_relaxed);
            }
        }
        flushPublished();
    }

    bool enqueueUploadBytes(const uint8_t *data, uint32_t sizeBytes)
    {
        if (sizeBytes > kArenaSize / 2u)
            return false;
#ifndef NDEBUG
        ProducerGuard pg(producerActive);
#endif
        const uint64_t w = arenaWrite.load(std::memory_order_relaxed);
        int spins = 0;
        while (kArenaSize - (w - arenaRead.load(std::memory_order_acquire)) < sizeBytes)
        {
            if (stop.load(std::memory_order_acquire))
                return true;
            if (spins == 0)
            {
                flushPublished();
                backpressure.fetch_add(1u, std::memory_order_relaxed);
                wakeWorkerIfSleeping();
            }
            if (spins < kMaxSpin)
            {
                cpuPause();
                ++spins;
            }
            else
            {
                std::unique_lock<std::mutex> lk(spaceMtx);
                producerWaiting.store(1u, std::memory_order_relaxed);
                std::atomic_thread_fence(std::memory_order_seq_cst);
                if (kArenaSize - (w - arenaRead.load(std::memory_order_acquire)) < sizeBytes)
                {
                    spaceCv.wait_for(lk, std::chrono::microseconds(200), [this, w, sizeBytes] {
                        return (kArenaSize - (w - arenaRead.load(std::memory_order_acquire)) >= sizeBytes) ||
                               stop.load(std::memory_order_acquire);
                    });
                }
                producerWaiting.store(0u, std::memory_order_relaxed);
            }
        }

        const uint32_t off = static_cast<uint32_t>(w & kArenaMask);
        const uint32_t first = std::min(sizeBytes, kArenaSize - off);
        std::memcpy(arena.data() + off, data, first);
        if (first < sizeBytes)
            std::memcpy(arena.data(), data + first, sizeBytes - first);
        arenaWrite.store(w + sizeBytes, std::memory_order_release);

        AsyncCmd cmd{};
        cmd.kind = CmdKind::UploadImage;
        cmd.u0 = off;
        cmd.u1 = sizeBytes;
        if (queue->try_push_staged(cmd))
        {
            if (queue->pending_staged() >= kBatchFlushThreshold)
                flushPublished();
            return true;
        }
        flushPublished();
        backpressure.fetch_add(1u, std::memory_order_relaxed);
        wakeWorkerIfSleeping();
        int qSpins = 0;
        while (!queue->try_push_staged(cmd))
        {
            if (stop.load(std::memory_order_acquire))
                return true;
            if (qSpins < kMaxSpin)
            {
                cpuPause();
                ++qSpins;
            }
            else
            {
                std::unique_lock<std::mutex> lk(spaceMtx);
                producerWaiting.store(1u, std::memory_order_relaxed);
                std::atomic_thread_fence(std::memory_order_seq_cst);
                if (!queue->try_push_staged(cmd))
                {
                    spaceCv.wait_for(lk, std::chrono::microseconds(200), [this] {
                        return queue->size_approx() < (kQueueCap - 64u) ||
                               stop.load(std::memory_order_acquire);
                    });
                }
                else
                {
                    producerWaiting.store(0u, std::memory_order_relaxed);
                    flushPublished();
                    return true;
                }
                producerWaiting.store(0u, std::memory_order_relaxed);
            }
        }
        flushPublished();
        return true;
    }
#endif
};

GSVkRovBackend::GSVkRovBackend() = default;

GSVkRovBackend::~GSVkRovBackend()
{
    stopAsyncWorker();
#if defined(PS2X_HAS_RECOMP_ENGINE) && PS2_HAS_VULKAN_HEADERS
    if (m_renderer && m_renderer->is_initialized())
    {
        logTelemetry(true);
        m_renderer->shutdown();
    }
#endif
}

void GSVkRovBackend::startAsyncWorker()
{
#if defined(PS2X_HAS_RECOMP_ENGINE) && PS2_HAS_VULKAN_HEADERS
    if (m_async)
        return;
    auto st = std::make_unique<AsyncState>();
    st->queue = std::make_unique<ps2::runtime::SpscRingQueue<AsyncState::AsyncCmd, AsyncState::kQueueCap>>();
    st->arena.resize(AsyncState::kArenaSize);
    m_async = std::move(st);

    m_async->worker = std::thread([this] {
        AsyncState &a = *m_async;
        auto execCmd = [this, &a](const AsyncState::AsyncCmd &cmd) {
            switch (cmd.kind)
            {
            case AsyncState::CmdKind::Submit:
                submitImpl(cmd.p.batch);
                break;
            case AsyncState::CmdKind::LoadClut:
                loadClutImpl(cmd.p.clut.tex0, cmd.p.clut.texclut);
                break;
            case AsyncState::CmdKind::BeginTransfer:
                beginTransferImpl(cmd.p.transfer);
                break;
            case AsyncState::CmdKind::UploadImage:
            {
                const uint32_t off = cmd.u0;
                const uint32_t sz = cmd.u1;
                if (off + sz <= AsyncState::kArenaSize)
                {
                    uploadImageImpl(a.arena.data() + off, sz);
                }
                else
                {
                    a.wrapScratch.resize(sz);
                    const uint32_t first = AsyncState::kArenaSize - off;
                    std::memcpy(a.wrapScratch.data(), a.arena.data() + off, first);
                    std::memcpy(a.wrapScratch.data() + first, a.arena.data(), sz - first);
                    uploadImageImpl(a.wrapScratch.data(), sz);
                }
                const uint64_t r = a.arenaRead.load(std::memory_order_relaxed);
                a.arenaRead.store(r + sz, std::memory_order_release);
                break;
            }
            case AsyncState::CmdKind::ClearFramebuffer:
                (void)clearFramebufferImpl(cmd.p.clearCtx, cmd.u0);
                break;
            case AsyncState::CmdKind::TextureFlush:
                flushPendingHostUpload();
                break;
            }
        };

        AsyncState::AsyncCmd cmd{};
        uint64_t consumed = 0u;
        int spins = 0;
        for (;;)
        {
            uint32_t processed = 0u;
            while (a.queue->try_pop(cmd))
            {
                execCmd(cmd);
                ++consumed;
                ++processed;
                if ((processed & 31u) == 0u)
                {
                    a.wakeProducerIfWaiting();
                    if (a.ctrlPending.load(std::memory_order_acquire) != 0u &&
                        consumed >= a.ctrlTarget)
                    {
                        break;
                    }
                }
            }
            if (processed > 0u)
            {
                a.wakeProducerIfWaiting();
                spins = 0;
            }

            if (a.ctrlPending.load(std::memory_order_acquire) != 0u &&
                (consumed >= a.ctrlTarget || a.queue->empty()))
            {
                std::exception_ptr ex;
                if (a.ctrlFn)
                {
                    try
                    {
                        (*a.ctrlFn)();
                    }
                    catch (...)
                    {
                        ex = std::current_exception();
                    }
                }
                a.ctrlPending.store(0u, std::memory_order_release);
                {
                    std::lock_guard<std::mutex> lk(a.ctrlMtx);
                    a.ctrlException = ex;
                    a.ctrlDone = true;
                }
                a.ctrlDoneCv.notify_one();
                spins = 0;
                continue;
            }

            if (a.stop.load(std::memory_order_acquire))
            {
                if (a.queue->empty() && a.ctrlPending.load(std::memory_order_acquire) == 0u)
                    break;
                continue;
            }

            if (spins < AsyncState::kMaxSpin)
            {
                cpuPause();
                ++spins;
                continue;
            }

            {
                std::unique_lock<std::mutex> lk(a.wakeMtx);
                a.queue->set_consumer_sleeping(true);
                std::atomic_thread_fence(std::memory_order_seq_cst);
                if (a.queue->empty() &&
                    a.ctrlPending.load(std::memory_order_acquire) == 0u &&
                    !a.stop.load(std::memory_order_acquire))
                {
                    a.wakeCv.wait(lk, [&a] {
                        return !a.queue->empty() ||
                               a.ctrlPending.load(std::memory_order_acquire) != 0u ||
                               a.stop.load(std::memory_order_acquire);
                    });
                }
                a.queue->set_consumer_sleeping(false);
            }
            spins = 0;
        }
    });
#endif
}

void GSVkRovBackend::stopAsyncWorker()
{
#if defined(PS2X_HAS_RECOMP_ENGINE) && PS2_HAS_VULKAN_HEADERS
    if (!m_async)
        return;
    m_async->flushPublished();
    m_async->stop.store(true, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(m_async->wakeMtx);
        m_async->wakeCv.notify_all();
    }
    {
        std::lock_guard<std::mutex> lk(m_async->spaceMtx);
        m_async->spaceCv.notify_all();
    }
    if (m_async->worker.joinable())
        m_async->worker.join();
    m_async.reset();
#endif
}

void GSVkRovBackend::runOnWorkerSync(const std::function<void()> &fn) const
{
#if defined(PS2X_HAS_RECOMP_ENGINE) && PS2_HAS_VULKAN_HEADERS
    if (!m_async || !m_async->worker.joinable() ||
        std::this_thread::get_id() == m_async->worker.get_id())
    {
        fn();
        return;
    }
    std::exception_ptr ex;
    {
        std::lock_guard<std::mutex> callLk(m_async->ctrlCallMtx);
        std::unique_lock<std::mutex> lk(m_async->ctrlMtx);
        m_async->ctrlFn = &fn;
        m_async->ctrlTarget = m_async->published.load(std::memory_order_acquire);
        m_async->ctrlException = nullptr;
        m_async->ctrlDone = false;
        m_async->ctrlPending.store(1u, std::memory_order_release);
        m_async->wakeWorkerIfSleeping();
        m_async->ctrlDoneCv.wait(lk, [this] { return m_async->ctrlDone; });
        ex = m_async->ctrlException;
        m_async->ctrlException = nullptr;
        m_async->ctrlFn = nullptr;
    }
    if (ex)
        std::rethrow_exception(ex);
#else
    fn();
#endif
}

std::unique_ptr<GSVkRovBackend> GSVkRovBackend::CreateIfAvailable(std::string *outReason)
{
    auto backend = std::make_unique<GSVkRovBackend>();
    if (!backend->initRenderer(outReason))
        return nullptr;
    return backend;
}

bool GSVkRovBackend::initRenderer(std::string *outReason)
{
#if !defined(PS2X_HAS_RECOMP_ENGINE) || !PS2_HAS_VULKAN_HEADERS
    if (outReason)
        *outReason = "ps2_recomp_engine Vulkan ROV renderer not compiled in";
    return false;
#else
    const char *shEnv = std::getenv("PS2X_VU1_SHADOW_FLOAT");
    m_useShadowFloat = (shEnv && shEnv[0] == '1');
    const char *valEnv = std::getenv("PS2X_VK_VALIDATION");
    m_validationEnabled = (valEnv && valEnv[0] == '1');
    const char *asyncEnv = std::getenv("PS2X_ASYNC_GS");
    m_asyncGsEnabled = (asyncEnv && asyncEnv[0] == '1');
    const char *fastRopEnv = std::getenv("PS2X_GS_FAST_ROP");
    const bool fastRopEnabled = !(fastRopEnv && fastRopEnv[0] == '0');

    ps2::gs_vk::VkGsRendererConfig cfg{};
    cfg.fb_width = 640u;
    cfg.fb_height = 448u;
    cfg.upscale_factor = 1.0f;
    cfg.widescreen_aspect = 1.0f;
    cfg.enable_validation = m_validationEnabled;
    cfg.enable_fast_rop = fastRopEnabled;
    cfg.host_instance_extensions = ps2gsGetHostVulkanInstanceExtensions();
    cfg.enable_swapchain = !cfg.host_instance_extensions.empty();
    cfg.headless = !cfg.enable_swapchain;

    m_renderer = std::make_unique<ps2::gs_vk::VkGsRenderer>();
    if (!m_renderer->init(cfg))
    {
        if (outReason)
            *outReason = "VkGsRenderer::init failed";
        m_renderer.reset();
        return false;
    }
    if (!m_renderer->supports_fragment_interlock())
    {
        if (outReason)
            *outReason = "GPU lacks VK_EXT_fragment_shader_interlock required by vk_rov";
        m_renderer->shutdown();
        m_renderer.reset();
        return false;
    }

    m_deviceName = m_renderer->device_name();
    m_hostContext.instance = reinterpret_cast<void *>(m_renderer->vk_instance());
    m_hostContext.physicalDevice = reinterpret_cast<void *>(m_renderer->vk_physical_device());
    m_hostContext.device = reinterpret_cast<void *>(m_renderer->vk_device());
    m_hostContext.queue = reinterpret_cast<void *>(m_renderer->vk_queue());
    m_hostContext.queueFamily = m_renderer->vk_queue_family();
    m_hostContext.getInstanceProcAddr = reinterpret_cast<void *>(&vkGetInstanceProcAddr);
    m_hostContext.queueLock = &m_renderer->queue_mutex();
    m_hostContext.swapchainEnabled = m_renderer->swapchain_enabled();
    m_hostContext.pipelinedPresent = true;

    if (m_asyncGsEnabled)
        startAsyncWorker();

    std::fprintf(stderr,
                 "[GS] backend=vk_rov (%s, interlock=%d, fast_rop=%d, dual_src=%d, swapchain=%d, shadow_float=%d, async_gs=%d, validation=%d)\n",
                 m_deviceName.c_str(),
                 m_renderer->supports_fragment_interlock() ? 1 : 0,
                 m_renderer->fast_rop_enabled() ? 1 : 0,
                 m_renderer->supports_dual_src_blend() ? 1 : 0,
                 m_renderer->swapchain_enabled() ? 1 : 0,
                 m_useShadowFloat ? 1 : 0,
                 m_asyncGsEnabled ? 1 : 0,
                 m_validationEnabled ? 1 : 0);
    return true;
#endif
}

void GSVkRovBackend::Initialize(uint8_t *vram, uint32_t vramSize)
{
    auto exec = [&] {
        std::lock_guard<std::recursive_mutex> lk(m_mutex);
        m_vram = vram;
        m_vramSize = vramSize;
        m_cpuMirror.Initialize(vram, vramSize);
        resetLazyCpuState();
#if defined(PS2X_HAS_RECOMP_ENGINE) && PS2_HAS_VULKAN_HEADERS
        if (m_renderer && m_renderer->is_initialized() && vram && vramSize > 0u)
        {
            (void)m_renderer->upload_vram_raw(vram, vramSize);
        }
#endif
    };
    if (m_asyncGsEnabled && m_async)
        runOnWorkerSync(exec);
    else
        exec();
}

void GSVkRovBackend::Reset()
{
    auto exec = [&] {
        std::lock_guard<std::recursive_mutex> lk(m_mutex);
        m_cpuMirror.Reset();
        m_uploadAccum.clear();
        m_expectedUploadBytes = 0u;
        m_activeTransfer = {};
        resetLazyCpuState();
#if defined(PS2X_HAS_RECOMP_ENGINE) && PS2_HAS_VULKAN_HEADERS
        if (m_renderer && m_renderer->is_initialized())
        {
            m_renderer->reset_hd_caches();
            m_renderer->begin_batch();
            if (m_vram && m_vramSize > 0u)
                (void)m_renderer->upload_vram_raw(m_vram, m_vramSize);
        }
#endif
    };
    if (m_asyncGsEnabled && m_async)
        runOnWorkerSync(exec);
    else
        exec();
}

void GSVkRovBackend::SetRenderScale(uint32_t scale, GSScaleMode mode)
{
    (void)mode;
    const uint32_t clamped = std::clamp(scale, 1u, 8u);
    auto exec = [&] {
        std::lock_guard<std::recursive_mutex> lk(m_mutex);
        m_scale.store(clamped, std::memory_order_relaxed);
#if defined(PS2X_HAS_RECOMP_ENGINE) && PS2_HAS_VULKAN_HEADERS
        if (m_renderer && m_renderer->is_initialized())
        {
            m_renderer->set_upscale_factor(static_cast<float>(clamped));
        }
#endif
    };
    if (m_asyncGsEnabled && m_async)
        runOnWorkerSync(exec);
    else
        exec();
}

void GSVkRovBackend::resetLazyCpuState()
{
    m_cpuStalePages.reset();
    m_transferState = {};
    m_rateInitialized = false;
    m_lastGuestVps = 0.0;
    m_lastPresentsPerSec = 0.0;
}

void GSVkRovBackend::materializeCpuVram(const std::bitset<512> &needPages) const
{
    flushPendingHostUpload();
    if (!(m_cpuStalePages & needPages).any())
        return;
#if defined(PS2X_HAS_RECOMP_ENGINE) && PS2_HAS_VULKAN_HEADERS
    if (!m_vram || m_vramSize == 0u || !m_renderer || !m_renderer->is_initialized())
        return;
    m_readbackScratch.resize(m_vramSize);
    if (!m_renderer->download_vram_raw(m_readbackScratch.data(), m_vramSize))
        return;
    for (size_t p = 0u; p < 512u; ++p)
    {
        if (!m_cpuStalePages.test(p))
            continue;
        const size_t ofs = p * 8192u;
        if (ofs >= m_vramSize)
            break;
        const size_t len = std::min<size_t>(8192u, m_vramSize - ofs);
        std::memcpy(m_vram + ofs, m_readbackScratch.data() + ofs, len);
    }
    m_cpuStalePages.reset();
    ++m_vramReadbacks;
#endif
}

void GSVkRovBackend::loadClutImpl(const GSTex0Reg &tex0, const GSTexClutReg &texclut)
{
#if defined(PS2X_HAS_RECOMP_ENGINE) && PS2_HAS_VULKAN_HEADERS
    // shortcut: VkGsRenderer reads CLUTs directly from vram_ssbo_; skip mirroring m_cpuMirror.m_clut when GPU is active, upgrade if cross-backend save into CPU backend needs cached CLUT.
    if (m_renderer && m_renderer->is_initialized())
        return;
#endif
    m_cpuMirror.LoadClut(tex0, texclut);
}

void GSVkRovBackend::LoadClut(const GSTex0Reg &tex0, const GSTexClutReg &texclut)
{
#if defined(PS2X_HAS_RECOMP_ENGINE) && PS2_HAS_VULKAN_HEADERS
    if (m_asyncGsEnabled && m_async)
    {
        AsyncState::AsyncCmd cmd{};
        cmd.kind = AsyncState::CmdKind::LoadClut;
        cmd.p.clut = AsyncState::ClutPayload{tex0, texclut};
        m_async->enqueueCmd(cmd);
        return;
    }
#endif
    std::lock_guard<std::recursive_mutex> lk(m_mutex);
    loadClutImpl(tex0, texclut);
}

void GSVkRovBackend::flushPendingHostUpload() const
{
#if defined(PS2X_HAS_RECOMP_ENGINE) && PS2_HAS_VULKAN_HEADERS
    if (!m_uploadAccum.empty() && m_renderer && m_renderer->is_initialized() && m_activeTransfer.direction == 0u)
    {
        const auto &bb = m_activeTransfer.bitbltbuf;
        const auto &tp = m_activeTransfer.trxpos;
        const auto &tr = m_activeTransfer.trxreg;
        if (tr.rrw > 0u && tr.rrh > 0u)
        {
            // Garante que gs_swizzle_upload.comp nunca leia fora dos limites em uploads parciais
            if (m_expectedUploadBytes > m_uploadAccum.size() && m_expectedUploadBytes <= 8u * 1024u * 1024u)
            {
                m_uploadAccum.resize(m_expectedUploadBytes, 0u);
            }
            if (m_renderer->upload_vram_swizzled(
                    bb.dbp, bb.dbw, bb.dpsm, tp.dsax, tp.dsay, tr.rrw, tr.rrh,
                    m_uploadAccum.data(), m_uploadAccum.size()))
            {
                m_cpuStalePages |= rectVramPages(bb.dbp, bb.dbw, bb.dpsm, tp.dsax, tp.dsay, tr.rrw, tr.rrh);
            }
        }
    }
#endif
    m_uploadAccum.clear();
    m_expectedUploadBytes = 0u;
}

void GSVkRovBackend::beginTransferImpl(const GSTransferCommand &command)
{
    flushPendingHostUpload();
    m_activeTransfer = command;
    const uint32_t totalPx32 = static_cast<uint32_t>(command.trxreg.rrw) * static_cast<uint32_t>(command.trxreg.rrh);
    m_transferState = GSTransferSnapshot{
        command.trxpos.dsax, command.trxpos.dsay, totalPx32, 0u, command.direction, 0u};

#if defined(PS2X_HAS_RECOMP_ENGINE) && PS2_HAS_VULKAN_HEADERS
    const bool hasGpu = (m_renderer && m_renderer->is_initialized());
#else
    const bool hasGpu = false;
#endif

    if (command.direction == 0u)
    {
        uint32_t den = 1u;
        const uint32_t num = bytesPerPixelNumDen(command.bitbltbuf.dpsm, den);
        const uint64_t totalPx = static_cast<uint64_t>(command.trxreg.rrw) * command.trxreg.rrh;
        m_expectedUploadBytes = static_cast<uint32_t>((totalPx * num + den - 1u) / den);
        m_uploadAccum.clear();
        if (m_expectedUploadBytes > 0u && m_expectedUploadBytes <= 8u * 1024u * 1024u)
            m_uploadAccum.reserve(m_expectedUploadBytes);
        if (!hasGpu)
        {
            m_cpuMirror.BeginTransfer(command);
            m_transferState = m_cpuMirror.GetTransferSnapshot();
        }
    }
    else if (command.direction == 1u)
    {
        const auto &bb = command.bitbltbuf;
        const auto &tp = command.trxpos;
        const auto &tr = command.trxreg;
        materializeCpuVram(rectVramPages(bb.sbp, bb.sbw, bb.spsm, tp.ssax, tp.ssay, tr.rrw, tr.rrh));
        m_cpuMirror.BeginTransfer(command);
        m_transferState = m_cpuMirror.GetTransferSnapshot();
    }
    else if (command.direction == 2u)
    {
        const auto &bb = command.bitbltbuf;
        const auto &tp = command.trxpos;
        const auto &tr = command.trxreg;
        if (totalPx32 == 0u || isNoopLocalToLocal(command))
        {
            m_transferState.copiedPixels = totalPx32;
            m_transferState.direction = 3u;
            return;
        }
#if defined(PS2X_HAS_RECOMP_ENGINE) && PS2_HAS_VULKAN_HEADERS
        if (hasGpu)
        {
            const bool linearStream = isLinearPageStreamCt32(command);
            bool handledHd = false;
            const bool gpuOk = m_renderer->copy_vram_local_to_local(
                bb.sbp, bb.sbw, bb.spsm, tp.ssax, tp.ssay,
                bb.dbp, bb.dbw, bb.dpsm, tp.dsax, tp.dsay,
                tr.rrw, tr.rrh, &handledHd);
            if (gpuOk && linearStream)
            {
                m_cpuStalePages |= rectVramPages(bb.dbp, bb.dbw, bb.dpsm, tp.dsax, tp.dsay, tr.rrw, tr.rrh);
                m_transferState.copiedPixels = totalPx32;
                m_transferState.direction = 3u;
                return;
            }
            if (gpuOk && handledHd)
            {
                m_transferState.copiedPixels = totalPx32;
                m_transferState.direction = 3u;
                return;
            }
        }
#endif
        // shortcut: non-linear 1x-only TRXDIR=2 uses lazy CPU mirror + per-page GPU upload; move to compute shader if a game runs it hot.
        const auto srcPages = rectVramPages(bb.sbp, bb.sbw, bb.spsm, tp.ssax, tp.ssay, tr.rrw, tr.rrh);
        const auto dstPages = rectVramPages(bb.dbp, bb.dbw, bb.dpsm, tp.dsax, tp.dsay, tr.rrw, tr.rrh);
        if (hasGpu)
            materializeCpuVram(srcPages | dstPages);
        m_cpuMirror.BeginTransfer(command);
        m_transferState = m_cpuMirror.GetTransferSnapshot();
#if defined(PS2X_HAS_RECOMP_ENGINE) && PS2_HAS_VULKAN_HEADERS
        if (hasGpu && m_vram && m_vramSize > 0u)
        {
            ps2::gs_vk::VkGsRenderer::PageMask pm{};
            for (uint32_t p = 0u; p < 512u; ++p)
            {
                if (dstPages.test(p))
                    pm.set(p);
            }
            if (m_renderer->upload_vram_pages(m_vram, m_vramSize, pm))
                m_cpuStalePages &= ~dstPages;
        }
#endif
    }
    else if (!hasGpu)
    {
        m_cpuMirror.BeginTransfer(command);
        m_transferState = m_cpuMirror.GetTransferSnapshot();
    }
}

void GSVkRovBackend::BeginTransfer(const GSTransferCommand &command)
{
#if defined(PS2X_HAS_RECOMP_ENGINE) && PS2_HAS_VULKAN_HEADERS
    if (m_asyncGsEnabled && m_async)
    {
        AsyncState::AsyncCmd cmd{};
        cmd.kind = AsyncState::CmdKind::BeginTransfer;
        cmd.p.transfer = command;
        m_async->enqueueCmd(cmd);
        return;
    }
#endif
    std::lock_guard<std::recursive_mutex> lk(m_mutex);
    beginTransferImpl(command);
}

void GSVkRovBackend::uploadImageImpl(const uint8_t *data, uint32_t sizeBytes)
{
#if defined(PS2X_HAS_RECOMP_ENGINE) && PS2_HAS_VULKAN_HEADERS
    if (!m_renderer || !m_renderer->is_initialized())
    {
        m_cpuMirror.UploadImage(data, sizeBytes);
        m_transferState = m_cpuMirror.GetTransferSnapshot();
        return;
    }
#else
    m_cpuMirror.UploadImage(data, sizeBytes);
    m_transferState = m_cpuMirror.GetTransferSnapshot();
    return;
#endif
    if (!data || sizeBytes == 0u || m_activeTransfer.direction != 0u || m_transferState.direction != 0u)
        return;

    const uint32_t rrw = m_activeTransfer.trxreg.rrw;
    if (rrw > 0u && m_transferState.totalPixels > 0u)
    {
        uint32_t den = 1u;
        const uint32_t num = bytesPerPixelNumDen(m_activeTransfer.bitbltbuf.dpsm, den);
        const uint64_t availPx = (static_cast<uint64_t>(sizeBytes) * den) / num;
        const uint32_t remPx = m_transferState.totalPixels - m_transferState.copiedPixels;
        const uint32_t stepPx = static_cast<uint32_t>(std::min<uint64_t>(availPx, remPx));
        m_transferState.copiedPixels += stepPx;
        if (m_transferState.copiedPixels >= m_transferState.totalPixels)
        {
            m_transferState.direction = 3u;
            m_transferState.totalPixels = 0u;
        }
        else
        {
            const uint32_t rel = (m_transferState.x - m_activeTransfer.trxpos.dsax) + stepPx;
            m_transferState.x = m_activeTransfer.trxpos.dsax + (rel % rrw);
            m_transferState.y += rel / rrw;
        }
    }

    const size_t oldSz = m_uploadAccum.size();
    if (oldSz + sizeBytes <= 8u * 1024u * 1024u)
    {
        m_uploadAccum.insert(m_uploadAccum.end(), data, data + sizeBytes);
    }
    if (m_expectedUploadBytes > 0u && m_uploadAccum.size() >= m_expectedUploadBytes)
    {
        flushPendingHostUpload();
    }
}

void GSVkRovBackend::UploadImage(const uint8_t *data, uint32_t sizeBytes)
{
    if (!data || sizeBytes == 0u)
        return;
#if defined(PS2X_HAS_RECOMP_ENGINE) && PS2_HAS_VULKAN_HEADERS
    if (m_asyncGsEnabled && m_async)
    {
        if (!m_async->enqueueUploadBytes(data, sizeBytes))
        {
            m_async->flushPublished();
            runOnWorkerSync([this, data, sizeBytes] { uploadImageImpl(data, sizeBytes); });
        }
        return;
    }
#endif
    std::lock_guard<std::recursive_mutex> lk(m_mutex);
    uploadImageImpl(data, sizeBytes);
}

void GSVkRovBackend::submitImpl(const GSPrimitiveBatch &batch)
{
#if defined(PS2X_HAS_RECOMP_ENGINE) && PS2_HAS_VULKAN_HEADERS
    if (!m_renderer || !m_renderer->is_initialized() || batch.vertexCount == 0u)
        return;

    flushPendingHostUpload();

    const auto &st = batch.state;
    const auto &fr = st.context.frame;
    const auto &zb = st.context.zbuf;
    const uint32_t fbW = (fr.fbw > 0u) ? (fr.fbw * 64u) : m_lastDispW;
    const uint32_t fbH = std::max<uint32_t>({m_lastDispH, 448u, static_cast<uint32_t>(st.context.scissor.y1) + 1u});

    if (!m_renderer->select_framebuffer(fr.fbp * 32u, fr.fbw, fr.psm, zb.zbp * 32u, fbW, fbH, zb.psm))
        return;

    uint32_t texId = 0u;
    uint32_t samplerId = 0u;
    uint32_t texW = 1u;
    uint32_t texH = 1u;
    bool isRtt = false;
    uint32_t rttOffX = 0u, rttOffY = 0u, rttW = 1u, rttH = 1u;
    uint32_t origTexW = 1u, origTexH = 1u;
    if (st.prim.tme)
    {
        const auto &t0 = st.context.tex0;
        origTexW = texW = std::clamp<uint32_t>(1u << std::min<uint32_t>(t0.tw, 10u), 1u, 1024u);
        origTexH = texH = std::clamp<uint32_t>(1u << std::min<uint32_t>(t0.th, 10u), 1u, 1024u);
        const uint32_t texaPacked = static_cast<uint32_t>(st.texa.ta0) |
                                    (static_cast<uint32_t>(st.texa.ta1) << 8) |
                                    (st.texa.aem ? (1u << 16) : 0u);
        texId = m_renderer->resolve_texture(
            t0.tbp0, t0.tbw, t0.psm, t0.cbp, t0.cpsm, t0.csm, t0.csa,
            texaPacked, texW, texH, isRtt, &rttOffX, &rttOffY, &rttW, &rttH);
        if (isRtt)
        {
            texW = rttW;
            texH = rttH;
        }
        const uint32_t wms = static_cast<uint32_t>(st.context.clamp & 3ull);
        const uint32_t wmt = static_cast<uint32_t>((st.context.clamp >> 2) & 3ull);
        const bool repeat = !isRtt && (wms == 0u || wmt == 0u);
        const bool linear = st.linearFilter && (m_texFilter.load(std::memory_order_relaxed) != GSTexFilter::Nearest);
        samplerId = (repeat ? 2u : 0u) | (linear ? 1u : 0u);
    }

    ps2::gs_vk::GsContextRegs regs = translateDrawState(st);
    if (isRtt && (rttOffX != 0u || rttOffY != 0u))
    {
        const uint32_t wms = regs.clamp_region[0] & 3u;
        const uint32_t wmt = (regs.clamp_region[0] >> 2) & 3u;
        if (wms == 2u)
        {
            const uint32_t minu = std::min(((regs.clamp_region[0] >> 4) & 0x3FFu) + rttOffX, 0x3FFu);
            const uint32_t maxu = std::min(((regs.clamp_region[0] >> 14) & 0x3FFu) + rttOffX, 0x3FFu);
            regs.clamp_region[0] = (regs.clamp_region[0] & 0xFu) | (minu << 4) | (maxu << 14);
        }
        if (wmt == 2u)
        {
            const uint32_t minv = std::min((regs.clamp_region[1] & 0x3FFu) + rttOffY, 0x3FFu);
            const uint32_t maxv = std::min(((regs.clamp_region[1] >> 10) & 0x3FFu) + rttOffY, 0x3FFu);
            regs.clamp_region[1] = minv | (maxv << 10);
        }
    }
    auto applyRttCoords = [&](ps2::gs_vk::GsVertexHighRes &v) {
        if (!isRtt || !st.prim.tme)
            return;
        if (st.prim.fst)
        {
            v.st[0] += static_cast<float>(rttOffX);
            v.st[1] += static_cast<float>(rttOffY);
        }
        else
        {
            v.st[0] = (v.st[0] * static_cast<float>(origTexW) + static_cast<float>(rttOffX) * v.q) / static_cast<float>(rttW);
            v.st[1] = (v.st[1] * static_cast<float>(origTexH) + static_cast<float>(rttOffY) * v.q) / static_cast<float>(rttH);
        }
    };
    const float xyoffX = static_cast<float>(st.context.xyoffset.ofx) * (1.0f / 16.0f);
    const float xyoffY = static_cast<float>(st.context.xyoffset.ofy) * (1.0f / 16.0f);

    if (st.prim.type == GS_PRIM_SPRITE && batch.vertexCount >= 2u)
    {
        auto v0 = translateVertex(batch.vertices[0], batch.vertexSources[0], st.prim, m_useShadowFloat);
        auto v1 = translateVertex(batch.vertices[1], batch.vertexSources[1], st.prim, m_useShadowFloat);
        applyRttCoords(v0);
        applyRttCoords(v1);
        m_renderer->submit_sprite(regs, v0, v1, xyoffX, xyoffY, texId, samplerId, 0u, texW, texH);
    }
    else if (batch.vertexCount >= 3u)
    {
        auto v0 = translateVertex(batch.vertices[0], batch.vertexSources[0], st.prim, m_useShadowFloat);
        auto v1 = translateVertex(batch.vertices[1], batch.vertexSources[1], st.prim, m_useShadowFloat);
        auto v2 = translateVertex(batch.vertices[2], batch.vertexSources[2], st.prim, m_useShadowFloat);
        applyRttCoords(v0);
        applyRttCoords(v1);
        applyRttCoords(v2);
        m_renderer->submit_triangle(regs, v0, v1, v2, xyoffX, xyoffY, texId, samplerId, 0u, texW, texH);
    }
    else if (batch.vertexCount == 2u)
    {
        // Expande linha em quad fino de 1 px (sem Geometry Shader)
        auto v0 = translateVertex(batch.vertices[0], batch.vertexSources[0], st.prim, m_useShadowFloat);
        auto v1 = translateVertex(batch.vertices[1], batch.vertexSources[1], st.prim, m_useShadowFloat);
        applyRttCoords(v0);
        applyRttCoords(v1);
        auto v2 = v1;
        auto v3 = v0;
        const float dx = v1.pos_xy[0] - v0.pos_xy[0];
        const float dy = v1.pos_xy[1] - v0.pos_xy[1];
        if (std::fabs(dx) >= std::fabs(dy))
        {
            v2.pos_xy[1] += 1.0f;
            v3.pos_xy[1] += 1.0f;
        }
        else
        {
            v2.pos_xy[0] += 1.0f;
            v3.pos_xy[0] += 1.0f;
        }
        m_renderer->submit_triangle(regs, v0, v1, v2, xyoffX, xyoffY, texId, samplerId, 0u, texW, texH);
        m_renderer->submit_triangle(regs, v0, v2, v3, xyoffX, xyoffY, texId, samplerId, 0u, texW, texH);
    }
    else if (batch.vertexCount == 1u)
    {
        // GS_PRIM_POINT -> sprite 1x1 sem Geometry Shader
        auto v0 = translateVertex(batch.vertices[0], batch.vertexSources[0], st.prim, m_useShadowFloat);
        applyRttCoords(v0);
        auto v1 = v0;
        v1.pos_xy[0] += 1.0f;
        v1.pos_xy[1] += 1.0f;
        m_renderer->submit_sprite(regs, v0, v1, xyoffX, xyoffY, texId, samplerId, 0u, texW, texH);
    }
#else
    (void)batch;
#endif
}

void GSVkRovBackend::Submit(const GSPrimitiveBatch &batch)
{
    if (batch.vertexCount == 0u)
        return;
#if defined(PS2X_HAS_RECOMP_ENGINE) && PS2_HAS_VULKAN_HEADERS
    if (m_asyncGsEnabled && m_async)
    {
        AsyncState::AsyncCmd cmd{};
        cmd.kind = AsyncState::CmdKind::Submit;
        cmd.p.batch = batch;
        m_async->enqueueCmd(cmd);
        return;
    }
#endif
    std::lock_guard<std::recursive_mutex> lk(m_mutex);
    submitImpl(batch);
}

void GSVkRovBackend::Flush()
{
#if defined(PS2X_HAS_RECOMP_ENGINE) && PS2_HAS_VULKAN_HEADERS
    if (m_asyncGsEnabled && m_async)
    {
        m_async->flushPublished();
        return;
    }
#endif
    std::lock_guard<std::recursive_mutex> lk(m_mutex);
    flushPendingHostUpload();
}

void GSVkRovBackend::TextureFlush()
{
#if defined(PS2X_HAS_RECOMP_ENGINE) && PS2_HAS_VULKAN_HEADERS
    if (m_asyncGsEnabled && m_async)
    {
        AsyncState::AsyncCmd cmd{};
        cmd.kind = AsyncState::CmdKind::TextureFlush;
        m_async->enqueueCmd(cmd);
        return;
    }
#endif
    std::lock_guard<std::recursive_mutex> lk(m_mutex);
    flushPendingHostUpload();
}

void GSVkRovBackend::Sync(GSSyncReason reason)
{
    if (m_asyncGsEnabled && m_async)
    {
        // Presentation chama Present/PresentGpu logo em seguida, que já drena via runOnWorkerSync.
        if (reason == GSSyncReason::Presentation)
            return;
        runOnWorkerSync([this, reason] {
            flushPendingHostUpload();
#if defined(PS2X_HAS_RECOMP_ENGINE) && PS2_HAS_VULKAN_HEADERS
            if (reason == GSSyncReason::Reset && m_renderer && m_renderer->is_initialized())
                m_renderer->wait_idle();
#else
            (void)reason;
#endif
        });
        return;
    }
    std::lock_guard<std::recursive_mutex> lk(m_mutex);
    flushPendingHostUpload();
#if defined(PS2X_HAS_RECOMP_ENGINE) && PS2_HAS_VULKAN_HEADERS
    if (reason == GSSyncReason::Reset && m_renderer && m_renderer->is_initialized())
    {
        m_renderer->wait_idle();
    }
#else
    (void)reason;
#endif
}

PresentationFrame GSVkRovBackend::Present(const GSPresentationRequest &request)
{
    auto exec = [this, &request] {
        materializeCpuVram(allVramPages());
        m_cpuMirror.TextureFlush();
        return m_cpuMirror.Present(request);
    };
    if (m_asyncGsEnabled && m_async)
    {
        PresentationFrame frame{};
        runOnWorkerSync([&exec, &frame] { frame = exec(); });
        return frame;
    }
    std::lock_guard<std::recursive_mutex> lk(m_mutex);
    return exec();
}

PresentationFrame GSVkRovBackend::PresentWithCommit(const GSPresentationRequest &request,
                                                    CommitCallback onCommitted, void *commitCtx)
{
    if (!ManagesOwnAsyncWorker())
        ps2gs_internal::drainAsyncForBackend(this);
    auto frame = Present(request);
    if (onCommitted)
        onCommitted(commitCtx);
    return frame;
}

bool GSVkRovBackend::PresentGpuWithCommit(const GSPresentationRequest &request, GSGpuFrame &out,
                                          CommitCallback onCommitted, void *commitCtx)
{
    if (!ManagesOwnAsyncWorker())
        ps2gs_internal::drainAsyncForBackend(this);
    const bool ok = PresentGpu(request, out);
    if (onCommitted)
        onCommitted(commitCtx);
    return ok;
}

bool GSVkRovBackend::presentGpuImpl(const GSPresentationRequest &request, GSGpuFrame &out)
{
    out = GSGpuFrame{};
#if !defined(PS2X_HAS_RECOMP_ENGINE) || !PS2_HAS_VULKAN_HEADERS
    (void)request;
    return false;
#else
    if (!m_renderer || !m_renderer->is_initialized())
        return false;

    flushPendingHostUpload();

    uint32_t dispFbp = 0, dispFbw = 8, dispPsm = 0, dispW = 512, dispH = 448;
    decodeDisplayMode(request, dispFbp, dispFbw, dispPsm, dispW, dispH);
    if (request.hasPreferredSource && (request.preferredDestFbp * 32u) == dispFbp &&
        (request.preferredSource.fbw != 0u || request.preferredSource.fbp != dispFbp))
    {
        // preferredSource.fbp vem de tex0.tbp0 (já em blocos de 256 B)
        dispFbp = request.preferredSource.fbp;
        if (request.preferredSource.fbw > 0u)
            dispFbw = request.preferredSource.fbw;
        dispPsm = request.preferredSource.psm;
    }
    m_lastDispW = dispW;
    m_lastDispH = dispH;

    VkImage img = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    uint32_t outW = 0, outH = 0;
    if (!m_renderer->prepare_present_frame(dispFbp, dispFbw, dispPsm, dispW, dispH, img, view, outW, outH))
        return false;

    out.image = reinterpret_cast<uint64_t>(img);
    // Deixa imageView=0 para que PS2VkPresenter faça cópia rápida GPU->GPU para seu próprio `scene`
    // (evita empréstimo de directScene across !freshField frames enquanto o ring de 2 slots gira).
    (void)view;
    out.imageView = 0u;
    out.imageCapW = outW;
    out.imageCapH = outH;
    out.width = outW;
    out.height = outH;
    out.rowPixels = outW;
    out.nativeWidth = dispW;
    out.nativeHeight = dispH;
    out.scale = m_scale.load(std::memory_order_relaxed);
    out.displayFbp = dispFbp;
    out.sourceFbp = dispFbp;
    out.usedPreferred = request.hasPreferredSource;
    out.movie = request.movie;
    out.smode2 = request.smode2;
    out.vsyncTick = request.vsyncTick;
    out.fieldMode = ((request.smode2 & 1ull) != 0ull) && ((request.smode2 & 2ull) == 0ull);
    out.oddField = (request.vsyncTick & 1ull) != 0ull;

    ++m_presentCount;
    m_lastPresentTick = request.vsyncTick;
    const auto now = std::chrono::steady_clock::now();
    if (!m_rateInitialized)
    {
        m_rateStartTime = now;
        m_rateStartTick = request.vsyncTick;
        m_ratePresents = 0u;
        m_rateInitialized = true;
    }
    else
    {
        ++m_ratePresents;
        const double secs = std::chrono::duration<double>(now - m_rateStartTime).count();
        if (secs >= 0.25)
        {
            m_lastPresentsPerSec = static_cast<double>(m_ratePresents) / secs;
            const uint64_t dTick = (request.vsyncTick >= m_rateStartTick) ? (request.vsyncTick - m_rateStartTick) : 0u;
            m_lastGuestVps = static_cast<double>(dTick) / secs;
            m_rateStartTime = now;
            m_rateStartTick = request.vsyncTick;
            m_ratePresents = 0u;
        }
    }
    logTelemetry(false);
    return true;
#endif
}

bool GSVkRovBackend::PresentGpu(const GSPresentationRequest &request, GSGpuFrame &out)
{
    if (m_asyncGsEnabled && m_async)
    {
        bool ok = false;
        runOnWorkerSync([this, &request, &out, &ok] {
            ok = presentGpuImpl(request, out);
        });
        return ok;
    }
    std::lock_guard<std::recursive_mutex> lk(m_mutex);
    return presentGpuImpl(request, out);
}

const GSHostGpuContext *GSVkRovBackend::HostGpuContext() const
{
    return m_hostContext.device ? &m_hostContext : nullptr;
}

bool GSVkRovBackend::ManagesOwnAsyncWorker() const
{
    return m_asyncGsEnabled && (m_async != nullptr);
}

bool GSVkRovBackend::clearFramebufferImpl(const GSContext &context, uint32_t rgba)
{
#if defined(PS2X_HAS_RECOMP_ENGINE) && PS2_HAS_VULKAN_HEADERS
    if (m_renderer && m_renderer->is_initialized())
    {
        const uint32_t fbW = (context.frame.fbw > 0u) ? (context.frame.fbw * 64u) : m_lastDispW;
        const uint32_t fbH = std::max<uint32_t>({m_lastDispH, 448u, static_cast<uint32_t>(context.scissor.y1) + 1u});
        if (!m_renderer->select_framebuffer(context.frame.fbp * 32u, context.frame.fbw, context.frame.psm, context.zbuf.zbp * 32u, fbW, fbH, context.zbuf.psm))
            return false;
        const bool fullScissor = (context.scissor.x0 == 0u && context.scissor.y0 == 0u &&
                                  (context.scissor.x1 == 0u || context.scissor.x1 + 1u >= fbW) &&
                                  (context.scissor.y1 == 0u || context.scissor.y1 + 1u >= fbH));
        if (context.frame.fbmsk == 0u && context.frame.psm != GS_PSM_CT24 && fullScissor)
        {
            return m_renderer->clear_active_framebuffer(rgba);
        }
        // Clear parcial respeitando SCISSOR e FBMSK via sprite ROV
        ps2::gs_vk::GsContextRegs regs{};
        regs.fb_mask = context.frame.fbmsk | ((context.frame.psm == GS_PSM_CT24) ? 0xFF000000u : 0u);
        regs.zmsk = true;
        regs.zte_enabled = false;
        regs.colclamp_enabled = true;
        regs.clamp_region[2] = static_cast<uint32_t>(context.scissor.x0 & 0x7FFu) |
                               (static_cast<uint32_t>(context.scissor.x1 & 0x7FFu) << 16);
        regs.clamp_region[3] = static_cast<uint32_t>(context.scissor.y0 & 0x7FFu) |
                               (static_cast<uint32_t>(context.scissor.y1 & 0x7FFu) << 16);
        ps2::gs_vk::GsVertexHighRes v0{}, v1{};
        v0.pos_xy[0] = static_cast<float>(context.scissor.x0);
        v0.pos_xy[1] = static_cast<float>(context.scissor.y0);
        v1.pos_xy[0] = static_cast<float>(context.scissor.x1 + 1u);
        v1.pos_xy[1] = static_cast<float>(context.scissor.y1 + 1u);
        v0.rgba = v1.rgba = rgba;
        m_renderer->submit_sprite(regs, v0, v1, 0.0f, 0.0f, 0u, 0u, 0u, 1u, 1u);
        return true;
    }
#endif
    m_cpuMirror.ClearFramebuffer(context, rgba);
    return true;
}

bool GSVkRovBackend::ClearFramebuffer(const GSContext &context, uint32_t rgba)
{
#if defined(PS2X_HAS_RECOMP_ENGINE) && PS2_HAS_VULKAN_HEADERS
    if (m_asyncGsEnabled && m_async)
    {
        AsyncState::AsyncCmd cmd{};
        cmd.kind = AsyncState::CmdKind::ClearFramebuffer;
        cmd.u0 = rgba;
        cmd.p.clearCtx = context;
        m_async->enqueueCmd(cmd);
        return true;
    }
#endif
    std::lock_guard<std::recursive_mutex> lk(m_mutex);
    return clearFramebufferImpl(context, rgba);
}

uint32_t GSVkRovBackend::ConsumeLocalToHostBytes(uint8_t *dst, uint32_t maxBytes)
{
    auto exec = [this, dst, maxBytes] {
        const uint32_t res = m_cpuMirror.ConsumeLocalToHostBytes(dst, maxBytes);
        m_transferState = m_cpuMirror.GetTransferSnapshot();
        return res;
    };
    if (m_asyncGsEnabled && m_async)
    {
        uint32_t res = 0u;
        runOnWorkerSync([&exec, &res] { res = exec(); });
        return res;
    }
    std::lock_guard<std::recursive_mutex> lk(m_mutex);
    return exec();
}

uint32_t GSVkRovBackend::ReadVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y) const
{
    auto exec = [this, psm, base, bw, x, y] {
        materializeCpuVram(rectVramPages(base, bw, psm, x, y, 1u, 1u));
        return m_cpuMirror.ReadVram(psm, base, bw, x, y);
    };
    if (m_asyncGsEnabled && m_async)
    {
        uint32_t res = 0u;
        runOnWorkerSync([&exec, &res] { res = exec(); });
        return res;
    }
    std::lock_guard<std::recursive_mutex> lk(m_mutex);
    return exec();
}

void GSVkRovBackend::WriteVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y, uint32_t value)
{
    auto exec = [&] {
        std::lock_guard<std::recursive_mutex> lk(m_mutex);
        materializeCpuVram(allVramPages());
        m_cpuMirror.WriteVram(psm, base, bw, x, y, value);
#if defined(PS2X_HAS_RECOMP_ENGINE) && PS2_HAS_VULKAN_HEADERS
        if (m_renderer && m_renderer->is_initialized() && m_vram && m_vramSize > 0u)
        {
            (void)m_renderer->upload_vram_raw(m_vram, m_vramSize);
        }
#endif
    };
    if (m_asyncGsEnabled && m_async)
        runOnWorkerSync(exec);
    else
        exec();
}

void GSVkRovBackend::SnapshotVram(std::vector<uint8_t> &out) const
{
    auto exec = [this, &out] {
        materializeCpuVram(allVramPages());
        m_cpuMirror.SnapshotVram(out);
    };
    if (m_asyncGsEnabled && m_async)
    {
        runOnWorkerSync(exec);
        return;
    }
    std::lock_guard<std::recursive_mutex> lk(m_mutex);
    exec();
}

GSTransferSnapshot GSVkRovBackend::GetTransferSnapshot() const
{
    if (m_asyncGsEnabled && m_async)
    {
        GSTransferSnapshot snap{};
        runOnWorkerSync([this, &snap] { snap = m_transferState; });
        return snap;
    }
    std::lock_guard<std::recursive_mutex> lk(m_mutex);
    return m_transferState;
}

void GSVkRovBackend::stateIo(ps2x::state::Archive &ar)
{
    auto exec = [&] {
        std::lock_guard<std::recursive_mutex> lk(m_mutex);
        if (!ar.loading())
        {
            materializeCpuVram(allVramPages());
        }
        m_cpuMirror.stateIo(ar);
        // Match GSVulkanBackend::stateIo layout so savestates captured with legacy Vulkan load cleanly.
        std::array<uint8_t, 512u * sizeof(uint16_t)> clut{};
        std::array<uint32_t, 2> clutCbp{};
        GSTransferCommand transfer = m_activeTransfer;
        GSTransferSnapshot transferState = m_transferState;
        ar(clut, clutCbp, transfer, transferState);
        if (ar.loading())
        {
            m_activeTransfer = transfer;
            m_uploadAccum.clear();
            m_expectedUploadBytes = 0u;
            resetLazyCpuState();
            m_transferState = transferState;
#if defined(PS2X_HAS_RECOMP_ENGINE) && PS2_HAS_VULKAN_HEADERS
            if (m_renderer && m_renderer->is_initialized() && m_vram && m_vramSize > 0u)
            {
                m_renderer->reset_hd_caches();
                m_renderer->begin_batch();
                (void)m_renderer->upload_vram_raw(m_vram, m_vramSize);
            }
#endif
        }
    };
    if (m_asyncGsEnabled && m_async)
        runOnWorkerSync(exec);
    else
        exec();
}

void GSVkRovBackend::logTelemetry(bool force)
{
#if defined(PS2X_HAS_RECOMP_ENGINE) && PS2_HAS_VULKAN_HEADERS
    if (!m_renderer || (!force && m_presentCount != 25u && (m_presentCount % 60u) != 0u))
        return;
    const auto &t = m_renderer->telemetry();
    const uint64_t asyncEnq = m_async ? m_async->published.load(std::memory_order_relaxed) : 0u;
    const uint64_t asyncWake = m_async ? m_async->wakeups.load(std::memory_order_relaxed) : 0u;
    const uint64_t asyncBp = m_async ? m_async->backpressure.load(std::memory_order_relaxed) : 0u;
    double guestVps = m_lastGuestVps;
    double presentsS = m_lastPresentsPerSec;
    if ((force || presentsS == 0.0) && m_rateInitialized && m_ratePresents > 0u)
    {
        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - m_rateStartTime).count();
        if (secs > 1e-4)
        {
            presentsS = static_cast<double>(m_ratePresents) / secs;
            const uint64_t dTick = (m_lastPresentTick >= m_rateStartTick) ? (m_lastPresentTick - m_rateStartTick) : 0u;
            guestVps = static_cast<double>(dTick) / secs;
        }
    }
    std::fprintf(stderr,
                 "[gs:rov] frame=%llu guest_vps=%.2f presents_s=%.2f rov_gpu_ms=%.3f uber_batch_coalescence=%.2f upload_buffer_mb=%.3f semaphore_wait_ms=%.3f fast_rop_draws=%llu rov_fallback_draws=%llu fast_rov_transitions=%llu rp=%llu seg=%llu self_rtt_cp=%llu hd_cp=%llu rtt_hits=%llu tex_hits=%llu tex_miss=%llu vram_rb=%llu async_enq=%llu async_wake=%llu async_bp=%llu val_errors=%u\n",
                 static_cast<unsigned long long>(m_presentCount),
                 guestVps,
                 presentsS,
                 t.rov_gpu_ms,
                 t.uber_batch_coalescence,
                 t.upload_buffer_mb,
                 t.semaphore_wait_ms,
                 static_cast<unsigned long long>(t.fast_rop_draws),
                 static_cast<unsigned long long>(t.rov_fallback_draws),
                 static_cast<unsigned long long>(t.fast_rov_transitions),
                 static_cast<unsigned long long>(t.frame_render_passes),
                 static_cast<unsigned long long>(t.frame_segments),
                 static_cast<unsigned long long>(t.frame_self_rtt_copies),
                 static_cast<unsigned long long>(t.frame_hd_copies),
                 static_cast<unsigned long long>(t.rtt_hits),
                 static_cast<unsigned long long>(t.tex_cache_hits),
                 static_cast<unsigned long long>(t.tex_cache_misses),
                 static_cast<unsigned long long>(m_vramReadbacks),
                 static_cast<unsigned long long>(asyncEnq),
                 static_cast<unsigned long long>(asyncWake),
                 static_cast<unsigned long long>(asyncBp),
                 m_renderer->validation_error_count());
    std::fflush(stderr);
#else
    (void)force;
#endif
}
