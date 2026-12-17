#include "runtime/gs/gs_frontend.h"
#include "runtime/gs/gs_vulkan_backend.h"
#include "ps2_postprocess.h"
#include "runtime/gs/gs_cpu_backend.h"
#include "runtime/gs/ps2_gs_common.h"
#include "ps2_log.h"
#include "runtime/ps2_memory.h"
#include "ps2_prof.h"
#include <atomic>
#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <sstream>
#include <thread>
#if defined(__SSE2__) || defined(_M_X64)
#include <xmmintrin.h>
#endif

namespace
{
    GSPrimReg decodePrimRegister(uint64_t value)
    {
        GSPrimReg prim{};
        prim.type = static_cast<GSPrimType>(value & 0x7u);
        prim.iip = ((value >> 3) & 1u) != 0u;
        prim.tme = ((value >> 4) & 1u) != 0u;
        prim.fge = ((value >> 5) & 1u) != 0u;
        prim.abe = ((value >> 6) & 1u) != 0u;
        prim.aa1 = ((value >> 7) & 1u) != 0u;
        prim.fst = ((value >> 8) & 1u) != 0u;
        prim.ctxt = ((value >> 9) & 1u) != 0u;
        prim.fix = ((value >> 10) & 1u) != 0u;
        return prim;
    }

    static inline uint64_t loadLE64(const uint8_t *p)
    {
        uint64_t v;
        std::memcpy(&v, p, 8);
        return v;
    }

    struct PackedGifPacketTag
    {
        uint64_t lo = 0u;
        uint64_t hi = 0u;
        uint32_t payloadOffset = 0u;
        uint32_t nloop = 0u;
        uint32_t nreg = 0u;
        uint8_t regs[16]{};
    };

    template <typename Visitor>
    bool visitPackedGifPacket(const uint8_t *data, uint32_t sizeBytes, Visitor &&visitor)
    {
        uint32_t offset = 0u;
        while (offset + 16u <= sizeBytes)
        {
            PackedGifPacketTag tag{};
            tag.lo = loadLE64(data + offset);
            tag.hi = loadLE64(data + offset + 8u);

            const uint8_t flg = static_cast<uint8_t>((tag.lo >> 58u) & 0x3u);
            if (flg != GIF_FMT_PACKED)
                return false;

            tag.nloop = static_cast<uint32_t>(tag.lo & 0x7FFFu);
            tag.nreg = static_cast<uint32_t>((tag.lo >> 60u) & 0xFu);
            if (tag.nreg == 0u)
                tag.nreg = 16u;

            const uint64_t payloadBytes64 =
                static_cast<uint64_t>(tag.nloop) * static_cast<uint64_t>(tag.nreg) * 16ull;
            if (payloadBytes64 > 0xFFFFFFFFull)
                return false;

            offset += 16u;
            const uint32_t payloadBytes = static_cast<uint32_t>(payloadBytes64);
            if (payloadBytes > sizeBytes - offset)
                return false;

            tag.payloadOffset = offset;
            for (uint32_t i = 0u; i < tag.nreg; ++i)
                tag.regs[i] = static_cast<uint8_t>((tag.hi >> (i * 4u)) & 0xFu);

            if (!visitor(tag))
                return false;

            offset += payloadBytes;
        }

        return offset == sizeBytes;
    }

    bool validatePackedGifPacket(const uint8_t *data, uint32_t sizeBytes)
    {
        return visitPackedGifPacket(data, sizeBytes, [](const PackedGifPacketTag &)
                                    { return true; });
    }

    std::atomic<uint32_t> s_debugGifPacketCount{0};
    std::atomic<uint32_t> s_debugGsRegisterCount{0};
    std::atomic<uint32_t> s_debugGsPackedVertexCount{0};
    std::atomic<uint32_t> s_debugGsVertexKickCount{0};
    std::atomic<uint32_t> s_debugCopyRegCount{0};
    std::atomic<uint32_t> s_debugTexaWriteCount{0};
    std::atomic<uint32_t> s_debugCvFontUploadCount{0};
    std::atomic<uint32_t> s_debugLocalCopyCount{0};

    // Async GS worker (MTGS, Estudo 04 / Ficha 3 passo 1): decouples GIF/GS/Vulkan recording from GameThread.
    // Toggle PS2X_GS_ASYNC=0 for exact A/B and bit-identical hash verification.
    bool gsAsyncEnabled()
    {
        static const bool on = [] {
            const char *v = std::getenv("PS2X_GS_ASYNC");
            return !(v && *v == '0');
        }();
        return on;
    }

    enum class GsAsyncCmdKind : uint32_t
    {
        GifPacket = 1u,
        WriteReg = 2u,
        NotifyDisplayFbp = 3u,
        SetFrameCamera = 4u,
        SetFrameAspect = 5u,
        SetFrameBgKey = 6u,
        SetFrameLights = 7u,
        SetDrawTagScale = 8u,
        SetVu1KickSources = 9u,
        ClearVu1KickSources = 10u,
        NativePackedGif = 11u,
        UploadImageNative = 12u,
    };

    struct GsAsyncCmdHdr
    {
        uint32_t kind = 0u;
        uint32_t payloadBytes = 0u;
        uint32_t extra = 0u;
        uint32_t sourceVu1Pc = ~0u;
        uint8_t sourcePath = 0u;
        uint8_t drawTag = 0u;
        uint8_t drawTagExplicit = 0u;
        uint8_t pad = 0u;
    };

    struct CommittedDisplayState
    {
        uint64_t pmode = 0u;
        uint64_t smode2 = 0u;
        uint64_t dispfb1 = 0u;
        uint64_t display1 = 0u;
        uint64_t dispfb2 = 0u;
        uint64_t display2 = 0u;
        uint64_t bgcolor = 0u;
        uint64_t vsyncTick = 0u;
    };

    struct GsAsyncWorker;
    thread_local GsAsyncWorker *g_activeWorkerCommit = nullptr;
    thread_local const CommittedDisplayState *g_pendingCommittedDisp = nullptr;

    // Uninitialized byte buffer so hot MTGS command appends never zero-fill before memcpy.
    struct RawByteBuf
    {
        uint8_t *ptr = nullptr;
        size_t sz = 0u;
        size_t cap = 0u;

        RawByteBuf() = default;
        ~RawByteBuf() { std::free(ptr); }
        RawByteBuf(const RawByteBuf &) = delete;
        RawByteBuf &operator=(const RawByteBuf &) = delete;

        void reserve(size_t need)
        {
            if (need <= cap)
                return;
            size_t nextCap = cap ? cap * 2u : 4096u;
            if (nextCap < need)
                nextCap = need;
            uint8_t *next = static_cast<uint8_t *>(std::realloc(ptr, nextCap));
            if (!next)
                throw std::bad_alloc();
            ptr = next;
            cap = nextCap;
        }
        uint8_t *growUninit(size_t add)
        {
            const size_t off = sz;
            const size_t need = off + add;
            if (need > cap)
                reserve(need);
            sz = need;
            return ptr + off;
        }
        void clear() noexcept { sz = 0u; }
        size_t size() const noexcept { return sz; }
        bool empty() const noexcept { return sz == 0u; }
        uint8_t *data() noexcept { return ptr; }
        const uint8_t *data() const noexcept { return ptr; }
        void swap(RawByteBuf &o) noexcept
        {
            std::swap(ptr, o.ptr);
            std::swap(sz, o.sz);
            std::swap(cap, o.cap);
        }
    };

    struct GsAsyncWorker
    {
        static constexpr size_t kMaxProdBytes = 8u << 20;
        static constexpr size_t kWakeBatchBytes = 16u << 10;

        GS *owner = nullptr;
        const GSRasterBackend *backend = nullptr;
        std::mutex qMtx;
        std::condition_variable qCv;
        std::condition_variable doneCv;
        RawByteBuf prodBuf;
        RawByteBuf consBuf;
        uint64_t enqueuedSeq = 0u;
        uint64_t completedSeq = 0u;
        uint64_t prevFieldSeq = 0u;
        uint64_t lastNotifySeq = 0u;
        uint32_t drainWaiters = 0u;
        bool workerBusy = false;
        bool stopping = false;
        std::atomic<bool> tidReady{false};
        std::thread::id workerTid{};
        std::thread thread;

        // Presentation state committed in exact FIFO order at NotifyDisplayFbp.
        // Guarded by owner->m_stateMutex; hasCommittedDisp is atomic for pre-lock check.
        std::atomic<bool> hasCommittedDisp{false};
        CommittedDisplayState committedDisp{};
        GSCameraData committedCamera{};
        float committedAspect = 0.0f;
        uint64_t committedBgKey = 0u;
        std::vector<GSSceneLight> committedLights;

        GsAsyncWorker(GS *gs, const GSRasterBackend *bk)
            : owner(gs), backend(bk)
        {
            prodBuf.reserve(2u << 20);
            consBuf.reserve(2u << 20);
            thread = std::thread([this]() { run(); });
            while (!tidReady.load(std::memory_order_acquire))
                std::this_thread::yield();
        }

        ~GsAsyncWorker()
        {
            stop();
        }

        bool isWorkerThread() const noexcept
        {
            return std::this_thread::get_id() == workerTid;
        }

        void appendCmdLocked(GsAsyncCmdKind kind, uint32_t extra, const void *payload, uint32_t payloadBytes)
        {
            appendCmd2Locked(kind, extra, payload, payloadBytes, nullptr, 0u);
        }

        void appendCmd2Locked(GsAsyncCmdKind kind, uint32_t extra,
                              const void *p1, uint32_t n1,
                              const void *p2, uint32_t n2)
        {
            GsAsyncCmdHdr hdr{};
            hdr.kind = static_cast<uint32_t>(kind);
            hdr.payloadBytes = n1 + n2;
            hdr.extra = extra;
            hdr.sourceVu1Pc = g_gsSource.vu1Pc;
            hdr.sourcePath = g_gsSource.path;
            hdr.drawTag = g_gsDrawTag.tag;
            hdr.drawTagExplicit = g_gsDrawTag.explicitTag ? 1u : 0u;
            uint8_t *dst = prodBuf.growUninit(sizeof(hdr) + n1 + n2);
            std::memcpy(dst, &hdr, sizeof(hdr));
            if (n1 != 0u && p1 != nullptr)
                std::memcpy(dst + sizeof(hdr), p1, n1);
            if (n2 != 0u && p2 != nullptr)
                std::memcpy(dst + sizeof(hdr) + n1, p2, n2);
            ++enqueuedSeq;
        }

        void enqueue(GsAsyncCmdKind kind, uint32_t extra, const void *payload, uint32_t payloadBytes)
        {
            enqueue2(kind, extra, payload, payloadBytes, nullptr, 0u);
        }

        void enqueue2(GsAsyncCmdKind kind, uint32_t extra,
                      const void *p1, uint32_t n1,
                      const void *p2, uint32_t n2)
        {
            std::unique_lock<std::mutex> lk(qMtx);
            if (prodBuf.size() >= kMaxProdBytes && !stopping)
            {
                ++drainWaiters;
                qCv.notify_one();
                doneCv.wait(lk, [&] { return prodBuf.size() < kMaxProdBytes || stopping; });
                --drainWaiters;
            }
            if (stopping)
                return;
            appendCmd2Locked(kind, extra, p1, n1, p2, n2);
            if (!workerBusy && prodBuf.size() >= kWakeBatchBytes)
                qCv.notify_one();
        }

        void enqueueNotifyDisplayFbp(uint32_t fbpBlock, const CommittedDisplayState *dispSnap)
        {
            std::unique_lock<std::mutex> lk(qMtx);
            // Bound pipelining to at most 1 field in flight (matches PCSX2 MTGS latency),
            // without stalling on back-to-back PutDispEnv register writes with no draws between them.
            const bool newField = (enqueuedSeq > lastNotifySeq);
            if (newField && prevFieldSeq != 0u && completedSeq < prevFieldSeq && !stopping)
            {
                ++drainWaiters;
                qCv.notify_one();
                doneCv.wait(lk, [&] { return completedSeq >= prevFieldSeq || stopping; });
                --drainWaiters;
            }
            if (stopping)
                return;
            appendCmdLocked(GsAsyncCmdKind::NotifyDisplayFbp, fbpBlock,
                            dispSnap, dispSnap ? static_cast<uint32_t>(sizeof(*dispSnap)) : 0u);
            if (newField)
                prevFieldSeq = enqueuedSeq;
            lastNotifySeq = enqueuedSeq;
            if (!workerBusy)
                qCv.notify_one();
        }

        void drain()
        {
            if (isWorkerThread())
                return;
            std::unique_lock<std::mutex> lk(qMtx);
            const uint64_t target = enqueuedSeq;
            if (completedSeq >= target)
                return;
            ++drainWaiters;
            qCv.notify_one();
            doneCv.wait(lk, [&] { return completedSeq >= target; });
            --drainWaiters;
        }

        void stop()
        {
            if (isWorkerThread())
                return;
            {
                std::lock_guard<std::mutex> lk(qMtx);
                stopping = true;
            }
            qCv.notify_all();
            doneCv.notify_all();
            if (thread.joinable())
                thread.join();
        }

        void run()
        {
            workerTid = std::this_thread::get_id();
            tidReady.store(true, std::memory_order_release);
            uint64_t batchSeq = 0u;
            for (;;)
            {
                {
                    std::unique_lock<std::mutex> lk(qMtx);
                    workerBusy = false;
                    completedSeq = batchSeq;
                    if (drainWaiters > 0u)
                        doneCv.notify_all();
                    qCv.wait(lk, [&] { return !prodBuf.empty() || stopping; });
                    if (stopping && prodBuf.empty())
                    {
                        completedSeq = enqueuedSeq;
                        doneCv.notify_all();
                        break;
                    }
                    consBuf.swap(prodBuf);
                    prodBuf.clear();
                    batchSeq = enqueuedSeq;
                    workerBusy = true;
                    if (drainWaiters > 0u)
                        doneCv.notify_all();
                }

                size_t pos = 0u;
                while (pos + sizeof(GsAsyncCmdHdr) <= consBuf.size())
                {
                    GsAsyncCmdHdr hdr{};
                    std::memcpy(&hdr, consBuf.data() + pos, sizeof(hdr));
                    pos += sizeof(hdr);
                    const uint8_t *payload = (hdr.payloadBytes != 0u) ? (consBuf.data() + pos) : nullptr;
                    pos += hdr.payloadBytes;

                    const GsDrawTagScope tagScope{GsDrawTagState{hdr.drawTag, hdr.drawTagExplicit != 0u}};
                    const GsSourceScope srcScope{GsSource{hdr.sourcePath, hdr.sourceVu1Pc}};
                    switch (static_cast<GsAsyncCmdKind>(hdr.kind))
                    {
                    case GsAsyncCmdKind::GifPacket:
                        owner->processGIFPacket(payload, hdr.payloadBytes);
                        break;
                    case GsAsyncCmdKind::WriteReg:
                        if (hdr.payloadBytes == sizeof(uint64_t))
                        {
                            uint64_t val = 0u;
                            std::memcpy(&val, payload, sizeof(val));
                            owner->writeRegister(static_cast<uint8_t>(hdr.extra), val);
                        }
                        break;
                    case GsAsyncCmdKind::NotifyDisplayFbp:
                    {
                        CommittedDisplayState dispSnap{};
                        if (hdr.payloadBytes == sizeof(CommittedDisplayState))
                        {
                            std::memcpy(&dispSnap, payload, sizeof(dispSnap));
                            g_activeWorkerCommit = this;
                            g_pendingCommittedDisp = &dispSnap;
                        }
                        owner->notifyDisplayFbp(hdr.extra);
                        g_pendingCommittedDisp = nullptr;
                        g_activeWorkerCommit = nullptr;
                        break;
                    }
                    case GsAsyncCmdKind::SetFrameCamera:
                        if (hdr.payloadBytes == sizeof(GSCameraData))
                        {
                            GSCameraData cam{};
                            std::memcpy(&cam, payload, sizeof(cam));
                            owner->setFrameCamera(cam);
                        }
                        break;
                    case GsAsyncCmdKind::SetFrameAspect:
                        if (hdr.payloadBytes == sizeof(float))
                        {
                            float asp = 0.0f;
                            std::memcpy(&asp, payload, sizeof(asp));
                            owner->setFrameContentAspect(asp);
                        }
                        break;
                    case GsAsyncCmdKind::SetFrameBgKey:
                        if (hdr.payloadBytes == sizeof(uint64_t))
                        {
                            uint64_t key = 0u;
                            std::memcpy(&key, payload, sizeof(key));
                            owner->setFrameBgSceneKey(key);
                        }
                        break;
                    case GsAsyncCmdKind::SetFrameLights:
                        owner->setFrameSceneLights(reinterpret_cast<const GSSceneLight *>(payload),
                                                   hdr.payloadBytes / sizeof(GSSceneLight));
                        break;
                    case GsAsyncCmdKind::SetDrawTagScale:
                        if (hdr.payloadBytes == sizeof(float) * 2u)
                        {
                            float vals[2]{};
                            std::memcpy(vals, payload, sizeof(vals));
                            owner->setDrawTagXScale(static_cast<GSDrawTag>(hdr.extra), vals[0], vals[1]);
                        }
                        break;
                    case GsAsyncCmdKind::SetVu1KickSources:
                        owner->setVu1KickSources(reinterpret_cast<const GSVertexSource *>(payload),
                                                 hdr.payloadBytes / sizeof(GSVertexSource));
                        break;
                    case GsAsyncCmdKind::ClearVu1KickSources:
                        owner->clearVu1KickSources();
                        break;
                    case GsAsyncCmdKind::NativePackedGif:
                        owner->processNativePackedGIFPacket(payload, hdr.payloadBytes);
                        break;
                    case GsAsyncCmdKind::UploadImageNative:
                        if (hdr.payloadBytes > sizeof(uint64_t) * 4u)
                        {
                            uint64_t regs[4]{};
                            std::memcpy(regs, payload, sizeof(regs));
                            owner->uploadImageNative(regs[0], regs[1], regs[2], regs[3],
                                                     payload + sizeof(regs),
                                                     hdr.payloadBytes - static_cast<uint32_t>(sizeof(regs)));
                        }
                        break;
                    default:
                        break;
                    }
                }
                consBuf.clear();
            }
        }
    };

    std::mutex g_asyncRegistryMtx;
    std::vector<std::shared_ptr<GsAsyncWorker>> g_asyncWorkers;
    std::atomic<GsAsyncWorker *> g_fastAsyncWorker{nullptr};
    thread_local const GS *g_stateLockOwner = nullptr;

    std::shared_ptr<GsAsyncWorker> lookupAsyncWorkerShared(const GS *gs)
    {
        if (!g_fastAsyncWorker.load(std::memory_order_acquire))
            return nullptr;
        std::lock_guard<std::mutex> lk(g_asyncRegistryMtx);
        for (const auto &w : g_asyncWorkers)
            if (w->owner == gs)
                return w->isWorkerThread() ? nullptr : w;
        return nullptr;
    }

    GsAsyncWorker *lookupAsyncWorkerFast(const GS *gs)
    {
        GsAsyncWorker *w = g_fastAsyncWorker.load(std::memory_order_acquire);
        if (!w)
            return nullptr;
        if (w->owner == gs)
            return w->isWorkerThread() ? nullptr : w;
        std::lock_guard<std::mutex> lk(g_asyncRegistryMtx);
        for (const auto &e : g_asyncWorkers)
            if (e->owner == gs)
                return e->isWorkerThread() ? nullptr : e.get();
        return nullptr;
    }

    void refreshFastAsyncWorkerLocked()
    {
        g_fastAsyncWorker.store(g_asyncWorkers.empty() ? nullptr : g_asyncWorkers.front().get(), std::memory_order_release);
    }

    bool isCurrentThreadAsyncWorker(const GS *gs)
    {
        GsAsyncWorker *w = g_fastAsyncWorker.load(std::memory_order_acquire);
        if (!w)
            return false;
        if (w->owner == gs)
            return w->isWorkerThread();
        std::lock_guard<std::mutex> lk(g_asyncRegistryMtx);
        for (const auto &e : g_asyncWorkers)
            if (e->owner == gs)
                return e->isWorkerThread();
        return false;
    }

    // Apply GS_REG_SIGNAL/FINISH/LABEL and 0x59..0x5F privileged register side effects synchronously on GameThread
    // so EE polling GS_CSR / GS_SIGLBLID sees deterministic timing identical to sync mode without stalling MTGS.
    void applyPrivRegWriteSync(GSRegisters *privRegs, std::mutex *privRegsMutex, uint8_t regAddr, uint64_t value)
    {
        if (!privRegs)
            return;
        switch (regAddr)
        {
        case GS_REG_SIGNAL:
        {
            std::unique_lock<std::mutex> regLock;
            if (privRegsMutex)
                regLock = std::unique_lock<std::mutex>(*privRegsMutex);
            const uint32_t id = static_cast<uint32_t>(value & 0xFFFFFFFFull);
            const uint32_t mask = static_cast<uint32_t>(value >> 32u);
            uint32_t lo = static_cast<uint32_t>(privRegs->siglblid & 0xFFFFFFFFull);
            lo = (lo & ~mask) | (id & mask);
            privRegs->siglblid = (privRegs->siglblid & 0xFFFFFFFF00000000ull) | lo;
            privRegs->csr.fetch_or(0x1ull);
            break;
        }
        case GS_REG_FINISH:
            privRegs->csr.fetch_or(0x2ull);
            break;
        case GS_REG_LABEL:
        {
            std::unique_lock<std::mutex> regLock;
            if (privRegsMutex)
                regLock = std::unique_lock<std::mutex>(*privRegsMutex);
            const uint32_t id = static_cast<uint32_t>(value & 0xFFFFFFFFull);
            const uint32_t mask = static_cast<uint32_t>(value >> 32u);
            uint32_t hi = static_cast<uint32_t>(privRegs->siglblid >> 32u);
            hi = (hi & ~mask) | (id & mask);
            privRegs->siglblid = (static_cast<uint64_t>(hi) << 32u) | (privRegs->siglblid & 0xFFFFFFFFull);
            break;
        }
        case 0x59:
        case 0x5a:
        case 0x5b:
        case 0x5c:
        case 0x5f:
        {
            std::unique_lock<std::mutex> regLock;
            if (privRegsMutex)
                regLock = std::unique_lock<std::mutex>(*privRegsMutex);
            if (regAddr == 0x59)
                privRegs->dispfb1 = value;
            else if (regAddr == 0x5a)
                privRegs->display1 = value;
            else if (regAddr == 0x5b)
                privRegs->dispfb2 = value;
            else if (regAddr == 0x5c)
                privRegs->display2 = value;
            else
                privRegs->bgcolor = value;
            break;
        }
        default:
            break;
        }
    }

    void applyPrivRegsFromGifPacketSync(GSRegisters *privRegs, std::mutex *privRegsMutex, const uint8_t *data, uint32_t sizeBytes)
    {
        if (!privRegs || !data || sizeBytes < 16u)
            return;
        uint32_t offset = 0u;
        while (offset + 16u <= sizeBytes)
        {
            const uint64_t tagLo = loadLE64(data + offset);
            const uint64_t tagHi = loadLE64(data + offset + 8u);
            offset += 16u;

            const uint32_t nloop = static_cast<uint32_t>(tagLo & 0x7FFFu);
            const uint8_t flg = static_cast<uint8_t>((tagLo >> 58u) & 0x3u);
            uint32_t nreg = static_cast<uint32_t>((tagLo >> 60u) & 0xFu);
            if (nreg == 0u)
                nreg = 16u;

            if (flg == GIF_FMT_PACKED)
            {
                if (nreg == 1u && (tagHi & 0xFull) == 0xEull)
                {
                    for (uint32_t loop = 0u; loop < nloop; ++loop)
                    {
                        if (offset + 16u > sizeBytes)
                            return;
                        const uint8_t addr = data[offset + 8u];
                        if (addr >= 0x59u && addr <= 0x62u)
                            applyPrivRegWriteSync(privRegs, privRegsMutex, addr, loadLE64(data + offset));
                        offset += 16u;
                    }
                }
                else
                {
                    bool hasAd = false;
                    uint8_t regs[16];
                    for (uint32_t i = 0u; i < nreg; ++i)
                    {
                        regs[i] = static_cast<uint8_t>((tagHi >> (i * 4u)) & 0xFu);
                        if (regs[i] == 0xEu)
                            hasAd = true;
                    }
                    if (!hasAd)
                    {
                        const uint64_t skip = static_cast<uint64_t>(nloop) * nreg * 16ull;
                        if (skip > sizeBytes - offset)
                            return;
                        offset += static_cast<uint32_t>(skip);
                    }
                    else
                    {
                        for (uint32_t loop = 0u; loop < nloop; ++loop)
                        {
                            for (uint32_t r = 0u; r < nreg; ++r)
                            {
                                if (offset + 16u > sizeBytes)
                                    return;
                                if (regs[r] == 0xEu)
                                {
                                    const uint8_t addr = data[offset + 8u];
                                    if (addr >= 0x59u && addr <= 0x62u)
                                        applyPrivRegWriteSync(privRegs, privRegsMutex, addr, loadLE64(data + offset));
                                }
                                offset += 16u;
                            }
                        }
                    }
                }
            }
            else if (flg == GIF_FMT_REGLIST)
            {
                const uint64_t skip = ((static_cast<uint64_t>(nloop) * nreg + 1ull) & ~1ull) * 8ull;
                if (skip > sizeBytes - offset)
                    return;
                offset += static_cast<uint32_t>(skip);
            }
            else
            {
                const uint64_t skip = static_cast<uint64_t>(nloop) * 16ull;
                if (skip > sizeBytes - offset)
                    return;
                offset += static_cast<uint32_t>(skip);
            }
        }
    }

    void startAsyncForGs(GS *gs, const GSRasterBackend *backend)
    {
        if (!gsAsyncEnabled() || !backend || !backend->HostGpuContext() || backend->ManagesOwnAsyncWorker())
            return;
        auto w = std::make_shared<GsAsyncWorker>(gs, backend);
        std::lock_guard<std::mutex> lk(g_asyncRegistryMtx);
        g_asyncWorkers.push_back(std::move(w));
        refreshFastAsyncWorkerLocked();
    }

    void stopAsyncForGs(const GS *gs)
    {
        std::vector<std::shared_ptr<GsAsyncWorker>> toStop;
        {
            std::lock_guard<std::mutex> lk(g_asyncRegistryMtx);
            for (auto it = g_asyncWorkers.begin(); it != g_asyncWorkers.end();)
            {
                if ((*it)->owner == gs)
                {
                    toStop.push_back(std::move(*it));
                    it = g_asyncWorkers.erase(it);
                }
                else
                    ++it;
            }
            refreshFastAsyncWorkerLocked();
        }
        for (auto &w : toStop)
            w->stop();
    }
}

namespace ps2gs_internal
{
    struct ScopedStateLockMark
    {
        const GS *prev;
        explicit ScopedStateLockMark(const GS *gs) noexcept;
        ~ScopedStateLockMark() noexcept;
    };

    ScopedStateLockMark::ScopedStateLockMark(const GS *gs) noexcept
        : prev(g_stateLockOwner)
    {
        g_stateLockOwner = gs;
    }

    ScopedStateLockMark::~ScopedStateLockMark() noexcept
    {
        g_stateLockOwner = prev;
    }

    void clearCommittedDisplay(const GS *gs)
    {
        if (auto w = lookupAsyncWorkerShared(gs))
        {
            w->hasCommittedDisp.store(false, std::memory_order_release);
            w->committedCamera = {};
            w->committedAspect = 0.0f;
            w->committedBgKey = 0u;
            w->committedLights.clear();
        }
    }

    void drainAsync(const GS *gs)
    {
        if (auto w = lookupAsyncWorkerShared(gs))
            w->drain();
    }

    void drainAsyncForBackend(const GSRasterBackend *backend)
    {
        if (!g_fastAsyncWorker.load(std::memory_order_acquire))
            return;
        std::shared_ptr<GsAsyncWorker> w;
        {
            std::lock_guard<std::mutex> lk(g_asyncRegistryMtx);
            for (const auto &e : g_asyncWorkers)
                if (e->backend == backend)
                {
                    // Skip draining if this thread already holds owner->m_stateMutex (GS already drained
                    // before locking; waiting on the worker here would invert lock order and deadlock).
                    if (!e->isWorkerThread() && e->owner != g_stateLockOwner)
                        w = e;
                    break;
                }
        }
        if (w)
            w->drain();
    }

    void stopAsyncForBackend(const GSRasterBackend *backend)
    {
        std::vector<std::shared_ptr<GsAsyncWorker>> toStop;
        {
            std::lock_guard<std::mutex> lk(g_asyncRegistryMtx);
            for (auto it = g_asyncWorkers.begin(); it != g_asyncWorkers.end();)
            {
                if ((*it)->backend == backend)
                {
                    toStop.push_back(std::move(*it));
                    it = g_asyncWorkers.erase(it);
                }
                else
                    ++it;
            }
            refreshFastAsyncWorkerLocked();
        }
        for (auto &w : toStop)
            w->stop();
    }
}


GS::GS()
    : m_backend(std::make_unique<GSCpuBackend>())
{
    reset();
}

GS::~GS()
{
    stopAsyncForGs(this);
}

void GS::init(uint8_t *vram, uint32_t vramSize, GSRegisters *privRegs, std::mutex *privRegsMutex)
{
    ps2gs_internal::drainAsync(this);
    m_localMemoryStorage = vram;
    m_localMemorySize = vramSize;
    m_privRegs = privRegs;
    m_privRegsMutex = privRegsMutex;
    if (!m_backend)
        m_backend = std::make_unique<GSCpuBackend>();
    m_backend->Initialize(vram, vramSize);
    frameskipReset();
    reset();
}

void GS::reset()
{
    ps2gs_internal::drainAsync(this);
    std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
    ps2gs_internal::clearCommittedDisplay(this);
    std::memset(m_ctx, 0, sizeof(m_ctx));
    m_prim = {};
    m_primRegister = {};
    m_prmodeRegister = {};
    m_curR = 0x80;
    m_curG = 0x80;
    m_curB = 0x80;
    m_curA = 0x80;
    m_curQ = 1.0f;
    m_curS = 0.0f;
    m_curT = 0.0f;
    m_curU = 0;
    m_curV = 0;
    m_curFog = 0;
    m_fogR = 0;
    m_fogG = 0;
    m_fogB = 0;
    m_prmodecont = true;
    m_pabe = false;
    m_scanmsk = 0u;
    m_dimx = 0u;
    m_dthe = 0u;
    m_colclamp = 0u;
    m_texa = {0u, false, 0u};
    m_texclut = {0u, 0u, 0u};
    m_bitbltbuf = {};
    m_trxpos = {};
    m_trxreg = {};
    m_trxdir = 3;
    m_image24 = false;
    m_imageCarryLen = 0u;
    m_vtxCount = 0;
    m_vtxIndex = 0;
    m_preferredDisplaySourceFrame = {};
    m_preferredDisplayDestFbp = 0;
    m_hasPreferredDisplaySource = false;
    m_frameCamera = {};
    m_frameContentAspect = 0.0f;
    m_frameBgSceneKey = 0u;
    m_drawTagScaleX = {1.0f, 1.0f, 1.0f, 1.0f};
    m_drawTagCenterX = {320.0f, 320.0f, 320.0f, 320.0f};
    if (m_backend)
    {
        m_backend->Flush();
        m_backend->Sync(GSSyncReason::Reset);
        m_backend->Reset();
    }
    {
        std::lock_guard<std::mutex> presentationLock(m_presentationMutex);
        m_hostPresentationFrame.clear();
        m_hostPresentationWidth = 0u;
        m_hostPresentationHeight = 0u;
        m_hostPresentationDisplayFbp = 0u;
        m_hostPresentationSourceFbp = 0u;
        m_hostPresentationUsedPreferred = false;
        m_hasHostPresentationFrame = false;
    }

    m_debugHistoryWrite = 0;
    m_debugHistoryCount = 0;
    m_debugNextSeq = 1;
    m_debugFrameIndex = 0;
    m_debugLastVsyncTick = UINT64_MAX;

    for (int i = 0; i < 2; ++i)
    {
        m_ctx[i].frame.fbw = 10;
        m_ctx[i].scissor = {0, 639, 0, 447};
        m_ctx[i].xyoffset = {0, 0};
    }
}

GSContext &GS::activeContext()
{
    return m_ctx[m_prim.ctxt ? 1 : 0];
}

void GS::snapshotVRAM()
{
    // Presentation/debug snapshots run outside m_stateMutex so the EE can keep
    // feeding the GS while a backend performs host-side conversion. Keep the
    // selected backend alive and unswappable for the duration of the call.
    std::shared_lock<std::shared_mutex> backendLock(m_backendLifetimeMutex);
    if (!m_backend)
        return;
    std::vector<uint8_t> snapshot;
    m_backend->Sync(GSSyncReason::DebugReadback);
    m_backend->SnapshotVram(snapshot);
    std::lock_guard<std::mutex> lock(m_snapshotMutex);
    m_displaySnapshot.swap(snapshot);
}

const uint8_t *GS::lockDisplaySnapshot(uint32_t &outSize)
{
    m_snapshotMutex.lock();
    if (m_displaySnapshot.empty())
    {
        outSize = 0;
        return nullptr;
    }

    outSize = static_cast<uint32_t>(m_displaySnapshot.size());
    return m_displaySnapshot.data();
}

GSDebugSnapshot GS::getDebugSnapshot() const
{
    ps2gs_internal::drainAsync(this);
    std::lock_guard<std::recursive_mutex> lock(m_stateMutex);

    GSDebugSnapshot snapshot{};
    snapshot.ctx[0] = m_ctx[0];
    snapshot.ctx[1] = m_ctx[1];
    snapshot.prim = m_prim;
    snapshot.texa = m_texa;
    snapshot.texclut = m_texclut;
    snapshot.scanmsk = m_scanmsk;
    snapshot.dimx = m_dimx;
    snapshot.dthe = m_dthe;
    snapshot.colclamp = m_colclamp;
    snapshot.bitbltbuf = m_bitbltbuf;
    snapshot.trxpos = m_trxpos;
    snapshot.trxreg = m_trxreg;
    if (m_backend && m_backend->ManagesOwnAsyncWorker())
        m_backend->Flush();
    const GSTransferSnapshot transfer = m_backend ? m_backend->GetTransferSnapshot() : GSTransferSnapshot{};
    snapshot.trxdir = transfer.direction;
    snapshot.transferX = transfer.x;
    snapshot.transferY = transfer.y;
    snapshot.transferTotalPixels = transfer.totalPixels;
    snapshot.transferCopiedPixels = transfer.copiedPixels;
    snapshot.lastDisplayBaseBytes = m_lastDisplayBaseBytes;
    snapshot.preferredDisplaySourceFrame = m_preferredDisplaySourceFrame;
    snapshot.preferredDisplayDestFbp = m_preferredDisplayDestFbp;
    snapshot.hasPreferredDisplaySource = m_hasPreferredDisplaySource;
    {
        std::lock_guard<std::mutex> presentationLock(m_presentationMutex);
        snapshot.hostPresentationWidth = m_hostPresentationWidth;
        snapshot.hostPresentationHeight = m_hostPresentationHeight;
        snapshot.hostPresentationDisplayFbp = m_hostPresentationDisplayFbp;
        snapshot.hostPresentationSourceFbp = m_hostPresentationSourceFbp;
        snapshot.hostPresentationUsedPreferred = m_hostPresentationUsedPreferred;
        snapshot.hasHostPresentationFrame = m_hasHostPresentationFrame;
    }
    snapshot.localToHostPendingBytes = transfer.localToHostPendingBytes;
    return snapshot;
}

std::vector<GSDebugHistoryEntry> GS::getDebugHistory() const
{
    ps2gs_internal::drainAsync(this);
    std::lock_guard<std::recursive_mutex> lock(m_stateMutex);

    std::vector<GSDebugHistoryEntry> out;
    out.reserve(m_debugHistoryCount);
    const size_t first = (m_debugHistoryWrite + kDebugHistoryCapacity - m_debugHistoryCount) % kDebugHistoryCapacity;
    for (size_t i = 0; i < m_debugHistoryCount; ++i)
    {
        out.push_back(m_debugHistory[(first + i) % kDebugHistoryCapacity]);
    }
    return out;
}

void GS::clearDebugHistory()
{
    std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
    m_debugHistoryWrite = 0;
    m_debugHistoryCount = 0;
    m_debugNextSeq = 1;
    m_debugFrameIndex = 0;
    m_debugLastVsyncTick = UINT64_MAX;
}

bool GS::isDebugHistoryPaused() const
{
    std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
    return m_debugHistoryPaused;
}

void GS::setDebugHistoryPaused(bool paused)
{
    std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
    m_debugHistoryPaused = paused;
}

GSDebugHistoryEntry GS::makeDebugEventUnlocked(GSDebugEventKind kind) const
{
    GSDebugHistoryEntry entry{};
    entry.kind = kind;
    entry.prim = m_prim;
    const uint32_t ci = m_prim.ctxt ? 1u : 0u;
    entry.frame = m_ctx[ci].frame;
    entry.zbuf = m_ctx[ci].zbuf;
    entry.tex0 = m_ctx[ci].tex0;
    entry.scissor = m_ctx[ci].scissor;
    entry.test = m_ctx[ci].test;
    entry.alpha = m_ctx[ci].alpha;
    entry.bitbltbuf = m_bitbltbuf;
    entry.trxpos = m_trxpos;
    entry.trxreg = m_trxreg;
    if (m_backend && m_backend->ManagesOwnAsyncWorker())
        m_backend->Flush();
    const GSTransferSnapshot transfer = m_backend ? m_backend->GetTransferSnapshot() : GSTransferSnapshot{};
    entry.trxdir = transfer.direction;
    entry.transferPixels = transfer.totalPixels;
    return entry;
}

void GS::recordDebugEventUnlocked(GSDebugHistoryEntry entry)
{
    if (m_debugHistoryPaused)
    {
        return;
    }

    const uint64_t tick = m_privRegs ? m_privRegs->vsyncTick.load(std::memory_order_acquire) : 0u;
    if (m_debugLastVsyncTick == UINT64_MAX)
    {
        m_debugLastVsyncTick = tick;
    }
    else if (tick != m_debugLastVsyncTick)
    {
        ++m_debugFrameIndex;
        m_debugLastVsyncTick = tick;
    }

    entry.seq = m_debugNextSeq++;
    entry.vsyncTick = tick;
    entry.frameIndex = m_debugFrameIndex;

    m_debugHistory[m_debugHistoryWrite] = entry;
    m_debugHistoryWrite = (m_debugHistoryWrite + 1u) % kDebugHistoryCapacity;
    if (m_debugHistoryCount < kDebugHistoryCapacity)
    {
        ++m_debugHistoryCount;
    }
}

void GS::recordGifTagDebugEventUnlocked(uint32_t sizeBytes, uint32_t nloop, uint8_t flg, uint32_t nreg)
{
    if (m_debugHistoryPaused)
    {
        return;
    }

    GSDebugHistoryEntry entry = makeDebugEventUnlocked(GSDebugEventKind::GifTag);
    entry.gifSizeBytes = sizeBytes;
    entry.gifNloop = nloop;
    entry.gifFlg = flg;
    entry.gifNreg = static_cast<uint8_t>(std::min<uint32_t>(nreg, 16u));
    recordDebugEventUnlocked(entry);
}

void GS::recordRegisterDebugEventUnlocked(uint8_t regAddr, uint64_t value)
{
    if (m_debugHistoryPaused)
    {
        return;
    }

    switch (regAddr)
    {
    case GS_REG_PRIM:
    case GS_REG_TEX0_1:
    case GS_REG_TEX0_2:
    case GS_REG_TEX2_1:
    case GS_REG_TEX2_2:
    case GS_REG_TEXA:
    case GS_REG_TEXCLUT:
    case GS_REG_FRAME_1:
    case GS_REG_FRAME_2:
    case GS_REG_ZBUF_1:
    case GS_REG_ZBUF_2:
    case GS_REG_ALPHA_1:
    case GS_REG_ALPHA_2:
    case GS_REG_TEST_1:
    case GS_REG_TEST_2:
    case GS_REG_SCISSOR_1:
    case GS_REG_SCISSOR_2:
    case GS_REG_XYOFFSET_1:
    case GS_REG_XYOFFSET_2:
    case GS_REG_BITBLTBUF:
    case GS_REG_TRXPOS:
    case GS_REG_TRXREG:
    case GS_REG_TRXDIR:
        break;
    default:
        return;
    }

    GSDebugHistoryEntry entry = makeDebugEventUnlocked(GSDebugEventKind::Register);
    entry.reg = regAddr;
    entry.regValue = value;
    recordDebugEventUnlocked(entry);
}

void GS::recordDrawDebugEventUnlocked(int vertexCount)
{
    if (m_debugHistoryPaused)
    {
        return;
    }

    if (vertexCount <= 0)
    {
        return;
    }

    GSDebugHistoryEntry entry = makeDebugEventUnlocked(GSDebugEventKind::Draw);
    entry.vertexCount = static_cast<uint32_t>(vertexCount);

    const int count = std::min(vertexCount, kMaxVerts);
    entry.xMin = entry.xMax = m_vtxQueue[0].x;
    entry.yMin = entry.yMax = m_vtxQueue[0].y;
    entry.zMin = entry.zMax = m_vtxQueue[0].z;
    entry.aMin = entry.aMax = m_vtxQueue[0].a;

    for (int i = 1; i < count; ++i)
    {
        const GSVertex &v = m_vtxQueue[i];
        entry.xMin = std::min(entry.xMin, v.x);
        entry.xMax = std::max(entry.xMax, v.x);
        entry.yMin = std::min(entry.yMin, v.y);
        entry.yMax = std::max(entry.yMax, v.y);
        entry.zMin = std::min(entry.zMin, v.z);
        entry.zMax = std::max(entry.zMax, v.z);
        entry.aMin = std::min(entry.aMin, v.a);
        entry.aMax = std::max(entry.aMax, v.a);
    }

    recordDebugEventUnlocked(entry);
}

void GS::recordTransferDebugEventUnlocked()
{
    if (m_debugHistoryPaused)
    {
        return;
    }

    GSDebugHistoryEntry entry = makeDebugEventUnlocked(GSDebugEventKind::Transfer);
    entry.transferPixels = m_backend ? m_backend->GetTransferSnapshot().totalPixels : 0u;
    recordDebugEventUnlocked(entry);
}

void GS::recordPresentDebugEventUnlocked(uint32_t displayFbp, uint32_t sourceFbp, uint32_t width, uint32_t height, bool usedPreferred)
{
    if (m_debugHistoryPaused)
    {
        return;
    }

    GSDebugHistoryEntry entry = makeDebugEventUnlocked(GSDebugEventKind::Present);
    entry.displayFbp = displayFbp;
    entry.sourceFbp = sourceFbp;
    entry.width = width;
    entry.height = height;
    entry.usedPreferred = usedPreferred;
    recordDebugEventUnlocked(entry);
}

bool GS::getPreferredDisplaySource(GSFrameReg &outSource, uint32_t &outDestFbp) const
{
    ps2gs_internal::drainAsync(this);
    std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
    if (!m_hasPreferredDisplaySource)
    {
        outSource = {};
        outDestFbp = 0u;
        return false;
    }

    outSource = m_preferredDisplaySourceFrame;
    outDestFbp = m_preferredDisplayDestFbp;
    return true;
}

void GS::unlockDisplaySnapshot()
{
    m_snapshotMutex.unlock();
}

uint32_t GS::getLastDisplayBaseBytes() const
{
    return m_lastDisplayBaseBytes;
}

void GS::refreshDisplaySnapshot()
{
    ps2gs_internal::drainAsync(this);
    snapshotVRAM();
}

GSPresentationRequest GS::buildPresentationRequestUnlocked() const
{
    GSPresentationRequest request{};
    if (!m_privRegs)
        return request;
    if (auto w = lookupAsyncWorkerShared(this); w && w->hasCommittedDisp.load(std::memory_order_acquire))
    {
        request.pmode = w->committedDisp.pmode;
        request.smode2 = w->committedDisp.smode2;
        request.dispfb1 = w->committedDisp.dispfb1;
        request.display1 = w->committedDisp.display1;
        request.dispfb2 = w->committedDisp.dispfb2;
        request.display2 = w->committedDisp.display2;
        request.bgcolor = w->committedDisp.bgcolor;
        request.vsyncTick = w->committedDisp.vsyncTick;
    }
    else
    {
        std::unique_lock<std::mutex> regLock;
        if (m_privRegsMutex)
            regLock = std::unique_lock<std::mutex>(*m_privRegsMutex);
        request.pmode = m_privRegs->pmode;
        request.smode2 = m_privRegs->smode2;
        request.dispfb1 = m_privRegs->dispfb1;
        request.display1 = m_privRegs->display1;
        request.dispfb2 = m_privRegs->dispfb2;
        request.display2 = m_privRegs->display2;
        request.bgcolor = m_privRegs->bgcolor;
        request.vsyncTick = m_privRegs->vsyncTick.load(std::memory_order_acquire);
    }
    request.contextFrames[0] = m_ctx[0].frame;
    request.contextFrames[1] = m_ctx[1].frame;
    request.preferredSource = m_preferredDisplaySourceFrame;
    request.preferredDestFbp = m_preferredDisplayDestFbp;
    request.hasPreferredSource = m_hasPreferredDisplaySource;
    return request;
}

bool GS::buildHostPresentationRequestUnlocked(uint32_t fullFrameHeight, bool movie, GSPresentationRequest &request)
{
    if (!m_backend || !m_privRegs)
    {
        std::lock_guard<std::mutex> presentationLock(m_presentationMutex);
        m_hostPresentationFrame.clear();
        m_hasHostPresentationFrame = false;
        m_hostPresentationWidth = m_hostPresentationHeight = 0u;
        return false;
    }
    request = buildPresentationRequestUnlocked();
    request.movie = movie;

    if (fullFrameHeight != 0u && fullFrameHeight <= 2048u && (request.smode2 & 3u) == 1u)
    {
        constexpr uint64_t heightMask = 0x7FFull << 44u;
        const auto expandField = [&](uint64_t &display)
        {
            const uint32_t fieldHeight = static_cast<uint32_t>((display & heightMask) >> 44u) + 1u;
            if (fieldHeight * 2u != fullFrameHeight)
                return false;
            display = (display & ~heightMask) | (static_cast<uint64_t>(fullFrameHeight - 1u) << 44u);
            return true;
        };
        const bool expandedDisplay1 = expandField(request.display1);
        const bool expandedDisplay2 = expandField(request.display2);
        if (expandedDisplay1 || expandedDisplay2)
            request.smode2 &= ~1ull;
    }
    return true;
}

bool GS::buildHostPresentationRequest(uint32_t fullFrameHeight, bool movie, GSPresentationRequest &request)
{
    std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
    return buildHostPresentationRequestUnlocked(fullFrameHeight, movie, request);
}

void GS::storeLatchedFrameInfo(std::vector<uint8_t> &&pixels, uint32_t width, uint32_t height,
                               uint32_t displayFbp, uint32_t sourceFbp, bool usedPreferred, bool hasFrame)
{
    {
        std::lock_guard<std::mutex> presentationLock(m_presentationMutex);
        m_hostPresentationFrame = std::move(pixels);
        m_hostPresentationWidth = width;
        m_hostPresentationHeight = height;
        m_hostPresentationDisplayFbp = displayFbp;
        m_hostPresentationSourceFbp = sourceFbp;
        m_hostPresentationUsedPreferred = usedPreferred;
        m_hasHostPresentationFrame = hasFrame;
    }

    if (hasFrame)
    {
        std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
        recordPresentDebugEventUnlocked(displayFbp, sourceFbp, width, height, usedPreferred);
    }
}

namespace
{
    void releaseStateOnCommit(void *raw)
    {
        auto *stateLock = static_cast<std::unique_lock<std::recursive_mutex> *>(raw);
        if (stateLock && stateLock->owns_lock())
            stateLock->unlock();
    }
}

void GS::latchHostPresentationFrame(uint32_t fullFrameHeight, bool movie, std::optional<uint64_t> vsyncTickOverride)
{
    ps2x::prof::Scope profScope(ps2x::prof::PhaseGs);
    auto asyncWorker = lookupAsyncWorkerShared(this);
    if (asyncWorker && !asyncWorker->hasCommittedDisp.load(std::memory_order_acquire))
        asyncWorker->drain();
    GSPresentationRequest request{};
    PresentationFrame frame{};
    {
        std::unique_lock<std::recursive_mutex> stateLock(m_stateMutex);
        ps2gs_internal::ScopedStateLockMark lockMark(this);
        m_frameCount.fetch_add(1u, std::memory_order_relaxed);
        const bool useCommitted = asyncWorker && asyncWorker->hasCommittedDisp.load(std::memory_order_acquire);
        if (!useCommitted)
        {
            m_frameCamera = {};
            m_frameBgSceneKey = 0u;
            if (movie)
                m_frameContentAspect = 0.0f;
        }
        if (!buildHostPresentationRequestUnlocked(fullFrameHeight, movie, request))
            return;
        if (vsyncTickOverride.has_value())
            request.vsyncTick = *vsyncTickOverride;

        {
            std::shared_lock<std::shared_mutex> backendLock(m_backendLifetimeMutex);
            if (m_backend)
            {
                m_backend->Flush();
                m_backend->Sync(GSSyncReason::Presentation);
                frame = m_backend->PresentWithCommit(request, &releaseStateOnCommit, &stateLock);
            }
        }
        releaseStateOnCommit(&stateLock);
    }

    const bool hasFrame = static_cast<bool>(frame);
    storeLatchedFrameInfo(std::move(frame.pixels), frame.width, frame.height,
                          frame.displayFbp, frame.sourceFbp, frame.usedPreferred, hasFrame);
}

bool GS::latchHostPresentationFrameGpu(uint32_t fullFrameHeight, GSGpuFrame &out, bool movie, std::optional<uint64_t> vsyncTickOverride)
{
    ps2x::prof::Scope profScope(ps2x::prof::PhaseGs);
    auto asyncWorker = lookupAsyncWorkerShared(this);
    if (asyncWorker && !asyncWorker->hasCommittedDisp.load(std::memory_order_acquire))
        asyncWorker->drain();
    out = GSGpuFrame{};
    GSCameraData latchedCamera{};
    float latchedAspect = 0.0f;
    uint64_t latchedBgSceneKey = 0u;
    std::vector<GSSceneLight> latchedSceneLights;
    GSPresentationRequest request{};
    {
        std::unique_lock<std::recursive_mutex> stateLock(m_stateMutex);
        ps2gs_internal::ScopedStateLockMark lockMark(this);
        m_frameCount.fetch_add(1u, std::memory_order_relaxed);
        if (!buildHostPresentationRequestUnlocked(fullFrameHeight, movie, request))
            return false;
        if (vsyncTickOverride.has_value())
            request.vsyncTick = *vsyncTickOverride;

        const bool useCommitted = asyncWorker && asyncWorker->hasCommittedDisp.load(std::memory_order_acquire);
        if (movie)
        {
            if (!useCommitted)
                m_frameContentAspect = 0.0f;
            latchedAspect = 4.0f / 3.0f;
        }
        else if (useCommitted)
        {
            latchedCamera = asyncWorker->committedCamera;
            latchedAspect = asyncWorker->committedAspect;
            latchedBgSceneKey = asyncWorker->committedBgKey;
            latchedSceneLights = asyncWorker->committedLights;
        }
        else
        {
            latchedCamera = m_frameCamera;
            latchedAspect = m_frameContentAspect;
            latchedBgSceneKey = m_frameBgSceneKey;
            latchedSceneLights = std::move(m_frameSceneLights);
        }
        if (!useCommitted)
        {
            m_frameCamera = {};
            m_frameBgSceneKey = 0u;
            m_frameSceneLights.clear();
        }

        {
            std::shared_lock<std::shared_mutex> backendLock(m_backendLifetimeMutex);
            if (m_backend)
            {
                m_backend->Flush();
                m_backend->Sync(GSSyncReason::Presentation);
                if (!m_backend->PresentGpuWithCommit(request, out, &releaseStateOnCommit, &stateLock))
                    out = GSGpuFrame{};
            }
        }
        releaseStateOnCommit(&stateLock);
    }

    if (static_cast<bool>(out))
    {
        out.camera = latchedCamera;
        if (movie)
        {
            out.bgSceneKey = 0u;
            out.eteDepth.reset();
            out.sceneLights.clear();
        }
        else
        {
            if (latchedBgSceneKey != 0u)
                out.bgSceneKey = latchedBgSceneKey;
            if (out.widescreen2dBackdrop)
            {
                const float target = ps2post::resolveTargetAspect();
                if (target > (4.0f / 3.0f) + 0.01f)
                    latchedAspect = 16.0f / 9.0f;
            }
            const bool wantJ = ps2post::isDepthEffectActive();
            const bool wantHdrLights = ps2post::hdrActive.load(std::memory_order_relaxed) && ps2post::hdrLightsValue() > 0.0f;
            if (wantJ || wantHdrLights)
            {
                bool eteDepthPending = false;
                if (out.bgSceneKey != 0u)
                {
                    std::shared_lock<std::shared_mutex> backendLock(m_backendLifetimeMutex);
                    if (auto *vk = dynamic_cast<GSVulkanBackend *>(m_backend.get()))
                    {
                        if (wantJ)
                        {
                            out.eteDepth = vk->QueryEteDepth(out.bgSceneKey);
                            eteDepthPending = (!out.eteDepth && vk->HasEteDepthEntry(out.bgSceneKey));
                        }
                        if (!eteDepthPending)
                            vk->QueryEteLights(out.bgSceneKey, out.sceneLights);
                    }
                }
                if (!eteDepthPending && !latchedSceneLights.empty() && out.sceneLights.size() < 32u)
                {
                    // Prioritize directional and ambient runtime lights before point lights if cap is tight.
                    for (int pass = 0; pass < 2 && out.sceneLights.size() < 32u; ++pass)
                    {
                        for (const GSSceneLight &lt : latchedSceneLights)
                        {
                            if (out.sceneLights.size() >= 32u)
                                break;
                            const bool highPrio = (lt.flags & (kSceneLightDirectional | kSceneLightAmbient)) != 0u;
                            if ((pass == 0) == highPrio)
                                out.sceneLights.push_back(lt);
                        }
                    }
                }
                if (wantHdrLights && !out.sceneLights.empty() && out.hdrLights.size() < 128u)
                {
                    const float aspect = (latchedAspect > 0.5f) ? latchedAspect : (4.0f / 3.0f);
                    for (const GSSceneLight &lt : out.sceneLights)
                    {
                        if (out.hdrLights.size() >= 128u)
                            break;
                        if ((lt.flags & (kSceneLightAmbient | kSceneLightDirectional)) != 0u)
                            continue;
                        if ((lt.flags & kSceneLightHas2d) != 0u && lt.radius2d > 0.0f)
                        {
                            float su = lt.u;
                            float sr = lt.radius2d;
                            if (!out.widescreen2dBackdrop && lt.wideW > lt.origW && lt.origW > 0u)
                            {
                                const float span = static_cast<float>(lt.origW) / static_cast<float>(lt.wideW);
                                const float base = static_cast<float>(lt.anchorX) / static_cast<float>(lt.wideW);
                                su = (lt.u - base) / span;
                                sr = lt.radius2d / span;
                            }
                            const float rx = std::clamp(sr, 0.008f, 0.25f);
                            const float ry = std::clamp(rx * aspect, 0.008f, 0.35f);
                            if (su + rx < 0.0f || su - rx > 1.0f || lt.v + ry < 0.0f || lt.v - ry > 1.0f)
                                continue;
                            out.hdrLights.push_back({su - rx, lt.v - ry, su + rx, lt.v + ry});
                        }
                        else if ((lt.flags & kSceneLightHas3d) != 0u && out.camera.valid && out.camera.clipSpace &&
                                 (out.camera.depthProjKind == GSDepthProjKind::GsScreen ||
                                  out.camera.depthProjKind == GSDepthProjKind::ClipNeg1To1 ||
                                  out.camera.depthProjKind == GSDepthProjKind::Clip0To1))
                        {
                            const float *V = out.camera.view;
                            const float *P = out.camera.proj;
                            const float vx = V[0] * lt.posX + V[4] * lt.posY + V[8] * lt.posZ + V[12];
                            const float vy = V[1] * lt.posX + V[5] * lt.posY + V[9] * lt.posZ + V[13];
                            const float vz = V[2] * lt.posX + V[6] * lt.posY + V[10] * lt.posZ + V[14];
                            const float vw = V[3] * lt.posX + V[7] * lt.posY + V[11] * lt.posZ + V[15];
                            const float cx = P[0] * vx + P[4] * vy + P[8] * vz + P[12] * vw;
                            const float cy = P[1] * vx + P[5] * vy + P[9] * vz + P[13] * vw;
                            const float cw = P[3] * vx + P[7] * vy + P[11] * vz + P[15] * vw;
                            if (cw <= 1e-4f)
                                continue;
                            const float vpW = out.camera.viewport[2] > 1.0f ? out.camera.viewport[2] : 640.0f;
                            const float vpH = out.camera.viewport[3] > 1.0f ? out.camera.viewport[3] : 448.0f;
                            float su = 0.5f, sv = 0.5f, sr = 0.05f;
                            if (out.camera.depthProjKind == GSDepthProjKind::GsScreen)
                            {
                                su = (cx / cw) / vpW + 0.5f;
                                sv = (cy / cw) / vpH + 0.5f;
                                sr = std::clamp((lt.radius3d * std::abs(P[0]) / cw) / vpW, 0.015f, 0.20f);
                            }
                            else
                            {
                                su = (cx / cw) * 0.5f + 0.5f;
                                sv = (cy / cw) * 0.5f + 0.5f;
                                sr = std::clamp((lt.radius3d * std::abs(P[0]) / cw) * 0.5f, 0.015f, 0.20f);
                            }
                            const float ry = std::clamp(sr * aspect, 0.015f, 0.25f);
                            if (su + sr < 0.0f || su - sr > 1.0f || sv + ry < 0.0f || sv - ry > 1.0f)
                                continue;
                            out.hdrLights.push_back({su - sr, sv - ry, su + sr, sv + ry});
                        }
                    }
                }
            }
        }
        out.contentAspect = latchedAspect;
    }

    // The pixels stay on the GPU, so the stored frame is empty and copyLatchedHostPresentationFrame returns nothing.
    const bool hasFrame = static_cast<bool>(out);
    storeLatchedFrameInfo({}, out.width, out.height, out.displayFbp, out.sourceFbp, out.usedPreferred, hasFrame);
    return hasFrame;
}

bool GS::latchHostFramePacketGpu(uint32_t fullFrameHeight, FramePacket &out, bool movie, std::optional<uint64_t> vsyncTickOverride)
{
    GSGpuFrame gpu{};
    if (!latchHostPresentationFrameGpu(fullFrameHeight, gpu, movie, vsyncTickOverride))
    {
        out = FramePacket{};
        return false;
    }
    gpu.movie = movie;
    out = FramePacket::fromGpuFrame(gpu);
    return static_cast<bool>(out);
}

const GSHostGpuContext *GS::hostGpuContext() const
{
    std::shared_lock<std::shared_mutex> backendLock(m_backendLifetimeMutex);
    return m_backend ? m_backend->HostGpuContext() : nullptr;
}

void GS::setRenderScale(uint32_t scale, GSScaleMode mode)
{
    ps2gs_internal::drainAsync(this);
    m_scaleMode.store(static_cast<uint8_t>(mode), std::memory_order_relaxed);
    std::shared_lock<std::shared_mutex> backendLock(m_backendLifetimeMutex);
    if (m_backend)
        m_backend->SetRenderScale(scale < 1u ? 1u : (scale > 8u ? 8u : scale), mode);
}

uint32_t GS::renderScale() const
{
    std::shared_lock<std::shared_mutex> backendLock(m_backendLifetimeMutex);
    return m_backend ? m_backend->RenderScale() : 1u;
}

GSScaleMode GS::renderScaleMode() const
{
    return static_cast<GSScaleMode>(m_scaleMode.load(std::memory_order_relaxed));
}

bool GS::hardwareRasterAvailable() const
{
    std::shared_lock<std::shared_mutex> backendLock(m_backendLifetimeMutex);
    return m_backend && m_backend->HardwareRasterAvailable();
}

void GS::setTextureFilter(GSTexFilter filter, uint32_t anisotropy)
{
    ps2gs_internal::drainAsync(this);
    std::unique_lock<std::shared_mutex> backendLock(m_backendLifetimeMutex);
    m_texFilter = filter;
    m_texAnisotropy = gsClampAnisotropy(static_cast<int>(anisotropy));
    if (m_backend)
        m_backend->SetTextureFilter(m_texFilter, m_texAnisotropy);
}

GSTexFilter GS::textureFilter() const
{
    std::shared_lock<std::shared_mutex> backendLock(m_backendLifetimeMutex);
    return m_texFilter;
}

uint32_t GS::textureAnisotropy() const
{
    std::shared_lock<std::shared_mutex> backendLock(m_backendLifetimeMutex);
    return m_texAnisotropy;
}

void GS::setHdGameId(const std::string &gameId)
{
    std::unique_lock<std::shared_mutex> backendLock(m_backendLifetimeMutex);
    if (!gameId.empty())
        m_hdGameId = gameId;
}

const std::string &GS::hdGameId() const
{
    std::shared_lock<std::shared_mutex> backendLock(m_backendLifetimeMutex);
    return m_hdGameId;
}

void GS::setHdTextures(bool enabled, const std::string &packDir, const std::string &gameId)
{
    ps2gs_internal::drainAsync(this);
    std::unique_lock<std::shared_mutex> backendLock(m_backendLifetimeMutex);
    if (!gameId.empty())
        m_hdGameId = gameId;
    m_hdPackDir = packDir;
    if (m_backend)
    {
        m_backend->SetHdTextures(enabled, m_hdPackDir, m_hdGameId);
        m_hdEnabled = m_backend->HdTexturesEnabled();
    }
    else
    {
        m_hdEnabled = enabled;
    }
}

bool GS::hdTexturesEnabled() const
{
    std::shared_lock<std::shared_mutex> backendLock(m_backendLifetimeMutex);
    return m_backend ? m_backend->HdTexturesEnabled() : m_hdEnabled;
}

size_t GS::hdTextureCount() const
{
    std::shared_lock<std::shared_mutex> backendLock(m_backendLifetimeMutex);
    return m_backend ? m_backend->HdTextureCount() : 0u;
}

void GS::setPromptVariant(const std::string &variant)
{
    {
        std::shared_lock<std::shared_mutex> backendLock(m_backendLifetimeMutex);
        if (m_promptVariant == variant)
            return;
    }
    ps2gs_internal::drainAsync(this);
    std::unique_lock<std::shared_mutex> backendLock(m_backendLifetimeMutex);
    if (m_promptVariant == variant)
        return;
    m_promptVariant = variant;
    if (m_backend)
        m_backend->SetPromptVariant(m_promptVariant);
}

void GS::setSeparateUiMode(GSSeparateUiMode mode)
{
    ps2gs_internal::drainAsync(this);
    std::unique_lock<std::shared_mutex> backendLock(m_backendLifetimeMutex);
    m_separateUiMode = mode;
    if (m_backend)
        m_backend->SetSeparateUiMode(mode);
}

GSSeparateUiMode GS::separateUiMode() const
{
    std::shared_lock<std::shared_mutex> backendLock(m_backendLifetimeMutex);
    return m_backend ? m_backend->SeparateUiMode() : m_separateUiMode;
}

void GS::setSeparateUiChecker(bool (*fn)())
{
    std::unique_lock<std::shared_mutex> backendLock(m_backendLifetimeMutex);
    m_separateUiChecker = fn;
    if (m_backend)
        m_backend->SetSeparateUiChecker(fn);
}

void GS::setUiFallbackHeuristic(bool enabled)
{
    std::unique_lock<std::shared_mutex> backendLock(m_backendLifetimeMutex);
    m_uiFallbackHeuristic = enabled;
    if (m_backend)
        m_backend->SetUiFallbackHeuristic(enabled);
}

bool GS::uiFallbackHeuristic() const
{
    std::shared_lock<std::shared_mutex> backendLock(m_backendLifetimeMutex);
    return m_uiFallbackHeuristic;
}

void GS::registerDrawTagTextureHash(uint64_t hash, GSDrawTag tag)
{
    if (hash == 0u)
        return;
    std::unique_lock<std::shared_mutex> backendLock(m_backendLifetimeMutex);
    m_drawTagTextureHashes.emplace_back(hash, tag);
    if (m_backend)
        m_backend->RegisterDrawTagTextureHash(hash, tag);
}

void GS::clearDrawTagTextureHashes()
{
    std::unique_lock<std::shared_mutex> backendLock(m_backendLifetimeMutex);
    m_drawTagTextureHashes.clear();
    if (m_backend)
        m_backend->ClearDrawTagTextureHashes();
}

void GS::notifyDisplayFbp(uint32_t fbpBlock)
{
    if (GsAsyncWorker *w = lookupAsyncWorkerFast(this))
    {
        CommittedDisplayState snap{};
        const CommittedDisplayState *snapPtr = nullptr;
        if (m_privRegs)
        {
            std::unique_lock<std::mutex> regLock;
            if (m_privRegsMutex)
                regLock = std::unique_lock<std::mutex>(*m_privRegsMutex);
            snap.pmode = m_privRegs->pmode;
            snap.smode2 = m_privRegs->smode2;
            snap.dispfb1 = m_privRegs->dispfb1;
            snap.display1 = m_privRegs->display1;
            snap.dispfb2 = m_privRegs->dispfb2;
            snap.display2 = m_privRegs->display2;
            snap.bgcolor = m_privRegs->bgcolor;
            snap.vsyncTick = m_privRegs->vsyncTick.load(std::memory_order_acquire);
            snapPtr = &snap;
        }
        w->enqueueNotifyDisplayFbp(fbpBlock, snapPtr);
        return;
    }
    {
        std::shared_lock<std::shared_mutex> backendLock(m_backendLifetimeMutex);
        if (m_backend)
            m_backend->NotifyDisplayFbp(fbpBlock);
    }
    if (g_activeWorkerCommit && g_pendingCommittedDisp)
    {
        std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
        g_activeWorkerCommit->committedDisp = *g_pendingCommittedDisp;
        g_activeWorkerCommit->committedCamera = m_frameCamera;
        g_activeWorkerCommit->committedAspect = m_frameContentAspect;
        g_activeWorkerCommit->committedBgKey = m_frameBgSceneKey;
        g_activeWorkerCommit->committedLights = std::move(m_frameSceneLights);
        m_frameCamera = {};
        m_frameBgSceneKey = 0u;
        m_frameSceneLights.clear();
        g_activeWorkerCommit->hasCommittedDisp.store(true, std::memory_order_release);
    }
}

void GS::setFrameCamera(const GSCameraData &camera)
{
    if (GsAsyncWorker *w = lookupAsyncWorkerFast(this))
    {
        w->enqueue(GsAsyncCmdKind::SetFrameCamera, 0u, &camera, static_cast<uint32_t>(sizeof(camera)));
        return;
    }
    std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
    // Keep metric GsScreen/clip-space camera intact if a later VU1 fused-matrix kick runs in the same frame.
    if (!camera.clipSpace && m_frameCamera.valid && m_frameCamera.clipSpace)
        return;
    m_frameCamera = camera;
}

void GS::setFrameContentAspect(float aspect)
{
    if (GsAsyncWorker *w = lookupAsyncWorkerFast(this))
    {
        w->enqueue(GsAsyncCmdKind::SetFrameAspect, 0u, &aspect, static_cast<uint32_t>(sizeof(aspect)));
        return;
    }
    std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
    m_frameContentAspect = aspect;
}

float GS::frameContentAspect() const
{
    ps2gs_internal::drainAsync(this);
    std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
    return m_frameContentAspect;
}

void GS::setFrameBgSceneKey(uint64_t key)
{
    if (GsAsyncWorker *w = lookupAsyncWorkerFast(this))
    {
        w->enqueue(GsAsyncCmdKind::SetFrameBgKey, 0u, &key, static_cast<uint32_t>(sizeof(key)));
        return;
    }
    std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
    m_frameBgSceneKey = key;
}

uint64_t GS::frameBgSceneKey() const
{
    ps2gs_internal::drainAsync(this);
    std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
    return m_frameBgSceneKey;
}

void GS::setFrameSceneLights(const GSSceneLight *lights, size_t count)
{
    if (GsAsyncWorker *w = lookupAsyncWorkerFast(this))
    {
        const size_t n = (lights && count != 0u) ? std::min<size_t>(count, 32u) : 0u;
        w->enqueue(GsAsyncCmdKind::SetFrameLights, 0u, lights, static_cast<uint32_t>(n * sizeof(GSSceneLight)));
        return;
    }
    std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
    m_frameSceneLights.clear();
    if (!lights || count == 0u)
        return;
    const size_t n = std::min<size_t>(count, 32u);
    m_frameSceneLights.assign(lights, lights + n);
}

void GS::setDrawTagXScale(GSDrawTag tag, float scaleX, float centerPx)
{
    const uint8_t idx = static_cast<uint8_t>(tag);
    if (idx >= m_drawTagScaleX.size())
        return;
    if (GsAsyncWorker *w = lookupAsyncWorkerFast(this))
    {
        const float vals[2] = {scaleX, centerPx};
        w->enqueue(GsAsyncCmdKind::SetDrawTagScale, idx, vals, static_cast<uint32_t>(sizeof(vals)));
        return;
    }
    std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
    m_drawTagScaleX[idx] = (scaleX > 0.05f && scaleX < 4.0f) ? scaleX : 1.0f;
    m_drawTagCenterX[idx] = centerPx;
}

ps2gs::HdWidescreenResidency GS::queryWidescreenBackdrop(uint64_t canonicalKey, bool requestIfMissing) const
{
    ps2gs_internal::drainAsync(this);
    std::shared_lock<std::shared_mutex> backendLock(m_backendLifetimeMutex);
    auto *vk = dynamic_cast<GSVulkanBackend *>(m_backend.get());
    return vk ? vk->QueryWidescreenBackdrop(canonicalKey, requestIfMissing) : ps2gs::HdWidescreenResidency{};
}

uint64_t GS::lastBackgroundSetKey() const
{
    ps2gs_internal::drainAsync(this);
    std::shared_lock<std::shared_mutex> backendLock(m_backendLifetimeMutex);
    auto *vk = dynamic_cast<GSVulkanBackend *>(m_backend.get());
    return vk ? vk->LastBackgroundSetKey() : 0u;
}

namespace
{
    struct ScopedBackendBatchFlush
    {
        GSRasterBackend *backend;
        explicit ScopedBackendBatchFlush(GSRasterBackend *b) noexcept : backend(b) {}
        ~ScopedBackendBatchFlush() noexcept
        {
            if (backend && backend->ManagesOwnAsyncWorker())
                backend->Flush();
        }
    };
}

bool GS::submitWidescreenWings(uint64_t sceneKey, float scrollY, float viewH, GSDrawTag tag)
{
    if (sceneKey == 0u || viewH <= 0.0f)
        return false;
    ps2gs_internal::drainAsync(this);
    const ps2gs::HdWidescreenResidency ws = queryWidescreenBackdrop(sceneKey, true);
    if (ws.hdId <= 0 || ws.wideW <= ws.origW || ws.origH == 0u)
        return false;

    std::lock_guard<std::recursive_mutex> stateLock(m_stateMutex);
    std::shared_lock<std::shared_mutex> backendLock(m_backendLifetimeMutex);
    if (!m_backend)
        return false;
    ScopedBackendBatchFlush batchFlush(m_backend.get());
    if (auto *vk = dynamic_cast<GSVulkanBackend *>(m_backend.get()))
        vk->TouchHdLayerTag(ws.layerTag);

    const GSContext &ctx = activeContext();
    const float wideW = static_cast<float>(ws.wideW);
    const float origW = static_cast<float>(ws.origW);
    const float anchorX = static_cast<float>(ws.anchorX);
    const float ofx = static_cast<float>(ctx.xyoffset.ofx) * (1.0f / 16.0f);
    const float ofy = static_cast<float>(ctx.xyoffset.ofy) * (1.0f / 16.0f);

    const float leftScreenX1 = 640.0f * (anchorX / wideW);
    const float rightScreenX0 = 640.0f * ((anchorX + origW) / wideW);
    const float v0 = std::clamp(scrollY, 0.0f, static_cast<float>(ws.origH));
    const float v1 = std::clamp(scrollY + viewH, 0.0f, static_cast<float>(ws.origH));

    auto emitWing = [&](float sx0, float sx1, float u0, float u1) {
        if (sx1 <= sx0 + 0.01f || u1 <= u0 + 0.01f)
            return;
        GSPrimitiveBatch batch{};
        batch.vertexCount = 2u;
        batch.state.context = ctx;
        batch.state.context.scissor = GSScissorReg{0u, 639u, 0u, static_cast<uint16_t>(std::max(1, static_cast<int>(viewH) - 1))};
        batch.state.context.zbuf.zmask = true;
        batch.state.context.test = 0u;
        batch.state.context.tex0 = GSTex0Reg{};
        batch.state.context.tex0.tcc = true;
        batch.state.context.tex0.tfx = 1u; // decal
        batch.state.context.clamp = 0x5u;   // CLAMP U & V
        batch.state.prim = GSPrimReg{};
        batch.state.prim.type = GS_PRIM_SPRITE;
        batch.state.prim.tme = true;
        batch.state.prim.fst = true;
        batch.state.prim.abe = false;
        batch.state.textureWidth = ws.wideW;
        batch.state.textureHeight = ws.origH;
        batch.state.linearFilter = true;
        batch.state.drawTag = tag;
        batch.state.drawTagExplicit = true;
        batch.state.overrideHdId = static_cast<uint32_t>(ws.hdId);
        batch.state.overrideHdKey = sceneKey;

        batch.vertices[0].x = ofx + sx0;
        batch.vertices[0].y = ofy + 0.0f;
        batch.vertices[0].u = static_cast<uint16_t>(std::lround(u0 * 16.0f));
        batch.vertices[0].v = static_cast<uint16_t>(std::lround(v0 * 16.0f));
        batch.vertices[0].r = batch.vertices[0].g = batch.vertices[0].b = batch.vertices[0].a = 0x80u;

        batch.vertices[1].x = ofx + sx1;
        batch.vertices[1].y = ofy + viewH;
        batch.vertices[1].u = static_cast<uint16_t>(std::lround(u1 * 16.0f));
        batch.vertices[1].v = static_cast<uint16_t>(std::lround(v1 * 16.0f));
        batch.vertices[1].r = batch.vertices[1].g = batch.vertices[1].b = batch.vertices[1].a = 0x80u;

        m_backend->Submit(batch);
    };

    emitWing(0.0f, leftScreenX1, 0.0f, anchorX);
    emitWing(rightScreenX0, 640.0f, anchorX + origW, wideW);
    return true;
}

namespace
{
    std::atomic<bool> g_vu1KickSourcesEverUsed{false};
}

void GS::setVu1KickSources(const GSVertexSource *sources, size_t count)
{
    if (!sources || count == 0u)
    {
        if (!g_vu1KickSourcesEverUsed.load(std::memory_order_relaxed))
            return;
        if (GsAsyncWorker *w = lookupAsyncWorkerFast(this))
        {
            w->enqueue(GsAsyncCmdKind::ClearVu1KickSources, 0u, nullptr, 0u);
            return;
        }
        std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
        m_vu1KickSources.clear();
        m_vu1KickCursor = 0u;
        return;
    }
    g_vu1KickSourcesEverUsed.store(true, std::memory_order_relaxed);
    if (GsAsyncWorker *w = lookupAsyncWorkerFast(this))
    {
        w->enqueue(GsAsyncCmdKind::SetVu1KickSources, 0u, sources, static_cast<uint32_t>(count * sizeof(GSVertexSource)));
        return;
    }
    std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
    m_vu1KickSources.assign(sources, sources + count);
    m_vu1KickCursor = 0u;
}

void GS::clearVu1KickSources()
{
    if (!g_vu1KickSourcesEverUsed.load(std::memory_order_relaxed))
        return;
    if (GsAsyncWorker *w = lookupAsyncWorkerFast(this))
    {
        w->enqueue(GsAsyncCmdKind::ClearVu1KickSources, 0u, nullptr, 0u);
        return;
    }
    std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
    m_vu1KickSources.clear();
    m_vu1KickCursor = 0u;
}

bool GS::copyLatchedHostPresentationFrame(std::vector<uint8_t> &outPixels,
                                          uint32_t &outWidth,
                                          uint32_t &outHeight,
                                          uint32_t *outDisplayFbp,
                                          uint32_t *outSourceFbp,
                                          bool *outUsedPreferred) const
{
    std::lock_guard<std::mutex> lock(m_presentationMutex);
    if (!m_hasHostPresentationFrame || m_hostPresentationFrame.empty())
    {
        outPixels.clear();
        outWidth = 0u;
        outHeight = 0u;
        if (outDisplayFbp)
            *outDisplayFbp = 0u;
        if (outSourceFbp)
            *outSourceFbp = 0u;
        if (outUsedPreferred)
            *outUsedPreferred = false;
        return false;
    }

    outWidth = m_hostPresentationWidth;
    outHeight = m_hostPresentationHeight;
    if (outDisplayFbp)
        *outDisplayFbp = m_hostPresentationDisplayFbp;
    if (outSourceFbp)
        *outSourceFbp = m_hostPresentationSourceFbp;
    if (outUsedPreferred)
        *outUsedPreferred = m_hostPresentationUsedPreferred;

    // Backends present packed rows (stride = width), so the frame copies in one piece.
    const size_t bytes = static_cast<size_t>(outWidth) * outHeight * 4u;
    if (bytes > m_hostPresentationFrame.size())
    {
        outPixels.clear();
        outWidth = 0u;
        outHeight = 0u;
        if (outDisplayFbp)
            *outDisplayFbp = 0u;
        if (outSourceFbp)
            *outSourceFbp = 0u;
        if (outUsedPreferred)
            *outUsedPreferred = false;
        return false;
    }
    outPixels.assign(m_hostPresentationFrame.begin(), m_hostPresentationFrame.begin() + bytes);
    return true;
}

void GS::processGIFPacket(const uint8_t *data, uint32_t sizeBytes)
{
    if (!data || sizeBytes < 16)
        return;
    if (GsAsyncWorker *w = lookupAsyncWorkerFast(this))
    {
        applyPrivRegsFromGifPacketSync(m_privRegs, m_privRegsMutex, data, sizeBytes);
        w->enqueue(GsAsyncCmdKind::GifPacket, 0u, data, sizeBytes);
        return;
    }
#if defined(__SSE2__) || defined(_M_X64)
    // Sync path (PS2X_GS_ASYNC=0 or CPU backend) can be entered from VU1 XGKICK with RZ+FTZ+DAZ active;
    // normalize MXCSR to default round-to-nearest so sync and async MTGS rasterize identically.
    struct ScopedDefaultMxcsr
    {
        uint32_t saved;
        bool changed;
        ScopedDefaultMxcsr() noexcept : saved(_mm_getcsr()), changed((saved & 0xE040u) != 0u)
        {
            if (changed)
                _mm_setcsr(saved & ~0xE040u);
        }
        ~ScopedDefaultMxcsr() noexcept
        {
            if (changed)
                _mm_setcsr(saved);
        }
    } mxcsrDefaultGuard;
#endif
    ps2x::prof::Scope profScope(ps2x::prof::PhaseGs);
    std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
    if (!m_backend)
        return;
    ScopedBackendBatchFlush batchFlush(m_backend.get());

    if (tryProcessNativeImageUploadPacket(data, sizeBytes))
        return;

    PS2_IF_AGRESSIVE_LOGS({
        const uint32_t packetIndex = s_debugGifPacketCount.fetch_add(1, std::memory_order_relaxed);
        if (packetIndex < 48u)
        {
            const uint64_t tagLo = loadLE64(data);
            const uint32_t nloop = static_cast<uint32_t>(tagLo & 0x7FFFu);
            const uint8_t flg = static_cast<uint8_t>((tagLo >> 58) & 0x3u);
            uint32_t nreg = static_cast<uint32_t>((tagLo >> 60) & 0xFu);
            if (nreg == 0u)
                nreg = 16u;
            RUNTIME_LOG("[gs:gif] idx=" << packetIndex
                                        << " size=" << sizeBytes
                                        << " nloop=" << nloop
                                        << " flg=" << static_cast<uint32_t>(flg)
                                        << " nreg=" << nreg
                                        << " ctx0fbp=" << m_ctx[0].frame.fbp
                                        << " ctx1fbp=" << m_ctx[1].frame.fbp
                                        << std::endl);
        }
    });

    uint32_t offset = 0;
    while (offset + 16 <= sizeBytes)
    {
        uint64_t tagLo = loadLE64(data + offset);
        uint64_t tagHi = loadLE64(data + offset + 8);
        offset += 16;

        m_curQ = 1.0f;

        uint32_t nloop = static_cast<uint32_t>(tagLo & 0x7FFF);
        uint8_t flg = static_cast<uint8_t>((tagLo >> 58) & 0x3);
        uint32_t nreg = static_cast<uint32_t>((tagLo >> 60) & 0xF);
        if (nreg == 0)
            nreg = 16;

        recordGifTagDebugEventUnlocked(sizeBytes, nloop, flg, nreg);

        bool pre = ((tagLo >> 46) & 1) != 0;
        if (pre)
        {
            writeRegisterUnlocked(GS_REG_PRIM, (tagLo >> 47) & 0x7FF);
        }

        uint8_t regs[16];
        for (uint32_t i = 0; i < nreg; ++i)
            regs[i] = static_cast<uint8_t>((tagHi >> (i * 4)) & 0xF);

        if (flg == GIF_FMT_PACKED)
        {
            for (uint32_t loop = 0; loop < nloop; ++loop)
            {
                for (uint32_t r = 0; r < nreg; ++r)
                {
                    if (offset + 16 > sizeBytes)
                        return;
                    uint64_t lo = loadLE64(data + offset);
                    uint64_t hi = loadLE64(data + offset + 8);
                    offset += 16;
                    writeRegisterPacked(regs[r], lo, hi);
                }
            }
        }
        else if (flg == GIF_FMT_REGLIST)
        {
            for (uint32_t loop = 0; loop < nloop; ++loop)
            {
                for (uint32_t r = 0; r < nreg; ++r)
                {
                    if (offset + 8 > sizeBytes)
                        return;
                    writeRegisterUnlocked(regs[r], loadLE64(data + offset));
                    offset += 8;
                }
            }
            if ((nloop * nreg) & 1)
                offset += 8;
        }
        else if (flg == GIF_FMT_IMAGE || flg == GIF_FMT_DISABLED)
        {
            // FLG=3 ("disabled" in the GS manual) behaves exactly like IMAGE: NLOOP qwords of image data.
            uint32_t imageBytes = nloop * 16;
            if (offset + imageBytes > sizeBytes)
                imageBytes = sizeBytes - offset;
            processImageData(data + offset, imageBytes);
            offset += imageBytes;
        }
    }
}

bool GS::processNativePackedGIFPacket(const uint8_t *data, uint32_t sizeBytes)
{
    if (!data || sizeBytes < 16u)
        return false;
    if (GsAsyncWorker *w = lookupAsyncWorkerFast(this))
    {
        if (!validatePackedGifPacket(data, sizeBytes))
            return false;
        applyPrivRegsFromGifPacketSync(m_privRegs, m_privRegsMutex, data, sizeBytes);
        w->enqueue(GsAsyncCmdKind::NativePackedGif, 0u, data, sizeBytes);
        return true;
    }
    std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
    if (!m_backend)
        return false;
    ScopedBackendBatchFlush batchFlush(m_backend.get());

    if (!validatePackedGifPacket(data, sizeBytes))
        return false;

    const bool processed = visitPackedGifPacket(data, sizeBytes, [&](const PackedGifPacketTag &tag)
                                                {
        m_curQ = 1.0f;

        recordGifTagDebugEventUnlocked(sizeBytes, tag.nloop, GIF_FMT_PACKED, tag.nreg);

        const bool pre = ((tag.lo >> 46u) & 1u) != 0u;
        if (pre)
            writeRegisterUnlocked(GS_REG_PRIM, (tag.lo >> 47u) & 0x7FFu);

        uint32_t offset = tag.payloadOffset;
        for (uint32_t loop = 0u; loop < tag.nloop; ++loop)
        {
            for (uint32_t r = 0u; r < tag.nreg; ++r)
            {
                const uint64_t lo = loadLE64(data + offset);
                const uint64_t hi = loadLE64(data + offset + 8u);
                offset += 16u;
                writeRegisterPacked(tag.regs[r], lo, hi);
            }
        }

        return true; });

    if (!processed)
        return false;

    ++m_nativePackedGIFPacketCount;
    return true;
}

void GS::uploadImageNative(uint64_t bitbltbuf,
                           uint64_t trxpos,
                           uint64_t trxreg,
                           uint64_t trxdir,
                           const uint8_t *data,
                           uint32_t sizeBytes)
{
    if (!data || sizeBytes == 0u)
        return;
    if (GsAsyncWorker *w = lookupAsyncWorkerFast(this))
    {
        const uint64_t regs[4] = {bitbltbuf, trxpos, trxreg, trxdir};
        w->enqueue2(GsAsyncCmdKind::UploadImageNative, 0u,
                    regs, static_cast<uint32_t>(sizeof(regs)), data, sizeBytes);
        return;
    }
    ps2x::prof::Scope profScope(ps2x::prof::PhaseGs);
    std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
    ScopedBackendBatchFlush batchFlush(m_backend.get());
    uploadImageNativeUnlocked(bitbltbuf, trxpos, trxreg, trxdir, data, sizeBytes);
}

void GS::uploadImageNativeUnlocked(uint64_t bitbltbuf,
                                   uint64_t trxpos,
                                   uint64_t trxreg,
                                   uint64_t trxdir,
                                   const uint8_t *data,
                                   uint32_t sizeBytes)
{
    if (!data || sizeBytes == 0 || !m_backend)
        return;

    writeRegisterUnlocked(GS_REG_BITBLTBUF, bitbltbuf);
    writeRegisterUnlocked(GS_REG_TRXPOS, trxpos);
    writeRegisterUnlocked(GS_REG_TRXREG, trxreg);
    writeRegisterUnlocked(GS_REG_TRXDIR, trxdir);
    processImageData(data, sizeBytes);
    ++m_nativeImageUploadCount;
}

bool GS::tryProcessNativeImageUploadPacket(const uint8_t *data, uint32_t sizeBytes)
{
    constexpr uint32_t kSetupRegisters = 4u;
    constexpr uint32_t kPackedAdPayloadBytes = kSetupRegisters * 16u;
    constexpr uint64_t kPackedAdDescriptor = 0x0Eull;

    if (!data || sizeBytes < 16u + kPackedAdPayloadBytes + 16u)
        return false;

    const uint64_t setupTagLo = loadLE64(data);
    const uint64_t setupTagHi = loadLE64(data + 8u);
    const uint32_t setupNloop = static_cast<uint32_t>(setupTagLo & 0x7FFFu);
    const uint8_t setupFlg = static_cast<uint8_t>((setupTagLo >> 58u) & 0x3u);
    uint32_t setupNreg = static_cast<uint32_t>((setupTagLo >> 60u) & 0xFu);
    if (setupNreg == 0u)
        setupNreg = 16u;

    if (setupNloop != kSetupRegisters ||
        setupFlg != GIF_FMT_PACKED ||
        setupNreg != 1u ||
        (setupTagHi & 0xFull) != kPackedAdDescriptor)
    {
        return false;
    }

    uint64_t regs[kSetupRegisters] = {};
    uint32_t offset = 16u;
    constexpr uint8_t expectedRegs[kSetupRegisters] = {
        GS_REG_BITBLTBUF,
        GS_REG_TRXPOS,
        GS_REG_TRXREG,
        GS_REG_TRXDIR,
    };

    for (uint32_t i = 0; i < kSetupRegisters; ++i)
    {
        regs[i] = loadLE64(data + offset);
        const uint64_t reg = loadLE64(data + offset + 8u);
        if ((reg & 0xFFu) != expectedRegs[i])
            return false;
        offset += 16u;
    }

    const uint32_t trxdirMode = static_cast<uint32_t>(regs[3] & 0x3ull);
    const uint32_t rrw = static_cast<uint32_t>(regs[2] & 0xFFFull);
    const uint32_t rrh = static_cast<uint32_t>((regs[2] >> 32u) & 0xFFFull);
    if (trxdirMode != 0u || rrw == 0u || rrh == 0u)
        return false;

    if (offset + 16u > sizeBytes)
        return false;

    const uint64_t imageTagLo = loadLE64(data + offset);
    const uint8_t imageFlg = static_cast<uint8_t>((imageTagLo >> 58u) & 0x3u);
    const uint32_t imageNloop = static_cast<uint32_t>(imageTagLo & 0x7FFFu);
    if (imageFlg != GIF_FMT_IMAGE || imageNloop == 0u)
        return false;

    offset += 16u;
    const uint64_t imageBytes64 = static_cast<uint64_t>(imageNloop) * 16ull;
    if (imageBytes64 > 0xFFFFFFFFull)
        return false;
    const uint32_t imageBytes = static_cast<uint32_t>(imageBytes64);
    if (offset + imageBytes != sizeBytes)
        return false;

    uploadImageNativeUnlocked(regs[0], regs[1], regs[2], regs[3], data + offset, imageBytes);
    return true;
}

void GS::writeRegisterPacked(uint8_t regDesc, uint64_t lo, uint64_t hi)
{
    switch (regDesc)
    {
    case 0x00:
        writeRegisterUnlocked(GS_REG_PRIM, lo & 0x7FF);
        break;
    case 0x01:
        m_curR = static_cast<uint8_t>(lo & 0xFF);
        m_curG = static_cast<uint8_t>((lo >> 32) & 0xFF);
        m_curB = static_cast<uint8_t>(hi & 0xFF);
        m_curA = static_cast<uint8_t>((hi >> 32) & 0xFF);
        break;
    case 0x02:
    {
        uint32_t sBits = static_cast<uint32_t>(lo & 0xFFFFFFFF);
        uint32_t tBits = static_cast<uint32_t>((lo >> 32) & 0xFFFFFFFF);
        uint32_t qBits = static_cast<uint32_t>(hi & 0xFFFFFFFF);
        std::memcpy(&m_curS, &sBits, 4);
        std::memcpy(&m_curT, &tBits, 4);
        std::memcpy(&m_curQ, &qBits, 4);
        if (m_curQ == 0.0f)
            m_curQ = 1.0f;
        break;
    }
    case 0x03:
        m_curU = static_cast<uint16_t>(lo & 0x3FFFu);
        m_curV = static_cast<uint16_t>((lo >> 32) & 0x3FFFu);
        break;
    case 0x04:
    {
        uint16_t x = static_cast<uint16_t>(lo & 0xFFFF);
        uint16_t y = static_cast<uint16_t>((lo >> 32) & 0xFFFF);
        uint32_t z = static_cast<uint32_t>((hi >> 4) & 0xFFFFFF);
        uint8_t f = static_cast<uint8_t>((hi >> 36) & 0xFF);
        bool adk = ((hi >> 47) & 1) != 0;
        PS2_IF_AGRESSIVE_LOGS({
            const uint32_t debugIndex = s_debugGsPackedVertexCount.fetch_add(1, std::memory_order_relaxed);
            if (debugIndex < 64u)
            {
                RUNTIME_LOG("[gs:packed-xyzf] idx=" << debugIndex
                                                    << " x=" << x
                                                    << " y=" << y
                                                    << " z=0x" << std::hex << z
                                                    << std::dec
                                                    << " fog=" << static_cast<uint32_t>(f)
                                                    << " kick=" << static_cast<uint32_t>(!adk ? 1u : 0u)
                                                    << " prim=" << static_cast<uint32_t>(m_prim.type)
                                                    << std::endl);
            }
        });
        GSVertex &vtx = m_vtxQueue[m_vtxCount % kMaxVerts];
        vtx.x = static_cast<float>(x) / 16.0f;
        vtx.y = static_cast<float>(y) / 16.0f;
        vtx.z = static_cast<double>(z);
        vtx.r = m_curR;
        vtx.g = m_curG;
        vtx.b = m_curB;
        vtx.a = m_curA;
        vtx.q = m_curQ;
        vtx.s = m_curS;
        vtx.t = m_curT;
        vtx.u = m_curU;
        vtx.v = m_curV;
        vtx.fog = f;
        vertexKick(!adk);
        break;
    }
    case 0x05:
    {
        uint16_t x = static_cast<uint16_t>(lo & 0xFFFF);
        uint16_t y = static_cast<uint16_t>((lo >> 32) & 0xFFFF);
        uint32_t z = static_cast<uint32_t>(hi & 0xFFFFFFFF);
        bool adk = ((hi >> 47) & 1) != 0;
        PS2_IF_AGRESSIVE_LOGS({
            const uint32_t debugIndex = s_debugGsPackedVertexCount.fetch_add(1, std::memory_order_relaxed);
            if (debugIndex < 64u)
            {
                RUNTIME_LOG("[gs:packed-xyz] idx=" << debugIndex
                                                   << " x=" << x
                                                   << " y=" << y
                                                   << " z=0x" << std::hex << z
                                                   << std::dec
                                                   << " kick=" << static_cast<uint32_t>(!adk ? 1u : 0u)
                                                   << " prim=" << static_cast<uint32_t>(m_prim.type)
                                                   << std::endl);
            }
        });
        GSVertex &vtx = m_vtxQueue[m_vtxCount % kMaxVerts];
        vtx.x = static_cast<float>(x) / 16.0f;
        vtx.y = static_cast<float>(y) / 16.0f;
        vtx.z = static_cast<double>(z);
        vtx.r = m_curR;
        vtx.g = m_curG;
        vtx.b = m_curB;
        vtx.a = m_curA;
        vtx.q = m_curQ;
        vtx.s = m_curS;
        vtx.t = m_curT;
        vtx.u = m_curU;
        vtx.v = m_curV;
        vtx.fog = m_curFog;
        vertexKick(!adk);
        break;
    }
    case 0x0A:
        m_curFog = static_cast<uint8_t>((hi >> 36) & 0xFF);
        break;
    case 0x0C:
    {
        PS2_IF_AGRESSIVE_LOGS({
            const uint32_t debugIndex = s_debugGsPackedVertexCount.fetch_add(1, std::memory_order_relaxed);
            if (debugIndex < 64u)
            {
                RUNTIME_LOG("[gs:packed-xyzf3] idx=" << debugIndex
                                                     << " x=" << static_cast<uint32_t>(lo & 0xFFFFu)
                                                     << " y=" << static_cast<uint32_t>((lo >> 32) & 0xFFFFu)
                                                     << " kick=0"
                                                     << " prim=" << static_cast<uint32_t>(m_prim.type)
                                                     << std::endl);
            }
        });
        GSVertex &vtx = m_vtxQueue[m_vtxCount % kMaxVerts];
        vtx.x = static_cast<float>(lo & 0xFFFF) / 16.0f;
        vtx.y = static_cast<float>((lo >> 32) & 0xFFFF) / 16.0f;
        vtx.z = static_cast<double>((hi >> 4) & 0xFFFFFF);
        vtx.r = m_curR;
        vtx.g = m_curG;
        vtx.b = m_curB;
        vtx.a = m_curA;
        vtx.q = m_curQ;
        vtx.s = m_curS;
        vtx.t = m_curT;
        vtx.u = m_curU;
        vtx.v = m_curV;
        vtx.fog = static_cast<uint8_t>((hi >> 36) & 0xFF);
        vertexKick(false);
        break;
    }
    case 0x0D:
    {
        PS2_IF_AGRESSIVE_LOGS({
            const uint32_t debugIndex = s_debugGsPackedVertexCount.fetch_add(1, std::memory_order_relaxed);
            if (debugIndex < 64u)
            {
                RUNTIME_LOG("[gs:packed-xyz3] idx=" << debugIndex
                                                    << " x=" << static_cast<uint32_t>(lo & 0xFFFFu)
                                                    << " y=" << static_cast<uint32_t>((lo >> 32) & 0xFFFFu)
                                                    << " kick=0"
                                                    << " prim=" << static_cast<uint32_t>(m_prim.type)
                                                    << std::endl);
            }
        });
        GSVertex &vtx = m_vtxQueue[m_vtxCount % kMaxVerts];
        vtx.x = static_cast<float>(lo & 0xFFFF) / 16.0f;
        vtx.y = static_cast<float>((lo >> 32) & 0xFFFF) / 16.0f;
        vtx.z = static_cast<double>(hi & 0xFFFFFFFF);
        vtx.r = m_curR;
        vtx.g = m_curG;
        vtx.b = m_curB;
        vtx.a = m_curA;
        vtx.q = m_curQ;
        vtx.s = m_curS;
        vtx.t = m_curT;
        vtx.u = m_curU;
        vtx.v = m_curV;
        vtx.fog = m_curFog;
        vertexKick(false);
        break;
    }
    case 0x0E:
    {
        uint8_t addr = static_cast<uint8_t>(hi & 0xFF);
        writeRegisterUnlocked(addr, lo);
        break;
    }
    case 0x0F:
        break;
    default:
        writeRegisterUnlocked(regDesc, lo);
        break;
    }
}

void GS::writeRegister(uint8_t regAddr, uint64_t value)
{
    if (GsAsyncWorker *w = lookupAsyncWorkerFast(this))
    {
        if (regAddr >= 0x59u && regAddr <= 0x62u)
            applyPrivRegWriteSync(m_privRegs, m_privRegsMutex, regAddr, value);
        w->enqueue(GsAsyncCmdKind::WriteReg, regAddr, &value, static_cast<uint32_t>(sizeof(value)));
        return;
    }
    ps2x::prof::Scope profScope(ps2x::prof::PhaseGs);
    std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
    ScopedBackendBatchFlush batchFlush(m_backend.get());
    writeRegisterUnlocked(regAddr, value);
}

void GS::writeRegisterUnlocked(uint8_t regAddr, uint64_t value)
{
    const bool interestingReg =
        regAddr == GS_REG_PRIM ||
        regAddr == GS_REG_RGBAQ ||
        regAddr == GS_REG_ST ||
        regAddr == GS_REG_UV ||
        regAddr == GS_REG_XYZ2 ||
        regAddr == GS_REG_XYZ3 ||
        regAddr == GS_REG_XYZF2 ||
        regAddr == GS_REG_XYZF3 ||
        regAddr == GS_REG_TEX0_1 ||
        regAddr == GS_REG_TEX0_2 ||
        regAddr == GS_REG_TEX2_1 ||
        regAddr == GS_REG_TEX2_2 ||
        regAddr == GS_REG_TEXCLUT ||
        regAddr == GS_REG_TEXA ||
        regAddr == GS_REG_XYOFFSET_1 ||
        regAddr == GS_REG_XYOFFSET_2 ||
        regAddr == GS_REG_SCISSOR_1 ||
        regAddr == GS_REG_SCISSOR_2 ||
        regAddr == GS_REG_FRAME_1 ||
        regAddr == GS_REG_FRAME_2 ||
        regAddr == GS_REG_ALPHA_1 ||
        regAddr == GS_REG_ALPHA_2 ||
        regAddr == GS_REG_TEST_1 ||
        regAddr == GS_REG_TEST_2 ||
        regAddr == GS_REG_BITBLTBUF ||
        regAddr == GS_REG_TRXPOS ||
        regAddr == GS_REG_TRXREG ||
        regAddr == GS_REG_TRXDIR;

    PS2_IF_AGRESSIVE_LOGS({
        if (interestingReg)
        {
            const uint32_t debugIndex = s_debugGsRegisterCount.fetch_add(1, std::memory_order_relaxed);
            if (debugIndex < 128u)
            {
                RUNTIME_LOG("[gs:reg] idx=" << debugIndex
                                            << " reg=0x" << std::hex << static_cast<uint32_t>(regAddr)
                                            << " value=0x" << value
                                            << std::dec
                                            << std::endl);
            }
        }
    });

    const bool isCopyRelevantReg =
        regAddr == GS_REG_PRIM ||
        regAddr == GS_REG_TEX0_2 ||
        regAddr == GS_REG_TEX1_2 ||
        regAddr == GS_REG_ALPHA_2 ||
        regAddr == GS_REG_TEST_2 ||
        regAddr == GS_REG_PABE ||
        regAddr == GS_REG_FRAME_2 ||
        regAddr == GS_REG_XYOFFSET_2 ||
        regAddr == GS_REG_SCISSOR_2;
    PS2_IF_AGRESSIVE_LOGS({
        if (isCopyRelevantReg &&
            s_debugCopyRegCount.fetch_add(1u, std::memory_order_relaxed) < 64u)
        {
            RUNTIME_LOG("[gs:copy-reg] reg=0x"
                        << std::hex << static_cast<uint32_t>(regAddr)
                        << " value=0x" << value
                        << std::dec
                        << " primCtxt=" << static_cast<uint32_t>(m_prim.ctxt)
                        << " ctx0fbp=" << m_ctx[0].frame.fbp
                        << " ctx1fbp=" << m_ctx[1].frame.fbp
                        << std::endl);
        }
    });

    switch (regAddr)
    {
    case GS_REG_PRIM:
    {
        m_primRegister = decodePrimRegister(value);
        if (m_prmodecont)
        {
            m_prim = m_primRegister;
        }
        else
        {
            // PRIM always selects the primitive topology. With AC=0, all
            // rendering attributes remain sourced from PRMODE.
            m_prim.type = m_primRegister.type;
        }
        m_vtxCount = 0;
        m_vtxIndex = 0;
        break;
    }
    case GS_REG_RGBAQ:
    {
        m_curR = static_cast<uint8_t>(value & 0xFF);
        m_curG = static_cast<uint8_t>((value >> 8) & 0xFF);
        m_curB = static_cast<uint8_t>((value >> 16) & 0xFF);
        m_curA = static_cast<uint8_t>((value >> 24) & 0xFF);
        uint32_t qBits = static_cast<uint32_t>((value >> 32) & 0xFFFFFFFF);
        std::memcpy(&m_curQ, &qBits, 4);
        if (m_curQ == 0.0f)
            m_curQ = 1.0f;
        break;
    }
    case GS_REG_ST:
    {
        uint32_t sBits = static_cast<uint32_t>(value & 0xFFFFFFFF);
        uint32_t tBits = static_cast<uint32_t>((value >> 32) & 0xFFFFFFFF);
        std::memcpy(&m_curS, &sBits, 4);
        std::memcpy(&m_curT, &tBits, 4);
        break;
    }
    case GS_REG_UV:
    {
        m_curU = static_cast<uint16_t>(value & 0x3FFFu);
        m_curV = static_cast<uint16_t>((value >> 16) & 0x3FFFu);
        break;
    }
    case GS_REG_XYZF2:
    case GS_REG_XYZF3:
    {
        GSVertex &vtx = m_vtxQueue[m_vtxCount % kMaxVerts];
        vtx.x = static_cast<float>(value & 0xFFFF) / 16.0f;
        vtx.y = static_cast<float>((value >> 16) & 0xFFFF) / 16.0f;
        vtx.z = static_cast<double>((value >> 32) & 0xFFFFFF);
        vtx.fog = static_cast<uint8_t>((value >> 56) & 0xFF);
        vtx.r = m_curR;
        vtx.g = m_curG;
        vtx.b = m_curB;
        vtx.a = m_curA;
        vtx.q = m_curQ;
        vtx.s = m_curS;
        vtx.t = m_curT;
        vtx.u = m_curU;
        vtx.v = m_curV;
        vertexKick(regAddr == GS_REG_XYZF2);
        break;
    }
    case GS_REG_XYZ2:
    case GS_REG_XYZ3:
    {
        GSVertex &vtx = m_vtxQueue[m_vtxCount % kMaxVerts];
        vtx.x = static_cast<float>(value & 0xFFFF) / 16.0f;
        vtx.y = static_cast<float>((value >> 16) & 0xFFFF) / 16.0f;
        vtx.z = static_cast<double>((value >> 32) & 0xFFFFFFFF);
        vtx.r = m_curR;
        vtx.g = m_curG;
        vtx.b = m_curB;
        vtx.a = m_curA;
        vtx.q = m_curQ;
        vtx.s = m_curS;
        vtx.t = m_curT;
        vtx.u = m_curU;
        vtx.v = m_curV;
        vtx.fog = m_curFog;
        vertexKick(regAddr == GS_REG_XYZ2);
        break;
    }
    case GS_REG_TEX0_1:
    case GS_REG_TEX0_2:
    {
        int ci = (regAddr == GS_REG_TEX0_2) ? 1 : 0;
        auto &t = m_ctx[ci].tex0;
        t.tbp0 = static_cast<uint32_t>(value & 0x3FFF);
        t.tbw = static_cast<uint8_t>((value >> 14) & 0x3F);
        t.psm = static_cast<uint8_t>((value >> 20) & 0x3F);
        t.tw = static_cast<uint8_t>((value >> 26) & 0xF);
        t.th = static_cast<uint8_t>((value >> 30) & 0xF);
        t.tcc = static_cast<uint8_t>((value >> 34) & 0x1);
        t.tfx = static_cast<uint8_t>((value >> 35) & 0x3);
        t.cbp = static_cast<uint32_t>((value >> 37) & 0x3FFF);
        t.cpsm = static_cast<uint8_t>((value >> 51) & 0xF);
        t.csm = static_cast<uint8_t>((value >> 55) & 0x1);
        t.csa = static_cast<uint8_t>((value >> 56) & 0x1F);
        t.cld = static_cast<uint8_t>((value >> 61) & 0x7);
        m_backend->LoadClut(t, m_texclut);
        break;
    }
    case GS_REG_CLAMP_1:
    case GS_REG_CLAMP_2:
    {
        int ci = (regAddr == GS_REG_CLAMP_2) ? 1 : 0;
        m_ctx[ci].clamp = value;
        break;
    }
    case GS_REG_FOG:
        m_curFog = static_cast<uint8_t>((value >> 56) & 0xFF);
        break;
    case GS_REG_TEX1_1:
    case GS_REG_TEX1_2:
    {
        int ci = (regAddr == GS_REG_TEX1_2) ? 1 : 0;
        m_ctx[ci].tex1 = value;
        break;
    }
    case GS_REG_TEX2_1:
    case GS_REG_TEX2_2:
    {
        int ci = (regAddr == GS_REG_TEX2_2) ? 1 : 0;
        auto &t = m_ctx[ci].tex0;
        t.psm = static_cast<uint8_t>((value >> 20) & 0x3F);
        t.cbp = static_cast<uint32_t>((value >> 37) & 0x3FFF);
        t.cpsm = static_cast<uint8_t>((value >> 51) & 0xF);
        t.csm = static_cast<uint8_t>((value >> 55) & 0x1);
        t.csa = static_cast<uint8_t>((value >> 56) & 0x1F);
        t.cld = static_cast<uint8_t>((value >> 61) & 0x7);
        m_backend->LoadClut(t, m_texclut);
        break;
    }
    case GS_REG_XYOFFSET_1:
    case GS_REG_XYOFFSET_2:
    {
        int ci = (regAddr == GS_REG_XYOFFSET_2) ? 1 : 0;
        m_ctx[ci].xyoffset.ofx = static_cast<uint16_t>(value & 0xFFFF);
        m_ctx[ci].xyoffset.ofy = static_cast<uint16_t>((value >> 32) & 0xFFFF);
        break;
    }
    case GS_REG_PRMODECONT:
    {
        m_prmodecont = (value & 1) != 0;
        const GSPrimType type = m_primRegister.type;
        m_prim = m_prmodecont ? m_primRegister : m_prmodeRegister;
        m_prim.type = type;
        break;
    }
    case GS_REG_PRMODE:
    {
        m_prmodeRegister = decodePrimRegister(value);
        if (!m_prmodecont)
        {
            const GSPrimType type = m_primRegister.type;
            m_prim = m_prmodeRegister;
            m_prim.type = type;
        }
        break;
    }
    case GS_REG_TEXCLUT:
        m_texclut.cbw = static_cast<uint8_t>(value & 0x3Fu);
        m_texclut.cou = static_cast<uint8_t>((value >> 6) & 0x3Fu);
        m_texclut.cov = static_cast<uint16_t>((value >> 12) & 0x3FFu);
        break;
    case GS_REG_SCISSOR_1:
    case GS_REG_SCISSOR_2:
    {
        int ci = (regAddr == GS_REG_SCISSOR_2) ? 1 : 0;
        m_ctx[ci].scissor.x0 = static_cast<uint16_t>(value & 0x7FF);
        m_ctx[ci].scissor.x1 = static_cast<uint16_t>((value >> 16) & 0x7FF);
        m_ctx[ci].scissor.y0 = static_cast<uint16_t>((value >> 32) & 0x7FF);
        m_ctx[ci].scissor.y1 = static_cast<uint16_t>((value >> 48) & 0x7FF);
        break;
    }
    case GS_REG_ALPHA_1:
    case GS_REG_ALPHA_2:
    {
        int ci = (regAddr == GS_REG_ALPHA_2) ? 1 : 0;
        m_ctx[ci].alpha = value;
        break;
    }
    case GS_REG_TEST_1:
    case GS_REG_TEST_2:
    {
        int ci = (regAddr == GS_REG_TEST_2) ? 1 : 0;
        // ZTE=0 turns the depth test off: every pixel passes whatever ZTST says (as on hardware and PCSX2).
        // Shadow Hearts draws its battle menu panel with ZTE=0, ZTST=NEVER.
        if (!(value & (1ull << 16)))
            value = (value & ~(3ull << 17)) | (1ull << 17);
        m_ctx[ci].test = value;
        break;
    }
    case GS_REG_FRAME_1:
    case GS_REG_FRAME_2:
    {
        int ci = (regAddr == GS_REG_FRAME_2) ? 1 : 0;
        m_ctx[ci].frame.fbp = static_cast<uint32_t>(value & 0x1FF);
        m_ctx[ci].frame.fbw = static_cast<uint32_t>((value >> 16) & 0x3F);
        m_ctx[ci].frame.psm = static_cast<uint8_t>((value >> 24) & 0x3F);
        m_ctx[ci].frame.fbmsk = static_cast<uint32_t>((value >> 32) & 0xFFFFFFFF);
        break;
    }
    case GS_REG_ZBUF_1:
    case GS_REG_ZBUF_2:
    {
        int ci = (regAddr == GS_REG_ZBUF_2) ? 1 : 0;
        m_ctx[ci].zbuf.zbp = value & 0x1FF;
        m_ctx[ci].zbuf.psm = ((value >> 24) & 0xF) | 0x30;
        m_ctx[ci].zbuf.zmask = (value >> 32) & 1;
        break;
    }
    case GS_REG_FBA_1:
    case GS_REG_FBA_2:
    {
        int ci = (regAddr == GS_REG_FBA_2) ? 1 : 0;
        m_ctx[ci].fba = value;
        break;
    }
    case GS_REG_BITBLTBUF:
    {
        m_bitbltbuf.sbp = static_cast<uint32_t>(value & 0x3FFF);
        m_bitbltbuf.sbw = static_cast<uint8_t>((value >> 16) & 0x3F);
        m_bitbltbuf.spsm = static_cast<uint8_t>((value >> 24) & 0x3F);
        m_bitbltbuf.dbp = static_cast<uint32_t>((value >> 32) & 0x3FFF);
        m_bitbltbuf.dbw = static_cast<uint8_t>((value >> 48) & 0x3F);
        m_bitbltbuf.dpsm = static_cast<uint8_t>((value >> 56) & 0x3F);
        break;
    }
    case GS_REG_TRXPOS:
    {
        m_trxpos.ssax = static_cast<uint16_t>(value & 0x7FF);
        m_trxpos.ssay = static_cast<uint16_t>((value >> 16) & 0x7FF);
        m_trxpos.dsax = static_cast<uint16_t>((value >> 32) & 0x7FF);
        m_trxpos.dsay = static_cast<uint16_t>((value >> 48) & 0x7FF);
        m_trxpos.dir = static_cast<uint8_t>((value >> 59) & 0x3);
        break;
    }
    case GS_REG_TRXREG:
    {
        m_trxreg.rrw = static_cast<uint16_t>(value & 0xFFF);
        m_trxreg.rrh = static_cast<uint16_t>((value >> 32) & 0xFFF);
        break;
    }
    case GS_REG_TRXDIR:
    {
        m_trxdir = static_cast<uint32_t>(value & 0x3);
        m_image24 = m_trxdir == 0u && (m_bitbltbuf.dpsm == GS_PSM_CT24 || m_bitbltbuf.dpsm == GS_PSM_Z24);
        m_imageCarryLen = 0u;

        if (m_backend)
        {
            GSTransferCommand command{};
            command.bitbltbuf = m_bitbltbuf;
            command.trxpos = m_trxpos;
            command.trxreg = m_trxreg;
            command.direction = m_trxdir;
            frameskipNoteTransfer(command);
            if (!frameskipDropsTransfer(command))
                m_backend->BeginTransfer(command);
        }
        recordTransferDebugEventUnlocked();
        break;
    }
    case GS_REG_HWREG:
    {
        uint8_t buf[8];
        std::memcpy(buf, &value, 8);
        processImageData(buf, 8);
        break;
    }
    case GS_REG_PABE:
        m_pabe = (value & 1u) != 0u;
        break;
    case GS_REG_FOGCOL:
        m_fogR = static_cast<uint8_t>(value & 0xFFu);
        m_fogG = static_cast<uint8_t>((value >> 8) & 0xFFu);
        m_fogB = static_cast<uint8_t>((value >> 16) & 0xFFu);
        break;
    case GS_REG_TEXFLUSH:
        if (m_backend)
            m_backend->TextureFlush();
        break;
    case GS_REG_SCANMSK:
        m_scanmsk = value;
        break;
    case GS_REG_DIMX:
        m_dimx = value;
        break;
    case GS_REG_DTHE:
        m_dthe = value;
        break;
    case GS_REG_COLCLAMP:
        m_colclamp = value;
        break;
    case GS_REG_MIPTBP1_1:
    case GS_REG_MIPTBP1_2:
    {
        const int ci = (regAddr == GS_REG_MIPTBP1_2) ? 1 : 0;
        m_ctx[ci].miptbp1 = value;
        break;
    }
    case GS_REG_MIPTBP2_1:
    case GS_REG_MIPTBP2_2:
    {
        const int ci = (regAddr == GS_REG_MIPTBP2_2) ? 1 : 0;
        m_ctx[ci].miptbp2 = value;
        break;
    }
    case GS_REG_TEXA:
    {
        m_texa.ta0 = static_cast<uint8_t>(value & 0xFFu);
        m_texa.aem = ((value >> 15) & 0x1u) != 0u;
        m_texa.ta1 = static_cast<uint8_t>((value >> 32) & 0xFFu);
        PS2_IF_AGRESSIVE_LOGS({
            const uint32_t texaIndex = s_debugTexaWriteCount.fetch_add(1u, std::memory_order_relaxed);
            if (texaIndex < 24u)
            {
                RUNTIME_LOG("[gs:texa] idx=" << texaIndex
                                             << " value=0x" << std::hex << value
                                             << " ta0=0x" << ((value >> 0) & 0xFFu)
                                             << " aem=" << ((value >> 15) & 0x1u)
                                             << " ta1=0x" << ((value >> 32) & 0xFFu)
                                             << std::dec
                                             << std::endl);
            }
        });
        break;
    }
    case GS_REG_SIGNAL:
    {
        if (m_privRegs && !isCurrentThreadAsyncWorker(this))
        {
            std::unique_lock<std::mutex> regLock;
            if (m_privRegsMutex)
                regLock = std::unique_lock<std::mutex>(*m_privRegsMutex);
            uint32_t id = static_cast<uint32_t>(value & 0xFFFFFFFF);
            uint32_t mask = static_cast<uint32_t>(value >> 32);
            uint32_t lo = static_cast<uint32_t>(m_privRegs->siglblid & 0xFFFFFFFF);
            lo = (lo & ~mask) | (id & mask);
            m_privRegs->siglblid = (m_privRegs->siglblid & 0xFFFFFFFF00000000ULL) | lo;
            m_privRegs->csr.fetch_or(0x1);
        }
        break;
    }
    case GS_REG_FINISH:
    {
        if (m_backend)
        {
            m_backend->Flush();
            m_backend->Sync(GSSyncReason::Finish);
        }
        if (m_privRegs && !isCurrentThreadAsyncWorker(this))
            m_privRegs->csr.fetch_or(0x2);
        break;
    }
    case GS_REG_LABEL:
    {
        if (m_privRegs && !isCurrentThreadAsyncWorker(this))
        {
            std::unique_lock<std::mutex> regLock;
            if (m_privRegsMutex)
                regLock = std::unique_lock<std::mutex>(*m_privRegsMutex);
            uint32_t id = static_cast<uint32_t>(value & 0xFFFFFFFF);
            uint32_t mask = static_cast<uint32_t>(value >> 32);
            uint32_t hi = static_cast<uint32_t>(m_privRegs->siglblid >> 32);
            hi = (hi & ~mask) | (id & mask);
            m_privRegs->siglblid = (static_cast<uint64_t>(hi) << 32) | (m_privRegs->siglblid & 0xFFFFFFFF);
        }
        break;
    }
    case 0x59:
    case 0x5a:
    case 0x5b:
    case 0x5c:
    case 0x5f:
        if (m_privRegs)
        {
            const bool writePriv = !isCurrentThreadAsyncWorker(this);
            uint32_t notifyFbp = UINT32_MAX;
            {
                std::unique_lock<std::mutex> regLock;
                if (m_privRegsMutex)
                    regLock = std::unique_lock<std::mutex>(*m_privRegsMutex);
                if (regAddr == 0x59)
                {
                    if (writePriv)
                        m_privRegs->dispfb1 = value;
                    if (((m_privRegs->pmode & 1ull) != 0ull) && ((value >> 9u) & 0x3Fu) != 0u)
                        notifyFbp = GSInternal::framePageBaseToBlock(static_cast<uint32_t>(value & 0x1FFu));
                }
                else if (regAddr == 0x5a)
                {
                    if (writePriv)
                        m_privRegs->display1 = value;
                }
                else if (regAddr == 0x5b)
                {
                    if (writePriv)
                        m_privRegs->dispfb2 = value;
                    if (((m_privRegs->pmode & 2ull) != 0ull) && ((value >> 9u) & 0x3Fu) != 0u)
                        notifyFbp = GSInternal::framePageBaseToBlock(static_cast<uint32_t>(value & 0x1FFu));
                }
                else if (regAddr == 0x5c)
                {
                    if (writePriv)
                        m_privRegs->display2 = value;
                }
                else if (writePriv)
                    m_privRegs->bgcolor = value;
            }
            if (notifyFbp != UINT32_MAX && m_backend)
                m_backend->NotifyDisplayFbp(notifyFbp);
        }
        break;
    default:
        break;
    }

    recordRegisterDebugEventUnlocked(regAddr, value);
}

void GS::vertexKick(bool drawing)
{
    const size_t slotIdx = static_cast<size_t>(m_vtxCount % kMaxVerts);
    if (!m_vu1KickSources.empty())
    {
        const GSVertex &v = m_vtxQueue[slotIdx];
        const int32_t sx16 = static_cast<int32_t>(std::lround(v.x * 16.0f));
        const int32_t sy16 = static_cast<int32_t>(std::lround(v.y * 16.0f));
        auto matches = [&](const GSVertexSource &src) {
            return std::abs(static_cast<int32_t>(src.screenX16) - sx16) <= 2 &&
                   std::abs(static_cast<int32_t>(src.screenY16) - sy16) <= 2;
        };
        GSVertexSource matched{};
        if (m_vu1KickCursor < m_vu1KickSources.size() && matches(m_vu1KickSources[m_vu1KickCursor]))
        {
            matched = m_vu1KickSources[m_vu1KickCursor++];
        }
        else
        {
            for (size_t i = 0u; i < m_vu1KickSources.size(); ++i)
            {
                const size_t idx = (m_vu1KickCursor + i) % m_vu1KickSources.size();
                if (matches(m_vu1KickSources[idx]))
                {
                    matched = m_vu1KickSources[idx];
                    m_vu1KickCursor = idx + 1u;
                    break;
                }
            }
        }
        m_vtxSourceQueue[slotIdx] = matched;
    }
    else
    {
        m_vtxSourceQueue[slotIdx] = GSVertexSource{};
    }

    ++m_vtxCount;
    ++m_vtxIndex;

    PS2_IF_AGRESSIVE_LOGS({
        const uint32_t debugIndex = s_debugGsVertexKickCount.fetch_add(1, std::memory_order_relaxed);
        if (debugIndex < 96u)
        {
            RUNTIME_LOG("[gs:kick] idx=" << debugIndex
                                         << " drawing=" << static_cast<uint32_t>(drawing ? 1u : 0u)
                                         << " prim=" << static_cast<uint32_t>(m_prim.type)
                                         << " vtxCount=" << m_vtxCount
                                         << std::endl);
        }
    });

    int needed = 0;
    switch (m_prim.type)
    {
    case GS_PRIM_POINT:
        needed = 1;
        break;
    case GS_PRIM_LINE:
        needed = 2;
        break;
    case GS_PRIM_LINESTRIP:
        needed = 2;
        break;
    case GS_PRIM_TRIANGLE:
        needed = 3;
        break;
    case GS_PRIM_TRISTRIP:
        needed = 3;
        break;
    case GS_PRIM_TRIFAN:
        needed = 3;
        break;
    case GS_PRIM_SPRITE:
        needed = 2;
        break;
    default:
        return;
    }

    if (m_vtxCount < needed)
        return;

    if (drawing && m_backend)
    {
        GSPrimitiveBatch batch = buildDrawBatch(needed);
        updatePreferredDisplaySourceForDraw(batch);
        if (!frameskipDropsDraw(batch))
        {
            m_backend->Submit(batch);
            recordDrawDebugEventUnlocked(needed);
        }
    }

    switch (m_prim.type)
    {
    case GS_PRIM_LINE:
    case GS_PRIM_TRIANGLE:
    case GS_PRIM_SPRITE:
    case GS_PRIM_POINT:
        m_vtxCount = 0;
        break;
    case GS_PRIM_LINESTRIP:
        m_vtxQueue[0] = m_vtxQueue[1];
        m_vtxSourceQueue[0] = m_vtxSourceQueue[1];
        m_vtxCount = 1;
        break;
    case GS_PRIM_TRISTRIP:
        m_vtxQueue[0] = m_vtxQueue[1];
        m_vtxQueue[1] = m_vtxQueue[2];
        m_vtxSourceQueue[0] = m_vtxSourceQueue[1];
        m_vtxSourceQueue[1] = m_vtxSourceQueue[2];
        m_vtxCount = 2;
        break;
    case GS_PRIM_TRIFAN:
        m_vtxQueue[1] = m_vtxQueue[2];
        m_vtxSourceQueue[1] = m_vtxSourceQueue[2];
        m_vtxCount = 2;
        break;
    default:
        m_vtxCount = 0;
        break;
    }
}

void GS::processImageData(const uint8_t *data, uint32_t sizeBytes)
{
    if (!m_backend)
        return;
    if (!m_image24)
    {
        m_backend->UploadImage(data, sizeBytes);
        return;
    }
    // A 3-byte pixel can straddle two packets (always with HWREG's 8 bytes): keep the tail for the next call,
    // as PCSX2 GSState::Write does, so the backends only ever see whole pixels.
    if (m_imageCarryLen != 0u)
    {
        const uint32_t take = std::min<uint32_t>(3u - m_imageCarryLen, sizeBytes);
        std::memcpy(m_imageCarry + m_imageCarryLen, data, take);
        m_imageCarryLen = static_cast<uint8_t>(m_imageCarryLen + take);
        data += take;
        sizeBytes -= take;
        if (m_imageCarryLen < 3u)
            return;
        m_backend->UploadImage(m_imageCarry, 3u);
        m_imageCarryLen = 0u;
    }
    const uint32_t whole = sizeBytes - sizeBytes % 3u;
    if (whole != 0u)
        m_backend->UploadImage(data, whole);
    m_imageCarryLen = static_cast<uint8_t>(sizeBytes - whole);
    std::memcpy(m_imageCarry, data + whole, m_imageCarryLen);
}


bool GS::clearFramebufferContext(uint32_t contextIndex, uint32_t rgba)
{
    ps2gs_internal::drainAsync(this);
    std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
    const GSContext &ctx = m_ctx[(contextIndex != 0u) ? 1 : 0];
    if (frameskipDropsClear(ctx))
        return true;
    ScopedBackendBatchFlush batchFlush(m_backend.get());
    return m_backend && m_backend->ClearFramebuffer(ctx, rgba);
}

bool GS::clearActiveFramebuffer(uint32_t rgba)
{
    ps2gs_internal::drainAsync(this);
    std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
    const GSContext &ctx = activeContext();
    if (frameskipDropsClear(ctx))
        return true;
    ScopedBackendBatchFlush batchFlush(m_backend.get());
    return m_backend && m_backend->ClearFramebuffer(ctx, rgba);
}

uint32_t GS::consumeLocalToHostBytes(uint8_t *dst, uint32_t maxBytes)
{
    ps2gs_internal::drainAsync(this);
    std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
    return m_backend ? m_backend->ConsumeLocalToHostBytes(dst, maxBytes) : 0u;
}

void GS::setRasterBackend(std::unique_ptr<GSRasterBackend> backend)
{
    if (!backend)
        backend = std::make_unique<GSCpuBackend>();

    stopAsyncForGs(this);
    const GSRasterBackend *newBackendPtr = nullptr;
    {
        std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
        std::unique_lock<std::shared_mutex> backendLock(m_backendLifetimeMutex);
        if (m_backend)
        {
            m_backend->Flush();
            m_backend->Sync(GSSyncReason::Reset);

            // The external 4 MiB GS allocation is the backend hand-off format.
            // This keeps hot backend replacement deterministic even when a future
            // GPU backend keeps a private/mirrored local-memory representation.
            if (m_localMemoryStorage && m_localMemorySize != 0u)
            {
                std::vector<uint8_t> localMemory;
                m_backend->SnapshotVram(localMemory);
                const size_t bytes = std::min<size_t>(localMemory.size(), m_localMemorySize);
                if (bytes != 0u)
                    std::memcpy(m_localMemoryStorage, localMemory.data(), bytes);
            }
        }

        m_backend = std::move(backend);
        m_backend->Initialize(m_localMemoryStorage, m_localMemorySize);
        m_backend->SetTextureFilter(m_texFilter, m_texAnisotropy);
        m_backend->SetHdTextures(m_hdEnabled, m_hdPackDir, m_hdGameId);
        if (!m_promptVariant.empty())
            m_backend->SetPromptVariant(m_promptVariant);
        m_backend->SetSeparateUiMode(m_separateUiMode);
        m_backend->SetSeparateUiChecker(m_separateUiChecker);
        m_backend->SetUiFallbackHeuristic(m_uiFallbackHeuristic);
        m_backend->ClearDrawTagTextureHashes();
        for (const auto &[hash, tag] : m_drawTagTextureHashes)
            m_backend->RegisterDrawTagTextureHash(hash, tag);
        newBackendPtr = m_backend.get();
    }
    startAsyncForGs(this, newBackendPtr);
}

uint32_t GS::ReadVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y) const
{
    ps2gs_internal::drainAsync(this);
    std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
    ps2gs_internal::ScopedStateLockMark lockMark(this);
    return m_backend ? m_backend->ReadVram(psm, base, bw, x, y) : 0u;
}

void GS::WriteVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y, uint32_t value)
{
    ps2gs_internal::drainAsync(this);
    std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
    ps2gs_internal::ScopedStateLockMark lockMark(this);
    if (m_backend)
        m_backend->WriteVram(psm, base, bw, x, y, value);
}

GSPrimitiveBatch GS::buildDrawBatch(int vertexCount) const
{
    GSPrimitiveBatch batch{};
    batch.vertexCount = static_cast<uint8_t>(std::min(vertexCount, 3));
    for (int i = 0; i < batch.vertexCount; ++i)
    {
        batch.vertices[static_cast<size_t>(i)] = m_vtxQueue[i];
        batch.vertexSources[static_cast<size_t>(i)] = m_vtxSourceQueue[i];
    }
    batch.state.context = m_ctx[m_prim.ctxt ? 1 : 0];
    // ZTE=0 also drops the depth write (PCSX2 and paraLLEl-GS do the same).
    if (!(batch.state.context.test & (1ull << 16)))
        batch.state.context.zbuf.zmask = true;
    batch.state.prim = m_prim;
    batch.state.texa = m_texa;
    batch.state.texclut = m_texclut;
    batch.state.pabe = m_pabe;
    batch.state.scanmsk = m_scanmsk;
    batch.state.dimx = m_dimx;
    batch.state.dthe = m_dthe;
    batch.state.colclamp = m_colclamp;
    batch.state.fogR = m_fogR;
    batch.state.fogG = m_fogG;
    batch.state.fogB = m_fogB;
    batch.state.textureWidth = static_cast<uint16_t>(1u << std::min<uint32_t>(batch.state.context.tex0.tw, 10u));
    batch.state.textureHeight = static_cast<uint16_t>(1u << std::min<uint32_t>(batch.state.context.tex0.th, 10u));
    const uint64_t tex1 = batch.state.context.tex1;
    const uint8_t mmag = static_cast<uint8_t>((tex1 >> 5u) & 0x1u);
    const uint8_t mmin = static_cast<uint8_t>((tex1 >> 6u) & 0x7u);
    batch.state.linearFilter = mmag != 0u || mmin == 1u || (mmin & 0x4u) != 0u;
    batch.state.spriteFieldBlend = m_spriteFieldBlend;
    batch.state.drawTag = static_cast<GSDrawTag>(g_gsDrawTag.tag);
    batch.state.drawTagExplicit = g_gsDrawTag.explicitTag;
    const uint8_t tagIdx = static_cast<uint8_t>(batch.state.drawTag);
    if (tagIdx < m_drawTagScaleX.size())
    {
        const float k = m_drawTagScaleX[tagIdx];
        if (std::fabs(k - 1.0f) > 1e-5f)
        {
            const float ofxPx = static_cast<float>(batch.state.context.xyoffset.ofx) * (1.0f / 16.0f);
            const float centerAbsX = ofxPx + m_drawTagCenterX[tagIdx];
            for (int i = 0; i < batch.vertexCount; ++i)
            {
                const float xNew = centerAbsX + (batch.vertices[i].x - centerAbsX) * k;
                batch.vertices[i].x = std::clamp(xNew, 0.0f, 4095.9375f);
            }
        }
    }
    return batch;
}

void GS::updatePreferredDisplaySourceForDraw(const GSPrimitiveBatch &batch)
{
    const GSDrawState &state = batch.state;
    const GSContext &ctx = state.context;
    if (m_hasPreferredDisplaySource && ctx.frame.fbp == m_preferredDisplayDestFbp)
        m_hasPreferredDisplaySource = false;
    if (state.prim.type != GS_PRIM_SPRITE || batch.vertexCount < 2u)
        return;

    const GSVertex &v0 = batch.vertices[0];
    const GSVertex &v1 = batch.vertices[1];
    int x0 = GSInternal::spriteEdge(v0.x, ctx.xyoffset.ofx);
    int y0 = GSInternal::spriteEdge(v0.y, ctx.xyoffset.ofy);
    int x1 = GSInternal::spriteEdge(v1.x, ctx.xyoffset.ofx);
    int y1 = GSInternal::spriteEdge(v1.y, ctx.xyoffset.ofy);
    if (x0 > x1) std::swap(x0, x1);
    if (y0 > y1) std::swap(y0, y1);
    const int xEnd = x1 - 1;
    const int yEnd = y1 - 1;
    const uint8_t alphaMode = static_cast<uint8_t>(ctx.alpha & 0xFFu);
    const uint8_t alphaFix = static_cast<uint8_t>((ctx.alpha >> 32u) & 0xFFu);
    const bool displayCopy = state.prim.tme && state.prim.abe && state.prim.fst && state.prim.ctxt &&
                             ctx.frame.fbp != ctx.tex0.tbp0 && alphaMode == 0x64u &&
                             (alphaFix == 0x60u || alphaFix == 0x80u) &&
                             x0 <= 0 && y0 <= 0 && xEnd >= 639 && yEnd >= 447;
    if (displayCopy)
    {
        m_preferredDisplaySourceFrame = {ctx.tex0.tbp0, ctx.tex0.tbw, ctx.tex0.psm, 0u};
        m_preferredDisplayDestFbp = ctx.frame.fbp;
        m_hasPreferredDisplaySource = true;
    }
}
