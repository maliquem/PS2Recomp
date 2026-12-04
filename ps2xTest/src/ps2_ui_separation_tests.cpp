#include "MiniTest.h"
#include "ps2_postprocess.h"
#include "ps2_runtime.h"
#include "ps2_runtime_macros.h"
#include "runtime/ee_scheduler.h"
#include "runtime/gs/gs_frontend.h"
#include "runtime/gs/gs_texture_key.h"
#include "runtime/gs/gs_types.h"
#include "runtime/gs/gs_vulkan_backend.h"
#include "runtime/gs/ps2_gif_arbiter.h"
#include "runtime/gs/ps2_gs_memory.h"
#include "runtime/ps2_memory.h"
#include "ps2x/state_archive.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

namespace
{
    std::vector<uint8_t> makePackedGifTestPacket(uint8_t marker, bool imageMode = false)
    {
        // Minimal valid GIF packet: 16-byte GIFtag (NLOOP=1, EOP=1, PRE=0, FLG=PACKED/IMAGE, NREG=1, REGS=NOP 0x0F)
        // + 16-byte payload holding marker.
        std::vector<uint8_t> pkt(32u, 0u);
        const uint64_t flgBits = imageMode ? (2ull << 58u) : 0ull;
        const uint64_t lo = 1ull | (1ull << 15u) | flgBits | (1ull << 60u); // NLOOP=1, EOP=1, NREG=1
        const uint64_t hi = 0x0Full;                                        // NOP
        std::memcpy(pkt.data(), &lo, sizeof(lo));
        std::memcpy(pkt.data() + 8u, &hi, sizeof(hi));
        pkt[16u] = marker;
        return pkt;
    }

    GSPrimitiveBatch makeQuadBatch(uint32_t x0,
                                   uint32_t y0,
                                   uint32_t x1,
                                   uint32_t y1,
                                   uint8_t r,
                                   uint8_t g,
                                   uint8_t b,
                                   uint8_t a,
                                   bool abe = false,
                                   uint64_t alphaReg = 0x44ull,
                                   uint64_t testReg = (1ull << 16u) | (1ull << 17u),
                                   bool zmask = true)
    {
        GSPrimitiveBatch batch{};
        batch.vertexCount = 2u;
        batch.state.prim.type = GS_PRIM_SPRITE;
        batch.state.prim.abe = abe;
        batch.state.prim.fst = true;
        batch.state.prim.iip = false;
        batch.state.context.frame.fbp = 0u;
        batch.state.context.frame.fbw = 10u;
        batch.state.context.frame.psm = GS_PSM_CT32;
        batch.state.context.frame.fbmsk = 0u;
        batch.state.context.zbuf.zbp = 140u;
        batch.state.context.zbuf.psm = GS_PSM_Z24;
        batch.state.context.zbuf.zmask = zmask;
        batch.state.context.scissor = {0u, 127u, 0u, 127u};
        batch.state.context.test = testReg;
        batch.state.context.alpha = alphaReg;
        batch.state.colclamp = 1ull;
        batch.state.texa = {0u, false, 0x80u};
        batch.vertices[0].x = static_cast<float>(x0);
        batch.vertices[0].y = static_cast<float>(y0);
        batch.vertices[1].x = static_cast<float>(x1);
        batch.vertices[1].y = static_cast<float>(y1);
        batch.vertices[1].r = r;
        batch.vertices[1].g = g;
        batch.vertices[1].b = b;
        batch.vertices[1].a = a;
        return batch;
    }

    bool readVulkanBufferBytes(const GSHostGpuContext &ctx,
                               uint64_t bufferHandle,
                               size_t bytes,
                               std::vector<uint8_t> &out)
    {
        if (!ctx.getInstanceProcAddr || !ctx.instance || !ctx.physicalDevice || !ctx.device ||
            !ctx.queue || bufferHandle == 0u || bytes == 0u)
            return false;

        const auto gipa = reinterpret_cast<ps2vk::PFN_vkGetInstanceProcAddr>(ctx.getInstanceProcAddr);
        const auto vkGetDev = reinterpret_cast<ps2vk::PFN_vkGetDeviceProcAddr>(gipa(static_cast<ps2vk::VkInstance>(ctx.instance), "vkGetDeviceProcAddr"));
        if (!vkGetDev)
            return false;

        const auto vkGetMemProps = reinterpret_cast<ps2vk::PFN_vkGetPhysicalDeviceMemoryProperties>(
            gipa(static_cast<ps2vk::VkInstance>(ctx.instance), "vkGetPhysicalDeviceMemoryProperties"));
        const auto dev = static_cast<ps2vk::VkDevice>(ctx.device);
        const auto phys = static_cast<ps2vk::VkPhysicalDevice>(ctx.physicalDevice);
        const auto queue = static_cast<ps2vk::VkQueue>(ctx.queue);
        const auto vkCreateBuffer = reinterpret_cast<ps2vk::PFN_vkCreateBuffer>(vkGetDev(dev, "vkCreateBuffer"));
        const auto vkDestroyBuffer = reinterpret_cast<ps2vk::PFN_vkDestroyBuffer>(vkGetDev(dev, "vkDestroyBuffer"));
        const auto vkGetBufReq = reinterpret_cast<ps2vk::PFN_vkGetBufferMemoryRequirements>(vkGetDev(dev, "vkGetBufferMemoryRequirements"));
        const auto vkAllocMem = reinterpret_cast<ps2vk::PFN_vkAllocateMemory>(vkGetDev(dev, "vkAllocateMemory"));
        const auto vkFreeMem = reinterpret_cast<ps2vk::PFN_vkFreeMemory>(vkGetDev(dev, "vkFreeMemory"));
        const auto vkBindBufMem = reinterpret_cast<ps2vk::PFN_vkBindBufferMemory>(vkGetDev(dev, "vkBindBufferMemory"));
        const auto vkMapMem = reinterpret_cast<ps2vk::PFN_vkMapMemory>(vkGetDev(dev, "vkMapMemory"));
        const auto vkUnmapMem = reinterpret_cast<ps2vk::PFN_vkUnmapMemory>(vkGetDev(dev, "vkUnmapMemory"));
        const auto vkCreatePool = reinterpret_cast<ps2vk::PFN_vkCreateCommandPool>(vkGetDev(dev, "vkCreateCommandPool"));
        const auto vkDestroyPool = reinterpret_cast<ps2vk::PFN_vkDestroyCommandPool>(vkGetDev(dev, "vkDestroyCommandPool"));
        const auto vkAllocCmd = reinterpret_cast<ps2vk::PFN_vkAllocateCommandBuffers>(vkGetDev(dev, "vkAllocateCommandBuffers"));
        const auto vkBeginCmd = reinterpret_cast<ps2vk::PFN_vkBeginCommandBuffer>(vkGetDev(dev, "vkBeginCommandBuffer"));
        const auto vkEndCmd = reinterpret_cast<ps2vk::PFN_vkEndCommandBuffer>(vkGetDev(dev, "vkEndCommandBuffer"));
        const auto vkCopyBuf = reinterpret_cast<ps2vk::PFN_vkCmdCopyBuffer>(vkGetDev(dev, "vkCmdCopyBuffer"));
        const auto vkBarrier = reinterpret_cast<ps2vk::PFN_vkCmdPipelineBarrier>(vkGetDev(dev, "vkCmdPipelineBarrier"));
        const auto vkQueueSubmit = reinterpret_cast<ps2vk::PFN_vkQueueSubmit>(vkGetDev(dev, "vkQueueSubmit"));
        const auto vkDeviceWaitIdle = reinterpret_cast<ps2vk::PFN_vkDeviceWaitIdle>(vkGetDev(dev, "vkDeviceWaitIdle"));
        if (!vkGetMemProps || !vkCreateBuffer || !vkDestroyBuffer || !vkGetBufReq || !vkAllocMem || !vkFreeMem ||
            !vkBindBufMem || !vkMapMem || !vkUnmapMem || !vkCreatePool || !vkDestroyPool || !vkAllocCmd ||
            !vkBeginCmd || !vkEndCmd || !vkCopyBuf || !vkBarrier || !vkQueueSubmit || !vkDeviceWaitIdle)
            return false;

        ps2vk::VkBuffer stg = nullptr;
        ps2vk::VkDeviceMemory mem = nullptr;
        ps2vk::VkCommandPool pool = nullptr;
        auto cleanup = [&]() {
            if (pool) vkDestroyPool(dev, pool, nullptr);
            if (stg) vkDestroyBuffer(dev, stg, nullptr);
            if (mem) vkFreeMem(dev, mem, nullptr);
        };

        ps2vk::VkBufferCreateInfo bi{};
        bi.sType = ps2vk::VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bi.size = bytes;
        bi.usage = ps2vk::VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        if (vkCreateBuffer(dev, &bi, nullptr, &stg) != ps2vk::VK_SUCCESS)
        {
            cleanup();
            return false;
        }
        ps2vk::VkMemoryRequirements req{};
        vkGetBufReq(dev, stg, &req);
        ps2vk::VkPhysicalDeviceMemoryProperties mp{};
        vkGetMemProps(phys, &mp);
        uint32_t memIdx = UINT32_MAX;
        const ps2vk::VkFlags want = ps2vk::VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | ps2vk::VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
            if ((req.memoryTypeBits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want)
            {
                memIdx = i;
                break;
            }
        if (memIdx == UINT32_MAX)
        {
            cleanup();
            return false;
        }
        ps2vk::VkMemoryAllocateInfo ai{};
        ai.sType = ps2vk::VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = memIdx;
        if (vkAllocMem(dev, &ai, nullptr, &mem) != ps2vk::VK_SUCCESS)
        {
            cleanup();
            return false;
        }
        vkBindBufMem(dev, stg, mem, 0u);

        ps2vk::VkCommandPoolCreateInfo pi{};
        pi.sType = ps2vk::VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        pi.queueFamilyIndex = ctx.queueFamily;
        if (vkCreatePool(dev, &pi, nullptr, &pool) != ps2vk::VK_SUCCESS)
        {
            cleanup();
            return false;
        }
        ps2vk::VkCommandBufferAllocateInfo cbi{};
        cbi.sType = ps2vk::VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbi.commandPool = pool;
        cbi.commandBufferCount = 1u;
        ps2vk::VkCommandBuffer cb = nullptr;
        if (vkAllocCmd(dev, &cbi, &cb) != ps2vk::VK_SUCCESS)
        {
            cleanup();
            return false;
        }
        ps2vk::VkCommandBufferBeginInfo bbi{};
        bbi.sType = ps2vk::VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bbi.flags = ps2vk::VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCmd(cb, &bbi);
        const ps2vk::VkBufferCopy copy{0u, 0u, bytes};
        vkCopyBuf(cb, reinterpret_cast<ps2vk::VkBuffer>(bufferHandle), stg, 1u, &copy);
        ps2vk::VkMemoryBarrier mb{};
        mb.sType = ps2vk::VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = ps2vk::VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = ps2vk::VK_ACCESS_HOST_READ_BIT;
        vkBarrier(cb, ps2vk::VK_PIPELINE_STAGE_TRANSFER_BIT, ps2vk::VK_PIPELINE_STAGE_HOST_BIT,
                  0u, 1u, &mb, 0u, nullptr, 0u, nullptr);
        vkEndCmd(cb);

        ps2vk::VkSubmitInfo si{};
        si.sType = ps2vk::VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1u;
        si.pCommandBuffers = &cb;
        {
            std::unique_lock<std::mutex> ql = ctx.queueLock ? std::unique_lock<std::mutex>(*ctx.queueLock)
                                                           : std::unique_lock<std::mutex>();
            if (vkQueueSubmit(queue, 1u, &si, nullptr) != ps2vk::VK_SUCCESS ||
                vkDeviceWaitIdle(dev) != ps2vk::VK_SUCCESS)
            {
                cleanup();
                return false;
            }
        }

        void *mapped = nullptr;
        if (vkMapMem(dev, mem, 0u, bytes, 0u, &mapped) != ps2vk::VK_SUCCESS || !mapped)
        {
            cleanup();
            return false;
        }
        out.resize(bytes);
        std::memcpy(out.data(), mapped, bytes);
        vkUnmapMem(dev, mem);
        cleanup();
        return true;
    }

    constexpr uint32_t kHookUiEntry = 0x00180000u;
    constexpr uint32_t kHookUiResume = 0x00180020u;
    constexpr uint32_t kHookReturnPc = 0x00181000u;
    constexpr uint32_t kHookDriverPc = 0x00182000u;

    PS2Runtime::RecompiledFunction g_origUiFn = nullptr;
    std::vector<GsDrawTagState> g_observedTags;
    bool g_driverRan = false;
    bool g_syncOk = false;
    bool g_hadThread = false;
    size_t g_stackAfterEnter = 0u;
    bool g_resumeTagOk = false;
    bool g_stackEmptyAfterResume = false;
    bool g_tagRestoredAfterResume = false;
    bool g_realYielded = false;
    bool g_peerSawDefault = false;
    bool g_realResumedTagOk = false;
    bool g_realStackEmptyAfter = false;
    bool g_realTagRestoredAfter = false;

    constexpr uint32_t kRealYieldEntry = 0x00180200u;
    constexpr uint32_t kRealYieldResume = 0x00180220u;
    constexpr uint32_t kRealYieldRet = 0x00181200u;
    constexpr uint32_t kRealYieldDriver = 0x00182200u;
    constexpr uint32_t kRealYieldWorker = 0x00182280u;
    constexpr uint32_t kRealYieldPeer = 0x00182300u;
    PS2Runtime::RecompiledFunction g_origRealYieldUiFn = nullptr;

    void dummyUiBody(uint8_t *, R5900Context *ctx, PS2Runtime *)
    {
        g_observedTags.push_back(g_gsDrawTag);
        ctx->pc = GPR_U32(ctx, 31);
    }

    void wrappedUiFn(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        const bool pushed = runtime->enterGuestDrawTag(
            kHookUiEntry, ctx->pc, GPR_U32(ctx, 31), GPR_U32(ctx, 29), GSDrawTag::Ui);
        g_origUiFn(rdram, ctx, runtime);
        runtime->leaveGuestDrawTag(kHookUiEntry, ctx->pc, GPR_U32(ctx, 29), pushed);
    }

    void hookDriverFn(uint8_t *rdram, R5900Context *, PS2Runtime *runtime)
    {
        // 1. Synchronous entry/exit inside an active EE scheduler thread
        R5900Context c{};
        c.pc = kHookUiEntry;
        SET_GPR_U32(&c, 29, 0x01FFF000u);
        SET_GPR_U32(&c, 31, kHookReturnPc);
        runtime->lookupFunction(kHookUiEntry)(rdram, &c, runtime);
        g_syncOk = (g_observedTags.size() == 1u) &&
                   (g_observedTags[0].tag == static_cast<uint8_t>(GSDrawTag::Ui)) &&
                   g_observedTags[0].explicitTag &&
                   !g_gsDrawTag.explicitTag;

        // 2. Simulated checkpoint yield (frame stays stacked) + resume slot completion
        g_observedTags.clear();
        const bool entered = runtime->enterGuestDrawTag(
            kHookUiEntry, kHookUiEntry, kHookReturnPc, 0x01FFF000u, GSDrawTag::Ui);
        GuestThread *th = runtime->eeScheduler().currentThread();
        g_hadThread = (th != nullptr);
        g_stackAfterEnter = th ? th->drawTagStack.size() : 0u;
        c.pc = kHookUiResume;
        SET_GPR_U32(&c, 29, 0x01FFEF80u); // simulated inner stack frame while yielded
        runtime->lookupFunction(kHookUiResume)(rdram, &c, runtime);
        g_resumeTagOk = entered && (g_observedTags.size() == 1u) &&
                        (g_observedTags[0].tag == static_cast<uint8_t>(GSDrawTag::Ui)) &&
                        g_observedTags[0].explicitTag;
        g_stackEmptyAfterResume = th && th->drawTagStack.empty();
        g_tagRestoredAfterResume = !g_gsDrawTag.explicitTag;
        g_driverRan = true;
        runtime->requestStop();
        runtime->eeScheduler().exitCurrent(false);
    }

    void realYieldBody(uint8_t *, R5900Context *ctx, PS2Runtime *runtime)
    {
        if (ctx->pc == kRealYieldEntry && !g_realYielded)
        {
            while (!runtime->eeCheckpointDue(4096u))
            {
            }
            g_realYielded = true;
            ctx->pc = kRealYieldResume;
            return;
        }
        g_realResumedTagOk = g_gsDrawTag.explicitTag && g_gsDrawTag.tag == static_cast<uint8_t>(GSDrawTag::Ui);
        ctx->pc = GPR_U32(ctx, 31);
    }

    void wrappedRealYieldFn(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        const bool pushed = runtime->enterGuestDrawTag(
            kRealYieldEntry, ctx->pc, GPR_U32(ctx, 31), GPR_U32(ctx, 29), GSDrawTag::Ui);
        g_origRealYieldUiFn(rdram, ctx, runtime);
        runtime->leaveGuestDrawTag(kRealYieldEntry, ctx->pc, GPR_U32(ctx, 29), pushed);
    }

    void realYieldPeerFn(uint8_t *, R5900Context *, PS2Runtime *runtime)
    {
        g_peerSawDefault = !g_gsDrawTag.explicitTag && g_gsDrawTag.tag == static_cast<uint8_t>(GSDrawTag::Scene);
        runtime->eeScheduler().exitCurrent(false);
    }

    void realYieldWorkerFn(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        if (ctx->pc == kRealYieldRet)
        {
            GuestThread *th = runtime->eeScheduler().currentThread();
            g_realStackEmptyAfter = th && th->drawTagStack.empty();
            g_realTagRestoredAfter = !g_gsDrawTag.explicitTag;
            runtime->requestStop();
            runtime->eeScheduler().exitCurrent(false);
            return;
        }
        SET_GPR_U32(ctx, 29, 0x01FFF400u);
        SET_GPR_U32(ctx, 31, kRealYieldRet);
        ctx->pc = kRealYieldEntry;
        runtime->lookupFunction(kRealYieldEntry)(rdram, ctx, runtime);
    }

    void realYieldDriverFn(uint8_t *, R5900Context *ctx, PS2Runtime *runtime)
    {
        EeThreadCreateParams worker{};
        worker.entry = kRealYieldWorker;
        worker.stack = 0x00186000u;
        worker.stackSize = 0x1000u;
        worker.priority = 10;
        const int workerTid = runtime->eeScheduler().createThread(worker);
        runtime->eeScheduler().startThread(workerTid, 0u, *ctx, false);
        EeThreadCreateParams peer{};
        peer.entry = kRealYieldPeer;
        peer.stack = 0x00188000u;
        peer.stackSize = 0x1000u;
        peer.priority = 10;
        const int peerTid = runtime->eeScheduler().createThread(peer);
        runtime->eeScheduler().startThread(peerTid, 0u, *ctx, false);
        runtime->eeScheduler().exitCurrent(false);
    }
} // namespace

void register_ps2_ui_separation_tests()
{
    MiniTest::Case("UiSeparation", [](TestCase &tc)
    {
        tc.Run("GifArbiter captures and restores g_gsDrawTag across reordered PATH drain", [](TestCase &t)
        {
            struct Seen
            {
                uint8_t marker = 0u;
                GsDrawTagState tag{};
            };
            std::vector<Seen> drained;
            GifArbiter arbiter([&](const uint8_t *data, uint32_t size) {
                t.IsTrue(size >= 17u, "packet size");
                drained.push_back({data[16u], g_gsDrawTag});
            });

            const auto p2 = makePackedGifTestPacket(0xA2u, false);
            const auto p3 = makePackedGifTestPacket(0xB3u, true);
            g_gsDrawTag = GsDrawTagState{};
            {
                GsDrawTagScope scUi(static_cast<uint8_t>(GSDrawTag::Ui), true);
                arbiter.submit(GifPathId::Path2, p2.data(), static_cast<uint32_t>(p2.size()), true);
            }
            {
                GsDrawTagScope scBg(static_cast<uint8_t>(GSDrawTag::Background), true);
                arbiter.submit(GifPathId::Path3, p3.data(), static_cast<uint32_t>(p3.size()), false);
            }
            t.IsFalse(g_gsDrawTag.explicitTag, "scope exited cleanly");
            arbiter.drain();
            t.Equals(drained.size(), size_t(2), "both packets drained");
            // PATH3 image must drain ahead of PATH2 DIRECTHL and preserve each submission tag.
            t.Equals(drained[0].marker, static_cast<uint8_t>(0xB3u), "PATH3 IMAGE drains first");
            t.Equals(drained[0].tag.tag, static_cast<uint8_t>(GSDrawTag::Background), "PATH3 preserves Background tag");
            t.IsTrue(drained[0].tag.explicitTag, "PATH3 explicitTag preserved");
            t.Equals(drained[1].marker, static_cast<uint8_t>(0xA2u), "PATH2 DIRECTHL drains second");
            t.Equals(drained[1].tag.tag, static_cast<uint8_t>(GSDrawTag::Ui), "PATH2 preserves Ui tag");
            t.IsTrue(drained[1].tag.explicitTag, "PATH2 explicitTag preserved");
            t.IsFalse(g_gsDrawTag.explicitTag, "g_gsDrawTag clean after drain");
        });

        tc.Run("PS2Runtime replaceFunctionAllSlots and DrawTagStack survive yield and resume", [](TestCase &t)
        {
            std::vector<uint8_t> rdram(PS2_RAM_SIZE, 0u);
            PS2Runtime runtime;
            t.IsTrue(runtime.memory().initialize(), "runtime memory init");

            g_origUiFn = nullptr;
            g_observedTags.clear();
            g_driverRan = g_syncOk = g_hadThread = g_resumeTagOk = g_stackEmptyAfterResume = g_tagRestoredAfterResume = false;
            g_stackAfterEnter = 0u;

            runtime.registerFunction(kHookUiEntry, &dummyUiBody);
            runtime.registerFunction(kHookUiResume, &dummyUiBody);
            runtime.registerFunction(kHookDriverPc, &hookDriverFn);
            const size_t nSlots = runtime.replaceFunctionAllSlots(kHookUiEntry, &wrappedUiFn, &g_origUiFn);
            t.IsTrue(nSlots >= 2u && g_origUiFn == &dummyUiBody, "must replace both entry and resume slots");

            R5900Context initCtx{};
            initCtx.pc = kHookDriverPc;
            runtime.eeScheduler().reset(rdram.data(), initCtx);
            runtime.eeScheduler().run();

            t.IsTrue(g_driverRan, "EE scheduler ran hook driver");
            t.IsTrue(g_syncOk, "synchronous entry/exit preserved and popped Ui tag");
            t.IsTrue(g_hadThread, "active scheduler thread exists inside run()");
            t.Equals(g_stackAfterEnter, size_t(1), "scheduler thread owns DrawTagFrame");
            t.IsTrue(g_resumeTagOk, "resume slot ran with Ui tag still active");
            t.IsTrue(g_stackEmptyAfterResume, "leaving resumed invocation at returnPc pops stacked DrawTagFrame");
            t.IsTrue(g_tagRestoredAfterResume, "g_gsDrawTag restored to default after resume return");

            // Real eeCheckpointDue() yield across EeScheduler::run() + peer thread + resume slot.
            g_origRealYieldUiFn = nullptr;
            g_realYielded = g_peerSawDefault = g_realResumedTagOk = g_realStackEmptyAfter = g_realTagRestoredAfter = false;
            runtime.registerFunction(kRealYieldEntry, &realYieldBody);
            runtime.registerFunction(kRealYieldResume, &realYieldBody);
            runtime.registerFunction(kRealYieldDriver, &realYieldDriverFn);
            runtime.registerFunction(kRealYieldWorker, &realYieldWorkerFn);
            runtime.registerFunction(kRealYieldPeer, &realYieldPeerFn);
            runtime.registerFunction(kRealYieldRet, &realYieldWorkerFn);
            const size_t nRealSlots = runtime.replaceFunctionAllSlots(kRealYieldEntry, &wrappedRealYieldFn, &g_origRealYieldUiFn);
            t.IsTrue(nRealSlots >= 2u, "real yield target wrapped across entry/resume slots");
            R5900Context yieldCtx{};
            yieldCtx.pc = kRealYieldDriver;
            runtime.eeScheduler().reset(rdram.data(), yieldCtx);
            runtime.eeScheduler().run();
            t.IsTrue(g_realYielded, "real eeCheckpointDue triggered yield");
            t.IsTrue(g_peerSawDefault, "peer thread ran with default Scene tag while hooked thread yielded");
            t.IsTrue(g_realResumedTagOk, "resumed hooked thread kept Ui tag across real yield");
            t.IsTrue(g_realStackEmptyAfter && g_realTagRestoredAfter, "DrawTagStack cleaned after resumed return");
        });

        tc.Run("GSVulkanBackend 3-signal classification, 1x and 2x UI separation, and Transition fade", [](TestCase &t)
        {
            auto vk = GSVulkanBackend::CreateIfAvailable();
            if (!vk)
                return;

            GSVulkanBackend *rawVk = static_cast<GSVulkanBackend *>(vk.get());
            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            GSRegisters regs{};
            regs.pmode = 0x1ull;
            regs.dispfb1 = 0ull | (10ull << 9u) | (static_cast<uint64_t>(GS_PSM_CT32) << 15u);
            regs.display1 = (3ull << 23u) | ((64ull * 4ull - 1ull) << 32u) | (63ull << 44u);
            regs.smode2 = 0x3ull; // progressive

            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), &regs);
            gs.setRasterBackend(std::move(vk));

            // 1. Default Auto without checker/effect keeps Regra 1 parity: UI draws stay in color plane, ui.valid=false.
            {
                const auto bg = makeQuadBatch(0u, 0u, 64u, 64u, 255u, 0u, 0u, 128u);
                auto ui = makeQuadBatch(8u, 8u, 24u, 24u, 255u, 255u, 255u, 128u);
                ui.state.drawTag = GSDrawTag::Ui;
                ui.state.drawTagExplicit = true;
                rawVk->Submit(bg);
                rawVk->Submit(ui);

                FramePacket pkt{};
                t.IsTrue(gs.latchHostFramePacketGpu(0u, pkt, false, 1ull), "default present must succeed");
                t.IsFalse(pkt.ui.valid, "Auto mode with no post-effects must keep pkt.ui.valid=false");
                t.IsTrue(pkt.color.mapped != nullptr, "1x host-mapped color buffer available");
                const size_t px = (16u * pkt.color.rowPixels + 16u) * 4u;
                t.Equals(pkt.color.mapped[px + 0u], static_cast<uint8_t>(255u), "default parity keeps UI G/R");
                t.Equals(pkt.color.mapped[px + 1u], static_cast<uint8_t>(255u), "default parity keeps UI G");
                t.Equals(pkt.color.mapped[px + 2u], static_cast<uint8_t>(255u), "default parity keeps UI B");
            }

            // 2. SeparateUiMode::On at 1x: Scene keeps red under UI, pkt.ui holds opaque + additive + fade cleanly.
            gs.setSeparateUiMode(GSSeparateUiMode::On);
            {
                const auto bg = makeQuadBatch(0u, 0u, 64u, 64u, 255u, 0u, 0u, 128u);
                auto uiOpaque = makeQuadBatch(8u, 8u, 24u, 24u, 255u, 255u, 255u, 128u);
                uiOpaque.state.drawTag = GSDrawTag::Ui;
                uiOpaque.state.drawTagExplicit = true;

                // Additive UI glow (b=2 -> 0, d=1 -> Cd, c=2 -> FIX=128): + (0, 0, 128) with outA=0.
                auto uiAdd = makeQuadBatch(28u, 28u, 36u, 36u, 0u, 0u, 128u, 128u, true, 0x48ull | (0x80ull << 32u));
                uiAdd.state.drawTag = GSDrawTag::Ui;
                uiAdd.state.drawTagExplicit = true;

                rawVk->Submit(bg);
                rawVk->Submit(uiOpaque);
                rawVk->Submit(uiAdd);

                FramePacket pkt{};
                t.IsTrue(gs.latchHostFramePacketGpu(0u, pkt, false, 2ull), "1x separated UI present must succeed");
                t.IsTrue(pkt.ui.valid, "SeparateUiMode::On must produce pkt.ui.valid=true");
                t.Equals(pkt.ui.width, 64u, "1x UI width matches frame width");
                t.Equals(pkt.ui.height, 64u, "1x UI height matches frame height");

                // Scene at (16, 16) must stay pure red (no UI white bleed).
                const size_t scPx = (16u * pkt.color.rowPixels + 16u) * 4u;
                t.Equals(pkt.color.mapped[scPx + 0u], static_cast<uint8_t>(255u), "Scene R unaffected by separated UI");
                t.Equals(pkt.color.mapped[scPx + 1u], static_cast<uint8_t>(0u), "Scene G has no UI white behind box");
                t.Equals(pkt.color.mapped[scPx + 2u], static_cast<uint8_t>(0u), "Scene B has no UI white behind box");

                std::vector<uint8_t> uiBytes;
                const GSHostGpuContext *hctx = gs.hostGpuContext();
                t.IsTrue(hctx != nullptr && readVulkanBufferBytes(*hctx, pkt.ui.buffer, 64u * 64u * 4u, uiBytes),
                         "read back 1x separated UI VkBuffer");
                const size_t opPx = (16u * 64u + 16u) * 4u;
                const size_t addPx = (32u * 64u + 32u) * 4u;
                const size_t clearPx = (48u * 64u + 48u) * 4u;
                t.Equals(uiBytes[opPx + 0u], static_cast<uint8_t>(255u), "UI opaque R");
                t.Equals(uiBytes[opPx + 3u], static_cast<uint8_t>(255u), "UI opaque A");
                t.Equals(uiBytes[addPx + 2u], static_cast<uint8_t>(128u), "UI additive B");
                t.Equals(uiBytes[addPx + 3u], static_cast<uint8_t>(0u), "UI additive preserves alpha=0");
                t.Equals(uiBytes[clearPx + 0u], static_cast<uint8_t>(0u), "UI clear pixel RGB=0");
                t.Equals(uiBytes[clearPx + 3u], static_cast<uint8_t>(0u), "UI clear pixel A=0");

                // 3. Transition fade (50% black fade: (0-Cd)*64/128 -> c=2 fix=64, Cs=0) drawn AFTER UI.
                rawVk->Submit(bg);
                rawVk->Submit(uiOpaque);
                auto fade = makeQuadBatch(0u, 0u, 64u, 64u, 0u, 0u, 0u, 64u, true, 0x64ull | (0x40ull << 32u));
                fade.state.drawTag = GSDrawTag::Transition;
                fade.state.drawTagExplicit = true;
                rawVk->Submit(fade);

                FramePacket fadePkt{};
                t.IsTrue(gs.latchHostFramePacketGpu(0u, fadePkt, false, 3ull), "Transition present must succeed");
                t.IsTrue(fadePkt.ui.valid, "Transition preserves separated UI plane");
                t.IsTrue((fadePkt.drawTagMask & (kDrawTagSceneMask | kDrawTagUiMask | kDrawTagTransitionMask)) ==
                             (kDrawTagSceneMask | kDrawTagUiMask | kDrawTagTransitionMask),
                         "drawTagMask records Scene, Ui, Transition");
                const size_t fadeScPx = (48u * fadePkt.color.rowPixels + 48u) * 4u;
                t.IsTrue(fadePkt.color.mapped[fadeScPx + 0u] >= 125u && fadePkt.color.mapped[fadeScPx + 0u] <= 132u,
                         "Scene faded by ~50%");

                t.IsTrue(readVulkanBufferBytes(*hctx, fadePkt.ui.buffer, 64u * 64u * 4u, uiBytes),
                         "read back faded UI buffer");
                t.IsTrue(uiBytes[opPx + 0u] >= 125u && uiBytes[opPx + 0u] <= 132u,
                         "Opaque UI faded to ~50% matching Scene");
                t.Equals(uiBytes[opPx + 3u], static_cast<uint8_t>(255u),
                         "Transition fade preserves opaque UI alpha coverage");
                t.Equals(uiBytes[clearPx + 0u], static_cast<uint8_t>(0u),
                         "Transition fade does not paint black into transparent UI regions");
            }

            // 4. Signal priority: ProfileHook > TextureHash > Generic Heuristic.
            {
                std::vector<uint8_t> fontRgba(16u * 16u * 4u, 0xAAu);
                const uint64_t fontHash = ps2gs::computeCanonicalTextureKey(16u, 16u, fontRgba.data());
                t.IsTrue(fontHash != 0u, "canonical font texture hash non-zero");

                // Write 16x16 CT32 texture at block 200 to VRAM cleanly via UploadImage/Sync.
                GSTransferCommand tr{};
                tr.bitbltbuf.dbp = 200u * 32u;
                tr.bitbltbuf.dbw = 1u;
                tr.bitbltbuf.dpsm = GS_PSM_CT32;
                tr.trxpos.dsax = 0u;
                tr.trxpos.dsay = 0u;
                tr.trxreg.rrw = 16u;
                tr.trxreg.rrh = 16u;
                tr.direction = 0u;
                rawVk->BeginTransfer(tr);
                rawVk->UploadImage(fontRgba.data(), static_cast<uint32_t>(fontRgba.size()));

                gs.registerDrawTagTextureHash(fontHash, GSDrawTag::Background);

                // Textured draw matching fontHash without explicit hook -> Signal 2 classifies as Background.
                auto texBg = makeQuadBatch(0u, 0u, 16u, 16u, 255u, 255u, 255u, 128u);
                texBg.state.prim.tme = true;
                texBg.state.context.tex0.tbp0 = 200u * 32u;
                texBg.state.context.tex0.tbw = 1u;
                texBg.state.context.tex0.psm = GS_PSM_CT32;
                texBg.state.textureWidth = 16u;
                texBg.state.textureHeight = 16u;
                texBg.vertices[1].u = 16u * 16u;
                texBg.vertices[1].v = 16u * 16u;
                rawVk->Submit(texBg);
                FramePacket p1{};
                t.IsTrue(gs.latchHostFramePacketGpu(0u, p1, false, 4ull), "hash classify present");
                t.IsTrue((p1.drawTagMask & kDrawTagBackgroundMask) != 0u, "Signal 2 texture hash tags Background");

                // Signal 1 explicit Ui overrides Signal 2 Background hash.
                texBg.state.drawTag = GSDrawTag::Ui;
                texBg.state.drawTagExplicit = true;
                rawVk->Submit(texBg);
                FramePacket p2{};
                t.IsTrue(gs.latchHostFramePacketGpu(0u, p2, false, 5ull), "explicit override present");
                t.IsTrue((p2.drawTagMask & kDrawTagUiMask) != 0u, "Signal 1 overrides Signal 2 hash");
                t.IsFalse((p2.drawTagMask & kDrawTagBackgroundMask) != 0u, "Signal 2 skipped when Signal 1 explicit");

                // Signal 3 generic heuristic: untextured small non-depth quad must NOT be misclassified as UI,
                // while an untagged textured 2D FST sprite without depth write IS caught as Ui.
                const auto untexSprite = makeQuadBatch(4u, 4u, 20u, 20u, 200u, 200u, 200u, 128u);
                rawVk->Submit(untexSprite);
                FramePacket pUntex{};
                t.IsTrue(gs.latchHostFramePacketGpu(0u, pUntex, false, 6ull), "untextured sprite present");
                t.IsFalse((pUntex.drawTagMask & kDrawTagUiMask) != 0u || pUntex.ui.valid,
                          "Signal 3 heuristic ignores untextured flat quads");

                std::vector<uint8_t> otherRgba(16u * 16u * 4u, 0x55u);
                GSTransferCommand tr2 = tr;
                tr2.bitbltbuf.dbp = 220u * 32u;
                rawVk->BeginTransfer(tr2);
                rawVk->UploadImage(otherRgba.data(), static_cast<uint32_t>(otherRgba.size()));

                auto hudSprite = makeQuadBatch(4u, 4u, 20u, 20u, 200u, 200u, 200u, 128u);
                hudSprite.state.prim.tme = true;
                hudSprite.state.context.tex0.tbp0 = 220u * 32u;
                hudSprite.state.context.tex0.tbw = 1u;
                hudSprite.state.context.tex0.psm = GS_PSM_CT32;
                hudSprite.state.textureWidth = 16u;
                hudSprite.state.textureHeight = 16u;
                hudSprite.vertices[1].u = 16u * 16u;
                hudSprite.vertices[1].v = 16u * 16u;
                rawVk->Submit(hudSprite);
                FramePacket p3{};
                t.IsTrue(gs.latchHostFramePacketGpu(0u, p3, false, 7ull), "heuristic sprite present");
                t.IsTrue((p3.drawTagMask & kDrawTagUiMask) != 0u && p3.ui.valid, "Signal 3 heuristic catches small textured HUD sprite");
                gs.clearDrawTagTextureHashes();
            }

            // 5. 2x Hardware mode: shared m_hwRaster separates UI at 2x resolution (128x128) and flushes UiBatch before LoadClut.
            if (gs.hardwareRasterAvailable())
            {
                gs.setRenderScale(2u, GSScaleMode::Hardware);
                const auto bg = makeQuadBatch(0u, 0u, 64u, 64u, 255u, 0u, 0u, 128u);
                auto ui = makeQuadBatch(8u, 8u, 24u, 24u, 255u, 255u, 255u, 128u);
                ui.state.drawTag = GSDrawTag::Ui;
                ui.state.drawTagExplicit = true;
                rawVk->Submit(bg);
                rawVk->Submit(ui);

                FramePacket pkt2x{};
                t.IsTrue(gs.latchHostFramePacketGpu(0u, pkt2x, false, 8ull), "2x HW separated UI present must succeed");
                t.IsTrue(pkt2x.ui.valid, "2x HW UI plane must be valid");
                t.Equals(pkt2x.ui.width, 128u, "2x HW UI width == 64 * 2");
                t.Equals(pkt2x.ui.height, 128u, "2x HW UI height == 64 * 2");

                // Verify LoadClut between two indexed UI draws in the same frame preserves both palettes.
                std::vector<uint8_t> idxPixels(16u * 16u, 0u);
                GSTransferCommand trIdx{};
                trIdx.bitbltbuf.dbp = 240u * 32u;
                trIdx.bitbltbuf.dbw = 1u;
                trIdx.bitbltbuf.dpsm = GS_PSM_T8;
                trIdx.trxreg.rrw = 16u;
                trIdx.trxreg.rrh = 16u;
                trIdx.direction = 0u;
                rawVk->BeginTransfer(trIdx);
                rawVk->UploadImage(idxPixels.data(), static_cast<uint32_t>(idxPixels.size()));

                auto uploadClutAndDraw = [&](uint32_t x0, uint32_t y0, uint8_t r, uint8_t g, uint8_t b) {
                    std::vector<uint8_t> pal(16u * 16u * 4u, 0u);
                    pal[0u] = r; pal[1u] = g; pal[2u] = b; pal[3u] = 0x80u;
                    GSTransferCommand trPal{};
                    trPal.bitbltbuf.dbp = 245u * 32u;
                    trPal.bitbltbuf.dbw = 1u;
                    trPal.bitbltbuf.dpsm = GS_PSM_CT32;
                    trPal.trxreg.rrw = 16u;
                    trPal.trxreg.rrh = 16u;
                    trPal.direction = 0u;
                    rawVk->BeginTransfer(trPal);
                    rawVk->UploadImage(pal.data(), static_cast<uint32_t>(pal.size()));

                    GSTex0Reg tex0{};
                    tex0.tbp0 = 240u * 32u;
                    tex0.tbw = 1u;
                    tex0.psm = GS_PSM_T8;
                    tex0.tw = 4u;
                    tex0.th = 4u;
                    tex0.tcc = true;
                    tex0.tfx = 1u; // DECAL
                    tex0.cbp = 245u * 32u;
                    tex0.cpsm = GS_PSM_CT32;
                    tex0.cld = 1u;
                    GSTexClutReg tc{};
                    rawVk->LoadClut(tex0, tc);

                    auto q = makeQuadBatch(x0, y0, x0 + 16u, y0 + 16u, 128u, 128u, 128u, 128u);
                    q.state.drawTag = GSDrawTag::Ui;
                    q.state.drawTagExplicit = true;
                    q.state.prim.tme = true;
                    q.state.context.tex0 = tex0;
                    q.state.textureWidth = 16u;
                    q.state.textureHeight = 16u;
                    q.vertices[1].u = 16u * 16u;
                    q.vertices[1].v = 16u * 16u;
                    rawVk->Submit(q);
                };
                rawVk->Submit(bg);
                uploadClutAndDraw(0u, 0u, 0u, 255u, 0u);   // UI quad 1: green
                uploadClutAndDraw(32u, 0u, 0u, 0u, 255u);  // UI quad 2: blue after LoadClut

                FramePacket pktClut{};
                t.IsTrue(gs.latchHostFramePacketGpu(0u, pktClut, false, 9ull), "UI CLUT split present must succeed");
                t.IsTrue(pktClut.ui.valid, "UI CLUT test produced valid UI buffer");
                std::vector<uint8_t> ui2x;
                const GSHostGpuContext *hctx = gs.hostGpuContext();
                t.IsTrue(hctx != nullptr && readVulkanBufferBytes(*hctx, pktClut.ui.buffer, 128u * 128u * 4u, ui2x),
                         "read back 2x UI buffer");
                const size_t q1Px = (8u * 128u + 8u) * 4u;
                const size_t q2Px = (8u * 128u + 72u) * 4u;
                t.Equals(ui2x[q1Px + 1u], static_cast<uint8_t>(255u), "first UI quad preserves green CLUT");
                t.Equals(ui2x[q1Px + 2u], static_cast<uint8_t>(0u), "first UI quad not clobbered by second LoadClut");
                t.Equals(ui2x[q2Px + 2u], static_cast<uint8_t>(255u), "second UI quad gets updated blue CLUT");

                // 6. Double-buffered UI targets: drawing UI on fbp=0 then fbp=0x46 before presenting
                // keeps both separated UI surfaces intact and prevents alternating presents from wiping fbp=0x46.
                auto drawTaggedUi = [&](uint32_t fbpPages, uint32_t x0, uint32_t y0, uint8_t r, uint8_t g, uint8_t b) {
                    auto s = makeQuadBatch(0u, 0u, 64u, 64u, 10u, 10u, 10u, 128u);
                    s.state.context.frame.fbp = fbpPages;
                    s.state.context.frame.fbw = 10u;
                    rawVk->Submit(s);

                    auto u = makeQuadBatch(x0, y0, x0 + 16u, y0 + 16u, r, g, b, 128u);
                    u.state.context.frame.fbp = fbpPages;
                    u.state.context.frame.fbw = 10u;
                    u.state.drawTag = GSDrawTag::Ui;
                    u.state.drawTagExplicit = true;
                    rawVk->Submit(u);
                };
                drawTaggedUi(0u, 0u, 0u, 255u, 0u, 0u);          // FBP 0: red UI at (0,0)
                drawTaggedUi(0x46u, 32u, 0u, 0u, 255u, 0u);     // FBP 0x46: green UI at (32,0)
                // Present FBP 0 first -> FBP 0 has red at (0,0) and not green at (32,0).
                regs.dispfb1 = 0ull | (10ull << 9u) | (static_cast<uint64_t>(GS_PSM_CT32) << 15u);
                FramePacket pktDb0{};
                t.IsTrue(gs.latchHostFramePacketGpu(0u, pktDb0, false, 10ull), "double-buffer FBP 0 present");
                t.IsTrue(pktDb0.ui.valid, "double-buffer FBP 0 UI valid");
                std::vector<uint8_t> db0Bytes;
                t.IsTrue(readVulkanBufferBytes(*hctx, pktDb0.ui.buffer, 128u * 128u * 4u, db0Bytes), "read DB0 UI");
                t.Equals(db0Bytes[q1Px + 0u], static_cast<uint8_t>(255u), "DB0 has red UI at (0,0)");
                t.Equals(db0Bytes[q2Px + 1u], static_cast<uint8_t>(0u), "DB0 does not contain DB1 green UI");

                // Now add another UI draw to FBP 0x46 (must NOT clear DB1's earlier green UI) and present FBP 0x46.
                auto uExtra = makeQuadBatch(0u, 32u, 16u, 48u, 0u, 0u, 255u, 128u);
                uExtra.state.context.frame.fbp = 0x46u;
                uExtra.state.context.frame.fbw = 10u;
                uExtra.state.drawTag = GSDrawTag::Ui;
                uExtra.state.drawTagExplicit = true;
                rawVk->Submit(uExtra);

                regs.dispfb1 = 0x46ull | (10ull << 9u) | (static_cast<uint64_t>(GS_PSM_CT32) << 15u);
                FramePacket pktDb1{};
                t.IsTrue(gs.latchHostFramePacketGpu(0u, pktDb1, false, 11ull), "double-buffer FBP 0x46 present");
                t.IsTrue(pktDb1.ui.valid, "double-buffer FBP 0x46 UI valid");
                std::vector<uint8_t> db1Bytes;
                t.IsTrue(readVulkanBufferBytes(*hctx, pktDb1.ui.buffer, 128u * 128u * 4u, db1Bytes), "read DB1 UI");
                const size_t q3Px = (72u * 128u + 8u) * 4u;
                t.Equals(db1Bytes[q2Px + 1u], static_cast<uint8_t>(255u), "DB1 kept prior green UI across DB0 present");
                t.Equals(db1Bytes[q3Px + 2u], static_cast<uint8_t>(255u), "DB1 composited additional blue UI without wipe");
                regs.dispfb1 = 0ull | (10ull << 9u) | (static_cast<uint64_t>(GS_PSM_CT32) << 15u);

                // 7. movie=true resets stale UI separation AND reduces non-zero FBP 1x subtitles at gs_scale=2.
                static bool g_testMovieActive = false;
                g_testMovieActive = false;
                rawVk->SetMovieActiveChecker([]() { return g_testMovieActive; });
                drawTaggedUi(0u, 32u, 32u, 0u, 255u, 0u);
                FramePacket pktMovie{};
                t.IsTrue(gs.latchHostFramePacketGpu(0u, pktMovie, true, 12ull), "movie=true present resets stale UI");
                t.IsFalse(pktMovie.ui.valid, "movie=true must not expose stale UI plane");
                t.Equals(pktMovie.ui.buffer, uint64_t(0u), "movie=true clears UI buffer handle");

                g_testMovieActive = true;
                drawTaggedUi(0x46u, 8u, 8u, 0u, 255u, 0u);
                regs.dispfb1 = 0x46ull | (10ull << 9u) | (static_cast<uint64_t>(GS_PSM_CT32) << 15u);
                FramePacket pktMovieDb1{};
                t.IsTrue(gs.latchHostFramePacketGpu(0u, pktMovieDb1, true, 13ull), "movie=true DB1 1x present at 2x");
                t.IsFalse(pktMovieDb1.ui.valid, "movie=true routes subtitle draws to main framebuffer, not UI plane");
                t.Equals(pktMovieDb1.color.width, 64u, "movie=true presents at 1x width (64)");
                t.Equals(pktMovieDb1.color.height, 64u, "movie=true presents at 1x height (64)");
                t.IsTrue(pktMovieDb1.color.mapped != nullptr, "movie=true 1x color output is host-mapped");
                if (pktMovieDb1.color.mapped)
                {
                    const size_t subPx = (12u * 64u + 12u) * 4u;
                    t.Equals(pktMovieDb1.color.mapped[subPx + 0u], static_cast<uint8_t>(0u),
                             "DB1 movie present reduces HW green subtitle R=0");
                    t.Equals(pktMovieDb1.color.mapped[subPx + 1u], static_cast<uint8_t>(255u),
                             "DB1 movie present reduces HW green subtitle G=255");
                    t.Equals(pktMovieDb1.color.mapped[subPx + 2u], static_cast<uint8_t>(0u),
                             "DB1 movie present reduces HW green subtitle B=0");
                }

                // 7a. movie=true fallback at gs_scale=2 still snapshots and reduces dirty 1x fallback targets.
                rawVk->Submit(makeQuadBatch(0u, 0u, 64u, 64u, 0u, 0u, 0u, 128u));
                auto fbBlue = makeQuadBatch(24u, 24u, 40u, 40u, 0u, 0u, 255u, 128u);
                fbBlue.state.context.frame.fbp = 0x46u;
                fbBlue.state.context.frame.fbw = 10u;
                rawVk->Submit(fbBlue);
                regs.dispfb1 = 0ull | (10ull << 9u) | (static_cast<uint64_t>(GS_PSM_CT32) << 15u);
                gs.writeRegister(0x4Cu, 0x46ull | (10ull << 16u) | (static_cast<uint64_t>(GS_PSM_CT32) << 24u));
                FramePacket pktMovieFb{};
                t.IsTrue(gs.latchHostFramePacketGpu(0u, pktMovieFb, true, 14ull), "movie=true 2x fallback present");
                t.IsFalse(pktMovieFb.ui.valid, "movie=true fallback keeps UI separated disabled");
                t.Equals(pktMovieFb.color.width, 64u, "movie=true fallback presents at 1x width (64)");
                t.Equals(pktMovieFb.color.height, 64u, "movie=true fallback presents at 1x height (64)");
                t.IsTrue(pktMovieFb.color.mapped != nullptr, "movie=true fallback 1x color output is host-mapped");
                if (pktMovieFb.color.mapped)
                {
                    const size_t fbPx = (28u * pktMovieFb.color.rowPixels + 28u) * 4u;
                    t.Equals(pktMovieFb.color.mapped[fbPx + 0u], static_cast<uint8_t>(0u),
                             "movie=true fallback reduces 0x46 blue R=0");
                    t.Equals(pktMovieFb.color.mapped[fbPx + 1u], static_cast<uint8_t>(0u),
                             "movie=true fallback reduces 0x46 blue G=0");
                    t.Equals(pktMovieFb.color.mapped[fbPx + 2u], static_cast<uint8_t>(255u),
                             "movie=true fallback reduces 0x46 blue B=255");
                }
                gs.writeRegister(0x4Cu, 0ull | (10ull << 16u) | (static_cast<uint64_t>(GS_PSM_CT32) << 24u));

                // 7b. movie=true -> movie=false transition preserves m_displayFbpBlocks for Signal 3 on the next frame.
                g_testMovieActive = false;
                regs.dispfb1 = 0ull | (10ull << 9u) | (static_cast<uint64_t>(GS_PSM_CT32) << 15u);
                auto recoverHud = makeQuadBatch(4u, 4u, 20u, 20u, 200u, 200u, 200u, 128u);
                recoverHud.state.prim.tme = true;
                recoverHud.state.context.tex0.tbp0 = 220u * 32u;
                recoverHud.state.context.tex0.tbw = 1u;
                recoverHud.state.context.tex0.psm = GS_PSM_CT32;
                recoverHud.state.textureWidth = 16u;
                recoverHud.state.textureHeight = 16u;
                recoverHud.vertices[1].u = 16u * 16u;
                recoverHud.vertices[1].v = 16u * 16u;
                rawVk->Submit(recoverHud);
                FramePacket pktMovieRecover{};
                t.IsTrue(gs.latchHostFramePacketGpu(0u, pktMovieRecover, false, 15ull),
                         "post-movie frame present succeeds");
                t.IsTrue((pktMovieRecover.drawTagMask & kDrawTagUiMask) != 0u && pktMovieRecover.ui.valid,
                         "post-movie frame preserves m_displayFbpBlocks for Signal 3 UI detection");

                rawVk->SetMovieActiveChecker(nullptr);
                regs.dispfb1 = 0ull | (10ull << 9u) | (static_cast<uint64_t>(GS_PSM_CT32) << 15u);

                // 8. Subtractive Transition fade + textured Transition in 2x Mode C.
                // Subtractive fade: A=2 (0), B=0 (Cs=255), D=1 (Cd), C=FIX=64 -> darkens UI RGB by ~50%.
                std::vector<uint8_t> whiteTex(16u * 16u * 4u, 0xFFu);
                GSTransferCommand trFade{};
                trFade.bitbltbuf.dbp = 250u * 32u;
                trFade.bitbltbuf.dbw = 1u;
                trFade.bitbltbuf.dpsm = GS_PSM_CT32;
                trFade.trxreg.rrw = 16u;
                trFade.trxreg.rrh = 16u;
                trFade.direction = 0u;
                rawVk->BeginTransfer(trFade);
                rawVk->UploadImage(whiteTex.data(), static_cast<uint32_t>(whiteTex.size()));

                drawTaggedUi(0u, 0u, 0u, 255u, 255u, 255u);
                auto subFade = makeQuadBatch(0u, 0u, 64u, 64u, 255u, 255u, 255u, 64u, true, 0x42ull | (0x40ull << 32u));
                subFade.state.drawTag = GSDrawTag::Transition;
                subFade.state.drawTagExplicit = true;
                subFade.state.prim.tme = true;
                subFade.state.context.tex0.tbp0 = 250u * 32u;
                subFade.state.context.tex0.tbw = 1u;
                subFade.state.context.tex0.psm = GS_PSM_CT32;
                subFade.state.textureWidth = 16u;
                subFade.state.textureHeight = 16u;
                subFade.vertices[1].u = 16u * 16u;
                subFade.vertices[1].v = 16u * 16u;
                rawVk->Submit(subFade);

                FramePacket pktSub{};
                t.IsTrue(gs.latchHostFramePacketGpu(0u, pktSub, false, 14ull), "subtractive textured Transition present");
                t.IsTrue(pktSub.ui.valid, "subtractive Transition preserves UI valid");
                std::vector<uint8_t> subUi;
                t.IsTrue(readVulkanBufferBytes(*hctx, pktSub.ui.buffer, 128u * 128u * 4u, subUi), "read subtractive UI");
                t.IsTrue(subUi[q1Px + 0u] < 160u && subUi[q1Px + 3u] == 255u,
                         "subtractive Transition fade darkens white UI without whitening or clearing alpha");
                t.Equals(subUi[q2Px + 0u], static_cast<uint8_t>(0u), "subtractive Transition keeps empty UI pixels at 0");

                // 9. stateIo save/load clears open m_batchHw==2 and m_uiTargets cleanly.
                std::vector<uint8_t> ssBytes;
                {
                    ps2x::state::Archive saveAr(ssBytes);
                    rawVk->stateIo(saveAr);
                }
                auto danglingUi = makeQuadBatch(0u, 0u, 16u, 16u, 255u, 0u, 0u, 128u);
                danglingUi.state.drawTag = GSDrawTag::Ui;
                danglingUi.state.drawTagExplicit = true;
                rawVk->Submit(danglingUi); // leaves open m_batchHw == 2 & active UI target
                {
                    ps2x::state::Archive loadAr(ssBytes.data(), ssBytes.size());
                    rawVk->stateIo(loadAr);
                }
                t.IsFalse(rawVk->LastUiValidForTests(), "stateIo load resets LastUiValid");
                rawVk->Submit(makeQuadBatch(0u, 0u, 64u, 64u, 0u, 64u, 0u, 128u)); // Scene only after load
                FramePacket pktPostLoad{};
                t.IsTrue(gs.latchHostFramePacketGpu(0u, pktPostLoad, false, 15ull), "present after stateIo load");
                t.IsFalse(pktPostLoad.ui.valid, "loaded state does not leak dangling UI from before load");
            }

            // 10. Signal 2 on 1x (no raster) after Reset() (m_gpuVramDirtyForCpu==false) with T8 CLUT + cache invalidation.
            gs.setRenderScale(1u, GSScaleMode::Replicate);
            rawVk->Reset();
            {
                std::vector<uint8_t> idxPx(16u * 16u, 0u);
                GSTransferCommand trTex{};
                trTex.bitbltbuf.dbp = 260u * 32u;
                trTex.bitbltbuf.dbw = 1u;
                trTex.bitbltbuf.dpsm = GS_PSM_T8;
                trTex.trxreg.rrw = 16u;
                trTex.trxreg.rrh = 16u;
                trTex.direction = 0u;
                rawVk->BeginTransfer(trTex);
                rawVk->UploadImage(idxPx.data(), static_cast<uint32_t>(idxPx.size()));

                auto uploadT8Clut = [&](uint8_t r, uint8_t g, uint8_t b, std::array<uint8_t, 16u * 16u * 4u> &expanded) {
                    std::vector<uint8_t> pal(16u * 16u * 4u, 0u);
                    pal[0u] = r; pal[1u] = g; pal[2u] = b; pal[3u] = 0x80u;
                    for (size_t i = 0u; i < 256u; ++i)
                    {
                        expanded[i * 4u + 0u] = r;
                        expanded[i * 4u + 1u] = g;
                        expanded[i * 4u + 2u] = b;
                        expanded[i * 4u + 3u] = 0x80u;
                    }
                    GSTransferCommand trPal{};
                    trPal.bitbltbuf.dbp = 265u * 32u;
                    trPal.bitbltbuf.dbw = 1u;
                    trPal.bitbltbuf.dpsm = GS_PSM_CT32;
                    trPal.trxreg.rrw = 16u;
                    trPal.trxreg.rrh = 16u;
                    trPal.direction = 0u;
                    rawVk->BeginTransfer(trPal);
                    rawVk->UploadImage(pal.data(), static_cast<uint32_t>(pal.size()));
                    GSTex0Reg tx{};
                    tx.tbp0 = 260u * 32u; tx.tbw = 1u; tx.psm = GS_PSM_T8;
                    tx.tw = 4u; tx.th = 4u; tx.cbp = 265u * 32u; tx.cpsm = GS_PSM_CT32; tx.cld = 1u;
                    rawVk->LoadClut(tx, GSTexClutReg{});
                    return tx;
                };

                std::array<uint8_t, 16u * 16u * 4u> exp1{};
                const GSTex0Reg tx1 = uploadT8Clut(10u, 220u, 30u, exp1);
                const uint64_t hash1 = ps2gs::computeCanonicalTextureKey(16u, 16u, exp1.data());
                gs.registerDrawTagTextureHash(hash1, GSDrawTag::Background);
                rawVk->SetUiFallbackHeuristic(false);

                auto qSig2 = makeQuadBatch(0u, 0u, 16u, 16u, 128u, 128u, 128u, 128u);
                qSig2.state.prim.tme = true;
                qSig2.state.context.tex0 = tx1;
                qSig2.state.textureWidth = 16u;
                qSig2.state.textureHeight = 16u;
                qSig2.vertices[1].u = 16u * 16u;
                qSig2.vertices[1].v = 16u * 16u;
                rawVk->Submit(qSig2);
                FramePacket pS2a{};
                t.IsTrue(gs.latchHostFramePacketGpu(0u, pS2a, false, 15ull), "1x Signal 2 initial match present");
                t.IsTrue((pS2a.drawTagMask & kDrawTagBackgroundMask) != 0u,
                         "1x Signal 2 matches T8+CLUT via shadow VRAM/CLUT even after Reset");

                // Re-upload different CLUT at same tbp0/cbp on 1x (no hwRaster): cache must invalidate!
                std::array<uint8_t, 16u * 16u * 4u> exp2{};
                const GSTex0Reg tx2 = uploadT8Clut(90u, 40u, 200u, exp2);
                qSig2.state.context.tex0 = tx2;
                rawVk->Submit(qSig2);
                FramePacket pS2b{};
                t.IsTrue(gs.latchHostFramePacketGpu(0u, pS2b, false, 16ull), "1x Signal 2 invalidated present");
                t.IsFalse((pS2b.drawTagMask & kDrawTagBackgroundMask) != 0u,
                          "1x Signal 2 cache invalidates after LoadClut without hwRaster");
                gs.clearDrawTagTextureHashes();
                rawVk->SetUiFallbackHeuristic(true);
            }

            // 11. Offscreen FBP / CT16 guard: does not route offscreen targets to UI and never evicts display UI slots.
            gs.setRenderScale(1u, GSScaleMode::Replicate);
            rawVk->Reset();
            {
                const GSHostGpuContext *hctx = gs.hostGpuContext();
                t.IsTrue(hctx != nullptr, "hostGpuContext valid for test 11");
                rawVk->NotifyDisplayFbp(0u);
                rawVk->NotifyDisplayFbp(70u * 32u);

                auto bg0 = makeQuadBatch(0u, 0u, 64u, 64u, 200u, 0u, 0u, 128u);
                auto ui0 = makeQuadBatch(8u, 8u, 24u, 24u, 0u, 255u, 0u, 128u);
                ui0.state.drawTag = GSDrawTag::Ui;
                ui0.state.drawTagExplicit = true;
                rawVk->Submit(bg0);
                rawVk->Submit(ui0);

                auto bg70 = makeQuadBatch(0u, 0u, 64u, 64u, 0u, 0u, 200u, 128u);
                bg70.state.context.frame.fbp = 70u;
                auto ui70 = makeQuadBatch(8u, 8u, 24u, 24u, 0u, 255u, 255u, 128u);
                ui70.state.context.frame.fbp = 70u;
                ui70.state.drawTag = GSDrawTag::Ui;
                ui70.state.drawTagExplicit = true;
                rawVk->Submit(bg70);
                rawVk->Submit(ui70);

                // Offscreen CT16 and non-display CT32 tagged Ui must stay on VRAM (Scene) and not evict 0 or 70.
                auto offCt16 = makeQuadBatch(0u, 0u, 32u, 32u, 255u, 255u, 255u, 128u);
                offCt16.state.context.frame.fbp = 120u;
                offCt16.state.context.frame.psm = GS_PSM_CT16;
                offCt16.state.drawTag = GSDrawTag::Ui;
                offCt16.state.drawTagExplicit = true;
                rawVk->Submit(offCt16);

                auto offCt32 = makeQuadBatch(0u, 0u, 32u, 32u, 120u, 210u, 45u, 128u);
                offCt32.state.context.frame.fbp = 140u;
                offCt32.state.drawTag = GSDrawTag::Ui;
                offCt32.state.drawTagExplicit = true;
                rawVk->Submit(offCt32);

                rawVk->SyncVramForTests();
                const uint32_t offPx = rawVk->ReadVram(GS_PSM_CT32, 140u * 32u, 1u, 4u, 4u);
                t.Equals(offPx & 0xFFu, 120u, "offscreen CT32 tagged Ui rendered to VRAM R");
                t.Equals((offPx >> 8u) & 0xFFu, 210u, "offscreen CT32 tagged Ui rendered to VRAM G");

                FramePacket pktKeep0{};
                t.IsTrue(gs.latchHostFramePacketGpu(0u, pktKeep0, false, 17ull), "present 0 after offscreen draws");
                t.IsTrue(pktKeep0.ui.valid, "offscreen draws did not evict display FBP 0 UI slot");
            }

            // 12. Hardened Signal 3 ignores sprites sampling GPU-written render targets or known display FBPs.
            gs.setRenderScale(1u, GSScaleMode::Replicate);
            rawVk->Reset();
            {
                rawVk->NotifyDisplayFbp(0u);
                rawVk->SetUiFallbackHeuristic(true);

                // Render into offscreen RT 150 (explicit Scene).
                auto rtScene = makeQuadBatch(0u, 0u, 32u, 32u, 80u, 160u, 240u, 128u);
                rtScene.state.context.frame.fbp = 150u;
                rtScene.state.drawTag = GSDrawTag::Scene;
                rtScene.state.drawTagExplicit = true;
                rawVk->Submit(rtScene);

                // Untagged sprite on display 0 sampling offscreen RT 150 must stay on Scene.
                auto blurBlit = makeQuadBatch(4u, 4u, 20u, 20u, 128u, 128u, 128u, 128u);
                blurBlit.state.prim.tme = true;
                blurBlit.state.context.tex0.tbp0 = 150u * 32u;
                blurBlit.state.context.tex0.tbw = 1u;
                blurBlit.state.context.tex0.psm = GS_PSM_CT32;
                blurBlit.state.textureWidth = 32u;
                blurBlit.state.textureHeight = 32u;
                blurBlit.vertices[1].u = 16u * 16u;
                blurBlit.vertices[1].v = 16u * 16u;
                rawVk->Submit(blurBlit);

                // Untagged sprite sampling known display FBP 0 onto backbuffer 70 must stay on Scene.
                rawVk->NotifyDisplayFbp(70u * 32u);
                auto dispBlit = blurBlit;
                dispBlit.state.context.frame.fbp = 70u;
                dispBlit.state.context.tex0.tbp0 = 0u;
                rawVk->Submit(dispBlit);

                FramePacket pBlur{};
                t.IsTrue(gs.latchHostFramePacketGpu(0u, pBlur, false, 18ull), "present after GPU-RT Signal 3 check");
                t.IsFalse((pBlur.drawTagMask & kDrawTagUiMask) != 0u || pBlur.ui.valid,
                          "hardened Signal 3 ignores sprites sampling GPU-written render targets or known display FBPs");
            }

            // 13. Async mid-frame PresentGpu on Scene+UI target preserves earlier UI draws until next Scene draw.
            gs.setRenderScale(1u, GSScaleMode::Replicate);
            rawVk->Reset();
            {
                const GSHostGpuContext *hctx = gs.hostGpuContext();
                t.IsTrue(hctx != nullptr, "hostGpuContext valid for test 13");
                rawVk->NotifyDisplayFbp(0u);

                auto bg = makeQuadBatch(0u, 0u, 64u, 64u, 255u, 0u, 0u, 128u);
                auto ui1 = makeQuadBatch(8u, 8u, 24u, 24u, 0u, 255u, 0u, 128u);
                ui1.state.drawTag = GSDrawTag::Ui;
                ui1.state.drawTagExplicit = true;
                rawVk->Submit(bg);
                rawVk->Submit(ui1);

                FramePacket midPkt{};
                t.IsTrue(gs.latchHostFramePacketGpu(0u, midPkt, false, 19ull), "mid-frame present succeeds");
                t.IsTrue(midPkt.ui.valid, "mid-frame present copies UI batch 1");

                // Late UI draw in the same frame (e.g. You get!! after CBtlEnd) without intervening Scene draw.
                auto ui2 = makeQuadBatch(32u, 8u, 48u, 24u, 255u, 255u, 0u, 128u);
                ui2.state.drawTag = GSDrawTag::Ui;
                ui2.state.drawTagExplicit = true;
                rawVk->Submit(ui2);

                FramePacket endPkt{};
                t.IsTrue(gs.latchHostFramePacketGpu(0u, endPkt, false, 20ull), "frame-end present succeeds");
                t.IsTrue(endPkt.ui.valid, "frame-end present keeps ui.valid");
                std::vector<uint8_t> uiBytes;
                t.IsTrue(readVulkanBufferBytes(*hctx, endPkt.ui.buffer, 64u * 64u * 4u, uiBytes),
                         "read back mid-frame + late UI buffer");
                const size_t px1 = (16u * 64u + 16u) * 4u;
                const size_t px2 = (16u * 64u + 40u) * 4u;
                t.Equals(uiBytes[px1 + 1u], static_cast<uint8_t>(255u), "mid-frame UI_1 G survives late UI draw");
                t.Equals(uiBytes[px1 + 3u], static_cast<uint8_t>(255u), "mid-frame UI_1 A survives late UI draw");
                t.Equals(uiBytes[px2 + 0u], static_cast<uint8_t>(255u), "late UI_2 R drawn onto same frame");
                t.Equals(uiBytes[px2 + 1u], static_cast<uint8_t>(255u), "late UI_2 G drawn onto same frame");

                // Transition fade right after an async PresentGpu must fade UI rather than dropping ui.valid.
                auto transFade = makeQuadBatch(0u, 0u, 64u, 64u, 0u, 0u, 0u, 64u, true, 0x64ull | (0x40ull << 32u));
                transFade.state.drawTag = GSDrawTag::Transition;
                transFade.state.drawTagExplicit = true;
                rawVk->Submit(transFade);
                FramePacket transPkt{};
                t.IsTrue(gs.latchHostFramePacketGpu(0u, transPkt, false, 21ull), "Transition after PresentGpu succeeds");
                t.IsTrue(transPkt.ui.valid, "Transition after mid-frame PresentGpu preserves ui.valid");
                t.IsTrue(readVulkanBufferBytes(*hctx, transPkt.ui.buffer, 64u * 64u * 4u, uiBytes),
                         "read back UI buffer after Transition");
                t.IsTrue(uiBytes[px2 + 0u] > 100u && uiBytes[px2 + 0u] < 160u,
                         "Transition after PresentGpu fades preserved UI pixels (~50%)");

                // Next frame starts with Scene draw: prior UI draws clear cleanly.
                rawVk->Submit(makeQuadBatch(0u, 0u, 64u, 64u, 0u, 0u, 255u, 128u));
                auto ui3 = makeQuadBatch(8u, 32u, 24u, 48u, 0u, 255u, 255u, 128u);
                ui3.state.drawTag = GSDrawTag::Ui;
                ui3.state.drawTagExplicit = true;
                rawVk->Submit(ui3);
                FramePacket nextPkt{};
                t.IsTrue(gs.latchHostFramePacketGpu(0u, nextPkt, false, 22ull), "next-frame present succeeds");
                t.IsTrue(readVulkanBufferBytes(*hctx, nextPkt.ui.buffer, 64u * 64u * 4u, uiBytes),
                         "read back next-frame UI buffer");
                t.Equals(uiBytes[px1 + 3u], static_cast<uint8_t>(0u), "previous frame UI_1 cleared on new Scene frame");
                const size_t px3 = (40u * 64u + 16u) * 4u;
                t.Equals(uiBytes[px3 + 1u], static_cast<uint8_t>(255u), "new frame UI_3 G present");
                t.Equals(uiBytes[px3 + 2u], static_cast<uint8_t>(255u), "new frame UI_3 B present");

                // Pure-UI transition (2 UI-only frames without Scene) clears hadScene for subsequent UI frames.
                auto uiPure1 = makeQuadBatch(8u, 8u, 24u, 24u, 0u, 255u, 0u, 128u);
                uiPure1.state.drawTag = GSDrawTag::Ui;
                uiPure1.state.drawTagExplicit = true;
                rawVk->Submit(uiPure1);
                FramePacket purePkt1{};
                t.IsTrue(gs.latchHostFramePacketGpu(0u, purePkt1, false, 23ull), "pure UI frame 1 present");

                auto uiPure2 = makeQuadBatch(8u, 8u, 24u, 24u, 0u, 255u, 0u, 128u);
                uiPure2.state.drawTag = GSDrawTag::Ui;
                uiPure2.state.drawTagExplicit = true;
                rawVk->Submit(uiPure2);
                FramePacket purePkt2{};
                t.IsTrue(gs.latchHostFramePacketGpu(0u, purePkt2, false, 24ull), "pure UI frame 2 present");

                auto uiPure3 = makeQuadBatch(48u, 48u, 60u, 60u, 255u, 0u, 255u, 128u);
                uiPure3.state.drawTag = GSDrawTag::Ui;
                uiPure3.state.drawTagExplicit = true;
                rawVk->Submit(uiPure3);
                FramePacket purePkt3{};
                t.IsTrue(gs.latchHostFramePacketGpu(0u, purePkt3, false, 25ull), "pure UI frame 3 present");
                t.IsTrue(readVulkanBufferBytes(*hctx, purePkt3.ui.buffer, 64u * 64u * 4u, uiBytes),
                         "read back pure UI frame 3 buffer");
                t.Equals(uiBytes[px1 + 3u], static_cast<uint8_t>(0u), "pure UI frame 3 clears old pure UI pixels");
                const size_t px4 = (54u * 64u + 54u) * 4u;
                t.Equals(uiBytes[px4 + 0u], static_cast<uint8_t>(255u), "pure UI frame 3 new R pixel present");
                t.Equals(uiBytes[px4 + 2u], static_cast<uint8_t>(255u), "pure UI frame 3 new B pixel present");
            }

            // 14. mayFallback with displayFbp==0 preserves uiValid when UI is visible over a black Scene.
            gs.setRenderScale(1u, GSScaleMode::Replicate);
            rawVk->Reset();
            {
                rawVk->NotifyDisplayFbp(0u);
                auto blackScene = makeQuadBatch(0u, 0u, 64u, 64u, 0u, 0u, 0u, 128u);
                auto uiOnly = makeQuadBatch(8u, 8u, 24u, 24u, 0u, 255u, 0u, 128u);
                uiOnly.state.drawTag = GSDrawTag::Ui;
                uiOnly.state.drawTagExplicit = true;
                rawVk->Submit(blackScene);
                rawVk->Submit(uiOnly);

                // Alternate non-black context frame at fbp=70 so mayFallback activates.
                auto altScene = makeQuadBatch(0u, 0u, 64u, 64u, 255u, 0u, 0u, 128u);
                altScene.state.context.frame.fbp = 70u;
                rawVk->Submit(altScene);

                GSPresentationRequest req{};
                req.pmode = 0x1ull;
                req.dispfb1 = 0ull | (1ull << 9u);
                req.display1 = (uint64_t{64u - 1u} << 32u) | (uint64_t{64u - 1u} << 44u);
                req.smode2 = 0x3ull;
                req.contextFrames[0] = GSFrameReg{70u, 1u, GS_PSM_CT32, 0u};
                req.contextFrames[1] = GSFrameReg{0u, 1u, GS_PSM_CT32, 0u};
                GSGpuFrame out{};
                t.IsTrue(rawVk->PresentGpu(req, out), "mayFallback PresentGpu succeeds");
                t.Equals(out.sourceFbp, 0u, "mayFallback keeps displayFbp==0 when UI is valid over black Scene");
                t.IsTrue(out.uiValid, "mayFallback preserves out.uiValid over black Scene");
            }

            // 15. HDR additive light box extraction, filtering, 2px clustering, cover erasure, and stateIo load cleanup.
            rawVk->Reset();
            {
                const int oldHdrActive = ps2post::hdrActive.load();
                const int oldHdrLights = ps2post::hdrLights.load();
                const float oldHdrLightsOv = ps2post::hdrLightsOverride.load();
                ps2post::hdrActive.store(true);
                ps2post::hdrLights.store(static_cast<int>(ps2post::HdrLights::High));
                ps2post::hdrLightsOverride.store(-1.0f);

                rawVk->NotifyDisplayFbp(0u);
                // Base scene.
                rawVk->Submit(makeQuadBatch(0u, 0u, 64u, 64u, 20u, 20u, 20u, 128u));
                // Two adjacent bright additive light quads (Cs*As + Cd -> alpha=0x48: A=0(Cs), B=2(0), C=0(As), D=1(Cd)) separated by 1px -> merge into 1 cluster.
                rawVk->Submit(makeQuadBatch(8u, 8u, 16u, 16u, 255u, 180u, 40u, 128u, true, 0x48ull));
                rawVk->Submit(makeQuadBatch(17u, 8u, 24u, 16u, 255u, 200u, 80u, 128u, true, 0x48ull));
                // Dim neutral grey smoke (excluded by emit_dim_grey heuristic).
                rawVk->Submit(makeQuadBatch(30u, 30u, 40u, 40u, 40u, 40u, 40u, 60u, true, 0x48ull));
                // UI additive quad (excluded by DrawTag::Ui).
                auto uiGlow = makeQuadBatch(42u, 42u, 52u, 52u, 255u, 255u, 255u, 128u, true, 0x48ull);
                uiGlow.state.drawTag = GSDrawTag::Ui;
                uiGlow.state.drawTagExplicit = true;
                rawVk->Submit(uiGlow);
                // Additive light that will be covered by an opaque Background quad -> pruned.
                rawVk->Submit(makeQuadBatch(44u, 8u, 52u, 16u, 255u, 120u, 40u, 128u, true, 0x48ull));
                auto bgCover = makeQuadBatch(40u, 4u, 56u, 20u, 10u, 10u, 10u, 128u, false, 0x44ull);
                bgCover.state.drawTag = GSDrawTag::Background;
                bgCover.state.drawTagExplicit = true;
                rawVk->Submit(bgCover);

                GSPresentationRequest req{};
                req.pmode = 0x1ull;
                req.dispfb1 = 0ull | (1ull << 9u);
                req.display1 = (uint64_t{64u - 1u} << 32u) | (uint64_t{64u - 1u} << 44u);
                req.smode2 = 0x3ull;
                GSGpuFrame out{};
                t.IsTrue(rawVk->PresentGpu(req, out), "HDR light extraction PresentGpu succeeds");
                t.Equals(out.hdrLights.size(), size_t(1),
                         "Two adjacent additive Scene lights cluster into 1 box while grey smoke, UI, and Background-covered light are excluded");
                if (!out.hdrLights.empty())
                {
                    t.IsTrue(out.hdrLights[0].x0 <= 0.14f && out.hdrLights[0].x1 >= 0.36f,
                             "Merged light cluster bounds span both adjacent quads");
                }

                // Save clean state, submit a pending light after saving, then reload and verify pre-load lights are discarded.
                std::vector<uint8_t> saveBytes;
                {
                    ps2x::state::Archive saveAr(saveBytes);
                    rawVk->stateIo(saveAr);
                }
                rawVk->Submit(makeQuadBatch(20u, 20u, 32u, 32u, 255u, 255u, 120u, 128u, true, 0x48ull));
                {
                    ps2x::state::Archive loadAr(saveBytes.data(), saveBytes.size());
                    rawVk->stateIo(loadAr);
                }
                GSGpuFrame postLoad{};
                t.IsTrue(rawVk->PresentGpu(req, postLoad), "PresentGpu after stateIo load succeeds");
                t.Equals(postLoad.hdrLights.size(), size_t(0),
                         "Loading savestate clears pending pre-load HDR light boxes");

                ps2post::hdrActive.store(oldHdrActive != 0);
                ps2post::hdrLights.store(oldHdrLights);
                ps2post::hdrLightsOverride.store(oldHdrLightsOv);
            }
        });
    });
}
