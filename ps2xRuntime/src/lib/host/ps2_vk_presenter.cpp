#include "ps2_vk_presenter.h"

#include <SDL3/SDL.h>
#include <SDL3/SDL_vulkan.h>
#include <vulkan/vulkan.h>

#include "imgui.h"
#include "imgui_impl_vulkan.h"
#include "ps2_fmv.h"
#include "ps2_frame_graph.h"
#include "ps2_game_ui.h"
#include "ps2_postprocess.h"
#include "ps2_smooth_motion.h"
#include "ps2_user_config.h"
#include "runtime/gs/gs_backend.h"
#include "runtime/gs/gs_hd_texture_pack.h"
#include "runtime/gs/gs_vulkan_hw.h"
#include "runtime/gs/gs_vulkan_shaders.h"
#include "runtime/ps2_qa_dump.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace
{
#define PS2X_VK_INSTANCE_FNS(X)                    \
    X(vkGetDeviceProcAddr)                         \
    X(vkGetPhysicalDeviceSurfaceSupportKHR)        \
    X(vkGetPhysicalDeviceSurfaceCapabilitiesKHR)   \
    X(vkGetPhysicalDeviceSurfaceFormatsKHR)        \
    X(vkGetPhysicalDeviceSurfacePresentModesKHR)   \
    X(vkGetPhysicalDeviceMemoryProperties)         \
    X(vkGetPhysicalDeviceQueueFamilyProperties)    \
    X(vkGetPhysicalDeviceFeatures)                 \
    X(vkDestroySurfaceKHR)

#define PS2X_VK_DEVICE_FNS(X)     \
    X(vkCreateSwapchainKHR)       \
    X(vkDestroySwapchainKHR)      \
    X(vkGetSwapchainImagesKHR)    \
    X(vkAcquireNextImageKHR)      \
    X(vkQueuePresentKHR)          \
    X(vkQueueSubmit)              \
    X(vkQueueWaitIdle)            \
    X(vkCreateImageView)          \
    X(vkDestroyImageView)         \
    X(vkCreateRenderPass)         \
    X(vkDestroyRenderPass)        \
    X(vkCreateFramebuffer)        \
    X(vkDestroyFramebuffer)       \
    X(vkCreateCommandPool)        \
    X(vkDestroyCommandPool)       \
    X(vkAllocateCommandBuffers)   \
    X(vkBeginCommandBuffer)       \
    X(vkEndCommandBuffer)         \
    X(vkCmdPipelineBarrier)       \
    X(vkCmdCopyBufferToImage)     \
    X(vkCmdCopyImage)             \
    X(vkCmdBlitImage)             \
    X(vkCmdClearColorImage)       \
    X(vkCmdBeginRenderPass)       \
    X(vkCmdEndRenderPass)         \
    X(vkCreateSemaphore)          \
    X(vkDestroySemaphore)         \
    X(vkCreateFence)              \
    X(vkDestroyFence)             \
    X(vkWaitForFences)            \
    X(vkResetFences)              \
    X(vkCreateImage)              \
    X(vkDestroyImage)             \
    X(vkGetImageMemoryRequirements) \
    X(vkAllocateMemory)           \
    X(vkFreeMemory)               \
    X(vkBindImageMemory)          \
    X(vkCreateBuffer)             \
    X(vkDestroyBuffer)            \
    X(vkGetBufferMemoryRequirements) \
    X(vkBindBufferMemory)         \
    X(vkMapMemory)                \
    X(vkCmdCopyImageToBuffer)     \
    X(vkCmdCopyBuffer)            \
    X(vkCreateShaderModule)       \
    X(vkDestroyShaderModule)      \
    X(vkCreateDescriptorSetLayout) \
    X(vkDestroyDescriptorSetLayout) \
    X(vkCreatePipelineLayout)     \
    X(vkDestroyPipelineLayout)    \
    X(vkCreateComputePipelines)   \
    X(vkCreateGraphicsPipelines)  \
    X(vkDestroyPipeline)          \
    X(vkCreateSampler)            \
    X(vkDestroySampler)           \
    X(vkCreateDescriptorPool)     \
    X(vkDestroyDescriptorPool)    \
    X(vkAllocateDescriptorSets)   \
    X(vkUpdateDescriptorSets)     \
    X(vkCmdBindPipeline)          \
    X(vkCmdBindDescriptorSets)    \
    X(vkCmdPushConstants)         \
    X(vkCmdDispatch)              \
    X(vkCmdSetViewport)           \
    X(vkCmdSetScissor)            \
    X(vkCmdDraw)

    struct Fns
    {
        PFN_vkGetInstanceProcAddr vkGetInstanceProcAddr = nullptr;
#define PS2X_DECL(fn) PFN_##fn fn = nullptr;
        PS2X_VK_INSTANCE_FNS(PS2X_DECL)
        PS2X_VK_DEVICE_FNS(PS2X_DECL)
#undef PS2X_DECL
    };


    // Push constants of fmv_scale.comp.
    struct FmvParams
    {
        int32_t srcW, srcH, dstW, dstH;
        uint32_t filter, deband;
        float sharpen;
    };

    // Push constants of hdr_present.frag.
    struct HdrPresentPush
    {
        float rectNorm[4];
        float sceneUvScale[4];
        float paper;
        float shoulderPeak;
        uint32_t flags;
        uint32_t pad;
    };

    // Push constants of ui_ring_radial.vert / .frag (112 bytes <= 128B minimum Vulkan guarantee).
    struct UiRingPush
    {
        float rectNdc[4];
        float centerRad[4];
        float anim[4];
        uint32_t flagsMisc[4];
        uint32_t zones0[4];
        uint32_t zones1[4];
        uint32_t zones2[2];
        uint32_t pad[2];
    };
    static_assert(sizeof(UiRingPush) == 112, "UiRingPush must fit inside 128B Vulkan push constants");

    float halfToFloat(uint16_t h)
    {
        const uint32_t s = static_cast<uint32_t>(h & 0x8000u) << 16u;
        const uint32_t e = (h >> 10u) & 31u;
        const uint32_t m = h & 0x3FFu;
        uint32_t bits = 0u;
        if (e == 0u)
        {
            const float f = static_cast<float>(m) * (1.0f / 16777216.0f);
            std::memcpy(&bits, &f, sizeof(bits));
            bits |= s;
        }
        else if (e == 31u)
        {
            bits = s | 0x7F800000u | (m << 13u);
        }
        else
        {
            bits = s | ((e + 112u) << 23u) | (m << 13u);
        }
        float out = 0.0f;
        std::memcpy(&out, &bits, sizeof(out));
        return out;
    }

    float pqToLinear(float pq)
    {
        pq = std::clamp(pq, 0.0f, 1.0f);
        if (pq <= 0.0f)
            return 0.0f;
        constexpr float m1 = 2610.0f / 16384.0f;
        constexpr float m2 = 2523.0f / 32.0f;
        constexpr float c1 = 3424.0f / 4096.0f;
        constexpr float c2 = 2413.0f / 128.0f;
        constexpr float c3 = 2392.0f / 128.0f;
        const float p = std::pow(pq, 1.0f / m2);
        const float num = std::max(p - c1, 0.0f);
        const float den = std::max(c2 - c3 * p, 1e-6f);
        return std::pow(num / den, 1.0f / m1);
    }

    void rec2020ToRec709(float r20, float g20, float b20, float &r709, float &g709, float &b709)
    {
        r709 = 1.6604910f * r20 - 0.5876411f * g20 - 0.0728499f * b20;
        g709 = -0.1245505f * r20 + 1.1328999f * g20 - 0.0083494f * b20;
        b709 = -0.0181508f * r20 - 0.1005789f * g20 + 1.1187297f * b20;
    }

    uint8_t linearToSrgbByte(float lin)
    {
        const float c = std::clamp(lin, 0.0f, 1.0f);
        const float s = (c <= 0.0031308f) ? (12.92f * c) : (1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f);
        return static_cast<uint8_t>(std::lround(std::clamp(s, 0.0f, 1.0f) * 255.0f));
    }

    // Detects in-frame self-FB local blur/interlace-deflicker sprites (Cs ~= Cd, e.g. Busin 0's 2-pass deflicker)
    // so Smooth Motion redraws don't reject or ghost t=1 over t=0.5.
    bool isSelfFbSpatialFilterDraw(const GSRedrawDraw &d, uint32_t snapPsm)
    {
        return d.hdKey == 0u && d.texFromGpuFb && !d.isTriangle && (d.hwKey & 3) != 0 &&
               ((d.texMeta >> 6u) & 0x3Fu) == snapPsm &&
               std::fabs(d.origX[0] - d.s[0]) <= 4.0f && std::fabs(d.origY[0] - d.t[0]) <= 4.0f &&
               std::fabs(d.origX[1] - d.s[1]) <= 4.0f && std::fabs(d.origY[1] - d.t[1]) <= 4.0f;
    }
}

struct VkPresenter::Impl
{
    Fns vk{};
    SDL_Window *window = nullptr;
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t queueFamily = 0;
    std::mutex *queueLock = nullptr;
    bool vsync = false;

    VkSurfaceKHR surface = VK_NULL_HANDLE;
    std::vector<VkSurfaceFormatKHR> surfaceFormats;
    VkSurfaceFormatKHR format{};
    int activeHdrFormat = 0; // 0 = SDR, 1 = scRGB, 2 = HDR10
    uint64_t hdrSwapchainEpochObserved = 0u;
    VkPresentModeKHR presentMode = VK_PRESENT_MODE_FIFO_KHR;
    VkPresentModeKHR unsyncedMode = VK_PRESENT_MODE_FIFO_KHR; // best non-vsync mode the surface offers
    bool hasImmediate = false;
    bool hasMailbox = false;
    VkSwapchainKHR swapchain = VK_NULL_HANDLE;
    VkExtent2D extent{};
    std::vector<VkImage> images;
    std::vector<VkImageView> views;
    std::vector<VkFramebuffer> framebuffers;
    std::vector<VkSemaphore> renderDone; // per swapchain image: present may still wait on it after the fence
    VkRenderPass renderPass = VK_NULL_HANDLE;
    bool renderPassIsOverlay = false;
    VkRenderPass imguiRenderPass = VK_NULL_HANDLE;

    static constexpr uint32_t kPresenterFrames = 2u;

    struct PresenterFrameSlot
    {
        VkCommandPool pool = VK_NULL_HANDLE;
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        VkSemaphore acquired = VK_NULL_HANDLE;
        VkFence fence = VK_NULL_HANDLE;
        bool inFlight = false;
    };

    // Native HDR presentation pass & offscreen RGBA8 overlay target for ImGui/RmlUi.
    VkRenderPass hdrPresentPass = VK_NULL_HANDLE;
    VkFormat hdrPresentPassFormat = VK_FORMAT_UNDEFINED;
    VkDescriptorSetLayout hdrPresentSetLayout = VK_NULL_HANDLE;
    VkPipelineLayout hdrPresentPipeLayout = VK_NULL_HANDLE;
    VkPipeline hdrPresentPipeline = VK_NULL_HANDLE;
    VkDescriptorPool hdrPresentPool = VK_NULL_HANDLE;
    VkDescriptorSet hdrPresentSets[kPresenterFrames]{VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkSampler hdrPresentSampler = VK_NULL_HANDLE;
    VkImage overlayImg = VK_NULL_HANDLE;
    VkDeviceMemory overlayMemory = VK_NULL_HANDLE;
    VkImageView overlayView = VK_NULL_HANDLE;
    VkFramebuffer overlayFb = VK_NULL_HANDLE;
    uint32_t overlayW = 0u, overlayH = 0u;
    VkImage hdrDummyImg = VK_NULL_HANDLE;
    VkDeviceMemory hdrDummyMemory = VK_NULL_HANDLE;
    VkImageView hdrDummyView = VK_NULL_HANDLE;
    bool hdrDummyInitialized = false;

    PresenterFrameSlot frames[kPresenterFrames]{};
    uint32_t curFrame = 0u;
    bool pipelinedPresent = false;

    VkImage scene = VK_NULL_HANDLE;
    VkDeviceMemory sceneMemory = VK_NULL_HANDLE;
    VkImageView sceneView = VK_NULL_HANDLE;
    uint32_t sceneCapW = 0, sceneCapH = 0;
    VkImage directScene = VK_NULL_HANDLE;
    VkImageView directSceneView = VK_NULL_HANDLE;
    VkImageView directSceneViewsSeen[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    uint32_t directSceneCapW = 0, directSceneCapH = 0;
    uint32_t sceneW = 0, sceneH = 0;
    bool sceneValid = false;
    bool sceneInitialized = false;
    bool sceneHasStorage = false;
    bool sceneMovie = false; // the scene holds an MPEG movie frame (kept for redraws of the same scene)
    VkImage uiImg = VK_NULL_HANDLE;
    VkDeviceMemory uiMemory = VK_NULL_HANDLE;
    VkImageView uiView = VK_NULL_HANDLE;
    uint32_t uiCapW = 0, uiCapH = 0;
    bool uiValid = false;
    bool uiInitialized = false;
    VkImage sceneDepthImg = VK_NULL_HANDLE;
    VkDeviceMemory sceneDepthMemory = VK_NULL_HANDLE;
    VkImageView sceneDepthView = VK_NULL_HANDLE;
    uint32_t sceneDepthCapW = 0, sceneDepthCapH = 0;
    bool sceneDepthValid = false;
    bool sceneDepthInitialized = false;
    FramePacket lastPacket{};
    ps2vk::FrameGraph frameGraph;
    VkImage dumpSceneImage = VK_NULL_HANDLE;
    uint32_t dumpSceneW = 0, dumpSceneH = 0;
    VkFormat dumpSceneFormat = VK_FORMAT_R8G8B8A8_UNORM;

    // FMV steps 2/5 (fmv_scale.comp): a movie frame is scaled into fmvOut, sized to the letterbox rect, which is
    // then copied 1:1. Built on the first movie frame; if anything fails, movies keep the nearest blit.
    VkDescriptorSetLayout fmvSetLayout = VK_NULL_HANDLE;
    VkPipelineLayout fmvLayout = VK_NULL_HANDLE;
    VkPipeline fmvPipeline = VK_NULL_HANDLE;
    VkDescriptorPool fmvPool = VK_NULL_HANDLE;
    VkDescriptorSet fmvSet = VK_NULL_HANDLE;
    VkDescriptorSet fmvSharpenSet = VK_NULL_HANDLE; // step 3: fmvOut -> fmvSharp
    bool fmvSetStale = true; // scene or fmvOut was recreated since the set was written
    bool fmvFailed = false;
    bool fmvLogged = false; // last pass state logged: each movie start and end shows once
    VkImage fmvOut = VK_NULL_HANDLE;
    VkDeviceMemory fmvOutMemory = VK_NULL_HANDLE;
    VkImageView fmvOutView = VK_NULL_HANDLE;
    uint32_t fmvOutW = 0, fmvOutH = 0;
    VkImage fmvSharp = VK_NULL_HANDLE; // same size as fmvOut
    VkDeviceMemory fmvSharpMemory = VK_NULL_HANDLE;
    VkImageView fmvSharpView = VK_NULL_HANDLE;

    bool imgui = false;

    // Nova UI Judgment Ring dynamic radial shader pipeline (shares renderPass with ImGui_ImplVulkan).
    VkDescriptorSetLayout uiRingSetLayout = VK_NULL_HANDLE;
    VkPipelineLayout uiRingPipeLayout = VK_NULL_HANDLE;
    VkPipeline uiRingPipeline = VK_NULL_HANDLE;
    VkRenderPass uiRingRenderPass = VK_NULL_HANDLE;

    // PS2X_PRESENT_DUMP=<prefix>: at present number PS2X_PRESENT_DUMP_AT (default 600) write the swapchain
    // image as presented and the scene it was blitted from, to check colors on the presented pixels.
    std::string dumpPrefix;
    uint64_t dumpAt = 0, presentCount = 0;
    std::string dumpReq; // PS2X_PRESENT_DUMP_REQ: while this file exists, dump to the prefix it holds, then delete it
    VkBuffer dumpBuffer = VK_NULL_HANDLE;
    VkDeviceMemory dumpMemory = VK_NULL_HANDLE;

    // Smooth Motion (Etapa I.2): host-side GPU redraw between consecutive real frames.
    FramePacket olderPacket{};
    FramePacket newerPacket{};
    uint64_t olderDrawSeq = 0u;
    uint64_t newerDrawSeq = 0u;
    ps2host::SmoothMotionMatcher smoothMatcher{};
    ps2host::SmoothMotionMatcher::FitResult smoothFit{};
    bool smoothFitReady = false;
    bool pendingEvictBc7 = false;
    bool pendingEvictRgba = false;
    bool pendingGrow8kBc7 = false;
    bool pendingGrow8kRgba = false;
    std::unique_ptr<gshw::Raster> redrawRaster;
    uint32_t redrawScale = 0u;
    uint32_t redrawTexFilter = 0u;
    uint32_t redrawTexAniso = 1u;
    VkImage redrawScene = VK_NULL_HANDLE;
    VkDeviceMemory redrawSceneMemory = VK_NULL_HANDLE;
    VkImageView redrawSceneView = VK_NULL_HANDLE;
    uint32_t redrawSceneCapW = 0u, redrawSceneCapH = 0u;
    uint32_t redrawSceneW = 0u, redrawSceneH = 0u;
    bool redrawSceneInitialized = false;
    VkImage redrawDepthImg = VK_NULL_HANDLE;
    VkDeviceMemory redrawDepthMemory = VK_NULL_HANDLE;
    VkImageView redrawDepthView = VK_NULL_HANDLE;
    uint32_t redrawDepthCapW = 0u, redrawDepthCapH = 0u;
    bool redrawDepthValid = false;
    bool redrawDepthInitialized = false;
    uint32_t redrawDepthZpsm = 0u;
    VkDescriptorSetLayout redrawDepthSetLayout = VK_NULL_HANDLE;
    VkDescriptorPool redrawDepthPool = VK_NULL_HANDLE;
    VkDescriptorSet redrawDepthSet = VK_NULL_HANDLE;
    VkImageView redrawDepthBoundView = VK_NULL_HANDLE;
    VkPipelineLayout redrawDepthPipeLayout = VK_NULL_HANDLE;
    VkPipeline redrawDepthPipeline = VK_NULL_HANDLE;
    bool redrawDepthFailed = false;
    VkImageView lastFrameGraphView = VK_NULL_HANDLE;

    struct HostBuf
    {
        VkBuffer buf = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        void *mapped = nullptr;
        VkDeviceSize cap = 0u;
    };
    HostBuf redrawSpritesBuf{};
    HostBuf redrawTrisBuf{};
    HostBuf redrawEntriesBuf{};
    HostBuf redrawSlotsBuf{};
    HostBuf redrawDecodesBuf{};
    HostBuf redrawClutStageBuf{};
    HostBuf redrawDummyBuf{};
    HostBuf redrawColorCopyBuf{};
    // agy-vision --qa-dump staging buffer and per-frame readback plan (allocated only when --qa-dump is active).
    bool qaSwapchainTransferSrc = false;
    HostBuf qaStagingBuf{};
    struct QaCapturePlan
    {
        uint32_t frameIdx = 0u;
        OutputRect rect{};
        uint32_t postOutW = 0u;
        uint32_t postOutH = 0u;
        bool hasImGui = false;
        ps2vk::FrameGraphQaSnapshot snap{};

        VkDeviceSize finalOffset = 0u;
        VkFormat finalFormat = VK_FORMAT_UNDEFINED;
        uint32_t finalW = 0u;
        uint32_t finalH = 0u;

        VkDeviceSize sceneRawOffset = 0u;
        uint32_t sceneRawW = 0u;
        uint32_t sceneRawH = 0u;

        bool hasPreUi = false;
        VkDeviceSize preUiOffset = 0u;
        VkFormat preUiFormat = VK_FORMAT_R8G8B8A8_UNORM;
        uint32_t preUiW = 0u;
        uint32_t preUiH = 0u;

        bool hasUi = false;
        VkDeviceSize uiOffset = 0u;
        uint32_t uiW = 0u;
        uint32_t uiH = 0u;

        bool hasDepth = false;
        bool depthIsEye = false;
        VkDeviceSize depthOffset = 0u;
        uint32_t depthW = 0u;
        uint32_t depthH = 0u;
        float depthNear = 0.5f;
        float depthFar = 50.0f;
        bool depthReverseZ = false;

        bool hasAoRaw = false;
        VkDeviceSize aoRawOffset = 0u;
        uint32_t aoRawW = 0u;
        uint32_t aoRawH = 0u;

        bool hasNormalClass = false;
        VkDeviceSize normalClassOffset = 0u;
        uint32_t normalClassW = 0u;
        uint32_t normalClassH = 0u;
    };
    QaCapturePlan qaPlan{};
    std::vector<GSRedrawDraw> placedDraws;
    ps2gs::HdTexturePack hdPack;
    std::string hdPackDir;
    std::string hdGameId;
    std::unordered_map<uint64_t, uint32_t> hdUploadedCache;
    std::unordered_map<uint64_t, uint32_t> hdWsUploadedCache;
    std::vector<gshw::Run> redrawRuns;
    std::vector<gshw::Decode> redrawDecodes;
    std::vector<uint32_t> redrawEntriesCpu;
    std::vector<uint8_t> redrawSpritesCpu;
    std::vector<uint8_t> redrawTrisCpu;

    bool load(void *gipa)
    {
        vk.vkGetInstanceProcAddr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(gipa);
        if (!vk.vkGetInstanceProcAddr)
            return false;
#define PS2X_LOAD_I(fn)                                                                \
    vk.fn = reinterpret_cast<PFN_##fn>(vk.vkGetInstanceProcAddr(instance, #fn));       \
    if (!vk.fn)                                                                        \
        return false;
        PS2X_VK_INSTANCE_FNS(PS2X_LOAD_I)
#undef PS2X_LOAD_I
#define PS2X_LOAD_D(fn)                                                                \
    vk.fn = reinterpret_cast<PFN_##fn>(vk.vkGetDeviceProcAddr(device, #fn));           \
    if (!vk.fn)                                                                        \
        return false;
        PS2X_VK_DEVICE_FNS(PS2X_LOAD_D)
#undef PS2X_LOAD_D
        return true;
    }

    std::unique_lock<std::mutex> lockQueue()
    {
        return queueLock ? std::unique_lock<std::mutex>(*queueLock) : std::unique_lock<std::mutex>();
    }

    VkCommandBuffer activeCmd() const { return frames[curFrame].cmd; }

    void waitCurrentSlotFence()
    {
        PresenterFrameSlot &s = frames[curFrame];
        if (!s.inFlight)
            return;
        vk.vkWaitForFences(device, 1, &s.fence, VK_TRUE, UINT64_MAX);
        s.inFlight = false;
    }

    void waitAllFences()
    {
        VkFence pending[kPresenterFrames]{};
        uint32_t count = 0u;
        for (uint32_t i = 0u; i < kPresenterFrames; ++i)
        {
            if (frames[i].inFlight && frames[i].fence)
                pending[count++] = frames[i].fence;
        }
        if (count > 0u)
        {
            vk.vkWaitForFences(device, count, pending, VK_TRUE, UINT64_MAX);
            for (uint32_t i = 0u; i < kPresenterFrames; ++i)
                frames[i].inFlight = false;
        }
    }

    void destroySwapchainViews()
    {
        if (!framebuffers.empty() || !views.empty() || !renderDone.empty())
            waitAllFences();
        for (VkFramebuffer fb : framebuffers)
            if (fb)
                vk.vkDestroyFramebuffer(device, fb, nullptr);
        for (VkImageView v : views)
            if (v)
                vk.vkDestroyImageView(device, v, nullptr);
        for (VkSemaphore s : renderDone)
            if (s)
                vk.vkDestroySemaphore(device, s, nullptr);
        framebuffers.clear();
        views.clear();
        renderDone.clear();
        images.clear();
    }

    void destroyOverlayResources()
    {
        if (overlayFb || overlayImg)
            waitAllFences();
        if (overlayFb)
            vk.vkDestroyFramebuffer(device, overlayFb, nullptr);
        overlayFb = VK_NULL_HANDLE;
        destroyImage(overlayImg, overlayMemory, overlayView);
        overlayW = 0u;
        overlayH = 0u;
    }

    void destroyHdrPresentResources()
    {
        if (hdrPresentPipeline || hdrPresentPool || hdrPresentPass || hdrDummyImg || overlayImg)
            waitAllFences();
        destroyOverlayResources();
        destroyImage(hdrDummyImg, hdrDummyMemory, hdrDummyView);
        hdrDummyInitialized = false;
        if (hdrPresentPipeline)
            vk.vkDestroyPipeline(device, hdrPresentPipeline, nullptr);
        if (hdrPresentPool)
            vk.vkDestroyDescriptorPool(device, hdrPresentPool, nullptr);
        if (hdrPresentPipeLayout)
            vk.vkDestroyPipelineLayout(device, hdrPresentPipeLayout, nullptr);
        if (hdrPresentSetLayout)
            vk.vkDestroyDescriptorSetLayout(device, hdrPresentSetLayout, nullptr);
        if (hdrPresentSampler)
            vk.vkDestroySampler(device, hdrPresentSampler, nullptr);
        if (hdrPresentPass)
            vk.vkDestroyRenderPass(device, hdrPresentPass, nullptr);
        hdrPresentPipeline = VK_NULL_HANDLE;
        hdrPresentPool = VK_NULL_HANDLE;
        for (uint32_t i = 0u; i < kPresenterFrames; ++i)
            hdrPresentSets[i] = VK_NULL_HANDLE;
        hdrPresentPipeLayout = VK_NULL_HANDLE;
        hdrPresentSetLayout = VK_NULL_HANDLE;
        hdrPresentSampler = VK_NULL_HANDLE;
        hdrPresentPass = VK_NULL_HANDLE;
        hdrPresentPassFormat = VK_FORMAT_UNDEFINED;
    }

    void destroyUiRingResources()
    {
        if (uiRingPipeline)
            vk.vkDestroyPipeline(device, uiRingPipeline, nullptr);
        if (uiRingPipeLayout)
            vk.vkDestroyPipelineLayout(device, uiRingPipeLayout, nullptr);
        if (uiRingSetLayout)
            vk.vkDestroyDescriptorSetLayout(device, uiRingSetLayout, nullptr);
        uiRingPipeline = VK_NULL_HANDLE;
        uiRingPipeLayout = VK_NULL_HANDLE;
        uiRingSetLayout = VK_NULL_HANDLE;
        uiRingRenderPass = VK_NULL_HANDLE;
    }

    bool ensureUiRingPipeline()
    {
        if (!device || !renderPass)
            return false;
        if (uiRingPipeline && uiRingRenderPass == renderPass)
            return true;
        if (uiRingPipeline)
        {
            vk.vkDestroyPipeline(device, uiRingPipeline, nullptr);
            uiRingPipeline = VK_NULL_HANDLE;
        }
        if (!uiRingSetLayout)
        {
            const VkDescriptorSetLayoutBinding b{0u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
            VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
            li.bindingCount = 1u;
            li.pBindings = &b;
            if (vk.vkCreateDescriptorSetLayout(device, &li, nullptr, &uiRingSetLayout) != VK_SUCCESS)
                return false;
        }
        if (!uiRingPipeLayout)
        {
            const VkDescriptorSetLayout setLayouts[2] = {uiRingSetLayout, uiRingSetLayout};
            const VkPushConstantRange range{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0u, sizeof(UiRingPush)};
            VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
            pli.setLayoutCount = 2u;
            pli.pSetLayouts = setLayouts;
            pli.pushConstantRangeCount = 1u;
            pli.pPushConstantRanges = &range;
            if (vk.vkCreatePipelineLayout(device, &pli, nullptr, &uiRingPipeLayout) != VK_SUCCESS)
                return false;
        }

        VkShaderModuleCreateInfo vmi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        vmi.codeSize = sizeof(ps2vk_shaders::kUiRingRadialVertSpv);
        vmi.pCode = ps2vk_shaders::kUiRingRadialVertSpv;
        VkShaderModuleCreateInfo fmi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        fmi.codeSize = sizeof(ps2vk_shaders::kUiRingRadialFragSpv);
        fmi.pCode = ps2vk_shaders::kUiRingRadialFragSpv;
        VkShaderModule vertMod = VK_NULL_HANDLE, fragMod = VK_NULL_HANDLE;
        if (vk.vkCreateShaderModule(device, &vmi, nullptr, &vertMod) != VK_SUCCESS ||
            vk.vkCreateShaderModule(device, &fmi, nullptr, &fragMod) != VK_SUCCESS)
        {
            if (vertMod) vk.vkDestroyShaderModule(device, vertMod, nullptr);
            if (fragMod) vk.vkDestroyShaderModule(device, fragMod, nullptr);
            return false;
        }

        VkPipelineShaderStageCreateInfo stages[2]{};
        stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        stages[0].module = vertMod;
        stages[0].pName = "main";
        stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        stages[1].module = fragMod;
        stages[1].pName = "main";

        VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
        ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
        vp.viewportCount = 1u;
        vp.scissorCount = 1u;
        VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode = VK_CULL_MODE_NONE;
        rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rs.lineWidth = 1.0f;
        VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineColorBlendAttachmentState cbAtt{};
        cbAtt.blendEnable = VK_TRUE;
        cbAtt.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
        cbAtt.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        cbAtt.colorBlendOp = VK_BLEND_OP_ADD;
        cbAtt.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        cbAtt.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        cbAtt.alphaBlendOp = VK_BLEND_OP_ADD;
        cbAtt.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                               VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
        cb.attachmentCount = 1u;
        cb.pAttachments = &cbAtt;
        const VkDynamicState dynStates[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dyn{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
        dyn.dynamicStateCount = 2u;
        dyn.pDynamicStates = dynStates;

        VkGraphicsPipelineCreateInfo gi{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        gi.stageCount = 2u;
        gi.pStages = stages;
        gi.pVertexInputState = &vi;
        gi.pInputAssemblyState = &ia;
        gi.pViewportState = &vp;
        gi.pRasterizationState = &rs;
        gi.pMultisampleState = &ms;
        gi.pColorBlendState = &cb;
        gi.pDynamicState = &dyn;
        gi.layout = uiRingPipeLayout;
        gi.renderPass = renderPass;
        gi.subpass = 0u;
        const VkResult res = vk.vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1u, &gi, nullptr, &uiRingPipeline);
        vk.vkDestroyShaderModule(device, vertMod, nullptr);
        vk.vkDestroyShaderModule(device, fragMod, nullptr);
        if (res != VK_SUCCESS)
            return false;
        uiRingRenderPass = renderPass;
        return true;
    }

    void drawUiRing(const ps2gameui::JudgmentRingShaderParams &params,
                    const float clipRect[4],
                    float displayW,
                    float displayH)
    {
        const VkCommandBuffer cmd = activeCmd();
        if (!cmd || displayW <= 1.0f || displayH <= 1.0f || params.radius <= 1.0f)
            return;
        auto dialSet = reinterpret_cast<VkDescriptorSet>(static_cast<uintptr_t>(params.dialTexId));
        auto hubSet = reinterpret_cast<VkDescriptorSet>(static_cast<uintptr_t>(params.hubTexId));
        if (dialSet == VK_NULL_HANDLE || hubSet == VK_NULL_HANDLE)
            return;
        if (!uiRingPipeline || uiRingRenderPass != renderPass)
            return;

        const float half = params.radius * 1.18f;
        const float minX = params.cx - half;
        const float minY = params.cy - half;
        const float maxX = params.cx + half;
        const float maxY = params.cy + half;

        const float maxClipW = (extent.width > 0u) ? std::min(displayW, static_cast<float>(extent.width)) : displayW;
        const float maxClipH = (extent.height > 0u) ? std::min(displayH, static_cast<float>(extent.height)) : displayH;
        const float sx0 = std::clamp(clipRect[0], 0.0f, maxClipW);
        const float sy0 = std::clamp(clipRect[1], 0.0f, maxClipH);
        const float sx1 = std::clamp(clipRect[2], 0.0f, maxClipW);
        const float sy1 = std::clamp(clipRect[3], 0.0f, maxClipH);
        if (sx1 <= sx0 || sy1 <= sy0)
            return;

        const VkViewport vp{0.0f, 0.0f, displayW, displayH, 0.0f, 1.0f};
        const VkRect2D sc{
            {static_cast<int32_t>(sx0), static_cast<int32_t>(sy0)},
            {static_cast<uint32_t>(sx1 - sx0), static_cast<uint32_t>(sy1 - sy0)},
        };
        vk.vkCmdSetViewport(cmd, 0u, 1u, &vp);
        vk.vkCmdSetScissor(cmd, 0u, 1u, &sc);
        vk.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, uiRingPipeline);
        const VkDescriptorSet sets[2] = {dialSet, hubSet};
        vk.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, uiRingPipeLayout, 0u, 2u, sets, 0u, nullptr);

        UiRingPush push{};
        push.rectNdc[0] = (minX / displayW) * 2.0f - 1.0f;
        push.rectNdc[1] = (minY / displayH) * 2.0f - 1.0f;
        push.rectNdc[2] = (maxX / displayW) * 2.0f - 1.0f;
        push.rectNdc[3] = (maxY / displayH) * 2.0f - 1.0f;
        push.centerRad[0] = params.cx;
        push.centerRad[1] = params.cy;
        push.centerRad[2] = params.radius;
        push.centerRad[3] = params.pitchDeg;
        push.anim[0] = params.pointerDeg;
        push.anim[1] = params.trailDeg;
        push.anim[2] = params.timeSec;
        push.anim[3] = params.rotRad;
        push.flagsMisc[0] = params.flags;
        push.flagsMisc[1] = std::min<uint32_t>(params.numZones, 10u);
        for (int i = 0; i < 4; ++i)
        {
            push.zones0[i] = params.packedZones[static_cast<size_t>(i)];
            push.zones1[i] = params.packedZones[static_cast<size_t>(i + 4)];
        }
        push.zones2[0] = params.packedZones[8];
        push.zones2[1] = params.packedZones[9];
        vk.vkCmdPushConstants(cmd, uiRingPipeLayout,
                              VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                              0u, sizeof(push), &push);
        vk.vkCmdDraw(cmd, 6u, 1u, 0u, 0u);
    }

    void selectSwapchainFormat()
    {
        if (surfaceFormats.empty())
            return;

        VkSurfaceFormatKHR sdrFmt = surfaceFormats[0];
        for (const VkSurfaceFormatKHR &f : surfaceFormats)
        {
            if ((f.format == VK_FORMAT_B8G8R8A8_UNORM || f.format == VK_FORMAT_R8G8B8A8_UNORM) &&
                f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR)
            {
                sdrFmt = f;
                break;
            }
        }

        const VkSurfaceFormatKHR *scRgbFmt = nullptr;
        const VkSurfaceFormatKHR *hdr10Fmt = nullptr;
        for (const VkSurfaceFormatKHR &f : surfaceFormats)
        {
            if (!scRgbFmt && f.format == VK_FORMAT_R16G16B16A16_SFLOAT &&
                f.colorSpace == VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT)
                scRgbFmt = &f;
            if (!hdr10Fmt && f.format == VK_FORMAT_A2B10G10R10_UNORM_PACK32 &&
                f.colorSpace == VK_COLOR_SPACE_HDR10_ST2084_EXT)
                hdr10Fmt = &f;
        }

        bool hdrEnabled = false;
        float whiteLevel = 1.0f;
        float headroom = 1.0f;
        if (window)
        {
            const SDL_PropertiesID props = SDL_GetWindowProperties(window);
            hdrEnabled = SDL_GetBooleanProperty(props, SDL_PROP_WINDOW_HDR_ENABLED_BOOLEAN, false);
            whiteLevel = std::max(1.0f, SDL_GetFloatProperty(props, SDL_PROP_WINDOW_SDR_WHITE_LEVEL_FLOAT, 1.0f));
            headroom = std::max(1.0f, SDL_GetFloatProperty(props, SDL_PROP_WINDOW_HDR_HEADROOM_FLOAT, 1.0f));
        }

        ps2post::hdrDisplayCapable.store(hdrEnabled, std::memory_order_relaxed);
        ps2post::hdrScRgbSupported.store(scRgbFmt != nullptr, std::memory_order_relaxed);
        ps2post::hdrHdr10Supported.store(hdr10Fmt != nullptr, std::memory_order_relaxed);
        ps2post::hdrSdrWhiteNits.store(whiteLevel * 80.0f, std::memory_order_relaxed);
        ps2post::hdrDisplayPeakNits.store(whiteLevel * headroom * 80.0f, std::memory_order_relaxed);

        const auto mode = static_cast<ps2post::HdrMode>(ps2post::hdrMode.load(std::memory_order_relaxed));
        const bool forced = ps2post::hdrForce.load(std::memory_order_relaxed);
        const bool allowHdr = (hdrEnabled || forced) && mode != ps2post::HdrMode::Off;

        VkSurfaceFormatKHR chosen = sdrFmt;
        int chosenType = 0;
        if (allowHdr)
        {
            if (mode == ps2post::HdrMode::Hdr10)
            {
                if (hdr10Fmt)
                {
                    chosen = *hdr10Fmt;
                    chosenType = 2;
                }
            }
            else if (mode == ps2post::HdrMode::ScRgb)
            {
                if (scRgbFmt)
                {
                    chosen = *scRgbFmt;
                    chosenType = 1;
                }
            }
            else // Auto: scRGB by default on desktop compositors, HDR10 when scRGB isn't exposed (e.g. gamescope)
            {
                if (scRgbFmt)
                {
                    chosen = *scRgbFmt;
                    chosenType = 1;
                }
                else if (hdr10Fmt)
                {
                    chosen = *hdr10Fmt;
                    chosenType = 2;
                }
            }
        }

        format = chosen;
        activeHdrFormat = chosenType;
        ps2post::hdrActive.store(activeHdrFormat != 0, std::memory_order_relaxed);
        ps2post::hdrActiveFormat.store(activeHdrFormat, std::memory_order_relaxed);
        hdrSwapchainEpochObserved = ps2post::hdrSwapchainEpoch.load(std::memory_order_acquire);
    }

    bool ensureRenderPasses()
    {
        const bool wantOverlayRp = (activeHdrFormat != 0);
        if (!wantOverlayRp && hdrPresentPass)
            destroyHdrPresentResources();
        if (!renderPass || renderPassIsOverlay != wantOverlayRp ||
            (!wantOverlayRp && hdrPresentPassFormat != format.format))
        {
            if (renderPass)
            {
                if (uiRingPipeline)
                {
                    vk.vkDestroyPipeline(device, uiRingPipeline, nullptr);
                    uiRingPipeline = VK_NULL_HANDLE;
                }
                uiRingRenderPass = VK_NULL_HANDLE;
                vk.vkDestroyRenderPass(device, renderPass, nullptr);
                renderPass = VK_NULL_HANDLE;
            }

            VkAttachmentDescription att{};
            att.format = wantOverlayRp ? VK_FORMAT_R8G8B8A8_UNORM : format.format;
            att.samples = VK_SAMPLE_COUNT_1_BIT;
            att.loadOp = wantOverlayRp ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
            att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            att.initialLayout = wantOverlayRp ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            att.finalLayout = wantOverlayRp ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;

            VkAttachmentReference ref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
            VkSubpassDescription sub{};
            sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
            sub.colorAttachmentCount = 1;
            sub.pColorAttachments = &ref;

            VkSubpassDependency deps[2]{};
            deps[0].srcSubpass = VK_SUBPASS_EXTERNAL;
            deps[0].dstSubpass = 0;
            deps[0].srcStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
            deps[0].dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
            deps[0].srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
            deps[0].dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
            deps[0].dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;

            deps[1].srcSubpass = 0;
            deps[1].dstSubpass = VK_SUBPASS_EXTERNAL;
            deps[1].srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
            deps[1].dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
            deps[1].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
            deps[1].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            deps[1].dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;

            VkRenderPassCreateInfo rp{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
            rp.attachmentCount = 1;
            rp.pAttachments = &att;
            rp.subpassCount = 1;
            rp.pSubpasses = &sub;
            if (wantOverlayRp)
            {
                rp.dependencyCount = 2;
                rp.pDependencies = deps;
            }
            if (vk.vkCreateRenderPass(device, &rp, nullptr, &renderPass) != VK_SUCCESS)
                return false;
            renderPassIsOverlay = wantOverlayRp;
            if (!wantOverlayRp)
                hdrPresentPassFormat = format.format;
        }

        if (wantOverlayRp)
        {
            if (!hdrPresentPass || hdrPresentPassFormat != format.format)
            {
                if (hdrPresentPipeline)
                {
                    vk.vkDestroyPipeline(device, hdrPresentPipeline, nullptr);
                    hdrPresentPipeline = VK_NULL_HANDLE;
                }
                if (hdrPresentPass)
                {
                    vk.vkDestroyRenderPass(device, hdrPresentPass, nullptr);
                    hdrPresentPass = VK_NULL_HANDLE;
                }
                VkAttachmentDescription att{};
                att.format = format.format;
                att.samples = VK_SAMPLE_COUNT_1_BIT;
                att.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
                att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
                att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
                att.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                att.finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
                VkAttachmentReference ref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
                VkSubpassDescription sub{};
                sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
                sub.colorAttachmentCount = 1;
                sub.pColorAttachments = &ref;
                VkRenderPassCreateInfo rp{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
                rp.attachmentCount = 1;
                rp.pAttachments = &att;
                rp.subpassCount = 1;
                rp.pSubpasses = &sub;
                if (vk.vkCreateRenderPass(device, &rp, nullptr, &hdrPresentPass) != VK_SUCCESS)
                    return false;
                hdrPresentPassFormat = format.format;
            }
        }

        if (imgui && imguiRenderPass != renderPass)
        {
            ImGui_ImplVulkan_PipelineInfo pi{};
            pi.RenderPass = renderPass;
            pi.Subpass = 0;
            pi.MSAASamples = VK_SAMPLE_COUNT_1_BIT;
            ImGui_ImplVulkan_CreateMainPipeline(&pi);
            imguiRenderPass = renderPass;
        }
        // Pre-compile Judgment Ring pipeline outside any active render pass (startup, resize, HDR toggle).
        (void)ensureUiRingPipeline();
        return true;
    }

    bool ensureHdrPresentPipeline()
    {
        if (!hdrPresentPass)
            return false;
        if (!hdrPresentSampler)
        {
            VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
            sci.magFilter = VK_FILTER_LINEAR;
            sci.minFilter = VK_FILTER_LINEAR;
            sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
            sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            if (vk.vkCreateSampler(device, &sci, nullptr, &hdrPresentSampler) != VK_SUCCESS)
                return false;
        }
        if (!hdrDummyImg)
        {
            if (!createImage(1u, 1u, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                             hdrDummyImg, hdrDummyMemory, hdrDummyView))
                return false;
            hdrDummyInitialized = false;
        }
        if (!hdrPresentSetLayout)
        {
            const VkDescriptorSetLayoutBinding bindings[2] = {
                {0u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
                {1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            };
            VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
            li.bindingCount = 2u;
            li.pBindings = bindings;
            if (vk.vkCreateDescriptorSetLayout(device, &li, nullptr, &hdrPresentSetLayout) != VK_SUCCESS)
                return false;
        }
        if (!hdrPresentPipeLayout)
        {
            const VkPushConstantRange range{VK_SHADER_STAGE_FRAGMENT_BIT, 0u, sizeof(HdrPresentPush)};
            VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
            pli.setLayoutCount = 1u;
            pli.pSetLayouts = &hdrPresentSetLayout;
            pli.pushConstantRangeCount = 1u;
            pli.pPushConstantRanges = &range;
            if (vk.vkCreatePipelineLayout(device, &pli, nullptr, &hdrPresentPipeLayout) != VK_SUCCESS)
                return false;
        }
        if (!hdrPresentPool)
        {
            const VkDescriptorPoolSize poolSize{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 2u * kPresenterFrames};
            VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
            dpi.maxSets = kPresenterFrames;
            dpi.poolSizeCount = 1u;
            dpi.pPoolSizes = &poolSize;
            if (vk.vkCreateDescriptorPool(device, &dpi, nullptr, &hdrPresentPool) != VK_SUCCESS)
                return false;
            VkDescriptorSetLayout layouts[kPresenterFrames];
            for (uint32_t i = 0u; i < kPresenterFrames; ++i)
                layouts[i] = hdrPresentSetLayout;
            VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
            ai.descriptorPool = hdrPresentPool;
            ai.descriptorSetCount = kPresenterFrames;
            ai.pSetLayouts = layouts;
            if (vk.vkAllocateDescriptorSets(device, &ai, hdrPresentSets) != VK_SUCCESS)
                return false;
        }
        if (hdrPresentPipeline)
            return true;

        VkShaderModuleCreateInfo vmi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        vmi.codeSize = sizeof(ps2vk_shaders::kHdrPresentVertSpv);
        vmi.pCode = ps2vk_shaders::kHdrPresentVertSpv;
        VkShaderModuleCreateInfo fmi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        fmi.codeSize = sizeof(ps2vk_shaders::kHdrPresentFragSpv);
        fmi.pCode = ps2vk_shaders::kHdrPresentFragSpv;
        VkShaderModule vertMod = VK_NULL_HANDLE, fragMod = VK_NULL_HANDLE;
        if (vk.vkCreateShaderModule(device, &vmi, nullptr, &vertMod) != VK_SUCCESS ||
            vk.vkCreateShaderModule(device, &fmi, nullptr, &fragMod) != VK_SUCCESS)
        {
            if (vertMod) vk.vkDestroyShaderModule(device, vertMod, nullptr);
            if (fragMod) vk.vkDestroyShaderModule(device, fragMod, nullptr);
            return false;
        }

        VkPipelineShaderStageCreateInfo stages[2]{};
        stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        stages[0].module = vertMod;
        stages[0].pName = "main";
        stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        stages[1].module = fragMod;
        stages[1].pName = "main";

        VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
        ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
        vp.viewportCount = 1u;
        vp.scissorCount = 1u;
        VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode = VK_CULL_MODE_NONE;
        rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rs.lineWidth = 1.0f;
        VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineColorBlendAttachmentState cbAtt{};
        cbAtt.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                               VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
        cb.attachmentCount = 1u;
        cb.pAttachments = &cbAtt;
        const VkDynamicState dynStates[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dyn{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
        dyn.dynamicStateCount = 2u;
        dyn.pDynamicStates = dynStates;

        VkGraphicsPipelineCreateInfo gi{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        gi.stageCount = 2u;
        gi.pStages = stages;
        gi.pVertexInputState = &vi;
        gi.pInputAssemblyState = &ia;
        gi.pViewportState = &vp;
        gi.pRasterizationState = &rs;
        gi.pMultisampleState = &ms;
        gi.pColorBlendState = &cb;
        gi.pDynamicState = &dyn;
        gi.layout = hdrPresentPipeLayout;
        gi.renderPass = hdrPresentPass;
        gi.subpass = 0u;
        const VkResult res = vk.vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1u, &gi, nullptr, &hdrPresentPipeline);
        vk.vkDestroyShaderModule(device, vertMod, nullptr);
        vk.vkDestroyShaderModule(device, fragMod, nullptr);
        return res == VK_SUCCESS;
    }

    bool ensureOverlayTarget(uint32_t w, uint32_t h)
    {
        if (overlayImg && overlayFb && overlayW == w && overlayH == h)
            return true;
        destroyOverlayResources();
        if (!createImage(w, h, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                         overlayImg, overlayMemory, overlayView))
            return false;
        VkFramebufferCreateInfo fi{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
        fi.renderPass = renderPass;
        fi.attachmentCount = 1u;
        fi.pAttachments = &overlayView;
        fi.width = w;
        fi.height = h;
        fi.layers = 1u;
        if (vk.vkCreateFramebuffer(device, &fi, nullptr, &overlayFb) != VK_SUCCESS)
        {
            destroyOverlayResources();
            return false;
        }
        overlayW = w;
        overlayH = h;
        return true;
    }

    // False when the window has no area (minimized): nothing to present until it comes back.
    bool createSwapchain()
    {
        VkSurfaceCapabilitiesKHR caps{};
        if (vk.vkGetPhysicalDeviceSurfaceCapabilitiesKHR(physicalDevice, surface, &caps) != VK_SUCCESS)
            return false;
        int pw = 0, ph = 0;
        SDL_GetWindowSizeInPixels(window, &pw, &ph);
        VkExtent2D want = caps.currentExtent;
        if (want.width == UINT32_MAX)
        {
            want.width = std::clamp<uint32_t>(static_cast<uint32_t>(std::max(pw, 0)), caps.minImageExtent.width, caps.maxImageExtent.width);
            want.height = std::clamp<uint32_t>(static_cast<uint32_t>(std::max(ph, 0)), caps.minImageExtent.height, caps.maxImageExtent.height);
        }
        if (want.width == 0 || want.height == 0)
            return false;
        ps2post::hostWindowAspect.store(static_cast<float>(want.width) / static_cast<float>(want.height),
                                        std::memory_order_relaxed);

        waitAllFences();
        {
            auto lock = lockQueue();
            vk.vkQueueWaitIdle(queue); // old renderDone semaphores may still be waited on by a present
        }
        const VkFormat prevFmt = format.format;
        const VkColorSpaceKHR prevCs = format.colorSpace;
        selectSwapchainFormat();
        if (!ensureRenderPasses())
            return false;
        destroySwapchainViews();
        if (activeHdrFormat == 0 || overlayW != want.width || overlayH != want.height)
            destroyOverlayResources();

        uint32_t imageCount = std::max(caps.minImageCount, presentMode == VK_PRESENT_MODE_MAILBOX_KHR ? 3u : 2u);
        if (caps.maxImageCount != 0)
            imageCount = std::min(imageCount, caps.maxImageCount);

        VkCompositeAlphaFlagBitsKHR alpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
        if (!(caps.supportedCompositeAlpha & alpha))
            alpha = static_cast<VkCompositeAlphaFlagBitsKHR>(caps.supportedCompositeAlpha & (~caps.supportedCompositeAlpha + 1u));
        ps2post::swapchainOpaqueAlpha.store(alpha == VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR, std::memory_order_relaxed);

        const bool wantTransferSrc = (dumpAt != 0u) || ps2qa::isEnabled();
        qaSwapchainTransferSrc = (caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) != 0u;
        if (dumpAt && !qaSwapchainTransferSrc)
        {
            std::fprintf(stderr, "[host] present dump disabled: swapchain cannot be a transfer source\n");
            dumpAt = 0;
        }
        if (ps2qa::isEnabled() && !qaSwapchainTransferSrc)
        {
            ps2qa::fail("Vulkan swapchain does not support VK_IMAGE_USAGE_TRANSFER_SRC_BIT");
        }
        VkSwapchainCreateInfoKHR ci{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
        ci.surface = surface;
        ci.minImageCount = imageCount;
        ci.imageFormat = format.format;
        ci.imageColorSpace = format.colorSpace;
        ci.imageExtent = want;
        ci.imageArrayLayers = 1;
        ci.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                        (activeHdrFormat == 0 ? VK_IMAGE_USAGE_TRANSFER_DST_BIT : 0u) |
                        ((wantTransferSrc && qaSwapchainTransferSrc) ? VK_IMAGE_USAGE_TRANSFER_SRC_BIT : 0u);
        ci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ci.preTransform = caps.currentTransform;
        ci.compositeAlpha = alpha;
        ci.presentMode = presentMode;
        ci.clipped = VK_TRUE;
        ci.oldSwapchain = swapchain;
        VkSwapchainKHR created = VK_NULL_HANDLE;
        VkResult r = vk.vkCreateSwapchainKHR(device, &ci, nullptr, &created);
        if (swapchain)
            vk.vkDestroySwapchainKHR(device, swapchain, nullptr);
        swapchain = created;
        if (r != VK_SUCCESS)
        {
            std::fprintf(stderr, "[host] vkCreateSwapchainKHR failed (%d)\n", static_cast<int>(r));
            swapchain = VK_NULL_HANDLE;
            return false;
        }
        extent = want;
        if (format.format != prevFmt || format.colorSpace != prevCs)
        {
            std::fprintf(stderr, "[host] Vulkan swapchain updated format=%d colorspace=%d hdr=%d (paper=%.0f peak=%.0f)\n",
                         static_cast<int>(format.format), static_cast<int>(format.colorSpace), activeHdrFormat,
                         ps2post::effectiveHdrPaperNits(), ps2post::effectiveHdrPeakNits());
        }

        uint32_t count = 0;
        auto rollbackSwapchain = [&]() {
            destroySwapchainViews();
            if (swapchain)
            {
                vk.vkDestroySwapchainKHR(device, swapchain, nullptr);
                swapchain = VK_NULL_HANDLE;
            }
            return false;
        };
        if (vk.vkGetSwapchainImagesKHR(device, swapchain, &count, nullptr) != VK_SUCCESS || count == 0u)
            return rollbackSwapchain();
        images.resize(count);
        if (vk.vkGetSwapchainImagesKHR(device, swapchain, &count, images.data()) != VK_SUCCESS || count == 0u)
            return rollbackSwapchain();
        images.resize(count);
        views.assign(count, VK_NULL_HANDLE);
        framebuffers.assign(count, VK_NULL_HANDLE);
        renderDone.assign(count, VK_NULL_HANDLE);
        const VkRenderPass targetPass = (activeHdrFormat != 0) ? hdrPresentPass : renderPass;
        for (uint32_t i = 0; i < count; ++i)
        {
            VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
            vi.image = images[i];
            vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
            vi.format = format.format;
            vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            if (vk.vkCreateImageView(device, &vi, nullptr, &views[i]) != VK_SUCCESS)
                return rollbackSwapchain();
            VkFramebufferCreateInfo fi{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
            fi.renderPass = targetPass;
            fi.attachmentCount = 1;
            fi.pAttachments = &views[i];
            fi.width = extent.width;
            fi.height = extent.height;
            fi.layers = 1;
            if (vk.vkCreateFramebuffer(device, &fi, nullptr, &framebuffers[i]) != VK_SUCCESS)
                return rollbackSwapchain();
            VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
            if (vk.vkCreateSemaphore(device, &si, nullptr, &renderDone[i]) != VK_SUCCESS)
                return rollbackSwapchain();
        }
        return true;
    }

    // RGBA8 device-local image and its view (storage: the FMV pass reads the scene and writes fmvOut).
    bool createImage(uint32_t w, uint32_t h, VkImageUsageFlags usage, VkImage &image, VkDeviceMemory &memory,
                     VkImageView &view, VkFormat fmt = VK_FORMAT_R8G8B8A8_UNORM)
    {
        image = VK_NULL_HANDLE;
        memory = VK_NULL_HANDLE;
        view = VK_NULL_HANDLE;
        VkImageCreateInfo ii{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ii.imageType = VK_IMAGE_TYPE_2D;
        ii.format = fmt;
        ii.extent = {w, h, 1};
        ii.mipLevels = 1;
        ii.arrayLayers = 1;
        ii.samples = VK_SAMPLE_COUNT_1_BIT;
        ii.tiling = VK_IMAGE_TILING_OPTIMAL;
        ii.usage = usage;
        ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        if (vk.vkCreateImage(device, &ii, nullptr, &image) != VK_SUCCESS)
        {
            destroyImage(image, memory, view);
            return false;
        }
        VkMemoryRequirements req{};
        vk.vkGetImageMemoryRequirements(device, image, &req);
        VkPhysicalDeviceMemoryProperties props{};
        vk.vkGetPhysicalDeviceMemoryProperties(physicalDevice, &props);
        uint32_t type = UINT32_MAX;
        for (uint32_t i = 0; i < props.memoryTypeCount && type == UINT32_MAX; ++i)
            if ((req.memoryTypeBits & (1u << i)) && (props.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
                type = i;
        for (uint32_t i = 0; i < props.memoryTypeCount && type == UINT32_MAX; ++i)
            if (req.memoryTypeBits & (1u << i))
                type = i;
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = type;
        if (type == UINT32_MAX || vk.vkAllocateMemory(device, &ai, nullptr, &memory) != VK_SUCCESS ||
            vk.vkBindImageMemory(device, image, memory, 0) != VK_SUCCESS)
        {
            destroyImage(image, memory, view);
            return false;
        }
        VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.image = image;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = fmt;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        if (vk.vkCreateImageView(device, &vi, nullptr, &view) != VK_SUCCESS)
        {
            destroyImage(image, memory, view);
            return false;
        }
        return true;
    }

    void destroyImage(VkImage &image, VkDeviceMemory &memory, VkImageView &view)
    {
        if (view)
            vk.vkDestroyImageView(device, view, nullptr);
        if (image)
            vk.vkDestroyImage(device, image, nullptr);
        if (memory)
            vk.vkFreeMemory(device, memory, nullptr);
        image = VK_NULL_HANDLE;
        memory = VK_NULL_HANDLE;
        view = VK_NULL_HANDLE;
    }

    bool ensureScene(uint32_t w, uint32_t h, bool needStorage)
    {
        if (scene && w <= sceneCapW && h <= sceneCapH && sceneHasStorage == needStorage)
            return true;
        waitAllFences();
        destroyImage(scene, sceneMemory, sceneView);
        frameGraph.notifyInputRecreated();
        fmvSetStale = true;
        // Sized by the frames the GS hands over (render scale S: (w*S)x(h*S)); grows, never shrinks.
        sceneCapW = std::max(w, sceneCapW);
        sceneCapH = std::max(h, sceneCapH);
        sceneInitialized = false;
        sceneHasStorage = needStorage;
        VkImageUsageFlags usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                  VK_IMAGE_USAGE_SAMPLED_BIT;
        if (needStorage)
            usage |= VK_IMAGE_USAGE_STORAGE_BIT;
        if (createImage(sceneCapW, sceneCapH, usage, scene, sceneMemory, sceneView))
            return true;
        destroyImage(scene, sceneMemory, sceneView); // half-built: next call starts over
        sceneHasStorage = false;
        return false;
    }

    bool ensureUi(uint32_t w, uint32_t h)
    {
        if (uiImg && w == uiCapW && h == uiCapH)
            return true;
        waitAllFences();
        destroyImage(uiImg, uiMemory, uiView);
        frameGraph.notifyInputRecreated();
        uiCapW = w;
        uiCapH = h;
        uiInitialized = false;
        if (createImage(uiCapW, uiCapH,
                        VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                            (ps2qa::isEnabled() ? VK_IMAGE_USAGE_TRANSFER_SRC_BIT : 0u),
                        uiImg, uiMemory, uiView))
            return true;
        destroyImage(uiImg, uiMemory, uiView);
        uiCapW = 0;
        uiCapH = 0;
        return false;
    }

    bool ensureSceneDepth(uint32_t w, uint32_t h)
    {
        if (sceneDepthImg && w <= sceneDepthCapW && h <= sceneDepthCapH)
            return true;
        waitAllFences();
        destroyImage(sceneDepthImg, sceneDepthMemory, sceneDepthView);
        frameGraph.notifyInputRecreated();
        sceneDepthCapW = std::max(w, sceneDepthCapW);
        sceneDepthCapH = std::max(h, sceneDepthCapH);
        sceneDepthInitialized = false;
        if (createImage(sceneDepthCapW, sceneDepthCapH,
                        VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                            (ps2qa::isEnabled() ? VK_IMAGE_USAGE_TRANSFER_SRC_BIT : 0u),
                        sceneDepthImg, sceneDepthMemory, sceneDepthView, VK_FORMAT_R32_SFLOAT))
            return true;
        destroyImage(sceneDepthImg, sceneDepthMemory, sceneDepthView);
        sceneDepthCapW = 0;
        sceneDepthCapH = 0;
        return false;
    }

    // Pipeline, set layout, pool and set of fmv_scale.comp, built once; on error never retried (nearest blit).
    bool ensureFmvPipeline()
    {
        if (fmvSet)
            return true;
        if (fmvFailed)
            return false;
        fmvFailed = true;
        VkDescriptorSetLayoutBinding b[2]{};
        for (uint32_t i = 0; i < 2; ++i)
        {
            b[i].binding = i;
            b[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            b[i].descriptorCount = 1;
            b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        li.bindingCount = 2;
        li.pBindings = b;
        if (vk.vkCreateDescriptorSetLayout(device, &li, nullptr, &fmvSetLayout) != VK_SUCCESS)
            return false;
        const VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(FmvParams)};
        VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pli.setLayoutCount = 1;
        pli.pSetLayouts = &fmvSetLayout;
        pli.pushConstantRangeCount = 1;
        pli.pPushConstantRanges = &range;
        if (vk.vkCreatePipelineLayout(device, &pli, nullptr, &fmvLayout) != VK_SUCCESS)
            return false;
        VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        mi.codeSize = sizeof(ps2vk_shaders::kFmvScaleSpv);
        mi.pCode = ps2vk_shaders::kFmvScaleSpv;
        VkShaderModule module = VK_NULL_HANDLE;
        if (vk.vkCreateShaderModule(device, &mi, nullptr, &module) != VK_SUCCESS)
            return false;
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        ci.stage.module = module;
        ci.stage.pName = "main";
        ci.layout = fmvLayout;
        const VkResult res = vk.vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &ci, nullptr, &fmvPipeline);
        vk.vkDestroyShaderModule(device, module, nullptr);
        if (res != VK_SUCCESS)
        {
            fmvPipeline = VK_NULL_HANDLE;
            return false;
        }
        const VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 4};
        VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpi.maxSets = 2;
        dpi.poolSizeCount = 1;
        dpi.pPoolSizes = &size;
        if (vk.vkCreateDescriptorPool(device, &dpi, nullptr, &fmvPool) != VK_SUCCESS)
            return false;
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = fmvPool;
        const VkDescriptorSetLayout layouts[2] = {fmvSetLayout, fmvSetLayout};
        ai.descriptorSetCount = 2;
        ai.pSetLayouts = layouts;
        VkDescriptorSet sets[2]{};
        if (vk.vkAllocateDescriptorSets(device, &ai, sets) != VK_SUCCESS)
            return false;
        fmvSet = sets[0];
        fmvSharpenSet = sets[1];
        fmvFailed = false;
        return true;
    }

    // fmvOut sized to the letterbox rect, and the set pointing at the current scene and fmvOut.
    // Called before the command buffer uses either, and after waitFence: nothing in flight reads the old ones.
    bool ensureFmvTarget(uint32_t w, uint32_t h, bool sharpen)
    {
        if (fmvOut && (w != fmvOutW || h != fmvOutH))
        {
            waitAllFences();
            destroyImage(fmvOut, fmvOutMemory, fmvOutView);
            destroyImage(fmvSharp, fmvSharpMemory, fmvSharpView);
            frameGraph.notifyInputRecreated();
        }
        const VkImageUsageFlags usage =
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        if (!fmvOut)
        {
            fmvSetStale = true;
            if (!createImage(w, h, usage, fmvOut, fmvOutMemory, fmvOutView))
                return false;
            fmvOutW = w;
            fmvOutH = h;
            frameGraph.notifyInputRecreated();
        }
        // fmvSharp (step 3) only exists while sharpening is on: ~25 MB at 4K otherwise.
        if (sharpen && !fmvSharp)
        {
            fmvSetStale = true;
            if (!createImage(w, h, usage, fmvSharp, fmvSharpMemory, fmvSharpView))
                return false;
            frameGraph.notifyInputRecreated();
        }
        else if (!sharpen && fmvSharp)
        {
            waitAllFences();
            destroyImage(fmvSharp, fmvSharpMemory, fmvSharpView); // its set is rewritten before it is used again
            frameGraph.notifyInputRecreated();
        }
        if (fmvSetStale)
        {
            waitAllFences();
            const VkDescriptorImageInfo img[4] = {{VK_NULL_HANDLE, sceneView, VK_IMAGE_LAYOUT_GENERAL},
                                                  {VK_NULL_HANDLE, fmvOutView, VK_IMAGE_LAYOUT_GENERAL},
                                                  {VK_NULL_HANDLE, fmvOutView, VK_IMAGE_LAYOUT_GENERAL},
                                                  {VK_NULL_HANDLE, fmvSharpView, VK_IMAGE_LAYOUT_GENERAL}};
            VkWriteDescriptorSet wr[4]{};
            const uint32_t count = fmvSharp ? 4u : 2u;
            for (uint32_t i = 0; i < count; ++i)
            {
                wr[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                wr[i].dstSet = i < 2 ? fmvSet : fmvSharpenSet;
                wr[i].dstBinding = i % 2;
                wr[i].descriptorCount = 1;
                wr[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
                wr[i].pImageInfo = &img[i];
            }
            vk.vkUpdateDescriptorSets(device, count, wr, 0, nullptr);
            fmvSetStale = false;
        }
        return true;
    }

    void destroyFmv()
    {
        destroyImage(fmvOut, fmvOutMemory, fmvOutView);
        destroyImage(fmvSharp, fmvSharpMemory, fmvSharpView);
        if (fmvPool)
            vk.vkDestroyDescriptorPool(device, fmvPool, nullptr); // frees the set
        if (fmvPipeline)
            vk.vkDestroyPipeline(device, fmvPipeline, nullptr);
        if (fmvLayout)
            vk.vkDestroyPipelineLayout(device, fmvLayout, nullptr);
        if (fmvSetLayout)
            vk.vkDestroyDescriptorSetLayout(device, fmvSetLayout, nullptr);
    }

    static void imageBarrier(Fns &vk, VkCommandBuffer cmd, VkImage image, VkImageLayout from, VkImageLayout to,
                             VkAccessFlags srcAccess, VkAccessFlags dstAccess,
                             VkPipelineStageFlags srcStage, VkPipelineStageFlags dstStage)
    {
        VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        b.srcAccessMask = srcAccess;
        b.dstAccessMask = dstAccess;
        b.oldLayout = from;
        b.newLayout = to;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = image;
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vk.vkCmdPipelineBarrier(cmd, srcStage, dstStage, 0, 0, nullptr, 0, nullptr, 1, &b);
    }

    void recordAuxCopies(const FramePacket &packet)
    {
        const VkCommandBuffer cmd = activeCmd();
        uiValid = false;
        if (packet.ui.valid && packet.ui.buffer != 0u && packet.ui.width > 0u && packet.ui.height > 0u &&
            ensureUi(packet.ui.width, packet.ui.height))
        {
            const VkImageLayout uiFrom = uiInitialized ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED;
            imageBarrier(vk, cmd, uiImg, uiFrom, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                         VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
            VkBufferImageCopy uiRegion{};
            uiRegion.bufferRowLength = packet.ui.width;
            uiRegion.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            uiRegion.imageExtent = {packet.ui.width, packet.ui.height, 1};
            vk.vkCmdCopyBufferToImage(cmd, (VkBuffer)packet.ui.buffer, uiImg,
                                      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &uiRegion);
            imageBarrier(vk, cmd, uiImg, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
            uiInitialized = true;
            uiValid = true;
        }

        sceneDepthValid = false;
        if (packet.depth.valid && !packet.movie && (ps2post::isDepthEffectActive() || ps2qa::isEnabled()) &&
            packet.depth.buffer != 0u && packet.depth.width > 0u && packet.depth.height > 0u &&
            ensureSceneDepth(packet.depth.width, packet.depth.height))
        {
            const VkImageLayout dFrom = sceneDepthInitialized ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED;
            imageBarrier(vk, cmd, sceneDepthImg, dFrom, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                         sceneDepthInitialized ? VK_ACCESS_SHADER_READ_BIT : 0u, VK_ACCESS_TRANSFER_WRITE_BIT,
                         sceneDepthInitialized ? VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT);
            VkBufferImageCopy depthRegion{};
            depthRegion.bufferRowLength = packet.depth.width;
            depthRegion.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            depthRegion.imageExtent = {packet.depth.width, packet.depth.height, 1};
            vk.vkCmdCopyBufferToImage(cmd, reinterpret_cast<VkBuffer>(packet.depth.buffer), sceneDepthImg,
                                      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &depthRegion);
            imageBarrier(vk, cmd, sceneDepthImg, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
            sceneDepthInitialized = true;
            sceneDepthValid = true;
        }
    }

    void recordSceneCopy(const FramePacket &packet)
    {
        const VkCommandBuffer cmd = activeCmd();
        const GSGpuFrame &frame = packet.color;
        directScene = VK_NULL_HANDLE;
        directSceneView = VK_NULL_HANDLE;
        directSceneCapW = 0u;
        directSceneCapH = 0u;
        lastPacket = packet;
        lastPacket.color.mapped = nullptr; // avoid holding transient mapped pointer across frames
        sceneMovie = packet.movie;
        const VkImageLayout from = sceneInitialized ? VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED;
        imageBarrier(vk, cmd, scene, from, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                     sceneInitialized ? (VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_SHADER_READ_BIT) : 0u,
                     VK_ACCESS_TRANSFER_WRITE_BIT,
                     sceneInitialized ? (VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT)
                                      : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                     VK_PIPELINE_STAGE_TRANSFER_BIT);
        if (frame.image != 0u)
        {
            VkImageCopy cp{};
            cp.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            cp.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            cp.extent = {frame.width, frame.height, 1};
            vk.vkCmdCopyImage(cmd, reinterpret_cast<VkImage>(frame.image), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                              scene, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &cp);
        }
        else
        {
            VkBufferImageCopy region{};
            region.bufferRowLength = frame.rowPixels;
            region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            region.imageExtent = {frame.width, frame.height, 1};
            vk.vkCmdCopyBufferToImage(cmd, (VkBuffer)frame.buffer, scene,
                                      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
        }
        imageBarrier(vk, cmd, scene, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                     VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                     VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
        sceneInitialized = true;
        sceneW = frame.width;
        sceneH = frame.height;
        sceneValid = true;
        recordAuxCopies(packet);
    }

    // Records the readback copies after presentation (image in PRESENT_SRC); false if no host buffer.
    bool recordDump(VkImage target)
    {
        const VkCommandBuffer cmd = activeCmd();
        const VkImage scImg = dumpSceneImage ? dumpSceneImage : (directScene ? directScene : scene);
        if (!scImg)
            return false;
        const uint32_t scW = dumpSceneImage ? dumpSceneW : sceneW;
        const uint32_t scH = dumpSceneImage ? dumpSceneH : sceneH;
        const VkDeviceSize presBpp = (format.format == VK_FORMAT_R16G16B16A16_SFLOAT) ? 8u : 4u;
        const VkDeviceSize scBpp = (dumpSceneFormat == VK_FORMAT_R16G16B16A16_SFLOAT) ? 8u : 4u;
        const VkDeviceSize presentBytes = VkDeviceSize(extent.width) * extent.height * presBpp;
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bi.size = presentBytes + VkDeviceSize(scW) * scH * scBpp;
        bi.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        if (vk.vkCreateBuffer(device, &bi, nullptr, &dumpBuffer) != VK_SUCCESS)
            return false;
        VkMemoryRequirements req{};
        vk.vkGetBufferMemoryRequirements(device, dumpBuffer, &req);
        VkPhysicalDeviceMemoryProperties props{};
        vk.vkGetPhysicalDeviceMemoryProperties(physicalDevice, &props);
        const VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = UINT32_MAX;
        for (uint32_t i = 0; i < props.memoryTypeCount && ai.memoryTypeIndex == UINT32_MAX; ++i)
            if ((req.memoryTypeBits & (1u << i)) && (props.memoryTypes[i].propertyFlags & want) == want)
                ai.memoryTypeIndex = i;
        if (ai.memoryTypeIndex == UINT32_MAX || vk.vkAllocateMemory(device, &ai, nullptr, &dumpMemory) != VK_SUCCESS)
        {
            vk.vkDestroyBuffer(device, dumpBuffer, nullptr);
            dumpBuffer = VK_NULL_HANDLE;
            return false;
        }
        vk.vkBindBufferMemory(device, dumpBuffer, dumpMemory, 0);

        imageBarrier(vk, cmd, target, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                     VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                     // ALL_COMMANDS: the render pass's final layout change runs at BOTTOM_OF_PIPE.
                     VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
        VkBufferImageCopy region{};
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.imageExtent = {extent.width, extent.height, 1};
        vk.vkCmdCopyImageToBuffer(cmd, target, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dumpBuffer, 1, &region);
        region.bufferOffset = presentBytes;
        region.imageExtent = {scW, scH, 1};
        vk.vkCmdCopyImageToBuffer(cmd, scImg, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dumpBuffer, 1, &region);
        imageBarrier(vk, cmd, target, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                     VK_ACCESS_TRANSFER_READ_BIT, 0,
                     VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
        VkMemoryBarrier host{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        host.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        host.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vk.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &host, 0, nullptr, 0, nullptr);
        return true;
    }

    // Binary PPMs (RGB) + HDR probe telemetry when presenting HDR.
    void writeDump(const std::string &dumpPrefix)
    {
        waitAllFences();
        void *mapped = nullptr;
        if (vk.vkMapMemory(device, dumpMemory, 0, VK_WHOLE_SIZE, 0, &mapped) == VK_SUCCESS)
        {
            const uint32_t scW = dumpSceneImage ? dumpSceneW : sceneW;
            const uint32_t scH = dumpSceneImage ? dumpSceneH : sceneH;
            const VkDeviceSize presBpp = (format.format == VK_FORMAT_R16G16B16A16_SFLOAT) ? 8u : 4u;
            const VkDeviceSize presentBytes = VkDeviceSize(extent.width) * extent.height * presBpp;
            const auto *bytes = static_cast<const uint8_t *>(mapped);

            auto writeRgb8Ppm = [](const std::string &path, const uint8_t *px, uint32_t w, uint32_t h, bool swap) {
                std::FILE *f = std::fopen(path.c_str(), "wb");
                if (!f)
                    return;
                std::fprintf(f, "P6\n%u %u\n255\n", w, h);
                std::vector<uint8_t> row(size_t(w) * 3u);
                for (uint32_t y = 0; y < h; ++y)
                {
                    for (uint32_t x = 0; x < w; ++x)
                    {
                        const uint8_t *s = px + (size_t(y) * w + x) * 4u;
                        row[x * 3 + 0] = swap ? s[2] : s[0];
                        row[x * 3 + 1] = s[1];
                        row[x * 3 + 2] = swap ? s[0] : s[2];
                    }
                    std::fwrite(row.data(), 1, row.size(), f);
                }
                std::fclose(f);
            };

            auto decodeHdrPixel = [&](size_t idx, float &r, float &g, float &b) {
                if (format.format == VK_FORMAT_R16G16B16A16_SFLOAT)
                {
                    const auto *hp = reinterpret_cast<const uint16_t *>(bytes) + idx * 4u;
                    r = halfToFloat(hp[0]);
                    g = halfToFloat(hp[1]);
                    b = halfToFloat(hp[2]);
                }
                else
                {
                    const auto *wp = reinterpret_cast<const uint32_t *>(bytes) + idx;
                    const uint32_t w = *wp;
                    const float pqR = static_cast<float>(w & 0x3FFu) / 1023.0f;
                    const float pqG = static_cast<float>((w >> 10u) & 0x3FFu) / 1023.0f;
                    const float pqB = static_cast<float>((w >> 20u) & 0x3FFu) / 1023.0f;
                    const float lR = pqToLinear(pqR) * (10000.0f / 80.0f);
                    const float lG = pqToLinear(pqG) * (10000.0f / 80.0f);
                    const float lB = pqToLinear(pqB) * (10000.0f / 80.0f);
                    rec2020ToRec709(lR, lG, lB, r, g, b);
                }
            };

            if (format.format == VK_FORMAT_R16G16B16A16_SFLOAT || format.format == VK_FORMAT_A2B10G10R10_UNORM_PACK32)
            {
                const float paper = std::max(ps2post::effectiveHdrPaperNits() / 80.0f, 1.0f);
                const float peak = std::max(ps2post::effectiveHdrPeakNits() / 80.0f, paper);
                const float lim = paper * 1.02f;
                const size_t total = static_cast<size_t>(extent.width) * extent.height;
                double sumY = 0.0;
                float minNits = 1e9f;
                float maxVal = 0.0f;
                uint64_t overCount = 0u;

                std::FILE *fp = std::fopen((dumpPrefix + ".present.ppm").c_str(), "wb");
                std::FILE *fprobe = std::fopen((dumpPrefix + ".hdr_probe.ppm").c_str(), "wb");
                if (fp)
                    std::fprintf(fp, "P6\n%u %u\n255\n", extent.width, extent.height);
                if (fprobe)
                    std::fprintf(fprobe, "P6\n%u %u\n255\n", extent.width, extent.height);
                std::vector<uint8_t> rowPres(size_t(extent.width) * 3u);
                std::vector<uint8_t> rowProbe(size_t(extent.width) * 3u);

                for (uint32_t y = 0; y < extent.height; ++y)
                {
                    for (uint32_t x = 0; x < extent.width; ++x)
                    {
                        float r = 0.0f, g = 0.0f, b = 0.0f;
                        decodeHdrPixel(static_cast<size_t>(y) * extent.width + x, r, g, b);
                        const float luma = std::max(0.2126f * r + 0.7152f * g + 0.0722f * b, 0.0f);
                        const float mx = std::max({r, g, b});
                        sumY += luma;
                        minNits = std::min(minNits, luma * 80.0f);
                        maxVal = std::max(maxVal, mx);
                        if (mx > lim)
                            ++overCount;

                        rowPres[x * 3 + 0] = linearToSrgbByte(r / paper);
                        rowPres[x * 3 + 1] = linearToSrgbByte(g / paper);
                        rowPres[x * 3 + 2] = linearToSrgbByte(b / paper);

                        if (mx <= lim)
                        {
                            const uint8_t v = linearToSrgbByte(luma / paper);
                            rowProbe[x * 3 + 0] = v;
                            rowProbe[x * 3 + 1] = v;
                            rowProbe[x * 3 + 2] = v;
                        }
                        else
                        {
                            const float t = (peak > paper) ? std::min((mx - paper) / (peak - paper), 1.0f) : 1.0f;
                            rowProbe[x * 3 + 0] = 255u;
                            rowProbe[x * 3 + 1] = static_cast<uint8_t>(std::lround(255.0f * (1.0f - t)));
                            rowProbe[x * 3 + 2] = 0u;
                        }
                    }
                    if (fp)
                        std::fwrite(rowPres.data(), 1, rowPres.size(), fp);
                    if (fprobe)
                        std::fwrite(rowProbe.data(), 1, rowProbe.size(), fprobe);
                }
                if (fp)
                    std::fclose(fp);
                if (fprobe)
                    std::fclose(fprobe);

                if (std::FILE *fs = std::fopen((dumpPrefix + ".hdr_stats.txt").c_str(), "wb"))
                {
                    const double meanNits = total ? (sumY / static_cast<double>(total)) * 80.0 : 0.0;
                    const double overPct = total ? (100.0 * static_cast<double>(overCount) / static_cast<double>(total)) : 0.0;
                    std::fprintf(fs,
                                 "format=%s\npaper_nits=%.2f\npeak_nits=%.2f\nmin_nits=%.4f\nmean_nits=%.4f\nmax_nits=%.4f\nover_paper_pct=%.4f\n",
                                 format.format == VK_FORMAT_R16G16B16A16_SFLOAT ? "scrgb" : "hdr10",
                                 paper * 80.0f, peak * 80.0f, total ? minNits : 0.0f, meanNits, maxVal * 80.0f, overPct);
                    std::fclose(fs);
                }
            }
            else
            {
                const bool bgra = format.format == VK_FORMAT_B8G8R8A8_UNORM || format.format == VK_FORMAT_B8G8R8A8_SRGB;
                writeRgb8Ppm(dumpPrefix + ".present.ppm", bytes, extent.width, extent.height, bgra);
            }

            const uint8_t *scPtr = bytes + presentBytes;
            if (dumpSceneFormat == VK_FORMAT_R16G16B16A16_SFLOAT)
            {
                std::FILE *fsc = std::fopen((dumpPrefix + ".scene.ppm").c_str(), "wb");
                if (fsc)
                {
                    const float paper = std::max(ps2post::effectiveHdrPaperNits() / 80.0f, 1.0f);
                    std::fprintf(fsc, "P6\n%u %u\n255\n", scW, scH);
                    std::vector<uint8_t> row(size_t(scW) * 3u);
                    const auto *hp = reinterpret_cast<const uint16_t *>(scPtr);
                    for (uint32_t y = 0; y < scH; ++y)
                    {
                        for (uint32_t x = 0; x < scW; ++x)
                        {
                            const size_t i = (size_t(y) * scW + x) * 4u;
                            row[x * 3 + 0] = linearToSrgbByte(halfToFloat(hp[i + 0]) / paper);
                            row[x * 3 + 1] = linearToSrgbByte(halfToFloat(hp[i + 1]) / paper);
                            row[x * 3 + 2] = linearToSrgbByte(halfToFloat(hp[i + 2]) / paper);
                        }
                        std::fwrite(row.data(), 1, row.size(), fsc);
                    }
                    std::fclose(fsc);
                }
            }
            else
            {
                writeRgb8Ppm(dumpPrefix + ".scene.ppm", scPtr, scW, scH, false);
            }
            std::fprintf(stderr, "[host] present dump %s (format=%d colorspace=%d)\n", dumpPrefix.c_str(),
                         static_cast<int>(format.format), static_cast<int>(format.colorSpace));
        }
        freeDump();
    }

    void freeDump()
    {
        vk.vkDestroyBuffer(device, dumpBuffer, nullptr);
        vk.vkFreeMemory(device, dumpMemory, nullptr); // frees the mapping too
        dumpBuffer = VK_NULL_HANDLE;
        dumpMemory = VK_NULL_HANDLE;
    }

    bool recordQaDump(VkImage swapTarget,
                      const OutputRect &rect,
                      const ps2vk::FrameGraphOutput &postOut,
                      const ps2vk::FrameGraphQaSnapshot &snap,
                      uint32_t frameIdx,
                      bool hasImGui)
    {
        const VkImage baseImg = directScene ? directScene : scene;
        if (!qaSwapchainTransferSrc)
        {
            ps2qa::fail("Vulkan swapchain does not support VK_IMAGE_USAGE_TRANSFER_SRC_BIT");
            return false;
        }
        if (!swapTarget || !baseImg ||
            extent.width == 0u || extent.height == 0u || sceneW == 0u || sceneH == 0u)
        {
            ps2qa::fail("QA dump capture failed: invalid swapchain or scene image dimensions");
            return false;
        }

        qaPlan = {};
        qaPlan.frameIdx = frameIdx;
        qaPlan.rect = rect;
        qaPlan.postOutW = postOut.width;
        qaPlan.postOutH = postOut.height;
        qaPlan.hasImGui = hasImGui;
        qaPlan.snap = snap;

        auto align16 = [](VkDeviceSize v) -> VkDeviceSize { return (v + 15u) & ~VkDeviceSize(15u); };
        VkDeviceSize cursor = 0u;

        const VkDeviceSize finalBpp = (format.format == VK_FORMAT_R16G16B16A16_SFLOAT) ? 8u : 4u;
        qaPlan.finalOffset = cursor;
        qaPlan.finalFormat = format.format;
        qaPlan.finalW = extent.width;
        qaPlan.finalH = extent.height;
        cursor = align16(cursor + VkDeviceSize(extent.width) * extent.height * finalBpp);

        qaPlan.sceneRawOffset = cursor;
        qaPlan.sceneRawW = sceneW;
        qaPlan.sceneRawH = sceneH;
        cursor = align16(cursor + VkDeviceSize(sceneW) * sceneH * 4u);

        VkImage preUiImg = VK_NULL_HANDLE;
        VkImageLayout preUiLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        if (snap.preUiValid && snap.preUiImage && snap.preUiWidth > 0u && snap.preUiHeight > 0u)
        {
            preUiImg = snap.preUiImage;
            preUiLayout = snap.preUiLayout;
            qaPlan.preUiW = snap.preUiWidth;
            qaPlan.preUiH = snap.preUiHeight;
            qaPlan.preUiFormat = snap.preUiFormat;
        }
        else if (postOut.image && postOut.width > 0u && postOut.height > 0u)
        {
            preUiImg = postOut.image;
            preUiLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            qaPlan.preUiW = postOut.width;
            qaPlan.preUiH = postOut.height;
            qaPlan.preUiFormat = postOut.format;
        }

        bool copyPreUi = false;
        if (preUiImg != VK_NULL_HANDLE)
        {
            qaPlan.hasPreUi = true;
            if (preUiImg == baseImg && qaPlan.preUiW == sceneW && qaPlan.preUiH == sceneH &&
                qaPlan.preUiFormat == VK_FORMAT_R8G8B8A8_UNORM)
            {
                qaPlan.preUiOffset = qaPlan.sceneRawOffset;
            }
            else
            {
                const VkDeviceSize bpp = (qaPlan.preUiFormat == VK_FORMAT_R16G16B16A16_SFLOAT) ? 8u : 4u;
                qaPlan.preUiOffset = cursor;
                cursor = align16(cursor + VkDeviceSize(qaPlan.preUiW) * qaPlan.preUiH * bpp);
                copyPreUi = true;
            }
        }

        if (activeHdrFormat == 0 && !hasImGui && uiValid && uiImg && snap.uiComposeRan &&
            uiCapW > 0u && uiCapH > 0u)
        {
            qaPlan.hasUi = true;
            qaPlan.uiW = uiCapW;
            qaPlan.uiH = uiCapH;
            qaPlan.uiOffset = cursor;
            cursor = align16(cursor + VkDeviceSize(uiCapW) * uiCapH * 4u);
        }

        VkImage depthImg = VK_NULL_HANDLE;
        VkImageLayout depthLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        if (snap.eyeDepthValid && snap.eyeDepthImage && snap.eyeDepthWidth > 0u && snap.eyeDepthHeight > 0u)
        {
            qaPlan.hasDepth = true;
            qaPlan.depthIsEye = true;
            depthImg = snap.eyeDepthImage;
            depthLayout = snap.eyeDepthLayout;
            qaPlan.depthW = snap.eyeDepthWidth;
            qaPlan.depthH = snap.eyeDepthHeight;
            qaPlan.depthNear = snap.depthNear;
            qaPlan.depthFar = snap.depthFar;
            qaPlan.depthReverseZ = snap.depthReverseZ;
        }
        else if (!sceneMovie && sceneDepthValid && sceneDepthImg &&
                 lastPacket.depth.width > 0u && lastPacket.depth.height > 0u)
        {
            qaPlan.hasDepth = true;
            qaPlan.depthIsEye = false;
            depthImg = sceneDepthImg;
            depthLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            qaPlan.depthW = lastPacket.depth.width;
            qaPlan.depthH = lastPacket.depth.height;
            qaPlan.depthNear = (lastPacket.camera.nearZ > 0.0f && std::isfinite(lastPacket.camera.nearZ))
                                   ? lastPacket.camera.nearZ
                                   : 0.5f;
            qaPlan.depthFar = (lastPacket.camera.farZ > qaPlan.depthNear && std::isfinite(lastPacket.camera.farZ))
                                  ? lastPacket.camera.farZ
                                  : 50.0f;
            qaPlan.depthReverseZ = lastPacket.depth.isReverseZ;
        }
        if (qaPlan.hasDepth)
        {
            qaPlan.depthOffset = cursor;
            cursor = align16(cursor + VkDeviceSize(qaPlan.depthW) * qaPlan.depthH * 4u);
        }

        if (snap.aoRawValid && snap.aoRawImage && snap.aoRawWidth > 0u && snap.aoRawHeight > 0u)
        {
            qaPlan.hasAoRaw = true;
            qaPlan.aoRawW = snap.aoRawWidth;
            qaPlan.aoRawH = snap.aoRawHeight;
            qaPlan.aoRawOffset = cursor;
            cursor = align16(cursor + VkDeviceSize(qaPlan.aoRawW) * qaPlan.aoRawH);
        }

        if (snap.depthFogRan && qaPlan.hasDepth && qaPlan.depthIsEye &&
            snap.fogSceneClass == 2u && snap.normalClassValid && snap.normalClassImage &&
            snap.normalClassWidth > 0u && snap.normalClassHeight > 0u)
        {
            qaPlan.hasNormalClass = true;
            qaPlan.normalClassW = snap.normalClassWidth;
            qaPlan.normalClassH = snap.normalClassHeight;
            qaPlan.normalClassOffset = cursor;
            cursor = align16(cursor + VkDeviceSize(qaPlan.normalClassW) * qaPlan.normalClassH * 8u);
        }

        if (!ensureHostBuf(qaStagingBuf, cursor, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true))
        {
            ps2qa::fail("QA dump capture failed: unable to allocate host staging buffer");
            return false;
        }

        const VkCommandBuffer cmd = activeCmd();
        auto copyImageWithRestore = [&](VkImage img, VkImageLayout origLayout, uint32_t w, uint32_t h, VkDeviceSize offset) {
            if (origLayout != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL)
            {
                const VkAccessFlags srcAccess = (origLayout == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR)
                                                    ? VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT
                                                    : (VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
                const VkPipelineStageFlags srcStage = (origLayout == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR)
                                                          ? VK_PIPELINE_STAGE_ALL_COMMANDS_BIT
                                                          : VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
                imageBarrier(vk, cmd, img, origLayout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                             srcAccess, VK_ACCESS_TRANSFER_READ_BIT,
                             srcStage, VK_PIPELINE_STAGE_TRANSFER_BIT);
            }
            VkBufferImageCopy reg{};
            reg.bufferOffset = offset;
            reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            reg.imageExtent = {w, h, 1};
            vk.vkCmdCopyImageToBuffer(cmd, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, qaStagingBuf.buf, 1, &reg);
            if (origLayout != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL)
            {
                const VkAccessFlags dstAccess = (origLayout == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR)
                                                    ? 0u
                                                    : (origLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
                                                           ? VK_ACCESS_SHADER_READ_BIT
                                                           : (VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT));
                const VkPipelineStageFlags dstStage = (origLayout == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR)
                                                          ? VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT
                                                          : VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
                imageBarrier(vk, cmd, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, origLayout,
                             VK_ACCESS_TRANSFER_READ_BIT, dstAccess,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, dstStage);
            }
        };

        copyImageWithRestore(swapTarget, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, qaPlan.finalW, qaPlan.finalH, qaPlan.finalOffset);
        copyImageWithRestore(baseImg, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, qaPlan.sceneRawW, qaPlan.sceneRawH, qaPlan.sceneRawOffset);
        if (copyPreUi)
            copyImageWithRestore(preUiImg, preUiLayout, qaPlan.preUiW, qaPlan.preUiH, qaPlan.preUiOffset);
        if (qaPlan.hasUi)
            copyImageWithRestore(uiImg, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, qaPlan.uiW, qaPlan.uiH, qaPlan.uiOffset);
        if (qaPlan.hasDepth)
            copyImageWithRestore(depthImg, depthLayout, qaPlan.depthW, qaPlan.depthH, qaPlan.depthOffset);
        if (qaPlan.hasAoRaw)
            copyImageWithRestore(snap.aoRawImage, snap.aoRawLayout, qaPlan.aoRawW, qaPlan.aoRawH, qaPlan.aoRawOffset);
        if (qaPlan.hasNormalClass)
            copyImageWithRestore(snap.normalClassImage, snap.normalClassLayout, qaPlan.normalClassW, qaPlan.normalClassH, qaPlan.normalClassOffset);

        VkMemoryBarrier host{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        host.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        host.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vk.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                                0, 1, &host, 0, nullptr, 0, nullptr);
        return true;
    }

    bool writeQaDump()
    {
        waitAllFences();
        if (!qaStagingBuf.mapped)
        {
            ps2qa::fail("QA dump capture failed: staging buffer is not mapped");
            return false;
        }

        std::vector<std::string> order;
        order.push_back("gs_raster");
        for (const auto &passName : frameGraph.activePassNames(lastPacket))
            order.push_back(passName);
        if (qaPlan.hasImGui)
            order.push_back("imgui_overlay");
        order.push_back("present_swap");
        ps2qa::setFrameGraphOrder(std::move(order));

        const auto *base = static_cast<const uint8_t *>(qaStagingBuf.mapped);
        const uint32_t fIdx = qaPlan.frameIdx;
        const float gsScale = static_cast<float>(std::max(1u, lastPacket.scale));
        const float dNear = qaPlan.hasDepth ? qaPlan.depthNear : 0.5f;
        const float dFar = qaPlan.hasDepth ? qaPlan.depthFar : 50.0f;

        auto sampleRgba8Bilinear = [](const uint8_t *src, uint32_t sw, uint32_t sh, float u, float v, uint8_t out[4]) {
            const float fx = std::clamp(u, 0.0f, 1.0f) * static_cast<float>(sw) - 0.5f;
            const float fy = std::clamp(v, 0.0f, 1.0f) * static_cast<float>(sh) - 0.5f;
            const int32_t x0 = std::clamp(static_cast<int32_t>(std::floor(fx)), 0, static_cast<int32_t>(sw) - 1);
            const int32_t y0 = std::clamp(static_cast<int32_t>(std::floor(fy)), 0, static_cast<int32_t>(sh) - 1);
            const int32_t x1 = std::min(x0 + 1, static_cast<int32_t>(sw) - 1);
            const int32_t y1 = std::min(y0 + 1, static_cast<int32_t>(sh) - 1);
            const float tx = std::clamp(fx - static_cast<float>(x0), 0.0f, 1.0f);
            const float ty = std::clamp(fy - static_cast<float>(y0), 0.0f, 1.0f);
            const uint8_t *p00 = src + (size_t(y0) * sw + size_t(x0)) * 4u;
            const uint8_t *p10 = src + (size_t(y0) * sw + size_t(x1)) * 4u;
            const uint8_t *p01 = src + (size_t(y1) * sw + size_t(x0)) * 4u;
            const uint8_t *p11 = src + (size_t(y1) * sw + size_t(x1)) * 4u;
            for (int c = 0; c < 4; ++c)
            {
                const float top = static_cast<float>(p00[c]) * (1.0f - tx) + static_cast<float>(p10[c]) * tx;
                const float bot = static_cast<float>(p01[c]) * (1.0f - tx) + static_cast<float>(p11[c]) * tx;
                out[c] = static_cast<uint8_t>(std::clamp(std::lround(top * (1.0f - ty) + bot * ty), 0l, 255l));
            }
        };

        auto sampleRgba8Nearest = [](const uint8_t *src, uint32_t sw, uint32_t sh, float u, float v, uint8_t out[4]) {
            const uint32_t sx = std::min<uint32_t>(static_cast<uint32_t>(std::max(0.0f, u * static_cast<float>(sw))), sw - 1u);
            const uint32_t sy = std::min<uint32_t>(static_cast<uint32_t>(std::max(0.0f, v * static_cast<float>(sh))), sh - 1u);
            const uint8_t *p = src + (size_t(sy) * sw + sx) * 4u;
            std::memcpy(out, p, 4u);
        };

        // 1. final (swapchain image)
        const uint8_t *finalRaw = base + qaPlan.finalOffset;
        if (qaPlan.finalFormat == VK_FORMAT_R16G16B16A16_SFLOAT)
        {
            const size_t bytes = size_t(qaPlan.finalW) * qaPlan.finalH * 8u;
            if (!ps2qa::writeBuffer(fIdx, RQA_SEM_FINAL, RQA_FMT_RGBA16F, qaPlan.finalW, qaPlan.finalH,
                                    qaPlan.finalW * 8u, gsScale, dNear, dFar, RQA_FLAG_TOP_LEFT_ORIGIN,
                                    finalRaw, bytes))
                return false;
        }
        else if (qaPlan.finalFormat == VK_FORMAT_A2B10G10R10_UNORM_PACK32)
        {
            const float paper = std::max(ps2post::effectiveHdrPaperNits() / 80.0f, 1.0f);
            std::vector<uint8_t> rgba(size_t(qaPlan.finalW) * qaPlan.finalH * 4u);
            const auto *words = reinterpret_cast<const uint32_t *>(finalRaw);
            for (size_t i = 0; i < size_t(qaPlan.finalW) * qaPlan.finalH; ++i)
            {
                const uint32_t w = words[i];
                const float lR = pqToLinear(static_cast<float>(w & 0x3FFu) / 1023.0f) * (10000.0f / 80.0f);
                const float lG = pqToLinear(static_cast<float>((w >> 10u) & 0x3FFu) / 1023.0f) * (10000.0f / 80.0f);
                const float lB = pqToLinear(static_cast<float>((w >> 20u) & 0x3FFu) / 1023.0f) * (10000.0f / 80.0f);
                float r = 0.0f, g = 0.0f, b = 0.0f;
                rec2020ToRec709(lR, lG, lB, r, g, b);
                rgba[i * 4u + 0u] = linearToSrgbByte(r / paper);
                rgba[i * 4u + 1u] = linearToSrgbByte(g / paper);
                rgba[i * 4u + 2u] = linearToSrgbByte(b / paper);
                rgba[i * 4u + 3u] = 255u;
            }
            if (!ps2qa::writeBuffer(fIdx, RQA_SEM_FINAL, RQA_FMT_RGBA8_UNORM, qaPlan.finalW, qaPlan.finalH,
                                    qaPlan.finalW * 4u, gsScale, dNear, dFar,
                                    RQA_FLAG_TOP_LEFT_ORIGIN | RQA_FLAG_SRGB, rgba.data(), rgba.size()))
                return false;
        }
        else
        {
            const bool isBgra = (qaPlan.finalFormat == VK_FORMAT_B8G8R8A8_UNORM ||
                                 qaPlan.finalFormat == VK_FORMAT_B8G8R8A8_SRGB);
            const bool opaqueA = ps2post::swapchainOpaqueAlpha.load(std::memory_order_relaxed);
            std::vector<uint8_t> rgba(size_t(qaPlan.finalW) * qaPlan.finalH * 4u);
            const size_t nPx = size_t(qaPlan.finalW) * qaPlan.finalH;
            for (size_t i = 0; i < nPx; ++i)
            {
                const uint8_t *s = finalRaw + i * 4u;
                rgba[i * 4u + 0u] = isBgra ? s[2] : s[0];
                rgba[i * 4u + 1u] = s[1];
                rgba[i * 4u + 2u] = isBgra ? s[0] : s[2];
                rgba[i * 4u + 3u] = opaqueA ? 255u : s[3];
            }
            if (!ps2qa::writeBuffer(fIdx, RQA_SEM_FINAL, RQA_FMT_RGBA8_UNORM, qaPlan.finalW, qaPlan.finalH,
                                    qaPlan.finalW * 4u, gsScale, dNear, dFar,
                                    RQA_FLAG_TOP_LEFT_ORIGIN | RQA_FLAG_SRGB, rgba.data(), rgba.size()))
                return false;
        }

        const int32_t rx0 = static_cast<int32_t>(qaPlan.rect.x);
        const int32_t ry0 = static_cast<int32_t>(qaPlan.rect.y);
        const int32_t rdw = std::max(1, static_cast<int32_t>(qaPlan.rect.w));
        const int32_t rdh = std::max(1, static_cast<int32_t>(qaPlan.rect.h));
        const bool wideScaled = (lastPacket.contentAspect > (4.0f / 3.0f) + 0.01f) &&
                                (qaPlan.postOutW != static_cast<uint32_t>(rdw) ||
                                 qaPlan.postOutH != static_cast<uint32_t>(rdh));

        // 2. scene_postfx & ui_plane (aligned to extent.width x extent.height in SDR so VIS_UI_POSTFX_BLEED ensure_same_dims holds)
        const bool emitSdrPostFx = (activeHdrFormat == 0) && qaPlan.hasPreUi &&
                                   (qaPlan.preUiFormat == VK_FORMAT_R8G8B8A8_UNORM);
        if (emitSdrPostFx)
        {
            const uint8_t *prePtr = base + qaPlan.preUiOffset;
            // In 4:3, ui_compose writes postOut at preUi/postOut resolution using linear sampling,
            // and recordLetterbox then blits postOut to the swapchain with VK_FILTER_NEAREST.
            // Snap swapchain UVs to postOut texel centers so both stages match final bit-for-bit.
            const bool snapToPostOut = qaPlan.snap.uiComposeRan && !wideScaled &&
                                       qaPlan.postOutW > 0u && qaPlan.postOutH > 0u;
            const bool useLinear = qaPlan.snap.uiComposeRan || wideScaled;
            std::vector<uint8_t> postCanvas(size_t(qaPlan.finalW) * qaPlan.finalH * 4u, 0u);
            for (size_t i = 0; i < size_t(qaPlan.finalW) * qaPlan.finalH; ++i)
                postCanvas[i * 4u + 3u] = 255u;

            const int32_t yBeg = std::max(0, ry0);
            const int32_t yEnd = std::min(static_cast<int32_t>(qaPlan.finalH), ry0 + rdh);
            const int32_t xBeg = std::max(0, rx0);
            const int32_t xEnd = std::min(static_cast<int32_t>(qaPlan.finalW), rx0 + rdw);
            for (int32_t py = yBeg; py < yEnd; ++py)
            {
                float dv = (static_cast<float>(py - ry0) + 0.5f) / static_cast<float>(rdh);
                if (snapToPostOut)
                {
                    const uint32_t oy = std::min<uint32_t>(
                        static_cast<uint32_t>(std::max(0.0f, dv * static_cast<float>(qaPlan.postOutH))),
                        qaPlan.postOutH - 1u);
                    dv = (static_cast<float>(oy) + 0.5f) / static_cast<float>(qaPlan.postOutH);
                }
                for (int32_t px = xBeg; px < xEnd; ++px)
                {
                    float du = (static_cast<float>(px - rx0) + 0.5f) / static_cast<float>(rdw);
                    if (snapToPostOut)
                    {
                        const uint32_t ox = std::min<uint32_t>(
                            static_cast<uint32_t>(std::max(0.0f, du * static_cast<float>(qaPlan.postOutW))),
                            qaPlan.postOutW - 1u);
                        du = (static_cast<float>(ox) + 0.5f) / static_cast<float>(qaPlan.postOutW);
                    }
                    uint8_t *dst = postCanvas.data() + (size_t(py) * qaPlan.finalW + size_t(px)) * 4u;
                    if (useLinear)
                        sampleRgba8Bilinear(prePtr, qaPlan.preUiW, qaPlan.preUiH, du, dv, dst);
                    else
                        sampleRgba8Nearest(prePtr, qaPlan.preUiW, qaPlan.preUiH, du, dv, dst);
                    dst[3] = 255u;
                }
            }
            if (!ps2qa::writeBuffer(fIdx, RQA_SEM_SCENE_POSTFX, RQA_FMT_RGBA8_UNORM, qaPlan.finalW, qaPlan.finalH,
                                    qaPlan.finalW * 4u, gsScale, dNear, dFar,
                                    RQA_FLAG_TOP_LEFT_ORIGIN | RQA_FLAG_SRGB, postCanvas.data(), postCanvas.size()))
                return false;

            if (qaPlan.hasUi)
            {
                const uint8_t *uiPtr = base + qaPlan.uiOffset;
                float anchor[4]{0.0f, 0.0f, 1.0f, 1.0f};
                computeUiAnchorRect(lastPacket.contentAspect, anchor);
                const float invAW = 1.0f / std::max(anchor[2], 1e-5f);
                const float invAH = 1.0f / std::max(anchor[3], 1e-5f);
                std::vector<uint8_t> uiCanvas(size_t(qaPlan.finalW) * qaPlan.finalH * 4u, 0u);
                for (int32_t py = yBeg; py < yEnd; ++py)
                {
                    float dv = (static_cast<float>(py - ry0) + 0.5f) / static_cast<float>(rdh);
                    if (snapToPostOut)
                    {
                        const uint32_t oy = std::min<uint32_t>(
                            static_cast<uint32_t>(std::max(0.0f, dv * static_cast<float>(qaPlan.postOutH))),
                            qaPlan.postOutH - 1u);
                        dv = (static_cast<float>(oy) + 0.5f) / static_cast<float>(qaPlan.postOutH);
                    }
                    const float uvY = (dv - anchor[1]) * invAH;
                    if (uvY < 0.0f || uvY > 1.0f)
                        continue;
                    for (int32_t px = xBeg; px < xEnd; ++px)
                    {
                        float du = (static_cast<float>(px - rx0) + 0.5f) / static_cast<float>(rdw);
                        if (snapToPostOut)
                        {
                            const uint32_t ox = std::min<uint32_t>(
                                static_cast<uint32_t>(std::max(0.0f, du * static_cast<float>(qaPlan.postOutW))),
                                qaPlan.postOutW - 1u);
                            du = (static_cast<float>(ox) + 0.5f) / static_cast<float>(qaPlan.postOutW);
                        }
                        const float uvX = (du - anchor[0]) * invAW;
                        if (uvX < 0.0f || uvX > 1.0f)
                            continue;
                        uint8_t *dst = uiCanvas.data() + (size_t(py) * qaPlan.finalW + size_t(px)) * 4u;
                        sampleRgba8Bilinear(uiPtr, qaPlan.uiW, qaPlan.uiH, uvX, uvY, dst);
                    }
                }
                if (!ps2qa::writeBuffer(fIdx, RQA_SEM_UI_PLANE, RQA_FMT_RGBA8_UNORM, qaPlan.finalW, qaPlan.finalH,
                                        qaPlan.finalW * 4u, gsScale, dNear, dFar,
                                        RQA_FLAG_TOP_LEFT_ORIGIN | RQA_FLAG_PREMULTIPLIED_ALPHA | RQA_FLAG_SRGB,
                                        uiCanvas.data(), uiCanvas.size()))
                    return false;
            }
        }

        // 3. scene_raw, ao_raw, and fog_trans (aligned to scene_postfx / extent when fog_trans is active)
        const uint8_t *sceneRawPtr = base + qaPlan.sceneRawOffset;
        const bool emitFog = qaPlan.snap.depthFogRan && qaPlan.hasDepth && qaPlan.depthIsEye;
        if (emitFog)
        {
            const uint32_t alignW = emitSdrPostFx ? qaPlan.finalW : qaPlan.depthW;
            const uint32_t alignH = emitSdrPostFx ? qaPlan.finalH : qaPlan.depthH;
            const auto *eyeDepth = reinterpret_cast<const float *>(base + qaPlan.depthOffset);
            const auto *normClass = qaPlan.hasNormalClass ? reinterpret_cast<const uint16_t *>(base + qaPlan.normalClassOffset) : nullptr;
            const uint8_t *aoPtr = qaPlan.hasAoRaw ? (base + qaPlan.aoRawOffset) : nullptr;

            const float fogStart = (qaPlan.snap.fogNearZ > 0.0f) ? std::max(qaPlan.snap.fogNearZ * 3.0f, 1.5f) : 1.5f;
            const float fogEnd = (qaPlan.snap.fogFarZ > fogStart + 1.0f)
                                     ? std::min(qaPlan.snap.fogFarZ * 0.65f, fogStart * 12.0f + 40.0f)
                                     : (fogStart + 20.0f);
            const float invSpan = 1.0f / std::max(fogEnd - fogStart, 1.0f);
            const float fogStrength = std::clamp(qaPlan.snap.fogStrength, 0.0f, 0.45f);

            std::vector<float> fogBuf(size_t(alignW) * alignH, 1.0f);
            std::vector<uint8_t> rawAligned(size_t(alignW) * alignH * 4u, 0u);
            for (size_t i = 0; i < size_t(alignW) * alignH; ++i)
                rawAligned[i * 4u + 3u] = 255u;
            std::vector<uint8_t> aoAligned(qaPlan.hasAoRaw ? size_t(alignW) * alignH : 0u, 255u);

            const int32_t yBeg = emitSdrPostFx ? std::max(0, ry0) : 0;
            const int32_t yEnd = emitSdrPostFx ? std::min(static_cast<int32_t>(alignH), ry0 + rdh) : static_cast<int32_t>(alignH);
            const int32_t xBeg = emitSdrPostFx ? std::max(0, rx0) : 0;
            const int32_t xEnd = emitSdrPostFx ? std::min(static_cast<int32_t>(alignW), rx0 + rdw) : static_cast<int32_t>(alignW);

            for (int32_t py = yBeg; py < yEnd; ++py)
            {
                const float dv = emitSdrPostFx
                                     ? ((static_cast<float>(py - ry0) + 0.5f) / static_cast<float>(rdh))
                                     : ((static_cast<float>(py) + 0.5f) / static_cast<float>(alignH));
                const uint32_t dy = std::min<uint32_t>(static_cast<uint32_t>(std::max(0.0f, dv * static_cast<float>(qaPlan.depthH))), qaPlan.depthH - 1u);
                const uint32_t ay = qaPlan.hasAoRaw
                                        ? std::min<uint32_t>(static_cast<uint32_t>(std::max(0.0f, dv * static_cast<float>(qaPlan.aoRawH))), qaPlan.aoRawH - 1u)
                                        : 0u;
                for (int32_t px = xBeg; px < xEnd; ++px)
                {
                    const float du = emitSdrPostFx
                                         ? ((static_cast<float>(px - rx0) + 0.5f) / static_cast<float>(rdw))
                                         : ((static_cast<float>(px) + 0.5f) / static_cast<float>(alignW));
                    const size_t dstIdx = size_t(py) * alignW + size_t(px);
                    sampleRgba8Nearest(sceneRawPtr, qaPlan.sceneRawW, qaPlan.sceneRawH, du, dv, rawAligned.data() + dstIdx * 4u);
                    rawAligned[dstIdx * 4u + 3u] = 255u;

                    const uint32_t dx = std::min<uint32_t>(static_cast<uint32_t>(std::max(0.0f, du * static_cast<float>(qaPlan.depthW))), qaPlan.depthW - 1u);
                    const float zC = eyeDepth[size_t(dy) * qaPlan.depthW + dx];
                    float trans = 1.0f;
                    if (std::isfinite(zC) && zC > 0.0f)
                    {
                        float ncW = 1.0f;
                        if (qaPlan.snap.fogSceneClass == 2u && normClass)
                        {
                            const uint32_t nx = std::min(dx, qaPlan.normalClassW - 1u);
                            const uint32_t ny = std::min(dy, qaPlan.normalClassH - 1u);
                            ncW = halfToFloat(normClass[(size_t(ny) * qaPlan.normalClassW + nx) * 4u + 3u]);
                        }
                        if (!(qaPlan.snap.fogSceneClass == 2u && ncW <= 0.02f))
                        {
                            const float t = std::clamp((zC - fogStart) * invSpan, 0.0f, 1.0f);
                            float fogFactor = t * t * (3.0f - 2.0f * t) * fogStrength;
                            if (qaPlan.snap.fogSceneClass == 2u)
                                fogFactor *= ncW * 0.65f;
                            trans = std::clamp(1.0f - fogFactor, 0.0f, 1.0f);
                        }
                    }
                    fogBuf[dstIdx] = trans;

                    if (qaPlan.hasAoRaw)
                    {
                        const uint32_t ax = std::min<uint32_t>(static_cast<uint32_t>(std::max(0.0f, du * static_cast<float>(qaPlan.aoRawW))), qaPlan.aoRawW - 1u);
                        aoAligned[dstIdx] = aoPtr[size_t(ay) * qaPlan.aoRawW + ax];
                    }
                }
            }

            if (!ps2qa::writeBuffer(fIdx, RQA_SEM_SCENE_RAW, RQA_FMT_RGBA8_UNORM, alignW, alignH,
                                    alignW * 4u, gsScale, dNear, dFar,
                                    RQA_FLAG_TOP_LEFT_ORIGIN | RQA_FLAG_SRGB, rawAligned.data(), rawAligned.size()))
                return false;
            if (!ps2qa::writeBuffer(fIdx, RQA_SEM_FOG_TRANS, RQA_FMT_R32F, alignW, alignH,
                                    alignW * 4u, gsScale, dNear, dFar,
                                    RQA_FLAG_TOP_LEFT_ORIGIN, fogBuf.data(), fogBuf.size() * sizeof(float)))
                return false;
            if (qaPlan.hasAoRaw)
            {
                if (!ps2qa::writeBuffer(fIdx, RQA_SEM_AO_RAW, RQA_FMT_R8_UNORM, alignW, alignH,
                                        alignW, gsScale, dNear, dFar,
                                        RQA_FLAG_TOP_LEFT_ORIGIN, aoAligned.data(), aoAligned.size()))
                    return false;
            }
        }
        else
        {
            const size_t rawBytes = size_t(qaPlan.sceneRawW) * qaPlan.sceneRawH * 4u;
            if (!ps2qa::writeBuffer(fIdx, RQA_SEM_SCENE_RAW, RQA_FMT_RGBA8_UNORM, qaPlan.sceneRawW, qaPlan.sceneRawH,
                                    qaPlan.sceneRawW * 4u, gsScale, dNear, dFar,
                                    RQA_FLAG_TOP_LEFT_ORIGIN | RQA_FLAG_SRGB, sceneRawPtr, rawBytes))
                return false;
            if (qaPlan.hasAoRaw)
            {
                const uint8_t *aoPtr = base + qaPlan.aoRawOffset;
                if (!ps2qa::writeBuffer(fIdx, RQA_SEM_AO_RAW, RQA_FMT_R8_UNORM, qaPlan.aoRawW, qaPlan.aoRawH,
                                        qaPlan.aoRawW, gsScale, dNear, dFar,
                                        RQA_FLAG_TOP_LEFT_ORIGIN, aoPtr, size_t(qaPlan.aoRawW) * qaPlan.aoRawH))
                    return false;
            }
        }

        // 4. native_1x (box-filtered 1x reference when scaled above native resolution)
        const bool wantNative1x = (lastPacket.scale > 1u) || (qaPlan.sceneRawW > 640u) ||
                                  (qaPlan.postOutW != qaPlan.sceneRawW) ||
                                  (qaPlan.sceneRawW <= 640u && qaPlan.finalW > qaPlan.sceneRawW);
        if (wantNative1x)
        {
            const uint32_t sc = std::max(1u, lastPacket.scale);
            const uint32_t natW = std::clamp(lastPacket.nativeWidth > 0u ? lastPacket.nativeWidth : (qaPlan.sceneRawW / sc), 1u, qaPlan.sceneRawW);
            const uint32_t natH = std::clamp(lastPacket.nativeHeight > 0u ? lastPacket.nativeHeight : (qaPlan.sceneRawH / sc), 1u, qaPlan.sceneRawH);
            if (natW == qaPlan.sceneRawW && natH == qaPlan.sceneRawH)
            {
                if (!ps2qa::writeBuffer(fIdx, RQA_SEM_NATIVE_1X, RQA_FMT_RGBA8_UNORM, natW, natH,
                                        natW * 4u, 1.0f, dNear, dFar,
                                        RQA_FLAG_TOP_LEFT_ORIGIN | RQA_FLAG_SRGB, sceneRawPtr, size_t(natW) * natH * 4u))
                    return false;
            }
            else
            {
                std::vector<uint8_t> nat1x(size_t(natW) * natH * 4u);
                for (uint32_t y = 0u; y < natH; ++y)
                {
                    const uint32_t sy0 = (y * qaPlan.sceneRawH) / natH;
                    const uint32_t sy1 = std::max(sy0 + 1u, ((y + 1u) * qaPlan.sceneRawH) / natH);
                    for (uint32_t x = 0u; x < natW; ++x)
                    {
                        const uint32_t sx0 = (x * qaPlan.sceneRawW) / natW;
                        const uint32_t sx1 = std::max(sx0 + 1u, ((x + 1u) * qaPlan.sceneRawW) / natW);
                        uint32_t sumR = 0u, sumG = 0u, sumB = 0u, count = 0u;
                        for (uint32_t sy = sy0; sy < sy1; ++sy)
                        {
                            for (uint32_t sx = sx0; sx < sx1; ++sx)
                            {
                                const uint8_t *p = sceneRawPtr + (size_t(sy) * qaPlan.sceneRawW + sx) * 4u;
                                sumR += p[0];
                                sumG += p[1];
                                sumB += p[2];
                                ++count;
                            }
                        }
                        uint8_t *dst = nat1x.data() + (size_t(y) * natW + x) * 4u;
                        dst[0] = static_cast<uint8_t>((sumR + count / 2u) / count);
                        dst[1] = static_cast<uint8_t>((sumG + count / 2u) / count);
                        dst[2] = static_cast<uint8_t>((sumB + count / 2u) / count);
                        dst[3] = 255u;
                    }
                }
                if (!ps2qa::writeBuffer(fIdx, RQA_SEM_NATIVE_1X, RQA_FMT_RGBA8_UNORM, natW, natH,
                                        natW * 4u, 1.0f, dNear, dFar,
                                        RQA_FLAG_TOP_LEFT_ORIGIN | RQA_FLAG_SRGB, nat1x.data(), nat1x.size()))
                    return false;
            }
        }

        // 5. depth (R32F linearized eye depth or raw GS depth)
        if (qaPlan.hasDepth)
        {
            const uint32_t dFlags = RQA_FLAG_TOP_LEFT_ORIGIN | (qaPlan.depthReverseZ ? RQA_FLAG_REVERSED_Z : 0u);
            const size_t dBytes = size_t(qaPlan.depthW) * qaPlan.depthH * sizeof(float);
            if (!ps2qa::writeBuffer(fIdx, RQA_SEM_DEPTH, RQA_FMT_R32F, qaPlan.depthW, qaPlan.depthH,
                                    qaPlan.depthW * 4u, gsScale, qaPlan.depthNear, qaPlan.depthFar,
                                    dFlags, base + qaPlan.depthOffset, dBytes))
                return false;
        }
        return !ps2qa::hasFailed();
    }

    ps2vk::FrameGraphOutput recordPostProcess(const OutputRect &r, bool fresh, ps2vk::FrameGraphQaSnapshot *qaOut = nullptr)
    {
        if (!sceneValid || (!directScene && !scene))
            return {};
        const VkImage fmvImg = directScene ? VK_NULL_HANDLE : recordFmvScale(r);
        const VkImage baseImg = directScene ? directScene : scene;
        const VkImageView baseView = directScene ? directSceneView : sceneView;
        const VkImage inImg = fmvImg ? fmvImg : baseImg;
        const VkImageView inView = fmvImg ? ((fmvImg == fmvSharp) ? fmvSharpView : fmvOutView) : baseView;
        const uint32_t inW = fmvImg ? fmvOutW : sceneW;
        const uint32_t inH = fmvImg ? fmvOutH : sceneH;
        if (lastFrameGraphView != inView)
        {
            const bool directPingPong =
                (directScene != VK_NULL_HANDLE) && (inView == directSceneView) &&
                (inView == directSceneViewsSeen[0] || inView == directSceneViewsSeen[1]);
            if (!directPingPong)
            {
                frameGraph.notifyInputRecreated();
                if (directScene != VK_NULL_HANDLE && inView == directSceneView)
                {
                    directSceneViewsSeen[1] = directSceneViewsSeen[0];
                    directSceneViewsSeen[0] = inView;
                }
                else
                {
                    directSceneViewsSeen[0] = VK_NULL_HANDLE;
                    directSceneViewsSeen[1] = VK_NULL_HANDLE;
                }
            }
            lastFrameGraphView = inView;
        }
        const uint32_t targetW = static_cast<uint32_t>(std::max(1, static_cast<int32_t>(r.w)));
        const uint32_t targetH = static_cast<uint32_t>(std::max(1, static_cast<int32_t>(r.h)));
        const bool inHasStorage = (fmvImg != VK_NULL_HANDLE) || (!directScene && sceneHasStorage);
        return frameGraph.execute(activeCmd(), inImg, inView, inW, inH, targetW, targetH, lastPacket, fresh,
                                  uiValid ? uiView : VK_NULL_HANDLE,
                                  (!sceneMovie && sceneDepthValid) ? sceneDepthView : VK_NULL_HANDLE,
                                  inHasStorage, curFrame, qaOut);
    }

    void destroyHostBuf(HostBuf &hb)
    {
        if (hb.buf)
            vk.vkDestroyBuffer(device, hb.buf, nullptr);
        if (hb.mem)
            vk.vkFreeMemory(device, hb.mem, nullptr);
        hb = {};
    }

    bool ensureHostBuf(HostBuf &hb, VkDeviceSize bytes, VkBufferUsageFlags usage, bool hostVisible)
    {
        if (hb.buf && bytes <= hb.cap)
            return true;
        destroyHostBuf(hb);
        const VkDeviceSize allocBytes = std::max<VkDeviceSize>(bytes, 256u);
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bi.size = allocBytes;
        bi.usage = usage;
        if (vk.vkCreateBuffer(device, &bi, nullptr, &hb.buf) != VK_SUCCESS)
            return false;
        VkMemoryRequirements req{};
        vk.vkGetBufferMemoryRequirements(device, hb.buf, &req);
        VkPhysicalDeviceMemoryProperties props{};
        vk.vkGetPhysicalDeviceMemoryProperties(physicalDevice, &props);
        const VkMemoryPropertyFlags want = hostVisible
                                               ? (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
                                               : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = UINT32_MAX;
        for (uint32_t i = 0; i < props.memoryTypeCount && ai.memoryTypeIndex == UINT32_MAX; ++i)
            if ((req.memoryTypeBits & (1u << i)) && (props.memoryTypes[i].propertyFlags & want) == want)
                ai.memoryTypeIndex = i;
        if (ai.memoryTypeIndex == UINT32_MAX || vk.vkAllocateMemory(device, &ai, nullptr, &hb.mem) != VK_SUCCESS)
        {
            destroyHostBuf(hb);
            return false;
        }
        vk.vkBindBufferMemory(device, hb.buf, hb.mem, 0);
        if (hostVisible && vk.vkMapMemory(device, hb.mem, 0, allocBytes, 0, &hb.mapped) != VK_SUCCESS)
        {
            destroyHostBuf(hb);
            return false;
        }
        hb.cap = allocBytes;
        return true;
    }

    bool ensureRedrawScene(uint32_t w, uint32_t h)
    {
        if (redrawScene && w <= redrawSceneCapW && h <= redrawSceneCapH)
            return true;
        destroyImage(redrawScene, redrawSceneMemory, redrawSceneView);
        frameGraph.notifyInputRecreated();
        redrawSceneCapW = std::max(w, redrawSceneCapW);
        redrawSceneCapH = std::max(h, redrawSceneCapH);
        redrawSceneInitialized = false;
        if (createImage(redrawSceneCapW, redrawSceneCapH,
                        VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                        redrawScene, redrawSceneMemory, redrawSceneView))
            return true;
        destroyImage(redrawScene, redrawSceneMemory, redrawSceneView);
        return false;
    }

    bool ensureRedrawRaster(uint32_t scale)
    {
        const uint32_t texFilter = static_cast<uint32_t>(
            gsTexFilterByName(ps2cfg::envString("PS2X_TEX_FILTER", "video.tex_filter", "ps2").c_str()));
        const uint32_t texAniso =
            gsClampAnisotropy(ps2cfg::envInt("PS2X_TEX_ANISOTROPY", "video.tex_anisotropy", 1));
        if (redrawRaster && redrawScale == scale)
        {
            if (redrawTexFilter != texFilter || redrawTexAniso != texAniso)
            {
                redrawRaster->setTextureFilter(texFilter, texAniso);
                redrawTexFilter = texFilter;
                redrawTexAniso = texAniso;
            }
            return true;
        }
        redrawRaster.reset();
        destroyRedrawDepthPipeline();
        hdUploadedCache.clear();
        hdWsUploadedCache.clear();
        VkPhysicalDeviceFeatures feats{};
        if (vk.vkGetPhysicalDeviceFeatures)
            vk.vkGetPhysicalDeviceFeatures(physicalDevice, &feats);
        std::string why;
        redrawRaster = gshw::Raster::Create(
            reinterpret_cast<void *>(vk.vkGetInstanceProcAddr), instance, physicalDevice, device, scale,
            1024u, 512u, why, feats.samplerAnisotropy == VK_TRUE, feats.textureCompressionBC == VK_TRUE,
            false, false, texFilter, texAniso);
        if (!redrawRaster)
        {
            std::fprintf(stderr, "[smooth] redraw raster unavailable: %s\n", why.c_str());
            return false;
        }
        redrawScale = scale;
        redrawTexFilter = texFilter;
        redrawTexAniso = texAniso;
        return true;
    }

    void destroyRedrawDepthPipeline()
    {
        if (redrawDepthPipeline)
            vk.vkDestroyPipeline(device, redrawDepthPipeline, nullptr);
        if (redrawDepthPipeLayout)
            vk.vkDestroyPipelineLayout(device, redrawDepthPipeLayout, nullptr);
        redrawDepthPipeline = VK_NULL_HANDLE;
        redrawDepthPipeLayout = VK_NULL_HANDLE;
        redrawDepthFailed = false;
    }

    bool ensureRedrawDepth(uint32_t w, uint32_t h)
    {
        if (redrawDepthImg && w <= redrawDepthCapW && h <= redrawDepthCapH)
            return true;
        destroyImage(redrawDepthImg, redrawDepthMemory, redrawDepthView);
        redrawDepthBoundView = VK_NULL_HANDLE;
        frameGraph.notifyInputRecreated();
        redrawDepthCapW = std::max(w, redrawDepthCapW);
        redrawDepthCapH = std::max(h, redrawDepthCapH);
        redrawDepthInitialized = false;
        if (createImage(redrawDepthCapW, redrawDepthCapH,
                        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                        redrawDepthImg, redrawDepthMemory, redrawDepthView, VK_FORMAT_R32_SFLOAT))
            return true;
        destroyImage(redrawDepthImg, redrawDepthMemory, redrawDepthView);
        redrawDepthCapW = 0u;
        redrawDepthCapH = 0u;
        return false;
    }

    bool ensureRedrawDepthPipeline()
    {
        if (!redrawRaster)
            return false;
        if (redrawDepthPipeline && redrawDepthSet)
        {
            if (redrawDepthBoundView != redrawDepthView && redrawDepthView)
            {
                const VkDescriptorImageInfo ii{VK_NULL_HANDLE, redrawDepthView, VK_IMAGE_LAYOUT_GENERAL};
                VkWriteDescriptorSet wr{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
                wr.dstSet = redrawDepthSet;
                wr.dstBinding = 0u;
                wr.descriptorCount = 1u;
                wr.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
                wr.pImageInfo = &ii;
                vk.vkUpdateDescriptorSets(device, 1u, &wr, 0u, nullptr);
                redrawDepthBoundView = redrawDepthView;
            }
            return true;
        }
        if (redrawDepthFailed)
            return false;
        if (!redrawDepthSetLayout)
        {
            VkDescriptorSetLayoutBinding b{0u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
            VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
            li.bindingCount = 1u;
            li.pBindings = &b;
            if (vk.vkCreateDescriptorSetLayout(device, &li, nullptr, &redrawDepthSetLayout) != VK_SUCCESS)
            {
                redrawDepthFailed = true;
                return false;
            }
        }
        if (!redrawDepthPool)
        {
            const VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u};
            VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
            pi.maxSets = 1u;
            pi.poolSizeCount = 1u;
            pi.pPoolSizes = &ps;
            if (vk.vkCreateDescriptorPool(device, &pi, nullptr, &redrawDepthPool) != VK_SUCCESS)
            {
                redrawDepthFailed = true;
                return false;
            }
            VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
            ai.descriptorPool = redrawDepthPool;
            ai.descriptorSetCount = 1u;
            ai.pSetLayouts = &redrawDepthSetLayout;
            if (vk.vkAllocateDescriptorSets(device, &ai, &redrawDepthSet) != VK_SUCCESS)
            {
                redrawDepthFailed = true;
                return false;
            }
        }
        const VkDescriptorSetLayout layouts[2] = {
            redrawDepthSetLayout,
            reinterpret_cast<VkDescriptorSetLayout>(redrawRaster->colorSetLayout()),
        };
        VkPushConstantRange pc{VK_SHADER_STAGE_COMPUTE_BIT, 0u, 12u * sizeof(uint32_t)};
        VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pli.setLayoutCount = 2u;
        pli.pSetLayouts = layouts;
        pli.pushConstantRangeCount = 1u;
        pli.pPushConstantRanges = &pc;
        if (vk.vkCreatePipelineLayout(device, &pli, nullptr, &redrawDepthPipeLayout) != VK_SUCCESS)
        {
            redrawDepthFailed = true;
            return false;
        }
        VkShaderModule mod = VK_NULL_HANDLE;
        VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smi.codeSize = sizeof(ps2vk_shaders::kGsDepthResolveRedrawSpv);
        smi.pCode = ps2vk_shaders::kGsDepthResolveRedrawSpv;
        if (vk.vkCreateShaderModule(device, &smi, nullptr, &mod) != VK_SUCCESS)
        {
            redrawDepthFailed = true;
            return false;
        }
        VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpi.stage.module = mod;
        cpi.stage.pName = "main";
        cpi.layout = redrawDepthPipeLayout;
        const VkResult res = vk.vkCreateComputePipelines(device, VK_NULL_HANDLE, 1u, &cpi, nullptr, &redrawDepthPipeline);
        vk.vkDestroyShaderModule(device, mod, nullptr);
        if (res != VK_SUCCESS)
        {
            redrawDepthFailed = true;
            return false;
        }
        if (redrawDepthBoundView != redrawDepthView && redrawDepthView)
        {
            const VkDescriptorImageInfo ii{VK_NULL_HANDLE, redrawDepthView, VK_IMAGE_LAYOUT_GENERAL};
            VkWriteDescriptorSet wr{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            wr.dstSet = redrawDepthSet;
            wr.dstBinding = 0u;
            wr.descriptorCount = 1u;
            wr.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            wr.pImageInfo = &ii;
            vk.vkUpdateDescriptorSets(device, 1u, &wr, 0u, nullptr);
            redrawDepthBoundView = redrawDepthView;
        }
        return true;
    }

    void destroySmoothMotion()
    {
        destroyRedrawDepthPipeline();
        if (redrawDepthPool)
            vk.vkDestroyDescriptorPool(device, redrawDepthPool, nullptr);
        if (redrawDepthSetLayout)
            vk.vkDestroyDescriptorSetLayout(device, redrawDepthSetLayout, nullptr);
        redrawDepthPool = VK_NULL_HANDLE;
        redrawDepthSetLayout = VK_NULL_HANDLE;
        redrawDepthSet = VK_NULL_HANDLE;
        redrawDepthBoundView = VK_NULL_HANDLE;
        destroyImage(redrawDepthImg, redrawDepthMemory, redrawDepthView);
        redrawDepthCapW = redrawDepthCapH = 0u;
        redrawDepthValid = false;
        redrawDepthInitialized = false;
        redrawRaster.reset();
        redrawScale = 0u;
        destroyImage(redrawScene, redrawSceneMemory, redrawSceneView);
        destroyHostBuf(redrawSpritesBuf);
        destroyHostBuf(redrawTrisBuf);
        destroyHostBuf(redrawEntriesBuf);
        destroyHostBuf(redrawSlotsBuf);
        destroyHostBuf(redrawDecodesBuf);
        destroyHostBuf(redrawClutStageBuf);
        destroyHostBuf(redrawDummyBuf);
        destroyHostBuf(redrawColorCopyBuf);
        olderPacket = {};
        newerPacket = {};
        olderDrawSeq = 0u;
        newerDrawSeq = 0u;
        smoothFit = {};
        smoothFitReady = false;
        hdUploadedCache.clear();
        hdWsUploadedCache.clear();
        pendingEvictBc7 = pendingEvictRgba = pendingGrow8kBc7 = pendingGrow8kRgba = false;
    }

    bool recordSmoothRedraw(double phaseT)
    {
        const VkCommandBuffer cmd = activeCmd();
        if (!smoothFitReady || !newerPacket.redraw || newerPacket.movie)
            return false;
        const GSRedrawSnapshot &snap = *newerPacket.redraw;
        if (!VkPresenter::isRedrawSnapshotSelfContained(snap))
            return false;
        const uint32_t scale = std::max<uint32_t>(snap.scale, 1u);
        if (snap.width == 0u || snap.height == 0u || snap.vramBuffer == 0u || snap.clutBuffer == 0u)
            return false;
        if (!ensureRedrawRaster(scale))
            return false;
        if (!redrawRaster->target(gshw::kUiColorSlot, false) || !redrawRaster->target(gshw::kUiDepthSlot, true))
            return false;

        const uint32_t maxW = 1024u * scale;
        const uint32_t maxH = 512u * scale;
        const uint32_t copyX = std::min<uint32_t>(snap.originX * scale, maxW);
        const uint32_t copyY = std::min<uint32_t>(snap.originY * scale, maxH);
        const uint32_t outW = std::min<uint32_t>(snap.width * scale, maxW - copyX);
        const uint32_t outH = std::min<uint32_t>(snap.height * scale, maxH - copyY);
        if (outW == 0u || outH == 0u)
            return false;
        if (!ensureRedrawScene(outW, outH))
            return false;

        smoothMatcher.place(snap, olderPacket.camera, newerPacket.camera, smoothFit, phaseT, placedDraws);
        if (placedDraws.empty())
            return false;

        if (!snap.hdPackDir.empty() && (hdPackDir != snap.hdPackDir || hdGameId != snap.hdGameId))
        {
            hdPack = ps2gs::HdTexturePack{};
            redrawRaster->resetHdCache();
            hdUploadedCache.clear();
            hdWsUploadedCache.clear();
            pendingEvictBc7 = pendingEvictRgba = pendingGrow8kBc7 = pendingGrow8kRgba = false;
            hdPackDir = snap.hdPackDir;
            hdGameId = snap.hdGameId;
            ps2gs::HdPackVerifyOptions opts{};
            opts.expectedGameId = snap.hdGameId;
            opts.verifyFiles = false;
            (void)hdPack.load(snap.hdPackDir, opts);
        }

        // Apply pending pool growth or eviction while redrawRaster is idle before recording HD copies into cmd.
        auto clearHostHdCache = [&]() {
            redrawRaster->resetHdCache();
            hdUploadedCache.clear();
            hdWsUploadedCache.clear();
        };
        if (pendingGrow8kBc7 && redrawRaster->growHdPoolTo8k(true))
        {
            pendingGrow8kBc7 = false;
            clearHostHdCache();
        }
        if (pendingGrow8kRgba && redrawRaster->growHdPoolTo8k(false))
        {
            pendingGrow8kRgba = false;
            clearHostHdCache();
        }
        if (pendingEvictBc7 || pendingEvictRgba)
        {
            pendingEvictBc7 = pendingEvictRgba = false;
            clearHostHdCache();
        }

        // Upload any HD textures used in placedDraws not yet cached in redrawRaster.
        bool hdUploadIncomplete = false;
        if (!hdPack.empty())
        {
            std::vector<gshw::HdUpload> uploads;
            std::vector<ps2gs::HdDecodedImage> decodedImgs;
            std::vector<std::vector<gshw::HdMip>> decodedMips;
            struct UploadMeta
            {
                uint64_t key;
                uint32_t origW;
                uint32_t origH;
                bool isWidescreen;
            };
            std::vector<UploadMeta> uploadMeta;
            for (const GSRedrawDraw &d : placedDraws)
            {
                const auto &cache = d.isWidescreen ? hdWsUploadedCache : hdUploadedCache;
                if (d.hdKey == 0u || cache.count(d.hdKey))
                    continue;
                if (std::any_of(uploadMeta.begin(), uploadMeta.end(),
                                [&](const UploadMeta &m) { return m.key == d.hdKey && m.isWidescreen == d.isWidescreen; }))
                    continue;
                ps2gs::HdDecodedImage dec{};
                uint32_t entryOrigW = 1u;
                uint32_t entryOrigH = 1u;
                if (d.isWidescreen)
                {
                    const ps2gs::HdWidescreenEntry *wsEntry = hdPack.findWidescreen(d.hdKey);
                    if (!wsEntry || !hdPack.decodeWidescreenEntry(*wsEntry, dec) || dec.data.empty())
                        continue;
                    entryOrigW = wsEntry->wideW ? wsEntry->wideW : 1u;
                    entryOrigH = wsEntry->origH ? wsEntry->origH : 1u;
                }
                else
                {
                    const ps2gs::HdTextureEntry *entry = hdPack.find(d.hdKey);
                    if (!entry || !hdPack.decodeEntry(*entry, dec) || dec.data.empty())
                        continue;
                    entryOrigW = entry->origW ? entry->origW : 1u;
                    entryOrigH = entry->origH ? entry->origH : 1u;
                }
                uploadMeta.push_back({d.hdKey, entryOrigW, entryOrigH, d.isWidescreen});
                std::vector<gshw::HdMip> mips;
                mips.reserve(dec.mips.size());
                for (const ps2gs::DdsMipSlice &s : dec.mips)
                    mips.push_back({s.width, s.height, s.offset, s.size});
                decodedMips.push_back(std::move(mips));
                decodedImgs.push_back(std::move(dec));
            }
            if (!decodedImgs.empty())
            {
                bool preGrowBc7 = false, preGrowRgba = false;
                for (const auto &dec : decodedImgs)
                {
                    if (dec.width > 4096u || dec.height > 4096u)
                        (dec.format == ps2gs::HdTexFormat::DdsBc7 ? preGrowBc7 : preGrowRgba) = true;
                }
                if (preGrowBc7 && redrawRaster->maxHdTextureDim() > 4096u && redrawRaster->growHdPoolTo8k(true))
                    clearHostHdCache();
                if (preGrowRgba && redrawRaster->maxHdTextureDim() > 4096u && redrawRaster->growHdPoolTo8k(false))
                    clearHostHdCache();

                uploads.resize(decodedImgs.size());
                for (size_t i = 0; i < decodedImgs.size(); ++i)
                {
                    const auto &dec = decodedImgs[i];
                    uploads[i].key = uploadMeta[i].key;
                    uploads[i].origW = uploadMeta[i].origW;
                    uploads[i].origH = uploadMeta[i].origH;
                    uploads[i].hdW = dec.width;
                    uploads[i].hdH = dec.height;
                    uploads[i].mipCount = std::max<uint32_t>(dec.mipCount, 1u);
                    uploads[i].isBc7 = (dec.format == ps2gs::HdTexFormat::DdsBc7);
                    uploads[i].alphaFull255 = (dec.alphaMode == ps2gs::HdAlphaMode::Full_255);
                    uploads[i].rawMinAlpha = dec.rawMinAlpha;
                    uploads[i].rawMaxAlpha = dec.rawMaxAlpha;
                    uploads[i].hasLinearAlphaBleed = dec.hasLinearAlphaBleed;
                    uploads[i].isWidescreen = uploadMeta[i].isWidescreen;
                    uploads[i].data = dec.data.data();
                    uploads[i].dataBytes = dec.data.size();
                    uploads[i].mips = decodedMips[i].empty() ? nullptr : decodedMips[i].data();
                }
                gshw::HdUploadBatchResult upRes{};
                redrawRaster->uploadHdTextures(cmd, 0u, uploads.data(), static_cast<uint32_t>(uploads.size()), upRes);
                for (const gshw::HdUploaded &u : upRes.uploaded)
                    (u.isWidescreen ? hdWsUploadedCache : hdUploadedCache)[u.key] = u.hdId | 0x80000000u;
                if (upRes.needsGrow8k)
                    (upRes.growBc7 ? pendingGrow8kBc7 : pendingGrow8kRgba) = true;
                if (upRes.needsEvict)
                    (upRes.evictBc7 ? pendingEvictBc7 : pendingEvictRgba) = true;
                hdUploadIncomplete = upRes.needsGrow8k || upRes.needsEvict || (upRes.uploaded.size() < uploads.size());
            }
        }

        constexpr size_t kSpriteStride = sizeof(GpuSpriteDraw);
        constexpr size_t kTriStride = sizeof(GpuTriangleDraw);
        static_assert(kSpriteStride <= sizeof(GSRedrawDraw::gpuDraw), "GpuSpriteDraw fits in GSRedrawDraw");
        static_assert(kTriStride <= sizeof(GSRedrawDraw::gpuDraw), "GpuTriangleDraw fits in GSRedrawDraw");
        redrawSpritesCpu.clear();
        redrawTrisCpu.clear();
        redrawEntriesCpu.clear();
        redrawDecodes.clear();
        redrawRuns.clear();

        uint32_t spriteCount = 0u;
        uint32_t triCount = 0u;
        for (const GSRedrawDraw &d : placedDraws)
        {
            if (d.isTriangle)
                ++triCount;
            else
                ++spriteCount;
        }
        redrawSpritesCpu.resize(std::max<size_t>(spriteCount, 1u) * kSpriteStride, 0u);
        redrawTrisCpu.resize(std::max<size_t>(triCount, 1u) * kTriStride, 0u);
        std::vector<uint32_t> spriteSlots(std::max<size_t>(spriteCount, 1u), 0u);
        std::vector<uint32_t> triSlots(std::max<size_t>(triCount, 1u), 0u);
        redrawEntriesCpu.reserve(placedDraws.size());

        struct TexKey
        {
            uint32_t tbp0, texMeta, texDim, decDim, texaPacked, clutSlot;
            bool operator==(const TexKey &o) const
            {
                return tbp0 == o.tbp0 && texMeta == o.texMeta && texDim == o.texDim &&
                       decDim == o.decDim && texaPacked == o.texaPacked && clutSlot == o.clutSlot;
            }
        };
        struct TexKeyHash
        {
            size_t operator()(const TexKey &k) const
            {
                uint64_t h = k.tbp0 * 0x9E3779B97F4A7C15ull;
                h ^= static_cast<uint64_t>(k.texMeta) << 17u;
                h ^= static_cast<uint64_t>(k.texDim) * 0xBF58476D1CE4E5B9ull;
                h ^= static_cast<uint64_t>(k.decDim) * 0xD6E8FEB86659FD93ull;
                h ^= k.texaPacked;
                h ^= static_cast<uint64_t>(k.clutSlot) * 0x94D049BB133111EBull;
                return static_cast<size_t>(h);
            }
        };
        std::unordered_map<TexKey, uint32_t, TexKeyHash> atlasCache;
        std::vector<std::pair<uint32_t, gshw::Decode>> stagedDecodes;
        int32_t atlasX = 0, atlasY = 0, atlasRowH = 0;

        uint32_t sIdx = 0u, tIdx = 0u;
        const int32_t S = static_cast<int32_t>(scale);
        for (const GSRedrawDraw &d : placedDraws)
        {
            uint32_t texSlot = 0u;
            bool usedHd = false;
            const bool isTextured = (d.hwKey & gshw::kKeyTex) != 0;
            if (isTextured)
            {
                const auto &cache = d.isWidescreen ? hdWsUploadedCache : hdUploadedCache;
                auto hdIt = (d.hdKey != 0u) ? cache.find(d.hdKey) : cache.end();
                if (hdIt != cache.end())
                {
                    texSlot = hdIt->second;
                    usedHd = true;
                }
                else
                {
                    if (d.vramTexInvalidated)
                    {
                        if (isSelfFbSpatialFilterDraw(d, snap.psm))
                            continue;
                        return false;
                    }
                    if (hdUploadIncomplete && d.hdKey != 0u)
                        return false;
                    const uint32_t drawClutSlot = (d.clutSnapSlot < snap.clutSlotCount) ? d.clutSnapSlot : 0u;
                    int32_t tw = 1, th = 1;
                    gsRedrawTexExtent(d, tw, th);
                    const uint32_t decDim = (static_cast<uint32_t>(tw) & 0xFFFFu) | (static_cast<uint32_t>(th) << 16u);
                    const TexKey tk{d.tbp0, d.texMeta, d.texDim, decDim, d.texaPacked, drawClutSlot};
                    auto it = atlasCache.find(tk);
                    if (it != atlasCache.end())
                    {
                        texSlot = it->second;
                    }
                    else
                    {
                        if (atlasX + tw > gshw::kAtlasSize)
                        {
                            atlasX = 0;
                            atlasY += atlasRowH;
                            atlasRowH = 0;
                        }
                        if (atlasY + th > gshw::kAtlasSize)
                            return false;
                        stagedDecodes.push_back({drawClutSlot, {atlasX, atlasY, tw, th, d.tbp0, d.texMeta, d.texDim, d.texaPacked, 0u, 0u}});
                        texSlot = static_cast<uint32_t>(atlasX) | (static_cast<uint32_t>(atlasY) << 16u);
                        atlasX += tw;
                        atlasRowH = std::max(atlasRowH, th);
                        atlasCache[tk] = texSlot;
                    }
                }
            }

            uint32_t encodedIdx = 0u;
            if (d.isTriangle)
            {
                void *dst = redrawTrisCpu.data() + size_t(tIdx) * kTriStride;
                std::memcpy(dst, d.gpuDraw, kTriStride);
                if (!usedHd)
                    gshw::clearRedrawSubRect(true, dst);
                triSlots[tIdx] = texSlot;
                encodedIdx = 0x80000000u | tIdx;
                ++tIdx;
            }
            else
            {
                void *dst = redrawSpritesCpu.data() + size_t(sIdx) * kSpriteStride;
                std::memcpy(dst, d.gpuDraw, kSpriteStride);
                if (!usedHd)
                    gshw::clearRedrawSubRect(false, dst);
                spriteSlots[sIdx] = texSlot;
                encodedIdx = sIdx;
                ++sIdx;
            }

            const uint32_t entryIdx = static_cast<uint32_t>(redrawEntriesCpu.size());
            redrawEntriesCpu.push_back(encodedIdx);

            const int32_t sx0 = d.scissorX0 * S;
            const int32_t sy0 = d.scissorY0 * S;
            const int32_t sx1 = (d.scissorX1 + 1) * S;
            const int32_t sy1 = (d.scissorY1 + 1) * S;
            const bool twoPass = ((d.hwKey >> 12) & 3) != 0 || (d.hwKey & gshw::kKeyMsk) != 0;
            if (!twoPass && !redrawRuns.empty() && redrawRuns.back().key == d.hwKey &&
                redrawRuns.back().x0 == sx0 && redrawRuns.back().y0 == sy0 &&
                redrawRuns.back().x1 == sx1 && redrawRuns.back().y1 == sy1 &&
                redrawRuns.back().first + redrawRuns.back().count == entryIdx)
            {
                ++redrawRuns.back().count;
            }
            else
            {
                redrawRuns.push_back({d.hwKey, entryIdx, 1u, sx0, sy0, sx1, sy1});
            }
        }

        if (redrawEntriesCpu.empty() || redrawRuns.empty())
            return false;

        const bool hasMultiClut = std::any_of(stagedDecodes.begin(), stagedDecodes.end(),
                                              [](const auto &p) { return p.first != 0u; });
        if (hasMultiClut)
        {
            std::stable_sort(stagedDecodes.begin(), stagedDecodes.end(),
                             [](const auto &a, const auto &b) { return a.first < b.first; });
        }
        redrawDecodes.reserve(stagedDecodes.size());
        for (const auto &p : stagedDecodes)
            redrawDecodes.push_back(p.second);

        const VkBufferUsageFlags ssboUsage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        const VkDeviceSize neededSlotBytes = (0x100000u + std::max<size_t>(triCount, 1u)) * sizeof(uint32_t);
        const VkDeviceSize neededDecodeBytes = std::max<size_t>(redrawDecodes.size(), 1u) * sizeof(gshw::Decode);
        if (!ensureHostBuf(redrawSpritesBuf, redrawSpritesCpu.size(), ssboUsage, true) ||
            !ensureHostBuf(redrawTrisBuf, redrawTrisCpu.size(), ssboUsage, true) ||
            !ensureHostBuf(redrawEntriesBuf, redrawEntriesCpu.size() * sizeof(uint32_t), ssboUsage, true) ||
            !ensureHostBuf(redrawSlotsBuf, neededSlotBytes, ssboUsage, true) ||
            !ensureHostBuf(redrawDecodesBuf, neededDecodeBytes, ssboUsage, true) ||
            !ensureHostBuf(redrawDummyBuf, 256u, ssboUsage, false) ||
            (hasMultiClut && !ensureHostBuf(redrawClutStageBuf, 1024u,
                                            ssboUsage | VK_BUFFER_USAGE_TRANSFER_DST_BIT, false)) ||
            !ensureHostBuf(redrawColorCopyBuf, VkDeviceSize(outW) * outH * 4u,
                           VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, false))
            return false;

        std::memcpy(redrawSpritesBuf.mapped, redrawSpritesCpu.data(), redrawSpritesCpu.size());
        std::memcpy(redrawTrisBuf.mapped, redrawTrisCpu.data(), redrawTrisCpu.size());
        std::memcpy(redrawEntriesBuf.mapped, redrawEntriesCpu.data(), redrawEntriesCpu.size() * sizeof(uint32_t));
        auto *slotsMapped = static_cast<uint32_t *>(redrawSlotsBuf.mapped);
        std::memcpy(slotsMapped, spriteSlots.data(), spriteSlots.size() * sizeof(uint32_t));
        std::memcpy(slotsMapped + 0x100000u, triSlots.data(), triSlots.size() * sizeof(uint32_t));
        if (!redrawDecodes.empty())
            std::memcpy(redrawDecodesBuf.mapped, redrawDecodes.data(), redrawDecodes.size() * sizeof(gshw::Decode));

        gshw::Buffers bufs{};
        bufs.vram = snap.vramBuffer;
        bufs.clut = hasMultiClut ? reinterpret_cast<uint64_t>(redrawClutStageBuf.buf) : snap.clutBuffer;
        bufs.staging = reinterpret_cast<uint64_t>(redrawDummyBuf.buf);
        bufs.sprites = reinterpret_cast<uint64_t>(redrawSpritesBuf.buf);
        bufs.tris = reinterpret_cast<uint64_t>(redrawTrisBuf.buf);
        bufs.entries = reinterpret_cast<uint64_t>(redrawEntriesBuf.buf);
        bufs.slots = reinterpret_cast<uint64_t>(redrawSlotsBuf.buf);
        bufs.decodes = redrawDecodes.empty() ? reinterpret_cast<uint64_t>(redrawDummyBuf.buf)
                                             : reinterpret_cast<uint64_t>(redrawDecodesBuf.buf);
        bufs.scaleTable = reinterpret_cast<uint64_t>(redrawDummyBuf.buf);
        bufs.scalePool = reinterpret_cast<uint64_t>(redrawDummyBuf.buf);

        const GSRedrawDraw *sceneZDraw = nullptr;
        for (const GSRedrawDraw &pd : placedDraws)
        {
            if (pd.drawTag == GSDrawTag::Scene)
            {
                sceneZDraw = &pd;
                break;
            }
        }
        const GSRedrawDraw &refZDraw = sceneZDraw ? *sceneZDraw : placedDraws.front();
        const uint32_t resolvedZpsm =
            (newerPacket.depth.valid && newerPacket.depth.zpsm != 0u) ? newerPacket.depth.zpsm : refZDraw.zpsm;
        gshw::Batch batch{};
        batch.fbp = snap.displayFbp;
        batch.fbw = std::max<uint32_t>(snap.fbw, 1u);
        batch.fpsm = snap.psm;
        batch.zbp = refZDraw.zbp;
        batch.zpsm = resolvedZpsm;
        batch.z = true;
        batch.clearUi = true;
        batch.x0 = static_cast<int32_t>(snap.originX);
        batch.y0 = static_cast<int32_t>(snap.originY);
        batch.x1 = std::min<int32_t>(batch.x0 + static_cast<int32_t>(snap.width), 1024);
        batch.y1 = std::min<int32_t>(batch.y0 + static_cast<int32_t>(snap.height), 512);
        batch.firstRun = 0u;
        batch.runCount = static_cast<uint32_t>(redrawRuns.size());
        batch.firstDecode = 0u;
        batch.decodeCount = hasMultiClut ? 0u : static_cast<uint32_t>(redrawDecodes.size());
        batch.slot = gshw::kUiColorSlot;
        batch.zslot = gshw::kUiDepthSlot;
        batch.firstLoad = 0u;
        batch.loadCount = 0u;

        if (hasMultiClut)
        {
            for (uint32_t start = 0u; start < static_cast<uint32_t>(stagedDecodes.size());)
            {
                const uint32_t clutSlot = stagedDecodes[start].first;
                uint32_t end = start + 1u;
                while (end < static_cast<uint32_t>(stagedDecodes.size()) && stagedDecodes[end].first == clutSlot)
                    ++end;
                VkMemoryBarrier preCopy{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                preCopy.srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
                preCopy.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT;
                vk.vkCmdPipelineBarrier(cmd,
                                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                            VK_PIPELINE_STAGE_TRANSFER_BIT,
                                        VK_PIPELINE_STAGE_TRANSFER_BIT,
                                        0u, 1u, &preCopy, 0u, nullptr, 0u, nullptr);
                const VkBufferCopy cp{VkDeviceSize(clutSlot) * 1024u, 0u, 1024u};
                vk.vkCmdCopyBuffer(cmd, reinterpret_cast<VkBuffer>(snap.clutBuffer), redrawClutStageBuf.buf, 1u, &cp);
                VkMemoryBarrier postCopy{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                postCopy.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                postCopy.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                vk.vkCmdPipelineBarrier(cmd,
                                        VK_PIPELINE_STAGE_TRANSFER_BIT,
                                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                        0u, 1u, &postCopy, 0u, nullptr, 0u, nullptr);
                redrawRaster->decode(cmd, bufs, redrawDecodes.data(), start, end - start);
                start = end;
            }
        }

        const bool recOk = redrawRaster->record(cmd, bufs, batch, redrawRuns.data(), redrawDecodes.data(), nullptr);
        if (!recOk)
            return false;
        redrawRaster->settle(cmd);
        redrawDepthValid = false;
        if (ps2post::isDepthEffectActive() && !newerPacket.movie && newerPacket.depth.valid &&
            redrawRaster->depthReady(gshw::kUiDepthSlot) && ensureRedrawDepth(outW, outH) && ensureRedrawDepthPipeline())
        {
            redrawRaster->prepareDepthRead(cmd, gshw::kUiDepthSlot);
            const VkImageLayout dFrom = redrawDepthInitialized ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED;
            imageBarrier(vk, cmd, redrawDepthImg, dFrom, VK_IMAGE_LAYOUT_GENERAL,
                         redrawDepthInitialized ? VK_ACCESS_SHADER_READ_BIT : 0u, VK_ACCESS_SHADER_WRITE_BIT,
                         redrawDepthInitialized ? VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
            vk.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, redrawDepthPipeline);
            const VkDescriptorSet dSet = reinterpret_cast<VkDescriptorSet>(redrawRaster->depthSet(gshw::kUiDepthSlot));
            const VkDescriptorSet sets[2] = {redrawDepthSet, dSet};
            vk.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, redrawDepthPipeLayout, 0u, 2u, sets, 0u, nullptr);
            struct RedrawDepthPush
            {
                uint32_t width, height, zbp, fbw, zpsm, originX, originY, field, parity, scale, hasImage, pad;
            } dp{outW, outH, 0u, 10u, batch.zpsm, copyX, copyY, 0u, 0u, 1u, 1u, 0u};
            vk.vkCmdPushConstants(cmd, redrawDepthPipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(dp), &dp);
            vk.vkCmdDispatch(cmd, (outW + 15u) / 16u, (outH + 7u) / 8u, 1u);
            imageBarrier(vk, cmd, redrawDepthImg, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
            redrawDepthInitialized = true;
            redrawDepthValid = true;
            redrawDepthZpsm = batch.zpsm;
        }
        redrawRaster->copyColorToBuffer(cmd, gshw::kUiColorSlot, reinterpret_cast<uint64_t>(redrawColorCopyBuf.buf),
                                        copyX, copyY, outW, outH);

        VkBufferMemoryBarrier bmb{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
        bmb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        bmb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        bmb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bmb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bmb.buffer = redrawColorCopyBuf.buf;
        bmb.offset = 0u;
        bmb.size = VkDeviceSize(outW) * outH * 4u;
        vk.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                0, 0, nullptr, 1, &bmb, 0, nullptr);

        const VkImageLayout from = redrawSceneInitialized ? VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED;
        imageBarrier(vk, cmd, redrawScene, from, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                     VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                     VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
        VkBufferImageCopy reg{};
        reg.bufferRowLength = outW;
        reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        reg.imageExtent = {outW, outH, 1};
        vk.vkCmdCopyBufferToImage(cmd, redrawColorCopyBuf.buf, redrawScene,
                                  VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &reg);
        imageBarrier(vk, cmd, redrawScene, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                     VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                     VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
        redrawSceneInitialized = true;
        redrawSceneW = outW;
        redrawSceneH = outH;
        return true;
    }

    // FMV steps 2/3/5: scales the movie scene into fmvOut (rect size), then optionally sharpens it into fmvSharp.
    // Returns the image holding the filtered movie frame (rect-sized, TRANSFER_SRC), or null for the plain blit.
    VkImage recordFmvScale(const OutputRect &r)
    {
        const VkCommandBuffer cmd = activeCmd();
        const int filter = ps2fmv::scaleFilter();
        const float sharpen = ps2fmv::kSharpenAmounts[ps2fmv::sharpen.load(std::memory_order_relaxed)];
        const bool on = sceneValid && sceneMovie && sceneHasStorage && filter != ps2fmv::Pixel;
        const uint32_t w = static_cast<uint32_t>(r.w), h = static_cast<uint32_t>(r.h);
        const bool run = on && w && h && ensureFmvPipeline() && ensureFmvTarget(w, h, sharpen > 0.0f);
        if (run != fmvLogged)
        {
            std::fprintf(stderr, "[host] FMV scale pass %s (filter=%s %ux%u -> %ux%u deband=%d sharpen=%.2f)\n",
                         run ? "on" : "off", ps2fmv::kScaleNames[filter], sceneW, sceneH, w, h,
                         ps2fmv::deband.load() ? 1 : 0, sharpen);
            fmvLogged = run;
        }
        if (!run)
            return VK_NULL_HANDLE;
        imageBarrier(vk, cmd, scene, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                     VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                     VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        imageBarrier(vk, cmd, fmvOut, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                     VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                     VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        vk.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, fmvPipeline);
        vk.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, fmvLayout, 0, 1, &fmvSet, 0, nullptr);
        const FmvParams params{static_cast<int32_t>(sceneW), static_cast<int32_t>(sceneH), static_cast<int32_t>(w),
                               static_cast<int32_t>(h), static_cast<uint32_t>(filter),
                               ps2fmv::deband.load(std::memory_order_relaxed) ? 1u : 0u, 0.0f};
        vk.vkCmdPushConstants(cmd, fmvLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(params), &params);
        vk.vkCmdDispatch(cmd, (w + 15) / 16, (h + 7) / 8, 1);
        VkImage result = fmvOut;
        if (sharpen > 0.0f)
        {
            // Step 3: RCAS reads fmvOut's neighbours, so it is a second dispatch into fmvSharp.
            imageBarrier(vk, cmd, fmvOut, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
                         VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
            imageBarrier(vk, cmd, fmvSharp, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                         VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
            vk.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, fmvLayout, 0, 1, &fmvSharpenSet, 0,
                                       nullptr);
            const FmvParams sp{static_cast<int32_t>(w), static_cast<int32_t>(h), static_cast<int32_t>(w),
                               static_cast<int32_t>(h), 4u, 0u, sharpen};
            vk.vkCmdPushConstants(cmd, fmvLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(sp), &sp);
            vk.vkCmdDispatch(cmd, (w + 15) / 16, (h + 7) / 8, 1);
            result = fmvSharp;
        }
        imageBarrier(vk, cmd, result, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                     VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
        // The next frame's copy and the dump expect the scene back in TRANSFER_SRC.
        imageBarrier(vk, cmd, scene, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                     VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
        return result;
    }

    void recordLetterbox(VkImage target, const OutputRect &r, const ps2vk::FrameGraphOutput &postOut)
    {
        const VkCommandBuffer cmd = activeCmd();
        imageBarrier(vk, cmd, target, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                     0, VK_ACCESS_TRANSFER_WRITE_BIT,
                     VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
        VkClearColorValue black{};
        black.float32[3] = 1.0f;
        VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vk.vkCmdClearColorImage(cmd, target, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &black, 1, &range);
        if (postOut.image && postOut.view && postOut.width > 0u && postOut.height > 0u &&
            static_cast<int32_t>(r.w) > 0 && static_cast<int32_t>(r.h) > 0)
        {
            dumpSceneImage = postOut.image;
            dumpSceneW = postOut.width;
            dumpSceneH = postOut.height;
            dumpSceneFormat = postOut.format;
            const int32_t x0 = static_cast<int32_t>(r.x);
            const int32_t y0 = static_cast<int32_t>(r.y);
            const float dw = r.w, dh = r.h;
            VkImageBlit blit{};
            blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            blit.srcOffsets[1] = {static_cast<int32_t>(postOut.width),
                                  static_cast<int32_t>(postOut.height), 1};
            blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            blit.dstOffsets[0] = {x0, y0, 0};
            blit.dstOffsets[1] = {x0 + static_cast<int32_t>(dw), y0 + static_cast<int32_t>(dh), 1};
            // Point filtering, as the raylib path drew it; FMV/CRT/wide UI-compose passes already target the output rect (1:1).
            const bool wideScaled = (lastPacket.contentAspect > (4.0f / 3.0f) + 0.01f) &&
                                    (postOut.width != static_cast<uint32_t>(dw) || postOut.height != static_cast<uint32_t>(dh));
            vk.vkCmdBlitImage(cmd, postOut.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, target,
                              VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit,
                              wideScaled ? VK_FILTER_LINEAR : VK_FILTER_NEAREST);
        }
        else
        {
            dumpSceneImage = VK_NULL_HANDLE;
            dumpSceneW = 0u;
            dumpSceneH = 0u;
            dumpSceneFormat = VK_FORMAT_R8G8B8A8_UNORM;
        }
        imageBarrier(vk, cmd, target, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                     VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                     VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT);
    }

    void flushImGuiTextures(ImDrawData *dd)
    {
        if (!dd || !dd->Textures)
            return;
        bool drained = false;
        for (ImTextureData *tex : *dd->Textures)
        {
            if (!tex || tex->Status == ImTextureStatus_OK)
                continue;
            if (tex->Status == ImTextureStatus_WantDestroy && tex->UnusedFrames > 0 && !drained)
            {
                // Skipped-present turbo loops can age UnusedFrames while the other ring slot still samples this texture.
                waitAllFences();
                drained = true;
            }
            ImGui_ImplVulkan_UpdateTexture(tex);
        }
    }

    void recordFinalPresent(uint32_t swapIdx,
                            const OutputRect &r,
                            const ps2vk::FrameGraphOutput &postOut,
                            ImDrawData *drawData,
                            ImDrawData *hudDrawData = nullptr)
    {
        const VkCommandBuffer cmd = activeCmd();
        if (imgui)
        {
            flushImGuiTextures(hudDrawData);
            flushImGuiTextures(drawData);
        }
        const bool hudHasGeom = (hudDrawData && hudDrawData->TotalVtxCount > 0 && imgui);
        const bool renderHud = hudHasGeom;
        const bool renderMenu = (drawData && imgui);
        if (activeHdrFormat == 0)
        {
            recordLetterbox(images[swapIdx], r, postOut);
            VkRenderPassBeginInfo rb{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
            rb.renderPass = renderPass;
            rb.framebuffer = framebuffers[swapIdx];
            rb.renderArea.extent = extent;
            vk.vkCmdBeginRenderPass(cmd, &rb, VK_SUBPASS_CONTENTS_INLINE);
            if (renderHud)
                ImGui_ImplVulkan_RenderDrawData(hudDrawData, cmd);
            if (renderMenu)
                ImGui_ImplVulkan_RenderDrawData(drawData, cmd);
            vk.vkCmdEndRenderPass(cmd);
            return;
        }

        if (!ensureHdrPresentPipeline())
        {
            dumpSceneImage = VK_NULL_HANDLE;
            dumpSceneW = 0u;
            dumpSceneH = 0u;
            dumpSceneFormat = VK_FORMAT_R8G8B8A8_UNORM;
            VkRenderPassBeginInfo hrb{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
            hrb.renderPass = hdrPresentPass;
            hrb.framebuffer = framebuffers[swapIdx];
            hrb.renderArea.extent = extent;
            vk.vkCmdBeginRenderPass(cmd, &hrb, VK_SUBPASS_CONTENTS_INLINE);
            vk.vkCmdEndRenderPass(cmd);
            ps2post::hdrMode.store(static_cast<int>(ps2post::HdrMode::Off), std::memory_order_relaxed);
            ps2post::requestHdrSwapchainRefresh();
            return;
        }

        if (!hdrDummyInitialized)
        {
            imageBarrier(vk, cmd, hdrDummyImg, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                         0u, VK_ACCESS_TRANSFER_WRITE_BIT,
                         VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
            const VkClearColorValue zero{{0.0f, 0.0f, 0.0f, 0.0f}};
            const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            vk.vkCmdClearColorImage(cmd, hdrDummyImg, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero, 1, &range);
            imageBarrier(vk, cmd, hdrDummyImg, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
            hdrDummyInitialized = true;
        }

        const bool hasScene = postOut.image && postOut.view && postOut.width > 0u && postOut.height > 0u &&
                              r.w > 0.0f && r.h > 0.0f;
        if (hasScene)
        {
            dumpSceneImage = postOut.image;
            dumpSceneW = postOut.width;
            dumpSceneH = postOut.height;
            dumpSceneFormat = postOut.format;
            imageBarrier(vk, cmd, postOut.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
        }
        else
        {
            dumpSceneImage = VK_NULL_HANDLE;
            dumpSceneW = 0u;
            dumpSceneH = 0u;
            dumpSceneFormat = VK_FORMAT_R8G8B8A8_UNORM;
        }

        bool hasOverlay = false;
        VkImageView activeOverlayView = hdrDummyView;
        if ((renderHud || renderMenu) && ensureOverlayTarget(extent.width, extent.height))
        {
            const VkClearValue clearZero{{{0.0f, 0.0f, 0.0f, 0.0f}}};
            VkRenderPassBeginInfo orb{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
            orb.renderPass = renderPass;
            orb.framebuffer = overlayFb;
            orb.renderArea.extent = extent;
            orb.clearValueCount = 1u;
            orb.pClearValues = &clearZero;
            vk.vkCmdBeginRenderPass(cmd, &orb, VK_SUBPASS_CONTENTS_INLINE);
            if (renderHud)
                ImGui_ImplVulkan_RenderDrawData(hudDrawData, cmd);
            if (renderMenu)
                ImGui_ImplVulkan_RenderDrawData(drawData, cmd);
            vk.vkCmdEndRenderPass(cmd);
            hasOverlay = (renderMenu || hudHasGeom);
            activeOverlayView = hasOverlay ? overlayView : hdrDummyView;
        }

        const VkImageView activeSceneView = hasScene ? postOut.view : hdrDummyView;
        const VkDescriptorSet activeHdrSet = hdrPresentSets[curFrame];
        {
            const VkDescriptorImageInfo imgs[2] = {
                {hdrPresentSampler, activeSceneView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                {hdrPresentSampler, activeOverlayView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
            };
            VkWriteDescriptorSet wr[2]{};
            for (uint32_t i = 0u; i < 2u; ++i)
            {
                wr[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                wr[i].dstSet = activeHdrSet;
                wr[i].dstBinding = i;
                wr[i].descriptorCount = 1u;
                wr[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                wr[i].pImageInfo = &imgs[i];
            }
            vk.vkUpdateDescriptorSets(device, 2u, wr, 0u, nullptr);
        }

        VkRenderPassBeginInfo hrb{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
        hrb.renderPass = hdrPresentPass;
        hrb.framebuffer = framebuffers[swapIdx];
        hrb.renderArea.extent = extent;
        vk.vkCmdBeginRenderPass(cmd, &hrb, VK_SUBPASS_CONTENTS_INLINE);

        const VkViewport vp{0.0f, 0.0f, static_cast<float>(extent.width), static_cast<float>(extent.height), 0.0f, 1.0f};
        const VkRect2D sc{{0, 0}, extent};
        vk.vkCmdSetViewport(cmd, 0u, 1u, &vp);
        vk.vkCmdSetScissor(cmd, 0u, 1u, &sc);
        vk.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, hdrPresentPipeline);
        vk.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, hdrPresentPipeLayout, 0u, 1u, &activeHdrSet, 0u, nullptr);

        uint32_t backingW = hasScene ? postOut.width : 1u;
        uint32_t backingH = hasScene ? postOut.height : 1u;
        if (hasScene)
        {
            if (postOut.image == scene)
            {
                backingW = std::max(sceneCapW, 1u);
                backingH = std::max(sceneCapH, 1u);
            }
            else if (postOut.image == directScene)
            {
                backingW = std::max(directSceneCapW, 1u);
                backingH = std::max(directSceneCapH, 1u);
            }
            else if (postOut.image == redrawScene)
            {
                backingW = std::max(redrawSceneCapW, 1u);
                backingH = std::max(redrawSceneCapH, 1u);
            }
        }
        const float paper = ps2post::effectiveHdrPaperNits() / 80.0f;
        const float effPeak = ps2post::effectiveHdrPeakNits() / 80.0f;
        const float dispPeak = std::max(ps2post::hdrDisplayPeakNits.load(std::memory_order_relaxed) / 80.0f, paper);
        const bool dyn = ps2post::hdrDynamic.load(std::memory_order_relaxed);
        const bool sceneLinear = hasScene && (postOut.format == VK_FORMAT_R16G16B16A16_SFLOAT);
        const bool wantShoulder = ps2post::hdrDisplayCapable.load(std::memory_order_relaxed) &&
                                  (dyn || effPeak > dispPeak * 1.001f ||
                                   (sceneLinear && ps2post::isHdrGradingActive() && effPeak > paper * 1.001f));
        const float shoulder = wantShoulder ? dispPeak : 0.0f;
        const bool gamma22 = ps2post::hdrGamma22.load(std::memory_order_relaxed);
        const bool scaledToRect = hasScene &&
                                  (postOut.width != static_cast<uint32_t>(std::max(1, static_cast<int32_t>(r.w))) ||
                                   postOut.height != static_cast<uint32_t>(std::max(1, static_cast<int32_t>(r.h))));
        const bool wideScaled = (lastPacket.contentAspect > (4.0f / 3.0f) + 0.01f) && scaledToRect;
        const bool useNearest = scaledToRect && !wideScaled;

        const HdrPresentPush push{
            {hasScene ? (r.x / static_cast<float>(extent.width)) : 0.0f,
             hasScene ? (r.y / static_cast<float>(extent.height)) : 0.0f,
             hasScene ? (r.w / static_cast<float>(extent.width)) : 0.0f,
             hasScene ? (r.h / static_cast<float>(extent.height)) : 0.0f},
            {hasScene ? (static_cast<float>(postOut.width) / static_cast<float>(backingW)) : 1.0f,
             hasScene ? (static_cast<float>(postOut.height) / static_cast<float>(backingH)) : 1.0f,
             0.5f / static_cast<float>(backingW),
             0.5f / static_cast<float>(backingH)},
            paper,
            shoulder,
            (gamma22 ? 1u : 0u) | (sceneLinear ? 2u : 0u) | ((activeHdrFormat == 2) ? 4u : 0u) |
                (hasOverlay ? 8u : 0u) | (useNearest ? 16u : 0u),
            0u,
        };
        vk.vkCmdPushConstants(cmd, hdrPresentPipeLayout, VK_SHADER_STAGE_FRAGMENT_BIT, 0u, sizeof(push), &push);
        vk.vkCmdDraw(cmd, 3u, 1u, 0u, 0u);
        vk.vkCmdEndRenderPass(cmd);

        if (hasScene)
        {
            imageBarrier(vk, cmd, postOut.image, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                         VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
        }
    }

    bool submitFrame(uint32_t swapIdx, bool dump)
    {
        PresenterFrameSlot &s = frames[curFrame];
        const VkResult endRes = vk.vkEndCommandBuffer(s.cmd);
        VkResult subRes = endRes;
        if (endRes == VK_SUCCESS)
        {
            const VkPipelineStageFlags waitStage =
                VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            si.waitSemaphoreCount = 1;
            si.pWaitSemaphores = &s.acquired;
            si.pWaitDstStageMask = &waitStage;
            si.commandBufferCount = 1;
            si.pCommandBuffers = &s.cmd;
            si.signalSemaphoreCount = 1;
            si.pSignalSemaphores = &renderDone[swapIdx];
            vk.vkResetFences(device, 1, &s.fence);
            subRes = vk.vkQueueSubmit(queue, 1, &si, s.fence);
        }
        if (endRes != VK_SUCCESS || subRes != VK_SUCCESS)
        {
            std::fprintf(stderr, "[host] present submit failed (end=%d submit=%d)\n",
                         static_cast<int>(endRes), static_cast<int>(subRes));
            if (dump)
                freeDump();
            return false;
        }
        s.inFlight = true;
        curFrame = (curFrame + 1u) % kPresenterFrames;
        return true;
    }
};

std::string readDumpRequest(const char *path)
{
    std::FILE *f = std::fopen(path, "rb");
    if (!f)
        return {};
    char prefix[512]{};
    const bool ok = std::fgets(prefix, sizeof(prefix), f) != nullptr;
    std::fclose(f);
    prefix[std::strcspn(prefix, "\r\n")] = 0;
    if (!ok || !prefix[0])
        std::remove(path);
    return prefix;
}

VkPresenter::VkPresenter() : m(std::make_unique<Impl>()) {}
VkPresenter::~VkPresenter() { shutdown(); }

bool VkPresenter::init(SDL_Window *window, const GSHostGpuContext &ctx, bool vsync, std::string &error)
{
    Impl &p = *m;
    p.window = window;
    p.instance = static_cast<VkInstance>(ctx.instance);
    p.physicalDevice = static_cast<VkPhysicalDevice>(ctx.physicalDevice);
    p.device = static_cast<VkDevice>(ctx.device);
    p.queue = static_cast<VkQueue>(ctx.queue);
    p.queueFamily = ctx.queueFamily;
    p.queueLock = ctx.queueLock;
    p.pipelinedPresent = ctx.pipelinedPresent;
    p.vsync = vsync;
    if (const char *dump = std::getenv("PS2X_PRESENT_DUMP"); dump && *dump)
    {
        const char *at = std::getenv("PS2X_PRESENT_DUMP_AT");
        p.dumpPrefix = dump;
        p.dumpAt = (at && *at) ? std::strtoull(at, nullptr, 10) : 600u;
    }
    if (const char *req = std::getenv("PS2X_PRESENT_DUMP_REQ"); req && *req)
    {
        p.dumpReq = req;
        if (!p.dumpAt)
            p.dumpAt = UINT64_MAX; // never reached: only enables the transfer-source swapchain the dump needs
    }
    if (!ctx.swapchainEnabled || !p.instance || !p.device || !p.queue)
    {
        error = "GS Vulkan device has no swapchain support";
        return false;
    }
    if (!p.load(ctx.getInstanceProcAddr))
    {
        error = "missing Vulkan surface/swapchain entry points";
        return false;
    }
    if (!SDL_Vulkan_CreateSurface(window, p.instance, nullptr, &p.surface))
    {
        error = std::string("SDL_Vulkan_CreateSurface: ") + SDL_GetError();
        return false;
    }
    // The GS picks its queue family; the blits and the ImGui render pass also need graphics.
    uint32_t familyCount = 0;
    p.vk.vkGetPhysicalDeviceQueueFamilyProperties(p.physicalDevice, &familyCount, nullptr);
    std::vector<VkQueueFamilyProperties> families(familyCount);
    p.vk.vkGetPhysicalDeviceQueueFamilyProperties(p.physicalDevice, &familyCount, families.data());
    if (p.queueFamily >= familyCount || !(families[p.queueFamily].queueFlags & VK_QUEUE_GRAPHICS_BIT))
    {
        error = "GS queue family has no graphics support";
        return false;
    }
    VkBool32 supported = VK_FALSE;
    p.vk.vkGetPhysicalDeviceSurfaceSupportKHR(p.physicalDevice, p.queueFamily, p.surface, &supported);
    if (!supported)
    {
        error = "GS queue family cannot present to the window";
        return false;
    }

    uint32_t count = 0;
    p.vk.vkGetPhysicalDeviceSurfaceFormatsKHR(p.physicalDevice, p.surface, &count, nullptr);
    p.surfaceFormats.resize(count);
    p.vk.vkGetPhysicalDeviceSurfaceFormatsKHR(p.physicalDevice, p.surface, &count, p.surfaceFormats.data());
    if (p.surfaceFormats.empty())
    {
        error = "surface reports no formats";
        return false;
    }
    p.selectSwapchainFormat();

    p.vk.vkGetPhysicalDeviceSurfacePresentModesKHR(p.physicalDevice, p.surface, &count, nullptr);
    std::vector<VkPresentModeKHR> modes(count);
    p.vk.vkGetPhysicalDeviceSurfacePresentModesKHR(p.physicalDevice, p.surface, &count, modes.data());
    auto has = [&](VkPresentModeKHR mode) { return std::find(modes.begin(), modes.end(), mode) != modes.end(); };
    p.hasImmediate = has(VK_PRESENT_MODE_IMMEDIATE_KHR);
    p.hasMailbox = has(VK_PRESENT_MODE_MAILBOX_KHR);
    const char *turboEnv = std::getenv("PS2X_TURBO");
    const bool preferImmediate = (turboEnv && *turboEnv && std::strcmp(turboEnv, "0") != 0);
    if (preferImmediate && p.hasImmediate)
        p.unsyncedMode = VK_PRESENT_MODE_IMMEDIATE_KHR;
    else if (p.hasMailbox)
        p.unsyncedMode = VK_PRESENT_MODE_MAILBOX_KHR;
    else if (p.hasImmediate)
        p.unsyncedMode = VK_PRESENT_MODE_IMMEDIATE_KHR;
    p.presentMode = vsync ? VK_PRESENT_MODE_FIFO_KHR : p.unsyncedMode;

    if (!p.ensureRenderPasses())
    {
        error = "vkCreateRenderPass failed";
        return false;
    }

    VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pi.queueFamilyIndex = p.queueFamily;
    VkCommandBufferAllocateInfo ci{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    for (uint32_t i = 0u; i < Impl::kPresenterFrames; ++i)
    {
        auto &slot = p.frames[i];
        if (p.vk.vkCreateCommandPool(p.device, &pi, nullptr, &slot.pool) != VK_SUCCESS ||
            (ci.commandPool = slot.pool, ci.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, ci.commandBufferCount = 1,
             p.vk.vkAllocateCommandBuffers(p.device, &ci, &slot.cmd) != VK_SUCCESS) ||
            p.vk.vkCreateSemaphore(p.device, &si, nullptr, &slot.acquired) != VK_SUCCESS ||
            p.vk.vkCreateFence(p.device, &fi, nullptr, &slot.fence) != VK_SUCCESS)
        {
            error = "presenter command/sync objects failed";
            return false;
        }
    }
    p.curFrame = 0u;
    if (!p.frameGraph.init(ctx))
        std::fprintf(stderr, "[host] frame graph unavailable; post-processing disabled\n");
    else
        p.frameGraph.setWaitIdleCallback([&p]() { p.waitAllFences(); });
    m_resizePending = true;
    std::fprintf(stderr, "[host] Vulkan swapchain format=%d colorspace=%d hdr=%d (scRGB=%d HDR10=%d disp=%d) present_mode=%d vsync=%d\n",
                 static_cast<int>(p.format.format), static_cast<int>(p.format.colorSpace), p.activeHdrFormat,
                 ps2post::hdrScRgbSupported.load(std::memory_order_relaxed) ? 1 : 0,
                 ps2post::hdrHdr10Supported.load(std::memory_order_relaxed) ? 1 : 0,
                 ps2post::hdrDisplayCapable.load(std::memory_order_relaxed) ? 1 : 0,
                 static_cast<int>(p.presentMode), vsync ? 1 : 0);
    return true;
}

void VkPresenter::shutdown()
{
    if (!m || !m->device)
        return;
    Impl &p = *m;
    p.waitAllFences();
    {
        auto lock = p.lockQueue();
        p.vk.vkQueueWaitIdle(p.queue);
    }
    imguiShutdown();
    p.destroySwapchainViews();
    if (p.swapchain)
        p.vk.vkDestroySwapchainKHR(p.device, p.swapchain, nullptr);
    if (p.surface)
        p.vk.vkDestroySurfaceKHR(p.instance, p.surface, nullptr);
    p.destroyFmv();
    p.destroySmoothMotion();
    p.destroyHdrPresentResources();
    p.destroyUiRingResources();
    p.destroyHostBuf(p.qaStagingBuf);
    p.frameGraph.shutdown();
    p.destroyImage(p.scene, p.sceneMemory, p.sceneView);
    p.destroyImage(p.uiImg, p.uiMemory, p.uiView);
    p.destroyImage(p.sceneDepthImg, p.sceneDepthMemory, p.sceneDepthView);
    if (p.renderPass)
        p.vk.vkDestroyRenderPass(p.device, p.renderPass, nullptr);
    ps2post::hdrActive.store(false, std::memory_order_relaxed);
    ps2post::hdrActiveFormat.store(0, std::memory_order_relaxed);
    ps2post::swapchainOpaqueAlpha.store(true, std::memory_order_relaxed);
    for (uint32_t i = 0u; i < Impl::kPresenterFrames; ++i)
    {
        auto &slot = p.frames[i];
        if (slot.fence)
            p.vk.vkDestroyFence(p.device, slot.fence, nullptr);
        if (slot.acquired)
            p.vk.vkDestroySemaphore(p.device, slot.acquired, nullptr);
        if (slot.pool)
            p.vk.vkDestroyCommandPool(p.device, slot.pool, nullptr);
    }
    m = std::make_unique<Impl>();
}

void VkPresenter::waitFrame()
{
    if (m && m->device)
    {
        if (m->pipelinedPresent)
            m->waitCurrentSlotFence();
        else
            m->waitAllFences();
    }
}

void VkPresenter::present(const FramePacket *packet, ImDrawData *imgui, ImDrawData *gameHud)
{
    Impl &p = *m;
    if (!p.device)
        return;
    p.waitCurrentSlotFence();
    if (packet)
    {
        // A new GS present may rotate or retire prior direct PresentImage handles; clear before any early return.
        if (p.directScene != VK_NULL_HANDLE)
            p.sceneValid = false;
        p.directScene = VK_NULL_HANDLE;
        p.directSceneView = VK_NULL_HANDLE;
        p.directSceneCapW = 0u;
        p.directSceneCapH = 0u;
    }
    if (m_resizePending || !p.swapchain ||
        p.hdrSwapchainEpochObserved != ps2post::hdrSwapchainEpoch.load(std::memory_order_acquire))
    {
        if (!p.createSwapchain())
            return; // minimized; the scene copy waits for the next fresh field
        m_resizePending = false;
    }

    uint32_t index = 0;
    auto &slot = p.frames[p.curFrame];
    VkResult r = p.vk.vkAcquireNextImageKHR(p.device, p.swapchain, UINT64_MAX, slot.acquired, VK_NULL_HANDLE, &index);
    if (r == VK_ERROR_OUT_OF_DATE_KHR)
    {
        m_resizePending = true;
        return;
    }
    if (r == VK_SUBOPTIMAL_KHR)
        m_resizePending = true;
    else if (r != VK_SUCCESS)
        return;

    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    p.vk.vkBeginCommandBuffer(slot.cmd, &bi);
    const bool fresh = packet && *packet;
    if (fresh)
    {
        const bool needSceneStorage = packet->movie || p.frameGraph.inputNeedsStorage(*packet);
        if (!needSceneStorage && packet->color.image != 0u && packet->color.imageView != 0u)
        {
            p.directScene = reinterpret_cast<VkImage>(packet->color.image);
            p.directSceneView = reinterpret_cast<VkImageView>(packet->color.imageView);
            p.directSceneCapW = std::max(packet->color.imageCapW, packet->color.width);
            p.directSceneCapH = std::max(packet->color.imageCapH, packet->color.height);
            p.lastPacket = *packet;
            p.lastPacket.color.mapped = nullptr;
            p.sceneMovie = false;
            p.sceneW = packet->color.width;
            p.sceneH = packet->color.height;
            p.sceneValid = true;
            p.recordAuxCopies(*packet);
        }
        else if (p.ensureScene(packet->color.width, packet->color.height, needSceneStorage))
        {
            p.recordSceneCopy(*packet);
        }
        if (ps2post::smoothMotion.load(std::memory_order_relaxed) && packet->redraw)
        {
            if (packet->redraw->drawSequence != p.newerDrawSeq)
            {
                p.olderPacket = std::move(p.newerPacket);
                p.olderDrawSeq = p.newerDrawSeq;
                p.newerPacket = *packet;
                p.newerPacket.color.mapped = nullptr;
                p.newerDrawSeq = packet->redraw->drawSequence;
                if (p.olderPacket.redraw && p.newerPacket.redraw && !p.olderPacket.movie && !p.newerPacket.movie)
                {
                    bool eligible = false;
                    uint32_t eligFail = 0u;
                    if (p.olderPacket.redraw->hasTruncatedDraws || p.newerPacket.redraw->hasTruncatedDraws)
                    {
                        eligFail = 1u;
                    }
                    else
                    {
                        eligible = VkPresenter::isRedrawSnapshotSelfContained(*p.olderPacket.redraw) &&
                                   VkPresenter::isRedrawSnapshotSelfContained(*p.newerPacket.redraw);
                        if (!eligible)
                            eligFail = 2u;
                    }
                    if (eligible)
                    {
                        p.smoothFit = p.smoothMatcher.fit(*p.olderPacket.redraw, *p.newerPacket.redraw,
                                                          p.olderPacket.camera, p.newerPacket.camera);
                        // Require either a solved 3D camera fit or enough paired draws to avoid re-drawing minimal static splashes.
                        p.smoothFitReady = p.smoothFit.ok && (p.smoothFit.hasCameraFit || p.smoothFit.matchedPairs >= 8u);
                    }
                    else
                    {
                        p.smoothFit = {};
                        p.smoothFitReady = false;
                    }
                    static const bool s_smoothLog = [] { const char *v = std::getenv("PS2X_SMOOTH_LOG"); return v && *v && *v != '0'; }();
                    if (s_smoothLog)
                    {
                        std::fprintf(stderr, "[smooth] fit ok=%d cam=%d matched=%u inliers=%u angle=%.2f trans=%.2f draws=%zu disp=0x%x->0x%x elig=%d fail=%u\n",
                                     p.smoothFitReady ? 1 : 0, p.smoothFit.hasCameraFit ? 1 : 0,
                                     p.smoothFit.matchedPairs, p.smoothFit.inlierPairs,
                                     p.smoothFit.camAngleDeg, p.smoothFit.camTrans, p.newerPacket.redraw->draws.size(),
                                     p.olderPacket.redraw->displayFbp, p.newerPacket.redraw->displayFbp,
                                     eligible ? 1 : 0, eligFail);
                    }
                }
                else
                {
                    p.smoothFitReady = false;
                }
            }
        }
        else
        {
            p.smoothFitReady = false;
        }
    }
    else if (packet)
        p.sceneValid = false; // a latched tick without a field shows black, as the raylib path did
    const float targetAspect = (p.lastPacket.contentAspect > 0.1f) ? p.lastPacket.contentAspect : (4.0f / 3.0f);
    const bool hasSceneImg = p.sceneValid && (p.directScene != VK_NULL_HANDLE || p.scene != VK_NULL_HANDLE);
    const OutputRect rect = hasSceneImg
                                ? letterboxAspect(static_cast<float>(p.extent.width), static_cast<float>(p.extent.height), targetAspect)
                                : OutputRect{};
    uint32_t qaFrameIdx = 0u;
    const bool wantQaVideo = hasSceneImg && ps2qa::wantsVideoFrame(qaFrameIdx);
    ps2vk::FrameGraphQaSnapshot qaSnap{};
    const ps2vk::FrameGraphOutput postOut = p.recordPostProcess(rect, fresh, wantQaVideo ? &qaSnap : nullptr);

    // Shared queue: ImGui's texture uploads submit on it too, so hold the lock from here.
    auto lock = p.lockQueue();
    p.recordFinalPresent(index, rect, postOut, imgui, gameHud);
    const bool dumpNow = p.dumpAt && ++p.presentCount == p.dumpAt;
    // dumpAt is zero when the swapchain cannot be read back. A request that cannot be served this present
    // (no scene, no host memory) stays in its file for the next one.
    const std::string request =
        (!dumpNow && p.dumpAt && !p.dumpReq.empty()) ? readDumpRequest(p.dumpReq.c_str()) : std::string();
    const bool dump = (dumpNow || !request.empty()) && hasSceneImg && p.recordDump(p.images[index]);
    if (dumpNow && !dump)
        std::fprintf(stderr, "[host] present dump skipped at present %llu (no scene or no host memory)\n",
                     static_cast<unsigned long long>(p.presentCount));
    const bool hasImGuiOverlay = p.imgui && ((gameHud && gameHud->TotalVtxCount > 0) || (imgui && imgui->TotalVtxCount > 0));
    const bool qaRecorded = wantQaVideo && p.recordQaDump(p.images[index], rect, postOut, qaSnap, qaFrameIdx, hasImGuiOverlay);
    if (wantQaVideo && !qaRecorded && !ps2qa::hasFailed())
        ps2qa::fail("QA dump capture failed while recording GPU readback");
    if (!p.submitFrame(index, dump))
    {
        if (qaRecorded)
            ps2qa::fail("QA dump capture failed: vkQueueSubmit failed");
        return;
    }

    VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
    pi.waitSemaphoreCount = 1;
    pi.pWaitSemaphores = &p.renderDone[index];
    pi.swapchainCount = 1;
    pi.pSwapchains = &p.swapchain;
    pi.pImageIndices = &index;
    r = p.vk.vkQueuePresentKHR(p.queue, &pi);
    lock = {}; // writeDump waits on the fence; the queue is free again
    if (dump)
    {
        p.writeDump(request.empty() ? p.dumpPrefix : request);
        if (!request.empty())
            std::remove(p.dumpReq.c_str());
    }
    if (qaRecorded)
    {
        const bool qaOk = p.writeQaDump();
        if (qaOk && !ps2qa::hasFailed())
            ps2qa::onFramePresented(true);
    }
    else if (hasSceneImg && ps2qa::isEnabled())
    {
        ps2qa::onFramePresented(false);
    }
    if (r == VK_ERROR_OUT_OF_DATE_KHR || r == VK_SUBOPTIMAL_KHR)
        m_resizePending = true;
}

bool VkPresenter::isRedrawSnapshotSelfContained(const GSRedrawSnapshot &snap)
{
    if (snap.width == 0u || snap.height == 0u || snap.draws.empty() || snap.hasTruncatedDraws)
        return false;
    constexpr int kGrid = 16;
    uint64_t cov[4]{};
    uint32_t coveredCount = 0u;
    const float ox = static_cast<float>(snap.originX);
    const float oy = static_cast<float>(snap.originY);
    const float invW = static_cast<float>(kGrid) / static_cast<float>(snap.width);
    const float invH = static_cast<float>(kGrid) / static_cast<float>(snap.height);

    for (const GSRedrawDraw &d : snap.draws)
    {
        if (d.vramTexInvalidated && d.hdKey == 0u)
        {
            if (!isSelfFbSpatialFilterDraw(d, snap.psm))
                return false;
        }
        if (coveredCount >= 192u)
            continue;

        // Require non-blended RGB writes without alpha-test discard so retained-framebuffer
        // overlays and blended fades never clear and blank the screen.
        const int blend = d.hwKey & 3;
        const int rgbMask = (d.hwKey >> 2) & 7;
        const bool msk = (d.hwKey & gshw::kKeyMsk) != 0;
        const bool hasTex = (d.hwKey & gshw::kKeyTex) != 0;
        const bool alphaTest = ((d.hwKey >> 9) & 1) != 0;
        if (blend != 0 || rgbMask != 7 || msk || (hasTex && alphaTest))
            continue;

        const float sx0 = std::max(ox, static_cast<float>(d.scissorX0));
        const float sy0 = std::max(oy, static_cast<float>(d.scissorY0));
        const float sx1 = std::min(ox + static_cast<float>(snap.width), static_cast<float>(d.scissorX1 + 1));
        const float sy1 = std::min(oy + static_cast<float>(snap.height), static_cast<float>(d.scissorY1 + 1));
        if (sx1 <= sx0 || sy1 <= sy0)
            continue;

        auto markCell = [&](int r, int c) {
            const uint32_t bit = static_cast<uint32_t>(r * kGrid + c);
            const uint64_t mask = 1ull << (bit & 63u);
            if ((cov[bit >> 6u] & mask) == 0ull)
            {
                cov[bit >> 6u] |= mask;
                ++coveredCount;
            }
        };

        if (!d.isTriangle)
        {
            const float x0 = std::max(sx0, std::min(d.origX[0], d.origX[1]));
            const float x1 = std::min(sx1, std::max(d.origX[0], d.origX[1]));
            const float y0 = std::max(sy0, std::min(d.origY[0], d.origY[1]));
            const float y1 = std::min(sy1, std::max(d.origY[0], d.origY[1]));
            if (x1 <= x0 || y1 <= y0)
                continue;
            const int c0 = std::clamp(static_cast<int>(std::ceil((x0 - ox) * invW - 0.5f)), 0, kGrid);
            const int c1 = std::clamp(static_cast<int>(std::floor((x1 - ox) * invW - 0.5f)), -1, kGrid - 1);
            const int r0 = std::clamp(static_cast<int>(std::ceil((y0 - oy) * invH - 0.5f)), 0, kGrid);
            const int r1 = std::clamp(static_cast<int>(std::floor((y1 - oy) * invH - 0.5f)), -1, kGrid - 1);
            for (int r = r0; r <= r1; ++r)
                for (int c = c0; c <= c1; ++c)
                    markCell(r, c);
        }
        else
        {
            const float ax = d.origX[0], ay = d.origY[0];
            const float bx = d.origX[1], by = d.origY[1];
            const float cx = d.origX[2], cy = d.origY[2];
            const float area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
            if (std::fabs(area) < 0.01f)
                continue;
            const float minX = std::max(sx0, std::min({ax, bx, cx}));
            const float maxX = std::min(sx1, std::max({ax, bx, cx}));
            const float minY = std::max(sy0, std::min({ay, by, cy}));
            const float maxY = std::min(sy1, std::max({ay, by, cy}));
            if (maxX <= minX || maxY <= minY)
                continue;
            const int c0 = std::clamp(static_cast<int>(std::floor((minX - ox) * invW)), 0, kGrid - 1);
            const int c1 = std::clamp(static_cast<int>(std::floor((maxX - ox) * invW)), 0, kGrid - 1);
            const int r0 = std::clamp(static_cast<int>(std::floor((minY - oy) * invH)), 0, kGrid - 1);
            const int r1 = std::clamp(static_cast<int>(std::floor((maxY - oy) * invH)), 0, kGrid - 1);
            const float invArea = 1.0f / area;
            for (int r = r0; r <= r1; ++r)
            {
                const float py = oy + (static_cast<float>(r) + 0.5f) / invH;
                for (int c = c0; c <= c1; ++c)
                {
                    const uint32_t bit = static_cast<uint32_t>(r * kGrid + c);
                    const uint64_t mask = 1ull << (bit & 63u);
                    if ((cov[bit >> 6u] & mask) != 0ull)
                        continue;
                    const float px = ox + (static_cast<float>(c) + 0.5f) / invW;
                    const float w0 = ((px - ax) * (by - ay) - (py - ay) * (bx - ax)) * invArea;
                    const float w1 = ((px - bx) * (cy - by) - (py - by) * (cx - bx)) * invArea;
                    const float w2 = 1.0f - w0 - w1;
                    if (w0 >= -1e-4f && w1 >= -1e-4f && w2 >= -1e-4f)
                        markCell(r, c);
                }
            }
        }
    }
    return coveredCount >= 192u;
}

bool VkPresenter::canInterpolate(uint64_t &outVsyncTick, uint64_t &outDrawSequence) const
{
    if (!m || !m->device || !m->newerPacket.redraw)
        return false;
    outVsyncTick = m->newerPacket.vsyncTick;
    outDrawSequence = m->newerPacket.redraw->drawSequence;
    return m->smoothFitReady && !m->newerPacket.movie && !m->olderPacket.movie;
}

void VkPresenter::resetSmoothMotion()
{
    if (!m)
        return;
    m->olderPacket = {};
    m->newerPacket = {};
    m->olderDrawSeq = 0u;
    m->newerDrawSeq = 0u;
    m->smoothFit = {};
    m->smoothFitReady = false;
}

bool VkPresenter::presentInterpolated(double phaseT, ImDrawData *imgui, double *outRedrawCostS, ImDrawData *gameHud)
{
    Impl &p = *m;
    if (!p.device || !p.smoothFitReady || !p.newerPacket.redraw)
        return false;
    const auto t0 = std::chrono::steady_clock::now();
    // Smooth Motion mutates shared host redraw SSBOs / single redrawRaster; drain both slots first.
    p.waitAllFences();
    if (m_resizePending || !p.swapchain ||
        p.hdrSwapchainEpochObserved != ps2post::hdrSwapchainEpoch.load(std::memory_order_acquire))
    {
        if (!p.createSwapchain())
            return false;
        m_resizePending = false;
    }

    uint32_t index = 0;
    auto &slot = p.frames[p.curFrame];
    VkResult r = p.vk.vkAcquireNextImageKHR(p.device, p.swapchain, UINT64_MAX, slot.acquired, VK_NULL_HANDLE, &index);
    if (r == VK_ERROR_OUT_OF_DATE_KHR)
    {
        m_resizePending = true;
        return false;
    }
    if (r == VK_SUBOPTIMAL_KHR)
        m_resizePending = true;
    else if (r != VK_SUCCESS)
        return false;

    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    p.vk.vkBeginCommandBuffer(slot.cmd, &bi);
    const bool redrawn = p.recordSmoothRedraw(phaseT);

    const float targetAspect = (p.newerPacket.contentAspect > 0.1f) ? p.newerPacket.contentAspect : (4.0f / 3.0f);
    const bool hasSceneImg = p.sceneValid && (p.directScene != VK_NULL_HANDLE || p.scene != VK_NULL_HANDLE);
    const OutputRect rect = (redrawn || hasSceneImg)
                                ? letterboxAspect(static_cast<float>(p.extent.width), static_cast<float>(p.extent.height), targetAspect)
                                : OutputRect{};
    ps2vk::FrameGraphOutput postOut{};
    if (redrawn)
    {
        if (p.lastFrameGraphView != p.redrawSceneView)
        {
            p.frameGraph.notifyInputRecreated();
            p.lastFrameGraphView = p.redrawSceneView;
        }
        const uint32_t targetW = static_cast<uint32_t>(std::max(1, static_cast<int32_t>(rect.w)));
        const uint32_t targetH = static_cast<uint32_t>(std::max(1, static_cast<int32_t>(rect.h)));
        FramePacket interpPacket = p.newerPacket;
        const bool useRedrawDepth = p.redrawDepthValid && interpPacket.depth.valid;
        if (useRedrawDepth)
        {
            interpPacket.depth.width = p.redrawSceneW;
            interpPacket.depth.height = p.redrawSceneH;
            if (p.redrawDepthZpsm != 0u)
                interpPacket.depth.zpsm = p.redrawDepthZpsm;
        }
        postOut = p.frameGraph.execute(
            slot.cmd, p.redrawScene, p.redrawSceneView, p.redrawSceneW, p.redrawSceneH, targetW, targetH,
            interpPacket, false, p.uiValid ? p.uiView : VK_NULL_HANDLE,
            useRedrawDepth ? p.redrawDepthView : VK_NULL_HANDLE, true, p.curFrame);
    }
    else
    {
        postOut = p.recordPostProcess(rect, false);
    }
    const VkImage prevDumpImg = p.dumpSceneImage;
    const uint32_t prevDumpW = p.dumpSceneW;
    const uint32_t prevDumpH = p.dumpSceneH;
    const VkFormat prevDumpFmt = p.dumpSceneFormat;
    if (redrawn)
    {
        p.dumpSceneImage = p.redrawScene;
        p.dumpSceneW = p.redrawSceneW;
        p.dumpSceneH = p.redrawSceneH;
        p.dumpSceneFormat = postOut.image ? postOut.format : VK_FORMAT_R8G8B8A8_UNORM;
    }
    auto lock = p.lockQueue();
    p.recordFinalPresent(index, rect, postOut, imgui, gameHud);
    if (redrawn)
    {
        if (const char *v = std::getenv("PS2X_SMOOTH_DUMP_RAW"); v && *v && *v != '0')
        {
            p.dumpSceneImage = p.redrawScene;
            p.dumpSceneW = p.redrawSceneW;
            p.dumpSceneH = p.redrawSceneH;
            p.dumpSceneFormat = VK_FORMAT_R8G8B8A8_UNORM;
        }
    }

    const std::string request = (p.dumpAt && !p.dumpReq.empty()) ? readDumpRequest(p.dumpReq.c_str()) : std::string();
    const uint32_t activeDumpW = p.dumpSceneW;
    const uint32_t activeDumpH = p.dumpSceneH;
    const VkFormat activeDumpFmt = p.dumpSceneFormat;
    const bool dump = !request.empty() && (redrawn || hasSceneImg) && p.recordDump(p.images[index]);
    p.dumpSceneImage = prevDumpImg;
    p.dumpSceneW = prevDumpW;
    p.dumpSceneH = prevDumpH;
    p.dumpSceneFormat = prevDumpFmt;

    if (!p.submitFrame(index, dump))
        return false;

    VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
    pi.waitSemaphoreCount = 1;
    pi.pWaitSemaphores = &p.renderDone[index];
    pi.swapchainCount = 1;
    pi.pSwapchains = &p.swapchain;
    pi.pImageIndices = &index;
    r = p.vk.vkQueuePresentKHR(p.queue, &pi);
    lock = {};
    if (dump)
    {
        p.dumpSceneW = activeDumpW;
        p.dumpSceneH = activeDumpH;
        p.dumpSceneFormat = activeDumpFmt;
        p.writeDump(request);
        p.dumpSceneW = prevDumpW;
        p.dumpSceneH = prevDumpH;
        p.dumpSceneFormat = prevDumpFmt;
        std::remove(p.dumpReq.c_str());
    }
    if (r == VK_ERROR_OUT_OF_DATE_KHR || r == VK_SUBOPTIMAL_KHR)
        m_resizePending = true;
    if (outRedrawCostS)
        *outRedrawCostS = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    static const bool s_smoothLog = [] { const char *v = std::getenv("PS2X_SMOOTH_LOG"); return v && *v && *v != '0'; }();
    if (s_smoothLog)
        std::fprintf(stderr, "[smooth] interpolated phase=%.3f redrawn=%d draws=%zu\n",
                     phaseT, redrawn ? 1 : 0, p.placedDraws.size());
    return redrawn;
}

bool VkPresenter::imguiInit()
{
    Impl &p = *m;
    if (!p.device || p.imgui)
        return p.imgui;
    struct LoaderCtx
    {
        PFN_vkGetInstanceProcAddr gipa;
        VkInstance instance;
    } ctx{p.vk.vkGetInstanceProcAddr, p.instance};
    if (!ImGui_ImplVulkan_LoadFunctions(VK_API_VERSION_1_0, [](const char *name, void *user) {
            auto *c = static_cast<LoaderCtx *>(user);
            return c->gipa(c->instance, name);
        }, &ctx))
        return false;
    ImGui_ImplVulkan_InitInfo info{};
    info.ApiVersion = VK_API_VERSION_1_0;
    info.Instance = p.instance;
    info.PhysicalDevice = p.physicalDevice;
    info.Device = p.device;
    info.QueueFamily = p.queueFamily;
    info.Queue = p.queue;
    info.DescriptorPoolSize = 256;
    info.MinImageCount = 2;
    info.ImageCount = 2u * Impl::kPresenterFrames; // up to 2 RenderDrawData calls/frame (HUD + menu) across kPresenterFrames in flight
    info.PipelineInfoMain.RenderPass = p.renderPass;
    info.PipelineInfoMain.Subpass = 0;
    info.PipelineInfoMain.MSAASamples = VK_SAMPLE_COUNT_1_BIT;
    info.CheckVkResultFn = [](VkResult err) {
        if (err != VK_SUCCESS)
            std::fprintf(stderr, "[imgui:vk] VkResult=%d\n", static_cast<int>(err));
    };
    p.imgui = ImGui_ImplVulkan_Init(&info);
    if (p.imgui)
    {
        p.imguiRenderPass = p.renderPass;
        ps2gameui::setJudgmentRingShaderDrawFn(
            [](const ps2gameui::JudgmentRingShaderParams &params,
               const float clipRect[4],
               float displayW,
               float displayH,
               void *userData) {
                if (auto *impl = static_cast<Impl *>(userData))
                    impl->drawUiRing(params, clipRect, displayW, displayH);
            },
            &p);
    }
    return p.imgui;
}

void VkPresenter::setVsync(bool vsync)
{
    const VkPresentModeKHR mode = vsync ? VK_PRESENT_MODE_FIFO_KHR : m->unsyncedMode;
    if (mode == m->presentMode)
        return;
    m->presentMode = mode;
    m->vsync = vsync;
    m_resizePending = true; // the next present recreates the swapchain with the new mode
}

void VkPresenter::setPreferImmediate(bool prefer)
{
    VkPresentModeKHR nextUnsynced = VK_PRESENT_MODE_FIFO_KHR;
    if (prefer && m->hasImmediate)
        nextUnsynced = VK_PRESENT_MODE_IMMEDIATE_KHR;
    else if (m->hasMailbox)
        nextUnsynced = VK_PRESENT_MODE_MAILBOX_KHR;
    else if (m->hasImmediate)
        nextUnsynced = VK_PRESENT_MODE_IMMEDIATE_KHR;
    if (nextUnsynced == m->unsyncedMode)
        return;
    m->unsyncedMode = nextUnsynced;
    if (!m->vsync && m->presentMode != nextUnsynced)
    {
        m->presentMode = nextUnsynced;
        m_resizePending = true;
    }
}

void VkPresenter::imguiNewFrame()
{
    if (m->imgui)
        ImGui_ImplVulkan_NewFrame();
}

void VkPresenter::imguiShutdown()
{
    ps2gameui::setJudgmentRingShaderDrawFn(nullptr, nullptr);
    if (!m->imgui)
        return;
    m->waitAllFences();
    m->destroyUiRingResources();
    ImGui_ImplVulkan_Shutdown();
    m->imgui = false;
    m->imguiRenderPass = VK_NULL_HANDLE;
}
