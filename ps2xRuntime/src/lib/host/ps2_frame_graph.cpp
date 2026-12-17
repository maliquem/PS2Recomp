#include "ps2_frame_graph.h"
#include "ps2_vk_presenter.h"
#include "runtime/gs/gs_vulkan_shaders.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace
{
#define PS2X_FG_VK_FNS(X)                \
    X(vkCreateShaderModule)              \
    X(vkDestroyShaderModule)             \
    X(vkCreateDescriptorSetLayout)       \
    X(vkDestroyDescriptorSetLayout)      \
    X(vkCreatePipelineLayout)            \
    X(vkDestroyPipelineLayout)           \
    X(vkCreateComputePipelines)          \
    X(vkDestroyPipeline)                 \
    X(vkCreateDescriptorPool)            \
    X(vkDestroyDescriptorPool)           \
    X(vkAllocateDescriptorSets)          \
    X(vkUpdateDescriptorSets)            \
    X(vkCreateSampler)                   \
    X(vkDestroySampler)                  \
    X(vkCreateImage)                     \
    X(vkDestroyImage)                    \
    X(vkGetImageMemoryRequirements)      \
    X(vkAllocateMemory)                  \
    X(vkFreeMemory)                      \
    X(vkBindImageMemory)                 \
    X(vkCreateImageView)                 \
    X(vkDestroyImageView)                \
    X(vkCreateBuffer)                    \
    X(vkDestroyBuffer)                   \
    X(vkGetBufferMemoryRequirements)     \
    X(vkBindBufferMemory)                \
    X(vkMapMemory)                       \
    X(vkCmdPipelineBarrier)              \
    X(vkCmdBindPipeline)                 \
    X(vkCmdBindDescriptorSets)           \
    X(vkCmdPushConstants)                \
    X(vkCmdDispatch)                     \
    X(vkCmdCopyImage)                    \
    X(vkCmdCopyBufferToImage)            \
    X(vkCmdClearColorImage)

    struct FgVk
    {
        PFN_vkGetPhysicalDeviceMemoryProperties vkGetPhysicalDeviceMemoryProperties = nullptr;
#define PS2X_DECL(fn) PFN_##fn fn = nullptr;
        PS2X_FG_VK_FNS(PS2X_DECL)
#undef PS2X_DECL
    };

    struct ImageRes
    {
        VkImage image = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        uint32_t w = 0u;
        uint32_t h = 0u;
        VkFormat format = VK_FORMAT_R8G8B8A8_UNORM;
        VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
        uint64_t lastUsedEpoch = 0u;
    };

    struct ComputePassRes
    {
        static constexpr uint32_t kSlots = 2u;
        VkDescriptorSetLayout setLayout = VK_NULL_HANDLE;
        VkPipelineLayout pipeLayout = VK_NULL_HANDLE;
        VkPipeline pipeline = VK_NULL_HANDLE;
        VkDescriptorPool pool = VK_NULL_HANDLE;
        VkDescriptorSet sets[kSlots]{VK_NULL_HANDLE, VK_NULL_HANDLE};
        bool failed = false;

        std::array<VkImageView, 6> boundViews[kSlots]{};
        VkSampler boundSampler[kSlots]{VK_NULL_HANDLE, VK_NULL_HANDLE};
        VkBuffer boundBuffer[kSlots]{VK_NULL_HANDLE, VK_NULL_HANDLE};
        uint64_t boundGen[kSlots]{0u, 0u};
    };

    struct DeinterlacePush
    {
        int32_t w, h;
        uint32_t scale, parity, mode, hasHistory;
    };

    struct TonemapPush
    {
        int32_t w, h;
        uint32_t mode;
        float exposure;
        int32_t srcW, srcH;
    };

    struct FxaaPush
    {
        int32_t w, h;
    };

    struct CasPush
    {
        int32_t w, h;
        float sharpness;
    };

    struct CrtPush
    {
        int32_t srcW, srcH, dstW, dstH, natW, natH;
    };

    struct LutPush
    {
        int32_t w, h;
        uint32_t lutSize, tonemapMode;
        float dMin[4];
        float dMax[4];
        int32_t srcW, srcH;
        float exposure;
        uint32_t pad;
    };

    struct UiComposePush
    {
        int32_t w, h;
        float uiGain;
        uint32_t flags;
        float anchorRect[4];
        int32_t srcW, srcH, pad0, pad1;
    };

    struct HdrLightsPush
    {
        int32_t w, h;
        uint32_t count, pad;
    };

    struct HdrAdaptPush
    {
        float k, kCut, pad0, pad1;
    };

    struct HdrScenePush
    {
        float params0[4];
        float params1[4];
        float params2[4];
        int32_t params3[4];
    };

    struct JDepthPreparePush
    {
        int32_t w, h;
        uint32_t projKind, zpsm, isReverseZ, cameraValid;
        uint32_t sceneClass, debugMode;
        float proj0, proj5, proj10, proj11, proj14, proj15;
        float zMax, vpW, vpH, nearZ, farZ;
        uint32_t scale;
        uint32_t eteEnabled;
        float eteU0, eteU1, eteDepthScale, eteDepthBias;
    };

    struct GpuSceneLight
    {
        float pos2d[4];
        float colorFlags[4];
        float viewPosRad[4];
        float extra[4];
    };
    static_assert(sizeof(GpuSceneLight) == 64u, "GpuSceneLight std430 stride");
    constexpr uint32_t kMaxGpuSceneLights = 32u;

    struct JRelightPush
    {
        int32_t w, h;
        uint32_t sceneClass, lightCount;
        float tanHalfFovX, tanHalfFovY, aspect, timeSec;
    };

    struct JGtaoPush
    {
        int32_t w, h, halfW, halfH;
        uint32_t quality, sceneClass;
        float tanHalfFovX, tanHalfFovY;
        float nearZ, farZ;
        uint32_t fogEnabled, pad0;
        float fogR, fogG, fogB, pad1;
    };

    struct JDepthFogPush
    {
        int32_t w, h;
        uint32_t sceneClass, fogEnabled;
        float fogR, fogG, fogB, nearZ, farZ, tanHalfFovY, strength, pad;
    };

    struct JContactShadowPush
    {
        int32_t w, h;
        uint32_t sceneClass, fogEnabled;
        float tanHalfFovX, tanHalfFovY, strength, maxPxRadius;
        float nearZ, farZ, fogR, fogG;
        float fogB, pad0, pad1, pad2;
    };

    bool hasValidEteDepth(const FramePacket &pkt)
    {
        return pkt.eteDepth != nullptr &&
               !pkt.eteDepth->depthData.empty() &&
               pkt.eteDepth->width > 0u &&
               pkt.eteDepth->height > 0u;
    }

    uint32_t classifyJScene(const FramePacket &pkt)
    {
        if (pkt.movie || (pkt.drawTagMask & kDrawTagTransitionMask) != 0u)
            return 0u;
        if (hasValidEteDepth(pkt))
            return 3u;
        if (pkt.widescreen2dBackdrop && (pkt.drawTagMask & kDrawTagSceneMask) == 0u && !pkt.camera.valid)
            return 0u;
        return (pkt.drawTagMask & kDrawTagBackgroundMask) != 0u ? 2u : 1u;
    }

    float zMaxForZPsm(uint32_t zpsm)
    {
        const uint32_t norm = (zpsm & 0x0Fu) | 0x30u;
        if (norm == 50u || norm == 58u)
            return 65535.0f;
        if (norm == 48u)
            return 4294967295.0f;
        return 16777215.0f;
    }

    bool computeCameraNearFar(const GSCameraData &cam, uint32_t zpsm, bool isReverseZ, float &outNear, float &outFar)
    {
        outNear = 0.5f;
        outFar = 50.0f;
        if (std::isfinite(cam.nearZ) && std::isfinite(cam.farZ) && cam.nearZ > 0.0f && cam.farZ > cam.nearZ)
        {
            outNear = cam.nearZ;
            outFar = cam.farZ;
            return true;
        }
        if (!cam.valid || !cam.clipSpace)
            return false;
        const auto kind = cam.depthProjKind;
        if (kind != GSDepthProjKind::GsScreen &&
            kind != GSDepthProjKind::ClipNeg1To1 &&
            kind != GSDepthProjKind::Clip0To1)
            return false;
        const float zMax = zMaxForZPsm(zpsm);
        const float zNear = (kind == GSDepthProjKind::GsScreen)
                                ? (isReverseZ ? zMax : 0.0f)
                                : ((kind == GSDepthProjKind::ClipNeg1To1) ? (isReverseZ ? 1.0f : -1.0f)
                                                                          : (isReverseZ ? 1.0f : 0.0f));
        const float zFar = (kind == GSDepthProjKind::GsScreen)
                               ? (isReverseZ ? 1.0f : 0.995f * zMax)
                               : ((kind == GSDepthProjKind::ClipNeg1To1) ? (isReverseZ ? -0.995f : 0.995f)
                                                                         : (isReverseZ ? 0.005f : 0.995f));
        const double dNear = static_cast<double>(cam.proj[11]) * zNear - static_cast<double>(cam.proj[10]);
        const double dFar = static_cast<double>(cam.proj[11]) * zFar - static_cast<double>(cam.proj[10]);
        if (std::abs(dNear) <= 1e-7 || std::abs(dFar) <= 1e-7)
            return false;
        const double eNear = std::abs((static_cast<double>(cam.proj[14]) - static_cast<double>(cam.proj[15]) * zNear) / dNear);
        const double eFar = std::abs((static_cast<double>(cam.proj[14]) - static_cast<double>(cam.proj[15]) * zFar) / dFar);
        if (!std::isfinite(eNear) || !std::isfinite(eFar) || eNear <= 0.0 || eFar <= eNear)
            return false;
        outNear = static_cast<float>(eNear);
        outFar = static_cast<float>(eFar);
        return true;
    }

    void computeTanHalfFov(const GSCameraData &cam, float &outTx, float &outTy)
    {
        outTx = 0.73f;
        outTy = 0.55f;
        if (!cam.valid || !cam.clipSpace || std::abs(cam.proj[0]) <= 1e-4f || std::abs(cam.proj[5]) <= 1e-4f)
            return;
        if (cam.depthProjKind == GSDepthProjKind::GsScreen)
        {
            const float vpW = cam.viewport[2] > 1.0f ? cam.viewport[2] : 640.0f;
            const float vpH = cam.viewport[3] > 1.0f ? cam.viewport[3] : 448.0f;
            outTx = (vpW * 0.5f) / std::abs(cam.proj[0]);
            outTy = (vpH * 0.5f) / std::abs(cam.proj[5]);
        }
        else if (cam.depthProjKind == GSDepthProjKind::ClipNeg1To1 || cam.depthProjKind == GSDepthProjKind::Clip0To1)
        {
            outTx = 1.0f / std::abs(cam.proj[0]);
            outTy = 1.0f / std::abs(cam.proj[5]);
        }
    }

    constexpr uint32_t kHdrMaxLightBoxes = 128u;
    constexpr uint32_t kHdrDynStatsW = 64u;
    constexpr uint32_t kHdrDynStatsH = 36u;
    constexpr float kHdrDynAdaptSpeed = 0.5f;

    uint32_t findMemoryType(const FgVk &vk, VkPhysicalDevice phys, uint32_t typeBits, VkMemoryPropertyFlags want)
    {
        VkPhysicalDeviceMemoryProperties props{};
        vk.vkGetPhysicalDeviceMemoryProperties(phys, &props);
        for (uint32_t i = 0; i < props.memoryTypeCount; ++i)
            if ((typeBits & (1u << i)) && (props.memoryTypes[i].propertyFlags & want) == want)
                return i;
        for (uint32_t i = 0; i < props.memoryTypeCount; ++i)
            if (typeBits & (1u << i))
                return i;
        return UINT32_MAX;
    }

    void imageBarrier(const FgVk &vk, VkCommandBuffer cmd, VkImage image, VkImageLayout from, VkImageLayout to,
                      VkAccessFlags srcAccess, VkAccessFlags dstAccess,
                      VkPipelineStageFlags srcStage, VkPipelineStageFlags dstStage)
    {
        if (from == to && srcAccess == dstAccess)
            return;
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
} // namespace

namespace ps2vk
{
    struct FrameGraph::Impl
    {
        FgVk vk{};
        VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
        VkDevice device = VK_NULL_HANDLE;

        VkSampler linearSampler = VK_NULL_HANDLE;
        VkSampler nearestSampler = VK_NULL_HANDLE;
        std::vector<ImageRes> scratch;
        static constexpr uint32_t kSlots = ComputePassRes::kSlots;
        uint64_t epoch = 0u;
        uint64_t resourceGen = 1u;
        uint32_t curSlot = 0u;
        std::function<void()> waitIdleCb;

        void waitBeforeDestroy()
        {
            if (waitIdleCb)
                waitIdleCb();
        }

        // Adaptive deinterlacing 2-field history ring (t-1 and t-2), allocated on demand.
        ImageRes hist[2]{};
        uint32_t histParity[2]{0u, 0u};
        uint32_t histScale[2]{0u, 0u};
        bool histValid[2]{false, false};
        uint32_t histNextWrite = 0u;
        uint64_t histLastTick = 0u;

        // 3D LUT storage buffer, allocated on demand when color grading is active.
        VkBuffer lutBuf = VK_NULL_HANDLE;
        VkDeviceMemory lutMem = VK_NULL_HANDLE;
        void *lutMapped = nullptr;
        VkDeviceSize lutCapacity = 0u;
        uint32_t lutSize = 0u;
        float lutDomainMin[3]{0.0f, 0.0f, 0.0f};
        float lutDomainMax[3]{1.0f, 1.0f, 1.0f};
        uint64_t uploadedLutGen = 0u;
        int uploadedLutPreset = -1;
        uint32_t fusedTonemapMode = 0u; // non-zero when execute() fuses adjacent tonemap -> color_grade

        bool ensureLutReady()
        {
            return ensureSampler() && ensureLutUploaded() &&
                   ensureComputePass(lutPass, ps2vk_shaders::kPpLutSpv,
                                     sizeof(ps2vk_shaders::kPpLutSpv),
                                     {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                                      VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                                     sizeof(LutPush));
        }

        // Etapa N HDR resources, allocated on demand when HDR scene grading is active.
        ImageRes hdrLightMask{};
        ImageRes hdrStatsImg{};
        ImageRes hdrAdaptImg[2]{};
        ImageRes hdrDummyRgba8{};
        ImageRes hdrDummyRgba32f{};
        uint32_t hdrAdaptCur = 0u;
        bool hdrAdaptValid = false;
        uint64_t hdrAdaptLastNs = 0u;
        VkBuffer hdrLightBuf[kSlots]{VK_NULL_HANDLE, VK_NULL_HANDLE};
        VkDeviceMemory hdrLightMem[kSlots]{VK_NULL_HANDLE, VK_NULL_HANDLE};
        void *hdrLightMapped[kSlots]{nullptr, nullptr};

        ComputePassRes deinterlacePass{};
        ComputePassRes tonemapPass{};
        ComputePassRes fxaaPass{};
        ComputePassRes casPass{};
        ComputePassRes crtPass{};
        ComputePassRes lutPass{};
        ComputePassRes hdrLightsPass{};
        ComputePassRes hdrStatsPass{};
        ComputePassRes hdrAdaptPass{};
        ComputePassRes hdrScenePass{};
        ComputePassRes uiComposePass{};
        ComputePassRes uiComposeHdrPass{};

        // Etapa J depth-lighting resources, allocated on demand when J options are active.
        ImageRes jEyeDepthImg{};
        ImageRes jHalfDepthImg{};
        ImageRes jNormalClassImg{};
        ImageRes jAoRawImg{};
        ImageRes jEteDepthImg{};
        ImageRes jDummyR32f{};
        uint64_t jEteDepthKey = 0u;
        const GSEteDepthMap *jEteDepthPtr = nullptr;
        VkBuffer jEteStageBuf = VK_NULL_HANDLE;
        VkDeviceMemory jEteStageMem = VK_NULL_HANDLE;
        void *jEteStageMapped = nullptr;
        VkDeviceSize jEteStageCap = 0u;
        VkBuffer jLightsBuf[kSlots]{VK_NULL_HANDLE, VK_NULL_HANDLE};
        VkDeviceMemory jLightsMem[kSlots]{VK_NULL_HANDLE, VK_NULL_HANDLE};
        void *jLightsMapped[kSlots]{nullptr, nullptr};
        bool jPreparedValid = false;
        float jLastNearZ = 0.5f;
        float jLastFarZ = 50.0f;
        bool jLastReverseZ = false;
        bool jAoRawRan = false;
        bool jDepthFogRan = false;
        uint32_t jLastFogSceneClass = 0u;
        float jLastFogNearZ = 0.5f;
        float jLastFogFarZ = 50.0f;
        float jLastFogStrength = 0.30f;
        ComputePassRes jDepthPreparePass{};
        ComputePassRes jDepthNormalsMipPass{};
        ComputePassRes jRelight2dShadowPass{};
        ComputePassRes jGtaoPass{};
        ComputePassRes jGtaoApplyPass{};
        ComputePassRes jDepthFogPass{};
        ComputePassRes jContactShadowPass{};

        std::vector<FramePass> passes;

        bool load(const GSHostGpuContext &ctx)
        {
            if (!ctx.instance || !ctx.physicalDevice || !ctx.device || !ctx.getInstanceProcAddr)
                return false;
            auto gipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(ctx.getInstanceProcAddr);
            auto vkInstance = static_cast<VkInstance>(ctx.instance);
            physicalDevice = static_cast<VkPhysicalDevice>(ctx.physicalDevice);
            device = static_cast<VkDevice>(ctx.device);

            auto gdpa = reinterpret_cast<PFN_vkGetDeviceProcAddr>(gipa(vkInstance, "vkGetDeviceProcAddr"));
            vk.vkGetPhysicalDeviceMemoryProperties = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(
                gipa(vkInstance, "vkGetPhysicalDeviceMemoryProperties"));
            if (!gdpa || !vk.vkGetPhysicalDeviceMemoryProperties)
                return false;

#define PS2X_LOAD(fn)                                                \
    vk.fn = reinterpret_cast<PFN_##fn>(gdpa(device, #fn));           \
    if (!vk.fn)                                                      \
        return false;
            PS2X_FG_VK_FNS(PS2X_LOAD)
#undef PS2X_LOAD
            return true;
        }

        void destroyImage(ImageRes &img)
        {
            if (img.view || img.image || img.memory)
            {
                waitBeforeDestroy();
                ++resourceGen;
            }
            if (img.view)
                vk.vkDestroyImageView(device, img.view, nullptr);
            if (img.image)
                vk.vkDestroyImage(device, img.image, nullptr);
            if (img.memory)
                vk.vkFreeMemory(device, img.memory, nullptr);
            img = ImageRes{};
        }

        bool ensureImage(ImageRes &img,
                         uint32_t w,
                         uint32_t h,
                         VkImageUsageFlags usage,
                         VkFormat format = VK_FORMAT_R8G8B8A8_UNORM)
        {
            if (img.image && img.w == w && img.h == h && img.format == format)
                return true;
            destroyImage(img);
            if (w == 0u || h == 0u)
                return false;

            VkImageCreateInfo ii{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
            ii.imageType = VK_IMAGE_TYPE_2D;
            ii.format = format;
            ii.extent = {w, h, 1};
            ii.mipLevels = 1;
            ii.arrayLayers = 1;
            ii.samples = VK_SAMPLE_COUNT_1_BIT;
            ii.tiling = VK_IMAGE_TILING_OPTIMAL;
            ii.usage = usage;
            ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            if (vk.vkCreateImage(device, &ii, nullptr, &img.image) != VK_SUCCESS)
                return false;

            VkMemoryRequirements req{};
            vk.vkGetImageMemoryRequirements(device, img.image, &req);
            const uint32_t type = findMemoryType(vk, physicalDevice, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            ai.allocationSize = req.size;
            ai.memoryTypeIndex = type;
            if (type == UINT32_MAX || vk.vkAllocateMemory(device, &ai, nullptr, &img.memory) != VK_SUCCESS)
            {
                destroyImage(img);
                return false;
            }
            vk.vkBindImageMemory(device, img.image, img.memory, 0);

            VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
            vi.image = img.image;
            vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
            vi.format = format;
            vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            if (vk.vkCreateImageView(device, &vi, nullptr, &img.view) != VK_SUCCESS)
            {
                destroyImage(img);
                return false;
            }
            img.w = w;
            img.h = h;
            img.format = format;
            img.layout = VK_IMAGE_LAYOUT_UNDEFINED;
            return true;
        }

        void pruneScratch(bool forceAll)
        {
            for (size_t i = 0; i < scratch.size();)
            {
                if (forceAll || (epoch - scratch[i].lastUsedEpoch > 4u))
                {
                    destroyImage(scratch[i]);
                    scratch[i] = scratch.back();
                    scratch.pop_back();
                }
                else
                {
                    ++i;
                }
            }
        }

        size_t acquireScratch(uint32_t w, uint32_t h, VkFormat format, VkImage curImg, VkImage inImg)
        {
            for (size_t i = 0; i < scratch.size(); ++i)
            {
                if (scratch[i].w == w && scratch[i].h == h && scratch[i].format == format &&
                    scratch[i].image != curImg && scratch[i].image != inImg)
                {
                    scratch[i].lastUsedEpoch = epoch;
                    return i;
                }
            }
            ImageRes fresh{};
            if (!ensureImage(fresh, w, h,
                             VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                 VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                             format))
                return SIZE_MAX;
            fresh.lastUsedEpoch = epoch;
            scratch.push_back(fresh);
            return scratch.size() - 1u;
        }

        void destroyPassRes(ComputePassRes &r)
        {
            if (r.pool)
                vk.vkDestroyDescriptorPool(device, r.pool, nullptr);
            if (r.pipeline)
                vk.vkDestroyPipeline(device, r.pipeline, nullptr);
            if (r.pipeLayout)
                vk.vkDestroyPipelineLayout(device, r.pipeLayout, nullptr);
            if (r.setLayout)
                vk.vkDestroyDescriptorSetLayout(device, r.setLayout, nullptr);
            r = ComputePassRes{};
        }

        bool ensureComputePass(ComputePassRes &r,
                               const uint32_t *spv,
                               size_t spvBytes,
                               const std::vector<VkDescriptorType> &bindings,
                               uint32_t pushSize)
        {
            if (r.sets[0])
                return true;
            if (r.failed)
                return false;
            r.failed = true;

            std::vector<VkDescriptorSetLayoutBinding> b(bindings.size());
            std::vector<VkDescriptorPoolSize> poolSizes;
            for (size_t i = 0; i < bindings.size(); ++i)
            {
                b[i].binding = static_cast<uint32_t>(i);
                b[i].descriptorType = bindings[i];
                b[i].descriptorCount = 1;
                b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

                auto it = std::find_if(poolSizes.begin(), poolSizes.end(),
                                       [&](const VkDescriptorPoolSize &ps) { return ps.type == bindings[i]; });
                if (it == poolSizes.end())
                    poolSizes.push_back({bindings[i], ComputePassRes::kSlots});
                else
                    it->descriptorCount += ComputePassRes::kSlots;
            }

            VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
            li.bindingCount = static_cast<uint32_t>(b.size());
            li.pBindings = b.data();
            if (vk.vkCreateDescriptorSetLayout(device, &li, nullptr, &r.setLayout) != VK_SUCCESS)
                return false;

            const VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, pushSize};
            VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
            pli.setLayoutCount = 1;
            pli.pSetLayouts = &r.setLayout;
            pli.pushConstantRangeCount = 1;
            pli.pPushConstantRanges = &range;
            if (vk.vkCreatePipelineLayout(device, &pli, nullptr, &r.pipeLayout) != VK_SUCCESS)
                return false;

            VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            mi.codeSize = spvBytes;
            mi.pCode = spv;
            VkShaderModule mod = VK_NULL_HANDLE;
            if (vk.vkCreateShaderModule(device, &mi, nullptr, &mod) != VK_SUCCESS)
                return false;

            VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
            ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            ci.stage.module = mod;
            ci.stage.pName = "main";
            ci.layout = r.pipeLayout;
            const VkResult res = vk.vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &ci, nullptr, &r.pipeline);
            vk.vkDestroyShaderModule(device, mod, nullptr);
            if (res != VK_SUCCESS)
            {
                r.pipeline = VK_NULL_HANDLE;
                return false;
            }

            VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
            dpi.maxSets = ComputePassRes::kSlots;
            dpi.poolSizeCount = static_cast<uint32_t>(poolSizes.size());
            dpi.pPoolSizes = poolSizes.data();
            if (vk.vkCreateDescriptorPool(device, &dpi, nullptr, &r.pool) != VK_SUCCESS)
                return false;

            VkDescriptorSetLayout layouts[ComputePassRes::kSlots];
            for (uint32_t i = 0u; i < ComputePassRes::kSlots; ++i)
                layouts[i] = r.setLayout;
            VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
            ai.descriptorPool = r.pool;
            ai.descriptorSetCount = ComputePassRes::kSlots;
            ai.pSetLayouts = layouts;
            if (vk.vkAllocateDescriptorSets(device, &ai, r.sets) != VK_SUCCESS)
                return false;

            r.failed = false;
            return true;
        }

        bool ensureSampler()
        {
            if (!linearSampler)
            {
                VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
                sci.magFilter = VK_FILTER_LINEAR;
                sci.minFilter = VK_FILTER_LINEAR;
                sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
                sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
                sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
                sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
                if (vk.vkCreateSampler(device, &sci, nullptr, &linearSampler) != VK_SUCCESS)
                    return false;
            }
            if (!nearestSampler)
            {
                VkSamplerCreateInfo nci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
                nci.magFilter = VK_FILTER_NEAREST;
                nci.minFilter = VK_FILTER_NEAREST;
                nci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
                nci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
                nci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
                nci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
                if (vk.vkCreateSampler(device, &nci, nullptr, &nearestSampler) != VK_SUCCESS)
                    return false;
            }
            return true;
        }

        void destroyHdrResources()
        {
            destroyImage(hdrLightMask);
            destroyImage(hdrStatsImg);
            destroyImage(hdrAdaptImg[0]);
            destroyImage(hdrAdaptImg[1]);
            destroyImage(hdrDummyRgba8);
            destroyImage(hdrDummyRgba32f);
            hdrAdaptCur = 0u;
            hdrAdaptValid = false;
            hdrAdaptLastNs = 0u;
            for (uint32_t s = 0u; s < kSlots; ++s)
            {
                if (hdrLightBuf[s] || hdrLightMem[s])
                    ++resourceGen;
                if (hdrLightBuf[s])
                    vk.vkDestroyBuffer(device, hdrLightBuf[s], nullptr);
                if (hdrLightMem[s])
                    vk.vkFreeMemory(device, hdrLightMem[s], nullptr);
                hdrLightBuf[s] = VK_NULL_HANDLE;
                hdrLightMem[s] = VK_NULL_HANDLE;
                hdrLightMapped[s] = nullptr;
            }
        }

        bool ensureZeroDummyImage(VkCommandBuffer cmd, ImageRes &img, VkFormat fmt)
        {
            const bool created = (img.image == VK_NULL_HANDLE || img.format != fmt);
            if (!ensureImage(img, 1u, 1u, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, fmt))
                return false;
            if (created || img.layout == VK_IMAGE_LAYOUT_UNDEFINED)
            {
                imageBarrier(vk, cmd, img.image, img.layout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                             0u, VK_ACCESS_TRANSFER_WRITE_BIT,
                             VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
                const VkClearColorValue zero{{0.0f, 0.0f, 0.0f, 0.0f}};
                const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                vk.vkCmdClearColorImage(cmd, img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero, 1, &range);
                imageBarrier(vk, cmd, img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                             VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                img.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            }
            return true;
        }

        bool ensureHdrLightBuffer()
        {
            VkBuffer &buf = hdrLightBuf[curSlot];
            VkDeviceMemory &mem = hdrLightMem[curSlot];
            void *&mapped = hdrLightMapped[curSlot];
            if (buf && mapped)
                return true;
            const VkDeviceSize bytes = static_cast<VkDeviceSize>(kHdrMaxLightBoxes) * 16ull;
            VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
            bi.size = bytes;
            bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
            if (vk.vkCreateBuffer(device, &bi, nullptr, &buf) != VK_SUCCESS)
                return false;
            VkMemoryRequirements req{};
            vk.vkGetBufferMemoryRequirements(device, buf, &req);
            const uint32_t type = findMemoryType(vk, physicalDevice, req.memoryTypeBits,
                                                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
            VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            ai.allocationSize = req.size;
            ai.memoryTypeIndex = type;
            if (type == UINT32_MAX || vk.vkAllocateMemory(device, &ai, nullptr, &mem) != VK_SUCCESS ||
                vk.vkBindBufferMemory(device, buf, mem, 0) != VK_SUCCESS ||
                vk.vkMapMemory(device, mem, 0, bytes, 0, &mapped) != VK_SUCCESS)
            {
                vk.vkDestroyBuffer(device, buf, nullptr);
                if (mem)
                    vk.vkFreeMemory(device, mem, nullptr);
                buf = VK_NULL_HANDLE;
                mem = VK_NULL_HANDLE;
                mapped = nullptr;
                return false;
            }
            ++resourceGen;
            return true;
        }

        void destroyLutBuffer()
        {
            if (lutBuf || lutMem)
                ++resourceGen;
            if (lutBuf)
                vk.vkDestroyBuffer(device, lutBuf, nullptr);
            if (lutMem)
                vk.vkFreeMemory(device, lutMem, nullptr);
            lutBuf = VK_NULL_HANDLE;
            lutMem = VK_NULL_HANDLE;
            lutMapped = nullptr;
            lutCapacity = 0u;
            lutSize = 0u;
            uploadedLutGen = 0u;
            uploadedLutPreset = -1;
        }

        bool ensureLutUploaded()
        {
            const int preset = ps2post::lut.load(std::memory_order_acquire);
            const uint64_t gen = ps2post::lutGeneration();
            if (lutBuf && lutMapped && uploadedLutGen == gen && uploadedLutPreset == preset && lutSize >= 2u)
                return true;

            ps2post::Lut3D lutData;
            std::string err;
            if (!ps2post::resolveActiveLut(lutData, err) || !lutData.valid())
                return false;

            const VkDeviceSize bytes = static_cast<VkDeviceSize>(lutData.rgba.size()) * sizeof(float);
            if (lutBuf)
                waitBeforeDestroy();
            if (!lutBuf || bytes > lutCapacity)
            {
                destroyLutBuffer();
                VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
                bi.size = bytes;
                bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
                if (vk.vkCreateBuffer(device, &bi, nullptr, &lutBuf) != VK_SUCCESS)
                    return false;
                VkMemoryRequirements req{};
                vk.vkGetBufferMemoryRequirements(device, lutBuf, &req);
                const uint32_t type = findMemoryType(vk, physicalDevice, req.memoryTypeBits,
                                                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
                VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
                ai.allocationSize = req.size;
                ai.memoryTypeIndex = type;
                if (type == UINT32_MAX || vk.vkAllocateMemory(device, &ai, nullptr, &lutMem) != VK_SUCCESS)
                {
                    destroyLutBuffer();
                    return false;
                }
                vk.vkBindBufferMemory(device, lutBuf, lutMem, 0);
                if (vk.vkMapMemory(device, lutMem, 0, VK_WHOLE_SIZE, 0, &lutMapped) != VK_SUCCESS || !lutMapped)
                {
                    destroyLutBuffer();
                    return false;
                }
                lutCapacity = bytes;
            }

            std::memcpy(lutMapped, lutData.rgba.data(), static_cast<size_t>(bytes));
            // Unmap only if non-coherent? On Vulkan 1.0 HOST_COHERENT stays valid; unmapping keeps cleanup simple.
            // Note: only map/unmap functions loaded; unmap isn't even needed if kept mapped, or we can load vkUnmapMemory.
            lutSize = lutData.size;
            for (int c = 0; c < 3; ++c)
            {
                lutDomainMin[c] = lutData.domainMin[c];
                lutDomainMax[c] = lutData.domainMax[c];
            }
            uploadedLutGen = gen;
            uploadedLutPreset = preset;
            return true;
        }

        bool hasDepthResources() const
        {
            return jEyeDepthImg.image || jHalfDepthImg.image || jNormalClassImg.image || jAoRawImg.image ||
                   jEteDepthImg.image || jDummyR32f.image || jEteStageBuf || jLightsBuf[0] || jLightsBuf[1];
        }

        void destroyDepthResources()
        {
            destroyImage(jEyeDepthImg);
            destroyImage(jHalfDepthImg);
            destroyImage(jNormalClassImg);
            destroyImage(jAoRawImg);
            destroyImage(jEteDepthImg);
            destroyImage(jDummyR32f);
            jEteDepthKey = 0u;
            jEteDepthPtr = nullptr;
            if (jEteStageBuf || jEteStageMem)
                ++resourceGen;
            if (jEteStageBuf)
                vk.vkDestroyBuffer(device, jEteStageBuf, nullptr);
            if (jEteStageMem)
                vk.vkFreeMemory(device, jEteStageMem, nullptr);
            jEteStageBuf = VK_NULL_HANDLE;
            jEteStageMem = VK_NULL_HANDLE;
            jEteStageMapped = nullptr;
            jEteStageCap = 0u;
            for (uint32_t s = 0u; s < kSlots; ++s)
            {
                if (jLightsBuf[s] || jLightsMem[s])
                    ++resourceGen;
                if (jLightsBuf[s])
                    vk.vkDestroyBuffer(device, jLightsBuf[s], nullptr);
                if (jLightsMem[s])
                    vk.vkFreeMemory(device, jLightsMem[s], nullptr);
                jLightsBuf[s] = VK_NULL_HANDLE;
                jLightsMem[s] = VK_NULL_HANDLE;
                jLightsMapped[s] = nullptr;
            }
            jPreparedValid = false;
        }

        bool ensureEteStageBuffer(VkDeviceSize bytes)
        {
            if (jEteStageBuf && jEteStageMapped && bytes <= jEteStageCap)
                return true;
            if (jEteStageBuf)
                vk.vkDestroyBuffer(device, jEteStageBuf, nullptr);
            if (jEteStageMem)
                vk.vkFreeMemory(device, jEteStageMem, nullptr);
            jEteStageBuf = VK_NULL_HANDLE;
            jEteStageMem = VK_NULL_HANDLE;
            jEteStageMapped = nullptr;
            jEteStageCap = 0u;

            const VkDeviceSize allocBytes = std::max<VkDeviceSize>(bytes, 4096u);
            VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
            bi.size = allocBytes;
            bi.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
            if (vk.vkCreateBuffer(device, &bi, nullptr, &jEteStageBuf) != VK_SUCCESS)
                return false;
            VkMemoryRequirements req{};
            vk.vkGetBufferMemoryRequirements(device, jEteStageBuf, &req);
            const uint32_t type = findMemoryType(vk, physicalDevice, req.memoryTypeBits,
                                                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
            VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            ai.allocationSize = req.size;
            ai.memoryTypeIndex = type;
            if (type == UINT32_MAX || vk.vkAllocateMemory(device, &ai, nullptr, &jEteStageMem) != VK_SUCCESS ||
                vk.vkBindBufferMemory(device, jEteStageBuf, jEteStageMem, 0) != VK_SUCCESS ||
                vk.vkMapMemory(device, jEteStageMem, 0, allocBytes, 0, &jEteStageMapped) != VK_SUCCESS)
            {
                if (jEteStageBuf)
                    vk.vkDestroyBuffer(device, jEteStageBuf, nullptr);
                if (jEteStageMem)
                    vk.vkFreeMemory(device, jEteStageMem, nullptr);
                jEteStageBuf = VK_NULL_HANDLE;
                jEteStageMem = VK_NULL_HANDLE;
                jEteStageMapped = nullptr;
                return false;
            }
            jEteStageCap = allocBytes;
            return true;
        }

        bool ensureSceneLightsBuffer()
        {
            VkBuffer &buf = jLightsBuf[curSlot];
            VkDeviceMemory &mem = jLightsMem[curSlot];
            void *&mapped = jLightsMapped[curSlot];
            if (buf && mapped)
                return true;
            const VkDeviceSize bytes = static_cast<VkDeviceSize>(kMaxGpuSceneLights) * sizeof(GpuSceneLight);
            VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
            bi.size = bytes;
            bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
            if (vk.vkCreateBuffer(device, &bi, nullptr, &buf) != VK_SUCCESS)
                return false;
            VkMemoryRequirements req{};
            vk.vkGetBufferMemoryRequirements(device, buf, &req);
            const uint32_t type = findMemoryType(vk, physicalDevice, req.memoryTypeBits,
                                                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
            VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            ai.allocationSize = req.size;
            ai.memoryTypeIndex = type;
            if (type == UINT32_MAX || vk.vkAllocateMemory(device, &ai, nullptr, &mem) != VK_SUCCESS ||
                vk.vkBindBufferMemory(device, buf, mem, 0) != VK_SUCCESS ||
                vk.vkMapMemory(device, mem, 0, bytes, 0, &mapped) != VK_SUCCESS)
            {
                if (buf)
                    vk.vkDestroyBuffer(device, buf, nullptr);
                if (mem)
                    vk.vkFreeMemory(device, mem, nullptr);
                buf = VK_NULL_HANDLE;
                mem = VK_NULL_HANDLE;
                mapped = nullptr;
                return false;
            }
            ++resourceGen;
            return true;
        }

        bool ensureEteDepthUploaded(VkCommandBuffer cmd, const GSEteDepthMap &ete)
        {
            if (ete.width == 0u || ete.height == 0u || ete.depthData.empty())
                return false;
            size_t expectedBytes = 0u;
            if (ete.depthFormat == 2u)
            {
                if ((ete.width % 4u) != 0u || (ete.height % 4u) != 0u)
                    return false;
                expectedBytes = static_cast<size_t>(ete.width / 4u) * static_cast<size_t>(ete.height / 4u) * 8u;
            }
            else
            {
                expectedBytes = static_cast<size_t>(ete.width) * static_cast<size_t>(ete.height) * 2u;
            }
            if (ete.depthData.size() < expectedBytes)
                return false;
            const VkFormat fmt = (ete.depthFormat == 1u)
                                     ? VK_FORMAT_R16_SFLOAT
                                     : ((ete.depthFormat == 2u) ? VK_FORMAT_BC4_UNORM_BLOCK : VK_FORMAT_R16_UNORM);
            if (jEteDepthImg.image && jEteDepthImg.w == ete.width && jEteDepthImg.h == ete.height &&
                jEteDepthImg.format == fmt && jEteDepthKey == ete.key && jEteDepthPtr == &ete &&
                jEteDepthImg.layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)
                return true;

            waitBeforeDestroy();
            if (!ensureImage(jEteDepthImg, ete.width, ete.height,
                             VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, fmt))
                return false;
            if (!ensureEteStageBuffer(ete.depthData.size()))
                return false;

            std::memcpy(jEteStageMapped, ete.depthData.data(), ete.depthData.size());
            const bool undef = (jEteDepthImg.layout == VK_IMAGE_LAYOUT_UNDEFINED);
            imageBarrier(vk, cmd, jEteDepthImg.image, jEteDepthImg.layout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                         undef ? 0u : VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                         undef ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT : VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT);
            VkBufferImageCopy region{};
            region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            region.imageExtent = {ete.width, ete.height, 1};
            vk.vkCmdCopyBufferToImage(cmd, jEteStageBuf, jEteDepthImg.image,
                                      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
            imageBarrier(vk, cmd, jEteDepthImg.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
            jEteDepthImg.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            jEteDepthKey = ete.key;
            jEteDepthPtr = &ete;
            return true;
        }

        void clearHistory()
        {
            for (int i = 0; i < 2; ++i)
            {
                destroyImage(hist[i]);
                histValid[i] = false;
                histParity[i] = 0u;
                histScale[i] = 0u;
            }
            histNextWrite = 0u;
            histLastTick = 0u;
        }

        void registerDepthPasses()
        {
            auto hasJDepthReady = [](const FramePacket &pkt) {
                const bool hasDepth = (pkt.depth.valid && pkt.depth.width > 0u && pkt.depth.height > 0u) ||
                                      hasValidEteDepth(pkt);
                return !pkt.movie && (pkt.drawTagMask & kDrawTagTransitionMask) == 0u && hasDepth;
            };
            auto hasActiveDepthUserPass = [](const FramePacket &pkt) {
                if (ps2post::debugDepth.load(std::memory_order_relaxed) != static_cast<int>(ps2post::DebugDepthMode::Off))
                    return true;
                if (classifyJScene(pkt) == 0u)
                    return false;
                return ps2post::ao.load(std::memory_order_relaxed) != static_cast<int>(ps2post::AoMode::Off) ||
                       ps2post::contactShadows.load(std::memory_order_relaxed) ||
                       (ps2post::sceneLighting.load(std::memory_order_relaxed) && !pkt.sceneLights.empty()) ||
                       (ps2post::depthFog.load(std::memory_order_relaxed) && pkt.fogEnabled);
            };
            auto insertBeforeTonemap = [&](FramePass p) {
                for (auto it = passes.begin(); it != passes.end(); ++it)
                {
                    if (it->name == "tonemap")
                    {
                        passes.insert(it, std::move(p));
                        return;
                    }
                }
                passes.push_back(std::move(p));
            };

            insertBeforeTonemap(FramePass{
                "j_depth_prepare",
                true,
                [hasJDepthReady, hasActiveDepthUserPass](const FramePacket &pkt) {
                    return hasJDepthReady(pkt) && hasActiveDepthUserPass(pkt);
                },
                nullptr,
                [this](const FramePassContext &ctx, const FrameGraphImageRef &src, const FrameGraphImageRef &dst) {
                    jPreparedValid = false;
                    const bool hasEte = hasValidEteDepth(ctx.packet);
                    if (ctx.depthOverride == VK_NULL_HANDLE && !hasEte)
                        return false;
                    const uint32_t hw = std::max(1u, src.width / 2u);
                    const uint32_t hh = std::max(1u, src.height / 2u);
                    if (!ensureSampler() ||
                        !ensureZeroDummyImage(ctx.cmd, jDummyR32f, VK_FORMAT_R32_SFLOAT) ||
                        !ensureImage(jEyeDepthImg, src.width, src.height,
                                     VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_FORMAT_R32_SFLOAT) ||
                        !ensureImage(jNormalClassImg, src.width, src.height,
                                     VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_FORMAT_R16G16B16A16_SFLOAT) ||
                        !ensureImage(jHalfDepthImg, hw, hh,
                                     VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_FORMAT_R32G32_SFLOAT) ||
                        !ensureComputePass(jDepthPreparePass, ps2vk_shaders::kPpJDepthPrepareSpv,
                                           sizeof(ps2vk_shaders::kPpJDepthPrepareSpv),
                                           {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                            VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                                            VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER},
                                           sizeof(JDepthPreparePush)) ||
                        !ensureComputePass(jDepthNormalsMipPass, ps2vk_shaders::kPpJDepthNormalsMipSpv,
                                           sizeof(ps2vk_shaders::kPpJDepthNormalsMipSpv),
                                           {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                            VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                                            VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                                            VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                            VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
                                           sizeof(JDepthPreparePush)))
                        return false;

                    bool eteReady = false;
                    float eteU0 = 0.0f;
                    float eteU1 = 1.0f;
                    float eteScale = 1.0f;
                    float eteBias = 0.0f;
                    if (hasEte && ensureEteDepthUploaded(ctx.cmd, *ctx.packet.eteDepth))
                    {
                        const GSEteDepthMap &ete = *ctx.packet.eteDepth;
                        eteReady = true;
                        eteScale = ete.depthScale;
                        eteBias = ete.depthBias;
                        if (!ctx.packet.widescreen2dBackdrop && ete.wideW > ete.origW && ete.origW > 0u)
                        {
                            eteU0 = static_cast<float>(ete.anchorX) / static_cast<float>(ete.wideW);
                            eteU1 = static_cast<float>(ete.anchorX + ete.origW) / static_cast<float>(ete.wideW);
                        }
                    }

                    const GSCameraData &cam = ctx.packet.camera;
                    const auto kind = cam.depthProjKind;
                    const bool metricCam =
                        cam.valid && cam.clipSpace &&
                        (kind == GSDepthProjKind::GsScreen ||
                         kind == GSDepthProjKind::ClipNeg1To1 ||
                         kind == GSDepthProjKind::Clip0To1);
                    float nearZ = 0.5f;
                    float farZ = 50.0f;
                    const bool camOk = metricCam && computeCameraNearFar(cam, ctx.packet.depth.zpsm, ctx.packet.depth.isReverseZ, nearZ, farZ);
                    uint32_t sceneClass = classifyJScene(ctx.packet);
                    if (sceneClass == 3u && !eteReady)
                        sceneClass = (ctx.packet.drawTagMask & kDrawTagBackgroundMask) != 0u ? 2u : 1u;
                    const uint32_t debugMode = static_cast<uint32_t>(
                        std::clamp(ps2post::debugDepth.load(std::memory_order_relaxed), 0,
                                   static_cast<int>(ps2post::DebugDepthMode::Count) - 1));

                    JDepthPreparePush push{
                        static_cast<int32_t>(src.width),
                        static_cast<int32_t>(src.height),
                        static_cast<uint32_t>(kind),
                        ctx.packet.depth.zpsm ? ctx.packet.depth.zpsm : 49u,
                        ctx.packet.depth.isReverseZ ? 1u : 0u,
                        camOk ? 1u : 0u,
                        sceneClass,
                        debugMode,
                        cam.proj[0],
                        cam.proj[5],
                        cam.proj[10],
                        cam.proj[11],
                        cam.proj[14],
                        cam.proj[15],
                        zMaxForZPsm(ctx.packet.depth.zpsm),
                        cam.viewport[2] > 1.0f ? cam.viewport[2] : 640.0f,
                        cam.viewport[3] > 1.0f ? cam.viewport[3] : 448.0f,
                        nearZ,
                        farZ,
                        std::max(1u, ctx.packet.scale),
                        (eteReady ? 1u : 0u) | (ctx.depthOverride != VK_NULL_HANDLE ? 2u : 0u),
                        eteU0,
                        eteU1,
                        eteScale,
                        eteBias,
                    };

                    // Dispatch 1: raw GS depth + optional ETE depth -> fused jEyeDepthImg.
                    const VkImageView rawDepthView = (ctx.depthOverride != VK_NULL_HANDLE) ? ctx.depthOverride : jDummyR32f.view;
                    const VkImageView eteView = eteReady ? jEteDepthImg.view : jDummyR32f.view;
                    if (jDepthPreparePass.boundGen[curSlot] != resourceGen ||
                        jDepthPreparePass.boundViews[curSlot][0] != rawDepthView ||
                        jDepthPreparePass.boundViews[curSlot][1] != jEyeDepthImg.view ||
                        jDepthPreparePass.boundViews[curSlot][2] != eteView)
                    {
                        const VkDescriptorImageInfo imgs1[3] = {
                            {nearestSampler, rawDepthView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                            {VK_NULL_HANDLE, jEyeDepthImg.view, VK_IMAGE_LAYOUT_GENERAL},
                            {linearSampler, eteView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                        };
                        VkWriteDescriptorSet wr1[3]{};
                        for (uint32_t i = 0u; i < 3u; ++i)
                        {
                            wr1[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                            wr1[i].dstSet = jDepthPreparePass.sets[curSlot];
                            wr1[i].dstBinding = i;
                            wr1[i].descriptorCount = 1u;
                            wr1[i].descriptorType = (i == 1u) ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                                                              : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                            wr1[i].pImageInfo = &imgs1[i];
                        }
                        vk.vkUpdateDescriptorSets(device, 3u, wr1, 0u, nullptr);
                        jDepthPreparePass.boundViews[curSlot] = {rawDepthView, jEyeDepthImg.view, eteView, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
                        jDepthPreparePass.boundGen[curSlot] = resourceGen;
                    }
                    const bool eyeUndef = (jEyeDepthImg.layout == VK_IMAGE_LAYOUT_UNDEFINED);
                    imageBarrier(vk, ctx.cmd, jEyeDepthImg.image, jEyeDepthImg.layout, VK_IMAGE_LAYOUT_GENERAL,
                                 eyeUndef ? 0u : VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                                 eyeUndef ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT : VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                    vk.vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, jDepthPreparePass.pipeline);
                    vk.vkCmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, jDepthPreparePass.pipeLayout,
                                               0u, 1u, &jDepthPreparePass.sets[curSlot], 0u, nullptr);
                    vk.vkCmdPushConstants(ctx.cmd, jDepthPreparePass.pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                                          0u, sizeof(push), &push);
                    vk.vkCmdDispatch(ctx.cmd, (src.width + 15u) / 16u, (src.height + 7u) / 8u, 1u);
                    imageBarrier(vk, ctx.cmd, jEyeDepthImg.image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                 VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                    jEyeDepthImg.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

                    // Dispatch 2: jEyeDepthImg -> view-space normals, Tier 1/2 mask, half-res min/max MIP & optional debug output.
                    const VkDescriptorType types2[5] = {
                        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                    };
                    const VkImageView views2[5] = {jEyeDepthImg.view, jNormalClassImg.view, jHalfDepthImg.view, src.view, dst.view};
                    updateBindings(jDepthNormalsMipPass, types2, views2, 5u, nearestSampler);
                    for (ImageRes *target : {&jNormalClassImg, &jHalfDepthImg})
                    {
                        const bool undef = (target->layout == VK_IMAGE_LAYOUT_UNDEFINED);
                        imageBarrier(vk, ctx.cmd, target->image, target->layout, VK_IMAGE_LAYOUT_GENERAL,
                                     undef ? 0u : VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                                     undef ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT : VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                    }
                    vk.vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, jDepthNormalsMipPass.pipeline);
                    vk.vkCmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, jDepthNormalsMipPass.pipeLayout,
                                               0u, 1u, &jDepthNormalsMipPass.sets[curSlot], 0u, nullptr);
                    vk.vkCmdPushConstants(ctx.cmd, jDepthNormalsMipPass.pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                                          0u, sizeof(push), &push);
                    vk.vkCmdDispatch(ctx.cmd, (src.width + 15u) / 16u, (src.height + 7u) / 8u, 1u);
                    for (ImageRes *target : {&jNormalClassImg, &jHalfDepthImg})
                    {
                        imageBarrier(vk, ctx.cmd, target->image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                     VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                        target->layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                    }

                    jPreparedValid = true;
                    jLastNearZ = nearZ;
                    jLastFarZ = farZ;
                    jLastReverseZ = ctx.packet.depth.isReverseZ;
                    return debugMode != 0u;
                },
            });

            insertBeforeTonemap(FramePass{
                "j_relight_2d_shadow",
                true,
                [hasJDepthReady](const FramePacket &pkt) {
                    return hasJDepthReady(pkt) &&
                           classifyJScene(pkt) != 0u &&
                           ps2post::sceneLighting.load(std::memory_order_relaxed) &&
                           !pkt.sceneLights.empty() &&
                           ps2post::debugDepth.load(std::memory_order_relaxed) == static_cast<int>(ps2post::DebugDepthMode::Off);
                },
                nullptr,
                [this](const FramePassContext &ctx, const FrameGraphImageRef &src, const FrameGraphImageRef &dst) {
                    const uint32_t sceneClass = classifyJScene(ctx.packet);
                    if (!jPreparedValid || sceneClass == 0u || ctx.packet.sceneLights.empty())
                        return false;
                    if (!ensureSampler() || !ensureSceneLightsBuffer() ||
                        !ensureComputePass(jRelight2dShadowPass, ps2vk_shaders::kPpJRelight2dShadowSpv,
                                           sizeof(ps2vk_shaders::kPpJRelight2dShadowSpv),
                                           {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                            VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                            VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                            VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                                            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                                           sizeof(JRelightPush)))
                        return false;

                    const uint32_t nLights = static_cast<uint32_t>(
                        std::min<size_t>(ctx.packet.sceneLights.size(), kMaxGpuSceneLights));
                    auto *gpuLights = static_cast<GpuSceneLight *>(jLightsMapped[curSlot]);
                    const bool hasCamView = ctx.packet.camera.valid && ctx.packet.camera.clipSpace;
                    const float *V = ctx.packet.camera.view;
                    const float *P = ctx.packet.camera.proj;
                    const float signX = (hasCamView && P[0] < 0.0f) ? -1.0f : 1.0f;
                    const float signY = (hasCamView && P[5] < 0.0f) ? -1.0f : 1.0f;
                    const float signZ = (hasCamView && P[11] < 0.0f) ? -1.0f : 1.0f;
                    const float timeSec = static_cast<float>(ctx.packet.vsyncTick % 360000ull) * (1.0f / 60.0f);

                    for (uint32_t i = 0u; i < nLights; ++i)
                    {
                        const GSSceneLight &lt = ctx.packet.sceneLights[i];
                        GpuSceneLight gl{};
                        float su = lt.u;
                        float sr = lt.radius2d;
                        if ((lt.flags & kSceneLightHas2d) != 0u &&
                            !ctx.packet.widescreen2dBackdrop && lt.wideW > lt.origW && lt.origW > 0u)
                        {
                            const float span = static_cast<float>(lt.origW) / static_cast<float>(lt.wideW);
                            const float base = static_cast<float>(lt.anchorX) / static_cast<float>(lt.wideW);
                            su = (lt.u - base) / span;
                            sr = lt.radius2d / span;
                        }
                        gl.pos2d[0] = su;
                        gl.pos2d[1] = lt.v;
                        gl.pos2d[2] = sr;
                        gl.pos2d[3] = lt.intensity;
                        gl.colorFlags[0] = lt.r;
                        gl.colorFlags[1] = lt.g;
                        gl.colorFlags[2] = lt.b;
                        std::memcpy(&gl.colorFlags[3], &lt.flags, sizeof(uint32_t));
                        gl.extra[0] = timeSec;
                        gl.extra[1] = 0.0f;

                        if ((lt.flags & kSceneLightDirectional) != 0u)
                        {
                            float dx = lt.posX, dy = lt.posY, dz = lt.posZ;
                            if (hasCamView)
                            {
                                dx = (V[0] * lt.posX + V[4] * lt.posY + V[8] * lt.posZ) * signX;
                                dy = (V[1] * lt.posX + V[5] * lt.posY + V[9] * lt.posZ) * signY;
                                dz = (V[2] * lt.posX + V[6] * lt.posY + V[10] * lt.posZ) * signZ;
                            }
                            const float len = std::sqrt(dx * dx + dy * dy + dz * dz);
                            if (len > 1e-5f)
                            {
                                gl.viewPosRad[0] = dx / len;
                                gl.viewPosRad[1] = dy / len;
                                gl.viewPosRad[2] = dz / len;
                                gl.extra[1] = 1.0f;
                            }
                        }
                        else if ((lt.flags & kSceneLightHas3d) != 0u && hasCamView)
                        {
                            const float vx = (V[0] * lt.posX + V[4] * lt.posY + V[8] * lt.posZ + V[12]) * signX;
                            const float vy = (V[1] * lt.posX + V[5] * lt.posY + V[9] * lt.posZ + V[13]) * signY;
                            const float vz = (V[2] * lt.posX + V[6] * lt.posY + V[10] * lt.posZ + V[14]) * signZ;
                            if (vz + lt.radius3d * 3.5f > 0.0f)
                            {
                                gl.viewPosRad[0] = vx;
                                gl.viewPosRad[1] = vy;
                                gl.viewPosRad[2] = vz;
                                gl.viewPosRad[3] = lt.radius3d;
                                gl.extra[1] = 1.0f;
                            }
                        }
                        gpuLights[i] = gl;
                    }

                    if (jRelight2dShadowPass.boundGen[curSlot] != resourceGen ||
                        jRelight2dShadowPass.boundViews[curSlot][0] != src.view ||
                        jRelight2dShadowPass.boundViews[curSlot][1] != jEyeDepthImg.view ||
                        jRelight2dShadowPass.boundViews[curSlot][2] != jNormalClassImg.view ||
                        jRelight2dShadowPass.boundViews[curSlot][3] != dst.view ||
                        jRelight2dShadowPass.boundBuffer[curSlot] != jLightsBuf[curSlot])
                    {
                        const VkDescriptorImageInfo imgs[4] = {
                            {nearestSampler, src.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                            {nearestSampler, jEyeDepthImg.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                            {nearestSampler, jNormalClassImg.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                            {VK_NULL_HANDLE, dst.view, VK_IMAGE_LAYOUT_GENERAL},
                        };
                        const VkDescriptorBufferInfo bufInfo{jLightsBuf[curSlot], 0, VK_WHOLE_SIZE};
                        VkWriteDescriptorSet wr[5]{};
                        for (uint32_t i = 0u; i < 4u; ++i)
                        {
                            wr[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                            wr[i].dstSet = jRelight2dShadowPass.sets[curSlot];
                            wr[i].dstBinding = i;
                            wr[i].descriptorCount = 1u;
                            wr[i].descriptorType = (i == 3u) ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                                                             : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                            wr[i].pImageInfo = &imgs[i];
                        }
                        wr[4].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                        wr[4].dstSet = jRelight2dShadowPass.sets[curSlot];
                        wr[4].dstBinding = 4u;
                        wr[4].descriptorCount = 1u;
                        wr[4].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                        wr[4].pBufferInfo = &bufInfo;
                        vk.vkUpdateDescriptorSets(device, 5u, wr, 0u, nullptr);
                        jRelight2dShadowPass.boundViews[curSlot] = {src.view, jEyeDepthImg.view, jNormalClassImg.view, dst.view, VK_NULL_HANDLE, VK_NULL_HANDLE};
                        jRelight2dShadowPass.boundBuffer[curSlot] = jLightsBuf[curSlot];
                        jRelight2dShadowPass.boundGen[curSlot] = resourceGen;
                    }

                    float tx = 0.73f, ty = 0.55f;
                    computeTanHalfFov(ctx.packet.camera, tx, ty);
                    const float aspect = (ctx.packet.contentAspect > 0.5f)
                                             ? ctx.packet.contentAspect
                                             : (static_cast<float>(src.width) / static_cast<float>(std::max(1u, src.height)));
                    const JRelightPush push{
                        static_cast<int32_t>(src.width),
                        static_cast<int32_t>(src.height),
                        sceneClass,
                        nLights,
                        tx,
                        ty,
                        aspect,
                        timeSec,
                    };
                    vk.vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, jRelight2dShadowPass.pipeline);
                    vk.vkCmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, jRelight2dShadowPass.pipeLayout,
                                               0u, 1u, &jRelight2dShadowPass.sets[curSlot], 0u, nullptr);
                    vk.vkCmdPushConstants(ctx.cmd, jRelight2dShadowPass.pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                                          0u, sizeof(push), &push);
                    vk.vkCmdDispatch(ctx.cmd, (src.width + 15u) / 16u, (src.height + 7u) / 8u, 1u);
                    return true;
                },
            });

            insertBeforeTonemap(FramePass{
                "j_gtao",
                true,
                [hasJDepthReady](const FramePacket &pkt) {
                    return hasJDepthReady(pkt) &&
                           classifyJScene(pkt) != 0u &&
                           ps2post::ao.load(std::memory_order_relaxed) != static_cast<int>(ps2post::AoMode::Off) &&
                           ps2post::debugDepth.load(std::memory_order_relaxed) == static_cast<int>(ps2post::DebugDepthMode::Off);
                },
                nullptr,
                [this](const FramePassContext &ctx, const FrameGraphImageRef &src, const FrameGraphImageRef &dst) {
                    const uint32_t sceneClass = classifyJScene(ctx.packet);
                    if (!jPreparedValid || sceneClass == 0u)
                        return false;
                    const uint32_t hw = std::max(1u, src.width / 2u);
                    const uint32_t hh = std::max(1u, src.height / 2u);
                    if (!ensureSampler() ||
                        !ensureImage(jAoRawImg, hw, hh,
                                     VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_FORMAT_R8_UNORM) ||
                        !ensureComputePass(jGtaoPass, ps2vk_shaders::kPpJGtaoSpv, sizeof(ps2vk_shaders::kPpJGtaoSpv),
                                           {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                            VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                            VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                            VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
                                           sizeof(JGtaoPush)) ||
                        !ensureComputePass(jGtaoApplyPass, ps2vk_shaders::kPpJGtaoApplySpv, sizeof(ps2vk_shaders::kPpJGtaoApplySpv),
                                           {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                            VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                            VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                            VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                            VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
                                           sizeof(JGtaoPush)))
                        return false;

                    float nearZ = 0.5f, farZ = 50.0f;
                    (void)computeCameraNearFar(ctx.packet.camera, ctx.packet.depth.zpsm, ctx.packet.depth.isReverseZ, nearZ, farZ);
                    float tx = 0.73f, ty = 0.55f;
                    computeTanHalfFov(ctx.packet.camera, tx, ty);
                    const uint32_t quality = static_cast<uint32_t>(
                        std::clamp(ps2post::ao.load(std::memory_order_relaxed), 1, static_cast<int>(ps2post::AoMode::High)));
                    const JGtaoPush push{
                        static_cast<int32_t>(src.width),
                        static_cast<int32_t>(src.height),
                        static_cast<int32_t>(hw),
                        static_cast<int32_t>(hh),
                        quality,
                        sceneClass,
                        tx,
                        ty,
                        nearZ,
                        farZ,
                        ctx.packet.fogEnabled ? 1u : 0u,
                        0u,
                        ctx.packet.fogR,
                        ctx.packet.fogG,
                        ctx.packet.fogB,
                        0.0f,
                    };

                    const VkDescriptorType rawTypes[4] = {
                        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                    };
                    const VkImageView rawViews[4] = {jEyeDepthImg.view, jHalfDepthImg.view, jNormalClassImg.view, jAoRawImg.view};
                    updateBindings(jGtaoPass, rawTypes, rawViews, 4u, nearestSampler);
                    const bool aoUndef = (jAoRawImg.layout == VK_IMAGE_LAYOUT_UNDEFINED);
                    imageBarrier(vk, ctx.cmd, jAoRawImg.image, jAoRawImg.layout, VK_IMAGE_LAYOUT_GENERAL,
                                 aoUndef ? 0u : VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                                 aoUndef ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT : VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                    vk.vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, jGtaoPass.pipeline);
                    vk.vkCmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, jGtaoPass.pipeLayout,
                                               0u, 1u, &jGtaoPass.sets[curSlot], 0u, nullptr);
                    vk.vkCmdPushConstants(ctx.cmd, jGtaoPass.pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                                          0u, sizeof(push), &push);
                    vk.vkCmdDispatch(ctx.cmd, (hw + 15u) / 16u, (hh + 7u) / 8u, 1u);
                    imageBarrier(vk, ctx.cmd, jAoRawImg.image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                 VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                    jAoRawImg.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

                    const VkDescriptorType applyTypes[5] = {
                        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                    };
                    const VkImageView applyViews[5] = {src.view, jAoRawImg.view, jEyeDepthImg.view, jNormalClassImg.view, dst.view};
                    updateBindings(jGtaoApplyPass, applyTypes, applyViews, 5u, nearestSampler);
                    vk.vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, jGtaoApplyPass.pipeline);
                    vk.vkCmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, jGtaoApplyPass.pipeLayout,
                                               0u, 1u, &jGtaoApplyPass.sets[curSlot], 0u, nullptr);
                    vk.vkCmdPushConstants(ctx.cmd, jGtaoApplyPass.pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                                          0u, sizeof(push), &push);
                    vk.vkCmdDispatch(ctx.cmd, (src.width + 15u) / 16u, (src.height + 7u) / 8u, 1u);
                    jAoRawRan = true;
                    return true;
                },
            });

            insertBeforeTonemap(FramePass{
                "j_contact_shadow",
                true,
                [hasJDepthReady](const FramePacket &pkt) {
                    return hasJDepthReady(pkt) &&
                           classifyJScene(pkt) != 0u &&
                           ps2post::contactShadows.load(std::memory_order_relaxed) &&
                           ps2post::debugDepth.load(std::memory_order_relaxed) == static_cast<int>(ps2post::DebugDepthMode::Off);
                },
                nullptr,
                [this](const FramePassContext &ctx, const FrameGraphImageRef &src, const FrameGraphImageRef &dst) {
                    const uint32_t sceneClass = classifyJScene(ctx.packet);
                    if (!jPreparedValid || sceneClass == 0u)
                        return false;
                    if (!ensureSampler() ||
                        !ensureComputePass(jContactShadowPass, ps2vk_shaders::kPpJContactShadowSpv,
                                           sizeof(ps2vk_shaders::kPpJContactShadowSpv),
                                           {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                            VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                            VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                            VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
                                           sizeof(JContactShadowPush)))
                        return false;

                    float nearZ = 0.5f, farZ = 50.0f;
                    (void)computeCameraNearFar(ctx.packet.camera, ctx.packet.depth.zpsm, ctx.packet.depth.isReverseZ, nearZ, farZ);
                    float tx = 0.73f, ty = 0.55f;
                    computeTanHalfFov(ctx.packet.camera, tx, ty);
                    const JContactShadowPush push{
                        static_cast<int32_t>(src.width),
                        static_cast<int32_t>(src.height),
                        sceneClass,
                        ctx.packet.fogEnabled ? 1u : 0u,
                        tx,
                        ty,
                        0.28f,
                        12.0f,
                        nearZ,
                        farZ,
                        ctx.packet.fogR,
                        ctx.packet.fogG,
                        ctx.packet.fogB,
                        0.0f,
                        0.0f,
                        0.0f,
                    };
                    const VkDescriptorType types[4] = {
                        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                    };
                    const VkImageView views[4] = {src.view, jEyeDepthImg.view, jNormalClassImg.view, dst.view};
                    updateBindings(jContactShadowPass, types, views, 4u, nearestSampler);
                    vk.vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, jContactShadowPass.pipeline);
                    vk.vkCmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, jContactShadowPass.pipeLayout,
                                               0u, 1u, &jContactShadowPass.sets[curSlot], 0u, nullptr);
                    vk.vkCmdPushConstants(ctx.cmd, jContactShadowPass.pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                                          0u, sizeof(push), &push);
                    vk.vkCmdDispatch(ctx.cmd, (src.width + 15u) / 16u, (src.height + 7u) / 8u, 1u);
                    return true;
                },
            });

            insertBeforeTonemap(FramePass{
                "j_depth_fog",
                true,
                [hasJDepthReady](const FramePacket &pkt) {
                    return hasJDepthReady(pkt) &&
                           pkt.fogEnabled && classifyJScene(pkt) != 0u &&
                           ps2post::depthFog.load(std::memory_order_relaxed) &&
                           ps2post::debugDepth.load(std::memory_order_relaxed) == static_cast<int>(ps2post::DebugDepthMode::Off);
                },
                nullptr,
                [this](const FramePassContext &ctx, const FrameGraphImageRef &src, const FrameGraphImageRef &dst) {
                    const uint32_t sceneClass = classifyJScene(ctx.packet);
                    if (!jPreparedValid || !ctx.packet.fogEnabled || sceneClass == 0u)
                        return false;
                    if (!ensureSampler() ||
                        !ensureComputePass(jDepthFogPass, ps2vk_shaders::kPpJDepthFogSpv,
                                           sizeof(ps2vk_shaders::kPpJDepthFogSpv),
                                           {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                            VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                            VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                            VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
                                           sizeof(JDepthFogPush)))
                        return false;

                    float nearZ = 0.5f, farZ = 50.0f;
                    (void)computeCameraNearFar(ctx.packet.camera, ctx.packet.depth.zpsm, ctx.packet.depth.isReverseZ, nearZ, farZ);
                    float tx = 0.73f, ty = 0.55f;
                    computeTanHalfFov(ctx.packet.camera, tx, ty);
                    const JDepthFogPush push{
                        static_cast<int32_t>(src.width),
                        static_cast<int32_t>(src.height),
                        sceneClass,
                        ctx.packet.fogEnabled ? 1u : 0u,
                        ctx.packet.fogR,
                        ctx.packet.fogG,
                        ctx.packet.fogB,
                        nearZ,
                        farZ,
                        ty,
                        0.30f,
                        0.0f,
                    };
                    const VkDescriptorType types[4] = {
                        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                    };
                    const VkImageView views[4] = {src.view, jEyeDepthImg.view, jNormalClassImg.view, dst.view};
                    updateBindings(jDepthFogPass, types, views, 4u, nearestSampler);
                    vk.vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, jDepthFogPass.pipeline);
                    vk.vkCmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, jDepthFogPass.pipeLayout,
                                               0u, 1u, &jDepthFogPass.sets[curSlot], 0u, nullptr);
                    vk.vkCmdPushConstants(ctx.cmd, jDepthFogPass.pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                                          0u, sizeof(push), &push);
                    vk.vkCmdDispatch(ctx.cmd, (src.width + 15u) / 16u, (src.height + 7u) / 8u, 1u);
                    jDepthFogRan = true;
                    jLastFogSceneClass = sceneClass;
                    jLastFogNearZ = nearZ;
                    jLastFogFarZ = farZ;
                    jLastFogStrength = push.strength;
                    return true;
                },
            });
        }

        void registerBuiltins()
        {
            passes.clear();

            // 1. Deinterlacing (after SxS scaling, only in SMODE2 field mode INT=1, FFMD=0 and !movie).
            passes.push_back(FramePass{
                "deinterlace",
                false,
                [](const FramePacket &pkt) {
                    const auto mode = static_cast<ps2post::DeinterlaceMode>(ps2post::deinterlace.load(std::memory_order_relaxed));
                    const uint32_t effH = pkt.color.height ? pkt.color.height : pkt.nativeHeight * std::max(pkt.scale, 1u);
                    return mode != ps2post::DeinterlaceMode::Off && pkt.fieldMode && !pkt.movie && effH >= 2u;
                },
                nullptr,
                [this](const FramePassContext &ctx, const FrameGraphImageRef &src, const FrameGraphImageRef &dst) {
                    if (!ensureComputePass(deinterlacePass, ps2vk_shaders::kPpDeinterlaceSpv,
                                           sizeof(ps2vk_shaders::kPpDeinterlaceSpv),
                                           {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                                            VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
                                           sizeof(DeinterlacePush)))
                        return false;

                    const auto mode = static_cast<ps2post::DeinterlaceMode>(ps2post::deinterlace.load(std::memory_order_relaxed));
                    const bool wantAdaptive = (mode == ps2post::DeinterlaceMode::Adaptive);
                    const uint32_t parity = ctx.packet.oddField ? 1u : 0u;
                    const uint32_t scale = std::max(ctx.packet.scale, 1u);

                    if (ctx.fresh && ctx.packet.vsyncTick != 0u && histLastTick != 0u &&
                        ctx.packet.vsyncTick < histLastTick)
                    {
                        histValid[0] = histValid[1] = false;
                        histLastTick = 0u;
                    }

                    const uint32_t prev1Idx = histNextWrite ^ 1u;
                    const uint32_t prev2Idx = histNextWrite;
                    const bool hasHist = wantAdaptive &&
                                         histValid[0] && histValid[1] &&
                                         hist[0].w == src.width && hist[0].h == src.height &&
                                         hist[1].w == src.width && hist[1].h == src.height &&
                                         histScale[0] == scale && histScale[1] == scale &&
                                         histParity[prev1Idx] != parity && histParity[prev2Idx] == parity;

                    const VkImageView vPrev1 = hasHist ? hist[prev1Idx].view : src.view;
                    const VkImageView vPrev2 = hasHist ? hist[prev2Idx].view : src.view;
                    if (deinterlacePass.boundGen[curSlot] != resourceGen ||
                        deinterlacePass.boundViews[curSlot][0] != src.view || deinterlacePass.boundViews[curSlot][1] != vPrev1 ||
                        deinterlacePass.boundViews[curSlot][2] != vPrev2 || deinterlacePass.boundViews[curSlot][3] != dst.view)
                    {
                        const VkDescriptorImageInfo imgs[4] = {
                            {VK_NULL_HANDLE, src.view, VK_IMAGE_LAYOUT_GENERAL},
                            {VK_NULL_HANDLE, vPrev1, VK_IMAGE_LAYOUT_GENERAL},
                            {VK_NULL_HANDLE, vPrev2, VK_IMAGE_LAYOUT_GENERAL},
                            {VK_NULL_HANDLE, dst.view, VK_IMAGE_LAYOUT_GENERAL},
                        };
                        VkWriteDescriptorSet wr[4]{};
                        for (uint32_t i = 0; i < 4u; ++i)
                        {
                            wr[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                            wr[i].dstSet = deinterlacePass.sets[curSlot];
                            wr[i].dstBinding = i;
                            wr[i].descriptorCount = 1;
                            wr[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
                            wr[i].pImageInfo = &imgs[i];
                        }
                        vk.vkUpdateDescriptorSets(device, 4u, wr, 0, nullptr);
                        deinterlacePass.boundViews[curSlot] = {src.view, vPrev1, vPrev2, dst.view};
                        deinterlacePass.boundGen[curSlot] = resourceGen;
                    }

                    vk.vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, deinterlacePass.pipeline);
                    vk.vkCmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, deinterlacePass.pipeLayout,
                                               0, 1, &deinterlacePass.sets[curSlot], 0, nullptr);
                    const DeinterlacePush push{
                        static_cast<int32_t>(src.width),
                        static_cast<int32_t>(src.height),
                        scale,
                        parity,
                        wantAdaptive ? 2u : 1u,
                        hasHist ? 1u : 0u,
                    };
                    vk.vkCmdPushConstants(ctx.cmd, deinterlacePass.pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                                          0, sizeof(push), &push);
                    vk.vkCmdDispatch(ctx.cmd, (dst.width + 15u) / 16u, (dst.height + 7u) / 8u, 1u);

                    // Save current fresh field into history slot `prev2Idx` (already read by shader above).
                    if (wantAdaptive && ctx.fresh)
                    {
                        ImageRes &slot = hist[histNextWrite];
                        if (ensureImage(slot, src.width, src.height,
                                        VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_STORAGE_BIT))
                        {
                            const bool undef = (slot.layout == VK_IMAGE_LAYOUT_UNDEFINED);
                            imageBarrier(vk, ctx.cmd, src.image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                         VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
                            imageBarrier(vk, ctx.cmd, slot.image, slot.layout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                         undef ? 0u : VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                                         undef ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT : VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                         VK_PIPELINE_STAGE_TRANSFER_BIT);
                            VkImageCopy cp{};
                            cp.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                            cp.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                            cp.extent = {src.width, src.height, 1};
                            vk.vkCmdCopyImage(ctx.cmd, src.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                              slot.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &cp);
                            imageBarrier(vk, ctx.cmd, slot.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                                         VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                                         VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                            imageBarrier(vk, ctx.cmd, src.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                                         VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT,
                                         VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                            slot.layout = VK_IMAGE_LAYOUT_GENERAL;
                            histValid[histNextWrite] = true;
                            histParity[histNextWrite] = parity;
                            histScale[histNextWrite] = scale;
                            histNextWrite ^= 1u;
                            histLastTick = ctx.packet.vsyncTick;
                        }
                    }
                    return true;
                },
            });

            // 2. Tonemap (Off / ACES / Reinhard / Filmic).
            passes.push_back(FramePass{
                "tonemap",
                true,
                [](const FramePacket &pkt) {
                    return !pkt.movie &&
                           static_cast<ps2post::TonemapMode>(ps2post::tonemap.load(std::memory_order_relaxed)) !=
                               ps2post::TonemapMode::Off;
                },
                nullptr,
                [this](const FramePassContext &ctx, const FrameGraphImageRef &src, const FrameGraphImageRef &dst) {
                    if (!ensureSampler() ||
                        !ensureComputePass(tonemapPass, ps2vk_shaders::kPpTonemapSpv,
                                           sizeof(ps2vk_shaders::kPpTonemapSpv),
                                           {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
                                           sizeof(TonemapPush)))
                        return false;
                    updateTwoImages(tonemapPass, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, src.view, dst.view, linearSampler);
                    vk.vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, tonemapPass.pipeline);
                    vk.vkCmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, tonemapPass.pipeLayout,
                                               0, 1, &tonemapPass.sets[curSlot], 0, nullptr);
                    const TonemapPush push{
                        static_cast<int32_t>(dst.width),
                        static_cast<int32_t>(dst.height),
                        static_cast<uint32_t>(ps2post::tonemap.load(std::memory_order_relaxed)),
                        1.0f,
                        static_cast<int32_t>(src.width),
                        static_cast<int32_t>(src.height),
                    };
                    vk.vkCmdPushConstants(ctx.cmd, tonemapPass.pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                                          0, sizeof(push), &push);
                    vk.vkCmdDispatch(ctx.cmd, (dst.width + 15u) / 16u, (dst.height + 7u) / 8u, 1u);
                    return true;
                },
            });

            // 3. Anti-aliasing (FXAA).
            passes.push_back(FramePass{
                "fxaa",
                true,
                [](const FramePacket &pkt) { return !pkt.movie && ps2post::fxaa.load(std::memory_order_relaxed); },
                nullptr,
                [this](const FramePassContext &ctx, const FrameGraphImageRef &src, const FrameGraphImageRef &dst) {
                    if (!ensureSampler() ||
                        !ensureComputePass(fxaaPass, ps2vk_shaders::kPpFxaaSpv,
                                           sizeof(ps2vk_shaders::kPpFxaaSpv),
                                           {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
                                           sizeof(FxaaPush)))
                        return false;
                    updateTwoImages(fxaaPass, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, src.view, dst.view, linearSampler);
                    vk.vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, fxaaPass.pipeline);
                    vk.vkCmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, fxaaPass.pipeLayout,
                                               0, 1, &fxaaPass.sets[curSlot], 0, nullptr);
                    const FxaaPush push{
                        static_cast<int32_t>(src.width),
                        static_cast<int32_t>(src.height),
                    };
                    vk.vkCmdPushConstants(ctx.cmd, fxaaPass.pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                                          0, sizeof(push), &push);
                    vk.vkCmdDispatch(ctx.cmd, (dst.width + 15u) / 16u, (dst.height + 7u) / 8u, 1u);
                    return true;
                },
            });

            // 4. Sharpening (AMD FidelityFX CAS).
            passes.push_back(FramePass{
                "cas",
                false,
                [](const FramePacket &pkt) {
                    return !pkt.movie && ps2post::cas.load(std::memory_order_relaxed) &&
                           ps2post::casStrength.load(std::memory_order_relaxed) > 0.0f;
                },
                nullptr,
                [this](const FramePassContext &ctx, const FrameGraphImageRef &src, const FrameGraphImageRef &dst) {
                    if (!ensureComputePass(casPass, ps2vk_shaders::kPpCasSpv,
                                           sizeof(ps2vk_shaders::kPpCasSpv),
                                           {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
                                           sizeof(CasPush)))
                        return false;
                    updateTwoImages(casPass, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, src.view, dst.view, VK_NULL_HANDLE);
                    vk.vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, casPass.pipeline);
                    vk.vkCmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, casPass.pipeLayout,
                                               0, 1, &casPass.sets[curSlot], 0, nullptr);
                    const CasPush push{
                        static_cast<int32_t>(dst.width),
                        static_cast<int32_t>(dst.height),
                        std::clamp(ps2post::casStrength.load(std::memory_order_relaxed), 0.0f, 1.0f),
                    };
                    vk.vkCmdPushConstants(ctx.cmd, casPass.pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                                          0, sizeof(push), &push);
                    vk.vkCmdDispatch(ctx.cmd, (dst.width + 15u) / 16u, (dst.height + 7u) / 8u, 1u);
                    return true;
                },
            });

            // 5. Optional CRT filter (outputs at display letterbox extent while respecting PS2 native resolution).
            passes.push_back(FramePass{
                "crt",
                true,
                [](const FramePacket &pkt) { return !pkt.movie && ps2post::crt.load(std::memory_order_relaxed); },
                [](const FramePassContext &ctx, uint32_t &outW, uint32_t &outH) {
                    if (ctx.targetWidth > 0u && ctx.targetHeight > 0u)
                    {
                        outW = ctx.targetWidth;
                        outH = ctx.targetHeight;
                    }
                },
                [this](const FramePassContext &ctx, const FrameGraphImageRef &src, const FrameGraphImageRef &dst) {
                    if (!ensureSampler() ||
                        !ensureComputePass(crtPass, ps2vk_shaders::kPpCrtSpv,
                                           sizeof(ps2vk_shaders::kPpCrtSpv),
                                           {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
                                           sizeof(CrtPush)))
                        return false;
                    updateTwoImages(crtPass, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, src.view, dst.view, linearSampler);
                    vk.vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, crtPass.pipeline);
                    vk.vkCmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, crtPass.pipeLayout,
                                               0, 1, &crtPass.sets[curSlot], 0, nullptr);
                    const uint32_t natW = ctx.packet.nativeWidth ? ctx.packet.nativeWidth : src.width;
                    const uint32_t natH = ctx.packet.nativeHeight ? ctx.packet.nativeHeight : src.height;
                    const CrtPush push{
                        static_cast<int32_t>(src.width),
                        static_cast<int32_t>(src.height),
                        static_cast<int32_t>(dst.width),
                        static_cast<int32_t>(dst.height),
                        static_cast<int32_t>(natW),
                        static_cast<int32_t>(natH),
                    };
                    vk.vkCmdPushConstants(ctx.cmd, crtPass.pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                                          0, sizeof(push), &push);
                    vk.vkCmdDispatch(ctx.cmd, (dst.width + 15u) / 16u, (dst.height + 7u) / 8u, 1u);
                    return true;
                },
            });

            // 6. Color grading (3D LUT preset or .cube file; optionally fused with adjacent tonemap).
            passes.push_back(FramePass{
                "color_grade",
                true,
                [](const FramePacket &pkt) {
                    if (pkt.movie ||
                        static_cast<ps2post::LutPreset>(ps2post::lut.load(std::memory_order_relaxed)) ==
                            ps2post::LutPreset::Off)
                        return false;
                    std::string err;
                    return ps2post::resolveActiveLut(nullptr, err);
                },
                nullptr,
                [this](const FramePassContext &ctx, const FrameGraphImageRef &src, const FrameGraphImageRef &dst) {
                    if (!ensureLutReady())
                        return false;
                    if (lutPass.boundGen[curSlot] != resourceGen ||
                        lutPass.boundViews[curSlot][0] != src.view || lutPass.boundViews[curSlot][1] != dst.view ||
                        lutPass.boundSampler[curSlot] != linearSampler || lutPass.boundBuffer[curSlot] != lutBuf)
                    {
                        const VkDescriptorImageInfo imgs[2] = {
                            {linearSampler, src.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                            {VK_NULL_HANDLE, dst.view, VK_IMAGE_LAYOUT_GENERAL},
                        };
                        const VkDescriptorBufferInfo bufInfo{lutBuf, 0, VK_WHOLE_SIZE};
                        VkWriteDescriptorSet wr[3]{};
                        wr[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                        wr[0].dstSet = lutPass.sets[curSlot];
                        wr[0].dstBinding = 0;
                        wr[0].descriptorCount = 1;
                        wr[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                        wr[0].pImageInfo = &imgs[0];
                        wr[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                        wr[1].dstSet = lutPass.sets[curSlot];
                        wr[1].dstBinding = 1;
                        wr[1].descriptorCount = 1;
                        wr[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
                        wr[1].pImageInfo = &imgs[1];
                        wr[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                        wr[2].dstSet = lutPass.sets[curSlot];
                        wr[2].dstBinding = 2;
                        wr[2].descriptorCount = 1;
                        wr[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                        wr[2].pBufferInfo = &bufInfo;
                        vk.vkUpdateDescriptorSets(device, 3u, wr, 0, nullptr);
                        lutPass.boundViews[curSlot] = {src.view, dst.view, VK_NULL_HANDLE, VK_NULL_HANDLE};
                        lutPass.boundSampler[curSlot] = linearSampler;
                        lutPass.boundBuffer[curSlot] = lutBuf;
                        lutPass.boundGen[curSlot] = resourceGen;
                    }

                    vk.vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, lutPass.pipeline);
                    vk.vkCmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, lutPass.pipeLayout,
                                               0, 1, &lutPass.sets[curSlot], 0, nullptr);
                    const LutPush push{
                        static_cast<int32_t>(dst.width),
                        static_cast<int32_t>(dst.height),
                        lutSize,
                        fusedTonemapMode,
                        {lutDomainMin[0], lutDomainMin[1], lutDomainMin[2], 0.0f},
                        {lutDomainMax[0], lutDomainMax[1], lutDomainMax[2], 1.0f},
                        static_cast<int32_t>(src.width),
                        static_cast<int32_t>(src.height),
                        1.0f,
                        0u,
                    };
                    vk.vkCmdPushConstants(ctx.cmd, lutPass.pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                                          0, sizeof(push), &push);
                    vk.vkCmdDispatch(ctx.cmd, (dst.width + 15u) / 16u, (dst.height + 7u) / 8u, 1u);
                    return true;
                },
            });

            // 7. Etapa N: Native HDR grading & light lift (RGBA8 -> linear scRGB RGBA16F).
            passes.push_back(FramePass{
                "hdr_scene",
                true,
                [](const FramePacket &pkt) {
                    return !pkt.movie && ps2post::isHdrGradingActive();
                },
                nullptr,
                [this](const FramePassContext &ctx, const FrameGraphImageRef &src, const FrameGraphImageRef &dst) {
                    if (!ensureSampler() ||
                        !ensureComputePass(hdrScenePass, ps2vk_shaders::kPpHdrSceneSpv,
                                           sizeof(ps2vk_shaders::kPpHdrSceneSpv),
                                           {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                            VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                            VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                            VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
                                           sizeof(HdrScenePush)))
                        return false;

                    const float rawPaper = ps2post::effectiveHdrPaperNits() / 80.0f;
                    const float rawPeak = ps2post::effectiveHdrPeakNits() / 80.0f;
                    const float lightsBoost = ps2post::hdrLightsValue();
                    const float contrastVal = ps2post::hdrContrastValue();
                    const bool isPure3d = (ctx.packet.drawTagMask & kDrawTagBackgroundMask) == 0u;
                    const bool dynOn = ps2post::hdrDynamic.load(std::memory_order_relaxed);
                    const bool gamma22 = ps2post::hdrGamma22.load(std::memory_order_relaxed);
                    const bool debugTint = ps2post::hdrDebugTint.load(std::memory_order_relaxed);
                    const int32_t maskStepPx = (dst.height >= 1080u) ? static_cast<int32_t>(dst.height / 540u) : 1;

                    // 7a. Rasterize additive light boxes into RGBA8 soft ellipse mask (or bind 1x1 zero dummy).
                    const uint32_t lightCount =
                        (!ctx.packet.hdrLights.empty() && lightsBoost > 0.0f && rawPeak > rawPaper)
                            ? static_cast<uint32_t>(std::min<size_t>(ctx.packet.hdrLights.size(), kHdrMaxLightBoxes))
                            : 0u;
                    VkImageView lightView = VK_NULL_HANDLE;
                    if (lightCount > 0u)
                    {
                        const uint32_t lmW = std::max(1u, std::min(src.width, 960u));
                        const uint32_t lmH = std::max(1u, std::min(src.height, 540u));
                        if (ensureImage(hdrLightMask, lmW, lmH,
                                        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                                        VK_FORMAT_R8G8B8A8_UNORM) &&
                            ensureHdrLightBuffer() &&
                            ensureComputePass(hdrLightsPass, ps2vk_shaders::kPpHdrLightsSpv,
                                              sizeof(ps2vk_shaders::kPpHdrLightsSpv),
                                              {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                                              sizeof(HdrLightsPush)))
                        {
                            float *dstBoxes = static_cast<float *>(hdrLightMapped[curSlot]);
                            for (uint32_t i = 0u; i < lightCount; ++i)
                            {
                                const GSHdrLightBox &b = ctx.packet.hdrLights[i];
                                dstBoxes[i * 4u + 0u] = b.x0;
                                dstBoxes[i * 4u + 1u] = b.y0;
                                dstBoxes[i * 4u + 2u] = b.x1;
                                dstBoxes[i * 4u + 3u] = b.y1;
                            }
                            if (hdrLightsPass.boundGen[curSlot] != resourceGen ||
                                hdrLightsPass.boundViews[curSlot][0] != hdrLightMask.view ||
                                hdrLightsPass.boundBuffer[curSlot] != hdrLightBuf[curSlot])
                            {
                                const VkDescriptorImageInfo img{VK_NULL_HANDLE, hdrLightMask.view, VK_IMAGE_LAYOUT_GENERAL};
                                const VkDescriptorBufferInfo buf{hdrLightBuf[curSlot], 0, VK_WHOLE_SIZE};
                                VkWriteDescriptorSet wr[2]{};
                                wr[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                                wr[0].dstSet = hdrLightsPass.sets[curSlot];
                                wr[0].dstBinding = 0;
                                wr[0].descriptorCount = 1;
                                wr[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
                                wr[0].pImageInfo = &img;
                                wr[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                                wr[1].dstSet = hdrLightsPass.sets[curSlot];
                                wr[1].dstBinding = 1;
                                wr[1].descriptorCount = 1;
                                wr[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                                wr[1].pBufferInfo = &buf;
                                vk.vkUpdateDescriptorSets(device, 2u, wr, 0, nullptr);
                                hdrLightsPass.boundViews[curSlot] = {hdrLightMask.view, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
                                hdrLightsPass.boundBuffer[curSlot] = hdrLightBuf[curSlot];
                                hdrLightsPass.boundGen[curSlot] = resourceGen;
                            }
                            const bool undef = (hdrLightMask.layout == VK_IMAGE_LAYOUT_UNDEFINED);
                            imageBarrier(vk, ctx.cmd, hdrLightMask.image, hdrLightMask.layout, VK_IMAGE_LAYOUT_GENERAL,
                                         undef ? 0u : VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                                         undef ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT : VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                            vk.vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, hdrLightsPass.pipeline);
                            vk.vkCmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, hdrLightsPass.pipeLayout,
                                                       0, 1, &hdrLightsPass.sets[curSlot], 0, nullptr);
                            const HdrLightsPush lpush{static_cast<int32_t>(lmW), static_cast<int32_t>(lmH), lightCount, 0u};
                            vk.vkCmdPushConstants(ctx.cmd, hdrLightsPass.pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                                                  0, sizeof(lpush), &lpush);
                            vk.vkCmdDispatch(ctx.cmd, (lmW + 15u) / 16u, (lmH + 7u) / 8u, 1u);
                            imageBarrier(vk, ctx.cmd, hdrLightMask.image, VK_IMAGE_LAYOUT_GENERAL,
                                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                         VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                            hdrLightMask.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                            lightView = hdrLightMask.view;
                        }
                    }
                    const bool hasLights = (lightView != VK_NULL_HANDLE);
                    if (!hasLights)
                    {
                        if (!ensureZeroDummyImage(ctx.cmd, hdrDummyRgba8, VK_FORMAT_R8G8B8A8_UNORM))
                            return false;
                        lightView = hdrDummyRgba8.view;
                    }

                    const int32_t baseFlags =
                        (gamma22 ? 1 : 0) |
                        (dynOn ? 2 : 0) |
                        (hasLights ? 4 : 0) |
                        (debugTint ? 8 : 0) |
                        (isPure3d ? 16 : 0);

                    HdrScenePush push{
                        {rawPaper, rawPeak, lightsBoost, std::clamp(ps2post::hdrKnee.load(std::memory_order_relaxed), 0.0f, 0.95f)},
                        {0.4f * contrastVal, isPure3d ? 0.45f * contrastVal : 0.0f, 0.85f, 1.0f},
                        {0.5f, 0.015f, 0.30f, 0.0f},
                        {static_cast<int32_t>(src.width), static_cast<int32_t>(src.height), baseFlags, maskStepPx},
                    };

                    // 7b. Dynamic GPU exposure & highlight compressor (64x36 stats -> 1x1 ping-pong adapt).
                    VkImageView adaptView = VK_NULL_HANDLE;
                    bool dynReady = false;
                    if (dynOn)
                    {
                        if (!ensureZeroDummyImage(ctx.cmd, hdrDummyRgba32f, VK_FORMAT_R32G32B32A32_SFLOAT))
                            return false;

                        if (hdrAdaptValid && !ctx.fresh)
                        {
                            adaptView = hdrAdaptImg[hdrAdaptCur].view;
                            dynReady = (adaptView != VK_NULL_HANDLE);
                        }
                        else if (ensureImage(hdrStatsImg, kHdrDynStatsW, kHdrDynStatsH,
                                             VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                                             VK_FORMAT_R16G16B16A16_SFLOAT) &&
                                 ensureImage(hdrAdaptImg[0], 1u, 1u,
                                             VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                                             VK_FORMAT_R32G32B32A32_SFLOAT) &&
                                 ensureImage(hdrAdaptImg[1], 1u, 1u,
                                             VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                                             VK_FORMAT_R32G32B32A32_SFLOAT) &&
                                 ensureComputePass(hdrStatsPass, ps2vk_shaders::kPpHdrStatsSpv,
                                                   sizeof(ps2vk_shaders::kPpHdrStatsSpv),
                                                   {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                                    VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                                    VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
                                                   sizeof(HdrScenePush)) &&
                                 ensureComputePass(hdrAdaptPass, ps2vk_shaders::kPpHdrAdaptSpv,
                                                   sizeof(ps2vk_shaders::kPpHdrAdaptSpv),
                                                   {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                                    VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                                    VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
                                                   sizeof(HdrAdaptPush)))
                        {
                            if (hdrStatsPass.boundGen[curSlot] != resourceGen ||
                                hdrStatsPass.boundViews[curSlot][0] != src.view ||
                                hdrStatsPass.boundViews[curSlot][1] != lightView ||
                                hdrStatsPass.boundViews[curSlot][2] != hdrStatsImg.view)
                            {
                                const VkDescriptorImageInfo imgs[3] = {
                                    {linearSampler, src.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                                    {linearSampler, lightView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                                    {VK_NULL_HANDLE, hdrStatsImg.view, VK_IMAGE_LAYOUT_GENERAL},
                                };
                                VkWriteDescriptorSet wr[3]{};
                                for (uint32_t i = 0u; i < 3u; ++i)
                                {
                                    wr[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                                    wr[i].dstSet = hdrStatsPass.sets[curSlot];
                                    wr[i].dstBinding = i;
                                    wr[i].descriptorCount = 1;
                                    wr[i].descriptorType = (i == 2u) ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                                                                     : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                                    wr[i].pImageInfo = &imgs[i];
                                }
                                vk.vkUpdateDescriptorSets(device, 3u, wr, 0, nullptr);
                                hdrStatsPass.boundViews[curSlot] = {src.view, lightView, hdrStatsImg.view, VK_NULL_HANDLE};
                                hdrStatsPass.boundGen[curSlot] = resourceGen;
                            }
                            const bool stUndef = (hdrStatsImg.layout == VK_IMAGE_LAYOUT_UNDEFINED);
                            imageBarrier(vk, ctx.cmd, hdrStatsImg.image, hdrStatsImg.layout, VK_IMAGE_LAYOUT_GENERAL,
                                         stUndef ? 0u : VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                                         stUndef ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT : VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                            vk.vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, hdrStatsPass.pipeline);
                            vk.vkCmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, hdrStatsPass.pipeLayout,
                                                       0, 1, &hdrStatsPass.sets[curSlot], 0, nullptr);
                            vk.vkCmdPushConstants(ctx.cmd, hdrStatsPass.pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                                                  0, sizeof(push), &push);
                            vk.vkCmdDispatch(ctx.cmd, (kHdrDynStatsW + 15u) / 16u, (kHdrDynStatsH + 7u) / 8u, 1u);
                            imageBarrier(vk, ctx.cmd, hdrStatsImg.image, VK_IMAGE_LAYOUT_GENERAL,
                                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                         VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                            hdrStatsImg.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

                            const uint64_t nowNs = static_cast<uint64_t>(
                                std::chrono::duration_cast<std::chrono::nanoseconds>(
                                    std::chrono::steady_clock::now().time_since_epoch())
                                    .count());
                            float dt = hdrAdaptLastNs ? static_cast<float>(nowNs - hdrAdaptLastNs) * 1e-9f : 1.0f;
                            dt = std::clamp(dt, 0.0f, 0.25f);
                            hdrAdaptLastNs = nowNs;
                            const float k = hdrAdaptValid ? (1.0f - std::exp(-dt / kHdrDynAdaptSpeed)) : 1.0f;
                            const float kCut = hdrAdaptValid ? (1.0f - std::exp(-4.0f * dt / kHdrDynAdaptSpeed)) : 1.0f;

                            const uint32_t nextIdx = hdrAdaptValid ? (hdrAdaptCur ^ 1u) : hdrAdaptCur;
                            const VkImageView prevView = hdrAdaptValid ? hdrAdaptImg[hdrAdaptCur].view : hdrDummyRgba32f.view;
                            ImageRes &dstAdapt = hdrAdaptImg[nextIdx];

                            if (hdrAdaptPass.boundGen[curSlot] != resourceGen ||
                                hdrAdaptPass.boundViews[curSlot][0] != hdrStatsImg.view ||
                                hdrAdaptPass.boundViews[curSlot][1] != prevView ||
                                hdrAdaptPass.boundViews[curSlot][2] != dstAdapt.view)
                            {
                                const VkDescriptorImageInfo imgs[3] = {
                                    {nearestSampler, hdrStatsImg.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                                    {nearestSampler, prevView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                                    {VK_NULL_HANDLE, dstAdapt.view, VK_IMAGE_LAYOUT_GENERAL},
                                };
                                VkWriteDescriptorSet wr[3]{};
                                for (uint32_t i = 0u; i < 3u; ++i)
                                {
                                    wr[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                                    wr[i].dstSet = hdrAdaptPass.sets[curSlot];
                                    wr[i].dstBinding = i;
                                    wr[i].descriptorCount = 1;
                                    wr[i].descriptorType = (i == 2u) ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                                                                     : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                                    wr[i].pImageInfo = &imgs[i];
                                }
                                vk.vkUpdateDescriptorSets(device, 3u, wr, 0, nullptr);
                                hdrAdaptPass.boundViews[curSlot] = {hdrStatsImg.view, prevView, dstAdapt.view, VK_NULL_HANDLE};
                                hdrAdaptPass.boundGen[curSlot] = resourceGen;
                            }
                            const bool adUndef = (dstAdapt.layout == VK_IMAGE_LAYOUT_UNDEFINED);
                            imageBarrier(vk, ctx.cmd, dstAdapt.image, dstAdapt.layout, VK_IMAGE_LAYOUT_GENERAL,
                                         adUndef ? 0u : VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                                         adUndef ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT : VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                            vk.vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, hdrAdaptPass.pipeline);
                            vk.vkCmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, hdrAdaptPass.pipeLayout,
                                                       0, 1, &hdrAdaptPass.sets[curSlot], 0, nullptr);
                            const HdrAdaptPush apush{k, kCut, 0.0f, 0.0f};
                            vk.vkCmdPushConstants(ctx.cmd, hdrAdaptPass.pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                                                  0, sizeof(apush), &apush);
                            vk.vkCmdDispatch(ctx.cmd, 1u, 1u, 1u);
                            imageBarrier(vk, ctx.cmd, dstAdapt.image, VK_IMAGE_LAYOUT_GENERAL,
                                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                         VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                            dstAdapt.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                            hdrAdaptCur = nextIdx;
                            hdrAdaptValid = true;
                            adaptView = dstAdapt.view;
                            dynReady = true;
                        }
                    }
                    else
                    {
                        hdrAdaptValid = false;
                        hdrAdaptLastNs = 0u;
                    }

                    if (!dynReady)
                    {
                        if (!ensureZeroDummyImage(ctx.cmd, hdrDummyRgba32f, VK_FORMAT_R32G32B32A32_SFLOAT))
                            return false;
                        adaptView = hdrDummyRgba32f.view;
                        push.params3[2] &= ~2;
                    }

                    push.params3[0] = static_cast<int32_t>(dst.width);
                    push.params3[1] = static_cast<int32_t>(dst.height);

                    if (hdrScenePass.boundGen[curSlot] != resourceGen ||
                        hdrScenePass.boundViews[curSlot][0] != src.view ||
                        hdrScenePass.boundViews[curSlot][1] != lightView ||
                        hdrScenePass.boundViews[curSlot][2] != adaptView ||
                        hdrScenePass.boundViews[curSlot][3] != dst.view)
                    {
                        const VkDescriptorImageInfo imgs[4] = {
                            {linearSampler, src.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                            {linearSampler, lightView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                            {nearestSampler, adaptView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                            {VK_NULL_HANDLE, dst.view, VK_IMAGE_LAYOUT_GENERAL},
                        };
                        VkWriteDescriptorSet wr[4]{};
                        for (uint32_t i = 0u; i < 4u; ++i)
                        {
                            wr[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                            wr[i].dstSet = hdrScenePass.sets[curSlot];
                            wr[i].dstBinding = i;
                            wr[i].descriptorCount = 1;
                            wr[i].descriptorType = (i == 3u) ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                                                             : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                            wr[i].pImageInfo = &imgs[i];
                        }
                        vk.vkUpdateDescriptorSets(device, 4u, wr, 0, nullptr);
                        hdrScenePass.boundViews[curSlot] = {src.view, lightView, adaptView, dst.view};
                        hdrScenePass.boundGen[curSlot] = resourceGen;
                    }

                    vk.vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, hdrScenePass.pipeline);
                    vk.vkCmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, hdrScenePass.pipeLayout,
                                               0, 1, &hdrScenePass.sets[curSlot], 0, nullptr);
                    vk.vkCmdPushConstants(ctx.cmd, hdrScenePass.pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                                          0, sizeof(push), &push);
                    vk.vkCmdDispatch(ctx.cmd, (dst.width + 15u) / 16u, (dst.height + 7u) / 8u, 1u);
                    return true;
                },
                [](const FramePassContext &, VkFormat) { return VK_FORMAT_R16G16B16A16_SFLOAT; },
            });

            // 8. Separated premultiplied UI composition (runs cleanly after CRT/Tonemap/FXAA/CAS/LUT/HDR).
            passes.push_back(FramePass{
                "ui_compose",
                true,
                [](const FramePacket &pkt) {
                    return !pkt.movie && pkt.ui.valid && pkt.ui.width > 0u && pkt.ui.height > 0u;
                },
                [](const FramePassContext &ctx, uint32_t &outW, uint32_t &outH) {
                    if (ctx.packet.contentAspect > (4.0f / 3.0f) + 0.01f &&
                        ctx.targetWidth > 0u && ctx.targetHeight > 0u)
                    {
                        outW = ctx.targetWidth;
                        outH = ctx.targetHeight;
                    }
                },
                [this](const FramePassContext &ctx, const FrameGraphImageRef &src, const FrameGraphImageRef &dst) {
                    const bool hdrOut = (dst.format == VK_FORMAT_R16G16B16A16_SFLOAT);
                    ComputePassRes &passRes = hdrOut ? uiComposeHdrPass : uiComposePass;
                    const uint32_t *spv = hdrOut ? ps2vk_shaders::kPpUiComposeHdrSpv : ps2vk_shaders::kPpUiComposeSpv;
                    const size_t spvBytes = hdrOut ? sizeof(ps2vk_shaders::kPpUiComposeHdrSpv)
                                                   : sizeof(ps2vk_shaders::kPpUiComposeSpv);
                    if (ctx.uiView == VK_NULL_HANDLE || !ensureSampler() ||
                        !ensureComputePass(passRes, spv, spvBytes,
                                           {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                                            VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER},
                                           sizeof(UiComposePush)))
                        return false;
                    if (passRes.boundGen[curSlot] != resourceGen ||
                        passRes.boundViews[curSlot][0] != src.view ||
                        passRes.boundViews[curSlot][1] != dst.view ||
                        passRes.boundViews[curSlot][2] != ctx.uiView ||
                        passRes.boundSampler[curSlot] != linearSampler)
                    {
                        const VkDescriptorImageInfo imgs[3] = {
                            {linearSampler, src.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                            {VK_NULL_HANDLE, dst.view, VK_IMAGE_LAYOUT_GENERAL},
                            {linearSampler, ctx.uiView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                        };
                        VkWriteDescriptorSet wr[3]{};
                        for (uint32_t i = 0; i < 3u; ++i)
                        {
                            wr[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                            wr[i].dstSet = passRes.sets[curSlot];
                            wr[i].dstBinding = i;
                            wr[i].descriptorCount = 1;
                            wr[i].descriptorType = (i == 1u) ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                                                             : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                            wr[i].pImageInfo = &imgs[i];
                        }
                        vk.vkUpdateDescriptorSets(device, 3u, wr, 0, nullptr);
                        passRes.boundViews[curSlot] = {src.view, dst.view, ctx.uiView, VK_NULL_HANDLE};
                        passRes.boundSampler[curSlot] = linearSampler;
                        passRes.boundGen[curSlot] = resourceGen;
                    }

                    vk.vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, passRes.pipeline);
                    vk.vkCmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, passRes.pipeLayout,
                                               0, 1, &passRes.sets[curSlot], 0, nullptr);
                    const float gain = hdrOut ? (ps2post::effectiveHdrPaperNits() / 80.0f) : 1.0f;
                    const uint32_t flags = (hdrOut && ps2post::hdrGamma22.load(std::memory_order_relaxed)) ? 1u : 0u;
                    UiComposePush push{
                        static_cast<int32_t>(dst.width),
                        static_cast<int32_t>(dst.height),
                        gain,
                        flags,
                        {0.0f, 0.0f, 1.0f, 1.0f},
                        static_cast<int32_t>(src.width),
                        static_cast<int32_t>(src.height),
                        0,
                        0,
                    };
                    computeUiAnchorRect(ctx.packet.contentAspect, push.anchorRect);
                    vk.vkCmdPushConstants(ctx.cmd, passRes.pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                                          0, sizeof(push), &push);
                    vk.vkCmdDispatch(ctx.cmd, (dst.width + 15u) / 16u, (dst.height + 7u) / 8u, 1u);
                    return true;
                },
                [](const FramePassContext &, VkFormat srcFormat) {
                    return (srcFormat == VK_FORMAT_R16G16B16A16_SFLOAT)
                               ? VK_FORMAT_R16G16B16A16_SFLOAT
                               : VK_FORMAT_R8G8B8A8_UNORM;
                },
            });
            registerDepthPasses();
        }

        void updateBindings(ComputePassRes &r,
                            const VkDescriptorType *types,
                            const VkImageView *views,
                            uint32_t count,
                            VkSampler sampler)
        {
            bool match = (r.boundGen[curSlot] == resourceGen && r.boundSampler[curSlot] == sampler);
            for (uint32_t i = 0u; i < count && match; ++i)
                if (r.boundViews[curSlot][i] != views[i])
                    match = false;
            if (match)
                return;

            std::array<VkDescriptorImageInfo, 6> imgs{};
            std::array<VkWriteDescriptorSet, 6> wr{};
            for (uint32_t i = 0u; i < count; ++i)
            {
                const VkImageLayout layout = (types[i] == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
                                                 ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
                                                 : VK_IMAGE_LAYOUT_GENERAL;
                imgs[i] = {(types[i] == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER) ? sampler : VK_NULL_HANDLE, views[i], layout};
                wr[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                wr[i].dstSet = r.sets[curSlot];
                wr[i].dstBinding = i;
                wr[i].descriptorCount = 1u;
                wr[i].descriptorType = types[i];
                wr[i].pImageInfo = &imgs[i];
            }
            vk.vkUpdateDescriptorSets(device, count, wr.data(), 0u, nullptr);
            r.boundViews[curSlot].fill(VK_NULL_HANDLE);
            for (uint32_t i = 0u; i < count; ++i)
                r.boundViews[curSlot][i] = views[i];
            r.boundSampler[curSlot] = sampler;
            r.boundGen[curSlot] = resourceGen;
        }

        void updateTwoImages(ComputePassRes &r,
                             VkDescriptorType srcType,
                             VkImageView srcView,
                             VkImageView dstView,
                             VkSampler sampler)
        {
            if (r.boundGen[curSlot] == resourceGen && r.boundViews[curSlot][0] == srcView && r.boundViews[curSlot][1] == dstView &&
                r.boundSampler[curSlot] == sampler)
                return;
            const VkImageLayout srcLayout =
                (srcType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER) ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
                                                                       : VK_IMAGE_LAYOUT_GENERAL;
            const VkDescriptorImageInfo imgs[2] = {
                {sampler, srcView, srcLayout},
                {VK_NULL_HANDLE, dstView, VK_IMAGE_LAYOUT_GENERAL},
            };
            VkWriteDescriptorSet wr[2]{};
            wr[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            wr[0].dstSet = r.sets[curSlot];
            wr[0].dstBinding = 0;
            wr[0].descriptorCount = 1;
            wr[0].descriptorType = srcType;
            wr[0].pImageInfo = &imgs[0];

            wr[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            wr[1].dstSet = r.sets[curSlot];
            wr[1].dstBinding = 1;
            wr[1].descriptorCount = 1;
            wr[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            wr[1].pImageInfo = &imgs[1];
            vk.vkUpdateDescriptorSets(device, 2u, wr, 0, nullptr);
            r.boundViews[curSlot][0] = srcView;
            r.boundViews[curSlot][1] = dstView;
            r.boundSampler[curSlot] = sampler;
            r.boundGen[curSlot] = resourceGen;
        }
    };

    FrameGraph::FrameGraph() : m(std::make_unique<Impl>()) {}
    FrameGraph::~FrameGraph() { shutdown(); }

    bool FrameGraph::init(const GSHostGpuContext &ctx)
    {
        if (!m->load(ctx))
            return false;
        m->registerBuiltins();
        return true;
    }

    void FrameGraph::shutdown()
    {
        if (!m || !m->device)
            return;
        m->pruneScratch(true);
        m->clearHistory();
        m->destroyLutBuffer();
        m->destroyHdrResources();
        m->destroyDepthResources();
        m->destroyPassRes(m->deinterlacePass);
        m->destroyPassRes(m->jDepthPreparePass);
        m->destroyPassRes(m->jDepthNormalsMipPass);
        m->destroyPassRes(m->jRelight2dShadowPass);
        m->destroyPassRes(m->jGtaoPass);
        m->destroyPassRes(m->jGtaoApplyPass);
        m->destroyPassRes(m->jDepthFogPass);
        m->destroyPassRes(m->jContactShadowPass);
        m->destroyPassRes(m->tonemapPass);
        m->destroyPassRes(m->fxaaPass);
        m->destroyPassRes(m->casPass);
        m->destroyPassRes(m->crtPass);
        m->destroyPassRes(m->lutPass);
        m->destroyPassRes(m->hdrLightsPass);
        m->destroyPassRes(m->hdrStatsPass);
        m->destroyPassRes(m->hdrAdaptPass);
        m->destroyPassRes(m->hdrScenePass);
        m->destroyPassRes(m->uiComposePass);
        m->destroyPassRes(m->uiComposeHdrPass);
        if (m->linearSampler)
            m->vk.vkDestroySampler(m->device, m->linearSampler, nullptr);
        if (m->nearestSampler)
            m->vk.vkDestroySampler(m->device, m->nearestSampler, nullptr);
        m->linearSampler = VK_NULL_HANDLE;
        m->nearestSampler = VK_NULL_HANDLE;
        m->passes.clear();
        m->device = VK_NULL_HANDLE;
        m->physicalDevice = VK_NULL_HANDLE;
    }

    void FrameGraph::notifyInputRecreated()
    {
        if (m)
            ++m->resourceGen;
    }

    void FrameGraph::setWaitIdleCallback(std::function<void()> cb)
    {
        if (m)
            m->waitIdleCb = std::move(cb);
    }

    void FrameGraph::registerPass(FramePass pass, const char *insertBefore)
    {
        if (insertBefore && *insertBefore)
        {
            for (auto it = m->passes.begin(); it != m->passes.end(); ++it)
            {
                if (it->name == insertBefore)
                {
                    m->passes.insert(it, std::move(pass));
                    return;
                }
            }
        }
        m->passes.push_back(std::move(pass));
    }

    std::vector<std::string> FrameGraph::activePassNames(const FramePacket &packet) const
    {
        std::vector<std::string> out;
        for (const FramePass &p : m->passes)
            if (p.isEnabled && p.isEnabled(packet))
                out.push_back(p.name);
        return out;
    }

    bool FrameGraph::inputNeedsStorage(const FramePacket &packet) const
    {
        if (!m)
            return false;
        for (const FramePass &p : m->passes)
            if (p.isEnabled && p.isEnabled(packet))
                return !p.readsSampled;
        return false;
    }

    FrameGraphOutput FrameGraph::execute(VkCommandBuffer cmd,
                                         VkImage inputImage,
                                         VkImageView inputView,
                                         uint32_t inWidth,
                                         uint32_t inHeight,
                                         uint32_t targetWidth,
                                         uint32_t targetHeight,
                                         const FramePacket &packet,
                                         bool fresh,
                                         VkImageView uiView,
                                         VkImageView depthOverride,
                                         bool inputHasStorage,
                                         uint32_t frameSlot,
                                         FrameGraphQaSnapshot *qaOut)
    {
        if (qaOut)
            *qaOut = {};
        FrameGraphOutput out{inputImage, inputView, inWidth, inHeight, false};
        if (!m->device || !cmd || !inputImage || !inputView || inWidth == 0u || inHeight == 0u)
            return out;
        m->curSlot = frameSlot % Impl::kSlots;

        if (static_cast<ps2post::DeinterlaceMode>(ps2post::deinterlace.load(std::memory_order_relaxed)) !=
                ps2post::DeinterlaceMode::Adaptive &&
            (m->hist[0].image || m->hist[1].image))
        {
            m->waitBeforeDestroy();
            m->clearHistory();
        }
        if (static_cast<ps2post::LutPreset>(ps2post::lut.load(std::memory_order_relaxed)) == ps2post::LutPreset::Off &&
            m->lutBuf)
        {
            m->waitBeforeDestroy();
            m->destroyLutBuffer();
        }
        if (!ps2post::isHdrGradingActive() &&
            (m->hdrLightBuf[0] || m->hdrLightBuf[1] || m->hdrStatsImg.image || m->hdrLightMask.image || m->hdrDummyRgba8.image))
        {
            m->waitBeforeDestroy();
            m->destroyHdrResources();
        }
        if (!ps2post::isDepthEffectActive() && m->hasDepthResources())
        {
            m->waitBeforeDestroy();
            m->destroyDepthResources();
        }
        else if (ps2post::ao.load(std::memory_order_relaxed) == static_cast<int>(ps2post::AoMode::Off) && m->jAoRawImg.image)
        {
            m->waitBeforeDestroy();
            m->destroyImage(m->jAoRawImg);
        }

        m->jPreparedValid = false;
        m->jAoRawRan = false;
        m->jDepthFogRan = false;
        FramePacket effectivePacketStorage{};
        const FramePacket *execPacket = &packet;
        if (!packet.movie && depthOverride != VK_NULL_HANDLE && !packet.depth.valid)
        {
            effectivePacketStorage = packet;
            effectivePacketStorage.depth.valid = true;
            effectivePacketStorage.depth.width = inWidth;
            effectivePacketStorage.depth.height = inHeight;
            if (effectivePacketStorage.depth.zpsm == 0u)
                effectivePacketStorage.depth.zpsm = 49u;
            execPacket = &effectivePacketStorage;
        }

        std::vector<const FramePass *> active;
        active.reserve(m->passes.size());
        bool deinterlacing = false;
        for (const FramePass &p : m->passes)
            if (p.isEnabled && p.isEnabled(*execPacket))
            {
                if (p.name == "deinterlace")
                    deinterlacing = true;
                active.push_back(&p);
            }

        if (!deinterlacing)
        {
            m->histValid[0] = m->histValid[1] = false;
            m->histLastTick = 0u;
        }

        ++m->epoch;
        if (!m->scratch.empty())
            m->pruneScratch(false);

        // Regra 1: zero passes active -> zero GPU work, zero allocations, exact bit-for-bit parity.
        if (active.empty())
            return out;

        VkImageLayout inputLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        FrameGraphImageRef cur{inputImage, inputView, inWidth, inHeight, VK_FORMAT_R8G8B8A8_UNORM};
        VkImageLayout curLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        size_t curIdx = SIZE_MAX;

        const FramePassContext ctx{cmd, inWidth, inHeight, targetWidth, targetHeight, *execPacket, fresh, uiView, depthOverride};
        m->fusedTonemapMode = 0u;
        size_t preUiIdx = SIZE_MAX;
        FrameGraphImageRef preUiRef{};
        for (size_t ai = 0u; ai < active.size(); ++ai)
        {
            const FramePass *pass = active[ai];
            // Fuse adjacent tonemap -> color_grade into a single pp_lut dispatch (zero intermediate bandwidth/quantization).
            if (pass->name == "tonemap" && ai + 1u < active.size() && active[ai + 1u]->name == "color_grade" &&
                m->ensureLutReady())
            {
                m->fusedTonemapMode = static_cast<uint32_t>(ps2post::tonemap.load(std::memory_order_relaxed));
                continue;
            }

            uint32_t dstW = cur.width;
            uint32_t dstH = cur.height;
            if (pass->outputExtent)
                pass->outputExtent(ctx, dstW, dstH);
            else if ((pass->name == "tonemap" || pass->name == "color_grade") &&
                     targetWidth > 0u && targetHeight > 0u &&
                     cur.width >= targetWidth && cur.height >= targetHeight &&
                     (cur.width > targetWidth || cur.height > targetHeight))
            {
                // Downscale directly to display resolution when only ui_compose (or nothing) follows,
                // avoiding shading 9x-12x excess pixels only to downscale them immediately in the blit.
                bool onlyUiRemains = true;
                for (size_t j = ai + 1u; j < active.size(); ++j)
                {
                    if (active[j]->name != "ui_compose")
                    {
                        onlyUiRemains = false;
                        break;
                    }
                }
                if (onlyUiRemains)
                {
                    dstW = targetWidth;
                    dstH = targetHeight;
                }
            }
            if (dstW == 0u || dstH == 0u)
                continue;

            // If inputImage omitted STORAGE_BIT (for DCC) and we reach a storage-image pass while
            // still reading inputImage (including after an earlier readsSampled pass skipped/failed),
            // stage once into a STORAGE-capable scratch image.
            if (!inputHasStorage && cur.image == inputImage && !pass->readsSampled)
            {
                const size_t stageIdx = m->acquireScratch(cur.width, cur.height, cur.format, inputImage, inputImage);
                if (stageIdx == SIZE_MAX)
                    break;
                ImageRes &stageRes = m->scratch[stageIdx];
                if (curLayout != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL)
                {
                    imageBarrier(m->vk, cmd, inputImage, curLayout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                 VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
                    inputLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                    curLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                }
                const bool stUndef = (stageRes.layout == VK_IMAGE_LAYOUT_UNDEFINED);
                imageBarrier(m->vk, cmd, stageRes.image, stageRes.layout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                             stUndef ? 0u : (VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT),
                             VK_ACCESS_TRANSFER_WRITE_BIT,
                             stUndef ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT
                                     : (VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT),
                             VK_PIPELINE_STAGE_TRANSFER_BIT);
                VkImageCopy cp{};
                cp.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                cp.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                cp.extent = {cur.width, cur.height, 1};
                m->vk.vkCmdCopyImage(cmd, inputImage, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                     stageRes.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &cp);
                stageRes.layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                cur = {stageRes.image, stageRes.view, stageRes.w, stageRes.h, stageRes.format};
                curLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                curIdx = stageIdx;
            }

            const VkFormat dstFmt = pass->outputFormat ? pass->outputFormat(ctx, cur.format) : cur.format;
            const size_t dstIdx = m->acquireScratch(dstW, dstH, dstFmt, cur.image, inputImage);
            if (dstIdx == SIZE_MAX)
                break;
            ImageRes &dstRes = m->scratch[dstIdx];

            const VkImageLayout wantSrcLayout =
                pass->readsSampled ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_GENERAL;
            const bool curIsTransfer = (curLayout == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL ||
                                        curLayout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
            const VkAccessFlags srcAccess = curIsTransfer
                                                ? (VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT)
                                                : (curLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)
                                                      ? VK_ACCESS_SHADER_READ_BIT
                                                      : VK_ACCESS_SHADER_WRITE_BIT;
            const VkPipelineStageFlags srcStage = curIsTransfer
                                                      ? VK_PIPELINE_STAGE_TRANSFER_BIT
                                                      : VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
            imageBarrier(m->vk, cmd, cur.image, curLayout, wantSrcLayout,
                         srcAccess, VK_ACCESS_SHADER_READ_BIT,
                         srcStage, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
            curLayout = wantSrcLayout;
            if (curIdx != SIZE_MAX)
                m->scratch[curIdx].layout = wantSrcLayout;
            if (cur.image == inputImage)
                inputLayout = wantSrcLayout;

            const bool dstUndef = (dstRes.layout == VK_IMAGE_LAYOUT_UNDEFINED);
            imageBarrier(m->vk, cmd, dstRes.image, dstRes.layout, VK_IMAGE_LAYOUT_GENERAL,
                         dstUndef ? 0u : (VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT),
                         VK_ACCESS_SHADER_WRITE_BIT,
                         dstUndef ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT
                                  : (VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT),
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

            const FrameGraphImageRef dstRef{dstRes.image, dstRes.view, dstRes.w, dstRes.h, dstRes.format};
            const bool isUiCompose = (pass->name == "ui_compose");
            if (qaOut && isUiCompose)
            {
                preUiRef = cur;
                preUiIdx = curIdx;
            }
            const bool ran = pass->record && pass->record(ctx, cur, dstRef);
            if (pass->name == "color_grade")
                m->fusedTonemapMode = 0u;
            if (!ran)
            {
                dstRes.layout = VK_IMAGE_LAYOUT_GENERAL;
                continue;
            }
            if (qaOut && isUiCompose)
            {
                qaOut->uiComposeRan = true;
                qaOut->preUiValid = (preUiRef.image != VK_NULL_HANDLE);
                qaOut->preUiImage = preUiRef.image;
                qaOut->preUiWidth = preUiRef.width;
                qaOut->preUiHeight = preUiRef.height;
                qaOut->preUiFormat = preUiRef.format;
            }
            dstRes.layout = VK_IMAGE_LAYOUT_GENERAL;
            cur = dstRef;
            curLayout = VK_IMAGE_LAYOUT_GENERAL;
            curIdx = dstIdx;
            out.processed = true;
        }

        if (inputLayout != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL)
        {
            imageBarrier(m->vk, cmd, inputImage, inputLayout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                         VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
        }
        if (cur.image != inputImage && curLayout != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL)
        {
            imageBarrier(m->vk, cmd, cur.image, curLayout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                         VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
            if (curIdx != SIZE_MAX && curIdx < m->scratch.size())
                m->scratch[curIdx].layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        }

        if (qaOut)
        {
            if (qaOut->preUiValid)
            {
                qaOut->preUiLayout = (qaOut->preUiImage == inputImage)
                                         ? VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL
                                         : ((preUiIdx != SIZE_MAX && preUiIdx < m->scratch.size())
                                                ? m->scratch[preUiIdx].layout
                                                : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            }
            if (m->jPreparedValid && m->jEyeDepthImg.image)
            {
                qaOut->eyeDepthValid = true;
                qaOut->eyeDepthImage = m->jEyeDepthImg.image;
                qaOut->eyeDepthLayout = m->jEyeDepthImg.layout;
                qaOut->eyeDepthWidth = m->jEyeDepthImg.w;
                qaOut->eyeDepthHeight = m->jEyeDepthImg.h;
                qaOut->eyeDepthFormat = m->jEyeDepthImg.format;
                qaOut->depthNear = m->jLastNearZ;
                qaOut->depthFar = m->jLastFarZ;
                qaOut->depthReverseZ = m->jLastReverseZ;
                if (m->jNormalClassImg.image)
                {
                    qaOut->normalClassValid = true;
                    qaOut->normalClassImage = m->jNormalClassImg.image;
                    qaOut->normalClassLayout = m->jNormalClassImg.layout;
                    qaOut->normalClassWidth = m->jNormalClassImg.w;
                    qaOut->normalClassHeight = m->jNormalClassImg.h;
                }
            }
            if (m->jAoRawRan && m->jAoRawImg.image)
            {
                qaOut->aoRawValid = true;
                qaOut->aoRawImage = m->jAoRawImg.image;
                qaOut->aoRawLayout = m->jAoRawImg.layout;
                qaOut->aoRawWidth = m->jAoRawImg.w;
                qaOut->aoRawHeight = m->jAoRawImg.h;
            }
            if (m->jDepthFogRan)
            {
                qaOut->depthFogRan = true;
                qaOut->fogSceneClass = m->jLastFogSceneClass;
                qaOut->fogNearZ = m->jLastFogNearZ;
                qaOut->fogFarZ = m->jLastFogFarZ;
                qaOut->fogStrength = m->jLastFogStrength;
            }
        }

        out.image = cur.image;
        out.view = cur.view;
        out.width = cur.width;
        out.height = cur.height;
        out.format = cur.format;
        return out;
    }
} // namespace ps2vk
