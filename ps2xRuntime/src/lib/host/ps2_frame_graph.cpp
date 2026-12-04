#include "ps2_frame_graph.h"
#include "ps2_vk_presenter.h"
#include "runtime/gs/gs_vulkan_shaders.h"

#include <algorithm>
#include <array>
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
    X(vkCmdCopyImage)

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
        VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
        uint64_t lastUsedEpoch = 0u;
    };

    struct ComputePassRes
    {
        VkDescriptorSetLayout setLayout = VK_NULL_HANDLE;
        VkPipelineLayout pipeLayout = VK_NULL_HANDLE;
        VkPipeline pipeline = VK_NULL_HANDLE;
        VkDescriptorPool pool = VK_NULL_HANDLE;
        VkDescriptorSet set = VK_NULL_HANDLE;
        bool failed = false;

        std::array<VkImageView, 4> boundViews{};
        VkSampler boundSampler = VK_NULL_HANDLE;
        VkBuffer boundBuffer = VK_NULL_HANDLE;
        uint64_t boundGen = 0u;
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
        uint32_t lutSize, pad;
        float dMin[4];
        float dMax[4];
    };

    struct UiComposePush
    {
        int32_t w, h;
        float uiGain;
        uint32_t flags;
        float anchorRect[4];
        int32_t srcW, srcH, pad0, pad1;
    };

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
        std::vector<ImageRes> scratch;
        uint64_t epoch = 0u;
        uint64_t resourceGen = 1u;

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

        ComputePassRes deinterlacePass{};
        ComputePassRes tonemapPass{};
        ComputePassRes fxaaPass{};
        ComputePassRes casPass{};
        ComputePassRes crtPass{};
        ComputePassRes lutPass{};
        ComputePassRes uiComposePass{};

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
                ++resourceGen;
            if (img.view)
                vk.vkDestroyImageView(device, img.view, nullptr);
            if (img.image)
                vk.vkDestroyImage(device, img.image, nullptr);
            if (img.memory)
                vk.vkFreeMemory(device, img.memory, nullptr);
            img = ImageRes{};
        }

        bool ensureImage(ImageRes &img, uint32_t w, uint32_t h, VkImageUsageFlags usage)
        {
            if (img.image && img.w == w && img.h == h)
                return true;
            destroyImage(img);
            if (w == 0u || h == 0u)
                return false;

            VkImageCreateInfo ii{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
            ii.imageType = VK_IMAGE_TYPE_2D;
            ii.format = VK_FORMAT_R8G8B8A8_UNORM;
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
            vi.format = VK_FORMAT_R8G8B8A8_UNORM;
            vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            if (vk.vkCreateImageView(device, &vi, nullptr, &img.view) != VK_SUCCESS)
            {
                destroyImage(img);
                return false;
            }
            img.w = w;
            img.h = h;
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

        size_t acquireScratch(uint32_t w, uint32_t h, VkImage curImg, VkImage inImg)
        {
            for (size_t i = 0; i < scratch.size(); ++i)
            {
                if (scratch[i].w == w && scratch[i].h == h &&
                    scratch[i].image != curImg && scratch[i].image != inImg)
                {
                    scratch[i].lastUsedEpoch = epoch;
                    return i;
                }
            }
            ImageRes fresh{};
            if (!ensureImage(fresh, w, h,
                             VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                 VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT))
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
            if (r.set)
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
                    poolSizes.push_back({bindings[i], 1u});
                else
                    ++it->descriptorCount;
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
            dpi.maxSets = 1;
            dpi.poolSizeCount = static_cast<uint32_t>(poolSizes.size());
            dpi.pPoolSizes = poolSizes.data();
            if (vk.vkCreateDescriptorPool(device, &dpi, nullptr, &r.pool) != VK_SUCCESS)
                return false;

            VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
            ai.descriptorPool = r.pool;
            ai.descriptorSetCount = 1;
            ai.pSetLayouts = &r.setLayout;
            if (vk.vkAllocateDescriptorSets(device, &ai, &r.set) != VK_SUCCESS)
                return false;

            r.failed = false;
            return true;
        }

        bool ensureSampler()
        {
            if (linearSampler)
                return true;
            VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
            sci.magFilter = VK_FILTER_LINEAR;
            sci.minFilter = VK_FILTER_LINEAR;
            sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
            sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            return vk.vkCreateSampler(device, &sci, nullptr, &linearSampler) == VK_SUCCESS;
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
                    if (deinterlacePass.boundGen != resourceGen ||
                        deinterlacePass.boundViews[0] != src.view || deinterlacePass.boundViews[1] != vPrev1 ||
                        deinterlacePass.boundViews[2] != vPrev2 || deinterlacePass.boundViews[3] != dst.view)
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
                            wr[i].dstSet = deinterlacePass.set;
                            wr[i].dstBinding = i;
                            wr[i].descriptorCount = 1;
                            wr[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
                            wr[i].pImageInfo = &imgs[i];
                        }
                        vk.vkUpdateDescriptorSets(device, 4u, wr, 0, nullptr);
                        deinterlacePass.boundViews = {src.view, vPrev1, vPrev2, dst.view};
                        deinterlacePass.boundGen = resourceGen;
                    }

                    vk.vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, deinterlacePass.pipeline);
                    vk.vkCmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, deinterlacePass.pipeLayout,
                                               0, 1, &deinterlacePass.set, 0, nullptr);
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
                false,
                [](const FramePacket &pkt) {
                    return !pkt.movie &&
                           static_cast<ps2post::TonemapMode>(ps2post::tonemap.load(std::memory_order_relaxed)) !=
                               ps2post::TonemapMode::Off;
                },
                nullptr,
                [this](const FramePassContext &ctx, const FrameGraphImageRef &src, const FrameGraphImageRef &dst) {
                    if (!ensureComputePass(tonemapPass, ps2vk_shaders::kPpTonemapSpv,
                                           sizeof(ps2vk_shaders::kPpTonemapSpv),
                                           {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
                                           sizeof(TonemapPush)))
                        return false;
                    updateTwoImages(tonemapPass, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, src.view, dst.view, VK_NULL_HANDLE);
                    vk.vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, tonemapPass.pipeline);
                    vk.vkCmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, tonemapPass.pipeLayout,
                                               0, 1, &tonemapPass.set, 0, nullptr);
                    const TonemapPush push{
                        static_cast<int32_t>(dst.width),
                        static_cast<int32_t>(dst.height),
                        static_cast<uint32_t>(ps2post::tonemap.load(std::memory_order_relaxed)),
                        1.0f,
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
                                               0, 1, &fxaaPass.set, 0, nullptr);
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
                                               0, 1, &casPass.set, 0, nullptr);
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
                                               0, 1, &crtPass.set, 0, nullptr);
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

            // 6. Color grading (3D LUT preset or .cube file).
            passes.push_back(FramePass{
                "color_grade",
                false,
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
                    if (!ensureLutUploaded() ||
                        !ensureComputePass(lutPass, ps2vk_shaders::kPpLutSpv,
                                           sizeof(ps2vk_shaders::kPpLutSpv),
                                           {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                                            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                                           sizeof(LutPush)))
                        return false;
                    if (lutPass.boundGen != resourceGen ||
                        lutPass.boundViews[0] != src.view || lutPass.boundViews[1] != dst.view ||
                        lutPass.boundBuffer != lutBuf)
                    {
                        const VkDescriptorImageInfo imgs[2] = {
                            {VK_NULL_HANDLE, src.view, VK_IMAGE_LAYOUT_GENERAL},
                            {VK_NULL_HANDLE, dst.view, VK_IMAGE_LAYOUT_GENERAL},
                        };
                        const VkDescriptorBufferInfo bufInfo{lutBuf, 0, VK_WHOLE_SIZE};
                        VkWriteDescriptorSet wr[3]{};
                        for (uint32_t i = 0; i < 2u; ++i)
                        {
                            wr[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                            wr[i].dstSet = lutPass.set;
                            wr[i].dstBinding = i;
                            wr[i].descriptorCount = 1;
                            wr[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
                            wr[i].pImageInfo = &imgs[i];
                        }
                        wr[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                        wr[2].dstSet = lutPass.set;
                        wr[2].dstBinding = 2;
                        wr[2].descriptorCount = 1;
                        wr[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                        wr[2].pBufferInfo = &bufInfo;
                        vk.vkUpdateDescriptorSets(device, 3u, wr, 0, nullptr);
                        lutPass.boundViews = {src.view, dst.view, VK_NULL_HANDLE, VK_NULL_HANDLE};
                        lutPass.boundBuffer = lutBuf;
                        lutPass.boundGen = resourceGen;
                    }

                    vk.vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, lutPass.pipeline);
                    vk.vkCmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, lutPass.pipeLayout,
                                               0, 1, &lutPass.set, 0, nullptr);
                    const LutPush push{
                        static_cast<int32_t>(dst.width),
                        static_cast<int32_t>(dst.height),
                        lutSize,
                        0u,
                        {lutDomainMin[0], lutDomainMin[1], lutDomainMin[2], 0.0f},
                        {lutDomainMax[0], lutDomainMax[1], lutDomainMax[2], 1.0f},
                    };
                    vk.vkCmdPushConstants(ctx.cmd, lutPass.pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                                          0, sizeof(push), &push);
                    vk.vkCmdDispatch(ctx.cmd, (dst.width + 15u) / 16u, (dst.height + 7u) / 8u, 1u);
                    return true;
                },
            });

            // 7. Separated premultiplied UI composition (runs cleanly after CRT/Tonemap/FXAA/CAS/LUT).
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
                    if (ctx.uiView == VK_NULL_HANDLE || !ensureSampler() ||
                        !ensureComputePass(uiComposePass, ps2vk_shaders::kPpUiComposeSpv,
                                           sizeof(ps2vk_shaders::kPpUiComposeSpv),
                                           {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                                            VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER},
                                           sizeof(UiComposePush)))
                        return false;
                    if (uiComposePass.boundGen != resourceGen ||
                        uiComposePass.boundViews[0] != src.view ||
                        uiComposePass.boundViews[1] != dst.view ||
                        uiComposePass.boundViews[2] != ctx.uiView ||
                        uiComposePass.boundSampler != linearSampler)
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
                            wr[i].dstSet = uiComposePass.set;
                            wr[i].dstBinding = i;
                            wr[i].descriptorCount = 1;
                            wr[i].descriptorType = (i == 1u) ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                                                             : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                            wr[i].pImageInfo = &imgs[i];
                        }
                        vk.vkUpdateDescriptorSets(device, 3u, wr, 0, nullptr);
                        uiComposePass.boundViews = {src.view, dst.view, ctx.uiView, VK_NULL_HANDLE};
                        uiComposePass.boundSampler = linearSampler;
                        uiComposePass.boundGen = resourceGen;
                    }

                    vk.vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, uiComposePass.pipeline);
                    vk.vkCmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, uiComposePass.pipeLayout,
                                               0, 1, &uiComposePass.set, 0, nullptr);
                    UiComposePush push{
                        static_cast<int32_t>(dst.width),
                        static_cast<int32_t>(dst.height),
                        1.0f,
                        0u,
                        {0.0f, 0.0f, 1.0f, 1.0f},
                        static_cast<int32_t>(src.width),
                        static_cast<int32_t>(src.height),
                        0,
                        0,
                    };
                    computeUiAnchorRect(ctx.packet.contentAspect, push.anchorRect);
                    vk.vkCmdPushConstants(ctx.cmd, uiComposePass.pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                                          0, sizeof(push), &push);
                    vk.vkCmdDispatch(ctx.cmd, (dst.width + 15u) / 16u, (dst.height + 7u) / 8u, 1u);
                    return true;
                },
            });
        }

        void updateTwoImages(ComputePassRes &r,
                             VkDescriptorType srcType,
                             VkImageView srcView,
                             VkImageView dstView,
                             VkSampler sampler)
        {
            if (r.boundGen == resourceGen && r.boundViews[0] == srcView && r.boundViews[1] == dstView &&
                r.boundSampler == sampler)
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
            wr[0].dstSet = r.set;
            wr[0].dstBinding = 0;
            wr[0].descriptorCount = 1;
            wr[0].descriptorType = srcType;
            wr[0].pImageInfo = &imgs[0];

            wr[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            wr[1].dstSet = r.set;
            wr[1].dstBinding = 1;
            wr[1].descriptorCount = 1;
            wr[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            wr[1].pImageInfo = &imgs[1];
            vk.vkUpdateDescriptorSets(device, 2u, wr, 0, nullptr);
            r.boundViews[0] = srcView;
            r.boundViews[1] = dstView;
            r.boundSampler = sampler;
            r.boundGen = resourceGen;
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
        m->destroyPassRes(m->deinterlacePass);
        m->destroyPassRes(m->tonemapPass);
        m->destroyPassRes(m->fxaaPass);
        m->destroyPassRes(m->casPass);
        m->destroyPassRes(m->crtPass);
        m->destroyPassRes(m->lutPass);
        m->destroyPassRes(m->uiComposePass);
        if (m->linearSampler)
            m->vk.vkDestroySampler(m->device, m->linearSampler, nullptr);
        m->linearSampler = VK_NULL_HANDLE;
        m->passes.clear();
        m->device = VK_NULL_HANDLE;
        m->physicalDevice = VK_NULL_HANDLE;
    }

    void FrameGraph::notifyInputRecreated()
    {
        if (m)
            ++m->resourceGen;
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

    FrameGraphOutput FrameGraph::execute(VkCommandBuffer cmd,
                                         VkImage inputImage,
                                         VkImageView inputView,
                                         uint32_t inWidth,
                                         uint32_t inHeight,
                                         uint32_t targetWidth,
                                         uint32_t targetHeight,
                                         const FramePacket &packet,
                                         bool fresh,
                                         VkImageView uiView)
    {
        FrameGraphOutput out{inputImage, inputView, inWidth, inHeight, false};
        if (!m->device || !cmd || !inputImage || !inputView || inWidth == 0u || inHeight == 0u)
            return out;

        if (static_cast<ps2post::DeinterlaceMode>(ps2post::deinterlace.load(std::memory_order_relaxed)) !=
                ps2post::DeinterlaceMode::Adaptive &&
            (m->hist[0].image || m->hist[1].image))
            m->clearHistory();
        if (static_cast<ps2post::LutPreset>(ps2post::lut.load(std::memory_order_relaxed)) == ps2post::LutPreset::Off &&
            m->lutBuf)
            m->destroyLutBuffer();

        std::vector<const FramePass *> active;
        active.reserve(m->passes.size());
        bool deinterlacing = false;
        for (const FramePass &p : m->passes)
            if (p.isEnabled && p.isEnabled(packet))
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
            m->pruneScratch(active.empty());

        // Regra 1: zero passes active -> zero GPU work, zero allocations, exact bit-for-bit parity.
        if (active.empty())
            return out;

        VkImageLayout inputLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        FrameGraphImageRef cur{inputImage, inputView, inWidth, inHeight};
        VkImageLayout curLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        size_t curIdx = SIZE_MAX;

        const FramePassContext ctx{cmd, inWidth, inHeight, targetWidth, targetHeight, packet, fresh, uiView};
        for (const FramePass *pass : active)
        {
            uint32_t dstW = cur.width;
            uint32_t dstH = cur.height;
            if (pass->outputExtent)
                pass->outputExtent(ctx, dstW, dstH);
            if (dstW == 0u || dstH == 0u)
                continue;

            const size_t dstIdx = m->acquireScratch(dstW, dstH, cur.image, inputImage);
            if (dstIdx == SIZE_MAX)
                break;
            ImageRes &dstRes = m->scratch[dstIdx];

            const VkImageLayout wantSrcLayout =
                pass->readsSampled ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_GENERAL;
            const VkAccessFlags srcAccess = (curLayout == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL)
                                                ? (VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT)
                                                : (curLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)
                                                      ? VK_ACCESS_SHADER_READ_BIT
                                                      : VK_ACCESS_SHADER_WRITE_BIT;
            const VkPipelineStageFlags srcStage = (curLayout == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL)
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

            const FrameGraphImageRef dstRef{dstRes.image, dstRes.view, dstRes.w, dstRes.h};
            if (!pass->record || !pass->record(ctx, cur, dstRef))
            {
                dstRes.layout = VK_IMAGE_LAYOUT_GENERAL;
                continue;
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

        out.image = cur.image;
        out.view = cur.view;
        out.width = cur.width;
        out.height = cur.height;
        return out;
    }
} // namespace ps2vk
