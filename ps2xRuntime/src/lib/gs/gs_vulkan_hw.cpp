// Ficha gs-hibrido-b (C hybrid): see gs_vulkan_hw.h. Pipelines follow the bench (ps2xTest hw_bench.cpp hwPipeline),
// with a classic render pass: the backend's device is Vulkan 1.0 and shared with the host's swapchain.
#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#include <vulkan/vulkan.h>

#include "runtime/gs/gs_vulkan_hw.h"
#include "runtime/gs/gs_vulkan_shaders.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <utility>
#include <vector>

namespace gshw
{
namespace
{
#define GSHW_DEV_FNS(X)                                                                                                \
    X(vkCreateImage) X(vkDestroyImage) X(vkGetImageMemoryRequirements) X(vkAllocateMemory) X(vkFreeMemory)             \
    X(vkBindImageMemory) X(vkCreateImageView) X(vkDestroyImageView) X(vkCreateSampler) X(vkDestroySampler)             \
    X(vkCreateRenderPass) X(vkDestroyRenderPass) X(vkCreateFramebuffer) X(vkDestroyFramebuffer)                         \
    X(vkCreateShaderModule) X(vkDestroyShaderModule) X(vkCreateDescriptorSetLayout) X(vkDestroyDescriptorSetLayout)    \
    X(vkCreatePipelineLayout) X(vkDestroyPipelineLayout) X(vkCreateGraphicsPipelines) X(vkCreateComputePipelines)      \
    X(vkDestroyPipeline) X(vkCreateDescriptorPool) X(vkDestroyDescriptorPool) X(vkAllocateDescriptorSets)              \
    X(vkUpdateDescriptorSets) X(vkCmdBeginRenderPass) X(vkCmdEndRenderPass) X(vkCmdBindPipeline)                      \
    X(vkCmdBindDescriptorSets) X(vkCmdPushConstants) X(vkCmdSetViewport) X(vkCmdSetScissor) X(vkCmdDraw)              \
    X(vkCmdDispatch) X(vkCmdPipelineBarrier) X(vkDeviceWaitIdle)

struct DrawPush
{
    float ndc[2];
    uint32_t firstEntry, scale;
};
struct SyncPush // gs_hw_load / gs_hw_store
{
    float ndc[2];
    uint32_t pad, scale;
    int32_t rect[4];
    uint32_t fbp, fbw, fpsm, zbp, zpsm, flags;
};
static_assert(sizeof(SyncPush) <= 64, "push range");

struct Img
{
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
};

class RasterImpl final : public Raster
{
public:
#define GSHW_DECL(fn) PFN_##fn fn = nullptr;
    GSHW_DEV_FNS(GSHW_DECL)
#undef GSHW_DECL
    VkDevice dev = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mem{};
    uint32_t S = 1, W = 0, H = 0, VW = 1, VH = 1;
    Img color, depth, atlas;
    VkSampler sampler = VK_NULL_HANDLE;
    VkRenderPass pass = VK_NULL_HANDLE;
    VkFramebuffer fb = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkShaderModule vs = VK_NULL_HANDLE, fs = VK_NULL_HANDLE, loadVs = VK_NULL_HANDLE, loadFs = VK_NULL_HANDLE,
                   storeCs = VK_NULL_HANDLE, decodeCs = VK_NULL_HANDLE;
    VkPipeline loadPipe = VK_NULL_HANDLE, storePipe = VK_NULL_HANDLE, decodePipe = VK_NULL_HANDLE;
    std::map<int, VkPipeline> pipes;
    // One set per frame slot (keyed by its sprite buffer); rewritten when a buffer behind it changed, which happens
    // only while that slot records (its previous submission is done).
    std::vector<std::pair<Buffers, VkDescriptorSet>> sets;
    bool layoutsReady = false;

    ~RasterImpl() override
    {
        if (!dev)
            return;
        vkDeviceWaitIdle(dev);
        for (auto &p : pipes)
            vkDestroyPipeline(dev, p.second, nullptr);
        for (VkPipeline p : {loadPipe, storePipe, decodePipe})
            if (p)
                vkDestroyPipeline(dev, p, nullptr);
        for (VkShaderModule m : {vs, fs, loadVs, loadFs, storeCs, decodeCs})
            if (m)
                vkDestroyShaderModule(dev, m, nullptr);
        if (pool)
            vkDestroyDescriptorPool(dev, pool, nullptr);
        if (layout)
            vkDestroyPipelineLayout(dev, layout, nullptr);
        if (dsl)
            vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
        if (fb)
            vkDestroyFramebuffer(dev, fb, nullptr);
        if (pass)
            vkDestroyRenderPass(dev, pass, nullptr);
        if (sampler)
            vkDestroySampler(dev, sampler, nullptr);
        for (Img *i : {&color, &depth, &atlas})
        {
            if (i->view)
                vkDestroyImageView(dev, i->view, nullptr);
            if (i->image)
                vkDestroyImage(dev, i->image, nullptr);
            if (i->memory)
                vkFreeMemory(dev, i->memory, nullptr);
        }
    }

    bool image(Img &out, uint32_t w, uint32_t h, VkFormat fmt, VkImageUsageFlags usage, VkImageAspectFlags aspect)
    {
        VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ci.imageType = VK_IMAGE_TYPE_2D;
        ci.format = fmt;
        ci.extent = {w, h, 1};
        ci.mipLevels = ci.arrayLayers = 1;
        ci.samples = VK_SAMPLE_COUNT_1_BIT;
        ci.tiling = VK_IMAGE_TILING_OPTIMAL;
        ci.usage = usage;
        ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        if (vkCreateImage(dev, &ci, nullptr, &out.image) != VK_SUCCESS)
            return false;
        VkMemoryRequirements req;
        vkGetImageMemoryRequirements(dev, out.image, &req);
        uint32_t type = UINT32_MAX;
        for (uint32_t i = 0; i < mem.memoryTypeCount && type == UINT32_MAX; ++i)
            if ((req.memoryTypeBits & (1u << i)) && (mem.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
                type = i;
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = type;
        if (type == UINT32_MAX || vkAllocateMemory(dev, &ai, nullptr, &out.memory) != VK_SUCCESS ||
            vkBindImageMemory(dev, out.image, out.memory, 0) != VK_SUCCESS)
            return false;
        VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.image = out.image;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = fmt;
        vi.subresourceRange = {aspect, 0, 1, 0, 1};
        return vkCreateImageView(dev, &vi, nullptr, &out.view) == VK_SUCCESS;
    }

    VkShaderModule module(const uint32_t *code, size_t words)
    {
        VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        ci.codeSize = words * 4;
        ci.pCode = code;
        VkShaderModule m = VK_NULL_HANDLE;
        vkCreateShaderModule(dev, &ci, nullptr, &m);
        return m;
    }

    VkPipeline compute(VkShaderModule m)
    {
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, m, "main"};
        ci.layout = layout;
        VkPipeline p = VK_NULL_HANDLE;
        vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &ci, nullptr, &p);
        return p;
    }

    // key < 0: the load pipeline (planes into the image: no blend, depth ALWAYS written).
    VkPipeline graphics(int key)
    {
        const bool load = key < 0;
        VkPipelineShaderStageCreateInfo st[2]{};
        st[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, load ? loadVs : vs, "main"};
        st[1] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, load ? loadFs : fs, "main"};
        const VkBool32 sc[3] = {VkBool32((key >> 9) & 1), VkBool32((key >> 10) & 1), VkBool32((key >> 11) & 1)}; // kAlphaTest, kTex, kSingle
        const VkSpecializationMapEntry se[3] = {{0, 0, 4}, {1, 4, 4}, {2, 8, 4}};
        const VkSpecializationInfo si{3, se, sizeof(sc), sc};
        if (!load)
            st[1].pSpecializationInfo = &si;
        VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
        ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
        vp.viewportCount = vp.scissorCount = 1;
        VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode = VK_CULL_MODE_NONE;
        rs.lineWidth = 1.0f;
        VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        VkPipelineColorBlendAttachmentState cba{};
        if (load)
        {
            ds.depthTestEnable = ds.depthWriteEnable = VK_TRUE;
            ds.depthCompareOp = VK_COMPARE_OP_ALWAYS;
            cba.colorWriteMask = 0xF;
        }
        else
        {
            const int ztst = (key >> 6) & 3;
            ds.depthTestEnable = VK_TRUE;
            ds.depthWriteEnable = (key >> 8) & 1;
            ds.depthCompareOp = ztst == 0 ? VK_COMPARE_OP_NEVER : ztst == 1 ? VK_COMPARE_OP_ALWAYS
                                : ztst == 2 ? VK_COMPARE_OP_GREATER_OR_EQUAL : VK_COMPARE_OP_GREATER;
            cba.colorWriteMask = VkColorComponentFlags((key >> 2) & 0xF);
            const int blend = key & 3;
            if (blend)
            {
                const bool single = (key & kKeySingle) != 0;
                cba.blendEnable = VK_TRUE;
                cba.srcColorBlendFactor = blend == 2 ? VK_BLEND_FACTOR_ONE : single ? VK_BLEND_FACTOR_SRC_ALPHA : VK_BLEND_FACTOR_SRC1_COLOR;
                cba.dstColorBlendFactor = blend == 2 ? VK_BLEND_FACTOR_ONE : single ? VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA : VK_BLEND_FACTOR_ONE_MINUS_SRC1_COLOR;
                cba.colorBlendOp = VK_BLEND_OP_ADD;
                // The PS2 writes As as is; one source: A' * 128/255 = As/255.
                cba.srcAlphaBlendFactor = single && blend == 1 ? VK_BLEND_FACTOR_CONSTANT_ALPHA : VK_BLEND_FACTOR_ONE;
                cba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
                cba.alphaBlendOp = VK_BLEND_OP_ADD;
            }
        }
        VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
        cb.attachmentCount = 1;
        cb.pAttachments = &cba;
        cb.blendConstants[3] = 128.0f / 255.0f;
        const VkDynamicState dyn[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dy{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
        dy.dynamicStateCount = 2;
        dy.pDynamicStates = dyn;
        VkGraphicsPipelineCreateInfo pi{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        pi.stageCount = 2;
        pi.pStages = st;
        pi.pVertexInputState = &vi;
        pi.pInputAssemblyState = &ia;
        pi.pViewportState = &vp;
        pi.pRasterizationState = &rs;
        pi.pMultisampleState = &ms;
        pi.pDepthStencilState = &ds;
        pi.pColorBlendState = &cb;
        pi.pDynamicState = &dy;
        pi.layout = layout;
        pi.renderPass = pass;
        VkPipeline p = VK_NULL_HANDLE;
        if (vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &pi, nullptr, &p) != VK_SUCCESS)
        {
            std::fprintf(stderr, "[gs:hw] pipeline for key 0x%x failed: its batches stay in the compute\n", unsigned(key));
            p = VK_NULL_HANDLE;
        }
        return p;
    }

    VkPipeline drawPipe(int key)
    {
        auto it = pipes.find(key);
        if (it != pipes.end())
            return it->second;
        return pipes[key] = graphics(key);
    }

    bool init()
    {
        W = std::max(W, 1u);
        H = std::max(H, 1u);
        while (VW < W)
            VW <<= 1;
        while (VH < H)
            VH <<= 1;
        if (!image(color, W, H, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_STORAGE_BIT, VK_IMAGE_ASPECT_COLOR_BIT) ||
            !image(depth, W, H, VK_FORMAT_D32_SFLOAT, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_ASPECT_DEPTH_BIT) ||
            !image(atlas, kAtlasSize, kAtlasSize, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_STORAGE_BIT, VK_IMAGE_ASPECT_COLOR_BIT))
            return false;
        VkSamplerCreateInfo smp{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        smp.magFilter = smp.minFilter = VK_FILTER_NEAREST;
        smp.addressModeU = smp.addressModeV = smp.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        if (vkCreateSampler(dev, &smp, nullptr, &sampler) != VK_SUCCESS)
            return false;

        // Both attachments stay in GENERAL (the store reads them as a storage image and a sampled depth); the batch
        // loads its rect itself, so nothing is loaded from memory.
        VkAttachmentDescription att[2]{};
        att[0].format = VK_FORMAT_R8G8B8A8_UNORM;
        att[1].format = VK_FORMAT_D32_SFLOAT;
        for (VkAttachmentDescription &a : att)
        {
            a.samples = VK_SAMPLE_COUNT_1_BIT;
            a.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            a.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            a.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            a.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            a.initialLayout = a.finalLayout = VK_IMAGE_LAYOUT_GENERAL;
        }
        const VkAttachmentReference cref{0, VK_IMAGE_LAYOUT_GENERAL}, dref{1, VK_IMAGE_LAYOUT_GENERAL};
        VkSubpassDescription sub{};
        sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        sub.colorAttachmentCount = 1;
        sub.pColorAttachments = &cref;
        sub.pDepthStencilAttachment = &dref;
        VkRenderPassCreateInfo rp{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
        rp.attachmentCount = 2;
        rp.pAttachments = att;
        rp.subpassCount = 1;
        rp.pSubpasses = &sub;
        if (vkCreateRenderPass(dev, &rp, nullptr, &pass) != VK_SUCCESS)
            return false;
        const VkImageView views[2] = {color.view, depth.view};
        VkFramebufferCreateInfo fi{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
        fi.renderPass = pass;
        fi.attachmentCount = 2;
        fi.pAttachments = views;
        fi.width = W;
        fi.height = H;
        fi.layers = 1;
        if (vkCreateFramebuffer(dev, &fi, nullptr, &fb) != VK_SUCCESS)
            return false;

        // gs_hw.vert/.frag 0-5, 7, 8; gs_hw_load/store 0, 1, 6, 9, 11, 12; gs_hw_texdecode 0-2, 7, 10.
        VkDescriptorSetLayoutBinding bs[13];
        for (uint32_t i = 0; i < 13; ++i)
            bs[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_ALL, nullptr};
        bs[7].descriptorType = bs[11].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        bs[12].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        VkDescriptorSetLayoutCreateInfo dl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dl.bindingCount = 13;
        dl.pBindings = bs;
        if (vkCreateDescriptorSetLayout(dev, &dl, nullptr, &dsl) != VK_SUCCESS)
            return false;
        const VkPushConstantRange pr{VK_SHADER_STAGE_ALL, 0, 64};
        VkPipelineLayoutCreateInfo li{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        li.setLayoutCount = 1;
        li.pSetLayouts = &dsl;
        li.pushConstantRangeCount = 1;
        li.pPushConstantRanges = &pr;
        if (vkCreatePipelineLayout(dev, &li, nullptr, &layout) != VK_SUCCESS)
            return false;
        const VkDescriptorPoolSize ps[3] = {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 10 * 4},
                                            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 2 * 4},
                                            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 4}};
        VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pi.maxSets = 4;
        pi.poolSizeCount = 3;
        pi.pPoolSizes = ps;
        if (vkCreateDescriptorPool(dev, &pi, nullptr, &pool) != VK_SUCCESS)
            return false;

        using namespace ps2vk_shaders;
        vs = module(kGsHwVertSpv, std::size(kGsHwVertSpv));
        fs = module(kGsHwFragSpv, std::size(kGsHwFragSpv));
        loadVs = module(kGsHwLoadVertSpv, std::size(kGsHwLoadVertSpv));
        loadFs = module(kGsHwLoadFragSpv, std::size(kGsHwLoadFragSpv));
        storeCs = module(kGsHwStoreSpv, std::size(kGsHwStoreSpv));
        decodeCs = module(kGsHwTexDecodeSpv, std::size(kGsHwTexDecodeSpv));
        if (!vs || !fs || !loadVs || !loadFs || !storeCs || !decodeCs)
            return false;
        loadPipe = graphics(-1);
        storePipe = compute(storeCs);
        decodePipe = compute(decodeCs);
        return loadPipe && storePipe && decodePipe;
    }

    VkDescriptorSet setFor(const Buffers &b)
    {
        auto it = std::find_if(sets.begin(), sets.end(), [&](const auto &e) { return e.first.sprites == b.sprites; });
        if (it != sets.end() && std::memcmp(&it->first, &b, sizeof(b)) == 0)
            return it->second;
        if (it == sets.end())
        {
            if (sets.size() >= 4) // shortcut: frame slots never change while the raster lives (it is rebuilt with the planes)
                return VK_NULL_HANDLE;
            VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
            ai.descriptorPool = pool;
            ai.descriptorSetCount = 1;
            ai.pSetLayouts = &dsl;
            VkDescriptorSet s = VK_NULL_HANDLE;
            if (vkAllocateDescriptorSets(dev, &ai, &s) != VK_SUCCESS)
                return VK_NULL_HANDLE;
            sets.push_back({b, s});
            it = sets.end() - 1;
        }
        it->first = b;
        const uint64_t bufs[13] = {b.vram, b.clut, b.staging, b.sprites, b.tris, b.entries, b.scaleTable, 0, b.slots,
                                   b.scalePool, b.decodes, 0, 0};
        VkDescriptorBufferInfo bi[13]{};
        VkWriteDescriptorSet wr[13]{};
        for (uint32_t i = 0; i < 13; ++i)
        {
            wr[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, it->second, i, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER};
            bi[i] = {reinterpret_cast<VkBuffer>(bufs[i]), 0, VK_WHOLE_SIZE};
            wr[i].pBufferInfo = &bi[i];
        }
        const VkDescriptorImageInfo ii[3] = {{VK_NULL_HANDLE, atlas.view, VK_IMAGE_LAYOUT_GENERAL},
                                             {VK_NULL_HANDLE, color.view, VK_IMAGE_LAYOUT_GENERAL},
                                             {sampler, depth.view, VK_IMAGE_LAYOUT_GENERAL}};
        wr[7].descriptorType = wr[11].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        wr[12].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        wr[7].pBufferInfo = wr[11].pBufferInfo = wr[12].pBufferInfo = nullptr;
        wr[7].pImageInfo = &ii[0];
        wr[11].pImageInfo = &ii[1];
        wr[12].pImageInfo = &ii[2];
        vkUpdateDescriptorSets(dev, 13, wr, 0, nullptr);
        return it->second;
    }

    // Every earlier command (this and earlier submissions, compute, transfer, raster) before every later one.
    void fullBarrier(VkCommandBuffer cb)
    {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT |
                           VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT |
                           VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT |
                           VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                           VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0,
                             nullptr, 0, nullptr);
    }

    bool record(void *cmd, const Buffers &b, const Batch &bt, const Run *runs, const Decode *decodes) override
    {
        const VkCommandBuffer cb = static_cast<VkCommandBuffer>(cmd);
        const VkDescriptorSet set = setFor(b);
        if (!set)
            return false;
        for (uint32_t i = 0; i < bt.runCount; ++i) // every pipeline before any command, so a failure falls back whole
            if (!drawPipe(runs[bt.firstRun + i].key))
                return false;
        const int32_t rx0 = std::clamp<int32_t>(bt.x0 * int32_t(S), 0, int32_t(W));
        const int32_t ry0 = std::clamp<int32_t>(bt.y0 * int32_t(S), 0, int32_t(H));
        const int32_t rx1 = std::clamp<int32_t>(bt.x1 * int32_t(S), 0, int32_t(W));
        const int32_t ry1 = std::clamp<int32_t>(bt.y1 * int32_t(S), 0, int32_t(H));
        if (rx1 <= rx0 || ry1 <= ry0)
            return true;
        if (!layoutsReady)
        {
            VkImageMemoryBarrier ib[3]{};
            const Img *imgs[3] = {&color, &depth, &atlas};
            for (int i = 0; i < 3; ++i)
            {
                ib[i] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
                ib[i].dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
                ib[i].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                ib[i].newLayout = VK_IMAGE_LAYOUT_GENERAL;
                ib[i].srcQueueFamilyIndex = ib[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                ib[i].image = imgs[i]->image;
                ib[i].subresourceRange = {i == 1 ? VkImageAspectFlags(VK_IMAGE_ASPECT_DEPTH_BIT) : VkImageAspectFlags(VK_IMAGE_ASPECT_COLOR_BIT), 0, 1, 0, 1};
            }
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr,
                                 0, nullptr, 3, ib);
            layoutsReady = true;
        }
        // PS2X_GS_HWSKIP (estudo 14, timing only: the image is wrong): bits 1 decode, 2 load, 4 runs, 8 store,
        // 16 the barriers inside the batch, 32 the whole render pass.
        static const unsigned skip = [] {
            const char *v = std::getenv("PS2X_GS_HWSKIP");
            return v ? unsigned(std::strtoul(v, nullptr, 0)) : 0u;
        }();
        fullBarrier(cb);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
        if (bt.decodeCount && !(skip & 1u))
        {
            // One dispatch per run of textures with the same 8x8 group grid (z = the texture), so a big texture does
            // not size the grid of the small ones.
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, decodePipe);
            auto groups = [&](uint32_t i) {
                const Decode &d = decodes[bt.firstDecode + i];
                return std::pair<uint32_t, uint32_t>(uint32_t(d.w + 7) / 8u, uint32_t(d.h + 7) / 8u);
            };
            for (uint32_t first = 0; first < bt.decodeCount;)
            {
                const auto g = groups(first);
                uint32_t n = 1;
                while (first + n < bt.decodeCount && n < 65535u && groups(first + n) == g)
                    ++n;
                const uint32_t push = bt.firstDecode + first;
                vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_ALL, 0, 4, &push);
                vkCmdDispatch(cb, g.first, g.second, n);
                first += n;
            }
            if (!(skip & 16u))
                fullBarrier(cb);
        }

        SyncPush sp{{2.0f / float(VW), 2.0f / float(VH)}, 0u, S, {rx0, ry0, rx1, ry1}, bt.fbp, bt.fbw, bt.fpsm, bt.zbp,
                    bt.zpsm, bt.z ? 1u : 0u};
        const VkRect2D area{{rx0, ry0}, {uint32_t(rx1 - rx0), uint32_t(ry1 - ry0)}};
        VkRenderPassBeginInfo rb{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
        rb.renderPass = pass;
        rb.framebuffer = fb;
        rb.renderArea = area;
        if (!(skip & 32u))
        {
            vkCmdBeginRenderPass(cb, &rb, VK_SUBPASS_CONTENTS_INLINE);
            // Power-of-two viewport: 2 / size is exact in float, so vertices stay on the half-pixel grid (bench).
            const VkViewport vp{0, 0, float(VW), float(VH), 0, 1};
            vkCmdSetViewport(cb, 0, 1, &vp);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &set, 0, nullptr);
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, loadPipe);
            vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_ALL, 0, sizeof(sp), &sp);
            vkCmdSetScissor(cb, 0, 1, &area);
            if (!(skip & 2u))
                vkCmdDraw(cb, 6, 1, 0, 0);
            int bound = -1;
            for (uint32_t i = 0; i < bt.runCount && !(skip & 4u); ++i)
            {
                const Run &r = runs[bt.firstRun + i];
                const int32_t x0 = std::max(r.x0, rx0), y0 = std::max(r.y0, ry0);
                const int32_t x1 = std::min(r.x1, rx1), y1 = std::min(r.y1, ry1);
                if (x1 <= x0 || y1 <= y0)
                    continue;
                if (r.key != bound)
                {
                    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, drawPipe(r.key));
                    bound = r.key;
                }
                const DrawPush dp{{sp.ndc[0], sp.ndc[1]}, r.first, S};
                vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_ALL, 0, sizeof(dp), &dp);
                const VkRect2D sc{{x0, y0}, {uint32_t(x1 - x0), uint32_t(y1 - y0)}};
                vkCmdSetScissor(cb, 0, 1, &sc);
                vkCmdDraw(cb, r.count * 6u, 1, 0, 0);
            }
            vkCmdEndRenderPass(cb);
        }
        if (!(skip & 16u))
            fullBarrier(cb);
        if (!(skip & 8u))
        {
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, storePipe);
            vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_ALL, 0, sizeof(sp), &sp);
            vkCmdDispatch(cb, uint32_t(rx1 - rx0 + 15) / 16, uint32_t(ry1 - ry0 + 15) / 16, 1);
        }
        fullBarrier(cb);
        return true;
    }
};
} // namespace

std::unique_ptr<Raster> Raster::Create(void *getInstanceProcAddr, void *instance, void *physicalDevice, void *device,
                                       uint32_t scale, uint32_t imageW1x, uint32_t imageH1x, std::string &why)
{
    const auto gipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(getInstanceProcAddr);
    const VkInstance inst = static_cast<VkInstance>(instance);
    const VkPhysicalDevice phys = static_cast<VkPhysicalDevice>(physicalDevice);
    const auto gdpa = reinterpret_cast<PFN_vkGetDeviceProcAddr>(gipa(inst, "vkGetDeviceProcAddr"));
    const auto memProps = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(gipa(inst, "vkGetPhysicalDeviceMemoryProperties"));
    if (!gdpa || !memProps)
    {
        why = "no vkGetDeviceProcAddr";
        return nullptr;
    }
    auto r = std::make_unique<RasterImpl>();
    r->dev = static_cast<VkDevice>(device);
#define GSHW_LOAD(fn)                                                                                                  \
    r->fn = reinterpret_cast<PFN_##fn>(gdpa(r->dev, #fn));                                                             \
    if (!r->fn)                                                                                                        \
    {                                                                                                                  \
        why = "missing " #fn;                                                                                          \
        r->dev = VK_NULL_HANDLE;                                                                                       \
        return nullptr;                                                                                                \
    }
    GSHW_DEV_FNS(GSHW_LOAD)
#undef GSHW_LOAD
    memProps(phys, &r->mem);
    r->S = scale;
    r->W = imageW1x * scale;
    r->H = imageH1x * scale;
    if (!r->init())
    {
        why = "could not create the raster's images, pipelines or sets";
        return nullptr;
    }
    return r;
}
} // namespace gshw
