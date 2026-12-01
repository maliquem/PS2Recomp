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
#include <filesystem>
#include <fstream>
#include <map>
#include <utility>
#include <vector>
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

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
    X(vkDestroyPipeline) X(vkCreatePipelineCache) X(vkDestroyPipelineCache) X(vkGetPipelineCacheData)                  \
    X(vkCreateDescriptorPool) X(vkDestroyDescriptorPool) X(vkAllocateDescriptorSets)                                   \
    X(vkUpdateDescriptorSets) X(vkCmdBeginRenderPass) X(vkCmdEndRenderPass) X(vkCmdBindPipeline)                      \
    X(vkCmdBindDescriptorSets) X(vkCmdPushConstants) X(vkCmdSetViewport) X(vkCmdSetScissor) X(vkCmdDraw)              \
    X(vkCmdDispatch) X(vkCmdPipelineBarrier) X(vkDeviceWaitIdle)

struct PipeCacheHeader
{
    uint32_t magic;
    uint32_t version;
    uint64_t shaderHash;
    uint32_t keyCount;
    uint32_t blobBytes;
};
constexpr uint32_t kPipeCacheMagic = 0x43505347u; // "GSPC"
constexpr uint32_t kPipeCacheVersion = 1u;

uint64_t shaderCacheHash()
{
    uint64_t h = 14695981039346656037ull;
    auto mix = [&](const uint32_t *words, size_t n)
    {
        for (size_t i = 0; i < n; ++i)
        {
            h ^= words[i];
            h *= 1099511628211ull;
        }
    };
    using namespace ps2vk_shaders;
    mix(kGsHwVertSpv, std::size(kGsHwVertSpv));
    mix(kGsHwVertExactZSpv, std::size(kGsHwVertExactZSpv));
    mix(kGsHwFragSpv, std::size(kGsHwFragSpv));
    mix(kGsHwFragSingleSpv, std::size(kGsHwFragSingleSpv));
    mix(kGsHwFragExactZSpv, std::size(kGsHwFragExactZSpv));
    mix(kGsHwFragExactZSingleSpv, std::size(kGsHwFragExactZSingleSpv));
    mix(kGsHwLoadVertSpv, std::size(kGsHwLoadVertSpv));
    mix(kGsHwLoadFragSpv, std::size(kGsHwLoadFragSpv));
    mix(kGsHwStoreSpv, std::size(kGsHwStoreSpv));
    mix(kGsHwStore1xSpv, std::size(kGsHwStore1xSpv));
    mix(kGsHwTexDecodeSpv, std::size(kGsHwTexDecodeSpv));
    return h;
}

std::filesystem::path resolvePipeCachePath()
{
    if (std::getenv("PS2X_GS_HWSKIP"))
        return {};
    if (const char *env = std::getenv("PS2X_PIPELINE_CACHE"))
    {
        if (*env == '\0' || std::strcmp(env, "0") == 0)
            return {};
        return std::filesystem::path(env);
    }
#if defined(_WIN32)
    wchar_t buf[MAX_PATH]{};
    const DWORD n = GetModuleFileNameW(nullptr, buf, MAX_PATH);
    if (n > 0 && n < MAX_PATH)
        return std::filesystem::path(buf).parent_path() / L"ps2x_gs_pipeline_cache.bin";
#elif defined(__linux__)
    char buf[4096]{};
    const ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n > 0)
        return std::filesystem::path(std::string(buf, static_cast<size_t>(n))).parent_path() / "ps2x_gs_pipeline_cache.bin";
#endif
    return std::filesystem::path("ps2x_gs_pipeline_cache.bin");
}

uint32_t currentPid()
{
#if defined(_WIN32)
    return static_cast<uint32_t>(GetCurrentProcessId());
#else
    return static_cast<uint32_t>(getpid());
#endif
}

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
    uint32_t fbp, fbw, fpsm, zbp, zpsm, flags, blockMask;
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
    VkPhysicalDeviceProperties devProps{};
    bool hasDevProps = false;
    uint32_t S = 1, W = 0, H = 0, VW = 1, VH = 1;
    bool logicOp = false; // VkPhysicalDeviceFeatures::logicOp: the partial FBMSK keys (kKeyMsk)
    // A persistent target image (ficha gs-hibrido-c passo 1), color or depth, and its store set.
    struct Slot
    {
        Img img;
        VkDescriptorSet set = VK_NULL_HANDLE;
        VkImageLayout curLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        bool made = false, ready = false;
    };
    Slot colors[kTargets], depths[kZTargets];
    VkFramebuffer fbs[kTargets][kZTargets]{}; // made on the first batch of the pair
    Img atlas;
    VkSampler sampler = VK_NULL_HANDLE, linear = VK_NULL_HANDLE; // linear: the atlas's (gs_hw.frag GS_HW_SAMPLER)
    VkRenderPass pass = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE, dslTarget = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkShaderModule vs = VK_NULL_HANDLE, vsExactZ = VK_NULL_HANDLE, fs = VK_NULL_HANDLE, fsSingle = VK_NULL_HANDLE,
                   fsExactZ = VK_NULL_HANDLE, fsExactZSingle = VK_NULL_HANDLE, loadVs = VK_NULL_HANDLE,
                   loadFs = VK_NULL_HANDLE, storeCs = VK_NULL_HANDLE, store1xCs = VK_NULL_HANDLE,
                   decodeCs = VK_NULL_HANDLE;
    VkPipeline loadColorPipe = VK_NULL_HANDLE, loadZPipe = VK_NULL_HANDLE, storePipe = VK_NULL_HANDLE,
               store1xPipe = VK_NULL_HANDLE, decodePipe = VK_NULL_HANDLE;
    VkPipelineCache pipeCache = VK_NULL_HANDLE;
    std::filesystem::path pipeCachePath;
    bool pipeCacheDirty = false;
    std::map<int, VkPipeline> pipes;
    // One set per frame slot (keyed by its sprite buffer); rewritten when a buffer behind it changed, which happens
    // only while that slot records (its previous submission is done).
    std::vector<std::pair<Buffers, VkDescriptorSet>> sets;
    bool atlasReady = false;
    bool unsettled = false; // a record()'s closing barrier, left for settle()

    void savePipeCache()
    {
        if (!pipeCache || !pipeCacheDirty || pipeCachePath.empty())
            return;
        size_t blobSize = 0;
        if (vkGetPipelineCacheData(dev, pipeCache, &blobSize, nullptr) != VK_SUCCESS || blobSize == 0 ||
            blobSize > 64u * 1024u * 1024u)
            return;
        std::vector<uint8_t> blob(blobSize);
        if (vkGetPipelineCacheData(dev, pipeCache, &blobSize, blob.data()) != VK_SUCCESS || blobSize == 0)
            return;
        std::vector<int32_t> keys;
        keys.reserve(pipes.size());
        for (const auto &kv : pipes)
            if (kv.second != VK_NULL_HANDLE && kv.first >= 0)
                keys.push_back(static_cast<int32_t>(kv.first));
        PipeCacheHeader hdr{kPipeCacheMagic, kPipeCacheVersion, shaderCacheHash(),
                            static_cast<uint32_t>(keys.size()), static_cast<uint32_t>(blobSize)};
        std::filesystem::path tmp = pipeCachePath;
        tmp += "." + std::to_string(currentPid()) + ".tmp";
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out)
            return;
        out.write(reinterpret_cast<const char *>(&hdr), sizeof(hdr));
        if (!keys.empty())
            out.write(reinterpret_cast<const char *>(keys.data()), static_cast<std::streamsize>(keys.size() * sizeof(int32_t)));
        out.write(reinterpret_cast<const char *>(blob.data()), static_cast<std::streamsize>(blobSize));
        out.close();
        if (!out)
        {
            std::error_code ec;
            std::filesystem::remove(tmp, ec);
            return;
        }
        std::error_code ec;
        std::filesystem::rename(tmp, pipeCachePath, ec);
        if (ec)
        {
            std::filesystem::remove(pipeCachePath, ec);
            ec.clear();
            std::filesystem::rename(tmp, pipeCachePath, ec);
            if (ec)
                std::filesystem::remove(tmp, ec);
        }
    }

    ~RasterImpl() override
    {
        if (!dev)
            return;
        vkDeviceWaitIdle(dev);
        savePipeCache();
        for (auto &p : pipes)
            vkDestroyPipeline(dev, p.second, nullptr);
        for (VkPipeline p : {loadColorPipe, loadZPipe, storePipe, store1xPipe, decodePipe})
            if (p)
                vkDestroyPipeline(dev, p, nullptr);
        if (pipeCache)
            vkDestroyPipelineCache(dev, pipeCache, nullptr);
        for (VkShaderModule m : {vs, vsExactZ, fs, fsSingle, fsExactZ, fsExactZSingle, loadVs, loadFs, storeCs, store1xCs, decodeCs})
            if (m)
                vkDestroyShaderModule(dev, m, nullptr);
        if (pool)
            vkDestroyDescriptorPool(dev, pool, nullptr);
        if (layout)
            vkDestroyPipelineLayout(dev, layout, nullptr);
        for (VkDescriptorSetLayout l : {dsl, dslTarget})
            if (l)
                vkDestroyDescriptorSetLayout(dev, l, nullptr);
        for (auto &row : fbs)
            for (VkFramebuffer f : row)
                if (f)
                    vkDestroyFramebuffer(dev, f, nullptr);
        if (pass)
            vkDestroyRenderPass(dev, pass, nullptr);
        for (VkSampler s : {sampler, linear})
            if (s)
                vkDestroySampler(dev, s, nullptr);
        std::vector<Img *> imgs{&atlas};
        for (Slot &t : colors)
            imgs.push_back(&t.img);
        for (Slot &t : depths)
            imgs.push_back(&t.img);
        for (Img *i : imgs)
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
        vkCreateComputePipelines(dev, pipeCache, 1, &ci, nullptr, &p);
        return p;
    }

    // key -1 / -2: the load pipelines, color only / Z only (planes into the image: no blend, depth ALWAYS written).
    VkPipeline graphics(int key)
    {
        const bool load = key < 0;
        const bool msk = (key & kKeyMsk) != 0, fail = (key & kKeyFail) != 0; // partial FBMSK: AND pass, then OR (fail)
        const int afail = (!load && fail) ? ((key >> 12) & 3) : 0; // the failing samples write what AFAIL keeps
        const VkColorComponentFlags colorMask = load ? VkColorComponentFlags(key == -1 ? 0xF : 0)
            : VkColorComponentFlags(afail == 2 ? 0 : ((key >> 2) & 0xF) & (afail == 3 ? 0x7 : 0xF));
        const int blend = load ? 0 : (key & 3);
        // Single-source FS (Estudo 19 passo 1): no dual-source o1 export whenever blend != 1, kKeySingle,
        // or alpha is not written (CT24, fbmsk alpha=0xFF, RGB_ONLY pass 2, ZB_ONLY).
        const bool noAlphaWrite = !load && (colorMask & 8) == 0;
        const bool single = !load && ((key & kKeySingle) != 0 || (blend == 1 && (noAlphaWrite || (skipBits() & 256u))));
        const bool useSingleMod = !load && (blend != 1 || single);
        const bool exactZ = !load && ((key >> 12) & 3) != 0 && !(skipBits() & 64u);
        VkPipelineShaderStageCreateInfo st[2]{};
        st[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT,
                 load ? loadVs : (exactZ ? vsExactZ : vs), "main"};
        st[1] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT,
                 load ? loadFs : exactZ ? (useSingleMod ? fsExactZSingle : fsExactZ) : (useSingleMod ? fsSingle : fs), "main"};
        const uint32_t sc[5] = {VkBool32((key >> 9) & 1), VkBool32((key >> 10) & 1), VkBool32(single), VkBool32(fail && !msk),
                                msk ? (fail ? 2u : 1u) : 0u}; // kAlphaTest, kTex, kSingle, kAlphaFail, kMskPass
        const VkSpecializationMapEntry se[5] = {{0, 0, 4}, {1, 4, 4}, {2, 8, 4}, {3, 12, 4}, {4, 16, 4}};
        const VkSpecializationInfo si{5, se, sizeof(sc), sc};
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
        cba.colorWriteMask = colorMask;
        if (load)
        {
            ds.depthTestEnable = ds.depthWriteEnable = key == -2 ? VK_TRUE : VK_FALSE;
            ds.depthCompareOp = VK_COMPARE_OP_ALWAYS;
        }
        else
        {
            const int ztst = (key >> 6) & 3;
            ds.depthTestEnable = VK_TRUE;
            ds.depthWriteEnable = ((key >> 8) & 1) && (afail == 0 || afail == 2) && (!msk || fail); // Z with the OR pass
            ds.depthCompareOp = ztst == 0 ? VK_COMPARE_OP_NEVER : ztst == 1 ? VK_COMPARE_OP_ALWAYS
                                : ztst == 2 ? VK_COMPARE_OP_GREATER_OR_EQUAL : VK_COMPARE_OP_GREATER;
            if (blend)
            {
                const bool integer = blend >= 2; // Cd + (Cs * C >> 7) or Cd - that: the ROP adds or subtracts integers
                cba.blendEnable = VK_TRUE;
                cba.srcColorBlendFactor = integer ? VK_BLEND_FACTOR_ONE : single ? VK_BLEND_FACTOR_SRC_ALPHA : VK_BLEND_FACTOR_SRC1_COLOR;
                cba.dstColorBlendFactor = integer ? VK_BLEND_FACTOR_ONE : single ? VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA : VK_BLEND_FACTOR_ONE_MINUS_SRC1_COLOR;
                cba.colorBlendOp = blend == 3 ? VK_BLEND_OP_REVERSE_SUBTRACT : VK_BLEND_OP_ADD;
                // The PS2 writes As as is; one source: A' * 128/255 = As/255.
                cba.srcAlphaBlendFactor = single && blend == 1 ? VK_BLEND_FACTOR_CONSTANT_ALPHA : VK_BLEND_FACTOR_ONE;
                cba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
                cba.alphaBlendOp = VK_BLEND_OP_ADD;
            }
        }
        VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
        cb.attachmentCount = 1;
        cb.pAttachments = &cba;
        cb.logicOpEnable = VkBool32(!load && msk);
        cb.logicOp = fail ? VK_LOGIC_OP_OR : VK_LOGIC_OP_AND;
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
        if (vkCreateGraphicsPipelines(dev, pipeCache, 1, &pi, nullptr, &p) != VK_SUCCESS)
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
        VkPipeline p = graphics(key);
        if (p)
            pipeCacheDirty = true;
        return pipes[key] = p;
    }

    bool init()
    {
        W = std::max(W, 1u);
        H = std::max(H, 1u);
        while (VW < W)
            VW <<= 1;
        while (VH < H)
            VH <<= 1;
        if (!image(atlas, kAtlasSize, kAtlasSize, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                   VK_IMAGE_ASPECT_COLOR_BIT))
            return false;
        VkSamplerCreateInfo smp{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        smp.magFilter = smp.minFilter = VK_FILTER_NEAREST;
        smp.addressModeU = smp.addressModeV = smp.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        if (vkCreateSampler(dev, &smp, nullptr, &sampler) != VK_SUCCESS)
            return false;
        smp.magFilter = smp.minFilter = VK_FILTER_LINEAR;
        if (vkCreateSampler(dev, &smp, nullptr, &linear) != VK_SUCCESS)
            return false;

        // Color and depth attachments stay in their optimal attachment layouts across raster batches (Estudo 19 passo 5:
        // preserves GPU DCC compression) and transition to read-only only when sampled by store or present.
        VkAttachmentDescription att[2]{};
        att[0].format = VK_FORMAT_R8G8B8A8_UNORM;
        att[1].format = VK_FORMAT_D32_SFLOAT;
        for (VkAttachmentDescription &a : att)
        {
            a.samples = VK_SAMPLE_COUNT_1_BIT;
            a.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            a.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            a.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            a.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        }
        att[0].initialLayout = att[0].finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        att[1].initialLayout = att[1].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        const VkAttachmentReference cref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL},
            dref{1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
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

        // Set 0: gs_hw.vert/.frag 0-5, 7, 8, 11 (the atlas sampled); gs_hw_load/store 0, 1, 6, 9; gs_hw_texdecode 0-2, 7, 10.
        // Set 1: gs_hw_store's sampled target image (color or depth); also shared with gs_present's sets 1 and 2.
        VkDescriptorSetLayoutBinding bs[12];
        for (uint32_t i = 0; i < 12; ++i)
            bs[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_ALL, nullptr};
        bs[7].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        bs[11].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        VkDescriptorSetLayoutCreateInfo dl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dl.bindingCount = 12;
        dl.pBindings = bs;
        if (vkCreateDescriptorSetLayout(dev, &dl, nullptr, &dsl) != VK_SUCCESS)
            return false;
        VkDescriptorSetLayoutBinding bi{0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        dl.bindingCount = 1;
        dl.pBindings = &bi;
        if (vkCreateDescriptorSetLayout(dev, &dl, nullptr, &dslTarget) != VK_SUCCESS)
            return false;
        const VkDescriptorSetLayout setLayouts[2] = {dsl, dslTarget};
        const VkPushConstantRange pr{VK_SHADER_STAGE_ALL, 0, 64};
        VkPipelineLayoutCreateInfo li{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        li.setLayoutCount = 2;
        li.pSetLayouts = setLayouts;
        li.pushConstantRangeCount = 1;
        li.pPushConstantRanges = &pr;
        if (vkCreatePipelineLayout(dev, &li, nullptr, &layout) != VK_SUCCESS)
            return false;
        const VkDescriptorPoolSize ps[3] = {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 10 * 4},
                                            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 4},
                                            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 4 + kTargets + kZTargets}};
        VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pi.maxSets = 4 + kTargets + kZTargets;
        pi.poolSizeCount = 3;
        pi.pPoolSizes = ps;
        if (vkCreateDescriptorPool(dev, &pi, nullptr, &pool) != VK_SUCCESS)
            return false;

        using namespace ps2vk_shaders;
        vs = module(kGsHwVertSpv, std::size(kGsHwVertSpv));
        vsExactZ = module(kGsHwVertExactZSpv, std::size(kGsHwVertExactZSpv));
        fs = module(kGsHwFragSpv, std::size(kGsHwFragSpv));
        fsSingle = module(kGsHwFragSingleSpv, std::size(kGsHwFragSingleSpv));
        fsExactZ = module(kGsHwFragExactZSpv, std::size(kGsHwFragExactZSpv));
        fsExactZSingle = module(kGsHwFragExactZSingleSpv, std::size(kGsHwFragExactZSingleSpv));
        loadVs = module(kGsHwLoadVertSpv, std::size(kGsHwLoadVertSpv));
        loadFs = module(kGsHwLoadFragSpv, std::size(kGsHwLoadFragSpv));
        storeCs = module(kGsHwStoreSpv, std::size(kGsHwStoreSpv));
        store1xCs = module(kGsHwStore1xSpv, std::size(kGsHwStore1xSpv));
        decodeCs = module(kGsHwTexDecodeSpv, std::size(kGsHwTexDecodeSpv));
        if (!vs || !vsExactZ || !fs || !fsSingle || !fsExactZ || !fsExactZSingle || !loadVs || !loadFs || !storeCs ||
            !store1xCs || !decodeCs)
            return false;

        pipeCachePath = resolvePipeCachePath();
        std::vector<int32_t> cachedKeys;
        std::vector<uint8_t> cachedBlob;
        if (!pipeCachePath.empty())
        {
            std::ifstream in(pipeCachePath, std::ios::binary);
            PipeCacheHeader hdr{};
            if (in && in.read(reinterpret_cast<char *>(&hdr), sizeof(hdr)) &&
                hdr.magic == kPipeCacheMagic && hdr.version == kPipeCacheVersion &&
                hdr.shaderHash == shaderCacheHash() && hdr.keyCount <= 4096u &&
                hdr.blobBytes > 0u && hdr.blobBytes <= 64u * 1024u * 1024u)
            {
                cachedKeys.resize(hdr.keyCount);
                cachedBlob.resize(hdr.blobBytes);
                if ((!hdr.keyCount || in.read(reinterpret_cast<char *>(cachedKeys.data()),
                                              static_cast<std::streamsize>(cachedKeys.size() * sizeof(int32_t)))) &&
                    in.read(reinterpret_cast<char *>(cachedBlob.data()), static_cast<std::streamsize>(hdr.blobBytes)))
                {
                    // Validate Vulkan cache header UUID/vendor/device so driver updates rebuild and re-save the cache.
                    if (hasDevProps)
                    {
                        bool match = false;
                        if (cachedBlob.size() >= sizeof(VkPipelineCacheHeaderVersionOne))
                        {
                            VkPipelineCacheHeaderVersionOne vh{};
                            std::memcpy(&vh, cachedBlob.data(), sizeof(vh));
                            match = vh.headerSize >= sizeof(vh) &&
                                    vh.headerVersion == VK_PIPELINE_CACHE_HEADER_VERSION_ONE &&
                                    vh.vendorID == devProps.vendorID && vh.deviceID == devProps.deviceID &&
                                    std::memcmp(vh.pipelineCacheUUID, devProps.pipelineCacheUUID, VK_UUID_SIZE) == 0;
                        }
                        if (!match)
                            cachedBlob.clear(); // keep cachedKeys so init() pre-warms and saves fresh driver binaries
                    }
                }
                else
                {
                    cachedKeys.clear();
                    cachedBlob.clear();
                }
            }
        }
        VkPipelineCacheCreateInfo pcci{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
        pcci.initialDataSize = cachedBlob.size();
        pcci.pInitialData = cachedBlob.empty() ? nullptr : cachedBlob.data();
        if (vkCreatePipelineCache(dev, &pcci, nullptr, &pipeCache) != VK_SUCCESS && !cachedBlob.empty())
        {
            pcci.initialDataSize = 0;
            pcci.pInitialData = nullptr;
            vkCreatePipelineCache(dev, &pcci, nullptr, &pipeCache);
            cachedBlob.clear();
            cachedKeys.clear();
        }
        if (cachedBlob.empty())
            pipeCacheDirty = true;

        loadColorPipe = graphics(-1);
        loadZPipe = graphics(-2);
        storePipe = compute(storeCs);
        store1xPipe = compute(store1xCs);
        decodePipe = compute(decodeCs);
        if (!loadColorPipe || !loadZPipe || !storePipe || !store1xPipe || !decodePipe || !target(0, false) || !target(0, true))
            return false;
        // Pre-warm previously seen raster pipelines from the disk cache so gameplay hits zero driver compiles.
        for (int32_t k : cachedKeys)
        {
            if (k < 0 || (!logicOp && (k & kKeyMsk)))
                continue;
            if (pipes.find(k) == pipes.end())
                pipes[k] = graphics(k);
        }
        return true;
    }

    bool target(int i, bool z) override
    {
        Slot &t = z ? depths[i] : colors[i];
        if (t.made)
            return true;
        if (t.img.image) // shortcut: a slot that failed once stays unmade (no retry per batch)
            return false;
        if (!(z ? image(t.img, W, H, VK_FORMAT_D32_SFLOAT, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_ASPECT_DEPTH_BIT)
                : image(t.img, W, H, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_ASPECT_COLOR_BIT)))
            return false;
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = pool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &dslTarget;
        if (vkAllocateDescriptorSets(dev, &ai, &t.set) != VK_SUCCESS)
            return false;
        const VkDescriptorImageInfo ii{sampler, t.img.view,
                                       z ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkWriteDescriptorSet wr{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, t.set, 0, 0, 1,
                                VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER};
        wr.pImageInfo = &ii;
        vkUpdateDescriptorSets(dev, 1, &wr, 0, nullptr);
        // Its framebuffers now: record() must not fail after the backend counted a batch as drawn in the image.
        for (int j = 0; j < (z ? kTargets : kZTargets); ++j)
            if ((z ? colors[j] : depths[j]).made && !(z ? framebuffer(j, i) : framebuffer(i, j)))
                return false;
        t.made = true;
        return true;
    }

    VkFramebuffer framebuffer(int c, int z)
    {
        VkFramebuffer &f = fbs[c][z];
        if (f)
            return f;
        const VkImageView views[2] = {colors[c].img.view, depths[z].img.view};
        VkFramebufferCreateInfo fi{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
        fi.renderPass = pass;
        fi.attachmentCount = 2;
        fi.pAttachments = views;
        fi.width = W;
        fi.height = H;
        fi.layers = 1;
        if (vkCreateFramebuffer(dev, &fi, nullptr, &f) != VK_SUCCESS)
            f = VK_NULL_HANDLE;
        return f;
    }

    bool pipeline(int key) override { return (!(key & kKeyMsk) || logicOp) && drawPipe(key) != VK_NULL_HANDLE; }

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
        const uint64_t bufs[11] = {b.vram, b.clut, b.staging, b.sprites, b.tris, b.entries, b.scaleTable, 0, b.slots,
                                   b.scalePool, b.decodes};
        VkDescriptorBufferInfo bi[11]{};
        VkWriteDescriptorSet wr[12]{};
        for (uint32_t i = 0; i < 11; ++i)
        {
            wr[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, it->second, i, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER};
            bi[i] = {reinterpret_cast<VkBuffer>(bufs[i]), 0, VK_WHOLE_SIZE};
            wr[i].pBufferInfo = &bi[i];
        }
        const VkDescriptorImageInfo atlasInfo{VK_NULL_HANDLE, atlas.view, VK_IMAGE_LAYOUT_GENERAL},
            atlasSmp{linear, atlas.view, VK_IMAGE_LAYOUT_GENERAL};
        wr[7].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        wr[7].pBufferInfo = nullptr;
        wr[7].pImageInfo = &atlasInfo;
        wr[11] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, it->second, 11, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER};
        wr[11].pImageInfo = &atlasSmp;
        vkUpdateDescriptorSets(dev, 12, wr, 0, nullptr);
        return it->second;
    }

    // PS2X_GS_HWSKIP (estudo 14, timing only: the image is wrong): bits 1 decode, 2 load, 4 runs, 8 store,
    // 16 unused, 32 the whole render pass. Estudo 17: 64 alpha-test pipelines without the exact Z, 128 no second
    // (failing) pass, 256 every dual blend as one source, 512 no barriers around a batch.
    static unsigned skipBits()
    {
        static const unsigned skip = [] {
            const char *v = std::getenv("PS2X_GS_HWSKIP");
            return v ? unsigned(std::strtoul(v, nullptr, 0)) : 0u;
        }();
        return skip;
    }

    void transitionSlot(VkCommandBuffer cb, Slot &s, bool z, VkImageLayout want)
    {
        if (s.curLayout == want)
            return;
        VkImageMemoryBarrier ib{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        ib.oldLayout = s.curLayout;
        ib.newLayout = want;
        ib.srcQueueFamilyIndex = ib.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        ib.image = s.img.image;
        ib.subresourceRange = {static_cast<VkImageAspectFlags>(z ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT),
                               0, 1, 0, 1};
        VkPipelineStageFlags srcStage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
        if (s.curLayout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL)
        {
            srcStage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
            ib.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        }
        else if (s.curLayout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
        {
            srcStage = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
            ib.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        }
        else if (s.curLayout != VK_IMAGE_LAYOUT_UNDEFINED)
        {
            srcStage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
            ib.srcAccessMask = 0;
        }
        VkPipelineStageFlags dstStage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        if (want == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL)
        {
            dstStage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
            ib.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        }
        else if (want == VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
        {
            dstStage = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
            ib.dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        }
        else
        {
            dstStage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
            ib.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        }
        vkCmdPipelineBarrier(cb, srcStage, dstStage, 0, 0, nullptr, 0, nullptr, 1, &ib);
        s.curLayout = want;
        s.ready = true;
    }

    // Moves the atlas into GENERAL once and target slots into their optimal attachment layouts.
    void makeReady(VkCommandBuffer cb, Slot *t, Slot *d)
    {
        if (!atlasReady)
        {
            VkImageMemoryBarrier ib{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
            ib.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            ib.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            ib.newLayout = VK_IMAGE_LAYOUT_GENERAL;
            ib.srcQueueFamilyIndex = ib.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            ib.image = atlas.image;
            ib.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0,
                                 nullptr, 0, nullptr, 1, &ib);
            atlasReady = true;
        }
        if (t)
            transitionSlot(cb, *t, false, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
        if (d)
            transitionSlot(cb, *d, true, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
    }

    // One dispatch per run of textures with the same 8x8 group grid (z = the texture), so a big texture does not size
    // the grid of the small ones.
    void dispatchDecodes(VkCommandBuffer cb, const Decode *decodes, uint32_t first, uint32_t count)
    {
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, decodePipe);
        auto groups = [&](uint32_t i) {
            const Decode &d = decodes[first + i];
            return std::pair<uint32_t, uint32_t>(uint32_t(d.w + 7) / 8u, uint32_t(d.h + 7) / 8u);
        };
        for (uint32_t i = 0; i < count;)
        {
            const auto g = groups(i);
            uint32_t n = 1;
            while (i + n < count && n < 65535u && groups(i + n) == g)
                ++n;
            const uint32_t push = first + i;
            vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_ALL, 0, 4, &push);
            vkCmdDispatch(cb, g.first, g.second, n);
            i += n;
        }
    }

    // A 1x rect in subsamples, clamped to the image; false when empty.
    bool subRect(int32_t x0, int32_t y0, int32_t x1, int32_t y1, int32_t r[4]) const
    {
        r[0] = std::clamp<int32_t>(x0 * int32_t(S), 0, int32_t(W));
        r[1] = std::clamp<int32_t>(y0 * int32_t(S), 0, int32_t(H));
        r[2] = std::clamp<int32_t>(x1 * int32_t(S), 0, int32_t(W));
        r[3] = std::clamp<int32_t>(y1 * int32_t(S), 0, int32_t(H));
        return r[2] > r[0] && r[3] > r[1];
    }

    SyncPush syncPush(const Sync &s, const int32_t r[4]) const
    {
        return {{2.0f / float(VW), 2.0f / float(VH)}, 0u, S, {r[0], r[1], r[2], r[3]}, s.fbp, s.fbw, s.fpsm, s.zbp,
                s.zpsm, s.flags, s.blockMask};
    }

    bool record(void *cmd, const Buffers &b, const Batch &bt, const Run *runs, const Decode *decodes,
                const Sync *syncs) override
    {
        const VkCommandBuffer cb = static_cast<VkCommandBuffer>(cmd);
        const VkDescriptorSet set = setFor(b);
        // A batch without Z draws over depth image 0 without reading or writing it (ztst ALWAYS or NEVER, no write).
        const int zs = bt.zslot < 0 ? 0 : bt.zslot;
        if (!set || bt.slot < 0 || bt.slot >= kTargets || !colors[bt.slot].made || zs >= kZTargets || !depths[zs].made)
            return false;
        Slot &t = colors[bt.slot];
        const VkFramebuffer fb = framebuffer(bt.slot, zs);
        if (!fb)
            return false;
        for (uint32_t i = 0; i < bt.runCount; ++i) // every pipeline before any command, so a failure falls back whole
            if (!drawPipe(runs[bt.firstRun + i].key))
                return false;
        // The render area: the batch rect and the pages it loads.
        int32_t area[4] = {int32_t(W), int32_t(H), 0, 0}, r[4];
        auto grow = [&](const int32_t q[4]) {
            area[0] = std::min(area[0], q[0]);
            area[1] = std::min(area[1], q[1]);
            area[2] = std::max(area[2], q[2]);
            area[3] = std::max(area[3], q[3]);
        };
        if (subRect(bt.x0, bt.y0, bt.x1, bt.y1, r))
            grow(r);
        for (uint32_t i = 0; i < bt.loadCount; ++i)
        {
            const Sync &s = syncs[bt.firstLoad + i];
            if (subRect(s.x0, s.y0, s.x1, s.y1, r))
                grow(r);
        }
        const bool empty = area[2] <= area[0] || area[3] <= area[1]; // still decodes: the backend's cache keeps them
        const unsigned skip = skipBits();
        if (g_partHook)
            g_partHook(cb, kPartDecode);
        makeReady(cb, &t, &depths[zs]);
        if (bt.decodeCount && !(skip & 1u))
        {
            if (!(skip & 512u))
            {
                // Order earlier VRAM/CLUT uploads/reduces and any prior fragment reads of the atlas before decode writes.
                VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
                mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
                vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT |
                                             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
            }
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
            dispatchDecodes(cb, decodes, bt.firstDecode, bt.decodeCount);
        }
        if (empty)
            return true;

        unsettled = false;
        if (!(skip & 512u))
        {
            // Order prior attachment writes and compute/transfer buffer/atlas writes before raster.
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT |
                               VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
                               VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                               VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
            vkCmdPipelineBarrier(cb,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT |
                                     VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                                     VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                                 VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                     VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT |
                                     VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                 0, 1, &mb, 0, nullptr, 0, nullptr);
        }

        if (!(skip & 32u))
        {
            const VkRect2D full{{area[0], area[1]}, {uint32_t(area[2] - area[0]), uint32_t(area[3] - area[1])}};
            VkRenderPassBeginInfo rb{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
            rb.renderPass = pass;
            rb.framebuffer = fb;
            rb.renderArea = full;
            vkCmdBeginRenderPass(cb, &rb, VK_SUBPASS_CONTENTS_INLINE);
            // Power-of-two viewport: 2 / size is exact in float, so vertices stay on the half-pixel grid (bench).
            const VkViewport vp{0, 0, float(VW), float(VH), 0, 1};
            vkCmdSetViewport(cb, 0, 1, &vp);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &set, 0, nullptr);
            // The pages whose planes are newer than the image come in first (one sync per color or Z rect).
            VkPipeline bound = VK_NULL_HANDLE;
            if (g_partHook)
                g_partHook(cb, kPartLoad);
            for (uint32_t i = 0; i < bt.loadCount && !(skip & 2u); ++i)
            {
                const Sync &s = syncs[bt.firstLoad + i];
                if (!subRect(s.x0, s.y0, s.x1, s.y1, r))
                    continue;
                const VkPipeline p = (s.flags & kSyncColor) ? loadColorPipe : loadZPipe;
                if (p != bound)
                    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, bound = p);
                const SyncPush sp = syncPush(s, r);
                vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_ALL, 0, sizeof(sp), &sp);
                const VkRect2D sc{{r[0], r[1]}, {uint32_t(r[2] - r[0]), uint32_t(r[3] - r[1])}};
                vkCmdSetScissor(cb, 0, 1, &sc);
                vkCmdDraw(cb, 6, 1, 0, 0);
            }
            int boundKey = INT32_MIN;
            if (g_partHook)
                g_partHook(cb, kPartRuns);
            for (uint32_t i = 0; i < bt.runCount && !(skip & 4u); ++i)
            {
                const Run &q = runs[bt.firstRun + i];
                const int32_t x0 = std::max(q.x0, area[0]), y0 = std::max(q.y0, area[1]);
                const int32_t x1 = std::min(q.x1, area[2]), y1 = std::min(q.y1, area[3]);
                if (x1 <= x0 || y1 <= y0)
                    continue;
                const DrawPush dp{{2.0f / float(VW), 2.0f / float(VH)}, q.first, S};
                vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_ALL, 0, sizeof(dp), &dp);
                const VkRect2D sc{{x0, y0}, {uint32_t(x1 - x0), uint32_t(y1 - y0)}};
                vkCmdSetScissor(cb, 0, 1, &sc);
                // A two-pass run (no two of its draws overlap: the backend splits the runs) draws the passing samples,
                // then the failing ones.
                for (const int k : {q.key, (((q.key >> 12) & 3) && !(skip & 128u)) || (q.key & kKeyMsk) ? q.key | kKeyFail : INT32_MIN})
                {
                    if (k == INT32_MIN)
                        continue;
                    if (k != boundKey)
                    {
                        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, drawPipe(k));
                        boundKey = k;
                    }
                    vkCmdDraw(cb, q.count * 6u, 1, 0, 0);
                }
            }
            vkCmdEndRenderPass(cb);
        }
        // A load reads the 1x words of a page without planes, which the batch's 1x pass then writes: it waits.
        unsettled = !(skip & 512u);
        if (bt.loadCount)
            settle(cb);
        return true;
    }

    void decode(void *cmd, const Buffers &b, const Decode *decodes, uint32_t first, uint32_t count) override
    {
        const VkCommandBuffer cb = static_cast<VkCommandBuffer>(cmd);
        const VkDescriptorSet set = setFor(b);
        if (!set || !count || (skipBits() & 1u))
            return;
        makeReady(cb, nullptr, nullptr);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
        dispatchDecodes(cb, decodes, first, count);
    }

    void settle(void *cmd) override
    {
        if (unsettled)
        {
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            mb.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                               VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
            vkCmdPipelineBarrier(static_cast<VkCommandBuffer>(cmd),
                                 VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                                     VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 0, 1, &mb, 0, nullptr, 0, nullptr);
        }
        unsettled = false;
    }

    void *colorSetLayout() override { return dslTarget; }
    void *colorSet(int slot) override
    {
        return slot >= 0 && slot < kTargets && colors[slot].ready ? static_cast<void *>(colors[slot].set) : nullptr;
    }
    void prepareColorRead(void *cmd, int slot) override
    {
        if (slot >= 0 && slot < kTargets && colors[slot].ready)
            transitionSlot(static_cast<VkCommandBuffer>(cmd), colors[slot], false, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }

    void store(void *cmd, const Buffers &b, const Sync *syncs, uint32_t first, uint32_t count) override
    {
        const VkCommandBuffer cb = static_cast<VkCommandBuffer>(cmd);
        const VkDescriptorSet set = setFor(b);
        if (!set || (skipBits() & 8u))
            return;
        settle(cb);
        {
            // Order any prior compute/transfer writes to vram/scalePool (e.g., ScaleExpand) before store writes.
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
        }
        VkPipeline pipe = VK_NULL_HANDLE;
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
        VkDescriptorSet boundSrc = VK_NULL_HANDLE;
        for (uint32_t i = first; i < first + count; ++i)
        {
            const Sync &s = syncs[i];
            const bool z = (s.flags & kSyncZ) != 0;
            Slot *own = z ? (s.slot >= 0 && s.slot < kZTargets ? &depths[s.slot] : nullptr)
                          : (s.slot >= 0 && s.slot < kTargets ? &colors[s.slot] : nullptr);
            int32_t r[4];
            if (!own || !own->ready || !subRect(s.x0, s.y0, s.x1, s.y1, r))
                continue; // a slot never drawn holds nothing newer than the planes
            transitionSlot(cb, *own, z,
                           z ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            if (own->set != boundSrc)
            {
                vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 1u, 1, &own->set, 0, nullptr);
                boundSrc = own->set;
            }
            const bool one = (s.flags & kSync1x) != 0;
            if (pipe != (one ? store1xPipe : storePipe))
            {
                pipe = one ? store1xPipe : storePipe;
                vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
            }
            const SyncPush sp = syncPush(s, r);
            vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_ALL, 0, sizeof(sp), &sp);
            const uint32_t d = one ? S : 1u; // kSync1x: one invocation per 1x pixel
            vkCmdDispatch(cb, (uint32_t(r[2] - r[0]) / d + 15) / 16, (uint32_t(r[3] - r[1]) / d + 15) / 16, 1);
        }
        {
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                               VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT |
                                     VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                                 0, 1, &mb, 0, nullptr, 0, nullptr);
        }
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
    if (const auto props = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(gipa(inst, "vkGetPhysicalDeviceProperties")))
    {
        props(phys, &r->devProps);
        r->hasDevProps = true;
    }
    if (const auto feats = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures>(gipa(inst, "vkGetPhysicalDeviceFeatures")))
    {
        VkPhysicalDeviceFeatures f{};
        feats(phys, &f);
        r->logicOp = f.logicOp != VK_FALSE; // the backend enables it when the device has it
    }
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
