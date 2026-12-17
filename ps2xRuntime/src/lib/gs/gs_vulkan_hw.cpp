// Ficha gs-hibrido-b (C hybrid): see gs_vulkan_hw.h. Pipelines follow the bench (ps2xTest hw_bench.cpp hwPipeline),
// with a classic render pass: the backend's device is Vulkan 1.0 and shared with the host's swapchain.
#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#include <vulkan/vulkan.h>

#include "runtime/gs/gs_vulkan_hw.h"
#include "runtime/gs/gs_vulkan_shaders.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <thread>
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
    X(vkCreateBuffer) X(vkDestroyBuffer) X(vkGetBufferMemoryRequirements) X(vkBindBufferMemory)                        \
    X(vkMapMemory) X(vkUnmapMemory) X(vkCmdCopyBufferToImage)                                                          \
    X(vkCreateRenderPass) X(vkDestroyRenderPass) X(vkCreateFramebuffer) X(vkDestroyFramebuffer)                         \
    X(vkCreateShaderModule) X(vkDestroyShaderModule) X(vkCreateDescriptorSetLayout) X(vkDestroyDescriptorSetLayout)    \
    X(vkCreatePipelineLayout) X(vkDestroyPipelineLayout) X(vkCreateGraphicsPipelines) X(vkCreateComputePipelines)      \
    X(vkDestroyPipeline) X(vkCreatePipelineCache) X(vkDestroyPipelineCache) X(vkGetPipelineCacheData)                  \
    X(vkMergePipelineCaches)                                                                                           \
    X(vkCreateDescriptorPool) X(vkDestroyDescriptorPool) X(vkAllocateDescriptorSets)                                   \
    X(vkUpdateDescriptorSets) X(vkCmdBeginRenderPass) X(vkCmdEndRenderPass) X(vkCmdBindPipeline)                      \
    X(vkCmdBindDescriptorSets) X(vkCmdPushConstants) X(vkCmdSetViewport) X(vkCmdSetScissor) X(vkCmdDraw)              \
    X(vkCmdDispatch) X(vkCmdPipelineBarrier) X(vkCmdClearColorImage) X(vkCmdClearDepthStencilImage)                 \
    X(vkCmdCopyImage) X(vkCmdCopyImageToBuffer) X(vkDeviceWaitIdle)

struct PipeCacheHeader
{
    uint32_t magic;
    uint32_t version;
    uint64_t shaderHash;
    uint32_t keyCount;
    uint32_t blobBytes;
};
constexpr uint32_t kPipeCacheMagic = 0x43505347u; // "GSPC"
constexpr uint32_t kPipeCacheVersion = 2u;

uint64_t shaderCacheHash(bool eds1, bool eds3)
{
    uint64_t h = 14695981039346656037ull;
    h ^= (eds1 ? 1ull : 0ull) | (eds3 ? 2ull : 0ull);
    h *= 1099511628211ull;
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
    bool anisoEnabled = false;
    bool bcEnabled = false;
    bool extDynState1 = false;
    bool extDynState3 = false;
    PFN_vkCmdSetDepthTestEnableEXT cmdSetDepthTestEnableEXT = nullptr;
    PFN_vkCmdSetDepthWriteEnableEXT cmdSetDepthWriteEnableEXT = nullptr;
    PFN_vkCmdSetDepthCompareOpEXT cmdSetDepthCompareOpEXT = nullptr;
    PFN_vkCmdSetColorBlendEnableEXT cmdSetColorBlendEnableEXT = nullptr;
    PFN_vkCmdSetColorBlendEquationEXT cmdSetColorBlendEquationEXT = nullptr;
    PFN_vkCmdSetColorWriteMaskEXT cmdSetColorWriteMaskEXT = nullptr;
    uint32_t curTexFilter = 0u;
    uint32_t curAnisoIdx = 0u;
    bool exactZMode = false;
    // A persistent target image (ficha gs-hibrido-c passo 1), color or depth, and its store set.
    struct Slot
    {
        Img img;
        VkDescriptorSet set = VK_NULL_HANDLE;
        VkImageLayout curLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        bool made = false, ready = false, failed = false;
    };
    Slot colors[kTotalTargets], depths[kTotalZTargets];
    VkFramebuffer fbs[kTotalTargets][kTotalZTargets]{}; // made on the first batch of the pair
    Img atlas;
    VkSampler sampler = VK_NULL_HANDLE, linearAniso[5]{}; // linearAniso[0..4]: 1x, 2x, 4x, 8x, 16x
    VkSampler hdAniso[5]{};
    static constexpr uint32_t kHdArrayDim = 4096u;
    static constexpr uint32_t kHdMaxArrayDim = 8192u;
    static constexpr uint32_t kHdMaxIds = 65536u;
    static constexpr size_t kHdStageBytes = 32u * 1024u * 1024u;
    static constexpr size_t kHdStageMaxBytes = 136u * 1024u * 1024u;
    struct HdBuf
    {
        VkBuffer buf = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        void *mapped = nullptr;
        size_t size = 0u;
    };
    struct HdShelf
    {
        int32_t y = 0;
        int32_t h = 0;
        int32_t x = 0;
    };
    struct HdPool
    {
        Img img{};
        uint32_t dim = 0u;
        uint32_t layers = 0u;
        uint32_t mipLevels = 1u;
        uint32_t curLayer = 0u;
        int32_t nextShelfY = 0;
        std::vector<HdShelf> shelves;
        std::vector<VkImageLayout> layerLayouts;
        std::vector<std::vector<uint32_t>> layerIds;
        bool valid() const { return img.view != VK_NULL_HANDLE; }
    };
    Img hdDummy{};
    bool hdDummyReady = false;
    HdBuf hdMetaBuf{}, hdStage[2]{};
    uint32_t *hdMetaMapped = nullptr;
    uint32_t nextHdId = 1u;
    std::vector<uint32_t> freeHdIds;
    HdPool hdRgba{}, hdBc7{};
    uint32_t hdGen = 0u;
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
    std::map<uint64_t, VkPipeline> pipes;
    struct FastPipeEntry
    {
        int32_t key = INT32_MIN;
        uint32_t filter = UINT32_MAX;
        uint64_t pk = 0u;
        VkPipeline pipe = VK_NULL_HANDLE;
        bool hasDyn = false;
        VkBool32 depthTestEnable = VK_TRUE;
        VkBool32 depthWriteEnable = VK_FALSE;
        VkCompareOp depthCompareOp = VK_COMPARE_OP_ALWAYS;
        bool msk = false;
        VkBool32 blendEnable = VK_FALSE;
        VkColorBlendEquationEXT eq{VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD,
                                   VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD};
        VkColorComponentFlags colorMask = 0xFu;
    };
    FastPipeEntry fastPipeCache[64]{};
    std::thread prewarmThread;
    std::mutex prewarmMtx;
    std::atomic<bool> prewarmStop{false};
    std::atomic<bool> prewarmHasReady{false};
    std::atomic<bool> prewarmDone{false};
    VkPipelineCache prewarmCache = VK_NULL_HANDLE;
    std::vector<std::pair<uint64_t, VkPipeline>> prewarmPipes;
    struct SetEntry
    {
        Buffers buffers{};
        VkDescriptorSet set = VK_NULL_HANDLE;
        uint32_t anisoIdx = UINT32_MAX;
        uint32_t hdGen = UINT32_MAX;
    };
    // One set per frame slot (keyed by its sprite buffer); rewritten when a buffer or sampler changes, which happens
    // only while that slot records (its previous submission is done).
    std::vector<SetEntry> sets;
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
        std::vector<uint64_t> keys;
        keys.reserve(pipes.size());
        for (const auto &kv : pipes)
            if (kv.second != VK_NULL_HANDLE && static_cast<int32_t>(uint32_t(kv.first)) >= 0)
                keys.push_back(kv.first);
        PipeCacheHeader hdr{kPipeCacheMagic, kPipeCacheVersion, shaderCacheHash(extDynState1, extDynState3),
                            static_cast<uint32_t>(keys.size()), static_cast<uint32_t>(blobSize)};
        std::filesystem::path tmp = pipeCachePath;
        tmp += "." + std::to_string(currentPid()) + "." + std::to_string(reinterpret_cast<uintptr_t>(this)) + ".tmp";
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out)
            return;
        out.write(reinterpret_cast<const char *>(&hdr), sizeof(hdr));
        if (!keys.empty())
            out.write(reinterpret_cast<const char *>(keys.data()), static_cast<std::streamsize>(keys.size() * sizeof(uint64_t)));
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
            {
                std::filesystem::remove(tmp, ec);
                return;
            }
        }
        pipeCacheDirty = false;
    }

    ~RasterImpl() override
    {
        prewarmStop.store(true, std::memory_order_release);
        if (!dev)
        {
            if (prewarmThread.joinable())
                prewarmThread.join();
            return;
        }
        drainPrewarm(true);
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
        if (sampler)
            vkDestroySampler(dev, sampler, nullptr);
        for (VkSampler s : linearAniso)
            if (s)
                vkDestroySampler(dev, s, nullptr);
        for (VkSampler s : hdAniso)
            if (s)
                vkDestroySampler(dev, s, nullptr);
        destroyBuffer(hdMetaBuf);
        for (HdBuf &st : hdStage)
            destroyBuffer(st);
        hdMetaMapped = nullptr;
        std::vector<Img *> imgs{&atlas, &hdDummy, &hdRgba.img, &hdBc7.img};
        for (Slot &t : colors)
            imgs.push_back(&t.img);
        for (Slot &t : depths)
            imgs.push_back(&t.img);
        for (Img *i : imgs)
            destroyImage(*i);
    }

    void destroyImage(Img &i)
    {
        if (i.view)
            vkDestroyImageView(dev, i.view, nullptr);
        if (i.image)
            vkDestroyImage(dev, i.image, nullptr);
        if (i.memory)
            vkFreeMemory(dev, i.memory, nullptr);
        i = {};
    }

    bool imageEx(Img &out,
                 uint32_t w,
                 uint32_t h,
                 uint32_t mips,
                 uint32_t layers,
                 VkImageViewType viewType,
                 VkFormat fmt,
                 VkImageUsageFlags usage,
                 VkImageAspectFlags aspect)
    {
        destroyImage(out);
        VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ci.imageType = VK_IMAGE_TYPE_2D;
        ci.format = fmt;
        ci.extent = {w, h, 1};
        ci.mipLevels = mips;
        ci.arrayLayers = layers;
        ci.samples = VK_SAMPLE_COUNT_1_BIT;
        ci.tiling = VK_IMAGE_TILING_OPTIMAL;
        ci.usage = usage;
        ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        if (vkCreateImage(dev, &ci, nullptr, &out.image) != VK_SUCCESS)
        {
            destroyImage(out);
            return false;
        }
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
        {
            destroyImage(out);
            return false;
        }
        VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.image = out.image;
        vi.viewType = viewType;
        vi.format = fmt;
        vi.subresourceRange = {aspect, 0, mips, 0, layers};
        if (vkCreateImageView(dev, &vi, nullptr, &out.view) != VK_SUCCESS)
        {
            destroyImage(out);
            return false;
        }
        return true;
    }

    bool image(Img &out, uint32_t w, uint32_t h, VkFormat fmt, VkImageUsageFlags usage, VkImageAspectFlags aspect)
    {
        return imageEx(out, w, h, 1u, 1u, VK_IMAGE_VIEW_TYPE_2D, fmt, usage, aspect);
    }

    bool createBuffer(HdBuf &out, size_t bytes, VkBufferUsageFlags usage, VkMemoryPropertyFlags wantProps, bool mapIt)
    {
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bi.size = bytes;
        bi.usage = usage;
        bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateBuffer(dev, &bi, nullptr, &out.buf) != VK_SUCCESS)
            return false;
        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(dev, out.buf, &req);
        uint32_t type = UINT32_MAX;
        for (uint32_t i = 0; i < mem.memoryTypeCount && type == UINT32_MAX; ++i)
            if ((req.memoryTypeBits & (1u << i)) && (mem.memoryTypes[i].propertyFlags & wantProps) == wantProps)
                type = i;
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = type;
        if (type == UINT32_MAX || vkAllocateMemory(dev, &ai, nullptr, &out.mem) != VK_SUCCESS ||
            vkBindBufferMemory(dev, out.buf, out.mem, 0) != VK_SUCCESS)
        {
            destroyBuffer(out);
            return false;
        }
        out.size = bytes;
        if (mapIt && vkMapMemory(dev, out.mem, 0, bytes, 0, &out.mapped) != VK_SUCCESS)
        {
            destroyBuffer(out);
            return false;
        }
        return true;
    }

    void destroyBuffer(HdBuf &b)
    {
        if (b.mapped && b.mem)
            vkUnmapMemory(dev, b.mem);
        if (b.buf)
            vkDestroyBuffer(dev, b.buf, nullptr);
        if (b.mem)
            vkFreeMemory(dev, b.mem, nullptr);
        b = {};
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

    struct DynPipeState
    {
        bool load = false;
        bool isUi = false, uiAdd = false, uiSub = false, uiFade = false;
        uint32_t uiMode = 0u;
        bool msk = false, fail = false, single = false, useSingleMod = false, exactZ = false;
        int afail = 0, blend = 0;
        VkBool32 depthTestEnable = VK_TRUE;
        VkBool32 depthWriteEnable = VK_FALSE;
        VkCompareOp depthCompareOp = VK_COMPARE_OP_ALWAYS;
        VkBool32 blendEnable = VK_FALSE;
        VkColorBlendEquationEXT eq{VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD,
                                   VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD};
        VkColorComponentFlags colorMask = 0xFu;
    };

    DynPipeState computeDynPipeState(int key) const
    {
        DynPipeState s{};
        s.load = key < 0;
        s.isUi = !s.load && (key & kKeyUi) != 0;
        s.uiAdd = s.isUi && (key & kKeyUiAdd) != 0;
        s.uiSub = s.isUi && (key & kKeyUiSub) != 0;
        s.uiFade = s.isUi && (key & kKeyUiFade) != 0;
        s.uiMode = (s.uiAdd || s.uiSub) ? 2u : (s.isUi ? 1u : 0u);
        s.msk = !s.isUi && (key & kKeyMsk) != 0;
        s.fail = (key & kKeyFail) != 0;
        s.afail = (!s.load && s.fail) ? ((key >> 12) & 3) : 0;
        const VkColorComponentFlags rawColorMask = s.load ? VkColorComponentFlags(key == -1 ? 0xF : 0)
            : VkColorComponentFlags(s.afail == 2 ? 0 : ((key >> 2) & 0xF) & (s.afail == 3 ? 0x7 : 0xF));
        s.colorMask = s.isUi ? VkColorComponentFlags((rawColorMask & 7u) != 0u ? 0xFu : 0u) : rawColorMask;
        s.blend = s.load ? 0 : (key & 3);
        const bool noAlphaWrite = !s.load && (s.colorMask & 8) == 0;
        s.single = s.isUi || (!s.load && ((key & kKeySingle) != 0 || (s.blend == 1 && (noAlphaWrite || (skipBits() & 256u)))));
        s.useSingleMod = s.isUi || (!s.load && (s.blend != 1 || s.single));
        // gl_Position.w == 1.0 keeps hardware D32_SFLOAT depth linear and matching between two-pass AFAIL draws
        // while keeping Early-Z test active; opt into exactZ only when PS2X_GS_SCALE_CHECK or PS2X_GS_EXACT_Z asks.
        s.exactZ = !s.load && ((key >> 12) & 3) != 0 && exactZMode && !(skipBits() & 64u);
        if (s.load)
        {
            s.depthTestEnable = s.depthWriteEnable = key == -2 ? VK_TRUE : VK_FALSE;
            s.depthCompareOp = VK_COMPARE_OP_ALWAYS;
            return s;
        }
        const int ztst = (key >> 6) & 3;
        s.depthTestEnable = VK_TRUE;
        s.depthWriteEnable = ((key >> 8) & 1) && (s.afail == 0 || s.afail == 2) && (!s.msk || s.fail);
        s.depthCompareOp = ztst == 0 ? VK_COMPARE_OP_NEVER : ztst == 1 ? VK_COMPARE_OP_ALWAYS
                           : ztst == 2 ? VK_COMPARE_OP_GREATER_OR_EQUAL : VK_COMPARE_OP_GREATER;
        if (s.isUi)
        {
            if (s.uiFade && (s.uiAdd || s.uiSub))
            {
                s.blendEnable = VK_TRUE;
                s.eq = {VK_BLEND_FACTOR_DST_ALPHA, VK_BLEND_FACTOR_ONE,
                        s.uiSub ? VK_BLEND_OP_REVERSE_SUBTRACT : VK_BLEND_OP_ADD,
                        VK_BLEND_FACTOR_ZERO, VK_BLEND_FACTOR_ONE, VK_BLEND_OP_ADD};
            }
            else if (s.uiFade && s.blend != 0)
            {
                s.blendEnable = VK_TRUE;
                s.eq = {VK_BLEND_FACTOR_DST_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, VK_BLEND_OP_ADD,
                        VK_BLEND_FACTOR_ZERO, VK_BLEND_FACTOR_ONE, VK_BLEND_OP_ADD};
            }
            else if (s.uiAdd)
            {
                s.blendEnable = VK_TRUE;
                s.eq = {VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ONE, VK_BLEND_OP_ADD,
                        VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ONE, VK_BLEND_OP_ADD};
            }
            else if (s.uiSub)
            {
                s.blendEnable = VK_TRUE;
                s.eq = {VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ONE, VK_BLEND_OP_REVERSE_SUBTRACT,
                        VK_BLEND_FACTOR_ZERO, VK_BLEND_FACTOR_ONE, VK_BLEND_OP_ADD};
            }
            else if (s.blend != 0)
            {
                s.blendEnable = VK_TRUE;
                s.eq = {VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, VK_BLEND_OP_ADD,
                        VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, VK_BLEND_OP_ADD};
            }
        }
        else if (s.blend)
        {
            const bool integer = s.blend >= 2;
            s.blendEnable = VK_TRUE;
            s.eq.srcColorBlendFactor = integer ? VK_BLEND_FACTOR_ONE : s.single ? VK_BLEND_FACTOR_SRC_ALPHA : VK_BLEND_FACTOR_SRC1_COLOR;
            s.eq.dstColorBlendFactor = integer ? VK_BLEND_FACTOR_ONE : s.single ? VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA : VK_BLEND_FACTOR_ONE_MINUS_SRC1_COLOR;
            s.eq.colorBlendOp = s.blend == 3 ? VK_BLEND_OP_REVERSE_SUBTRACT : VK_BLEND_OP_ADD;
            s.eq.srcAlphaBlendFactor = s.single && s.blend == 1 ? VK_BLEND_FACTOR_CONSTANT_ALPHA : VK_BLEND_FACTOR_ONE;
            s.eq.dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
            s.eq.alphaBlendOp = VK_BLEND_OP_ADD;
        }
        return s;
    }

    uint64_t canonicalPipeKey(int key, uint32_t texFilter) const
    {
        if (key < 0)
            return static_cast<uint64_t>(static_cast<uint32_t>(key));
        const DynPipeState s = computeDynPipeState(key);
        const int specBits = (!s.isUi && (key & kKeyTex)) ? (key & (kKeyTexKindMask | kKeyPrimKindMask)) : 0;
        const uint32_t texKind = static_cast<uint32_t>((specBits & kKeyTexKindMask) >> kKeyTexKindShift);
        const uint32_t filterKey = ((key & kKeyTex) && texKind != 3u) ? (texFilter & 7u) : 0u;
        int ck = (key & ~(kKeyTexKindMask | kKeyPrimKindMask)) | specBits;
        if (extDynState1)
            ck &= ~((3 << 6) | (1 << 8));
        if (extDynState3 && !s.msk)
        {
            const int depthBits = extDynState1 ? 0 : (key & ((3 << 6) | (1 << 8)));
            if (s.isUi)
                ck = kKeyUi | depthBits | (s.uiMode == 2u ? kKeyUiAdd : 0) | (s.fail ? kKeyFail : 0) |
                     (key & ((1 << 9) | kKeyTex));
            else
            {
                const int outBits = (!s.useSingleMod) ? 1 : (s.single ? (1 | kKeySingle) : 0);
                const int afailBits = extDynState1 ? (s.exactZ ? (1 << 12) : 0) : (key & (3 << 12));
                ck = (0xFu << 2) | depthBits | outBits | afailBits | (s.fail ? kKeyFail : 0) |
                     (key & ((1 << 9) | kKeyTex)) | specBits;
            }
        }
        return static_cast<uint64_t>(static_cast<uint32_t>(ck)) | (static_cast<uint64_t>(filterKey) << 32u);
    }

    // key -1 / -2: the load pipelines, color only / Z only (planes into the image: no blend, depth ALWAYS written).
    VkPipeline graphics(int key, uint32_t filterKey = 0u, VkPipelineCache cache = VK_NULL_HANDLE)
    {
        const DynPipeState s = computeDynPipeState(key);
        VkPipelineShaderStageCreateInfo st[2]{};
        st[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT,
                 s.load ? loadVs : (s.exactZ ? vsExactZ : vs), "main"};
        st[1] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT,
                 s.load ? loadFs : s.exactZ ? (s.useSingleMod ? fsExactZSingle : fsExactZ) : (s.useSingleMod ? fsSingle : fs), "main"};
        const uint32_t texKind = (!s.load && !s.isUi && (key & kKeyTex))
                                     ? static_cast<uint32_t>((key & kKeyTexKindMask) >> kKeyTexKindShift)
                                     : 0u;
        const uint32_t primKind = (!s.load && !s.isUi && (key & kKeyTex))
                                      ? static_cast<uint32_t>((key & kKeyPrimKindMask) >> kKeyPrimKindShift)
                                      : 0u;
        const uint32_t sc[9] = {VkBool32((key >> 9) & 1), VkBool32((key >> 10) & 1), VkBool32(s.single),
                                VkBool32(s.fail && !s.msk), s.msk ? (s.fail ? 2u : 1u) : 0u, s.uiMode, filterKey & 7u,
                                texKind, primKind};
        const VkSpecializationMapEntry se[9] = {
            {0, 0, 4}, {1, 4, 4}, {2, 8, 4}, {3, 12, 4}, {4, 16, 4}, {5, 20, 4}, {6, 24, 4}, {7, 28, 4}, {8, 32, 4}};
        const VkSpecializationInfo si{9, se, sizeof(sc), sc};
        if (!s.load)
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
        ds.depthTestEnable = s.depthTestEnable;
        ds.depthWriteEnable = s.depthWriteEnable;
        ds.depthCompareOp = s.depthCompareOp;
        VkPipelineColorBlendAttachmentState cba{};
        cba.colorWriteMask = s.colorMask;
        cba.blendEnable = s.blendEnable;
        cba.srcColorBlendFactor = s.eq.srcColorBlendFactor;
        cba.dstColorBlendFactor = s.eq.dstColorBlendFactor;
        cba.colorBlendOp = s.eq.colorBlendOp;
        cba.srcAlphaBlendFactor = s.eq.srcAlphaBlendFactor;
        cba.dstAlphaBlendFactor = s.eq.dstAlphaBlendFactor;
        cba.alphaBlendOp = s.eq.alphaBlendOp;
        VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
        cb.attachmentCount = 1;
        cb.pAttachments = &cba;
        cb.logicOpEnable = VkBool32(!s.load && s.msk);
        cb.logicOp = s.fail ? VK_LOGIC_OP_OR : VK_LOGIC_OP_AND;
        cb.blendConstants[3] = 128.0f / 255.0f;
        VkDynamicState dyn[8] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        uint32_t dynCount = 2u;
        if (!s.load && extDynState1)
        {
            dyn[dynCount++] = VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE_EXT;
            dyn[dynCount++] = VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE_EXT;
            dyn[dynCount++] = VK_DYNAMIC_STATE_DEPTH_COMPARE_OP_EXT;
        }
        if (!s.load && !s.msk && extDynState3)
        {
            dyn[dynCount++] = VK_DYNAMIC_STATE_COLOR_BLEND_ENABLE_EXT;
            dyn[dynCount++] = VK_DYNAMIC_STATE_COLOR_BLEND_EQUATION_EXT;
            dyn[dynCount++] = VK_DYNAMIC_STATE_COLOR_WRITE_MASK_EXT;
        }
        VkPipelineDynamicStateCreateInfo dy{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
        dy.dynamicStateCount = dynCount;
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
        if (vkCreateGraphicsPipelines(dev, cache ? cache : pipeCache, 1, &pi, nullptr, &p) != VK_SUCCESS)
        {
            std::fprintf(stderr, "[gs:hw] pipeline for key 0x%x failed: its batches stay in the compute\n", unsigned(key));
            p = VK_NULL_HANDLE;
        }
        return p;
    }

    std::vector<uint64_t> defaultWarmKeys(uint32_t texFilter) const
    {
        std::vector<int32_t> rawKeys;
        for (int ztst : {1, 2})
        {
            const int uiBase = kKeyUi | (0xFu << 2) | (ztst << 6);
            for (int blend : {0, 1})
            {
                for (int ate : {0, 1})
                    rawKeys.push_back(uiBase | kKeyTex | blend | (ate << 9));
                rawKeys.push_back(uiBase | kKeyTex | blend | kKeyUiFade);
            }
            for (int ate : {0, 1})
            {
                rawKeys.push_back(uiBase | kKeyTex | 2 | kKeyUiAdd | (ate << 9));
                rawKeys.push_back(uiBase | kKeyTex | 3 | kKeyUiSub | (ate << 9));
            }
            if (ztst == 1)
            {
                for (int blend : {0, 1})
                    rawKeys.push_back(uiBase | kKeyTex | blend | (1 << 8));
                for (int ate : {0, 1})
                {
                    rawKeys.push_back(uiBase | (ate << 9));
                    rawKeys.push_back(uiBase | kKeyUiAdd | (ate << 9));
                }
                rawKeys.push_back(uiBase | 1);
                rawKeys.push_back(uiBase | 1 | kKeyUiFade);
                rawKeys.push_back(uiBase | 2 | kKeyUiAdd);
                rawKeys.push_back(uiBase | 2 | kKeyUiAdd | kKeyUiFade);
            }
        }
        const int sceneMask = 0xFu << 2;
        for (int ztst : {1, 2})
        {
            for (int zwrt : {0, 1})
            {
                if (ztst == 1 && zwrt == 1)
                {
                    for (int k : {0, 1, 1 | (1 << 9)})
                        rawKeys.push_back(sceneMask | (ztst << 6) | (zwrt << 8) | kKeyTex | k);
                    continue;
                }
                for (int blend : {0, 1, 2, 3})
                {
                    if (ztst == 2 && zwrt == 0 && blend == 0)
                        continue;
                    for (int ate : {0, 1})
                        rawKeys.push_back(sceneMask | (ztst << 6) | (zwrt << 8) | kKeyTex | blend | (ate << 9));
                }
            }
        }
        rawKeys.push_back(sceneMask | (2 << 6) | (1 << 8) | kKeyTex | 1 | kKeySingle);
        rawKeys.push_back(sceneMask | (2 << 6) | (1 << 8) | kKeyTex | 1 | (1 << 9) | kKeySingle);
        for (int afail : {1, 2, 3})
        {
            const int fBase = sceneMask | (2 << 6) | (1 << 8) | kKeyTex | (1 << 9) | (afail << 12);
            for (int failBit : {0, kKeyFail})
            {
                rawKeys.push_back(fBase | failBit);
                if (afail == 1)
                {
                    rawKeys.push_back(fBase | failBit | 1);
                    rawKeys.push_back(fBase | failBit | 1 | kKeySingle);
                }
            }
        }
        for (int blend : {0, 1, 3})
            rawKeys.push_back(sceneMask | (1 << 6) | blend);
        rawKeys.push_back(sceneMask | (1 << 6) | 1 | kKeySingle);
        // Prewarm only the hot canonical specialized scene pipelines; rarer combos compile lazily and cache on disk.
        const int triBase = sceneMask | (2 << 6) | (1 << 8) | kKeyTex;
        for (int tk : {1, 2, 4, 5, 6})
        {
            const int sp = (tk << kKeyTexKindShift) | (1 << kKeyPrimKindShift);
            for (int ate : {0, 1})
            {
                rawKeys.push_back(triBase | (ate << 9) | sp);
                rawKeys.push_back(triBase | 1 | (ate << 9) | sp);
                rawKeys.push_back(triBase | 1 | kKeySingle | (ate << 9) | sp);
            }
            rawKeys.push_back(triBase | (1 << 9) | (1 << 12) | 1 | kKeySingle | kKeyFail | sp);
        }
        const int sprBase = sceneMask | (1 << 6) | kKeyTex;
        for (int tk : {3, 4})
        {
            const int sp = (tk << kKeyTexKindShift) | (2 << kKeyPrimKindShift);
            rawKeys.push_back(sprBase | sp);
            rawKeys.push_back(sprBase | 1 | kKeySingle | sp);
            rawKeys.push_back(sprBase | 2 | sp);
        }

        std::vector<uint64_t> out;
        out.reserve(rawKeys.size());
        for (int32_t rk : rawKeys)
            out.push_back(canonicalPipeKey(rk, texFilter));
        std::sort(out.begin(), out.end());
        out.erase(std::unique(out.begin(), out.end()), out.end());
        return out;
    }

    void drainPrewarm(bool force = false)
    {
        if (!force && !prewarmHasReady.load(std::memory_order_acquire) &&
            !prewarmDone.load(std::memory_order_acquire))
            return;
        std::vector<std::pair<uint64_t, VkPipeline>> batch;
        if (force || prewarmDone.load(std::memory_order_acquire))
        {
            if (prewarmThread.joinable())
                prewarmThread.join();
            {
                std::lock_guard<std::mutex> lk(prewarmMtx);
                batch.swap(prewarmPipes);
                prewarmHasReady.store(false, std::memory_order_relaxed);
            }
        }
        else
        {
            std::lock_guard<std::mutex> lk(prewarmMtx);
            batch.swap(prewarmPipes);
            prewarmHasReady.store(false, std::memory_order_relaxed);
        }
        for (const auto &kv : batch)
        {
            if (kv.second == VK_NULL_HANDLE)
                continue;
            if (pipes.find(kv.first) == pipes.end())
            {
                pipes[kv.first] = kv.second;
                pipeCacheDirty = true;
            }
            else
                vkDestroyPipeline(dev, kv.second, nullptr);
        }
        if ((force || prewarmDone.load(std::memory_order_acquire)) && !prewarmThread.joinable())
        {
            if (prewarmCache)
            {
                if (pipeCache)
                    vkMergePipelineCaches(dev, pipeCache, 1, &prewarmCache);
                vkDestroyPipelineCache(dev, prewarmCache, nullptr);
                prewarmCache = VK_NULL_HANDLE;
                pipeCacheDirty = true;
            }
            prewarmDone.store(false, std::memory_order_relaxed);
            if (!force)
                savePipeCache();
        }
    }

    const FastPipeEntry *resolveFastPipe(int key)
    {
        const uint32_t h = static_cast<uint32_t>(key) * 2654435761u;
        FastPipeEntry &e = fastPipeCache[(h ^ (h >> 16u)) & 63u];
        if (e.key == key && e.filter == curTexFilter && e.pipe != VK_NULL_HANDLE)
            return &e;
        drainPrewarm(false);
        const DynPipeState ds = computeDynPipeState(key);
        const uint64_t pk = canonicalPipeKey(key, curTexFilter);
        VkPipeline p = VK_NULL_HANDLE;
        auto it = pipes.find(pk);
        if (it != pipes.end())
        {
            p = it->second;
        }
        else
        {
            p = graphics(static_cast<int32_t>(uint32_t(pk)), static_cast<uint32_t>(pk >> 32u));
            if (p)
                pipeCacheDirty = true;
            pipes[pk] = p;
        }
        if (p == VK_NULL_HANDLE)
            return nullptr;
        e.key = key;
        e.filter = curTexFilter;
        e.pk = pk;
        e.pipe = p;
        e.hasDyn = true;
        e.depthTestEnable = ds.depthTestEnable;
        e.depthWriteEnable = ds.depthWriteEnable;
        e.depthCompareOp = ds.depthCompareOp;
        e.msk = ds.msk;
        e.blendEnable = ds.blendEnable;
        e.eq = ds.eq;
        e.colorMask = ds.colorMask;
        return &e;
    }

    VkPipeline drawPipe(int key)
    {
        const FastPipeEntry *e = resolveFastPipe(key);
        return e ? e->pipe : VK_NULL_HANDLE;
    }

    void startPrewarm(uint32_t filter, std::vector<uint64_t> extraKeys, const std::vector<uint8_t> *initBlob = nullptr)
    {
        if (!dev || !pass || (skipBits() & 32u))
            return;
        if (prewarmThread.joinable())
        {
            prewarmStop.store(true, std::memory_order_release);
            drainPrewarm(true);
        }
        std::vector<uint64_t> warmTodo = std::move(extraKeys);
        for (uint64_t pk : defaultWarmKeys(filter))
            warmTodo.push_back(pk);
        for (const auto &kv : pipes)
        {
            const int32_t rk = static_cast<int32_t>(uint32_t(kv.first));
            if (rk >= 0)
                warmTodo.push_back(canonicalPipeKey(rk, filter));
        }
        std::sort(warmTodo.begin(), warmTodo.end());
        warmTodo.erase(std::unique(warmTodo.begin(), warmTodo.end()), warmTodo.end());
        warmTodo.erase(std::remove_if(warmTodo.begin(), warmTodo.end(), [&](uint64_t pk) {
                           const int32_t rk = static_cast<int32_t>(uint32_t(pk));
                           return rk < 0 || (!logicOp && (rk & kKeyMsk)) || pipes.find(pk) != pipes.end();
                       }),
                       warmTodo.end());
        if (warmTodo.empty())
            return;

        std::vector<uint8_t> liveBlob;
        const std::vector<uint8_t> *blobPtr = initBlob;
        if (!blobPtr && pipeCache)
        {
            size_t blobSize = 0;
            if (vkGetPipelineCacheData(dev, pipeCache, &blobSize, nullptr) == VK_SUCCESS && blobSize > 0 &&
                blobSize <= 64u * 1024u * 1024u)
            {
                liveBlob.resize(blobSize);
                if (vkGetPipelineCacheData(dev, pipeCache, &blobSize, liveBlob.data()) == VK_SUCCESS && blobSize > 0)
                {
                    liveBlob.resize(blobSize);
                    blobPtr = &liveBlob;
                }
                else
                    liveBlob.clear();
            }
        }

        VkPipelineCacheCreateInfo wci{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
        wci.initialDataSize = (blobPtr && !blobPtr->empty()) ? blobPtr->size() : 0u;
        wci.pInitialData = wci.initialDataSize ? blobPtr->data() : nullptr;
        bool createdWarm = (vkCreatePipelineCache(dev, &wci, nullptr, &prewarmCache) == VK_SUCCESS && prewarmCache);
        if (!createdWarm && wci.initialDataSize > 0u)
        {
            wci.initialDataSize = 0u;
            wci.pInitialData = nullptr;
            createdWarm = (vkCreatePipelineCache(dev, &wci, nullptr, &prewarmCache) == VK_SUCCESS && prewarmCache);
        }
        if (!createdWarm)
        {
            prewarmCache = VK_NULL_HANDLE;
            return;
        }
        prewarmStop.store(false, std::memory_order_relaxed);
        prewarmHasReady.store(false, std::memory_order_relaxed);
        prewarmDone.store(false, std::memory_order_relaxed);
        prewarmThread = std::thread([this, todo = std::move(warmTodo)]() {
#if defined(_WIN32)
            SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
#endif
            for (uint64_t pk : todo)
            {
                if (prewarmStop.load(std::memory_order_acquire))
                    break;
                const int32_t rk = static_cast<int32_t>(uint32_t(pk));
                const uint32_t fk = static_cast<uint32_t>(pk >> 32u);
                if (VkPipeline p = graphics(rk, fk, prewarmCache))
                {
                    std::lock_guard<std::mutex> lk(prewarmMtx);
                    prewarmPipes.emplace_back(pk, p);
                    prewarmHasReady.store(true, std::memory_order_release);
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
            prewarmDone.store(true, std::memory_order_release);
        });
    }

    bool init()
    {
        if (const char *e = std::getenv("PS2X_GS_EXACT_Z"); e && *e)
            exactZMode = (*e != '0');
        else if (const char *c = std::getenv("PS2X_GS_SCALE_CHECK"); c && *c == '1')
            exactZMode = true;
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
        for (uint32_t i = 0u; i < 5u; ++i)
        {
            smp.anisotropyEnable = VK_FALSE;
            smp.maxAnisotropy = 1.0f;
            if (i > 0u && anisoEnabled && hasDevProps && devProps.limits.maxSamplerAnisotropy >= 2.0f)
            {
                smp.anisotropyEnable = VK_TRUE;
                smp.maxAnisotropy = std::min(static_cast<float>(1u << i), devProps.limits.maxSamplerAnisotropy);
            }
            if (vkCreateSampler(dev, &smp, nullptr, &linearAniso[i]) != VK_SUCCESS)
                return false;
        }
        {
            VkSamplerCreateInfo hsmp = smp;
            hsmp.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
            hsmp.minLod = 0.0f;
            hsmp.maxLod = 16.0f;
            for (uint32_t i = 0u; i < 5u; ++i)
            {
                hsmp.anisotropyEnable = VK_FALSE;
                hsmp.maxAnisotropy = 1.0f;
                if (i > 0u && anisoEnabled && hasDevProps && devProps.limits.maxSamplerAnisotropy >= 2.0f)
                {
                    hsmp.anisotropyEnable = VK_TRUE;
                    hsmp.maxAnisotropy = std::min(static_cast<float>(1u << i), devProps.limits.maxSamplerAnisotropy);
                }
                if (vkCreateSampler(dev, &hsmp, nullptr, &hdAniso[i]) != VK_SUCCESS)
                    return false;
            }
        }
        if (!imageEx(hdDummy, 1u, 1u, 1u, 1u, VK_IMAGE_VIEW_TYPE_2D_ARRAY, VK_FORMAT_R8G8B8A8_UNORM,
                     VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_ASPECT_COLOR_BIT))
            return false;
        if (!createBuffer(hdMetaBuf, size_t{kHdMaxIds} * 16u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true))
            return false;
        hdMetaMapped = static_cast<uint32_t *>(hdMetaBuf.mapped);
        std::memset(hdMetaMapped, 0, hdMetaBuf.size);
        writeHdPoolDimsMeta();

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

        // Set 0: gs_hw.vert/.frag 0-5, 7, 8, 11-15; gs_hw_load/store 0, 1, 6, 9; gs_hw_texdecode 0-2, 7, 10.
        // Set 1: gs_hw_store's sampled target image (color or depth); also shared with gs_present's sets 1 and 2.
        VkDescriptorSetLayoutBinding bs[16];
        for (uint32_t i = 0; i < 15; ++i)
            bs[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_ALL, nullptr};
        bs[7].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        bs[11].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        bs[12].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        bs[13].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        bs[15] = {15, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, static_cast<uint32_t>(kTargets),
                  VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo dl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dl.bindingCount = 16;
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
        const VkDescriptorPoolSize ps[3] = {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 11 * 4},
                                            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 4},
                                            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, (3 + kTargets) * 4 + kTotalTargets + kTotalZTargets}};
        VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pi.maxSets = 4 + kTotalTargets + kTotalZTargets;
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
        std::vector<uint64_t> cachedKeys;
        std::vector<uint8_t> cachedBlob;
        if (!pipeCachePath.empty())
        {
            std::ifstream in(pipeCachePath, std::ios::binary);
            PipeCacheHeader hdr{};
            if (in && in.read(reinterpret_cast<char *>(&hdr), sizeof(hdr)) &&
                hdr.magic == kPipeCacheMagic && hdr.version == kPipeCacheVersion &&
                hdr.shaderHash == shaderCacheHash(extDynState1, extDynState3) && hdr.keyCount <= 4096u &&
                hdr.blobBytes > 0u && hdr.blobBytes <= 64u * 1024u * 1024u)
            {
                cachedKeys.resize(hdr.keyCount);
                cachedBlob.resize(hdr.blobBytes);
                if ((!hdr.keyCount || in.read(reinterpret_cast<char *>(cachedKeys.data()),
                                              static_cast<std::streamsize>(cachedKeys.size() * sizeof(uint64_t)))) &&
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
        // Pre-warm cached keys synchronously when driver blob matches; compile missing/cold keys incrementally in background.
        std::vector<uint64_t> warmTodo;
        if (!cachedBlob.empty())
        {
            for (uint64_t pk : cachedKeys)
            {
                const int32_t rk = static_cast<int32_t>(uint32_t(pk));
                const uint32_t fk = static_cast<uint32_t>(pk >> 32u);
                if (rk < 0 || (!logicOp && (rk & kKeyMsk)))
                    continue;
                const uint64_t canon = canonicalPipeKey(rk, fk);
                if (pipes.find(canon) == pipes.end())
                    pipes[canon] = graphics(static_cast<int32_t>(uint32_t(canon)), static_cast<uint32_t>(canon >> 32u));
                warmTodo.push_back(canonicalPipeKey(rk, curTexFilter));
            }
        }
        else
        {
            for (uint64_t pk : cachedKeys)
            {
                const int32_t rk = static_cast<int32_t>(uint32_t(pk));
                const uint32_t fk = static_cast<uint32_t>(pk >> 32u);
                if (rk >= 0)
                    warmTodo.push_back(canonicalPipeKey(rk, fk));
            }
        }
        startPrewarm(curTexFilter, std::move(warmTodo), &cachedBlob);
        if (std::getenv("PS2X_GS_STATS"))
            std::fprintf(stderr, "[gs:hw] dynamic state: eds1=%d eds3=%d\n", extDynState1 ? 1 : 0, extDynState3 ? 1 : 0);
        return true;
    }

    bool target(int i, bool z) override
    {
        if (i < 0 || i >= (z ? kTotalZTargets : kTotalTargets))
            return false;
        Slot &t = z ? depths[i] : colors[i];
        if (t.made)
            return true;
        if (t.failed) // shortcut: a slot that failed once stays unmade (no retry per batch)
            return false;
        const VkImageUsageFlags colorTransfer = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        const VkImageUsageFlags uiDepthTransfer = (i >= kUiDepthSlot) ? VK_IMAGE_USAGE_TRANSFER_DST_BIT : 0u;
        if (!(z ? image(t.img, W, H, VK_FORMAT_D32_SFLOAT,
                        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | uiDepthTransfer,
                        VK_IMAGE_ASPECT_DEPTH_BIT)
                : image(t.img, W, H, VK_FORMAT_R8G8B8A8_UNORM,
                        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | colorTransfer,
                        VK_IMAGE_ASPECT_COLOR_BIT)))
        {
            t.failed = true;
            return false;
        }
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = pool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &dslTarget;
        if (vkAllocateDescriptorSets(dev, &ai, &t.set) != VK_SUCCESS)
        {
            destroyImage(t.img);
            t.set = VK_NULL_HANDLE;
            t.failed = true;
            return false;
        }
        const VkDescriptorImageInfo ii{sampler, t.img.view,
                                       z ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkWriteDescriptorSet wr{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, t.set, 0, 0, 1,
                                VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER};
        wr.pImageInfo = &ii;
        vkUpdateDescriptorSets(dev, 1, &wr, 0, nullptr);
        // Its framebuffers now: record() must not fail after the backend counted a batch as drawn in the image.
        for (int j = 0; j < (z ? kTotalTargets : kTotalZTargets); ++j)
            if ((z ? colors[j] : depths[j]).made && !(z ? framebuffer(j, i) : framebuffer(i, j)))
            {
                for (int k = 0; k < j; ++k)
                {
                    VkFramebuffer &fb = z ? fbs[k][i] : fbs[i][k];
                    if (fb)
                    {
                        vkDestroyFramebuffer(dev, fb, nullptr);
                        fb = VK_NULL_HANDLE;
                    }
                }
                destroyImage(t.img);
                t.set = VK_NULL_HANDLE;
                t.failed = true;
                return false;
            }
        t.made = true;
        if (!z && i < kTargets)
            ++hdGen;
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

    void setTextureFilter(uint32_t filter, uint32_t anisotropy) override
    {
        const uint32_t nextFilter = filter <= 6u ? filter : 0u;
        const bool filterChanged = (nextFilter != curTexFilter);
        curTexFilter = nextFilter;
        curAnisoIdx = anisotropy >= 16u ? 4u
                      : anisotropy >= 8u ? 3u
                      : anisotropy >= 4u ? 2u
                      : anisotropy >= 2u ? 1u
                                         : 0u;
        if (filterChanged)
            startPrewarm(curTexFilter, {});
    }

    bool pipeline(int key) override { return (!(key & kKeyMsk) || logicOp) && drawPipe(key) != VK_NULL_HANDLE; }

    bool bcCompressionAvailable() const override { return bcEnabled; }

    uint32_t maxHdTextureDim() const override
    {
        const uint32_t devMax = hasDevProps ? devProps.limits.maxImageDimension2D : kHdArrayDim;
        return std::min(kHdMaxArrayDim, std::max(kHdArrayDim, devMax));
    }

    void writeHdPoolDimsMeta()
    {
        if (!hdMetaMapped)
            return;
        hdMetaMapped[0] = hdRgba.dim ? hdRgba.dim : kHdArrayDim;
        hdMetaMapped[1] = hdBc7.dim ? hdBc7.dim : kHdArrayDim;
        hdMetaMapped[2] = 0u;
        hdMetaMapped[3] = 0u;
    }

    bool allocHdPoolImg(HdPool &p, bool isBc7, uint32_t targetDim)
    {
        if (isBc7 && !bcEnabled)
            return false;
        const uint32_t dim = std::min(targetDim, maxHdTextureDim());
        const uint32_t mips = isBc7 ? 5u : 1u;
        const VkFormat fmt = isBc7 ? VK_FORMAT_BC7_UNORM_BLOCK : VK_FORMAT_R8G8B8A8_UNORM;
        // RGBA PNG UI packs share hdRgba with 4096px fonts; try up to 8 layers (fits targetLayer & 0x0F) and step down to 1 on tight VRAM.
        uint32_t layers = (dim > kHdArrayDim) ? (isBc7 ? 4u : 2u) : 8u;
        bool ok = false;
        for (;;)
        {
            if (imageEx(p.img, dim, dim, mips, layers, VK_IMAGE_VIEW_TYPE_2D_ARRAY, fmt,
                        VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_ASPECT_COLOR_BIT))
            {
                ok = true;
                break;
            }
            if (layers <= 1u)
                break;
            layers = std::max(1u, layers / 2u);
        }
        if (!ok)
            return false;
        p.dim = dim;
        p.layers = layers;
        p.mipLevels = mips;
        p.curLayer = 0u;
        p.nextShelfY = 0;
        p.shelves.clear();
        p.layerLayouts.assign(layers, VK_IMAGE_LAYOUT_UNDEFINED);
        p.layerIds.assign(layers, {});
        return true;
    }

    bool allocHdPool(HdPool &p, bool isBc7, uint32_t targetDim)
    {
        if (!allocHdPoolImg(p, isBc7, targetDim))
            return false;
        writeHdPoolDimsMeta();
        ++hdGen;
        return true;
    }

    bool ensureHdPool(bool isBc7, uint32_t minDim)
    {
        HdPool &p = isBc7 ? hdBc7 : hdRgba;
        if (p.valid())
            return p.dim >= minDim;
        const uint32_t wanted = (minDim > kHdArrayDim) ? kHdMaxArrayDim : kHdArrayDim;
        return allocHdPool(p, isBc7, wanted);
    }

    uint32_t allocHdId()
    {
        if (!freeHdIds.empty())
        {
            const uint32_t id = freeHdIds.back();
            freeHdIds.pop_back();
            return id;
        }
        return nextHdId < kHdMaxIds ? nextHdId++ : 0u;
    }

    void resetHdPoolState(HdPool &p)
    {
        p.curLayer = 0u;
        p.nextShelfY = 0;
        p.shelves.clear();
        for (auto &ids : p.layerIds)
            ids.clear();
    }

    void resetHdCache() override
    {
        resetHdPoolState(hdRgba);
        resetHdPoolState(hdBc7);
        freeHdIds.clear();
        nextHdId = 1u;
        if (hdMetaMapped)
        {
            std::memset(hdMetaMapped, 0, hdMetaBuf.size);
            writeHdPoolDimsMeta();
        }
    }

    uint32_t hdPoolLayerCount(bool isBc7) const override
    {
        const HdPool &p = isBc7 ? hdBc7 : hdRgba;
        return p.valid() ? p.layers : 0u;
    }

    uint32_t hdPoolCurLayer(bool isBc7) const override
    {
        const HdPool &p = isBc7 ? hdBc7 : hdRgba;
        return p.valid() ? p.curLayer : 0u;
    }

    uint32_t hdPoolNonEmptyMask(bool isBc7) const override
    {
        const HdPool &p = isBc7 ? hdBc7 : hdRgba;
        if (!p.valid())
            return 0u;
        uint32_t mask = 0u;
        for (uint32_t l = 0u; l < p.layers && l < 32u; ++l)
            if (!p.layerIds[l].empty())
                mask |= (1u << l);
        return mask;
    }

    // Caller must wait for GPU idle on prior frames (waitForInFlightUnlocked) before evicting or growing pools.
    bool evictHdLayer(bool isBc7, uint32_t targetLayer) override
    {
        HdPool &p = isBc7 ? hdBc7 : hdRgba;
        if (!p.valid() || p.layers == 0u || !hdMetaMapped || targetLayer >= p.layers)
            return false;
        for (uint32_t deadId : p.layerIds[targetLayer])
        {
            std::memset(hdMetaMapped + deadId * 4u, 0, 16u);
            freeHdIds.push_back(deadId);
        }
        p.layerIds[targetLayer].clear();
        p.curLayer = targetLayer;
        p.nextShelfY = 0;
        p.shelves.clear();
        return true;
    }

    bool evictNextHdLayer(bool isBc7, uint32_t &outEvictedLayer) override
    {
        HdPool &p = isBc7 ? hdBc7 : hdRgba;
        if (!p.valid() || p.layers == 0u)
            return false;
        const uint32_t target = (p.layers > 1u) ? ((p.curLayer + 1u) % p.layers) : 0u;
        outEvictedLayer = target;
        return evictHdLayer(isBc7, target);
    }

    bool growHdPoolTo8k(bool isBc7) override
    {
        HdPool &p = isBc7 ? hdBc7 : hdRgba;
        const uint32_t maxDim = maxHdTextureDim();
        if (maxDim <= kHdArrayDim)
            return false;
        if (p.valid() && p.dim >= maxDim)
            return true;
        // Allocate the 8K pool first so any OOM leaves the active 4K pool, hdMetaMapped, and VkImageView intact.
        HdPool next{};
        if (!allocHdPoolImg(next, isBc7, maxDim))
            return false;
        if (hdMetaMapped)
        {
            for (const auto &ids : p.layerIds)
            {
                for (uint32_t deadId : ids)
                {
                    std::memset(hdMetaMapped + deadId * 4u, 0, 16u);
                    freeHdIds.push_back(deadId);
                }
            }
        }
        destroyImage(p.img);
        p = std::move(next);
        writeHdPoolDimsMeta();
        ++hdGen;
        return true;
    }

    void uploadHdTextures(void *cmd,
                          uint32_t frameSlotIdx,
                          const HdUpload *uploads,
                          uint32_t count,
                          HdUploadBatchResult &outResult) override
    {
        outResult = {};
        if (!cmd || !uploads || count == 0u || !hdMetaMapped)
            return;
        outResult.statuses.assign(count, HdUploadStatus::Retry);

        const VkCommandBuffer cb = static_cast<VkCommandBuffer>(cmd);
        HdBuf &stage = hdStage[frameSlotIdx & 1u];
        if (!stage.buf && !createBuffer(stage, kHdStageBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true))
            return;

        struct QueuedCopy
        {
            bool isBc7;
            uint32_t layer;
            uint32_t mipCount;
            std::vector<VkBufferImageCopy> regions;
        };
        std::vector<QueuedCopy> copies;
        size_t stagePos = 0u;
        const uint32_t maxDim = maxHdTextureDim();

        auto alignUp = [](uint32_t v, uint32_t a) -> uint32_t { return (v + a - 1u) & ~(a - 1u); };

        for (uint32_t idx = 0u; idx < count; ++idx)
        {
            const HdUpload &u = uploads[idx];
            if (!u.data || u.dataBytes == 0u || u.hdW == 0u || u.hdH == 0u ||
                u.hdW > maxDim || u.hdH > maxDim || u.origW == 0u || u.origH == 0u ||
                (u.isBc7 && !bcEnabled))
            {
                outResult.statuses[idx] = HdUploadStatus::Failed;
                continue;
            }

            const uint32_t reqDim = std::max(u.hdW, u.hdH);
            HdPool &poolRef = u.isBc7 ? hdBc7 : hdRgba;
            if (!poolRef.valid())
            {
                if (!ensureHdPool(u.isBc7, reqDim))
                {
                    outResult.statuses[idx] = HdUploadStatus::Failed;
                    continue;
                }
            }
            else if (poolRef.dim < reqDim)
            {
                outResult.needsGrow8k = true;
                outResult.growBc7 = u.isBc7;
                break;
            }

            uint32_t usableMips = 1u;
            size_t totalUploadBytes = 0u;
            if (u.isBc7 && u.mips)
            {
                usableMips = 0u;
                const uint32_t mipCap = std::min(u.mipCount, poolRef.mipLevels);
                while (usableMips < mipCap)
                {
                    const uint32_t mw = u.mips[usableMips].width;
                    const uint32_t mh = u.mips[usableMips].height;
                    if (mw < 4u || mh < 4u || (mw % 4u) != 0u || (mh % 4u) != 0u)
                        break;
                    totalUploadBytes += u.mips[usableMips].size;
                    ++usableMips;
                }
            }
            else if (!u.isBc7)
            {
                totalUploadBytes = static_cast<size_t>(u.hdW) * u.hdH * 4u;
            }
            if (usableMips == 0u || totalUploadBytes == 0u || totalUploadBytes > u.dataBytes ||
                totalUploadBytes > kHdStageMaxBytes)
            {
                outResult.statuses[idx] = HdUploadStatus::Failed;
                continue;
            }

            size_t alignedStagePos = (stagePos + 15u) & ~size_t{15u};
            if (alignedStagePos + totalUploadBytes > stage.size)
            {
                if (!copies.empty())
                    break;
                // Only hit for a single oversized (>16 MiB) 4K+/8K texture: resize this staging slot while GPU idle.
                vkDeviceWaitIdle(dev);
                destroyBuffer(stage);
                if (!createBuffer(stage, totalUploadBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true))
                {
                    outResult.statuses[idx] = HdUploadStatus::Failed;
                    break;
                }
                alignedStagePos = 0u;
                stagePos = 0u;
            }

            // Keep 16 px guard band for large textures; small tiles (<= 128 px) rely on shader clamp to pack 4x denser.
            const uint32_t pad = (u.hdW <= 128u && u.hdH <= 128u) ? 0u : 16u;
            // BC7 VkBufferImageCopy imageOffset at every uploaded mip m (ax >> m, ay >> m) must be a multiple of 4.
            const uint32_t mipAlign = u.isBc7 ? (4u << (usableMips - 1u)) : 4u;
            const uint32_t allocW = (u.hdW + pad <= poolRef.dim) ? std::min(poolRef.dim, alignUp(u.hdW + pad, mipAlign))
                                                                 : poolRef.dim;
            const uint32_t allocH = (u.hdH + pad <= poolRef.dim) ? std::min(poolRef.dim, alignUp(u.hdH + pad, mipAlign))
                                                                 : poolRef.dim;

            int32_t ax = -1;
            int32_t ay = -1;
            size_t targetShelfIdx = SIZE_MAX;
            int32_t newShelfNextY = 0;
            uint32_t switchToLayer = poolRef.curLayer;
            bool needLayerSwitch = false;

            const int32_t maxShelfH = static_cast<int32_t>(std::max<uint32_t>(allocH * 2u, allocH + 32u));
            int32_t bestH = INT32_MAX;
            for (size_t si = 0u; si < poolRef.shelves.size(); ++si)
            {
                const HdShelf &s = poolRef.shelves[si];
                if (s.h < static_cast<int32_t>(allocH) || s.h > maxShelfH)
                    continue;
                if ((static_cast<uint32_t>(s.y) & (mipAlign - 1u)) != 0u)
                    continue;
                const int32_t candX = static_cast<int32_t>(alignUp(static_cast<uint32_t>(s.x), mipAlign));
                if (candX + static_cast<int32_t>(allocW) <= static_cast<int32_t>(poolRef.dim) && s.h < bestH)
                {
                    bestH = s.h;
                    targetShelfIdx = si;
                    ax = candX;
                    ay = s.y;
                }
            }

            if (targetShelfIdx == SIZE_MAX)
            {
                const int32_t alignedY = static_cast<int32_t>(alignUp(static_cast<uint32_t>(poolRef.nextShelfY), mipAlign));
                if (alignedY + static_cast<int32_t>(allocH) <= static_cast<int32_t>(poolRef.dim))
                {
                    ax = 0;
                    ay = alignedY;
                    newShelfNextY = alignedY + static_cast<int32_t>(allocH);
                }
                else
                {
                    uint32_t emptyLayer = UINT32_MAX;
                    for (uint32_t step = 1u; step < poolRef.layers; ++step)
                    {
                        const uint32_t cand = (poolRef.curLayer + step) % poolRef.layers;
                        if (poolRef.layerIds[cand].empty())
                        {
                            emptyLayer = cand;
                            break;
                        }
                    }
                    if (emptyLayer == UINT32_MAX)
                    {
                        outResult.needsEvict = true;
                        outResult.evictBc7 = u.isBc7;
                        break;
                    }
                    needLayerSwitch = true;
                    switchToLayer = emptyLayer;
                    ax = 0;
                    ay = 0;
                    newShelfNextY = static_cast<int32_t>(allocH);
                }
            }

            const uint32_t hdId = allocHdId();
            if (hdId == 0u)
            {
                outResult.needsEvict = true;
                outResult.evictBc7 = u.isBc7;
                break;
            }

            if (needLayerSwitch)
            {
                poolRef.curLayer = switchToLayer;
                poolRef.shelves.clear();
            }
            if (targetShelfIdx == SIZE_MAX)
            {
                targetShelfIdx = poolRef.shelves.size();
                poolRef.shelves.push_back(HdShelf{ay, static_cast<int32_t>(allocH), 0});
                poolRef.nextShelfY = newShelfNextY;
            }
            poolRef.shelves[targetShelfIdx].x = ax + static_cast<int32_t>(allocW);
            poolRef.layerIds[poolRef.curLayer].push_back(hdId);

            QueuedCopy qc{u.isBc7, poolRef.curLayer, usableMips, {}};
            size_t curStage = alignedStagePos;
            for (uint32_t m = 0u; m < usableMips; ++m)
            {
                const uint32_t mw = (u.isBc7 && u.mips) ? u.mips[m].width : u.hdW;
                const uint32_t mh = (u.isBc7 && u.mips) ? u.mips[m].height : u.hdH;
                const size_t srcOff = (u.isBc7 && u.mips) ? u.mips[m].offset : 0u;
                const size_t srcLen = (u.isBc7 && u.mips) ? u.mips[m].size : totalUploadBytes;
                std::memcpy(static_cast<uint8_t *>(stage.mapped) + curStage, u.data + srcOff, srcLen);

                VkBufferImageCopy r{};
                r.bufferOffset = static_cast<VkDeviceSize>(curStage);
                r.bufferRowLength = 0u;
                r.bufferImageHeight = 0u;
                r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, poolRef.curLayer, 1u};
                r.imageOffset = {ax >> m, ay >> m, 0};
                r.imageExtent = {std::max(1u, mw), std::max(1u, mh), 1u};
                qc.regions.push_back(r);
                curStage += srcLen;
            }
            stagePos = curStage;
            copies.push_back(std::move(qc));

            const bool hasCutout = (u.rawMinAlpha <= 12u) && (u.rawMaxAlpha > u.rawMinAlpha);
            const bool hasLinearBleed = hasCutout && u.hasLinearAlphaBleed;
            uint32_t *meta = hdMetaMapped + hdId * 4u;
            meta[0] = (static_cast<uint32_t>(ax) & 0xFFFFu) | ((static_cast<uint32_t>(ay) & 0xFFFFu) << 16u);
            meta[1] = (u.hdW & 0xFFFFu) | ((u.hdH & 0xFFFFu) << 16u);
            meta[2] = (u.origW & 0xFFFFu) | ((u.origH & 0xFFFFu) << 16u);
            meta[3] = (poolRef.curLayer & 0xFFu) |
                      ((u.isBc7 ? 1u : 0u) << 8u) |
                      ((u.alphaFull255 ? 1u : 0u) << 9u) |
                      ((hasCutout ? 1u : 0u) << 10u) |
                      ((hasLinearBleed ? 1u : 0u) << 11u) |
                      (((usableMips - 1u) & 0xFFu) << 16u) |
                      (static_cast<uint32_t>(u.rawMaxAlpha) << 24u);

            outResult.statuses[idx] = HdUploadStatus::Uploaded;
            outResult.uploaded.push_back(HdUploaded{u.key, hdId, poolRef.curLayer, u.isBc7, u.isWidescreen});
        }

        if (copies.empty())
            return;

        auto transitionLayers = [&](HdPool &p, VkImageLayout dstLayout,
                                    VkAccessFlags srcAccess, VkAccessFlags dstAccess,
                                    VkPipelineStageFlags srcStage, VkPipelineStageFlags dstStage) {
            if (!p.valid())
                return;
            std::vector<VkImageMemoryBarrier> bars;
            for (uint32_t l = 0u; l < p.layers; ++l)
            {
                if (p.layerLayouts[l] == dstLayout)
                    continue;
                VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
                b.oldLayout = p.layerLayouts[l];
                b.newLayout = dstLayout;
                b.srcAccessMask = (p.layerLayouts[l] == VK_IMAGE_LAYOUT_UNDEFINED) ? 0u : srcAccess;
                b.dstAccessMask = dstAccess;
                b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                b.image = p.img.image;
                b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, p.mipLevels, l, 1u};
                bars.push_back(b);
                p.layerLayouts[l] = dstLayout;
            }
            if (!bars.empty())
            {
                const VkPipelineStageFlags actualSrc =
                    (srcStage == VK_PIPELINE_STAGE_TRANSFER_BIT) ? VK_PIPELINE_STAGE_TRANSFER_BIT
                                                                 : (VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
                vkCmdPipelineBarrier(cb, actualSrc, dstStage, 0u, 0u, nullptr, 0u, nullptr,
                                     static_cast<uint32_t>(bars.size()), bars.data());
            }
        };

        transitionLayers(hdRgba, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_ACCESS_SHADER_READ_BIT,
                         VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
        transitionLayers(hdBc7, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_ACCESS_SHADER_READ_BIT,
                         VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);

        for (const QueuedCopy &qc : copies)
        {
            const HdPool &p = qc.isBc7 ? hdBc7 : hdRgba;
            vkCmdCopyBufferToImage(cb, stage.buf, p.img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                   static_cast<uint32_t>(qc.regions.size()), qc.regions.data());
        }

        transitionLayers(hdRgba, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT,
                         VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
        transitionLayers(hdBc7, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT,
                         VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
    }

    VkDescriptorSet setFor(const Buffers &b)
    {
        auto it = std::find_if(sets.begin(), sets.end(), [&](const auto &e) { return e.buffers.sprites == b.sprites; });
        if (it != sets.end() && it->anisoIdx == curAnisoIdx && it->hdGen == hdGen &&
            std::memcmp(&it->buffers, &b, sizeof(b)) == 0)
            return it->set;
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
            sets.push_back({b, s, UINT32_MAX, UINT32_MAX});
            it = sets.end() - 1;
        }
        it->buffers = b;
        it->anisoIdx = curAnisoIdx;
        it->hdGen = hdGen;
        const uint64_t bufs[11] = {b.vram, b.clut, b.staging, b.sprites, b.tris, b.entries, b.scaleTable, 0, b.slots,
                                   b.scalePool, b.decodes};
        VkDescriptorBufferInfo bi[12]{};
        VkWriteDescriptorSet wr[16]{};
        for (uint32_t i = 0; i < 11; ++i)
        {
            wr[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, it->set, i, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER};
            bi[i] = {reinterpret_cast<VkBuffer>(bufs[i]), 0, VK_WHOLE_SIZE};
            wr[i].pBufferInfo = &bi[i];
        }
        const VkDescriptorImageInfo atlasInfo{VK_NULL_HANDLE, atlas.view, VK_IMAGE_LAYOUT_GENERAL},
            atlasSmp{linearAniso[curAnisoIdx], atlas.view, VK_IMAGE_LAYOUT_GENERAL},
            hdRgbaInfo{hdAniso[curAnisoIdx], hdRgba.valid() ? hdRgba.img.view : hdDummy.view,
                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
            hdBc7Info{hdAniso[curAnisoIdx], hdBc7.valid() ? hdBc7.img.view : hdDummy.view,
                      VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo targetInfos[kTargets]{};
        for (int i = 0; i < kTargets; ++i)
            targetInfos[i] = {linearAniso[0], colors[i].made ? colors[i].img.view : atlas.view,
                              colors[i].made ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_GENERAL};
        wr[7].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        wr[7].pBufferInfo = nullptr;
        wr[7].pImageInfo = &atlasInfo;
        wr[11] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, it->set, 11, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER};
        wr[11].pImageInfo = &atlasSmp;
        wr[12] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, it->set, 12, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER};
        wr[12].pImageInfo = &hdRgbaInfo;
        wr[13] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, it->set, 13, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER};
        wr[13].pImageInfo = &hdBc7Info;
        bi[11] = {hdMetaBuf.buf, 0, VK_WHOLE_SIZE};
        wr[14] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, it->set, 14, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER};
        wr[14].pBufferInfo = &bi[11];
        wr[15] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, it->set, 15, 0, static_cast<uint32_t>(kTargets),
                  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER};
        wr[15].pImageInfo = targetInfos;
        vkUpdateDescriptorSets(dev, 16, wr, 0, nullptr);
        return it->set;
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
        else if (s.curLayout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL)
        {
            srcStage = VK_PIPELINE_STAGE_TRANSFER_BIT;
            ib.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        }
        else if (s.curLayout == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL)
        {
            srcStage = VK_PIPELINE_STAGE_TRANSFER_BIT;
            ib.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        }
        else if (s.curLayout != VK_IMAGE_LAYOUT_UNDEFINED)
        {
            srcStage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
            ib.srcAccessMask = 0;
        }
        VkPipelineStageFlags dstStage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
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
        else if (want == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL)
        {
            dstStage = VK_PIPELINE_STAGE_TRANSFER_BIT;
            ib.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        }
        else if (want == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL)
        {
            dstStage = VK_PIPELINE_STAGE_TRANSFER_BIT;
            ib.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        }
        else
        {
            dstStage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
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
        if (!hdDummyReady && hdDummy.image)
        {
            VkImageMemoryBarrier ib{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
            ib.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            ib.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            ib.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            ib.srcQueueFamilyIndex = ib.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            ib.image = hdDummy.image;
            ib.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                 VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &ib);
            hdDummyReady = true;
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
        if (!set || bt.slot < 0 || bt.slot >= kTotalTargets || !colors[bt.slot].made || zs >= kTotalZTargets || !depths[zs].made)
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
        if (bt.clearUi)
        {
            settle(cb);
            transitionSlot(cb, t, false, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
            transitionSlot(cb, depths[zs], true, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
            const VkClearColorValue clearZero{};
            const VkClearDepthStencilValue clearDepth{0.0f, 0u};
            const VkImageSubresourceRange colorRange{VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
            const VkImageSubresourceRange depthRange{VK_IMAGE_ASPECT_DEPTH_BIT, 0u, 1u, 0u, 1u};
            vkCmdClearColorImage(cb, t.img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &clearZero, 1u, &colorRange);
            vkCmdClearDepthStencilImage(cb, depths[zs].img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &clearDepth, 1u, &depthRange);
        }
        makeReady(cb, &t, &depths[zs]);
        for (int i = 0; i < kTargets; ++i)
            if ((bt.readTargetMask & (1u << i)) != 0u && i != bt.slot && colors[i].made)
                transitionSlot(cb, colors[i], false, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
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
            uint64_t boundPipeKey = UINT64_MAX;
            int lastRunKey = INT32_MIN;
            if (g_partHook)
                g_partHook(cb, kPartRuns);
            int32_t lastScX0 = INT32_MIN, lastScY0 = INT32_MIN;
            uint32_t lastScW = 0u, lastScH = 0u;
            bool hasLastDepthDyn = false, hasLastBlendDyn = false;
            VkBool32 lastDepthTest = VK_FALSE, lastDepthWrite = VK_FALSE;
            VkCompareOp lastDepthOp = VK_COMPARE_OP_MAX_ENUM;
            VkBool32 lastBlendEnable = VK_FALSE;
            VkColorBlendEquationEXT lastEq{};
            VkColorComponentFlags lastColorMask = 0xFFFFFFFFu;
            for (uint32_t i = 0; i < bt.runCount && !(skip & 4u); ++i)
            {
                const Run &q = runs[bt.firstRun + i];
                const int32_t x0 = std::max(q.x0, area[0]), y0 = std::max(q.y0, area[1]);
                const int32_t x1 = std::min(q.x1, area[2]), y1 = std::min(q.y1, area[3]);
                if (x1 <= x0 || y1 <= y0)
                    continue;
                const DrawPush dp{{2.0f / float(VW), 2.0f / float(VH)}, q.first, S};
                vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_ALL, 0, sizeof(dp), &dp);
                const uint32_t scW = uint32_t(x1 - x0), scH = uint32_t(y1 - y0);
                if (x0 != lastScX0 || y0 != lastScY0 || scW != lastScW || scH != lastScH)
                {
                    const VkRect2D sc{{x0, y0}, {scW, scH}};
                    vkCmdSetScissor(cb, 0, 1, &sc);
                    lastScX0 = x0;
                    lastScY0 = y0;
                    lastScW = scW;
                    lastScH = scH;
                }
                // A two-pass run (no two of its draws overlap: the backend splits the runs) draws the passing samples,
                // then the failing ones.
                for (const int k : {q.key, (((q.key >> 12) & 3) && !(skip & 128u)) || (q.key & kKeyMsk) ? q.key | kKeyFail : INT32_MIN})
                {
                    if (k == INT32_MIN)
                        continue;
                    if (k != lastRunKey)
                    {
                        const FastPipeEntry *fe = resolveFastPipe(k);
                        if (fe && fe->pk != boundPipeKey)
                        {
                            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, fe->pipe);
                            boundPipeKey = fe->pk;
                        }
                        if (!fe)
                        {
                            hasLastDepthDyn = false;
                            hasLastBlendDyn = false;
                        }
                        else if (extDynState1 || extDynState3)
                        {
                            if (extDynState1)
                            {
                                if (!hasLastDepthDyn || fe->depthTestEnable != lastDepthTest)
                                {
                                    cmdSetDepthTestEnableEXT(cb, fe->depthTestEnable);
                                    lastDepthTest = fe->depthTestEnable;
                                }
                                if (!hasLastDepthDyn || fe->depthWriteEnable != lastDepthWrite)
                                {
                                    cmdSetDepthWriteEnableEXT(cb, fe->depthWriteEnable);
                                    lastDepthWrite = fe->depthWriteEnable;
                                }
                                if (!hasLastDepthDyn || fe->depthCompareOp != lastDepthOp)
                                {
                                    cmdSetDepthCompareOpEXT(cb, fe->depthCompareOp);
                                    lastDepthOp = fe->depthCompareOp;
                                }
                                hasLastDepthDyn = true;
                            }
                            if (extDynState3)
                            {
                                if (fe->msk)
                                {
                                    // kKeyMsk pipelines omit VK_DYNAMIC_STATE_COLOR_BLEND_*, leaving dynamic
                                    // color-blend state undefined for subsequent non-msk pipelines.
                                    hasLastBlendDyn = false;
                                }
                                else
                                {
                                    if (!hasLastBlendDyn || fe->blendEnable != lastBlendEnable)
                                    {
                                        cmdSetColorBlendEnableEXT(cb, 0u, 1u, &fe->blendEnable);
                                        lastBlendEnable = fe->blendEnable;
                                    }
                                    if (!hasLastBlendDyn ||
                                        fe->eq.srcColorBlendFactor != lastEq.srcColorBlendFactor ||
                                        fe->eq.dstColorBlendFactor != lastEq.dstColorBlendFactor ||
                                        fe->eq.colorBlendOp != lastEq.colorBlendOp ||
                                        fe->eq.srcAlphaBlendFactor != lastEq.srcAlphaBlendFactor ||
                                        fe->eq.dstAlphaBlendFactor != lastEq.dstAlphaBlendFactor ||
                                        fe->eq.alphaBlendOp != lastEq.alphaBlendOp)
                                    {
                                        cmdSetColorBlendEquationEXT(cb, 0u, 1u, &fe->eq);
                                        lastEq = fe->eq;
                                    }
                                    if (!hasLastBlendDyn || fe->colorMask != lastColorMask)
                                    {
                                        cmdSetColorWriteMaskEXT(cb, 0u, 1u, &fe->colorMask);
                                        lastColorMask = fe->colorMask;
                                    }
                                    hasLastBlendDyn = true;
                                }
                            }
                        }
                        lastRunKey = k;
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
        return slot >= 0 && slot < kTotalTargets && colors[slot].ready ? static_cast<void *>(colors[slot].set) : nullptr;
    }
    void prepareColorRead(void *cmd, int slot) override
    {
        if (slot >= 0 && slot < kTotalTargets && colors[slot].ready)
            transitionSlot(static_cast<VkCommandBuffer>(cmd), colors[slot], false, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }
    bool colorReady(int slot) const override
    {
        return slot >= 0 && slot < kTotalTargets && colors[slot].ready;
    }
    void *depthSet(int zslot) override
    {
        return zslot >= 0 && zslot < kTotalZTargets && depths[zslot].ready ? static_cast<void *>(depths[zslot].set) : nullptr;
    }
    void prepareDepthRead(void *cmd, int zslot) override
    {
        if (zslot >= 0 && zslot < kTotalZTargets && depths[zslot].ready)
            transitionSlot(static_cast<VkCommandBuffer>(cmd), depths[zslot], true, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL);
    }
    bool depthReady(int zslot) const override
    {
        return zslot >= 0 && zslot < kTotalZTargets && depths[zslot].ready;
    }
    void copyColorToBuffer(void *cmd,
                           int slot,
                           uint64_t dstBuffer,
                           uint32_t srcX,
                           uint32_t srcY,
                           uint32_t width,
                           uint32_t height) override
    {
        if (slot < 0 || slot >= kTotalTargets || !colors[slot].made || !colors[slot].ready || !dstBuffer || width == 0u || height == 0u)
            return;
        const VkCommandBuffer cb = static_cast<VkCommandBuffer>(cmd);
        settle(cb);
        transitionSlot(cb, colors[slot], false, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        const uint32_t copyX = std::min(srcX, W > 0u ? W - 1u : 0u);
        const uint32_t copyY = std::min(srcY, H > 0u ? H - 1u : 0u);
        const uint32_t copyW = std::min(width, W - copyX);
        const uint32_t copyH = std::min(height, H - copyY);
        if (copyW == 0u || copyH == 0u)
            return;
        VkBufferImageCopy region{};
        region.bufferRowLength = width;
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
        region.imageOffset = {static_cast<int32_t>(copyX), static_cast<int32_t>(copyY), 0};
        region.imageExtent = {copyW, copyH, 1u};
        vkCmdCopyImageToBuffer(cb, colors[slot].img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               reinterpret_cast<VkBuffer>(dstBuffer), 1u, &region);
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0u, 1u, &mb, 0u, nullptr, 0u, nullptr);
    }

    bool copyColorToPresentImage(void *cmd,
                                 int slot,
                                 PresentImage &dst,
                                 uint32_t srcX,
                                 uint32_t srcY,
                                 uint32_t width,
                                 uint32_t height,
                                 std::vector<PresentImage> &retired) override
    {
        if (!cmd || slot < 0 || slot >= kTotalTargets || !colors[slot].made || !colors[slot].ready ||
            width == 0u || height == 0u || srcX >= W || srcY >= H || width > W - srcX || height > H - srcY)
            return false;

        if (!dst.image || width > dst.capW || height > dst.capH)
        {
            const uint32_t newW = std::max(width, dst.capW);
            const uint32_t newH = std::max(height, dst.capH);
            VkImage newImg = VK_NULL_HANDLE;
            VkDeviceMemory newMem = VK_NULL_HANDLE;
            VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
            ci.imageType = VK_IMAGE_TYPE_2D;
            ci.format = VK_FORMAT_R8G8B8A8_UNORM;
            ci.extent = {newW, newH, 1u};
            ci.mipLevels = 1u;
            ci.arrayLayers = 1u;
            ci.samples = VK_SAMPLE_COUNT_1_BIT;
            ci.tiling = VK_IMAGE_TILING_OPTIMAL;
            // Omit STORAGE_BIT so GPU color compression (DCC) remains active during copy and sampling.
            ci.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
            ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            if (vkCreateImage(dev, &ci, nullptr, &newImg) != VK_SUCCESS)
                return false;
            VkMemoryRequirements req{};
            vkGetImageMemoryRequirements(dev, newImg, &req);
            uint32_t type = UINT32_MAX;
            for (uint32_t i = 0u; i < mem.memoryTypeCount && type == UINT32_MAX; ++i)
                if ((req.memoryTypeBits & (1u << i)) &&
                    (mem.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
                    type = i;
            VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            ai.allocationSize = req.size;
            ai.memoryTypeIndex = type;
            VkImageView newView = VK_NULL_HANDLE;
            if (type == UINT32_MAX || vkAllocateMemory(dev, &ai, nullptr, &newMem) != VK_SUCCESS ||
                vkBindImageMemory(dev, newImg, newMem, 0u) != VK_SUCCESS)
            {
                if (newImg)
                    vkDestroyImage(dev, newImg, nullptr);
                if (newMem)
                    vkFreeMemory(dev, newMem, nullptr);
                return false;
            }
            VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
            vi.image = newImg;
            vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
            vi.format = VK_FORMAT_R8G8B8A8_UNORM;
            vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
            if (vkCreateImageView(dev, &vi, nullptr, &newView) != VK_SUCCESS)
            {
                vkDestroyImage(dev, newImg, nullptr);
                vkFreeMemory(dev, newMem, nullptr);
                return false;
            }
            if (dst.image)
                retired.push_back(dst);
            dst.image = reinterpret_cast<uint64_t>(newImg);
            dst.memory = reinterpret_cast<uint64_t>(newMem);
            dst.view = reinterpret_cast<uint64_t>(newView);
            dst.capW = newW;
            dst.capH = newH;
            dst.initialized = false;
        }

        const VkImage dstVkImg = reinterpret_cast<VkImage>(dst.image);
        const VkCommandBuffer cb = static_cast<VkCommandBuffer>(cmd);
        settle(cb);
        transitionSlot(cb, colors[slot], false, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);

        VkImageMemoryBarrier toDst{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        toDst.srcAccessMask = dst.initialized ? VK_ACCESS_TRANSFER_READ_BIT : 0u;
        toDst.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        toDst.oldLayout = dst.initialized ? VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED;
        toDst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        toDst.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        toDst.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        toDst.image = dstVkImg;
        toDst.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
        vkCmdPipelineBarrier(cb,
                             dst.initialized ? VK_PIPELINE_STAGE_TRANSFER_BIT : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0u, 0u, nullptr, 0u, nullptr, 1u, &toDst);

        VkImageCopy region{};
        region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
        region.srcOffset = {static_cast<int32_t>(srcX), static_cast<int32_t>(srcY), 0};
        region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
        region.dstOffset = {0, 0, 0};
        region.extent = {width, height, 1u};
        vkCmdCopyImage(cb, colors[slot].img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                       dstVkImg, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &region);

        VkImageMemoryBarrier toSrc{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        toSrc.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        toSrc.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        toSrc.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        toSrc.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        toSrc.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        toSrc.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        toSrc.image = dstVkImg;
        toSrc.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0u, 0u, nullptr, 0u, nullptr, 1u, &toSrc);
        dst.initialized = true;
        return true;
    }

    void copyColorTarget(void *cmd,
                         int srcSlot,
                         int dstSlot,
                         const CopyRect *rects,
                         uint32_t count) override
    {
        if (srcSlot < 0 || srcSlot >= kTargets || dstSlot < 0 || dstSlot >= kTargets || srcSlot == dstSlot ||
            !colors[srcSlot].made || !colors[dstSlot].made || !rects || count == 0u)
            return;
        const VkCommandBuffer cb = static_cast<VkCommandBuffer>(cmd);
        settle(cb);
        const bool dstAlreadyTransfer = (colors[dstSlot].curLayout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        transitionSlot(cb, colors[srcSlot], false, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        transitionSlot(cb, colors[dstSlot], false, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        if (dstAlreadyTransfer)
        {
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 0u, 1u, &mb, 0u, nullptr, 0u, nullptr);
        }
        VkImageCopy stackRegions[16];
        std::vector<VkImageCopy> heapRegions;
        VkImageCopy *regionData = stackRegions;
        if (count > 16u)
        {
            heapRegions.resize(count);
            regionData = heapRegions.data();
        }
        uint32_t regionCount = 0u;
        for (uint32_t i = 0u; i < count; ++i)
        {
            const int32_t sx = std::clamp<int32_t>(rects[i].sx * int32_t(S), 0, int32_t(W));
            const int32_t sy = std::clamp<int32_t>(rects[i].sy * int32_t(S), 0, int32_t(H));
            const int32_t dx = std::clamp<int32_t>(rects[i].dx * int32_t(S), 0, int32_t(W));
            const int32_t dy = std::clamp<int32_t>(rects[i].dy * int32_t(S), 0, int32_t(H));
            const int32_t cw = std::min({rects[i].w * int32_t(S), int32_t(W) - sx, int32_t(W) - dx});
            const int32_t ch = std::min({rects[i].h * int32_t(S), int32_t(H) - sy, int32_t(H) - dy});
            if (cw <= 0 || ch <= 0)
                continue;
            VkImageCopy r{};
            r.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
            r.srcOffset = {sx, sy, 0};
            r.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
            r.dstOffset = {dx, dy, 0};
            r.extent = {static_cast<uint32_t>(cw), static_cast<uint32_t>(ch), 1u};
            regionData[regionCount++] = r;
        }
        if (regionCount != 0u)
        {
            vkCmdCopyImage(cb, colors[srcSlot].img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           colors[dstSlot].img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                           regionCount, regionData);
            colors[dstSlot].ready = true;
        }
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

void destroyPresentImage(void *getInstanceProcAddr, void *instance, void *device, PresentImage &img)
{
    if (!img.image && !img.memory && !img.view)
    {
        img = {};
        return;
    }
    if (getInstanceProcAddr && instance && device)
    {
        const auto gipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(getInstanceProcAddr);
        const auto gdpa = reinterpret_cast<PFN_vkGetDeviceProcAddr>(gipa(static_cast<VkInstance>(instance), "vkGetDeviceProcAddr"));
        if (gdpa)
        {
            const VkDevice dev = static_cast<VkDevice>(device);
            if (img.view)
            {
                if (const auto destroyView = reinterpret_cast<PFN_vkDestroyImageView>(gdpa(dev, "vkDestroyImageView")))
                    destroyView(dev, reinterpret_cast<VkImageView>(img.view), nullptr);
            }
            if (img.image)
            {
                if (const auto destroyImg = reinterpret_cast<PFN_vkDestroyImage>(gdpa(dev, "vkDestroyImage")))
                    destroyImg(dev, reinterpret_cast<VkImage>(img.image), nullptr);
            }
            if (img.memory)
            {
                if (const auto freeMem = reinterpret_cast<PFN_vkFreeMemory>(gdpa(dev, "vkFreeMemory")))
                    freeMem(dev, reinterpret_cast<VkDeviceMemory>(img.memory), nullptr);
            }
        }
    }
    img = {};
}

DynamicStateSupport queryDynamicStateSupport(void *vkGetInstanceProcAddr, void *instance, void *physDev)
{
    DynamicStateSupport out{};
    if (!vkGetInstanceProcAddr || !instance || !physDev)
        return out;
    const auto gipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(vkGetInstanceProcAddr);
    const VkInstance inst = static_cast<VkInstance>(instance);
    const VkPhysicalDevice phys = static_cast<VkPhysicalDevice>(physDev);
    const auto enumExts =
        reinterpret_cast<PFN_vkEnumerateDeviceExtensionProperties>(gipa(inst, "vkEnumerateDeviceExtensionProperties"));
    const auto getFeats2 =
        reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(gipa(inst, "vkGetPhysicalDeviceFeatures2"));
    if (!enumExts || !getFeats2)
        return out;
    uint32_t extCount = 0u;
    if (enumExts(phys, nullptr, &extCount, nullptr) != VK_SUCCESS || extCount == 0u)
        return out;
    std::vector<VkExtensionProperties> exts(extCount);
    if (enumExts(phys, nullptr, &extCount, exts.data()) != VK_SUCCESS)
        return out;
    bool hasEds1 = false;
    bool hasEds3 = false;
    for (const VkExtensionProperties &ep : exts)
    {
        if (std::strcmp(ep.extensionName, VK_EXT_EXTENDED_DYNAMIC_STATE_EXTENSION_NAME) == 0)
            hasEds1 = true;
        else if (std::strcmp(ep.extensionName, VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME) == 0)
            hasEds3 = true;
    }
    if (!hasEds1 && !hasEds3)
        return out;
    VkPhysicalDeviceExtendedDynamicStateFeaturesEXT eds1Feat{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_FEATURES_EXT};
    VkPhysicalDeviceExtendedDynamicState3FeaturesEXT eds3Feat{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT};
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    void **tail = &f2.pNext;
    if (hasEds1)
    {
        *tail = &eds1Feat;
        tail = &eds1Feat.pNext;
    }
    if (hasEds3)
    {
        *tail = &eds3Feat;
        tail = &eds3Feat.pNext;
    }
    getFeats2(phys, &f2);
    out.eds1 = hasEds1 && eds1Feat.extendedDynamicState != VK_FALSE;
    out.eds3 = hasEds3 && eds3Feat.extendedDynamicState3ColorBlendEnable != VK_FALSE &&
               eds3Feat.extendedDynamicState3ColorBlendEquation != VK_FALSE &&
               eds3Feat.extendedDynamicState3ColorWriteMask != VK_FALSE;
    return out;
}

void buildDynamicStateFeatureChain(bool eds1, bool eds3, DynamicStateFeatureChain &out)
{
    out = {};
    static_assert(sizeof(VkPhysicalDeviceExtendedDynamicStateFeaturesEXT) +
                      sizeof(VkPhysicalDeviceExtendedDynamicState3FeaturesEXT) + 8u <=
                  sizeof(out.storage));
    size_t offset = 0u;
    void **tail = &out.pNext;
    if (eds1)
    {
        VkPhysicalDeviceExtendedDynamicStateFeaturesEXT f1{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_FEATURES_EXT};
        f1.extendedDynamicState = VK_TRUE;
        void *dst = out.storage + offset;
        std::memcpy(dst, &f1, sizeof(f1));
        *tail = dst;
        tail = &static_cast<VkPhysicalDeviceExtendedDynamicStateFeaturesEXT *>(dst)->pNext;
        offset = (offset + sizeof(f1) + 7u) & ~size_t(7u);
    }
    if (eds3)
    {
        VkPhysicalDeviceExtendedDynamicState3FeaturesEXT f3{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT};
        f3.extendedDynamicState3ColorBlendEnable = VK_TRUE;
        f3.extendedDynamicState3ColorBlendEquation = VK_TRUE;
        f3.extendedDynamicState3ColorWriteMask = VK_TRUE;
        void *dst = out.storage + offset;
        std::memcpy(dst, &f3, sizeof(f3));
        *tail = dst;
        tail = &static_cast<VkPhysicalDeviceExtendedDynamicState3FeaturesEXT *>(dst)->pNext;
        offset = (offset + sizeof(f3) + 7u) & ~size_t(7u);
    }
}

std::unique_ptr<Raster> Raster::Create(void *getInstanceProcAddr, void *instance, void *physicalDevice, void *device,
                                       uint32_t scale, uint32_t imageW1x, uint32_t imageH1x, std::string &why,
                                       bool anisoCapable, bool bcCapable, bool extDynState1, bool extDynState3,
                                       uint32_t texFilter, uint32_t anisotropy)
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
    if (extDynState1)
    {
        r->cmdSetDepthTestEnableEXT =
            reinterpret_cast<PFN_vkCmdSetDepthTestEnableEXT>(gdpa(r->dev, "vkCmdSetDepthTestEnableEXT"));
        r->cmdSetDepthWriteEnableEXT =
            reinterpret_cast<PFN_vkCmdSetDepthWriteEnableEXT>(gdpa(r->dev, "vkCmdSetDepthWriteEnableEXT"));
        r->cmdSetDepthCompareOpEXT =
            reinterpret_cast<PFN_vkCmdSetDepthCompareOpEXT>(gdpa(r->dev, "vkCmdSetDepthCompareOpEXT"));
        r->extDynState1 =
            (r->cmdSetDepthTestEnableEXT && r->cmdSetDepthWriteEnableEXT && r->cmdSetDepthCompareOpEXT);
    }
    if (extDynState3)
    {
        r->cmdSetColorBlendEnableEXT =
            reinterpret_cast<PFN_vkCmdSetColorBlendEnableEXT>(gdpa(r->dev, "vkCmdSetColorBlendEnableEXT"));
        r->cmdSetColorBlendEquationEXT =
            reinterpret_cast<PFN_vkCmdSetColorBlendEquationEXT>(gdpa(r->dev, "vkCmdSetColorBlendEquationEXT"));
        r->cmdSetColorWriteMaskEXT =
            reinterpret_cast<PFN_vkCmdSetColorWriteMaskEXT>(gdpa(r->dev, "vkCmdSetColorWriteMaskEXT"));
        r->extDynState3 =
            (r->cmdSetColorBlendEnableEXT && r->cmdSetColorBlendEquationEXT && r->cmdSetColorWriteMaskEXT);
    }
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
    r->anisoEnabled = anisoCapable;
    r->bcEnabled = bcCapable;
    r->setTextureFilter(texFilter, anisotropy);
    if (!r->init())
    {
        why = "could not create the raster's images, pipelines or sets";
        return nullptr;
    }
    return r;
}
} // namespace gshw
