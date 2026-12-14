#include "MiniTest.h"
#include "host/ps2_frame_graph.h"
#include "ps2_postprocess.h"
#include "ps2_user_config.h"
#include "runtime/gs/gs_backend.h"
#include "runtime/gs/gs_types.h"
#include "runtime/ps2_memory.h"

#include <vulkan/vulkan.h>

std::unique_ptr<GSRasterBackend> ps2testCreateVulkanBackend();

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <system_error>
#include <vector>

namespace
{
    namespace fs = std::filesystem;

    struct EnvVarGuard
    {
        std::string name;
        bool hadOld = false;
        std::string oldVal;

        EnvVarGuard(const char *n, const char *val) : name(n)
        {
            if (const char *cur = std::getenv(n))
            {
                hadOld = true;
                oldVal = cur;
            }
            set(val);
        }
        ~EnvVarGuard()
        {
            set(hadOld ? oldVal.c_str() : nullptr);
        }
        void set(const char *val)
        {
#ifdef _WIN32
            _putenv_s(name.c_str(), val ? val : "");
#else
            if (val)
                setenv(name.c_str(), val, 1);
            else
                unsetenv(name.c_str());
#endif
        }
    };

    struct TempFileGuard
    {
        fs::path path;
        explicit TempFileGuard(const char *tag, const char *ext)
        {
            const auto tick = std::chrono::steady_clock::now().time_since_epoch().count();
            path = fs::temp_directory_path() / ("ps2x_fg_" + std::string(tag) + "_" + std::to_string(tick) + ext);
        }
        ~TempFileGuard()
        {
            std::error_code ec;
            fs::remove(path, ec);
        }
    };

    struct PostStateGuard
    {
        int deint;
        int tm;
        bool fx;
        bool casOn;
        float casStr;
        bool crtOn;
        int lutPreset;
        std::string lutP;
        int hdrM;
        int hdrCon;
        float hdrConOv;
        int hdrLgt;
        float hdrLgtOv;
        bool hdrDyn;
        int hdrPaper;
        int hdrPeak;
        bool hdrAct;
        float hdrSdrW;
        float hdrDispP;
        int jAo;
        bool jFog;
        bool jContact;
        bool jSceneLight;
        int jDebug;

        PostStateGuard()
            : deint(ps2post::deinterlace.load()),
              tm(ps2post::tonemap.load()),
              fx(ps2post::fxaa.load()),
              casOn(ps2post::cas.load()),
              casStr(ps2post::casStrength.load()),
              crtOn(ps2post::crt.load()),
              lutPreset(ps2post::lut.load()),
              lutP(ps2post::lutPath()),
              hdrM(ps2post::hdrMode.load()),
              hdrCon(ps2post::hdrContrast.load()),
              hdrConOv(ps2post::hdrContrastOverride.load()),
              hdrLgt(ps2post::hdrLights.load()),
              hdrLgtOv(ps2post::hdrLightsOverride.load()),
              hdrDyn(ps2post::hdrDynamic.load()),
              hdrPaper(ps2post::hdrPaperNits.load()),
              hdrPeak(ps2post::hdrPeakNits.load()),
              hdrAct(ps2post::hdrActive.load()),
              hdrSdrW(ps2post::hdrSdrWhiteNits.load()),
              hdrDispP(ps2post::hdrDisplayPeakNits.load()),
              jAo(ps2post::ao.load()),
              jFog(ps2post::depthFog.load()),
              jContact(ps2post::contactShadows.load()),
              jSceneLight(ps2post::sceneLighting.load()),
              jDebug(ps2post::debugDepth.load())
        {
            ps2post::resetDefaults();
        }
        ~PostStateGuard()
        {
            ps2post::resetDefaults();
            ps2post::deinterlace.store(deint);
            ps2post::tonemap.store(tm);
            ps2post::fxaa.store(fx);
            ps2post::cas.store(casOn);
            ps2post::casStrength.store(casStr);
            ps2post::crt.store(crtOn);
            ps2post::lut.store(lutPreset);
            ps2post::setLutPath(lutP);
            ps2post::hdrMode.store(hdrM);
            ps2post::hdrContrast.store(hdrCon);
            ps2post::hdrContrastOverride.store(hdrConOv);
            ps2post::hdrLights.store(hdrLgt);
            ps2post::hdrLightsOverride.store(hdrLgtOv);
            ps2post::hdrDynamic.store(hdrDyn);
            ps2post::hdrPaperNits.store(hdrPaper);
            ps2post::hdrPeakNits.store(hdrPeak);
            ps2post::hdrActive.store(hdrAct);
            ps2post::hdrSdrWhiteNits.store(hdrSdrW);
            ps2post::hdrDisplayPeakNits.store(hdrDispP);
            ps2post::ao.store(jAo);
            ps2post::depthFog.store(jFog);
            ps2post::contactShadows.store(jContact);
            ps2post::sceneLighting.store(jSceneLight);
            ps2post::debugDepth.store(jDebug);
            ps2post::bumpLutGeneration();
        }
    };

    // Lightweight headless Vulkan test harness borrowing GSVulkanBackend's compute device.
    struct VkTestRunner
    {
        std::unique_ptr<GSRasterBackend> backend;
        std::vector<uint8_t> vram;
        const GSHostGpuContext *ctx = nullptr;
        VkPhysicalDevice phys = VK_NULL_HANDLE;
        VkDevice dev = VK_NULL_HANDLE;
        VkQueue queue = VK_NULL_HANDLE;

        PFN_vkGetPhysicalDeviceMemoryProperties vkGetMemProps = nullptr;
        PFN_vkCreateCommandPool vkCreateCmdPool = nullptr;
        PFN_vkDestroyCommandPool vkDestroyCmdPool = nullptr;
        PFN_vkAllocateCommandBuffers vkAllocCmds = nullptr;
        PFN_vkBeginCommandBuffer vkBeginCmd = nullptr;
        PFN_vkEndCommandBuffer vkEndCmd = nullptr;
        PFN_vkQueueSubmit vkSubmit = nullptr;
        PFN_vkCreateFence vkCreateFence = nullptr;
        PFN_vkDestroyFence vkDestroyFence = nullptr;
        PFN_vkWaitForFences vkWaitFences = nullptr;
        PFN_vkResetFences vkResetFences = nullptr;
        PFN_vkCreateImage vkCreateImage = nullptr;
        PFN_vkDestroyImage vkDestroyImage = nullptr;
        PFN_vkGetImageMemoryRequirements vkGetImgReq = nullptr;
        PFN_vkAllocateMemory vkAllocMem = nullptr;
        PFN_vkFreeMemory vkFreeMem = nullptr;
        PFN_vkBindImageMemory vkBindImgMem = nullptr;
        PFN_vkCreateImageView vkCreateImgView = nullptr;
        PFN_vkDestroyImageView vkDestroyImgView = nullptr;
        PFN_vkCreateBuffer vkCreateBuffer = nullptr;
        PFN_vkDestroyBuffer vkDestroyBuffer = nullptr;
        PFN_vkGetBufferMemoryRequirements vkGetBufReq = nullptr;
        PFN_vkBindBufferMemory vkBindBufMem = nullptr;
        PFN_vkMapMemory vkMapMem = nullptr;
        PFN_vkCmdPipelineBarrier vkBarrier = nullptr;
        PFN_vkCmdCopyBufferToImage vkCopyBufToImg = nullptr;
        PFN_vkCmdCopyImageToBuffer vkCopyImgToBuf = nullptr;

        VkCommandPool pool = VK_NULL_HANDLE;
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        VkFence fence = VK_NULL_HANDLE;
        ps2vk::FrameGraph fg;

        bool init()
        {
            backend = ps2testCreateVulkanBackend();
            if (!backend)
                return false;
            vram.assign(PS2_GS_VRAM_SIZE, 0u);
            backend->Initialize(vram.data(), static_cast<uint32_t>(vram.size()));
            ctx = backend->HostGpuContext();
            if (!ctx || !ctx->device || !ctx->instance || !ctx->getInstanceProcAddr)
                return false;

            auto gipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(ctx->getInstanceProcAddr);
            auto inst = static_cast<VkInstance>(ctx->instance);
            phys = static_cast<VkPhysicalDevice>(ctx->physicalDevice);
            dev = static_cast<VkDevice>(ctx->device);
            queue = static_cast<VkQueue>(ctx->queue);

            auto gdpa = reinterpret_cast<PFN_vkGetDeviceProcAddr>(gipa(inst, "vkGetDeviceProcAddr"));
            vkGetMemProps = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(
                gipa(inst, "vkGetPhysicalDeviceMemoryProperties"));
            if (!gdpa || !vkGetMemProps)
                return false;

#define LOAD_FN(member, sym)                                   \
    member = reinterpret_cast<PFN_##sym>(gdpa(dev, #sym));     \
    if (!member)                                               \
        return false;
            LOAD_FN(vkCreateCmdPool, vkCreateCommandPool);
            LOAD_FN(vkDestroyCmdPool, vkDestroyCommandPool);
            LOAD_FN(vkAllocCmds, vkAllocateCommandBuffers);
            LOAD_FN(vkBeginCmd, vkBeginCommandBuffer);
            LOAD_FN(vkEndCmd, vkEndCommandBuffer);
            LOAD_FN(vkSubmit, vkQueueSubmit);
            LOAD_FN(vkCreateFence, vkCreateFence);
            LOAD_FN(vkDestroyFence, vkDestroyFence);
            LOAD_FN(vkWaitFences, vkWaitForFences);
            LOAD_FN(vkResetFences, vkResetFences);
            LOAD_FN(vkCreateImage, vkCreateImage);
            LOAD_FN(vkDestroyImage, vkDestroyImage);
            LOAD_FN(vkGetImgReq, vkGetImageMemoryRequirements);
            LOAD_FN(vkAllocMem, vkAllocateMemory);
            LOAD_FN(vkFreeMem, vkFreeMemory);
            LOAD_FN(vkBindImgMem, vkBindImageMemory);
            LOAD_FN(vkCreateImgView, vkCreateImageView);
            LOAD_FN(vkDestroyImgView, vkDestroyImageView);
            LOAD_FN(vkCreateBuffer, vkCreateBuffer);
            LOAD_FN(vkDestroyBuffer, vkDestroyBuffer);
            LOAD_FN(vkGetBufReq, vkGetBufferMemoryRequirements);
            LOAD_FN(vkBindBufMem, vkBindBufferMemory);
            LOAD_FN(vkMapMem, vkMapMemory);
            LOAD_FN(vkBarrier, vkCmdPipelineBarrier);
            LOAD_FN(vkCopyBufToImg, vkCmdCopyBufferToImage);
            LOAD_FN(vkCopyImgToBuf, vkCmdCopyImageToBuffer);
#undef LOAD_FN

            VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
            pi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
            pi.queueFamilyIndex = ctx->queueFamily;
            VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
            VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
            if (vkCreateCmdPool(dev, &pi, nullptr, &pool) != VK_SUCCESS ||
                (ai.commandPool = pool, ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, ai.commandBufferCount = 1,
                 vkAllocCmds(dev, &ai, &cmd) != VK_SUCCESS) ||
                vkCreateFence(dev, &fi, nullptr, &fence) != VK_SUCCESS)
                return false;

            return fg.init(*ctx);
        }

        ~VkTestRunner()
        {
            fg.shutdown();
            if (dev)
            {
                if (fence)
                    vkDestroyFence(dev, fence, nullptr);
                if (pool)
                    vkDestroyCmdPool(dev, pool, nullptr);
            }
        }

        uint32_t findMem(uint32_t bits, VkMemoryPropertyFlags want)
        {
            VkPhysicalDeviceMemoryProperties props{};
            vkGetMemProps(phys, &props);
            for (uint32_t i = 0; i < props.memoryTypeCount; ++i)
                if ((bits & (1u << i)) && (props.memoryTypes[i].propertyFlags & want) == want)
                    return i;
            for (uint32_t i = 0; i < props.memoryTypeCount; ++i)
                if (bits & (1u << i))
                    return i;
            return UINT32_MAX;
        }

        bool runPass(uint32_t inW,
                     uint32_t inH,
                     uint32_t targetW,
                     uint32_t targetH,
                     const std::vector<uint8_t> &inputRgba,
                     FramePacket packet,
                     bool fresh,
                     std::vector<uint8_t> &outRgba,
                     uint32_t &outW,
                     uint32_t &outH,
                     bool &outProcessed,
                     const std::vector<uint8_t> *uiRgba = nullptr,
                     uint32_t uiW = 0u,
                     uint32_t uiH = 0u,
                     uint32_t backingW = 0u,
                     uint32_t backingH = 0u,
                     std::vector<float> *outHdrFloats = nullptr,
                     VkFormat *outFormat = nullptr,
                     const std::vector<float> *depthNorm = nullptr,
                     bool inputHasStorage = true)
        {
            const uint32_t imgW = std::max(inW, backingW);
            const uint32_t imgH = std::max(inH, backingH);
            const VkDeviceSize inBytes = VkDeviceSize(imgW) * imgH * 4u;
            const bool hasUi = uiRgba && uiW > 0u && uiH > 0u &&
                               uiRgba->size() >= size_t(uiW) * uiH * 4u;
            const VkDeviceSize uiBytes = hasUi ? VkDeviceSize(uiW) * uiH * 4u : 0u;
            const bool hasDepth = depthNorm && depthNorm->size() >= size_t(inW) * inH;
            const VkDeviceSize depthBytes = hasDepth ? VkDeviceSize(inW) * inH * sizeof(float) : 0u;
            const VkDeviceSize maxBytes = std::max(inBytes + uiBytes + depthBytes, VkDeviceSize(targetW) * targetH * 8u);

            VkBuffer stg = VK_NULL_HANDLE;
            VkDeviceMemory stgMem = VK_NULL_HANDLE;
            VkImage img = VK_NULL_HANDLE;
            VkDeviceMemory imgMem = VK_NULL_HANDLE;
            VkImageView view = VK_NULL_HANDLE;
            VkImage uiImg = VK_NULL_HANDLE;
            VkDeviceMemory uiMem = VK_NULL_HANDLE;
            VkImageView uiView = VK_NULL_HANDLE;
            VkImage depthImg = VK_NULL_HANDLE;
            VkDeviceMemory depthMem = VK_NULL_HANDLE;
            VkImageView depthView = VK_NULL_HANDLE;

            auto cleanup = [&]() {
                if (depthView) vkDestroyImgView(dev, depthView, nullptr);
                if (depthImg) vkDestroyImage(dev, depthImg, nullptr);
                if (depthMem) vkFreeMem(dev, depthMem, nullptr);
                if (uiView) vkDestroyImgView(dev, uiView, nullptr);
                if (uiImg) vkDestroyImage(dev, uiImg, nullptr);
                if (uiMem) vkFreeMem(dev, uiMem, nullptr);
                if (view) vkDestroyImgView(dev, view, nullptr);
                if (img) vkDestroyImage(dev, img, nullptr);
                if (imgMem) vkFreeMem(dev, imgMem, nullptr);
                if (stg) vkDestroyBuffer(dev, stg, nullptr);
                if (stgMem) vkFreeMem(dev, stgMem, nullptr);
            };

            VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
            bi.size = maxBytes;
            bi.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            if (vkCreateBuffer(dev, &bi, nullptr, &stg) != VK_SUCCESS)
            {
                cleanup();
                return false;
            }
            VkMemoryRequirements breq{};
            vkGetBufReq(dev, stg, &breq);
            VkMemoryAllocateInfo bai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            bai.allocationSize = breq.size;
            bai.memoryTypeIndex = findMem(breq.memoryTypeBits,
                                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
            void *mapped = nullptr;
            if (bai.memoryTypeIndex == UINT32_MAX || vkAllocMem(dev, &bai, nullptr, &stgMem) != VK_SUCCESS)
            {
                cleanup();
                return false;
            }
            vkBindBufMem(dev, stg, stgMem, 0);
            if (vkMapMem(dev, stgMem, 0, VK_WHOLE_SIZE, 0, &mapped) != VK_SUCCESS || !mapped)
            {
                cleanup();
                return false;
            }
            std::memcpy(mapped, inputRgba.data(), static_cast<size_t>(inBytes));
            if (hasUi)
                std::memcpy(static_cast<uint8_t *>(mapped) + inBytes, uiRgba->data(), static_cast<size_t>(uiBytes));
            if (hasDepth)
                std::memcpy(static_cast<uint8_t *>(mapped) + inBytes + uiBytes, depthNorm->data(), static_cast<size_t>(depthBytes));

            VkImageCreateInfo ii{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
            ii.imageType = VK_IMAGE_TYPE_2D;
            ii.format = VK_FORMAT_R8G8B8A8_UNORM;
            ii.extent = {imgW, imgH, 1};
            ii.mipLevels = 1;
            ii.arrayLayers = 1;
            ii.samples = VK_SAMPLE_COUNT_1_BIT;
            ii.tiling = VK_IMAGE_TILING_OPTIMAL;
            ii.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                       VK_IMAGE_USAGE_SAMPLED_BIT |
                       (inputHasStorage ? VK_IMAGE_USAGE_STORAGE_BIT : 0u);
            ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            if (vkCreateImage(dev, &ii, nullptr, &img) != VK_SUCCESS)
            {
                cleanup();
                return false;
            }
            VkMemoryRequirements ireq{};
            vkGetImgReq(dev, img, &ireq);
            VkMemoryAllocateInfo iai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            iai.allocationSize = ireq.size;
            iai.memoryTypeIndex = findMem(ireq.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            if (iai.memoryTypeIndex == UINT32_MAX || vkAllocMem(dev, &iai, nullptr, &imgMem) != VK_SUCCESS)
            {
                cleanup();
                return false;
            }
            vkBindImgMem(dev, img, imgMem, 0);
            VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
            vi.image = img;
            vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
            vi.format = VK_FORMAT_R8G8B8A8_UNORM;
            vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            if (vkCreateImgView(dev, &vi, nullptr, &view) != VK_SUCCESS)
            {
                cleanup();
                return false;
            }

            if (hasUi)
            {
                VkImageCreateInfo uii = ii;
                uii.extent = {uiW, uiH, 1};
                uii.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
                if (vkCreateImage(dev, &uii, nullptr, &uiImg) != VK_SUCCESS)
                {
                    cleanup();
                    return false;
                }
                VkMemoryRequirements ureq{};
                vkGetImgReq(dev, uiImg, &ureq);
                VkMemoryAllocateInfo uai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
                uai.allocationSize = ureq.size;
                uai.memoryTypeIndex = findMem(ureq.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                if (uai.memoryTypeIndex == UINT32_MAX || vkAllocMem(dev, &uai, nullptr, &uiMem) != VK_SUCCESS)
                {
                    cleanup();
                    return false;
                }
                vkBindImgMem(dev, uiImg, uiMem, 0);
                VkImageViewCreateInfo uvi = vi;
                uvi.image = uiImg;
                if (vkCreateImgView(dev, &uvi, nullptr, &uiView) != VK_SUCCESS)
                {
                    cleanup();
                    return false;
                }
                packet.ui.valid = true;
                packet.ui.width = uiW;
                packet.ui.height = uiH;
            }
            if (hasDepth)
            {
                VkImageCreateInfo di = ii;
                di.format = VK_FORMAT_R32_SFLOAT;
                di.extent = {inW, inH, 1};
                di.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
                if (vkCreateImage(dev, &di, nullptr, &depthImg) != VK_SUCCESS)
                {
                    cleanup();
                    return false;
                }
                VkMemoryRequirements dreq{};
                vkGetImgReq(dev, depthImg, &dreq);
                VkMemoryAllocateInfo dai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
                dai.allocationSize = dreq.size;
                dai.memoryTypeIndex = findMem(dreq.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                if (dai.memoryTypeIndex == UINT32_MAX || vkAllocMem(dev, &dai, nullptr, &depthMem) != VK_SUCCESS)
                {
                    cleanup();
                    return false;
                }
                vkBindImgMem(dev, depthImg, depthMem, 0);
                VkImageViewCreateInfo dvi = vi;
                dvi.image = depthImg;
                dvi.format = VK_FORMAT_R32_SFLOAT;
                if (vkCreateImgView(dev, &dvi, nullptr, &depthView) != VK_SUCCESS)
                {
                    cleanup();
                    return false;
                }
            }

            packet.color.width = inW;
            packet.color.height = inH;
            packet.color.rowPixels = inW;

            VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            cbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            vkBeginCmd(cmd, &cbi);

            VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
            b.srcAccessMask = 0;
            b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.image = img;
            b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            vkBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);

            VkBufferImageCopy reg{};
            reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            reg.imageExtent = {imgW, imgH, 1};
            vkCopyBufToImg(cmd, stg, img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &reg);

            b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            b.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            vkBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);

            if (hasUi)
            {
                VkImageMemoryBarrier ub = b;
                ub.image = uiImg;
                ub.srcAccessMask = 0;
                ub.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                ub.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                ub.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                vkBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &ub);

                VkBufferImageCopy ureg{};
                ureg.bufferOffset = inBytes;
                ureg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                ureg.imageExtent = {uiW, uiH, 1};
                vkCopyBufToImg(cmd, stg, uiImg, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &ureg);

                ub.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                ub.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                ub.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                ub.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                vkBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &ub);
            }
            if (hasDepth)
            {
                VkImageMemoryBarrier db = b;
                db.image = depthImg;
                db.srcAccessMask = 0;
                db.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                db.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                db.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                vkBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &db);

                VkBufferImageCopy dreg{};
                dreg.bufferOffset = inBytes + uiBytes;
                dreg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                dreg.imageExtent = {inW, inH, 1};
                vkCopyBufToImg(cmd, stg, depthImg, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &dreg);

                db.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                db.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                db.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                db.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                vkBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &db);
            }

            fg.notifyInputRecreated();
            const ps2vk::FrameGraphOutput fgOut = fg.execute(cmd, img, view, inW, inH, targetW, targetH, packet, fresh, uiView, depthView, inputHasStorage);
            outW = fgOut.width;
            outH = fgOut.height;
            outProcessed = fgOut.processed;
            if (outFormat)
                *outFormat = fgOut.format;

            reg.imageExtent = {fgOut.width, fgOut.height, 1};
            vkCopyImgToBuf(cmd, fgOut.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, stg, 1, &reg);

            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
            vkBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
            vkEndCmd(cmd);

            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            si.commandBufferCount = 1;
            si.pCommandBuffers = &cmd;
            vkResetFences(dev, 1, &fence);
            if (vkSubmit(queue, 1, &si, fence) != VK_SUCCESS ||
                vkWaitFences(dev, 1, &fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS)
            {
                cleanup();
                return false;
            }

            const size_t pxCount = static_cast<size_t>(outW) * outH;
            if (fgOut.format == VK_FORMAT_R16G16B16A16_SFLOAT)
            {
                if (outHdrFloats)
                {
                    outHdrFloats->resize(pxCount * 4u);
                    const auto *hp = static_cast<const uint16_t *>(mapped);
                    for (size_t i = 0u; i < pxCount * 4u; ++i)
                    {
                        const uint16_t h = hp[i];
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
                            bits = s | 0x7F800000u | (m << 13u);
                        else
                            bits = s | ((e + 112u) << 23u) | (m << 13u);
                        std::memcpy(&(*outHdrFloats)[i], &bits, sizeof(float));
                    }
                }
                outRgba.clear();
            }
            else
            {
                const size_t outBytes = pxCount * 4u;
                outRgba.resize(outBytes);
                std::memcpy(outRgba.data(), mapped, outBytes);
            }
            cleanup();
            return true;
        }
    };

    // Simulates gs_present.comp field pairing: each pair (2k, 2k+1) of 1x rows holds row (2k + parity) at scale S.
    std::vector<uint8_t> makeInterlacedFieldImage(uint32_t w1x,
                                                  uint32_t h1x,
                                                  uint32_t scale,
                                                  uint32_t parity,
                                                  const std::vector<uint8_t> &fullProgressiveRgba)
    {
        const uint32_t w = w1x * scale;
        const uint32_t h = h1x * scale;
        std::vector<uint8_t> out(static_cast<size_t>(w) * h * 4u, 0u);
        for (uint32_t y = 0u; y < h; ++y)
        {
            const uint32_t r1x = y / scale;
            const uint32_t subY = y % scale;
            const uint32_t srcR1x = std::min(h1x - 1u, (r1x & ~1u) + parity);
            const uint32_t srcY = srcR1x * scale + subY;
            std::memcpy(out.data() + static_cast<size_t>(y) * w * 4u,
                        fullProgressiveRgba.data() + static_cast<size_t>(srcY) * w * 4u,
                        static_cast<size_t>(w) * 4u);
        }
        return out;
    }

    double verticalCentroid(const std::vector<uint8_t> &rgba, uint32_t w, uint32_t h, uint32_t x)
    {
        double num = 0.0, den = 0.0;
        for (uint32_t y = 0u; y < h; ++y)
        {
            const double val = rgba[(static_cast<size_t>(y) * w + x) * 4u];
            num += static_cast<double>(y) * val;
            den += val;
        }
        return den > 0.0 ? num / den : -1.0;
    }
} // namespace

void register_ps2_framegraph_tests()
{
    MiniTest::Case("FrameGraph", [](TestCase &tc)
    {
        tc.Run("parseCubeLutString validates headers, domain, ordering, and rejects malformed files", [](TestCase &t)
        {
            ps2post::Lut3D lut;
            std::string err;
            const std::string validCube =
                "# Comment line\n"
                "TITLE \"Swap RB\"\n"
                "LUT_3D_SIZE 2\n"
                "DOMAIN_MIN 0.0 0.0 0.0\n"
                "DOMAIN_MAX 1.0 1.0 1.0\n"
                "0.0 0.0 0.0\n"
                "0.0 0.0 1.0\n" // R=1, G=0, B=0 -> mapped to B=1
                "0.0 1.0 0.0\n"
                "0.0 1.0 1.0\n"
                "1.0 0.0 0.0\n"
                "1.0 0.0 1.0\n"
                "1.0 1.0 0.0\n"
                "1.0 1.0 1.0\n";
            t.IsTrue(ps2post::parseCubeLutString(validCube, lut, err), "valid 2x2x2 .cube must parse: " + err);
            t.Equals(lut.size, 2u, "LUT size must be 2");
            // Entry (r=1, g=0, b=0) is at index 1*4.
            t.IsTrue(std::fabs(lut.rgba[4 + 2] - 1.0f) < 1e-5f && std::fabs(lut.rgba[4 + 0]) < 1e-5f,
                     "R-fastest entry ordering must be preserved");

            t.IsFalse(ps2post::parseCubeLutString("LUT_1D_SIZE 2\n0 0 0\n1 1 1\n", lut, err),
                      "1D LUT must be rejected");
            t.IsFalse(ps2post::parseCubeLutString("LUT_3D_SIZE 2\n0 0 0\n", lut, err),
                      "truncated .cube table must be rejected");
            t.IsFalse(ps2post::parseCubeLutString("LUT_3D_SIZE 1\n0 0 0\n", lut, err),
                      "size < 2 must be rejected");
            t.IsFalse(ps2post::parseCubeLutString("LUT_3D_SIZE 2\nDOMAIN_MIN 1 0 0\nDOMAIN_MAX 0 1 1\n"
                                                  "0 0 0\n1 0 0\n0 1 0\n1 1 0\n0 0 1\n1 0 1\n0 1 1\n1 1 1\n",
                                                  lut, err),
                      "inverted domain must be rejected");
        });

        tc.Run("postprocess config reads TOML and honors PS2X_* env overrides", [](TestCase &t)
        {
            PostStateGuard guard;
            TempFileGuard cfgFile("cfg", ".toml");
            {
                std::ofstream out(cfgFile.path, std::ios::binary);
                out << "[video]\n"
                    << "deinterlace = \"adaptive\"\n"
                    << "tonemap = \"reinhard\"\n"
                    << "fxaa = true\n"
                    << "cas = true\n"
                    << "cas_strength = 0.8\n"
                    << "crt = true\n"
                    << "lut = \"cool\"\n";
            }
            const std::string cfgStr = cfgFile.path.string();
            EnvVarGuard eCfg("PS2X_CONFIG", cfgStr.c_str());
            EnvVarGuard eDeint("PS2X_DEINTERLACE", "bob");
            EnvVarGuard eTm("PS2X_TONEMAP", "");
            EnvVarGuard eFxaa("PS2X_FXAA", "0");
            EnvVarGuard eCas("PS2X_CAS", "");
            EnvVarGuard eCasS("PS2X_CAS_STRENGTH", "0.35");
            EnvVarGuard eCrt("PS2X_CRT", "");
            EnvVarGuard eLut("PS2X_LUT", "");
            EnvVarGuard eLutP("PS2X_LUT_PATH", "");

            ps2post::loadFromUserConfig();
            t.Equals(ps2post::deinterlace.load(), static_cast<int>(ps2post::DeinterlaceMode::Bob),
                     "PS2X_DEINTERLACE env must override TOML");
            t.Equals(ps2post::tonemap.load(), static_cast<int>(ps2post::TonemapMode::Reinhard),
                     "video.tonemap must load from TOML");
            t.IsFalse(ps2post::fxaa.load(), "PS2X_FXAA=0 must override TOML true");
            t.IsTrue(ps2post::cas.load(), "video.cas must load from TOML");
            t.IsTrue(std::fabs(ps2post::casStrength.load() - 0.35f) < 1e-4f,
                     "PS2X_CAS_STRENGTH must override TOML");
            t.IsTrue(ps2post::crt.load(), "video.crt must load from TOML");
            t.Equals(ps2post::lut.load(), static_cast<int>(ps2post::LutPreset::Cool),
                     "video.lut must load from TOML");

            // Standalone PS2X_CAS_STRENGTH and PS2X_LUT_PATH must auto-enable CAS and Custom LUT.
            TempFileGuard emptyCfg("empty", ".toml");
            {
                std::ofstream out(emptyCfg.path, std::ios::binary);
                out << "[video]\n";
            }
            const std::string emptyStr = emptyCfg.path.string();
            TempFileGuard customCube("env_lut", ".cube");
            {
                std::ofstream f(customCube.path, std::ios::binary);
                f << "LUT_3D_SIZE 2\n0 0 0\n1 0 0\n0 1 0\n1 1 0\n0 0 1\n1 0 1\n0 1 1\n1 1 1\n";
            }
            const std::string cubeStr = customCube.path.string();
            EnvVarGuard eCfg2("PS2X_CONFIG", emptyStr.c_str());
            EnvVarGuard eDeint2("PS2X_DEINTERLACE", "");
            EnvVarGuard eCasS2("PS2X_CAS_STRENGTH", "0.75");
            EnvVarGuard eLut2("PS2X_LUT", "");
            EnvVarGuard eLutP2("PS2X_LUT_PATH", cubeStr.c_str());
            ps2post::loadFromUserConfig();
            t.IsTrue(ps2post::cas.load(), "standalone PS2X_CAS_STRENGTH must auto-enable CAS");
            t.Equals(ps2post::lut.load(), static_cast<int>(ps2post::LutPreset::Custom),
                     "standalone PS2X_LUT_PATH must auto-select Custom LUT");
            std::string lutErr;
            t.IsTrue(ps2post::resolveActiveLut(nullptr, lutErr),
                     "resolveActiveLut(nullptr) must validate active LUT without allocating output buffer");
        });

        tc.Run("FrameGraph Regra 1 bypass, pluggable passes, and GPU shaders", [](TestCase &t)
        {
            PostStateGuard guard;
            VkTestRunner vk;
            if (!vk.init())
                return;

            // 1. Regra 1: defaults (deinterlace=auto, all PP off) on progressive frame -> zero passes, zero cost.
            FramePacket progPkt{};
            progPkt.nativeWidth = 32u;
            progPkt.nativeHeight = 32u;
            progPkt.scale = 1u;
            progPkt.fieldMode = false;
            t.Equals(vk.fg.activePassNames(progPkt).size(), size_t(0),
                     "defaults must leave all frame graph passes off in progressive mode");

            std::vector<uint8_t> solid(32u * 32u * 4u, 0x7Au);
            std::vector<uint8_t> out;
            uint32_t outW = 0u, outH = 0u;
            bool processed = true;
            t.IsTrue(vk.runPass(32u, 32u, 64u, 64u, solid, progPkt, true, out, outW, outH, processed),
                     "bypass runPass must succeed");
            t.IsFalse(processed, "Regra 1 bypass must report processed=false");
            t.IsTrue(out == solid, "Regra 1 bypass must preserve exact input bytes");

            // Even in field mode, deinterlace=off must bypass completely.
            FramePacket fieldPkt = progPkt;
            fieldPkt.smode2 = 1ull;
            fieldPkt.fieldMode = true;
            ps2post::deinterlace = static_cast<int>(ps2post::DeinterlaceMode::Off);
            t.Equals(vk.fg.activePassNames(fieldPkt).size(), size_t(0),
                     "deinterlace=off must stay inactive in field mode");
            t.IsTrue(vk.runPass(32u, 32u, 64u, 64u, solid, fieldPkt, true, out, outW, outH, processed) && !processed,
                     "deinterlace=off must report processed=false");

            // 2. Pluggable pass ordering.
            ps2post::deinterlace = static_cast<int>(ps2post::DeinterlaceMode::Auto);
            ps2post::tonemap = static_cast<int>(ps2post::TonemapMode::Aces);
            ps2post::fxaa = true;
            ps2post::cas = true;
            ps2post::crt = true;
            ps2post::lut = static_cast<int>(ps2post::LutPreset::Warm);
            vk.fg.registerPass(ps2vk::FramePass{"custom_hook", false, [](const FramePacket &) { return true; }, nullptr, nullptr},
                               "color_grade");
            const auto names = vk.fg.activePassNames(fieldPkt);
            const std::vector<std::string> expected{"deinterlace", "tonemap", "fxaa", "cas", "crt", "custom_hook", "color_grade"};
            t.Equals(names == expected, true, "activePassNames must preserve modular frame graph order");

            fieldPkt.ui.valid = true;
            fieldPkt.ui.width = 32u;
            fieldPkt.ui.height = 32u;
            const auto namesWithUi = vk.fg.activePassNames(fieldPkt);
            const std::vector<std::string> expectedUi{"deinterlace", "tonemap", "fxaa", "cas", "crt", "custom_hook", "color_grade", "ui_compose"};
            t.Equals(namesWithUi == expectedUi, true, "ui_compose must run after color_grade when packet.ui is valid");
        });

        tc.Run("Deinterlacing Bob (half-pixel compensated) aligns even/odd fields at 1x and 2x", [](TestCase &t)
        {
            PostStateGuard guard;
            VkTestRunner vk;
            if (!vk.init())
                return;

            // Check centered smooth vertical pulse (odd fractional center 7.3*scale) and linear ramp f(y)=y at 1x and 2x.
            for (uint32_t scale : {1u, 2u})
            {
                const uint32_t nw = 16u, nh = 16u;
                const uint32_t w = nw * scale, h = nh * scale;
                const double centerY = 7.3 * static_cast<double>(scale);
                const double sigma = 2.0 * static_cast<double>(scale);
                std::vector<uint8_t> prog(static_cast<size_t>(w) * h * 4u, 0u);
                for (uint32_t y = 0u; y < h; ++y)
                {
                    const double d = (static_cast<double>(y) - centerY) / sigma;
                    const uint8_t v = static_cast<uint8_t>(std::lround(240.0 * std::exp(-d * d)));
                    for (uint32_t x = 0u; x < w; ++x)
                    {
                        const size_t idx = (static_cast<size_t>(y) * w + x) * 4u;
                        prog[idx + 0] = prog[idx + 1] = prog[idx + 2] = v;
                        prog[idx + 3] = 255u;
                    }
                }

                const auto evenIn = makeInterlacedFieldImage(nw, nh, scale, 0u, prog);
                const auto oddIn = makeInterlacedFieldImage(nw, nh, scale, 1u, prog);

                // Movie flag disables deinterlacing even when Auto/Bob is active.
                ps2post::deinterlace = static_cast<int>(ps2post::DeinterlaceMode::Auto);
                FramePacket pkt{};
                pkt.nativeWidth = nw;
                pkt.nativeHeight = nh;
                pkt.scale = scale;
                pkt.smode2 = 1ull;
                pkt.fieldMode = true;

                std::vector<uint8_t> evenOut, oddOut, movieOut;
                uint32_t ow = 0u, oh = 0u;
                bool proc = false;

                pkt.oddField = false;
                t.IsTrue(vk.runPass(w, h, w, h, evenIn, pkt, true, evenOut, ow, oh, proc) && proc,
                         "Auto deinterlace must run in field mode");
                pkt.oddField = true;
                t.IsTrue(vk.runPass(w, h, w, h, oddIn, pkt, true, oddOut, ow, oh, proc) && proc,
                         "Auto deinterlace must run on odd field");

                const double cEven = verticalCentroid(evenOut, w, h, w / 2u);
                const double cOdd = verticalCentroid(oddOut, w, h, w / 2u);
                t.IsTrue(std::fabs(cEven - cOdd) < 0.05,
                         "Half-pixel compensated Bob must align even and odd fields on odd-row edge (" +
                             std::to_string(cEven) + " vs " + std::to_string(cOdd) + ", scale=" + std::to_string(scale) + ")");

                // Linear vertical ramp check: Bob must preserve exact interior positions without 0.5-field shift or blur.
                const uint8_t step = static_cast<uint8_t>(scale == 1u ? 16u : 6u);
                std::vector<uint8_t> ramp(static_cast<size_t>(w) * h * 4u, 255u);
                for (uint32_t y = 0u; y < h; ++y)
                {
                    const uint8_t val = static_cast<uint8_t>(y * step);
                    for (uint32_t x = 0u; x < w; ++x)
                    {
                        const size_t idx = (static_cast<size_t>(y) * w + x) * 4u;
                        ramp[idx + 0] = ramp[idx + 1] = ramp[idx + 2] = val;
                    }
                }
                const auto rampEvenIn = makeInterlacedFieldImage(nw, nh, scale, 0u, ramp);
                const auto rampOddIn = makeInterlacedFieldImage(nw, nh, scale, 1u, ramp);
                pkt.oddField = false;
                t.IsTrue(vk.runPass(w, h, w, h, rampEvenIn, pkt, true, evenOut, ow, oh, proc) && proc,
                         "Bob even ramp runPass must succeed");
                pkt.oddField = true;
                t.IsTrue(vk.runPass(w, h, w, h, rampOddIn, pkt, true, oddOut, ow, oh, proc) && proc,
                         "Bob odd ramp runPass must succeed");
                for (uint32_t y = scale; y < h - 2u * scale; ++y)
                {
                    const uint8_t ref = static_cast<uint8_t>(y * step);
                    const uint8_t ev = evenOut[(static_cast<size_t>(y) * w + w / 2u) * 4u];
                    const uint8_t od = oddOut[(static_cast<size_t>(y) * w + w / 2u) * 4u];
                    t.IsTrue(std::abs(int(ev) - int(ref)) <= 1 && std::abs(int(od) - int(ref)) <= 1,
                             "Bob must preserve linear vertical ramp across both fields at scale=" + std::to_string(scale));
                }

                pkt.movie = true;
                t.IsTrue(vk.runPass(w, h, w, h, oddIn, pkt, true, movieOut, ow, oh, proc) && !proc,
                         "Deinterlace must not run on MPEG movie frames");
            }
        });

        tc.Run("Deinterlacing Adaptive weaves static 1px lines and bobs moving regions", [](TestCase &t)
        {
            PostStateGuard guard;
            VkTestRunner vk;
            if (!vk.init())
                return;

            ps2post::deinterlace = static_cast<int>(ps2post::DeinterlaceMode::Adaptive);
            const uint32_t nw = 32u, nh = 16u;

            for (uint32_t scale : {1u, 2u})
            {
                const uint32_t w = nw * scale, h = nh * scale;
                auto makeFull = [&](int barY, uint8_t oddVal) {
                    std::vector<uint8_t> img(static_cast<size_t>(w) * h * 4u, 255u);
                    for (uint32_t y = 0u; y < h; ++y)
                    {
                        const uint32_t r1x = y / scale;
                        for (uint32_t x = 0u; x < w; ++x)
                        {
                            uint8_t v = 0u;
                            if (x < 16u * scale)
                                v = (r1x & 1u) == 0u ? 240u : oddVal;
                            else
                                v = (static_cast<int>(r1x) >= barY && static_cast<int>(r1x) < barY + 4) ? 255u : 0u;
                            const size_t idx = (static_cast<size_t>(y) * w + x) * 4u;
                            img[idx + 0] = img[idx + 1] = img[idx + 2] = v;
                            img[idx + 3] = 255u;
                        }
                    }
                    return img;
                };

                FramePacket pkt{};
                pkt.nativeWidth = nw;
                pkt.nativeHeight = nh;
                pkt.scale = scale;
                pkt.smode2 = 1ull;
                pkt.fieldMode = true;

                std::vector<uint8_t> out;
                uint32_t ow = 0u, oh = 0u;
                bool proc = false;
                const int barYs[4] = {2, 6, 10, 4};
                for (int f = 0; f < 4; ++f)
                {
                    const uint32_t parity = static_cast<uint32_t>(f & 1);
                    pkt.oddField = parity != 0u;
                    pkt.vsyncTick = static_cast<uint64_t>(f + 1);
                    const auto in = makeInterlacedFieldImage(nw, nh, scale, parity, makeFull(barYs[f], 20u));
                    t.IsTrue(vk.runPass(w, h, w, h, in, pkt, true, out, ow, oh, proc) && proc,
                             "Adaptive pass must execute");
                }

                // Static left half on frame 3 (odd parity): must restore exact even=240, odd=20 1px stripe!
                const uint8_t staticEven = out[(static_cast<size_t>(4u * scale) * w + 4u * scale) * 4u];
                const uint8_t staticOdd = out[(static_cast<size_t>(5u * scale) * w + 4u * scale) * 4u];
                t.Equals(staticEven, static_cast<uint8_t>(240u),
                         "Adaptive must weave static even row cleanly at scale=" + std::to_string(scale));
                t.Equals(staticOdd, static_cast<uint8_t>(20u),
                         "Adaptive must weave static odd row cleanly at scale=" + std::to_string(scale));

                // Moving right half at row 4..5: previous bar at y=10..13 (0 at y=4..5) must Bob (128 at 1x, 85/170 at 2x) instead of weaving stale t-1 0.
                const uint8_t movingRow4 = out[(static_cast<size_t>(4u * scale) * w + 24u * scale) * 4u];
                const uint8_t movingRow4End = out[(static_cast<size_t>(5u * scale - 1u) * w + 24u * scale) * 4u];
                t.IsTrue(movingRow4 >= 75u && movingRow4End >= 115u,
                         "Adaptive must Bob moving region instead of weaving stale t-1 black row");

                // Interrupt with a movie frame: Adaptive history must invalidate so next even field Bobs (240) instead of weaving stale odd=20.
                pkt.movie = true;
                pkt.vsyncTick = 5u;
                t.IsTrue(vk.runPass(w, h, w, h, makeFull(4, 240u), pkt, true, out, ow, oh, proc) && !proc,
                         "Movie frame must bypass Adaptive");

                pkt.movie = false;
                pkt.oddField = false;
                pkt.vsyncTick = 6u;
                const auto postMovieIn = makeInterlacedFieldImage(nw, nh, scale, 0u, makeFull(4, 240u));
                t.IsTrue(vk.runPass(w, h, w, h, postMovieIn, pkt, true, out, ow, oh, proc) && proc,
                         "Post-movie field must run Adaptive");
                const uint8_t afterMovieRow5 = out[(static_cast<size_t>(5u * scale) * w + 4u * scale) * 4u];
                t.IsTrue(afterMovieRow5 >= 230u,
                         "Adaptive must invalidate pre-movie history instead of weaving stale odd=20");
            }
        });

        tc.Run("Post-processing shaders: Tonemap, FXAA, CAS, CRT, LUT, and chained execution", [](TestCase &t)
        {
            PostStateGuard guard;
            VkTestRunner vk;
            if (!vk.init())
                return;

            const uint32_t w = 32u, h = 32u;
            FramePacket pkt{};
            pkt.nativeWidth = 16u;
            pkt.nativeHeight = 16u;
            pkt.scale = 2u;

            std::vector<uint8_t> out;
            uint32_t ow = 0u, oh = 0u;
            bool proc = false;

            // 1. Tonemap: black->0, white->255, mid-gray differs from bypass across ACES/Reinhard/Filmic.
            std::vector<uint8_t> ramp(w * h * 4u, 255u);
            for (uint32_t y = 0u; y < h; ++y)
                for (uint32_t x = 0u; x < w; ++x)
                {
                    const uint8_t v = (x == 0u) ? 0u : (x == 1u) ? 255u : 128u;
                    const size_t idx = (y * w + x) * 4u;
                    ramp[idx + 0] = ramp[idx + 1] = ramp[idx + 2] = v;
                }
            std::array<uint8_t, 3> mids{};
            for (int m = 1; m <= 3; ++m)
            {
                ps2post::resetDefaults();
                ps2post::tonemap = m;
                t.IsTrue(vk.runPass(w, h, w, h, ramp, pkt, true, out, ow, oh, proc) && proc,
                         "Tonemap pass must run");
                t.Equals(out[0], static_cast<uint8_t>(0u), "Tonemap must preserve black");
                t.Equals(out[4], static_cast<uint8_t>(255u), "Tonemap must preserve white");
                mids[m - 1] = out[8];
            }
            t.IsTrue(mids[0] != mids[1] && mids[1] != mids[2],
                     "ACES, Reinhard and Filmic must apply distinct tone curves");

            // 2. FXAA: flat untouched, diagonal stair smoothed.
            ps2post::resetDefaults();
            ps2post::fxaa = true;
            std::vector<uint8_t> diag(w * h * 4u, 255u);
            for (uint32_t y = 0u; y < h; ++y)
                for (uint32_t x = 0u; x < w; ++x)
                {
                    const uint8_t v = (x < y) ? 255u : 0u;
                    const size_t idx = (y * w + x) * 4u;
                    diag[idx + 0] = diag[idx + 1] = diag[idx + 2] = v;
                }
            t.IsTrue(vk.runPass(w, h, w, h, diag, pkt, true, out, ow, oh, proc) && proc, "FXAA pass must run");
            t.Equals(out[(2u * w + 28u) * 4u], static_cast<uint8_t>(0u), "FXAA must leave flat dark interior pixel untouched");
            t.Equals(out[(28u * w + 2u) * 4u], static_cast<uint8_t>(255u), "FXAA must leave flat bright interior pixel untouched");
            bool hasSmoothed = false;
            for (size_t i = 0; i < out.size(); i += 4u)
                if (out[i] > 10u && out[i] < 245u)
                    hasSmoothed = true;
            t.IsTrue(hasSmoothed, "FXAA must smooth high-contrast diagonal edge");

            // 3. CAS: sharp edge boosts contrast more at higher strength.
            std::vector<uint8_t> edge(w * h * 4u, 255u);
            for (uint32_t y = 0u; y < h; ++y)
                for (uint32_t x = 0u; x < w; ++x)
                {
                    const uint8_t v = (x == 16u) ? 180u : 100u;
                    const size_t idx = (y * w + x) * 4u;
                    edge[idx + 0] = edge[idx + 1] = edge[idx + 2] = v;
                }
            ps2post::resetDefaults();
            ps2post::cas = true;
            ps2post::casStrength = 0.2f;
            std::vector<uint8_t> casLow, casHigh;
            t.IsTrue(vk.runPass(w, h, w, h, edge, pkt, true, casLow, ow, oh, proc) && proc,
                     "CAS low strength pass must run");
            ps2post::casStrength = 1.0f;
            t.IsTrue(vk.runPass(w, h, w, h, edge, pkt, true, casHigh, ow, oh, proc) && proc,
                     "CAS high strength pass must run");
            const uint8_t peakLow = casLow[(16u * w + 16u) * 4u];
            const uint8_t peakHigh = casHigh[(16u * w + 16u) * 4u];
            t.IsTrue(peakLow >= 180u && peakHigh > peakLow,
                     "CAS must sharpen edge proportionally to strength");
            t.IsTrue(vk.fg.inputNeedsStorage(pkt), "CAS as first active pass must report inputNeedsStorage=true");
            std::vector<uint8_t> casStaged;
            t.IsTrue(vk.runPass(w, h, w, h, edge, pkt, true, casStaged, ow, oh, proc,
                                nullptr, 0u, 0u, 0u, 0u, nullptr, nullptr, nullptr, false) && proc,
                     "CAS must stage cleanly when input image omits STORAGE_BIT");
            t.IsTrue(casStaged == casHigh,
                     "Staged non-STORAGE input must match direct STORAGE input byte-for-byte");

            // Failing readsSampled pass (j_depth_prepare with depth.valid=true but null depthView) before
            // a STORAGE_IMAGE pass (cas) on a non-STORAGE input image must still stage on demand.
            ps2post::ao = static_cast<int>(ps2post::AoMode::Medium);
            FramePacket failDepthPkt = pkt;
            failDepthPkt.depth.valid = true;
            failDepthPkt.depth.width = w;
            failDepthPkt.depth.height = h;
            failDepthPkt.depth.zpsm = 49u;
            t.IsFalse(vk.fg.inputNeedsStorage(failDepthPkt),
                      "j_depth_prepare (readsSampled) first must report inputNeedsStorage=false");
            std::vector<uint8_t> casAfterFail;
            t.IsTrue(vk.runPass(w, h, w, h, edge, failDepthPkt, true, casAfterFail, ow, oh, proc,
                                nullptr, 0u, 0u, 0u, 0u, nullptr, nullptr, nullptr, false) && proc,
                     "CAS after failing readsSampled pass on non-STORAGE input must stage cleanly");
            t.IsTrue(casAfterFail == casHigh,
                     "On-demand staged CAS after failed readsSampled pass must match direct CAS byte-for-byte");
            ps2post::ao = static_cast<int>(ps2post::AoMode::Off);

            // 4. CRT: outputs target letterbox size (64x64) with scanlines aligned to nativeHeight (16 -> 4px period).
            ps2post::resetDefaults();
            ps2post::crt = true;
            std::vector<uint8_t> midGray(w * h * 4u, 160u);
            for (size_t i = 3; i < midGray.size(); i += 4u)
                midGray[i] = 255u;
            t.IsTrue(vk.runPass(w, h, 64u, 64u, midGray, pkt, true, out, ow, oh, proc) && proc,
                     "CRT pass must run");
            t.Equals(ow, 64u, "CRT must output target letterbox width");
            t.Equals(oh, 64u, "CRT must output target letterbox height");
            double rowMin = 255.0, rowMax = 0.0;
            for (uint32_t y = 0u; y < oh; ++y)
            {
                double sum = 0.0;
                for (uint32_t x = 0u; x < ow; ++x)
                    sum += out[(y * ow + x) * 4u];
                const double avg = sum / ow;
                rowMin = std::min(rowMin, avg);
                rowMax = std::max(rowMax, avg);
            }
            t.IsTrue(rowMax - rowMin > 15.0,
                     "CRT must produce visible native-resolution scanline modulation");

            // 5. Color grading: preset Warm (R > B) and custom .cube (swap R <-> B).
            ps2post::resetDefaults();
            ps2post::lut = static_cast<int>(ps2post::LutPreset::Warm);
            t.IsTrue(vk.runPass(w, h, w, h, midGray, pkt, true, out, ow, oh, proc) && proc, "Warm LUT must run");
            t.IsTrue(out[0] > out[2], "Warm LUT must push red above blue on neutral gray");

            TempFileGuard cubeFile("swap", ".cube");
            {
                std::ofstream f(cubeFile.path, std::ios::binary);
                f << "LUT_3D_SIZE 2\n"
                  << "0 0 0\n"
                  << "0 0 1\n"
                  << "0 1 0\n"
                  << "0 1 1\n"
                  << "1 0 0\n"
                  << "1 0 1\n"
                  << "1 1 0\n"
                  << "1 1 1\n";
            }
            ps2post::setLutPath(cubeFile.path.string());
            ps2post::lut = static_cast<int>(ps2post::LutPreset::Custom);
            std::vector<uint8_t> pureRed(w * h * 4u, 0u);
            for (size_t i = 0; i < pureRed.size(); i += 4u)
            {
                pureRed[i + 0] = 255u;
                pureRed[i + 3] = 255u;
            }
            t.IsTrue(vk.runPass(w, h, w, h, pureRed, pkt, true, out, ow, oh, proc) && proc,
                     "Custom .cube LUT pass must run");
            t.IsTrue(out[0] < 5u && out[2] > 250u,
                     "Custom R<->B swap .cube must convert pure red to pure blue");

            // 6. Full chain ping-pong: all passes on together (including CRT resize before LUT).
            ps2post::deinterlace = static_cast<int>(ps2post::DeinterlaceMode::Bob);
            ps2post::tonemap = static_cast<int>(ps2post::TonemapMode::Filmic);
            ps2post::fxaa = true;
            ps2post::cas = true;
            ps2post::casStrength = 0.5f;
            ps2post::crt = true;
            ps2post::lut = static_cast<int>(ps2post::LutPreset::Cool);
            pkt.smode2 = 1ull;
            pkt.fieldMode = true;
            t.IsTrue(vk.runPass(w, h, 64u, 64u, diag, pkt, true, out, ow, oh, proc) && proc,
                     "Full chained frame graph must succeed");
            t.Equals(ow, 64u, "Chained frame graph ending with CRT+LUT must keep target width");
            t.Equals(oh, 64u, "Chained frame graph ending with CRT+LUT must keep target height");

            // Regression check: subsequent resize after CRT+LUT and clean bypass prune when passes turn off.
            t.IsTrue(vk.runPass(w, h, 96u, 72u, diag, pkt, true, out, ow, oh, proc) && proc,
                     "Resized chained frame graph must succeed");
            t.Equals(ow, 96u, "Resized chained frame graph must output new target width");
            t.Equals(oh, 72u, "Resized chained frame graph must output new target height");

            ps2post::resetDefaults();
            pkt.fieldMode = false;
            t.IsTrue(vk.runPass(w, h, 96u, 72u, diag, pkt, true, out, ow, oh, proc) && !proc,
                     "Resetting passes off after chained execution must bypass cleanly");
            t.IsTrue(out == diag, "Bypass after chained execution must preserve exact input bytes");

            // 7. Fused tonemap + color_grade parity (all 3 curves), non-STORAGE DCC input, and display-res downscale + ui_compose.
            ps2post::resetDefaults();
            pkt.smode2 = 0ull;
            pkt.fieldMode = false;
            for (int tm : {static_cast<int>(ps2post::TonemapMode::Aces),
                           static_cast<int>(ps2post::TonemapMode::Reinhard),
                           static_cast<int>(ps2post::TonemapMode::Filmic)})
            {
                ps2post::lut = static_cast<int>(ps2post::LutPreset::Off);
                ps2post::tonemap = tm;
                t.IsFalse(vk.fg.inputNeedsStorage(pkt), "Tonemap alone must sample input without STORAGE_BIT");
                std::vector<uint8_t> tmOnly, sepOut, fusedOut;
                t.IsTrue(vk.runPass(w, h, w, h, ramp, pkt, true, tmOnly, ow, oh, proc,
                                    nullptr, 0u, 0u, 0u, 0u, nullptr, nullptr, nullptr, false) && proc,
                         "Tonemap on non-STORAGE input must succeed");
                ps2post::tonemap = static_cast<int>(ps2post::TonemapMode::Off);
                ps2post::lut = static_cast<int>(ps2post::LutPreset::Warm);
                t.IsFalse(vk.fg.inputNeedsStorage(pkt), "Color grade alone must sample input without STORAGE_BIT");
                t.IsTrue(vk.runPass(w, h, w, h, tmOnly, pkt, true, sepOut, ow, oh, proc,
                                    nullptr, 0u, 0u, 0u, 0u, nullptr, nullptr, nullptr, false) && proc,
                         "Separate Warm LUT on tonemapped output must succeed");
                ps2post::tonemap = tm;
                t.IsTrue(vk.runPass(w, h, w, h, ramp, pkt, true, fusedOut, ow, oh, proc,
                                    nullptr, 0u, 0u, 0u, 0u, nullptr, nullptr, nullptr, false) && proc,
                         "Fused tonemap + Warm LUT on non-STORAGE input must succeed");
                t.Equals(ow, w, "1:1 fused tonemap+LUT must keep width");
                t.Equals(oh, h, "1:1 fused tonemap+LUT must keep height");
                int maxFusedDiff = 0;
                for (size_t i = 0u; i < sepOut.size(); ++i)
                    maxFusedDiff = std::max(maxFusedDiff, std::abs(int(fusedOut[i]) - int(sepOut[i])));
                t.IsTrue(maxFusedDiff <= 2,
                         "Fused tonemap+Warm LUT must match separate tonemap->LUT within rounding (tm=" +
                             std::to_string(tm) + ", maxDiff=" + std::to_string(maxFusedDiff) + ")");
            }
            ps2post::tonemap = static_cast<int>(ps2post::TonemapMode::Aces);
            ps2post::lut = static_cast<int>(ps2post::LutPreset::Warm);

            // Supersampled downscale (64x64 active inside 96x96 backing -> 16x16 target, >1.5x 2x2 box path):
            // high-frequency black/white checkerboard inside 64x64 must average cleanly while ignoring red padding in 64..95.
            std::vector<uint8_t> bigIn(96u * 96u * 4u, 255u);
            for (uint32_t y = 0u; y < 96u; ++y)
                for (uint32_t x = 0u; x < 96u; ++x)
                {
                    const size_t idx = (size_t(y) * 96u + x) * 4u;
                    if (x < 64u && y < 64u)
                    {
                        const uint8_t v = ((x ^ y) & 1u) ? 220u : 40u;
                        bigIn[idx + 0] = bigIn[idx + 1] = bigIn[idx + 2] = v;
                    }
                    else
                    {
                        bigIn[idx + 0] = 255u;
                        bigIn[idx + 1] = 0u;
                        bigIn[idx + 2] = 0u;
                    }
                }
            std::vector<uint8_t> dsOut;
            t.IsTrue(vk.runPass(64u, 64u, 16u, 16u, bigIn, pkt, true, dsOut, ow, oh, proc,
                                nullptr, 0u, 0u, 96u, 96u, nullptr, nullptr, nullptr, false) && proc,
                     "Display-resolution fused tonemap+LUT downscale must succeed");
            t.Equals(ow, 16u, "Fused tonemap+LUT with no later spatial pass must output target width");
            t.Equals(oh, 16u, "Fused tonemap+LUT with no later spatial pass must output target height");
            const size_t cornerIdx = (size_t(15u) * 16u + 15u) * 4u;
            t.IsTrue(dsOut[cornerIdx + 1] > 80u && dsOut[cornerIdx + 2] > 60u,
                     "Downscale at active corner (15,15) must stay inside 64x64 active region (no red backing bleed)");

            // Downscale followed by ui_compose (4:3 and widescreen) must output display target and overlay crisp UI.
            std::vector<uint8_t> solidUi(16u * 16u * 4u, 0u);
            for (size_t i = 0u; i < solidUi.size(); i += 4u)
            {
                solidUi[i + 1u] = 255u;
                solidUi[i + 3u] = 255u;
            }
            for (float aspect : {4.0f / 3.0f, 16.0f / 9.0f})
            {
                FramePacket uiPkt = pkt;
                uiPkt.contentAspect = aspect;
                std::vector<uint8_t> dsUiOut;
                t.IsTrue(vk.runPass(64u, 64u, 16u, 16u, bigIn, uiPkt, true, dsUiOut, ow, oh, proc,
                                    &solidUi, 16u, 16u, 96u, 96u, nullptr, nullptr, nullptr, false) && proc,
                         "Downscaled fused tonemap+LUT followed by ui_compose must succeed");
                t.Equals(ow, 16u, "Fused downscale + ui_compose must keep target width");
                t.Equals(oh, 16u, "Fused downscale + ui_compose must keep target height");
                const size_t midIdx = (size_t(8u) * 16u + 8u) * 4u;
                t.IsTrue(dsUiOut[midIdx + 0u] < 8u && dsUiOut[midIdx + 1u] > 245u && dsUiOut[midIdx + 2u] < 8u,
                         "ui_compose after downscaled fused tonemap+LUT must overlay pure green UI at center");
            }

            // When CAS follows tonemap, tonemap must NOT downscale early before CAS.
            ps2post::lut = static_cast<int>(ps2post::LutPreset::Off);
            ps2post::cas = true;
            std::vector<uint8_t> casFullOut;
            t.IsTrue(vk.runPass(64u, 64u, 16u, 16u, bigIn, pkt, true, casFullOut, ow, oh, proc,
                                nullptr, 0u, 0u, 96u, 96u, nullptr, nullptr, nullptr, false) && proc,
                     "Tonemap followed by CAS must succeed");
            t.Equals(ow, 64u, "Tonemap before CAS must stay at full 64x64 width");
            t.Equals(oh, 64u, "Tonemap before CAS must stay at full 64x64 height");
        });

        tc.Run("ui_compose preserves opaque, translucent, and additive UI untouched by scene LUT/CRT", [](TestCase &t)
        {
            PostStateGuard guard;
            VkTestRunner vk;
            if (!vk.init())
                return;

            const uint32_t w = 16u, h = 16u;
            std::vector<uint8_t> scene(w * h * 4u, 0u);
            std::vector<uint8_t> ui(w * h * 4u, 0u);
            for (size_t i = 0; i < scene.size(); i += 4u)
            {
                scene[i + 0] = 128u;
                scene[i + 1] = 128u;
                scene[i + 2] = 128u;
                scene[i + 3] = 255u;
            }
            // Quadrant (0..3, 0..3): opaque white UI (must stay 255,255,255 despite Warm LUT).
            for (uint32_t y = 0; y < 4u; ++y)
                for (uint32_t x = 0; x < 4u; ++x)
                {
                    const size_t i = (y * w + x) * 4u;
                    ui[i + 0] = ui[i + 1] = ui[i + 2] = ui[i + 3] = 255u;
                }
            // Quadrant (4..7, 0..3): translucent green (0, 128, 0, 128).
            for (uint32_t y = 0; y < 4u; ++y)
                for (uint32_t x = 4u; x < 8u; ++x)
                {
                    const size_t i = (y * w + x) * 4u;
                    ui[i + 1] = 128u;
                    ui[i + 3] = 128u;
                }
            // Quadrant (8..11, 0..3): additive cyan glow (0, 64, 64, 0) (outA == 0).
            for (uint32_t y = 0; y < 4u; ++y)
                for (uint32_t x = 8u; x < 12u; ++x)
                {
                    const size_t i = (y * w + x) * 4u;
                    ui[i + 1] = 64u;
                    ui[i + 2] = 64u;
                    ui[i + 3] = 0u;
                }

            ps2post::resetDefaults();
            ps2post::lut = static_cast<int>(ps2post::LutPreset::Warm);

            FramePacket pkt{};
            pkt.nativeWidth = w;
            pkt.nativeHeight = h;
            pkt.scale = 1u;

            std::vector<uint8_t> out;
            uint32_t ow = 0u, oh = 0u;
            bool proc = false;
            t.IsTrue(vk.runPass(w, h, w, h, scene, pkt, true, out, ow, oh, proc, &ui, w, h) && proc,
                     "Warm LUT + ui_compose must execute");

            // Background pixel (14, 14) with transparent UI receives Warm LUT (R > B).
            const size_t bgIdx = (14u * w + 14u) * 4u;
            t.IsTrue(out[bgIdx + 0] > out[bgIdx + 2], "Background scene must receive Warm LUT grading");

            // Opaque white UI at (1, 1) stays exact neutral white (R == B == 255).
            const size_t opIdx = (1u * w + 1u) * 4u;
            t.Equals(out[opIdx + 0], static_cast<uint8_t>(255u), "Opaque UI R stays untouched by Warm LUT");
            t.Equals(out[opIdx + 1], static_cast<uint8_t>(255u), "Opaque UI G stays untouched by Warm LUT");
            t.Equals(out[opIdx + 2], static_cast<uint8_t>(255u), "Opaque UI B stays untouched by Warm LUT");

            // Translucent UI at (5, 1) mixes green with attenuated Warm scene.
            const size_t trIdx = (1u * w + 5u) * 4u;
            t.IsTrue(out[trIdx + 1] > out[bgIdx + 1] + 40u, "Translucent green UI must visibly tint over scene");
            t.IsTrue(out[trIdx + 0] < out[bgIdx + 0] - 30u, "Translucent UI must attenuate scene R");

            // Additive UI glow at (9, 1) raises G and B while keeping R unchanged from bg.
            const size_t addIdx = (1u * w + 9u) * 4u;
            t.IsTrue(std::abs(static_cast<int>(out[addIdx + 0]) - static_cast<int>(out[bgIdx + 0])) <= 2,
                     "Additive UI without alpha must preserve filtered scene R");
            t.IsTrue(out[addIdx + 1] >= static_cast<uint8_t>(std::min(255, static_cast<int>(out[bgIdx + 1]) + 60)),
                     "Additive UI must add G glow on top of scene");
        });

        tc.Run("movie frames bypass all post-processing and ui_compose passes", [](TestCase &t)
        {
            PostStateGuard guard;
            VkTestRunner vk;
            if (!vk.init())
                return;

            const uint32_t w = 16u, h = 16u;
            std::vector<uint8_t> scene(w * h * 4u, 0u);
            std::vector<uint8_t> ui(w * h * 4u, 255u);
            for (size_t i = 0; i < scene.size(); i += 4u)
            {
                scene[i + 0] = 128u;
                scene[i + 1] = 128u;
                scene[i + 2] = 128u;
                scene[i + 3] = 255u;
            }

            ps2post::resetDefaults();
            ps2post::deinterlace = static_cast<int>(ps2post::DeinterlaceMode::Auto);
            ps2post::tonemap = static_cast<int>(ps2post::TonemapMode::Aces);
            ps2post::fxaa = true;
            ps2post::cas = true;
            ps2post::casStrength = 0.8f;
            ps2post::crt = true;
            ps2post::lut = static_cast<int>(ps2post::LutPreset::Warm);

            FramePacket pkt{};
            pkt.movie = true;
            pkt.fieldMode = true;
            pkt.smode2 = 1ull;
            pkt.nativeWidth = w;
            pkt.nativeHeight = h;
            pkt.scale = 1u;

            std::vector<uint8_t> out;
            uint32_t ow = 0u, oh = 0u;
            bool proc = true;
            t.IsTrue(vk.runPass(w, h, 32u, 32u, scene, pkt, true, out, ow, oh, proc, &ui, w, h) && !proc,
                     "Movie frame must bypass all post-processing and ui_compose passes");
            t.Equals(ow, w, "Bypassed movie frame keeps input width");
            t.Equals(oh, h, "Bypassed movie frame keeps input height");
            t.IsTrue(out == scene, "Bypassed movie frame preserves exact input pixels");
        });

        tc.Run("ui_compose scales to target width and centers 4:3 UI via anchorRect in widescreen", [](TestCase &t)
        {
            PostStateGuard guard;
            VkTestRunner vk;
            if (!vk.init())
                return;

            const uint32_t inW = 16u, inH = 12u;
            const uint32_t tgtW = 32u, tgtH = 18u; // exact 16:9
            std::vector<uint8_t> scene(inW * inH * 4u, 0u);
            for (size_t i = 0; i < scene.size(); i += 4u)
            {
                scene[i + 2] = 200u; // blue scene
                scene[i + 3] = 255u;
            }
            std::vector<uint8_t> ui(inW * inH * 4u, 0u);
            for (size_t i = 0; i < ui.size(); i += 4u)
            {
                ui[i + 0] = 220u; // red opaque UI
                ui[i + 1] = 30u;
                ui[i + 2] = 20u;
                ui[i + 3] = 255u;
            }

            ps2post::resetDefaults();
            FramePacket pkt{};
            pkt.nativeWidth = inW;
            pkt.nativeHeight = inH;
            pkt.scale = 1u;
            pkt.contentAspect = 16.0f / 9.0f;

            std::vector<uint8_t> out;
            uint32_t ow = 0u, oh = 0u;
            bool proc = false;
            t.IsTrue(vk.runPass(inW, inH, tgtW, tgtH, scene, pkt, true, out, ow, oh, proc, &ui, inW, inH) && proc,
                     "widescreen ui_compose must execute");
            t.Equals(ow, tgtW, "widescreen ui_compose expands output width to targetWidth");
            t.Equals(oh, tgtH, "widescreen ui_compose expands output height to targetHeight");

            // In 32x18 at 16:9, 4:3 anchorRect spans x in [4..28); sides x=1 and x=30 show blue scene, center x=16 shows red UI.
            const size_t row = 9u * tgtW;
            const size_t leftIdx = (row + 1u) * 4u;
            const size_t midIdx = (row + 16u) * 4u;
            const size_t rightIdx = (row + 30u) * 4u;
            t.IsTrue(out[leftIdx + 2] > 150u && out[leftIdx + 0] < 30u, "left widescreen margin shows scene without UI");
            t.IsTrue(out[midIdx + 0] > 180u && out[midIdx + 2] < 50u, "center 4:3 region shows anchored opaque UI");
            t.IsTrue(out[rightIdx + 2] > 150u && out[rightIdx + 0] < 30u, "right widescreen margin shows scene without UI");

            // Oversized backing scene image (32x24, magenta garbage outside active 16x12 top-left) must clamp to inW x inH.
            const uint32_t bgW = 32u, bgH = 24u;
            std::vector<uint8_t> oversized(bgW * bgH * 4u, 0u);
            for (uint32_t y = 0u; y < bgH; ++y)
                for (uint32_t x = 0u; x < bgW; ++x)
                {
                    const size_t i = (size_t(y) * bgW + x) * 4u;
                    const bool active = (x < inW && y < inH);
                    oversized[i + 0] = active ? 0u : 255u;
                    oversized[i + 1] = 0u;
                    oversized[i + 2] = 200u;
                    oversized[i + 3] = 255u;
                }
            std::vector<uint8_t> outOver;
            uint32_t ovW = 0u, ovH = 0u;
            bool ovProc = false;
            t.IsTrue(vk.runPass(inW, inH, tgtW, tgtH, oversized, pkt, true, outOver, ovW, ovH, ovProc,
                                &ui, inW, inH, bgW, bgH) && ovProc,
                     "oversized backing ui_compose must execute");
            t.Equals(ovW, tgtW, "oversized backing ui_compose outputs targetWidth");
            t.Equals(ovH, tgtH, "oversized backing ui_compose outputs targetHeight");
            const size_t botLeftIdx = (size_t(tgtH - 1u) * tgtW + 1u) * 4u;
            t.IsTrue(outOver[botLeftIdx + 0] < 30u && outOver[botLeftIdx + 2] > 150u,
                     "oversized backing ui_compose must not leak stale pixels outside active srcSize");
        });

        tc.Run("postprocess hdr config parsing, hidden-window default guard, and Regra 1 bypass", [](TestCase &t)
        {
            PostStateGuard guard;
            EnvVarGuard gHid("PS2X_HIDDEN_WINDOW", "1");
            EnvVarGuard gCfg("PS2X_CONFIG", nullptr);
            EnvVarGuard gHdr("PS2X_HDR", nullptr);
            EnvVarGuard gCon("PS2X_HDR_CONTRAST", nullptr);
            EnvVarGuard gLgt("PS2X_HDR_LIGHTS", nullptr);
            EnvVarGuard gDyn("PS2X_HDR_DYNAMIC", nullptr);

            ps2post::loadFromUserConfig();
            t.Equals(ps2post::hdrMode.load(), static_cast<int>(ps2post::HdrMode::Off),
                     "Hidden test window without PS2X_HDR keeps HDR swapchain off for SDR parity");

            EnvVarGuard gHdrOn("PS2X_HDR", "scrgb");
            EnvVarGuard gConHigh("PS2X_HDR_CONTRAST", "high");
            EnvVarGuard gLgtMid("PS2X_HDR_LIGHTS", "mid");
            EnvVarGuard gDynOn("PS2X_HDR_DYNAMIC", "1");
            EnvVarGuard gPaper("PS2X_HDR_PAPER", "240");
            EnvVarGuard gPeak("PS2X_HDR_PEAK", "1000");
            ps2post::loadFromUserConfig();
            t.Equals(ps2post::hdrMode.load(), static_cast<int>(ps2post::HdrMode::ScRgb), "PS2X_HDR=scrgb parsed");
            t.Equals(ps2post::hdrContrast.load(), static_cast<int>(ps2post::HdrContrast::High), "PS2X_HDR_CONTRAST=high");
            t.Equals(ps2post::hdrLights.load(), static_cast<int>(ps2post::HdrLights::Mid), "PS2X_HDR_LIGHTS=mid");
            t.IsTrue(ps2post::hdrDynamic.load(), "PS2X_HDR_DYNAMIC=1");
            t.Equals(ps2post::hdrPaperNits.load(), 240, "PS2X_HDR_PAPER=240");
            t.Equals(ps2post::hdrPeakNits.load(), 1000, "PS2X_HDR_PEAK=1000");

            ps2post::resetDefaults();
            ps2post::hdrActive.store(true);
            t.IsTrue(!ps2post::isHdrGradingActive(), "Default HDR (Contrast=Off, Lights=Off, Dynamic=Off) does not run grading");
            t.IsTrue(!ps2post::isUiSeparationActive(), "Default HDR without UI-needing grading does not force UI separation");
            ps2post::hdrLights.store(static_cast<int>(ps2post::HdrLights::High));
            t.IsTrue(ps2post::isHdrGradingActive(), "HDR grading activates when lights > 0 and hdrActive");
            t.IsTrue(ps2post::isUiSeparationActive(), "UI separation activates when HDR grading is active");
        });

        tc.Run("hdr_scene lifts 3D scenery and additive lights while 2D background and UI stay at paper white", [](TestCase &t)
        {
            PostStateGuard guard;
            VkTestRunner vk;
            if (!vk.init())
                return;

            const uint32_t w = 32u, h = 24u;
            std::vector<uint8_t> scene(w * h * 4u, 0u);
            for (uint32_t y = 0u; y < h; ++y)
                for (uint32_t x = 0u; x < w; ++x)
                {
                    const size_t i = (size_t(y) * w + x) * 4u;
                    const uint8_t v = (x < 16u) ? 255u : 64u;
                    scene[i + 0] = v;
                    scene[i + 1] = v;
                    scene[i + 2] = v;
                    scene[i + 3] = 255u;
                }
            std::vector<uint8_t> ui(w * h * 4u, 0u);
            // Solid white UI strip covering top half of the frame (over both lit and unlit regions).
            for (uint32_t y = 0u; y < 8u; ++y)
                for (uint32_t x = 0u; x < w; ++x)
                {
                    const size_t i = (size_t(y) * w + x) * 4u;
                    ui[i + 0] = 255u;
                    ui[i + 1] = 255u;
                    ui[i + 2] = 255u;
                    ui[i + 3] = 255u;
                }

            ps2post::resetDefaults();
            ps2post::hdrActive.store(true);
            ps2post::hdrPaperNits.store(160); // 2.0 scRGB units
            ps2post::hdrPeakNits.store(800);  // 10.0 scRGB units
            ps2post::hdrContrast.store(static_cast<int>(ps2post::HdrContrast::High));
            ps2post::hdrLights.store(static_cast<int>(ps2post::HdrLights::High));

            // Case 1: Pure 3D scene (no Background draw tag) -> bright scenery at left lifts above paperWhite (2.0), UI stays 2.0.
            FramePacket pkt3d{};
            pkt3d.nativeWidth = w;
            pkt3d.nativeHeight = h;
            pkt3d.scale = 1u;
            pkt3d.drawTagMask = kDrawTagSceneMask;
            pkt3d.hdrLights.push_back({0.0f, 0.5f, 0.25f, 1.0f});

            std::vector<uint8_t> dummy8;
            std::vector<float> outF;
            VkFormat outFmt = VK_FORMAT_UNDEFINED;
            uint32_t ow = 0u, oh = 0u;
            bool proc = false;
            t.IsTrue(vk.runPass(w, h, w, h, scene, pkt3d, true, dummy8, ow, oh, proc, &ui, w, h, 0u, 0u, &outF, &outFmt) && proc,
                     "hdr_scene + ui_compose_hdr must execute cleanly");
            t.Equals(static_cast<int>(outFmt), static_cast<int>(VK_FORMAT_R16G16B16A16_SFLOAT),
                     "HDR grading pipeline must output RGBA16F linear scRGB");

            const size_t uiPx = (size_t(4u) * w + 4u) * 4u;
            const size_t lightPx = (size_t(18u) * w + 4u) * 4u;
            const size_t unlit3dPx = (size_t(18u) * w + 12u) * 4u;
            t.IsTrue(std::fabs(outF[uiPx] - 2.0f) < 0.08f,
                     "Opaque UI over bright HDR region must stay clamped at paper white (2.0 scRGB = 160 nits)");
            t.IsTrue(outF[lightPx] > 5.0f && outF[lightPx] <= 10.1f,
                     "Additive light center must lift toward display peak");
            t.IsTrue(outF[unlit3dPx] > 2.2f,
                     "Pure 3D bright scenery lifts smoothly above paper white with Contrast=High");

            // Case 2: 2D Background scene (e.g. SH field) -> unlit white stays at paper white (2.0), only light lifts!
            FramePacket pkt2d = pkt3d;
            pkt2d.drawTagMask = kDrawTagBackgroundMask | kDrawTagSceneMask;
            outF.clear();
            t.IsTrue(vk.runPass(w, h, w, h, scene, pkt2d, true, dummy8, ow, oh, proc, &ui, w, h, 0u, 0u, &outF, &outFmt) && proc,
                     "2D-background scene HDR pass must execute cleanly");
            t.IsTrue(std::fabs(outF[uiPx] - 2.0f) < 0.08f, "UI in 2D-background scene stays at paper white");
            t.IsTrue(std::fabs(outF[unlit3dPx] - 2.0f) < 0.12f,
                     "Unlit 2D background / bright character stays at paper white in mixed 2D+3D field");
            t.IsTrue(outF[lightPx] > 5.0f, "Additive spell/fire light still lifts in 2D-background field");

            // Case 3: Movie frame bypasses HDR grading completely.
            pkt2d.movie = true;
            outFmt = VK_FORMAT_UNDEFINED;
            t.IsTrue(vk.runPass(w, h, w, h, scene, pkt2d, true, dummy8, ow, oh, proc, &ui, w, h, 0u, 0u, &outF, &outFmt) && !proc,
                     "FMV movie frame bypasses HDR grading and UI composition");

            // Case 4: Dynamic tone mapping compresses full-screen flash highlight vs static boost.
            std::vector<uint8_t> flashScene(w * h * 4u, 255u);
            FramePacket pktFlash{};
            pktFlash.nativeWidth = w;
            pktFlash.nativeHeight = h;
            pktFlash.scale = 1u;
            pktFlash.drawTagMask = kDrawTagBackgroundMask | kDrawTagSceneMask;
            pktFlash.hdrLights.push_back({0.0f, 0.0f, 1.0f, 1.0f});
            ps2post::hdrDynamic.store(false);
            std::vector<float> flashStatic;
            t.IsTrue(vk.runPass(w, h, w, h, flashScene, pktFlash, true, dummy8, ow, oh, proc, nullptr, 0u, 0u, 0u, 0u, &flashStatic, &outFmt) && proc,
                     "Static full flash pass must execute");
            ps2post::hdrDynamic.store(true);
            std::vector<float> flashDyn;
            t.IsTrue(vk.runPass(w, h, w, h, flashScene, pktFlash, true, dummy8, ow, oh, proc, nullptr, 0u, 0u, 0u, 0u, &flashDyn, &outFmt) && proc,
                     "Dynamic HDR stats + adapt + scene pass must execute");
            const size_t centerPx = (size_t(h / 2u) * w + (w / 2u)) * 4u;
            t.IsTrue(flashDyn[centerPx] < flashStatic[centerPx] * 0.7f,
                     "Dynamic flash adaptation must compress full-screen highlight glare vs static boost");
        });

        tc.Run("Etapa J depth lighting passes: Regra 1, pre-tonemap order, depthOverride, Tier 2 anti-16x8, fog & shadows",
               [](TestCase &t)
        {
            PostStateGuard guard;
            VkTestRunner vk;
            if (!vk.init())
            {
                std::cout << "  [skip] Vulkan compute unavailable; skipping Etapa J FrameGraph GPU tests" << std::endl;
                return;
            }

            constexpr uint32_t w = 64u, h = 64u;
            std::vector<uint8_t> scene(w * h * 4u, 128u);
            for (size_t i = 0; i < size_t(w) * h; ++i)
                scene[i * 4u + 3u] = 255u;

            // 1. Ordering strictly before "tonemap" & Regra 1 off-by-default.
            FramePacket pkt{};
            pkt.nativeWidth = w;
            pkt.nativeHeight = h;
            pkt.scale = 1u;
            pkt.depth.valid = true;
            pkt.depth.width = w;
            pkt.depth.height = h;
            pkt.depth.zpsm = GS_PSM_Z24;
            pkt.depth.isReverseZ = true;
            pkt.fogEnabled = true;
            pkt.fogR = 0.2f;
            pkt.fogG = 0.4f;
            pkt.fogB = 0.8f;

            t.Equals(vk.fg.activePassNames(pkt).size(), static_cast<size_t>(0u),
                     "Regra 1: zero J passes active when J options are Off");

            ps2post::ao.store(static_cast<int>(ps2post::AoMode::Medium));
            ps2post::depthFog.store(true);
            ps2post::contactShadows.store(true);
            ps2post::tonemap.store(static_cast<int>(ps2post::TonemapMode::Aces));
            const auto names = vk.fg.activePassNames(pkt);
            const std::vector<std::string> expected{"j_depth_prepare", "j_gtao", "j_depth_fog", "j_contact_shadow", "tonemap"};
            t.Equals(names.size(), expected.size(), "Etapa J registers 4 pre-tonemap passes + tonemap");
            for (size_t i = 0u; i < std::min(names.size(), expected.size()); ++i)
                t.Equals(names[i], expected[i], "Pass order before tonemap matches design");

            // Pure 2D widescreen backdrop with no 3D camera bypasses j_depth_prepare when Debug Z is Off.
            FramePacket backdrop2d = pkt;
            backdrop2d.widescreen2dBackdrop = true;
            backdrop2d.drawTagMask = kDrawTagBackgroundMask;
            backdrop2d.camera.valid = false;
            t.IsTrue(vk.fg.activePassNames(backdrop2d) == std::vector<std::string>{"tonemap"},
                     "Pure 2D backdrop with DebugZ Off skips j_depth_prepare and J passes");

            // Movie bypasses all J passes.
            FramePacket moviePkt = pkt;
            moviePkt.movie = true;
            t.IsTrue(vk.fg.activePassNames(moviePkt).empty(), "request.movie bypasses all J passes");

            // 2. depthOverride activates J passes even if pkt.depth.valid == false (Smooth Motion redraw path),
            //    and GsScreen unprojects Z_eye monotonically (near < far -> LinearZ debug brighter for near).
            ps2post::resetDefaults();
            ps2post::debugDepth.store(static_cast<int>(ps2post::DebugDepthMode::LinearZ));
            FramePacket ovPkt{};
            ovPkt.nativeWidth = w;
            ovPkt.nativeHeight = h;
            ovPkt.scale = 1u;
            ovPkt.depth.zpsm = GS_PSM_Z24;
            ovPkt.depth.isReverseZ = true;
            ovPkt.drawTagMask = kDrawTagSceneMask;
            ovPkt.camera.valid = true;
            ovPkt.camera.clipSpace = true;
            ovPkt.camera.depthProjKind = GSDepthProjKind::GsScreen;
            ovPkt.camera.viewport[2] = 640.0f;
            ovPkt.camera.viewport[3] = 448.0f;
            // Reverse-Z GsScreen: near=2 -> Z=16777215, far=100 -> Z~0; proj14 = Zmax*near, proj10 = -Zmax*near/far.
            ovPkt.camera.proj[0] = 600.0f;
            ovPkt.camera.proj[5] = 600.0f;
            ovPkt.camera.proj[10] = -16777215.0f * (2.0f / 100.0f);
            ovPkt.camera.proj[11] = 1.0f;
            ovPkt.camera.proj[14] = 16777215.0f * 2.0f;
            ovPkt.camera.proj[15] = 0.0f;

            std::vector<float> zGradient(w * h, 0.0f);
            for (uint32_t y = 0; y < h; ++y)
                for (uint32_t x = 0; x < w; ++x)
                    zGradient[y * w + x] = 0.96f - 0.94f * (static_cast<float>(x) / static_cast<float>(w - 1u));

            std::vector<uint8_t> outRgba;
            uint32_t ow = 0u, oh = 0u;
            bool proc = false;
            t.IsTrue(vk.runPass(w, h, w, h, scene, ovPkt, true, outRgba, ow, oh, proc,
                                nullptr, 0u, 0u, 0u, 0u, nullptr, nullptr, &zGradient) && proc,
                     "depthOverride activates j_depth_prepare LinearZ debug when pkt.depth.valid is false");
            const uint8_t nearVal = outRgba[(size_t(h / 2u) * w + 8u) * 4u];
            const uint8_t farVal = outRgba[(size_t(h / 2u) * w + w - 8u) * 4u];
            t.IsTrue(nearVal > farVal + 40u, "GsScreen reverse-Z LinearZ debug renders near brighter than far");

            // 3. Tier 2 (kDrawTagBackgroundMask != 0): 16x8 tiled staircase depth produces ZERO AO darkening across seams.
            ps2post::resetDefaults();
            ps2post::ao.store(static_cast<int>(ps2post::AoMode::High));
            ps2post::contactShadows.store(true);
            std::vector<float> zStair16x8(w * h, 0.25f);
            for (uint32_t y = 0; y < h; ++y)
                for (uint32_t x = 0; x < w; ++x)
                    zStair16x8[y * w + x] = (((x / 16u) + (y / 8u)) & 1u) ? 0.75f : 0.25f;
            FramePacket stairPkt = pkt;
            stairPkt.drawTagMask = kDrawTagBackgroundMask | kDrawTagSceneMask;
            stairPkt.camera = ovPkt.camera;
            stairPkt.fogEnabled = false;
            outRgba.clear();
            t.IsTrue(vk.runPass(w, h, w, h, scene, stairPkt, true, outRgba, ow, oh, proc,
                                nullptr, 0u, 0u, 0u, 0u, nullptr, nullptr, &zStair16x8) && proc,
                     "Tier 2 executes cleanly on 16x8 staircase depth");
            bool seamUntouched = true;
            for (size_t i = 0; i < size_t(w) * h && seamUntouched; ++i)
                if (outRgba[i * 4u] != 128u || outRgba[i * 4u + 1u] != 128u || outRgba[i * 4u + 2u] != 128u)
                    seamUntouched = false;
            t.IsTrue(seamUntouched, "Tier 2 anti-16x8 filter leaves piecewise-constant 16x8 seams 100% undarkened");

            // 4. Tier 2 with a continuous curved 3D hemisphere + pure-3D depth fog test.
            std::vector<float> zDome(w * h, 0.0f);
            for (uint32_t y = 0; y < h; ++y)
                for (uint32_t x = 0; x < w; ++x)
                {
                    const float dx = (static_cast<float>(x) - 31.5f) / 22.0f;
                    const float dy = (static_cast<float>(y) - 31.5f) / 22.0f;
                    const float r2 = dx * dx + dy * dy;
                    zDome[y * w + x] = (r2 < 0.9f) ? (0.40f + 0.45f * std::sqrt(1.0f - r2)) : 0.22f + 0.002f * static_cast<float>(y);
                }
            outRgba.clear();
            t.IsTrue(vk.runPass(w, h, w, h, scene, stairPkt, true, outRgba, ow, oh, proc,
                                nullptr, 0u, 0u, 0u, 0u, nullptr, nullptr, &zDome) && proc,
                     "Tier 2 executes cleanly on continuous 3D dome silhouette");
            bool anyDarkened = false;
            for (uint32_t y = 20; y <= 44 && !anyDarkened; ++y)
                for (uint32_t x = 20; x <= 44 && !anyDarkened; ++x)
                    if (outRgba[(size_t(y) * w + x) * 4u] < 126u)
                        anyDarkened = true;
            t.IsTrue(anyDarkened, "Tier 2 still shades continuous 3D dome crevices and contact shadows");

            // 5. j_depth_fog respects fogEnabled (FGE=1 vs FGE=0) & shifts far pixels toward FOGCOL.
            ps2post::resetDefaults();
            ps2post::depthFog.store(true);
            FramePacket fogOffPkt = ovPkt;
            fogOffPkt.fogEnabled = false;
            outRgba.clear();
            t.IsTrue(vk.runPass(w, h, w, h, scene, fogOffPkt, true, outRgba, ow, oh, proc,
                                nullptr, 0u, 0u, 0u, 0u, nullptr, nullptr, &zGradient) && !proc,
                     "j_depth_fog is bypassed when FGE (fogEnabled) is false");

            FramePacket fogOnPkt = ovPkt;
            fogOnPkt.fogEnabled = true;
            fogOnPkt.fogR = 0.0f;
            fogOnPkt.fogG = 0.5f;
            fogOnPkt.fogB = 1.0f;
            outRgba.clear();
            t.IsTrue(vk.runPass(w, h, w, h, scene, fogOnPkt, true, outRgba, ow, oh, proc,
                                nullptr, 0u, 0u, 0u, 0u, nullptr, nullptr, &zGradient) && proc,
                     "j_depth_fog runs when FGE (fogEnabled) is true");
            const size_t nearIdx = (size_t(h / 2u) * w + 4u) * 4u;
            const size_t farIdx = (size_t(h / 2u) * w + w - 4u) * 4u;
            t.IsTrue(outRgba[farIdx + 2u] > outRgba[nearIdx + 2u] && outRgba[farIdx + 2u] > 132u,
                     "j_depth_fog tints far 3D pixels toward FOGCOL blue while keeping near cleaner");

            // 6. Shallow <2.5% (1.6%) 16x8 staircase at 4x scale (256x256, scale=4) stays zero-darkened,
            //    while gentle 3D slope at 4x scale still receives Tier 2 AO & contact shadows.
            {
                constexpr uint32_t w4 = 256u, h4 = 256u;
                std::vector<uint8_t> scene4(w4 * h4 * 4u, 128u);
                for (size_t i = 0; i < size_t(w4) * h4; ++i)
                    scene4[i * 4u + 3u] = 255u;
                ps2post::resetDefaults();
                ps2post::ao.store(static_cast<int>(ps2post::AoMode::Medium));
                ps2post::contactShadows.store(true);
                FramePacket pkt4 = stairPkt;
                pkt4.nativeWidth = 64u;
                pkt4.nativeHeight = 64u;
                pkt4.scale = 4u;
                std::vector<float> zShallow4x(w4 * h4, 0.250f);
                for (uint32_t y = 0; y < h4; ++y)
                    for (uint32_t x = 0; x < w4; ++x)
                        zShallow4x[size_t(y) * w4 + x] = (((x / 64u) + (y / 32u)) & 1u) ? 0.254f : 0.250f;
                outRgba.clear();
                t.IsTrue(vk.runPass(w4, h4, w4, h4, scene4, pkt4, true, outRgba, ow, oh, proc,
                                    nullptr, 0u, 0u, 0u, 0u, nullptr, nullptr, &zShallow4x) && proc,
                         "Tier 2 executes on shallow 1.6% 16x8 staircase at 4x scale");
                bool shallowClean = true;
                for (size_t i = 0; i < size_t(w4) * h4 && shallowClean; ++i)
                    if (outRgba[i * 4u] != 128u || outRgba[i * 4u + 1u] != 128u || outRgba[i * 4u + 2u] != 128u)
                        shallowClean = false;
                t.IsTrue(shallowClean, "Tier 2 filter rejects shallow <2.5% 16x8 seams at 4x scale");

                // Gentle 0.0025-per-PS2-pixel continuous crease at 4x scale -> still shaded by Tier 2 + GTAO!
                std::vector<float> zCrease4x(w4 * h4, 0.0f);
                for (uint32_t y = 0; y < h4; ++y)
                    for (uint32_t x = 0; x < w4; ++x)
                    {
                        const float ps2x = static_cast<float>(x) * 0.25f;
                        const float ps2y = static_cast<float>(y) * 0.25f;
                        const float dx = ps2x - 32.0f;
                        zCrease4x[size_t(y) * w4 + x] = 0.22f + 0.0020f * ps2y + 0.0018f * std::abs(dx);
                    }
                outRgba.clear();
                t.IsTrue(vk.runPass(w4, h4, w4, h4, scene4, pkt4, true, outRgba, ow, oh, proc,
                                    nullptr, 0u, 0u, 0u, 0u, nullptr, nullptr, &zCrease4x) && proc,
                         "Tier 2 executes on gentle 3D crease at 4x scale");
                bool creaseShaded = false;
                for (uint32_t y = 112u; y <= 144u && !creaseShaded; ++y)
                    for (uint32_t x = 112u; x <= 144u && !creaseShaded; ++x)
                        if (outRgba[(size_t(y) * w4 + x) * 4u] < 126u)
                            creaseShaded = true;
                t.IsTrue(creaseShaded, "Tier 2 preserves continuous gentle 3D shading at 4x scale");
            }

            // 7. Shadow Hearts 16383.5-scaled GsScreen projection inside Z24:
            //    distant Z_gs=8 (<1e-6 * Z24) must NOT clip to sky, and nearZ=10..farZ=32000 must not saturate near fog.
            {
                ps2post::resetDefaults();
                ps2post::debugDepth.store(static_cast<int>(ps2post::DebugDepthMode::LinearZ));
                FramePacket shPkt = ovPkt;
                shPkt.camera.proj[10] = -4.12113f;
                shPkt.camera.proj[11] = 1.0f;
                shPkt.camera.proj[14] = 163876.21f;
                shPkt.camera.proj[15] = 0.0f;
                shPkt.camera.nearZ = 10.0f;
                shPkt.camera.farZ = 32000.0f;
                std::vector<float> zSh(w * h, 8.0f / 16777215.0f);
                for (uint32_t y = 0; y < h; ++y)
                    for (uint32_t x = 0; x < w; ++x)
                        zSh[size_t(y) * w + x] = (x < w / 2u) ? (13650.0f / 16777215.0f) : (8.0f / 16777215.0f);
                outRgba.clear();
                t.IsTrue(vk.runPass(w, h, w, h, scene, shPkt, true, outRgba, ow, oh, proc,
                                    nullptr, 0u, 0u, 0u, 0u, nullptr, nullptr, &zSh) && proc,
                         "16383.5-scaled Z24 GsScreen debug runs cleanly");
                const uint8_t distDbg = outRgba[(size_t(h / 2u) * w + w - 4u) * 4u + 2u];
                t.IsTrue(distDbg > 0u, "Distant Z_gs=8 in 16383.5-scaled Z24 is not sky-clipped to 0");

                ps2post::resetDefaults();
                ps2post::depthFog.store(true);
                shPkt.fogEnabled = true;
                shPkt.fogR = 0.0f;
                shPkt.fogG = 0.0f;
                shPkt.fogB = 1.0f;
                outRgba.clear();
                t.IsTrue(vk.runPass(w, h, w, h, scene, shPkt, true, outRgba, ow, oh, proc,
                                    nullptr, 0u, 0u, 0u, 0u, nullptr, nullptr, &zSh) && proc,
                         "16383.5-scaled Z24 GsScreen fog runs cleanly");
                const uint8_t nearBlue = outRgba[(size_t(h / 2u) * w + 4u) * 4u + 2u];
                const uint8_t farBlue = outRgba[(size_t(h / 2u) * w + w - 4u) * 4u + 2u];
                t.IsTrue(nearBlue <= 130u && farBlue > nearBlue + 20u,
                         "16383.5-scaled Z24 fog keeps foreground clear while fogging distant geometry");
            }

            // 8. Unoccluded 45-degree sloped 3D plane stays un-darkened (~128) in fixed GTAO hemisphere integration.
            {
                ps2post::resetDefaults();
                ps2post::ao.store(static_cast<int>(ps2post::AoMode::High));
                FramePacket clipPkt = ovPkt;
                clipPkt.camera.depthProjKind = GSDepthProjKind::Clip0To1;
                clipPkt.camera.nearZ = 1.0f;
                clipPkt.camera.farZ = 100.0f;
                clipPkt.camera.proj[0] = 1.37f;
                clipPkt.camera.proj[5] = 1.82f;
                clipPkt.camera.proj[10] = 1.0f / 99.0f;
                clipPkt.camera.proj[11] = 1.0f;
                clipPkt.camera.proj[14] = 100.0f / 99.0f;
                clipPkt.camera.proj[15] = 0.0f;
                std::vector<float> zSlope(w * h, 0.2f);
                for (uint32_t y = 0; y < h; ++y)
                    for (uint32_t x = 0; x < w; ++x)
                    {
                        const float eye = 4.0f + 0.08f * static_cast<float>(x) + 0.05f * static_cast<float>(y);
                        zSlope[size_t(y) * w + x] = (100.0f / (99.0f * eye)) + (1.0f / 99.0f);
                    }
                outRgba.clear();
                t.IsTrue(vk.runPass(w, h, w, h, scene, clipPkt, true, outRgba, ow, oh, proc,
                                    nullptr, 0u, 0u, 0u, 0u, nullptr, nullptr, &zSlope) && proc,
                         "Clip0To1 tilted plane executes GTAO cleanly");
                const uint8_t slopedPx = outRgba[(size_t(h / 2u) * w + w / 2u) * 4u];
                t.IsTrue(slopedPx >= 120u,
                         "Fixed GTAO horizon integration does not darken unoccluded tilted 3D planes");
            }

            // 9. Etapa J.3/J.4: Tier 1 ETE depth (4:3 anchor_x vs 16:9 wide_w) + j_relight_2d_shadow + Transition Tier 3 bypass
            //    + 100% 3D battle scene directional/point light shading.
            {
                ps2post::resetDefaults();
                ps2post::sceneLighting.store(true);
                ps2post::ao.store(static_cast<int>(ps2post::AoMode::Medium));
                ps2post::tonemap.store(static_cast<int>(ps2post::TonemapMode::Aces));

                auto ete = std::make_shared<GSEteDepthMap>();
                ete->key = 0x123456789ABCDEF0ull;
                ete->depthFormat = 0u; // Png16 R16_UNORM
                ete->width = 64u;
                ete->height = 64u;
                ete->origW = 32u;
                ete->origH = 32u;
                ete->wideW = 64u;
                ete->anchorX = 16u;
                ete->depthScale = 100.0f;
                ete->depthBias = 10.0f;
                ete->depthData.resize(size_t(64u) * 64u * 2u, 0u);
                for (uint32_t y = 0u; y < 64u; ++y)
                {
                    for (uint32_t x = 0u; x < 64u; ++x)
                    {
                        const uint16_t val = static_cast<uint16_t>((x * 65535u) / 63u);
                        const size_t idx = (size_t(y) * 64u + x) * 2u;
                        ete->depthData[idx + 0u] = static_cast<uint8_t>(val & 0xFFu);
                        ete->depthData[idx + 1u] = static_cast<uint8_t>(val >> 8u);
                    }
                }

                GSSceneLight lt2d{};
                lt2d.u = 0.5f;
                lt2d.v = 0.5f;
                lt2d.radius2d = 0.15f;
                lt2d.intensity = 2.0f;
                lt2d.r = 1.0f;
                lt2d.g = 0.85f;
                lt2d.b = 0.5f;
                lt2d.origW = 32u;
                lt2d.origH = 32u;
                lt2d.wideW = 64u;
                lt2d.anchorX = 16u;
                lt2d.flags = kSceneLightPoint2d3d | kSceneLightHas2d;

                FramePacket etePkt = ovPkt;
                etePkt.depth.valid = true;
                etePkt.depth.width = w;
                etePkt.depth.height = h;
                etePkt.drawTagMask = kDrawTagBackgroundMask | kDrawTagSceneMask;
                etePkt.widescreen2dBackdrop = true;
                etePkt.eteDepth = ete;
                etePkt.sceneLights = {lt2d};

                const auto j3Names = vk.fg.activePassNames(etePkt);
                const std::vector<std::string> expJ3{"j_depth_prepare", "j_relight_2d_shadow", "j_gtao", "tonemap"};
                t.IsTrue(j3Names == expJ3, "J.3 pass order places j_relight_2d_shadow between j_depth_prepare and j_gtao");

                // Tier 3: Transition tag bypasses all J passes.
                FramePacket transPkt = etePkt;
                transPkt.drawTagMask |= kDrawTagTransitionMask;
                t.IsTrue(vk.fg.activePassNames(transPkt) == std::vector<std::string>{"tonemap"},
                         "Tier 3: kDrawTagTransitionMask bypasses all J passes");

                // Execute j_relight_2d_shadow on Tier 1 ETE backdrop (center brightens near light u=0.5, v=0.5 vs corner).
                ps2post::ao.store(static_cast<int>(ps2post::AoMode::Off));
                ps2post::tonemap.store(static_cast<int>(ps2post::TonemapMode::Off));
                std::vector<float> zEmpty(w * h, 0.0f);
                outRgba.clear();
                t.IsTrue(vk.runPass(w, h, w, h, scene, etePkt, true, outRgba, ow, oh, proc,
                                    nullptr, 0u, 0u, 0u, 0u, nullptr, nullptr, &zEmpty) && proc,
                         "Tier 1 ETE depth + j_relight_2d_shadow runs cleanly even when GS Z is 0 (16:9 wings)");
                const uint8_t centerR = outRgba[(size_t(h / 2u) * w + (w / 2u)) * 4u];
                const uint8_t cornerR = outRgba[(size_t(2u) * w + 2u) * 4u];
                t.IsTrue(centerR > cornerR + 8u && centerR > 135u,
                         "j_relight_2d_shadow illuminates around ETE light (u,v) while keeping far corner unchanged");

                // 100% 3D battle scene (sceneClass=1, no ETE depth) with directional GsxLight shades curved 3D dome.
                FramePacket btlPkt = ovPkt;
                btlPkt.depth.valid = true;
                btlPkt.depth.width = w;
                btlPkt.depth.height = h;
                btlPkt.drawTagMask = kDrawTagSceneMask; // pure 3D battle arena
                btlPkt.camera.view[0] = 1.0f;
                btlPkt.camera.view[5] = 1.0f;
                btlPkt.camera.view[10] = 1.0f;
                btlPkt.camera.view[15] = 1.0f;
                GSSceneLight dirLt{};
                dirLt.posX = 0.0f;
                dirLt.posY = 0.0f;
                dirLt.posZ = -1.0f;
                dirLt.intensity = 1.5f;
                dirLt.r = 1.0f;
                dirLt.g = 0.9f;
                dirLt.b = 0.7f;
                dirLt.flags = kSceneLightDirectional | kSceneLightHas3d;
                btlPkt.sceneLights = {dirLt};
                outRgba.clear();
                t.IsTrue(vk.runPass(w, h, w, h, scene, btlPkt, true, outRgba, ow, oh, proc,
                                    nullptr, 0u, 0u, 0u, 0u, nullptr, nullptr, &zDome) && proc,
                         "100% 3D battle scene directional light pass runs cleanly");
                const uint8_t domeR = outRgba[(size_t(h / 2u) * w + (w / 2u)) * 4u];
                t.IsTrue(domeR > 135u, "100% 3D battle scene directional light brightens lit 3D dome face");

                // ETE depth without GS depthOverride (forward-Z default isReverseZ=false) must NOT be hidden by dummy near-plane.
                FramePacket eteOnlyPkt = etePkt;
                eteOnlyPkt.depth.valid = false;
                eteOnlyPkt.depth.isReverseZ = false;
                eteOnlyPkt.widescreen2dBackdrop = false; // also exercise 4:3 crop remap (anchorX=16, origW=32, wideW=64)
                outRgba.clear();
                t.IsTrue(vk.runPass(w, h, w, h, scene, eteOnlyPkt, true, outRgba, ow, oh, proc,
                                    nullptr, 0u, 0u, 0u, 0u, nullptr, nullptr, nullptr) && proc,
                         "Tier 1 ETE depth without GS depthOverride (4:3 crop, isReverseZ=false) runs cleanly");
                const uint8_t eteOnlyCenterR = outRgba[(size_t(h / 2u) * w + (w / 2u)) * 4u];
                const uint8_t eteOnlyCornerR = outRgba[(size_t(2u) * w + 2u) * 4u];
                t.IsTrue(eteOnlyCenterR > eteOnlyCornerR + 8u && eteOnlyCenterR > 135u,
                         "ETE depth without GS depthOverride illuminates remapped 4:3 center");

                // 3D point light far behind camera (vz < 0) must NOT mirror forward to brighten the dome.
                FramePacket behindPkt = btlPkt;
                GSSceneLight behindLt{};
                behindLt.posX = 0.0f;
                behindLt.posY = 0.0f;
                behindLt.posZ = -50.0f;
                behindLt.radius3d = 5.0f;
                behindLt.intensity = 3.0f;
                behindLt.r = 1.0f;
                behindLt.g = 1.0f;
                behindLt.b = 1.0f;
                behindLt.flags = kSceneLightHas3d | kSceneLight3dAccent;
                behindPkt.sceneLights = {behindLt};
                outRgba.clear();
                t.IsTrue(vk.runPass(w, h, w, h, scene, behindPkt, true, outRgba, ow, oh, proc,
                                    nullptr, 0u, 0u, 0u, 0u, nullptr, nullptr, &zDome) && proc,
                         "3D point light behind camera runs cleanly");
                const uint8_t behindDomeR = outRgba[(size_t(h / 2u) * w + (w / 2u)) * 4u];
                t.IsTrue(behindDomeR <= 132u, "3D point light behind camera does not mirror forward");
            }
        });

        tc.Run("FrameGraph fresh=false preserves adaptive deinterlace history and HDR dynamic exposure", [](TestCase &t)
        {
            PostStateGuard guard;
            VkTestRunner vk;
            if (!vk.init())
                return;

            // 1. Adaptive deinterlace: interpolated subframes (fresh=false) must not clobber field history parity.
            {
                const uint32_t w = 8u, h = 8u;
                std::vector<uint8_t> progDark(size_t(w) * h * 4u, 0u);
                std::vector<uint8_t> progBright(size_t(w) * h * 4u, 200u);
                std::vector<uint8_t> interpImg(size_t(w) * h * 4u, 100u);
                for (size_t i = 0u; i < size_t(w) * h; ++i)
                {
                    progDark[i * 4u + 3u] = 255u;
                    progBright[i * 4u + 3u] = 255u;
                    interpImg[i * 4u + 3u] = 255u;
                }
                const auto f0 = makeInterlacedFieldImage(w, h, 1u, 0u, progDark);
                const auto f1 = makeInterlacedFieldImage(w, h, 1u, 1u, progBright);

                ps2post::deinterlace.store(static_cast<int>(ps2post::DeinterlaceMode::Adaptive));
                FramePacket pkt{};
                pkt.nativeWidth = w;
                pkt.nativeHeight = h;
                pkt.scale = 1u;
                pkt.fieldMode = true;

                std::vector<uint8_t> out;
                uint32_t ow = 0u, oh = 0u;
                bool proc = false;

                pkt.vsyncTick = 1ull;
                pkt.oddField = false;
                t.IsTrue(vk.runPass(w, h, w, h, f0, pkt, true, out, ow, oh, proc) && proc, "field 0 passes");

                pkt.vsyncTick = 2ull;
                pkt.oddField = true;
                t.IsTrue(vk.runPass(w, h, w, h, f1, pkt, true, out, ow, oh, proc) && proc, "field 1 passes");

                // Interpolated subframes pass fresh=false twice with same packet metadata.
                for (int sub = 0; sub < 2; ++sub)
                    t.IsTrue(vk.runPass(w, h, w, h, interpImg, pkt, false, out, ow, oh, proc) && proc,
                             "interpolated subframe (fresh=false) passes");

                // Next real even field (parity 0) must still find odd field 1 (~200) in history and weave odd row >= 160.
                pkt.vsyncTick = 3ull;
                pkt.oddField = false;
                t.IsTrue(vk.runPass(w, h, w, h, f0, pkt, true, out, ow, oh, proc) && proc, "field 2 passes");
                const uint8_t oddRowVal = out[(size_t(1u) * w + 4u) * 4u];
                t.IsTrue(oddRowVal >= 160u,
                         "fresh=false subframes must preserve adaptive deinterlace history for next real field");
            }

            // 2. Dynamic HDR exposure adaptation: fresh=false subframes reuse previous adaptation without advancing it.
            {
                ps2post::resetDefaults();
                ps2post::hdrActive.store(true);
                ps2post::hdrPaperNits.store(160);
                ps2post::hdrPeakNits.store(800);
                ps2post::hdrContrast.store(static_cast<int>(ps2post::HdrContrast::High));
                ps2post::hdrLights.store(static_cast<int>(ps2post::HdrLights::High));
                ps2post::hdrDynamic.store(true);

                const uint32_t w = 32u, h = 24u;
                std::vector<uint8_t> darkScene(size_t(w) * h * 4u, 16u);
                std::vector<uint8_t> flashScene(size_t(w) * h * 4u, 255u);
                for (size_t i = 0u; i < size_t(w) * h; ++i)
                {
                    darkScene[i * 4u + 3u] = 255u;
                    flashScene[i * 4u + 3u] = 255u;
                }
                FramePacket pkt{};
                pkt.nativeWidth = w;
                pkt.nativeHeight = h;
                pkt.scale = 1u;
                pkt.drawTagMask = kDrawTagSceneMask;
                pkt.hdrLights.push_back({0.0f, 0.0f, 1.0f, 1.0f});

                std::vector<uint8_t> dummy8;
                std::vector<float> outDark, outSub1, outSub4;
                VkFormat outFmt = VK_FORMAT_UNDEFINED;
                uint32_t ow = 0u, oh = 0u;
                bool proc = false;

                t.IsTrue(vk.runPass(w, h, w, h, darkScene, pkt, true, dummy8, ow, oh, proc,
                                    nullptr, 0u, 0u, 0u, 0u, &outDark, &outFmt) && proc,
                         "initial fresh=true HDR frame seeds dynamic adaptation");

                t.IsTrue(vk.runPass(w, h, w, h, flashScene, pkt, false, dummy8, ow, oh, proc,
                                    nullptr, 0u, 0u, 0u, 0u, &outSub1, &outFmt) && proc,
                         "first fresh=false HDR subframe runs");
                for (int sub = 0; sub < 3; ++sub)
                {
                    t.IsTrue(vk.runPass(w, h, w, h, flashScene, pkt, false, dummy8, ow, oh, proc,
                                        nullptr, 0u, 0u, 0u, 0u, &outSub4, &outFmt) && proc,
                             "repeated fresh=false HDR subframe runs");
                }
                const size_t cIdx = (size_t(h / 2u) * w + (w / 2u)) * 4u;
                t.IsTrue(std::fabs(outSub1[cIdx] - outSub4[cIdx]) < 1e-4f,
                         "fresh=false subframes must not advance dynamic HDR exposure adaptation");
            }
        });
    });
}
