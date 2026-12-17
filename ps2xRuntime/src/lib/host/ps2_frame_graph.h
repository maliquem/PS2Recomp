#pragma once

#include "ps2_postprocess.h"
#include "runtime/gs/gs_types.h"

#include <vulkan/vulkan.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace ps2vk
{
    struct FrameGraphOutput
    {
        VkImage image = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        uint32_t width = 0u;
        uint32_t height = 0u;
        bool processed = false; // false when all passes were bypassed (Regra 1 zero-cost exact parity)
        VkFormat format = VK_FORMAT_R8G8B8A8_UNORM;
    };

    // Optional intermediate pass references captured when --qa-dump is active (zero cost when nullptr).
    struct FrameGraphQaSnapshot
    {
        bool preUiValid = false;
        VkImage preUiImage = VK_NULL_HANDLE;
        VkImageLayout preUiLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        uint32_t preUiWidth = 0u;
        uint32_t preUiHeight = 0u;
        VkFormat preUiFormat = VK_FORMAT_R8G8B8A8_UNORM;
        bool uiComposeRan = false;

        bool eyeDepthValid = false;
        VkImage eyeDepthImage = VK_NULL_HANDLE;
        VkImageLayout eyeDepthLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        uint32_t eyeDepthWidth = 0u;
        uint32_t eyeDepthHeight = 0u;
        VkFormat eyeDepthFormat = VK_FORMAT_R32_SFLOAT;
        float depthNear = 0.5f;
        float depthFar = 50.0f;
        bool depthReverseZ = false;

        bool normalClassValid = false;
        VkImage normalClassImage = VK_NULL_HANDLE;
        VkImageLayout normalClassLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        uint32_t normalClassWidth = 0u;
        uint32_t normalClassHeight = 0u;

        bool aoRawValid = false;
        VkImage aoRawImage = VK_NULL_HANDLE;
        VkImageLayout aoRawLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        uint32_t aoRawWidth = 0u;
        uint32_t aoRawHeight = 0u;

        bool depthFogRan = false;
        uint32_t fogSceneClass = 0u;
        float fogNearZ = 0.5f;
        float fogFarZ = 50.0f;
        float fogStrength = 0.30f;
    };

    struct FrameGraphImageRef
    {
        VkImage image = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        uint32_t width = 0u;
        uint32_t height = 0u;
        VkFormat format = VK_FORMAT_R8G8B8A8_UNORM;
    };

    struct FramePassContext
    {
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        uint32_t srcWidth = 0u;
        uint32_t srcHeight = 0u;
        uint32_t targetWidth = 0u;
        uint32_t targetHeight = 0u;
        const FramePacket &packet;
        bool fresh = false;
        VkImageView uiView = VK_NULL_HANDLE;
        VkImageView depthOverride = VK_NULL_HANDLE;
    };

    struct FramePass
    {
        std::string name;
        bool readsSampled = false;
        std::function<bool(const FramePacket &)> isEnabled;
        std::function<void(const FramePassContext &, uint32_t &outW, uint32_t &outH)> outputExtent;
        std::function<bool(const FramePassContext &, const FrameGraphImageRef &src, const FrameGraphImageRef &dst)> record;
        std::function<VkFormat(const FramePassContext &, VkFormat srcFormat)> outputFormat = nullptr;
    };

    // Modular Vulkan compute frame graph with lazy per-pass allocation and ping-pong targets.
    // Built-in order: deinterlace -> tonemap -> fxaa -> cas -> crt -> color_grade -> hdr_scene -> ui_compose.
    // When no pass is active, execute() returns the untouched input immediately with zero GPU cost.
    class FrameGraph
    {
    public:
        FrameGraph();
        ~FrameGraph();

        FrameGraph(const FrameGraph &) = delete;
        FrameGraph &operator=(const FrameGraph &) = delete;

        bool init(const GSHostGpuContext &ctx);
        void shutdown();

        // Registers an additional pluggable pass at the end (or before a named pass if found).
        void registerPass(FramePass pass, const char *insertBefore = nullptr);
        // Call when an externally owned input image/view (e.g. presenter scene) was recreated.
        void notifyInputRecreated();
        // Optional callback invoked before destroying live GPU resources mid-stream (e.g. presenter waitAllFences).
        void setWaitIdleCallback(std::function<void()> cb);

        // Returns ordered names of passes that will run for `packet` under current ps2post settings.
        std::vector<std::string> activePassNames(const FramePacket &packet) const;
        // True when the first active pass reads the input image as a STORAGE_IMAGE (needs STORAGE_BIT).
        bool inputNeedsStorage(const FramePacket &packet) const;

        // `inputImage` must be in VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL; on return both `inputImage`
        // and the returned output image are in VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL.
        FrameGraphOutput execute(VkCommandBuffer cmd,
                                 VkImage inputImage,
                                 VkImageView inputView,
                                 uint32_t inWidth,
                                 uint32_t inHeight,
                                 uint32_t targetWidth,
                                 uint32_t targetHeight,
                                 const FramePacket &packet,
                                 bool fresh,
                                 VkImageView uiView = VK_NULL_HANDLE,
                                 VkImageView depthOverride = VK_NULL_HANDLE,
                                 bool inputHasStorage = true,
                                 uint32_t frameSlot = 0u,
                                 FrameGraphQaSnapshot *qaOut = nullptr);

    private:
        struct Impl;
        std::unique_ptr<Impl> m;
    };
} // namespace ps2vk
