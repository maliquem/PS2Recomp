#include "MiniTest.h"
#include "ps2_postprocess.h"
#include "runtime/gs/gs_backend.h"
#include "runtime/gs/gs_frontend.h"
#include "runtime/gs/gs_types.h"
#include "runtime/gs/gs_vulkan_backend.h"
#include "runtime/ps2_memory.h"

#include <memory>
#include <vector>

// Isolated from Khronos <vulkan/vulkan.h> because GSVulkanBackend pulls in gs_vulkan_loader.h.
std::unique_ptr<GSRasterBackend> ps2testCreateVulkanBackend()
{
    return GSVulkanBackend::CreateIfAvailable();
}

void register_ps2_frame_packet_tests()
{
    MiniTest::Case("FramePacket", [](TestCase &tc)
    {
        tc.Run("GSGpuFrame and FramePacket carry video mode metadata and extensible hooks", [](TestCase &t)
        {
            auto vk = GSVulkanBackend::CreateIfAvailable();
            if (!vk)
                return;

            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            GSRegisters regs{};
            regs.pmode = 0x1ull;
            regs.dispfb1 = 10ull | (10ull << 9u) | (static_cast<uint64_t>(GS_PSM_CT32) << 15u);
            regs.display1 = (3ull << 23u) | ((320ull * 4ull - 1ull) << 32u) | (223ull << 44u);
            regs.smode2 = 0x1ull; // INT=1, FFMD=0 (field mode)

            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), &regs);
            gs.setRasterBackend(std::move(vk));
            gs.setRenderScale(2u, GSScaleMode::Sample);

            FramePacket pkt{};
            t.IsTrue(gs.latchHostFramePacketGpu(0u, pkt, false, 7ull), "latchHostFramePacketGpu must succeed");
            t.Equals(pkt.smode2, 0x1ull, "FramePacket must preserve SMODE2");
            t.Equals(pkt.vsyncTick, 7ull, "FramePacket must carry vsyncTick");
            t.Equals(pkt.nativeWidth, 320u, "FramePacket must record native PS2 width");
            t.Equals(pkt.nativeHeight, 224u, "FramePacket must record native PS2 height");
            t.Equals(pkt.scale, 2u, "FramePacket must record applied render scale");
            t.Equals(pkt.color.width, 640u, "scaled GPU frame width must equal native * scale");
            t.Equals(pkt.color.height, 448u, "scaled GPU frame height must equal native * scale");
            t.IsTrue(pkt.fieldMode, "INT=1, FFMD=0 must flag fieldMode=true");
            t.IsTrue(pkt.oddField, "odd vsyncTick must flag oddField=true");
            t.IsFalse(pkt.movie, "non-movie frame must set movie=false");
            t.IsFalse(pkt.depth.valid, "depth hook starts empty");
            t.IsFalse(pkt.ui.valid, "ui hook starts empty");
            t.IsFalse(pkt.uiMask.valid, "uiMask hook starts empty");
            t.IsFalse(pkt.motionVectors.valid, "motionVectors hook starts empty");
            t.IsFalse(pkt.camera.valid, "camera matrices hook starts empty");
            t.Equals(pkt.drawTagMask, 0u, "drawTagMask starts empty");

            // GSGpuFrame -> FramePacket::fromGpuFrame UI and DrawTag propagation
            GSGpuFrame gpuWithUi{};
            gpuWithUi.buffer = 0x1111ull;
            gpuWithUi.width = 640u;
            gpuWithUi.height = 448u;
            gpuWithUi.uiBuffer = 0x2222ull;
            gpuWithUi.uiWidth = 640u;
            gpuWithUi.uiHeight = 448u;
            gpuWithUi.uiFormat = 37u;
            gpuWithUi.uiValid = true;
            gpuWithUi.drawTagMask = kDrawTagSceneMask | kDrawTagUiMask;
            const FramePacket uiPkt = FramePacket::fromGpuFrame(gpuWithUi);
            t.IsTrue(uiPkt.ui.valid, "FramePacket::fromGpuFrame must propagate uiValid");
            t.Equals(uiPkt.ui.buffer, 0x2222ull, "FramePacket must copy uiBuffer");
            t.Equals(uiPkt.ui.width, 640u, "FramePacket must copy uiWidth");
            t.Equals(uiPkt.ui.height, 448u, "FramePacket must copy uiHeight");
            t.Equals(uiPkt.drawTagMask, kDrawTagSceneMask | kDrawTagUiMask, "FramePacket must copy drawTagMask");

            // SeparateUiMode and isUiSeparationActive() defaults and transitions
            ps2post::resetDefaults();
            t.IsFalse(ps2post::isUiSeparationActive(), "SeparateUI Auto is inactive with all Etapa D passes off");
            t.IsTrue(ps2post::separateUiByName("auto") == ps2post::SeparateUiMode::Auto, "parse auto");
            t.IsTrue(ps2post::separateUiByName("off") == ps2post::SeparateUiMode::Off, "parse off");
            t.IsTrue(ps2post::separateUiByName("on") == ps2post::SeparateUiMode::On, "parse on");
            ps2post::crt.store(true, std::memory_order_relaxed);
            t.IsTrue(ps2post::isUiSeparationActive(), "SeparateUI Auto activates when CRT is enabled");
            ps2post::separateUi.store(static_cast<int>(ps2post::SeparateUiMode::Off), std::memory_order_relaxed);
            t.IsFalse(ps2post::isUiSeparationActive(), "SeparateUI Off stays disabled even with CRT active");
            ps2post::resetDefaults();
            ps2post::separateUi.store(static_cast<int>(ps2post::SeparateUiMode::On), std::memory_order_relaxed);
            t.IsTrue(ps2post::isUiSeparationActive(), "SeparateUI On activates even when all post passes are off");
            ps2post::resetDefaults();

            // SMODE2 = 0x3 (INT=1, FFMD=1 progressive frame mode, as used by Shadow Hearts) -> fieldMode=false.
            regs.smode2 = 0x3ull;
            FramePacket progPkt{};
            t.IsTrue(gs.latchHostFramePacketGpu(0u, progPkt, false, 9ull), "progressive FramePacket must succeed");
            t.Equals(progPkt.smode2, 0x3ull, "FramePacket must preserve progressive SMODE2=0x3");
            t.IsFalse(progPkt.fieldMode, "INT=1, FFMD=1 must set fieldMode=false");

            // Movie frames present at 1x and carry movie=true.
            FramePacket moviePkt{};
            t.IsTrue(gs.latchHostFramePacketGpu(448u, moviePkt, true, 8ull), "movie FramePacket must succeed");
            t.IsTrue(moviePkt.movie, "movie flag must propagate");
            t.Equals(moviePkt.scale, 1u, "movie frame falls back to scale 1");
            t.IsFalse(moviePkt.oddField, "even vsyncTick must flag oddField=false");
        });
    });
}
