#include "MiniTest.h"
#include "host/ps2_vk_presenter.h"
#include "ps2_postprocess.h"
#include "runtime/gs/gs_backend.h"
#include "runtime/gs/gs_frontend.h"
#include "runtime/gs/gs_types.h"
#include "runtime/gs/gs_vulkan_backend.h"
#include "runtime/ps2_memory.h"

#include <cmath>
#include <cstring>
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
            GSCameraData testCam{};
            testCam.view[0] = 1.0f;
            testCam.proj[0] = 2.5f;
            testCam.viewport[2] = 640.0f;
            testCam.viewport[3] = 448.0f;
            testCam.valid = true;
            gs.setFrameCamera(testCam);
            gs.setFrameContentAspect(16.0f / 9.0f);
            const uint64_t prevFrames = gs.frameCount();
            FramePacket progPkt{};
            t.IsTrue(gs.latchHostFramePacketGpu(0u, progPkt, false, 9ull), "progressive FramePacket must succeed");
            t.Equals(gs.frameCount(), prevFrames + 1u, "latch must increment GS frameCount");
            t.Equals(progPkt.smode2, 0x3ull, "FramePacket must preserve progressive SMODE2=0x3");
            t.IsFalse(progPkt.fieldMode, "INT=1, FFMD=1 must set fieldMode=false");
            t.IsTrue(progPkt.camera.valid, "FramePacket must latch valid GSCameraData");
            t.IsTrue(progPkt.camera.clipSpace, "FramePacket camera defaults to clipSpace=true");
            t.IsTrue(std::fabs(progPkt.camera.proj[0] - 2.5f) < 1e-4f, "FramePacket must copy latched camera proj[0]");
            t.IsTrue(std::fabs(progPkt.contentAspect - (16.0f / 9.0f)) < 1e-4f, "FramePacket must copy contentAspect");

            // A subsequent non-movie frame without setFrameCamera() must not reuse stale camera matrices.
            FramePacket noCamPkt{};
            t.IsTrue(gs.latchHostFramePacketGpu(0u, noCamPkt, false, 10ull), "second FramePacket must succeed");
            t.IsFalse(noCamPkt.camera.valid, "camera must clear after latch so 2D frames do not read stale 3D matrices");

            // Movie frames present at 1x, carry movie=true, and reset camera / widescreen aspect.
            FramePacket moviePkt{};
            t.IsTrue(gs.latchHostFramePacketGpu(448u, moviePkt, true, 8ull), "movie FramePacket must succeed");
            t.IsTrue(moviePkt.movie, "movie flag must propagate");
            t.Equals(moviePkt.scale, 1u, "movie frame falls back to scale 1");
            t.IsFalse(moviePkt.oddField, "even vsyncTick must flag oddField=false");
            t.IsFalse(moviePkt.camera.valid, "movie frame must clear latched camera");
            t.IsTrue(std::fabs(moviePkt.contentAspect - (4.0f / 3.0f)) < 1e-4f, "movie frame must reset contentAspect to 4:3");
        });

        tc.Run("AspectMode helpers, letterboxAspect, computeUiAnchorRect, and setDrawTagXScale", [](TestCase &t)
        {
            ps2post::resetDefaults();
            t.IsTrue(ps2post::aspectByName("auto") == ps2post::AspectMode::Auto, "parse auto");
            t.IsTrue(ps2post::aspectByName("4:3") == ps2post::AspectMode::FourThree, "parse 4:3");
            t.IsTrue(ps2post::aspectByName("16:9") == ps2post::AspectMode::SixteenNine, "parse 16:9");
            t.IsTrue(ps2post::aspectByName("21:9") == ps2post::AspectMode::TwentyOneNine, "parse 21:9");
            t.IsTrue(ps2post::aspectByName("unknown") == ps2post::AspectMode::Auto, "unknown falls back to Auto");

            ps2post::hostWindowAspect.store(16.0f / 9.0f, std::memory_order_relaxed);
            t.IsTrue(std::fabs(ps2post::resolveTargetAspect() - (16.0f / 9.0f)) < 1e-4f, "Auto follows 16:9 window");
            t.IsTrue(ps2post::isWidescreenRequested(), "16:9 Auto requests widescreen");
            t.IsTrue(ps2post::isUiSeparationActive(), "SeparateUI Auto activates for widescreen");

            ps2post::hostWindowAspect.store(1.0f, std::memory_order_relaxed);
            t.IsTrue(std::fabs(ps2post::resolveTargetAspect() - (4.0f / 3.0f)) < 1e-4f, "Auto clamps narrow window to 4:3");
            t.IsFalse(ps2post::isWidescreenRequested(), "4:3 clamped Auto does not request widescreen");

            ps2post::aspectMode.store(static_cast<int>(ps2post::AspectMode::TwentyOneNine), std::memory_order_relaxed);
            t.IsTrue(std::fabs(ps2post::resolveTargetAspect() - (21.0f / 9.0f)) < 1e-4f, "21:9 resolves 21/9");
            ps2post::widescreenSupported.store(false, std::memory_order_relaxed);
            t.IsTrue(std::fabs(ps2post::resolveTargetAspect() - (4.0f / 3.0f)) < 1e-4f,
                     "resolveTargetAspect forces 4:3 when widescreenSupported is false");
            ps2post::widescreenSupported.store(true, std::memory_order_relaxed);

            const OutputRect r169 = letterboxAspect(1920.0f, 1080.0f, 16.0f / 9.0f);
            t.IsTrue(std::fabs(r169.x) < 0.5f && std::fabs(r169.y) < 0.5f &&
                         std::fabs(r169.w - 1920.0f) < 0.5f && std::fabs(r169.h - 1080.0f) < 0.5f,
                     "16:9 fills 1920x1080");
            const OutputRect r43 = letterboxAspect(1920.0f, 1080.0f, 4.0f / 3.0f);
            t.IsTrue(std::fabs(r43.x - 240.0f) < 0.5f && std::fabs(r43.w - 1440.0f) < 0.5f,
                     "4:3 pillarboxes in 1920x1080");

            float anchor43[4]{};
            computeUiAnchorRect(4.0f / 3.0f, anchor43);
            t.IsTrue(std::fabs(anchor43[0]) < 1e-4f && std::fabs(anchor43[2] - 1.0f) < 1e-4f,
                     "4:3 anchorRect covers full normalized rect");
            float anchor169[4]{};
            computeUiAnchorRect(16.0f / 9.0f, anchor169);
            t.IsTrue(std::fabs(anchor169[0] - 0.125f) < 1e-4f && std::fabs(anchor169[2] - 0.75f) < 1e-4f &&
                         std::fabs(anchor169[3] - 1.0f) < 1e-4f,
                     "16:9 anchorRect centers 4:3 width (0.75 at x0=0.125)");

            // Verify GS::setDrawTagXScale scales Background primitives horizontally around centerPx.
            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            GSRegisters regs{};
            regs.pmode = 0x1ull;
            regs.dispfb1 = 0ull | (3ull << 9u);
            regs.display1 = (191ull << 32u) | (63ull << 44u);
            regs.smode2 = 0x3ull;

            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), &regs);
            gs.setDrawTagXScale(GSDrawTag::Background, 0.5f, 80.0f);

            const uint8_t prevTag = g_gsDrawTag.tag;
            const bool prevExp = g_gsDrawTag.explicitTag;
            g_gsDrawTag.tag = static_cast<uint8_t>(GSDrawTag::Background);
            g_gsDrawTag.explicitTag = true;

            auto write64 = [](uint8_t *p, uint64_t v) { std::memcpy(p, &v, 8u); };
            std::vector<uint8_t> gif(10u * 16u, 0u);
            write64(gif.data() + 0, 9ull | (1ull << 15u) | (1ull << 60u));
            write64(gif.data() + 8, 0xEull);
            auto emitAD = [&](size_t idx, uint64_t val, uint64_t reg) {
                write64(gif.data() + (1u + idx) * 16u, val);
                write64(gif.data() + (1u + idx) * 16u + 8u, reg);
            };
            emitAD(0, 0ull | (3ull << 16u) | (0ull << 24u), 0x4Cu);                    // FRAME_1 (fbp=0, fbw=3, PSMCT32)
            emitAD(1, 100ull | (1ull << 32u), 0x4Eu);                                   // ZBUF_1 (zbp=100, zmsk=1)
            emitAD(2, (2048ull << 4u) | (uint64_t{2048ull << 4u} << 32u), 0x18u);        // XYOFFSET_1 (2048, 2048)
            emitAD(3, 0ull | (191ull << 16u) | (0ull << 32u) | (63ull << 48u), 0x40u);  // SCISSOR_1
            emitAD(4, (1ull << 16u) | (1ull << 17u), 0x47u);                            // TEST_1 (ZTE=1, ZTST=ALWAYS)
            emitAD(5, 6ull, 0x00u);                                                     // PRIM = SPRITE (untextured)
            emitAD(6, 0x800000FFull, 0x01u);                                            // RGBAQ red
            emitAD(7, (2048ull << 4u) | (uint64_t{2048ull << 4u} << 16u), 0x05u);       // XYZ2 (0,0) -> scaled to x=40
            emitAD(8, ((2048ull + 160ull) << 4u) | (uint64_t{(2048ull + 64ull) << 4u} << 16u), 0x05u); // (160,64) -> x=120
            gs.processGIFPacket(gif.data(), static_cast<uint32_t>(gif.size()));

            g_gsDrawTag.tag = prevTag;
            g_gsDrawTag.explicitTag = prevExp;

            std::vector<uint8_t> rgba;
            uint32_t fw = 0u, fh = 0u;
            const uint64_t prevCpuFrames = gs.frameCount();
            gs.latchHostPresentationFrame(0u);
            t.Equals(gs.frameCount(), prevCpuFrames + 1u, "CPU latchHostPresentationFrame must increment frameCount");
            t.IsTrue(gs.copyLatchedHostPresentationFrame(rgba, fw, fh), "copy CPU scaled frame");
            t.Equals(fw, 192u, "scaled test frame width");
            const size_t y = 32u;
            t.Equals(rgba[(y * fw + 20u) * 4u + 0u], static_cast<uint8_t>(0u), "pillar left at x=20 untouched");
            t.Equals(rgba[(y * fw + 80u) * 4u + 0u], static_cast<uint8_t>(255u), "scaled sprite center at x=80 drawn");
            t.Equals(rgba[(y * fw + 140u) * 4u + 0u], static_cast<uint8_t>(0u), "pillar right at x=140 untouched");

            ps2post::resetDefaults();
        });

        tc.Run("Etapa J contracts (GSDepthProjKind, depth, fog, bgSceneKey) and Regra 1 env parsing", [](TestCase &t)
        {
            ps2post::resetDefaults();
            t.IsTrue(!ps2post::isDepthEffectActive(), "Regra 1: all J depth options must default to Off");

            GSGpuFrame gpu{};
            gpu.buffer = 0x1000ull;
            gpu.width = 640u;
            gpu.height = 448u;
            gpu.depthBuffer = 0x2000ull;
            gpu.depthWidth = 640u;
            gpu.depthHeight = 448u;
            gpu.depthZpsm = GS_PSM_Z24;
            gpu.depthValid = true;
            gpu.depthReverseZ = true;
            gpu.bgSceneKey = 0xABCDEF0123456789ull;
            gpu.fogR = 0.25f;
            gpu.fogG = 0.50f;
            gpu.fogB = 0.75f;
            gpu.fogEnabled = true;
            gpu.widescreen2dBackdrop = true;
            gpu.camera.valid = true;
            gpu.camera.clipSpace = true;
            gpu.camera.depthProjKind = GSDepthProjKind::GsScreen;

            const FramePacket pkt = FramePacket::fromGpuFrame(gpu);
            t.IsTrue(pkt.depth.valid, "FramePacket::fromGpuFrame copies valid depth flag");
            t.Equals(pkt.depth.buffer, gpu.depthBuffer, "FramePacket::depth.buffer propagated");
            t.Equals(pkt.depth.width, 640u, "FramePacket::depth.width propagated");
            t.Equals(pkt.depth.height, 448u, "FramePacket::depth.height propagated");
            t.Equals(pkt.depth.zpsm, static_cast<uint32_t>(GS_PSM_Z24), "FramePacket::depth.zpsm propagated");
            t.IsTrue(pkt.depth.isReverseZ, "FramePacket::depth.isReverseZ propagated");
            t.Equals(pkt.bgSceneKey, gpu.bgSceneKey, "FramePacket::bgSceneKey propagated");
            t.IsTrue(pkt.fogEnabled && std::fabs(pkt.fogG - 0.50f) < 1e-5f, "FramePacket::fog propagated");
            t.IsTrue(pkt.widescreen2dBackdrop, "FramePacket::widescreen2dBackdrop propagated");
            t.Equals(static_cast<int>(pkt.camera.depthProjKind),
                     static_cast<int>(GSDepthProjKind::GsScreen),
                     "GSCameraData::depthProjKind propagated");

            gpu.depthValid = false;
            const FramePacket pktOff = FramePacket::fromGpuFrame(gpu);
            t.IsTrue(!pktOff.depth.valid && pktOff.depth.buffer == 0u,
                     "FramePacket::depth stays invalid when GSGpuFrame::depthValid is false");

            // Check PS2X_J_* env loading & resetDefaults().
#ifdef _WIN32
            _putenv_s("PS2X_J_AO", "high");
            _putenv_s("PS2X_J_DEPTH_FOG", "1");
            _putenv_s("PS2X_J_CONTACT_SHADOWS", "1");
            _putenv_s("PS2X_J_DEBUG_Z", "normals");
#else
            setenv("PS2X_J_AO", "high", 1);
            setenv("PS2X_J_DEPTH_FOG", "1", 1);
            setenv("PS2X_J_CONTACT_SHADOWS", "1", 1);
            setenv("PS2X_J_DEBUG_Z", "normals", 1);
#endif
            ps2post::loadFromUserConfig();
            t.Equals(ps2post::ao.load(), static_cast<int>(ps2post::AoMode::High), "PS2X_J_AO=high parsed");
            t.IsTrue(ps2post::depthFog.load(), "PS2X_J_DEPTH_FOG=1 parsed");
            t.IsTrue(ps2post::contactShadows.load(), "PS2X_J_CONTACT_SHADOWS=1 parsed");
            t.Equals(ps2post::debugDepth.load(), static_cast<int>(ps2post::DebugDepthMode::Normals),
                     "PS2X_J_DEBUG_Z=normals parsed");
            t.IsTrue(ps2post::isDepthEffectActive(), "isDepthEffectActive reflects enabled J options");
            t.IsTrue(ps2post::isUiSeparationActive(), "Auto separateUi activates when J depth effects are enabled");
#ifdef _WIN32
            _putenv_s("PS2X_J_AO", "");
            _putenv_s("PS2X_J_DEPTH_FOG", "");
            _putenv_s("PS2X_J_CONTACT_SHADOWS", "");
            _putenv_s("PS2X_J_DEBUG_Z", "");
#else
            unsetenv("PS2X_J_AO");
            unsetenv("PS2X_J_DEPTH_FOG");
            unsetenv("PS2X_J_CONTACT_SHADOWS");
            unsetenv("PS2X_J_DEBUG_Z");
#endif
            ps2post::resetDefaults();
            t.IsTrue(!ps2post::isDepthEffectActive(), "resetDefaults restores Regra 1 default-off J state");
        });
    });
}
