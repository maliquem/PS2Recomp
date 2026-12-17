#include "ps2_host_sdl.h"
#include "ps2_input.h"
#include "ps2_menu_host.h"
#include "ps2_menu.h"
#include "ps2_game_ui.h"
#include "ps2_user_config.h"
#include "ps2_fmv.h"
#include "ps2_postprocess.h"
#include "ps2_smooth_motion.h"
#include "ps2_vk_presenter.h"

#include "runtime/gs/gs_frontend.h"
#include "runtime/gs/gs_vulkan_backend.h"

#include <SDL3/SDL.h>
#include <SDL3/SDL_vulkan.h>

#include "imgui.h"
#include "imgui_impl_sdl3.h"
#include "imgui_impl_sdlrenderer3.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

static_assert(KEY_A == SDL_SCANCODE_A && KEY_C == SDL_SCANCODE_C && KEY_D == SDL_SCANCODE_D && KEY_E == SDL_SCANCODE_E &&
              KEY_Q == SDL_SCANCODE_Q && KEY_S == SDL_SCANCODE_S && KEY_V == SDL_SCANCODE_V && KEY_W == SDL_SCANCODE_W &&
              KEY_X == SDL_SCANCODE_X && KEY_Z == SDL_SCANCODE_Z && KEY_ONE == SDL_SCANCODE_1 && KEY_THREE == SDL_SCANCODE_3 &&
              KEY_ENTER == SDL_SCANCODE_RETURN && KEY_ESCAPE == SDL_SCANCODE_ESCAPE && KEY_TAB == SDL_SCANCODE_TAB &&
              KEY_SPACE == SDL_SCANCODE_SPACE && KEY_F1 == SDL_SCANCODE_F1 && KEY_F3 == SDL_SCANCODE_F3 &&
              KEY_GRAVE == SDL_SCANCODE_GRAVE && KEY_F5 == SDL_SCANCODE_F5 && KEY_F10 == SDL_SCANCODE_F10 &&
              KEY_RIGHT == SDL_SCANCODE_RIGHT &&
              KEY_LEFT == SDL_SCANCODE_LEFT && KEY_DOWN == SDL_SCANCODE_DOWN && KEY_UP == SDL_SCANCODE_UP &&
              KEY_KP_1 == SDL_SCANCODE_KP_1 && KEY_KP_0 == SDL_SCANCODE_KP_0 && KEY_LEFT_CONTROL == SDL_SCANCODE_LCTRL &&
              KEY_LEFT_SHIFT == SDL_SCANCODE_LSHIFT && KEY_RIGHT_CONTROL == SDL_SCANCODE_RCTRL &&
              KEY_RIGHT_SHIFT == SDL_SCANCODE_RSHIFT,
              "HostKey values must be SDL scancodes");

namespace
{
    constexpr uint64_t kFramePeriodNs = 1000000000ull / 60ull;

    std::atomic<bool> g_windowReady{false};
    std::atomic<uint8_t> g_keys[SDL_SCANCODE_COUNT]{};
    std::atomic<uint8_t> g_pressed[SDL_SCANCODE_COUNT]{};

    SDL_Window *g_window = nullptr;
    SDL_AudioDeviceID g_audio = 0;
    std::unique_ptr<VkPresenter> g_presenter;

    // CPU path (PS2X_GS_BACKEND=cpu or no usable Vulkan swapchain): SDL_Renderer streaming texture.
    SDL_Renderer *g_renderer = nullptr;
    SDL_Texture *g_texture = nullptr;
    int g_textureW = 0, g_textureH = 0;

    bool g_imguiContext = false;
    bool g_imguiFrameBegun = false;
    bool g_imguiFrameReady = false;
    bool g_imguiDrewLastFrame = false; // ImGui only drains its input queue inside NewFrame
    bool g_vsync = false;

    // F3 counter: presents per second (FPS) and EE VBlanks per second (VPS).
    bool g_showRate = false;
    uint64_t g_rateStartNs = 0, g_rateTick = 0;
    unsigned int g_rateFrames = 0;
    float g_fps = 0.0f, g_vps = 0.0f;
    uint64_t g_nextFrameNs = 0;
    std::string g_baseTitle;
    ps2host::SmoothMotionPacer g_smoothPacer;
    bool g_smoothWasActive = false;
    float g_lastContentAspect = 0.0f;

    std::mutex g_viewportMutex;
    ps2host::ViewportInfo g_viewportInfo{};
    std::atomic<bool> g_wantRelativeMouse{false};
    bool g_appliedRelativeMouse = false;
    std::atomic<bool> g_wantSystemCursor{true};
    bool g_appliedSystemCursor = true;
    bool g_windowFocused = true;
    bool g_hiddenWindow = false;

    std::mutex g_pointerMutex;
    ps2host::PointerOverlayState g_pointerState{};
    ps2host::PointerOverlayDrawFn g_pointerDrawFn = nullptr;
    void *g_pointerUserData = nullptr;
    ps2host::HudOverlayDrawFn g_hudDrawFn = nullptr;
    void *g_hudUserData = nullptr;

    void publishViewportInfo(float contentAspect)
    {
        if (!g_window)
            return;
        int winW = 1280, winH = 720, fbW = 1280, fbH = 720;
        SDL_GetWindowSize(g_window, &winW, &winH);
        SDL_GetWindowSizeInPixels(g_window, &fbW, &fbH);
        winW = std::max(1, winW);
        winH = std::max(1, winH);
        fbW = std::max(1, fbW);
        fbH = std::max(1, fbH);
        const float activeAspect = (contentAspect > 0.1f)
                                       ? contentAspect
                                       : (g_presenter ? ps2post::resolveTargetAspect() : (4.0f / 3.0f));
        const OutputRect vp = letterboxAspect(static_cast<float>(fbW), static_cast<float>(fbH), activeAspect);
        ps2host::ViewportInfo info;
        info.winW = static_cast<float>(winW);
        info.winH = static_cast<float>(winH);
        info.fbW = static_cast<float>(fbW);
        info.fbH = static_cast<float>(fbH);
        info.vpX = vp.x;
        info.vpY = vp.y;
        info.vpW = vp.w;
        info.vpH = vp.h;
        info.contentAspect = activeAspect;
        info.separateUi = ps2post::isUiSeparationActive();
        std::lock_guard<std::mutex> lock(g_viewportMutex);
        g_viewportInfo = info;
    }

    double queryDisplayRefreshHz()
    {
        if (const char *env = std::getenv("PS2X_HOST_REFRESH_HZ"))
        {
            const double hz = std::atof(env);
            if (hz >= 24.0 && hz <= 480.0)
                return hz;
        }
        if (g_window)
        {
            const SDL_DisplayMode *mode = SDL_GetCurrentDisplayMode(SDL_GetDisplayForWindow(g_window));
            if (mode && mode->refresh_rate > 1.0f)
                return static_cast<double>(mode->refresh_rate);
        }
        return 60.0;
    }

    bool envFlag(const char *name)
    {
        const char *v = std::getenv(name);
        return v && *v && std::strcmp(v, "0") != 0;
    }

    void toggleFullscreen(bool exclusive)
    {
        if (SDL_GetWindowFlags(g_window) & SDL_WINDOW_FULLSCREEN)
        {
            SDL_SetWindowFullscreen(g_window, false);
            ps2post::requestHdrSwapchainRefresh();
            if (g_presenter)
                g_presenter->requestResize();
            return;
        }
        const SDL_DisplayMode *mode = exclusive ? SDL_GetDesktopDisplayMode(SDL_GetDisplayForWindow(g_window)) : nullptr;
        SDL_SetWindowFullscreenMode(g_window, mode); // null = borderless desktop
        SDL_SetWindowFullscreen(g_window, true);
        ps2post::requestHdrSwapchainRefresh();
        if (g_presenter)
            g_presenter->requestResize();
    }

    bool openRendererFallback(bool vsync)
    {
        g_renderer = SDL_CreateRenderer(g_window, nullptr);
        if (!g_renderer)
        {
            std::fprintf(stderr, "[host] SDL_CreateRenderer failed: %s\n", SDL_GetError());
            return false;
        }
        SDL_SetRenderVSync(g_renderer, vsync ? 1 : 0);
        return true;
    }
}

bool IsWindowReady() { return g_windowReady.load(std::memory_order_relaxed); }

bool IsKeyDown(int key)
{
    return key > 0 && key < SDL_SCANCODE_COUNT && g_keys[key].load(std::memory_order_relaxed) != 0;
}

bool IsKeyPressed(int key)
{
    return key > 0 && key < SDL_SCANCODE_COUNT && g_pressed[key].load(std::memory_order_relaxed) != 0;
}

// Controllers are read through ps2host::padInput (bindings, both ports); the raylib-named gamepad shim reports none.
bool IsGamepadAvailable(int) { return false; }
bool IsGamepadButtonDown(int, int) { return false; }
float GetGamepadAxisMovement(int, int) { return 0.0f; }

namespace ps2host
{
    bool preInit()
    {
        if (!SDL_Init(SDL_INIT_VIDEO))
        {
            std::fprintf(stderr, "[host] SDL_Init failed: %s\n", SDL_GetError());
            return false;
        }
        // Without audio or gamepads the game still runs (muted / keyboard only).
        if (!SDL_InitSubSystem(SDL_INIT_AUDIO))
            std::fprintf(stderr, "[host] no audio subsystem: %s\n", SDL_GetError());
        ps2input::preInit();
        if (!SDL_InitSubSystem(SDL_INIT_GAMEPAD))
            std::fprintf(stderr, "[host] no gamepad subsystem: %s\n", SDL_GetError());
        if (!SDL_Vulkan_LoadLibrary(nullptr))
        {
            std::fprintf(stderr, "[host] no Vulkan loader for the window: %s\n", SDL_GetError());
            return true; // the GS backend reports its own Vulkan failure; we present through SDL_Renderer
        }
        Uint32 count = 0;
        const char *const *exts = SDL_Vulkan_GetInstanceExtensions(&count);
        std::vector<std::string> names;
        for (Uint32 i = 0; exts && i < count; ++i)
            names.emplace_back(exts[i]);
        GSVulkanBackend::SetHostInstanceExtensions(std::move(names));
        return true;
    }

    bool openWindow(const char *title, int width, int height, GS &gs)
    {
        const bool hidden = envFlag("PS2X_HIDDEN_WINDOW");
        g_hiddenWindow = hidden;
        g_windowFocused = !hidden;
        g_appliedRelativeMouse = false;
        g_appliedSystemCursor = true;
        if (!hidden)
            ps2cfg::writeTemplateIfMissing(); // test runs leave the player's folder alone
        // Visible windows follow the player file (default on); hidden runs are measurements and do not sync.
        // An explicit PS2X_VSYNC wins either way (PS2X_VSYNC=1 paces hidden parity runs).
        const char *vsyncEnv = std::getenv("PS2X_VSYNC");
        const bool vsync = (vsyncEnv && *vsyncEnv) ? envFlag("PS2X_VSYNC") : (!hidden && ps2cfg::getBool("display.vsync", true));
        g_vsync = vsync;
        g_showRate = ps2cfg::envBool("PS2X_SHOW_FPS", "display.show_fps", false);
        ps2fmv::enabled = ps2cfg::envBool("PS2X_FMV", "video.fmv", true);
        ps2fmv::csc = ps2cfg::envBool("PS2X_FMV_CSC", "video.fmv_csc", true);
        // Case-insensitive; an unknown value is reported and keeps the default.
        const auto pick = [](const char *key, std::string v, const char *const *names, int count, std::atomic<int> &out) {
            std::transform(v.begin(), v.end(), v.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            for (int i = 0; i < count; ++i)
                if (v == names[i])
                {
                    out = i;
                    return;
                }
            std::fprintf(stderr, "[host] %s: unknown value \"%s\", using \"%s\"\n", key, v.c_str(), names[out.load()]);
        };
        pick("fmv_scale", ps2cfg::envString("PS2X_FMV_SCALE", "video.fmv_scale", "lanczos"), ps2fmv::kScaleNames,
             ps2fmv::ScaleCount, ps2fmv::scale);
        ps2fmv::deband = ps2cfg::envBool("PS2X_FMV_DEBAND", "video.fmv_deband", false);
        pick("fmv_sharpen", ps2cfg::envString("PS2X_FMV_SHARPEN", "video.fmv_sharpen", "off"), ps2fmv::kSharpenNames,
             static_cast<int>(std::size(ps2fmv::kSharpenNames)), ps2fmv::sharpen);
        {
            // Etapa C2: render scale and rasterizer (the pause menu changes both live through GS::setRenderScale).
            // Players get mode B or C (video.gs_scale_mode "hw"); mode A (same image, bigger) is the test oracle.
            const int scale = ps2cfg::envInt("PS2X_GS_SCALE", "video.gs_scale", 1);
            gs.setRenderScale(static_cast<uint32_t>(std::clamp(scale, 1, 8)),
                              gsScaleModeByName(ps2cfg::envString("PS2X_GS_SCALE_MODE", "video.gs_scale_mode", "sample").c_str()));
            const GSTexFilter texFilter =
                gsTexFilterByName(ps2cfg::envString("PS2X_TEX_FILTER", "video.tex_filter", "ps2").c_str());
            const uint32_t texAniso =
                gsClampAnisotropy(ps2cfg::envInt("PS2X_TEX_ANISOTROPY", "video.tex_anisotropy", 1));
            gs.setTextureFilter(texFilter, texAniso);
            const bool hdTex = ps2cfg::envBool("PS2X_HD_TEXTURES", "video.hd_textures", false);
            const std::string hdPath = ps2cfg::envString("PS2X_HD_TEXTURES_PATH", "video.hd_textures_path", "");
            if (hdTex && (!hdPath.empty() || !gs.hdGameId().empty()))
                gs.setHdTextures(true, hdPath, gs.hdGameId());
        }
        ps2post::loadFromUserConfig();
        gs.setSeparateUiChecker(&ps2post::isUiSeparationActive);
        g_baseTitle = title;
        const GSHostGpuContext *ctx = gs.hostGpuContext();
        const bool tryVulkan = ctx && ctx->swapchainEnabled;

        const SDL_WindowFlags flags = SDL_WINDOW_RESIZABLE | (hidden ? SDL_WINDOW_HIDDEN : 0);
        if (const char *hw = std::getenv("PS2X_HOST_WIDTH"); hw && *hw)
        {
            const int parsed = std::atoi(hw);
            if (parsed > 0)
                width = std::clamp(parsed, 320, 7680);
        }
        if (const char *hh = std::getenv("PS2X_HOST_HEIGHT"); hh && *hh)
        {
            const int parsed = std::atoi(hh);
            if (parsed > 0)
                height = std::clamp(parsed, 240, 4320);
        }
        g_window = SDL_CreateWindow(title, width, height, flags | (tryVulkan ? SDL_WINDOW_VULKAN : 0));
        if (!g_window)
        {
            std::fprintf(stderr, "[host] SDL_CreateWindow failed: %s\n", SDL_GetError());
            return false;
        }
        if (tryVulkan)
        {
            g_presenter = std::make_unique<VkPresenter>();
            std::string error;
            if (!g_presenter->init(g_window, *ctx, vsync, error))
            {
                std::fprintf(stderr, "[host] Vulkan presenter unavailable (%s); using SDL_Renderer\n", error.c_str());
                g_presenter.reset();
                SDL_DestroyWindow(g_window);
                g_window = SDL_CreateWindow(title, width, height, flags);
                if (!g_window)
                    return false;
            }
        }
        if (!g_presenter && !openRendererFallback(vsync))
            return false;
        ps2post::widescreenSupported.store(static_cast<bool>(g_presenter), std::memory_order_relaxed);
        {
            int pw = 0, ph = 0;
            SDL_GetWindowSizeInPixels(g_window, &pw, &ph);
            if (pw > 0 && ph > 0)
                ps2post::hostWindowAspect.store(static_cast<float>(pw) / static_cast<float>(ph),
                                                std::memory_order_relaxed);
            else if (width > 0 && height > 0)
                ps2post::hostWindowAspect.store(static_cast<float>(width) / static_cast<float>(height),
                                                std::memory_order_relaxed);
        }

        const SDL_AudioSpec spec{SDL_AUDIO_S16, 2, 48000};
        g_audio = SDL_OpenAudioDevice(SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK, &spec);
        if (!g_audio)
            std::fprintf(stderr, "[host] no audio device: %s\n", SDL_GetError());

        ps2input::init(g_window);
        // The pause menu and Nova HUD draw through ImGui/RmlUi, so the host owns the ImGui context.
        if (imguiInit())
        {
            ps2menu::host::init(g_window, gs);
            ps2gameui::init(g_window);
        }

        g_windowReady.store(true, std::memory_order_relaxed);
        publishViewportInfo(0.0f);
        g_nextFrameNs = SDL_GetTicksNS();
        return true;
    }

    void shutdown()
    {
        g_windowReady.store(false, std::memory_order_relaxed);
        g_lastContentAspect = 0.0f;
        if (g_window && g_appliedRelativeMouse)
            SDL_SetWindowRelativeMouseMode(g_window, false);
        g_appliedRelativeMouse = false;
        if (!g_appliedSystemCursor)
            SDL_ShowCursor();
        g_appliedSystemCursor = true;
        ps2menu::host::shutdown();
        ps2gameui::shutdown();
        ps2gameui::prepareShutdownTextures();
        imguiShutdown();
        ps2menu::host::freeTextures();
        if (g_presenter)
            g_presenter->shutdown();
        g_presenter.reset();
        if (g_texture)
            SDL_DestroyTexture(g_texture);
        if (g_renderer)
            SDL_DestroyRenderer(g_renderer);
        g_texture = nullptr;
        g_renderer = nullptr;
        if (g_audio)
            SDL_CloseAudioDevice(g_audio);
        g_audio = 0;
        ps2input::shutdown();
        if (g_window)
            SDL_DestroyWindow(g_window);
        g_window = nullptr;
        SDL_Quit();
    }

    bool audioReady() { return g_audio != 0; }
    unsigned int audioDevice() { return g_audio; }
    bool gpuPresent() { return g_presenter != nullptr; }

    void beginFrame()
    {
        if (g_presenter)
            g_presenter->waitFrame();
    }

    bool pumpEvents()
    {
        bool keepRunning = true;
        const bool wasOpen = ps2menu::isOpen(); // the press that closes the menu must not reach the game
        for (auto &p : g_pressed)
            p.store(0, std::memory_order_relaxed);
        const bool forwardToImgui = g_imguiContext && g_imguiDrewLastFrame;
        g_imguiDrewLastFrame = false;
        ps2input::beginFrameEvents();
        ps2input::pollSimulation();
        SDL_Event e;
        while (SDL_PollEvent(&e))
        {
            if (e.type == SDL_EVENT_KEY_DOWN && !e.key.repeat &&
                e.key.scancode == SDL_SCANCODE_RETURN && (e.key.mod & SDL_KMOD_ALT))
            {
                toggleFullscreen(true);
                continue; // Enter is Start/Confirm: Alt+Enter must never reach game or menu
            }
            ps2input::handleEvent(e);
            switch (e.type)
            {
            case SDL_EVENT_QUIT:
            case SDL_EVENT_WINDOW_CLOSE_REQUESTED:
                keepRunning = false;
                break;
            case SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED:
            case SDL_EVENT_WINDOW_RESTORED:
                if (g_window)
                {
                    int pw = 0, ph = 0;
                    SDL_GetWindowSizeInPixels(g_window, &pw, &ph);
                    if (pw > 0 && ph > 0)
                        ps2post::hostWindowAspect.store(static_cast<float>(pw) / static_cast<float>(ph),
                                                        std::memory_order_relaxed);
                }
                if (g_presenter)
                    g_presenter->requestResize();
                break;
            case SDL_EVENT_WINDOW_DISPLAY_CHANGED:
            case SDL_EVENT_WINDOW_HDR_STATE_CHANGED:
                ps2post::requestHdrSwapchainRefresh();
                if (g_presenter)
                    g_presenter->requestResize();
                break;
            case SDL_EVENT_WINDOW_FOCUS_GAINED:
                g_windowFocused = true;
                break;
            case SDL_EVENT_WINDOW_FOCUS_LOST:
                g_windowFocused = false;
                for (auto &k : g_keys)
                    k.store(0, std::memory_order_relaxed);
                break;
            case SDL_EVENT_KEY_DOWN:
                if (e.key.repeat)
                    break;
                if (ps2menu::isOpen() || ps2input::isCaptureActive())
                    break; // F3/F11 are bindable: the menu (key capture) gets them
                if (e.key.scancode == SDL_SCANCODE_F11)
                    toggleFullscreen(false);
                else if (e.key.scancode == SDL_SCANCODE_F3)
                    setShowFps(!g_showRate);
                break;
            default:
                break;
            }
            if (!ps2menu::isOpen() && ps2input::handleCaptureEvent(e))
                continue; // in-game native remapping capture owns this event
            if (ps2menu::host::handleEvent(e))
                continue; // the menu took it (open, or its shortcut)
            if (ps2gameui::handleEvent(e))
                continue;
            if (forwardToImgui)
                ImGui_ImplSDL3_ProcessEvent(&e);
            if ((e.type == SDL_EVENT_KEY_DOWN || e.type == SDL_EVENT_KEY_UP) && e.key.scancode < SDL_SCANCODE_COUNT)
            {
                g_keys[e.key.scancode].store(e.key.down ? 1 : 0, std::memory_order_relaxed);
                if (e.key.down && !e.key.repeat)
                    g_pressed[e.key.scancode].store(1, std::memory_order_relaxed);
            }
        }
        const bool menuOpen = ps2menu::isOpen();
        if (g_window)
        {
            const bool effRel = !menuOpen && g_windowFocused && !g_hiddenWindow &&
                                !ps2input::isCaptureActive() &&
                                g_wantRelativeMouse.load(std::memory_order_relaxed);
            if (effRel != g_appliedRelativeMouse)
            {
                SDL_SetWindowRelativeMouseMode(g_window, effRel);
                g_appliedRelativeMouse = effRel;
            }
            const bool effSysCursor = menuOpen || g_hiddenWindow || !g_windowFocused ||
                                      (!effRel && g_wantSystemCursor.load(std::memory_order_relaxed));
            if (effSysCursor != g_appliedSystemCursor)
            {
                if (effSysCursor)
                    SDL_ShowCursor();
                else
                    SDL_HideCursor();
                g_appliedSystemCursor = effSysCursor;
            }
        }
        if (menuOpen)
            for (auto &k : g_keys)
                k.store(0, std::memory_order_relaxed);
        ps2input::update(menuOpen || wasOpen);
        ps2menu::host::update();
        return keepRunning && !ps2menu::host::quitRequested();
    }

    void presentFramePacket(const FramePacket &packet, bool fresh)
    {
        if (fresh)
            g_lastContentAspect = (packet.contentAspect > 0.1f) ? packet.contentAspect : (4.0f / 3.0f);
        ImDrawData *ui = g_imguiFrameReady ? ImGui::GetDrawData() : nullptr;
        ImDrawData *hud = ps2gameui::drawData();
        g_imguiFrameReady = false;
        if (!g_presenter)
            return;

        const bool smoothOn = ps2post::smoothMotion.load(std::memory_order_relaxed);
        if (!smoothOn)
        {
            if (g_smoothWasActive)
            {
                g_smoothPacer.reset();
                g_presenter->resetSmoothMotion();
                g_smoothWasActive = false;
            }
            g_presenter->present(fresh ? &packet : nullptr, ui, hud);
            return;
        }
        g_smoothWasActive = true;

        const double nowS = static_cast<double>(SDL_GetTicksNS()) * 1e-9;
        if (fresh)
        {
            g_presenter->present(&packet, ui, hud);
            uint64_t vt = packet.vsyncTick;
            uint64_t seq = packet.redraw ? packet.redraw->drawSequence : 0u;
            const bool canInterp = g_presenter->canInterpolate(vt, seq);
            ps2host::SmoothMotionPacerConfig cfg{};
            cfg.refreshHz = queryDisplayRefreshHz();
            cfg.targetFps = ps2post::smoothMotionTargetFps.load(std::memory_order_relaxed);
            g_smoothPacer.onRealFrame(nowS, vt, seq, canInterp, cfg);
            return;
        }

        double phaseT = 0.0;
        if (g_smoothPacer.popDuePhase(nowS, phaseT))
        {
            double costS = 0.0;
            if (g_presenter->presentInterpolated(phaseT, ui, &costS, hud))
                g_smoothPacer.recordRedrawCost(costS);
            return;
        }

        uint64_t vt = 0u, seq = 0u;
        if (ps2menu::isOpen() || !g_presenter->canInterpolate(vt, seq))
            g_presenter->present(nullptr, ui, hud);
    }

    void presentGpuFrame(const GSGpuFrame &frame, bool fresh)
    {
        presentFramePacket(FramePacket::fromGpuFrame(frame), fresh);
    }

    void presentPixels(const uint8_t *rgba, uint32_t rowPixels, uint32_t width, uint32_t height, bool fresh)
    {
        ImDrawData *ui = g_imguiFrameReady ? ImGui::GetDrawData() : nullptr;
        ImDrawData *hud = ps2gameui::drawData();
        g_imguiFrameReady = false;
        if (!g_renderer)
            return;
        if (fresh && rgba && width && height)
        {
            if (!g_texture || g_textureW != static_cast<int>(width) || g_textureH != static_cast<int>(height))
            {
                if (g_texture)
                    SDL_DestroyTexture(g_texture);
                g_texture = SDL_CreateTexture(g_renderer, SDL_PIXELFORMAT_RGBA32, SDL_TEXTUREACCESS_STREAMING,
                                              static_cast<int>(width), static_cast<int>(height));
                SDL_SetTextureScaleMode(g_texture, SDL_SCALEMODE_NEAREST);
                g_textureW = static_cast<int>(width);
                g_textureH = static_cast<int>(height);
            }
            SDL_UpdateTexture(g_texture, nullptr, rgba, static_cast<int>(rowPixels * 4u));
            // PS2X_PRESENT_DUMP_REQ on the CPU path: same request file as the Vulkan presenter, scene only.
            static const char *dumpReq = std::getenv("PS2X_PRESENT_DUMP_REQ");
            if (dumpReq && *dumpReq)
            {
                if (const std::string prefix = readDumpRequest(dumpReq); !prefix.empty())
                {
                    if (std::FILE *out = std::fopen((prefix + ".scene.ppm").c_str(), "wb"))
                    {
                        std::fprintf(out, "P6\n%u %u\n255\n", width, height);
                        for (uint32_t y = 0; y < height; ++y)
                            for (uint32_t x = 0; x < width; ++x)
                                std::fwrite(rgba + (size_t(y) * rowPixels + x) * 4u, 1, 3, out);
                        std::fclose(out);
                    }
                    std::remove(dumpReq);
                }
            }
        }
        else if (fresh && g_texture)
        {
            SDL_DestroyTexture(g_texture); // a latched tick without a field shows black
            g_texture = nullptr;
        }
        SDL_SetRenderDrawColor(g_renderer, 0, 0, 0, 255);
        SDL_RenderClear(g_renderer);
        if (g_texture)
        {
            int w = 0, h = 0;
            SDL_GetCurrentRenderOutputSize(g_renderer, &w, &h);
            const OutputRect r = letterbox43(static_cast<float>(w), static_cast<float>(h));
            const SDL_FRect dst{r.x, r.y, r.w, r.h};
            SDL_RenderTexture(g_renderer, g_texture, nullptr, &dst);
        }
        if (hud)
            ImGui_ImplSDLRenderer3_RenderDrawData(hud, g_renderer);
        if (ui)
            ImGui_ImplSDLRenderer3_RenderDrawData(ui, g_renderer);
        SDL_RenderPresent(g_renderer);
    }

    double hostLoopHz()
    {
        if (!ps2post::smoothMotion.load(std::memory_order_relaxed) || !g_presenter)
            return 60.0;
        const double dispHz = queryDisplayRefreshHz();
        const int target = ps2post::smoothMotionTargetFps.load(std::memory_order_relaxed);
        const double eff = (target > 0) ? std::min(dispHz, static_cast<double>(target)) : dispHz;
        return std::max(60.0, eff);
    }

    void waitNextFrame()
    {
        uint64_t now = SDL_GetTicksNS();
        const double loopHz = hostLoopHz();
        uint64_t periodNs = (loopHz > 60.5)
                                ? static_cast<uint64_t>(1000000000.0 / loopHz)
                                : kFramePeriodNs;
        if (ps2post::smoothMotion.load(std::memory_order_relaxed) && g_presenter)
        {
            const double nowS = static_cast<double>(now) * 1e-9;
            const double wakeS = g_smoothPacer.nextWakeupS(nowS, static_cast<double>(periodNs) * 1e-9);
            const uint64_t wakeNs = static_cast<uint64_t>(wakeS * 1e9);
            if (wakeNs > now && wakeNs < g_nextFrameNs)
                g_nextFrameNs = wakeNs;
        }
        if (g_nextFrameNs > now)
        {
            SDL_DelayPrecise(g_nextFrameNs - now);
            now = g_nextFrameNs;
        }
        // Keep the cadence after a slightly late frame; restart it after a long stall.
        g_nextFrameNs = (now > g_nextFrameNs + periodNs) ? now + periodNs : g_nextFrameNs + periodNs;
    }

    void sleepMicroseconds(uint32_t us)
    {
        SDL_DelayPrecise(static_cast<uint64_t>(us) * 1000ull);
    }

    void setPreferImmediate(bool prefer)
    {
        if (g_presenter)
            g_presenter->setPreferImmediate(prefer);
    }

    bool isMenuOpen()
    {
        return ps2menu::isOpen();
    }

    void setWindowTitleSuffix(const char *suffix)
    {
        if (g_window)
            SDL_SetWindowTitle(g_window, (suffix && *suffix) ? (g_baseTitle + " - " + suffix).c_str() : g_baseTitle.c_str());
    }

    bool imguiInit()
    {
        if (g_imguiContext || !g_window)
            return g_imguiContext;
        IMGUI_CHECKVERSION();
        ImGui::CreateContext();
        ImGui::StyleColorsDark();
        bool ok = false;
        if (g_presenter)
            ok = ImGui_ImplSDL3_InitForVulkan(g_window) && g_presenter->imguiInit();
        else if (g_renderer)
            ok = ImGui_ImplSDL3_InitForSDLRenderer(g_window, g_renderer) && ImGui_ImplSDLRenderer3_Init(g_renderer);
        if (!ok)
        {
            std::fprintf(stderr, "[host] ImGui backend init failed\n");
            ImGui::DestroyContext();
            return false;
        }
        g_imguiContext = true;
        return true;
    }

    void imguiShutdown()
    {
        if (!g_imguiContext)
            return;
        if (g_presenter)
            g_presenter->imguiShutdown();
        else
            ImGui_ImplSDLRenderer3_Shutdown();
        ImGui_ImplSDL3_Shutdown();
        ImGui::DestroyContext();
        g_imguiContext = false;
        g_imguiFrameBegun = false;
        g_imguiFrameReady = false;
    }

    bool imguiBeginFrame()
    {
        if (!g_imguiContext)
            return false;
        if (g_imguiFrameBegun)
            return true;
        if (g_presenter)
            g_presenter->imguiNewFrame();
        else
            ImGui_ImplSDLRenderer3_NewFrame();
        ImGui_ImplSDL3_NewFrame();
        ImGui::NewFrame();
        g_imguiFrameBegun = true;
        return true;
    }

    void imguiEndFrame() {} // the frame is rendered once in drawOverlay, after the counter and the menu

    void drawOverlay(uint64_t vsyncTick, bool presented, float contentAspect)
    {
        if (contentAspect > 0.1f)
            g_lastContentAspect = contentAspect;
        if (g_showRate)
        {
            const uint64_t now = SDL_GetTicksNS();
            if (g_rateStartNs == 0)
            {
                g_rateStartNs = now;
                g_rateTick = vsyncTick;
                g_rateFrames = 0;
            }
            else if (g_rateFrames += presented ? 1 : 0, now - g_rateStartNs >= 1000000000ull)
            {
                // Only presented loops count, so the rate is the screen FPS (turbo frameskip drops presents).
                const double secs = static_cast<double>(now - g_rateStartNs) / 1e9;
                g_fps = static_cast<float>(g_rateFrames / secs);
                g_vps = static_cast<float>(static_cast<double>(vsyncTick - g_rateTick) / secs);
                g_rateStartNs = now;
                g_rateTick = vsyncTick;
                g_rateFrames = 0;
                char text[64];
                std::snprintf(text, sizeof(text), "%.0f FPS / %.0f VPS", g_fps, g_vps);
                setWindowTitleSuffix(text);
            }
        }
        int hudW = 1280, hudH = 720;
        if (g_window)
            SDL_GetWindowSizeInPixels(g_window, &hudW, &hudH);
        const float activeAspect = (g_lastContentAspect > 0.1f)
                                       ? g_lastContentAspect
                                       : (g_presenter ? ps2post::resolveTargetAspect() : (4.0f / 3.0f));
        publishViewportInfo(activeAspect);
        const OutputRect hudVp = letterboxAspect(static_cast<float>(std::max(1, hudW)),
                                                 static_cast<float>(std::max(1, hudH)),
                                                 activeAspect);
        ps2gameui::collectTextures();
        ps2gameui::renderFrame(static_cast<float>(std::max(1, hudW)),
                               static_cast<float>(std::max(1, hudH)),
                               hudVp.x,
                               hudVp.y,
                               hudVp.w,
                               hudVp.h);

        PointerOverlayState ptrState{};
        PointerOverlayDrawFn ptrDraw = nullptr;
        void *ptrUser = nullptr;
        HudOverlayDrawFn hudDraw = nullptr;
        void *hudUser = nullptr;
        {
            std::lock_guard<std::mutex> lock(g_pointerMutex);
            ptrState = g_pointerState;
            ptrDraw = g_pointerDrawFn;
            ptrUser = g_pointerUserData;
            hudDraw = g_hudDrawFn;
            hudUser = g_hudUserData;
        }
        const bool menu = ps2menu::isOpen();
        const bool drawPointer = !menu && ptrState.visible;
        const bool drawHud = !menu && (hudDraw != nullptr);
        if (g_imguiFrameBegun || g_showRate || menu || drawPointer || drawHud)
        {
            if (imguiBeginFrame())
            {
                if (g_showRate)
                {
                    ImGui::SetNextWindowPos(ImVec2(8.0f, 8.0f));
                    ImGui::SetNextWindowBgAlpha(0.6f);
                    ImGui::Begin("##rate", nullptr,
                                 ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoSavedSettings |
                                     ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_NoNav | ImGuiWindowFlags_NoInputs);
                    ImGui::Text("%.0f FPS  %.0f VPS", g_fps, g_vps);
                    ImGui::End();
                }
                if (drawHud)
                {
                    ImDrawList *fg = ImGui::GetForegroundDrawList();
                    if (fg)
                        hudDraw(viewportInfo(), fg, hudUser);
                }
                if (drawPointer)
                {
                    ImDrawList *fg = ImGui::GetForegroundDrawList();
                    if (ptrDraw)
                    {
                        ptrDraw(ptrState, viewportInfo(), fg, ptrUser);
                    }
                    else if (fg)
                    {
                        // Base placeholder pointer until custom game artwork is configured via setPointerOverlayDrawCallback.
                        const float s = ptrState.pressed ? 0.94f : 1.0f;
                        const ImVec2 p0(ptrState.x, ptrState.y);
                        const ImVec2 p1(ptrState.x + 15.0f * s, ptrState.y + 11.0f * s);
                        const ImVec2 p2(ptrState.x + 7.5f * s, ptrState.y + 12.0f * s);
                        const ImVec2 p3(ptrState.x + 4.5f * s, ptrState.y + 19.0f * s);
                        const ImU32 shadow = IM_COL32(10, 8, 6, 200);
                        const ImU32 fill = ptrState.hoveredInteractive ? IM_COL32(250, 238, 198, 248) : IM_COL32(236, 232, 224, 242);
                        const ImU32 outline = IM_COL32(28, 22, 16, 255);
                        const ImVec2 sh[4] = {ImVec2(p0.x + 1.5f, p0.y + 1.5f), ImVec2(p1.x + 1.5f, p1.y + 1.5f),
                                              ImVec2(p2.x + 1.5f, p2.y + 1.5f), ImVec2(p3.x + 1.5f, p3.y + 1.5f)};
                        const ImVec2 pts[4] = {p0, p1, p2, p3};
                        fg->AddConvexPolyFilled(sh, 4, shadow);
                        fg->AddConvexPolyFilled(pts, 4, fill);
                        fg->AddPolyline(pts, 4, outline, ImDrawFlags_Closed, 1.5f);
                    }
                }
                ps2menu::host::render();
                ImGui::Render();
                g_imguiFrameBegun = false;
                g_imguiFrameReady = true;
                g_imguiDrewLastFrame = true;
            }
        }
    }

    bool showFps() { return g_showRate; }

    void setShowFps(bool on)
    {
        if (on == g_showRate)
            return;
        g_showRate = on;
        g_rateStartNs = 0;
        if (!on)
            setWindowTitleSuffix(nullptr);
        ps2cfg::setBool("display.show_fps", on);
        ps2cfg::save();
    }

    bool vsync() { return g_vsync; }

    void setVsync(bool on)
    {
        g_vsync = on;
        if (g_presenter)
            g_presenter->setVsync(on);
        else if (g_renderer)
            SDL_SetRenderVSync(g_renderer, on ? 1 : 0);
    }

    bool isFullscreen()
    {
        return g_window && ((SDL_GetWindowFlags(g_window) & SDL_WINDOW_FULLSCREEN) != 0);
    }

    void setFullscreen(bool on)
    {
        if (!g_window)
            return;
        const bool cur = (SDL_GetWindowFlags(g_window) & SDL_WINDOW_FULLSCREEN) != 0;
        if (cur == on)
            return;
        if (on)
            SDL_SetWindowFullscreenMode(g_window, nullptr); // borderless desktop fullscreen
        SDL_SetWindowFullscreen(g_window, on);
        ps2post::requestHdrSwapchainRefresh();
        if (g_presenter)
            g_presenter->requestResize();
    }

    ViewportInfo viewportInfo()
    {
        std::lock_guard<std::mutex> lock(g_viewportMutex);
        return g_viewportInfo;
    }

    void setRelativeMouseMode(bool enabled)
    {
        g_wantRelativeMouse.store(enabled, std::memory_order_relaxed);
    }

    bool relativeMouseMode()
    {
        return g_wantRelativeMouse.load(std::memory_order_relaxed);
    }

    void setSystemCursorVisible(bool visible)
    {
        g_wantSystemCursor.store(visible, std::memory_order_relaxed);
    }

    void setPointerOverlayState(const PointerOverlayState &state)
    {
        std::lock_guard<std::mutex> lock(g_pointerMutex);
        g_pointerState = state;
    }

    void setPointerOverlayDrawCallback(PointerOverlayDrawFn fn, void *userData)
    {
        std::lock_guard<std::mutex> lock(g_pointerMutex);
        g_pointerDrawFn = fn;
        g_pointerUserData = userData;
    }

    void setHudOverlayDrawCallback(HudOverlayDrawFn fn, void *userData)
    {
        std::lock_guard<std::mutex> lock(g_pointerMutex);
        g_hudDrawFn = fn;
        g_hudUserData = userData;
    }
}
