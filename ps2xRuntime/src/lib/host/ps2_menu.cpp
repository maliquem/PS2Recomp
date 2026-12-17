// Pause menu: RmlUi document drawn into ImGui's foreground draw list, so it reaches the screen through the same
// presenter pass as the debug panel (Vulkan swapchain or SDL_Renderer). Main thread only, except the EE-side wait.

#include "ps2_menu.h"
#include "ps2_menu_host.h"
#include "ps2_game_ui.h"
#include "ps2_host_sdl.h"
#include "ps2_input.h"
#include "ps2_user_config.h"
#include "runtime/ps2_audio_mix.h"
#include "ps2_fmv.h"
#include "ps2_postprocess.h"
#include "runtime/gs/gs_frontend.h"

#include <RmlUi/Core.h>

#include "imgui.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace
{
    using ps2menu::Text;

    enum class Kind
    {
        Toggle,
        Choice,
        Action,
        Info,
        PadBind, // controller button for PS2 button `bind`
        KeyBind, // two keys for action `bind`
    };

    struct Item
    {
        Kind kind;
        Text label;
        std::function<bool()> getBool;
        std::function<void(bool)> setBool;
        std::vector<Text> choices;
        std::function<int()> getIndex;
        std::function<void(int)> setIndex;
        std::function<void()> run;
        std::function<Text()> getValue;
        std::function<Text()> getDynamicLabel;
        Text value;
        int bind = -1;
    };

    struct Section
    {
        std::string id;
        Text title;
        std::vector<Item> items;
    };

    enum class Capture
    {
        None,
        Key,
        Pad,
    };

    constexpr uint64_t kCaptureNs = 5000000000ull;
    constexpr uint64_t kRepeatDelayNs = 350000000ull;
    constexpr uint64_t kRepeatNs = 90000000ull;
    constexpr Sint16 kStickNav = 16000;
    constexpr int kRampChoices[] = {0, 100, 250, 500};

    Section g_hdrSection{"hdr", {"HDR", "HDR"}};
    Section g_uiSection{"ui", {"Interface (UI)", "Interface (UI)"}};
    std::vector<Section> g_sections;
    bool g_builtins = false;

    SDL_Window *g_window = nullptr;
    GS *g_gs = nullptr;
    Rml::Context *g_ctx = nullptr;
    Rml::ElementDocument *g_doc = nullptr;
    bool g_rmlReady = false;

    // EE side: scePadRead parks in waitWhileMenuOpen while the menu is open.
    std::atomic<bool> g_open{false};
    std::atomic<bool> g_pcHotkeyMode{false};
    std::atomic<bool> g_nativeMenuMode{false};
    std::atomic<bool> g_nativeToggleRequested{false};
    bool g_comboHeld = false; // opened by Back+Start: the partner button's press must not close it again
    std::atomic<bool> g_parked{false};
    std::mutex g_pauseMutex;
    std::condition_variable g_pauseCv;
    bool g_audioPaused = false;

    std::atomic<bool> g_quit{false};

    // Thread-safe EE <-> SDL/GS bridge state (mirrored atomics + main-thread pending command queue).
    constexpr uint32_t kBridgeAnisoValues[5] = {1u, 2u, 4u, 8u, 16u};
    std::atomic<bool> g_bridgeGpuPresent{false};
    std::atomic<bool> g_bridgeHwRasterAvailable{false};
    std::atomic<bool> g_bridgeFullscreen{false};
    std::atomic<bool> g_bridgeVsync{true};
    std::atomic<bool> g_bridgeShowFps{false};
    std::atomic<int> g_bridgeRenderScale{1};
    std::atomic<int> g_bridgeRasterMode{0};
    std::atomic<int> g_bridgeTexFilter{0};
    std::atomic<int> g_bridgeTexAnisoIdx{0};
    std::atomic<bool> g_bridgeHdTextures{false};

    std::mutex g_bridgeMutex;
    struct BridgePending
    {
        bool fullscreen = false;
        bool wantFullscreen = false;
        bool vsync = false;
        bool wantVsync = true;
        bool showFps = false;
        bool wantShowFps = false;
        bool scaleOrRaster = false;
        int wantScale = 1;
        int wantRaster = 0;
        bool texFilterOrAniso = false;
        int wantTexFilter = 0;
        int wantAnisoIdx = 0;
        bool hdTextures = false;
        bool wantHdTextures = false;
    } g_bridgePending{};
    std::string g_bridgeHdPackPath; // Main thread only

    int anisotropyToIndex(uint32_t aniso)
    {
        return aniso >= 16u ? 4 : aniso >= 8u ? 3 : aniso >= 4u ? 2 : aniso >= 2u ? 1 : 0;
    }

    void initBridge(GS &gs)
    {
        const bool gpu = ps2host::gpuPresent();
        const bool hwAvail = (gs.hostGpuContext() != nullptr) && gs.hardwareRasterAvailable();
        g_bridgeGpuPresent.store(gpu, std::memory_order_relaxed);
        g_bridgeHwRasterAvailable.store(hwAvail, std::memory_order_relaxed);
        g_bridgeFullscreen.store(ps2host::isFullscreen(), std::memory_order_relaxed);
        g_bridgeVsync.store(ps2host::vsync(), std::memory_order_relaxed);
        g_bridgeShowFps.store(ps2host::showFps(), std::memory_order_relaxed);

        const int scale = std::clamp(static_cast<int>(gs.renderScale()), 1, 8);
        const int raster = (hwAvail && gs.renderScaleMode() == GSScaleMode::Hardware) ? 1 : 0;
        const int texFilter = std::clamp(static_cast<int>(gs.textureFilter()), 0, 6);
        const int anisoIdx = anisotropyToIndex(gs.textureAnisotropy());
        const bool hdTex = gs.hdTexturesEnabled();

        g_bridgeRenderScale.store(scale, std::memory_order_relaxed);
        g_bridgeRasterMode.store(raster, std::memory_order_relaxed);
        g_bridgeTexFilter.store(texFilter, std::memory_order_relaxed);
        g_bridgeTexAnisoIdx.store(anisoIdx, std::memory_order_relaxed);
        g_bridgeHdTextures.store(hdTex, std::memory_order_relaxed);
        g_bridgeHdPackPath = ps2cfg::envString("PS2X_HD_TEXTURES_PATH", "video.hd_textures_path", "");

        std::lock_guard<std::mutex> lock(g_bridgeMutex);
        g_bridgePending = {};
        g_bridgePending.wantFullscreen = g_bridgeFullscreen.load(std::memory_order_relaxed);
        g_bridgePending.wantVsync = g_bridgeVsync.load(std::memory_order_relaxed);
        g_bridgePending.wantShowFps = g_bridgeShowFps.load(std::memory_order_relaxed);
        g_bridgePending.wantScale = scale;
        g_bridgePending.wantRaster = raster;
        g_bridgePending.wantTexFilter = texFilter;
        g_bridgePending.wantAnisoIdx = anisoIdx;
        g_bridgePending.wantHdTextures = hdTex;
    }

    void drainAndSyncBridge()
    {
        BridgePending p{};
        {
            std::lock_guard<std::mutex> lock(g_bridgeMutex);
            p = g_bridgePending;
            g_bridgePending.fullscreen = false;
            g_bridgePending.vsync = false;
            g_bridgePending.showFps = false;
            g_bridgePending.scaleOrRaster = false;
            g_bridgePending.texFilterOrAniso = false;
            g_bridgePending.hdTextures = false;
        }

        if (p.fullscreen && g_window)
        {
            ps2host::setFullscreen(p.wantFullscreen);
        }
        if (p.vsync)
        {
            ps2host::setVsync(p.wantVsync);
            ps2cfg::setBool("display.vsync", p.wantVsync);
            ps2cfg::save();
        }
        if (p.showFps)
        {
            ps2host::setShowFps(p.wantShowFps);
        }
        if (p.scaleOrRaster && g_gs && g_gs->hostGpuContext())
        {
            const int scale = std::clamp(p.wantScale, 1, 8);
            const bool hwAvail = g_gs->hardwareRasterAvailable();
            const GSScaleMode mode = (p.wantRaster == 1 && hwAvail) ? GSScaleMode::Hardware : GSScaleMode::Sample;
            g_gs->setRenderScale(static_cast<uint32_t>(scale), mode);
            g_bridgeRenderScale.store(scale, std::memory_order_relaxed);
            g_bridgeRasterMode.store(mode == GSScaleMode::Hardware ? 1 : 0, std::memory_order_relaxed);
            ps2cfg::setInt("video.gs_scale", scale);
            ps2cfg::setString("video.gs_scale_mode", mode == GSScaleMode::Hardware ? "hw" : "sample");
            ps2cfg::save();
        }
        if (p.texFilterOrAniso && g_gs && g_gs->hostGpuContext())
        {
            const int tf = std::clamp(p.wantTexFilter, 0, 6);
            const int ai = std::clamp(p.wantAnisoIdx, 0, 4);
            const auto filter = static_cast<GSTexFilter>(tf);
            g_gs->setTextureFilter(filter, kBridgeAnisoValues[ai]);
            ps2cfg::setString("video.tex_filter", gsTexFilterName(filter));
            ps2cfg::setInt("video.tex_anisotropy", static_cast<int>(kBridgeAnisoValues[ai]));
            ps2cfg::save();
        }
        if (p.hdTextures && g_gs)
        {
            g_gs->setHdTextures(p.wantHdTextures, g_bridgeHdPackPath, g_gs->hdGameId());
            const bool actual = g_gs->hdTexturesEnabled();
            g_bridgeHdTextures.store(actual, std::memory_order_relaxed);
            ps2cfg::setBool("video.hd_textures", actual);
            ps2cfg::save();
        }

        // Refresh mirrored host & GS state (captures external shortcuts like F11/F3 and
        // post-init GS mutations such as loadELF() / ensureHdPackAndHwRasterBoot()).
        g_bridgeGpuPresent.store(ps2host::gpuPresent(), std::memory_order_relaxed);
        const bool hwAvail = g_gs && (g_gs->hostGpuContext() != nullptr) && g_gs->hardwareRasterAvailable();
        g_bridgeHwRasterAvailable.store(hwAvail, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lock(g_bridgeMutex);
            if (!g_bridgePending.fullscreen && g_window)
                g_bridgeFullscreen.store(ps2host::isFullscreen(), std::memory_order_relaxed);
            if (!g_bridgePending.vsync)
                g_bridgeVsync.store(ps2host::vsync(), std::memory_order_relaxed);
            if (!g_bridgePending.showFps)
                g_bridgeShowFps.store(ps2host::showFps(), std::memory_order_relaxed);
            if (g_gs)
            {
                if (!g_bridgePending.scaleOrRaster)
                {
                    g_bridgeRenderScale.store(std::clamp(static_cast<int>(g_gs->renderScale()), 1, 8),
                                              std::memory_order_relaxed);
                    g_bridgeRasterMode.store((hwAvail && g_gs->renderScaleMode() == GSScaleMode::Hardware) ? 1 : 0,
                                             std::memory_order_relaxed);
                }
                if (!g_bridgePending.texFilterOrAniso)
                {
                    g_bridgeTexFilter.store(std::clamp(static_cast<int>(g_gs->textureFilter()), 0, 6),
                                            std::memory_order_relaxed);
                    g_bridgeTexAnisoIdx.store(anisotropyToIndex(g_gs->textureAnisotropy()),
                                              std::memory_order_relaxed);
                }
                if (!g_bridgePending.hdTextures)
                    g_bridgeHdTextures.store(g_gs->hdTexturesEnabled(), std::memory_order_relaxed);
            }
        }
    }
    bool g_dirty = true;
    bool g_scrollToSelection = false;
    int g_tab = 0, g_row = 0, g_col = 0, g_parentRow = 0;
    std::string g_subpage;
    uint64_t g_lastHdrSig = 0u;
    Capture g_capture = Capture::None;
    uint64_t g_captureEndNs = 0;

    // Controller navigation: d-pad / left stick, with repeat.
    bool g_dpad[4] = {}; // up, down, left, right
    Sint16 g_stickX = 0, g_stickY = 0;
    int g_navDir = -1;
    uint64_t g_navNextNs = 0;

    const std::string &tr(const Text &t) { return (ps2gameui::isPtLanguage() && !t.pt.empty()) ? t.pt : t.en; }

    std::string esc(const std::string &s)
    {
        std::string out;
        for (char c : s)
        {
            switch (c)
            {
            case '&': out += "&amp;"; break;
            case '<': out += "&lt;"; break;
            case '>': out += "&gt;"; break;
            case '"': out += "&quot;"; break;
            default: out += c; break;
            }
        }
        return out;
    }

    Section *findSection(const std::string &id)
    {
        for (Section &s : g_sections)
            if (s.id == id)
                return &s;
        return nullptr;
    }

    // A real option replaces a placeholder line of the same (English) name, e.g. Display > HDR.
    void addItem(const std::string &section, Item item)
    {
        Section *s = findSection(section);
        if (!s)
        {
            std::fprintf(stderr, "[menu] unknown section '%s'\n", section.c_str());
            return;
        }
        for (Item &old : s->items)
            if (old.kind == Kind::Info && item.kind != Kind::Info && old.label.en == item.label.en)
            {
                old = std::move(item);
                g_dirty = true;
                return;
            }
        s->items.push_back(std::move(item));
        g_dirty = true;
    }

    Item toggle(Text label, std::function<bool()> get, std::function<void(bool)> set)
    {
        Item it{Kind::Toggle, std::move(label)};
        it.getBool = std::move(get);
        it.setBool = std::move(set);
        return it;
    }

    Item action(Text label, std::function<void()> run)
    {
        Item it{Kind::Action, std::move(label)};
        it.run = std::move(run);
        return it;
    }

    Section &curSection()
    {
        if (g_subpage == "hdr")
            return g_hdrSection;
        if (g_subpage == "ui")
            return g_uiSection;
        return g_sections[static_cast<size_t>(g_tab)];
    }

    void enterSubpage(const std::string &id)
    {
        g_parentRow = g_row;
        g_subpage = id;
        g_row = 0;
        g_col = 0;
        const auto &items = curSection().items;
        while (g_row < static_cast<int>(items.size()) - 1 && items[static_cast<size_t>(g_row)].kind == Kind::Info)
            ++g_row;
        g_scrollToSelection = true;
        g_dirty = true;
    }

    uint64_t currentHdrSignature()
    {
        const uint64_t cap = ps2post::hdrDisplayCapable.load(std::memory_order_relaxed) ? 1ull : 0ull;
        const uint64_t active = ps2post::hdrActive.load(std::memory_order_relaxed) ? 2ull : 0ull;
        const uint64_t fmt = static_cast<uint64_t>(ps2post::hdrActiveFormat.load(std::memory_order_relaxed)) << 2u;
        const uint64_t paper = static_cast<uint64_t>(std::lround(ps2post::effectiveHdrPaperNits())) << 6u;
        const uint64_t peak = static_cast<uint64_t>(std::lround(ps2post::effectiveHdrPeakNits())) << 20u;
        return cap | active | fmt | paper | peak;
    }

    Item info(Text label, Text value)
    {
        Item it{Kind::Info, std::move(label)};
        it.value = std::move(value);
        return it;
    }

    void initHdrSubpage()
    {
        g_hdrSection.items.clear();
        g_hdrSection.items.push_back(action({"< Back to Display", "< Voltar ao Vídeo"}, [] {
            g_subpage.clear();
            const int n = static_cast<int>(g_sections[static_cast<size_t>(g_tab)].items.size());
            g_row = std::clamp(g_parentRow, 0, std::max(n - 1, 0));
            g_col = 0;
            g_scrollToSelection = true;
            g_dirty = true;
        }));
        {
            Item st{Kind::Info, {"Screen", "Tela"}};
            st.getValue = []() -> Text {
                if (!ps2host::gpuPresent())
                    return {"Requires Vulkan", "Exige Vulkan"};
                if (!ps2post::hdrDisplayCapable.load(std::memory_order_relaxed) &&
                    !ps2post::hdrActive.load(std::memory_order_relaxed))
                    return {"SDR mode (OS HDR off)", "SDR (HDR off no sistema)"};
                if (ps2post::hdrActive.load(std::memory_order_relaxed))
                {
                    const char *fmt = (ps2post::hdrActiveFormat.load(std::memory_order_relaxed) == 2) ? "HDR10" : "scRGB";
                    char buf[64];
                    std::snprintf(buf, sizeof(buf), "%s (%.0f / %.0f nits)", fmt,
                                  ps2post::effectiveHdrPaperNits(), ps2post::effectiveHdrPeakNits());
                    return {buf, buf};
                }
                return {"HDR ready (off)", "HDR pronto (desligado)"};
            };
            g_hdrSection.items.push_back(std::move(st));
        }
        {
            Item note{Kind::Info, {"", ""}};
            note.getDynamicLabel = []() -> Text {
                if (!ps2host::gpuPresent())
                    return {"Switch to Vulkan renderer for native HDR.", "Use o renderizador Vulkan para HDR nativo."};
                if (!ps2post::hdrDisplayCapable.load(std::memory_order_relaxed) &&
                    !ps2post::hdrActive.load(std::memory_order_relaxed))
                    return {"Turn on HDR in OS display settings to enable HDR.", "Ative o HDR nas configurações de tela para usar HDR."};
                return {"Only bright scene lights rise above paper white.", "Só luzes da cena sobem acima do branco do papel."};
            };
            g_hdrSection.items.push_back(std::move(note));
        }
        {
            Item it{Kind::Choice, {"Output", "Saída"}};
            it.choices = {{"Auto", "Automático"}, {"Off", "Desligado"}, {"scRGB", "scRGB"}, {"HDR10", "HDR10"}};
            it.getIndex = [] {
                return std::clamp(ps2post::hdrMode.load(std::memory_order_relaxed), 0,
                                  static_cast<int>(ps2post::HdrMode::Count) - 1);
            };
            it.setIndex = [](int i) {
                const int clamped = std::clamp(i, 0, static_cast<int>(ps2post::HdrMode::Count) - 1);
                ps2post::hdrMode.store(clamped, std::memory_order_relaxed);
                ps2cfg::setString("video.hdr", ps2post::kHdrModeNames[clamped]);
                ps2cfg::save();
                ps2post::requestHdrSwapchainRefresh();
            };
            g_hdrSection.items.push_back(std::move(it));
        }
        {
            Item it{Kind::Choice, {"Contrast", "Contraste"}};
            it.choices = {{"Off", "Desligado"}, {"Low", "Baixo"}, {"Mid", "Médio"}, {"High", "Alto"}, {"Max", "Máximo"}};
            it.getIndex = [] {
                const float ov = ps2post::hdrContrastOverride.load(std::memory_order_relaxed);
                if (ov >= 0.0f)
                {
                    int best = 0;
                    for (int i = 1; i < static_cast<int>(std::size(ps2post::kHdrContrastValues)); ++i)
                        if (std::fabs(ps2post::kHdrContrastValues[i] - ov) <
                            std::fabs(ps2post::kHdrContrastValues[best] - ov))
                            best = i;
                    return best;
                }
                return std::clamp(ps2post::hdrContrast.load(std::memory_order_relaxed), 0,
                                  static_cast<int>(ps2post::HdrContrast::Count) - 1);
            };
            it.setIndex = [](int i) {
                const int clamped = std::clamp(i, 0, static_cast<int>(ps2post::HdrContrast::Count) - 1);
                ps2post::hdrContrastOverride.store(-1.0f, std::memory_order_relaxed);
                ps2post::hdrContrast.store(clamped, std::memory_order_relaxed);
                ps2cfg::setString("video.hdr_contrast", ps2post::kHdrContrastNames[clamped]);
                ps2cfg::save();
            };
            g_hdrSection.items.push_back(std::move(it));
        }
        {
            Item it{Kind::Choice, {"Lights", "Luzes"}};
            it.choices = {{"Off", "Desligado"}, {"Low", "Baixo"}, {"Mid", "Médio"}, {"High", "Alto"}};
            it.getIndex = [] {
                const float ov = ps2post::hdrLightsOverride.load(std::memory_order_relaxed);
                if (ov >= 0.0f)
                {
                    int best = 0;
                    for (int i = 1; i < static_cast<int>(std::size(ps2post::kHdrLightsValues)); ++i)
                        if (std::fabs(ps2post::kHdrLightsValues[i] - ov) <
                            std::fabs(ps2post::kHdrLightsValues[best] - ov))
                            best = i;
                    return best;
                }
                return std::clamp(ps2post::hdrLights.load(std::memory_order_relaxed), 0,
                                  static_cast<int>(ps2post::HdrLights::Count) - 1);
            };
            it.setIndex = [](int i) {
                const int clamped = std::clamp(i, 0, static_cast<int>(ps2post::HdrLights::Count) - 1);
                ps2post::hdrLightsOverride.store(-1.0f, std::memory_order_relaxed);
                ps2post::hdrLights.store(clamped, std::memory_order_relaxed);
                ps2cfg::setString("video.hdr_lights", ps2post::kHdrLightsNames[clamped]);
                ps2cfg::save();
            };
            g_hdrSection.items.push_back(std::move(it));
        }
        g_hdrSection.items.push_back(toggle({"Dynamic", "Dinâmico"},
                                            [] { return ps2post::hdrDynamic.load(std::memory_order_relaxed); },
                                            [](bool on) {
                                                ps2post::hdrDynamic.store(on, std::memory_order_relaxed);
                                                ps2cfg::setBool("video.hdr_dynamic", on);
                                                ps2cfg::save();
                                            }));
        {
            Item it{Kind::Choice, {"Paper white", "Brilho"}};
            it.choices.push_back({"Auto", "Automático"});
            for (size_t i = 1; i < std::size(ps2post::kHdrPaperChoices); ++i)
                it.choices.push_back({std::to_string(ps2post::kHdrPaperChoices[i]) + " nits", ""});
            it.getIndex = [] {
                return ps2post::hdrPaperChoiceIndex(ps2post::hdrPaperNits.load(std::memory_order_relaxed));
            };
            it.setIndex = [](int i) {
                const int clamped = std::clamp(i, 0, static_cast<int>(std::size(ps2post::kHdrPaperChoices)) - 1);
                const int nits = ps2post::kHdrPaperChoices[clamped];
                ps2post::hdrPaperNits.store(nits, std::memory_order_relaxed);
                ps2cfg::setInt("video.hdr_paper_nits", nits);
                ps2cfg::save();
            };
            g_hdrSection.items.push_back(std::move(it));
        }
        {
            Item it{Kind::Choice, {"Peak", "Pico"}};
            it.choices.push_back({"Auto", "Automático"});
            for (size_t i = 1; i < std::size(ps2post::kHdrPeakChoices); ++i)
                it.choices.push_back({std::to_string(ps2post::kHdrPeakChoices[i]) + " nits", ""});
            it.getIndex = [] {
                return ps2post::hdrPeakChoiceIndex(ps2post::hdrPeakNits.load(std::memory_order_relaxed));
            };
            it.setIndex = [](int i) {
                const int clamped = std::clamp(i, 0, static_cast<int>(std::size(ps2post::kHdrPeakChoices)) - 1);
                const int nits = ps2post::kHdrPeakChoices[clamped];
                ps2post::hdrPeakNits.store(nits, std::memory_order_relaxed);
                ps2cfg::setInt("video.hdr_peak_nits", nits);
                ps2cfg::save();
            };
            g_hdrSection.items.push_back(std::move(it));
        }
    }

    Item makeUiModeChoiceItem()
    {
        Item it{Kind::Choice, {"UI mode", "Modo da UI"}};
        it.choices = {{"Original (PS2)", "Original (PS2)"}, {"Nova (HD)", "Nova (HD)"}};
        it.getIndex = [] {
            return std::clamp(ps2post::uiMode.load(std::memory_order_relaxed), 0,
                              static_cast<int>(ps2post::UiMode::Count) - 1);
        };
        it.setIndex = [](int i) {
            const int clamped = std::clamp(i, 0, static_cast<int>(ps2post::UiMode::Count) - 1);
            ps2post::uiMode.store(clamped, std::memory_order_relaxed);
            ps2cfg::setString("ui.mode", ps2post::kUiModeNames[clamped]);
            ps2cfg::save();
        };
        return it;
    }

    void initUiSubpage()
    {
        g_uiSection.items.clear();
        g_uiSection.items.push_back(action({"< Back to Display", "< Voltar ao Vídeo"}, [] {
            g_subpage.clear();
            const int n = static_cast<int>(g_sections[static_cast<size_t>(g_tab)].items.size());
            g_row = std::clamp(g_parentRow, 0, std::max(n - 1, 0));
            g_col = 0;
            g_scrollToSelection = true;
            g_dirty = true;
        }));
        g_uiSection.items.push_back(makeUiModeChoiceItem());
        {
            Item it{Kind::Choice, {"Text size", "Tamanho do texto"}};
            for (int pct : ps2post::kUiTextScaleChoices)
                it.choices.push_back({std::to_string(pct) + "%", ""});
            it.getIndex = [] {
                return ps2post::uiTextScaleChoiceIndex(ps2post::uiTextScalePct.load(std::memory_order_relaxed));
            };
            it.setIndex = [](int i) {
                const int clamped = std::clamp(i, 0, static_cast<int>(std::size(ps2post::kUiTextScaleChoices)) - 1);
                const int pct = ps2post::clampUiTextScalePct(ps2post::kUiTextScaleChoices[clamped]);
                ps2post::uiTextScalePct.store(pct, std::memory_order_relaxed);
                ps2cfg::setInt("ui.text_scale", pct);
                ps2cfg::save();
            };
            g_uiSection.items.push_back(std::move(it));
        }
        {
            Item it{Kind::Choice, {"Text speed", "Velocidade do texto"}};
            it.choices = {{"Normal", "Normal"}, {"Slow", "Lenta"}, {"Fast", "Rápida"}, {"Instant", "Instantânea"}};
            it.getIndex = [] {
                return std::clamp(ps2post::uiTextSpeed.load(std::memory_order_relaxed), 0,
                                  static_cast<int>(ps2post::UiTextSpeed::Count) - 1);
            };
            it.setIndex = [](int i) {
                const int clamped = std::clamp(i, 0, static_cast<int>(ps2post::UiTextSpeed::Count) - 1);
                ps2post::uiTextSpeed.store(clamped, std::memory_order_relaxed);
                ps2cfg::setString("ui.text_speed", ps2post::kUiTextSpeedNames[clamped]);
                ps2cfg::save();
            };
            g_uiSection.items.push_back(std::move(it));
        }
        {
            Item it{Kind::Choice, {"Button icons", "Ícones de botões"}};
            it.choices = {{"Auto", "Automático"}, {"Xbox", "Xbox"}, {"PlayStation", "PlayStation"},
                          {"Nintendo", "Nintendo"}, {"Keyboard", "Teclado"}};
            it.getIndex = [] {
                return std::clamp(ps2post::uiPromptMode.load(std::memory_order_relaxed), 0,
                                  static_cast<int>(ps2post::UiPromptMode::Count) - 1);
            };
            it.setIndex = [](int i) {
                const int clamped = std::clamp(i, 0, static_cast<int>(ps2post::UiPromptMode::Count) - 1);
                ps2post::uiPromptMode.store(clamped, std::memory_order_relaxed);
                ps2cfg::setString("ui.prompts", ps2post::kUiPromptNames[clamped]);
                ps2cfg::save();
            };
            g_uiSection.items.push_back(std::move(it));
        }
        g_uiSection.items.push_back(toggle({"High contrast (7:1)", "Alto contraste (7:1)"},
                                           [] { return ps2post::uiHighContrast.load(std::memory_order_relaxed); },
                                           [](bool on) {
                                               ps2post::uiHighContrast.store(on, std::memory_order_relaxed);
                                               ps2cfg::setBool("ui.high_contrast", on);
                                               ps2cfg::save();
                                           }));
        g_uiSection.items.push_back(toggle({"Subtitle background", "Fundo de legendas"},
                                           [] { return ps2post::uiSubtitleBg.load(std::memory_order_relaxed); },
                                           [](bool on) {
                                               ps2post::uiSubtitleBg.store(on, std::memory_order_relaxed);
                                               ps2cfg::setBool("ui.subtitle_bg", on);
                                               ps2cfg::save();
                                           }));
        g_uiSection.items.push_back(toggle({"Colorblind symbols", "Símbolos de daltonismo"},
                                           [] { return ps2post::uiColorblindSymbols.load(std::memory_order_relaxed); },
                                           [](bool on) {
                                               ps2post::uiColorblindSymbols.store(on, std::memory_order_relaxed);
                                               ps2cfg::setBool("ui.colorblind_symbols", on);
                                               ps2cfg::save();
                                           }));
        g_uiSection.items.push_back(info({"Original keeps PS2 draws untouched", "Original mantém o PS2 intacto"}, {}));
    }

    void ensureBuiltins()
    {
        if (g_builtins)
            return;
        g_builtins = true;

        Section pad{"controller", {"Controller", "Controle"}};
        for (int b = 0; b < ps2input::kButtons; ++b)
        {
            Item it{Kind::PadBind, {ps2input::actionName(b, false), ps2input::actionName(b, true)}};
            it.bind = b;
            pad.items.push_back(std::move(it));
        }
        pad.items.push_back(toggle({"Vibration", "Vibração"}, ps2input::rumbleEnabled, ps2input::setRumbleEnabled));
        {
            Item it{Kind::Choice, {"Pressure ramp (digital buttons)", "Rampa de pressão (botões digitais)"}};
            it.choices = {{"Off", "Desligada"}, {"100 ms"}, {"250 ms"}, {"500 ms"}};
            it.getIndex = [] {
                const int ms = ps2input::pressureRampMs();
                int best = 0;
                for (int i = 1; i < 4; ++i)
                    if (std::abs(kRampChoices[i] - ms) < std::abs(kRampChoices[best] - ms))
                        best = i;
                return best;
            };
            it.setIndex = [](int i) { ps2input::setPressureRampMs(kRampChoices[i]); };
            pad.items.push_back(std::move(it));
        }
        pad.items.push_back(action({"Restore default buttons", "Restaurar botões padrão"}, ps2input::resetGamepad));
        g_sections.push_back(std::move(pad));

        Section keys{"keyboard", {"Keyboard", "Teclado"}};
        for (int a = 0; a < ps2input::kActions; ++a)
        {
            Item it{Kind::KeyBind, {ps2input::actionName(a, false), ps2input::actionName(a, true)}};
            it.bind = a;
            keys.items.push_back(std::move(it));
        }
        keys.items.push_back(action({"Restore default keys", "Restaurar teclas padrão"}, ps2input::resetKeyboard));
        g_sections.push_back(std::move(keys));

        Section display{"display", {"Display", "Vídeo"}};
        display.items.push_back(toggle({"VSync", "VSync"}, ps2host::vsync, [](bool on) {
            ps2host::setVsync(on);
            ps2cfg::setBool("display.vsync", on);
            ps2cfg::save();
        }));
        display.items.push_back(toggle({"FPS counter (F3)", "Contador de FPS (F3)"}, ps2host::showFps, ps2host::setShowFps));
        if (ps2host::gpuPresent())
        {
            Item it{Kind::Choice, {"Aspect ratio", "Proporção"}};
            it.choices = {{"Auto", "Automático"}, {"4:3", "4:3"}, {"16:9", "16:9"}, {"21:9", "21:9"}};
            it.getIndex = [] {
                return std::clamp(ps2post::aspectMode.load(std::memory_order_relaxed), 0,
                                  static_cast<int>(ps2post::AspectMode::Count) - 1);
            };
            it.setIndex = [](int i) {
                const int clamped = std::clamp(i, 0, static_cast<int>(ps2post::AspectMode::Count) - 1);
                ps2post::aspectMode.store(clamped, std::memory_order_relaxed);
                ps2cfg::setString("display.aspect_ratio", ps2post::kAspectNames[clamped]);
                ps2cfg::save();
            };
            display.items.push_back(std::move(it));
        }
        display.items.push_back(info({"Internal resolution", "Resolução interna"}, {"-"})); // bindRenderScale fills it
        display.items.push_back(info({"High scales need a strong GPU", "Escalas altas pedem uma GPU forte"}, {}));
        // Movies (plan 4.1): the menu writes the same atomics the decoder and the presenter read.
        display.items.push_back(toggle({"FMV: enhancements", "FMV: melhorias"}, [] { return ps2fmv::enabled.load(); }, [](bool on) {
            ps2fmv::enabled = on;
            ps2cfg::setBool("video.fmv", on);
            ps2cfg::save();
        }));
        display.items.push_back(toggle({"FMV: precise color", "FMV: cor precisa"}, [] { return ps2fmv::csc.load(); }, [](bool on) {
            ps2fmv::csc = on;
            ps2cfg::setBool("video.fmv_csc", on);
            ps2cfg::save();
        }));
        // Scaling, sharpening and banding live in the Vulkan presenter: nothing to change without it.
        if (ps2host::gpuPresent())
        {
            {
                Item it{Kind::Choice, {"FMV: scaling", "FMV: ampliação"}};
                it.choices = {{"Pixel (original)", "Pixel (original)"}, {"Bilinear", "Bilinear"}, {"Bicubic", "Bicúbica"},
                              {"Lanczos", "Lanczos"}};
                it.getIndex = [] { return ps2fmv::scale.load(); };
                it.setIndex = [](int i) {
                    ps2fmv::scale = i;
                    ps2cfg::setString("video.fmv_scale", ps2fmv::kScaleNames[i]);
                    ps2cfg::save();
                };
                display.items.push_back(std::move(it));
            }
            {
                Item it{Kind::Choice, {"FMV: sharpening", "FMV: nitidez"}};
                it.choices = {{"Off", "Desligada"}, {"Light", "Leve"}, {"Medium", "Média"}};
                it.getIndex = [] { return ps2fmv::sharpen.load(); };
                it.setIndex = [](int i) {
                    ps2fmv::sharpen = i;
                    ps2cfg::setString("video.fmv_sharpen", ps2fmv::kSharpenNames[i]);
                    ps2cfg::save();
                };
                display.items.push_back(std::move(it));
            }
            display.items.push_back(toggle({"FMV: smooth banding", "FMV: suavizar faixas"}, [] { return ps2fmv::deband.load(); }, [](bool on) {
                ps2fmv::deband = on;
                ps2cfg::setBool("video.fmv_deband", on);
                ps2cfg::save();
            }));
        }
        initHdrSubpage();
        {
            Item hdr = action({"HDR", "HDR"}, [] { enterSubpage("hdr"); });
            hdr.getValue = []() -> Text {
                if (!ps2host::gpuPresent())
                    return {"Unavailable", "Indisponível"};
                if (ps2post::hdrActive.load(std::memory_order_relaxed))
                    return (ps2post::hdrActiveFormat.load(std::memory_order_relaxed) == 2)
                               ? Text{"HDR10 >", "HDR10 >"}
                               : Text{"scRGB >", "scRGB >"};
                if (!ps2post::hdrDisplayCapable.load(std::memory_order_relaxed))
                    return {"SDR display >", "Tela SDR >"};
                return {"Off >", "Desligado >"};
            };
            display.items.push_back(std::move(hdr));
        }
        if (ps2host::gpuPresent())
        {
            {
                Item it{Kind::Choice, {"Deinterlacing", "Desentrelaçamento"}};
                it.choices = {{"Auto", "Automático"}, {"Bob", "Bob"}, {"Adaptive", "Adaptativo"}, {"Off", "Desligado"}};
                it.getIndex = [] {
                    return std::clamp(ps2post::deinterlace.load(std::memory_order_relaxed), 0,
                                      static_cast<int>(ps2post::DeinterlaceMode::Count) - 1);
                };
                it.setIndex = [](int i) {
                    const int clamped = std::clamp(i, 0, static_cast<int>(ps2post::DeinterlaceMode::Count) - 1);
                    ps2post::deinterlace.store(clamped, std::memory_order_relaxed);
                    ps2cfg::setString("video.deinterlace", ps2post::kDeinterlaceNames[clamped]);
                    ps2cfg::save();
                };
                display.items.push_back(std::move(it));
            }
            {
                Item it{Kind::Choice, {"Tonemap", "Tonemap"}};
                it.choices = {{"Off", "Desligado"}, {"ACES", "ACES"}, {"Reinhard", "Reinhard"}, {"Filmic", "Fílmico"}};
                it.getIndex = [] {
                    return std::clamp(ps2post::tonemap.load(std::memory_order_relaxed), 0,
                                      static_cast<int>(ps2post::TonemapMode::Count) - 1);
                };
                it.setIndex = [](int i) {
                    const int clamped = std::clamp(i, 0, static_cast<int>(ps2post::TonemapMode::Count) - 1);
                    ps2post::tonemap.store(clamped, std::memory_order_relaxed);
                    ps2cfg::setString("video.tonemap", ps2post::kTonemapNames[clamped]);
                    ps2cfg::save();
                };
                display.items.push_back(std::move(it));
            }
            display.items.push_back(toggle({"Anti-aliasing (FXAA)", "Anti-aliasing (FXAA)"},
                                           [] { return ps2post::fxaa.load(std::memory_order_relaxed); },
                                           [](bool on) {
                                               ps2post::fxaa.store(on, std::memory_order_relaxed);
                                               ps2cfg::setBool("video.fxaa", on);
                                               ps2cfg::save();
                                           }));
            {
                Item it{Kind::Choice, {"Sharpening (CAS)", "Nitidez (CAS)"}};
                it.choices.push_back({"Off", "Desligada"});
                for (int pct = 10; pct <= 100; pct += 10)
                    it.choices.push_back({std::to_string(pct) + "%", ""});
                it.getIndex = [] {
                    if (!ps2post::cas.load(std::memory_order_relaxed))
                        return 0;
                    const int step = static_cast<int>(std::lround(ps2post::casStrength.load(std::memory_order_relaxed) * 10.0f));
                    return std::clamp(step, 1, 10);
                };
                it.setIndex = [](int i) {
                    const int clamped = std::clamp(i, 0, 10);
                    if (clamped == 0)
                    {
                        ps2post::cas.store(false, std::memory_order_relaxed);
                        ps2cfg::setBool("video.cas", false);
                    }
                    else
                    {
                        const float s = static_cast<float>(clamped) * 0.1f;
                        ps2post::casStrength.store(s, std::memory_order_relaxed);
                        ps2post::cas.store(true, std::memory_order_relaxed);
                        ps2cfg::setBool("video.cas", true);
                        ps2cfg::setDouble("video.cas_strength", static_cast<double>(s));
                    }
                    ps2cfg::save();
                };
                display.items.push_back(std::move(it));
            }
            display.items.push_back(toggle({"CRT filter", "Filtro CRT"},
                                           [] { return ps2post::crt.load(std::memory_order_relaxed); },
                                           [](bool on) {
                                               ps2post::crt.store(on, std::memory_order_relaxed);
                                               ps2cfg::setBool("video.crt", on);
                                               ps2cfg::save();
                                           }));
            {
                Item it{Kind::Choice, {"Color grading (LUT)", "Correção de cor (LUT)"}};
                it.choices = {{"Off", "Desligado"}, {"Warm", "Quente"}, {"Cool", "Frio"}, {"Vivid", "Vívido"}, {"Vintage", "Retrô"}};
                const bool hasCustomPath = !ps2post::lutPath().empty() ||
                                           ps2post::lut.load(std::memory_order_relaxed) == static_cast<int>(ps2post::LutPreset::Custom);
                if (hasCustomPath)
                    it.choices.push_back({"Custom (.cube)", "Arquivo .cube"});
                it.getIndex = [maxIdx = static_cast<int>(it.choices.size()) - 1] {
                    return std::clamp(ps2post::lut.load(std::memory_order_relaxed), 0, maxIdx);
                };
                it.setIndex = [maxIdx = static_cast<int>(it.choices.size()) - 1](int i) {
                    const int clamped = std::clamp(i, 0, maxIdx);
                    ps2post::lut.store(clamped, std::memory_order_relaxed);
                    ps2post::bumpLutGeneration();
                    ps2cfg::setString("video.lut", ps2post::kLutNames[clamped]);
                    ps2cfg::save();
                };
                display.items.push_back(std::move(it));
            }
            {
                Item it{Kind::Choice, {"Separate UI", "UI Separada"}};
                it.choices = {{"Auto", "Auto"}, {"Off", "Desligado"}, {"On", "Ligado"}};
                it.getIndex = [maxIdx = static_cast<int>(it.choices.size()) - 1] {
                    return std::clamp(ps2post::separateUi.load(std::memory_order_relaxed), 0, maxIdx);
                };
                it.setIndex = [maxIdx = static_cast<int>(it.choices.size()) - 1](int i) {
                    const int clamped = std::clamp(i, 0, maxIdx);
                    ps2post::separateUi.store(clamped, std::memory_order_relaxed);
                    ps2cfg::setString("video.separate_ui", ps2post::kSeparateUiNames[clamped]);
                    ps2cfg::save();
                };
                display.items.push_back(std::move(it));
            }
            display.items.push_back(toggle({"Smooth Motion", "Smooth Motion"},
                                           [] { return ps2post::smoothMotion.load(std::memory_order_relaxed); },
                                           [](bool on) {
                                               ps2post::smoothMotion.store(on, std::memory_order_relaxed);
                                               ps2cfg::setBool("video.smooth_motion", on);
                                               ps2cfg::save();
                                           }));
            {
                Item it{Kind::Choice, {"Smooth Motion FPS", "FPS do Smooth Motion"}};
                it.choices = {{"Auto", "Automático"}, {"90"}, {"120"}, {"144"}, {"165"}, {"240"}};
                it.getIndex = [] {
                    return ps2post::smoothMotionFpsChoiceIndex(ps2post::smoothMotionTargetFps.load(std::memory_order_relaxed));
                };
                it.setIndex = [](int i) {
                    const int clamped = std::clamp(i, 0, static_cast<int>(std::size(ps2post::kSmoothMotionFpsChoices)) - 1);
                    ps2post::smoothMotionTargetFps.store(ps2post::kSmoothMotionFpsChoices[clamped], std::memory_order_relaxed);
                    ps2cfg::setString("video.smooth_motion_fps", ps2post::kSmoothMotionFpsNames[clamped]);
                    ps2cfg::save();
                };
                display.items.push_back(std::move(it));
            }
            {
                Item it{Kind::Choice, {"AO", "AO"}};
                it.choices = {{"Off", "Desligado"}, {"Low", "Baixa"}, {"Medium", "Média"}, {"High", "Alta"}};
                it.getIndex = [maxIdx = static_cast<int>(it.choices.size()) - 1] {
                    return std::clamp(ps2post::ao.load(std::memory_order_relaxed), 0, maxIdx);
                };
                it.setIndex = [maxIdx = static_cast<int>(it.choices.size()) - 1](int i) {
                    const int clamped = std::clamp(i, 0, maxIdx);
                    ps2post::ao.store(clamped, std::memory_order_relaxed);
                    ps2cfg::setString("video.ao", ps2post::kAoNames[clamped]);
                    ps2cfg::save();
                };
                display.items.push_back(std::move(it));
            }
            display.items.push_back(toggle({"Depth fog", "Névoa de profundidade"},
                                           [] { return ps2post::depthFog.load(std::memory_order_relaxed); },
                                           [](bool on) {
                                               ps2post::depthFog.store(on, std::memory_order_relaxed);
                                               ps2cfg::setBool("video.depth_fog", on);
                                               ps2cfg::save();
                                           }));
            display.items.push_back(toggle({"Contact shadows", "Sombras de contato"},
                                           [] { return ps2post::contactShadows.load(std::memory_order_relaxed); },
                                           [](bool on) {
                                               ps2post::contactShadows.store(on, std::memory_order_relaxed);
                                               ps2cfg::setBool("video.contact_shadows", on);
                                               ps2cfg::save();
                                           }));
            display.items.push_back(toggle({"Dynamic lighting", "Iluminação dinâmica"},
                                           [] { return ps2post::sceneLighting.load(std::memory_order_relaxed); },
                                           [](bool on) {
                                               ps2post::sceneLighting.store(on, std::memory_order_relaxed);
                                               ps2cfg::setBool("video.scene_lighting", on);
                                               ps2cfg::save();
                                           }));
            {
                Item it{Kind::Choice, {"Debug Z", "Debug Z"}};
                it.choices = {{"Off", "Desligado"}, {"Linear Z", "Z linear"}, {"Normals", "Normais"}, {"Scene class", "Classe de cena"}};
                it.getIndex = [maxIdx = static_cast<int>(it.choices.size()) - 1] {
                    return std::clamp(ps2post::debugDepth.load(std::memory_order_relaxed), 0, maxIdx);
                };
                it.setIndex = [maxIdx = static_cast<int>(it.choices.size()) - 1](int i) {
                    const int clamped = std::clamp(i, 0, maxIdx);
                    ps2post::debugDepth.store(clamped, std::memory_order_relaxed);
                    ps2cfg::setString("video.debug_z", ps2post::kDebugDepthNames[clamped]);
                    ps2cfg::save();
                };
                display.items.push_back(std::move(it));
            }
        }
        else
        {
            display.items.push_back(info({"Post-processing", "Pós-processamento"}, {"Requires Vulkan", "Exige Vulkan"}));
        }
        initUiSubpage();
        display.items.push_back(makeUiModeChoiceItem());
        {
            Item uiItem = action({"Interface (UI)", "Interface (UI)"}, [] { enterSubpage("ui"); });
            uiItem.getValue = []() -> Text {
                const int scale = ps2post::clampUiTextScalePct(ps2post::uiTextScalePct.load(std::memory_order_relaxed));
                const std::string s = (ps2post::isNovaUiActive() ? "Nova · " : "PS2 · ") + std::to_string(scale) + "% >";
                return {s, s};
            };
            display.items.push_back(std::move(uiItem));
        }
        g_sections.push_back(std::move(display));

        Section audio{"audio", {"Audio", "Áudio"}};
        {
            // Index for ps2x::audio::volumePercent: 0 master, 1 + bus.
            static const std::pair<int, Text> kVolumes[] = {{0, {"Master volume", "Volume geral"}},
                                                           {2, {"Music", "Música"}},
                                                           {1, {"Effects", "Efeitos"}},
                                                           {3, {"Voices", "Vozes"}},
                                                           {4, {"Videos", "Vídeos"}}};
            for (const auto &[index, label] : kVolumes)
            {
                Item it{Kind::Choice, label};
                for (int percent = 0; percent <= 100; percent += 10)
                    it.choices.push_back({std::to_string(percent) + "%", ""});
                it.getIndex = [index = index] { return (ps2x::audio::volumePercent(index) + 5) / 10; };
                it.setIndex = [index = index](int choice) { ps2x::audio::setVolumePercent(index, choice * 10); };
                audio.items.push_back(std::move(it));
            }
            audio.items.push_back(toggle({"Music at normal speed in turbo", "Música em velocidade normal no turbo"},
                                         [] { return ps2x::audio::g_musicWallClock.load(std::memory_order_relaxed); },
                                         ps2x::audio::setMusicWallClock));
        }
        g_sections.push_back(std::move(audio));

        Section sys{"system", {"System", "Sistema"}};
        {
            Item it{Kind::Choice, {"Language", "Idioma"}};
            it.choices = {{"Automatic", "Automático"}, {"English", "English"}, {"Português", "Português"}};
            it.getIndex = [] {
                const std::string lang = ps2cfg::getString("ui.language", "auto");
                return lang == "en" ? 1 : lang == "pt" ? 2 : 0;
            };
            it.setIndex = [](int i) {
                ps2cfg::setString("ui.language", i == 1 ? "en" : i == 2 ? "pt" : "auto");
                ps2cfg::save();
                ps2gameui::invalidateLanguageCache();
            };
            sys.items.push_back(std::move(it));
        }
        sys.items.push_back(action({"Resume", "Continuar"}, [] { ps2menu::close(); }));
        sys.items.push_back(action({"Quit game", "Sair do jogo"}, [] { g_quit.store(true, std::memory_order_relaxed); }));
        g_sections.push_back(std::move(sys));
    }

    // Render scale (plan 3.4). The GS only reaches the menu when the window opens, so this fills the built-in row.
    void bindRenderScale(GS &gs)
    {
        std::vector<Item> &items = findSection("display")->items;
        for (Item &row : items)
        {
            if (row.label.en != "Internal resolution")
                continue;
            if (!gs.hostGpuContext()) // CPU backend: always 1x, so no GPU warning either
            {
                row.value = {"1x (needs Vulkan)", "1x (exige Vulkan)"};
                std::erase_if(items, [](const Item &it) { return it.label.en == "High scales need a strong GPU"; });
                return;
            }
            // Same source as ps2host::openWindow. The menu keeps the requested value: renderScale() is what the
            // backend applied.
            static int scale = 1;
            static GSScaleMode mode = GSScaleMode::Sample;
            scale = std::clamp(ps2cfg::envInt("PS2X_GS_SCALE", "video.gs_scale", 1), 1, 8);
            mode = gsScaleModeByName(ps2cfg::envString("PS2X_GS_SCALE_MODE", "video.gs_scale_mode", "sample").c_str());
            row.kind = Kind::Choice;
            row.choices.clear();
            for (int s = 1; s <= 8; ++s)
                row.choices.push_back({std::to_string(s) + "x (" + std::to_string(640 * s) + "x" + std::to_string(512 * s) + ")", ""});
            row.getIndex = [] { return scale - 1; };
            row.setIndex = [&gs](int i) {
                scale = i + 1;
                gs.setRenderScale(static_cast<uint32_t>(scale), mode);
                std::fprintf(stderr, "[menu] gs_scale=%d (backend %ux)\n", scale, gs.renderScale());
                ps2cfg::setInt("video.gs_scale", scale);
                ps2cfg::save();
            };
            // After the scale's GPU hint, which belongs to the resolution row.
            const auto at = std::find_if(items.begin(), items.end(),
                                         [](const Item &it) { return it.label.en == "High scales need a strong GPU"; });
            auto insertAt = (at == items.end()) ? items.end() : (at + 1);
            if (mode != GSScaleMode::Replicate && gs.hardwareRasterAvailable() &&
                std::none_of(items.begin(), items.end(), [](const Item &it) { return it.label.en == "Rasterizer"; }))
            {
                Item raster{};
                raster.kind = Kind::Choice;
                raster.label = {"Rasterizer", "Rasterizador"};
                raster.choices = {{"Compute (B)", "Compute (B)"}, {"Hardware (C)", "Hardware (C)"}};
                raster.getIndex = [] { return mode == GSScaleMode::Hardware ? 1 : 0; };
                raster.setIndex = [&gs](int i) {
                    mode = i == 1 ? GSScaleMode::Hardware : GSScaleMode::Sample;
                    gs.setRenderScale(static_cast<uint32_t>(scale), mode);
                    std::fprintf(stderr, "[menu] gs_scale_mode=%s\n", i == 1 ? "hw" : "sample");
                    ps2cfg::setString("video.gs_scale_mode", i == 1 ? "hw" : "sample");
                    ps2cfg::save();
                };
                insertAt = items.insert(insertAt, std::move(raster)) + 1;
            }
            if (std::none_of(items.begin(), items.end(), [](const Item &it) { return it.label.en == "Texture filtering"; }))
            {
                static int texFilter = 0;
                static int texAnisoIdx = 0;
                static bool hdTex = false;
                static std::string hdPackPath;
                static constexpr uint32_t kAnisoValues[5] = {1u, 2u, 4u, 8u, 16u};

                texFilter = static_cast<int>(gs.textureFilter());
                const uint32_t curAniso = gs.textureAnisotropy();
                texAnisoIdx = curAniso >= 16u ? 4 : curAniso >= 8u ? 3 : curAniso >= 4u ? 2 : curAniso >= 2u ? 1 : 0;
                hdTex = gs.hdTexturesEnabled();
                hdPackPath = ps2cfg::envString("PS2X_HD_TEXTURES_PATH", "video.hd_textures_path", "");

                Item tf{};
                tf.kind = Kind::Choice;
                tf.label = {"Texture filtering", "Filtro de textura"};
                tf.choices = {{"PS2 (original)", "PS2 (original)"},
                              {"Nearest", "Sem filtro"},
                              {"Bilinear", "Bilinear"},
                              {"Sharp Bilinear", "Bilinear nítido"},
                              {"Bicubic", "Bicúbico"},
                              {"Jinc2", "Jinc2"},
                              {"xBR", "xBR"}};
                tf.getIndex = [] { return texFilter; };
                tf.setIndex = [&gs](int i) {
                    texFilter = std::clamp(i, 0, 6);
                    const auto f = static_cast<GSTexFilter>(texFilter);
                    gs.setTextureFilter(f, kAnisoValues[texAnisoIdx]);
                    ps2cfg::setString("video.tex_filter", gsTexFilterName(f));
                    ps2cfg::save();
                };
                insertAt = items.insert(insertAt, std::move(tf)) + 1;

                Item af{};
                af.kind = Kind::Choice;
                af.label = {"Anisotropic filtering", "Filtro anisotrópico"};
                af.choices = {{"Off", "Desligado"}, {"2x", "2x"}, {"4x", "4x"}, {"8x", "8x"}, {"16x", "16x"}};
                af.getIndex = [] { return texAnisoIdx; };
                af.setIndex = [&gs](int i) {
                    texAnisoIdx = std::clamp(i, 0, 4);
                    gs.setTextureFilter(static_cast<GSTexFilter>(texFilter), kAnisoValues[texAnisoIdx]);
                    ps2cfg::setInt("video.tex_anisotropy", static_cast<int>(kAnisoValues[texAnisoIdx]));
                    ps2cfg::save();
                };
                insertAt = items.insert(insertAt, std::move(af)) + 1;

                insertAt = items.insert(insertAt, toggle({"HD textures", "Texturas HD"}, [] { return hdTex; }, [&gs](bool on) {
                    gs.setHdTextures(on, hdPackPath, gs.hdGameId());
                    hdTex = gs.hdTexturesEnabled();
                    ps2cfg::setBool("video.hd_textures", hdTex);
                    ps2cfg::save();
                })) + 1;
                items.insert(insertAt, info({"Filters & HD need 2x+ and Hardware (C)", "Filtros e HD exigem 2x+ e Hardware (C)"}, {}));
            }
            return;
        }
    }

    // ---- RmlUi -> ImGui draw list (delegated to shared host in ps2_game_ui.cpp) ----

    constexpr const char *kDocument = R"(<rml><head><style>
body { width: 100%; height: 100%; font-family: Roboto; font-size: 17dp; color: #e6e8f2; }
div { display: block; }
#shade { position: absolute; left: 0; top: 0; right: 0; bottom: 0; background-color: #000000a8; }
#panel { position: absolute; left: 50%; top: 50%; width: 780dp; height: 622dp; margin-left: -410dp; margin-top: -327dp;
  padding: 16dp 20dp; background-color: #14151eff; border: 1dp #474d6b; border-radius: 6dp; }
#title { font-size: 26dp; height: 36dp; }
#tabs { height: 34dp; border-bottom: 1dp #474d6b; margin-bottom: 8dp; }
.tab { display: inline-block; height: 34dp; line-height: 34dp; padding: 0 16dp; color: #959bb5; }
.tab:hover { color: #ffffff; }
.tab.sel { color: #ffffff; background-color: #2d3253; border-radius: 4dp 4dp 0 0; }
#list { height: 512dp; overflow-y: auto; }
.row { height: 34dp; line-height: 34dp; padding: 0 10dp; }
.row:hover { background-color: #23273f; }
.row.sel { background-color: #343b66; }
.label { display: inline-block; width: 340dp; }
.label.full { width: 700dp; }
.val { display: inline-block; width: 180dp; padding: 0 8dp; color: #b9c4ff; }
.val.wide { width: 340dp; }
.val.cur { background-color: #5562b0; color: #ffffff; }
.dim { color: #7d849e; }
#hint { margin-top: 12dp; font-size: 14dp; color: #8a90aa; }
scrollbarvertical { width: 8dp; }
scrollbarvertical sliderbar { background-color: #4a5070; border-radius: 4dp; }
</style></head><body><div id="shade"></div><div id="panel"><div id="title"></div><div id="tabs"></div><div id="list"></div><div id="hint"></div></div></body></rml>)";

    bool selectable(const Item &it) { return it.kind != Kind::Info; }

    void firstRow()
    {
        g_row = 0;
        g_col = 0;
        const auto &items = curSection().items;
        while (g_row < static_cast<int>(items.size()) - 1 && !selectable(items[static_cast<size_t>(g_row)]))
            ++g_row;
    }

    std::string valueText(const Item &it, int col)
    {
        const bool pt = ps2gameui::isPtLanguage();
        if (it.getValue)
            return esc(tr(it.getValue()));
        switch (it.kind)
        {
        case Kind::Toggle:
            return it.getBool && it.getBool() ? (pt ? "Ligado" : "On") : (pt ? "Desligado" : "Off");
        case Kind::Choice:
        {
            const int i = it.getIndex ? it.getIndex() : 0;
            return i >= 0 && i < static_cast<int>(it.choices.size()) ? "&lt; " + esc(tr(it.choices[static_cast<size_t>(i)])) + " &gt;" : "-";
        }
        case Kind::Info:
            return esc(tr(it.value));
        case Kind::PadBind:
            return esc(ps2input::padLabel(ps2input::padBinding(it.bind), pt));
        case Kind::KeyBind:
            return esc(ps2input::keyLabel(ps2input::keyBinding(it.bind, col)));
        default:
            return "";
        }
    }

    void rebuild()
    {
        g_dirty = false;
        g_lastHdrSig = currentHdrSignature();
        if (!g_doc)
            return;
        const bool pt = ps2gameui::isPtLanguage();
        const char *titleText = nullptr;
        if (g_subpage == "hdr")
            titleText = pt ? "Pausado · Vídeo · HDR" : "Paused · Display · HDR";
        else if (g_subpage == "ui")
            titleText = pt ? "Pausado · Vídeo · Interface (UI)" : "Paused · Display · Interface (UI)";
        else
            titleText = pt ? "Pausado" : "Paused";
        g_doc->GetElementById("title")->SetInnerRML(titleText);

        std::string tabs;
        for (size_t i = 0; i < g_sections.size(); ++i)
            tabs += "<span class=\"tab" + std::string(static_cast<int>(i) == g_tab ? " sel" : "") + "\" id=\"tab-" +
                    std::to_string(i) + "\">" + esc(tr(g_sections[i].title)) + "</span>";
        g_doc->GetElementById("tabs")->SetInnerRML(tabs);

        std::string rows;
        const auto &items = curSection().items;
        for (size_t r = 0; r < items.size(); ++r)
        {
            const Item &it = items[r];
            const bool sel = static_cast<int>(r) == g_row;
            const std::string id = std::to_string(r);
            const Text dynLabel = it.getDynamicLabel ? it.getDynamicLabel() : it.label;
            const bool hasVal = it.getValue || it.kind != Kind::Action;
            const bool fullWidthInfo = (it.kind == Kind::Info && !it.getValue && it.value.en.empty() && it.value.pt.empty());
            rows += "<div class=\"row" + std::string(sel ? " sel" : "") + "\" id=\"row-" + id + "\"><span class=\"label" +
                    std::string(it.kind == Kind::Info ? " dim" : "") + std::string(fullWidthInfo ? " full" : "") + "\">" +
                    esc(tr(dynLabel)) + "</span>";
            const int cells = fullWidthInfo ? 0 : (it.kind == Kind::KeyBind ? ps2input::kKeysPerAction : (hasVal ? 1 : 0));
            for (int c = 0; c < cells; ++c)
            {
                const bool capturing = sel && g_capture != Capture::None && (it.kind != Kind::KeyBind || c == g_col);
                const bool cur = sel && (it.kind == Kind::KeyBind ? c == g_col : it.kind == Kind::PadBind);
                rows += "<span class=\"val" + std::string(cells == 1 ? " wide" : "") +
                        std::string(cur ? " cur" : "") + std::string(it.kind == Kind::Info ? " dim" : "") +
                        "\" id=\"cell-" + id + "-" + std::to_string(c) + "\">" + (capturing ? "..." : valueText(it, c)) + "</span>";
            }
            rows += "</div>";
        }
        g_doc->GetElementById("list")->SetInnerRML(rows);

        std::string hint;
        if (g_capture != Capture::None)
        {
            const std::string name = esc(tr(curSection().items[static_cast<size_t>(g_row)].label));
            if (g_capture == Capture::Key)
                hint = pt ? "Aperte uma tecla para " + name + ". Esc: cancelar · Delete: apagar"
                          : "Press a key for " + name + ". Esc: cancel · Delete: clear";
            else
                hint = pt ? "Aperte um botão do controle para " + name + " (5 s). Esc / Guide: cancelar · Delete: apagar"
                          : "Press a controller button for " + name + " (5 s). Esc / Guide: cancel · Delete: clear";
        }
        else if (!g_subpage.empty())
            hint = pt ? "Setas / direcional: mover · Enter / A: escolher · Esc / B: voltar ao Vídeo"
                      : "Arrows / D-pad: move · Enter / A: select · Esc / B: back to Display";
        else
            hint = pt ? "Setas / direcional: mover · Enter / A: escolher · Q E / LB RB: abas · Esc / B: voltar ao jogo"
                      : "Arrows / D-pad: move · Enter / A: select · Q E / LB RB: tabs · Esc / B: back to the game";
        g_doc->GetElementById("hint")->SetInnerRML(hint);
    }

    void setOpen(bool open)
    {
        if (g_open.load() == open)
            return;
        {
            std::lock_guard<std::mutex> lock(g_pauseMutex);
            g_open.store(open);
        }
        g_pauseCv.notify_all();
        g_capture = Capture::None;
        if (!g_subpage.empty())
        {
            g_subpage.clear();
            const int n = static_cast<int>(curSection().items.size());
            g_row = std::clamp(g_parentRow, 0, std::max(n - 1, 0));
            g_col = 0;
        }
        std::fill(std::begin(g_dpad), std::end(g_dpad), false);
        g_stickX = g_stickY = 0;
        g_navDir = -1;
        ps2gameui::invalidateLanguageCache(); // follow a system language change
        g_dirty = true;
        if (open)
            g_scrollToSelection = true;
        std::fprintf(stderr, "[menu] %s\n", open ? "open" : "closed");
    }

    void startCapture(Capture c)
    {
        g_capture = c;
        g_captureEndNs = SDL_GetTicksNS() + kCaptureNs;
        g_dirty = true;
    }

    void endCapture()
    {
        g_capture = Capture::None;
        g_dirty = true;
    }

    // dir: 0 = accept, -1 / +1 = left / right
    void activate(int dir)
    {
        auto &items = curSection().items;
        if (g_row < 0 || g_row >= static_cast<int>(items.size()))
            return;
        Item &it = items[static_cast<size_t>(g_row)];
        switch (it.kind)
        {
        case Kind::Toggle:
            if (it.getBool && it.setBool)
                it.setBool(!it.getBool());
            break;
        case Kind::Choice:
            if (it.getIndex && it.setIndex && !it.choices.empty())
            {
                const int n = static_cast<int>(it.choices.size());
                it.setIndex(((it.getIndex() + (dir < 0 ? n - 1 : 1)) % n + n) % n);
            }
            break;
        case Kind::Action:
            if (dir == 0 && it.run)
                it.run();
            break;
        case Kind::PadBind:
            if (dir == 0)
                startCapture(Capture::Pad);
            break;
        case Kind::KeyBind:
            if (dir == 0)
                startCapture(Capture::Key);
            else
                g_col = (g_col + 1) % ps2input::kKeysPerAction;
            break;
        case Kind::Info:
            break;
        }
        g_dirty = true;
    }

    void moveRow(int delta)
    {
        const auto &items = curSection().items;
        const int n = static_cast<int>(items.size());
        if (n == 0)
            return;
        int r = g_row;
        for (int i = 0; i < n; ++i)
        {
            r = (r + delta + n) % n;
            if (selectable(items[static_cast<size_t>(r)]))
                break;
        }
        g_row = r;
        g_dirty = true;
        g_scrollToSelection = true;
    }

    void moveTab(int delta)
    {
        g_subpage.clear();
        const int n = static_cast<int>(g_sections.size());
        g_tab = ((g_tab + delta) % n + n) % n;
        firstRow();
        g_dirty = true;
        g_scrollToSelection = true;
    }

    // 0 up, 1 down, 2 left, 3 right
    void navigate(int dir)
    {
        if (dir == 0 || dir == 1)
            moveRow(dir == 0 ? -1 : 1);
        else
            activate(dir == 2 ? -1 : 1);
    }

    void back()
    {
        if (g_capture != Capture::None)
            endCapture();
        else if (!g_subpage.empty())
        {
            g_subpage.clear();
            const int n = static_cast<int>(curSection().items.size());
            g_row = std::clamp(g_parentRow, 0, std::max(n - 1, 0));
            g_col = 0;
            g_scrollToSelection = true;
            g_dirty = true;
        }
        else
            setOpen(false);
    }

    // Element under the mouse -> ("row"/"cell"/"tab", row, col).
    bool hitTest(std::string &kind, int &a, int &b)
    {
        for (Rml::Element *el = g_ctx ? g_ctx->GetHoverElement() : nullptr; el; el = el->GetParentNode())
        {
            const std::string &id = el->GetId();
            int x = -1, y = -1;
            if (std::sscanf(id.c_str(), "cell-%d-%d", &x, &y) == 2 || std::sscanf(id.c_str(), "row-%d", &x) == 1 ||
                std::sscanf(id.c_str(), "tab-%d", &x) == 1)
            {
                kind = id.substr(0, id.find('-'));
                a = x;
                b = y < 0 ? 0 : y;
                return true;
            }
        }
        return false;
    }

    void mouseSelect(bool click)
    {
        std::string kind;
        int a = 0, b = 0;
        if (!hitTest(kind, a, b))
            return;
        if (kind == "tab")
        {
            if (click && a < static_cast<int>(g_sections.size()) && (a != g_tab || !g_subpage.empty()))
            {
                g_subpage.clear();
                g_tab = a;
                firstRow();
                g_dirty = true;
            }
            return;
        }
        const auto &items = curSection().items;
        if (a >= static_cast<int>(items.size()) || !selectable(items[static_cast<size_t>(a)]))
            return;
        const int col = items[static_cast<size_t>(a)].kind == Kind::KeyBind && kind == "cell" ? b : g_col;
        if (a != g_row || col != g_col)
        {
            g_row = a;
            g_col = col;
            g_dirty = true;
        }
        if (click)
            activate(0);
    }

    bool captureEvent(const SDL_Event &e)
    {
        const int bind = curSection().items[static_cast<size_t>(g_row)].bind;
        if (e.type == SDL_EVENT_KEY_DOWN)
        {
            if (e.key.repeat)
                return true;
            if (e.key.scancode == SDL_SCANCODE_ESCAPE)
                endCapture();
            else if (e.key.scancode == SDL_SCANCODE_DELETE)
            {
                if (g_capture == Capture::Key)
                    ps2input::setKeyBinding(bind, g_col, SDL_SCANCODE_UNKNOWN);
                else
                    ps2input::setPadBinding(bind, "");
                endCapture();
            }
            else if (g_capture == Capture::Key)
            {
                ps2input::setKeyBinding(bind, g_col, e.key.scancode);
                endCapture();
            }
            return true;
        }
        if (e.type == SDL_EVENT_GAMEPAD_BUTTON_DOWN || e.type == SDL_EVENT_GAMEPAD_AXIS_MOTION)
        {
            if (e.type == SDL_EVENT_GAMEPAD_BUTTON_DOWN && e.gbutton.button == SDL_GAMEPAD_BUTTON_GUIDE)
            {
                endCapture();
                return true;
            }
            if (g_capture == Capture::Pad)
            {
                const std::string src = ps2input::padSourceFromEvent(e);
                if (!src.empty())
                {
                    ps2input::setPadBinding(bind, src);
                    endCapture();
                }
            }
            else if (e.type == SDL_EVENT_GAMEPAD_BUTTON_DOWN)
                endCapture(); // a controller button while waiting for a key cancels
            return true;
        }
        if (e.type == SDL_EVENT_MOUSE_BUTTON_DOWN)
        {
            endCapture();
            return true;
        }
        return e.type == SDL_EVENT_KEY_UP || e.type == SDL_EVENT_GAMEPAD_BUTTON_UP || e.type == SDL_EVENT_MOUSE_BUTTON_UP ||
               e.type == SDL_EVENT_MOUSE_MOTION || e.type == SDL_EVENT_MOUSE_WHEEL || e.type == SDL_EVENT_TEXT_INPUT;
    }

    void setDpad(Uint8 button, bool down)
    {
        switch (button)
        {
        case SDL_GAMEPAD_BUTTON_DPAD_UP: g_dpad[0] = down; break;
        case SDL_GAMEPAD_BUTTON_DPAD_DOWN: g_dpad[1] = down; break;
        case SDL_GAMEPAD_BUTTON_DPAD_LEFT: g_dpad[2] = down; break;
        case SDL_GAMEPAD_BUTTON_DPAD_RIGHT: g_dpad[3] = down; break;
        default: break;
        }
    }

    bool openShortcut(const SDL_Event &e)
    {
        if (e.type == SDL_EVENT_KEY_DOWN)
        {
            if (e.key.repeat)
                return false;
            if (g_pcHotkeyMode.load(std::memory_order_relaxed))
                return e.key.scancode == SDL_SCANCODE_F10 ||
                       (e.key.scancode == SDL_SCANCODE_ESCAPE && (e.key.mod & SDL_KMOD_SHIFT));
            return e.key.scancode == SDL_SCANCODE_ESCAPE;
        }
        if (e.type != SDL_EVENT_GAMEPAD_BUTTON_DOWN)
            return false;
        if (e.gbutton.button == SDL_GAMEPAD_BUTTON_GUIDE)
            return true;
        // Back + Start together, for controllers whose Guide button the system keeps for itself.
        if (e.gbutton.button != SDL_GAMEPAD_BUTTON_BACK && e.gbutton.button != SDL_GAMEPAD_BUTTON_START)
            return false;
        SDL_Gamepad *pad = SDL_GetGamepadFromID(e.gbutton.which);
        return pad && SDL_GetGamepadButton(pad, SDL_GAMEPAD_BUTTON_BACK) && SDL_GetGamepadButton(pad, SDL_GAMEPAD_BUTTON_START);
    }
}

namespace ps2menu
{
    void addSection(const std::string &id, Text title)
    {
        ensureBuiltins();
        if (findSection(id))
            return;
        g_sections.push_back({id, std::move(title), {}});
        g_dirty = true;
    }

    void addToggle(const std::string &section, Text label, std::function<bool()> get, std::function<void(bool)> set)
    {
        ensureBuiltins();
        addItem(section, toggle(std::move(label), std::move(get), std::move(set)));
    }

    void addChoice(const std::string &section, Text label, std::vector<Text> choices, std::function<int()> get,
                   std::function<void(int)> set)
    {
        ensureBuiltins();
        Item it{Kind::Choice, std::move(label)};
        it.choices = std::move(choices);
        it.getIndex = std::move(get);
        it.setIndex = std::move(set);
        addItem(section, std::move(it));
    }

    void addAction(const std::string &section, Text label, std::function<void()> run)
    {
        ensureBuiltins();
        addItem(section, action(std::move(label), std::move(run)));
    }

    void addInfo(const std::string &section, Text label, Text value)
    {
        ensureBuiltins();
        addItem(section, info(std::move(label), std::move(value)));
    }

    bool isOpen() { return g_open.load(std::memory_order_relaxed); }
    void close() { setOpen(false); }
    void setPcHotkeyMode(bool on) { g_pcHotkeyMode.store(on, std::memory_order_relaxed); }
    bool pcHotkeyMode() { return g_pcHotkeyMode.load(std::memory_order_relaxed); }

    void setNativeMenuMode(bool enabled)
    {
        g_nativeMenuMode.store(enabled, std::memory_order_relaxed);
        if (enabled)
            setOpen(false);
    }

    bool nativeMenuMode()
    {
        return g_nativeMenuMode.load(std::memory_order_relaxed);
    }

    bool consumeNativeToggleRequest()
    {
        return g_nativeToggleRequested.exchange(false, std::memory_order_relaxed);
    }

    void requestQuit()
    {
        g_quit.store(true, std::memory_order_relaxed);
    }

    namespace bridge
    {
        bool gpuPresent() { return g_bridgeGpuPresent.load(std::memory_order_relaxed); }
        bool hardwareRasterAvailable() { return g_bridgeHwRasterAvailable.load(std::memory_order_relaxed); }

        bool isFullscreen() { return g_bridgeFullscreen.load(std::memory_order_relaxed); }
        void setFullscreen(bool on)
        {
            g_bridgeFullscreen.store(on, std::memory_order_relaxed);
            std::lock_guard<std::mutex> lock(g_bridgeMutex);
            g_bridgePending.fullscreen = true;
            g_bridgePending.wantFullscreen = on;
        }

        bool vsync() { return g_bridgeVsync.load(std::memory_order_relaxed); }
        void setVsync(bool on)
        {
            g_bridgeVsync.store(on, std::memory_order_relaxed);
            std::lock_guard<std::mutex> lock(g_bridgeMutex);
            g_bridgePending.vsync = true;
            g_bridgePending.wantVsync = on;
        }

        bool showFps() { return g_bridgeShowFps.load(std::memory_order_relaxed); }
        void setShowFps(bool on)
        {
            g_bridgeShowFps.store(on, std::memory_order_relaxed);
            std::lock_guard<std::mutex> lock(g_bridgeMutex);
            g_bridgePending.showFps = true;
            g_bridgePending.wantShowFps = on;
        }

        int renderScale() { return g_bridgeRenderScale.load(std::memory_order_relaxed); }
        void setRenderScale(int scale)
        {
            const int clamped = std::clamp(scale, 1, 8);
            g_bridgeRenderScale.store(clamped, std::memory_order_relaxed);
            std::lock_guard<std::mutex> lock(g_bridgeMutex);
            if (!g_bridgePending.scaleOrRaster)
                g_bridgePending.wantRaster = g_bridgeRasterMode.load(std::memory_order_relaxed);
            g_bridgePending.scaleOrRaster = true;
            g_bridgePending.wantScale = clamped;
        }

        int rasterizerMode() { return g_bridgeRasterMode.load(std::memory_order_relaxed); }
        void setRasterizerMode(int idx)
        {
            const int clamped = (idx != 0) ? 1 : 0;
            g_bridgeRasterMode.store(clamped, std::memory_order_relaxed);
            std::lock_guard<std::mutex> lock(g_bridgeMutex);
            if (!g_bridgePending.scaleOrRaster)
                g_bridgePending.wantScale = g_bridgeRenderScale.load(std::memory_order_relaxed);
            g_bridgePending.scaleOrRaster = true;
            g_bridgePending.wantRaster = clamped;
        }

        int textureFilter() { return g_bridgeTexFilter.load(std::memory_order_relaxed); }
        void setTextureFilter(int idx)
        {
            const int clamped = std::clamp(idx, 0, 6);
            g_bridgeTexFilter.store(clamped, std::memory_order_relaxed);
            std::lock_guard<std::mutex> lock(g_bridgeMutex);
            if (!g_bridgePending.texFilterOrAniso)
                g_bridgePending.wantAnisoIdx = g_bridgeTexAnisoIdx.load(std::memory_order_relaxed);
            g_bridgePending.texFilterOrAniso = true;
            g_bridgePending.wantTexFilter = clamped;
        }

        int textureAnisotropyIndex() { return g_bridgeTexAnisoIdx.load(std::memory_order_relaxed); }
        void setTextureAnisotropyIndex(int idx)
        {
            const int clamped = std::clamp(idx, 0, 4);
            g_bridgeTexAnisoIdx.store(clamped, std::memory_order_relaxed);
            std::lock_guard<std::mutex> lock(g_bridgeMutex);
            if (!g_bridgePending.texFilterOrAniso)
                g_bridgePending.wantTexFilter = g_bridgeTexFilter.load(std::memory_order_relaxed);
            g_bridgePending.texFilterOrAniso = true;
            g_bridgePending.wantAnisoIdx = clamped;
        }

        bool hdTextures() { return g_bridgeHdTextures.load(std::memory_order_relaxed); }
        void setHdTextures(bool on)
        {
            g_bridgeHdTextures.store(on, std::memory_order_relaxed);
            std::lock_guard<std::mutex> lock(g_bridgeMutex);
            g_bridgePending.hdTextures = true;
            g_bridgePending.wantHdTextures = on;
        }
    }
}

namespace ps2menu::host
{
    void init(SDL_Window *window, GS &gs)
    {
        g_window = window;
        g_gs = &gs;
        g_quit.store(false, std::memory_order_relaxed);
        g_nativeToggleRequested.store(false, std::memory_order_relaxed);
        g_comboHeld = false;
        initBridge(gs);
        if (g_nativeMenuMode.load(std::memory_order_relaxed))
            return;
        ensureBuiltins();
        bindRenderScale(gs);
        int w = 1280, h = 720;
        SDL_GetWindowSize(window, &w, &h);
        if (!ps2gameui::acquireRmlHost())
        {
            std::fprintf(stderr, "[menu] RmlUi failed to start\n");
            return;
        }
        g_rmlReady = true;
        g_ctx = Rml::CreateContext("pause", Rml::Vector2i(std::max(w, 1), std::max(h, 1)));
        if (g_ctx)
        {
            g_ctx->SetDensityIndependentPixelRatio(std::max(0.5f, static_cast<float>(h) / 720.0f));
            g_doc = g_ctx->LoadDocumentFromMemory(kDocument, "[pause menu]");
        }
        if (!g_doc)
        {
            std::fprintf(stderr, "[menu] document failed to load\n");
            return;
        }
        g_doc->Show();
        firstRow();
    }

    void shutdown()
    {
        setOpen(false);
        g_gs = nullptr;
        g_window = nullptr;
        g_doc = nullptr;
        if (g_ctx)
        {
            Rml::RemoveContext("pause");
            g_ctx = nullptr;
        }
        if (g_rmlReady)
        {
            ps2gameui::releaseRmlHost();
            g_rmlReady = false;
        }
    }

    void freeTextures()
    {
        ps2gameui::freeTextures();
    }

    bool handleEvent(const SDL_Event &e)
    {
        if (g_nativeMenuMode.load(std::memory_order_relaxed))
        {
            if (g_comboHeld && (e.type == SDL_EVENT_GAMEPAD_BUTTON_DOWN || e.type == SDL_EVENT_GAMEPAD_BUTTON_UP) &&
                (e.gbutton.button == SDL_GAMEPAD_BUTTON_BACK || e.gbutton.button == SDL_GAMEPAD_BUTTON_START))
            {
                if (e.type == SDL_EVENT_GAMEPAD_BUTTON_UP)
                    g_comboHeld = false;
                return true;
            }
            if (openShortcut(e))
            {
                g_nativeToggleRequested.store(true, std::memory_order_relaxed);
                g_comboHeld = (e.type == SDL_EVENT_GAMEPAD_BUTTON_DOWN && e.gbutton.button != SDL_GAMEPAD_BUTTON_GUIDE);
                return true;
            }
            return false;
        }
        if (!g_doc)
            return false;
        if (!g_open.load())
        {
            if (!openShortcut(e))
                return false;
            setOpen(true);
            g_comboHeld = e.type == SDL_EVENT_GAMEPAD_BUTTON_DOWN && e.gbutton.button != SDL_GAMEPAD_BUTTON_GUIDE;
            return true;
        }
        if (g_comboHeld && (e.type == SDL_EVENT_GAMEPAD_BUTTON_DOWN || e.type == SDL_EVENT_GAMEPAD_BUTTON_UP) &&
            (e.gbutton.button == SDL_GAMEPAD_BUTTON_BACK || e.gbutton.button == SDL_GAMEPAD_BUTTON_START))
        {
            if (e.type == SDL_EVENT_GAMEPAD_BUTTON_UP)
                g_comboHeld = false;
            return true;
        }
        if (g_capture != Capture::None)
            return captureEvent(e);

        switch (e.type)
        {
        case SDL_EVENT_KEY_DOWN:
            switch (e.key.scancode)
            {
            case SDL_SCANCODE_UP: navigate(0); break;
            case SDL_SCANCODE_DOWN: navigate(1); break;
            case SDL_SCANCODE_LEFT: navigate(2); break;
            case SDL_SCANCODE_RIGHT: navigate(3); break;
            case SDL_SCANCODE_RETURN:
            case SDL_SCANCODE_KP_ENTER:
            case SDL_SCANCODE_SPACE:
                if (!e.key.repeat && !(e.key.mod & SDL_KMOD_ALT))
                    activate(0);
                break;
            case SDL_SCANCODE_ESCAPE:
                if (!e.key.repeat)
                {
                    if (g_pcHotkeyMode.load(std::memory_order_relaxed) && (e.key.mod & SDL_KMOD_SHIFT))
                        setOpen(false);
                    else
                        back();
                }
                break;
            case SDL_SCANCODE_BACKSPACE:
                if (!e.key.repeat)
                    back();
                break;
            case SDL_SCANCODE_F10:
                if (!e.key.repeat && g_pcHotkeyMode.load(std::memory_order_relaxed))
                    setOpen(false);
                break;
            case SDL_SCANCODE_Q:
            case SDL_SCANCODE_PAGEUP: moveTab(-1); break;
            case SDL_SCANCODE_E:
            case SDL_SCANCODE_PAGEDOWN: moveTab(1); break;
            case SDL_SCANCODE_TAB: moveTab((e.key.mod & SDL_KMOD_SHIFT) ? -1 : 1); break;
            default: break;
            }
            return true;
        case SDL_EVENT_GAMEPAD_BUTTON_DOWN:
            switch (e.gbutton.button)
            {
            case SDL_GAMEPAD_BUTTON_SOUTH: activate(0); break;
            case SDL_GAMEPAD_BUTTON_EAST: back(); break;
            case SDL_GAMEPAD_BUTTON_LEFT_SHOULDER: moveTab(-1); break;
            case SDL_GAMEPAD_BUTTON_RIGHT_SHOULDER: moveTab(1); break;
            case SDL_GAMEPAD_BUTTON_START:
            case SDL_GAMEPAD_BUTTON_GUIDE: setOpen(false); break;
            default: setDpad(e.gbutton.button, true); break;
            }
            return true;
        case SDL_EVENT_GAMEPAD_BUTTON_UP:
            setDpad(e.gbutton.button, false);
            return true;
        case SDL_EVENT_GAMEPAD_AXIS_MOTION:
            if (e.gaxis.axis == SDL_GAMEPAD_AXIS_LEFTX)
                g_stickX = e.gaxis.value;
            else if (e.gaxis.axis == SDL_GAMEPAD_AXIS_LEFTY)
                g_stickY = e.gaxis.value;
            return true;
        case SDL_EVENT_MOUSE_MOTION:
            g_ctx->ProcessMouseMove(static_cast<int>(e.motion.x), static_cast<int>(e.motion.y), 0);
            mouseSelect(false);
            return true;
        case SDL_EVENT_MOUSE_BUTTON_DOWN:
            g_ctx->ProcessMouseMove(static_cast<int>(e.button.x), static_cast<int>(e.button.y), 0);
            if (e.button.button == SDL_BUTTON_LEFT)
            {
                g_ctx->ProcessMouseButtonDown(0, 0);
                mouseSelect(true);
            }
            else if (e.button.button == SDL_BUTTON_RIGHT)
                back();
            return true;
        case SDL_EVENT_MOUSE_BUTTON_UP:
            if (e.button.button == SDL_BUTTON_LEFT)
                g_ctx->ProcessMouseButtonUp(0, 0);
            return true;
        case SDL_EVENT_MOUSE_WHEEL:
            g_ctx->ProcessMouseWheel(-e.wheel.y, 0); // SDL: positive = away from the user; RmlUi: positive = down
            return true;
        case SDL_EVENT_KEY_UP:
        case SDL_EVENT_TEXT_INPUT:
            return true;
        default:
            return false; // window, device and quit events stay with the host
        }
    }

    void update()
    {
        drainAndSyncBridge();
        if (g_nativeMenuMode.load(std::memory_order_relaxed))
        {
            if (g_ctx || g_doc || g_rmlReady)
            {
                g_doc = nullptr;
                if (g_ctx)
                {
                    Rml::RemoveContext("pause");
                    g_ctx = nullptr;
                }
                if (g_rmlReady)
                {
                    ps2gameui::releaseRmlHost();
                    g_rmlReady = false;
                }
            }
            return;
        }
        // Pause the audio device only while the EE is really parked (an FMV keeps playing behind the menu).
        const bool wantPaused = g_open.load() && g_parked.load();
        if (wantPaused != g_audioPaused && ps2host::audioDevice())
        {
            if (wantPaused)
                SDL_PauseAudioDevice(ps2host::audioDevice());
            else
                SDL_ResumeAudioDevice(ps2host::audioDevice());
            g_audioPaused = wantPaused;
        }
        if (!g_open.load())
            return;
        const uint64_t now = SDL_GetTicksNS();
        if (g_capture != Capture::None)
        {
            if (now >= g_captureEndNs)
                endCapture();
            return;
        }
        int dir = -1;
        for (int i = 0; i < 4 && dir < 0; ++i)
            if (g_dpad[i])
                dir = i;
        if (dir < 0)
        {
            if (g_stickY < -kStickNav)
                dir = 0;
            else if (g_stickY > kStickNav)
                dir = 1;
            else if (g_stickX < -kStickNav)
                dir = 2;
            else if (g_stickX > kStickNav)
                dir = 3;
        }
        if (dir != g_navDir)
        {
            g_navDir = dir;
            if (dir >= 0)
            {
                navigate(dir);
                g_navNextNs = now + kRepeatDelayNs;
            }
        }
        else if (dir >= 0 && now >= g_navNextNs)
        {
            navigate(dir);
            g_navNextNs = now + kRepeatNs;
        }
    }

    // Test runs (PS2X_INPUT_SIM): log the selection and where the tabs and rows are, so scripts can aim the mouse.
    void traceState()
    {
        static std::string last;
        char buf[128];
        std::snprintf(buf, sizeof(buf), "tab=%d sub=%s row=%d col=%d capture=%d",
                      g_tab, g_subpage.empty() ? "-" : g_subpage.c_str(), g_row, g_col, static_cast<int>(g_capture));
        if (last == buf)
            return;
        const size_t sp1 = last.find(' ');
        const size_t sp2 = sp1 == std::string::npos ? std::string::npos : last.find(' ', sp1 + 1);
        const size_t nsp1 = std::string(buf).find(' ');
        const size_t nsp2 = nsp1 == std::string::npos ? std::string::npos : std::string(buf).find(' ', nsp1 + 1);
        const bool layout = (sp2 == std::string::npos || nsp2 == std::string::npos) ||
                            std::string_view(last).substr(0, sp2) != std::string_view(buf, nsp2);
        last = buf;
        std::fprintf(stderr, "[menu] %s\n", buf);
        if (!layout)
            return;
        auto box = [](Rml::Element *el) {
            const Rml::Vector2f at = el->GetAbsoluteOffset(Rml::BoxArea::Border);
            const Rml::Vector2f size = el->GetBox().GetSize(Rml::BoxArea::Border);
            std::fprintf(stderr, "[menu] box %s %.0f %.0f %.0f %.0f\n", el->GetId().c_str(), at.x, at.y, size.x, size.y);
        };
        for (size_t i = 0; i < g_sections.size(); ++i)
            if (Rml::Element *el = g_doc->GetElementById("tab-" + std::to_string(i)))
                box(el);
        for (size_t r = 0; r < curSection().items.size(); ++r)
            if (Rml::Element *el = g_doc->GetElementById("row-" + std::to_string(r)))
                box(el);
    }

    void render()
    {
        if (g_nativeMenuMode.load(std::memory_order_relaxed))
            return;
        if (!g_open.load() || !g_ctx || !g_doc)
            return;
        const ImVec2 size = ImGui::GetIO().DisplaySize;
        const Rml::Vector2i dims(std::max(1, static_cast<int>(size.x)), std::max(1, static_cast<int>(size.y)));
        if (dims != g_ctx->GetDimensions())
        {
            g_ctx->SetDimensions(dims);
            g_ctx->SetDensityIndependentPixelRatio(std::max(0.5f, static_cast<float>(dims.y) / 720.0f));
        }
        if (g_dirty || currentHdrSignature() != g_lastHdrSig)
            rebuild();
        g_ctx->Update();
        if (g_scrollToSelection)
        {
            g_scrollToSelection = false;
            if (Rml::Element *row = g_doc->GetElementById("row-" + std::to_string(g_row)))
                row->ScrollIntoView(Rml::ScrollIntoViewOptions(Rml::ScrollAlignment::Nearest));
        }
        ps2gameui::setRenderTargetDrawList(ImGui::GetForegroundDrawList(), size.x, size.y);
        g_ctx->Render();
        if (ps2input::simulating())
            traceState();
    }

    bool quitRequested() { return g_quit.load(std::memory_order_relaxed); }
}

namespace ps2host
{
    bool waitWhileMenuOpen(int timeoutMs)
    {
        if (!g_open.load())
        {
            g_parked.store(false);
            return false;
        }
        g_parked.store(true);
        std::unique_lock<std::mutex> lock(g_pauseMutex);
        g_pauseCv.wait_for(lock, std::chrono::milliseconds(timeoutMs), [] { return !g_open.load(); });
        return true; // the caller asks again; the next call returns false once the menu closed
    }
}
