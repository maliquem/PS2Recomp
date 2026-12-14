#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

namespace ps2post
{
    enum class DeinterlaceMode : int
    {
        Auto = 0,
        Bob = 1,
        Adaptive = 2,
        Off = 3,
        Count
    };
    inline constexpr const char *kDeinterlaceNames[] = {"auto", "bob", "adaptive", "off"};

    enum class TonemapMode : int
    {
        Off = 0,
        Aces = 1,
        Reinhard = 2,
        Filmic = 3,
        Count
    };
    inline constexpr const char *kTonemapNames[] = {"off", "aces", "reinhard", "filmic"};

    enum class LutPreset : int
    {
        Off = 0,
        Warm = 1,
        Cool = 2,
        Vivid = 3,
        Vintage = 4,
        Custom = 5,
        Count
    };
    inline constexpr const char *kLutNames[] = {"off", "warm", "cool", "vivid", "vintage", "custom"};

    enum class SeparateUiMode : int
    {
        Auto = 0,
        Off = 1,
        On = 2,
        Count
    };
    inline constexpr const char *kSeparateUiNames[] = {"auto", "off", "on"};

    enum class AspectMode : int
    {
        Auto = 0,
        FourThree = 1,
        SixteenNine = 2,
        TwentyOneNine = 3,
        Count
    };
    inline constexpr const char *kAspectNames[] = {"auto", "4:3", "16:9", "21:9"};
    inline constexpr int kSmoothMotionFpsChoices[] = {0, 90, 120, 144, 165, 240};
    inline constexpr const char *kSmoothMotionFpsNames[] = {"auto", "90", "120", "144", "165", "240"};

    enum class UiMode : int
    {
        Original = 0,
        Nova = 1,
        Count
    };
    inline constexpr const char *kUiModeNames[] = {"original", "nova"};

    enum class UiTextSpeed : int
    {
        Normal = 0,
        Slow = 1,
        Fast = 2,
        Instant = 3,
        Count
    };
    inline constexpr const char *kUiTextSpeedNames[] = {"normal", "slow", "fast", "instant"};

    enum class UiPromptMode : int
    {
        Auto = 0,
        Xbox = 1,
        PlayStation = 2,
        Nintendo = 3,
        Keyboard = 4,
        Count
    };
    inline constexpr const char *kUiPromptNames[] = {"auto", "xbox", "playstation", "nintendo", "keyboard"};
    inline constexpr int kUiTextScaleChoices[] = {80, 90, 100, 110, 125, 140, 150};

    enum class HdrMode : int
    {
        Auto = 0,
        Off = 1,
        ScRgb = 2,
        Hdr10 = 3,
        Count
    };
    inline constexpr const char *kHdrModeNames[] = {"auto", "off", "scrgb", "hdr10"};

    enum class HdrContrast : int
    {
        Off = 0,
        Low = 1,
        Mid = 2,
        High = 3,
        Max = 4,
        Count
    };
    inline constexpr const char *kHdrContrastNames[] = {"off", "low", "mid", "high", "max"};
    inline constexpr float kHdrContrastValues[] = {0.0f, 0.4f, 0.7f, 1.0f, 1.4f};

    enum class HdrLights : int
    {
        Off = 0,
        Low = 1,
        Mid = 2,
        High = 3,
        Count
    };
    inline constexpr const char *kHdrLightsNames[] = {"off", "low", "mid", "high"};
    inline constexpr float kHdrLightsValues[] = {0.0f, 0.3f, 0.6f, 0.9f};

    inline constexpr int kHdrPaperChoices[] = {0, 160, 200, 240, 280, 320, 360, 400};
    inline constexpr int kHdrPeakChoices[] = {0, 400, 600, 800, 1000, 1200, 1500, 2000};

    enum class AoMode : int
    {
        Off = 0,
        Low = 1,
        Medium = 2,
        High = 3,
        Count
    };
    inline constexpr const char *kAoNames[] = {"off", "low", "medium", "high"};

    enum class DebugDepthMode : int
    {
        Off = 0,
        LinearZ = 1,
        Normals = 2,
        SceneClass = 3,
        Count
    };
    inline constexpr const char *kDebugDepthNames[] = {"off", "z", "normals", "class"};

    struct Lut3D
    {
        uint32_t size = 0u;
        std::array<float, 3> domainMin{0.0f, 0.0f, 0.0f};
        std::array<float, 3> domainMax{1.0f, 1.0f, 1.0f};
        // size^3 * 4 floats (RGBA, R fastest, then G, then B).
        std::vector<float> rgba;

        bool valid() const
        {
            return size >= 2u && rgba.size() == static_cast<size_t>(size) * size * size * 4u;
        }
    };

    inline std::atomic<int> deinterlace{static_cast<int>(DeinterlaceMode::Auto)};
    inline std::atomic<int> tonemap{static_cast<int>(TonemapMode::Off)};
    inline std::atomic<bool> fxaa{false};
    inline std::atomic<bool> cas{false};
    inline std::atomic<float> casStrength{0.5f};
    inline std::atomic<bool> crt{false};
    inline std::atomic<int> lut{static_cast<int>(LutPreset::Off)};
    inline std::atomic<int> separateUi{static_cast<int>(SeparateUiMode::Auto)};
    inline std::atomic<int> aspectMode{static_cast<int>(AspectMode::Auto)};
    inline std::atomic<float> hostWindowAspect{4.0f / 3.0f};
    inline std::atomic<bool> swapchainOpaqueAlpha{true}; // false only on non-OPAQUE SDR swapchains
    inline std::atomic<bool> widescreenSupported{true}; // false only when SDL_Renderer CPU fallback is active
    inline std::atomic<bool> smoothMotion{false};
    inline std::atomic<int> smoothMotionTargetFps{0}; // 0 = auto (display refresh)

    // Nova UI (Fase 1): defaults preserve Original (PS2) fidelity cleanly.
    inline std::atomic<int> uiMode{static_cast<int>(UiMode::Original)};
    inline std::atomic<int> uiTextScalePct{100};
    inline std::atomic<int> uiTextSpeed{static_cast<int>(UiTextSpeed::Normal)};
    inline std::atomic<int> uiPromptMode{static_cast<int>(UiPromptMode::Auto)};
    inline std::atomic<bool> uiHighContrast{false};
    inline std::atomic<bool> uiSubtitleBg{false};
    inline std::atomic<bool> uiColorblindSymbols{false};

    // Etapa N: Native HDR output & scene grading (UI stays at paper white).
    inline std::atomic<int> hdrMode{static_cast<int>(HdrMode::Auto)};
    inline std::atomic<int> hdrContrast{static_cast<int>(HdrContrast::Off)};
    inline std::atomic<float> hdrContrastOverride{-1.0f}; // >= 0 when set numerically via env
    inline std::atomic<int> hdrLights{static_cast<int>(HdrLights::Off)};
    inline std::atomic<float> hdrLightsOverride{-1.0f}; // >= 0 when set numerically via PS2X_HDR_BOOST
    inline std::atomic<bool> hdrDynamic{false};
    inline std::atomic<int> hdrPaperNits{0}; // 0 = Auto (Windows SDR white level)
    inline std::atomic<int> hdrPeakNits{0};  // 0 = Auto (display headroom peak)
    inline std::atomic<bool> hdrGamma22{false};
    inline std::atomic<float> hdrKnee{0.6f};
    inline std::atomic<bool> hdrDebugTint{false};
    inline std::atomic<bool> hdrForce{false};
    inline std::atomic<uint64_t> hdrSwapchainEpoch{1u};

    // Runtime display/swapchain status updated by VkPresenter / host window events.
    inline std::atomic<bool> hdrActive{false};
    inline std::atomic<int> hdrActiveFormat{0}; // 0 = SDR, 1 = scRGB, 2 = HDR10
    inline std::atomic<bool> hdrDisplayCapable{false};
    inline std::atomic<bool> hdrScRgbSupported{false};
    inline std::atomic<bool> hdrHdr10Supported{false};
    inline std::atomic<float> hdrSdrWhiteNits{80.0f};
    inline std::atomic<float> hdrDisplayPeakNits{80.0f};

    // Etapa J: Depth-based lighting enhancements (all off by default per Regra 1).
    inline std::atomic<int> ao{static_cast<int>(AoMode::Off)};
    inline std::atomic<bool> depthFog{false};
    inline std::atomic<bool> contactShadows{false};
    inline std::atomic<bool> sceneLighting{false};
    inline std::atomic<int> debugDepth{static_cast<int>(DebugDepthMode::Off)};

    DeinterlaceMode deinterlaceByName(const char *name);
    TonemapMode tonemapByName(const char *name);
    LutPreset lutByName(const char *name);
    SeparateUiMode separateUiByName(const char *name);
    AspectMode aspectByName(const char *name);
    UiMode uiModeByName(const char *name);
    UiTextSpeed uiTextSpeedByName(const char *name);
    UiPromptMode uiPromptModeByName(const char *name);
    int clampUiTextScalePct(int pct);
    int uiTextScaleChoiceIndex(int pct);
    float uiTextScaleFactor();
    bool isNovaUiActive();
    HdrMode hdrModeByName(const char *name);
    HdrContrast hdrContrastByName(const char *name);
    HdrLights hdrLightsByName(const char *name);
    AoMode aoByName(const char *name);
    DebugDepthMode debugDepthByName(const char *name);
    bool isDepthEffectActive();
    int hdrPaperChoiceIndex(int nits);
    int hdrPeakChoiceIndex(int nits);
    int clampHdrPaperNits(int nits);
    int clampHdrPeakNits(int nits);
    float hdrContrastValue();
    float hdrLightsValue();
    float effectiveHdrPaperNits();
    float effectiveHdrPeakNits();
    bool isHdrGradingActive();
    void requestHdrSwapchainRefresh();
    int smoothMotionTargetFpsByName(const char *name);
    int smoothMotionFpsChoiceIndex(int fps);
    float resolveTargetAspect();
    bool isWidescreenRequested();
    bool isUiSeparationActive();

    void setLutPath(const std::string &path);
    std::string lutPath();
    void bumpLutGeneration();
    uint64_t lutGeneration();

    void loadFromUserConfig();
    void resetDefaults();

    bool parseCubeLutString(const std::string &text, Lut3D &out, std::string &error);
    bool parseCubeLutFile(const std::string &path, Lut3D &out, std::string &error);
    Lut3D generatePresetLut(LutPreset preset, uint32_t size = 32u);
    bool resolveActiveLut(Lut3D *out, std::string &error);
    inline bool resolveActiveLut(Lut3D &out, std::string &error) { return resolveActiveLut(&out, error); }
} // namespace ps2post
