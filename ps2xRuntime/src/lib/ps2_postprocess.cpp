#include "ps2_postprocess.h"
#include "ps2_user_config.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string_view>

namespace
{
    std::mutex g_lutMutex;
    std::string g_lutPath;
    std::atomic<uint64_t> g_lutGen{1u};

    ps2post::Lut3D g_cachedLut{};
    bool g_cachedOk = false;
    std::string g_cachedErr;
    uint64_t g_cachedGen = 0u;
    int g_cachedPreset = -1;

    bool eqAsciiNoCase(std::string_view a, std::string_view b)
    {
        if (a.size() != b.size())
            return false;
        for (size_t i = 0; i < a.size(); ++i)
            if (std::tolower(static_cast<unsigned char>(a[i])) != std::tolower(static_cast<unsigned char>(b[i])))
                return false;
        return true;
    }

    template <typename Enum, size_t N>
    Enum enumByName(const char *name, const char *const (&names)[N], Enum fallback)
    {
        if (!name || !*name)
            return fallback;
        std::string_view sv(name);
        for (size_t i = 0; i < N; ++i)
            if (eqAsciiNoCase(sv, names[i]))
                return static_cast<Enum>(i);
        std::fprintf(stderr, "[post] unknown option value \"%s\", using \"%s\"\n", name, names[static_cast<size_t>(fallback)]);
        return fallback;
    }

    bool parseFloatToken(std::string_view sv, float &out)
    {
        if (sv.empty())
            return false;
        if (sv.front() == '+')
            sv.remove_prefix(1);
        if (sv.empty())
            return false;
        const char *begin = sv.data();
        const char *end = begin + sv.size();
        const auto res = std::from_chars(begin, end, out);
        return res.ec == std::errc{} && res.ptr == end && std::isfinite(out);
    }

    bool parseU32Token(std::string_view sv, uint32_t &out)
    {
        if (sv.empty())
            return false;
        const char *begin = sv.data();
        const char *end = begin + sv.size();
        const auto res = std::from_chars(begin, end, out);
        return res.ec == std::errc{} && res.ptr == end;
    }

    void splitTokens(std::string_view line, std::vector<std::string_view> &tokens)
    {
        tokens.clear();
        size_t i = 0;
        while (i < line.size())
        {
            while (i < line.size() && (line[i] == ' ' || line[i] == '\t' || line[i] == '\r'))
                ++i;
            if (i >= line.size() || line[i] == '#')
                break;
            const size_t start = i;
            while (i < line.size() && line[i] != ' ' && line[i] != '\t' && line[i] != '\r' && line[i] != '#')
                ++i;
            tokens.push_back(line.substr(start, i - start));
        }
    }

    float smoothCurve(float x, float strength)
    {
        x = std::clamp(x, 0.0f, 1.0f);
        const float s = x * x * (3.0f - 2.0f * x);
        return x + (s - x) * strength;
    }

    const char *firstNonEmptyEnv(const char *a, const char *b, const char *c = nullptr)
    {
        for (const char *name : {a, b, c})
        {
            if (name)
                if (const char *v = std::getenv(name); v && *v)
                    return v;
        }
        return nullptr;
    }
} // namespace

namespace ps2post
{
    DeinterlaceMode deinterlaceByName(const char *name)
    {
        return enumByName(name, kDeinterlaceNames, DeinterlaceMode::Auto);
    }

    TonemapMode tonemapByName(const char *name)
    {
        return enumByName(name, kTonemapNames, TonemapMode::Off);
    }

    LutPreset lutByName(const char *name)
    {
        return enumByName(name, kLutNames, LutPreset::Off);
    }

    SeparateUiMode separateUiByName(const char *name)
    {
        return enumByName(name, kSeparateUiNames, SeparateUiMode::Auto);
    }

    AspectMode aspectByName(const char *name)
    {
        return enumByName(name, kAspectNames, AspectMode::Auto);
    }

    UiMode uiModeByName(const char *name)
    {
        if (!name || !*name)
            return UiMode::Original;
        std::string_view sv(name);
        if (eqAsciiNoCase(sv, "hd") || eqAsciiNoCase(sv, "1") || eqAsciiNoCase(sv, "on"))
            return UiMode::Nova;
        if (eqAsciiNoCase(sv, "ps2") || eqAsciiNoCase(sv, "0") || eqAsciiNoCase(sv, "off"))
            return UiMode::Original;
        return enumByName(name, kUiModeNames, UiMode::Original);
    }

    UiTextSpeed uiTextSpeedByName(const char *name)
    {
        return enumByName(name, kUiTextSpeedNames, UiTextSpeed::Normal);
    }

    UiPromptMode uiPromptModeByName(const char *name)
    {
        if (!name || !*name)
            return UiPromptMode::Auto;
        std::string_view sv(name);
        if (eqAsciiNoCase(sv, "ps"))
            return UiPromptMode::PlayStation;
        if (eqAsciiNoCase(sv, "kb") || eqAsciiNoCase(sv, "teclado"))
            return UiPromptMode::Keyboard;
        return enumByName(name, kUiPromptNames, UiPromptMode::Auto);
    }

    int clampUiTextScalePct(int pct)
    {
        return std::clamp(pct, 80, 150);
    }

    int uiTextScaleChoiceIndex(int pct)
    {
        const int clamped = clampUiTextScalePct(pct);
        int best = 0;
        int bestDiff = std::abs(kUiTextScaleChoices[0] - clamped);
        for (int i = 1; i < static_cast<int>(std::size(kUiTextScaleChoices)); ++i)
        {
            const int d = std::abs(kUiTextScaleChoices[i] - clamped);
            if (d < bestDiff)
            {
                bestDiff = d;
                best = i;
            }
        }
        return best;
    }

    float uiTextScaleFactor()
    {
        return static_cast<float>(clampUiTextScalePct(uiTextScalePct.load(std::memory_order_relaxed))) / 100.0f;
    }

    bool isNovaUiActive()
    {
        return static_cast<UiMode>(uiMode.load(std::memory_order_relaxed)) == UiMode::Nova;
    }

    HdrMode hdrModeByName(const char *name)
    {
        if (!name || !*name)
            return HdrMode::Auto;
        std::string_view sv(name);
        if (eqAsciiNoCase(sv, "1") || eqAsciiNoCase(sv, "true") || eqAsciiNoCase(sv, "on"))
            return HdrMode::ScRgb;
        if (eqAsciiNoCase(sv, "0") || eqAsciiNoCase(sv, "false"))
            return HdrMode::Off;
        return enumByName(name, kHdrModeNames, HdrMode::Auto);
    }

    namespace
    {
        template <typename Enum, size_t N>
        int nearestPresetIndex(float val, const float (&table)[N])
        {
            int best = 0;
            float bestDiff = std::fabs(table[0] - val);
            for (size_t i = 1; i < N; ++i)
            {
                const float d = std::fabs(table[i] - val);
                if (d < bestDiff)
                {
                    bestDiff = d;
                    best = static_cast<int>(i);
                }
            }
            return best;
        }

        template <size_t N>
        int nearestIntPresetIndex(int val, const int (&table)[N])
        {
            if (val <= 0)
                return 0;
            int best = 1;
            int bestDiff = std::abs(table[1] - val);
            for (size_t i = 2; i < N; ++i)
            {
                const int d = std::abs(table[i] - val);
                if (d < bestDiff)
                {
                    bestDiff = d;
                    best = static_cast<int>(i);
                }
            }
            return best;
        }
    } // namespace

    HdrContrast hdrContrastByName(const char *name)
    {
        if (!name || !*name)
            return HdrContrast::Off;
        float num = 0.0f;
        if (parseFloatToken(std::string_view(name), num))
            return static_cast<HdrContrast>(nearestPresetIndex<HdrContrast>(std::clamp(num, 0.0f, 1.5f), kHdrContrastValues));
        return enumByName(name, kHdrContrastNames, HdrContrast::Off);
    }

    HdrLights hdrLightsByName(const char *name)
    {
        if (!name || !*name)
            return HdrLights::Off;
        float num = 0.0f;
        if (parseFloatToken(std::string_view(name), num))
            return static_cast<HdrLights>(nearestPresetIndex<HdrLights>(std::clamp(num, 0.0f, 1.0f), kHdrLightsValues));
        return enumByName(name, kHdrLightsNames, HdrLights::Off);
    }

    AoMode aoByName(const char *name)
    {
        if (!name || !*name)
            return AoMode::Off;
        std::string_view sv(name);
        if (eqAsciiNoCase(sv, "0") || eqAsciiNoCase(sv, "false"))
            return AoMode::Off;
        if (eqAsciiNoCase(sv, "1") || eqAsciiNoCase(sv, "true") || eqAsciiNoCase(sv, "on"))
            return AoMode::Medium;
        return enumByName(name, kAoNames, AoMode::Off);
    }

    DebugDepthMode debugDepthByName(const char *name)
    {
        if (!name || !*name)
            return DebugDepthMode::Off;
        std::string_view sv(name);
        if (eqAsciiNoCase(sv, "0") || eqAsciiNoCase(sv, "false"))
            return DebugDepthMode::Off;
        if (eqAsciiNoCase(sv, "1") || eqAsciiNoCase(sv, "true") || eqAsciiNoCase(sv, "on") || eqAsciiNoCase(sv, "linear"))
            return DebugDepthMode::LinearZ;
        if (eqAsciiNoCase(sv, "normal"))
            return DebugDepthMode::Normals;
        if (eqAsciiNoCase(sv, "scene_class") || eqAsciiNoCase(sv, "sceneclass"))
            return DebugDepthMode::SceneClass;
        return enumByName(name, kDebugDepthNames, DebugDepthMode::Off);
    }

    bool isDepthEffectActive()
    {
        return ao.load(std::memory_order_relaxed) != static_cast<int>(AoMode::Off) ||
               depthFog.load(std::memory_order_relaxed) ||
               contactShadows.load(std::memory_order_relaxed) ||
               sceneLighting.load(std::memory_order_relaxed) ||
               debugDepth.load(std::memory_order_relaxed) != static_cast<int>(DebugDepthMode::Off);
    }

    int hdrPaperChoiceIndex(int nits)
    {
        return nearestIntPresetIndex(nits, kHdrPaperChoices);
    }

    int hdrPeakChoiceIndex(int nits)
    {
        return nearestIntPresetIndex(nits, kHdrPeakChoices);
    }

    int clampHdrPaperNits(int nits)
    {
        return nits <= 0 ? 0 : std::clamp(nits, 160, 400);
    }

    int clampHdrPeakNits(int nits)
    {
        return nits <= 0 ? 0 : std::clamp(nits, 400, 2000);
    }

    float hdrContrastValue()
    {
        const float ov = hdrContrastOverride.load(std::memory_order_relaxed);
        if (ov >= 0.0f)
            return std::clamp(ov, 0.0f, 1.5f);
        const int idx = std::clamp(hdrContrast.load(std::memory_order_relaxed), 0,
                                   static_cast<int>(HdrContrast::Count) - 1);
        return kHdrContrastValues[idx];
    }

    float hdrLightsValue()
    {
        const float ov = hdrLightsOverride.load(std::memory_order_relaxed);
        if (ov >= 0.0f)
            return std::clamp(ov, 0.0f, 1.0f);
        const int idx = std::clamp(hdrLights.load(std::memory_order_relaxed), 0,
                                   static_cast<int>(HdrLights::Count) - 1);
        return kHdrLightsValues[idx];
    }

    float effectiveHdrPaperNits()
    {
        const int cfg = hdrPaperNits.load(std::memory_order_relaxed);
        if (cfg > 0)
            return static_cast<float>(clampHdrPaperNits(cfg));
        return std::max(hdrSdrWhiteNits.load(std::memory_order_relaxed), 80.0f);
    }

    float effectiveHdrPeakNits()
    {
        const float paper = effectiveHdrPaperNits();
        const int cfg = hdrPeakNits.load(std::memory_order_relaxed);
        const float raw = (cfg > 0) ? static_cast<float>(clampHdrPeakNits(cfg))
                                    : std::max(hdrDisplayPeakNits.load(std::memory_order_relaxed), paper);
        return std::max(raw, paper);
    }

    bool isHdrGradingActive()
    {
        return hdrActive.load(std::memory_order_relaxed) &&
               (hdrContrastValue() > 0.0f || hdrLightsValue() > 0.0f || hdrDynamic.load(std::memory_order_relaxed));
    }

    void requestHdrSwapchainRefresh()
    {
        hdrSwapchainEpoch.fetch_add(1u, std::memory_order_release);
    }

    int smoothMotionTargetFpsByName(const char *name)
    {
        if (!name || !*name)
            return 0;
        std::string_view sv(name);
        if (eqAsciiNoCase(sv, "auto"))
            return 0;
        uint32_t parsed = 0u;
        if (parseU32Token(sv, parsed))
        {
            for (int v : kSmoothMotionFpsChoices)
                if (v > 0 && static_cast<uint32_t>(v) == parsed)
                    return v;
            if (parsed >= 60u && parsed <= 480u)
                return static_cast<int>(parsed);
        }
        std::fprintf(stderr, "[post] unknown smooth_motion_fps value \"%s\", using \"auto\"\n", name);
        return 0;
    }

    int smoothMotionFpsChoiceIndex(int fps)
    {
        if (fps <= 0)
            return 0;
        int best = 1;
        int bestDiff = std::abs(kSmoothMotionFpsChoices[1] - fps);
        for (int i = 2; i < static_cast<int>(std::size(kSmoothMotionFpsChoices)); ++i)
        {
            const int diff = std::abs(kSmoothMotionFpsChoices[i] - fps);
            if (diff < bestDiff)
            {
                bestDiff = diff;
                best = i;
            }
        }
        return best;
    }

    float resolveTargetAspect()
    {
        constexpr float kFourThree = 4.0f / 3.0f;
        if (!widescreenSupported.load(std::memory_order_relaxed))
            return kFourThree;
        switch (static_cast<AspectMode>(aspectMode.load(std::memory_order_relaxed)))
        {
        case AspectMode::FourThree:
            return kFourThree;
        case AspectMode::SixteenNine:
            return 16.0f / 9.0f;
        case AspectMode::TwentyOneNine:
            return 21.0f / 9.0f;
        case AspectMode::Auto:
        default:
            return std::clamp(hostWindowAspect.load(std::memory_order_relaxed), kFourThree, 32.0f / 9.0f);
        }
    }

    bool isWidescreenRequested()
    {
        return resolveTargetAspect() > (4.0f / 3.0f) + 0.01f;
    }

    bool isUiSeparationActive()
    {
        const auto mode = static_cast<SeparateUiMode>(separateUi.load(std::memory_order_relaxed));
        if (mode == SeparateUiMode::Off)
            return false;
        if (mode == SeparateUiMode::On)
            return true;
        return isWidescreenRequested() ||
               isHdrGradingActive() ||
               isDepthEffectActive() ||
               smoothMotion.load(std::memory_order_relaxed) ||
               tonemap.load(std::memory_order_relaxed) != static_cast<int>(TonemapMode::Off) ||
               fxaa.load(std::memory_order_relaxed) ||
               cas.load(std::memory_order_relaxed) ||
               crt.load(std::memory_order_relaxed) ||
               lut.load(std::memory_order_relaxed) != static_cast<int>(LutPreset::Off);
    }

    void setLutPath(const std::string &path)
    {
        std::lock_guard<std::mutex> lock(g_lutMutex);
        if (g_lutPath != path)
        {
            g_lutPath = path;
            g_lutGen.fetch_add(1u, std::memory_order_release);
        }
    }

    std::string lutPath()
    {
        std::lock_guard<std::mutex> lock(g_lutMutex);
        return g_lutPath;
    }

    void bumpLutGeneration()
    {
        g_lutGen.fetch_add(1u, std::memory_order_release);
    }

    uint64_t lutGeneration()
    {
        return g_lutGen.load(std::memory_order_acquire);
    }

    void resetDefaults()
    {
        deinterlace.store(static_cast<int>(DeinterlaceMode::Auto), std::memory_order_relaxed);
        tonemap.store(static_cast<int>(TonemapMode::Off), std::memory_order_relaxed);
        fxaa.store(false, std::memory_order_relaxed);
        cas.store(false, std::memory_order_relaxed);
        casStrength.store(0.5f, std::memory_order_relaxed);
        crt.store(false, std::memory_order_relaxed);
        lut.store(static_cast<int>(LutPreset::Off), std::memory_order_relaxed);
        separateUi.store(static_cast<int>(SeparateUiMode::Auto), std::memory_order_relaxed);
        aspectMode.store(static_cast<int>(AspectMode::Auto), std::memory_order_relaxed);
        hostWindowAspect.store(4.0f / 3.0f, std::memory_order_relaxed);
        smoothMotion.store(false, std::memory_order_relaxed);
        smoothMotionTargetFps.store(0, std::memory_order_relaxed);
        uiMode.store(static_cast<int>(UiMode::Original), std::memory_order_relaxed);
        uiTextScalePct.store(100, std::memory_order_relaxed);
        uiTextSpeed.store(static_cast<int>(UiTextSpeed::Normal), std::memory_order_relaxed);
        uiPromptMode.store(static_cast<int>(UiPromptMode::Auto), std::memory_order_relaxed);
        uiHighContrast.store(false, std::memory_order_relaxed);
        uiSubtitleBg.store(false, std::memory_order_relaxed);
        uiColorblindSymbols.store(false, std::memory_order_relaxed);
        hdrMode.store(static_cast<int>(HdrMode::Off), std::memory_order_relaxed);
        hdrContrast.store(static_cast<int>(HdrContrast::Off), std::memory_order_relaxed);
        hdrContrastOverride.store(-1.0f, std::memory_order_relaxed);
        hdrLights.store(static_cast<int>(HdrLights::Off), std::memory_order_relaxed);
        hdrLightsOverride.store(-1.0f, std::memory_order_relaxed);
        hdrDynamic.store(false, std::memory_order_relaxed);
        hdrPaperNits.store(0, std::memory_order_relaxed);
        hdrPeakNits.store(0, std::memory_order_relaxed);
        hdrGamma22.store(false, std::memory_order_relaxed);
        hdrKnee.store(0.6f, std::memory_order_relaxed);
        hdrDebugTint.store(false, std::memory_order_relaxed);
        hdrForce.store(false, std::memory_order_relaxed);
        hdrActive.store(false, std::memory_order_relaxed);
        hdrActiveFormat.store(0, std::memory_order_relaxed);
        hdrDisplayCapable.store(false, std::memory_order_relaxed);
        hdrScRgbSupported.store(false, std::memory_order_relaxed);
        hdrHdr10Supported.store(false, std::memory_order_relaxed);
        hdrSdrWhiteNits.store(80.0f, std::memory_order_relaxed);
        hdrDisplayPeakNits.store(80.0f, std::memory_order_relaxed);
        ao.store(static_cast<int>(AoMode::Off), std::memory_order_relaxed);
        depthFog.store(false, std::memory_order_relaxed);
        contactShadows.store(false, std::memory_order_relaxed);
        sceneLighting.store(false, std::memory_order_relaxed);
        debugDepth.store(static_cast<int>(DebugDepthMode::Off), std::memory_order_relaxed);
        setLutPath("");
        bumpLutGeneration();
    }

    void loadFromUserConfig()
    {
        const char *aspectEnv = std::getenv("PS2X_ASPECT");
        if (aspectEnv && *aspectEnv)
        {
            aspectMode.store(static_cast<int>(aspectByName(aspectEnv)), std::memory_order_relaxed);
        }
        else
        {
            const char *hidden = std::getenv("PS2X_HIDDEN_WINDOW");
            const char *chosen = std::getenv("PS2X_CONFIG");
            const bool hiddenDefault = hidden && *hidden && std::strcmp(hidden, "0") != 0 && !(chosen && *chosen);
            if (hiddenDefault)
            {
                aspectMode.store(static_cast<int>(AspectMode::FourThree), std::memory_order_relaxed);
            }
            else
            {
                const std::string aspectStr = ps2cfg::getString("display.aspect_ratio", "auto");
                aspectMode.store(static_cast<int>(aspectByName(aspectStr.c_str())), std::memory_order_relaxed);
            }
        }
        const std::string deintStr = ps2cfg::envString("PS2X_DEINTERLACE", "video.deinterlace", "auto");
        deinterlace.store(static_cast<int>(deinterlaceByName(deintStr.c_str())), std::memory_order_relaxed);

        const std::string tmStr = ps2cfg::envString("PS2X_TONEMAP", "video.tonemap", "off");
        tonemap.store(static_cast<int>(tonemapByName(tmStr.c_str())), std::memory_order_relaxed);

        fxaa.store(ps2cfg::envBool("PS2X_FXAA", "video.fxaa", false), std::memory_order_relaxed);

        const char *casEnv = std::getenv("PS2X_CAS");
        const char *casStrengthEnv = std::getenv("PS2X_CAS_STRENGTH");
        const float strength = std::clamp(
            static_cast<float>(ps2cfg::envDouble("PS2X_CAS_STRENGTH", "video.cas_strength", 0.5)), 0.0f, 1.0f);
        casStrength.store(strength, std::memory_order_relaxed);
        bool casOn = ps2cfg::envBool("PS2X_CAS", "video.cas", false);
        if (!(casEnv && *casEnv) && casStrengthEnv && *casStrengthEnv && strength > 0.0f)
            casOn = true;
        cas.store(casOn, std::memory_order_relaxed);

        crt.store(ps2cfg::envBool("PS2X_CRT", "video.crt", false), std::memory_order_relaxed);

        const std::string lutPathVal = ps2cfg::envString("PS2X_LUT_PATH", "video.lut_path", "");
        setLutPath(lutPathVal);
        const char *lutEnv = std::getenv("PS2X_LUT");
        const char *lutPathEnv = std::getenv("PS2X_LUT_PATH");
        if (lutEnv && *lutEnv)
        {
            lut.store(static_cast<int>(lutByName(lutEnv)), std::memory_order_relaxed);
        }
        else if (lutPathEnv && *lutPathEnv)
        {
            lut.store(static_cast<int>(LutPreset::Custom), std::memory_order_relaxed);
        }
        else
        {
            const std::string lutStr = ps2cfg::getString("video.lut", "off");
            lut.store(static_cast<int>(lutByName(lutStr.c_str())), std::memory_order_relaxed);
        }

        const std::string sepUiStr = ps2cfg::envString("PS2X_GS_SEPARATE_UI", "video.separate_ui", "auto");
        separateUi.store(static_cast<int>(separateUiByName(sepUiStr.c_str())), std::memory_order_relaxed);
        smoothMotion.store(ps2cfg::envBool("PS2X_SMOOTH_MOTION", "video.smooth_motion", false), std::memory_order_relaxed);
        const std::string smFpsStr = ps2cfg::envString("PS2X_SMOOTH_MOTION_FPS", "video.smooth_motion_fps", "auto");
        smoothMotionTargetFps.store(smoothMotionTargetFpsByName(smFpsStr.c_str()), std::memory_order_relaxed);

        // Nova UI config: keeps Original (PS2) active in default hidden-window parity runs unless explicitly requested.
        const char *uiModeEnv = std::getenv("PS2X_UI_MODE");
        if (uiModeEnv && *uiModeEnv)
        {
            uiMode.store(static_cast<int>(uiModeByName(uiModeEnv)), std::memory_order_relaxed);
        }
        else
        {
            const char *hidden = std::getenv("PS2X_HIDDEN_WINDOW");
            const char *chosen = std::getenv("PS2X_CONFIG");
            const bool hiddenDefault = hidden && *hidden && std::strcmp(hidden, "0") != 0 && !(chosen && *chosen);
            if (hiddenDefault)
            {
                uiMode.store(static_cast<int>(UiMode::Original), std::memory_order_relaxed);
            }
            else
            {
                const std::string uiModeStr = ps2cfg::getString("ui.mode", "original");
                uiMode.store(static_cast<int>(uiModeByName(uiModeStr.c_str())), std::memory_order_relaxed);
            }
        }
        uiTextScalePct.store(clampUiTextScalePct(ps2cfg::envInt("PS2X_UI_TEXT_SCALE", "ui.text_scale", 100)),
                             std::memory_order_relaxed);
        const std::string textSpeedStr = ps2cfg::envString("PS2X_UI_TEXT_SPEED", "ui.text_speed", "normal");
        uiTextSpeed.store(static_cast<int>(uiTextSpeedByName(textSpeedStr.c_str())), std::memory_order_relaxed);
        const std::string promptStr = ps2cfg::envString("PS2X_UI_PROMPTS", "ui.prompts", "auto");
        uiPromptMode.store(static_cast<int>(uiPromptModeByName(promptStr.c_str())), std::memory_order_relaxed);
        uiHighContrast.store(ps2cfg::envBool("PS2X_UI_HIGH_CONTRAST", "ui.high_contrast", false),
                             std::memory_order_relaxed);
        uiSubtitleBg.store(ps2cfg::envBool("PS2X_UI_SUBTITLE_BG", "ui.subtitle_bg", false),
                           std::memory_order_relaxed);
        uiColorblindSymbols.store(ps2cfg::envBool("PS2X_UI_COLORBLIND", "ui.colorblind_symbols", false),
                                  std::memory_order_relaxed);

        // Etapa N: HDR config (follows the same hidden-window guard as aspect_ratio so test parity stays 8-bit SDR).
        const char *hdrEnv = std::getenv("PS2X_HDR");
        if (hdrEnv && *hdrEnv)
        {
            hdrMode.store(static_cast<int>(hdrModeByName(hdrEnv)), std::memory_order_relaxed);
        }
        else
        {
            const char *hidden = std::getenv("PS2X_HIDDEN_WINDOW");
            const char *chosen = std::getenv("PS2X_CONFIG");
            const bool hiddenDefault = hidden && *hidden && std::strcmp(hidden, "0") != 0 && !(chosen && *chosen);
            if (hiddenDefault)
            {
                hdrMode.store(static_cast<int>(HdrMode::Off), std::memory_order_relaxed);
            }
            else
            {
                const std::string hdrStr = ps2cfg::getString("video.hdr", "auto");
                hdrMode.store(static_cast<int>(hdrModeByName(hdrStr.c_str())), std::memory_order_relaxed);
            }
        }
        const std::string hdrContrastStr = ps2cfg::envString("PS2X_HDR_CONTRAST", "video.hdr_contrast", "off");
        hdrContrast.store(static_cast<int>(hdrContrastByName(hdrContrastStr.c_str())), std::memory_order_relaxed);
        {
            float cNum = 0.0f;
            const char *cEnv = std::getenv("PS2X_HDR_CONTRAST");
            hdrContrastOverride.store((cEnv && *cEnv && parseFloatToken(cEnv, cNum)) ? std::clamp(cNum, 0.0f, 1.5f) : -1.0f,
                                      std::memory_order_relaxed);
        }
        const std::string hdrLightsStr = ps2cfg::envString("PS2X_HDR_LIGHTS", "video.hdr_lights", "off");
        hdrLights.store(static_cast<int>(hdrLightsByName(hdrLightsStr.c_str())), std::memory_order_relaxed);
        {
            float bNum = 0.0f;
            const char *bEnv = std::getenv("PS2X_HDR_BOOST");
            const char *lEnv = std::getenv("PS2X_HDR_LIGHTS");
            if (bEnv && *bEnv && parseFloatToken(bEnv, bNum))
            {
                bNum = std::clamp(bNum, 0.0f, 1.0f);
                hdrLightsOverride.store(bNum, std::memory_order_relaxed);
                hdrLights.store(nearestPresetIndex<HdrLights>(bNum, kHdrLightsValues), std::memory_order_relaxed);
            }
            else if (lEnv && *lEnv && parseFloatToken(lEnv, bNum))
            {
                hdrLightsOverride.store(std::clamp(bNum, 0.0f, 1.0f), std::memory_order_relaxed);
            }
            else
            {
                hdrLightsOverride.store(-1.0f, std::memory_order_relaxed);
            }
        }
        hdrDynamic.store(ps2cfg::envBool("PS2X_HDR_DYNAMIC", "video.hdr_dynamic", false), std::memory_order_relaxed);
        hdrPaperNits.store(clampHdrPaperNits(ps2cfg::envInt("PS2X_HDR_PAPER", "video.hdr_paper_nits", 0)),
                           std::memory_order_relaxed);
        hdrPeakNits.store(clampHdrPeakNits(ps2cfg::envInt("PS2X_HDR_PEAK", "video.hdr_peak_nits", 0)),
                          std::memory_order_relaxed);
        const char *gammaEnv = std::getenv("PS2X_HDR_GAMMA");
        hdrGamma22.store(gammaEnv && std::strcmp(gammaEnv, "2.2") == 0, std::memory_order_relaxed);
        const float knee = std::clamp(
            static_cast<float>(ps2cfg::envDouble("PS2X_HDR_KNEE", "video.hdr_knee", 0.6)), 0.0f, 0.95f);
        hdrKnee.store(knee, std::memory_order_relaxed);
        const char *dbgEnv = std::getenv("PS2X_HDR_DEBUG");
        hdrDebugTint.store(dbgEnv && *dbgEnv && std::strcmp(dbgEnv, "0") != 0, std::memory_order_relaxed);
        const char *forceEnv = std::getenv("PS2X_HDR_FORCE");
        hdrForce.store(forceEnv && *forceEnv && std::strcmp(forceEnv, "0") != 0, std::memory_order_relaxed);

        // Etapa J: depth lighting effects (strict Regra 1: all Off by default).
        if (const char *aoEnv = firstNonEmptyEnv("PS2X_J_AO", nullptr))
            ao.store(static_cast<int>(aoByName(aoEnv)), std::memory_order_relaxed);
        else
            ao.store(static_cast<int>(aoByName(ps2cfg::getString("video.ao", "off").c_str())), std::memory_order_relaxed);

        if (const char *fogEnv = firstNonEmptyEnv("PS2X_J_DEPTH_FOG", "PS2X_J_FOG"))
        {
            const bool fogOn = !eqAsciiNoCase(fogEnv, "0") && !eqAsciiNoCase(fogEnv, "false") && !eqAsciiNoCase(fogEnv, "off");
            depthFog.store(fogOn, std::memory_order_relaxed);
        }
        else
        {
            depthFog.store(ps2cfg::getBool("video.depth_fog", false), std::memory_order_relaxed);
        }

        if (const char *csEnv = firstNonEmptyEnv("PS2X_J_CONTACT_SHADOWS", "PS2X_J_CONTACT_SHADOW"))
        {
            const bool csOn = !eqAsciiNoCase(csEnv, "0") && !eqAsciiNoCase(csEnv, "false") && !eqAsciiNoCase(csEnv, "off");
            contactShadows.store(csOn, std::memory_order_relaxed);
        }
        else
        {
            contactShadows.store(ps2cfg::getBool("video.contact_shadows", false), std::memory_order_relaxed);
        }

        if (const char *slEnv = firstNonEmptyEnv("PS2X_J_RELIGHT", "PS2X_J_LIGHTING", "PS2X_SCENE_LIGHTING"))
        {
            const bool slOn = !eqAsciiNoCase(slEnv, "0") && !eqAsciiNoCase(slEnv, "false") && !eqAsciiNoCase(slEnv, "off");
            sceneLighting.store(slOn, std::memory_order_relaxed);
        }
        else
        {
            sceneLighting.store(ps2cfg::getBool("video.scene_lighting", false), std::memory_order_relaxed);
        }

        if (const char *dbgZEnv = firstNonEmptyEnv("PS2X_J_DEBUG_Z", "PS2X_J_DEBUG_DEPTH", "PS2X_J_DEBUG"))
            debugDepth.store(static_cast<int>(debugDepthByName(dbgZEnv)), std::memory_order_relaxed);
        else
            debugDepth.store(static_cast<int>(debugDepthByName(ps2cfg::getString("video.debug_z", "off").c_str())),
                             std::memory_order_relaxed);

        requestHdrSwapchainRefresh();
        bumpLutGeneration();
    }

    bool parseCubeLutString(const std::string &text, Lut3D &out, std::string &error)
    {
        out = Lut3D{};
        error.clear();

        uint32_t size = 0u;
        bool hasSize = false;
        std::array<float, 3> domainMin{0.0f, 0.0f, 0.0f};
        std::array<float, 3> domainMax{1.0f, 1.0f, 1.0f};
        std::vector<float> rgba;
        std::vector<std::string_view> tokens;

        size_t pos = 0;
        size_t lineNo = 0;
        while (pos < text.size())
        {
            const size_t nl = text.find('\n', pos);
            const std::string_view line(text.data() + pos, (nl == std::string::npos ? text.size() : nl) - pos);
            pos = (nl == std::string::npos) ? text.size() : nl + 1;
            ++lineNo;

            splitTokens(line, tokens);
            if (tokens.empty())
                continue;

            if (tokens[0] == "TITLE")
                continue;
            if (tokens[0] == "LUT_1D_SIZE")
            {
                error = "1D .cube LUTs are not supported (expected LUT_3D_SIZE)";
                return false;
            }
            if (tokens[0] == "LUT_3D_SIZE")
            {
                if (tokens.size() != 2 || !parseU32Token(tokens[1], size) || size < 2u || size > 65u)
                {
                    error = "invalid LUT_3D_SIZE at line " + std::to_string(lineNo);
                    return false;
                }
                if (hasSize)
                {
                    error = "duplicate LUT_3D_SIZE at line " + std::to_string(lineNo);
                    return false;
                }
                hasSize = true;
                rgba.reserve(static_cast<size_t>(size) * size * size * 4u);
                continue;
            }
            if (tokens[0] == "DOMAIN_MIN" || tokens[0] == "DOMAIN_MAX")
            {
                if (tokens.size() != 4)
                {
                    error = "invalid " + std::string(tokens[0]) + " at line " + std::to_string(lineNo);
                    return false;
                }
                std::array<float, 3> &dst = (tokens[0] == "DOMAIN_MIN") ? domainMin : domainMax;
                for (int c = 0; c < 3; ++c)
                {
                    if (!parseFloatToken(tokens[1 + c], dst[c]))
                    {
                        error = "invalid domain float at line " + std::to_string(lineNo);
                        return false;
                    }
                }
                continue;
            }
            if (tokens[0] == "LUT_1D_INPUT_RANGE" || tokens[0] == "LUT_3D_INPUT_RANGE")
                continue;

            float r = 0.0f, g = 0.0f, b = 0.0f;
            if (tokens.size() != 3 || !parseFloatToken(tokens[0], r) || !parseFloatToken(tokens[1], g) || !parseFloatToken(tokens[2], b))
            {
                error = "unexpected .cube token at line " + std::to_string(lineNo);
                return false;
            }
            if (!hasSize)
            {
                error = "LUT data found before LUT_3D_SIZE";
                return false;
            }
            const size_t maxFloats = static_cast<size_t>(size) * size * size * 4u;
            if (rgba.size() >= maxFloats)
            {
                error = "too many .cube entries for declared LUT_3D_SIZE";
                return false;
            }
            rgba.push_back(r);
            rgba.push_back(g);
            rgba.push_back(b);
            rgba.push_back(1.0f);
        }

        if (!hasSize)
        {
            error = "missing LUT_3D_SIZE";
            return false;
        }
        for (int c = 0; c < 3; ++c)
        {
            if (domainMax[c] <= domainMin[c] + 1e-6f)
            {
                error = "invalid .cube domain range (DOMAIN_MAX <= DOMAIN_MIN)";
                return false;
            }
        }
        const size_t wantFloats = static_cast<size_t>(size) * size * size * 4u;
        if (rgba.size() != wantFloats)
        {
            error = "incomplete .cube LUT table (" + std::to_string(rgba.size() / 4u) + " of " +
                    std::to_string(wantFloats / 4u) + " entries)";
            return false;
        }

        out.size = size;
        out.domainMin = domainMin;
        out.domainMax = domainMax;
        out.rgba = std::move(rgba);
        return true;
    }

    bool parseCubeLutFile(const std::string &path, Lut3D &out, std::string &error)
    {
        if (path.empty())
        {
            error = "empty .cube path";
            return false;
        }
        std::error_code ec;
#if defined(__cpp_char8_t)
        const std::filesystem::path fsPath(reinterpret_cast<const char8_t *>(path.c_str()));
#else
        const std::filesystem::path fsPath = std::filesystem::u8path(path);
#endif
        const uintmax_t bytes = std::filesystem::file_size(fsPath, ec);
        if (ec)
        {
            error = "cannot stat .cube file: " + path;
            return false;
        }
        constexpr uintmax_t kMaxCubeBytes = 16ull * 1024ull * 1024ull;
        if (bytes > kMaxCubeBytes)
        {
            error = ".cube file exceeds 16 MiB limit";
            return false;
        }
        std::ifstream in(fsPath, std::ios::binary);
        if (!in)
        {
            error = "cannot open .cube file: " + path;
            return false;
        }
        std::ostringstream ss;
        ss << in.rdbuf();
        return parseCubeLutString(ss.str(), out, error);
    }

    Lut3D generatePresetLut(LutPreset preset, uint32_t size)
    {
        size = std::clamp(size, 2u, 65u);
        Lut3D out{};
        out.size = size;
        out.rgba.resize(static_cast<size_t>(size) * size * size * 4u);

        const float inv = 1.0f / static_cast<float>(size - 1u);
        for (uint32_t b = 0; b < size; ++b)
        {
            const float fb = static_cast<float>(b) * inv;
            for (uint32_t g = 0; g < size; ++g)
            {
                const float fg = static_cast<float>(g) * inv;
                for (uint32_t r = 0; r < size; ++r)
                {
                    const float fr = static_cast<float>(r) * inv;
                    float cr = fr, cg = fg, cb = fb;
                    switch (preset)
                    {
                    case LutPreset::Warm:
                        cr = smoothCurve(std::clamp(fr * 1.06f + 0.025f * (1.0f - fb), 0.0f, 1.0f), 0.15f);
                        cg = smoothCurve(std::clamp(fg * 1.01f + 0.01f * (1.0f - fb), 0.0f, 1.0f), 0.15f);
                        cb = smoothCurve(std::clamp(fb * 0.89f, 0.0f, 1.0f), 0.15f);
                        break;
                    case LutPreset::Cool:
                        cr = smoothCurve(std::clamp(fr * 0.90f, 0.0f, 1.0f), 0.18f);
                        cg = smoothCurve(std::clamp(fg * 0.99f + 0.01f * (1.0f - fr), 0.0f, 1.0f), 0.18f);
                        cb = smoothCurve(std::clamp(fb * 1.08f + 0.025f * (1.0f - fr), 0.0f, 1.0f), 0.18f);
                        break;
                    case LutPreset::Vivid:
                    {
                        const float ar = smoothCurve(fr, 0.35f);
                        const float ag = smoothCurve(fg, 0.35f);
                        const float ab = smoothCurve(fb, 0.35f);
                        const float luma = 0.2126f * ar + 0.7152f * ag + 0.0722f * ab;
                        constexpr float kSat = 1.24f;
                        cr = std::clamp(luma + (ar - luma) * kSat, 0.0f, 1.0f);
                        cg = std::clamp(luma + (ag - luma) * kSat, 0.0f, 1.0f);
                        cb = std::clamp(luma + (ab - luma) * kSat, 0.0f, 1.0f);
                        break;
                    }
                    case LutPreset::Vintage:
                    {
                        const float luma = 0.299f * fr + 0.587f * fg + 0.114f * fb;
                        const float mr = fr + (luma - fr) * 0.22f;
                        const float mg = fg + (luma - fg) * 0.22f;
                        const float mb = fb + (luma - fb) * 0.22f;
                        cr = std::clamp(0.035f + mr * 0.96f, 0.0f, 1.0f);
                        cg = std::clamp(0.030f + mg * 0.92f, 0.0f, 1.0f);
                        cb = std::clamp(0.020f + mb * 0.82f, 0.0f, 1.0f);
                        break;
                    }
                    default:
                        break;
                    }
                    const size_t idx = (static_cast<size_t>(r) + static_cast<size_t>(size) * (g + static_cast<size_t>(size) * b)) * 4u;
                    out.rgba[idx + 0u] = cr;
                    out.rgba[idx + 1u] = cg;
                    out.rgba[idx + 2u] = cb;
                    out.rgba[idx + 3u] = 1.0f;
                }
            }
        }
        return out;
    }

    bool resolveActiveLut(Lut3D *out, std::string &error)
    {
        const int presetInt = lut.load(std::memory_order_acquire);
        const LutPreset preset = (presetInt >= 0 && presetInt < static_cast<int>(LutPreset::Count))
                                     ? static_cast<LutPreset>(presetInt)
                                     : LutPreset::Off;
        if (preset == LutPreset::Off)
        {
            if (out)
                *out = Lut3D{};
            error.clear();
            return false;
        }

        const uint64_t gen = lutGeneration();
        std::lock_guard<std::mutex> lock(g_lutMutex);
        if (g_cachedGen == gen && g_cachedPreset == static_cast<int>(preset))
        {
            if (g_cachedOk && out)
                *out = g_cachedLut;
            error = g_cachedErr;
            return g_cachedOk;
        }

        g_cachedGen = gen;
        g_cachedPreset = static_cast<int>(preset);
        g_cachedErr.clear();
        if (preset == LutPreset::Custom)
        {
            g_cachedOk = parseCubeLutFile(g_lutPath, g_cachedLut, g_cachedErr);
            if (!g_cachedOk)
                std::fprintf(stderr, "[post] LUT load failed: %s\n", g_cachedErr.c_str());
        }
        else
        {
            g_cachedLut = generatePresetLut(preset, 32u);
            g_cachedOk = g_cachedLut.valid();
        }
        if (g_cachedOk && out)
            *out = g_cachedLut;
        error = g_cachedErr;
        return g_cachedOk;
    }
} // namespace ps2post
