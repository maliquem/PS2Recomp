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
    inline std::atomic<bool> widescreenSupported{true}; // false only when SDL_Renderer CPU fallback is active
    inline std::atomic<bool> smoothMotion{false};
    inline std::atomic<int> smoothMotionTargetFps{0}; // 0 = auto (display refresh)

    DeinterlaceMode deinterlaceByName(const char *name);
    TonemapMode tonemapByName(const char *name);
    LutPreset lutByName(const char *name);
    SeparateUiMode separateUiByName(const char *name);
    AspectMode aspectByName(const char *name);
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
