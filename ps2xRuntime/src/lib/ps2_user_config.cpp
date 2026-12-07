#include "ps2_user_config.h"

#include <SDL3/SDL_filesystem.h>
#include <toml.hpp>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <system_error>

namespace
{
    namespace fs = std::filesystem;
    using Value = toml::ordered_value;

    constexpr const char *kTemplate = R"(# PS2Recomp player settings. Delete this file to get the defaults back.
# An environment variable set explicitly (PS2X_VSYNC, PS2X_SHOW_FPS, PS2X_ASPECT, PS2X_GS_BACKEND, PS2X_GS_SCALE*, PS2X_GS_SEPARATE_UI, PS2X_SMOOTH_MOTION*, PS2X_HDR*, PS2X_J_*, PS2X_TEX_FILTER, PS2X_TEX_ANISOTROPY, PS2X_HD_TEXTURES*, PS2X_DEINTERLACE, PS2X_TONEMAP, PS2X_FXAA, PS2X_CAS*, PS2X_CRT, PS2X_LUT*, PS2X_MUSIC_TURBO, PS2X_FMV*) wins over this file.
# The pause menu (Esc, or Guide / Back+Start on a controller) changes most of these and saves them here.

[display]
# Screen aspect ratio: "auto" (match window, widescreen on 3D and panoramic 2D), "4:3" (original), "16:9", or "21:9".
aspect_ratio = "auto"
# Sync to the display refresh (no tearing). Runs with --hidden-window ignore it.
vsync = true
# FPS/VPS counter in the corner (F3 toggles it).
show_fps = false

[video]
# Movie (FMV) enhancements; false shows the movies exactly as before (PS2X_FMV=0 does the same).
fmv = true
# Precise colour conversion of the movies (sharper colour edges, no colour shift).
fmv_csc = true
# How movies are scaled to the screen: "pixel" (as before), "bilinear", "bicubic" or "lanczos" (sharpest, no halos).
fmv_scale = "lanczos"
# Smooth the colour steps in dark movie gradients (adds a fine dither). Not with "pixel".
fmv_deband = false
# Sharpen movies after scaling: "off", "light" or "medium". Medium also brings out compression blocks. Not with "pixel".
fmv_sharpen = "off"
# Internal resolution of the game's render, 1 (original) to 8 times.
gs_scale = 1
# GPU rasterizer mode for scaled renders: "sample" (Compute B, default) or "hw" (Hardware C, needed for texture filters & HD packs).
# gs_scale_mode = "sample"
# Texture filtering in Hardware (C) GPU raster (scale >= 2): "ps2" (original), "nearest", "bilinear", "sharp_bilinear", "bicubic", "jinc2", "xbr".
tex_filter = "ps2"
# Anisotropic filtering: 1 (off), 2, 4, 8 or 16.
tex_anisotropy = 1
# HD texture pack replacement (reads pack.toml + textures.tsv; off by default).
hd_textures = false
# Optional override path to the HD texture pack folder; empty uses default textures/<GAME_ID>.
hd_textures_path = ""
# Deinterlacing in interlaced field mode (SMODE2 INT=1, FFMD=0), run after scaling: "auto" (bob with half-pixel compensation), "bob", "adaptive" (motion-adaptive), or "off".
deinterlace = "auto"
# Optional post-processing passes (all off by default for exact output).
# Tone mapping curve: "off", "aces", "reinhard" or "filmic".
tonemap = "off"
# Fast Approximate Anti-Aliasing (FXAA).
fxaa = false
# AMD FidelityFX Contrast Adaptive Sharpening (CAS) and its strength (0.0 to 1.0).
cas = false
cas_strength = 0.5
# Optional CRT scanline/aperture-grille filter (respects native PS2 resolution).
crt = false
# Color grading 3D LUT preset ("off", "warm", "cool", "vivid", "vintage", "custom") and optional .cube file path.
lut = "off"
lut_path = ""
# Keep UI outside Etapa D post-processing ("auto", "off", "on"). "auto" activates when a post effect is enabled.
separate_ui = "auto"
# Smooth Motion: redraw intermediate frames above 60 Hz while keeping game logic at native 60 Hz.
smooth_motion = false
# Target display rate for Smooth Motion: "auto" (match monitor refresh), or "90", "120", "144", "165", "240".
smooth_motion_fps = "auto"
# Native HDR output: "auto" (scRGB when the display has HDR on, SDR otherwise), "off", "scrgb", or "hdr10".
hdr = "auto"
# HDR contrast: "off", "low", "mid", "high", "max" (deeper shadows, plus bright 3D scenery in full-3D scenes).
hdr_contrast = "off"
# HDR scene light highlight boost: "off", "low", "mid", "high".
hdr_lights = "off"
# Dynamic HDR tone mapping (reduces flash glare on GPU and recovers smoothly).
hdr_dynamic = false
# HDR paper white in nits: 0 = Auto (Windows SDR content brightness), or 160..400.
hdr_paper_nits = 0
# HDR peak brightness in nits: 0 = Auto (display max luminance), or 400..2000.
hdr_peak_nits = 0
# Depth-based lighting enhancements (all off by default).
# Screen-space ambient occlusion: "off", "low", "medium" or "high".
ao = "off"
# Subtle depth fog guided by GS FOGCOL.
depth_fog = false
# Short-range screen-space contact shadows on 3D silhouettes.
contact_shadows = false
# Scene lighting and soft shadows from ETE lights.tsv and 3D scene lights.
scene_lighting = false
# Depth debug visualization: "off", "z", "normals" or "class".
debug_z = "off"

[gs]
# "vulkan" (default) or "cpu".
backend = "vulkan"

[audio]
# Volumes, 0 to 100. Music, voices and videos only have a level of their own in games whose profile
# separates them; everything else follows "effects".
volume = 100
music = 100
effects = 100
voice = 100
video = 100
# In turbo the music keeps its normal speed and pitch while the rest of the sound follows the game.
music_normal_speed_in_turbo = true

[ui]
# Menu language: "auto" (system), "en" or "pt".
language = "auto"
# HUD UI mode: "original" (PS2 faithful default) or "nova" (HD RmlUi / SVG overlay).
mode = "original"
# HUD text scale percentage (80 to 150).
text_scale = 100
# Dialogue text reveal speed: "normal", "slow", "fast", or "instant".
text_speed = "normal"
# Controller/keyboard prompt icons: "auto", "xbox", "playstation", "nintendo", or "keyboard".
prompts = "auto"
# Accessibility helpers (all off by default to preserve original look).
high_contrast = false
subtitle_bg = false
colorblind_symbols = false

[input]
# Controller vibration (DualShock 2 motors).
rumble = true
# Pressure-sensitive buttons: 0 = full pressure at once; > 0 = milliseconds from a light to a full press.
# L2/R2 on a controller with analog triggers always use the trigger travel.
pressure_ramp_ms = 0
# Key and button bindings live in [input.keyboard] and [input.gamepad]; the menu writes them on the first rebind.
)";

    std::mutex g_cfgMutex;
    Value g_root{toml::ordered_table{}};
    bool g_loaded = false;
    bool g_noSave = false; // the player's file is left alone (test run, or a file that could not be read)
    fs::path g_path;

    fs::path utf8Path(const char *s)
    {
#if defined(__cpp_char8_t)
        return fs::path(reinterpret_cast<const char8_t *>(s));
#else
        return fs::u8path(s);
#endif
    }

    const fs::path &filePath()
    {
        if (g_path.empty())
        {
            if (const char *env = std::getenv("PS2X_CONFIG"); env && *env)
                g_path = fs::path(env);
            else
            {
                const char *base = SDL_GetBasePath(); // UTF-8, ends with a separator; owned by SDL
                g_path = utf8Path(base ? base : "") / "ps2x_player.toml";
            }
        }
        return g_path;
    }

    bool parseInto(const std::string &text, const std::string &name)
    {
        auto result = toml::try_parse_str<toml::ordered_type_config>(text, toml::spec::default_version());
        if (result.is_err())
        {
            for (const auto &err : result.unwrap_err())
                std::fprintf(stderr, "[config] %s: %s\n", name.c_str(), toml::format_error(err).c_str());
            return false;
        }
        Value parsed = result.unwrap();
        if (!parsed.is_table())
            return false;
        g_root = std::move(parsed);
        return true;
    }

    void ensureLoadedLocked()
    {
        if (g_loaded)
            return;
        g_loaded = true;
        const char *hidden = std::getenv("PS2X_HIDDEN_WINDOW");
        const char *chosen = std::getenv("PS2X_CONFIG");
        if (hidden && *hidden && !(chosen && *chosen))
        {
            g_noSave = true; // hidden test runs use the defaults unless PS2X_CONFIG names a file
            return;
        }
        const fs::path &p = filePath();
        std::ifstream in(p, std::ios::binary);
        if (!in)
        {
            std::error_code ec;
            if (fs::exists(p, ec) || ec)
            {
                g_noSave = true; // there but unreadable: saving one key would drop the rest
                std::fprintf(stderr, "[config] cannot read %s; changes will not be saved\n", p.string().c_str());
            }
            return; // defaults
        }
        std::stringstream text;
        text << in.rdbuf();
        in.close();
        if (parseInto(text.str(), p.string()))
        {
            std::fprintf(stderr, "[config] loaded %s\n", p.string().c_str());
            return;
        }
        // Keep the broken file for the player instead of overwriting it on the next save.
        fs::path bad = p;
        bad += ".bad";
        std::error_code ec;
        fs::remove(bad, ec);
        fs::rename(p, bad, ec);
        std::fprintf(stderr, "[config] %s is not valid TOML; using defaults (kept as %s)\n", p.string().c_str(),
                     ec ? "-" : bad.string().c_str());
    }

    const Value *findLocked(const char *key)
    {
        ensureLoadedLocked();
        const Value *cur = &g_root;
        std::string k = key;
        size_t start = 0;
        for (;;)
        {
            const size_t dot = k.find('.', start);
            const std::string part = k.substr(start, dot == std::string::npos ? std::string::npos : dot - start);
            if (!cur->is_table() || !cur->contains(part))
                return nullptr;
            cur = &cur->at(part);
            if (dot == std::string::npos)
                return cur;
            start = dot + 1;
        }
    }

    Value &slotLocked(const char *key)
    {
        ensureLoadedLocked();
        Value *cur = &g_root;
        std::string k = key;
        size_t start = 0;
        for (;;)
        {
            const size_t dot = k.find('.', start);
            const std::string part = k.substr(start, dot == std::string::npos ? std::string::npos : dot - start);
            if (dot == std::string::npos)
                return (*cur)[part];
            if (!cur->contains(part) || !cur->at(part).is_table())
                (*cur)[part] = toml::ordered_table{};
            cur = &cur->at(part);
            start = dot + 1;
        }
    }

    void typeWarning(const char *key, const char *want)
    {
        std::fprintf(stderr, "[config] %s: expected %s, using the default\n", key, want);
    }

    bool envSet(const char *env)
    {
        const char *v = env ? std::getenv(env) : nullptr;
        return v && *v;
    }
}

namespace ps2cfg
{

    bool getBool(const char *key, bool def)
    {
        std::lock_guard<std::mutex> lock(g_cfgMutex);
        const Value *v = findLocked(key);
        if (!v)
            return def;
        if (v->is_boolean())
            return v->as_boolean();
        typeWarning(key, "true/false");
        return def;
    }

    int getInt(const char *key, int def)
    {
        std::lock_guard<std::mutex> lock(g_cfgMutex);
        const Value *v = findLocked(key);
        if (!v)
            return def;
        if (v->is_integer())
        {
            const auto i = v->as_integer();
            return i < INT32_MIN ? INT32_MIN : i > INT32_MAX ? INT32_MAX : static_cast<int>(i);
        }
        typeWarning(key, "an integer");
        return def;
    }

    double getDouble(const char *key, double def)
    {
        std::lock_guard<std::mutex> lock(g_cfgMutex);
        const Value *v = findLocked(key);
        if (!v)
            return def;
        if (v->is_floating())
            return v->as_floating();
        if (v->is_integer())
            return static_cast<double>(v->as_integer());
        typeWarning(key, "a number");
        return def;
    }

    std::string getString(const char *key, const std::string &def)
    {
        std::lock_guard<std::mutex> lock(g_cfgMutex);
        const Value *v = findLocked(key);
        if (!v)
            return def;
        if (v->is_string())
            return v->as_string();
        typeWarning(key, "a string");
        return def;
    }

    std::vector<std::string> getStringList(const char *key, const std::vector<std::string> &def)
    {
        std::lock_guard<std::mutex> lock(g_cfgMutex);
        const Value *v = findLocked(key);
        if (!v)
            return def;
        if (v->is_string())
            return {v->as_string()};
        if (v->is_array())
        {
            std::vector<std::string> out;
            for (const Value &item : v->as_array())
            {
                if (!item.is_string())
                {
                    typeWarning(key, "a list of strings");
                    return def;
                }
                out.push_back(item.as_string());
            }
            return out;
        }
        typeWarning(key, "a list of strings");
        return def;
    }

    void setBool(const char *key, bool value)
    {
        std::lock_guard<std::mutex> lock(g_cfgMutex);
        slotLocked(key) = value;
    }
    void setInt(const char *key, int value)
    {
        std::lock_guard<std::mutex> lock(g_cfgMutex);
        slotLocked(key) = static_cast<std::int64_t>(value);
    }
    void setDouble(const char *key, double value)
    {
        std::lock_guard<std::mutex> lock(g_cfgMutex);
        slotLocked(key) = value;
    }
    void setString(const char *key, const std::string &value)
    {
        std::lock_guard<std::mutex> lock(g_cfgMutex);
        slotLocked(key) = value;
    }

    void setStringList(const char *key, const std::vector<std::string> &value)
    {
        std::lock_guard<std::mutex> lock(g_cfgMutex);
        toml::ordered_array arr;
        for (const std::string &s : value)
            arr.push_back(Value(s));
        slotLocked(key) = std::move(arr);
    }

    bool save()
    {
        std::lock_guard<std::mutex> lock(g_cfgMutex);
        ensureLoadedLocked();
        if (g_noSave)
            return false;
        const fs::path &p = filePath();
        fs::path tmp = p;
        tmp += ".tmp";
        {
            std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
            if (!out)
            {
                std::fprintf(stderr, "[config] cannot write %s\n", tmp.string().c_str());
                return false;
            }
            out << toml::format(g_root);
            out.close(); // flush first, so a full disk shows up before the rename
            if (!out)
            {
                std::fprintf(stderr, "[config] cannot write %s\n", tmp.string().c_str());
                return false;
            }
        }
        std::error_code ec;
        fs::rename(tmp, p, ec); // replaces the old file
        if (ec)
        {
            std::fprintf(stderr, "[config] cannot replace %s: %s\n", p.string().c_str(), ec.message().c_str());
            return false;
        }
        return true;
    }

    void writeTemplateIfMissing()
    {
        std::lock_guard<std::mutex> lock(g_cfgMutex);
        ensureLoadedLocked();
        const fs::path &p = filePath();
        std::error_code ec;
        if (fs::exists(p, ec) || ec)
            return;
        if (g_root.is_table() && !g_root.as_table().empty())
            return; // something was already set this run; save() will write it
        {
            std::ofstream out(p, std::ios::binary);
            if (!out)
                return;
            out << kTemplate;
        }
        parseInto(kTemplate, "template"); // keep its comments for later saves
    }

    bool envBool(const char *env, const char *key, bool def)
    {
        if (envSet(env))
            return std::strcmp(std::getenv(env), "0") != 0;
        return getBool(key, def);
    }

    std::string envString(const char *env, const char *key, const std::string &def)
    {
        if (envSet(env))
            return std::getenv(env);
        return getString(key, def);
    }

    int envInt(const char *env, const char *key, int def)
    {
        if (envSet(env))
            return std::atoi(std::getenv(env));
        return getInt(key, def);
    }

    double envDouble(const char *env, const char *key, double def)
    {
        if (envSet(env))
        {
            const char *s = std::getenv(env);
            char *end = nullptr;
            const double val = std::strtod(s, &end);
            return (end != s) ? val : def;
        }
        return getDouble(key, def);
    }
}
