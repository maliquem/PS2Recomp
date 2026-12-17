#pragma once

// Pause menu (RmlUi, drawn over the game after the scene). Opened by Esc on the keyboard, Guide (or Back+Start)
// on a controller. Built-in sections: Controller, Keyboard, Display, Audio, System.
//
// Other parts of the runtime add their own sections and options from code, on the main thread, before or after
// the window opens (for example right after ps2host::openWindow):
//
//     ps2menu::addSection("savestate", {"Save states", "Estados salvos"});
//     ps2menu::addAction("savestate", {"Save to slot 1", "Salvar no espaço 1"}, [] { ... });
//     ps2menu::addToggle("display", {"Bloom", "Bloom"}, [] { return bloomOn; }, [](bool v) { bloomOn = v; });
//
// Sections appear as tabs in the order they are added, after the built-in ones; options are appended to an existing
// section (built-in or not). Getters run each time the menu redraws; setters run on the main thread when the player
// changes the value, and own persistence (ps2cfg::set* + ps2cfg::save for values kept in ps2x_player.toml).

#include <functional>
#include <string>
#include <vector>

namespace ps2menu
{
    struct Text
    {
        std::string en, pt; // pt empty = use en
    };

    void addSection(const std::string &id, Text title);
    void addToggle(const std::string &section, Text label, std::function<bool()> get, std::function<void(bool)> set);
    // Left/right (or click) cycles through `choices`; get/set use the index.
    void addChoice(const std::string &section, Text label, std::vector<Text> choices, std::function<int()> get,
                   std::function<void(int)> set);
    void addAction(const std::string &section, Text label, std::function<void()> run);
    // Read-only line (placeholders, status).
    void addInfo(const std::string &section, Text label, Text value);

    bool isOpen();
    void close();
    // When true, the RmlUi pause menu opens on F10 or Shift+Esc instead of bare Esc (so Esc stays in-game).
    void setPcHotkeyMode(bool on);
    bool pcHotkeyMode();

    // Native in-game menu mode: disables RmlUi pause document completely (0 RmlUi overhead)
    // and routes open shortcuts (F10 / Shift+Esc / Guide / Back+Start) to the game's native OPTIONS UI.
    void setNativeMenuMode(bool enabled);
    bool nativeMenuMode();
    // Atomically consumes a pending toggle request triggered on the SDL main thread.
    bool consumeNativeToggleRequest();
    // Requests clean host exit (thread-safe; read by ps2menu::host::quitRequested()).
    void requestQuit();

    // Thread-safe EE <-> SDL/GS bridge. Getters read mirrored atomics updated on the main thread;
    // setters enqueue mutations drained safely in ps2menu::host::update() on the SDL main thread.
    namespace bridge
    {
        bool gpuPresent();
        bool hardwareRasterAvailable();

        bool isFullscreen();
        void setFullscreen(bool on);

        bool vsync();
        void setVsync(bool on);

        bool showFps();
        void setShowFps(bool on);

        int renderScale(); // 1..8
        void setRenderScale(int scale);

        int rasterizerMode(); // 0 = Sample/Compute (B), 1 = Hardware (C)
        void setRasterizerMode(int idx);

        int textureFilter(); // 0..6: PS2, Nearest, Bilinear, Sharp, Bicubic, Jinc2, xBR
        void setTextureFilter(int idx);

        int textureAnisotropyIndex(); // 0..4 -> {1, 2, 4, 8, 16}
        void setTextureAnisotropyIndex(int idx);

        bool hdTextures();
        void setHdTextures(bool on);
    }
}
