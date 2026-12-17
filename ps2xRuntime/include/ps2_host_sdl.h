#pragma once

// Desktop host layer on SDL3: window, Vulkan swapchain presenter, input, audio device, ImGui.
// Kept free of SDL/Vulkan includes because Kernel/Stubs/Common.h pulls it into most of the runtime.

#include <cstdint>

class GS;
struct GSGpuFrame;
struct FramePacket;

// raylib-named input shim kept for the debug panel (F1 keys) and the raylib build; the game reads
// ps2host::padInput (rebindable, see ps2_input.cpp) and the SDL host reports no gamepad here.
// Key values are SDL scancodes (checked in ps2_host_sdl.cpp).
enum HostKey : int
{
    KEY_A = 4,
    KEY_C = 6,
    KEY_D = 7,
    KEY_E = 8,
    KEY_Q = 20,
    KEY_S = 22,
    KEY_V = 25,
    KEY_W = 26,
    KEY_X = 27,
    KEY_Z = 29,
    KEY_ONE = 30,
    KEY_THREE = 32,
    KEY_ENTER = 40,
    KEY_ESCAPE = 41,
    KEY_TAB = 43,
    KEY_SPACE = 44,
    KEY_GRAVE = 53,
    KEY_F1 = 58,
    KEY_F3 = 60,
    KEY_F5 = 62,
    KEY_F6 = 63,
    KEY_F7 = 64,
    KEY_F8 = 65,
    KEY_F9 = 66,
    KEY_F10 = 67,
    KEY_RIGHT = 79,
    KEY_LEFT = 80,
    KEY_DOWN = 81,
    KEY_UP = 82,
    KEY_KP_1 = 89,
    KEY_KP_0 = 98,
    KEY_LEFT_CONTROL = 224,
    KEY_LEFT_SHIFT = 225,
    KEY_RIGHT_CONTROL = 228,
    KEY_RIGHT_SHIFT = 229,
};

enum HostGamepadButton : int
{
    GAMEPAD_BUTTON_LEFT_FACE_UP,
    GAMEPAD_BUTTON_LEFT_FACE_RIGHT,
    GAMEPAD_BUTTON_LEFT_FACE_DOWN,
    GAMEPAD_BUTTON_LEFT_FACE_LEFT,
    GAMEPAD_BUTTON_RIGHT_FACE_UP,
    GAMEPAD_BUTTON_RIGHT_FACE_RIGHT,
    GAMEPAD_BUTTON_RIGHT_FACE_DOWN,
    GAMEPAD_BUTTON_RIGHT_FACE_LEFT,
    GAMEPAD_BUTTON_LEFT_TRIGGER_1,
    GAMEPAD_BUTTON_LEFT_TRIGGER_2,
    GAMEPAD_BUTTON_RIGHT_TRIGGER_1,
    GAMEPAD_BUTTON_RIGHT_TRIGGER_2,
    GAMEPAD_BUTTON_MIDDLE_LEFT,
    GAMEPAD_BUTTON_MIDDLE_RIGHT,
    GAMEPAD_BUTTON_LEFT_THUMB,
    GAMEPAD_BUTTON_RIGHT_THUMB,
    GAMEPAD_BUTTON_COUNT
};

enum HostGamepadAxis : int
{
    GAMEPAD_AXIS_LEFT_X,
    GAMEPAD_AXIS_LEFT_Y,
    GAMEPAD_AXIS_RIGHT_X,
    GAMEPAD_AXIS_RIGHT_Y,
    GAMEPAD_AXIS_COUNT
};

// Thread-safe: the main thread snapshots SDL state in ps2host::pumpEvents, the EE thread reads it.
bool IsWindowReady();
bool IsKeyDown(int key);
bool IsKeyPressed(int key); // pressed since the previous pumpEvents
bool IsGamepadAvailable(int gamepad);
bool IsGamepadButtonDown(int gamepad, int button);
float GetGamepadAxisMovement(int gamepad, int axis);

namespace ps2host
{
    // Before the GS backend exists: starts SDL and hands the surface instance extensions to the Vulkan GS.
    bool preInit();
    // Window (hidden with PS2X_HIDDEN_WINDOW), audio device and presenter. Presents from the GS backend's
    // Vulkan device when it has one, else through an SDL_Renderer upload path.
    bool openWindow(const char *title, int width, int height, GS &gs);
    void shutdown();

    bool audioReady();
    unsigned int audioDevice(); // SDL_AudioDeviceID, 0 when closed

    // True when presentFrame takes a GSGpuFrame (no readback); false means pass CPU pixels.
    bool gpuPresent();
    // Main thread, once per loop: waits until the previous present stopped reading the GS output buffer.
    void beginFrame();
    // False when the user asked to close the window.
    bool pumpEvents();
    // `fresh` = a new field was latched; otherwise the last one is drawn again.
    void presentFramePacket(const FramePacket &packet, bool fresh);
    void presentGpuFrame(const GSGpuFrame &frame, bool fresh);
    void presentPixels(const uint8_t *rgba, uint32_t rowPixels, uint32_t width, uint32_t height, bool fresh);
    // 60 Hz host loop pacing, or display/target cadence when Smooth Motion is active.
    void waitNextFrame();
    void sleepMicroseconds(uint32_t us);
    void setPreferImmediate(bool prefer);
    bool isMenuOpen();
    double hostLoopHz();

    // Shows "<title> - <suffix>"; null or empty restores the title.
    void setWindowTitleSuffix(const char *suffix);

    // ImGui drawn over the game in the presenter's pass (debug panel, FPS counter, pause menu).
    // Begin/End may be called by several users per loop; the frame is rendered once in drawOverlay.
    bool imguiInit();
    void imguiShutdown();
    bool imguiBeginFrame();
    void imguiEndFrame();
    // Main thread, after the debug UI and before present: FPS counter (F3) and the pause menu.
    void drawOverlay(uint64_t vsyncTick, bool presented, float contentAspect = 0.0f);

    // Main thread. setShowFps saves display.show_fps; setVsync applies at once (the menu saves display.vsync).
    bool showFps();
    void setShowFps(bool on);
    bool vsync();
    void setVsync(bool on);
    bool isFullscreen();
    void setFullscreen(bool on);

    // DualShock 2 state for one port, built on the main thread from the bindings (ps2_input.cpp).
    struct PadInput
    {
        uint16_t held = 0; // PS2 button bits (libpad order), 1 = pressed
        uint8_t rx = 0x80, ry = 0x80, lx = 0x80, ly = 0x80;
        // Pressure in libpad order (Right, Left, Up, Down, Triangle, Circle, Cross, Square, L1, L2, R1, R2);
        // 0xFF for buttons not held, so a button forced from elsewhere reads as a full press.
        uint8_t pressure[12] = {0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF};
    };
    // Any thread. Neutral while the pause menu is open.
    PadInput padInput(int port);
    // Any thread: DS2 motors (small is on/off, large 0..255), applied by the main thread.
    void setRumble(int port, uint8_t small, uint8_t large);
    // EE thread, from scePadRead: while the pause menu is open, blocks up to `timeoutMs` and returns true
    // (the caller loops, checking for a stop request); returns false at once when the menu is closed.
    bool waitWhileMenuOpen(int timeoutMs);

    // Thread-safe host viewport snapshot for exact mouse -> PS2 UI coordinate mapping.
    struct ViewportInfo
    {
        float winW = 1280.0f;
        float winH = 720.0f;
        float fbW = 1280.0f;
        float fbH = 720.0f;
        float vpX = 0.0f; // in framebuffer pixels
        float vpY = 0.0f;
        float vpW = 1280.0f;
        float vpH = 720.0f;
        float contentAspect = 4.0f / 3.0f;
        bool separateUi = false;
    };
    ViewportInfo viewportInfo();

    // Thread-safe mouse capture & OS cursor visibility requests (applied on the SDL main thread).
    void setRelativeMouseMode(bool enabled);
    bool relativeMouseMode();
    void setSystemCursorVisible(bool visible);

    // Swappable custom pointer overlay base (drawn in drawOverlay on top of the game, below ps2_menu).
    struct PointerOverlayState
    {
        bool visible = false;
        float x = 0.0f; // SDL logical window coordinates
        float y = 0.0f;
        bool hoveredInteractive = false;
        bool pressed = false;
        uint8_t style = 0;
    };
    using PointerOverlayDrawFn = void (*)(const PointerOverlayState &state,
                                          const ViewportInfo &vp,
                                          void *imguiDrawList,
                                          void *userData);
    void setPointerOverlayState(const PointerOverlayState &state);
    void setPointerOverlayDrawCallback(PointerOverlayDrawFn fn, void *userData = nullptr);

    // Optional per-frame ImGui foreground HUD overlay callback (drawn below pointer & ps2_menu).
    using HudOverlayDrawFn = void (*)(const ViewportInfo &vp,
                                      void *imguiDrawList,
                                      void *userData);
    void setHudOverlayDrawCallback(HudOverlayDrawFn fn, void *userData = nullptr);
}
