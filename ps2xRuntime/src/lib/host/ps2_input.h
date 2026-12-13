#pragma once

// Player input on SDL3 (main thread unless noted): keyboard + every SDL gamepad (hotplug, SDL's mapping
// database plus gamecontrollerdb.txt next to the exe), rebindable and saved in ps2x_player.toml.
// Port 0 = keyboard + first controller, port 1 = second controller. The EE side reads ps2host::padInput.

#include <SDL3/SDL.h>

#include <cstdint>
#include <string>

namespace ps2input
{
    constexpr int kPorts = 2;
    constexpr int kButtons = 16;    // PS2 buttons: actions 0..15, bindable on keyboard and controller
    constexpr int kActions = 24;    // + 8 stick directions (16..23), keyboard only
    constexpr int kKeysPerAction = 2;

    enum class InputDeviceKind : uint8_t
    {
        KeyboardMouse = 0,
        Gamepad = 1,
    };

    enum class GamepadTypeFamily : uint8_t
    {
        Unknown = 0,
        Xbox = 1,
        PlayStation = 2,
        Nintendo = 3,
    };

    enum class PromptDevice : uint8_t
    {
        Xbox = 0,
        PlayStation = 1,
        Nintendo = 2,
        Keyboard = 3,
    };

    struct MouseState
    {
        float x = 0.0f;
        float y = 0.0f;
        float dx = 0.0f;
        float dy = 0.0f;
        float wheelY = 0.0f;
        bool moved = false;
        bool leftDown = false;
        bool leftPressed = false;
        bool leftReleased = false;
        bool rightDown = false;
        bool rightPressed = false;
        bool rightReleased = false;
        bool middleDown = false;
        bool middlePressed = false;
        bool middleReleased = false;
        bool x1Down = false;
        bool x1Pressed = false;
        bool x1Released = false;
        bool x2Down = false;
        bool x2Pressed = false;
        bool x2Released = false;
    };

    enum class CapturedKind : uint8_t
    {
        None = 0,
        Key = 1,
        MouseButton = 2,
        Gamepad = 3,
        Cancelled = 4,
        Cleared = 5,
    };

    struct CapturedInput
    {
        CapturedKind kind = CapturedKind::None;
        SDL_Scancode scancode = SDL_SCANCODE_UNKNOWN;
        uint8_t mouseButton = 0;
        std::string padName;
    };

    const char *actionName(int action, bool pt);

    // Before SDL_INIT_GAMEPAD (hints for the test simulation).
    void preInit();
    // After the window exists: bindings, gamecontrollerdb.txt, simulation file.
    void init(SDL_Window *window);
    void shutdown();
    // Once per host event pump before polling SDL events to reset per-frame mouse edge flags.
    void beginFrameEvents();
    // Before SDL_PollEvent: PS2X_INPUT_SIM=<file> turns held tokens into SDL events (tests).
    void pollSimulation();
    bool simulating(); // PS2X_INPUT_SIM is set
    void handleEvent(const SDL_Event &e);
    // Once per loop after the events: builds what the EE reads, applies rumble.
    void update(bool menuOpen);

    // Thread-safe host mouse & active device queries for HUD/UI/prompts.
    MouseState mouseState();
    // Thread-safe EE-side consumer: returns latest mouse position/held state plus accumulated deltas/wheel/edges since last consume.
    MouseState consumeMouseInput();
    // Thread-safe EE-side raw keyboard snapshot: copies held states and consumes newly pressed edge flags.
    void consumeKeySnapshot(bool outDown[SDL_SCANCODE_COUNT], bool outPressed[SDL_SCANCODE_COUNT]);
    // When true, port 0 PadInput comes from gamepad/UI pulses only; the game override owns keyboard->pad routing.
    void setGameOwnsKeyboard(bool on);
    bool gameOwnsKeyboard();
    // Raw input capture for in-game native remapping menus.
    void setCaptureMode(bool active, bool gamepadOnly = false);
    bool isCaptureActive();
    bool pollCapturedInput(CapturedInput &out);
    bool handleCaptureEvent(const SDL_Event &e);
    InputDeviceKind lastActiveDevice();
    GamepadTypeFamily activeGamepadFamily();
    bool hasConnectedGamepad();
    GamepadTypeFamily classifyGamepadType(SDL_GamepadType type);
    PromptDevice resolvePromptDevice(int promptModeChoice,
                                     InputDeviceKind lastDevice,
                                     GamepadTypeFamily padFamily,
                                     bool padConnected);
    PromptDevice resolvedPromptDevice(int promptModeChoice);
    void injectInputStateForTest(InputDeviceKind lastDevice,
                                 GamepadTypeFamily padFamily,
                                 bool padConnected,
                                 const MouseState *mouse = nullptr);

    // Queues short virtual DualShock2 button pulses on Port 0 (used by Nova UI mouse click/wheel/hover).
    // Automatically cleared whenever physical keyboard/gamepad input is pressed or the pause menu opens.
    void queueUiPulse(uint16_t mask, int holdMs = 55, int gapMs = 40);
    void clearUiPulses();

    // Bindings. Setters save the player file.
    SDL_Scancode keyBinding(int action, int slot);
    void setKeyBinding(int action, int slot, SDL_Scancode sc); // SDL_SCANCODE_UNKNOWN clears
    std::string padBinding(int button);                         // SDL gamepad name ("a", "lefttrigger"); "" = none
    void setPadBinding(int button, const std::string &name);
    void resetKeyboard();
    void resetGamepad();
    std::string keyLabel(SDL_Scancode sc);
    std::string padLabel(const std::string &name, bool pt);
    // SDL name for a controller button or trigger event, "" when it cannot be bound.
    std::string padSourceFromEvent(const SDL_Event &e);

    bool rumbleEnabled();
    void setRumbleEnabled(bool on);
    int pressureRampMs();
    void setPressureRampMs(int ms);
}
