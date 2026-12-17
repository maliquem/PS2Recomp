#include "ps2_input.h"
#include "ps2_host_sdl.h"
#include "ps2_user_config.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <mutex>
#include <set>
#include <sstream>
#include <vector>

namespace
{
    struct ButtonDef
    {
        const char *id, *en, *pt;
        uint16_t mask;      // libpad bit
        int pressure;       // index in PadInput::pressure, -1 = not pressure sensitive
        const char *pad;    // default SDL gamepad source
        const char *key[2]; // default scancode names
    };

    // Actions 0..15 are PS2 buttons, 16..23 stick directions (keyboard only).
    const ButtonDef kDefs[ps2input::kActions] = {
        {"up", "Up", "Cima", 0x0010, 2, "dpup", {"Up", "W"}},
        {"down", "Down", "Baixo", 0x0040, 3, "dpdown", {"Down", "S"}},
        {"left", "Left", "Esquerda", 0x0080, 1, "dpleft", {"Left", "A"}},
        {"right", "Right", "Direita", 0x0020, 0, "dpright", {"Right", "D"}},
        {"cross", "Cross", "Xis", 0x4000, 6, "a", {"X", "Space"}},
        {"circle", "Circle", "Círculo", 0x2000, 5, "b", {"C", "Backspace"}},
        {"square", "Square", "Quadrado", 0x8000, 7, "x", {"Z", "Keypad 0"}},
        {"triangle", "Triangle", "Triângulo", 0x1000, 4, "y", {"V", "Keypad 1"}},
        {"l1", "L1", "L1", 0x0400, 8, "leftshoulder", {"Q", ""}},
        {"r1", "R1", "R1", 0x0800, 10, "rightshoulder", {"E", ""}},
        {"l2", "L2", "L2", 0x0100, 9, "lefttrigger", {"Left Shift", ""}},
        {"r2", "R2", "R2", 0x0200, 11, "righttrigger", {"Right Shift", ""}},
        {"l3", "L3", "L3", 0x0002, -1, "leftstick", {"", ""}},
        {"r3", "R3", "R3", 0x0004, -1, "rightstick", {"", ""}},
        {"select", "Select", "Select", 0x0001, -1, "back", {"Tab", ""}},
        {"start", "Start", "Start", 0x0008, -1, "start", {"Return", ""}},
        {"lstick_up", "Left stick up", "Analógico esq. cima", 0, -1, "", {"", ""}},
        {"lstick_down", "Left stick down", "Analógico esq. baixo", 0, -1, "", {"", ""}},
        {"lstick_left", "Left stick left", "Analógico esq. esquerda", 0, -1, "", {"", ""}},
        {"lstick_right", "Left stick right", "Analógico esq. direita", 0, -1, "", {"", ""}},
        {"rstick_up", "Right stick up", "Analógico dir. cima", 0, -1, "", {"", ""}},
        {"rstick_down", "Right stick down", "Analógico dir. baixo", 0, -1, "", {"", ""}},
        {"rstick_left", "Right stick left", "Analógico dir. esquerda", 0, -1, "", {"", ""}},
        {"rstick_right", "Right stick right", "Analógico dir. direita", 0, -1, "", {"", ""}},
    };

    // Past this travel an analog trigger counts as pressed; its pressure follows the travel.
    constexpr Sint16 kTriggerPress = 8192;
    constexpr uint64_t kRumbleRefreshNs = 500000000ull;
    constexpr Uint32 kRumbleMs = 1000;

    struct PadSource
    {
        std::string name;
        int button = -1; // SDL_GamepadButton
        int axis = -1;   // SDL_GamepadAxis (triggers)
    };

    SDL_Window *g_window = nullptr;
    bool g_keyDown[SDL_SCANCODE_COUNT]{};
    std::vector<SDL_Gamepad *> g_pads; // connection order: g_pads[p] drives port p
    std::mutex g_bindingsMutex;
    SDL_Scancode g_keys[ps2input::kActions][ps2input::kKeysPerAction]{};
    PadSource g_padSrc[ps2input::kButtons];
    std::atomic<bool> g_rumbleOn{true};
    std::atomic<int> g_rampMs{0};

    uint64_t g_pressStart[ps2input::kPorts][12]{};
    uint16_t g_suppress[ps2input::kPorts]{};

    std::mutex g_publishMutex;
    ps2host::PadInput g_published[ps2input::kPorts];

    std::atomic<uint16_t> g_rumbleWanted[ps2input::kPorts]{}; // small << 8 | large
    uint16_t g_rumbleSent[ps2input::kPorts]{};
    uint64_t g_rumbleAt[ps2input::kPorts]{};
    SDL_Gamepad *g_rumblePad[ps2input::kPorts]{};

    // Test simulation (PS2X_INPUT_SIM).
    std::string g_simPath;
    uint64_t g_simNextNs = 0;
    std::set<std::string> g_simHeld;
    SDL_Joystick *g_simJoy = nullptr;
    float g_simMouseX = 0, g_simMouseY = 0;

    std::mutex g_mouseMutex;
    ps2input::MouseState g_mouseState;
    ps2input::MouseState g_eeMouseState;

    std::mutex g_eeKeyMutex;
    bool g_eeKeyDown[SDL_SCANCODE_COUNT]{};
    bool g_eeKeyPressed[SDL_SCANCODE_COUNT]{};
    std::atomic<bool> g_gameOwnsKeyboard{false};

    std::mutex g_captureMutex;
    std::atomic<bool> g_captureActive{false};
    bool g_captureGamepadOnly = false;
    bool g_hasCaptured = false;
    ps2input::CapturedInput g_captured;
    SDL_Scancode g_suppressKeyUntilUp = SDL_SCANCODE_UNKNOWN;
    uint8_t g_suppressMouseBtnUntilUp = 0;

    struct UiPulse
    {
        uint16_t mask = 0;
        uint64_t holdNs = 0;
        uint64_t gapNs = 0;
        uint64_t startNs = 0;
    };
    std::mutex g_uiPulseMutex;
    std::deque<UiPulse> g_uiPulses;
    std::atomic<uint8_t> g_lastDevice{static_cast<uint8_t>(ps2input::InputDeviceKind::KeyboardMouse)};
    std::atomic<uint8_t> g_padFamily{static_cast<uint8_t>(ps2input::GamepadTypeFamily::Unknown)};
    std::atomic<bool> g_padConnected{false};

    void refreshPrimaryPadState()
    {
        const bool connected = !g_pads.empty();
        g_padConnected.store(connected, std::memory_order_release);
        const auto family = connected
                                ? ps2input::classifyGamepadType(SDL_GetGamepadType(g_pads[0]))
                                : ps2input::GamepadTypeFamily::Unknown;
        g_padFamily.store(static_cast<uint8_t>(family), std::memory_order_release);
    }

    std::string configKey(const char *section, int action) { return std::string("input.") + section + "." + kDefs[action].id; }

    PadSource parsePad(const std::string &name)
    {
        PadSource s;
        s.name = name;
        if (name.empty())
            return s;
        const SDL_GamepadButton b = SDL_GetGamepadButtonFromString(name.c_str());
        if (b != SDL_GAMEPAD_BUTTON_INVALID && b != SDL_GAMEPAD_BUTTON_GUIDE)
        {
            s.button = b;
            return s;
        }
        const SDL_GamepadAxis a = SDL_GetGamepadAxisFromString(name.c_str());
        if (a == SDL_GAMEPAD_AXIS_LEFT_TRIGGER || a == SDL_GAMEPAD_AXIS_RIGHT_TRIGGER)
        {
            s.axis = a;
            return s;
        }
        std::fprintf(stderr, "[input] unknown controller input '%s' ignored\n", name.c_str());
        s.name.clear();
        return s;
    }

    void loadBindings()
    {
        std::lock_guard<std::mutex> lock(g_bindingsMutex);
        for (int a = 0; a < ps2input::kActions; ++a)
        {
            std::vector<std::string> def;
            for (const char *k : kDefs[a].key)
                if (*k)
                    def.emplace_back(k);
            const std::vector<std::string> names = ps2cfg::getStringList(configKey("keyboard", a).c_str(), def);
            int slot = 0;
            for (int s = 0; s < ps2input::kKeysPerAction; ++s)
                g_keys[a][s] = SDL_SCANCODE_UNKNOWN;
            for (const std::string &n : names)
            {
                if (slot >= ps2input::kKeysPerAction)
                    break;
                const SDL_Scancode sc = SDL_GetScancodeFromName(n.c_str());
                if (sc == SDL_SCANCODE_UNKNOWN)
                {
                    std::fprintf(stderr, "[input] unknown key '%s' for %s ignored\n", n.c_str(), kDefs[a].id);
                    continue;
                }
                g_keys[a][slot++] = sc;
            }
        }
        for (int b = 0; b < ps2input::kButtons; ++b)
            g_padSrc[b] = parsePad(ps2cfg::getString(configKey("gamepad", b).c_str(), kDefs[b].pad));
        g_rumbleOn.store(ps2cfg::getBool("input.rumble", true), std::memory_order_relaxed);
        g_rampMs.store(std::clamp(ps2cfg::getInt("input.pressure_ramp_ms", 0), 0, 2000), std::memory_order_relaxed);
    }

    void saveKeys(int action)
    {
        std::vector<std::string> names;
        for (SDL_Scancode sc : g_keys[action])
            if (sc != SDL_SCANCODE_UNKNOWN)
                names.emplace_back(SDL_GetScancodeName(sc));
        ps2cfg::setStringList(configKey("keyboard", action).c_str(), names);
    }

    uint8_t axisByte(Sint16 v) { return static_cast<uint8_t>((static_cast<int>(v) + 32768) >> 8); }

    bool keyHeld(int action)
    {
        // Enter is Start: Alt+Enter toggles fullscreen and must not press Start too.
        const bool alt = g_keyDown[SDL_SCANCODE_LALT] || g_keyDown[SDL_SCANCODE_RALT];
        for (SDL_Scancode sc : g_keys[action])
            if (sc != SDL_SCANCODE_UNKNOWN && g_keyDown[sc] && !(alt && sc == SDL_SCANCODE_RETURN))
                return true;
        return false;
    }

    // Keyboard stick direction pair overrides the controller stick.
    uint8_t stickByte(uint8_t fromPad, bool keyboard, int negAction, int posAction)
    {
        if (!keyboard)
            return fromPad;
        const bool neg = keyHeld(negAction), pos = keyHeld(posAction);
        if (neg != pos)
            return neg ? 0x00 : 0xFF;
        return fromPad;
    }

    ps2host::PadInput buildPort(int port, uint64_t now, uint16_t &rawHeld)
    {
        ps2host::PadInput in;
        SDL_Gamepad *pad = port < static_cast<int>(g_pads.size()) ? g_pads[port] : nullptr;
        const bool keyboard = (port == 0) && !g_gameOwnsKeyboard.load(std::memory_order_relaxed);
        int analog[ps2input::kButtons];
        {
            std::lock_guard<std::mutex> lock(g_bindingsMutex);
            for (int b = 0; b < ps2input::kButtons; ++b)
            {
                analog[b] = -1;
                bool down = keyboard && keyHeld(b);
                const PadSource &src = g_padSrc[b];
                if (pad && src.button >= 0 && SDL_GetGamepadButton(pad, static_cast<SDL_GamepadButton>(src.button)))
                    down = true;
                if (pad && src.axis >= 0)
                {
                    const Sint16 v = SDL_GetGamepadAxis(pad, static_cast<SDL_GamepadAxis>(src.axis));
                    if (v > kTriggerPress)
                    {
                        down = true;
                        analog[b] = std::clamp(v * 255 / 32767, 1, 255);
                    }
                }
                if (down)
                    in.held |= kDefs[b].mask;
            }
            if (pad)
            {
                in.lx = axisByte(SDL_GetGamepadAxis(pad, SDL_GAMEPAD_AXIS_LEFTX));
                in.ly = axisByte(SDL_GetGamepadAxis(pad, SDL_GAMEPAD_AXIS_LEFTY));
                in.rx = axisByte(SDL_GetGamepadAxis(pad, SDL_GAMEPAD_AXIS_RIGHTX));
                in.ry = axisByte(SDL_GetGamepadAxis(pad, SDL_GAMEPAD_AXIS_RIGHTY));
            }
            in.ly = stickByte(in.ly, keyboard, 16, 17);
            in.lx = stickByte(in.lx, keyboard, 18, 19);
            in.ry = stickByte(in.ry, keyboard, 20, 21);
            in.rx = stickByte(in.rx, keyboard, 22, 23);
        }

        rawHeld = in.held;
        in.held &= static_cast<uint16_t>(~g_suppress[port]);
        if (port == 0)
        {
            std::lock_guard<std::mutex> lock(g_uiPulseMutex);
            if (rawHeld != 0)
            {
                g_uiPulses.clear();
            }
            else
            {
                while (!g_uiPulses.empty())
                {
                    UiPulse &p = g_uiPulses.front();
                    if (p.startNs == 0)
                        p.startNs = now;
                    const uint64_t elapsed = (now >= p.startNs) ? (now - p.startNs) : 0ull;
                    if (elapsed < p.holdNs)
                    {
                        in.held |= p.mask;
                        break;
                    }
                    if (elapsed < p.holdNs + p.gapNs)
                        break;
                    g_uiPulses.pop_front();
                }
            }
        }
        const int rampMs = g_rampMs.load(std::memory_order_relaxed);
        for (int b = 0; b < ps2input::kButtons; ++b)
        {
            const int p = kDefs[b].pressure;
            if (p < 0)
                continue;
            if (!(in.held & kDefs[b].mask))
            {
                g_pressStart[port][p] = 0;
                continue;
            }
            if (analog[b] >= 0)
                in.pressure[p] = static_cast<uint8_t>(analog[b]);
            else if (rampMs > 0)
            {
                if (!g_pressStart[port][p])
                    g_pressStart[port][p] = now;
                const uint64_t ramp = static_cast<uint64_t>(rampMs) * 1000000ull;
                const uint64_t t = std::min(now - g_pressStart[port][p], ramp);
                in.pressure[p] = static_cast<uint8_t>(32 + t * 223 / ramp); // a light press still registers
            }
        }
        return in;
    }

    void applyRumble(bool menuOpen, uint64_t now)
    {
        for (int p = 0; p < ps2input::kPorts; ++p)
        {
            SDL_Gamepad *pad = p < static_cast<int>(g_pads.size()) ? g_pads[p] : nullptr;
            if (pad != g_rumblePad[p])
            {
                g_rumblePad[p] = pad;
                g_rumbleSent[p] = 0;
            }
            if (!pad)
                continue;
            const uint16_t want = (menuOpen || !g_rumbleOn.load(std::memory_order_relaxed)) ? 0 : g_rumbleWanted[p].load(std::memory_order_relaxed);
            if (want == g_rumbleSent[p] && (!want || now - g_rumbleAt[p] < kRumbleRefreshNs))
                continue;
            const Uint16 low = static_cast<Uint16>((want & 0xFF) * 257);   // large motor
            const Uint16 high = (want >> 8) ? 0xFFFF : 0;                    // small motor (on/off)
            SDL_RumbleGamepad(pad, low, high, want ? kRumbleMs : 0);
            g_rumbleSent[p] = want;
            g_rumbleAt[p] = now;
        }
    }

    // --- test simulation -------------------------------------------------------------------------

    bool simRumble(void *, Uint16 low, Uint16 high)
    {
        std::fprintf(stderr, "[input] rumble low=%u high=%u\n", static_cast<unsigned>(low), static_cast<unsigned>(high));
        return true;
    }

    SDL_Joystick *simJoystick()
    {
        if (g_simJoy)
            return g_simJoy;
        SDL_VirtualJoystickDesc desc;
        SDL_INIT_INTERFACE(&desc);
        desc.type = SDL_JOYSTICK_TYPE_GAMEPAD;
        desc.naxes = SDL_GAMEPAD_AXIS_COUNT;
        desc.nbuttons = SDL_GAMEPAD_BUTTON_COUNT;
        desc.name = "PS2X simulated pad";
        desc.Rumble = simRumble;
        const SDL_JoystickID id = SDL_AttachVirtualJoystick(&desc);
        g_simJoy = id ? SDL_OpenJoystick(id) : nullptr;
        if (!g_simJoy)
            std::fprintf(stderr, "[input] simulated pad failed: %s\n", SDL_GetError());
        return g_simJoy;
    }

    void simToken(const std::string &tok, bool down)
    {
        const size_t colon = tok.find(':');
        const std::string kind = tok.substr(0, colon);
        const std::string arg = colon == std::string::npos ? std::string() : tok.substr(colon + 1);
        SDL_Event ev{};
        if (kind == "key")
        {
            const SDL_Scancode sc = SDL_GetScancodeFromName(arg.c_str());
            if (sc == SDL_SCANCODE_UNKNOWN)
                return;
            ev.type = down ? SDL_EVENT_KEY_DOWN : SDL_EVENT_KEY_UP;
            ev.key.timestamp = SDL_GetTicksNS();
            ev.key.windowID = SDL_GetWindowID(g_window);
            ev.key.scancode = sc;
            ev.key.key = SDL_GetKeyFromScancode(sc, SDL_KMOD_NONE, false);
            ev.key.down = down;
            SDL_PushEvent(&ev);
        }
        else if (kind == "pad")
        {
            SDL_Joystick *joy = simJoystick();
            if (!joy)
                return;
            const size_t eq = arg.find('=');
            const std::string name = arg.substr(0, eq);
            const float value = eq == std::string::npos ? 1.0f : std::strtof(arg.c_str() + eq + 1, nullptr);
            const SDL_GamepadButton b = SDL_GetGamepadButtonFromString(name.c_str());
            if (b != SDL_GAMEPAD_BUTTON_INVALID)
                SDL_SetJoystickVirtualButton(joy, b, down);
            else if (const SDL_GamepadAxis a = SDL_GetGamepadAxisFromString(name.c_str()); a != SDL_GAMEPAD_AXIS_INVALID)
                SDL_SetJoystickVirtualAxis(joy, a, down ? static_cast<Sint16>(std::clamp(value, -1.0f, 1.0f) * 32767) : 0);
        }
        else if (kind == "mouse" && down)
        {
            const float prevX = g_simMouseX;
            const float prevY = g_simMouseY;
            std::sscanf(arg.c_str(), "%f,%f", &g_simMouseX, &g_simMouseY);
            ev.type = SDL_EVENT_MOUSE_MOTION;
            ev.motion.windowID = SDL_GetWindowID(g_window);
            ev.motion.x = g_simMouseX;
            ev.motion.y = g_simMouseY;
            ev.motion.xrel = g_simMouseX - prevX;
            ev.motion.yrel = g_simMouseY - prevY;
            SDL_PushEvent(&ev);
        }
        else if (kind == "mrel" && down)
        {
            float dx = 0.0f, dy = 0.0f;
            std::sscanf(arg.c_str(), "%f,%f", &dx, &dy);
            ev.type = SDL_EVENT_MOUSE_MOTION;
            ev.motion.windowID = SDL_GetWindowID(g_window);
            ev.motion.x = g_simMouseX;
            ev.motion.y = g_simMouseY;
            ev.motion.xrel = dx;
            ev.motion.yrel = dy;
            SDL_PushEvent(&ev);
        }
        else if (kind == "click" || kind == "rclick" || kind == "mclick" || kind == "x1click" || kind == "x2click")
        {
            ev.type = down ? SDL_EVENT_MOUSE_BUTTON_DOWN : SDL_EVENT_MOUSE_BUTTON_UP;
            ev.button.windowID = SDL_GetWindowID(g_window);
            if (kind == "click") ev.button.button = SDL_BUTTON_LEFT;
            else if (kind == "rclick") ev.button.button = SDL_BUTTON_RIGHT;
            else if (kind == "mclick") ev.button.button = SDL_BUTTON_MIDDLE;
            else if (kind == "x1click") ev.button.button = SDL_BUTTON_X1;
            else ev.button.button = SDL_BUTTON_X2;
            ev.button.down = down;
            ev.button.clicks = 1;
            ev.button.x = g_simMouseX;
            ev.button.y = g_simMouseY;
            SDL_PushEvent(&ev);
        }
        else if (kind == "wheel" && down)
        {
            ev.type = SDL_EVENT_MOUSE_WHEEL;
            ev.wheel.windowID = SDL_GetWindowID(g_window);
            ev.wheel.y = std::strtof(arg.c_str(), nullptr);
            ev.wheel.mouse_x = g_simMouseX;
            ev.wheel.mouse_y = g_simMouseY;
            SDL_PushEvent(&ev);
        }
    }
}

namespace ps2input
{
    const char *actionName(int action, bool pt) { return pt ? kDefs[action].pt : kDefs[action].en; }

    void preInit()
    {
        if (const char *sim = std::getenv("PS2X_INPUT_SIM"); sim && *sim)
        {
            g_simPath = sim;
            // Hidden test windows never get focus; SDL drops controller input without it.
            SDL_SetHint(SDL_HINT_JOYSTICK_ALLOW_BACKGROUND_EVENTS, "1");
        }
    }

    void init(SDL_Window *window)
    {
        g_window = window;
        const char *base = SDL_GetBasePath();
        const std::string db = std::string(base ? base : "") + "gamecontrollerdb.txt";
        if (SDL_GetPathInfo(db.c_str(), nullptr))
        {
            const int n = SDL_AddGamepadMappingsFromFile(db.c_str());
            std::fprintf(stderr, "[input] %s: %d mappings\n", db.c_str(), n);
        }
        loadBindings();
        if (!g_simPath.empty())
        {
            std::fprintf(stderr, "[input] simulation from %s\n", g_simPath.c_str());
            simJoystick(); // attach now: SDL only reports a pad's buttons once its ADDED event opened it
        }
    }

    void shutdown()
    {
        for (SDL_Gamepad *pad : g_pads)
        {
            SDL_RumbleGamepad(pad, 0, 0, 0);
            SDL_CloseGamepad(pad);
        }
        g_pads.clear();
        refreshPrimaryPadState();
        if (g_simJoy)
        {
            const SDL_JoystickID id = SDL_GetJoystickID(g_simJoy);
            SDL_CloseJoystick(g_simJoy);
            SDL_DetachVirtualJoystick(id);
            g_simJoy = nullptr;
        }
    }

    bool simulating() { return !g_simPath.empty(); }

    void pollSimulation()
    {
        if (g_simPath.empty())
            return;
        const uint64_t now = SDL_GetTicksNS();
        if (now < g_simNextNs)
            return;
        g_simNextNs = now + 30000000ull;
        std::set<std::string> held;
        std::ifstream in(g_simPath);
        for (std::string tok; in >> tok;)
            held.insert(tok);
        for (const std::string &t : g_simHeld)
            if (!held.count(t))
                simToken(t, false);
        for (const std::string &t : held)
            if (!g_simHeld.count(t))
                simToken(t, true);
        g_simHeld = std::move(held);
    }

    void beginFrameEvents()
    {
        std::lock_guard<std::mutex> lock(g_mouseMutex);
        g_mouseState.dx = 0.0f;
        g_mouseState.dy = 0.0f;
        g_mouseState.wheelY = 0.0f;
        g_mouseState.moved = false;
        g_mouseState.leftPressed = false;
        g_mouseState.leftReleased = false;
        g_mouseState.rightPressed = false;
        g_mouseState.rightReleased = false;
        g_mouseState.middlePressed = false;
        g_mouseState.middleReleased = false;
        g_mouseState.x1Pressed = false;
        g_mouseState.x1Released = false;
        g_mouseState.x2Pressed = false;
        g_mouseState.x2Released = false;
        // Expire unconsumed EE mouse deltas/edges if the EE game loop is stalled in a load/fade (>2 host frames).
        static uint32_t s_eeMouseStaleFrames = 0;
        const bool hasPending = g_eeMouseState.moved || g_eeMouseState.dx != 0.0f || g_eeMouseState.dy != 0.0f ||
                                g_eeMouseState.wheelY != 0.0f || g_eeMouseState.leftPressed || g_eeMouseState.rightPressed ||
                                g_eeMouseState.middlePressed || g_eeMouseState.x1Pressed || g_eeMouseState.x2Pressed;
        if (hasPending)
        {
            if (++s_eeMouseStaleFrames > 3u)
            {
                g_eeMouseState.dx = 0.0f;
                g_eeMouseState.dy = 0.0f;
                g_eeMouseState.wheelY = 0.0f;
                g_eeMouseState.moved = false;
                g_eeMouseState.leftPressed = g_eeMouseState.leftReleased = false;
                g_eeMouseState.rightPressed = g_eeMouseState.rightReleased = false;
                g_eeMouseState.middlePressed = g_eeMouseState.middleReleased = false;
                g_eeMouseState.x1Pressed = g_eeMouseState.x1Released = false;
                g_eeMouseState.x2Pressed = g_eeMouseState.x2Released = false;
                s_eeMouseStaleFrames = 0;
            }
        }
        else
        {
            s_eeMouseStaleFrames = 0;
        }
    }

    void handleEvent(const SDL_Event &e)
    {
        const bool capturing = g_captureActive.load(std::memory_order_acquire);
        switch (e.type)
        {
        case SDL_EVENT_KEY_DOWN:
        case SDL_EVENT_KEY_UP:
            if (e.key.scancode < SDL_SCANCODE_COUNT)
            {
                g_keyDown[e.key.scancode] = e.key.down;
                if (!e.key.down && e.key.scancode == g_suppressKeyUntilUp)
                    g_suppressKeyUntilUp = SDL_SCANCODE_UNKNOWN;
                const bool suppressed = capturing || (e.key.scancode == g_suppressKeyUntilUp);
                std::lock_guard<std::mutex> lock(g_eeKeyMutex);
                if (suppressed)
                {
                    g_eeKeyDown[e.key.scancode] = false;
                }
                else
                {
                    g_eeKeyDown[e.key.scancode] = e.key.down;
                    if (e.type == SDL_EVENT_KEY_DOWN && !e.key.repeat)
                        g_eeKeyPressed[e.key.scancode] = true;
                }
            }
            if (e.type == SDL_EVENT_KEY_DOWN && !e.key.repeat)
                g_lastDevice.store(static_cast<uint8_t>(InputDeviceKind::KeyboardMouse), std::memory_order_relaxed);
            break;
        case SDL_EVENT_MOUSE_MOTION:
            {
                std::lock_guard<std::mutex> lock(g_mouseMutex);
                g_mouseState.x = e.motion.x;
                g_mouseState.y = e.motion.y;
                g_mouseState.dx += e.motion.xrel;
                g_mouseState.dy += e.motion.yrel;
                g_mouseState.moved = true;
                g_eeMouseState.x = e.motion.x;
                g_eeMouseState.y = e.motion.y;
                if (!capturing)
                {
                    g_eeMouseState.dx += e.motion.xrel;
                    g_eeMouseState.dy += e.motion.yrel;
                    g_eeMouseState.moved = true;
                }
            }
            if (std::fabs(e.motion.xrel) >= 1.0f || std::fabs(e.motion.yrel) >= 1.0f)
                g_lastDevice.store(static_cast<uint8_t>(InputDeviceKind::KeyboardMouse), std::memory_order_relaxed);
            break;
        case SDL_EVENT_MOUSE_BUTTON_DOWN:
        case SDL_EVENT_MOUSE_BUTTON_UP:
            {
                if (!e.button.down && e.button.button == g_suppressMouseBtnUntilUp)
                    g_suppressMouseBtnUntilUp = 0;
                const bool suppressed = capturing || (e.button.button == g_suppressMouseBtnUntilUp);
                std::lock_guard<std::mutex> lock(g_mouseMutex);
                auto applyBtn = [&](MouseState &ms, bool suppressEdges) {
                    ms.x = e.button.x;
                    ms.y = e.button.y;
                    const bool down = suppressEdges ? false : e.button.down;
                    if (e.button.button == SDL_BUTTON_LEFT)
                    {
                        ms.leftDown = down;
                        if (!suppressEdges)
                        {
                            if (e.button.down) ms.leftPressed = true;
                            else ms.leftReleased = true;
                        }
                    }
                    else if (e.button.button == SDL_BUTTON_RIGHT)
                    {
                        ms.rightDown = down;
                        if (!suppressEdges)
                        {
                            if (e.button.down) ms.rightPressed = true;
                            else ms.rightReleased = true;
                        }
                    }
                    else if (e.button.button == SDL_BUTTON_MIDDLE)
                    {
                        ms.middleDown = down;
                        if (!suppressEdges)
                        {
                            if (e.button.down) ms.middlePressed = true;
                            else ms.middleReleased = true;
                        }
                    }
                    else if (e.button.button == SDL_BUTTON_X1)
                    {
                        ms.x1Down = down;
                        if (!suppressEdges)
                        {
                            if (e.button.down) ms.x1Pressed = true;
                            else ms.x1Released = true;
                        }
                    }
                    else if (e.button.button == SDL_BUTTON_X2)
                    {
                        ms.x2Down = down;
                        if (!suppressEdges)
                        {
                            if (e.button.down) ms.x2Pressed = true;
                            else ms.x2Released = true;
                        }
                    }
                };
                applyBtn(g_mouseState, false);
                applyBtn(g_eeMouseState, suppressed);
            }
            g_lastDevice.store(static_cast<uint8_t>(InputDeviceKind::KeyboardMouse), std::memory_order_relaxed);
            break;
        case SDL_EVENT_MOUSE_WHEEL:
            {
                std::lock_guard<std::mutex> lock(g_mouseMutex);
                g_mouseState.wheelY += e.wheel.y;
                g_mouseState.x = e.wheel.mouse_x;
                g_mouseState.y = e.wheel.mouse_y;
                g_eeMouseState.x = e.wheel.mouse_x;
                g_eeMouseState.y = e.wheel.mouse_y;
                if (!capturing)
                    g_eeMouseState.wheelY += e.wheel.y;
            }
            g_lastDevice.store(static_cast<uint8_t>(InputDeviceKind::KeyboardMouse), std::memory_order_relaxed);
            break;
        case SDL_EVENT_WINDOW_FOCUS_LOST:
            std::fill(std::begin(g_keyDown), std::end(g_keyDown), false);
            g_suppressKeyUntilUp = SDL_SCANCODE_UNKNOWN;
            g_suppressMouseBtnUntilUp = 0;
            {
                std::lock_guard<std::mutex> lock(g_eeKeyMutex);
                std::fill(std::begin(g_eeKeyDown), std::end(g_eeKeyDown), false);
                std::fill(std::begin(g_eeKeyPressed), std::end(g_eeKeyPressed), false);
            }
            {
                std::lock_guard<std::mutex> lock(g_mouseMutex);
                g_mouseState.leftDown = g_mouseState.rightDown = g_mouseState.middleDown = false;
                g_mouseState.x1Down = g_mouseState.x2Down = false;
                g_eeMouseState.leftDown = g_eeMouseState.rightDown = g_eeMouseState.middleDown = false;
                g_eeMouseState.x1Down = g_eeMouseState.x2Down = false;
                g_eeMouseState.dx = g_eeMouseState.dy = g_eeMouseState.wheelY = 0.0f;
            }
            break;
        case SDL_EVENT_GAMEPAD_BUTTON_DOWN:
            g_lastDevice.store(static_cast<uint8_t>(InputDeviceKind::Gamepad), std::memory_order_relaxed);
            break;
        case SDL_EVENT_GAMEPAD_AXIS_MOTION:
            if (std::abs(static_cast<int>(e.gaxis.value)) > 8192)
                g_lastDevice.store(static_cast<uint8_t>(InputDeviceKind::Gamepad), std::memory_order_relaxed);
            break;
        case SDL_EVENT_GAMEPAD_ADDED:
            for (SDL_Gamepad *pad : g_pads)
                if (SDL_GetGamepadID(pad) == e.gdevice.which)
                    return;
            if (SDL_Gamepad *pad = SDL_OpenGamepad(e.gdevice.which))
            {
                g_pads.push_back(pad);
                refreshPrimaryPadState();
                if (!g_simJoy || e.gdevice.which != SDL_GetJoystickID(g_simJoy))
                    g_lastDevice.store(static_cast<uint8_t>(InputDeviceKind::Gamepad), std::memory_order_relaxed);
                const char *name = SDL_GetGamepadName(pad);
                std::fprintf(stderr, "[input] controller %zu: %s\n", g_pads.size(), name ? name : "?");
            }
            break;
        case SDL_EVENT_GAMEPAD_REMOVED:
            for (auto it = g_pads.begin(); it != g_pads.end(); ++it)
                if (SDL_GetGamepadID(*it) == e.gdevice.which)
                {
                    SDL_CloseGamepad(*it);
                    g_pads.erase(it);
                    refreshPrimaryPadState();
                    std::fprintf(stderr, "[input] controller removed (%zu left)\n", g_pads.size());
                    break;
                }
            break;
        default:
            break;
        }
    }

    void update(bool menuOpen)
    {
        const uint64_t now = SDL_GetTicksNS();
        ps2host::PadInput ports[kPorts];
        if (menuOpen)
        {
            ps2input::clearUiPulses();
            {
                std::lock_guard<std::mutex> lock(g_eeKeyMutex);
                std::fill(std::begin(g_eeKeyDown), std::end(g_eeKeyDown), false);
                std::fill(std::begin(g_eeKeyPressed), std::end(g_eeKeyPressed), false);
            }
            {
                std::lock_guard<std::mutex> lock(g_mouseMutex);
                g_eeMouseState.dx = g_eeMouseState.dy = g_eeMouseState.wheelY = 0.0f;
                g_eeMouseState.moved = false;
                g_eeMouseState.leftDown = g_eeMouseState.rightDown = g_eeMouseState.middleDown = false;
                g_eeMouseState.x1Down = g_eeMouseState.x2Down = false;
                g_eeMouseState.leftPressed = g_eeMouseState.leftReleased = false;
                g_eeMouseState.rightPressed = g_eeMouseState.rightReleased = false;
                g_eeMouseState.middlePressed = g_eeMouseState.middleReleased = false;
                g_eeMouseState.x1Pressed = g_eeMouseState.x1Released = false;
                g_eeMouseState.x2Pressed = g_eeMouseState.x2Released = false;
            }
        }
        for (int p = 0; p < kPorts; ++p)
        {
            uint16_t raw = 0;
            ports[p] = buildPort(p, now, raw);
            // Buttons held when the menu closes (Start, Enter...) stay hidden from the game until released.
            g_suppress[p] = menuOpen ? raw : static_cast<uint16_t>(g_suppress[p] & raw);
            if (menuOpen)
                ports[p] = ps2host::PadInput{};
        }
        {
            std::lock_guard<std::mutex> lock(g_publishMutex);
            for (int p = 0; p < kPorts; ++p)
                g_published[p] = ports[p];
        }
        applyRumble(menuOpen, now);
    }

    void queueUiPulse(uint16_t mask, int holdMs, int gapMs)
    {
        if (mask == 0)
            return;
        std::lock_guard<std::mutex> lock(g_uiPulseMutex);
        if (g_uiPulses.size() >= 16u)
            g_uiPulses.pop_front();
        UiPulse p;
        p.mask = mask;
        p.holdNs = static_cast<uint64_t>(std::clamp(holdMs, 16, 400)) * 1000000ull;
        p.gapNs = static_cast<uint64_t>(std::clamp(gapMs, 0, 300)) * 1000000ull;
        g_uiPulses.push_back(p);
    }

    void clearUiPulses()
    {
        std::lock_guard<std::mutex> lock(g_uiPulseMutex);
        g_uiPulses.clear();
    }

    SDL_Scancode keyBinding(int action, int slot)
    {
        std::lock_guard<std::mutex> lock(g_bindingsMutex);
        return g_keys[action][slot];
    }

    void setKeyBinding(int action, int slot, SDL_Scancode sc)
    {
        {
            std::lock_guard<std::mutex> lock(g_bindingsMutex);
            if (sc != SDL_SCANCODE_UNKNOWN) // one key drives one action
                for (int a = 0; a < kActions; ++a)
                    for (int s = 0; s < kKeysPerAction; ++s)
                        if (g_keys[a][s] == sc && !(a == action && s == slot))
                        {
                            g_keys[a][s] = SDL_SCANCODE_UNKNOWN;
                            saveKeys(a);
                        }
            g_keys[action][slot] = sc;
            saveKeys(action);
        }
        ps2cfg::save();
    }

    std::string padBinding(int button)
    {
        std::lock_guard<std::mutex> lock(g_bindingsMutex);
        return g_padSrc[button].name;
    }

    void setPadBinding(int button, const std::string &name)
    {
        {
            std::lock_guard<std::mutex> lock(g_bindingsMutex);
            g_padSrc[button] = parsePad(name);
            ps2cfg::setString(configKey("gamepad", button).c_str(), g_padSrc[button].name);
        }
        ps2cfg::save();
    }

    void resetKeyboard()
    {
        {
            std::lock_guard<std::mutex> lock(g_bindingsMutex);
            for (int a = 0; a < kActions; ++a)
            {
                for (int s = 0; s < kKeysPerAction; ++s)
                    g_keys[a][s] = *kDefs[a].key[s] ? SDL_GetScancodeFromName(kDefs[a].key[s]) : SDL_SCANCODE_UNKNOWN;
                saveKeys(a);
            }
        }
        ps2cfg::save();
    }

    void resetGamepad()
    {
        {
            std::lock_guard<std::mutex> lock(g_bindingsMutex);
            for (int b = 0; b < kButtons; ++b)
            {
                g_padSrc[b] = parsePad(kDefs[b].pad);
                ps2cfg::setString(configKey("gamepad", b).c_str(), g_padSrc[b].name);
            }
        }
        ps2cfg::save();
    }

    std::string keyLabel(SDL_Scancode sc)
    {
        const char *n = sc != SDL_SCANCODE_UNKNOWN ? SDL_GetScancodeName(sc) : "";
        return (n && *n) ? n : "-";
    }

    std::string padLabel(const std::string &name, bool pt)
    {
        static const struct
        {
            const char *sdl, *en, *pt;
        } kLabels[] = {
            {"a", "South (A / Cross)", "Sul (A / Xis)"},
            {"b", "East (B / Circle)", "Leste (B / Círculo)"},
            {"x", "West (X / Square)", "Oeste (X / Quadrado)"},
            {"y", "North (Y / Triangle)", "Norte (Y / Triângulo)"},
            {"dpup", "D-pad Up", "Direcional cima"},
            {"dpdown", "D-pad Down", "Direcional baixo"},
            {"dpleft", "D-pad Left", "Direcional esquerda"},
            {"dpright", "D-pad Right", "Direcional direita"},
            {"leftshoulder", "LB / L1", "LB / L1"},
            {"rightshoulder", "RB / R1", "RB / R1"},
            {"lefttrigger", "LT / L2", "LT / L2"},
            {"righttrigger", "RT / R2", "RT / R2"},
            {"leftstick", "Left stick click", "Clique analógico esq."},
            {"rightstick", "Right stick click", "Clique analógico dir."},
            {"back", "Back / Select", "Back / Select"},
            {"start", "Start", "Start"},
            {"misc1", "Misc", "Extra"},
            {"touchpad", "Touchpad", "Touchpad"},
            {"paddle1", "Paddle 1", "Paddle 1"},
            {"paddle2", "Paddle 2", "Paddle 2"},
            {"paddle3", "Paddle 3", "Paddle 3"},
            {"paddle4", "Paddle 4", "Paddle 4"},
        };
        if (name.empty())
            return "-";
        for (const auto &l : kLabels)
            if (name == l.sdl)
                return pt ? l.pt : l.en;
        return name;
    }

    std::string padSourceFromEvent(const SDL_Event &e)
    {
        if (e.type == SDL_EVENT_GAMEPAD_BUTTON_DOWN && e.gbutton.button != SDL_GAMEPAD_BUTTON_GUIDE)
        {
            const char *n = SDL_GetGamepadStringForButton(static_cast<SDL_GamepadButton>(e.gbutton.button));
            return n ? n : "";
        }
        if (e.type == SDL_EVENT_GAMEPAD_AXIS_MOTION && e.gaxis.value > 16384 &&
            (e.gaxis.axis == SDL_GAMEPAD_AXIS_LEFT_TRIGGER || e.gaxis.axis == SDL_GAMEPAD_AXIS_RIGHT_TRIGGER))
            return SDL_GetGamepadStringForAxis(static_cast<SDL_GamepadAxis>(e.gaxis.axis));
        return "";
    }

    bool rumbleEnabled() { return g_rumbleOn.load(std::memory_order_relaxed); }

    void setRumbleEnabled(bool on)
    {
        g_rumbleOn.store(on, std::memory_order_relaxed);
        ps2cfg::setBool("input.rumble", on);
        ps2cfg::save();
    }

    int pressureRampMs() { return g_rampMs.load(std::memory_order_relaxed); }

    void setPressureRampMs(int ms)
    {
        const int clamped = std::clamp(ms, 0, 2000);
        g_rampMs.store(clamped, std::memory_order_relaxed);
        ps2cfg::setInt("input.pressure_ramp_ms", clamped);
        ps2cfg::save();
    }

    MouseState mouseState()
    {
        std::lock_guard<std::mutex> lock(g_mouseMutex);
        return g_mouseState;
    }

    MouseState consumeMouseInput()
    {
        std::lock_guard<std::mutex> lock(g_mouseMutex);
        MouseState out = g_eeMouseState;
        g_eeMouseState.dx = 0.0f;
        g_eeMouseState.dy = 0.0f;
        g_eeMouseState.wheelY = 0.0f;
        g_eeMouseState.moved = false;
        g_eeMouseState.leftPressed = false;
        g_eeMouseState.leftReleased = false;
        g_eeMouseState.rightPressed = false;
        g_eeMouseState.rightReleased = false;
        g_eeMouseState.middlePressed = false;
        g_eeMouseState.middleReleased = false;
        g_eeMouseState.x1Pressed = false;
        g_eeMouseState.x1Released = false;
        g_eeMouseState.x2Pressed = false;
        g_eeMouseState.x2Released = false;
        return out;
    }

    void consumeKeySnapshot(bool outDown[SDL_SCANCODE_COUNT], bool outPressed[SDL_SCANCODE_COUNT])
    {
        std::lock_guard<std::mutex> lock(g_eeKeyMutex);
        if (outDown)
            std::copy(std::begin(g_eeKeyDown), std::end(g_eeKeyDown), outDown);
        if (outPressed)
            std::copy(std::begin(g_eeKeyPressed), std::end(g_eeKeyPressed), outPressed);
        std::fill(std::begin(g_eeKeyPressed), std::end(g_eeKeyPressed), false);
    }

    void setGameOwnsKeyboard(bool on)
    {
        g_gameOwnsKeyboard.store(on, std::memory_order_relaxed);
    }

    bool gameOwnsKeyboard()
    {
        return g_gameOwnsKeyboard.load(std::memory_order_relaxed);
    }

    void setCaptureMode(bool active, bool gamepadOnly)
    {
        std::lock_guard<std::mutex> lock(g_captureMutex);
        g_captureGamepadOnly = gamepadOnly;
        if (active)
            g_hasCaptured = false;
        g_captureActive.store(active, std::memory_order_release);
    }

    bool isCaptureActive()
    {
        return g_captureActive.load(std::memory_order_acquire);
    }

    bool pollCapturedInput(CapturedInput &out)
    {
        std::lock_guard<std::mutex> lock(g_captureMutex);
        if (!g_hasCaptured)
            return false;
        out = g_captured;
        g_hasCaptured = false;
        return true;
    }

    bool handleCaptureEvent(const SDL_Event &e)
    {
        if (!g_captureActive.load(std::memory_order_acquire))
            return false;
        std::lock_guard<std::mutex> lock(g_captureMutex);
        if (!g_captureActive.load(std::memory_order_relaxed))
            return false;
        auto finish = [&](CapturedInput cap) {
            g_captured = std::move(cap);
            g_hasCaptured = true;
            g_captureActive.store(false, std::memory_order_release);
        };
        if (e.type == SDL_EVENT_KEY_DOWN)
        {
            if (e.key.repeat)
                return true;
            g_suppressKeyUntilUp = e.key.scancode;
            if (e.key.scancode == SDL_SCANCODE_ESCAPE)
            {
                finish(CapturedInput{CapturedKind::Cancelled});
                return true;
            }
            if (e.key.scancode == SDL_SCANCODE_DELETE || e.key.scancode == SDL_SCANCODE_BACKSPACE)
            {
                finish(CapturedInput{CapturedKind::Cleared});
                return true;
            }
            if (!g_captureGamepadOnly)
            {
                CapturedInput cap;
                cap.kind = CapturedKind::Key;
                cap.scancode = e.key.scancode;
                finish(std::move(cap));
            }
            return true;
        }
        if (e.type == SDL_EVENT_MOUSE_BUTTON_DOWN)
        {
            g_suppressMouseBtnUntilUp = e.button.button;
            if (!g_captureGamepadOnly)
            {
                CapturedInput cap;
                cap.kind = CapturedKind::MouseButton;
                cap.mouseButton = e.button.button;
                finish(std::move(cap));
            }
            else
            {
                finish(CapturedInput{CapturedKind::Cancelled});
            }
            return true;
        }
        if (e.type == SDL_EVENT_GAMEPAD_BUTTON_DOWN || e.type == SDL_EVENT_GAMEPAD_AXIS_MOTION)
        {
            if (e.type == SDL_EVENT_GAMEPAD_BUTTON_DOWN && e.gbutton.button == SDL_GAMEPAD_BUTTON_GUIDE)
            {
                finish(CapturedInput{CapturedKind::Cancelled});
                return true;
            }
            if (g_captureGamepadOnly)
            {
                const std::string src = padSourceFromEvent(e);
                if (!src.empty())
                {
                    CapturedInput cap;
                    cap.kind = CapturedKind::Gamepad;
                    cap.padName = src;
                    finish(std::move(cap));
                }
            }
            else if (e.type == SDL_EVENT_GAMEPAD_BUTTON_DOWN)
            {
                finish(CapturedInput{CapturedKind::Cancelled});
            }
            return true;
        }
        return e.type == SDL_EVENT_KEY_UP || e.type == SDL_EVENT_MOUSE_BUTTON_UP ||
               e.type == SDL_EVENT_GAMEPAD_BUTTON_UP || e.type == SDL_EVENT_MOUSE_WHEEL ||
               e.type == SDL_EVENT_TEXT_INPUT;
    }

    InputDeviceKind lastActiveDevice()
    {
        return static_cast<InputDeviceKind>(g_lastDevice.load(std::memory_order_acquire));
    }

    GamepadTypeFamily activeGamepadFamily()
    {
        return static_cast<GamepadTypeFamily>(g_padFamily.load(std::memory_order_acquire));
    }

    bool hasConnectedGamepad()
    {
        return g_padConnected.load(std::memory_order_acquire);
    }

    GamepadTypeFamily classifyGamepadType(SDL_GamepadType type)
    {
        switch (type)
        {
        case SDL_GAMEPAD_TYPE_PS3:
        case SDL_GAMEPAD_TYPE_PS4:
        case SDL_GAMEPAD_TYPE_PS5:
            return GamepadTypeFamily::PlayStation;
        case SDL_GAMEPAD_TYPE_NINTENDO_SWITCH_PRO:
        case SDL_GAMEPAD_TYPE_NINTENDO_SWITCH_JOYCON_LEFT:
        case SDL_GAMEPAD_TYPE_NINTENDO_SWITCH_JOYCON_RIGHT:
        case SDL_GAMEPAD_TYPE_NINTENDO_SWITCH_JOYCON_PAIR:
            return GamepadTypeFamily::Nintendo;
        case SDL_GAMEPAD_TYPE_XBOX360:
        case SDL_GAMEPAD_TYPE_XBOXONE:
        case SDL_GAMEPAD_TYPE_STANDARD:
            return GamepadTypeFamily::Xbox;
        case SDL_GAMEPAD_TYPE_UNKNOWN:
        default:
            return GamepadTypeFamily::Unknown;
        }
    }

    PromptDevice resolvePromptDevice(int promptModeChoice,
                                     InputDeviceKind lastDevice,
                                     GamepadTypeFamily padFamily,
                                     bool padConnected)
    {
        switch (promptModeChoice)
        {
        case 1:
            return PromptDevice::Xbox;
        case 2:
            return PromptDevice::PlayStation;
        case 3:
            return PromptDevice::Nintendo;
        case 4:
            return PromptDevice::Keyboard;
        case 0:
        default:
            break;
        }
        if (lastDevice == InputDeviceKind::KeyboardMouse || !padConnected)
            return PromptDevice::Keyboard;
        switch (padFamily)
        {
        case GamepadTypeFamily::PlayStation:
            return PromptDevice::PlayStation;
        case GamepadTypeFamily::Nintendo:
            return PromptDevice::Nintendo;
        case GamepadTypeFamily::Xbox:
        case GamepadTypeFamily::Unknown:
        default:
            return PromptDevice::Xbox;
        }
    }

    PromptDevice resolvedPromptDevice(int promptModeChoice)
    {
        return resolvePromptDevice(promptModeChoice,
                                   lastActiveDevice(),
                                   activeGamepadFamily(),
                                   hasConnectedGamepad());
    }

    void injectInputStateForTest(InputDeviceKind lastDevice,
                                 GamepadTypeFamily padFamily,
                                 bool padConnected,
                                 const MouseState *mouse)
    {
        g_lastDevice.store(static_cast<uint8_t>(lastDevice), std::memory_order_release);
        g_padFamily.store(static_cast<uint8_t>(padFamily), std::memory_order_release);
        g_padConnected.store(padConnected, std::memory_order_release);
        if (mouse)
        {
            std::lock_guard<std::mutex> lock(g_mouseMutex);
            g_mouseState = *mouse;
            g_eeMouseState = *mouse;
        }
    }
}

namespace ps2host
{
    PadInput padInput(int port)
    {
        if (port < 0 || port >= ps2input::kPorts)
            return PadInput{};
        std::lock_guard<std::mutex> lock(g_publishMutex);
        return g_published[port];
    }

    void setRumble(int port, uint8_t small, uint8_t large)
    {
        if (port >= 0 && port < ps2input::kPorts)
            g_rumbleWanted[port].store(static_cast<uint16_t>((small ? 1u << 8 : 0u) | large), std::memory_order_relaxed);
    }
}
