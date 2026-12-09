#pragma once

#include "ps2_input.h"

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

struct SDL_Window;
union SDL_Event;
struct ImDrawList;
struct ImDrawData;

namespace Rml
{
    class RenderInterface;
    class FileInterface;
} // namespace Rml

namespace ps2gameui
{
    // ---- Shared RmlUi / ImGui host bridge (shared by ps2_menu and ps2_game_ui) ----

    bool acquireRmlHost();
    void releaseRmlHost();
    void setRenderTargetDrawList(ImDrawList *dl, float width, float height);
    void collectTextures();
    void prepareShutdownTextures();
    void freeTextures();
    Rml::RenderInterface *sharedRenderInterface();
    Rml::FileInterface *sharedFileInterface();

    // Virtual read-only memory files ("mem://name.svg", "mem://icon.png", etc.) for RmlUi SVG / images.
    void registerVirtualFile(const std::string &virtualPath, std::string bytes);
    bool hasVirtualFile(const std::string &virtualPath);
    bool readVirtualFile(const std::string &virtualPath, std::string &outBytes);
    void unregisterVirtualFile(const std::string &virtualPath);
    void clearVirtualFiles();

    // Thread-safe cached UI language query (resolves "ui.language" / SDL locale).
    bool isPtLanguage();
    void invalidateLanguageCache();

    // Pointer (Mouse) vs Gamepad/Keyboard input mode tracking (hides row daggers when Mouse dagger cursor is active).
    bool isPointerInputMode();
    void setPointerInputMode(bool pointerMode);

    // Ensures embedded Gothic calligraphy font (UnifrakturMaguntia -> "ShGothic") and custom Gothic Dagger SDL cursor are loaded.
    void ensureGothicAssetsReady();

    // Resolves PlayStation / Xbox Gothic 1913 button icon virtual path ("mem://sh_btn_...png"), or empty if unavailable.
    std::string buttonIconPath(int actionType, ps2input::PromptDevice device);

    // ---- Text sanitization + Shadow Hearts control tag conversion -> safe RML ----

    struct ShFormattedText
    {
        std::string rml;
        std::string plain;
        size_t visibleUnits = 0;
        int waitTagCount = 0;
        bool hasLineBreak = false;
    };

    // Safely escapes XML/RML special characters, preserves valid UTF-8 (including PT-BR accents),
    // decodes common Shift-JIS fullwidth/punctuation when input is non-UTF-8, converts Shadow Hearts
    // formatting codes ($, %#, %!, %p0..9, %l, %w, %t<n>, %C, %s, %d, %N<id>, %b<n>, @0/@2/@3), and
    // closes every opened <span> cleanly (also respecting maxPlainChars typewriter limit).
    ShFormattedText formatShTextToRml(std::string_view raw,
                                      ps2input::PromptDevice promptDevice = ps2input::PromptDevice::Xbox,
                                      const uint8_t *buttonMap0x100030 = nullptr,
                                      size_t maxPlainChars = std::string::npos);

    // ---- Dynamic input prompt glyph resolver (0x100030[0..3] + cases 4..14) ----

    struct PromptGlyph
    {
        std::string keyId;
        std::string label;
        std::string shortLabel;
        std::string colorHex;
        std::string svgMarkup; // inline <svg ...>...</svg> rendered by RmlUi SVG plugin
    };

    // actionType mirrors SH GetKeyIconTexPos(type):
    // 0=static blank/neutral (no 0x100030 lookup),
    // 1=0x0D (Confirm / KeyWait 0x2000), 2=0x0E (Cancel), 3=0x0C (Triangle), 4=0x0F (Square) via 0x100030[0..3],
    // 5=L1, 6=L2, 7=L-Stick, 8=R1, 9=R2, 10=R-Stick, 11=Select, 12=Start, 13=D-pad, 14=Left/Right.
    PromptGlyph resolvePromptGlyph(int actionType,
                                   ps2input::PromptDevice device,
                                   const uint8_t *buttonMap0x100030 = nullptr,
                                   bool highContrast = false,
                                   bool colorblindSymbols = false);

    // ---- Spatial & explicit-neighbor focus graph (independent from ImGui nav) ----

    enum class FocusDir : uint8_t
    {
        Up = 0,
        Down = 1,
        Left = 2,
        Right = 3,
    };

    struct FocusNode
    {
        std::string id;
        float x = 0.0f;
        float y = 0.0f;
        float w = 0.0f;
        float h = 0.0f;
        bool enabled = true;
        bool destructive = false;
        float holdDurationSec = 0.65f;
        std::array<std::string, 4> neighbors{}; // Up, Down, Left, Right explicit IDs (optional)
    };

    struct FocusActionState
    {
        bool triggered = false;
        bool holding = false;
        float holdProgress = 0.0f;
        std::string nodeId;
    };

    class FocusGraph
    {
    public:
        void setScreen(const std::string &screenId,
                       std::vector<FocusNode> nodes,
                       const std::string &defaultId = {});
        void clearRememberedFocus(const std::string &screenId);
        void resetAll();

        bool setFocusedId(const std::string &id);
        bool updateNodeRect(const std::string &id, float x, float y, float w, float h, bool enabled);
        const std::string &focusedId() const { return m_focusedId; }
        const std::string &activeScreen() const { return m_screenId; }
        const FocusNode *focusedNode() const;

        bool move(FocusDir dir);
        bool handlePointerMove(float x, float y);
        FocusActionState updateConfirm(bool heldNow, bool justPressed, float dtSec);
        float holdProgress() const;

    private:
        const FocusNode *findNode(const std::string &id) const;
        int findNodeIndex(const std::string &id) const;

        std::string m_screenId;
        std::string m_focusedId;
        std::vector<FocusNode> m_nodes;
        std::vector<std::pair<std::string, std::string>> m_rememberedByScreen;
        float m_holdAccumSec = 0.0f;
        bool m_holdConsumed = false;
    };

    // ---- Game HUD snapshot & RmlUi overlay lifecycle (independent from pause menu g_open) ----

    struct DialogPortraitHud
    {
        bool visible = false;
        uint32_t portraitId = 0;
        std::string virtualPath; // e.g. "mem://sh_face_0_abc123.tga"
        int width = 0;
        int height = 0;
        bool rightSide = false;
    };

    struct PartyMemberHud
    {
        bool active = false;
        bool isActiveActor = false;
        std::string name;
        int hp = 0;
        int maxHp = 0;
        int mp = 0;
        int maxMp = 0;
        int sp = 0;
        int maxSp = 0;
        int level = 0;
        DialogPortraitHud portrait;
        uint16_t statusMask = 0;
        std::string subtitle;
    };

    struct CommandMenuItemHud
    {
        std::string label;
        std::string note;
        bool selected = false;
        bool enabled = true;
    };

    struct RingZoneHud
    {
        float startDeg = 0.0f;
        float sweepDeg = 0.0f;
        bool isStrike = false;
    };

    struct JudgmentRingHud
    {
        bool active = false;
        bool rotating = false;
        float pointerDeg = 0.0f;
        float sweepTrailDeg = 28.0f;
        int lap = 0;
        bool hitFlash = false;
        bool missFlash = false;
        std::vector<RingZoneHud> zones;
    };

    struct PromptEntryHud
    {
        int actionType = 1;
        std::string actionLabel;
    };

    struct FieldHud
    {
        bool maliceVisible = false;
        uint8_t maliceR = 0;
        uint8_t maliceG = 0;
        uint8_t maliceB = 0;
        uint8_t maliceA = 0;

        bool alarmVisible = false;
        int alarmPhase = 0;
        float alarmAlpha = 0.0f;
        uint8_t alarmR = 225;
        uint8_t alarmG = 0;
        uint8_t alarmB = 0;

        bool markVisible = false;
        float markX = 0.0f;
        float markY = 0.0f;
        int markState = 0;

        bool timerVisible = false;
        std::string timerText;
        int timerSec = 0;
    };

    struct TitleHud
    {
        bool active = false;
        bool pressStart = false;
        bool menuOpen = false;
        int cursor = 0; // 0=New Game, 1=Continue, 2=Option
        bool hasSave = false;
    };

    struct BattleEndMemberHud
    {
        bool active = false;
        std::string name;
        int level = 0;
        bool levelUp = false;
        uint32_t expCur = 0;
        uint32_t expMax = 1;
        uint32_t expTotal = 0;
        uint32_t expNext = 0;
    };

    struct BattleEndHud
    {
        bool active = false;
        uint32_t expGained = 0;
        uint32_t cashGained = 0;
        uint32_t totalCash = 0;
        int soulElement = -1; // 0..5
        uint16_t soulPts = 0;
        std::vector<std::string> drops;
        std::vector<BattleEndMemberHud> members;
    };

    struct GenericWindowItemHud
    {
        std::string text;
        float x = 0.0f;
        float y = 0.0f;
        bool selected = false;
        bool disabled = false;
        bool selectable = false;
        bool isNumber = false;
        uint32_t rgba = 0xFFE6E6E6u;
        int alignX = 0;
        int alignY = 0;
        int gridCol = 0;
        int gridRow = 0;
    };

    struct GenericWindowHud
    {
        uint32_t winAddr = 0;
        float x = 0.0f;
        float y = 0.0f;
        float w = 0.0f;
        float h = 0.0f;
        int type = -4;
        bool active = false;
        bool hasCursor = false;
        int cursorIdx = -1;
        float scrollX = 0.0f;
        float scrollY = 0.0f;
        std::vector<GenericWindowItemHud> items;
    };

    enum class SubmenuKind : uint8_t
    {
        None = 0,
        Status,
        Item,
        Equipment,
        SpSkill,
        KeyItem,
        Formation,
        Help,
        SaveLoad,
        Library,
        Score,
    };

    struct SubmenuKeyValHud
    {
        std::string label;
        std::string value;
        std::string badge;
        int delta = 0; // <0 down, 0 neutral, >0 up
    };

    struct SubmenuEntryHud
    {
        std::string label;
        std::string sublabel;
        std::string qty;
        std::string cost;
        std::string desc;
        std::string badge;
        std::string hitId;
        bool selected = false;
        bool enabled = true;
        uint32_t rgba = 0xFFE6DCC8u;
    };

    struct SubmenuPartyTabHud
    {
        int charId = -1;
        std::string name;
        bool active = false;
        int hp = 0;
        int maxHp = 0;
        int mp = 0;
        int maxMp = 0;
        int sp = 0;
        int maxSp = 0;
        int level = 0;
        bool frontRow = true;
        bool selected = false;
        bool picked = false;
        std::string hitId;
        std::string portraitPath;
    };

    struct SubmenuModalHud
    {
        bool active = false;
        std::string prompt;
        std::vector<SubmenuEntryHud> options;
    };

    struct StatusViewHud
    {
        int charId = 0;
        std::string name;
        std::string element;
        int elementId = -1;
        int level = 0;
        int hp = 0;
        int maxHp = 0;
        int mp = 0;
        int maxMp = 0;
        int sp = 0;
        int maxSp = 0;
        uint32_t exp = 0;
        uint32_t nextExp = 0;
        std::vector<SubmenuKeyValHud> stats;
        std::vector<SubmenuKeyValHud> resists;
        std::vector<SubmenuKeyValHud> equipLines;
        std::vector<SubmenuPartyTabHud> partyTabs;
        std::string actionLabel;
        std::string rotationLabel;
        std::string footerDesc;
        bool has3dModelHint = false;
    };

    struct ListDetailViewHud
    {
        std::string title;
        std::vector<SubmenuEntryHud> tabs;
        std::vector<SubmenuEntryHud> categories;
        std::vector<SubmenuEntryHud> items;
        std::string detailTitle;
        std::string detailBody;
        std::vector<SubmenuKeyValHud> detailStats;
        int detailCharId = -1;
        std::vector<SubmenuPartyTabHud> targets;
        bool targetActive = false;
        std::string footerDesc;
        SubmenuModalHud modal;
    };

    struct EquipmentViewHud
    {
        int charId = 0;
        std::string name;
        std::vector<SubmenuPartyTabHud> partyTabs;
        std::vector<SubmenuEntryHud> actions;
        std::vector<SubmenuEntryHud> slots;
        std::vector<SubmenuEntryHud> candidates;
        std::vector<SubmenuKeyValHud> statDiffs;
        std::string footerDesc;
        bool candidatesActive = false;
    };

    struct FormationViewHud
    {
        std::vector<SubmenuPartyTabHud> members;
        std::string footerDesc;
        int swapSourceIdx = -1;
    };

    struct SaveSlotHud
    {
        int index = 0;
        bool empty = true;
        std::string location;
        std::string playTime;
        std::string cash;
        std::string areaTag;
        std::vector<int> partyCharIds;
        bool selected = false;
        bool enabled = true;
        std::string hitId;
    };

    struct SaveLoadViewHud
    {
        bool isSave = false;
        std::string title;
        std::string headerNote;
        std::vector<SaveSlotHud> slots;
        SubmenuModalHud modal;
    };

    struct DialogChoiceHud
    {
        std::string label;
        bool selected = false;
        bool enabled = true;
    };

    struct HudSnapshot
    {
        bool visible = false;
        bool inBattle = false;
        bool dialogActive = false;
        bool keyWaitActive = false;
        int keyWaitActionType = 2;
        bool dialogIsInfo = false;
        uint64_t sourceRevision = 0;
        std::string modeBadge;
        std::string speaker;
        bool speakerDanger = false;
        std::string dialogText;
        DialogPortraitHud dialogPortrait;
        std::vector<DialogChoiceHud> dialogChoices;
        int selectedChoiceIndex = -1;
        std::vector<PartyMemberHud> party;
        bool hasButtonMap = false;
        std::array<uint8_t, 4> buttonMap{0x0Du, 0x0Eu, 0x0Cu, 0x0Fu};
        std::vector<PromptEntryHud> prompts;
        std::string focusHint;
        float holdProgress = 0.0f;

        // Main Command Menu (Menu Principal)
        bool commandMenuActive = false;
        uint64_t commandMenuOpenSeq = 0;
        float commandMenuTearProgress = -1.0f;
        std::string commandMenuTitle;
        int commandMenuPage = 0;
        int commandMenuTotalPages = 1;
        int commandMenuCursor = 0;
        std::vector<CommandMenuItemHud> commandMenuItems;
        std::string commandMenuNote;
        int64_t money = -1;
        std::string playTimeText;

        // Battle Command / Banner / Hint / Judgment Ring / Submenu / Search / Post-Battle (Batalha)
        bool battleMenuOpen = false;
        bool battleMenuDimmed = false;
        bool battleSubmenuOpen = false;
        std::vector<CommandMenuItemHud> battleCommands;
        std::vector<CommandMenuItemHud> battleSubmenuItems;
        int battleSubmenuCursor = -1;
        std::string battleSearchText;
        std::string battleBanner;
        std::string battleHint;
        JudgmentRingHud judgmentRing;
        BattleEndHud battleEnd;

        // Field HUD (Malice, MAlarm, CMark, ScriptTimer) & Title screen
        FieldHud field;
        TitleHud title;

        // Generic migrated submenus (fallback when no dedicated custom view is active)
        std::vector<GenericWindowHud> genericWindows;
        std::string submenuHeader;

        // Data-driven custom RDRAM submenu views (Gothic 1913 widescreen layouts)
        SubmenuKind activeSubmenu = SubmenuKind::None;
        StatusViewHud statusView;
        ListDetailViewHud listDetailView;
        EquipmentViewHud equipmentView;
        FormationViewHud formationView;
        SaveLoadViewHud saveLoadView;
    };

    struct HudHitRect
    {
        std::string id;
        float x = 0.0f;
        float y = 0.0f;
        float w = 0.0f;
        float h = 0.0f;
    };

    // Returns rendered dialogue choice & keywait boxes in dp coordinates (same space as pointer events).
    std::vector<HudHitRect> queryDialogHitRects();

    struct HudInputEvent
    {
        float pointerX = 0.0f;
        float pointerY = 0.0f;
        bool hasPointer = false;
        int moveDir = -1; // -1 none, or 0..3 matching FocusDir
        bool confirmHeld = false;
        bool confirmJustPressed = false;
        bool cancelJustPressed = false;
        bool isPointerClick = false;
        float wheelDelta = 0.0f;
        float dtSec = 1.0f / 60.0f;
    };
    using HudInputCallback = void (*)(const HudInputEvent &ev, void *userData);

    void init(SDL_Window *window);
    void shutdown();
    void setHudSnapshot(const HudSnapshot &snapshot);
    void clearHudSnapshot();
    void setHudInputCallback(HudInputCallback cb, void *userData = nullptr);

    // Converts SDL logical window coordinates to RmlUi dp coordinates using actual drawable size.
    void pointerWindowToDp(float winX,
                           float winY,
                           int winW,
                           int winH,
                           int fbW,
                           int fbH,
                           float &outDpX,
                           float &outDpY);

    // Unified HUD input routing: tracks mouse/keyboard/pad focus cleanly, returning false in Phase 1
    // so gameplay inputs still reach the PS2 title unobstructed.
    bool handleEvent(const SDL_Event &e);

    // Builds HUD RmlUi ImDrawData when ps2post::isNovaUiActive() is true and HUD wants drawing.
    // Returns false (zero GPU work) when UI Original is selected.
    bool shouldRender();
    void renderFrame(float width,
                     float height,
                     float vpX = 0.0f,
                     float vpY = 0.0f,
                     float vpW = 0.0f,
                     float vpH = 0.0f);
    ImDrawData *drawData();

    // Custom Vulkan dynamic radial shader hook for Judgment Ring (registered by VkPresenter).
    struct JudgmentRingShaderParams
    {
        float cx = 0.0f;
        float cy = 0.0f;
        float radius = 0.0f;
        float pitchDeg = 46.0f;
        float rotRad = -8.0f * (3.14159265f / 180.0f);
        float pointerDeg = 0.0f;
        float trailDeg = 28.0f;
        float timeSec = 0.0f;
        uint32_t flags = 0u; // bit0=rotating, bit1=hitFlash, bit2=missFlash, bit3=colorblind, bit4=highContrast
        uint32_t numZones = 0u;
        std::array<uint32_t, 10> packedZones{};
        uint64_t dialTexId = 0u;
        uint64_t hubTexId = 0u;
    };
    using JudgmentRingShaderDrawFn = void (*)(const JudgmentRingShaderParams &params,
                                              const float clipRect[4],
                                              float displayW,
                                              float displayH,
                                              void *userData);
    void setJudgmentRingShaderDrawFn(JudgmentRingShaderDrawFn fn, void *userData = nullptr);

    // Testability helper: render an arbitrary snapshot directly into a standalone ImDrawData without an SDL window.
    bool renderSnapshotForTest(const HudSnapshot &snapshot,
                               float width,
                               float height,
                               size_t *outVtxCount = nullptr,
                               size_t *outCmdCount = nullptr,
                               float vpX = 0.0f,
                               float vpY = 0.0f,
                               float vpW = 0.0f,
                               float vpH = 0.0f);
} // namespace ps2gameui
