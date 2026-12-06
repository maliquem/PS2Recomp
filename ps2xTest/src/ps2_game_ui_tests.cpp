#include "MiniTest.h"
#include "host/ps2_game_ui.h"
#include "host/ps2_input.h"
#include "ps2_postprocess.h"

#include <RmlUi/Core.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace
{
    // Minimal 1x1 solid RGBA uncompressed 32-bit TGA (no external test asset needed).
    std::string makeSolid1x1Tga(uint8_t r, uint8_t g, uint8_t b, uint8_t a)
    {
        std::string bytes(18u + 4u, '\0');
        bytes[2] = 2;   // uncompressed true-color image
        bytes[12] = 1;  // width = 1
        bytes[14] = 1;  // height = 1
        bytes[16] = 32; // 32 bpp BGRA
        bytes[17] = 8;  // 8-bit alpha
        bytes[18] = static_cast<char>(b);
        bytes[19] = static_cast<char>(g);
        bytes[20] = static_cast<char>(r);
        bytes[21] = static_cast<char>(a);
        return bytes;
    }
} // namespace

void register_ps2_game_ui_tests()
{
    MiniTest::Case("ps2_game_ui", [](TestCase &t) {
        t.Run("focus graph explicit neighbors, skip disabled, remember per screen", [](TestCase &c) {
            ps2gameui::FocusGraph fg;
            std::vector<ps2gameui::FocusNode> scrA = {
                {"attack", 10, 10, 100, 30, true, false, 0.0f, {"", "disabled_mid", "", "guard"}},
                {"disabled_mid", 10, 50, 100, 30, false, false, 0.0f, {"attack", "item", "", ""}},
                {"item", 10, 90, 100, 30, true, false, 0.0f, {"disabled_mid", "", "", "escape"}},
                {"guard", 130, 10, 100, 30, true, false, 0.0f, {"", "escape", "attack", ""}},
                {"escape", 130, 90, 100, 30, true, true, 0.50f, {"guard", "", "item", ""}},
            };
            fg.setScreen("battle", scrA, "attack");
            c.Equals(fg.focusedId(), std::string("attack"), "default focus set");

            c.IsTrue(fg.move(ps2gameui::FocusDir::Down), "move down skips disabled node");
            c.Equals(fg.focusedId(), std::string("item"), "landed on enabled neighbor beyond disabled");

            c.IsTrue(fg.move(ps2gameui::FocusDir::Right), "move right hits escape");
            c.Equals(fg.focusedId(), std::string("escape"), "focused escape");

            // Switch to dialog screen and return to verify remembered focus per screen.
            fg.setScreen("dialog", {{"next", 20, 20, 120, 30, true, false, 0.0f, {}}}, "next");
            c.Equals(fg.focusedId(), std::string("next"), "dialog screen focused");

            fg.setScreen("battle", scrA, "attack");
            c.Equals(fg.focusedId(), std::string("escape"), "remembered last battle focus");

            // Mouse hover onto guard updates focus cleanly; hovering disabled does not.
            c.IsFalse(fg.handlePointerMove(20.0f, 60.0f), "pointer over disabled ignored");
            c.IsTrue(fg.handlePointerMove(150.0f, 20.0f), "pointer over guard selects it");
            c.Equals(fg.focusedId(), std::string("guard"), "focused via pointer");
        });

        t.Run("focus graph destructive hold-to-confirm requires hold duration", [](TestCase &c) {
            ps2gameui::FocusGraph fg;
            fg.setScreen("menu",
                         {
                             {"normal", 0, 0, 50, 20, true, false, 0.0f, {"", "delete_save", "", ""}},
                             {"delete_save", 0, 30, 50, 20, true, true, 0.50f, {"normal", "", "", ""}},
                         },
                         "normal");
            auto st = fg.updateConfirm(true, true, 0.016f);
            c.IsTrue(st.triggered, "non-destructive item triggers on press");

            c.IsTrue(fg.move(ps2gameui::FocusDir::Down), "move to destructive node");
            st = fg.updateConfirm(true, true, 0.20f);
            c.IsFalse(st.triggered, "destructive does not fire on initial press");
            c.IsTrue(st.holding && st.holdProgress > 0.3f && st.holdProgress < 0.6f, "progress advances");

            st = fg.updateConfirm(false, false, 0.016f);
            c.IsFalse(st.holding, "releasing resets hold");
            c.Equals(st.holdProgress, 0.0f, "progress cleared on release");

            st = fg.updateConfirm(true, true, 0.30f);
            c.IsFalse(st.triggered, "still holding below 0.5s");
            st = fg.updateConfirm(true, false, 0.25f);
            c.IsTrue(st.triggered, "destructive fires once hold duration completes");
            st = fg.updateConfirm(true, false, 0.25f);
            c.IsFalse(st.triggered, "consumed hold does not re-fire before release");
        });

        t.Run("SH text parser preserves PT-BR accents, balances tags and escapes XML", [](TestCase &c) {
            const std::string sample =
                "Olá %p2Yuri%#, atenção às <sombras> & \"vozes\"!$Pressione %b1%l%w @0 e %p3coração: àáâãçéêíóôõú ÀÁÂÃÇÉÊÍÓÔÕÚ";
            const auto fmt = ps2gameui::formatShTextToRml(sample, ps2input::PromptDevice::Xbox, nullptr);

            c.IsTrue(fmt.hasLineBreak, "$ converted to line break");
            c.Equals(fmt.waitTagCount, 2, "%l and %w counted");
            c.IsTrue(fmt.rml.find("<br/>") != std::string::npos, "contains <br/>");
            c.IsTrue(fmt.rml.find("&lt;sombras&gt; &amp; &quot;vozes&quot;") != std::string::npos, "XML chars escaped");
            c.IsTrue(fmt.rml.find("<span class=\"sh-pal-2\">Yuri</span>") != std::string::npos, "palette closed cleanly");
            c.IsTrue(fmt.rml.find("<span class=\"sh-pal-3\">coração: àáâãçéêíóôõú ÀÁÂÃÇÉÊÍÓÔÕÚ</span>") != std::string::npos,
                     "all PT-BR accents preserved and dangling span closed");
            c.IsTrue(fmt.rml.find("@0") == std::string::npos, "@0 control marker stripped");
            c.IsTrue(fmt.rml.find("[A]") != std::string::npos, "%b1 expanded to Xbox Confirm A");

            // %t0%p1 speaker tag must strip trailing index digits instead of leaving "0 Rude Hero".
            const auto spkFmt = ps2gameui::formatShTextToRml("%t0%p1 Rude Hero", ps2input::PromptDevice::PlayStation, nullptr);
            c.Equals(spkFmt.plain, std::string(" Rude Hero"), "%t0 strips trailing digit cleanly");

            // Typewriter maxPlainChars truncation closes opened <span> tags safely.
            const auto twFmt = ps2gameui::formatShTextToRml("%p2Sombras%#", ps2input::PromptDevice::Xbox, nullptr, 3u);
            c.Equals(twFmt.plain, std::string("Som"), "typewriter caps visible characters");
            c.Equals(twFmt.rml, std::string("<span class=\"sh-pal-2\">Som</span>"), "typewriter closes span cleanly");

            // Verify non-UTF-8 Shift-JIS punctuation fallback does not emit invalid UTF-8.
            const std::string sjisSample = "\x81\x75" "Shadow" "\x81\x76" "\x82\x4F\x81\x48";
            const auto sjisFmt = ps2gameui::formatShTextToRml(sjisSample, ps2input::PromptDevice::PlayStation, nullptr);
            c.IsTrue(sjisFmt.plain.find("Shadow") != std::string::npos, "Shift-JIS sample contains ASCII");
            c.IsTrue(sjisFmt.plain.find("0?") != std::string::npos, "Shift-JIS fullwidth digit and question mark decoded");
        });

        t.Run("dynamic prompts 0x100030 and SDL gamepad classification", [](TestCase &c) {
            c.Equals(ps2input::classifyGamepadType(SDL_GAMEPAD_TYPE_PS5), ps2input::GamepadTypeFamily::PlayStation, "PS5 -> PS");
            c.Equals(ps2input::classifyGamepadType(SDL_GAMEPAD_TYPE_XBOXONE), ps2input::GamepadTypeFamily::Xbox, "XboxOne -> Xbox");
            c.Equals(ps2input::classifyGamepadType(SDL_GAMEPAD_TYPE_NINTENDO_SWITCH_PRO),
                     ps2input::GamepadTypeFamily::Nintendo, "Switch -> Nintendo");

            c.Equals(ps2input::resolvePromptDevice(0, ps2input::InputDeviceKind::KeyboardMouse,
                                                   ps2input::GamepadTypeFamily::PlayStation, true),
                     ps2input::PromptDevice::Keyboard, "auto picks keyboard when last device was KB/Mouse");
            c.Equals(ps2input::resolvePromptDevice(0, ps2input::InputDeviceKind::Gamepad,
                                                   ps2input::GamepadTypeFamily::PlayStation, true),
                     ps2input::PromptDevice::PlayStation, "auto picks PlayStation when PS pad active");
            c.Equals(ps2input::resolvePromptDevice(1, ps2input::InputDeviceKind::KeyboardMouse,
                                                   ps2input::GamepadTypeFamily::PlayStation, true),
                     ps2input::PromptDevice::Xbox, "manual Xbox override wins over Auto");

            // Swap Circle (0x0D) and Cross (0x0E) in 0x100030[0..3]:
            // Default [0]=Triangle(0xC), [1]=Circle(0xD), [2]=Cross(0xE), [3]=Square(0xF)
            const uint8_t swappedMap[4] = {0x0Cu, 0x0Eu, 0x0Du, 0x0Fu};
            const auto psConfirm = ps2gameui::resolvePromptGlyph(1, ps2input::PromptDevice::PlayStation, swappedMap);
            const auto psCancel = ps2gameui::resolvePromptGlyph(0, ps2input::PromptDevice::PlayStation, swappedMap);
            const auto xbConfirm = ps2gameui::resolvePromptGlyph(1, ps2input::PromptDevice::Xbox, swappedMap);
            c.Equals(psConfirm.keyId, std::string("ps_circle"), "swapped Confirm maps to East (Circle)");
            c.Equals(psCancel.keyId, std::string("ps_cross"), "swapped Cancel maps to South (Cross)");
            c.Equals(xbConfirm.shortLabel, std::string("B"), "swapped Confirm on Xbox renders as B");
            c.IsTrue(psConfirm.svgMarkup.find("<svg") != std::string::npos, "prompt emits vector SVG markup");
        });

        t.Run("RmlUi host LoadTexture SVG/TGA, zero cost in UI Original, HDR/SDR HUD draw in UI Nova", [](TestCase &c) {
            ps2post::resetDefaults();
            c.IsFalse(ps2gameui::shouldRender(), "UI Original default -> HUD does not render");
            c.IsNull(ps2gameui::drawData(), "UI Original -> drawData is nullptr (zero GPU cost)");

            c.IsTrue(ps2gameui::acquireRmlHost(), "shared RmlUi host starts");
            Rml::RenderInterface *ri = ps2gameui::sharedRenderInterface();
            c.IsNotNull(ri, "shared RenderInterface non-null");

            // Register virtual SVG & TGA assets and verify LoadTexture + lunasvg rasterization.
            ps2gameui::registerVirtualFile("mem://test_ring.svg",
                                           "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"32\" height=\"32\" viewBox=\"0 0 32 32\">"
                                           "<circle cx=\"16\" cy=\"16\" r=\"12\" fill=\"#4FFFC7\" stroke=\"#FFD200\" stroke-width=\"3\"/>"
                                           "</svg>");
            ps2gameui::registerVirtualFile("mem://dot.tga", makeSolid1x1Tga(255, 210, 0, 255));

            Rml::Vector2i svgDims(0, 0);
            const Rml::TextureHandle svgTex = ri->LoadTexture(svgDims, "mem://test_ring.svg");
            c.IsTrue(svgTex != 0, "LoadTexture rasterizes virtual SVG via lunasvg");
            c.Equals(svgDims.x, 32, "SVG width 32");
            c.Equals(svgDims.y, 32, "SVG height 32");

            Rml::Vector2i tgaDims(0, 0);
            const Rml::TextureHandle tgaTex = ri->LoadTexture(tgaDims, "mem://dot.tga");
            c.IsTrue(tgaTex != 0, "LoadTexture loads uncompressed 32-bit TGA");
            c.Equals(tgaDims.x, 1, "TGA width 1");

            ri->ReleaseTexture(svgTex);
            ri->ReleaseTexture(tgaTex);

            ps2post::uiMode.store(static_cast<int>(ps2post::UiMode::Nova));
            ps2post::uiTextScalePct.store(125);
            ps2post::uiHighContrast.store(true);
            ps2post::uiSubtitleBg.store(true);
            ps2post::uiColorblindSymbols.store(true);

            ps2gameui::HudSnapshot snap;
            snap.visible = true;
            snap.inBattle = true;
            snap.dialogActive = true;
            snap.sourceRevision = 42u;
            snap.modeBadge = "UI NOVA · HD";
            snap.speaker = "Yuri";
            snap.dialogText = "Coração & Anel do %p2Julgamento%# — %b1 Confirmar!";
            snap.party = {
                {true, true, "Yuri", 420, 500, 65, 90, 8, 14},
                {true, false, "Alice", 210, 340, 120, 140, 2, 12},
            };
            snap.prompts = {{1, "Confirmar"}, {0, "Cancelar"}, {4, "Anterior"}};
            snap.focusHint = "Atacar";

            size_t vtxCount = 0;
            size_t cmdCount = 0;
            c.IsTrue(ps2gameui::renderSnapshotForTest(snap, 1280.0f, 720.0f, &vtxCount, &cmdCount),
                     "Nova UI snapshot renders standalone HUD ImDrawData with SVG plugin");
            c.IsTrue(vtxCount > 24u, "rendered vertices non-trivial");
            c.IsTrue(cmdCount >= 1u, "rendered command buffer non-empty");

            // Phase 2 checks: portrait TGA above bottom strip, choices, KeyWait SVG, 80%/150% scale, 4:3/16:9, HC 7:1.
            ps2gameui::registerVirtualFile("mem://test_face_sepia.tga", makeSolid1x1Tga(192, 144, 96, 255));
            ps2gameui::HudSnapshot dlgPhase2;
            dlgPhase2.visible = true;
            dlgPhase2.dialogActive = true;
            dlgPhase2.keyWaitActive = true;
            dlgPhase2.keyWaitActionType = 1;
            dlgPhase2.modeBadge = "UI NOVA · DIÁLOGO";
            dlgPhase2.speaker = "Alice";
            dlgPhase2.dialogText = "Cuidado, Yuri!$Use %b1 para avançar ou %b4 / %b13 — corações & anéis àáâãçéêíóôõú!";
            dlgPhase2.dialogPortrait = {true, 7u, "mem://test_face_sepia.tga", 96, 96, false};
            dlgPhase2.dialogChoices = {
                {"Seguir em frente", true, true},
                {"Examinar ao redor", false, true},
            };
            dlgPhase2.selectedChoiceIndex = 0;

            for (int scale : {80, 150})
            {
                ps2post::uiTextScalePct.store(scale);
                ps2post::uiHighContrast.store(scale == 150);
                ps2post::uiSubtitleBg.store(scale == 80);
                for (float w : {1280.0f, 960.0f})
                {
                    size_t dv = 0, dc = 0;
                    c.IsTrue(ps2gameui::renderSnapshotForTest(dlgPhase2, w, 720.0f, &dv, &dc),
                             "Phase 2 dialogue with portrait/choices renders in 16:9 and 4:3");
                    c.IsTrue(dv > 40u && dc >= 1u, "Phase 2 dialogue emits HUD geometry");
                    const auto rects = ps2gameui::queryDialogHitRects();
                    c.Equals(rects.size(), size_t{2}, "renders hit rects for both dialogue choices");
                    if (rects.size() == 2u)
                    {
                        c.IsTrue(rects[0].y + rects[0].h <= rects[1].y + 1.0f,
                                 "choice items stack vertically without overlap");
                        c.IsTrue(rects[0].x >= 0.0f && rects[0].x + rects[0].w <= w + 1.0f,
                                 "choice box stays inside viewport horizontal bounds");
                    }
                }
            }

            // KeyWait-only (no choices) emits advance hit rect cleanly with Keyboard override.
            dlgPhase2.dialogChoices.clear();
            dlgPhase2.selectedChoiceIndex = -1;
            ps2post::uiPromptMode.store(4); // Keyboard
            c.IsTrue(ps2gameui::renderSnapshotForTest(dlgPhase2, 1280.0f, 720.0f, &vtxCount, &cmdCount),
                     "Phase 2 KeyWait dialogue renders with Keyboard SVG badge");
            const auto kwRects = ps2gameui::queryDialogHitRects();
            c.Equals(kwRects.size(), size_t{1}, "KeyWait hit rect recorded when choices empty");
            if (!kwRects.empty())
                c.Equals(kwRects[0].id, std::string("advance"), "KeyWait hit rect id is advance");

            ps2gameui::clearVirtualFiles();
            ps2gameui::releaseRmlHost();
            ps2gameui::freeTextures();
            ps2post::resetDefaults();
        });
    });
}
