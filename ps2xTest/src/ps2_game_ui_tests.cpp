#include "MiniTest.h"
#include "host/ps2_game_ui.h"
#include "host/ps2_input.h"
#include "ps2_postprocess.h"
#include "runtime/gs/gs_backend.h"
#include "runtime/gs/gs_vulkan_backend.h"
#include "runtime/gs/gs_vulkan_shaders.h"
#include "runtime/ps2_memory.h"

#include <RmlUi/Core.h>
#include <imgui.h>
#include <vulkan/vulkan.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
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

    // Minimal valid uncompressed-deflate RGBA PNG generator so tests exercise stb_image PNG decode + alpha silhouette.
    std::string makeTornTestPng(uint32_t w, uint32_t h)
    {
        auto be32 = [](std::string &out, uint32_t v) {
            out.push_back(static_cast<char>((v >> 24) & 0xFFu));
            out.push_back(static_cast<char>((v >> 16) & 0xFFu));
            out.push_back(static_cast<char>((v >> 8) & 0xFFu));
            out.push_back(static_cast<char>(v & 0xFFu));
        };
        auto crc32 = [](const uint8_t *data, size_t len) -> uint32_t {
            uint32_t c = 0xFFFFFFFFu;
            for (size_t i = 0; i < len; ++i)
            {
                c ^= data[i];
                for (int b = 0; b < 8; ++b)
                    c = (c >> 1) ^ ((c & 1u) ? 0xEDB88320u : 0u);
            }
            return c ^ 0xFFFFFFFFu;
        };
        auto appendChunk = [&](std::string &out, const char type[4], const std::string &payload) {
            be32(out, static_cast<uint32_t>(payload.size()));
            const size_t typeOff = out.size();
            out.append(type, 4);
            out.append(payload);
            const uint32_t c = crc32(reinterpret_cast<const uint8_t *>(out.data() + typeOff), 4u + payload.size());
            be32(out, c);
        };

        std::string raw;
        const size_t stride = 1u + static_cast<size_t>(w) * 4u;
        raw.reserve(static_cast<size_t>(h) * stride);
        for (uint32_t y = 0; y < h; ++y)
        {
            raw.push_back(0); // filter None
            const uint32_t leftMargin = 2u + (y % 3u);
            for (uint32_t x = 0; x < w; ++x)
            {
                const bool opaque = (x >= leftMargin);
                raw.push_back(opaque ? static_cast<char>(226) : '\0');
                raw.push_back(opaque ? static_cast<char>(211) : '\0');
                raw.push_back(opaque ? static_cast<char>(184) : '\0');
                raw.push_back(opaque ? static_cast<char>(255) : '\0');
            }
        }
        uint32_t s1 = 1u, s2 = 0u;
        for (unsigned char ch : raw)
        {
            s1 = (s1 + ch) % 65521u;
            s2 = (s2 + s1) % 65521u;
        }
        std::string zlib;
        zlib.push_back(static_cast<char>(0x78));
        zlib.push_back(static_cast<char>(0x01));
        zlib.push_back(0x01); // final stored block
        const uint16_t rawLen = static_cast<uint16_t>(raw.size());
        const uint16_t nlen = static_cast<uint16_t>(~rawLen);
        zlib.push_back(static_cast<char>(rawLen & 0xFFu));
        zlib.push_back(static_cast<char>((rawLen >> 8) & 0xFFu));
        zlib.push_back(static_cast<char>(nlen & 0xFFu));
        zlib.push_back(static_cast<char>((nlen >> 8) & 0xFFu));
        zlib.append(raw);
        be32(zlib, (s2 << 16) | s1);

        std::string ihdr;
        be32(ihdr, w);
        be32(ihdr, h);
        ihdr.push_back(8); // bit depth
        ihdr.push_back(6); // RGBA
        ihdr.push_back(0);
        ihdr.push_back(0);
        ihdr.push_back(0);

        std::string png("\x89PNG\r\n\x1A\n", 8);
        appendChunk(png, "IHDR", ihdr);
        appendChunk(png, "IDAT", zlib);
        appendChunk(png, "IEND", {});
        return png;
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
            c.IsTrue(fmt.rml.find("mem://sh_prompt_xbox_a.svg") != std::string::npos,
                     "%b1 emits cached virtual SVG <img> instead of per-character inline <svg>");

            // %t0%p1 speaker tag must strip trailing index digits instead of leaving "0 Rude Hero".
            const auto spkFmt = ps2gameui::formatShTextToRml("%t0%p1 Rude Hero", ps2input::PromptDevice::PlayStation, nullptr);
            c.Equals(spkFmt.plain, std::string(" Rude Hero"), "%t0 strips trailing digit cleanly");

            // Typewriter maxPlainChars truncation closes opened <span> tags safely & counts visible units cleanly.
            const auto twFmt = ps2gameui::formatShTextToRml("%p2Sombras%#", ps2input::PromptDevice::Xbox, nullptr, 3u);
            c.Equals(twFmt.plain, std::string("Som"), "typewriter caps visible characters");
            c.Equals(twFmt.rml, std::string("<span class=\"sh-pal-2\">Som</span>"), "typewriter closes span cleanly");

            const auto utfFmt = ps2gameui::formatShTextToRml("Olá %b1!", ps2input::PromptDevice::Xbox, nullptr);
            c.Equals(utfFmt.visibleUnits, size_t{6}, "UTF-8 + inline %b1 counts codepoints/glyphs as 1 unit each");

            // Verify non-UTF-8 Shift-JIS punctuation fallback does not emit invalid UTF-8 and counts 1 unit per char.
            const std::string sjisSample = "\x81\x75" "Shadow" "\x81\x76" "\x82\x4F\x81\x48";
            const auto sjisFmt = ps2gameui::formatShTextToRml(sjisSample, ps2input::PromptDevice::PlayStation, nullptr);
            c.IsTrue(sjisFmt.plain.find("Shadow") != std::string::npos, "Shift-JIS sample contains ASCII");
            c.IsTrue(sjisFmt.plain.find("0?") != std::string::npos, "Shift-JIS fullwidth digit and question mark decoded");
            c.Equals(sjisFmt.visibleUnits, size_t{10}, "Shift-JIS fullwidth chars count as 1 unit per character");

            // Live hit-rect updates + HiDPI pointer coordinate scaling.
            ps2gameui::FocusGraph dynFg;
            dynFg.setScreen("dyn",
                            {
                                {"c0", 10, 10, 50, 20, true, false, 0.0f, {"", "c1", "", ""}},
                                {"c1", 10, 40, 50, 20, true, false, 0.0f, {"c0", "", "", ""}},
                            },
                            "c0");
            c.IsTrue(dynFg.updateNodeRect("c1", 300, 420, 400, 40, true), "updateNodeRect updates bounds");
            c.IsTrue(dynFg.handlePointerMove(500.0f, 440.0f), "pointer hits updated dynamic hit rect");
            c.Equals(dynFg.focusedId(), std::string("c1"), "focus moved to updated c1 rect");
            c.IsTrue(dynFg.updateNodeRect("c1", 300, 420, 400, 40, false), "disabling focused node succeeds");
            c.Equals(dynFg.focusedId(), std::string("c0"), "disabling focused node moves focus to enabled c0");

            float dpX = 0.0f, dpY = 0.0f;
            ps2gameui::pointerWindowToDp(640.0f, 360.0f, 1280, 720, 2560, 1440, dpX, dpY);
            c.Equals(dpX, 640.0f, "HiDPI 200% pointer X maps cleanly to 1280dp canvas");
            c.Equals(dpY, 360.0f, "HiDPI 200% pointer Y maps cleanly to 720dp canvas");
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
            // Hardware slots per InitChk (0x319870): [0]=Circle, [1]=Cross, [2]=Triangle, [3]=Square.
            // SH GetKeyIconTexPos: 0=static blank, 1=0x0D(Confirm), 2=0x0E(Cancel), 3=0x0C(Tri), 4=0x0F(Sq), 5..14=static.
            const auto jpConfirm = ps2gameui::resolvePromptGlyph(1, ps2input::PromptDevice::PlayStation, nullptr);
            c.Equals(jpConfirm.keyId, std::string("ps_circle"), "default 0x100030 maps Confirm(1/0x0D) to East (Circle)");

            const uint8_t usMap[4] = {0x0Eu, 0x0Du, 0x0Cu, 0x0Fu};
            const auto staticZero = ps2gameui::resolvePromptGlyph(0, ps2input::PromptDevice::PlayStation, usMap);
            const auto psConfirm = ps2gameui::resolvePromptGlyph(1, ps2input::PromptDevice::PlayStation, usMap);
            const auto psCancel = ps2gameui::resolvePromptGlyph(2, ps2input::PromptDevice::PlayStation, usMap);
            const auto psTri = ps2gameui::resolvePromptGlyph(3, ps2input::PromptDevice::PlayStation, usMap);
            const auto psSq = ps2gameui::resolvePromptGlyph(4, ps2input::PromptDevice::PlayStation, usMap);
            const auto xbConfirm = ps2gameui::resolvePromptGlyph(1, ps2input::PromptDevice::Xbox, usMap);
            const auto ninConfirm = ps2gameui::resolvePromptGlyph(1, ps2input::PromptDevice::Nintendo, usMap);
            const auto l1 = ps2gameui::resolvePromptGlyph(5, ps2input::PromptDevice::PlayStation, usMap);
            const auto r1 = ps2gameui::resolvePromptGlyph(8, ps2input::PromptDevice::Xbox, usMap);
            const auto dpad = ps2gameui::resolvePromptGlyph(13, ps2input::PromptDevice::PlayStation, usMap);
            c.Equals(staticZero.keyId, std::string("none"), "case 0 does not read 0x100030");
            c.Equals(psConfirm.keyId, std::string("ps_cross"), "US swap maps Confirm(1/0x0D) to South (Cross)");
            c.Equals(psCancel.keyId, std::string("ps_circle"), "US swap maps Cancel(2/0x0E) to East (Circle)");
            c.Equals(psTri.keyId, std::string("ps_triangle"), "Triangle(3) unswapped");
            c.Equals(psSq.keyId, std::string("ps_square"), "Square(4) unswapped");
            c.Equals(xbConfirm.shortLabel, std::string("A"), "US swap Confirm on Xbox renders as Green A");
            c.Equals(ninConfirm.shortLabel, std::string("B"), "US swap Confirm on Nintendo renders as Yellow B");
            c.Equals(l1.shortLabel, std::string("L1"), "case 5 static L1");
            c.Equals(r1.shortLabel, std::string("RB"), "case 8 static RB");
            c.Equals(dpad.shortLabel, std::string("D-Pad"), "case 13 static D-Pad");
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

            // Live Rml::Context lifecycle test: FileTextureDatabase caches mem:// across renders,
            // and unregisterVirtualFile + collectTextures invalidates safely without dangling handles.
            {
                Rml::Context *liveCtx = Rml::CreateContext("test-cache-lifecycle", Rml::Vector2i(640, 480));
                c.IsNotNull(liveCtx, "live Rml::Context created");
                if (liveCtx)
                {
                    ps2gameui::registerVirtualFile("mem://live_face.tga", makeSolid1x1Tga(200, 120, 60, 255));
                    Rml::ElementDocument *doc = liveCtx->LoadDocumentFromMemory(
                        "<rml><head><style>body{width:640dp;height:480dp;margin:0;}img{width:32dp;height:32dp;}</style></head>"
                        "<body><img src=\"mem://live_face.tga\"/></body></rml>",
                        "[test-cache]");
                    c.IsNotNull(doc, "live Rml document loaded");
                    if (doc)
                    {
                        doc->Show();
                        ps2gameui::setRenderTargetDrawList(nullptr, 640.0f, 480.0f);
                        liveCtx->Update();
                        c.IsTrue(liveCtx->Render(), "live Rml::Context renders initial mem:// image");
                        ps2gameui::collectTextures();

                        // Unregister + overwrite same path, drain on host thread, update & render again safely.
                        ps2gameui::unregisterVirtualFile("mem://live_face.tga");
                        ps2gameui::registerVirtualFile("mem://live_face.tga", makeSolid1x1Tga(40, 220, 140, 255));
                        ps2gameui::collectTextures();
                        liveCtx->Update();
                        c.IsTrue(liveCtx->Render(), "live Rml::Context renders reloaded texture cleanly");
                    }
                    Rml::RemoveContext("test-cache-lifecycle");
                    ps2gameui::unregisterVirtualFile("mem://live_face.tga");
                    ps2gameui::collectTextures();
                }
            }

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
            snap.prompts = {{2, "Confirmar"}, {1, "Cancelar"}, {5, "Anterior"}};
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
            dlgPhase2.keyWaitActionType = 2;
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

            // Nova UI Menu Principal: real decoded RGBA PNG parchment canvas + 9 command items + party cards (16:9, 4:3, letterboxed 4:3).
            ps2gameui::registerVirtualFile("mem://sh_menu_parchment.png", makeTornTestPng(16u, 32u));
            ps2gameui::registerVirtualFile("mem://menu_yuri.tga", makeSolid1x1Tga(176, 132, 92, 255));
            const ps2gameui::DialogPortraitHud testMenuPortrait{true, 0u, "mem://menu_yuri.tga", 64, 64, false};
            ps2gameui::HudSnapshot menuSnap;
            menuSnap.visible = true;
            menuSnap.commandMenuActive = true;
            menuSnap.commandMenuOpenSeq = 1u;
            menuSnap.commandMenuTearProgress = 0.5f;
            menuSnap.commandMenuPage = 0;
            menuSnap.commandMenuTotalPages = 2;
            menuSnap.commandMenuCursor = 0;
            menuSnap.money = 12450;
            menuSnap.playTimeText = "12:34:56";
            menuSnap.commandMenuNote = "Visualizar e equipar armaduras e itens de suporte.";
            menuSnap.modeBadge = "UI NOVA · MENU";
            menuSnap.commandMenuItems = {
                {"Status", "", true, true},
                {"Item", "", false, true},
                {"Equips", "", false, true},
                {"Skill", "", false, true},
                {"Crest", "", false, false},
                {"Soul", "", false, true},
                {"Pedigree", "", false, true},
                {"Config", "", false, true},
                {"Save", "", false, true},
            };
            menuSnap.party = {
                {true, true, "Yuri", 320, 380, 74, 96, 8, 12, 18, testMenuPortrait},
                {true, false, "Alice", 210, 240, 128, 140, 5, 10, 17, testMenuPortrait},
                {true, false, "Margarete", 260, 290, 82, 88, 6, 10, 17, testMenuPortrait},
            };
            for (const auto &vp : std::array<std::array<float, 6>, 3>{{
                     {1280.0f, 720.0f, 0.0f, 0.0f, 1280.0f, 720.0f},
                     {960.0f, 720.0f, 0.0f, 0.0f, 960.0f, 720.0f},
                     {1280.0f, 720.0f, 160.0f, 0.0f, 960.0f, 720.0f},
                 }})
            {
                size_t mv = 0, mc = 0;
                c.IsTrue(ps2gameui::renderSnapshotForTest(
                             menuSnap, vp[0], vp[1], &mv, &mc, vp[2], vp[3], vp[4], vp[5]),
                         "Nova Menu Principal renders cleanly across 16:9, 4:3, and letterboxed 4:3");
                c.IsTrue(mv > 60u && mc >= 1u, "Menu Principal emits parchment mesh and HUD vertices");
            }

            // Nova UI Batalha: Command Box + Banner + Hint + Skewed Slash Bars + Party + HD Judgment Ring.
            ps2gameui::HudSnapshot btlSnap;
            btlSnap.visible = true;
            btlSnap.inBattle = true;
            btlSnap.battleMenuOpen = true;
            btlSnap.battleBanner = "Ataque Físico";
            btlSnap.battleHint = "Ataca um inimigo com o Anel do Julgamento.";
            btlSnap.modeBadge = "UI NOVA · BATALHA";
            btlSnap.battleCommands = {
                {"Attack", "", true, true},
                {"Fusion", "", false, true},
                {"Item", "", false, true},
                {"Guard", "", false, true},
                {"Escape", "", false, false},
            };
            btlSnap.party = menuSnap.party;
            btlSnap.judgmentRing.active = true;
            btlSnap.judgmentRing.rotating = false; // preview ring stays off when Command Box is open
            btlSnap.judgmentRing.lap = 2;
            btlSnap.judgmentRing.pointerDeg = 148.0f;
            btlSnap.judgmentRing.zones = {
                {110.0f, 45.0f, false},
                {145.0f, 10.0f, true},
                {240.0f, 45.0f, false},
                {277.0f, 8.0f, true},
            };
            size_t cmdPv = 0, cmdPc = 0;
            c.IsTrue(ps2gameui::renderSnapshotForTest(
                         btlSnap, 1280.0f, 720.0f, &cmdPv, &cmdPc, 0.0f, 0.0f, 1280.0f, 720.0f),
                     "Nova Battle Command Box renders cleanly even when static preview ring is active");
            c.IsTrue(cmdPv > 120u, "Battle Command Box emits vertices without overlapping static preview ring");

            // Battle Submenu (e.g. Fusion/Item): Command Box dimmed cleanly on left & static preview ring stays hidden.
            btlSnap.battleMenuDimmed = true;
            btlSnap.battleSubmenuOpen = true;
            size_t subBv = 0;
            c.IsTrue(ps2gameui::renderSnapshotForTest(
                         btlSnap, 1280.0f, 720.0f, &subBv, nullptr, 0.0f, 0.0f, 1280.0f, 720.0f),
                     "Battle Submenu state renders dimmed Command Box without overlapping static ring");
            c.IsTrue(subBv > 100u && subBv < cmdPv + 20u, "Static preview ring excluded during Battle Submenu");
            btlSnap.battleMenuDimmed = false;
            btlSnap.battleSubmenuOpen = false;

            btlSnap.judgmentRing.rotating = true;
            for (const auto &vp : std::array<std::array<float, 6>, 3>{{
                     {1280.0f, 720.0f, 0.0f, 0.0f, 1280.0f, 720.0f},
                     {960.0f, 720.0f, 0.0f, 0.0f, 960.0f, 720.0f},
                     {1280.0f, 720.0f, 160.0f, 0.0f, 960.0f, 720.0f},
                 }})
            {
                size_t bv = 0, bc = 0;
                c.IsTrue(ps2gameui::renderSnapshotForTest(
                             btlSnap, vp[0], vp[1], &bv, &bc, vp[2], vp[3], vp[4], vp[5]),
                         "Nova Battle HUD + HD Judgment Ring renders cleanly across 16:9, 4:3, and letterboxed 4:3");
                c.IsTrue(bv > 120u && bc >= 1u, "Battle HUD + Ring emits slash bars and ring arcs");
            }
            size_t bvRepeat = 0;
            c.IsTrue(ps2gameui::renderSnapshotForTest(
                         btlSnap, 1280.0f, 720.0f, &bvRepeat, nullptr, 160.0f, 0.0f, 960.0f, 720.0f),
                     "Cached Judgment Ring geometry renders consistently on repeated frames");
            c.IsTrue(bvRepeat > 120u, "Repeated Battle HUD + Ring preserves cached geometry vertex output");

            // Battle Submenu items + CSearchWnd + Status badges + Post-Battle Results + High Contrast 7:1.
            ps2post::uiHighContrast.store(true);
            btlSnap.judgmentRing.rotating = false;
            btlSnap.battleMenuDimmed = true;
            btlSnap.battleSubmenuOpen = true;
            btlSnap.battleSubmenuCursor = 0;
            btlSnap.battleSubmenuItems = {
                {"Death Emperor   16", "", true, true},
                {"Raging Tiger    10", "", false, true},
            };
            btlSnap.battleSearchText = "Fox Face\nHP 120/120  MP 30/30  Weak: Light";
            btlSnap.party[0].statusMask = 0x05u; // PSN + PAR
            size_t btlExtV = 0;
            c.IsTrue(ps2gameui::renderSnapshotForTest(btlSnap, 1280.0f, 720.0f, &btlExtV),
                     "Battle Submenu + Search + Status Badges render in High Contrast");
            c.IsTrue(btlExtV > 120u, "Battle extras emit vertices cleanly");
            const auto btlSubRects = ps2gameui::queryDialogHitRects();
            c.IsTrue(btlSubRects.size() >= 2u && btlSubRects[0].id == "btl_sub_0",
                     "Battle Submenu exposes clickable mouse hit rects");

            btlSnap.battleEnd.active = true;
            btlSnap.battleEnd.expGained = 240;
            btlSnap.battleEnd.cashGained = 520;
            btlSnap.battleEnd.totalCash = 1560;
            btlSnap.battleEnd.soulElement = 0;
            btlSnap.battleEnd.soulPts = 4;
            btlSnap.battleEnd.drops = {"Thera Leaf", "Pure Seed"};
            btlSnap.battleEnd.members = {{true, "Yuri", 8, true, 120, 200, 1420, 80}};
            size_t btlEndV = 0;
            c.IsTrue(ps2gameui::renderSnapshotForTest(btlSnap, 1280.0f, 720.0f, &btlEndV),
                     "Post-battle CBtlEnd screen renders cleanly");
            c.IsTrue(btlEndV > 100u, "Post-battle screen emits vertices");

            // Field HUD (Malice, MAlarm, CMark, ScriptTimer) + Generic Submenu Windows + Title.
            ps2gameui::HudSnapshot fldSnap;
            fldSnap.visible = true;
            fldSnap.field.maliceVisible = true;
            fldSnap.field.maliceR = 220;
            fldSnap.field.maliceG = 40;
            fldSnap.field.maliceB = 60;
            fldSnap.field.maliceA = 200;
            fldSnap.field.alarmVisible = true;
            fldSnap.field.alarmAlpha = 0.8f;
            fldSnap.field.markVisible = true;
            fldSnap.field.markX = 320.0f;
            fldSnap.field.markY = 200.0f;
            fldSnap.field.timerVisible = true;
            fldSnap.field.timerSec = 12;
            fldSnap.field.timerText = "00:12";
            ps2gameui::GenericWindowHud gw;
            gw.winAddr = 0x00501000u;
            gw.x = 40.0f; gw.y = 60.0f; gw.w = 240.0f; gw.h = 180.0f;
            gw.type = 0; gw.active = true; gw.hasCursor = true; gw.cursorIdx = 0;
            gw.items = {{"Thera Leaf", 12.0f, 16.0f, true, false, true, false, 0xFFE6E6E6u, 0, 0},
                        {"8", 180.0f, 16.0f, false, false, false, true, 0xFFE6E6E6u, 1, 0}};
            fldSnap.genericWindows.push_back(gw);
            size_t fldV = 0;
            c.IsTrue(ps2gameui::renderSnapshotForTest(fldSnap, 1280.0f, 720.0f, &fldV),
                     "Field HUD and Generic Submenu Window render cleanly");
            c.IsTrue(fldV > 60u, "Field HUD + Generic Submenu emit vertices");

            ps2gameui::HudSnapshot ttlSnap;
            ttlSnap.visible = true;
            ttlSnap.title.active = true;
            ttlSnap.title.menuOpen = true;
            ttlSnap.title.cursor = 1;
            ttlSnap.title.hasSave = true;
            size_t ttlV = 0;
            c.IsTrue(ps2gameui::renderSnapshotForTest(ttlSnap, 1280.0f, 720.0f, &ttlV),
                     "Title menu renders cleanly");
            c.IsTrue(ttlV > 40u, "Title menu emits vertices");
            const auto ttlRects = ps2gameui::queryDialogHitRects();
            c.Equals(ttlRects.size(), size_t{3}, "Title menu exposes 3 clickable mouse hit rects");

            ps2input::queueUiPulse(0x4000u, 45, 30);
            ps2input::clearUiPulses();
            ps2post::uiHighContrast.store(false);

            // HD art-direction pipeline: prompt medallion compositing, torn portrait masking,
            // textured slash bars / malice talisman / 9-slice gothic panels / winframe, and shader hook lifecycle.
            {
                const std::string png48 = makeTornTestPng(48u, 48u);
                const std::string png72 = makeTornTestPng(72u, 48u);
                const std::string png64 = makeTornTestPng(64u, 64u);
                for (const char *vp : {
                         "mem://sh_prompt_bezel.png",
                         "mem://sh_status_seal.png",
                         "mem://sh_ring_dial.png",
                         "mem://sh_ring_hub.png",
                         "mem://sh_malice_talisman.png",
                         "mem://sh_gothic_panel.png",
                         "mem://sh_slash_fill.png",
                         "mem://sh_slash_track.png",
                         "mem://sh_cursor_gold.png",
                         "mem://sh_keywait_gold.png",
                         "mem://sh_pager_prev.png",
                         "mem://sh_pager_next.png",
                         "mem://sh_field_mark.png",
                         "mem://sh_title_flourish.png",
                         "mem://sh_wash_grain.png",
                         "mem://sh_winframe_hd.png",
                         "mem://sh_portrait_mask.png",
                     })
                {
                    ps2gameui::registerVirtualFile(vp, png64);
                }
                ps2gameui::registerVirtualFile("mem://sh_prompt_bezel.png", png48);
                ps2gameui::registerVirtualFile("mem://sh_prompt_pill.png", png72);
                ps2gameui::registerVirtualFile("mem://sh_face_yuri.tga", makeSolid1x1Tga(204, 168, 128, 255));

                const auto xbA = ps2gameui::resolvePromptGlyph(1, ps2input::PromptDevice::Xbox, nullptr, false, false);
                const auto l1Btn = ps2gameui::resolvePromptGlyph(5, ps2input::PromptDevice::PlayStation, nullptr, false, false);
                const auto hcA = ps2gameui::resolvePromptGlyph(1, ps2input::PromptDevice::Xbox, nullptr, true, false);
                ps2gameui::registerVirtualFile("mem://sh_prompt_xbox_a.svg", xbA.svgMarkup);
                ps2gameui::registerVirtualFile("mem://sh_prompt_l1.svg", l1Btn.svgMarkup);
                ps2gameui::registerVirtualFile("mem://sh_prompt_xbox_a_hc.svg", hcA.svgMarkup);

                Rml::Vector2i mdDims(0, 0), pillDims(0, 0), hcDims(0, 0), faceDims(0, 0);
                const auto tMed = ri->LoadTexture(mdDims, "mem://sh_prompt_xbox_a.svg");
                const auto tPill = ri->LoadTexture(pillDims, "mem://sh_prompt_l1.svg");
                const auto tHc = ri->LoadTexture(hcDims, "mem://sh_prompt_xbox_a_hc.svg");
                const auto tFace = ri->LoadTexture(faceDims, "mem://sh_face_yuri.tga");
                c.IsTrue(tMed != 0 && mdDims.x == 48 && mdDims.y == 48,
                         "Prompt SVG composites onto mem://sh_prompt_bezel.png dimensions");
                c.IsTrue(tPill != 0 && pillDims.x == 72 && pillDims.y == 48,
                         "Wide prompt SVG composites onto mem://sh_prompt_pill.png dimensions");
                c.IsTrue(tHc != 0 && hcDims.x == 24 && hcDims.y == 24,
                         "High-Contrast prompt stays un-composited vector crisp");
                c.IsTrue(tFace != 0 && faceDims.x == 1 && faceDims.y == 1,
                         "mem://sh_face_*.tga decodes cleanly with sh_portrait_mask.png active");
                if (tMed) ri->ReleaseTexture(tMed);
                if (tPill) ri->ReleaseTexture(tPill);
                if (tHc) ri->ReleaseTexture(tHc);
                if (tFace) ri->ReleaseTexture(tFace);

                // Textured Field HUD, Title Press Start + Menu, and Battle + Judgment Ring render cleanly
                size_t texFldV = 0, texTtlV = 0, texBtlV = 0, texEndV = 0;
                c.IsTrue(ps2gameui::renderSnapshotForTest(fldSnap, 1280.0f, 720.0f, &texFldV),
                         "Textured Field HUD + WinFrameHD render cleanly");
                c.IsTrue(texFldV > 60u, "Textured Field HUD emits expected vertices");

                ttlSnap.title.menuOpen = false;
                ttlSnap.title.pressStart = true;
                c.IsTrue(ps2gameui::renderSnapshotForTest(ttlSnap, 1280.0f, 720.0f, &texTtlV),
                         "Textured Title Press Start ribbon renders cleanly");
                c.IsTrue(texTtlV > 30u, "Textured Title Press Start emits vertices");

                struct CapturedRingCall
                {
                    size_t count = 0;
                    ps2gameui::JudgmentRingShaderParams params{};
                } capturedRing;
                ps2gameui::init(nullptr);
                ps2gameui::setJudgmentRingShaderDrawFn(
                    [](const ps2gameui::JudgmentRingShaderParams &p, const float[4], float, float, void *ud) {
                        auto *cap = static_cast<CapturedRingCall *>(ud);
                        ++cap->count;
                        cap->params = p;
                    },
                    &capturedRing);
                btlSnap.battleEnd.active = false;
                btlSnap.battleSubmenuOpen = false;
                btlSnap.battleMenuDimmed = false;
                btlSnap.judgmentRing.rotating = true;
                c.IsTrue(ps2gameui::renderSnapshotForTest(btlSnap, 1280.0f, 720.0f, &texBtlV),
                         "Textured Battle HUD + Judgment Ring shader path renders cleanly");
                c.IsTrue(texBtlV > 80u, "Textured Battle HUD + Ring emits vertices");
                c.Equals(capturedRing.count, size_t{0},
                         "Shader draw callback defers cleanly to ImDrawData backend execution");
                // Simulate pause menu retargeting before VkPresenter executes HUD UserCallbacks (guards UAF).
                ImDrawData *dd = ps2gameui::drawData();
                c.IsTrue(dd != nullptr, "HUD ImDrawData remains populated for deferred callback execution");
                if (dd)
                {
                    ImDrawList dummyMenuDl(nullptr);
                    ps2gameui::setRenderTargetDrawList(&dummyMenuDl, 1280.0f, 720.0f);
                    for (int li = 0; li < dd->CmdListsCount; ++li)
                    {
                        const ImDrawList *dl = dd->CmdLists[li];
                        for (const ImDrawCmd &cmd : dl->CmdBuffer)
                        {
                            if (cmd.UserCallback && cmd.UserCallback != ImDrawCallback_ResetRenderState)
                                cmd.UserCallback(dl, &cmd);
                        }
                    }
                    ps2gameui::setRenderTargetDrawList(nullptr, 0.0f, 0.0f);
                }
                c.Equals(capturedRing.count, size_t{1},
                         "Deferred Judgment Ring callback executes safely after setRenderTargetDrawList");
                c.IsTrue(capturedRing.params.numZones == 4u && (capturedRing.params.flags & 1u) != 0u,
                         "Executed Judgment Ring callback preserves ring zone and rotation state");
                ps2gameui::setJudgmentRingShaderDrawFn(nullptr, nullptr);
                ps2gameui::shutdown();

                btlSnap.battleEnd.active = true;
                c.IsTrue(ps2gameui::renderSnapshotForTest(btlSnap, 1280.0f, 720.0f, &texEndV),
                         "Textured Post-Battle CBtlEnd screen with EXP canvas renders cleanly");
                c.IsTrue(texEndV > 100u, "Textured Post-Battle screen emits vertices");
            }

            ps2gameui::clearVirtualFiles();
            ps2gameui::releaseRmlHost();
            ps2gameui::freeTextures();
            ps2post::resetDefaults();
        });

        t.Run("Vulkan ui_ring_radial AA and hdr_present pipelines build cleanly before render pass", [](TestCase &c) {
            auto backend = GSVulkanBackend::CreateIfAvailable();
            if (!backend)
                return;
            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            backend->Initialize(vram.data(), static_cast<uint32_t>(vram.size()));
            const GSHostGpuContext *ctx = backend->HostGpuContext();
            if (!ctx || !ctx->instance || !ctx->physicalDevice || !ctx->device || !ctx->queue || !ctx->getInstanceProcAddr)
                return;

            auto gipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(ctx->getInstanceProcAddr);
            auto inst = static_cast<VkInstance>(ctx->instance);
            auto phys = static_cast<VkPhysicalDevice>(ctx->physicalDevice);
            auto dev = static_cast<VkDevice>(ctx->device);
            auto queue = static_cast<VkQueue>(ctx->queue);

            auto getQProps = reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(
                gipa(inst, "vkGetPhysicalDeviceQueueFamilyProperties"));
            auto getMemProps = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(
                gipa(inst, "vkGetPhysicalDeviceMemoryProperties"));
            auto gdpa = reinterpret_cast<PFN_vkGetDeviceProcAddr>(gipa(inst, "vkGetDeviceProcAddr"));
            if (!getQProps || !getMemProps || !gdpa)
                return;

            uint32_t qCount = 0u;
            getQProps(phys, &qCount, nullptr);
            std::vector<VkQueueFamilyProperties> qProps(qCount);
            getQProps(phys, &qCount, qProps.data());
            if (ctx->queueFamily >= qCount || (qProps[ctx->queueFamily].queueFlags & VK_QUEUE_GRAPHICS_BIT) == 0u)
                return;

#define LOAD_VK(fn) auto fn##_ = reinterpret_cast<PFN_##fn>(gdpa(dev, #fn)); if (!fn##_) return
            LOAD_VK(vkCreateRenderPass);
            LOAD_VK(vkDestroyRenderPass);
            LOAD_VK(vkCreateShaderModule);
            LOAD_VK(vkDestroyShaderModule);
            LOAD_VK(vkCreateDescriptorSetLayout);
            LOAD_VK(vkDestroyDescriptorSetLayout);
            LOAD_VK(vkCreatePipelineLayout);
            LOAD_VK(vkDestroyPipelineLayout);
            LOAD_VK(vkCreateGraphicsPipelines);
            LOAD_VK(vkDestroyPipeline);
            LOAD_VK(vkCreateSampler);
            LOAD_VK(vkDestroySampler);
            LOAD_VK(vkCreateDescriptorPool);
            LOAD_VK(vkDestroyDescriptorPool);
            LOAD_VK(vkAllocateDescriptorSets);
            LOAD_VK(vkUpdateDescriptorSets);
            LOAD_VK(vkCreateImage);
            LOAD_VK(vkDestroyImage);
            LOAD_VK(vkGetImageMemoryRequirements);
            LOAD_VK(vkAllocateMemory);
            LOAD_VK(vkFreeMemory);
            LOAD_VK(vkBindImageMemory);
            LOAD_VK(vkCreateImageView);
            LOAD_VK(vkDestroyImageView);
            LOAD_VK(vkCreateFramebuffer);
            LOAD_VK(vkDestroyFramebuffer);
            LOAD_VK(vkCreateBuffer);
            LOAD_VK(vkDestroyBuffer);
            LOAD_VK(vkGetBufferMemoryRequirements);
            LOAD_VK(vkBindBufferMemory);
            LOAD_VK(vkMapMemory);
            LOAD_VK(vkCreateCommandPool);
            LOAD_VK(vkDestroyCommandPool);
            LOAD_VK(vkAllocateCommandBuffers);
            LOAD_VK(vkBeginCommandBuffer);
            LOAD_VK(vkEndCommandBuffer);
            LOAD_VK(vkCreateFence);
            LOAD_VK(vkDestroyFence);
            LOAD_VK(vkWaitForFences);
            LOAD_VK(vkQueueSubmit);
            LOAD_VK(vkCmdPipelineBarrier);
            LOAD_VK(vkCmdCopyBufferToImage);
            LOAD_VK(vkCmdCopyImageToBuffer);
            LOAD_VK(vkCmdBeginRenderPass);
            LOAD_VK(vkCmdEndRenderPass);
            LOAD_VK(vkCmdSetViewport);
            LOAD_VK(vkCmdSetScissor);
            LOAD_VK(vkCmdBindPipeline);
            LOAD_VK(vkCmdBindDescriptorSets);
            LOAD_VK(vkCmdPushConstants);
            LOAD_VK(vkCmdDraw);
#undef LOAD_VK

            auto findMem = [&](uint32_t bits, VkMemoryPropertyFlags want) -> uint32_t {
                VkPhysicalDeviceMemoryProperties props{};
                getMemProps(phys, &props);
                for (uint32_t i = 0; i < props.memoryTypeCount; ++i)
                    if ((bits & (1u << i)) && (props.memoryTypes[i].propertyFlags & want) == want)
                        return i;
                for (uint32_t i = 0; i < props.memoryTypeCount; ++i)
                    if (bits & (1u << i))
                        return i;
                return UINT32_MAX;
            };

            // Create shared RGBA8 render pass (simulating pre-pass compilation outside vkCmdBeginRenderPass).
            VkAttachmentDescription att{};
            att.format = VK_FORMAT_R8G8B8A8_UNORM;
            att.samples = VK_SAMPLE_COUNT_1_BIT;
            att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            att.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            att.finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            VkAttachmentReference cref{0u, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
            VkSubpassDescription sub{};
            sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
            sub.colorAttachmentCount = 1u;
            sub.pColorAttachments = &cref;
            VkRenderPassCreateInfo rpi{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
            rpi.attachmentCount = 1u;
            rpi.pAttachments = &att;
            rpi.subpassCount = 1u;
            rpi.pSubpasses = &sub;

            VkRenderPass rp = VK_NULL_HANDLE;
            VkDescriptorSetLayout hdrSetLayout = VK_NULL_HANDLE, ringSetLayout = VK_NULL_HANDLE;
            VkPipelineLayout hdrPipeLayout = VK_NULL_HANDLE, ringPipeLayout = VK_NULL_HANDLE;
            VkPipeline hdrPipe = VK_NULL_HANDLE, ringPipe = VK_NULL_HANDLE;
            VkSampler sampler = VK_NULL_HANDLE;
            VkDescriptorPool pool = VK_NULL_HANDLE;
            VkImage dialImg = VK_NULL_HANDLE, hubImg = VK_NULL_HANDLE, rtImg = VK_NULL_HANDLE;
            VkDeviceMemory dialMem = VK_NULL_HANDLE, hubMem = VK_NULL_HANDLE, rtMem = VK_NULL_HANDLE;
            VkImageView dialView = VK_NULL_HANDLE, hubView = VK_NULL_HANDLE, rtView = VK_NULL_HANDLE;
            VkFramebuffer fb = VK_NULL_HANDLE;
            VkBuffer stg = VK_NULL_HANDLE;
            VkDeviceMemory stgMem = VK_NULL_HANDLE;
            VkCommandPool cmdPool = VK_NULL_HANDLE;
            VkCommandBuffer cmd = VK_NULL_HANDLE;
            VkFence fence = VK_NULL_HANDLE;

            auto cleanup = [&]() {
                if (fence) vkDestroyFence_(dev, fence, nullptr);
                if (cmdPool) vkDestroyCommandPool_(dev, cmdPool, nullptr);
                if (stg) vkDestroyBuffer_(dev, stg, nullptr);
                if (stgMem) vkFreeMemory_(dev, stgMem, nullptr);
                if (fb) vkDestroyFramebuffer_(dev, fb, nullptr);
                if (rtView) vkDestroyImageView_(dev, rtView, nullptr);
                if (rtImg) vkDestroyImage_(dev, rtImg, nullptr);
                if (rtMem) vkFreeMemory_(dev, rtMem, nullptr);
                if (hubView) vkDestroyImageView_(dev, hubView, nullptr);
                if (hubImg) vkDestroyImage_(dev, hubImg, nullptr);
                if (hubMem) vkFreeMemory_(dev, hubMem, nullptr);
                if (dialView) vkDestroyImageView_(dev, dialView, nullptr);
                if (dialImg) vkDestroyImage_(dev, dialImg, nullptr);
                if (dialMem) vkFreeMemory_(dev, dialMem, nullptr);
                if (pool) vkDestroyDescriptorPool_(dev, pool, nullptr);
                if (sampler) vkDestroySampler_(dev, sampler, nullptr);
                if (ringPipe) vkDestroyPipeline_(dev, ringPipe, nullptr);
                if (hdrPipe) vkDestroyPipeline_(dev, hdrPipe, nullptr);
                if (ringPipeLayout) vkDestroyPipelineLayout_(dev, ringPipeLayout, nullptr);
                if (hdrPipeLayout) vkDestroyPipelineLayout_(dev, hdrPipeLayout, nullptr);
                if (ringSetLayout) vkDestroyDescriptorSetLayout_(dev, ringSetLayout, nullptr);
                if (hdrSetLayout) vkDestroyDescriptorSetLayout_(dev, hdrSetLayout, nullptr);
                if (rp) vkDestroyRenderPass_(dev, rp, nullptr);
            };

            c.IsTrue(vkCreateRenderPass_(dev, &rpi, nullptr, &rp) == VK_SUCCESS, "Vulkan render pass created");

            auto buildGfxPipe = [&](const uint32_t *vsCode, size_t vsSize, const uint32_t *fsCode, size_t fsSize,
                                    VkPipelineLayout layout, bool blendAlpha, VkPipeline &outPipe) -> bool {
                VkShaderModuleCreateInfo vmi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0u, vsSize, vsCode};
                VkShaderModuleCreateInfo fmi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0u, fsSize, fsCode};
                VkShaderModule vm = VK_NULL_HANDLE, fm = VK_NULL_HANDLE;
                if (vkCreateShaderModule_(dev, &vmi, nullptr, &vm) != VK_SUCCESS ||
                    vkCreateShaderModule_(dev, &fmi, nullptr, &fm) != VK_SUCCESS)
                {
                    if (vm) vkDestroyShaderModule_(dev, vm, nullptr);
                    if (fm) vkDestroyShaderModule_(dev, fm, nullptr);
                    return false;
                }
                VkPipelineShaderStageCreateInfo stages[2]{};
                stages[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0u, VK_SHADER_STAGE_VERTEX_BIT, vm, "main", nullptr};
                stages[1] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0u, VK_SHADER_STAGE_FRAGMENT_BIT, fm, "main", nullptr};
                VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
                VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
                ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
                VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
                vp.viewportCount = 1u; vp.scissorCount = 1u;
                VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
                rs.polygonMode = VK_POLYGON_MODE_FILL; rs.cullMode = VK_CULL_MODE_NONE; rs.lineWidth = 1.0f;
                VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
                ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
                VkPipelineColorBlendAttachmentState cbAtt{};
                cbAtt.blendEnable = blendAlpha ? VK_TRUE : VK_FALSE;
                cbAtt.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
                cbAtt.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
                cbAtt.colorBlendOp = VK_BLEND_OP_ADD;
                cbAtt.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
                cbAtt.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
                cbAtt.alphaBlendOp = VK_BLEND_OP_ADD;
                cbAtt.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
                VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
                cb.attachmentCount = 1u; cb.pAttachments = &cbAtt;
                const VkDynamicState dynStates[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
                VkPipelineDynamicStateCreateInfo dyn{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
                dyn.dynamicStateCount = 2u; dyn.pDynamicStates = dynStates;
                VkGraphicsPipelineCreateInfo gi{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
                gi.stageCount = 2u; gi.pStages = stages; gi.pVertexInputState = &vi; gi.pInputAssemblyState = &ia;
                gi.pViewportState = &vp; gi.pRasterizationState = &rs; gi.pMultisampleState = &ms;
                gi.pColorBlendState = &cb; gi.pDynamicState = &dyn; gi.layout = layout; gi.renderPass = rp;
                const VkResult res = vkCreateGraphicsPipelines_(dev, VK_NULL_HANDLE, 1u, &gi, nullptr, &outPipe);
                vkDestroyShaderModule_(dev, vm, nullptr);
                vkDestroyShaderModule_(dev, fm, nullptr);
                return res == VK_SUCCESS;
            };

            // 1. Verify hdr_present SPIR-V graphics pipeline compiles cleanly.
            {
                const VkDescriptorSetLayoutBinding hb[2] = {
                    {0u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
                    {1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
                };
                VkDescriptorSetLayoutCreateInfo hli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0u, 2u, hb};
                const VkPushConstantRange hr{VK_SHADER_STAGE_FRAGMENT_BIT, 0u, 48u};
                c.IsTrue(vkCreateDescriptorSetLayout_(dev, &hli, nullptr, &hdrSetLayout) == VK_SUCCESS, "hdr_present set layout");
                VkPipelineLayoutCreateInfo hpli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
                hpli.setLayoutCount = 1u;
                hpli.pSetLayouts = &hdrSetLayout;
                hpli.pushConstantRangeCount = 1u;
                hpli.pPushConstantRanges = &hr;
                c.IsTrue(vkCreatePipelineLayout_(dev, &hpli, nullptr, &hdrPipeLayout) == VK_SUCCESS, "hdr_present pipe layout");
                c.IsTrue(buildGfxPipe(ps2vk_shaders::kHdrPresentVertSpv, sizeof(ps2vk_shaders::kHdrPresentVertSpv),
                                      ps2vk_shaders::kHdrPresentFragSpv, sizeof(ps2vk_shaders::kHdrPresentFragSpv),
                                      hdrPipeLayout, false, hdrPipe),
                         "hdr_present graphics pipeline builds cleanly");
            }

            // 2. Compile ui_ring_radial pipeline and render a 256x256 Judgment Ring to verify symmetric zStart AA.
            {
                const VkDescriptorSetLayoutBinding rb{0u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
                VkDescriptorSetLayoutCreateInfo rli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0u, 1u, &rb};
                c.IsTrue(vkCreateDescriptorSetLayout_(dev, &rli, nullptr, &ringSetLayout) == VK_SUCCESS, "ui_ring set layout");
                const VkDescriptorSetLayout rLayouts[2] = {ringSetLayout, ringSetLayout};
                const VkPushConstantRange rr{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0u, 112u};
                VkPipelineLayoutCreateInfo rpli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
                rpli.setLayoutCount = 2u; rpli.pSetLayouts = rLayouts; rpli.pushConstantRangeCount = 1u; rpli.pPushConstantRanges = &rr;
                c.IsTrue(vkCreatePipelineLayout_(dev, &rpli, nullptr, &ringPipeLayout) == VK_SUCCESS, "ui_ring pipe layout");
                c.IsTrue(buildGfxPipe(ps2vk_shaders::kUiRingRadialVertSpv, sizeof(ps2vk_shaders::kUiRingRadialVertSpv),
                                      ps2vk_shaders::kUiRingRadialFragSpv, sizeof(ps2vk_shaders::kUiRingRadialFragSpv),
                                      ringPipeLayout, true, ringPipe),
                         "ui_ring_radial graphics pipeline pre-compiles cleanly");

                auto makeTex = [&](uint32_t w, uint32_t h, VkImageUsageFlags usage,
                                   VkImage &img, VkDeviceMemory &mem, VkImageView &view) -> bool {
                    VkImageCreateInfo ii{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
                    ii.imageType = VK_IMAGE_TYPE_2D; ii.format = VK_FORMAT_R8G8B8A8_UNORM;
                    ii.extent = {w, h, 1u}; ii.mipLevels = 1u; ii.arrayLayers = 1u;
                    ii.samples = VK_SAMPLE_COUNT_1_BIT; ii.tiling = VK_IMAGE_TILING_OPTIMAL; ii.usage = usage;
                    if (vkCreateImage_(dev, &ii, nullptr, &img) != VK_SUCCESS) return false;
                    VkMemoryRequirements req{}; vkGetImageMemoryRequirements_(dev, img, &req);
                    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, req.size,
                                            findMem(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
                    if (ai.memoryTypeIndex == UINT32_MAX || vkAllocateMemory_(dev, &ai, nullptr, &mem) != VK_SUCCESS) return false;
                    vkBindImageMemory_(dev, img, mem, 0u);
                    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
                    vi.image = img; vi.viewType = VK_IMAGE_VIEW_TYPE_2D; vi.format = VK_FORMAT_R8G8B8A8_UNORM;
                    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
                    return vkCreateImageView_(dev, &vi, nullptr, &view) == VK_SUCCESS;
                };

                constexpr uint32_t kDim = 256u;
                const VkDeviceSize readBytes = VkDeviceSize(kDim) * kDim * 4u;
                VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
                bi.size = readBytes + 16u;
                bi.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
                void *mapped = nullptr;
                VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
                sci.magFilter = sci.minFilter = VK_FILTER_LINEAR;
                sci.addressModeU = sci.addressModeV = sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
                const VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 2u};
                VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0u, 2u, 1u, &ps};

                bool okSetup = makeTex(1u, 1u, VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, dialImg, dialMem, dialView) &&
                               makeTex(1u, 1u, VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, hubImg, hubMem, hubView) &&
                               makeTex(kDim, kDim, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, rtImg, rtMem, rtView) &&
                               vkCreateSampler_(dev, &sci, nullptr, &sampler) == VK_SUCCESS &&
                               vkCreateDescriptorPool_(dev, &dpi, nullptr, &pool) == VK_SUCCESS &&
                               vkCreateBuffer_(dev, &bi, nullptr, &stg) == VK_SUCCESS;
                if (okSetup)
                {
                    VkMemoryRequirements breq{}; vkGetBufferMemoryRequirements_(dev, stg, &breq);
                    VkMemoryAllocateInfo bai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, breq.size,
                                             findMem(breq.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
                    okSetup = bai.memoryTypeIndex != UINT32_MAX &&
                              vkAllocateMemory_(dev, &bai, nullptr, &stgMem) == VK_SUCCESS &&
                              vkBindBufferMemory_(dev, stg, stgMem, 0u) == VK_SUCCESS &&
                              vkMapMemory_(dev, stgMem, 0u, VK_WHOLE_SIZE, 0u, &mapped) == VK_SUCCESS && mapped != nullptr;
                }
                if (okSetup)
                {
                    VkFramebufferCreateInfo fbi{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
                    fbi.renderPass = rp; fbi.attachmentCount = 1u; fbi.pAttachments = &rtView;
                    fbi.width = kDim; fbi.height = kDim; fbi.layers = 1u;
                    VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr,
                                                VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, ctx->queueFamily};
                    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
                    okSetup = vkCreateFramebuffer_(dev, &fbi, nullptr, &fb) == VK_SUCCESS &&
                              vkCreateCommandPool_(dev, &cpi, nullptr, &cmdPool) == VK_SUCCESS &&
                              vkCreateFence_(dev, &fci, nullptr, &fence) == VK_SUCCESS;
                    if (okSetup)
                    {
                        VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cmdPool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1u};
                        okSetup = vkAllocateCommandBuffers_(dev, &cai, &cmd) == VK_SUCCESS;
                    }
                }
                c.IsTrue(okSetup, "ui_ring_radial offscreen Vulkan resources allocated");

                if (okSetup)
                {
                    auto *u32 = static_cast<uint32_t *>(mapped);
                    u32[0] = 0xFFFFFFFFu; // solid white dial
                    u32[1] = 0x00000000u; // transparent hub

                    VkDescriptorSet sets[2]{};
                    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, pool, 2u, rLayouts};
                    c.IsTrue(vkAllocateDescriptorSets_(dev, &dsai, sets) == VK_SUCCESS, "ui_ring descriptor sets allocated");
                    const VkDescriptorImageInfo dii[2] = {
                        {sampler, dialView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                        {sampler, hubView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                    };
                    VkWriteDescriptorSet wr[2]{};
                    for (int i = 0; i < 2; ++i)
                    {
                        wr[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                        wr[i].dstSet = sets[i];
                        wr[i].descriptorCount = 1u;
                        wr[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                        wr[i].pImageInfo = &dii[i];
                    }
                    vkUpdateDescriptorSets_(dev, 2u, wr, 0u, nullptr);

                    VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
                    cbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                    vkBeginCommandBuffer_(cmd, &cbi);

                    auto prepTex = [&](VkImage img, VkDeviceSize off) {
                        VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
                        b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                        b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                        b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                        b.image = img;
                        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
                        vkCmdPipelineBarrier_(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0u, 0u, nullptr, 0u, nullptr, 1u, &b);
                        VkBufferImageCopy cp{};
                        cp.bufferOffset = off; cp.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u}; cp.imageExtent = {1u, 1u, 1u};
                        vkCmdCopyBufferToImage_(cmd, stg, img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &cp);
                        b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                        b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL; b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                        vkCmdPipelineBarrier_(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0u, 0u, nullptr, 0u, nullptr, 1u, &b);
                    };
                    prepTex(dialImg, 0u);
                    prepTex(hubImg, 4u);

                    const VkClearValue clr{{{0.0f, 0.0f, 0.0f, 0.0f}}};
                    VkRenderPassBeginInfo rbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
                    rbi.renderPass = rp; rbi.framebuffer = fb; rbi.renderArea.extent = {kDim, kDim};
                    rbi.clearValueCount = 1u; rbi.pClearValues = &clr;
                    vkCmdBeginRenderPass_(cmd, &rbi, VK_SUBPASS_CONTENTS_INLINE);

                    const VkViewport vp{0.0f, 0.0f, static_cast<float>(kDim), static_cast<float>(kDim), 0.0f, 1.0f};
                    const VkRect2D sc{{0, 0}, {kDim, kDim}};
                    vkCmdSetViewport_(cmd, 0u, 1u, &vp);
                    vkCmdSetScissor_(cmd, 0u, 1u, &sc);
                    vkCmdBindPipeline_(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, ringPipe);
                    vkCmdBindDescriptorSets_(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, ringPipeLayout, 0u, 2u, sets, 0u, nullptr);

                    struct RingPushTest
                    {
                        float rectNdc[4];
                        float centerRad[4];
                        float anim[4];
                        uint32_t flagsMisc[4];
                        uint32_t zones0[4];
                        uint32_t zones1[4];
                        uint32_t zones2[2];
                        uint32_t pad[2];
                    } push{};
                    push.rectNdc[0] = -1.0f; push.rectNdc[1] = -1.0f; push.rectNdc[2] = 1.0f; push.rectNdc[3] = 1.0f;
                    push.centerRad[0] = 128.0f; push.centerRad[1] = 128.0f; push.centerRad[2] = 108.0f; push.centerRad[3] = 0.0f;
                    push.flagsMisc[1] = 1u; // 1 zone: zStart=89.75 deg, zSweep=90.5 deg -> [89.75, 180.25] Hit arc
                    push.zones0[0] = (static_cast<uint32_t>(89.75f * 32.0f) << 17u) | (static_cast<uint32_t>(90.5f * 32.0f) << 1u);
                    vkCmdPushConstants_(cmd, ringPipeLayout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0u, sizeof(push), &push);
                    vkCmdDraw_(cmd, 6u, 1u, 0u, 0u);
                    vkCmdEndRenderPass_(cmd);

                    VkBufferImageCopy rb{};
                    rb.bufferOffset = 16u; rb.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u}; rb.imageExtent = {kDim, kDim, 1u};
                    vkCmdCopyImageToBuffer_(cmd, rtImg, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, stg, 1u, &rb);
                    VkMemoryBarrier hb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT};
                    vkCmdPipelineBarrier_(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0u, 1u, &hb, 0u, nullptr, 0u, nullptr);
                    vkEndCommandBuffer_(cmd);

                    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
                    si.commandBufferCount = 1u; si.pCommandBuffers = &cmd;
                    c.IsTrue(vkQueueSubmit_(queue, 1u, &si, fence) == VK_SUCCESS &&
                             vkWaitForFences_(dev, 1u, &fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS,
                             "ui_ring_radial Vulkan render completed");

                    const auto *px = static_cast<const uint8_t *>(mapped) + 16u;
                    auto at = [&](uint32_t x, uint32_t y) -> const uint8_t * {
                        return px + (size_t(y) * kDim + x) * 4u;
                    };
                    // At kDim=256 and r~=0.604: (193,127) is ~89.56 deg and (127,193) is ~180.44 deg (equidistant -0.19 deg
                    // outside [89.75, 180.25]), (193,110) is ~74 deg (white dial), and (174,174) is ~135 deg (amber Hit arc).
                    const uint8_t *pOut = at(193u, 110u);
                    const uint8_t *pStartFringe = at(193u, 127u);
                    const uint8_t *pEndFringe = at(127u, 193u);
                    const uint8_t *pInside = at(174u, 174u);
                    c.IsTrue(pInside[0] > pInside[2] + 40u, "Judgment Ring Hit arc renders warm amber inside arc");
                    c.IsTrue(pStartFringe[0] + 25u < pOut[0] && pEndFringe[0] + 25u < pOut[0] &&
                                 std::abs(static_cast<int>(pStartFringe[0]) - static_cast<int>(pEndFringe[0])) <= 4,
                             "ui_ring_radial applies symmetric AA and dark engraved rim across zStart and zEnd boundaries (A26)");
                }
            }

            cleanup();
        });
    });
}
