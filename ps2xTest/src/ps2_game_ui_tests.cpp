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

            ps2gameui::clearVirtualFiles();
            ps2gameui::releaseRmlHost();
            ps2gameui::freeTextures();
            ps2post::resetDefaults();
        });
    });
}
