#pragma once

#include "ps2_game_ui.h"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace Rml
{
    class ElementDocument;
} // namespace Rml

namespace ps2gameui::submenus
{
    // Shared RML / asset helpers implemented in ps2_game_ui.cpp
    void appendXmlEscaped(std::string &out, std::string_view text);
    const char *triRightSrc();
    std::string hdStatusArtPathForCharId(int charId);
    std::string hdPortraitPathForCharId(int charId);
    std::string resolvePromptIconPath(int actionType, ps2input::PromptDevice dev, const uint8_t *btnMap);
    std::string buildModalRml(const SubmenuModalHud &modal, ps2input::PromptDevice dev, const uint8_t *btnMap);
    std::string buildPartyTabsRml(const std::vector<SubmenuPartyTabHud> &tabs,
                                  ps2input::PromptDevice dev,
                                  const uint8_t *btnMap,
                                  bool includeBumpers = true);

    // CSS fragments appended to the HUD stylesheet on init
    const char *statusHelpCss();
    const char *inventoryCss();
    const char *dataLibCss();

    // Signature hash & hit-rect collection for custom submenu views
    uint64_t hashCustomSubmenu(const HudSnapshot &snap, ps2input::PromptDevice dev, bool pt);
    void collectCustomSubmenuHitRects(const HudSnapshot &snap,
                                      Rml::ElementDocument *doc,
                                      float invDip,
                                      std::vector<HudHitRect> &outRects);

    // Per-domain Gothic 1913 RML builders (rendered inside #gwin-body)
    std::string buildStatusHelpViewRml(const HudSnapshot &snap,
                                       ps2input::PromptDevice dev,
                                       const uint8_t *btnMap,
                                       bool pt);
    std::string buildInventoryViewRml(const HudSnapshot &snap,
                                      ps2input::PromptDevice dev,
                                      const uint8_t *btnMap,
                                      bool pt);
    std::string buildDataLibViewRml(const HudSnapshot &snap,
                                    ps2input::PromptDevice dev,
                                    const uint8_t *btnMap,
                                    bool pt);
} // namespace ps2gameui::submenus
