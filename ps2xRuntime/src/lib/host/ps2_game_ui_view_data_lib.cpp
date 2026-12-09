#include "ps2_game_ui_submenus.h"

#include <string>

namespace ps2gameui::submenus
{
    namespace
    {
        std::string formatSlotNumber(int index)
        {
            const int num = index + 1;
            if (num < 10)
                return "0" + std::to_string(num);
            return std::to_string(num);
        }

        std::string buildSaveLoadViewRml(const SaveLoadViewHud &sl,
                                         ps2input::PromptDevice dev,
                                         const uint8_t *btnMap,
                                         bool pt)
        {
            std::string rml = "<div class=\"sl-layout\">";
            rml += "<div class=\"sl-slots\">";
            if (sl.slots.empty())
            {
                rml += "<div class=\"sl-empty-msg\">";
                rml += pt ? "Nenhum arquivo de salvamento disponível." : "No save slots available.";
                rml += "</div>";
            }
            else
            {
                for (const auto &slot : sl.slots)
                {
                    rml += "<div";
                    if (!slot.hitId.empty())
                        rml += " id=\"" + slot.hitId + "\"";
                    rml += " class=\"sl-slot";
                    if (slot.selected)
                        rml += " sel";
                    if (slot.empty)
                        rml += " empty";
                    if (!slot.enabled)
                        rml += " dis";
                    rml += "\">";

                    rml += "<div class=\"sl-slot-left\">";
                    if (slot.selected)
                    {
                        rml += "<img class=\"gwin-tri\" src=\"";
                        rml += triRightSrc();
                        rml += "\"/>";
                    }
                    rml += "<div class=\"sl-slot-num\">";
                    rml += pt ? "ARQ " : "FILE ";
                    rml += formatSlotNumber(slot.index);
                    rml += "</div>";

                    rml += "<div class=\"sl-slot-info\">";
                    rml += "<div class=\"sl-slot-title\">";
                    const std::string titleText = slot.empty
                        ? (slot.location.empty() ? (pt ? "Espaço Vazio" : "Empty Slot") : slot.location)
                        : slot.location;
                    if (slot.selected)
                    {
                        rml += "<span class=\"uf-opt-wrap\">";
                        appendXmlEscaped(rml, titleText);
                        rml += "<shcanvas class=\"uf-sel\" kind=\"underline\"></shcanvas></span>";
                    }
                    else
                    {
                        appendXmlEscaped(rml, titleText);
                    }
                    rml += "</div>";

                    if (!slot.empty && !slot.areaTag.empty())
                    {
                        rml += "<div class=\"sl-slot-area\">";
                        appendXmlEscaped(rml, slot.areaTag);
                        rml += "</div>";
                    }
                    rml += "</div>"; // .sl-slot-info
                    rml += "</div>"; // .sl-slot-left

                    rml += "<div class=\"sl-slot-party\">";
                    if (!slot.empty)
                    {
                        for (int charId : slot.partyCharIds)
                        {
                            const std::string portraitPath = hdPortraitPathForCharId(charId);
                            if (!portraitPath.empty())
                            {
                                rml += "<div class=\"sl-portrait-frame\"><shcanvas class=\"sl-portrait-canvas\" kind=\"portrait\" src=\"";
                                appendXmlEscaped(rml, portraitPath);
                                rml += "\"></shcanvas></div>";
                            }
                        }
                    }
                    rml += "</div>"; // .sl-slot-party

                    rml += "<div class=\"sl-slot-meta\">";
                    if (!slot.empty)
                    {
                        if (!slot.playTime.empty())
                        {
                            rml += "<div class=\"sl-meta-time\">";
                            appendXmlEscaped(rml, slot.playTime);
                            rml += "</div>";
                        }
                        if (!slot.cash.empty())
                        {
                            rml += "<div class=\"sl-meta-cash\">";
                            appendXmlEscaped(rml, slot.cash);
                            rml += "</div>";
                        }
                    }
                    rml += "</div>"; // .sl-slot-meta

                    rml += "</div>"; // .sl-slot
                }
            }
            rml += "</div>"; // .sl-slots

            rml += buildModalRml(sl.modal, dev, btnMap);
            rml += "</div>"; // .sl-layout
            return rml;
        }

        std::string buildLibraryViewRml(const ListDetailViewHud &lv,
                                        ps2input::PromptDevice dev,
                                        const uint8_t *btnMap,
                                        bool pt)
        {
            std::string rml = "<div class=\"lib-layout\">";

            const auto &tabList = !lv.tabs.empty() ? lv.tabs : lv.categories;
            if (!tabList.empty())
            {
                rml += "<div class=\"lib-tabs-bar\">";
                const std::string l1 = resolvePromptIconPath(5, dev, btnMap);
                rml += "<div id=\"sub-tab-l1\" class=\"lib-bumper-btn\">";
                if (!l1.empty())
                    rml += "<img class=\"lib-bumper-img\" src=\"" + l1 + "\"/>";
                else
                    rml += "L1";
                rml += "</div>";

                rml += "<div class=\"lib-tabs-row\">";
                for (const auto &tab : tabList)
                {
                    rml += "<div";
                    if (!tab.hitId.empty())
                        rml += " id=\"" + tab.hitId + "\"";
                    rml += " class=\"lib-tab";
                    if (tab.selected)
                        rml += " active";
                    if (!tab.enabled)
                        rml += " dis";
                    rml += "\">";
                    appendXmlEscaped(rml, tab.label);
                    rml += "</div>";
                }
                rml += "</div>"; // .lib-tabs-row

                const std::string r1 = resolvePromptIconPath(8, dev, btnMap);
                rml += "<div id=\"sub-tab-r1\" class=\"lib-bumper-btn\">";
                if (!r1.empty())
                    rml += "<img class=\"lib-bumper-img\" src=\"" + r1 + "\"/>";
                else
                    rml += "R1";
                rml += "</div>";
                rml += "</div>"; // .lib-tabs-bar
            }
            if (!lv.tabs.empty() && !lv.categories.empty())
            {
                rml += "<div class=\"inv-cat-bar\">";
                for (const auto &cat : lv.categories)
                {
                    rml += "<div";
                    if (!cat.hitId.empty())
                        rml += " id=\"" + cat.hitId + "\"";
                    rml += " class=\"inv-cat-tab";
                    if (cat.selected)
                        rml += " active";
                    if (!cat.enabled)
                        rml += " dis";
                    rml += "\">";
                    appendXmlEscaped(rml, cat.label);
                    rml += "</div>";
                }
                rml += "</div>";
            }

            rml += "<div class=\"lib-main\">";

            // Left 48%: entry list inside winframe-hd
            rml += "<div class=\"lib-list-pane\">";
            if (lv.items.empty())
            {
                rml += "<div class=\"lib-empty\">";
                rml += pt ? "Nenhum registro encontrado." : "No entries available.";
                rml += "</div>";
            }
            else
            {
                for (const auto &item : lv.items)
                {
                    rml += "<div";
                    if (!item.hitId.empty())
                        rml += " id=\"" + item.hitId + "\"";
                    rml += " class=\"lib-entry";
                    if (item.selected)
                        rml += " sel";
                    if (!item.enabled)
                        rml += " dis";
                    rml += "\">";

                    rml += "<div class=\"lib-entry-main\">";
                    if (item.selected)
                    {
                        rml += "<img class=\"gwin-tri\" src=\"";
                        rml += triRightSrc();
                        rml += "\"/><span class=\"uf-opt-wrap\">";
                        appendXmlEscaped(rml, item.label);
                        rml += "<shcanvas class=\"uf-sel\" kind=\"underline\"></shcanvas></span>";
                    }
                    else
                    {
                        rml += "<span class=\"lib-entry-label\">";
                        appendXmlEscaped(rml, item.label);
                        rml += "</span>";
                    }
                    if (!item.sublabel.empty())
                    {
                        rml += "<span class=\"lib-entry-sub\">";
                        appendXmlEscaped(rml, item.sublabel);
                        rml += "</span>";
                    }
                    rml += "</div>"; // .lib-entry-main

                    if (!item.badge.empty() || !item.qty.empty())
                    {
                        rml += "<div class=\"lib-entry-right\">";
                        if (!item.badge.empty())
                        {
                            rml += "<span class=\"lib-entry-badge\">";
                            appendXmlEscaped(rml, item.badge);
                            rml += "</span>";
                        }
                        if (!item.qty.empty())
                        {
                            rml += "<span class=\"lib-entry-qty\">";
                            appendXmlEscaped(rml, item.qty);
                            rml += "</span>";
                        }
                        rml += "</div>";
                    }

                    rml += "</div>"; // .lib-entry
                }
            }
            rml += "</div>"; // .lib-list-pane

            // Right 50%: detail pane inside panel-elegant
            rml += "<div class=\"lib-detail-pane\">";
            const std::string statusArt = hdStatusArtPathForCharId(lv.detailCharId);
            if (!statusArt.empty())
            {
                rml += "<img class=\"lib-detail-art\" src=\"";
                appendXmlEscaped(rml, statusArt);
                rml += "\"/>";
            }

            rml += "<div class=\"lib-detail-content\">";
            if (!lv.detailTitle.empty())
            {
                rml += "<div class=\"lib-detail-title\">";
                appendXmlEscaped(rml, lv.detailTitle);
                rml += "</div>";
            }

            if (!lv.detailStats.empty())
            {
                rml += "<div class=\"lib-detail-stats\">";
                for (const auto &st : lv.detailStats)
                {
                    rml += "<div class=\"lib-stat-row\">";
                    rml += "<span class=\"lib-stat-k\">";
                    appendXmlEscaped(rml, st.label);
                    rml += "</span>";
                    rml += "<span class=\"lib-stat-v";
                    if (st.delta > 0)
                        rml += " up";
                    else if (st.delta < 0)
                        rml += " down";
                    rml += "\">";
                    appendXmlEscaped(rml, st.value);
                    if (!st.badge.empty())
                    {
                        rml += " ";
                        appendXmlEscaped(rml, st.badge);
                    }
                    rml += "</span></div>";
                }
                rml += "</div>"; // .lib-detail-stats
            }

            if (!lv.detailBody.empty())
            {
                const auto bodyFmt = ps2gameui::formatShTextToRml(lv.detailBody, dev, btnMap);
                rml += "<div class=\"lib-detail-body\">";
                rml += bodyFmt.rml;
                rml += "</div>";
            }
            rml += "</div>"; // .lib-detail-content
            rml += "</div>"; // .lib-detail-pane

            rml += "</div>"; // .lib-main
            rml += buildModalRml(lv.modal, dev, btnMap);
            rml += "</div>"; // .lib-layout
            return rml;
        }
    } // namespace

    const char *dataLibCss()
    {
        return R"CSS(
/* ---- SAVE / LOAD SUBMENU ---- */
.sl-layout {
  width: 100%;
  height: 100%;
  display: flex;
  flex-direction: column;
  gap: 1.2em;
  box-sizing: border-box;
  font-family: ShCinzel;
}
.sl-header-note {
  font-family: ShCormorant;
  font-size: 2.1em;
  color: #e6d7ba;
  padding: 0.3em 1.2em;
  font-effect: shadow(1dp 1dp #000000);
  flex-shrink: 0;
}
.sl-slots {
  flex: 1 1 0;
  min-height: 0;
  display: flex;
  flex-direction: column;
  gap: 1.4em;
  overflow-y: auto;
  padding: 0.4em;
  box-sizing: border-box;
}
.sl-empty-msg {
  font-family: ShCormorant;
  font-size: 2.4em;
  color: #b7ad9a;
  text-align: center;
  padding: 3.0em 1.5em;
  font-effect: shadow(1dp 1dp #000000);
}
.sl-slot {
  display: flex;
  flex-direction: row;
  align-items: center;
  justify-content: space-between;
  gap: 2.0em;
  height: 15.2em;
  padding: 1.8em 5.2em;
  box-sizing: border-box;
  background-color: transparent;
  decorator: sh-fx(save-slot-scroll);
  color: #e6dcc8;
  flex-shrink: 0;
}
.sl-slot.sel {
  color: #f2e8d4;
  background-color: #6b181844;
}
.sl-slot.empty {
  color: #8a7e6e;
}
.sl-slot.dis {
  color: #7c756a;
}
#hud-viewport.hc .sl-slot {
  decorator: none;
  background-color: #000000e8;
  border: 1.5dp #d8d0c0;
}
#hud-viewport.hc .sl-slot.sel {
  border: 2dp #ffff00;
  color: #ffff00;
}
.sl-slot-left {
  display: flex;
  flex-direction: row;
  align-items: center;
  gap: 1.6em;
  flex: 1 1 0;
  min-width: 0;
}
.sl-slot-num {
  font-family: ShCinzel;
  font-size: 1.4em;
  font-weight: bold;
  color: #ab8f5e;
  letter-spacing: 0.16em;
  flex-shrink: 0;
  font-effect: shadow(1dp 1dp #000000);
}
.sl-slot.empty .sl-slot-num {
  color: #7e7365;
}
.sl-slot-info {
  display: flex;
  flex-direction: column;
  justify-content: center;
  gap: 0.3em;
  min-width: 0;
  flex: 1 1 0;
}
.sl-slot-title {
  font-family: ShCinzel;
  font-size: 2.3em;
  font-weight: bold;
  letter-spacing: 0.06em;
  color: #f2e8d4;
  white-space: nowrap;
  overflow: hidden;
  font-effect: shadow(1dp 1dp #000000);
}
.sl-slot.empty .sl-slot-title {
  font-weight: normal;
  color: #8a7e6e;
}
.sl-slot-area {
  font-family: ShCormorant;
  font-size: 1.8em;
  color: #b8a68c;
  white-space: nowrap;
  overflow: hidden;
  font-effect: shadow(1dp 1dp #000000);
}
.sl-slot-party {
  display: flex;
  flex-direction: row;
  align-items: center;
  justify-content: center;
  gap: 1.0em;
  flex-shrink: 0;
}
.sl-portrait-frame {
  width: 6.2em;
  height: 9.6em;
  flex-shrink: 0;
}
.sl-portrait-canvas {
  display: block;
  width: 100%;
  height: 100%;
}
.sl-slot-meta {
  display: flex;
  flex-direction: column;
  align-items: flex-end;
  justify-content: center;
  gap: 0.4em;
  min-width: 18.0em;
  flex-shrink: 0;
  text-align: right;
  font-family: ShCinzel;
  font-effect: shadow(1dp 1dp #000000);
}
.sl-meta-time {
  font-size: 1.9em;
  color: #f2e8d4;
}
.sl-meta-cash {
  font-size: 1.9em;
  font-weight: bold;
  color: #e3c485;
}

/* ---- LIBRARY SUBMENU ---- */
.lib-layout {
  width: 100%;
  height: 100%;
  display: flex;
  flex-direction: column;
  gap: 1.2em;
  box-sizing: border-box;
  font-family: ShCormorant;
}
.lib-tabs-bar {
  display: flex;
  flex-direction: row;
  align-items: center;
  gap: 1.0em;
  width: 100%;
  flex-shrink: 0;
}
.lib-bumper-btn {
  display: flex;
  flex-direction: row;
  align-items: center;
  justify-content: center;
  padding: 0.2em 0.6em;
  font-family: ShCinzel;
  font-size: 1.4em;
  font-weight: bold;
  color: #e3c485;
  flex-shrink: 0;
  font-effect: shadow(1dp 1dp #000000);
}
.lib-bumper-img {
  height: 3.0em;
  width: auto;
}
.lib-tabs-row {
  display: flex;
  flex-direction: row;
  align-items: center;
  gap: 1.0em;
  flex: 1 1 0;
  min-width: 0;
  overflow: hidden;
}
.lib-tab {
  padding: 0.7em 2.0em;
  font-family: ShCinzel;
  font-size: 1.5em;
  letter-spacing: 0.12em;
  color: #d6c8ad;
  background-color: transparent;
  decorator: sh-fx(speaker-cartouche);
  white-space: nowrap;
  flex-shrink: 0;
  font-effect: shadow(1dp 1dp #000000);
}
.lib-tab.active {
  color: #f2e8d4;
  font-weight: bold;
  decorator: sh-fx(tab-active);
}
.lib-tab.dis {
  color: #7c756a;
}
#hud-viewport.hc .lib-tab {
  decorator: none;
  background-color: #000000e8;
  border: 1dp #9a9284;
}
#hud-viewport.hc .lib-tab.active {
  border: 1.5dp #ffff00;
  color: #ffff00;
}
.lib-main {
  display: flex;
  flex-direction: row;
  justify-content: space-between;
  gap: 2.4em;
  flex: 1 1 0;
  min-height: 0;
  width: 100%;
}
.lib-list-pane {
  flex: 0 0 55%;
  height: 100%;
  box-sizing: border-box;
  padding: 2.4em 3.0em;
  background-color: transparent;
  decorator: sh-fx(panel-elegant);
  display: flex;
  flex-direction: column;
  gap: 0.5em;
  overflow-y: auto;
}
.lib-detail-pane {
  flex: 1 1 0;
  height: 100%;
  box-sizing: border-box;
  padding: 2.4em 3.0em;
  background-color: transparent;
  decorator: sh-fx(panel-elegant);
  display: flex;
  flex-direction: column;
  position: relative;
  overflow: hidden;
}
#hud-viewport.hc .lib-list-pane,
#hud-viewport.hc .lib-detail-pane {
  decorator: none;
  background-color: #000000eb;
  border: 1.5dp #ffffff;
}
.lib-empty {
  font-family: ShCormorant;
  font-size: 2.2em;
  color: #b8a68c;
  padding: 2.4em 1.2em;
  text-align: center;
  font-effect: shadow(1dp 1dp #000000);
}
.lib-entry {
  width: 100%;
  box-sizing: border-box;
  display: flex;
  flex-direction: row;
  align-items: center;
  justify-content: space-between;
  gap: 1.0em;
  min-height: 4.8em;
  padding: 0.4em 1.6em;
  border-bottom: 1dp #ab8f5e20;
  font-family: ShCormorant;
  font-size: 1em;
  color: #e3c485;
  flex-shrink: 0;
  font-effect: shadow(1dp 1dp #000000);
}
.lib-entry.sel {
  color: #f2e8d4;
  font-weight: bold;
  background-color: #6b1818cc;
  border: 1dp #dac08aa6;
}
.lib-entry.dis {
  color: #7c756a;
}
#hud-viewport.hc .lib-entry.sel {
  color: #ffff00;
}
.lib-entry-main {
  display: flex;
  flex-direction: row;
  align-items: center;
  gap: 0.6em;
  flex: 1 1 auto;
  min-width: 0;
  font-size: 2.2em;
  white-space: nowrap;
  overflow: hidden;
}
.lib-entry-label {
  white-space: nowrap;
  overflow: hidden;
}
.lib-entry-sub {
  font-size: 0.82em;
  color: #b8a68c;
  margin-left: 0.6em;
}
.lib-entry-right {
  display: flex;
  flex-direction: row;
  align-items: center;
  gap: 1.0em;
  flex-shrink: 0;
}
.lib-entry-badge {
  font-family: ShCinzel;
  font-size: 1.4em;
  color: #e3c485;
}
.lib-entry-qty {
  font-family: ShCinzel;
  font-size: 1.5em;
  color: #f2e8d4;
}
.lib-detail-art {
  position: absolute;
  right: 2.5%;
  bottom: 2%;
  height: 76%;
  width: auto;
  z-index: 1;
}
.lib-detail-content {
  position: relative;
  z-index: 2;
  display: flex;
  flex-direction: column;
  gap: 1.2em;
  flex: 1 1 0;
  min-height: 0;
  overflow-y: auto;
}
.lib-detail-title {
  font-family: ShCinzel;
  font-size: 2.6em;
  font-weight: bold;
  letter-spacing: 0.10em;
  color: #f2e8d4;
  padding-bottom: 0.5em;
  border-bottom: 1dp #ab8f5e55;
  font-effect: shadow(1dp 1dp #000000);
  flex-shrink: 0;
}
.lib-detail-stats {
  display: flex;
  flex-direction: row;
  flex-wrap: wrap;
  gap: 0.8em 4%;
  flex-shrink: 0;
}
.lib-stat-row {
  width: 48%;
  display: flex;
  flex-direction: row;
  align-items: center;
  justify-content: space-between;
  font-family: ShCinzel;
  font-size: 1.5em;
  padding: 0.3em 0;
  border-bottom: 1dp #ab8f5e28;
  font-effect: shadow(1dp 1dp #000000);
}
.lib-stat-k {
  color: #ab8f5e;
}
.lib-stat-v {
  color: #f2e8d4;
  font-weight: bold;
}
.lib-stat-v.up {
  color: #7ee08f;
}
.lib-stat-v.down {
  color: #ff6e5a;
}
.lib-detail-body {
  font-family: ShCormorant;
  font-size: 2.1em;
  line-height: 1.42;
  color: #f2e8d4;
  white-space: pre-wrap;
  font-effect: shadow(1dp 1dp #000000);
}

/* ---- 5-SLICE UNDERLINE OVERRIDES FOR SAVE/LOAD & LIBRARY ---- */
.sl-slot .uf-opt-wrap,
.lib-entry .uf-opt-wrap {
  padding-bottom: 0.25em;
}
.sl-slot .uf-sel,
.lib-entry .uf-sel {
  min-width: 6.0em;
  height: 1.0em;
  margin-top: 0;
}
)CSS";
    }

    std::string buildDataLibViewRml(const HudSnapshot &snap,
                                    ps2input::PromptDevice dev,
                                    const uint8_t *btnMap,
                                    bool pt)
    {
        switch (snap.activeSubmenu)
        {
        case SubmenuKind::SaveLoad:
            return buildSaveLoadViewRml(snap.saveLoadView, dev, btnMap, pt);
        case SubmenuKind::Library:
            return buildLibraryViewRml(snap.listDetailView, dev, btnMap, pt);
        default:
            return {};
        }
    }
} // namespace ps2gameui::submenus
