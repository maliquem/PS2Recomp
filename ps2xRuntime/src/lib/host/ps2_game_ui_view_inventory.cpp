#include "ps2_game_ui_submenus.h"

#include <algorithm>
#include <cstdio>
#include <string>

namespace ps2gameui::submenus
{
    namespace
    {
        std::string formatPct(int cur, int mx)
        {
            const float pct = (mx > 0) ? std::clamp(100.0f * static_cast<float>(cur) / static_cast<float>(mx), 0.0f, 100.0f) : 0.0f;
            char buf[24];
            std::snprintf(buf, sizeof(buf), "%.1f", pct);
            return std::string(buf);
        }

        void appendSelectedLabelRml(std::string &rml, std::string_view text, bool selected)
        {
            if (selected)
            {
                rml += "<img class=\"gwin-tri\" src=\"";
                rml += triRightSrc();
                rml += "\"/><span class=\"uf-opt-wrap\">";
                appendXmlEscaped(rml, text);
                rml += "<shcanvas class=\"uf-sel\" kind=\"underline\"></shcanvas></span>";
            }
            else
            {
                appendXmlEscaped(rml, text);
            }
        }

        void appendListRowRml(std::string &rml, const SubmenuEntryHud &entry, const char *extraClass = nullptr)
        {
            rml += "<div";
            if (!entry.hitId.empty())
            {
                rml += " id=\"";
                appendXmlEscaped(rml, entry.hitId);
                rml += "\"";
            }
            rml += " class=\"inv-row";
            if (extraClass && extraClass[0] != '\0')
            {
                rml += " ";
                rml += extraClass;
            }
            if (entry.selected)
                rml += " sel";
            if (!entry.enabled)
                rml += " dis";
            rml += "\">";

            rml += "<div class=\"inv-row-main\">";
            if (!entry.badge.empty())
            {
                rml += "<span class=\"inv-row-badge\">";
                appendXmlEscaped(rml, entry.badge);
                rml += "</span>";
            }
            rml += "<span class=\"inv-row-label\">";
            appendSelectedLabelRml(rml, entry.label, entry.selected);
            rml += "</span>";
            if (!entry.sublabel.empty())
            {
                rml += "<span class=\"inv-row-sub\">";
                appendXmlEscaped(rml, entry.sublabel);
                rml += "</span>";
            }
            rml += "</div>";

            if (!entry.qty.empty() || !entry.cost.empty())
            {
                rml += "<div class=\"inv-row-meta\">";
                if (!entry.qty.empty())
                {
                    rml += "<span class=\"inv-row-qty\">";
                    appendXmlEscaped(rml, entry.qty);
                    rml += "</span>";
                }
                if (!entry.cost.empty())
                {
                    rml += "<span class=\"inv-row-cost\">";
                    appendXmlEscaped(rml, entry.cost);
                    rml += "</span>";
                }
                rml += "</div>";
            }

            rml += "</div>";
        }

        void appendGaugeRowRml(std::string &rml, const char *lbl, int rowIdx, int cur, int mx)
        {
            rml += "<div class=\"inv-gauge-row\"><span class=\"inv-gauge-lbl\">";
            rml += lbl;
            rml += "</span><shcanvas class=\"inv-gauge-bar\" kind=\"slash-bars\" row=\"";
            rml += std::to_string(rowIdx);
            rml += "\" pct=\"";
            rml += formatPct(cur, mx);
            rml += "\"></shcanvas><span class=\"inv-gauge-val\">";
            rml += std::to_string(std::max(0, cur)) + " / " + std::to_string(std::max(0, mx));
            rml += "</span></div>";
        }

        std::string buildTopTabStripRml(const std::vector<SubmenuEntryHud> &tabs,
                                        ps2input::PromptDevice dev,
                                        const uint8_t *btnMap,
                                        bool includeBumpers)
        {
            if (tabs.empty())
                return {};
            std::string rml = "<div class=\"inv-tabs-bar\">";
            if (includeBumpers)
            {
                const std::string l1 = resolvePromptIconPath(5, dev, btnMap);
                rml += "<div id=\"sub-tab-l1\" class=\"sub-bumper-btn\">";
                if (!l1.empty())
                    rml += "<img class=\"sub-bumper-img\" src=\"" + l1 + "\"/>";
                else
                    rml += "L1";
                rml += "</div>";
            }
            for (const auto &tab : tabs)
            {
                rml += "<div";
                if (!tab.hitId.empty())
                {
                    rml += " id=\"";
                    appendXmlEscaped(rml, tab.hitId);
                    rml += "\"";
                }
                rml += " class=\"inv-tab";
                if (tab.selected)
                    rml += " active";
                if (!tab.enabled)
                    rml += " dis";
                rml += "\">";
                appendXmlEscaped(rml, tab.label);
                rml += "</div>";
            }
            if (includeBumpers)
            {
                const std::string r1 = resolvePromptIconPath(8, dev, btnMap);
                rml += "<div id=\"sub-tab-r1\" class=\"sub-bumper-btn\">";
                if (!r1.empty())
                    rml += "<img class=\"sub-bumper-img\" src=\"" + r1 + "\"/>";
                else
                    rml += "R1";
                rml += "</div>";
            }
            rml += "</div>";
            return rml;
        }

        std::string buildTargetCardsRml(const std::vector<SubmenuPartyTabHud> &targets, bool pt)
        {
            std::string rml = "<div class=\"inv-target-hdr\">";
            rml += pt ? "Selecionar Alvo" : "Select Target";
            rml += "</div><div class=\"inv-target-list\">";
            for (const auto &t : targets)
            {
                rml += "<div";
                if (!t.hitId.empty())
                {
                    rml += " id=\"";
                    appendXmlEscaped(rml, t.hitId);
                    rml += "\"";
                }
                rml += " class=\"inv-target-card";
                if (t.selected)
                    rml += " sel";
                if (t.picked)
                    rml += " picked";
                if (!t.active)
                    rml += " dis";
                rml += "\">";

                const std::string portraitPath = !t.portraitPath.empty() ? t.portraitPath : hdPortraitPathForCharId(t.charId);
                rml += "<div class=\"inv-target-portrait-holder\">";
                if (!portraitPath.empty())
                {
                    rml += "<shcanvas class=\"inv-target-portrait-canvas\" kind=\"portrait\" src=\"";
                    appendXmlEscaped(rml, portraitPath);
                    rml += "\"></shcanvas>";
                }
                rml += "</div>";

                rml += "<div class=\"inv-target-stats\">";
                rml += "<div class=\"inv-target-head\"><span class=\"inv-target-name\">";
                if (t.selected)
                {
                    rml += "<img class=\"gwin-tri\" src=\"";
                    rml += triRightSrc();
                    rml += "\"/>";
                }
                appendXmlEscaped(rml, t.name.empty() ? "---" : t.name);
                rml += "</span>";
                if (t.level > 0)
                    rml += "<span class=\"inv-target-lv\">Lv. " + std::to_string(t.level) + "</span>";
                rml += "</div>";

                appendGaugeRowRml(rml, "HP", 0, t.hp, t.maxHp);
                appendGaugeRowRml(rml, "MP", 1, t.mp, t.maxMp);
                appendGaugeRowRml(rml, "SP", 2, t.sp, t.maxSp);

                rml += "</div></div>";
            }
            rml += "</div>";
            return rml;
        }

        std::string buildListDetailRml(const HudSnapshot &snap,
                                       ps2input::PromptDevice dev,
                                       const uint8_t *btnMap,
                                       bool pt)
        {
            const auto &v = snap.listDetailView;
            const bool isSpSkill = (snap.activeSubmenu == SubmenuKind::SpSkill);

            std::string rml = "<div class=\"inv-layout\">";
            rml += buildTopTabStripRml(v.tabs, dev, btnMap, isSpSkill);

            if (!v.categories.empty())
            {
                rml += "<div class=\"inv-cat-bar\">";
                for (const auto &cat : v.categories)
                {
                    rml += "<div";
                    if (!cat.hitId.empty())
                    {
                        rml += " id=\"";
                        appendXmlEscaped(rml, cat.hitId);
                        rml += "\"";
                    }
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

            rml += "<div class=\"inv-main\">";

            // Left 60.2% panel-elegant scrollable list
            rml += "<div class=\"inv-left-pane\">";
            rml += "<div class=\"inv-section-hdr\"><span>";
            rml += isSpSkill ? (pt ? "HABILIDADE" : "SKILL") : (pt ? "NOME DO ITEM" : "ITEM NAME");
            rml += "</span><span>";
            rml += isSpSkill ? "MP" : (pt ? "QTD" : "QTY");
            rml += "</span></div>";
            rml += "<div class=\"inv-list-scroll\">";
            if (v.items.empty())
            {
                rml += "<div class=\"inv-empty\">";
                rml += isSpSkill ? (pt ? "Nenhuma habilidade" : "No skills")
                                 : (pt ? "Nenhum item" : "No items");
                rml += "</div>";
            }
            else
            {
                for (const auto &it : v.items)
                    appendListRowRml(rml, it);
            }
            rml += "</div></div>";

            // Right 38% panel-elegant detail or target pane
            rml += "<div class=\"inv-right-pane\">";
            rml += "<div class=\"inv-det-head\">";
            rml += pt ? "DETALHES" : "DETAILS";
            rml += "</div>";
            if (v.targetActive && !v.targets.empty())
            {
                rml += buildTargetCardsRml(v.targets, pt);
            }
            else
            {
                if (v.detailCharId >= 0)
                {
                    const std::string pPath = hdPortraitPathForCharId(v.detailCharId);
                    if (!pPath.empty())
                    {
                        rml += "<div class=\"inv-detail-portrait-row\"><div class=\"inv-detail-portrait-holder\">";
                        rml += "<shcanvas class=\"inv-target-portrait-canvas\" kind=\"portrait\" src=\"";
                        appendXmlEscaped(rml, pPath);
                        rml += "\"></shcanvas></div></div>";
                    }
                }
                if (!v.detailTitle.empty())
                {
                    rml += "<div class=\"inv-detail-title\">";
                    appendXmlEscaped(rml, v.detailTitle);
                    rml += "</div>";
                }
                if (!v.detailBody.empty())
                {
                    const auto fmt = ps2gameui::formatShTextToRml(v.detailBody, dev, btnMap);
                    rml += "<div class=\"inv-detail-body\">";
                    rml += fmt.rml;
                    rml += "</div>";
                }
                if (!v.detailStats.empty())
                {
                    rml += "<div class=\"inv-detail-stats\">";
                    for (const auto &st : v.detailStats)
                    {
                        rml += "<div class=\"inv-kv-row\">";
                        rml += "<span class=\"inv-kv-lbl\">";
                        appendXmlEscaped(rml, st.label);
                        rml += "</span><span class=\"inv-kv-val";
                        if (st.delta > 0)
                            rml += " eq-diff-up";
                        else if (st.delta < 0)
                            rml += " eq-diff-dn";
                        rml += "\">";
                        appendXmlEscaped(rml, st.value);
                        if (!st.badge.empty())
                        {
                            rml += " <span class=\"inv-kv-badge\">";
                            appendXmlEscaped(rml, st.badge);
                            rml += "</span>";
                        }
                        rml += "</span></div>";
                    }
                    rml += "</div>";
                }
            }
            rml += "</div></div>";

            rml += buildModalRml(v.modal, dev, btnMap);
            rml += "</div>";
            return rml;
        }

        std::string buildEquipmentRml(const HudSnapshot &snap,
                                      ps2input::PromptDevice dev,
                                      const uint8_t *btnMap,
                                      bool pt)
        {
            const auto &ev = snap.equipmentView;
            std::string rml = "<div class=\"inv-layout\">";

            rml += buildPartyTabsRml(ev.partyTabs, dev, btnMap, true);

            if (!ev.actions.empty())
            {
                rml += "<div class=\"inv-eq-actions\">";
                for (const auto &act : ev.actions)
                {
                    rml += "<div";
                    if (!act.hitId.empty())
                    {
                        rml += " id=\"";
                        appendXmlEscaped(rml, act.hitId);
                        rml += "\"";
                    }
                    rml += " class=\"inv-eq-action";
                    if (act.selected)
                        rml += " sel";
                    if (!act.enabled)
                        rml += " dis";
                    rml += "\">";
                    appendSelectedLabelRml(rml, act.label, act.selected);
                    rml += "</div>";
                }
                rml += "</div>";
            }

            rml += "<div class=\"inv-main\">";

            // Left 58%: Equipped slots OR candidate items list
            rml += "<div class=\"inv-left-pane\"><div class=\"inv-list-scroll\">";
            if (!ev.candidatesActive)
            {
                rml += "<div class=\"inv-section-hdr\">";
                rml += pt ? "Equipamento Atual" : "Equipped";
                rml += "</div>";
                if (ev.slots.empty())
                {
                    rml += "<div class=\"inv-empty\">";
                    rml += pt ? "Nenhum espaço" : "No slots";
                    rml += "</div>";
                }
                else
                {
                    for (const auto &slot : ev.slots)
                        appendListRowRml(rml, slot, "inv-eq-slot");
                }
            }
            else
            {
                rml += "<div class=\"inv-section-hdr\">";
                rml += pt ? "Selecionar Equipamento" : "Select Equipment";
                rml += "</div>";
                if (ev.candidates.empty())
                {
                    rml += "<div class=\"inv-empty\">";
                    rml += pt ? "Nenhum equipamento compatível" : "No compatible gear";
                    rml += "</div>";
                }
                else
                {
                    for (const auto &cand : ev.candidates)
                        appendListRowRml(rml, cand);
                }
            }
            rml += "</div></div>";

            // Right 40%: Stat comparison panel
            rml += "<div class=\"inv-right-pane\">";
            rml += "<div class=\"inv-detail-title\">";
            if (!ev.name.empty())
            {
                appendXmlEscaped(rml, ev.name);
                rml += pt ? " · Comparação" : " · Stats";
            }
            else
            {
                rml += pt ? "Comparação de Atributos" : "Stat Comparison";
            }
            rml += "</div>";

            if (ev.statDiffs.empty())
            {
                rml += "<div class=\"inv-empty\">";
                rml += pt ? "Sem alterações" : "No stat changes";
                rml += "</div>";
            }
            else
            {
                rml += "<div class=\"inv-eq-diffs\">";
                for (const auto &diff : ev.statDiffs)
                {
                    const char *diffClass = (diff.delta > 0)   ? "eq-diff-up"
                                            : (diff.delta < 0) ? "eq-diff-dn"
                                                               : "eq-diff-eq";
                    rml += "<div class=\"inv-eq-diff-row\">";
                    rml += "<span class=\"inv-kv-lbl\">";
                    appendXmlEscaped(rml, diff.label);
                    rml += "</span><span class=\"inv-eq-diff-val ";
                    rml += diffClass;
                    rml += "\">";
                    appendXmlEscaped(rml, diff.value);
                    if (!diff.badge.empty())
                    {
                        rml += " <span class=\"inv-kv-badge\">";
                        appendXmlEscaped(rml, diff.badge);
                        rml += "</span>";
                    }
                    rml += "</span></div>";
                }
                rml += "</div>";
            }
            rml += "</div></div></div>";
            return rml;
        }
    } // namespace

    const char *inventoryCss()
    {
        return R"CSS(
/* ================= INVENTORY / EQUIPMENT / SP SKILL ================= */
.inv-layout {
  display: flex;
  flex-direction: column;
  width: 100%;
  height: 100%;
  gap: 1.2em;
  box-sizing: border-box;
  font-family: ShCormorant;
}
.inv-tabs-bar {
  flex: 0 0 auto;
  display: flex;
  flex-direction: row;
  align-items: center;
  justify-content: center;
  gap: 0.8em;
  padding: 0.2em 0.4em;
}
.inv-cat-bar {
  flex: 0 0 auto;
  display: flex;
  flex-direction: row;
  align-items: center;
  justify-content: flex-start;
  gap: 0.8em;
  padding: 0 0.4em;
}
.inv-tab,
.inv-cat-tab {
  flex: 0 0 auto;
  min-width: 14.0em;
  text-align: center;
  padding: 0.7em 3.6em;
  font-family: ShCinzel;
  font-size: 1.5em;
  letter-spacing: 0.12em;
  color: #d6c8ad;
  decorator: sh-fx(speaker-cartouche);
  font-effect: shadow(1dp 1dp #000000);
}
.inv-tab.active,
.inv-cat-tab.active {
  color: #f2e8d4;
  font-weight: bold;
  decorator: sh-fx(tab-active);
}
.inv-tab.dis,
.inv-cat-tab.dis {
  color: #7c756a;
}
#hud-viewport.hc .inv-tab,
#hud-viewport.hc .inv-cat-tab {
  decorator: none;
  background-color: #000000ee;
  border: 1dp #ffffff;
  color: #ffffff;
}
#hud-viewport.hc .inv-tab.active,
#hud-viewport.hc .inv-cat-tab.active {
  color: #ffff00;
  border: 1.5dp #ffff00;
}

.inv-eq-actions {
  flex: 0 0 auto;
  display: flex;
  flex-direction: row;
  align-items: center;
  justify-content: flex-start;
  gap: 1.4em;
  padding: 0.8em 2.2em;
  decorator: sh-fx(panel-elegant);
}
.inv-eq-action {
  flex: 0 0 auto;
  padding: 0.4em 1.4em;
  font-family: ShCinzel;
  font-size: 1.6em;
  letter-spacing: 0.10em;
  color: #e3c485;
  font-effect: shadow(1dp 1dp #000000);
}
.inv-eq-action.sel {
  color: #f2e8d4;
  font-weight: bold;
}
.inv-eq-action.dis {
  color: #7c756a;
}

.inv-main {
  flex: 1 1 0;
  min-height: 0;
  display: flex;
  flex-direction: row;
  align-items: stretch;
  gap: 2.4em;
}
.inv-left-pane {
  flex: 0 0 60.2%;
  min-height: 0;
  display: flex;
  flex-direction: column;
  box-sizing: border-box;
  padding: 2.4em 3.0em;
  decorator: sh-fx(panel-elegant);
}
.inv-right-pane {
  flex: 1 1 0;
  min-width: 0;
  min-height: 0;
  display: flex;
  flex-direction: column;
  box-sizing: border-box;
  padding: 2.4em 3.0em;
  decorator: sh-fx(panel-elegant);
  overflow-y: auto;
}
#hud-viewport.hc .inv-left-pane,
#hud-viewport.hc .inv-right-pane,
#hud-viewport.hc .inv-eq-actions {
  decorator: none;
  background-color: #000000ee;
  border: 1.5dp #ffffff;
}

.inv-list-scroll {
  width: 100%;
  flex: 1 1 0;
  min-height: 0;
  display: flex;
  flex-direction: column;
  gap: 0.5em;
  overflow-y: auto;
  padding-right: 0.6em;
}
.inv-section-hdr {
  width: 100%;
  box-sizing: border-box;
  flex: 0 0 auto;
  display: flex;
  flex-direction: row;
  justify-content: space-between;
  align-items: center;
  font-family: ShCinzel;
  font-size: 1.4em;
  font-weight: bold;
  letter-spacing: 0.18em;
  color: #ab8f5e;
  padding: 0 1.2em 0.8em 1.2em;
  border-bottom: 1dp #ab8f5e4d;
  margin-bottom: 0.8em;
}
.inv-det-head {
  flex: 0 0 auto;
  font-family: ShCinzel;
  font-size: 1.4em;
  font-weight: bold;
  letter-spacing: 0.20em;
  color: #ab8f5e;
  text-align: center;
  padding-bottom: 0.8em;
  margin-bottom: 1.0em;
  border-bottom: 1dp #ab8f5e4d;
}
.inv-row {
  width: 100%;
  box-sizing: border-box;
  flex: 0 0 auto;
  min-height: 5.4em;
  display: flex;
  flex-direction: row;
  align-items: center;
  justify-content: space-between;
  gap: 1.2em;
  padding: 0.4em 1.6em 0.4em 1.6em;
  border-bottom: 1dp #ab8f5e20;
  font-family: ShCormorant;
  font-size: 1em;
  color: #e3c485;
  font-effect: shadow(1dp 1dp #000000);
}
.inv-row.sel {
  color: #f2e8d4;
  font-weight: bold;
  background-color: #6b1818cc;
  border: 1dp #dac08aa6;
}
.inv-row.dis {
  color: #7c756a;
}
.inv-row.sel.dis {
  color: #dfd0b8;
}
#hud-viewport.hc .inv-row { color: #ffffff; }
#hud-viewport.hc .inv-row.sel { color: #ffff00; background-color: #222200; }

.inv-row-main {
  flex: 1 1 auto;
  min-width: 0;
  display: flex;
  flex-direction: row;
  align-items: center;
  gap: 0.8em;
  overflow: hidden;
}
.inv-row-badge {
  flex: 0 0 auto;
  padding: 0.2em 0.8em;
  font-family: ShCinzel;
  font-size: 1.3em;
  letter-spacing: 0.10em;
  color: #e3c485;
  background-color: #1f1912cc;
  border: 1dp #ab8f5e88;
}
.inv-row-label {
  flex: 1 1 auto;
  min-width: 0;
  display: block;
  font-size: 2.3em;
  white-space: nowrap;
  overflow: hidden;
}
.inv-row-sub {
  flex: 0 1 auto;
  font-size: 1.9em;
  color: #b8a68c;
  white-space: nowrap;
  overflow: hidden;
}
.inv-row-meta {
  flex: 0 0 auto;
  display: flex;
  flex-direction: row;
  align-items: baseline;
  gap: 1.2em;
  text-align: right;
  white-space: nowrap;
}
.inv-row-qty {
  color: #f2e8d4;
  font-family: ShCinzel;
  font-weight: bold;
  font-size: 2.0em;
  white-space: nowrap;
}
.inv-row-cost {
  color: #79c9d8;
  font-family: ShCinzel;
  font-weight: bold;
  font-size: 2.0em;
  white-space: nowrap;
}
.inv-row .uf-opt-wrap,
.inv-eq-action .uf-opt-wrap,
.sub-modal-opt .uf-opt-wrap {
  display: inline-block;
  position: relative;
  padding-bottom: 0.35em;
}
.inv-row .uf-sel,
.inv-eq-action .uf-sel,
.sub-modal-opt .uf-sel {
  position: absolute;
  left: 0;
  right: 0;
  bottom: -0.25em;
  width: auto;
  min-width: 0;
  height: 0.65em;
  margin-top: 0;
}

.inv-empty {
  padding: 2.0em 1.0em;
  color: #b8a68c;
  font-family: ShCormorant;
  font-size: 2.2em;
  text-align: center;
}

.inv-detail-portrait-row {
  flex: 0 0 auto;
  display: flex;
  flex-direction: row;
  justify-content: center;
  margin-bottom: 1.2em;
}
.inv-detail-portrait-holder {
  width: 14.0em;
  height: 22.0em;
}
.inv-detail-title {
  flex: 0 0 auto;
  font-family: ShCinzel;
  font-size: 2.6em;
  font-weight: bold;
  letter-spacing: 0.10em;
  color: #f2e8d4;
  padding-bottom: 0.4em;
  margin-bottom: 0.6em;
  border-bottom: 1dp #ab8f5e55;
  font-effect: shadow(1dp 1dp #000000);
}
.inv-detail-body {
  flex: 0 0 auto;
  font-family: ShCormorant;
  font-size: 2.2em;
  line-height: 1.38;
  color: #f2e8d4;
  margin-bottom: 1.2em;
  font-effect: shadow(1dp 1dp #000000);
}
.inv-detail-stats,
.inv-eq-diffs {
  flex: 0 0 auto;
  display: flex;
  flex-direction: column;
  gap: 0.6em;
}
.inv-kv-row,
.inv-eq-diff-row {
  display: flex;
  flex-direction: row;
  align-items: baseline;
  justify-content: space-between;
  gap: 1.0em;
  padding: 0.4em 1.2em;
  background-color: #0c0a0c73;
  border-bottom: 1dp #ab8f5e24;
  font-family: ShCinzel;
  font-size: 1.5em;
}
.inv-kv-lbl {
  color: #ab8f5e;
}
.inv-kv-val,
.inv-eq-diff-val {
  color: #f2e8d4;
  font-weight: bold;
  text-align: right;
}
.inv-kv-badge {
  font-size: 0.85em;
  color: #b8a68c;
}
.eq-diff-up { color: #7ee08f; }
.eq-diff-dn { color: #ff6e5a; }
.eq-diff-eq { color: #e3c485; }

/* Target party cards inside right pane */
.inv-target-hdr {
  flex: 0 0 auto;
  font-family: ShCinzel;
  font-size: 1.8em;
  font-weight: bold;
  letter-spacing: 0.14em;
  color: #e3c485;
  padding-bottom: 0.5em;
  margin-bottom: 0.8em;
  border-bottom: 1dp #ab8f5e55;
}
.inv-target-list {
  flex: 1 1 0;
  min-height: 0;
  display: flex;
  flex-direction: column;
  gap: 1.0em;
  overflow-y: auto;
}
.inv-target-card {
  flex: 0 0 auto;
  display: flex;
  flex-direction: row;
  align-items: center;
  gap: 1.4em;
  padding: 1.4em 2.2em;
  decorator: sh-fx(party-banner-scroll);
}
.inv-target-card.sel {
  background-color: #6b181844;
}
.inv-target-card.picked {
  border: 1dp #f2e8d4;
}
.inv-target-card.dis {
  color: #7c756a;
}
.inv-target-portrait-holder {
  flex: 0 0 auto;
  width: 7.4em;
  height: 11.8em;
}
.inv-target-portrait-canvas {
  display: block;
  width: 100%;
  height: 100%;
}
.inv-target-stats {
  flex: 1 1 0;
  min-width: 0;
  display: flex;
  flex-direction: column;
  gap: 0.4em;
  font-family: ShCinzel;
}
.inv-target-head {
  display: flex;
  flex-direction: row;
  justify-content: space-between;
  align-items: baseline;
  margin-bottom: 0.2em;
}
.inv-target-name {
  color: #f2e8d4;
  font-weight: bold;
  font-size: 1.9em;
}
.inv-target-lv {
  color: #e3c485;
  font-size: 1.5em;
}
.inv-gauge-row {
  display: flex;
  flex-direction: row;
  align-items: center;
  gap: 0.8em;
}
.inv-gauge-lbl {
  width: 2.8em;
  font-size: 1.4em;
  font-weight: bold;
  color: #e3c485;
}
.inv-gauge-bar {
  flex: 1 1 0;
  height: 2.4em;
}
.inv-gauge-val {
  width: 8.6em;
  text-align: right;
  font-size: 1.4em;
  color: #f2e8d4;
}

)CSS";
    }

    std::string buildInventoryViewRml(const HudSnapshot &snap,
                                      ps2input::PromptDevice dev,
                                      const uint8_t *btnMap,
                                      bool pt)
    {
        if (snap.activeSubmenu == SubmenuKind::Equipment)
            return buildEquipmentRml(snap, dev, btnMap, pt);

        return buildListDetailRml(snap, dev, btnMap, pt);
    }
} // namespace ps2gameui::submenus
