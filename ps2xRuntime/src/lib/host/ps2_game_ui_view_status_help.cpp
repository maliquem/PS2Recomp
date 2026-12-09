#include "ps2_game_ui_submenus.h"

#include <RmlUi/Core.h>

#include <algorithm>
#include <cstdio>
#include <string>
#include <string_view>

namespace
{
    uint64_t hashCombine(uint64_t h, uint64_t v)
    {
        h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        return h;
    }

    uint64_t hashString(uint64_t h, std::string_view s)
    {
        h = hashCombine(h, s.size());
        for (unsigned char c : s)
            h = hashCombine(h, c);
        return h;
    }

    uint64_t hashKeyVal(uint64_t h, const ps2gameui::SubmenuKeyValHud &kv)
    {
        h = hashString(h, kv.label);
        h = hashString(h, kv.value);
        h = hashString(h, kv.badge);
        h = hashCombine(h, static_cast<uint64_t>(kv.delta + 16));
        return h;
    }

    uint64_t hashEntry(uint64_t h, const ps2gameui::SubmenuEntryHud &e)
    {
        h = hashString(h, e.label);
        h = hashString(h, e.sublabel);
        h = hashString(h, e.qty);
        h = hashString(h, e.cost);
        h = hashString(h, e.desc);
        h = hashString(h, e.badge);
        h = hashString(h, e.hitId);
        h = hashCombine(h, (e.selected ? 1u : 0u) | (e.enabled ? 2u : 0u));
        h = hashCombine(h, e.rgba);
        return h;
    }

    uint64_t hashPartyTab(uint64_t h, const ps2gameui::SubmenuPartyTabHud &t)
    {
        h = hashCombine(h, static_cast<uint64_t>(t.charId + 16));
        h = hashString(h, t.name);
        h = hashCombine(h, (t.active ? 1u : 0u) |
                               (t.frontRow ? 2u : 0u) |
                               (t.selected ? 4u : 0u) |
                               (t.picked ? 8u : 0u));
        h = hashCombine(h, static_cast<uint64_t>(t.hp));
        h = hashCombine(h, static_cast<uint64_t>(t.maxHp));
        h = hashCombine(h, static_cast<uint64_t>(t.mp));
        h = hashCombine(h, static_cast<uint64_t>(t.maxMp));
        h = hashCombine(h, static_cast<uint64_t>(t.sp));
        h = hashCombine(h, static_cast<uint64_t>(t.maxSp));
        h = hashCombine(h, static_cast<uint64_t>(t.level));
        h = hashString(h, t.hitId);
        h = hashString(h, t.portraitPath);
        return h;
    }

    uint64_t hashModal(uint64_t h, const ps2gameui::SubmenuModalHud &m)
    {
        h = hashCombine(h, m.active ? 1u : 0u);
        if (!m.active)
            return h;
        h = hashString(h, m.prompt);
        h = hashCombine(h, m.options.size());
        for (const auto &opt : m.options)
            h = hashEntry(h, opt);
        return h;
    }

    template <typename T, typename Fn>
    uint64_t hashVec(uint64_t h, const std::vector<T> &vec, Fn fn)
    {
        h = hashCombine(h, vec.size());
        for (const auto &item : vec)
            h = fn(h, item);
        return h;
    }

    float calcGaugePct(int cur, int mx)
    {
        if (mx <= 0)
            return 0.0f;
        return std::clamp(100.0f * static_cast<float>(cur) / static_cast<float>(mx), 0.0f, 100.0f);
    }

    void appendSlashGaugeRow(std::string &rml,
                             const char *rowClass,
                             const char *lblClass,
                             const char *barClass,
                             const char *valClass,
                             const char *label,
                             int rowIdx,
                             int cur,
                             int mx)
    {
        char pctBuf[24];
        std::snprintf(pctBuf, sizeof(pctBuf), "%.1f", calcGaugePct(cur, mx));
        rml += "<div class=\"";
        rml += rowClass;
        rml += "\"><span class=\"";
        rml += lblClass;
        rml += "\">";
        rml += label;
        rml += "</span><shcanvas class=\"";
        rml += barClass;
        rml += "\" kind=\"slash-bars\" row=\"";
        rml += std::to_string(rowIdx);
        rml += "\" pct=\"";
        rml += pctBuf;
        rml += "\"></shcanvas><span class=\"";
        rml += valClass;
        rml += "\">";
        rml += std::to_string(std::max(0, cur));
        rml += " / ";
        rml += std::to_string(std::max(0, mx));
        rml += "</span></div>";
    }

    void appendKeyValRow(std::string &rml,
                         const ps2gameui::SubmenuKeyValHud &kv,
                         const char *rowClass)
    {
        rml += "<div class=\"";
        rml += rowClass;
        rml += "\"><span class=\"st-k\">";
        ps2gameui::submenus::appendXmlEscaped(rml, kv.label);
        rml += "</span><span class=\"st-v";
        if (kv.delta > 0)
            rml += " up";
        else if (kv.delta < 0)
            rml += " down";
        rml += "\">";
        ps2gameui::submenus::appendXmlEscaped(rml, kv.value);
        if (!kv.badge.empty())
        {
            rml += " <span class=\"st-kv-badge\">";
            ps2gameui::submenus::appendXmlEscaped(rml, kv.badge);
            rml += "</span>";
        }
        rml += "</span></div>";
    }

    void appendPromptButtonBadge(std::string &rml,
                                 const std::string &iconPath,
                                 const std::string &label,
                                 const char *fallbackKey)
    {
        rml += "<span class=\"st-action-pill\">";
        if (!iconPath.empty())
        {
            rml += "<img class=\"sh-btn-inline\" src=\"";
            ps2gameui::submenus::appendXmlEscaped(rml, iconPath);
            rml += "\"/>";
        }
        else if (fallbackKey && fallbackKey[0] != '\0')
        {
            rml += "<span class=\"st-key-fallback\">";
            rml += fallbackKey;
            rml += "</span>";
        }
        ps2gameui::submenus::appendXmlEscaped(rml, label);
        rml += "</span>";
    }

    std::string buildStatusViewRml(const ps2gameui::HudSnapshot &snap,
                                   ps2input::PromptDevice dev,
                                   const uint8_t *btnMap,
                                   bool pt)
    {
        const auto &sv = snap.statusView;
        std::string rml = "<div class=\"st-layout\">";

        // Left 58%: Character header, HP/MP/SP slash-bars, 2-col stats, equipment, action/rotation
        rml += "<div class=\"st-left\">";
        if (!sv.partyTabs.empty())
            rml += ps2gameui::submenus::buildPartyTabsRml(sv.partyTabs, dev, btnMap, true);

        rml += "<div class=\"st-header\">";
        rml += "<div class=\"st-name-group\">";
        rml += "<span class=\"st-char-name\">";
        ps2gameui::submenus::appendXmlEscaped(rml, sv.name.empty() ? "---" : sv.name);
        rml += "</span>";
        if (!sv.element.empty())
        {
            rml += "<span class=\"st-elem-badge elem-";
            rml += std::to_string(std::clamp(sv.elementId, -1, 7));
            rml += "\">";
            ps2gameui::submenus::appendXmlEscaped(rml, sv.element);
            rml += "</span>";
        }
        rml += "</div>";
        rml += "<div class=\"st-lv-group\">";
        rml += "<span class=\"st-lv\">LV ";
        rml += std::to_string(std::max(0, sv.level));
        rml += "</span>";
        if (sv.exp > 0 || sv.nextExp > 0)
        {
            rml += "<span class=\"st-exp\">EXP ";
            rml += std::to_string(sv.exp);
            rml += "  ·  ";
            rml += pt ? "PRÓX " : "NEXT ";
            rml += std::to_string(sv.nextExp);
            rml += "</span>";
        }
        rml += "</div></div>";

        rml += "<div class=\"st-gauges\">";
        appendSlashGaugeRow(rml, "st-gauge-row", "st-gauge-lbl", "st-gauge-bar", "st-gauge-val", "HP", 0, sv.hp, sv.maxHp);
        appendSlashGaugeRow(rml, "st-gauge-row", "st-gauge-lbl", "st-gauge-bar", "st-gauge-val", "MP", 1, sv.mp, sv.maxMp);
        appendSlashGaugeRow(rml, "st-gauge-row", "st-gauge-lbl", "st-gauge-bar", "st-gauge-val", "SP", 2, sv.sp, sv.maxSp);
        rml += "</div>";

        if (!sv.stats.empty())
        {
            rml += "<div class=\"st-stats-grid\">";
            for (const auto &kv : sv.stats)
                appendKeyValRow(rml, kv, "st-kv st-stat-cell");
            rml += "</div>";
        }

        if (!sv.resists.empty())
        {
            rml += "<div class=\"st-resists-row\">";
            for (const auto &kv : sv.resists)
                appendKeyValRow(rml, kv, "st-kv st-resist-cell");
            rml += "</div>";
        }

        if (!sv.equipLines.empty())
        {
            rml += "<div class=\"st-equip-sec\">";
            for (const auto &kv : sv.equipLines)
                appendKeyValRow(rml, kv, "st-kv st-equip-row");
            rml += "</div>";
        }

        if (!sv.actionLabel.empty() || !sv.rotationLabel.empty())
        {
            rml += "<div class=\"st-footer-actions\">";
            if (!sv.actionLabel.empty())
            {
                const std::string icon = ps2gameui::submenus::resolvePromptIconPath(3, dev, btnMap);
                appendPromptButtonBadge(rml, icon, sv.actionLabel, "Y");
            }
            if (!sv.rotationLabel.empty())
            {
                const std::string icon = ps2gameui::submenus::resolvePromptIconPath(4, dev, btnMap);
                appendPromptButtonBadge(rml, icon, sv.rotationLabel, "X");
            }
            rml += "</div>";
        }
        rml += "</div>"; // .st-left

        // Right 40%: Full-body Miyako Kato HD art
        rml += "<div class=\"st-right\">";
        const std::string artPath = ps2gameui::submenus::hdStatusArtPathForCharId(sv.charId);
        if (!artPath.empty())
        {
            rml += "<img class=\"st-full-art\" src=\"";
            ps2gameui::submenus::appendXmlEscaped(rml, artPath);
            rml += "\"/>";
        }
        rml += "</div>";

        rml += "</div>";
        return rml;
    }

    std::string buildHelpViewRml(const ps2gameui::HudSnapshot &snap,
                                 ps2input::PromptDevice dev,
                                 const uint8_t *btnMap,
                                 bool pt)
    {
        const auto &lv = snap.listDetailView;
        std::string rml = "<div class=\"hlp-root\">";

        if (!lv.tabs.empty())
        {
            rml += "<div class=\"sub-party-tabs hlp-tabs\">";
            for (const auto &tab : lv.tabs)
            {
                rml += "<div";
                if (!tab.hitId.empty())
                {
                    rml += " id=\"";
                    ps2gameui::submenus::appendXmlEscaped(rml, tab.hitId);
                    rml += "\"";
                }
                rml += " class=\"sub-party-tab";
                if (tab.selected) rml += " active";
                if (!tab.enabled) rml += " dis";
                rml += "\">";
                ps2gameui::submenus::appendXmlEscaped(rml, tab.label);
                rml += "</div>";
            }
            rml += "</div>";
        }

        rml += "<div class=\"hlp-layout\">";
        // Left 36%: Topic list in winframe-hd
        rml += "<div class=\"hlp-list\">";
        if (!lv.categories.empty())
        {
            rml += "<div class=\"hlp-cats\">";
            for (const auto &cat : lv.categories)
            {
                rml += "<div";
                if (!cat.hitId.empty())
                {
                    rml += " id=\"";
                    ps2gameui::submenus::appendXmlEscaped(rml, cat.hitId);
                    rml += "\"";
                }
                rml += " class=\"hlp-cat";
                if (cat.selected) rml += " active";
                if (!cat.enabled) rml += " dis";
                rml += "\">";
                ps2gameui::submenus::appendXmlEscaped(rml, cat.label);
                rml += "</div>";
            }
            rml += "</div>";
        }

        rml += "<div class=\"hlp-items\">";
        for (const auto &item : lv.items)
        {
            rml += "<div";
            if (!item.hitId.empty())
            {
                rml += " id=\"";
                ps2gameui::submenus::appendXmlEscaped(rml, item.hitId);
                rml += "\"";
            }
            rml += " class=\"hlp-item";
            if (item.selected) rml += " sel";
            if (!item.enabled) rml += " dis";
            rml += "\">";
            rml += "<span class=\"hlp-item-main\">";
            if (item.selected)
            {
                rml += "<img class=\"gwin-tri\" src=\"";
                rml += ps2gameui::submenus::triRightSrc();
                rml += "\"/><span class=\"uf-opt-wrap\">";
                ps2gameui::submenus::appendXmlEscaped(rml, item.label);
                rml += "<shcanvas class=\"uf-sel\" kind=\"underline\"></shcanvas></span>";
            }
            else
            {
                ps2gameui::submenus::appendXmlEscaped(rml, item.label);
            }
            rml += "</span>";
            if (!item.badge.empty())
            {
                rml += "<span class=\"hlp-item-badge\">";
                ps2gameui::submenus::appendXmlEscaped(rml, item.badge);
                rml += "</span>";
            }
            rml += "</div>";
        }
        rml += "</div>";
        rml += "</div>"; // .hlp-list

        // Right 62%: Detail reader in panel-elegant
        rml += "<div class=\"hlp-detail\">";
        rml += "<div class=\"hlp-detail-title\">";
        ps2gameui::submenus::appendXmlEscaped(
            rml, lv.detailTitle.empty() ? (pt ? "Selecione um tópico" : "Select a topic") : lv.detailTitle);
        rml += "</div>";
        rml += "<div class=\"hlp-detail-divider\"></div>";
        if (!lv.detailBody.empty())
        {
            const auto formatted = ps2gameui::formatShTextToRml(lv.detailBody, dev, btnMap);
            rml += "<div class=\"hlp-detail-body\">";
            rml += formatted.rml;
            rml += "</div>";
        }
        if (!lv.detailStats.empty())
        {
            rml += "<div class=\"hlp-detail-stats\">";
            for (const auto &kv : lv.detailStats)
                appendKeyValRow(rml, kv, "st-kv hlp-stat-row");
            rml += "</div>";
        }
        rml += "</div>"; // .hlp-detail

        rml += "</div>"; // .hlp-layout
        if (lv.modal.active)
            rml += ps2gameui::submenus::buildModalRml(lv.modal, dev, btnMap);
        rml += "</div>";
        return rml;
    }

    std::string buildFormationViewRml(const ps2gameui::HudSnapshot &snap, bool pt)
    {
        const auto &fv = snap.formationView;
        std::string rml = "<div class=\"frm-layout\">";
        for (size_t i = 0; i < fv.members.size(); ++i)
        {
            const auto &m = fv.members[i];
            const bool isPicked = m.picked || (fv.swapSourceIdx >= 0 && static_cast<int>(i) == fv.swapSourceIdx);
            rml += "<div";
            if (!m.hitId.empty())
            {
                rml += " id=\"";
                ps2gameui::submenus::appendXmlEscaped(rml, m.hitId);
                rml += "\"";
            }
            rml += " class=\"frm-card";
            if (m.selected) rml += " sel";
            if (isPicked) rml += " picked";
            if (!m.active) rml += " dis";
            rml += "\">";

            rml += "<div class=\"frm-portrait-wrap\">";
            std::string portraitPath = ps2gameui::submenus::hdPortraitPathForCharId(m.charId);
            if (portraitPath.empty())
                portraitPath = m.portraitPath;
            if (!portraitPath.empty())
            {
                rml += "<shcanvas class=\"frm-portrait\" kind=\"portrait\" src=\"";
                ps2gameui::submenus::appendXmlEscaped(rml, portraitPath);
                rml += "\"></shcanvas>";
            }
            rml += "</div>";

            rml += "<div class=\"frm-info\">";
            rml += "<div class=\"frm-head\">";
            rml += "<span class=\"frm-name-wrap\">";
            if (m.selected)
            {
                rml += "<img class=\"gwin-tri\" src=\"";
                rml += ps2gameui::submenus::triRightSrc();
                rml += "\"/>";
            }
            rml += "<span class=\"frm-name\">";
            ps2gameui::submenus::appendXmlEscaped(rml, m.name.empty() ? "---" : m.name);
            rml += "</span></span>";
            rml += "<span class=\"frm-lv\">Lv. ";
            rml += std::to_string(std::max(0, m.level));
            rml += "</span></div>";

            rml += "<div class=\"frm-gauges\">";
            appendSlashGaugeRow(rml, "frm-gauge-row", "frm-gauge-lbl", "frm-gauge-bar", "frm-gauge-val", "HP", 0, m.hp, m.maxHp);
            appendSlashGaugeRow(rml, "frm-gauge-row", "frm-gauge-lbl", "frm-gauge-bar", "frm-gauge-val", "MP", 1, m.mp, m.maxMp);
            rml += "</div></div>"; // .frm-info

            rml += "<div class=\"frm-row-col\">";
            rml += "<div class=\"frm-row-badge ";
            rml += m.frontRow ? "front" : "back";
            rml += "\">";
            rml += m.frontRow ? (pt ? "LINHA DE FRENTE" : "FRONT ROW")
                              : (pt ? "RETAGUARDA" : "BACK ROW");
            rml += "</div>";
            if (isPicked)
            {
                rml += "<div class=\"frm-swap-tag\">";
                rml += pt ? "SELECIONADO" : "SWAP SOURCE";
                rml += "</div>";
            }
            rml += "</div>";

            rml += "</div>"; // .frm-card
        }
        rml += "</div>";
        return rml;
    }

    std::string buildScoreViewRml(const ps2gameui::HudSnapshot &snap,
                                  ps2input::PromptDevice dev,
                                  const uint8_t *btnMap,
                                  bool pt)
    {
        const auto &lv = snap.listDetailView;
        std::string rml = "<div class=\"scr-layout\"><div class=\"scr-card\">";

        const std::string &heading = !lv.detailTitle.empty() ? lv.detailTitle : lv.title;
        if (!heading.empty())
        {
            rml += "<div class=\"scr-title\">";
            ps2gameui::submenus::appendXmlEscaped(rml, heading);
            rml += "</div><div class=\"hlp-detail-divider\"></div>";
        }

        rml += "<div class=\"scr-rows\">";
        for (const auto &item : lv.items)
        {
            ps2gameui::SubmenuKeyValHud kv;
            kv.label = item.label;
            if (!item.qty.empty())
                kv.value = item.qty;
            else if (!item.cost.empty())
                kv.value = item.cost;
            else
                kv.value = item.sublabel;
            kv.badge = item.badge;
            appendKeyValRow(rml, kv, "st-kv scr-row");
        }
        for (const auto &kv : lv.detailStats)
            appendKeyValRow(rml, kv, "st-kv scr-row");
        rml += "</div>";

        if (!lv.detailBody.empty())
        {
            const auto formatted = ps2gameui::formatShTextToRml(lv.detailBody, dev, btnMap);
            rml += "<div class=\"scr-note\">";
            rml += formatted.rml;
            rml += "</div>";
        }
        else if (lv.items.empty() && lv.detailStats.empty())
        {
            rml += "<div class=\"scr-note\">";
            rml += pt ? "Nenhum registro disponível." : "No records available.";
            rml += "</div>";
        }

        rml += "</div></div>";
        return rml;
    }
} // namespace

namespace ps2gameui::submenus
{
    const char *statusHelpCss()
    {
        return R"CSS(
.custom-submenu {
  width: 100%;
  height: 100%;
  box-sizing: border-box;
  overflow: hidden;
}

/* Shared Submenu Party Tabs, Bumpers, Modals & Inline Prompts */
.sub-party-tabs {
  display: flex;
  flex-direction: row;
  align-items: center;
  gap: 0.8em;
  margin-bottom: 1.2em;
  flex-shrink: 0;
}
.sub-bumper-btn {
  display: flex;
  align-items: center;
  justify-content: center;
  flex: 0 0 auto;
  min-width: 3.4em;
  height: 3.4em;
  padding: 0 0.4em;
  font-family: ShCinzel;
  font-size: 1.4em;
  font-weight: bold;
  color: #e3c485;
  font-effect: shadow(1dp 1dp #000000);
}
.sub-bumper-img {
  display: block;
  height: 3.0em;
  width: auto;
}
.sub-party-tab {
  flex: 1 1 0;
  min-width: 14.0em;
  text-align: center;
  padding: 0.7em 3.6em;
  font-family: ShCinzel;
  font-size: 1.5em;
  letter-spacing: 0.12em;
  color: #cfc3ad;
  white-space: nowrap;
  overflow: hidden;
  decorator: sh-fx(speaker-cartouche);
  font-effect: shadow(1dp 1dp #000000);
}
.sub-party-tab.active {
  color: #f2e8d4;
  font-weight: bold;
  decorator: sh-fx(tab-active);
}
.sub-party-tab.dis {
  color: #6f685d;
}
#hud-viewport.hc .sub-party-tab {
  decorator: none;
  background-color: #141414ee;
  border: 1dp #888888;
  color: #ffffff;
}
#hud-viewport.hc .sub-party-tab.active {
  background-color: #2b2400f4;
  border: 1.5dp #ffff00;
  color: #ffff00;
}

.gwin-tri {
  width: 3.6em;
  height: 1.3em;
  margin-right: 0.6em;
  flex-shrink: 0;
  vertical-align: middle;
}

.sh-btn-inline {
  display: inline-block;
  height: 1.45em;
  width: auto;
  vertical-align: middle;
  margin-right: 0.4em;
}

.sub-modal-backdrop {
  position: absolute;
  left: 0;
  top: 0;
  right: 0;
  bottom: 0;
  background-color: #060507bb;
  display: flex;
  align-items: center;
  justify-content: center;
  z-index: 20;
}
.sub-modal-box {
  width: 66.0em;
  min-height: 31.0em;
  padding: 4.8em 5.6em;
  box-sizing: border-box;
  decorator: sh-fx(modal-scroll);
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 2.2em;
}
.sub-modal-prompt {
  font-family: ShCinzel;
  font-size: 2.4em;
  font-weight: bold;
  letter-spacing: 0.10em;
  color: #f2e8d4;
  text-align: center;
  font-effect: shadow(2dp 2dp #000000);
}
.sub-modal-opts {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 1.0em;
  width: 100%;
}
.sub-modal-opt {
  min-width: 24.0em;
  padding: 0.7em 2.4em;
  font-family: ShCinzel;
  font-size: 2.0em;
  letter-spacing: 0.14em;
  color: #e3c485;
  text-align: center;
  border: 1dp #ab8f5e44;
  background-color: #141010cc;
  font-effect: shadow(1dp 1dp #000000);
}
.sub-modal-opt.sel {
  color: #f2e8d4;
  font-weight: bold;
  background-color: #7a1c1ccc;
  border: 1dp #e3c485;
}
.sub-modal-opt.dis {
  color: #6e675d;
}
.sub-modal-opt .uf-opt-wrap {
  padding-bottom: 0.25em;
}
.sub-modal-opt .uf-sel {
  min-width: 6.0em;
  height: 1.0em;
}
#hud-viewport.hc .sub-modal-box {
  decorator: none;
  background-color: #000000f4;
  border: 1.5dp #ffffff;
}
#hud-viewport.hc .sub-modal-opt.sel {
  color: #ffff00;
}

/* Shared Key-Value Rows */
.st-kv {
  display: flex;
  flex-direction: row;
  justify-content: space-between;
  align-items: baseline;
  font-family: ShCinzel;
  font-size: 1.6em;
  line-height: 1.32;
  padding: 0.45em 1.0em;
  background-color: #0e0b0b94;
  border-bottom: 1dp #ab8f5e2e;
  font-effect: shadow(1dp 1dp #000000);
}
.st-k {
  color: #ab8f5e;
  white-space: nowrap;
  margin-right: 0.8em;
}
.st-v {
  color: #f2e8d4;
  font-weight: bold;
  text-align: right;
  white-space: nowrap;
}
.st-v.up { color: #7ee08f; }
.st-v.down { color: #ff6e5a; }
.st-kv-badge {
  color: #e3c485;
  font-weight: normal;
  font-size: 0.86em;
}

/* ================= STATUS VIEW ================= */
.st-layout {
  display: flex;
  flex-direction: row;
  width: 100%;
  height: 100%;
  gap: 2.4em;
  align-items: stretch;
  box-sizing: border-box;
}
.st-left {
  flex: 0 0 57.6%;
  height: 100%;
  box-sizing: border-box;
  decorator: sh-fx(panel-elegant);
  padding: 2.4em 3.0em;
  display: flex;
  flex-direction: column;
  overflow: hidden;
}
#hud-viewport.hc .st-left {
  decorator: none;
  background-color: #000000f0;
  border: 1.5dp #ffffff;
}
.st-header {
  display: flex;
  flex-direction: row;
  justify-content: space-between;
  align-items: baseline;
  padding-bottom: 0.8em;
  margin-bottom: 1.0em;
  border-bottom: 1dp #ab8f5e4d;
  flex-shrink: 0;
}
.st-name-group {
  display: flex;
  flex-direction: row;
  align-items: center;
  gap: 1.2em;
}
.st-char-name {
  font-family: ShCinzel;
  font-weight: bold;
  font-size: 2.8em;
  color: #f2e8d4;
  letter-spacing: 0.08em;
  font-effect: shadow(2dp 2dp #000000);
}
.st-elem-badge {
  font-family: ShCinzel;
  font-size: 1.4em;
  font-weight: bold;
  color: #f2e8d4;
  padding: 0.25em 1.0em;
  border: 1dp #ab8f5e88;
  background-color: #1a1510cc;
  font-effect: shadow(1dp 1dp #000000);
}
.st-elem-badge.elem-0 { border-color: #e8724caa; color: #ffb399; }
.st-elem-badge.elem-1 { border-color: #5ea8e8aa; color: #a8d8ff; }
.st-elem-badge.elem-2 { border-color: #6bc47daa; color: #b4f0bf; }
.st-elem-badge.elem-3 { border-color: #c29b62aa; color: #ebd1a4; }
.st-elem-badge.elem-4 { border-color: #f2e09eaa; color: #fff4c4; }
.st-elem-badge.elem-5 { border-color: #a67de0aa; color: #d8c2ff; }
.st-lv-group {
  display: flex;
  flex-direction: row;
  align-items: baseline;
  gap: 1.4em;
  font-family: ShCinzel;
  font-effect: shadow(1dp 1dp #000000);
}
.st-lv {
  font-size: 2.1em;
  font-weight: bold;
  color: #e3c485;
}
.st-exp {
  font-size: 1.5em;
  color: #b8a68c;
}

.st-gauges {
  display: flex;
  flex-direction: column;
  gap: 0.7em;
  margin-bottom: 1.2em;
  flex-shrink: 0;
}
.st-gauge-row {
  display: flex;
  flex-direction: row;
  align-items: center;
  gap: 1.0em;
}
.st-gauge-lbl {
  width: 2.6em;
  font-family: ShCinzel;
  font-weight: bold;
  font-size: 1.6em;
  color: #e3c485;
  font-effect: shadow(1dp 1dp #000000);
}
.st-gauge-bar {
  flex: 1 1 auto;
  height: 3.4em;
}
.st-gauge-val {
  width: 7.4em;
  text-align: right;
  font-family: ShCinzel;
  font-weight: bold;
  font-size: 1.7em;
  color: #f2e8d4;
  white-space: nowrap;
  font-effect: shadow(1dp 1dp #000000);
}

.st-stats-grid {
  display: flex;
  flex-direction: row;
  flex-wrap: wrap;
  gap: 0.7em 4%;
  margin-bottom: 1.2em;
}
.st-stat-cell {
  width: 48%;
  box-sizing: border-box;
}

.st-resists-row {
  display: flex;
  flex-direction: row;
  flex-wrap: wrap;
  gap: 0.6em 3%;
  margin-bottom: 1.0em;
  padding-top: 0.6em;
  border-top: 1dp #ab8f5e33;
}
.st-resist-cell {
  width: 31%;
  box-sizing: border-box;
  font-size: 1.4em;
}

.st-equip-sec {
  display: flex;
  flex-direction: column;
  gap: 0.5em;
  padding-top: 0.8em;
  border-top: 1dp #ab8f5e44;
  margin-bottom: 0.8em;
}
.st-equip-row {
  font-size: 1.55em;
}

.st-footer-actions {
  margin-top: auto;
  padding-top: 0.8em;
  display: flex;
  flex-direction: row;
  justify-content: flex-end;
  align-items: center;
  gap: 2.0em;
  flex-shrink: 0;
}
.st-action-pill {
  display: flex;
  flex-direction: row;
  align-items: center;
  font-family: ShCinzel;
  font-size: 1.5em;
  color: #e3c485;
  font-effect: shadow(1dp 1dp #000000);
}
.st-key-fallback {
  display: inline-block;
  padding: 0 0.5em;
  margin-right: 0.5em;
  border: 1dp #e3c485;
  color: #f2e8d4;
  font-size: 0.9em;
}

.st-right {
  flex: 1 1 0;
  height: 100%;
  box-sizing: border-box;
  decorator: sh-fx(panel-elegant);
  padding: 2.2em 2.4em;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  overflow: hidden;
}
#hud-viewport.hc .st-right {
  decorator: none;
  background-color: #000000f0;
  border: 1.5dp #ffffff;
}
.st-full-art {
  display: block;
  max-height: 62.0em;
  max-width: 100%;
  height: 94%;
  width: auto;
  margin: auto;
}

/* ================= HELP VIEW ================= */
.hlp-root {
  position: relative;
  width: 100%;
  height: 100%;
  display: flex;
  flex-direction: column;
  box-sizing: border-box;
}
.hlp-tabs {
  margin-bottom: 1.2em;
}
.hlp-layout {
  flex: 1 1 0;
  min-height: 0;
  display: flex;
  flex-direction: row;
  width: 100%;
  gap: 2.4em;
  box-sizing: border-box;
}
.hlp-list {
  flex: 0 0 42%;
  height: 100%;
  box-sizing: border-box;
  decorator: sh-fx(panel-elegant);
  padding: 2.2em 2.6em;
  display: flex;
  flex-direction: column;
  overflow-y: auto;
}
.hlp-cats {
  display: flex;
  flex-direction: row;
  flex-wrap: wrap;
  gap: 0.45em;
  margin-bottom: 1.0em;
  padding-bottom: 0.8em;
  border-bottom: 1dp #ab8f5e33;
  flex-shrink: 0;
}
.hlp-cat {
  padding: 0.35em 0.85em;
  font-family: ShCinzel;
  font-size: 1.3em;
  letter-spacing: 0.04em;
  color: #cfc3ad;
  background-color: #1c1610cc;
  border: 1dp #ab8f5e55;
}
.hlp-cat.active {
  color: #f2e8d4;
  font-weight: bold;
  background-color: #6b1818e0;
  border: 1dp #d8b46a;
}
.hlp-cat.dis {
  color: #6f685d;
}
.hlp-items {
  width: 100%;
  display: flex;
  flex-direction: column;
  gap: 0.5em;
}
.hlp-item {
  width: 100%;
  box-sizing: border-box;
  display: flex;
  flex-direction: row;
  justify-content: space-between;
  align-items: center;
  min-height: 4.8em;
  padding: 0.4em 1.4em;
  border-bottom: 1dp #ab8f5e20;
  font-family: ShCormorant;
  font-size: 1em;
  color: #e3c485;
  font-effect: shadow(1dp 1dp #000000);
}
.hlp-item.sel {
  color: #f2e8d4;
  font-weight: bold;
  background-color: #6b1818cc;
  border: 1dp #dac08aa6;
}
.hlp-item.dis {
  color: #70695e;
}
.hlp-item-main {
  flex: 1 1 auto;
  display: flex;
  flex-direction: row;
  align-items: center;
  min-width: 0;
  font-size: 2.2em;
  white-space: nowrap;
  overflow: hidden;
}
.hlp-item .uf-opt-wrap {
  position: relative;
  display: inline-block;
  padding-bottom: 0.35em;
}
.hlp-item .uf-sel {
  position: absolute;
  left: 0;
  right: 0;
  bottom: -0.25em;
  width: auto;
  min-width: 0;
  height: 0.65em;
  margin-top: 0;
}
.hlp-item-badge {
  flex-shrink: 0;
  font-family: ShCinzel;
  font-size: 1.5em;
  color: #e3c485;
  margin-left: 1.0em;
  white-space: nowrap;
}

.hlp-detail {
  flex: 1 1 0;
  height: 100%;
  box-sizing: border-box;
  decorator: sh-fx(panel-elegant);
  padding: 2.4em 3.2em;
  display: flex;
  flex-direction: column;
  overflow-y: auto;
}
.hlp-detail-title {
  font-family: ShCinzel;
  font-size: 2.6em;
  font-weight: bold;
  letter-spacing: 0.10em;
  color: #f2e8d4;
  font-effect: shadow(1dp 1dp #000000);
}
.hlp-detail-divider {
  height: 1dp;
  background-color: #ab8f5e55;
  margin: 1.0em 0 1.4em 0;
  flex-shrink: 0;
}
.hlp-detail-body {
  font-family: ShCormorant;
  font-size: 2.2em;
  line-height: 1.48;
  color: #f2e8d4;
  font-effect: shadow(1dp 1dp #000000);
}
.hlp-detail-stats {
  margin-top: 1.6em;
  display: flex;
  flex-direction: column;
  gap: 0.5em;
}
#hud-viewport.hc .hlp-list,
#hud-viewport.hc .hlp-detail {
  decorator: none;
  background-color: #000000f0;
  border: 1.5dp #ffffff;
}
#hud-viewport.hc .hlp-item.sel {
  color: #ffff00;
}

/* ================= FORMATION VIEW (1:1 sh_party_banner_scroll.png) ================= */
.frm-layout {
  display: flex;
  flex-direction: column;
  justify-content: center;
  width: 100%;
  height: 100%;
  gap: 1.8em;
  padding: 0.6em 0;
  box-sizing: border-box;
}
.frm-card {
  flex: 0 0 auto;
  height: 21.0em;
  box-sizing: border-box;
  display: flex;
  flex-direction: row;
  align-items: center;
  padding: 1.8em 4.8em;
  gap: 2.4em;
  decorator: sh-fx(party-banner-scroll);
}
.frm-card.sel {
  background-color: #6b181844;
}
.frm-card.picked {
  border: 1.5dp #f0cf7b;
}
.frm-card.dis {
  opacity: 0.55;
}
#hud-viewport.hc .frm-card {
  decorator: none;
  background-color: #000000f0;
  border: 1.5dp #ffffff;
}
#hud-viewport.hc .frm-card.sel {
  border: 2dp #ffff00;
}
.frm-portrait-wrap {
  flex: 0 0 auto;
  width: 9.6em;
  height: 16.8em;
  display: flex;
  align-items: center;
  justify-content: center;
}
.frm-portrait {
  display: block;
  width: 100%;
  height: 100%;
}
.frm-info {
  flex: 1 1 auto;
  min-width: 0;
  display: flex;
  flex-direction: column;
  gap: 0.7em;
}
.frm-head {
  display: flex;
  flex-direction: row;
  justify-content: space-between;
  align-items: baseline;
}
.frm-name-wrap {
  display: flex;
  flex-direction: row;
  align-items: center;
}
.frm-name {
  font-family: ShCinzel;
  font-size: 3.0em;
  font-weight: bold;
  letter-spacing: 0.08em;
  color: #f2e8d4;
  font-effect: shadow(2dp 2dp #000000);
}
.frm-card.sel .frm-name {
  color: #fff5d6;
}
.frm-lv {
  font-family: ShCinzel;
  font-size: 1.9em;
  color: #e3c485;
  font-effect: shadow(1dp 1dp #000000);
}
.frm-gauges {
  display: flex;
  flex-direction: column;
  gap: 0.5em;
}
.frm-gauge-row {
  display: flex;
  flex-direction: row;
  align-items: center;
  gap: 1.0em;
}
.frm-gauge-lbl {
  width: 2.6em;
  font-family: ShCinzel;
  font-weight: bold;
  font-size: 1.5em;
  color: #e3c485;
  font-effect: shadow(1dp 1dp #000000);
}
.frm-gauge-bar {
  flex: 1 1 auto;
  height: 2.6em;
}
.frm-gauge-val {
  width: 7.4em;
  text-align: right;
  font-family: ShCinzel;
  font-size: 1.5em;
  color: #f2e8d4;
  white-space: nowrap;
  font-effect: shadow(1dp 1dp #000000);
}
.frm-row-col {
  flex: 0 0 auto;
  width: 22.0em;
  display: flex;
  flex-direction: column;
  align-items: flex-end;
  gap: 0.8em;
}
.frm-row-badge {
  padding: 1.0em 2.4em;
  font-family: ShCinzel;
  font-size: 1.5em;
  font-weight: bold;
  letter-spacing: 0.16em;
  text-align: center;
  border: 1dp #e3c485;
  font-effect: shadow(1dp 1dp #000000);
}
.frm-row-badge.front {
  background-color: #841c1ab8;
  color: #f2e8d4;
  border-color: #e3c485;
}
.frm-row-badge.back {
  background-color: #221e2cd0;
  color: #e3c485;
  border-color: #ab8f5e88;
}
.frm-swap-tag {
  font-family: ShCinzel;
  font-size: 1.3em;
  font-weight: bold;
  color: #f6d56f;
  font-effect: shadow(1dp 1dp #000000);
}

/* ================= SCORE VIEW ================= */
.scr-layout {
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  width: 100%;
  height: 100%;
  box-sizing: border-box;
}
.scr-card {
  width: 78%;
  max-height: 94%;
  box-sizing: border-box;
  decorator: sh-fx(panel-elegant);
  padding: 2.8em 3.6em;
  display: flex;
  flex-direction: column;
  overflow-y: auto;
}
#hud-viewport.hc .scr-card {
  decorator: none;
  background-color: #000000f0;
  border: 1.5dp #ffffff;
}
.scr-title {
  font-family: ShCinzel;
  font-size: 2.8em;
  font-weight: bold;
  letter-spacing: 0.12em;
  color: #f2e8d4;
  text-align: center;
  font-effect: shadow(2dp 2dp #000000);
}
.scr-rows {
  display: flex;
  flex-direction: column;
  gap: 0.6em;
}
.scr-row {
  font-size: 1.7em;
  padding: 0.5em 1.0em;
}
.scr-note {
  margin-top: 1.6em;
  font-family: ShCormorant;
  font-size: 2.0em;
  color: #d6c8ad;
  text-align: center;
  font-effect: shadow(1dp 1dp #000000);
}
)CSS";
    }

    uint64_t hashCustomSubmenu(const HudSnapshot &snap, ps2input::PromptDevice dev, bool pt)
    {
        uint64_t h = hashCombine(1u, static_cast<uint64_t>(snap.activeSubmenu));
        h = hashCombine(h, static_cast<uint64_t>(dev));
        h = hashCombine(h, pt ? 1u : 0u);

        switch (snap.activeSubmenu)
        {
        case SubmenuKind::Status:
        {
            const auto &sv = snap.statusView;
            h = hashCombine(h, static_cast<uint64_t>(sv.charId + 16));
            h = hashString(h, sv.name);
            h = hashString(h, sv.element);
            h = hashCombine(h, static_cast<uint64_t>(sv.elementId + 16));
            h = hashCombine(h, static_cast<uint64_t>(sv.level));
            h = hashCombine(h, static_cast<uint64_t>(sv.hp));
            h = hashCombine(h, static_cast<uint64_t>(sv.maxHp));
            h = hashCombine(h, static_cast<uint64_t>(sv.mp));
            h = hashCombine(h, static_cast<uint64_t>(sv.maxMp));
            h = hashCombine(h, static_cast<uint64_t>(sv.sp));
            h = hashCombine(h, static_cast<uint64_t>(sv.maxSp));
            h = hashCombine(h, sv.exp);
            h = hashCombine(h, sv.nextExp);
            h = hashVec(h, sv.stats, hashKeyVal);
            h = hashVec(h, sv.resists, hashKeyVal);
            h = hashVec(h, sv.equipLines, hashKeyVal);
            h = hashVec(h, sv.partyTabs, hashPartyTab);
            h = hashString(h, sv.actionLabel);
            h = hashString(h, sv.rotationLabel);
            h = hashString(h, sv.footerDesc);
            h = hashCombine(h, sv.has3dModelHint ? 1u : 0u);
            break;
        }
        case SubmenuKind::Item:
        case SubmenuKind::KeyItem:
        case SubmenuKind::SpSkill:
        case SubmenuKind::Help:
        case SubmenuKind::Library:
        case SubmenuKind::Score:
        {
            const auto &lv = snap.listDetailView;
            h = hashString(h, lv.title);
            h = hashVec(h, lv.tabs, hashEntry);
            h = hashVec(h, lv.categories, hashEntry);
            h = hashVec(h, lv.items, hashEntry);
            h = hashString(h, lv.detailTitle);
            h = hashString(h, lv.detailBody);
            h = hashVec(h, lv.detailStats, hashKeyVal);
            h = hashCombine(h, static_cast<uint64_t>(lv.detailCharId + 16));
            h = hashVec(h, lv.targets, hashPartyTab);
            h = hashCombine(h, lv.targetActive ? 1u : 0u);
            h = hashString(h, lv.footerDesc);
            h = hashModal(h, lv.modal);
            break;
        }
        case SubmenuKind::Equipment:
        {
            const auto &ev = snap.equipmentView;
            h = hashCombine(h, static_cast<uint64_t>(ev.charId + 16));
            h = hashString(h, ev.name);
            h = hashVec(h, ev.partyTabs, hashPartyTab);
            h = hashVec(h, ev.actions, hashEntry);
            h = hashVec(h, ev.slots, hashEntry);
            h = hashVec(h, ev.candidates, hashEntry);
            h = hashVec(h, ev.statDiffs, hashKeyVal);
            h = hashString(h, ev.footerDesc);
            h = hashCombine(h, ev.candidatesActive ? 1u : 0u);
            break;
        }
        case SubmenuKind::Formation:
        {
            const auto &fv = snap.formationView;
            h = hashVec(h, fv.members, hashPartyTab);
            h = hashString(h, fv.footerDesc);
            h = hashCombine(h, static_cast<uint64_t>(fv.swapSourceIdx + 16));
            break;
        }
        case SubmenuKind::SaveLoad:
        {
            const auto &sl = snap.saveLoadView;
            h = hashCombine(h, sl.isSave ? 1u : 0u);
            h = hashString(h, sl.title);
            h = hashString(h, sl.headerNote);
            h = hashCombine(h, sl.slots.size());
            for (const auto &s : sl.slots)
            {
                h = hashCombine(h, static_cast<uint64_t>(s.index + 16));
                h = hashCombine(h, (s.empty ? 1u : 0u) | (s.selected ? 2u : 0u) | (s.enabled ? 4u : 0u));
                h = hashString(h, s.location);
                h = hashString(h, s.playTime);
                h = hashString(h, s.cash);
                h = hashString(h, s.areaTag);
                h = hashCombine(h, s.partyCharIds.size());
                for (int cid : s.partyCharIds)
                    h = hashCombine(h, static_cast<uint64_t>(cid + 16));
                h = hashString(h, s.hitId);
            }
            h = hashModal(h, sl.modal);
            break;
        }
        case SubmenuKind::None:
        default:
            break;
        }
        return h;
    }

    void collectCustomSubmenuHitRects(const HudSnapshot &snap,
                                      Rml::ElementDocument *doc,
                                      float invDip,
                                      std::vector<HudHitRect> &outRects)
    {
        if (!doc || snap.activeSubmenu == SubmenuKind::None)
            return;

        auto addHit = [&](const std::string &id) {
            if (id.empty())
                return;
            Rml::Element *el = doc->GetElementById(id);
            if (!el)
                return;
            const float w = el->GetOffsetWidth() * invDip;
            const float h = el->GetOffsetHeight() * invDip;
            if (w <= 0.5f || h <= 0.5f)
                return;
            outRects.push_back({id, el->GetAbsoluteLeft() * invDip, el->GetAbsoluteTop() * invDip, w, h});
        };

        auto addPartyTabs = [&](const std::vector<SubmenuPartyTabHud> &tabs) {
            for (const auto &t : tabs)
            {
                if (t.active)
                    addHit(t.hitId);
            }
        };

        auto addEntries = [&](const std::vector<SubmenuEntryHud> &entries) {
            for (const auto &e : entries)
            {
                if (e.enabled)
                    addHit(e.hitId);
            }
        };

        const bool modalActive =
            ((snap.activeSubmenu == SubmenuKind::SaveLoad) && snap.saveLoadView.modal.active) ||
            ((snap.activeSubmenu != SubmenuKind::SaveLoad && snap.activeSubmenu != SubmenuKind::Equipment &&
              snap.activeSubmenu != SubmenuKind::Formation && snap.activeSubmenu != SubmenuKind::Status) &&
             snap.listDetailView.modal.active);

        if (modalActive)
        {
            if (snap.activeSubmenu == SubmenuKind::SaveLoad)
                addEntries(snap.saveLoadView.modal.options);
            else
                addEntries(snap.listDetailView.modal.options);
            return;
        }

        addHit("sub-tab-l1");
        addHit("sub-tab-r1");

        switch (snap.activeSubmenu)
        {
        case SubmenuKind::Status:
            addPartyTabs(snap.statusView.partyTabs);
            break;
        case SubmenuKind::Item:
        case SubmenuKind::KeyItem:
        case SubmenuKind::SpSkill:
        case SubmenuKind::Help:
        case SubmenuKind::Library:
        case SubmenuKind::Score:
            addEntries(snap.listDetailView.tabs);
            addEntries(snap.listDetailView.categories);
            addEntries(snap.listDetailView.items);
            addPartyTabs(snap.listDetailView.targets);
            break;
        case SubmenuKind::Equipment:
            addPartyTabs(snap.equipmentView.partyTabs);
            addEntries(snap.equipmentView.actions);
            addEntries(snap.equipmentView.slots);
            addEntries(snap.equipmentView.candidates);
            break;
        case SubmenuKind::Formation:
            addPartyTabs(snap.formationView.members);
            break;
        case SubmenuKind::SaveLoad:
            for (const auto &s : snap.saveLoadView.slots)
            {
                if (s.enabled)
                    addHit(s.hitId);
            }
            break;
        case SubmenuKind::None:
        default:
            break;
        }
    }

    std::string buildStatusHelpViewRml(const HudSnapshot &snap,
                                       ps2input::PromptDevice dev,
                                       const uint8_t *btnMap,
                                       bool pt)
    {
        switch (snap.activeSubmenu)
        {
        case SubmenuKind::Status:
            return buildStatusViewRml(snap, dev, btnMap, pt);
        case SubmenuKind::Help:
            return buildHelpViewRml(snap, dev, btnMap, pt);
        case SubmenuKind::Formation:
            return buildFormationViewRml(snap, pt);
        case SubmenuKind::Score:
            return buildScoreViewRml(snap, dev, btnMap, pt);
        default:
            return {};
        }
    }
} // namespace ps2gameui::submenus
