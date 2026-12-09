#include "ps2_game_ui.h"
#include "ps2_game_ui_submenus.h"
#include "ps2_postprocess.h"
#include "ps2_user_config.h"
#include "ps2_menu_font.h"     // kPs2xMenuFont (Roboto-Medium.ttf with full PT-BR UTF-8 glyphs)
#include "ps2_gameui_fonts.h"  // LatoLatin Regular/Bold/Italic/BoldItalic embedded fonts

#include <RmlUi/Core.h>
#include <SDL3/SDL.h>
#include <lunasvg.h>

#include "imgui.h"
#include "imgui_internal.h"

#define STBI_ONLY_PNG
#define STBI_NO_STDIO
#include "stb_image.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace
{
    ImU32 straightColour(Rml::ColourbPremultiplied c)
    {
        // Preserve straight RGB when alpha==0 so multi-stop fades hold edge hue without black halos.
        if (c.alpha == 0)
            return IM_COL32(c.red, c.green, c.blue, 0);
        auto un = [&](Rml::byte v) { return std::min(255, v * 255 / c.alpha); };
        return IM_COL32(un(c.red), un(c.green), un(c.blue), c.alpha);
    }

    // ---- Virtual + Disk FileInterface for RmlUi SVG / images ----

    std::mutex g_virtualFileMutex;
    std::unordered_map<std::string, std::string> g_virtualFiles;
    std::vector<std::string> g_pendingReleaseSources;

    void queueVirtualSourceReleaseLocked(const std::string &path)
    {
        if (path.empty())
            return;
        if (std::find(g_pendingReleaseSources.begin(), g_pendingReleaseSources.end(), path) ==
            g_pendingReleaseSources.end())
        {
            g_pendingReleaseSources.push_back(path);
        }
    }

    class RmlHostFileInterface final : public Rml::FileInterface
    {
    public:
        struct Handle
        {
            bool isMemory = false;
            std::string memData;
            size_t memPos = 0;
            std::FILE *fp = nullptr;
        };

        Rml::FileHandle Open(const Rml::String &path) override
        {
            {
                std::lock_guard<std::mutex> lock(g_virtualFileMutex);
                auto it = g_virtualFiles.find(path);
                if (it != g_virtualFiles.end())
                {
                    auto *h = new Handle();
                    h->isMemory = true;
                    h->memData = it->second;
                    return reinterpret_cast<Rml::FileHandle>(h);
                }
            }
            if (path.empty())
                return 0;
            std::FILE *fp = std::fopen(path.c_str(), "rb");
            if (!fp)
                return 0;
            auto *h = new Handle();
            h->fp = fp;
            return reinterpret_cast<Rml::FileHandle>(h);
        }

        void Close(Rml::FileHandle file) override
        {
            auto *h = reinterpret_cast<Handle *>(file);
            if (!h)
                return;
            if (h->fp)
                std::fclose(h->fp);
            delete h;
        }

        size_t Read(void *buffer, size_t size, Rml::FileHandle file) override
        {
            auto *h = reinterpret_cast<Handle *>(file);
            if (!h || !buffer || size == 0)
                return 0;
            if (h->isMemory)
            {
                const size_t avail = (h->memPos < h->memData.size()) ? (h->memData.size() - h->memPos) : 0u;
                const size_t n = std::min(size, avail);
                if (n > 0)
                {
                    std::memcpy(buffer, h->memData.data() + h->memPos, n);
                    h->memPos += n;
                }
                return n;
            }
            return std::fread(buffer, 1, size, h->fp);
        }

        bool Seek(Rml::FileHandle file, long offset, int origin) override
        {
            auto *h = reinterpret_cast<Handle *>(file);
            if (!h)
                return false;
            if (h->isMemory)
            {
                int64_t base = 0;
                if (origin == SEEK_CUR)
                    base = static_cast<int64_t>(h->memPos);
                else if (origin == SEEK_END)
                    base = static_cast<int64_t>(h->memData.size());
                const int64_t next = base + static_cast<int64_t>(offset);
                if (next < 0 || static_cast<size_t>(next) > h->memData.size())
                    return false;
                h->memPos = static_cast<size_t>(next);
                return true;
            }
            return std::fseek(h->fp, offset, origin) == 0;
        }

        size_t Tell(Rml::FileHandle file) override
        {
            auto *h = reinterpret_cast<Handle *>(file);
            if (!h)
                return 0;
            if (h->isMemory)
                return h->memPos;
            const long pos = std::ftell(h->fp);
            return pos > 0 ? static_cast<size_t>(pos) : 0u;
        }

        size_t Length(Rml::FileHandle file) override
        {
            auto *h = reinterpret_cast<Handle *>(file);
            if (!h)
                return 0;
            if (h->isMemory)
                return h->memData.size();
            const long cur = std::ftell(h->fp);
            if (cur < 0)
                return 0;
            std::fseek(h->fp, 0, SEEK_END);
            const long end = std::ftell(h->fp);
            std::fseek(h->fp, cur, SEEK_SET);
            return end > 0 ? static_cast<size_t>(end) : 0u;
        }
    };

    // ---- Texture helpers (PNG via stb_image, SVG via lunasvg, uncompressed TGA) ----

    bool readWholeRmlFile(const Rml::String &source, std::vector<uint8_t> &outBytes)
    {
        Rml::FileInterface *fi = Rml::GetFileInterface();
        if (!fi)
            return false;
        const Rml::FileHandle fh = fi->Open(source);
        if (!fh)
            return false;
        const size_t len = fi->Length(fh);
        outBytes.clear();
        if (len > 0 && len < (32u << 20))
        {
            outBytes.resize(len);
            const size_t got = fi->Read(outBytes.data(), len, fh);
            outBytes.resize(got);
        }
        else
        {
            uint8_t chunk[4096];
            size_t got = 0;
            while ((got = fi->Read(chunk, sizeof(chunk), fh)) > 0)
            {
                outBytes.insert(outBytes.end(), chunk, chunk + got);
                if (outBytes.size() >= (32u << 20))
                    break;
            }
        }
        fi->Close(fh);
        return !outBytes.empty();
    }

    bool endsWithNoCase(std::string_view s, std::string_view suffix)
    {
        if (s.size() < suffix.size())
            return false;
        const size_t off = s.size() - suffix.size();
        for (size_t i = 0; i < suffix.size(); ++i)
        {
            const auto a = static_cast<unsigned char>(s[off + i]);
            const auto b = static_cast<unsigned char>(suffix[i]);
            if (std::tolower(a) != std::tolower(b))
                return false;
        }
        return true;
    }

    bool looksLikeSvg(std::string_view source, const std::vector<uint8_t> &bytes)
    {
        if (endsWithNoCase(source, ".svg"))
            return true;
        const size_t n = std::min<size_t>(bytes.size(), 512u);
        const std::string_view head(reinterpret_cast<const char *>(bytes.data()), n);
        return head.find("<svg") != std::string_view::npos;
    }

    bool decodeUncompressedTga(const std::vector<uint8_t> &bytes, std::vector<uint8_t> &outRgba, int &w, int &h)
    {
        if (bytes.size() < 18)
            return false;
        const uint8_t idLen = bytes[0];
        const uint8_t colorMap = bytes[1];
        const uint8_t imageType = bytes[2];
        if (colorMap != 0 || imageType != 2)
            return false;
        w = static_cast<int>(bytes[12] | (bytes[13] << 8));
        h = static_cast<int>(bytes[14] | (bytes[15] << 8));
        const uint8_t bpp = bytes[16];
        const uint8_t desc = bytes[17];
        if (w <= 0 || h <= 0 || w > 4096 || h > 4096 || (bpp != 24 && bpp != 32))
            return false;
        const size_t pixelOffset = 18u + idLen;
        const size_t bytesPerPx = bpp / 8u;
        const size_t need = pixelOffset + static_cast<size_t>(w) * static_cast<size_t>(h) * bytesPerPx;
        if (bytes.size() < need)
            return false;
        outRgba.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 4u);
        const bool topDown = (desc & 0x20u) != 0u;
        for (int y = 0; y < h; ++y)
        {
            const int srcY = topDown ? y : (h - 1 - y);
            const uint8_t *srcRow = bytes.data() + pixelOffset + static_cast<size_t>(srcY) * static_cast<size_t>(w) * bytesPerPx;
            uint8_t *dstRow = outRgba.data() + static_cast<size_t>(y) * static_cast<size_t>(w) * 4u;
            for (int x = 0; x < w; ++x)
            {
                dstRow[x * 4 + 0] = srcRow[x * bytesPerPx + 2];
                dstRow[x * 4 + 1] = srcRow[x * bytesPerPx + 1];
                dstRow[x * 4 + 2] = srcRow[x * bytesPerPx + 0];
                dstRow[x * 4 + 3] = (bpp == 32) ? srcRow[x * bytesPerPx + 3] : 255u;
            }
        }
        return true;
    }

    struct CachedRgbaPng
    {
        int w = 0;
        int h = 0;
        std::vector<uint8_t> pixels;
    };

    std::mutex g_pngCacheMutex;
    std::unordered_map<std::string, std::shared_ptr<const CachedRgbaPng>> g_pngCache;

    void invalidatePngCache(const std::string &path)
    {
        std::lock_guard<std::mutex> lock(g_pngCacheMutex);
        if (path.empty())
            g_pngCache.clear();
        else
            g_pngCache.erase(path);
    }

    std::shared_ptr<const CachedRgbaPng> loadVirtualPngRgba(const char *path)
    {
        if (!path || !*path)
            return nullptr;
        {
            std::lock_guard<std::mutex> lock(g_pngCacheMutex);
            const auto it = g_pngCache.find(path);
            if (it != g_pngCache.end())
                return it->second;
        }
        std::vector<uint8_t> bytes;
        if (!readWholeRmlFile(path, bytes))
            return nullptr;
        int w = 0, h = 0, comp = 0;
        stbi_uc *decoded = stbi_load_from_memory(bytes.data(), static_cast<int>(bytes.size()), &w, &h, &comp, 4);
        if (!decoded || w <= 0 || h <= 0)
        {
            if (decoded)
                stbi_image_free(decoded);
            return nullptr;
        }
        auto entry = std::make_shared<CachedRgbaPng>();
        entry->w = w;
        entry->h = h;
        const size_t nbytes = static_cast<size_t>(w) * static_cast<size_t>(h) * 4u;
        entry->pixels.assign(decoded, decoded + nbytes);
        stbi_image_free(decoded);

        std::lock_guard<std::mutex> lock(g_pngCacheMutex);
        auto [it, inserted] = g_pngCache.emplace(path, entry);
        return it->second;
    }

    void sampleRgbaBilinear(const CachedRgbaPng &img, float u, float v, uint8_t out[4])
    {
        const float fx = std::clamp(u, 0.0f, 1.0f) * static_cast<float>(std::max(1, img.w - 1));
        const float fy = std::clamp(v, 0.0f, 1.0f) * static_cast<float>(std::max(1, img.h - 1));
        const int x0 = std::clamp(static_cast<int>(std::floor(fx)), 0, img.w - 1);
        const int y0 = std::clamp(static_cast<int>(std::floor(fy)), 0, img.h - 1);
        const int x1 = std::min(x0 + 1, img.w - 1);
        const int y1 = std::min(y0 + 1, img.h - 1);
        const float tx = fx - static_cast<float>(x0);
        const float ty = fy - static_cast<float>(y0);
        const size_t idx00 = (static_cast<size_t>(y0) * img.w + x0) * 4u;
        const size_t idx10 = (static_cast<size_t>(y0) * img.w + x1) * 4u;
        const size_t idx01 = (static_cast<size_t>(y1) * img.w + x0) * 4u;
        const size_t idx11 = (static_cast<size_t>(y1) * img.w + x1) * 4u;
        for (int c = 0; c < 4; ++c)
        {
            const float a = img.pixels[idx00 + c] + (img.pixels[idx10 + c] - img.pixels[idx00 + c]) * tx;
            const float b = img.pixels[idx01 + c] + (img.pixels[idx11 + c] - img.pixels[idx01 + c]) * tx;
            out[c] = static_cast<uint8_t>(std::clamp(std::lround(a + (b - a) * ty), 0l, 255l));
        }
    }

    void alphaOverPremulPixel(uint8_t *dstStraight, uint8_t pr, uint8_t pg, uint8_t pb, uint8_t pa)
    {
        if (pa == 0u)
            return;
        const float sa = static_cast<float>(pa) / 255.0f;
        const float invSa = 1.0f - sa;
        const float da = static_cast<float>(dstStraight[3]) / 255.0f;
        const float outA = sa + da * invSa;
        if (outA <= 1e-4f)
        {
            dstStraight[0] = dstStraight[1] = dstStraight[2] = dstStraight[3] = 0u;
            return;
        }
        const float srcPrem[3] = {static_cast<float>(pr), static_cast<float>(pg), static_cast<float>(pb)};
        for (int c = 0; c < 3; ++c)
        {
            const float dstPrem = static_cast<float>(dstStraight[c]) * da;
            const float outPrem = srcPrem[c] + dstPrem * invSa;
            dstStraight[c] = static_cast<uint8_t>(std::clamp(std::lround(outPrem / outA), 0l, 255l));
        }
        dstStraight[3] = static_cast<uint8_t>(std::clamp(std::lround(outA * 255.0f), 0l, 255l));
    }

    ps2gameui::JudgmentRingShaderDrawFn g_ringShaderDrawFn = nullptr;
    void *g_ringShaderUserData = nullptr;
    float g_renderTimeSec = 0.0f;

    struct RingShaderPayload
    {
        ps2gameui::JudgmentRingShaderParams params;
        ImTextureData *dialTex = nullptr;
        ImTextureData *hubTex = nullptr;
        float displayW = 0.0f;
        float displayH = 0.0f;
    };

    void executeJudgmentRingCallback(const ImDrawList *, const ImDrawCmd *pcmd)
    {
        if (!pcmd || !pcmd->UserCallbackData || !g_ringShaderDrawFn)
            return;
        const auto *payload = static_cast<const RingShaderPayload *>(pcmd->UserCallbackData);
        ps2gameui::JudgmentRingShaderParams resolved = payload->params;
        if (payload->dialTex)
            resolved.dialTexId = static_cast<uint64_t>(payload->dialTex->GetTexID());
        if (payload->hubTex)
            resolved.hubTexId = static_cast<uint64_t>(payload->hubTex->GetTexID());
        const float clip[4] = {pcmd->ClipRect.x, pcmd->ClipRect.y, pcmd->ClipRect.z, pcmd->ClipRect.w};
        g_ringShaderDrawFn(resolved, clip, payload->displayW, payload->displayH, g_ringShaderUserData);
    }

    // ---- Shared RenderInterface targeting either pause-menu ImDrawList or HUD ImDrawList ----

    class RmlImGuiRenderInterface final : public Rml::RenderInterface
    {
    public:
        bool shuttingDown = false;

        void setTarget(ImDrawList *dl, float width, float height)
        {
            m_targetDrawList = dl;
            m_display = ImVec2(width, height);
        }

        void clearRingCallbacks()
        {
            m_ringCallbacks.clear();
        }

        ImTextureData *findTextureBySource(const std::string &source) const
        {
            const auto it = m_sourceMap.find(source);
            return (it != m_sourceMap.end()) ? it->second : nullptr;
        }

        void markTextureUsed(ImTextureData *tex)
        {
            if (tex)
                m_usedThisFrame.insert(tex);
        }

        bool emitJudgmentRingCallback(const ps2gameui::JudgmentRingShaderParams &params,
                                      ImTextureData *dialTex,
                                      ImTextureData *hubTex)
        {
            if (!g_ringShaderDrawFn || !dialTex || !hubTex)
                return false;
            ImDrawList *dl = m_targetDrawList;
            if (!dl && ImGui::GetCurrentContext())
                dl = ImGui::GetForegroundDrawList();
            if (!dl || m_display.x <= 1.0f || m_display.y <= 1.0f)
                return false;

            m_usedThisFrame.insert(dialTex);
            m_usedThisFrame.insert(hubTex);

            auto &payload = m_ringCallbacks.emplace_back();
            payload.params = params;
            payload.dialTex = dialTex;
            payload.hubTex = hubTex;
            payload.displayW = m_display.x;
            payload.displayH = m_display.y;

            dl->PushClipRect(m_scissor ? m_clipMin : ImVec2(0.0f, 0.0f),
                             m_scissor ? m_clipMax : m_display,
                             false);
            dl->AddCallback(&executeJudgmentRingCallback, &payload, 0u);
            dl->AddCallback(ImDrawCallback_ResetRenderState, nullptr, 0u);
            dl->PopClipRect();
            return true;
        }

        Rml::CompiledGeometryHandle CompileGeometry(Rml::Span<const Rml::Vertex> vertices,
                                                    Rml::Span<const int> indices) override
        {
            auto *g = new Geometry;
            g->vertices.reserve(vertices.size());
            for (const Rml::Vertex &v : vertices)
                g->vertices.push_back({ImVec2(v.position.x, v.position.y),
                                       ImVec2(v.tex_coord.x, v.tex_coord.y),
                                       straightColour(v.colour)});
            g->indices.assign(indices.begin(), indices.end());
            return reinterpret_cast<Rml::CompiledGeometryHandle>(g);
        }

        void RenderGeometry(Rml::CompiledGeometryHandle handle,
                            Rml::Vector2f translation,
                            Rml::TextureHandle texture) override
        {
            const auto *g = reinterpret_cast<const Geometry *>(handle);
            if (!g || g->vertices.empty() || g->indices.empty())
                return;
            ImDrawList *dl = m_targetDrawList;
            if (!dl && ImGui::GetCurrentContext())
                dl = ImGui::GetForegroundDrawList();
            if (!dl)
                return;

            ImTextureData *tex = reinterpret_cast<ImTextureData *>(texture);
            if (tex)
            {
                m_usedThisFrame.insert(tex);
            }
            else
            {
                tex = ensureWhiteTex();
                if (tex)
                    m_usedThisFrame.insert(tex);
            }

            dl->PushClipRect(m_scissor ? m_clipMin : ImVec2(0.0f, 0.0f),
                             m_scissor ? m_clipMax : m_display,
                             false);

            const bool hasUserTex = (tex != nullptr);
            ImTextureRef bindRef = hasUserTex ? tex->GetTexRef() : ImTextureRef();
            dl->PushTexture(bindRef);

            const ImVec2 whiteUv = (tex == m_whiteTex && tex)
                                       ? ImVec2(0.5f, 0.5f)
                                       : (dl->_Data ? dl->_Data->TexUvWhitePixel : ImVec2(0.5f, 0.5f));
            dl->PrimReserve(static_cast<int>(g->indices.size()), static_cast<int>(g->vertices.size()));
            const unsigned int base = dl->_VtxCurrentIdx;
            const bool sampleTex = (texture != 0);
            for (const ImDrawVert &v : g->vertices)
            {
                dl->PrimWriteVtx(ImVec2(v.pos.x + translation.x, v.pos.y + translation.y),
                                 sampleTex ? v.uv : whiteUv,
                                 v.col);
            }
            for (int i : g->indices)
                dl->PrimWriteIdx(static_cast<ImDrawIdx>(base + static_cast<unsigned int>(i)));
            dl->PopTexture();
            dl->PopClipRect();
        }

        void ReleaseGeometry(Rml::CompiledGeometryHandle handle) override
        {
            delete reinterpret_cast<Geometry *>(handle);
        }

        Rml::TextureHandle LoadTexture(Rml::Vector2i &textureDimensions, const Rml::String &source) override
        {
            std::vector<uint8_t> fileBytes;
            if (!readWholeRmlFile(source, fileBytes))
                return 0;

            if (looksLikeSvg(source, fileBytes))
            {
                auto doc = lunasvg::Document::loadFromData(reinterpret_cast<const char *>(fileBytes.data()),
                                                           fileBytes.size());
                if (!doc)
                    return 0;

                auto renderBgraToRgba = [&](int rw, int rh) -> lunasvg::Bitmap {
                    lunasvg::Bitmap rendered = doc->renderToBitmap(rw, rh);
                    if (rendered.valid() && rendered.data())
                    {
                        const size_t n = static_cast<size_t>(rendered.width()) * static_cast<size_t>(rendered.height()) * 4u;
                        uint8_t *p = rendered.data();
                        for (size_t i = 0; i < n; i += 4u)
                            std::swap(p[i], p[i + 2u]);
                    }
                    return rendered;
                };

                if (source.rfind("mem://sh_prompt_", 0) == 0 && source.find("_hc") == std::string::npos)
                {
                    const bool wide = (doc->width() > doc->height() * 1.15);
                    if (auto bezel = loadVirtualPngRgba(wide ? "mem://sh_prompt_pill.png" : "mem://sh_prompt_bezel.png"))
                    {
                        lunasvg::Bitmap glyphBmp = renderBgraToRgba(bezel->w, bezel->h);
                        if (glyphBmp.valid() && glyphBmp.data())
                        {
                            const uint8_t *gp = glyphBmp.data();
                            std::vector<uint8_t> comp = bezel->pixels;
                            const int bw = bezel->w;
                            const int bh = bezel->h;
                            const int gw = static_cast<int>(glyphBmp.width());
                            const int gh = static_cast<int>(glyphBmp.height());
                            // Dark engraved drop shadow under glyph strokes
                            for (int y = 0; y < bh; ++y)
                            {
                                const int sy = y - 2;
                                if (sy < 0 || sy >= gh)
                                    continue;
                                for (int x = 0; x < bw; ++x)
                                {
                                    const int sx = x - 1;
                                    if (sx < 0 || sx >= gw)
                                        continue;
                                    const uint8_t ga = gp[(static_cast<size_t>(sy) * gw + sx) * 4u + 3u];
                                    if (ga > 4u)
                                    {
                                        const uint8_t sa = static_cast<uint8_t>((static_cast<int>(ga) * 185) / 255);
                                        alphaOverPremulPixel(&comp[(static_cast<size_t>(y) * bw + x) * 4u], 0u, 0u, 0u, sa);
                                    }
                                }
                            }
                            for (int y = 0; y < bh && y < gh; ++y)
                            {
                                for (int x = 0; x < bw && x < gw; ++x)
                                {
                                    const uint8_t *spx = &gp[(static_cast<size_t>(y) * gw + x) * 4u];
                                    alphaOverPremulPixel(&comp[(static_cast<size_t>(y) * bw + x) * 4u],
                                                         spx[0], spx[1], spx[2], spx[3]);
                                }
                            }
                            textureDimensions = {bw, bh};
                            return rememberSource(source, createTextureFromStraightRgba(comp.data(), bw, bh));
                        }
                    }
                }

                const int w = std::max(1, static_cast<int>(std::lround(doc->width() > 0.5 ? doc->width() : 64.0)));
                const int h = std::max(1, static_cast<int>(std::lround(doc->height() > 0.5 ? doc->height() : 64.0)));
                lunasvg::Bitmap bmp = renderBgraToRgba(w, h);
                if (!bmp.valid() || !bmp.data())
                    return 0;

                textureDimensions = {static_cast<int>(bmp.width()), static_cast<int>(bmp.height())};
                return rememberSource(source, createTextureFromPremultipliedRgba(bmp.data(), textureDimensions.x, textureDimensions.y));
            }

            int w = 0, h = 0, comp = 0;
            if (stbi_uc *decoded = stbi_load_from_memory(fileBytes.data(), static_cast<int>(fileBytes.size()),
                                                         &w, &h, &comp, 4))
            {
                Rml::TextureHandle tex = 0;
                if (w > 0 && h > 0)
                {
                    textureDimensions = {w, h};
                    tex = rememberSource(source, createTextureFromStraightRgba(decoded, w, h));
                }
                stbi_image_free(decoded);
                return tex;
            }

            std::vector<uint8_t> tgaRgba;
            if (decodeUncompressedTga(fileBytes, tgaRgba, w, h))
            {
                if (source.rfind("mem://sh_face_", 0) == 0)
                {
                    bool hasSculptedAlpha = false;
                    for (size_t pi = 3u; pi < tgaRgba.size(); pi += 4u)
                    {
                        if (tgaRgba[pi] < 240u)
                        {
                            hasSculptedAlpha = true;
                            break;
                        }
                    }
                    if (!hasSculptedAlpha)
                    {
                        if (auto mask = loadVirtualPngRgba("mem://sh_portrait_mask.png"))
                        {
                            for (int y = 0; y < h; ++y)
                            {
                                const float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(h);
                                for (int x = 0; x < w; ++x)
                                {
                                    const float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(w);
                                    uint8_t mpx[4];
                                    sampleRgbaBilinear(*mask, u, v, mpx);
                                    uint8_t *px = &tgaRgba[(static_cast<size_t>(y) * w + x) * 4u];
                                    const int ma = mpx[3];
                                    const int newA = (static_cast<int>(px[3]) * ma) / 255;
                                    if (ma > 10 && ma < 245)
                                    {
                                        // Torn paper fiber warmth at frayed border
                                        const float rim = (1.0f - static_cast<float>(ma) / 255.0f) * 0.52f;
                                        for (int c = 0; c < 3; ++c)
                                        {
                                            const float blended = px[c] + (static_cast<float>(mpx[c]) - px[c]) * rim;
                                            px[c] = static_cast<uint8_t>(std::clamp(std::lround(blended), 0l, 255l));
                                        }
                                    }
                                    px[3] = static_cast<uint8_t>(newA);
                                }
                            }
                        }
                    }
                }
                textureDimensions = {w, h};
                return rememberSource(source, createTextureFromStraightRgba(tgaRgba.data(), w, h));
            }

            return 0;
        }

        Rml::TextureHandle GenerateTexture(Rml::Span<const Rml::byte> source, Rml::Vector2i size) override
        {
            if (size.x <= 0 || size.y <= 0 || source.size() < static_cast<size_t>(size.x) * static_cast<size_t>(size.y) * 4u)
                return 0;
            return createTextureFromPremultipliedRgba(source.data(), size.x, size.y);
        }

        void ReleaseTexture(Rml::TextureHandle texture) override
        {
            auto *tex = reinterpret_cast<ImTextureData *>(texture);
            if (!tex || shuttingDown)
                return;
            eraseSourceForTexture(tex);
            if (std::find(m_dying.begin(), m_dying.end(), tex) != m_dying.end())
                return;
            m_textures.erase(std::remove(m_textures.begin(), m_textures.end(), tex), m_textures.end());
            if (tex->Status == ImTextureStatus_Destroyed)
            {
                eraseTextureFromImGui(tex);
                delete tex;
                return;
            }
            if (m_usedThisFrame.count(tex) != 0u)
            {
                m_dying.push_back(tex);
                return;
            }
            if (tex->Status == ImTextureStatus_WantCreate)
            {
                eraseTextureFromImGui(tex);
                delete tex;
                return;
            }
            tex->DestroyPixels();
            tex->SetStatus(ImTextureStatus_WantDestroy);
            m_dying.push_back(tex);
        }

        void EnableScissorRegion(bool enable) override { m_scissor = enable; }

        void SetScissorRegion(Rml::Rectanglei r) override
        {
            m_clipMin = ImVec2(static_cast<float>(r.Left()), static_cast<float>(r.Top()));
            m_clipMax = ImVec2(static_cast<float>(r.Right()), static_cast<float>(r.Bottom()));
        }

        void collect()
        {
            m_usedThisFrame.clear();
            for (auto it = m_dying.begin(); it != m_dying.end();)
            {
                ImTextureData *tex = *it;
                if (tex->Status == ImTextureStatus_Destroyed)
                {
                    eraseTextureFromImGui(tex);
                    delete tex;
                    it = m_dying.erase(it);
                    continue;
                }
                if (tex->Status == ImTextureStatus_WantDestroy)
                {
                    ++tex->UnusedFrames;
                }
                else if (tex->Status == ImTextureStatus_OK || tex->Status == ImTextureStatus_WantUpdates)
                {
                    tex->DestroyPixels();
                    tex->SetStatus(ImTextureStatus_WantDestroy);
                    tex->UnusedFrames = 0;
                }
                ++it;
            }
        }

        bool hasPendingTextureOps() const
        {
            if (!m_dying.empty())
                return true;
            for (const ImTextureData *t : m_textures)
            {
                if (t && t->Status != ImTextureStatus_OK)
                    return true;
            }
            return m_whiteTex && m_whiteTex->Status != ImTextureStatus_OK;
        }

        // Ensures ImGui::GetPlatformIO().Textures knows about every tracked texture so Vulkan/SDL
        // uploads new HUD textures and cleans them up on shutdown even if ImGui::NewFrame() never ran.
        void syncPlatformTextures()
        {
            if (!ImGui::GetCurrentContext())
                return;
            auto &plat = ImGui::GetPlatformIO().Textures;
            auto ensureListed = [&](ImTextureData *tex) {
                if (!tex)
                    return;
                for (ImTextureData *existing : plat)
                    if (existing == tex)
                        return;
                plat.push_back(tex);
            };
            ensureListed(m_whiteTex);
            for (ImTextureData *t : m_textures)
                ensureListed(t);
            for (ImTextureData *t : m_dying)
                ensureListed(t);
        }

        void prepareShutdown()
        {
            shuttingDown = true;
            syncPlatformTextures();
        }

        void freeAll()
        {
            auto eraseAndDelete = [](ImTextureData *tex) {
                if (!tex)
                    return;
                eraseTextureFromImGui(tex);
                delete tex;
            };
            eraseAndDelete(m_whiteTex);
            m_whiteTex = nullptr;
            for (ImTextureData *tex : m_textures)
                eraseAndDelete(tex);
            for (ImTextureData *tex : m_dying)
                eraseAndDelete(tex);
            m_textures.clear();
            m_dying.clear();
            m_usedThisFrame.clear();
            m_sourceMap.clear();
            m_ringCallbacks.clear();
        }

    private:
        Rml::TextureHandle rememberSource(const std::string &source, Rml::TextureHandle tex)
        {
            if (tex != 0 && !source.empty())
                m_sourceMap[source] = reinterpret_cast<ImTextureData *>(tex);
            return tex;
        }

        void eraseSourceForTexture(ImTextureData *tex)
        {
            for (auto it = m_sourceMap.begin(); it != m_sourceMap.end();)
            {
                if (it->second == tex)
                    it = m_sourceMap.erase(it);
                else
                    ++it;
            }
        }
        static void eraseTextureFromImGui(ImTextureData *tex)
        {
            if (!tex || !ImGui::GetCurrentContext())
                return;
            if (tex->RefCount > 0)
                ImGui::UnregisterUserTexture(tex);
            ImGui::GetPlatformIO().Textures.find_erase(tex);
        }

        struct Geometry
        {
            std::vector<ImDrawVert> vertices;
            std::vector<int> indices;
        };

        ImTextureData *allocTexture(int w, int h)
        {
            auto *tex = new ImTextureData();
            tex->Create(ImTextureFormat_RGBA32, w, h);
            tex->UseColors = true;
            return tex;
        }

        Rml::TextureHandle registerTexture(ImTextureData *tex)
        {
            if (ImGui::GetCurrentContext())
                ImGui::RegisterUserTexture(tex);
            m_textures.push_back(tex);
            return reinterpret_cast<Rml::TextureHandle>(tex);
        }

        Rml::TextureHandle createTextureFromPremultipliedRgba(const Rml::byte *src, int w, int h)
        {
            ImTextureData *tex = allocTexture(w, h);
            unsigned char *dst = tex->Pixels;
            const size_t n = static_cast<size_t>(w) * static_cast<size_t>(h);
            for (size_t i = 0; i < n; ++i, src += 4, dst += 4)
            {
                const int a = src[3];
                for (int c = 0; c < 3; ++c)
                    dst[c] = static_cast<unsigned char>(a ? std::min(255, src[c] * 255 / a) : 0);
                dst[3] = static_cast<unsigned char>(a);
            }
            return registerTexture(tex);
        }

        Rml::TextureHandle createTextureFromStraightRgba(const uint8_t *src, int w, int h)
        {
            ImTextureData *tex = allocTexture(w, h);
            std::memcpy(tex->Pixels, src, static_cast<size_t>(w) * static_cast<size_t>(h) * 4u);
            return registerTexture(tex);
        }

        ImTextureData *ensureWhiteTex()
        {
            if (m_whiteTex)
                return m_whiteTex;
            m_whiteTex = allocTexture(1, 1);
            m_whiteTex->Pixels[0] = 255u;
            m_whiteTex->Pixels[1] = 255u;
            m_whiteTex->Pixels[2] = 255u;
            m_whiteTex->Pixels[3] = 255u;
            if (ImGui::GetCurrentContext())
                ImGui::RegisterUserTexture(m_whiteTex);
            return m_whiteTex;
        }

        ImDrawList *m_targetDrawList = nullptr;
        ImVec2 m_display{1280.0f, 720.0f};
        bool m_scissor = false;
        ImVec2 m_clipMin{0.0f, 0.0f};
        ImVec2 m_clipMax{0.0f, 0.0f};
        ImTextureData *m_whiteTex = nullptr;
        std::vector<ImTextureData *> m_textures;
        std::vector<ImTextureData *> m_dying;
        std::unordered_set<ImTextureData *> m_usedThisFrame;
        std::unordered_map<std::string, ImTextureData *> m_sourceMap;
        std::deque<RingShaderPayload> m_ringCallbacks;
    };

    std::unique_ptr<RmlHostFileInterface> g_fileInterface;
    std::unique_ptr<RmlImGuiRenderInterface> g_renderInterface;
    int g_rmlHostRefs = 0;
    bool g_rmlInitialised = false;

    void drainPendingTextureInvalidations()
    {
        std::vector<std::string> pending;
        {
            std::lock_guard<std::mutex> lock(g_virtualFileMutex);
            if (g_pendingReleaseSources.empty())
                return;
            pending.swap(g_pendingReleaseSources);
        }
        if (g_rmlInitialised && g_renderInterface)
        {
            for (const std::string &src : pending)
                Rml::ReleaseTexture(src, g_renderInterface.get());
        }
    }

    // ---- Shared helpers for UTF-8, Shift-JIS fallback & XML escaping ----

    void appendUtf8Codepoint(std::string &out, uint32_t cp)
    {
        if (cp < 0x80u)
        {
            out.push_back(static_cast<char>(cp));
        }
        else if (cp < 0x800u)
        {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
        else if (cp < 0x10000u)
        {
            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
        else if (cp <= 0x10FFFFu)
        {
            out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }

    size_t validUtf8Len(std::string_view s, size_t pos)
    {
        if (pos >= s.size())
            return 0;
        const uint8_t b0 = static_cast<uint8_t>(s[pos]);
        if (b0 < 0x80u)
            return 1;
        auto isCont = [&](size_t idx) -> bool {
            return idx < s.size() && (static_cast<uint8_t>(s[idx]) & 0xC0u) == 0x80u;
        };
        if ((b0 & 0xE0u) == 0xC0u)
        {
            if (!isCont(pos + 1))
                return 0;
            const uint32_t cp = ((b0 & 0x1Fu) << 6) | (static_cast<uint8_t>(s[pos + 1]) & 0x3Fu);
            return (cp >= 0x80u) ? 2u : 0u;
        }
        if ((b0 & 0xF0u) == 0xE0u)
        {
            if (!isCont(pos + 1) || !isCont(pos + 2))
                return 0;
            const uint32_t cp = ((b0 & 0x0Fu) << 12) |
                                ((static_cast<uint8_t>(s[pos + 1]) & 0x3Fu) << 6) |
                                (static_cast<uint8_t>(s[pos + 2]) & 0x3Fu);
            if (cp < 0x800u || (cp >= 0xD800u && cp <= 0xDFFFu))
                return 0;
            return 3u;
        }
        if ((b0 & 0xF8u) == 0xF0u)
        {
            if (!isCont(pos + 1) || !isCont(pos + 2) || !isCont(pos + 3))
                return 0;
            const uint32_t cp = ((b0 & 0x07u) << 18) |
                                ((static_cast<uint8_t>(s[pos + 1]) & 0x3Fu) << 12) |
                                ((static_cast<uint8_t>(s[pos + 2]) & 0x3Fu) << 6) |
                                (static_cast<uint8_t>(s[pos + 3]) & 0x3Fu);
            return (cp >= 0x10000u && cp <= 0x10FFFFu) ? 4u : 0u;
        }
        return 0;
    }

    bool isStrictValidUtf8(std::string_view s)
    {
        size_t i = 0;
        while (i < s.size())
        {
            const size_t n = validUtf8Len(s, i);
            if (n == 0)
                return false;
            i += n;
        }
        return true;
    }

    // Decodes common Shift-JIS ASCII/fullwidth punctuation seen in Shadow Hearts strings when bytes are not UTF-8.
    size_t decodeShiftJisCommon(std::string_view s, size_t pos, std::string &utf8Out)
    {
        if (pos + 1 >= s.size())
            return 0;
        const uint8_t b0 = static_cast<uint8_t>(s[pos]);
        const uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
        const bool leadValid = (b0 >= 0x81u && b0 <= 0x9Fu) || (b0 >= 0xE0u && b0 <= 0xFCu);
        const bool trailValid = (b1 >= 0x40u && b1 <= 0xFCu && b1 != 0x7Fu);
        if (!leadValid || !trailValid)
            return 0;

        if (b0 == 0x81u)
        {
            switch (b1)
            {
            case 0x40u: appendUtf8Codepoint(utf8Out, 0x20u); return 2u;
            case 0x41u: appendUtf8Codepoint(utf8Out, 0x3001u); return 2u;
            case 0x42u: appendUtf8Codepoint(utf8Out, 0x3002u); return 2u;
            case 0x43u: utf8Out.push_back(','); return 2u;
            case 0x44u: utf8Out.push_back('.'); return 2u;
            case 0x45u: appendUtf8Codepoint(utf8Out, 0x00B7u); return 2u;
            case 0x46u: utf8Out.push_back(':'); return 2u;
            case 0x47u: utf8Out.push_back(';'); return 2u;
            case 0x48u: utf8Out.push_back('?'); return 2u;
            case 0x49u: utf8Out.push_back('!'); return 2u;
            case 0x5Bu: appendUtf8Codepoint(utf8Out, 0x2014u); return 2u;
            case 0x5Cu: appendUtf8Codepoint(utf8Out, 0x2014u); return 2u;
            case 0x5Eu: utf8Out.push_back('/'); return 2u;
            case 0x60u: utf8Out.push_back('~'); return 2u;
            case 0x63u: utf8Out.append("..."); return 2u;
            case 0x65u: utf8Out.push_back('\''); return 2u;
            case 0x66u: utf8Out.push_back('\''); return 2u;
            case 0x67u: utf8Out.push_back('"'); return 2u;
            case 0x68u: utf8Out.push_back('"'); return 2u;
            case 0x69u: utf8Out.push_back('('); return 2u;
            case 0x6Au: utf8Out.push_back(')'); return 2u;
            case 0x75u: appendUtf8Codepoint(utf8Out, 0x300Cu); return 2u;
            case 0x76u: appendUtf8Codepoint(utf8Out, 0x300Du); return 2u;
            case 0x7Bu: utf8Out.push_back('+'); return 2u;
            case 0x7Cu: utf8Out.push_back('-'); return 2u;
            default: break;
            }
        }
        else if (b0 == 0x82u)
        {
            if (b1 >= 0x4Fu && b1 <= 0x58u)
            {
                utf8Out.push_back(static_cast<char>('0' + (b1 - 0x4Fu)));
                return 2u;
            }
            if (b1 >= 0x60u && b1 <= 0x79u)
            {
                utf8Out.push_back(static_cast<char>('A' + (b1 - 0x60u)));
                return 2u;
            }
            if (b1 >= 0x81u && b1 <= 0x9Au)
            {
                utf8Out.push_back(static_cast<char>('a' + (b1 - 0x81u)));
                return 2u;
            }
        }
        return 2u; // Consume unmapped Shift-JIS pair instead of emitting broken byte pairs into RML.
    }

    void appendXmlEscaped(std::string &out, std::string_view text)
    {
        for (char ch : text)
        {
            switch (ch)
            {
            case '&': out.append("&amp;"); break;
            case '<': out.append("&lt;"); break;
            case '>': out.append("&gt;"); break;
            case '"': out.append("&quot;"); break;
            case '\'': out.append("&#39;"); break;
            default: out.push_back(ch); break;
            }
        }
    }

    void appendPromptImgRml(std::string &out,
                            const ps2gameui::PromptGlyph &g,
                            bool highContrast,
                            bool colorblind)
    {
        std::string path = "mem://sh_prompt_";
        path += g.keyId.empty() ? "none" : g.keyId;
        if (highContrast)
            path += "_hc";
        if (colorblind)
            path += "_cb";
        path += ".svg";
        {
            std::lock_guard<std::mutex> lock(g_virtualFileMutex);
            auto it = g_virtualFiles.find(path);
            if (it == g_virtualFiles.end())
            {
                g_virtualFiles.emplace(path, g.svgMarkup);
            }
            else if (it->second != g.svgMarkup)
            {
                it->second = g.svgMarkup;
                queueVirtualSourceReleaseLocked(path);
            }
        }
        const bool wide = (g.svgMarkup.find("width=\"36dp\"") != std::string::npos);
        out += "<img class=\"prompt-svg-img\" src=\"";
        appendXmlEscaped(out, path);
        out += wide ? "\" style=\"width: 33dp; height: 22dp;\"/>"
                    : "\" style=\"width: 22dp; height: 22dp;\"/>";
    }

    // Maps remapped 0x100030[0..3] physical slots (0=East/Circle, 1=South/Cross, 2=North/Triangle, 3=West/Square)
    // per InitChk (0x319870) and GetKeyIconTexPos (0x407710): 1=0x0D(Confirm), 2=0x0E(Cancel), 3=0x0C(Tri), 4=0x0F(Sq).
    int resolveFaceSlot(int actionType, const uint8_t *buttonMap0x100030)
    {
        static constexpr uint8_t kDefaultMap[4] = {0x0Du, 0x0Eu, 0x0Cu, 0x0Fu};
        static constexpr uint8_t kTargetButtonId[4] = {0x0Du, 0x0Eu, 0x0Cu, 0x0Fu};
        const int idx = std::clamp(actionType - 1, 0, 3);
        const uint8_t *map = buttonMap0x100030 ? buttonMap0x100030 : kDefaultMap;
        const uint8_t want = kTargetButtonId[idx];
        for (int slot = 0; slot < 4; ++slot)
        {
            if (map[slot] == want)
                return slot;
        }
        return idx;
    }

    std::string buildBadgeSvg(std::string_view bgHex,
                              std::string_view strokeHex,
                              std::string_view shapeMarkup,
                              bool pillWide = false)
    {
        const int w = pillWide ? 36 : 24;
        const bool useMedallion = (bgHex != "#000000") && ps2gameui::hasVirtualFile("mem://sh_prompt_bezel.png");
        std::string s;
        s.reserve(256);
        s += "<svg width=\"";
        s += std::to_string(w);
        s += "dp\" height=\"24dp\" viewBox=\"0 0 ";
        s += std::to_string(w);
        s += " 24\">";
        if (useMedallion)
        {
            if (pillWide)
            {
                s += "<rect x=\"3\" y=\"4\" width=\"30\" height=\"16\" rx=\"5\" fill=\"none\" stroke=\"";
                s += strokeHex;
                s += "\" stroke-opacity=\"0.38\" stroke-width=\"1.0\"/>";
            }
            else
            {
                s += "<circle cx=\"12\" cy=\"12\" r=\"9.0\" fill=\"none\" stroke=\"";
                s += strokeHex;
                s += "\" stroke-opacity=\"0.42\" stroke-width=\"1.0\"/>";
            }
        }
        else if (pillWide)
        {
            s += "<rect x=\"1.5\" y=\"3\" width=\"33\" height=\"18\" rx=\"5\" fill=\"";
            s += bgHex;
            s += "\" stroke=\"";
            s += strokeHex;
            s += "\" stroke-width=\"1.6\"/>";
        }
        else
        {
            s += "<circle cx=\"12\" cy=\"12\" r=\"10.2\" fill=\"";
            s += bgHex;
            s += "\" stroke=\"";
            s += strokeHex;
            s += "\" stroke-width=\"1.6\"/>";
        }
        s += shapeMarkup;
        s += "</svg>";
        return s;
    }

    // Pure vector letter strokes so lunasvg renders Xbox/Nintendo letters sharply without system fonts.
    std::string vectorLetterMarkup(char ch, std::string_view colorHex, bool cbRing = false)
    {
        std::string s;
        if (cbRing)
        {
            s += "<circle cx=\"12\" cy=\"12\" r=\"8.2\" fill=\"none\" stroke=\"";
            s += colorHex;
            s += "\" stroke-width=\"1\" stroke-dasharray=\"2 1.5\"/>";
        }
        switch (ch)
        {
        case 'A':
            s += "<path d=\"M8.2 17 L12 6.8 L15.8 17 M9.4 13.8 H14.6\" fill=\"none\" stroke=\"";
            s += colorHex;
            s += "\" stroke-width=\"2.5\" stroke-linecap=\"round\" stroke-linejoin=\"round\"/>";
            break;
        case 'B':
            s += "<path d=\"M8.8 6.8 V17.2 H13.2 C15.4 17.2 15.6 12.2 12.9 12 H8.8 M12.9 12 C15.2 11.8 15 6.8 12.7 6.8 H8.8\" fill=\"none\" stroke=\"";
            s += colorHex;
            s += "\" stroke-width=\"2.4\" stroke-linecap=\"round\" stroke-linejoin=\"round\"/>";
            break;
        case 'X':
            s += "<path d=\"M8.1 7.3 L15.9 16.7 M15.9 7.3 L8.1 16.7\" fill=\"none\" stroke=\"";
            s += colorHex;
            s += "\" stroke-width=\"2.6\" stroke-linecap=\"round\"/>";
            break;
        case 'Y':
            s += "<path d=\"M8.0 7.3 L12 12.6 L16.0 7.3 M12 12.6 V17.4\" fill=\"none\" stroke=\"";
            s += colorHex;
            s += "\" stroke-width=\"2.5\" stroke-linecap=\"round\" stroke-linejoin=\"round\"/>";
            break;
        default:
            s += "<circle cx=\"12\" cy=\"12\" r=\"4\" fill=\"";
            s += colorHex;
            s += "\"/>";
            break;
        }
        return s;
    }

    // ---- Cached static UI triangles + Custom multi-stop Decorator & Mesh Canvas ----

    constexpr const char *kTriRightPath = "mem://sh_tri_right.svg";
    constexpr const char *kTriDownPath = "mem://sh_tri_down.svg";
    constexpr const char *kPagerPrevPath = "mem://sh_pager_prev.svg";
    constexpr const char *kPagerNextPath = "mem://sh_pager_next.svg";
    constexpr const char *kTriRightSvg =
        "<svg width=\"16\" height=\"14\" viewBox=\"0 0 16 14\">"
        "<polygon points=\"2,1 15,7 2,13\" fill=\"#FFE838\" stroke=\"#241600\" stroke-width=\"1.3\"/></svg>";
    constexpr const char *kTriDownSvg =
        "<svg width=\"16\" height=\"14\" viewBox=\"0 0 16 14\">"
        "<polygon points=\"2,2 14,2 8,12\" fill=\"#FFE838\" stroke=\"#241600\" stroke-width=\"1.3\"/></svg>";
    constexpr const char *kPagerPrevSvg =
        "<svg width=\"12\" height=\"12\" viewBox=\"0 0 12 12\">"
        "<polygon points=\"10,1 2,6 10,11\" fill=\"#48D8F0\" stroke=\"#0A1E28\" stroke-width=\"1.2\"/></svg>";
    constexpr const char *kPagerNextSvg =
        "<svg width=\"12\" height=\"12\" viewBox=\"0 0 12 12\">"
        "<polygon points=\"2,1 10,6 2,11\" fill=\"#48D8F0\" stroke=\"#0A1E28\" stroke-width=\"1.2\"/></svg>";

    void ensureStaticUiSvgs()
    {
        std::lock_guard<std::mutex> lock(g_virtualFileMutex);
        if (g_virtualFiles.find(kTriRightPath) == g_virtualFiles.end())
            g_virtualFiles.emplace(kTriRightPath, kTriRightSvg);
        if (g_virtualFiles.find(kTriDownPath) == g_virtualFiles.end())
            g_virtualFiles.emplace(kTriDownPath, kTriDownSvg);
        if (g_virtualFiles.find(kPagerPrevPath) == g_virtualFiles.end())
            g_virtualFiles.emplace(kPagerPrevPath, kPagerPrevSvg);
        if (g_virtualFiles.find(kPagerNextPath) == g_virtualFiles.end())
            g_virtualFiles.emplace(kPagerNextPath, kPagerNextSvg);
    }

    const char *triRightSrc()
    {
        return ps2gameui::hasVirtualFile("mem://sh_cursor_gold.png") ? "mem://sh_cursor_gold.png" : kTriRightPath;
    }

    const char *triDownSrc()
    {
        return ps2gameui::hasVirtualFile("mem://sh_keywait_gold.png") ? "mem://sh_keywait_gold.png" : kTriDownPath;
    }

    const char *pagerPrevSrc()
    {
        return ps2gameui::hasVirtualFile("mem://sh_pager_prev.png") ? "mem://sh_pager_prev.png" : kPagerPrevPath;
    }

    const char *pagerNextSrc()
    {
        return ps2gameui::hasVirtualFile("mem://sh_pager_next.png") ? "mem://sh_pager_next.png" : kPagerNextPath;
    }

    inline Rml::ColourbPremultiplied premulCol(uint8_t r, uint8_t g, uint8_t b, uint8_t a, float opacity = 1.0f)
    {
        return Rml::Colourb(r, g, b, a).ToPremultiplied(opacity);
    }

    inline Rml::ColourbPremultiplied toStopPremul(Rml::Colourb c, float opacity)
    {
        if (c.alpha == 0 || opacity <= 0.0f)
            return Rml::ColourbPremultiplied(c.red, c.green, c.blue, 0);
        return c.ToPremultiplied(opacity);
    }

    inline Rml::Colourb lerpColourb(Rml::Colourb a, Rml::Colourb b, float t)
    {
        const auto mix = [t](uint8_t c0, uint8_t c1) -> uint8_t {
            return static_cast<uint8_t>(std::clamp(std::lround(c0 + (c1 - c0) * t), 0l, 255l));
        };
        return Rml::Colourb(mix(a.red, b.red), mix(a.green, b.green), mix(a.blue, b.blue), mix(a.alpha, b.alpha));
    }

    void appendUvQuad(Rml::Mesh &mesh,
                      float x0,
                      float y0,
                      float x1,
                      float y1,
                      float u0,
                      float v0,
                      float u1,
                      float v1,
                      Rml::ColourbPremultiplied tl,
                      Rml::ColourbPremultiplied tr,
                      Rml::ColourbPremultiplied br,
                      Rml::ColourbPremultiplied bl)
    {
        const int base = static_cast<int>(mesh.vertices.size());
        mesh.vertices.push_back({{x0, y0}, tl, {u0, v0}});
        mesh.vertices.push_back({{x1, y0}, tr, {u1, v0}});
        mesh.vertices.push_back({{x1, y1}, br, {u1, v1}});
        mesh.vertices.push_back({{x0, y1}, bl, {u0, v1}});
        mesh.indices.push_back(base + 0);
        mesh.indices.push_back(base + 1);
        mesh.indices.push_back(base + 2);
        mesh.indices.push_back(base + 0);
        mesh.indices.push_back(base + 2);
        mesh.indices.push_back(base + 3);
    }

    void appendColoredQuad(Rml::Mesh &mesh,
                           float x0,
                           float y0,
                           float x1,
                           float y1,
                           Rml::ColourbPremultiplied tl,
                           Rml::ColourbPremultiplied tr,
                           Rml::ColourbPremultiplied br,
                           Rml::ColourbPremultiplied bl)
    {
        appendUvQuad(mesh, x0, y0, x1, y1, 0.0f, 0.0f, 1.0f, 1.0f, tl, tr, br, bl);
    }

    void appendMultiStopMesh(Rml::Mesh &mesh,
                             float w,
                             float h,
                             bool vertical,
                             const std::vector<std::pair<float, Rml::Colourb>> &stops,
                             float opacity)
    {
        if (stops.size() < 2u || w <= 0.0f || h <= 0.0f)
            return;
        for (size_t i = 0; i + 1u < stops.size(); ++i)
        {
            const float t0 = stops[i].first;
            const float t1 = stops[i + 1u].first;
            if (t1 <= t0)
                continue;
            const auto c0 = toStopPremul(stops[i].second, opacity);
            const auto c1 = toStopPremul(stops[i + 1u].second, opacity);
            if (vertical)
                appendUvQuad(mesh, 0.0f, t0 * h, w, t1 * h, 0.0f, t0, 1.0f, t1, c0, c0, c1, c1);
            else
                appendUvQuad(mesh, t0 * w, 0.0f, t1 * w, h, t0, 0.0f, t1, 1.0f, c0, c1, c1, c0);
        }
    }

    void appendNineSliceMeshXY(Rml::Mesh &mesh,
                               float w,
                               float h,
                               float cornerX,
                               float cornerY,
                               float uMargin,
                               float vMargin,
                               Rml::ColourbPremultiplied col)
    {
        if (w <= 1.0f || h <= 1.0f)
            return;
        const float cw = std::min(cornerX, w * 0.45f);
        const float ch = std::min(cornerY, h * 0.45f);
        const float xs[4] = {0.0f, cw, w - cw, w};
        const float ys[4] = {0.0f, ch, h - ch, h};
        const float us[4] = {0.0f, uMargin, 1.0f - uMargin, 1.0f};
        const float vs[4] = {0.0f, vMargin, 1.0f - vMargin, 1.0f};
        for (int r = 0; r < 3; ++r)
        {
            if (ys[r + 1] <= ys[r])
                continue;
            for (int c = 0; c < 3; ++c)
            {
                if (xs[c + 1] <= xs[c])
                    continue;
                appendUvQuad(mesh, xs[c], ys[r], xs[c + 1], ys[r + 1],
                             us[c], vs[r], us[c + 1], vs[r + 1], col, col, col, col);
            }
        }
    }

    void appendNineSliceMesh(Rml::Mesh &mesh,
                             float w,
                             float h,
                             float cornerPx,
                             float uvMargin,
                             Rml::ColourbPremultiplied col)
    {
        const float c = std::min({cornerPx, w * 0.36f, h * 0.36f});
        appendNineSliceMeshXY(mesh, w, h, c, c, uvMargin, uvMargin, col);
    }

    void appendHollowShadow(Rml::Mesh &mesh, float w, float h, float opacity)
    {
        const float ox = 1.5f;
        const float oy = 2.0f;
        const float bar = 1.5f;
        const auto cIn = premulCol(0, 0, 0, 72, opacity);
        const auto cOut = toStopPremul({0, 0, 0, 0}, opacity);
        // Outer edge shadow strips only (keeps center glass 100% transparent for stacked WINFRAME windows).
        appendUvQuad(mesh, ox, h, w + ox, h + oy + bar, 0.f, 0.f, 1.f, 1.f, cIn, cIn, cOut, cOut);
        appendUvQuad(mesh, w, oy, w + ox + bar, h, 0.f, 0.f, 1.f, 1.f, cIn, cOut, cOut, cIn);
    }

    void appendPanelDropShadow(Rml::Mesh &mesh, float w, float h, float opacity)
    {
        const float ox = 3.0f;
        const float oy = 5.0f;
        const float spread = 6.0f;
        const auto cIn = premulCol(0, 0, 0, 148, opacity);
        const auto cOut = toStopPremul({0, 0, 0, 0}, opacity);
        appendUvQuad(mesh, ox, oy, w + ox, h + oy, 0.f, 0.f, 1.f, 1.f, cIn, cIn, cIn, cIn);
        appendUvQuad(mesh, ox, oy - spread, w + ox, oy, 0.f, 0.f, 1.f, 1.f, cOut, cOut, cIn, cIn);
        appendUvQuad(mesh, ox, h + oy, w + ox, h + oy + spread, 0.f, 0.f, 1.f, 1.f, cIn, cIn, cOut, cOut);
        appendUvQuad(mesh, ox - spread, oy, ox, h + oy, 0.f, 0.f, 1.f, 1.f, cOut, cIn, cIn, cOut);
        appendUvQuad(mesh, w + ox, oy, w + ox + spread, h + oy, 0.f, 0.f, 1.f, 1.f, cIn, cOut, cOut, cIn);
    }

    uint64_t hashCombine(uint64_t seed, uint64_t val)
    {
        return seed ^ (val + 0x9e3779b97f4a7c15ull + (seed << 6) + (seed >> 2));
    }

    uint64_t hashString(uint64_t seed, std::string_view s)
    {
        seed = hashCombine(seed, static_cast<uint64_t>(s.size()));
        for (unsigned char c : s)
            seed = hashCombine(seed * 1099511628211ull, c);
        return seed;
    }

    class ShFxDecorator final : public Rml::Decorator
    {
    public:
        enum class Preset : uint8_t
        {
            DialogBand,
            DialogBandSubBg,
            DialogBandHc,
            MenuVignette,
            MenuVignetteHc,
            BtlBanner,
            BtlBannerHc,
            BtlCmd,
            BtlCmdHc,
            BtlHint,
            BtlHintHc,
            PromptStrip,
            GothicPanel,
            GothicSearch,
            GothicAlarm,
            GothicTimer,
            GothicEnd,
            GothicTitleMenu,
            TitleRibbon,
            StatusSeal,
            WinFrameHd,
            ScrollFrame,
            GothicSidebar,
            GothicBackdrop,
            SpeakerCartouche,
            TabActive,
            PanelElegant,
            PartyBannerScroll,
            SaveSlotScroll,
            ModalScroll,
            DialogueScroll,
        };

        struct DecoData
        {
            Rml::Geometry geo;
            Rml::Geometry shadowGeo;
            std::unique_ptr<Rml::TextureSource> tex;
        };

        explicit ShFxDecorator(Preset p) : m_preset(p) {}

        Rml::DecoratorDataHandle GenerateElementData(Rml::Element *element, Rml::BoxArea paintArea) const override
        {
            if (!element || !element->GetRenderManager())
                return INVALID_DECORATORDATAHANDLE;
            const Rml::RenderBox box = element->GetRenderBox(paintArea);
            const Rml::Vector2f sz = box.GetFillSize();
            if (sz.x <= 1.0f || sz.y <= 1.0f)
                return INVALID_DECORATORDATAHANDLE;
            const float opacity = element->GetComputedValues().opacity();

            Rml::Mesh mesh;
            Rml::Mesh shadowMesh;
            const char *texPath = nullptr;
            const bool hasWash = ps2gameui::hasVirtualFile("mem://sh_wash_grain.png");
            const bool hasGothic = ps2gameui::hasVirtualFile("mem://sh_gothic_panel.png");
            const bool hasWinFrame = ps2gameui::hasVirtualFile("mem://sh_winframe_hd.png");
            const bool hasFlourish = ps2gameui::hasVirtualFile("mem://sh_title_flourish.png");
            const bool hasStatusSeal = ps2gameui::hasVirtualFile("mem://sh_status_seal.png");
            const bool hasScrollFrame = ps2gameui::hasVirtualFile("mem://sh_scroll_frame.png");
            const bool hasGothicSidebar = ps2gameui::hasVirtualFile("mem://sh_gothic_sidebar.png");
            const bool hasGothicBackdrop = ps2gameui::hasVirtualFile("mem://sh_gothic_backdrop.png");
            const bool hasSpeakerCartouche = ps2gameui::hasVirtualFile("mem://sh_speaker_cartouche.png");
            const bool hasTabActive = ps2gameui::hasVirtualFile("mem://sh_gothic_tab_active.png");
            const bool hasPanelElegant = ps2gameui::hasVirtualFile("mem://sh_panel_elegant.png");
            const bool hasPartyBannerScroll = ps2gameui::hasVirtualFile("mem://sh_party_banner_scroll.png");
            const bool hasSaveSlotScroll = ps2gameui::hasVirtualFile("mem://sh_save_slot_scroll.png");
            const bool hasModalScroll = ps2gameui::hasVirtualFile("mem://sh_modal_scroll.png");
            const bool hasDialogueScroll = ps2gameui::hasVirtualFile("mem://sh_dialogue_scroll_1620.png");
            const bool hasBtlCmdPlate = ps2gameui::hasVirtualFile("mem://sh_btl_cmd_plate.png");
            const bool hasBtlEnemyBanner = ps2gameui::hasVirtualFile("mem://sh_btl_enemy_banner.png");

            auto addFallbackPanel = [&](Rml::Colourb bg, Rml::Colourb borderCol, float bPx) {
                appendPanelDropShadow(shadowMesh, sz.x, sz.y, opacity);
                const auto bc = toStopPremul(borderCol, opacity);
                const auto fc = toStopPremul(bg, opacity);
                appendColoredQuad(mesh, 0.0f, 0.0f, sz.x, sz.y, bc, bc, bc, bc);
                if (sz.x > bPx * 2.0f && sz.y > bPx * 2.0f)
                    appendColoredQuad(mesh, bPx, bPx, sz.x - bPx, sz.y - bPx, fc, fc, fc, fc);
            };

            switch (m_preset)
            {
            case Preset::DialogBand:
            case Preset::DialogBandSubBg:
                if (hasScrollFrame)
                {
                    texPath = "mem://sh_scroll_frame.png";
                    appendPanelDropShadow(shadowMesh, sz.x, sz.y, opacity);
                    const uint8_t bgA = (m_preset == Preset::DialogBandSubBg) ? 242u : 226u;
                    const auto bgCol = premulCol(12, 10, 9, bgA, opacity);
                    appendUvQuad(shadowMesh, 8.0f, 8.0f, std::max(8.0f, sz.x - 8.0f), std::max(8.0f, sz.y - 8.0f),
                                 0.f, 0.f, 1.f, 1.f, bgCol, bgCol, bgCol, bgCol);
                    const float cY = std::min(sz.y * 0.42f, 58.0f);
                    const float cX = std::min(sz.x * 0.22f, cY * 1.18f);
                    appendNineSliceMeshXY(mesh, sz.x, sz.y, cX, cY, 0.18f, 0.40f, premulCol(255, 250, 240, 255, opacity));
                }
                else
                {
                    if (hasWash)
                        texPath = "mem://sh_wash_grain.png";
                    appendMultiStopMesh(mesh, sz.x, sz.y, true,
                                        {{0.00f, {6, 6, 8, 0}},
                                         {0.11f, {8, 8, 12, (m_preset == Preset::DialogBandSubBg) ? Rml::byte(214) : Rml::byte(184)}},
                                         {0.88f, {7, 7, 10, (m_preset == Preset::DialogBandSubBg) ? Rml::byte(226) : Rml::byte(198)}},
                                         {1.00f, {6, 6, 8, 32}}},
                                        opacity);
                }
                break;
            case Preset::DialogBandHc:
                appendMultiStopMesh(mesh, sz.x, sz.y, true,
                                    {{0.00f, {0, 0, 0, 0}},
                                     {0.08f, {0, 0, 0, 244}},
                                     {0.92f, {0, 0, 0, 244}},
                                     {1.00f, {0, 0, 0, 72}}},
                                    opacity);
                appendColoredQuad(mesh, 0.0f, 0.0f, sz.x, 1.5f,
                                  premulCol(255, 255, 255, 220, opacity), premulCol(255, 255, 255, 220, opacity),
                                  premulCol(255, 255, 255, 220, opacity), premulCol(255, 255, 255, 220, opacity));
                break;
            case Preset::MenuVignette:
            case Preset::MenuVignetteHc:
            {
                const bool hc = (m_preset == Preset::MenuVignetteHc);
                const Rml::Colourb inner = hc ? Rml::Colourb(4, 6, 10, 196) : Rml::Colourb(8, 12, 22, 122);
                const Rml::Colourb outer = hc ? Rml::Colourb(2, 3, 6, 240) : Rml::Colourb(4, 6, 12, 189);
                const float cx = 0.38f * sz.x;
                const float cy = 0.45f * sz.y;
                const float rx = std::max(1.0f, 0.68f * std::max(sz.x, sz.y));
                const float ry = std::max(1.0f, 0.68f * std::max(sz.x, sz.y));
                constexpr int kGrid = 8;
                mesh.vertices.reserve((kGrid + 1) * (kGrid + 1));
                for (int gy = 0; gy <= kGrid; ++gy)
                {
                    const float y = (static_cast<float>(gy) / kGrid) * sz.y;
                    for (int gx = 0; gx <= kGrid; ++gx)
                    {
                        const float x = (static_cast<float>(gx) / kGrid) * sz.x;
                        const float dx = (x - cx) / rx;
                        const float dy = (y - cy) / ry;
                        const float t = std::clamp(std::sqrt(dx * dx + dy * dy), 0.0f, 1.0f);
                        mesh.vertices.push_back({{x, y}, lerpColourb(inner, outer, t).ToPremultiplied(opacity), {0.0f, 0.0f}});
                    }
                }
                for (int gy = 0; gy < kGrid; ++gy)
                {
                    for (int gx = 0; gx < kGrid; ++gx)
                    {
                        const int v00 = gy * (kGrid + 1) + gx;
                        const int v10 = v00 + 1;
                        const int v01 = v00 + (kGrid + 1);
                        const int v11 = v01 + 1;
                        mesh.indices.push_back(v00);
                        mesh.indices.push_back(v10);
                        mesh.indices.push_back(v11);
                        mesh.indices.push_back(v00);
                        mesh.indices.push_back(v11);
                        mesh.indices.push_back(v01);
                    }
                }
                break;
            }
            case Preset::BtlBanner:
                if (hasBtlEnemyBanner)
                {
                    texPath = "mem://sh_btl_enemy_banner.png";
                    appendPanelDropShadow(shadowMesh, sz.x, sz.y, opacity * 0.7f);
                    const auto c = premulCol(255, 250, 242, 250, opacity);
                    appendUvQuad(mesh, 0.0f, 0.0f, sz.x, sz.y, 0.f, 0.f, 1.f, 1.f, c, c, c, c);
                }
                else
                {
                    if (hasWash)
                        texPath = "mem://sh_wash_grain.png";
                    appendMultiStopMesh(mesh, sz.x, sz.y, false,
                                        {{0.00f, {52, 44, 36, 0}},
                                         {0.14f, {78, 66, 54, 226}},
                                         {0.86f, {112, 96, 78, 232}},
                                         {1.00f, {112, 96, 78, 0}}},
                                        opacity);
                }
                break;
            case Preset::BtlBannerHc:
                appendMultiStopMesh(mesh, sz.x, sz.y, false,
                                    {{0.00f, {8, 8, 8, 0}},
                                     {0.14f, {8, 8, 8, 245}},
                                     {0.86f, {16, 16, 16, 245}},
                                     {1.00f, {16, 16, 16, 0}}},
                                    opacity);
                break;
            case Preset::BtlCmd:
                if (hasBtlCmdPlate)
                {
                    texPath = "mem://sh_btl_cmd_plate.png";
                    const float x0 = sz.x * (25.0f / 396.0f);
                    const float x1 = sz.x * (371.0f / 396.0f);
                    appendPanelDropShadow(shadowMesh, x1 - x0, sz.y, opacity * 0.8f);
                    for (auto &v : shadowMesh.vertices)
                        v.position.x += x0;
                    const auto c = premulCol(255, 250, 242, 248, opacity);
                    appendUvQuad(mesh, x0, 0.0f, x1, sz.y, 0.f, 0.f, 1.f, 1.f, c, c, c, c);
                }
                else
                {
                    if (hasWash)
                        texPath = "mem://sh_wash_grain.png";
                    appendMultiStopMesh(mesh, sz.x, sz.y, true,
                                        {{0.00f, {132, 114, 92, 226}},
                                         {0.55f, {78, 66, 51, 216}},
                                         {0.88f, {26, 21, 16, 192}},
                                         {1.00f, {18, 15, 12, 0}}},
                                        opacity);
                }
                break;
            case Preset::BtlCmdHc:
                appendMultiStopMesh(mesh, sz.x, sz.y, true,
                                    {{0.00f, {16, 16, 16, 245}},
                                     {0.75f, {8, 8, 8, 240}},
                                     {1.00f, {8, 8, 8, 20}}},
                                    opacity);
                break;
            case Preset::BtlHint:
                if (hasWash)
                    texPath = "mem://sh_wash_grain.png";
                appendMultiStopMesh(mesh, sz.x, sz.y, false,
                                    {{0.00f, {72, 60, 48, 226}},
                                     {0.72f, {48, 40, 32, 212}},
                                     {1.00f, {28, 24, 20, 0}}},
                                    opacity);
                break;
            case Preset::BtlHintHc:
                appendMultiStopMesh(mesh, sz.x, sz.y, false,
                                    {{0.00f, {8, 8, 8, 245}},
                                     {0.75f, {8, 8, 8, 240}},
                                     {1.00f, {8, 8, 8, 40}}},
                                    opacity);
                break;
            case Preset::PromptStrip:
                if (hasWash)
                    texPath = "mem://sh_wash_grain.png";
                appendMultiStopMesh(mesh, sz.x, sz.y, false,
                                    {{0.00f, {24, 20, 16, 0}},
                                     {0.08f, {26, 21, 17, 224}},
                                     {0.85f, {22, 18, 14, 218}},
                                     {1.00f, {18, 14, 11, 0}}},
                                    opacity);
                break;
            case Preset::GothicPanel:
            case Preset::GothicEnd:
            case Preset::GothicTitleMenu:
                if (hasGothic)
                {
                    texPath = "mem://sh_gothic_panel.png";
                    appendPanelDropShadow(shadowMesh, sz.x, sz.y, opacity);
                    if (m_preset == Preset::GothicTitleMenu)
                    {
                        // Solid dark backing inside title gothic plate so underlying PS2 title text never ghosts through.
                        const auto plate = premulCol(12, 10, 8, 255, opacity);
                        appendUvQuad(shadowMesh, 4.0f, 4.0f, std::max(4.0f, sz.x - 4.0f), std::max(4.0f, sz.y - 4.0f),
                                     0.f, 0.f, 1.f, 1.f, plate, plate, plate, plate);
                    }
                    const float corner = (m_preset == Preset::GothicEnd) ? 38.0f : 26.0f;
                    const auto tint = (m_preset == Preset::GothicEnd)
                                          ? premulCol(255, 248, 232, 246, opacity)
                                          : premulCol(248, 242, 232, (m_preset == Preset::GothicTitleMenu) ? 255 : 242, opacity);
                    appendNineSliceMesh(mesh, sz.x, sz.y, corner, 0.1875f, tint);
                }
                else
                {
                    const Rml::byte fallbackA = (m_preset == Preset::GothicTitleMenu) ? Rml::byte(255) : Rml::byte(232);
                    addFallbackPanel({16, 14, 12, fallbackA}, {184, 152, 92, 200}, 1.5f);
                }
                break;
            case Preset::GothicSearch:
                if (hasGothic)
                {
                    texPath = "mem://sh_gothic_panel.png";
                    appendPanelDropShadow(shadowMesh, sz.x, sz.y, opacity);
                    appendNineSliceMesh(mesh, sz.x, sz.y, 26.0f, 0.1875f, premulCol(182, 228, 255, 244, opacity));
                }
                else
                {
                    addFallbackPanel({12, 14, 20, 234}, {104, 200, 216, 200}, 1.5f);
                }
                break;
            case Preset::GothicAlarm:
                if (hasGothic)
                {
                    texPath = "mem://sh_gothic_panel.png";
                    appendPanelDropShadow(shadowMesh, sz.x, sz.y, opacity);
                    appendNineSliceMesh(mesh, sz.x, sz.y, 16.0f, 0.1875f, premulCol(255, 126, 118, 242, opacity));
                }
                else
                {
                    addFallbackPanel({36, 4, 4, 232}, {255, 64, 64, 220}, 2.0f);
                }
                break;
            case Preset::GothicTimer:
                if (hasGothic)
                {
                    texPath = "mem://sh_gothic_panel.png";
                    appendPanelDropShadow(shadowMesh, sz.x, sz.y, opacity);
                    appendNineSliceMesh(mesh, sz.x, sz.y, 16.0f, 0.1875f, premulCol(255, 228, 174, 240, opacity));
                }
                else
                {
                    addFallbackPanel({12, 10, 10, 228}, {200, 164, 88, 210}, 1.5f);
                }
                break;
            case Preset::TitleRibbon:
                appendMultiStopMesh(shadowMesh, sz.x, sz.y, false,
                                    {{0.00f, {10, 8, 8, 0}},
                                     {0.18f, {12, 10, 10, 198}},
                                     {0.82f, {12, 10, 10, 198}},
                                     {1.00f, {10, 8, 8, 0}}},
                                    opacity);
                if (hasFlourish)
                {
                    texPath = "mem://sh_title_flourish.png";
                    const auto col = premulCol(255, 236, 182, 180, opacity);
                    appendUvQuad(mesh, sz.x * 0.04f, -sz.y * 0.12f, sz.x * 0.96f, sz.y * 1.12f,
                                 0.0f, 0.0f, 1.0f, 1.0f, col, col, col, col);
                }
                else
                {
                    const auto bar = premulCol(200, 164, 88, 150, opacity);
                    appendColoredQuad(mesh, 0.0f, 0.0f, sz.x, 1.0f, bar, bar, bar, bar);
                    appendColoredQuad(mesh, 0.0f, sz.y - 1.0f, sz.x, sz.y, bar, bar, bar, bar);
                }
                break;
            case Preset::StatusSeal:
                if (hasStatusSeal)
                {
                    texPath = "mem://sh_status_seal.png";
                    const auto col = premulCol(255, 232, 224, 248, opacity);
                    appendUvQuad(mesh, 0.0f, 0.0f, sz.x, sz.y, 0.0f, 0.0f, 1.0f, 1.0f, col, col, col, col);
                }
                else
                {
                    addFallbackPanel({74, 20, 20, 232}, {255, 112, 112, 220}, 1.0f);
                }
                break;
            case Preset::WinFrameHd:
                if (hasPanelElegant)
                {
                    texPath = "mem://sh_panel_elegant.png";
                    appendPanelDropShadow(shadowMesh, sz.x, sz.y, opacity * 0.65f);
                    appendNineSliceMesh(mesh, sz.x, sz.y, 18.0f, 0.16f, premulCol(255, 250, 240, 248, opacity));
                }
                else if (hasWinFrame)
                {
                    texPath = "mem://sh_winframe_hd.png";
                    appendHollowShadow(shadowMesh, sz.x, sz.y, opacity);
                    appendNineSliceMesh(mesh, sz.x, sz.y, 6.5f, 0.117f, premulCol(255, 250, 240, 248, opacity));
                }
                break;
            case Preset::ScrollFrame:
                if (hasScrollFrame)
                {
                    texPath = "mem://sh_scroll_frame.png";
                    appendPanelDropShadow(shadowMesh, sz.x, sz.y, opacity * 0.85f);
                    const auto bgCol = premulCol(14, 11, 10, 228, opacity);
                    appendUvQuad(shadowMesh, 7.0f, 7.0f, std::max(7.0f, sz.x - 7.0f), std::max(7.0f, sz.y - 7.0f),
                                 0.f, 0.f, 1.f, 1.f, bgCol, bgCol, bgCol, bgCol);
                    const float cY = std::min(sz.y * 0.42f, 52.0f);
                    const float cX = std::min(sz.x * 0.22f, cY * 1.18f);
                    appendNineSliceMeshXY(mesh, sz.x, sz.y, cX, cY, 0.18f, 0.40f, premulCol(255, 250, 240, 255, opacity));
                }
                else
                {
                    addFallbackPanel({16, 13, 12, 228}, {184, 152, 92, 210}, 1.5f);
                }
                break;
            case Preset::GothicSidebar:
                if (hasGothicSidebar)
                {
                    texPath = "mem://sh_gothic_sidebar.png";
                    const float padX = sz.x * (6.0f / 450.0f);
                    const float padY = sz.y * (6.0f / 886.0f);
                    const auto c = premulCol(255, 252, 245, 255, opacity);
                    appendUvQuad(mesh, padX, padY, sz.x - padX, sz.y - padY, 0.f, 0.f, 1.f, 1.f, c, c, c, c);
                }
                else
                {
                    addFallbackPanel({18, 14, 13, 242}, {184, 152, 92, 215}, 2.0f);
                }
                break;
            case Preset::GothicBackdrop:
                if (hasGothicBackdrop)
                {
                    texPath = "mem://sh_gothic_backdrop.png";
                    const auto c = premulCol(244, 236, 226, 242, opacity);
                    appendUvQuad(mesh, 0.0f, 0.0f, sz.x, sz.y, 0.f, 0.f, 1.f, 1.f, c, c, c, c);
                }
                else
                {
                    const auto c = premulCol(10, 8, 9, 218, opacity);
                    appendUvQuad(mesh, 0.0f, 0.0f, sz.x, sz.y, 0.f, 0.f, 1.f, 1.f, c, c, c, c);
                }
                break;
            case Preset::SpeakerCartouche:
                if (hasSpeakerCartouche)
                {
                    texPath = "mem://sh_speaker_cartouche.png";
                    const auto c = premulCol(255, 250, 242, 252, opacity);
                    appendNineSliceMeshXY(mesh, sz.x, sz.y, std::min(sz.x * 0.24f, 26.0f), std::min(sz.y * 0.30f, 12.0f),
                                          0.16f, 0.22f, c);
                }
                else
                {
                    addFallbackPanel({26, 18, 14, 236}, {176, 140, 82, 220}, 1.2f);
                }
                break;
            case Preset::TabActive:
                if (hasTabActive)
                {
                    texPath = "mem://sh_gothic_tab_active.png";
                    const auto c = premulCol(255, 252, 244, 255, opacity);
                    appendNineSliceMeshXY(mesh, sz.x, sz.y, std::min(sz.x * 0.24f, 28.0f), std::min(sz.y * 0.30f, 12.0f),
                                          0.16f, 0.22f, c);
                }
                else
                {
                    addFallbackPanel({86, 22, 20, 245}, {218, 178, 102, 240}, 1.5f);
                }
                break;
            case Preset::PanelElegant:
                if (hasPanelElegant)
                {
                    texPath = "mem://sh_panel_elegant.png";
                    appendPanelDropShadow(shadowMesh, sz.x, sz.y, opacity * 0.78f);
                    const float cX = std::min(sz.x * 0.30f, 32.0f);
                    const float cY = std::min(sz.y * 0.30f, 32.0f);
                    appendNineSliceMeshXY(mesh, sz.x, sz.y, cX, cY, 48.0f / 760.0f, 48.0f / 540.0f,
                                          premulCol(255, 250, 240, 250, opacity));
                }
                else
                {
                    addFallbackPanel({15, 13, 12, 236}, {180, 148, 90, 205}, 1.5f);
                }
                break;
            case Preset::PartyBannerScroll:
            case Preset::SaveSlotScroll:
            case Preset::ModalScroll:
            case Preset::DialogueScroll:
            {
                const char *scrollTex = nullptr;
                if (m_preset == Preset::PartyBannerScroll && hasPartyBannerScroll)
                    scrollTex = "mem://sh_party_banner_scroll.png";
                else if (m_preset == Preset::SaveSlotScroll && hasSaveSlotScroll)
                    scrollTex = "mem://sh_save_slot_scroll.png";
                else if (m_preset == Preset::ModalScroll && hasModalScroll)
                    scrollTex = "mem://sh_modal_scroll.png";
                else if (m_preset == Preset::DialogueScroll && hasDialogueScroll)
                    scrollTex = "mem://sh_dialogue_scroll_1620.png";
                if (scrollTex)
                {
                    texPath = scrollTex;
                    if (m_preset == Preset::DialogueScroll)
                    {
                        appendPanelDropShadow(shadowMesh, sz.x, sz.y, opacity * 0.72f);
                        const float inX = sz.x * 0.042f;
                        const float inY = sz.y * 0.13f;
                        const auto bgCol = premulCol(10, 8, 10, 224, opacity);
                        appendColoredQuad(shadowMesh, inX, inY, std::max(inX, sz.x - inX), std::max(inY, sz.y - inY),
                                          bgCol, bgCol, bgCol, bgCol);
                    }
                    const auto c = premulCol(255, 252, 246, 255, opacity);
                    appendUvQuad(mesh, 0.0f, 0.0f, sz.x, sz.y, 0.f, 0.f, 1.f, 1.f, c, c, c, c);
                }
                else if (hasScrollFrame)
                {
                    texPath = "mem://sh_scroll_frame.png";
                    const float cY = std::min(sz.y * 0.42f, 52.0f);
                    const float cX = std::min(sz.x * 0.22f, cY * 1.18f);
                    appendNineSliceMeshXY(mesh, sz.x, sz.y, cX, cY, 0.18f, 0.40f, premulCol(255, 250, 240, 255, opacity));
                }
                else
                {
                    addFallbackPanel({16, 13, 12, 228}, {184, 152, 92, 210}, 1.5f);
                }
                break;
            }
            }
            if (!mesh && !shadowMesh)
                return INVALID_DECORATORDATAHANDLE;
            auto *d = new DecoData();
            if (shadowMesh)
                d->shadowGeo = element->GetRenderManager()->MakeGeometry(std::move(shadowMesh));
            if (mesh)
                d->geo = element->GetRenderManager()->MakeGeometry(std::move(mesh));
            if (texPath)
                d->tex = std::make_unique<Rml::TextureSource>(texPath, "");
            return reinterpret_cast<Rml::DecoratorDataHandle>(d);
        }

        void ReleaseElementData(Rml::DecoratorDataHandle data) const override
        {
            delete reinterpret_cast<DecoData *>(data);
        }

        void RenderElement(Rml::Element *element, Rml::DecoratorDataHandle data) const override
        {
            auto *d = reinterpret_cast<DecoData *>(data);
            if (!d || !element)
                return;
            const Rml::Vector2f off = element->GetAbsoluteOffset(Rml::BoxArea::Padding);
            if (d->shadowGeo)
                d->shadowGeo.Render(off);
            if (d->geo)
            {
                Rml::Texture tex{};
                if (d->tex && element->GetRenderManager())
                    tex = d->tex->GetTexture(*element->GetRenderManager());
                if (tex)
                    d->geo.Render(off, tex);
                else
                    d->geo.Render(off);
            }
        }

    private:
        Preset m_preset;
    };

    class ShFxDecoratorInstancer final : public Rml::DecoratorInstancer
    {
    public:
        ShFxDecoratorInstancer()
        {
            m_presetId = RegisterProperty("preset", "dialog-band").AddParser("string").GetId();
            RegisterShorthand("decorator", "preset", Rml::ShorthandType::FallThrough);
        }

        Rml::SharedPtr<Rml::Decorator> InstanceDecorator(const Rml::String &,
                                                           const Rml::PropertyDictionary &props,
                                                           const Rml::DecoratorInstancerInterface &) override
        {
            const Rml::Property *p = props.GetProperty(m_presetId);
            const std::string key = p ? p->Get<Rml::String>() : std::string("dialog-band");
            using P = ShFxDecorator::Preset;
            static constexpr std::pair<const char *, P> kTable[] = {
                {"dialog-band", P::DialogBand},
                {"dialog-band-subbg", P::DialogBandSubBg},
                {"dialog-band-hc", P::DialogBandHc},
                {"menu-vignette", P::MenuVignette},
                {"menu-vignette-hc", P::MenuVignetteHc},
                {"btl-banner", P::BtlBanner},
                {"btl-banner-hc", P::BtlBannerHc},
                {"btl-cmd", P::BtlCmd},
                {"btl-cmd-hc", P::BtlCmdHc},
                {"btl-hint", P::BtlHint},
                {"btl-hint-hc", P::BtlHintHc},
                {"prompt-strip", P::PromptStrip},
                {"gothic-panel", P::GothicPanel},
                {"gothic-search", P::GothicSearch},
                {"gothic-alarm", P::GothicAlarm},
                {"gothic-timer", P::GothicTimer},
                {"gothic-end", P::GothicEnd},
                {"gothic-title-menu", P::GothicTitleMenu},
                {"title-ribbon", P::TitleRibbon},
                {"status-seal", P::StatusSeal},
                {"winframe-hd", P::WinFrameHd},
                {"scroll-frame", P::ScrollFrame},
                {"gothic-sidebar", P::GothicSidebar},
                {"gothic-backdrop", P::GothicBackdrop},
                {"speaker-cartouche", P::SpeakerCartouche},
                {"tab-active", P::TabActive},
                {"panel-elegant", P::PanelElegant},
                {"party-banner-scroll", P::PartyBannerScroll},
                {"save-slot-scroll", P::SaveSlotScroll},
                {"modal-scroll", P::ModalScroll},
                {"dialogue-scroll", P::DialogueScroll},
            };
            for (const auto &kv : kTable)
            {
                if (key == kv.first)
                    return Rml::MakeShared<ShFxDecorator>(kv.second);
            }
            return Rml::MakeShared<ShFxDecorator>(P::DialogBand);
        }

    private:
        Rml::PropertyId m_presetId = Rml::PropertyId::Invalid;
    };

    const ps2gameui::HudSnapshot *g_renderSnapPtr = nullptr;
    float g_renderParchmentProgress = 1.0f;
    bool g_renderHighContrast = false;
    bool g_renderColorblind = false;
    bool g_testForceSettled = false;

    bool shouldShowJudgmentRing(const ps2gameui::HudSnapshot &snap)
    {
        return snap.judgmentRing.active &&
               (snap.judgmentRing.rotating || (!snap.battleMenuOpen && !snap.battleSubmenuOpen));
    }

    class ShCanvasElement final : public Rml::Element
    {
    public:
        explicit ShCanvasElement(const Rml::String &tag) : Rml::Element(tag) {}

    protected:
        void OnAttributeChange(const Rml::ElementAttributes &changed) override
        {
            Rml::Element::OnAttributeChange(changed);
            if (changed.count("kind") || changed.count("src") || changed.count("pct") ||
                changed.count("row") || changed.count("mini") || changed.count("exp") ||
                changed.count("cb") || changed.count("hc") || changed.count("seq"))
            {
                if (changed.count("kind"))
                {
                    m_lastMaliceOrbSig = 0u;
                    m_lastRingZonesSig = 0u;
                    m_lastRingOverlaySig = 0u;
                }
                if (changed.count("src"))
                {
                    const Rml::String newSrc = GetAttribute<Rml::String>("src", "");
                    if (newSrc != m_src)
                    {
                        m_src = newSrc;
                        m_texSource = m_src.empty() ? nullptr : std::make_unique<Rml::TextureSource>(m_src, "");
                    }
                }
                m_dirty = true;
            }
        }

        void OnResize() override
        {
            Rml::Element::OnResize();
            m_dirty = true;
        }

        void OnRender() override
        {
            Rml::Element::OnRender();
            Rml::RenderManager *rm = GetRenderManager();
            if (!rm)
                return;
            const Rml::Vector2f sz = GetBox().GetSize(Rml::BoxArea::Content);
            if (sz.x <= 1.0f || sz.y <= 1.0f)
                return;
            const Rml::Vector2f pos = GetAbsoluteOffset(Rml::BoxArea::Content);
            const Rml::String kind = GetAttribute<Rml::String>("kind", "");
            if (kind == "portrait")
                renderPortrait(*rm, pos, sz);
            else if (kind == "parchment")
                renderParchment(*rm, pos, sz);
            else if (kind == "slash-bars")
                renderSlashBar(*rm, pos, sz);
            else if (kind == "malice")
                renderMalice(*rm, pos, sz);
            else if (kind == "ring")
                renderJudgmentRing(*rm, pos, sz);
            else if (kind == "underline")
                renderGothicUnderline(*rm, pos, sz);
            else if (kind == "modular-bar")
                renderModularBar(*rm, pos, sz);
        }

    private:
        void renderGothicUnderline(Rml::RenderManager &rm, Rml::Vector2f pos, Rml::Vector2f sz)
        {
            const bool hasArt = ps2gameui::hasVirtualFile("mem://sh_uf_tip_l.png") &&
                                ps2gameui::hasVirtualFile("mem://sh_uf_line.png") &&
                                ps2gameui::hasVirtualFile("mem://sh_uf_center.png") &&
                                ps2gameui::hasVirtualFile("mem://sh_uf_tip_r.png");
            if (!hasArt)
                return;
            if (!m_ufTipLSrc)
                m_ufTipLSrc = std::make_unique<Rml::TextureSource>("mem://sh_uf_tip_l.png", "");
            if (!m_ufLineSrc)
                m_ufLineSrc = std::make_unique<Rml::TextureSource>("mem://sh_uf_line.png", "");
            if (!m_ufCenterSrc)
                m_ufCenterSrc = std::make_unique<Rml::TextureSource>("mem://sh_uf_center.png", "");
            if (!m_ufTipRSrc)
                m_ufTipRSrc = std::make_unique<Rml::TextureSource>("mem://sh_uf_tip_r.png", "");

            Rml::Texture texL = m_ufTipLSrc->GetTexture(rm);
            Rml::Texture texLine = m_ufLineSrc->GetTexture(rm);
            Rml::Texture texC = m_ufCenterSrc->GetTexture(rm);
            Rml::Texture texR = m_ufTipRSrc->GetTexture(rm);
            if (!texL || !texLine || !texC || !texR)
                return;

            const int seq = GetAttribute<int>("seq", 0);
            if (seq != m_ufLastSeq)
            {
                m_ufLastSeq = seq;
                m_ufBornNs = SDL_GetTicksNS();
            }
            const uint64_t nowNs = SDL_GetTicksNS();
            if (m_ufBornNs == 0u)
                m_ufBornNs = nowNs;
            const float elapsed = g_testForceSettled ? 1.0f : (static_cast<float>(nowNs - m_ufBornNs) * 1e-9f);
            const float t = std::clamp(elapsed / 0.23f, 0.0f, 1.0f);
            const float ease = 0.05f + 0.95f * (1.0f - (1.0f - t) * (1.0f - t) * (1.0f - t));

            const float rawW = sz.x;
            const float h = sz.y;
            const float w = std::max(rawW, h * 4.4f);
            const float xOff = 0.5f * (rawW - w);
            float tipW = h * (178.0f / 115.0f);
            float ctrW = h * (230.0f / 115.0f);
            const float minTotal = 2.0f * tipW + ctrW;
            if (minTotal > w && minTotal > 1.0f)
            {
                const float s = w / minTotal;
                tipW *= s;
                ctrW *= s;
            }
            const float lineW = std::max(0.0f, (w - 2.0f * tipW - ctrW) * 0.5f);

            const float cx = 0.5f * rawW;
            const float halfVis = 0.5f * w * ease;
            const float clipL = cx - halfVis;
            const float clipR = cx + halfVis;
            const uint8_t a8 = static_cast<uint8_t>(std::clamp(std::lround(255.0f * std::min(1.0f, 0.45f + t * 1.6f)), 0l, 255l));
            const uint8_t aGlow = static_cast<uint8_t>(std::clamp(std::lround(145.0f * std::min(1.0f, 0.40f + t * 1.4f)), 0l, 255l));
            const auto colGlow = premulCol(235, 196, 128, aGlow);
            const auto col = premulCol(255, 252, 240, a8);

            auto drawPiece = [&](Rml::Texture &tex, float x0, float x1) {
                if (x1 <= x0 + 0.25f)
                    return;
                const float vx0 = std::max(x0, clipL);
                const float vx1 = std::min(x1, clipR);
                if (vx1 <= vx0 + 0.25f)
                    return;
                const float u0 = (vx0 - x0) / (x1 - x0);
                const float u1 = (vx1 - x0) / (x1 - x0);
                if (aGlow > 2u)
                {
                    Rml::Mesh mg;
                    appendUvQuad(mg, vx0, -2.5f, vx1, h + 2.5f, u0, 0.0f, u1, 1.0f, colGlow, colGlow, colGlow, colGlow);
                    rm.MakeGeometry(std::move(mg)).Render(pos, tex);
                }
                Rml::Mesh m;
                appendUvQuad(m, vx0, 0.0f, vx1, h, u0, 0.0f, u1, 1.0f, col, col, col, col);
                auto g = rm.MakeGeometry(std::move(m));
                g.Render(pos, tex);
            };

            const float x0 = xOff;
            const float x1 = x0 + tipW;
            const float x2 = x1 + lineW;
            const float x3 = x2 + ctrW;
            const float x4 = x3 + lineW;
            const float x5 = xOff + w;

            drawPiece(texL, x0, x1 + 0.5f);
            if (lineW > 0.5f)
                drawPiece(texLine, x1 - 0.5f, x2 + 0.5f);
            drawPiece(texC, x2 - 0.5f, x3 + 0.5f);
            if (lineW > 0.5f)
                drawPiece(texLine, x3 - 0.5f, x4 + 0.5f);
            drawPiece(texR, x4 - 0.5f, x5);
        }

        void renderModularBar(Rml::RenderManager &rm, Rml::Vector2f pos, Rml::Vector2f sz)
        {
            const bool hasArt = ps2gameui::hasVirtualFile("mem://sh_bar_cap_left.png") &&
                                ps2gameui::hasVirtualFile("mem://sh_bar_mid_clean.png") &&
                                ps2gameui::hasVirtualFile("mem://sh_bar_cap_right.png");
            if (!hasArt)
                return;
            if (!m_barCapLSrc)
                m_barCapLSrc = std::make_unique<Rml::TextureSource>("mem://sh_bar_cap_left.png", "");
            if (!m_barMidSrc)
                m_barMidSrc = std::make_unique<Rml::TextureSource>("mem://sh_bar_mid_clean.png", "");
            if (!m_barCapRSrc)
                m_barCapRSrc = std::make_unique<Rml::TextureSource>("mem://sh_bar_cap_right.png", "");
            if (!m_barDivSrc && ps2gameui::hasVirtualFile("mem://sh_bar_divider.png"))
                m_barDivSrc = std::make_unique<Rml::TextureSource>("mem://sh_bar_divider.png", "");

            Rml::Texture tL = m_barCapLSrc->GetTexture(rm);
            Rml::Texture tM = m_barMidSrc->GetTexture(rm);
            Rml::Texture tR = m_barCapRSrc->GetTexture(rm);
            if (!tL || !tM || !tR)
                return;

            const float w = sz.x;
            const float h = sz.y;
            const float capW = std::min(w * 0.25f, h * (77.0f / 116.0f));
            const auto col = premulCol(255, 252, 245, 255);
            auto renderQuadRect = [&](Rml::Texture &tex, float x0, float y0, float x1, float y1) {
                if (x1 <= x0 + 0.5f || y1 <= y0 + 0.5f)
                    return;
                Rml::Mesh m;
                appendUvQuad(m, x0, y0, x1, y1, 0.0f, 0.0f, 1.0f, 1.0f, col, col, col, col);
                auto g = rm.MakeGeometry(std::move(m));
                g.Render(pos, tex);
            };
            renderQuadRect(tL, 0.0f, 0.0f, capW, h);
            renderQuadRect(tM, std::max(0.0f, capW - 1.5f), 0.0f, std::min(w, w - capW + 1.5f), h);
            renderQuadRect(tR, w - capW, 0.0f, w, h);

            const int zones = GetAttribute<int>("zones", 1);
            if (zones == 3 && m_barDivSrc)
            {
                Rml::Texture tD = m_barDivSrc->GetTexture(rm);
                if (tD)
                {
                    const float insetX = w * (110.0f / 1808.0f);
                    const float innerW = std::max(1.0f, w - 2.0f * insetX);
                    const float divH = h * (78.0f / 112.0f);
                    const float divW = std::max(4.0f, divH * (20.0f / 74.0f));
                    const float divY0 = 0.5f * (h - divH);
                    const float divY1 = divY0 + divH;
                    const float d1 = insetX + innerW * (1.0f / 3.0f);
                    const float d2 = insetX + innerW * (2.0f / 3.0f);
                    renderQuadRect(tD, d1 - divW * 0.5f, divY0, d1 + divW * 0.5f, divY1);
                    renderQuadRect(tD, d2 - divW * 0.5f, divY0, d2 + divW * 0.5f, divY1);
                }
            }
        }

        void renderPortrait(Rml::RenderManager &rm, Rml::Vector2f pos, Rml::Vector2f sz)
        {
            const bool hasArch = ps2gameui::hasVirtualFile("mem://sh_portrait_arch.png");
            if (hasArch)
            {
                if (!m_archFrameSrc)
                    m_archFrameSrc = std::make_unique<Rml::TextureSource>("mem://sh_portrait_arch.png", "");
                if (!m_archVelvetSrc && ps2gameui::hasVirtualFile("mem://sh_portrait_arch_velvet.png"))
                    m_archVelvetSrc = std::make_unique<Rml::TextureSource>("mem://sh_portrait_arch_velvet.png", "");
                Rml::Texture frameTex = m_archFrameSrc->GetTexture(rm);
                Rml::Texture velvetTex = m_archVelvetSrc ? m_archVelvetSrc->GetTexture(rm) : Rml::Texture{};
                Rml::Texture faceTex = m_texSource ? m_texSource->GetTexture(rm) : Rml::Texture{};
                const auto tint = premulCol(255, 250, 242, 255);
                if (velvetTex)
                {
                    Rml::Mesh m;
                    appendUvQuad(m, 0.0f, 0.0f, sz.x, sz.y, 0.0f, 0.0f, 1.0f, 1.0f, tint, tint, tint, tint);
                    rm.MakeGeometry(std::move(m)).Render(pos, velvetTex);
                }
                if (faceTex)
                {
                    const bool isPreMaskedHd = (m_src.rfind("mem://hd_portrait_", 0) == 0);
                    const float padL = isPreMaskedHd ? 0.0f : sz.x * 0.12f;
                    const float padR = isPreMaskedHd ? 0.0f : sz.x * 0.12f;
                    const float padT = isPreMaskedHd ? 0.0f : sz.y * 0.30f;
                    const float padB = isPreMaskedHd ? 0.0f : sz.y * 0.10f;
                    Rml::Mesh m;
                    appendUvQuad(m, padL, padT, sz.x - padR, sz.y - padB, 0.0f, 0.0f, 1.0f, 1.0f, tint, tint, tint, tint);
                    rm.MakeGeometry(std::move(m)).Render(pos, faceTex);
                }
                if (frameTex)
                {
                    Rml::Mesh m;
                    appendUvQuad(m, 0.0f, 0.0f, sz.x, sz.y, 0.0f, 0.0f, 1.0f, 1.0f, tint, tint, tint, tint);
                    rm.MakeGeometry(std::move(m)).Render(pos, frameTex);
                }
                return;
            }
            const bool hasMask = ps2gameui::hasVirtualFile("mem://sh_portrait_mask.png");
            if (m_dirty || m_lastSize != sz || m_lastPortraitMasked != hasMask)
            {
                m_lastSize = sz;
                m_lastPortraitMasked = hasMask;
                m_dirty = false;

                if (hasMask)
                {
                    // Native FCE portraits already hold sculpted cutouts/inks; shifted black copies bleed through collar/hair slits.
                    m_geoShadow = Rml::Geometry{};

                    Rml::Mesh faceMesh;
                    const auto warmTint = premulCol(255, 246, 232, 255);
                    appendUvQuad(faceMesh, 0.0f, 0.0f, sz.x, sz.y, 0.f, 0.f, 1.f, 1.f,
                                 warmTint, warmTint, warmTint, warmTint);
                    m_geoMain = rm.MakeGeometry(std::move(faceMesh));
                    m_geoOverlay = Rml::Geometry{};
                }
                else
                {
                    static constexpr std::array<std::pair<float, float>, 20> kPoly = {{
                        {10.f, 14.f}, {22.f, 7.f},  {36.f, 11.f}, {52.f, 5.f},  {68.f, 10.f},
                        {84.f, 6.f},  {94.f, 16.f}, {91.f, 34.f}, {96.f, 52.f}, {90.f, 72.f},
                        {95.f, 92.f}, {88.f, 110.f},{72.f, 117.f},{54.f, 113.f},{34.f, 119.f},
                        {14.f, 114.f},{8.f, 96.f},  {12.f, 74.f}, {5.f, 54.f},  {11.f, 34.f},
                    }};
                    const int N = static_cast<int>(kPoly.size());

                    Rml::Mesh shadowMesh;
                    const float shOx = sz.x * 0.025f;
                    const float shOy = sz.y * 0.032f;
                    const float cx = 0.5f * sz.x;
                    const float cy = 0.5f * sz.y;
                    shadowMesh.vertices.push_back({{cx + shOx, cy + shOy}, premulCol(0, 0, 0, 174), {0.f, 0.f}});
                    for (int i = 0; i < N; ++i)
                    {
                        const float px = (kPoly[i].first / 102.0f) * sz.x;
                        const float py = (kPoly[i].second / 122.0f) * sz.y;
                        const float vx = px - cx;
                        const float vy = py - cy;
                        const float len = std::max(1.0f, std::sqrt(vx * vx + vy * vy));
                        const float expand = 5.0f;
                        shadowMesh.vertices.push_back({{px + shOx, py + shOy}, premulCol(0, 0, 0, 174), {0.f, 0.f}});
                        shadowMesh.vertices.push_back({{px + shOx + (vx / len) * expand, py + shOy + (vy / len) * expand},
                                                       premulCol(0, 0, 0, 0),
                                                       {0.f, 0.f}});
                    }
                    for (int i = 0; i < N; ++i)
                    {
                        const int i0 = 1 + i * 2;
                        const int i1 = 1 + ((i + 1) % N) * 2;
                        shadowMesh.indices.push_back(0);
                        shadowMesh.indices.push_back(i0);
                        shadowMesh.indices.push_back(i1);
                        shadowMesh.indices.push_back(i0);
                        shadowMesh.indices.push_back(i0 + 1);
                        shadowMesh.indices.push_back(i1 + 1);
                        shadowMesh.indices.push_back(i0);
                        shadowMesh.indices.push_back(i1 + 1);
                        shadowMesh.indices.push_back(i1);
                    }
                    m_geoShadow = rm.MakeGeometry(std::move(shadowMesh));

                    Rml::Mesh faceMesh;
                    Rml::Mesh glazeMesh;
                    const Rml::ColourbPremultiplied baseTint = premulCol(255, 245, 228, 255);
                    const Rml::ColourbPremultiplied sepiaGlaze = premulCol(216, 174, 114, 56);
                    faceMesh.vertices.push_back({{cx, cy}, baseTint, {0.5f, 0.5f}});
                    glazeMesh.vertices.push_back({{cx, cy}, sepiaGlaze, {0.5f, 0.5f}});
                    for (int i = 0; i < N; ++i)
                    {
                        const float u = kPoly[i].first / 102.0f;
                        const float v = kPoly[i].second / 122.0f;
                        faceMesh.vertices.push_back({{u * sz.x, v * sz.y}, baseTint, {u, v}});
                        glazeMesh.vertices.push_back({{u * sz.x, v * sz.y}, sepiaGlaze, {u, v}});
                    }
                    for (int i = 0; i < N; ++i)
                    {
                        const int a = 1 + i;
                        const int b = 1 + ((i + 1) % N);
                        faceMesh.indices.push_back(0);
                        faceMesh.indices.push_back(a);
                        faceMesh.indices.push_back(b);
                        glazeMesh.indices.push_back(0);
                        glazeMesh.indices.push_back(a);
                        glazeMesh.indices.push_back(b);
                    }
                    m_geoMain = rm.MakeGeometry(std::move(faceMesh));
                    m_geoOverlay = rm.MakeGeometry(std::move(glazeMesh));
                }
            }
            Rml::Texture tex = m_texSource ? m_texSource->GetTexture(rm) : Rml::Texture{};
            if (hasMask)
            {
                if (tex)
                {
                    if (m_geoShadow)
                        m_geoShadow.Render(pos, tex);
                    if (m_geoMain)
                        m_geoMain.Render(pos, tex);
                }
            }
            else
            {
                m_geoShadow.Render(pos);
                if (tex)
                    m_geoMain.Render(pos, tex);
                else
                    m_geoMain.Render(pos);
                m_geoOverlay.Render(pos);
            }
        }

        void renderParchment(Rml::RenderManager &rm, Rml::Vector2f pos, Rml::Vector2f sz)
        {
            const float p = std::clamp(g_renderParchmentProgress, 0.0f, 1.0f);
            const bool settled = (p >= 0.999f);
            Rml::Texture tex = m_texSource ? m_texSource->GetTexture(rm) : Rml::Texture{};
            const bool hasTex = static_cast<bool>(tex);

            auto appendTexturedQuad = [](Rml::Mesh &dst,
                                         float x0,
                                         float y0,
                                         float x1,
                                         float y1,
                                         float v0,
                                         float v1,
                                         Rml::ColourbPremultiplied col) {
                const int base = static_cast<int>(dst.vertices.size());
                dst.vertices.push_back({{x0, y0}, col, {0.0f, v0}});
                dst.vertices.push_back({{x1, y0}, col, {1.0f, v0}});
                dst.vertices.push_back({{x1, y1}, col, {1.0f, v1}});
                dst.vertices.push_back({{x0, y1}, col, {0.0f, v1}});
                dst.indices.push_back(base + 0);
                dst.indices.push_back(base + 1);
                dst.indices.push_back(base + 2);
                dst.indices.push_back(base + 0);
                dst.indices.push_back(base + 2);
                dst.indices.push_back(base + 3);
            };
            auto appendTornShadowPass = [&](Rml::Mesh &outShadow,
                                            float dx,
                                            float y0,
                                            float y1,
                                            float v0,
                                            float v1,
                                            float alphaScale) {
                if (!hasTex)
                {
                    const auto sh0 = premulCol(0, 0, 0, static_cast<uint8_t>(std::lround(174.0f * alphaScale)));
                    const auto shZero = premulCol(0, 0, 0, 0);
                    appendColoredQuad(outShadow, dx - 9.0f, y0 + 2.0f, dx + 2.0f, y1 + 2.0f, shZero, sh0, sh0, shZero);
                    appendColoredQuad(outShadow, dx + 2.0f, y0 + 2.0f, dx + sz.x * 0.14f, y1 + 2.0f, sh0, sh0, sh0, sh0);
                    return;
                }
                // Alpha-masked shifted copies follow the exact jagged PNG silhouette like CSS drop-shadow(-7px 2px 9px).
                static constexpr std::array<std::array<float, 3>, 3> kTaps = {{
                    {-10.0f, 3.0f, 64.0f},
                    {-7.0f, 2.0f, 102.0f},
                    {-3.5f, 1.0f, 74.0f},
                }};
                for (const auto &tap : kTaps)
                {
                    const uint8_t a8 = static_cast<uint8_t>(std::clamp(std::lround(tap[2] * alphaScale), 0l, 255l));
                    appendTexturedQuad(outShadow, dx + tap[0], y0 + tap[1], dx + sz.x + tap[0], y1 + tap[1],
                                       v0, v1, premulCol(0, 0, 0, a8));
                }
            };

            auto buildMeshes = [&](Rml::Mesh &outShadow, Rml::Mesh &outBody, Rml::Mesh &outGlow) {
                const float ease = 1.0f - std::pow(1.0f - p, 2.2f);
                const float front = ease * 1.06f;
                constexpr int kStrips = 28;
                const float stripH = sz.y / kStrips;

                if (settled)
                {
                    // Single contiguous quad when settled eliminates inter-strip overlap seams across scaled displays.
                    appendTornShadowPass(outShadow, 0.0f, 0.0f, sz.y, 0.0f, 1.0f, 1.0f);
                    if (hasTex)
                    {
                        appendTexturedQuad(outBody, 0.0f, 0.0f, sz.x, sz.y, 0.0f, 1.0f, premulCol(255, 255, 255, 255));
                    }
                    else
                    {
                        const auto cL = premulCol(220, 200, 166, 242);
                        const auto cR = premulCol(190, 168, 132, 242);
                        appendColoredQuad(outBody, sz.x * 0.08f, 0.0f, sz.x, sz.y, cL, cR, cR, cL);
                    }
                    return;
                }

                float prevY1 = 0.0f;
                for (int k = 0; k < kStrips; ++k)
                {
                    const float frac = (k + 0.5f) / static_cast<float>(kStrips);
                    if (frac > front + 0.08f)
                        continue;
                    const float alpha = std::clamp((front + 0.08f - frac) / 0.14f, 0.0f, 1.0f);
                    const float prox = std::clamp(1.0f - std::abs(frac - front) / 0.18f, 0.0f, 1.0f);
                    const float dx = -prox * (sz.x * 0.048f) * std::sin(prox * 3.14159265f * 0.9f);
                    const float dy = prox * (sz.y * 0.008f);
                    const float y0 = std::min(sz.y, (k == 0) ? (k * stripH + dy) : prevY1);
                    const float y1 = std::min(sz.y, std::floor((k + 1) * stripH + dy + 0.5f));
                    prevY1 = y1;
                    if (y1 <= y0)
                        continue;
                    const float v0 = static_cast<float>(k) / kStrips;
                    const float v1 = static_cast<float>(k + 1) / kStrips;

                    appendTornShadowPass(outShadow, dx, y0, y1, v0, v1, alpha);

                    const uint8_t a8 = static_cast<uint8_t>(std::clamp(std::lround(255.0f * alpha), 0l, 255l));
                    if (hasTex)
                    {
                        appendTexturedQuad(outBody, dx, y0, sz.x + dx, y1, v0, v1, premulCol(255, 255, 255, a8));
                    }
                    else
                    {
                        const auto cL = premulCol(220, 200, 166, static_cast<uint8_t>(a8 * 242 / 255));
                        const auto cR = premulCol(190, 168, 132, static_cast<uint8_t>(a8 * 242 / 255));
                        appendColoredQuad(outBody, dx + sz.x * 0.08f, y0, sz.x + dx, y1, cL, cR, cR, cL);
                    }
                }

                if (!settled && p > 0.01f && front < 0.99f)
                {
                    const float fy = front * sz.y;
                    const float gh = sz.y * 0.036f;
                    const float endFade = std::clamp((0.99f - front) / 0.08f, 0.0f, 1.0f);
                    const uint8_t ga =
                        static_cast<uint8_t>(std::clamp(std::lround(108.0f * (1.0f - ease) * endFade), 0l, 255l));
                    const auto gPeak = premulCol(255, 222, 150, ga);
                    const auto gZero = toStopPremul({255, 240, 200, 0}, 1.0f);
                    const float yTop = std::max(0.0f, fy - gh);
                    const float yMid = std::clamp(fy, yTop, sz.y);
                    const float yBot = std::min(sz.y, fy + gh * 0.65f);
                    if (yMid > yTop)
                        appendColoredQuad(outGlow, sz.x * 0.08f, yTop, sz.x, yMid, gZero, gZero, gPeak, gPeak);
                    if (yBot > yMid)
                        appendColoredQuad(outGlow, sz.x * 0.08f, yMid, sz.x, yBot, gPeak, gPeak, gZero, gZero);
                }
            };

            if (settled)
            {
                if (m_dirty || m_lastSize != sz || m_lastParchmentTex != hasTex)
                {
                    m_lastSize = sz;
                    m_lastParchmentTex = hasTex;
                    m_dirty = false;
                    Rml::Mesh sh, body, glow;
                    buildMeshes(sh, body, glow);
                    m_geoShadow = sh ? rm.MakeGeometry(std::move(sh)) : Rml::Geometry{};
                    m_geoMain = body ? rm.MakeGeometry(std::move(body)) : Rml::Geometry{};
                    m_geoOverlay = Rml::Geometry{};
                }
                if (m_geoShadow)
                    m_geoShadow.Render(pos, hasTex ? tex : Rml::Texture{});
                if (m_geoMain)
                    m_geoMain.Render(pos, hasTex ? tex : Rml::Texture{});
            }
            else
            {
                Rml::Mesh sh, body, glow;
                buildMeshes(sh, body, glow);
                if (sh)
                {
                    auto g = rm.MakeGeometry(std::move(sh));
                    g.Render(pos, hasTex ? tex : Rml::Texture{});
                }
                if (body)
                {
                    auto g = rm.MakeGeometry(std::move(body));
                    g.Render(pos, hasTex ? tex : Rml::Texture{});
                }
                if (glow)
                {
                    auto g = rm.MakeGeometry(std::move(glow));
                    g.Render(pos);
                }
                m_dirty = true;
            }
        }

        void renderSlashBar(Rml::RenderManager &rm, Rml::Vector2f pos, Rml::Vector2f sz)
        {
            const int row = std::clamp(GetAttribute<int>("row", 0), 0, 2);
            const float pct = std::clamp(GetAttribute<float>("pct", 0.0f), 0.0f, 100.0f);
            const bool mini = GetAttribute<int>("mini", 0) != 0;
            const bool expMode = GetAttribute<int>("exp", 0) != 0;
            const bool cb = g_renderColorblind;
            const bool hasGothicGauge = !expMode &&
                                        ps2gameui::hasVirtualFile("mem://sh_gauge_empty.png") &&
                                        ps2gameui::hasVirtualFile("mem://sh_gauge_hp.png") &&
                                        ps2gameui::hasVirtualFile("mem://sh_gauge_mp.png") &&
                                        ps2gameui::hasVirtualFile("mem://sh_gauge_sp.png");
            if (hasGothicGauge)
            {
                if (!m_gGaugeEmptySrc)
                    m_gGaugeEmptySrc = std::make_unique<Rml::TextureSource>("mem://sh_gauge_empty.png", "");
                if (!m_gGaugeFillSrc[0])
                    m_gGaugeFillSrc[0] = std::make_unique<Rml::TextureSource>("mem://sh_gauge_hp.png", "");
                if (!m_gGaugeFillSrc[1])
                    m_gGaugeFillSrc[1] = std::make_unique<Rml::TextureSource>("mem://sh_gauge_mp.png", "");
                if (!m_gGaugeFillSrc[2])
                    m_gGaugeFillSrc[2] = std::make_unique<Rml::TextureSource>("mem://sh_gauge_sp.png", "");
                Rml::Texture emptyTex = m_gGaugeEmptySrc->GetTexture(rm);
                Rml::Texture fillTex = m_gGaugeFillSrc[row]->GetTexture(rm);
                if (emptyTex && fillTex)
                {
                    const uint64_t nowNs = SDL_GetTicksNS();
                    if (g_testForceSettled || m_animPct < 0.0f)
                    {
                        m_animPct = pct;
                        m_animStartPct = pct;
                        m_animTargetPct = pct;
                        m_animStartNs = nowNs;
                    }
                    else
                    {
                        if (std::fabs(pct - m_animTargetPct) > 0.25f)
                        {
                            m_animStartPct = m_animPct;
                            m_animTargetPct = pct;
                            m_animStartNs = nowNs;
                        }
                        const float el = static_cast<float>(nowNs - m_animStartNs) * 1e-9f;
                        const float t = std::clamp(el / 0.26f, 0.0f, 1.0f);
                        const float ease = 1.0f - (1.0f - t) * (1.0f - t) * (1.0f - t);
                        m_animPct = m_animStartPct + (m_animTargetPct - m_animStartPct) * ease;
                    }
                    const auto cBase = premulCol(255, 255, 255, 255);
                    Rml::Mesh mBg;
                    appendUvQuad(mBg, 0.0f, 0.0f, sz.x, sz.y, 0.0f, 0.0f, 1.0f, 1.0f, cBase, cBase, cBase, cBase);
                    rm.MakeGeometry(std::move(mBg)).Render(pos, emptyTex);
                    if (m_animPct > 0.2f)
                    {
                        const float frac = std::clamp(m_animPct * 0.01f, 0.0f, 1.0f);
                        const float fillW = std::max(2.0f, sz.x * frac);
                        const auto cFill = cb ? ((row == 0) ? premulCol(120, 224, 255, 255)
                                                : (row == 1) ? premulCol(210, 152, 255, 255)
                                                             : premulCol(255, 224, 88, 255))
                                              : cBase;
                        Rml::Mesh mFill;
                        appendUvQuad(mFill, 0.0f, 0.0f, fillW, sz.y, 0.0f, 0.0f, frac, 1.0f, cFill, cFill, cFill, cFill);
                        rm.MakeGeometry(std::move(mFill)).Render(pos, fillTex);
                    }
                    return;
                }
            }
            const bool hasTexArt = ps2gameui::hasVirtualFile("mem://sh_slash_track.png") &&
                                   ps2gameui::hasVirtualFile("mem://sh_slash_fill.png");

            if (!m_trackTexSource && hasTexArt)
                m_trackTexSource = std::make_unique<Rml::TextureSource>("mem://sh_slash_track.png", "");
            if (!m_fillTexSource && hasTexArt)
                m_fillTexSource = std::make_unique<Rml::TextureSource>("mem://sh_slash_fill.png", "");

            Rml::Texture trackTex = (hasTexArt && m_trackTexSource) ? m_trackTexSource->GetTexture(rm) : Rml::Texture{};
            Rml::Texture fillTex = (hasTexArt && m_fillTexSource) ? m_fillTexSource->GetTexture(rm) : Rml::Texture{};
            const bool useTex = static_cast<bool>(trackTex) && static_cast<bool>(fillTex);

            if (m_dirty || m_lastSize != sz || m_lastRow != row || m_lastMini != mini ||
                m_lastExp != expMode || std::fabs(m_lastPct - pct) > 0.25f ||
                m_lastCb != cb || m_lastSlashTex != useTex)
            {
                m_lastSize = sz;
                m_lastRow = row;
                m_lastMini = mini;
                m_lastExp = expMode;
                m_lastPct = pct;
                m_lastCb = cb;
                m_lastSlashTex = useTex;
                m_dirty = false;

                const float skew = (mini || expMode)
                                       ? std::min(sz.y * 0.48f, sz.x * 0.03f)
                                       : std::min(sz.y * 0.72f, sz.x * 0.08f);
                const float shadowDx = 1.5f;
                const float shadowDy = 1.5f;
                auto addSkewQuad = [](Rml::Mesh &dst,
                                      float xTopL, float xTopR, float xBotR, float xBotL,
                                      float y0, float y1,
                                      float u0, float u1,
                                      Rml::ColourbPremultiplied cL, Rml::ColourbPremultiplied cR) {
                    const int base = static_cast<int>(dst.vertices.size());
                    dst.vertices.push_back({{xTopL, y0}, cL, {u0, 0.f}});
                    dst.vertices.push_back({{xTopR, y0}, cR, {u1, 0.f}});
                    dst.vertices.push_back({{xBotR, y1}, cR, {u1, 1.f}});
                    dst.vertices.push_back({{xBotL, y1}, cL, {u0, 1.f}});
                    dst.indices.push_back(base + 0);
                    dst.indices.push_back(base + 1);
                    dst.indices.push_back(base + 2);
                    dst.indices.push_back(base + 0);
                    dst.indices.push_back(base + 2);
                    dst.indices.push_back(base + 3);
                };

                Rml::Colourb colA, colB;
                if (expMode)
                {
                    colA = {56, 200, 168, 255};
                    colB = {112, 255, 224, 255};
                }
                else if (cb)
                {
                    if (row == 0) { colA = {88, 224, 255, 255}; colB = {32, 128, 232, 255}; }
                    else if (row == 1) { colA = {210, 148, 255, 255}; colB = {132, 64, 230, 255}; }
                    else { colA = {255, 224, 68, 255}; colB = {230, 148, 24, 255}; }
                }
                else
                {
                    if (row == 0) { colA = {104, 168, 232, 255}; colB = {52, 98, 164, 255}; }
                    else if (row == 1) { colA = {188, 68, 212, 255}; colB = {244, 88, 236, 255}; }
                    else { colA = {216, 92, 66, 255}; colB = {236, 52, 42, 255}; }
                }

                if (useTex)
                {
                    Rml::Mesh trackMesh;
                    const auto shC = premulCol(0, 0, 0, 168);
                    const auto trC = premulCol(255, 255, 255, 248);
                    addSkewQuad(trackMesh, skew * 0.35f + shadowDx, sz.x + shadowDx, sz.x - skew + shadowDx, shadowDx,
                                shadowDy, sz.y + shadowDy, 0.f, 1.f, shC, shC);
                    addSkewQuad(trackMesh, skew * 0.35f, sz.x, sz.x - skew, 0.0f, 0.0f, sz.y, 0.f, 1.f, trC, trC);
                    m_geoShadow = rm.MakeGeometry(std::move(trackMesh));

                    Rml::Mesh fillMesh;
                    if (pct > 0.2f)
                    {
                        const float frac = std::clamp(pct * 0.01f, 0.0f, 1.0f);
                        const float padX = mini ? 1.0f : 1.5f;
                        const float padY = mini ? 0.4f : 1.0f;
                        const float x0Top = skew * 0.35f + padX;
                        const float x0Bot = padX;
                        const float xMaxTop = sz.x - padX;
                        const float xMaxBot = sz.x - skew - padX;
                        const float x1Top = std::max(x0Top + 1.5f, x0Top + (xMaxTop - x0Top) * frac);
                        const float x1Bot = std::max(x0Bot + 1.5f, x0Bot + (xMaxBot - x0Bot) * frac);
                        addSkewQuad(fillMesh, x0Top, x1Top, x1Bot, x0Bot, padY, sz.y - padY, 0.0f, frac,
                                    colA.ToPremultiplied(), colB.ToPremultiplied());
                        const float tipW = std::min(5.0f, (x1Top - x0Top) * 0.25f);
                        if (tipW > 0.8f)
                        {
                            const auto cEdge = lerpColourb(colB, {255, 250, 232, 255}, 0.55f).ToPremultiplied();
                            addSkewQuad(fillMesh, x1Top - tipW, x1Top, x1Bot, x1Bot - tipW, padY, sz.y - padY,
                                        std::max(0.0f, frac - 0.04f), frac, colB.ToPremultiplied(), cEdge);
                        }
                    }
                    m_geoMain = fillMesh ? rm.MakeGeometry(std::move(fillMesh)) : Rml::Geometry{};
                }
                else
                {
                    Rml::Mesh mesh;
                    const auto cBlack = premulCol(0, 0, 0, 235);
                    const auto cTrack = premulCol(27, 24, 21, 245);
                    addSkewQuad(mesh, skew * 0.35f + shadowDx, sz.x + shadowDx, sz.x - skew + shadowDx, shadowDx,
                                shadowDy, sz.y + shadowDy, 0.f, 1.f, premulCol(0, 0, 0, 180), premulCol(0, 0, 0, 180));
                    addSkewQuad(mesh, skew * 0.35f, sz.x, sz.x - skew, 0.0f, 0.0f, sz.y, 0.f, 1.f, cBlack, cBlack);
                    addSkewQuad(mesh, skew * 0.35f + 1.0f, sz.x - 1.0f, sz.x - skew - 1.0f, 1.0f, 1.0f, sz.y - 1.0f, 0.f, 1.f, cTrack, cTrack);
                    if (pct > 0.2f)
                    {
                        const float fillEndTop = std::max(skew * 0.35f + 2.5f, (sz.x - 1.5f) * (pct * 0.01f));
                        const float fillEndBot = std::max(2.5f, fillEndTop - skew * 0.85f);
                        addSkewQuad(mesh, skew * 0.35f + 1.5f, fillEndTop, fillEndBot, 1.5f, 1.5f, sz.y - 1.5f,
                                    0.f, 1.f, colA.ToPremultiplied(), colB.ToPremultiplied());
                    }
                    m_geoShadow = Rml::Geometry{};
                    m_geoMain = rm.MakeGeometry(std::move(mesh));
                }
            }
            if (useTex)
            {
                if (m_geoShadow)
                    m_geoShadow.Render(pos, trackTex);
                if (m_geoMain)
                    m_geoMain.Render(pos, fillTex);
            }
            else if (m_geoMain)
            {
                m_geoMain.Render(pos);
            }
        }

        void renderMalice(Rml::RenderManager &rm, Rml::Vector2f pos, Rml::Vector2f sz)
        {
            if (!g_renderSnapPtr || !g_renderSnapPtr->field.maliceVisible)
                return;
            const auto &fld = g_renderSnapPtr->field;
            const bool hasTexArt = ps2gameui::hasVirtualFile("mem://sh_malice_talisman.png");
            if (!m_maliceTexSource && hasTexArt)
                m_maliceTexSource = std::make_unique<Rml::TextureSource>("mem://sh_malice_talisman.png", "");
            Rml::Texture talismanTex = (hasTexArt && m_maliceTexSource) ? m_maliceTexSource->GetTexture(rm) : Rml::Texture{};
            const bool useTex = static_cast<bool>(talismanTex);

            const bool baseDirty = m_dirty || m_lastSize != sz || m_lastMaliceTex != useTex;
            if (baseDirty)
            {
                m_lastSize = sz;
                m_lastMaliceTex = useTex;
                m_dirty = false;
                if (useTex)
                {
                    Rml::Mesh sh, body;
                    const auto sc = premulCol(0, 0, 0, 150);
                    appendUvQuad(sh, 2.0f, 3.0f, sz.x + 2.0f, sz.y + 3.0f, 0.f, 0.f, 1.f, 1.f, sc, sc, sc, sc);
                    const auto wc = premulCol(255, 255, 255, 255);
                    appendUvQuad(body, 0.f, 0.f, sz.x, sz.y, 0.f, 0.f, 1.f, 1.f, wc, wc, wc, wc);
                    m_geoShadow = rm.MakeGeometry(std::move(sh));
                    m_geoMain = rm.MakeGeometry(std::move(body));
                }
                else
                {
                    Rml::Mesh fallback;
                    appendColoredQuad(fallback, 0.f, 0.f, sz.x, sz.y,
                                      premulCol(20, 16, 12, 224), premulCol(20, 16, 12, 224),
                                      premulCol(20, 16, 12, 224), premulCol(20, 16, 12, 224));
                    m_geoShadow = Rml::Geometry{};
                    m_geoMain = rm.MakeGeometry(std::move(fallback));
                }
            }

            // Dynamic glowing radial Soul orb centered in talisman socket (normalized center 0.3012, 0.5000, rY=0.2630)
            const float cx = (useTex ? 0.3012f : 0.18f) * sz.x;
            const float cy = 0.5000f * sz.y;
            const float orbR = (useTex ? 0.278f : 0.25f) * sz.y;
            const float freq = fld.alarmVisible ? 6.5f : 2.5f;
            const float pulse = 0.88f + 0.12f * std::sin(g_renderTimeSec * freq);
            uint64_t orbSig = hashCombine(1u, useTex ? 1u : 0u);
            orbSig = hashCombine(orbSig, static_cast<uint64_t>(std::llround(sz.x * 16.0f)));
            orbSig = hashCombine(orbSig, static_cast<uint64_t>(std::llround(sz.y * 16.0f)));
            orbSig = hashCombine(orbSig, (static_cast<uint64_t>(fld.maliceR) << 16) |
                                             (static_cast<uint64_t>(fld.maliceG) << 8) |
                                             static_cast<uint64_t>(fld.maliceB));
            orbSig = hashCombine(orbSig, static_cast<uint64_t>(std::llround(pulse * 1000.0f)));

            if (!m_geoOverlay || baseDirty || m_lastMaliceOrbSig != orbSig)
            {
                m_lastMaliceOrbSig = orbSig;
                const Rml::Colourb baseC(fld.maliceR, fld.maliceG, fld.maliceB, 255);
                const Rml::Colourb hotC = lerpColourb(baseC, {255, 252, 236, 255}, 0.72f * pulse);
                const Rml::Colourb midC = lerpColourb(baseC, {255, 244, 210, 255}, 0.24f);
                const Rml::Colourb outerZ(fld.maliceR, fld.maliceG, fld.maliceB, 0);

                Rml::Mesh orbMesh;
                constexpr int kSegs = 28;
                const float step = (2.0f * 3.14159265f) / kSegs;
                orbMesh.vertices.push_back({{cx, cy}, hotC.ToPremultiplied(), {0.5f, 0.5f}});
                for (int i = 0; i <= kSegs; ++i)
                {
                    const float ang = i * step;
                    const float ca = std::cos(ang);
                    const float sa = std::sin(ang);
                    orbMesh.vertices.push_back({{cx + ca * orbR * 0.52f, cy + sa * orbR * 0.52f}, midC.ToPremultiplied(), {0.5f, 0.5f}});
                    orbMesh.vertices.push_back({{cx + ca * orbR * 0.94f, cy + sa * orbR * 0.94f}, baseC.ToPremultiplied(), {0.5f, 0.5f}});
                    orbMesh.vertices.push_back({{cx + ca * orbR * 1.24f * pulse, cy + sa * orbR * 1.24f * pulse}, toStopPremul(outerZ, 1.0f), {0.5f, 0.5f}});
                }
                for (int i = 0; i < kSegs; ++i)
                {
                    const int a0 = 1 + i * 3;
                    const int b0 = 1 + (i + 1) * 3;
                    orbMesh.indices.push_back(0);
                    orbMesh.indices.push_back(a0);
                    orbMesh.indices.push_back(b0);

                    orbMesh.indices.push_back(a0);
                    orbMesh.indices.push_back(a0 + 1);
                    orbMesh.indices.push_back(b0 + 1);
                    orbMesh.indices.push_back(a0);
                    orbMesh.indices.push_back(b0 + 1);
                    orbMesh.indices.push_back(b0);

                    orbMesh.indices.push_back(a0 + 1);
                    orbMesh.indices.push_back(a0 + 2);
                    orbMesh.indices.push_back(b0 + 2);
                    orbMesh.indices.push_back(a0 + 1);
                    orbMesh.indices.push_back(b0 + 2);
                    orbMesh.indices.push_back(b0 + 1);
                }
                m_geoOverlay = rm.MakeGeometry(std::move(orbMesh));
            }

            if (useTex)
            {
                if (m_geoShadow)
                    m_geoShadow.Render(pos, talismanTex);
                if (m_geoOverlay)
                    m_geoOverlay.Render(pos);
                if (m_geoMain)
                    m_geoMain.Render(pos, talismanTex);
            }
            else
            {
                if (m_geoMain)
                    m_geoMain.Render(pos);
                if (m_geoOverlay)
                    m_geoOverlay.Render(pos);
            }
        }

        void renderJudgmentRing(Rml::RenderManager &rm, Rml::Vector2f pos, Rml::Vector2f sz)
        {
            if (!g_renderSnapPtr || !shouldShowJudgmentRing(*g_renderSnapPtr))
                return;
            const auto &ring = g_renderSnapPtr->judgmentRing;
            const bool cb = g_renderColorblind;
            const bool hc = g_renderHighContrast;

            const bool hasDial = ps2gameui::hasVirtualFile("mem://sh_ring_dial.png");
            const bool hasHub = ps2gameui::hasVirtualFile("mem://sh_ring_hub.png");
            const bool hasSigil = ps2gameui::hasVirtualFile("mem://hd_ring_sigil.png");
            const bool hasPtr = ps2gameui::hasVirtualFile("mem://sh_ring_pointer.png");

            if (hasDial && !m_ringDialTexSource)
                m_ringDialTexSource = std::make_unique<Rml::TextureSource>("mem://sh_ring_dial.png", "");
            if (hasHub && !m_ringHubTexSource)
                m_ringHubTexSource = std::make_unique<Rml::TextureSource>("mem://sh_ring_hub.png", "");
            if (hasSigil && !m_ringSigilTexSource)
                m_ringSigilTexSource = std::make_unique<Rml::TextureSource>("mem://hd_ring_sigil.png", "");
            if (hasPtr && !m_ringPtrSrc)
                m_ringPtrSrc = std::make_unique<Rml::TextureSource>("mem://sh_ring_pointer.png", "");

            Rml::Texture dialTex = (hasDial && m_ringDialTexSource) ? m_ringDialTexSource->GetTexture(rm) : Rml::Texture{};
            Rml::Texture hubTex = (hasHub && m_ringHubTexSource) ? m_ringHubTexSource->GetTexture(rm) : Rml::Texture{};
            Rml::Texture sigilTex = (hasSigil && m_ringSigilTexSource) ? m_ringSigilTexSource->GetTexture(rm) : Rml::Texture{};
            Rml::Texture ptrTex = (hasPtr && m_ringPtrSrc) ? m_ringPtrSrc->GetTexture(rm) : Rml::Texture{};

            const float cx = 0.5f * sz.x;
            const float cy = 0.5f * sz.y;
            const float R = 0.5f * std::min(sz.x, sz.y);

            // Preserve deferred shader callback contract for headless unit tests (g_testForceSettled)
            if (g_testForceSettled && g_ringShaderDrawFn && g_renderInterface && hasDial && hasHub)
            {
                if (dialTex)
                    (void)dialTex.GetDimensions();
                if (hubTex)
                    (void)hubTex.GetDimensions();
                ImTextureData *dialImgTex = g_renderInterface->findTextureBySource("mem://sh_ring_dial.png");
                ImTextureData *hubImgTex = g_renderInterface->findTextureBySource("mem://sh_ring_hub.png");
                if (dialImgTex && hubImgTex)
                {
                    ps2gameui::JudgmentRingShaderParams params;
                    params.cx = pos.x + cx;
                    params.cy = pos.y + cy;
                    params.radius = R;
                    params.pitchDeg = 0.0f;
                    params.rotRad = 0.0f;
                    params.pointerDeg = ring.pointerDeg;
                    params.trailDeg = std::clamp(ring.sweepTrailDeg, 4.0f, 90.0f);
                    params.timeSec = g_renderTimeSec;
                    params.flags = (ring.rotating ? 1u : 0u) |
                                   (ring.hitFlash ? 2u : 0u) |
                                   (ring.missFlash ? 4u : 0u) |
                                   (cb ? 8u : 0u) |
                                   (hc ? 16u : 0u);
                    const size_t zn = std::min<size_t>(ring.zones.size(), params.packedZones.size());
                    params.numZones = static_cast<uint32_t>(zn);
                    for (size_t i = 0; i < zn; ++i)
                    {
                        const auto &z = ring.zones[i];
                        const float sDeg = std::fmod(std::fmod(z.startDeg, 360.0f) + 360.0f, 360.0f);
                        const float wDeg = std::clamp(z.sweepDeg, 0.0f, 360.0f);
                        const uint32_t sFixed = static_cast<uint32_t>(std::lround(sDeg * 32.0f)) & 0x7FFFu;
                        const uint32_t wFixed = static_cast<uint32_t>(std::lround(wDeg * 32.0f)) & 0xFFFFu;
                        params.packedZones[i] = (sFixed << 17) | (wFixed << 1) | (z.isStrike ? 1u : 0u);
                    }
                    g_renderInterface->emitJudgmentRingCallback(params, dialImgTex, hubImgTex);
                }
            }

            auto ringPt = [&](float r, float degClockwiseFromTop, float offY = 0.0f) -> Rml::Vector2f {
                const float rad = degClockwiseFromTop * (3.14159265f / 180.0f);
                return {cx + r * std::sin(rad), cy - r * std::cos(rad) + offY};
            };

            auto addAnnulus = [&](Rml::Mesh &dst, float rIn, float rOut, Rml::Colourb colIn, Rml::Colourb colOut, float offY = 0.0f) {
                constexpr int kSegs = 64;
                const float step = 360.0f / kSegs;
                for (int i = 0; i < kSegs; ++i)
                {
                    const float d0 = i * step;
                    const float d1 = (i + 1) * step;
                    const int base = static_cast<int>(dst.vertices.size());
                    dst.vertices.push_back({ringPt(rIn, d0, offY), toStopPremul(colIn, 1.0f), {0.f, 0.f}});
                    dst.vertices.push_back({ringPt(rOut, d0, offY), toStopPremul(colOut, 1.0f), {0.f, 0.f}});
                    dst.vertices.push_back({ringPt(rOut, d1, offY), toStopPremul(colOut, 1.0f), {0.f, 0.f}});
                    dst.vertices.push_back({ringPt(rIn, d1, offY), toStopPremul(colIn, 1.0f), {0.f, 0.f}});
                    dst.indices.push_back(base + 0);
                    dst.indices.push_back(base + 1);
                    dst.indices.push_back(base + 2);
                    dst.indices.push_back(base + 0);
                    dst.indices.push_back(base + 2);
                    dst.indices.push_back(base + 3);
                }
            };

            auto angleInZone = [](float deg, float zStart, float zSweep) -> bool {
                const float rel = std::fmod(std::fmod(deg - zStart, 360.0f) + 360.0f, 360.0f);
                return rel <= zSweep;
            };

            // Track stamped HIT/STRIKE pointer copies & shockwave state
            const uint64_t nowNs = SDL_GetTicksNS();
            float dtSec = 1.0f / 60.0f;
            if (m_ringLastFrameNs > 0u)
                dtSec = std::clamp(static_cast<float>(nowNs - m_ringLastFrameNs) * 1e-9f, 0.001f, 0.05f);
            m_ringLastFrameNs = nowNs;

            if (!ring.rotating || (ring.pointerDeg + 90.0f < m_prevRingPointerDeg))
                m_stampedHitDegs.clear();
            m_prevRingPointerDeg = ring.pointerDeg;

            if (ring.hitFlash && !m_prevRingHitFlash)
            {
                if (m_stampedHitDegs.size() < 12u)
                    m_stampedHitDegs.push_back(ring.pointerDeg);
                m_ringShockAlpha = 1.0f;
                m_ringShockMiss = false;
                m_ringShockStrike = false;
                for (const auto &z : ring.zones)
                {
                    if (z.isStrike && angleInZone(ring.pointerDeg, z.startDeg, z.sweepDeg))
                    {
                        m_ringShockStrike = true;
                        break;
                    }
                }
            }
            else if (ring.missFlash && !m_prevRingMissFlash)
            {
                m_ringShockAlpha = 1.0f;
                m_ringShockMiss = true;
                m_ringShockStrike = false;
            }
            m_prevRingHitFlash = ring.hitFlash;
            m_prevRingMissFlash = ring.missFlash;

            if (g_testForceSettled)
                m_ringShockAlpha = 0.0f;
            else if (m_ringShockAlpha > 0.0f)
                m_ringShockAlpha = std::max(0.0f, m_ringShockAlpha - 3.2f * dtSec);

            // 1. Soft drop shadow + Dial (mem://sh_ring_dial.png)
            if (dialTex)
            {
                Rml::Mesh mSh;
                addAnnulus(mSh, 0.0f, R * 0.98f, {0, 0, 0, 150}, {0, 0, 0, 0}, R * 0.03f);
                rm.MakeGeometry(std::move(mSh)).Render(pos);

                Rml::Mesh mDial;
                const auto wc = premulCol(255, 255, 255, 255);
                appendUvQuad(mDial, cx - R, cy - R, cx + R, cy + R, 0.f, 0.f, 1.f, 1.f, wc, wc, wc, wc);
                rm.MakeGeometry(std::move(mDial)).Render(pos, dialTex);
            }
            else
            {
                Rml::Mesh mFallback;
                addAnnulus(mFallback, 0.0f, R * 0.96f, {16, 14, 12, 165}, {12, 10, 8, 210});
                addAnnulus(mFallback, R * 0.85f, R * 0.96f, {160, 134, 86, 255}, {210, 180, 118, 255});
                rm.MakeGeometry(std::move(mFallback)).Render(pos);
            }

            // 2. PS2 Alchemical Seal (mem://hd_ring_sigil.png, 440/600 = 0.7333 * R)
            if (sigilTex)
            {
                const float sR = R * (440.0f / 600.0f);
                const auto sc = premulCol(255, 240, 200, 198);
                Rml::Mesh mSig;
                appendUvQuad(mSig, cx - sR, cy - sR, cx + sR, cy + sR, 0.f, 0.f, 1.f, 1.f, sc, sc, sc, sc);
                rm.MakeGeometry(std::move(mSig)).Render(pos, sigilTex);
            }

            // 3. Hit & Strike Wedges (rIn = 128/300 = 0.4267 * R, rOut = 230/300 = 0.7667 * R)
            const float rIn = R * (dialTex ? (128.0f / 300.0f) : 0.48f);
            const float rOut = R * (dialTex ? (230.0f / 300.0f) : 0.84f);
            {
                Rml::Mesh mZones;
                for (const auto &z : ring.zones)
                {
                    if (z.sweepDeg <= 0.1f)
                        continue;
                    bool zoneHit = false;
                    for (float sd : m_stampedHitDegs)
                    {
                        if (angleInZone(sd, z.startDeg, z.sweepDeg))
                        {
                            zoneHit = true;
                            break;
                        }
                    }
                    Rml::Colourb colFill;
                    Rml::Colourb colInner;
                    if (z.isStrike)
                    {
                        if (zoneHit)
                        {
                            colFill = cb ? Rml::Colourb(255, 130, 178, 240) : Rml::Colourb(255, 115, 78, 236);
                            colInner = cb ? Rml::Colourb(245, 72, 132, 224) : Rml::Colourb(255, 95, 62, 218);
                        }
                        else
                        {
                            colFill = cb ? Rml::Colourb(255, 68, 128, hc ? 245 : 230) : Rml::Colourb(236, 56, 42, hc ? 245 : 226);
                            colInner = cb ? Rml::Colourb(210, 40, 96, 215) : Rml::Colourb(190, 32, 24, 210);
                        }
                    }
                    else
                    {
                        if (zoneHit)
                        {
                            colFill = cb ? Rml::Colourb(118, 224, 255, 228) : Rml::Colourb(247, 210, 120, 218);
                            colInner = cb ? Rml::Colourb(64, 182, 236, 205) : Rml::Colourb(226, 176, 86, 198);
                        }
                        else
                        {
                            colFill = cb ? Rml::Colourb(64, 198, 255, hc ? 225 : 185) : Rml::Colourb(226, 158, 52, hc ? 220 : 168);
                            colInner = cb ? Rml::Colourb(34, 140, 205, 165) : Rml::Colourb(176, 114, 30, 148);
                        }
                    }

                    const int segs = std::max(4, static_cast<int>(std::ceil(z.sweepDeg / 3.0f)));
                    const float dStep = z.sweepDeg / static_cast<float>(segs);
                    const auto cOutP = colFill.ToPremultiplied();
                    const auto cInP = colInner.ToPremultiplied();
                    const auto cRimP = premulCol(24, 18, 10, 210);
                    const float rRimIn = rIn + 2.0f;
                    const float rRimOut = rOut - 2.0f;
                    for (int s = 0; s < segs; ++s)
                    {
                        const float a0 = z.startDeg + s * dStep;
                        const float a1 = z.startDeg + (s + 1) * dStep;
                        const int base = static_cast<int>(mZones.vertices.size());
                        mZones.vertices.push_back({ringPt(rRimIn, a0), cInP, {0.f, 0.f}});
                        mZones.vertices.push_back({ringPt(rRimOut, a0), cOutP, {0.f, 0.f}});
                        mZones.vertices.push_back({ringPt(rRimOut, a1), cOutP, {0.f, 0.f}});
                        mZones.vertices.push_back({ringPt(rRimIn, a1), cInP, {0.f, 0.f}});
                        mZones.indices.push_back(base + 0);
                        mZones.indices.push_back(base + 1);
                        mZones.indices.push_back(base + 2);
                        mZones.indices.push_back(base + 0);
                        mZones.indices.push_back(base + 2);
                        mZones.indices.push_back(base + 3);

                        // Subtle dark inner/outer engraved rims
                        const int b2 = static_cast<int>(mZones.vertices.size());
                        mZones.vertices.push_back({ringPt(rIn, a0), cRimP, {0.f, 0.f}});
                        mZones.vertices.push_back({ringPt(rRimIn, a0), cRimP, {0.f, 0.f}});
                        mZones.vertices.push_back({ringPt(rRimIn, a1), cRimP, {0.f, 0.f}});
                        mZones.vertices.push_back({ringPt(rIn, a1), cRimP, {0.f, 0.f}});
                        mZones.indices.push_back(b2 + 0);
                        mZones.indices.push_back(b2 + 1);
                        mZones.indices.push_back(b2 + 2);
                        mZones.indices.push_back(b2 + 0);
                        mZones.indices.push_back(b2 + 2);
                        mZones.indices.push_back(b2 + 3);

                        const int b3 = static_cast<int>(mZones.vertices.size());
                        mZones.vertices.push_back({ringPt(rRimOut, a0), cRimP, {0.f, 0.f}});
                        mZones.vertices.push_back({ringPt(rOut, a0), cRimP, {0.f, 0.f}});
                        mZones.vertices.push_back({ringPt(rOut, a1), cRimP, {0.f, 0.f}});
                        mZones.vertices.push_back({ringPt(rRimOut, a1), cRimP, {0.f, 0.f}});
                        mZones.indices.push_back(b3 + 0);
                        mZones.indices.push_back(b3 + 1);
                        mZones.indices.push_back(b3 + 2);
                        mZones.indices.push_back(b3 + 0);
                        mZones.indices.push_back(b3 + 2);
                        mZones.indices.push_back(b3 + 3);
                    }
                }
                if (mZones)
                    rm.MakeGeometry(std::move(mZones)).Render(pos);
            }

            // 4. Warm Golden Comet Trail behind live pointer (zero neon green)
            {
                Rml::Mesh mTrail;
                const float trailDeg = ring.rotating ? std::clamp(ring.sweepTrailDeg, 18.0f, 32.0f) : 14.0f;
                constexpr int kTrailSegs = 14;
                const uint8_t trR = ring.missFlash ? 255u : 252u;
                const uint8_t trG = ring.missFlash ? 96u : (ring.hitFlash ? 244u : 218u);
                const uint8_t trB = ring.missFlash ? 84u : (ring.hitFlash ? 185u : 136u);
                for (int t = 0; t < kTrailSegs; ++t)
                {
                    const float f0 = static_cast<float>(t) / static_cast<float>(kTrailSegs);
                    const float f1 = static_cast<float>(t + 1) / static_cast<float>(kTrailSegs);
                    const float d0 = ring.pointerDeg - trailDeg * (1.0f - f0);
                    const float d1 = ring.pointerDeg - trailDeg * (1.0f - f1);
                    const uint8_t a0 = static_cast<uint8_t>(std::lround(f0 * f0 * 110.0f));
                    const uint8_t a1 = static_cast<uint8_t>(std::lround(f1 * f1 * 110.0f));
                    const auto c0 = premulCol(trR, trG, trB, a0);
                    const auto c1 = premulCol(trR, trG, trB, a1);
                    const int base = static_cast<int>(mTrail.vertices.size());
                    mTrail.vertices.push_back({ringPt(rIn, d0), c0, {0.f, 0.f}});
                    mTrail.vertices.push_back({ringPt(rOut, d0), c0, {0.f, 0.f}});
                    mTrail.vertices.push_back({ringPt(rOut, d1), c1, {0.f, 0.f}});
                    mTrail.vertices.push_back({ringPt(rIn, d1), c1, {0.f, 0.f}});
                    mTrail.indices.push_back(base + 0);
                    mTrail.indices.push_back(base + 1);
                    mTrail.indices.push_back(base + 2);
                    mTrail.indices.push_back(base + 0);
                    mTrail.indices.push_back(base + 2);
                    mTrail.indices.push_back(base + 3);
                }
                if (mTrail)
                    rm.MakeGeometry(std::move(mTrail)).Render(pos);
            }

            // 5. Sculpted Pointer Sprite (mem://sh_ring_pointer.png 120x300, pivot (60, 260)) + Stamped Hit Copies
            auto drawPointer = [&](float deg, Rml::ColourbPremultiplied col) {
                if (ptrTex)
                {
                    const float rad = deg * (3.14159265f / 180.0f);
                    const float fx = std::sin(rad);
                    const float fy = -std::cos(rad);
                    const float rx = std::cos(rad);
                    const float ry = std::sin(rad);
                    const float sc = (2.0f * R) / 600.0f;
                    const float halfW = 60.0f * sc;
                    const float topLen = 260.0f * sc;
                    const float botLen = 40.0f * sc;
                    const Rml::Vector2f tl = {cx - rx * halfW + fx * topLen, cy - ry * halfW + fy * topLen};
                    const Rml::Vector2f tr = {cx + rx * halfW + fx * topLen, cy + ry * halfW + fy * topLen};
                    const Rml::Vector2f br = {cx + rx * halfW - fx * botLen, cy + ry * halfW - fy * botLen};
                    const Rml::Vector2f bl = {cx - rx * halfW - fx * botLen, cy - ry * halfW - fy * botLen};
                    Rml::Mesh pm;
                    pm.vertices.push_back({tl, col, {0.0f, 0.0f}});
                    pm.vertices.push_back({tr, col, {1.0f, 0.0f}});
                    pm.vertices.push_back({br, col, {1.0f, 1.0f}});
                    pm.vertices.push_back({bl, col, {0.0f, 1.0f}});
                    pm.indices = {0, 1, 2, 0, 2, 3};
                    rm.MakeGeometry(std::move(pm)).Render(pos, ptrTex);
                }
                else
                {
                    Rml::Mesh pm;
                    pm.vertices.push_back({ringPt(0.0f, deg - 2.0f), col, {0.f, 0.f}});
                    pm.vertices.push_back({ringPt(R * 0.79f, deg - 1.2f), col, {0.f, 0.f}});
                    pm.vertices.push_back({ringPt(R * 0.79f, deg + 1.2f), col, {0.f, 0.f}});
                    pm.vertices.push_back({ringPt(0.0f, deg + 2.0f), col, {0.f, 0.f}});
                    pm.indices = {0, 1, 2, 0, 2, 3};
                    rm.MakeGeometry(std::move(pm)).Render(pos);
                }
            };
            const auto stampCol = premulCol(255, 224, 152, 222);
            for (float sd : m_stampedHitDegs)
                drawPointer(sd, stampCol);
            const auto liveCol = ring.missFlash ? premulCol(255, 118, 108, 255)
                               : ring.hitFlash  ? premulCol(255, 246, 192, 255)
                                                : premulCol(255, 252, 246, 255);
            drawPointer(ring.pointerDeg, liveCol);

            // 6. Expanding Shockwave Ring on HIT / STRIKE / MISS
            if (m_ringShockAlpha > 0.02f)
            {
                const float rShock = (0.7667f + 0.0867f * (1.0f - m_ringShockAlpha)) * R;
                const float thick = (6.0f * m_ringShockAlpha + 2.0f) * (R / 300.0f);
                const uint8_t swA = static_cast<uint8_t>(std::lround(m_ringShockAlpha * 235.0f));
                const Rml::Colourb swCol = m_ringShockMiss   ? Rml::Colourb(168, 160, 152, swA)
                                         : m_ringShockStrike ? Rml::Colourb(255, 82, 59, swA)
                                                             : Rml::Colourb(247, 203, 106, swA);
                Rml::Mesh mSw;
                addAnnulus(mSw, std::max(1.0f, rShock - thick), rShock + thick, swCol, {swCol.red, swCol.green, swCol.blue, 0});
                rm.MakeGeometry(std::move(mSw)).Render(pos);
            }

            // 7. Compact Center Hub (104x104 on 600x600 = 0.1733 * R) drawn LAST above pointer pommel
            const float hR = R * (104.0f / 600.0f);
            if (hubTex)
            {
                Rml::Mesh mHubSh;
                addAnnulus(mHubSh, 0.0f, hR * 1.08f, {0, 0, 0, 150}, {0, 0, 0, 0}, R * 0.015f);
                rm.MakeGeometry(std::move(mHubSh)).Render(pos);

                const auto hcCol = ring.missFlash ? premulCol(235, 160, 156, 255) : premulCol(255, 255, 255, 255);
                Rml::Mesh mHub;
                appendUvQuad(mHub, cx - hR, cy - hR, cx + hR, cy + hR, 0.f, 0.f, 1.f, 1.f, hcCol, hcCol, hcCol, hcCol);
                rm.MakeGeometry(std::move(mHub)).Render(pos, hubTex);
            }
            else
            {
                Rml::Mesh mHubFb;
                addAnnulus(mHubFb, 0.0f, hR, {235, 200, 110, 255}, {171, 143, 94, 255});
                rm.MakeGeometry(std::move(mHubFb)).Render(pos);
            }
        }

        Rml::String m_src;
        std::unique_ptr<Rml::TextureSource> m_texSource;
        std::unique_ptr<Rml::TextureSource> m_trackTexSource;
        std::unique_ptr<Rml::TextureSource> m_fillTexSource;
        std::unique_ptr<Rml::TextureSource> m_maliceTexSource;
        std::unique_ptr<Rml::TextureSource> m_ringDialTexSource;
        std::unique_ptr<Rml::TextureSource> m_ringHubTexSource;
        std::unique_ptr<Rml::TextureSource> m_ringSigilTexSource;
        std::unique_ptr<Rml::TextureSource> m_ringPtrSrc;
        std::vector<float> m_stampedHitDegs;
        bool m_prevRingHitFlash = false;
        bool m_prevRingMissFlash = false;
        float m_prevRingPointerDeg = 0.0f;
        float m_ringShockAlpha = 0.0f;
        bool m_ringShockStrike = false;
        bool m_ringShockMiss = false;
        uint64_t m_ringLastFrameNs = 0u;
        std::unique_ptr<Rml::TextureSource> m_archFrameSrc;
        std::unique_ptr<Rml::TextureSource> m_archVelvetSrc;
        std::unique_ptr<Rml::TextureSource> m_ufTipLSrc;
        std::unique_ptr<Rml::TextureSource> m_ufLineSrc;
        std::unique_ptr<Rml::TextureSource> m_ufCenterSrc;
        std::unique_ptr<Rml::TextureSource> m_ufTipRSrc;
        std::unique_ptr<Rml::TextureSource> m_barCapLSrc;
        std::unique_ptr<Rml::TextureSource> m_barMidSrc;
        std::unique_ptr<Rml::TextureSource> m_barCapRSrc;
        std::unique_ptr<Rml::TextureSource> m_barDivSrc;
        std::unique_ptr<Rml::TextureSource> m_gGaugeEmptySrc;
        std::array<std::unique_ptr<Rml::TextureSource>, 3> m_gGaugeFillSrc;
        uint64_t m_ufBornNs = 0u;
        int m_ufLastSeq = -1;
        float m_animPct = -1.0f;
        float m_animStartPct = 0.0f;
        float m_animTargetPct = 0.0f;
        uint64_t m_animStartNs = 0u;
        Rml::Vector2f m_lastSize{0.0f, 0.0f};
        bool m_dirty = true;
        bool m_lastPortraitMasked = false;
        bool m_lastParchmentTex = false;
        bool m_lastMini = false;
        bool m_lastExp = false;
        bool m_lastSlashTex = false;
        bool m_lastMaliceTex = false;
        bool m_lastRingShaderShadow = false;
        int m_lastRow = -1;
        float m_lastPct = -1.0f;
        bool m_lastCb = false;
        uint64_t m_lastMaliceOrbSig = 0u;
        uint64_t m_lastRingZonesSig = 0u;
        uint64_t m_lastRingOverlaySig = 0u;
        Rml::Geometry m_geoShadow;
        Rml::Geometry m_geoMain;
        Rml::Geometry m_geoOverlay;
        Rml::Geometry m_geoRingZones;
        Rml::Geometry m_geoRingHub;
    };

    std::unique_ptr<ShFxDecoratorInstancer> g_shFxDecoratorInstancer;
    std::unique_ptr<Rml::ElementInstancerGeneric<ShCanvasElement>> g_shCanvasInstancer;
    std::vector<std::vector<Rml::byte>> g_osFontBuffers;

    // ---- HUD Runtime Context & Snapshot Document ----

    constexpr const char *kHudDocumentRml = R"(<rml><head><style>
body {
  width: 100%;
  height: 100%;
  margin: 0;
  padding: 0;
  font-family: LatoLatin;
  font-size: 16dp;
  color: #eaeaea;
  overflow: hidden;
}
div { display: block; }
span { display: inline; }

#hud-root {
  position: absolute;
  left: 0;
  top: 0;
  right: 0;
  bottom: 0;
  overflow: hidden;
}

#hud-viewport {
  position: absolute;
  left: 0;
  top: 0;
  right: 0;
  bottom: 0;
  overflow: hidden;
}

.hidden { display: none; }

.sh-shadow { font-effect: shadow(2px 2px #000000); }

/* Mouse vs Gamepad/Keyboard dagger visibility rule */
#hud-viewport.input-mouse .tri-right-img,
#hud-viewport.input-mouse .menu-tri-edge,
#hud-viewport.input-mouse .gwin-tri {
  display: none;
}

/* Dynamic 5-slice animated Gothic filigree underline (adapts to word width) */
.uf-opt-wrap {
  display: inline-block;
  position: relative;
  padding-bottom: 6dp;
}
.uf-sel {
  display: block;
  width: 100%;
  min-width: 118dp;
  height: 20dp;
  margin-top: -1dp;
}

/* ================= 1. DIALOGO (Gótico 1913 - 1920x1080 1:1) ================= */
#dialog-stage {
  position: absolute;
  left: 0;
  top: 0;
  right: 0;
  bottom: 0;
  z-index: 4;
}
#dialog-stage.hidden { display: none; }

#dialog-wrap {
  position: absolute;
  z-index: 4;
}

#dialog-portrait-box {
  position: absolute;
  bottom: 2.2em;
  width: 15.0em;
  height: 27.4em;
  z-index: 6;
}
#dialog-portrait-box.hidden { display: none; }
#dialog-portrait-canvas {
  display: block;
  width: 100%;
  height: 100%;
}
#dialog-portrait-box.pos-left  { left: 8.6em; right: auto; }
#dialog-portrait-box.pos-right { right: 8.6em; left: auto; }

#dialog-band {
  position: relative;
  width: 100%;
  min-height: 22.6em;
  box-sizing: border-box;
  z-index: 4;
  decorator: sh-fx(dialogue-scroll);
}
#dialog-band.with-choices { min-height: 25.0em; }
#hud-viewport.subbg #dialog-band { decorator: sh-fx(dialogue-scroll); background-color: #08070ac8; }
#hud-viewport.hc #dialog-band    { decorator: sh-fx(dialog-band-hc); }

#dialog-band.band-p-left  { padding: 3.8em 13.6em 4.8em 28.4em; }
#dialog-band.band-p-right { padding: 3.8em 28.4em 4.8em 9.6em; }
#dialog-band.band-p-none  { padding: 3.8em 13.6em 4.8em 10.0em; }
#dialog-band.info-box     { padding: 4.2em 12.0em 4.2em 12.0em; }

#dialog-head {
  position: absolute;
  top: -2.4em;
  left: 9.6em;
  min-width: 22.0em;
  height: 4.6em;
  padding: 0 2.8em;
  display: flex;
  align-items: center;
  justify-content: center;
  z-index: 7;
  decorator: sh-fx(speaker-cartouche);
}
#dialog-band.band-p-left #dialog-head  { left: 26.8em; right: auto; }
#dialog-band.band-p-right #dialog-head { right: 26.8em; left: auto; }
#dialog-head.hidden { display: none; }
#hud-viewport.hc #dialog-head { decorator: none; background-color: #000000f4; border: 1dp #ffffff; }

#speaker-name {
  display: inline;
  color: #faf2e1;
  font-family: ShCinzel;
  font-weight: bold;
  font-size: 2.35em;
  letter-spacing: 0.16em;
  white-space: nowrap;
  font-effect: shadow(2dp 2dp #000000);
}
#speaker-name.danger { color: #ffc2b4; }
#hud-viewport.hc #speaker-name { color: #4fffc7; }
#hud-viewport.hc #speaker-name.danger { color: #ff6666; }

#dialog-text {
  color: #f2e8d4;
  font-family: ShCormorant;
  font-weight: bold;
  font-size: 3.1em;
  line-height: 1.36;
  letter-spacing: 0.02em;
  font-effect: shadow(2dp 2dp #000000);
}
#dialog-band.with-choices #dialog-text {
  font-size: 2.7em;
  line-height: 1.28;
}
#hud-viewport.hc #dialog-text { color: #ffffff; }

#dialog-choices {
  display: flex;
  flex-direction: column;
  gap: 0.40em;
  margin-top: 1.0em;
  margin-left: 1.0em;
}
#dialog-choices.hidden { display: none; }

.choice-item {
  position: relative;
  display: flex;
  flex-direction: row;
  align-items: center;
  min-height: 3.4em;
  color: #e3c485;
  font-family: ShCormorant;
  font-weight: bold;
  font-size: 2.5em;
  letter-spacing: 0.05em;
  line-height: 1.25;
  font-effect: shadow(2dp 2dp #000000);
}
.choice-item.active {
  font-family: ShCinzel;
  font-weight: bold;
  font-size: 2.15em;
  letter-spacing: 0.09em;
  color: #f2e8d4;
}
.choice-item.disabled { color: #8c877f; }

.choice-cursor {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 3.8em;
  margin-right: 0.5em;
  flex-shrink: 0;
}
.tri-right-img {
  display: block;
  width: 3.6em;
  height: 1.3em;
}
#hud-viewport.input-mouse .choice-cursor .tri-right-img { display: none; }
.choice-item .uf-opt-wrap {
  display: inline-block;
  position: relative;
  padding-bottom: 0.35em;
}
.choice-item .uf-sel {
  position: absolute;
  left: 0;
  right: 0;
  bottom: -0.25em;
  width: auto;
  min-width: 0;
  height: 0.65em;
  margin-top: 0;
}

#dialog-footer {
  position: absolute;
  right: 9.0em;
  bottom: 2.0em;
  display: flex;
  flex-direction: row;
  align-items: center;
  gap: 1.0em;
  z-index: 6;
}
#dialog-footer.hidden { display: none; }
.dialog-hint-lbl {
  font-family: ShCinzel;
  font-weight: bold;
  font-size: 1.45em;
  letter-spacing: 0.14em;
  color: #f2e8d4d8;
  white-space: nowrap;
  display: flex;
  flex-direction: row;
  align-items: center;
  gap: 0.45em;
  font-effect: shadow(1dp 1dp #000000);
}
.dialog-hint-ico {
  display: inline-flex;
  align-items: center;
}
.dialog-hint-txt {
  display: inline-block;
}
#dialog-keywait {
  display: flex;
  flex-direction: row;
  align-items: center;
  justify-content: center;
  min-width: 3.4em;
  min-height: 3.4em;
}
.tri-down-img {
  display: block;
  width: 3.4em;
  height: 3.4em;
}

.inline-prompt-svg { display: inline-block; vertical-align: middle; margin: 0dp 3dp; }
.prompt-svg-img { display: inline-block; vertical-align: middle; }
.sh-btn-lbl { color: #ffd200; font-weight: bold; font-size: 0.85em; margin-right: 3dp; }

/* Dialogue Palette tags %p0..%p9 */
.sh-pal-0 { color: #eaeaea; }
.sh-pal-1 { color: #e10000; }
.sh-pal-2 { color: #4fffc7; }
.sh-pal-3 { color: #ffd200; }
.sh-pal-4 { color: #6ef291; }
.sh-pal-5 { color: #f4a453; }
.sh-pal-6 { color: #c794ff; }
.sh-pal-7 { color: #dce3ee; }
.sh-pal-8 { color: #6cc5ff; }
.sh-pal-9 { color: #a79a86; }
.sh-btn-tag { color: #ffd200; font-weight: bold; }

/* ================= 2. MENU PRINCIPAL (Gótico 1913 - 1920x1080 1:1) ================= */
#menu-stage {
  position: absolute;
  left: 0;
  top: 0;
  right: 0;
  bottom: 0;
  background-color: #040406;
  z-index: 3;
}
#menu-stage.hidden { display: none; }

#menu-vignette {
  position: absolute;
  left: 0;
  top: 0;
  right: 0;
  bottom: 0;
  z-index: 1;
  decorator: sh-fx(gothic-backdrop);
}
#hud-viewport.hc #menu-vignette { decorator: sh-fx(menu-vignette-hc); }

#menu-canvas {
  position: absolute;
  z-index: 4;
}

#menu-parchment-wrap {
  position: absolute;
  left: 2.396%;
  top: 2.407%;
  width: 23.438%;
  height: 82.037%;
  z-index: 4;
  decorator: sh-fx(gothic-sidebar);
}
#hud-viewport.hc #menu-parchment-wrap { decorator: none; background-color: #000000f6; border: 2dp #ffffff; }

#menu-parchment-content {
  position: absolute;
  left: 0;
  top: 0;
  right: 0;
  bottom: 0;
}

#menu-title-wrap {
  position: absolute;
  left: 12.600%;
  top: 22.000%;
  width: 63.500%;
  height: 5.600%;
  display: flex;
  align-items: center;
  justify-content: center;
  z-index: 4;
  decorator: sh-fx(speaker-cartouche);
}
#hud-viewport.hc #menu-title-wrap { decorator: none; background-color: #000000f4; border: 1dp #ffffff; }

#menu-title {
  color: #f4e2bc;
  font-family: ShCinzel;
  font-weight: bold;
  font-size: 2.30em;
  line-height: 1.00;
  letter-spacing: 0.10em;
  text-align: center;
  white-space: nowrap;
  font-effect: shadow(2px 2px #000000);
}

#menu-items {
  position: absolute;
  left: 9.333%;
  top: 28.400%;
  width: 69.778%;
  display: flex;
  flex-direction: column;
  align-items: center;
}

.menu-cmd-row {
  position: relative;
  width: 100%;
  height: 5.05em;
  display: flex;
  flex-direction: row;
  align-items: center;
  justify-content: center;
  text-align: center;
  font-family: ShCormorant;
  font-weight: bold;
  font-size: 1.0em;
  color: #e3c485;
  white-space: nowrap;
  font-effect: shadow(2px 2px #000000);
}
#menu-items.sparse .menu-cmd-row {
  height: 6.20em;
  margin-bottom: 0.40em;
}
.menu-cmd-lbl {
  display: inline-block;
  font-family: ShCormorant;
  font-weight: bold;
  font-size: 2.45em;
  letter-spacing: 0.11em;
  color: #e3c485;
  opacity: 0.86;
}
.menu-cmd-row:hover .menu-cmd-lbl {
  color: #f6e7c8;
  opacity: 1.0;
}
.menu-cmd-row.active .menu-cmd-lbl {
  font-family: ShCinzel;
  font-weight: bold;
  font-size: 2.30em;
  letter-spacing: 0.11em;
  color: #f2e8d4;
  opacity: 1.0;
}
.menu-cmd-row.disabled .menu-cmd-lbl {
  color: #938774;
  opacity: 0.68;
}

.menu-cmd-row .uf-opt-wrap {
  position: relative;
  display: inline-block;
  padding-bottom: 0;
}
.menu-cmd-row .uf-sel {
  display: none;
  position: absolute;
  left: -1.4em;
  right: -1.4em;
  bottom: -1.50em;
  width: auto;
  min-width: 0;
  height: 2.15em;
  margin-top: 0;
}
.menu-cmd-row.active .uf-sel {
  display: block;
}

.menu-tri-edge {
  position: absolute;
  left: 1.8%;
  top: 29.8%;
  width: 7.8em;
  height: 2.25em;
  z-index: 6;
}
#hud-viewport.input-mouse #menu-dagger {
  display: none;
}

#menu-pager {
  position: absolute;
  left: 24.000%;
  width: 40.500%;
  top: 86.400%;
  padding: 0.22em 0.60em;
  background-color: #0e0b0ad8;
  border: 1dp #ab8f5e88;
  text-align: center;
  color: #e3c485;
  font-family: ShCinzel;
  font-weight: bold;
  font-size: 1.70em;
  letter-spacing: 0.10em;
  white-space: nowrap;
  font-effect: shadow(2px 2px #000000);
}
#menu-pager.hidden { display: none; }
.pager-arrow-btn {
  display: inline-block;
  color: #f4ddb0;
  font-weight: bold;
  padding: 0 0.75em;
}

#menu-party {
  position: absolute;
  left: 27.917%;
  top: 4.259%;
  width: 69.063%;
  height: 78.889%;
  z-index: 4;
}

.menu-party-card {
  position: absolute;
  left: 0;
  width: 100%;
  height: 31.925%;
  box-sizing: border-box;
  decorator: sh-fx(party-banner-scroll);
}
.menu-party-card.menu-slot-0 { top: 0%; }
.menu-party-card.menu-slot-1 { top: 34.038%; }
.menu-party-card.menu-slot-2 { top: 68.075%; }
.menu-party-card.char-pick-selected { border: 2dp #d8b46a; background-color: #2b211244; }
#hud-viewport.hc .menu-party-card { decorator: none; background-color: #000000f4; border: 1.5dp #ffffff; }

.menu-portrait-holder {
  position: absolute;
  left: 5.128%;
  top: -1.471%;
  width: 10.106%;
  height: 89.706%;
}
.menu-portrait-canvas { display: block; width: 100%; height: 100%; }

.menu-char-name {
  position: absolute;
  left: 17.798%;
  top: 25.000%;
  color: #f2e8d4;
  font-family: ShCinzel;
  font-weight: bold;
  font-size: 3.15em;
  letter-spacing: 0.08em;
  white-space: nowrap;
  font-effect: shadow(2px 2px #000000);
}
.menu-char-role {
  position: absolute;
  left: 17.949%;
  top: 43.382%;
  color: #b8a68c;
  font-family: ShCormorant;
  font-weight: bold;
  font-size: 2.20em;
  letter-spacing: 0.06em;
  white-space: nowrap;
  font-effect: shadow(2px 2px #000000);
}
.menu-char-lv {
  position: absolute;
  left: 17.949%;
  top: 62.500%;
  color: #e3c485;
  font-family: ShCinzel;
  font-weight: bold;
  font-size: 2.20em;
  letter-spacing: 0.12em;
  font-effect: shadow(2px 2px #000000);
}

.menu-gauges-col {
  position: absolute;
  left: 39.216%;
  top: 17.647%;
  width: 55.807%;
  height: 64.706%;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
}
.menu-gauge-row {
  width: 100%;
  height: 5.20em;
  display: flex;
  flex-direction: row;
  align-items: center;
}
.menu-gauge-lbl {
  width: 2.70em;
  flex: 0 0 auto;
  color: #e3c485;
  font-family: ShCinzel;
  font-weight: bold;
  font-size: 2.00em;
  letter-spacing: 0.12em;
  font-effect: shadow(2px 2px #000000);
}
.menu-gauge-bar {
  flex: 1 1 auto;
  height: 5.20em;
}
.menu-gauge-val {
  width: 8.20em;
  flex: 0 0 auto;
  margin-left: 0.50em;
  text-align: right;
  font-family: ShCinzel;
  font-weight: bold;
  font-size: 2.00em;
  letter-spacing: 0.04em;
  color: #f2e8d4;
  white-space: nowrap;
  font-effect: shadow(2px 2px #000000);
}

#menu-bottom-bar {
  position: absolute;
  left: 2.917%;
  top: 86.481%;
  width: 94.167%;
  height: 10.370%;
  z-index: 4;
}
#menu-bottom-canvas {
  position: absolute;
  left: 0;
  top: 0;
  width: 100%;
  height: 100%;
  z-index: 1;
}
#menu-bottom-zones {
  position: absolute;
  left: 6.084%;
  right: 6.084%;
  top: 0;
  bottom: 0;
  z-index: 2;
  display: flex;
  flex-direction: row;
  align-items: center;
}
.menu-f-zone {
  flex: 1 1 0;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  text-align: center;
  padding: 0 1.4em;
  overflow: hidden;
}
.menu-f-lbl {
  font-family: ShCinzel;
  font-weight: bold;
  font-size: 1.30em;
  letter-spacing: 0.22em;
  color: #ab8f5e;
  white-space: nowrap;
  font-effect: shadow(2px 2px #000000);
}
.menu-f-val {
  margin-top: 0.12em;
  font-family: ShCormorant;
  font-weight: bold;
  font-size: 2.30em;
  letter-spacing: 0.03em;
  color: #f2e8d4;
  white-space: nowrap;
  overflow: hidden;
  font-effect: shadow(2px 2px #000000);
}
.menu-f-val.num {
  font-family: ShCinzel;
  font-weight: bold;
  font-size: 2.45em;
  letter-spacing: 0.08em;
}
.menu-f-val.gold {
  color: #e3c485;
}
)";

    constexpr const char *kHudDocumentRmlPart1b = R"(
/* ================= 3. BATALHA (Gótico 1913 — 1920x1080 1:1) ================= */
#battle-stage {
  position: absolute;
  left: 0;
  top: 0;
  right: 0;
  bottom: 0;
  z-index: 2;
}
#battle-stage.hidden { display: none; }

#btl-bottom-scrim {
  position: absolute;
  left: 0;
  right: 0;
  bottom: 0;
  height: 25.0em;
  decorator: vertical-gradient(#04040800 #040408cc);
  z-index: 3;
  pointer-events: none;
}
#btl-bottom-scrim.hidden { display: none; }

#btl-banner {
  position: absolute;
  left: 50%;
  top: 1.8em;
  width: 82.0em;
  height: 11.8em;
  margin-left: -41.0em;
  padding: 1.4em 12.8em 1.2em 12.8em;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  text-align: center;
  color: #f2e8d4;
  z-index: 4;
  decorator: sh-fx(btl-banner);
}
.ar-4-3 #btl-banner {
  width: 72.0em;
  height: 10.6em;
  margin-left: -36.0em;
  padding: 1.2em 10.0em;
}
.btl-banner-name {
  font-family: ShCinzel;
  font-weight: bold;
  font-size: 2.3em;
  line-height: 1.1;
  letter-spacing: 0.16em;
  color: #f2e8d4;
  font-effect: shadow(0px 2px #000000);
}
.btl-banner-sub {
  font-family: ShCormorant;
  font-weight: bold;
  font-size: 1.7em;
  line-height: 1.1;
  letter-spacing: 0.08em;
  color: #e3c485;
  font-effect: shadow(0px 2px #000000);
  margin-top: 0.2em;
}
#hud-viewport.hc #btl-banner { decorator: sh-fx(btl-banner-hc); color: #ffffff; }
#btl-banner.hidden { display: none; }

#btl-cmd-box {
  position: absolute;
  left: 5.2em;
  top: 24.8em;
  width: 39.6em;
  height: 51.2em;
  z-index: 4;
  display: block;
  decorator: sh-fx(btl-cmd);
}
.ar-4-3 #btl-cmd-box {
  left: 2.6em;
  top: 22.0em;
}
#hud-viewport.hc #btl-cmd-box { decorator: sh-fx(btl-cmd-hc); }
#btl-cmd-box.dimmed { left: 2.2em; }
.ar-4-3 #btl-cmd-box.dimmed { left: 1.4em; }
#btl-cmd-box.dimmed .btl-cmd-row { color: #8c7b5c; }
#btl-cmd-box.dimmed .btl-cmd-row.active { color: #c8beaa; }
#btl-cmd-box.dimmed #btl-cmd-dagger { display: none; }
#btl-cmd-box.hidden { display: none; }

.btl-cmd-hdr {
  position: absolute;
  left: 6.8em;
  top: 9.8em;
  width: 26.0em;
  height: 4.2em;
  display: flex;
  align-items: center;
  justify-content: center;
  text-align: center;
}
.btl-cmd-hdr-txt {
  font-family: ShCinzel;
  font-weight: bold;
  font-size: 2.15em;
  letter-spacing: 0.16em;
  color: #e3c485;
  font-effect: shadow(0px 2px #000000);
}
.btl-cmd-list {
  position: absolute;
  left: 6.8em;
  top: 14.2em;
  width: 26.0em;
}
.btl-cmd-row {
  position: relative;
  width: 26.0em;
  height: 5.2em;
  display: flex;
  align-items: center;
  justify-content: center;
  text-align: center;
  color: #e3c485;
  font-effect: shadow(0px 2px #000000);
}
.btl-cmd-list.compact .btl-cmd-row { height: 4.3em; }
.btl-cmd-lbl {
  font-family: ShCormorant;
  font-weight: bold;
  font-size: 2.0em;
  letter-spacing: 0.10em;
  color: #e3c485;
  white-space: nowrap;
}
.btl-cmd-list.compact .btl-cmd-lbl { font-size: 1.85em; }
.btl-cmd-row:hover .btl-cmd-lbl { color: #f6e7c8; }
.btl-cmd-row.active .btl-cmd-lbl {
  font-family: ShCinzel;
  font-weight: bold;
  font-size: 1.90em;
  color: #f2e8d4;
}
.btl-cmd-row.disabled .btl-cmd-lbl { color: #706658; }
.btl-cmd-row .uf-opt-wrap {
  position: relative;
  display: inline-block;
  padding-bottom: 0;
}
.btl-cmd-row .uf-sel {
  display: none;
  position: absolute;
  left: -1.4em;
  right: -1.4em;
  bottom: -1.60em;
  width: auto;
  min-width: 0;
  height: 2.20em;
  margin-top: 0;
}
.btl-cmd-row.active .uf-sel { display: block; }
#btl-cmd-dagger {
  position: absolute;
  left: 0.4em;
  top: 15.8em;
  width: 6.4em;
  height: 1.9em;
  z-index: 6;
  pointer-events: none;
}
#btl-cmd-dagger.hidden { display: none; }
#hud-viewport.input-mouse #btl-cmd-dagger { display: none; }

#btl-ring-wrap {
  position: absolute;
  right: 15.0em;
  top: 16.2em;
  width: 60.0em;
  height: 60.0em;
  z-index: 5;
}
.ar-4-3 #btl-ring-wrap {
  right: 4.0em;
  top: 14.0em;
  width: 52.0em;
  height: 52.0em;
}
#btl-ring-wrap.hidden { display: none; }
#btl-ring-canvas {
  display: block;
  width: 100%;
  height: 100%;
}
#btl-ring-callout {
  position: absolute;
  left: 0;
  top: 27.4em;
  width: 100%;
  text-align: center;
  font-family: ShCinzel;
  font-weight: bold;
  font-size: 3.8em;
  letter-spacing: 0.18em;
  font-effect: shadow(0px 3px #000000);
  z-index: 7;
  pointer-events: none;
}
.ar-4-3 #btl-ring-callout { top: 23.4em; font-size: 3.2em; }
#btl-ring-callout.hidden { display: none; }
#btl-ring-callout.hit { color: #f2d085; }
#btl-ring-callout.strike { color: #ff6b4a; }
#btl-ring-callout.miss { color: #b5a89a; }

#btl-active-bars { display: none; }
#btl-active-bars.hidden { display: none; }

#btl-footer-party {
  position: absolute;
  left: 7.2em;
  right: 7.2em;
  bottom: 3.4em;
  height: 19.0em;
  display: flex;
  flex-direction: row;
  justify-content: flex-start;
  gap: 4.8em;
  z-index: 4;
}
.ar-4-3 #btl-footer-party {
  left: 2.8em;
  right: 2.8em;
  bottom: 2.8em;
  gap: 2.4em;
}
#btl-footer-party.hidden { display: none; }

.btl-party-card {
  position: relative;
  width: 56.0em;
  height: 19.0em;
  flex: 0 0 auto;
}
.ar-4-3 .btl-party-card { width: 48.0em; }
.btl-party-card.active-turn { margin-top: -1.0em; }

.btl-p-portrait-wrap {
  position: absolute;
  left: 0.8em;
  top: 0.4em;
  width: 11.2em;
  height: 18.0em;
}
.btl-p-portrait {
  display: block;
  width: 100%;
  height: 100%;
}
.btl-p-header {
  position: absolute;
  left: 13.8em;
  top: 1.8em;
  width: 40.4em;
  height: 2.8em;
  display: flex;
  flex-direction: row;
  justify-content: space-between;
  align-items: baseline;
}
.ar-4-3 .btl-p-header { left: 12.6em; width: 34.4em; }
.btl-p-name {
  font-family: ShCinzel;
  font-weight: bold;
  font-size: 2.4em;
  line-height: 1;
  letter-spacing: 0.12em;
  color: #e3c485;
  white-space: nowrap;
  font-effect: shadow(0px 2px #000000);
}
.btl-party-card.active-turn .btl-p-name { color: #f2e8d4; }
.btl-p-badge {
  font-family: ShCinzel;
  font-weight: bold;
  font-size: 1.3em;
  line-height: 1;
  letter-spacing: 0.16em;
  color: #ab8f5e;
  white-space: nowrap;
  font-effect: shadow(0px 2px #000000);
}
.btl-party-card.active-turn .btl-p-badge { color: #ff6e54; }

.btl-p-gauges {
  position: absolute;
  left: 13.8em;
  top: 5.6em;
  width: 40.4em;
  display: flex;
  flex-direction: column;
  gap: 0.8em;
}
.ar-4-3 .btl-p-gauges { left: 12.6em; width: 34.4em; }
.btl-mg-row {
  width: 100%;
  height: 3.2em;
  display: flex;
  flex-direction: row;
  align-items: center;
}
.btl-mg-lbl {
  width: 4.0em;
  flex: 0 0 auto;
  font-family: ShCinzel;
  font-weight: bold;
  font-size: 1.5em;
  line-height: 1;
  letter-spacing: 0.10em;
  color: #e3c485;
  font-effect: shadow(0px 2px #000000);
}
.btl-mg-bar {
  width: 26.4em;
  height: 3.2em;
  flex: 0 0 auto;
  display: block;
}
.ar-4-3 .btl-mg-bar { width: 20.6em; }
.btl-mg-val {
  width: 9.6em;
  margin-left: 0.4em;
  flex: 0 0 auto;
  text-align: right;
  font-family: ShCinzel;
  font-weight: bold;
  font-size: 1.5em;
  line-height: 1;
  letter-spacing: 0.04em;
  color: #f2e8d4;
  white-space: nowrap;
  font-effect: shadow(0px 2px #000000);
}
.btl-mg-val.sp-low { color: #ff6e54; }

#btl-hint-bar {
  position: absolute;
  left: 7.2em;
  right: 7.2em;
  bottom: 0.5em;
  padding: 0.4em 2.0em;
  text-align: center;
  font-family: ShCormorant;
  font-weight: bold;
  font-size: 1.65em;
  letter-spacing: 0.06em;
  color: #e3c485;
  z-index: 4;
  font-effect: shadow(0px 2px #000000);
  decorator: sh-fx(btl-hint);
}
#hud-viewport.hc #btl-hint-bar { decorator: sh-fx(btl-hint-hc); color: #ffffff; }
#btl-hint-bar.hidden { display: none; }

/* Standalone prompt bar only when no major HUD screen is mounted */
#standalone-prompts {
  position: absolute;
  left: 2.4em;
  top: 2.0em;
  padding: 0.8em 2.0em;
  display: flex;
  flex-direction: row;
  align-items: center;
  gap: 1.8em;
  background-color: transparent;
  decorator: sh-fx(panel-elegant);
  z-index: 2;
}
#hud-viewport.hc #standalone-prompts {
  decorator: none;
  background-color: #000000f4;
  border: 1.5dp #ffffff;
}
#standalone-prompts.hidden { display: none; }
.prompt-item {
  display: inline-flex;
  flex-direction: row;
  align-items: center;
  gap: 0.55em;
  white-space: nowrap;
}
.prompt-svg { display: inline-flex; align-items: center; }
.prompt-txt {
  color: #f2e8d4;
  font-family: ShCinzel;
  font-size: 1.5em;
  font-weight: bold;
  letter-spacing: 0.08em;
  font-effect: shadow(1dp 1dp #000000);
}
#hud-viewport.hc .prompt-txt { color: #ffffff; }

/* ---- FIELD HUD (Malice, MAlarm, CMark, ScriptTimer - 1920x1080 1:1) ---- */
)";
    const char *kHudDocumentRmlPart2 = R"(
#field-stage { position: absolute; left: 0; top: 0; width: 100%; height: 100%; z-index: 3; }
#field-stage.hidden { display: none; }
#field-malice {
  position: absolute;
  right: 4.2em;
  top: 2.4em;
  width: 32.0em;
  height: 14.8em;
  display: flex;
  flex-direction: column;
  align-items: center;
  padding: 0;
  color: #e3c485;
}
#field-malice.hidden { display: none; }
#field-malice-canvas { position: relative; width: 30.0em; height: 12.0em; z-index: 1; }
#field-malice-txt {
  position: relative;
  margin-top: -0.6em;
  font-family: ShCinzel;
  font-size: 1.35em;
  font-weight: bold;
  letter-spacing: 0.18em;
  color: #e3c485;
  text-align: center;
  font-effect: shadow(1dp 1dp #000000);
  z-index: 2;
  white-space: nowrap;
}
#field-malice-txt.overflow { color: #ff7862; }
#hud-viewport.hc #field-malice {
  width: auto;
  height: auto;
  padding: 0.6em 1.6em;
  background-color: #000000f4;
  border: 2dp #ffffff;
  color: #ffffff;
}
#hud-viewport.hc #field-malice-canvas { display: none; }
#hud-viewport.hc #field-malice-txt { margin-top: 0; color: #ffffff; }
#field-alarm {
  position: absolute;
  right: 4.2em;
  top: 18.0em;
  padding: 0.65em 2.2em;
  background-color: transparent;
  decorator: sh-fx(gothic-alarm);
  color: #ffd8d8;
  font-family: ShCinzel;
  font-size: 1.5em;
  font-weight: bold;
  letter-spacing: 0.16em;
  font-effect: shadow(2dp 2dp #000000);
}
#field-alarm.hidden { display: none; }
#hud-viewport.hc #field-alarm { decorator: none; background-color: #000000f8; border: 2dp #ff4444; color: #ffffff; }
#field-timer {
  position: absolute;
  left: 4.8em;
  top: 3.6em;
  min-width: 24.0em;
  height: 5.4em;
  padding: 0 2.4em;
  display: flex;
  align-items: center;
  justify-content: center;
  background-color: transparent;
  decorator: sh-fx(speaker-cartouche);
  color: #ff8e72;
  font-family: ShCinzel;
  font-size: 2.2em;
  font-weight: bold;
  letter-spacing: 0.14em;
  font-effect: shadow(2dp 2dp #000000);
}
#field-timer.urgent { color: #ff5858; decorator: sh-fx(gothic-alarm); }
#field-timer.hidden { display: none; }
#hud-viewport.hc #field-timer { decorator: none; background-color: #000000f8; border: 2dp #ffffff; color: #ffff00; }
#field-mark {
  position: absolute;
  width: 6.4em;
  height: 6.4em;
  margin-left: -3.2em;
  margin-top: -3.2em;
}
#field-mark.fallback {
  width: 3.2em;
  height: 3.2em;
  margin-left: -1.6em;
  margin-top: -1.6em;
  border: 2dp #ffd200;
  background-color: #4fffc755;
}
#field-mark.fallback.alt { border-color: #ff5050; background-color: #ff303066; }
#field-mark.alt .field-mark-img { image-color: #ff6060; }
.field-mark-img { display: block; width: 100%; height: 100%; }
#field-mark.hidden { display: none; }

/* ---- TITLE SCREEN ---- */
#title-stage { position: absolute; left: 0; top: 0; width: 100%; height: 100%; z-index: 5; }
#title-stage.hidden { display: none; }
#title-bg-img {
  position: absolute;
  left: 0;
  top: 0;
  width: 100%;
  height: 100%;
  z-index: 1;
}
#title-bg-img.hidden { display: none; }
#title-logo-img {
  position: absolute;
  left: 4.5%;
  top: 6.5%;
  width: 39%;
  height: auto;
  z-index: 2;
}
#title-logo-img.hidden { display: none; }
#title-press-start {
  position: absolute;
  left: 6%;
  width: 36%;
  bottom: 18%;
  padding: 0.48em 1.0em;
  text-align: center;
  background-color: transparent;
  decorator: sh-fx(title-ribbon);
  color: #ffe69c;
  font-family: ShSerif;
  font-size: 1.12em;
  font-weight: bold;
  letter-spacing: 1.4dp;
  font-effect: shadow(2px 2px #000000);
  z-index: 3;
}
#title-press-start.hidden { display: none; }
#hud-viewport.hc #title-press-start { decorator: none; background-color: #000000f6; border: 2dp #ffffff; color: #ffff00; }
#title-menu {
  position: absolute;
  bottom: 14%;
  left: 7.5%;
  width: 28%;
  padding: 0.65em 1.25em;
  background-color: transparent;
  z-index: 3;
}
.ar-4-3 #title-menu { left: 6%; width: 34%; }
#title-menu.hidden { display: none; }
#hud-viewport.hc #title-menu { decorator: none; background-color: #000000f8; border: 2dp #ffffff; }
.title-opt {
  padding: 0.22em 0.35em;
  color: #dfd4be;
  font-family: ShSerif;
  font-size: 1.18em;
  font-weight: bold;
  white-space: nowrap;
  font-effect: shadow(2px 2px #000000);
}
.title-opt.active { color: #fff2cc; }
.title-opt.disabled { color: #7a7670; }
#hud-viewport.hc .title-opt { color: #ffffff; }
#hud-viewport.hc .title-opt.active { color: #ffff00; }

)";

    constexpr const char *kHudDocumentRmlPart1c = R"(
/* ---- BATTLE EXTRAS (Submenu, Search, Status Badges, Post-Battle) ---- */
#btl-sub-box {
  position: absolute;
  top: 25.0em;
  left: 52.0em;
  width: 44.0em;
  max-height: 48.0em;
  padding: 2.2em 2.8em;
  background-color: transparent;
  decorator: sh-fx(panel-elegant);
  overflow: hidden;
  z-index: 6;
}
.ar-4-3 #btl-sub-box { left: 48.0em; width: 42.0em; }
#btl-sub-box.hidden { display: none; }
#hud-viewport.hc #btl-sub-box { decorator: none; background-color: #000000f8; border: 2dp #ffffff; }
.btl-sub-row {
  position: relative;
  display: flex;
  flex-direction: row;
  align-items: center;
  padding: 0.55em 0.6em;
  color: #e3c485;
  white-space: nowrap;
  font-effect: shadow(0px 2px #000000);
}
.btl-sub-tri {
  width: 6.2em;
  margin-right: 0.8em;
  flex: 0 0 auto;
  display: flex;
  align-items: center;
}
.btl-sub-tri img { width: 5.8em; height: 1.7em; }
#hud-viewport.input-mouse .btl-sub-tri { display: none; }
.btl-sub-lbl {
  font-family: ShCormorant;
  font-weight: bold;
  font-size: 2.0em;
  letter-spacing: 0.06em;
  color: #e3c485;
}
.btl-sub-row.active .btl-sub-lbl {
  font-family: ShCinzel;
  font-weight: bold;
  font-size: 1.95em;
  color: #f2e8d4;
}
.btl-sub-row.disabled .btl-sub-lbl { color: #7c766c; }
.btl-sub-row .uf-opt-wrap { position: relative; display: inline-block; }
.btl-sub-row .uf-sel {
  display: none;
  position: absolute;
  left: -1.0em;
  right: -1.0em;
  bottom: -1.35em;
  width: auto;
  min-width: 0;
  height: 1.85em;
}
.btl-sub-row.active .uf-sel { display: block; }
#hud-viewport.hc .btl-sub-row .btl-sub-lbl { color: #ffffff; }
#hud-viewport.hc .btl-sub-row.active .btl-sub-lbl { color: #ffff00; }

#btl-search-box {
  position: absolute;
  top: 15.2em;
  left: 50%;
  margin-left: -38.0em;
  width: 76.0em;
  padding: 2.0em 3.0em;
  background-color: transparent;
  decorator: sh-fx(panel-elegant);
  font-family: ShCormorant;
  font-weight: bold;
  color: #f2e8d4;
  font-size: 2.0em;
  line-height: 1.35;
  font-effect: shadow(0px 2px #000000);
  z-index: 7;
}
#btl-search-box.hidden { display: none; }
#hud-viewport.hc #btl-search-box { decorator: none; background-color: #000000f8; border: 2dp #ffffff; color: #ffffff; }

.btl-status-badges {
  position: absolute;
  left: 13.8em;
  top: 16.8em;
  display: flex;
  flex-direction: row;
  gap: 0.4em;
}
.ar-4-3 .btl-status-badges { left: 12.6em; }
.btl-st-badge {
  display: inline-block;
  padding: 0.2em 0.7em;
  background-color: transparent;
  decorator: sh-fx(status-seal);
  color: #ffeae6;
  font-family: ShCinzel;
  font-size: 1.15em;
  font-weight: bold;
  font-effect: shadow(1dp 1dp #000000);
}
#hud-viewport.hc .btl-st-badge { decorator: none; background-color: #000000; border: 1dp #ffff00; color: #ffff00; }

#btl-end-stage {
  position: absolute;
  left: 0;
  top: 0;
  right: 0;
  bottom: 0;
  background-color: #050408d8;
  color: #f2e8d4;
  font-effect: shadow(0px 2px #000000);
  z-index: 8;
}
#btl-end-stage.hidden { display: none; }
#hud-viewport.hc #btl-end-stage { background-color: #000000f8; color: #ffffff; }
.vic-banner {
  position: absolute;
  left: 50%;
  margin-left: -43.0em;
  top: 3.4em;
  width: 86.0em;
  height: 12.4em;
  decorator: sh-fx(btl-banner);
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  text-align: center;
}
.vic-title {
  font-family: ShCinzel;
  font-weight: bold;
  font-size: 3.6em;
  letter-spacing: 0.22em;
  color: #f2e8d4;
}
.vic-sub {
  font-family: ShCormorant;
  font-weight: bold;
  font-size: 1.6em;
  letter-spacing: 0.14em;
  color: #e3c485;
  margin-top: 0.15em;
}
.vic-rewards {
  position: absolute;
  left: 16.0em;
  right: 16.0em;
  top: 18.4em;
  height: 13.2em;
  padding: 1.4em 8.0em;
  decorator: sh-fx(panel-elegant);
  display: flex;
  flex-direction: row;
  justify-content: space-around;
  align-items: center;
}
.vic-rew-col {
  display: flex;
  flex-direction: column;
  align-items: center;
  text-align: center;
}
.vic-rew-lbl {
  font-family: ShCinzel;
  font-weight: bold;
  font-size: 1.3em;
  letter-spacing: 0.22em;
  color: #ab8f5e;
}
.vic-rew-val {
  font-family: ShCinzel;
  font-weight: bold;
  font-size: 2.8em;
  letter-spacing: 0.08em;
  color: #f2e8d4;
  margin-top: 0.2em;
}
.vic-rew-val.gold { color: #e3c485; }
.vic-party {
  position: absolute;
  left: 26.0em;
  right: 26.0em;
  top: 34.2em;
  display: flex;
  flex-direction: column;
  gap: 1.6em;
}
.vic-card {
  position: relative;
  width: 100%;
  height: 17.6em;
  decorator: sh-fx(party-banner-scroll);
}
#hud-viewport.hc .vic-card { decorator: none; background-color: #000000; border: 1dp #ffffff; }
.vic-portrait-wrap {
  position: absolute;
  left: 5.4em;
  top: 0.8em;
  width: 10.6em;
  height: 16.0em;
}
.vic-info {
  position: absolute;
  left: 19.6em;
  top: 0;
  height: 17.6em;
  width: 26.0em;
  display: flex;
  flex-direction: column;
  justify-content: center;
  gap: 0.4em;
}
.vic-cname {
  font-family: ShCinzel;
  font-weight: bold;
  font-size: 2.8em;
  letter-spacing: 0.12em;
  color: #f2e8d4;
}
.vic-clv-row {
  display: flex;
  flex-direction: row;
  align-items: center;
  gap: 1.0em;
}
.vic-clv {
  font-family: ShCinzel;
  font-weight: bold;
  font-size: 1.8em;
  letter-spacing: 0.12em;
  color: #e3c485;
}
.vic-lvlup {
  padding: 0.2em 1.0em;
  font-family: ShCinzel;
  font-weight: bold;
  font-size: 1.3em;
  letter-spacing: 0.14em;
  color: #fff6dc;
  background-color: #a8241ceb;
  border: 1dp #f2d085bf;
}
.vic-exp-wrap {
  position: absolute;
  left: 46.8em;
  right: 8.0em;
  top: 0;
  height: 17.6em;
  display: flex;
  flex-direction: column;
  justify-content: center;
  gap: 1.0em;
}
.vic-exp-top {
  display: flex;
  flex-direction: row;
  justify-content: space-between;
  align-items: baseline;
}
.vic-exp-lbl {
  font-family: ShCinzel;
  font-weight: bold;
  font-size: 1.5em;
  letter-spacing: 0.20em;
  color: #e3c485;
}
.vic-exp-nums {
  font-family: ShCinzel;
  font-weight: bold;
  font-size: 1.8em;
  letter-spacing: 0.06em;
  color: #f2e8d4;
}
.vic-exp-canvas {
  display: block;
  width: 100%;
  height: 3.8em;
}
.vic-spoils {
  position: absolute;
  left: 26.0em;
  right: 26.0em;
  bottom: 7.8em;
  height: 7.4em;
  padding: 0 2.8em;
  background-color: #120e10e0;
  border-top: 1dp #ab8f5e59;
  border-bottom: 1dp #ab8f5e59;
  display: flex;
  flex-direction: row;
  align-items: center;
  justify-content: space-between;
}
.vic-spoils-lbl {
  font-family: ShCinzel;
  font-weight: bold;
  font-size: 1.5em;
  letter-spacing: 0.22em;
  color: #ab8f5e;
}
.vic-spoils-items {
  font-family: ShCormorant;
  font-weight: bold;
  font-size: 2.2em;
  letter-spacing: 0.06em;
  color: #f2e8d4;
}

/* ---- GENERIC MIGRATED SUBMENUS (Gothic 1913 Cathedral Shell — 1920x1080 Virtual) ---- */
#generic-windows-stage { position: absolute; left: 0; top: 0; width: 100%; height: 100%; z-index: 6; background-color: #040406; }
#generic-windows-stage.hidden { display: none; }
#gwin-canvas { position: absolute; z-index: 4; overflow: hidden; }
#gwin-bg {
  position: absolute;
  left: 0;
  top: 0;
  right: 0;
  bottom: 0;
  z-index: 1;
  background-color: #080707;
  decorator: sh-fx(gothic-backdrop);
}
#hud-viewport.hc #gwin-bg { decorator: none; background-color: #050507ee; }

#gwin-sidebar {
  position: absolute;
  left: 2.396%;
  top: 2.407%;
  width: 23.438%;
  height: 82.037%;
  z-index: 4;
  decorator: sh-fx(gothic-sidebar);
}
#gwin-sidebar.hidden { display: none; }
#hud-viewport.hc #gwin-sidebar { decorator: none; background-color: #000000f6; border: 2dp #ffffff; }
#gwin-sb-content {
  position: absolute;
  left: 0;
  top: 0;
  right: 0;
  bottom: 0;
}
#gwin-sb-title-wrap {
  position: absolute;
  left: 12.600%;
  top: 22.000%;
  width: 63.500%;
  height: 5.600%;
  display: flex;
  align-items: center;
  justify-content: center;
  z-index: 4;
  decorator: sh-fx(speaker-cartouche);
}
#gwin-sb-title {
  color: #f4e2bc;
  font-family: ShCinzel;
  font-weight: bold;
  font-size: 2.30em;
  line-height: 1.00;
  letter-spacing: 0.10em;
  text-align: center;
  white-space: nowrap;
  font-effect: shadow(2px 2px #000000);
}
#gwin-sb-items {
  position: absolute;
  left: 9.333%;
  top: 28.400%;
  width: 69.778%;
  display: flex;
  flex-direction: column;
  align-items: center;
}
#hud-viewport.input-mouse #gwin-sb-dagger { display: none; }

#gwin-topbar {
  position: absolute;
  top: 4.074%;
  height: 10.370%;
  z-index: 3;
}
#gwin-canvas.with-sidebar #gwin-topbar { left: 27.396%; width: 69.688%; }
#gwin-canvas.full-width #gwin-topbar { left: 7.813%; width: 84.375%; }
#gwin-top-canvas,
#gwin-bot-canvas {
  position: absolute;
  left: 0;
  top: 0;
  width: 100%;
  height: 100%;
  z-index: 1;
}
#gwin-top-inner {
  position: absolute;
  left: 9.6em;
  right: 9.6em;
  top: 1.2em;
  bottom: 1.4em;
  display: flex;
  flex-direction: row;
  align-items: center;
  justify-content: space-between;
  z-index: 5;
}
#gwin-top-left {
  display: flex;
  flex-direction: column;
  justify-content: center;
  min-width: 0;
}
#gwin-top-title {
  font-family: ShCinzel;
  font-weight: bold;
  font-size: 3.4em;
  letter-spacing: 0.14em;
  color: #f2e8d4;
  line-height: 1.05;
  white-space: nowrap;
  overflow: hidden;
  font-effect: shadow(2px 2px #000000);
}
#gwin-top-sub {
  font-family: ShCormorant;
  font-size: 1.9em;
  color: #b8a68c;
  margin-top: 0.2em;
  white-space: nowrap;
  overflow: hidden;
  font-effect: shadow(1dp 1dp #000000);
}
#gwin-top-right {
  text-align: right;
  font-family: ShCinzel;
  font-weight: bold;
  font-size: 1.8em;
  letter-spacing: 0.12em;
  color: #e3c485;
  white-space: nowrap;
  font-effect: shadow(1dp 1dp #000000);
}
#gwin-body {
  position: absolute;
  top: 16.481%;
  height: 67.500%;
  z-index: 2;
}
#gwin-canvas.with-sidebar #gwin-body { left: 27.917%; width: 68.646%; }
#gwin-canvas.full-width #gwin-body { left: 7.813%; width: 84.375%; }
#gwin-botbar {
  position: absolute;
  left: 2.917%;
  top: 86.296%;
  width: 94.167%;
  height: 10.370%;
  z-index: 3;
}
#gwin-bot-inner {
  position: absolute;
  left: 11.6em;
  right: 11.6em;
  top: 0;
  bottom: 0;
  display: flex;
  flex-direction: row;
  align-items: center;
  justify-content: space-between;
  z-index: 5;
}
#gwin-bot-left {
  font-family: ShCormorant;
  font-size: 2.2em;
  color: #f2e8d4;
  white-space: nowrap;
  overflow: hidden;
  flex: 1 1 0;
  min-width: 0;
  margin-right: 2.0em;
  font-effect: shadow(1dp 1dp #000000);
}
#gwin-bot-right {
  display: flex;
  flex-direction: row;
  align-items: center;
  gap: 2.2em;
  font-family: ShCinzel;
  font-size: 1.6em;
  color: #e3c485;
  white-space: nowrap;
  flex-shrink: 0;
  font-effect: shadow(1dp 1dp #000000);
}
.gwin {
  position: absolute;
  overflow: hidden;
  box-sizing: border-box;
  padding: 0;
  z-index: 2;
}
.gwin-clear {
  background-color: transparent;
}
.gwin-dark {
  background-color: #0b0a08c4;
}
.gwin-frame {
  background-color: transparent;
  decorator: sh-fx(winframe-hd);
}
.gwin-inner {
  position: absolute;
  left: 0;
  top: 0;
  right: 0;
  bottom: 0;
  overflow: hidden;
}
.gwin-frame .gwin-inner {
  left: 10dp;
  top: 8dp;
  right: 10dp;
  bottom: 8dp;
}
#hud-viewport.hc .gwin-frame {
  decorator: none;
  background-color: #000000ee;
  border: 1.5dp #ffffff;
}
#hud-viewport.hc .gwin-item {
  background-color: #000000e8;
  padding: 0.04em 0.22em;
}
.gwin-item {
  position: absolute;
  white-space: pre;
  font-family: ShSerif;
  font-size: 0.75em;
  color: #e6dcc8;
  font-effect: shadow(1dp 1dp #000000);
}
.gwin-item.sel {
  color: #fff2cc;
  font-weight: bold;
}
.gwin-item.dis {
  color: #7c756a;
}
#hud-viewport.hc .gwin-item { color: #ffffff; }
#hud-viewport.hc .gwin-item.sel { color: #ffff00; }
.gwin-item .uf-opt-wrap {
  padding-bottom: 1dp;
}
.gwin-item .uf-sel {
  min-width: 48dp;
  height: 8dp;
  margin-top: 0dp;
}
.gwin-tri {
  display: inline-block;
  width: 0.96em;
  height: 0.88em;
  margin-right: 0.25em;
  vertical-align: middle;
}
.gwin-status-art {
  position: absolute;
  right: 3.5%;
  bottom: 2.0%;
  height: 88%;
  width: auto;
  z-index: 1;
}
</style></head><body><div id="hud-root">
  <div id="hud-viewport" class="ar-16-9">
    <div id="field-stage" class="hidden">
      <div id="field-malice" class="hidden"></div>
      <div id="field-alarm" class="hidden"></div>
      <div id="field-timer" class="hidden"></div>
      <div id="field-mark" class="hidden"></div>
    </div>

    <div id="title-stage" class="hidden">
      <img id="title-bg-img" class="hidden"/>
      <img id="title-logo-img" class="hidden"/>
      <div id="title-press-start" class="hidden"></div>
      <div id="title-menu" class="hidden"></div>
    </div>

    <div id="dialog-stage" class="hidden">
      <div id="dialog-wrap">
        <div id="dialog-portrait-box" class="hidden"></div>
        <div id="dialog-band" class="band-p-none">
          <div id="dialog-head" class="hidden"></div>
          <div id="dialog-text"></div>
          <div id="dialog-choices" class="hidden"></div>
          <div id="dialog-footer" class="hidden"><div id="dialog-keywait"></div></div>
        </div>
      </div>
    </div>

    <div id="menu-stage" class="hidden">
      <div id="menu-canvas">
        <div id="menu-vignette"></div>
        <div id="menu-parchment-wrap">
          <div id="menu-parchment-content">
            <div id="menu-title-wrap"><div id="menu-title">Menu</div></div>
            <img id="menu-dagger" class="menu-tri-edge hidden"/>
            <div id="menu-items"></div>
            <div id="menu-pager" class="hidden"></div>
          </div>
        </div>
        <div id="menu-party"></div>
        <div id="menu-bottom-bar">
          <shcanvas id="menu-bottom-canvas" kind="modular-bar" zones="3"></shcanvas>
          <div id="menu-bottom-zones">
            <div class="menu-f-zone" id="menu-footer-note"></div>
            <div class="menu-f-zone" id="menu-footer-cash"></div>
            <div class="menu-f-zone" id="menu-footer-time"></div>
          </div>
        </div>
      </div>
    </div>

    <div id="generic-windows-stage" class="hidden">)";
    constexpr const char *kHudDocumentRmlPart3 = R"(
      <div id="gwin-canvas" class="with-sidebar">
        <div id="gwin-bg"></div>
        <div id="gwin-sidebar" class="hidden">
          <div id="gwin-sb-content">
            <div id="gwin-sb-title-wrap"><div id="gwin-sb-title">Menu</div></div>
            <img id="gwin-sb-dagger" class="menu-tri-edge hidden"/>
            <div id="gwin-sb-items"></div>
          </div>
        </div>
        <div id="gwin-topbar">
          <shcanvas id="gwin-top-canvas" kind="modular-bar" zones="1"></shcanvas>
          <div id="gwin-top-inner">
            <div id="gwin-top-left">
              <div id="gwin-top-title"></div>
              <div id="gwin-top-sub"></div>
            </div>
            <div id="gwin-top-right"></div>
          </div>
        </div>
        <div id="gwin-body"></div>
        <div id="gwin-botbar">
          <shcanvas id="gwin-bot-canvas" kind="modular-bar" zones="1"></shcanvas>
          <div id="gwin-bot-inner">
            <div id="gwin-bot-left"></div>
            <div id="gwin-bot-right"></div>
          </div>
        </div>
      </div>
    </div>

    <div id="battle-stage" class="hidden">
      <div id="btl-bottom-scrim" class="hidden"></div>
      <div id="btl-banner" class="hidden"></div>
      <div id="btl-cmd-box" class="hidden"></div>
      <div id="btl-sub-box" class="hidden"></div>
      <div id="btl-search-box" class="hidden"></div>
      <div id="btl-ring-wrap" class="hidden">
        <shcanvas id="btl-ring-canvas" kind="ring"></shcanvas>
        <div id="btl-ring-callout" class="hidden"></div>
      </div>
      <div id="btl-active-bars" class="hidden"></div>
      <div id="btl-footer-party" class="hidden"></div>
      <div id="btl-hint-bar" class="hidden"></div>
      <div id="btl-end-stage" class="hidden"></div>
    </div>

    <div id="standalone-prompts" class="hidden"></div>
  </div>
</div></body></rml>)";

    SDL_Window *g_hudWindow = nullptr;
    Rml::Context *g_hudCtx = nullptr;
    Rml::ElementDocument *g_hudDoc = nullptr;
    bool g_hudHasRmlRef = false;
    std::vector<std::unique_ptr<Rml::TextureSource>> g_prewarmedTexSources;
    bool g_staticTexPrewarmed = false;
    ImDrawListSharedData g_fallbackSharedData;
    std::unique_ptr<ImDrawList> g_hudDrawList;
    ImDrawData g_hudDrawData;
    bool g_hudDrawDataValid = false;
    bool g_hudDrawDataPendingTex = false;

    std::mutex g_snapshotMutex;
    ps2gameui::HudSnapshot g_snapshot;
    uint64_t g_snapshotVersion = 1u;
    uint64_t g_lastRootSig = 0u;
    uint64_t g_lastViewportSig = 0u;
    uint64_t g_lastStandaloneSig = 0u;
    uint64_t g_lastDialogStageSig = 0u;
    uint64_t g_lastDialogWrapSig = 0u;
    uint64_t g_dialogOpenAnimNs = 0u;
    bool g_dialogOpenAnimSettled = false;
    uint64_t g_lastDialogPortraitSig = 0u;
    uint64_t g_lastDialogHeadSig = 0u;
    uint64_t g_lastDialogTextSig = 0u;
    uint64_t g_lastDialogChoicesSig = 0u;
    uint64_t g_lastDialogKeyWaitSig = 0u;
    bool g_dialogFooterVisible = false;
    uint64_t g_lastMenuStageSig = 0u;
    uint64_t g_lastMenuCanvasSig = 0u;
    uint64_t g_lastMenuTitleSig = 0u;
    uint64_t g_lastMenuPartySig = 0u;
    uint64_t g_lastMenuItemsSig = 0u;
    int g_lastMenuCursor = -1;
    int g_menuUnderlineSeq = 1;
    uint64_t g_menuOpenAnimNs = 0u;
    uint64_t g_lastMenuOpenSeqAnim = 0u;
    bool g_menuOpenAnimSettled = false;
    float g_daggerCurY = -1.0f;
    float g_daggerTargetY = -1.0f;
    uint64_t g_daggerLastStepNs = 0u;
    uint64_t g_daggerNudgeStartNs = 0u;
    uint64_t g_lastMenuPagerSig = 0u;
    uint64_t g_lastMenuEconomySig = 0u;
    uint64_t g_lastMenuNoteSig = 0u;
    float g_lastMenuContentOpacity = -1.0f;
    uint64_t g_lastBattleStageSig = 0u;
    uint64_t g_lastBtlScaleSig = 0u;
    uint64_t g_lastBtlBannerSig = 0u;
    uint64_t g_lastBtlCmdSig = 0u;
    int g_btlCmdCursor = -1;
    int g_btlCmdUnderlineSeq = 1;
    float g_btlDaggerCurY = -1.0f;
    float g_btlDaggerTargetY = -1.0f;
    uint64_t g_btlDaggerLastStepNs = 0u;
    uint64_t g_btlDaggerNudgeStartNs = 0u;
    uint64_t g_btlCmdOpenAnimNs = 0u;
    uint64_t g_btlBannerOpenAnimNs = 0u;
    bool g_btlPrevRingHit = false;
    bool g_btlPrevRingMiss = false;
    uint64_t g_btlCalloutStartNs = 0u;
    int g_btlCalloutKind = 0; // 0=none, 1=hit, 2=strike, 3=miss
    uint64_t g_lastBtlRingSig = 0u;
    uint64_t g_lastBtlActiveSig = 0u;
    uint64_t g_lastBtlFooterSig = 0u;
    uint64_t g_lastBtlHintSig = 0u;
    uint64_t g_lastBtlSubSig = 0u;
    uint64_t g_lastBtlSearchSig = 0u;
    uint64_t g_lastBtlEndSig = 0u;
    uint64_t g_lastFieldSig = 0u;
    uint64_t g_lastFieldScaleSig = 0u;
    uint64_t g_lastFieldPromptScaleSig = 0u;
    uint64_t g_lastTitleSig = 0u;
    uint64_t g_lastGenericWinSig = 0u;
    uint64_t g_lastGwinCanvasSig = 0u;
    uint64_t g_lastGwinSbSig = 0u;
    ps2gameui::SubmenuKind g_lastGwinActiveSub = ps2gameui::SubmenuKind::None;
    uint64_t g_subOpenAnimNs = 0u;
    bool g_subOpenAnimSettled = false;

    uint64_t g_lastParchmentOpenSeq = 0u;
    uint64_t g_parchmentStartNs = 0u;
    bool g_parchmentWasOpen = false;

    std::atomic<int> g_cachedPtLang{-1};

    std::mutex g_inputCbMutex;
    ps2gameui::HudInputCallback g_inputCb = nullptr;
    void *g_inputCbUser = nullptr;
    bool g_confirmHeld = false;
    uint64_t g_lastFrameStepNs = 0u;

    // Typewriter state (host thread only)
    std::string g_twLastRaw;
    size_t g_twTotalChars = 0u;
    uint64_t g_twStartNs = 0u;

    std::mutex g_hitRectsMutex;
    std::vector<ps2gameui::HudHitRect> g_dialogHitRects;

    void resetPrewarmedTextures()
    {
        g_prewarmedTexSources.clear();
        g_staticTexPrewarmed = false;
    }

    void prewarmStaticTexturesIfReady()
    {
        if (g_staticTexPrewarmed || !ps2post::isNovaUiActive() || !g_hudDoc || !g_renderInterface)
            return;
        if (!ps2gameui::hasVirtualFile("mem://sh_menu_parchment.png"))
            return;
        ensureStaticUiSvgs();
        Rml::RenderManager *rm = g_hudDoc->GetRenderManager();
        if (!rm)
            return;
        static constexpr std::array<const char *, 48> kPrewarmPaths = {{
            "mem://sh_menu_parchment.png",
            "mem://sh_party_banner_scroll.png",
            "mem://sh_save_slot_scroll.png",
            "mem://sh_modal_scroll.png",
            "mem://sh_dialogue_scroll_1620.png",
            "mem://sh_ring_dial.png",
            "mem://sh_ring_hub.png",
            "mem://sh_ring_pointer.png",
            "mem://sh_malice_talisman.png",
            "mem://sh_gothic_panel.png",
            "mem://sh_gothic_backdrop.png",
            "mem://sh_gothic_sidebar.png",
            "mem://sh_gothic_tab_active.png",
            "mem://sh_scroll_frame.png",
            "mem://sh_panel_elegant.png",
            "mem://sh_speaker_cartouche.png",
            "mem://sh_portrait_arch.png",
            "mem://sh_portrait_arch_velvet.png",
            "mem://sh_uf_tip_l.png",
            "mem://sh_uf_line.png",
            "mem://sh_uf_center.png",
            "mem://sh_uf_tip_r.png",
            "mem://sh_gauge_empty.png",
            "mem://sh_gauge_hp.png",
            "mem://sh_gauge_mp.png",
            "mem://sh_gauge_sp.png",
            "mem://sh_bar_cap_left.png",
            "mem://sh_bar_mid_clean.png",
            "mem://sh_bar_cap_right.png",
            "mem://sh_bar_divider.png",
            "mem://sh_btl_cmd_plate.png",
            "mem://sh_btl_enemy_banner.png",
            "mem://sh_slash_fill.png",
            "mem://sh_slash_track.png",
            "mem://sh_cursor_gold.png",
            "mem://sh_keywait_gold.png",
            "mem://sh_pager_prev.png",
            "mem://sh_pager_next.png",
            "mem://sh_prompt_bezel.png",
            "mem://sh_prompt_pill.png",
            "mem://sh_status_seal.png",
            "mem://sh_field_mark.png",
            "mem://sh_title_flourish.png",
            "mem://sh_wash_grain.png",
            "mem://sh_winframe_hd.png",
            "mem://sh_portrait_mask.png",
            kTriRightPath,
            kTriDownPath,
        }};
        g_prewarmedTexSources.clear();
        g_prewarmedTexSources.reserve(kPrewarmPaths.size());
        for (const char *path : kPrewarmPaths)
        {
            if (!ps2gameui::hasVirtualFile(path))
                continue;
            auto src = std::make_unique<Rml::TextureSource>(path, "");
            if (Rml::Texture t = src->GetTexture(*rm))
                (void)t.GetDimensions();
            g_prewarmedTexSources.push_back(std::move(src));
        }
        g_renderInterface->syncPlatformTextures();
        g_staticTexPrewarmed = true;
    }

    void resetCachedSignatures()
    {
        g_lastRootSig = 0u;
        g_lastViewportSig = 0u;
        g_lastStandaloneSig = 0u;
        g_lastDialogStageSig = 0u;
        g_lastDialogWrapSig = 0u;
        g_dialogOpenAnimNs = 0u;
        g_dialogOpenAnimSettled = false;
        g_lastDialogPortraitSig = 0u;
        g_lastDialogHeadSig = 0u;
        g_lastDialogTextSig = 0u;
        g_lastDialogChoicesSig = 0u;
        g_lastDialogKeyWaitSig = 0u;
        g_dialogFooterVisible = false;
        g_lastMenuStageSig = 0u;
        g_lastMenuCanvasSig = 0u;
        g_lastMenuTitleSig = 0u;
        g_lastMenuPartySig = 0u;
        g_lastMenuItemsSig = 0u;
        g_lastMenuCursor = -1;
        g_menuOpenAnimNs = 0u;
        g_lastMenuOpenSeqAnim = 0u;
        g_menuOpenAnimSettled = false;
        g_daggerCurY = -1.0f;
        g_daggerTargetY = -1.0f;
        g_daggerLastStepNs = 0u;
        g_daggerNudgeStartNs = 0u;
        g_lastMenuPagerSig = 0u;
        g_lastMenuEconomySig = 0u;
        g_lastMenuNoteSig = 0u;
        g_lastMenuContentOpacity = -1.0f;
        g_lastBattleStageSig = 0u;
        g_lastBtlScaleSig = 0u;
        g_lastBtlBannerSig = 0u;
        g_lastBtlCmdSig = 0u;
        g_btlCmdCursor = -1;
        g_btlDaggerCurY = -1.0f;
        g_btlDaggerTargetY = -1.0f;
        g_btlDaggerLastStepNs = 0u;
        g_btlDaggerNudgeStartNs = 0u;
        g_btlCmdOpenAnimNs = 0u;
        g_btlBannerOpenAnimNs = 0u;
        g_btlPrevRingHit = false;
        g_btlPrevRingMiss = false;
        g_btlCalloutStartNs = 0u;
        g_btlCalloutKind = 0;
        g_lastBtlRingSig = 0u;
        g_lastBtlActiveSig = 0u;
        g_lastBtlFooterSig = 0u;
        g_lastBtlHintSig = 0u;
        g_lastBtlSubSig = 0u;
        g_lastBtlSearchSig = 0u;
        g_lastBtlEndSig = 0u;
        g_lastFieldSig = 0u;
        g_lastFieldScaleSig = 0u;
        g_lastFieldPromptScaleSig = 0u;
        g_lastTitleSig = 0u;
        g_lastGenericWinSig = 0u;
        g_lastGwinCanvasSig = 0u;
        g_lastGwinSbSig = 0u;
        g_lastGwinActiveSub = ps2gameui::SubmenuKind::None;
        g_subOpenAnimNs = 0u;
        g_subOpenAnimSettled = false;
        g_lastParchmentOpenSeq = 0u;
        g_parchmentStartNs = 0u;
        g_parchmentWasOpen = false;
    }

    bool snapshotsEqual(const ps2gameui::HudSnapshot &a, const ps2gameui::HudSnapshot &b)
    {
        auto portraitEq = [](const ps2gameui::DialogPortraitHud &pa, const ps2gameui::DialogPortraitHud &pb) {
            return pa.visible == pb.visible && pa.portraitId == pb.portraitId && pa.virtualPath == pb.virtualPath &&
                   pa.width == pb.width && pa.height == pb.height && pa.rightSide == pb.rightSide;
        };
        auto itemsEq = [](const std::vector<ps2gameui::CommandMenuItemHud> &ia,
                          const std::vector<ps2gameui::CommandMenuItemHud> &ib) {
            if (ia.size() != ib.size())
                return false;
            for (size_t i = 0; i < ia.size(); ++i)
            {
                if (ia[i].label != ib[i].label || ia[i].note != ib[i].note ||
                    ia[i].selected != ib[i].selected || ia[i].enabled != ib[i].enabled)
                    return false;
            }
            return true;
        };
        if (a.visible != b.visible || a.inBattle != b.inBattle || a.dialogActive != b.dialogActive ||
            a.keyWaitActive != b.keyWaitActive || a.keyWaitActionType != b.keyWaitActionType ||
            a.dialogIsInfo != b.dialogIsInfo || a.selectedChoiceIndex != b.selectedChoiceIndex ||
            !portraitEq(a.dialogPortrait, b.dialogPortrait) ||
            a.hasButtonMap != b.hasButtonMap || a.buttonMap != b.buttonMap ||
            a.modeBadge != b.modeBadge || a.speaker != b.speaker || a.speakerDanger != b.speakerDanger ||
            a.dialogText != b.dialogText || a.focusHint != b.focusHint ||
            std::fabs(a.holdProgress - b.holdProgress) > 0.005f ||
            a.party.size() != b.party.size() || a.prompts.size() != b.prompts.size() ||
            a.dialogChoices.size() != b.dialogChoices.size() ||
            a.commandMenuActive != b.commandMenuActive || a.commandMenuOpenSeq != b.commandMenuOpenSeq ||
            std::fabs(a.commandMenuTearProgress - b.commandMenuTearProgress) > 0.002f ||
            a.commandMenuTitle != b.commandMenuTitle || a.commandMenuPage != b.commandMenuPage ||
            a.commandMenuTotalPages != b.commandMenuTotalPages || a.commandMenuCursor != b.commandMenuCursor ||
            a.commandMenuNote != b.commandMenuNote || a.money != b.money || a.playTimeText != b.playTimeText ||
            !itemsEq(a.commandMenuItems, b.commandMenuItems) ||
            a.battleMenuOpen != b.battleMenuOpen || a.battleMenuDimmed != b.battleMenuDimmed ||
            a.battleSubmenuOpen != b.battleSubmenuOpen || !itemsEq(a.battleCommands, b.battleCommands) ||
            a.battleSubmenuCursor != b.battleSubmenuCursor || !itemsEq(a.battleSubmenuItems, b.battleSubmenuItems) ||
            a.battleSearchText != b.battleSearchText ||
            a.battleBanner != b.battleBanner || a.battleHint != b.battleHint ||
            a.battleEnd.active != b.battleEnd.active || a.battleEnd.expGained != b.battleEnd.expGained ||
            a.battleEnd.cashGained != b.battleEnd.cashGained || a.battleEnd.totalCash != b.battleEnd.totalCash ||
            a.battleEnd.soulElement != b.battleEnd.soulElement || a.battleEnd.soulPts != b.battleEnd.soulPts ||
            a.battleEnd.drops != b.battleEnd.drops || a.battleEnd.members.size() != b.battleEnd.members.size() ||
            a.field.maliceVisible != b.field.maliceVisible || a.field.maliceR != b.field.maliceR ||
            a.field.maliceG != b.field.maliceG || a.field.maliceB != b.field.maliceB ||
            a.field.maliceA != b.field.maliceA ||
            a.field.alarmVisible != b.field.alarmVisible || a.field.alarmPhase != b.field.alarmPhase ||
            std::fabs(a.field.alarmAlpha - b.field.alarmAlpha) > 0.02f ||
            a.field.markVisible != b.field.markVisible ||
            std::fabs(a.field.markX - b.field.markX) > 0.5f || std::fabs(a.field.markY - b.field.markY) > 0.5f ||
            a.field.markState != b.field.markState ||
            a.field.timerVisible != b.field.timerVisible || a.field.timerSec != b.field.timerSec ||
            a.field.timerText != b.field.timerText ||
            a.title.active != b.title.active || a.title.pressStart != b.title.pressStart ||
            a.title.menuOpen != b.title.menuOpen || a.title.cursor != b.title.cursor ||
            a.title.hasSave != b.title.hasSave ||
            a.submenuHeader != b.submenuHeader || a.genericWindows.size() != b.genericWindows.size() ||
            a.activeSubmenu != b.activeSubmenu ||
            (a.activeSubmenu != ps2gameui::SubmenuKind::None &&
             ps2gameui::submenus::hashCustomSubmenu(a, ps2input::PromptDevice::Xbox, false) !=
                 ps2gameui::submenus::hashCustomSubmenu(b, ps2input::PromptDevice::Xbox, false)) ||
            a.judgmentRing.active != b.judgmentRing.active ||
            a.judgmentRing.rotating != b.judgmentRing.rotating ||
            shouldShowJudgmentRing(a) != shouldShowJudgmentRing(b) ||
            std::fabs(a.judgmentRing.pointerDeg - b.judgmentRing.pointerDeg) > 0.05f ||
            std::fabs(a.judgmentRing.sweepTrailDeg - b.judgmentRing.sweepTrailDeg) > 0.1f ||
            a.judgmentRing.lap != b.judgmentRing.lap ||
            a.judgmentRing.hitFlash != b.judgmentRing.hitFlash ||
            a.judgmentRing.missFlash != b.judgmentRing.missFlash ||
            a.judgmentRing.zones.size() != b.judgmentRing.zones.size())
        {
            return false;
        }
        for (size_t i = 0; i < a.dialogChoices.size(); ++i)
        {
            const auto &ca = a.dialogChoices[i];
            const auto &cb = b.dialogChoices[i];
            if (ca.label != cb.label || ca.selected != cb.selected || ca.enabled != cb.enabled)
                return false;
        }
        for (size_t i = 0; i < a.party.size(); ++i)
        {
            const auto &pa = a.party[i];
            const auto &pb = b.party[i];
            if (pa.active != pb.active || pa.isActiveActor != pb.isActiveActor || pa.name != pb.name ||
                pa.subtitle != pb.subtitle ||
                pa.level != pb.level || pa.hp != pb.hp || pa.maxHp != pb.maxHp ||
                pa.mp != pb.mp || pa.maxMp != pb.maxMp || pa.sp != pb.sp || pa.maxSp != pb.maxSp ||
                pa.statusMask != pb.statusMask || !portraitEq(pa.portrait, pb.portrait))
            {
                return false;
            }
        }
        for (size_t i = 0; i < a.prompts.size(); ++i)
        {
            if (a.prompts[i].actionType != b.prompts[i].actionType ||
                a.prompts[i].actionLabel != b.prompts[i].actionLabel)
            {
                return false;
            }
        }
        for (size_t i = 0; i < a.judgmentRing.zones.size(); ++i)
        {
            const auto &za = a.judgmentRing.zones[i];
            const auto &zb = b.judgmentRing.zones[i];
            if (za.isStrike != zb.isStrike || std::fabs(za.startDeg - zb.startDeg) > 0.05f ||
                std::fabs(za.sweepDeg - zb.sweepDeg) > 0.05f)
            {
                return false;
            }
        }
        for (size_t i = 0; i < a.battleEnd.members.size(); ++i)
        {
            const auto &ma = a.battleEnd.members[i];
            const auto &mb = b.battleEnd.members[i];
            if (ma.active != mb.active || ma.name != mb.name || ma.level != mb.level ||
                ma.levelUp != mb.levelUp || ma.expCur != mb.expCur || ma.expMax != mb.expMax ||
                ma.expTotal != mb.expTotal || ma.expNext != mb.expNext)
                return false;
        }
        for (size_t i = 0; i < a.genericWindows.size(); ++i)
        {
            const auto &wa = a.genericWindows[i];
            const auto &wb = b.genericWindows[i];
            if (wa.winAddr != wb.winAddr || wa.type != wb.type || wa.active != wb.active ||
                wa.hasCursor != wb.hasCursor || wa.cursorIdx != wb.cursorIdx ||
                std::fabs(wa.x - wb.x) > 0.5f || std::fabs(wa.y - wb.y) > 0.5f ||
                std::fabs(wa.w - wb.w) > 0.5f || std::fabs(wa.h - wb.h) > 0.5f ||
                std::fabs(wa.scrollX - wb.scrollX) > 0.5f || std::fabs(wa.scrollY - wb.scrollY) > 0.5f ||
                wa.items.size() != wb.items.size())
                return false;
            for (size_t j = 0; j < wa.items.size(); ++j)
            {
                const auto &ia = wa.items[j];
                const auto &ib = wb.items[j];
                if (ia.text != ib.text || ia.selected != ib.selected || ia.disabled != ib.disabled ||
                    ia.selectable != ib.selectable || ia.rgba != ib.rgba ||
                    std::fabs(ia.x - ib.x) > 0.5f || std::fabs(ia.y - ib.y) > 0.5f)
                    return false;
            }
        }
        return true;
    }

    bool resolveMenuPtLanguage()
    {
        const std::string pref = ps2cfg::getString("ui.language", "auto");
        if (pref == "pt")
            return true;
        if (pref == "en")
            return false;
        int n = 0;
        SDL_Locale **locs = SDL_GetPreferredLocales(&n);
        bool pt = false;
        if (locs)
        {
            for (int i = 0; i < n; ++i)
            {
                if (locs[i] && locs[i]->language && std::strncmp(locs[i]->language, "pt", 2) == 0)
                {
                    pt = true;
                    break;
                }
            }
            SDL_free(locs);
        }
        return pt;
    }

    size_t computeTypewriterLimit(const std::string &rawDialog,
                                  ps2input::PromptDevice promptDev,
                                  const uint8_t *btnMap,
                                  bool allowProgressiveReveal)
    {
        if (rawDialog.empty())
        {
            g_twLastRaw.clear();
            g_twTotalChars = 0u;
            g_twStartNs = 0u;
            return std::string::npos;
        }
        if (rawDialog != g_twLastRaw)
        {
            g_twLastRaw = rawDialog;
            g_twTotalChars = ps2gameui::formatShTextToRml(rawDialog, promptDev, btnMap).visibleUnits;
            g_twStartNs = SDL_GetTicksNS();
        }
        if (!allowProgressiveReveal)
            return std::string::npos;

        const auto spd = static_cast<ps2post::UiTextSpeed>(ps2post::uiTextSpeed.load(std::memory_order_relaxed));
        if (spd == ps2post::UiTextSpeed::Instant)
            return std::string::npos;
        const double cps = (spd == ps2post::UiTextSpeed::Slow)   ? 38.0
                         : (spd == ps2post::UiTextSpeed::Fast)   ? 180.0
                                                                 : 85.0;
        const uint64_t nowNs = SDL_GetTicksNS();
        const double elapsedSec = (nowNs >= g_twStartNs) ? (static_cast<double>(nowNs - g_twStartNs) / 1e9) : 0.0;
        const size_t chars = static_cast<size_t>(elapsedSec * cps) + 1u;
        return (chars >= g_twTotalChars) ? std::string::npos : chars;
    }

    std::string toUpperUtf8(std::string_view s)
    {
        std::string out;
        out.reserve(s.size());
        for (size_t i = 0; i < s.size();)
        {
            const unsigned char c = static_cast<unsigned char>(s[i]);
            if (c < 0x80u)
            {
                out.push_back(static_cast<char>(std::toupper(c)));
                ++i;
            }
            else if (c == 0xC3u && i + 1u < s.size())
            {
                const unsigned char c2 = static_cast<unsigned char>(s[i + 1u]);
                if (c2 >= 0xA0u && c2 <= 0xBEu && c2 != 0xB7u)
                {
                    out.push_back(static_cast<char>(0xC3u));
                    out.push_back(static_cast<char>(c2 - 0x20u));
                }
                else
                {
                    out.push_back(static_cast<char>(c));
                    out.push_back(static_cast<char>(c2));
                }
                i += 2u;
            }
            else
            {
                out.push_back(static_cast<char>(c));
                ++i;
            }
        }
        return out;
    }

    std::string formatMoney(int64_t amount, bool pt)
    {
        if (amount < 0)
            return "---";
        const std::string raw = std::to_string(amount);
        std::string out;
        out.reserve(raw.size() + 4u);
        const char sep = pt ? '.' : ',';
        for (size_t i = 0; i < raw.size(); ++i)
        {
            if (i > 0u && ((raw.size() - i) % 3u) == 0u)
                out.push_back(sep);
            out.push_back(raw[i]);
        }
        return out;
    }

    void updateHudDomIfNeeded(const ps2gameui::HudSnapshot &snap,
                              ps2input::PromptDevice promptDev,
                              int scalePct,
                              bool highContrast,
                              bool subtitleBg,
                              bool colorblind,
                              bool pt,
                              bool progressiveReveal,
                              float vpX_dp,
                              float vpY_dp,
                              float vpW_dp,
                              float vpH_dp,
                              float parchmentProgress)
    {
        if (!g_hudDoc)
            return;

        ensureStaticUiSvgs();

        Rml::Element *vp = g_hudDoc->GetElementById("hud-viewport");
        Rml::Element *dialogStage = g_hudDoc->GetElementById("dialog-stage");
        Rml::Element *dialogWrap = g_hudDoc->GetElementById("dialog-wrap");
        Rml::Element *dialogPortraitBox = g_hudDoc->GetElementById("dialog-portrait-box");
        Rml::Element *dialogBand = g_hudDoc->GetElementById("dialog-band");
        Rml::Element *dialogHead = g_hudDoc->GetElementById("dialog-head");
        Rml::Element *dialogText = g_hudDoc->GetElementById("dialog-text");
        Rml::Element *dialogChoices = g_hudDoc->GetElementById("dialog-choices");
        Rml::Element *dialogFooter = g_hudDoc->GetElementById("dialog-footer");
        Rml::Element *dialogKeyWait = g_hudDoc->GetElementById("dialog-keywait");
        Rml::Element *menuStage = g_hudDoc->GetElementById("menu-stage");
        Rml::Element *menuCanvas = g_hudDoc->GetElementById("menu-canvas");
        Rml::Element *menuVignette = g_hudDoc->GetElementById("menu-vignette");
        Rml::Element *menuParchmentWrap = g_hudDoc->GetElementById("menu-parchment-wrap");
        Rml::Element *menuTitle = g_hudDoc->GetElementById("menu-title");
        Rml::Element *menuParty = g_hudDoc->GetElementById("menu-party");
        Rml::Element *menuParchmentContent = g_hudDoc->GetElementById("menu-parchment-content");
        Rml::Element *menuDagger = g_hudDoc->GetElementById("menu-dagger");
        Rml::Element *menuItems = g_hudDoc->GetElementById("menu-items");
        Rml::Element *menuPager = g_hudDoc->GetElementById("menu-pager");
        Rml::Element *menuBottomBar = g_hudDoc->GetElementById("menu-bottom-bar");
        Rml::Element *menuFooterCash = g_hudDoc->GetElementById("menu-footer-cash");
        Rml::Element *menuFooterTime = g_hudDoc->GetElementById("menu-footer-time");
        Rml::Element *menuFooterNote = g_hudDoc->GetElementById("menu-footer-note");
        Rml::Element *battleStage = g_hudDoc->GetElementById("battle-stage");
        Rml::Element *btlBottomScrim = g_hudDoc->GetElementById("btl-bottom-scrim");
        Rml::Element *btlBanner = g_hudDoc->GetElementById("btl-banner");
        Rml::Element *btlCmdBox = g_hudDoc->GetElementById("btl-cmd-box");
        Rml::Element *btlRingWrap = g_hudDoc->GetElementById("btl-ring-wrap");
        Rml::Element *btlRingCallout = g_hudDoc->GetElementById("btl-ring-callout");
        Rml::Element *btlActiveBars = g_hudDoc->GetElementById("btl-active-bars");
        Rml::Element *btlFooterParty = g_hudDoc->GetElementById("btl-footer-party");
        Rml::Element *btlHintBar = g_hudDoc->GetElementById("btl-hint-bar");
        Rml::Element *btlSubBox = g_hudDoc->GetElementById("btl-sub-box");
        Rml::Element *btlSearchBox = g_hudDoc->GetElementById("btl-search-box");
        Rml::Element *btlEndStage = g_hudDoc->GetElementById("btl-end-stage");
        Rml::Element *fieldStage = g_hudDoc->GetElementById("field-stage");
        Rml::Element *fieldMalice = g_hudDoc->GetElementById("field-malice");
        Rml::Element *fieldAlarm = g_hudDoc->GetElementById("field-alarm");
        Rml::Element *fieldTimer = g_hudDoc->GetElementById("field-timer");
        Rml::Element *fieldMark = g_hudDoc->GetElementById("field-mark");
        Rml::Element *titleStage = g_hudDoc->GetElementById("title-stage");
        Rml::Element *titlePressStart = g_hudDoc->GetElementById("title-press-start");
        Rml::Element *titleMenu = g_hudDoc->GetElementById("title-menu");
        Rml::Element *genericWinStage = g_hudDoc->GetElementById("generic-windows-stage");
        Rml::Element *standalonePrompts = g_hudDoc->GetElementById("standalone-prompts");

        if (!vp || !dialogStage || !dialogWrap || !dialogPortraitBox || !dialogBand || !dialogHead || !dialogText ||
            !dialogChoices || !dialogFooter || !dialogKeyWait || !menuStage || !menuCanvas || !menuVignette ||
            !menuParchmentWrap || !menuTitle || !menuParty || !menuParchmentContent || !menuDagger || !menuItems ||
            !menuPager || !menuBottomBar || !menuFooterCash || !menuFooterTime || !menuFooterNote ||
            !battleStage || !btlBottomScrim || !btlBanner || !btlCmdBox || !btlRingWrap || !btlRingCallout ||
            !btlActiveBars || !btlFooterParty || !btlHintBar || !btlSubBox || !btlSearchBox || !btlEndStage ||
            !fieldStage || !fieldMalice || !fieldAlarm || !fieldTimer || !fieldMark ||
            !titleStage || !titlePressStart || !titleMenu || !genericWinStage || !standalonePrompts)
        {
            return;
        }

        ps2gameui::ensureGothicAssetsReady();
        const bool is16_9 = (vpW_dp / std::max(1.0f, vpH_dp)) >= 1.55f;
        const bool ptrMode = ps2gameui::isPointerInputMode();

        // 1. Viewport geometry & class state (.ar-16-9 vs .ar-4-3, hc, subbg, cb, input-mouse)
        uint64_t rootSig = hashCombine(1u, is16_9 ? 16u : 4u);
        rootSig = hashCombine(rootSig, highContrast ? 1u : 0u);
        rootSig = hashCombine(rootSig, subtitleBg ? 2u : 0u);
        rootSig = hashCombine(rootSig, colorblind ? 4u : 0u);
        rootSig = hashCombine(rootSig, ptrMode ? 8u : 0u);
        if (rootSig != g_lastRootSig)
        {
            g_lastRootSig = rootSig;
            std::string cls = is16_9 ? "ar-16-9" : "ar-4-3";
            if (highContrast)
                cls += " hc";
            if (subtitleBg)
                cls += " subbg";
            if (colorblind)
                cls += " cb";
            if (ptrMode)
                cls += " input-mouse";
            vp->SetAttribute("class", cls);
        }

        const int vpXInt = static_cast<int>(std::lround(vpX_dp));
        const int vpYInt = static_cast<int>(std::lround(vpY_dp));
        const int vpWInt = static_cast<int>(std::lround(vpW_dp));
        const int vpHInt = static_cast<int>(std::lround(vpH_dp));
        const float baseFontDp =
            std::clamp((vpW_dp * (is16_9 ? 0.0185f : 0.0245f)) * (static_cast<float>(scalePct) * 0.01f), 9.0f, 52.0f);
        const int baseFontDeci = static_cast<int>(std::lround(baseFontDp * 10.0f));
        uint64_t vpSig = hashCombine(1u, static_cast<uint64_t>(vpXInt));
        vpSig = hashCombine(vpSig, static_cast<uint64_t>(vpYInt));
        vpSig = hashCombine(vpSig, static_cast<uint64_t>(vpWInt));
        vpSig = hashCombine(vpSig, static_cast<uint64_t>(vpHInt));
        vpSig = hashCombine(vpSig, static_cast<uint64_t>(baseFontDeci));
        if (vpSig != g_lastViewportSig)
        {
            g_lastViewportSig = vpSig;
            char vpStyle[160];
            std::snprintf(vpStyle, sizeof(vpStyle),
                          "left: %.1fdp; top: %.1fdp; width: %.1fdp; height: %.1fdp; font-size: %.1fdp;",
                          vpX_dp, vpY_dp, vpW_dp, vpH_dp, baseFontDp);
            vp->SetAttribute("style", vpStyle);
        }

        const uint8_t *btnMap = snap.hasButtonMap ? snap.buttonMap.data() : nullptr;
        const bool showDialog = snap.dialogActive || !snap.dialogText.empty() || !snap.dialogChoices.empty() ||
                                snap.dialogPortrait.visible;
        const bool showMenu = snap.commandMenuActive;
        const bool showBattle = snap.inBattle && !showMenu;

        // 2. DIALOGO STAGE (Gótico 1913 - 1920x1080 1:1)
        if (!showDialog)
        {
            if (g_lastDialogStageSig != 1u)
            {
                g_lastDialogStageSig = 1u;
                g_lastDialogWrapSig = 0u;
                g_dialogOpenAnimNs = 0u;
                g_dialogOpenAnimSettled = false;
                g_lastDialogPortraitSig = 0u;
                g_lastDialogHeadSig = 0u;
                g_lastDialogTextSig = 0u;
                g_lastDialogChoicesSig = 0u;
                g_lastDialogKeyWaitSig = 0u;
                dialogStage->SetAttribute("class", "hidden");
                dialogPortraitBox->SetAttribute("class", "hidden");
                dialogPortraitBox->SetInnerRML("");
                dialogHead->SetAttribute("class", "hidden");
                dialogHead->SetInnerRML("");
                dialogText->SetInnerRML("");
                dialogChoices->SetAttribute("class", "hidden");
                dialogChoices->SetInnerRML("");
                if (g_dialogFooterVisible)
                {
                    g_dialogFooterVisible = false;
                    dialogFooter->SetAttribute("class", "hidden");
                }
            }
        }
        else
        {
            const uint64_t nowNs = SDL_GetTicksNS();
            if (g_dialogOpenAnimNs == 0u)
            {
                g_dialogOpenAnimNs = nowNs;
                g_dialogOpenAnimSettled = false;
            }
            const float dlgScale = (is16_9
                                        ? std::min(vpW_dp / 1920.0f, vpH_dp / 1080.0f)
                                        : std::min(vpW_dp / 1720.0f, vpH_dp / 1080.0f)) *
                                   std::clamp(static_cast<float>(scalePct) * 0.01f, 0.85f, 1.15f);
            const float dwW = 1620.0f * dlgScale;
            const float dwL = (vpW_dp - dwW) * 0.5f;
            const float dwBaseBottom = 32.0f * dlgScale;
            const float dwFontDp = 10.0f * dlgScale;

            float animT = 1.0f;
            if (!g_testForceSettled && !g_dialogOpenAnimSettled)
            {
                const double elapsedMs = static_cast<double>(nowNs - g_dialogOpenAnimNs) / 1e6;
                if (elapsedMs >= 240.0)
                {
                    g_dialogOpenAnimSettled = true;
                }
                else
                {
                    const double u = std::clamp(elapsedMs / 240.0, 0.0, 1.0);
                    const double inv = 1.0 - u;
                    animT = static_cast<float>(1.0 - inv * inv * inv);
                }
            }
            else
            {
                g_dialogOpenAnimSettled = true;
            }
            const float dwBottom = dwBaseBottom - 26.0f * dlgScale * (1.0f - animT);
            uint64_t dwSig = hashCombine(1u, static_cast<uint64_t>(std::lround(dwW * 10.0f)));
            dwSig = hashCombine(dwSig, static_cast<uint64_t>(std::lround(dwL * 10.0f)));
            dwSig = hashCombine(dwSig, static_cast<uint64_t>(std::lround(dwBottom * 10.0f)));
            dwSig = hashCombine(dwSig, static_cast<uint64_t>(std::lround(animT * 100.0f)));
            if (dwSig != g_lastDialogWrapSig)
            {
                g_lastDialogWrapSig = dwSig;
                char dwStyle[180];
                std::snprintf(dwStyle, sizeof(dwStyle),
                              "left: %.2fdp; bottom: %.2fdp; width: %.2fdp; font-size: %.3fdp;",
                              dwL, dwBottom, dwW, dwFontDp);
                dialogWrap->SetAttribute("style", dwStyle);
            }

            const bool hasPortrait = snap.dialogPortrait.visible && !snap.dialogPortrait.virtualPath.empty() &&
                                     snap.dialogPortrait.width > 0 && snap.dialogPortrait.height > 0;
            const bool hasChoices = !snap.dialogChoices.empty();
            uint64_t stageSig = hashCombine(2u, snap.dialogIsInfo ? 1u : 0u);
            stageSig = hashCombine(stageSig, hasPortrait ? 2u : 0u);
            stageSig = hashCombine(stageSig, snap.dialogPortrait.rightSide ? 4u : 0u);
            stageSig = hashCombine(stageSig, hasChoices ? 8u : 0u);
            if (stageSig != g_lastDialogStageSig)
            {
                g_lastDialogStageSig = stageSig;
                dialogStage->SetAttribute("class", "");
                std::string bandCls = snap.dialogIsInfo ? "info-box"
                                    : !hasPortrait      ? "band-p-none"
                                    : snap.dialogPortrait.rightSide ? "band-p-right"
                                                                    : "band-p-left";
                if (hasChoices)
                    bandCls += " with-choices";
                dialogBand->SetAttribute("class", bandCls);
            }

            // Gothic Arch portrait overlapping bottom-left/right edge of scroll band
            uint64_t portraitSig = hashCombine(1u, hasPortrait ? 1u : 0u);
            if (hasPortrait)
            {
                portraitSig = hashCombine(portraitSig, snap.dialogPortrait.portraitId);
                portraitSig = hashString(portraitSig, snap.dialogPortrait.virtualPath);
                portraitSig = hashCombine(portraitSig, snap.dialogPortrait.rightSide ? 1u : 0u);
            }
            if (portraitSig != g_lastDialogPortraitSig)
            {
                g_lastDialogPortraitSig = portraitSig;
                if (hasPortrait)
                {
                    dialogPortraitBox->SetAttribute("class", snap.dialogPortrait.rightSide ? "pos-right" : "pos-left");
                    std::string pRml = "<shcanvas id=\"dialog-portrait-canvas\" kind=\"portrait\" src=\"";
                    appendXmlEscaped(pRml, snap.dialogPortrait.virtualPath);
                    pRml += "\"></shcanvas>";
                    dialogPortraitBox->SetInnerRML(pRml);
                }
                else
                {
                    dialogPortraitBox->SetAttribute("class", "hidden");
                    dialogPortraitBox->SetInnerRML("");
                }
            }

            // Speaker name (bare #36F0D8 cyan or #E10000 crimson, zero pill container)
            const bool isDangerSpeaker = snap.speakerDanger ||
                                         snap.speaker.find("%p1") != std::string::npos ||
                                         snap.speaker == "???" || snap.speaker == "? ? ?";
            uint64_t headSig = hashString(1u, snap.speaker);
            headSig = hashCombine(headSig, isDangerSpeaker ? 1u : 0u);
            headSig = hashCombine(headSig, static_cast<uint64_t>(promptDev));
            for (uint8_t b : snap.buttonMap)
                headSig = hashCombine(headSig, b);
            if (headSig != g_lastDialogHeadSig)
            {
                g_lastDialogHeadSig = headSig;
                if (snap.speaker.empty())
                {
                    dialogHead->SetAttribute("class", "hidden");
                    dialogHead->SetInnerRML("");
                }
                else
                {
                    dialogHead->SetAttribute("class", "");
                    const ps2gameui::ShFormattedText spkFmt =
                        ps2gameui::formatShTextToRml(snap.speaker, promptDev, btnMap);
                    std::string spk = "<span id=\"speaker-name\"";
                    if (isDangerSpeaker)
                        spk += " class=\"danger\"";
                    spk += ">";
                    appendXmlEscaped(spk, spkFmt.plain.empty() ? snap.speaker : spkFmt.plain);
                    spk += "</span>";
                    dialogHead->SetInnerRML(spk);
                }
            }

            // Dialogue text (with typewriter progressive reveal)
            const size_t revealLimit = computeTypewriterLimit(snap.dialogText, promptDev, btnMap, progressiveReveal);
            uint64_t textSig = hashString(1u, snap.dialogText);
            textSig = hashCombine(textSig, static_cast<uint64_t>(promptDev));
            for (uint8_t b : snap.buttonMap)
                textSig = hashCombine(textSig, b);
            textSig = hashCombine(textSig, static_cast<uint64_t>(revealLimit));
            if (textSig != g_lastDialogTextSig)
            {
                g_lastDialogTextSig = textSig;
                const ps2gameui::ShFormattedText fmt =
                    ps2gameui::formatShTextToRml(snap.dialogText, promptDev, btnMap, revealLimit);
                dialogText->SetInnerRML(fmt.rml);
            }

            // Choices list (bare #4FFFC7 active + gold triangle SVG, zero border boxes)
            uint64_t choicesSig = hashCombine(1u, snap.dialogChoices.size());
            choicesSig = hashCombine(choicesSig, static_cast<uint64_t>(snap.selectedChoiceIndex + 100));
            choicesSig = hashCombine(choicesSig, static_cast<uint64_t>(promptDev));
            for (uint8_t b : snap.buttonMap)
                choicesSig = hashCombine(choicesSig, b);
            for (const auto &ch : snap.dialogChoices)
            {
                choicesSig = hashString(choicesSig, ch.label);
                choicesSig = hashCombine(choicesSig, ch.selected ? 1u : 0u);
                choicesSig = hashCombine(choicesSig, ch.enabled ? 2u : 0u);
            }
            if (choicesSig != g_lastDialogChoicesSig)
            {
                g_lastDialogChoicesSig = choicesSig;
                if (snap.dialogChoices.empty())
                {
                    dialogChoices->SetAttribute("class", "hidden");
                    dialogChoices->SetInnerRML("");
                }
                else
                {
                    dialogChoices->SetAttribute("class", "");
                    std::string chRml;
                    for (size_t i = 0; i < snap.dialogChoices.size(); ++i)
                    {
                        const auto &ch = snap.dialogChoices[i];
                        const bool isSel = (snap.selectedChoiceIndex >= 0)
                                               ? (static_cast<int>(i) == snap.selectedChoiceIndex)
                                               : ch.selected;
                        chRml += "<div id=\"choice-" + std::to_string(i) + "\" class=\"choice-item";
                        if (isSel)
                            chRml += " active";
                        if (!ch.enabled)
                            chRml += " disabled";
                        chRml += "\"><span class=\"choice-cursor\">";
                        if (isSel)
                        {
                            chRml += "<img class=\"tri-right-img\" src=\"";
                            chRml += triRightSrc();
                            chRml += "\"/>";
                        }
                        else
                            chRml += " ";
                        chRml += "</span><span";
                        if (isSel)
                            chRml += " class=\"uf-opt-wrap\"";
                        chRml += ">";
                        const auto lblFmt = ps2gameui::formatShTextToRml(ch.label, promptDev, btnMap);
                        chRml += lblFmt.rml;
                        if (isSel)
                            chRml += "<shcanvas class=\"uf-sel\" kind=\"underline\"></shcanvas>";
                        chRml += "</span></div>";
                    }
                    dialogChoices->SetInnerRML(chRml);
                }
            }

            // KeyWait ruby pendant + advance hint (preserves #dialog-keywait hit rect for advance click/test)
            const bool showKeyWait = snap.keyWaitActive && snap.dialogChoices.empty() &&
                                     (revealLimit == std::string::npos);
            uint64_t kwSig = hashCombine(1u, showKeyWait ? 1u : 0u);
            kwSig = hashCombine(kwSig, static_cast<uint64_t>(promptDev));
            kwSig = hashCombine(kwSig, pt ? 1u : 0u);
            for (uint8_t b : snap.buttonMap)
                kwSig = hashCombine(kwSig, b);
            if (showKeyWait && kwSig != g_lastDialogKeyWaitSig)
            {
                g_lastDialogKeyWaitSig = kwSig;
                std::string fRml = "<div id=\"dialog-hint\" class=\"dialog-hint-lbl\">";
                const std::string advIcon = ps2gameui::submenus::resolvePromptIconPath(1, promptDev, btnMap);
                if (!advIcon.empty())
                {
                    fRml += "<span class=\"dialog-hint-ico\"><img class=\"sh-btn-inline\" src=\"";
                    appendXmlEscaped(fRml, advIcon);
                    fRml += "\"/></span>";
                }
                fRml += "<span class=\"dialog-hint-txt\">";
                fRml += pt ? "AVANÇAR" : "ADVANCE";
                fRml += "</span></div><div id=\"dialog-keywait\"><img class=\"tri-down-img\" src=\"";
                fRml += triDownSrc();
                fRml += "\"/></div>";
                dialogFooter->SetInnerRML(fRml);
            }
            if (showKeyWait != g_dialogFooterVisible)
            {
                g_dialogFooterVisible = showKeyWait;
                dialogFooter->SetAttribute("class", showKeyWait ? "" : "hidden");
            }
            if (showKeyWait)
            {
                if (Rml::Element *kwEl = g_hudDoc->GetElementById("dialog-keywait"))
                {
                    const float bobDp = g_testForceSettled
                                            ? 0.0f
                                            : 2.25f * dlgScale * (1.0f + std::sin(g_renderTimeSec * 6.9813f));
                    char kwStyle[48];
                    std::snprintf(kwStyle, sizeof(kwStyle), "margin-top: %.1fdp;", bobDp);
                    kwEl->SetAttribute("style", kwStyle);
                }
            }
        }

        // 3. MENU PRINCIPAL (Gótico 1913 — 1920x1080 1:1 com animações)
        if (!showMenu)
        {
            if (g_lastMenuStageSig != 1u)
            {
                g_lastMenuStageSig = 1u;
                g_lastMenuCanvasSig = 0u;
                g_lastMenuTitleSig = 0u;
                g_lastMenuPartySig = 0u;
                g_lastMenuItemsSig = 0u;
                g_lastMenuCursor = -1;
                g_menuOpenAnimNs = 0u;
                g_lastMenuOpenSeqAnim = 0u;
                g_menuOpenAnimSettled = false;
                g_daggerCurY = -1.0f;
                g_daggerTargetY = -1.0f;
                g_lastMenuPagerSig = 0u;
                g_lastMenuEconomySig = 0u;
                g_lastMenuNoteSig = 0u;
                g_lastMenuContentOpacity = -1.0f;
                menuStage->SetAttribute("class", "hidden");
                menuParty->SetInnerRML("");
                menuItems->SetInnerRML("");
            }
        }
        else
        {
            if (g_lastMenuStageSig != 2u)
            {
                g_lastMenuStageSig = 2u;
                menuStage->SetAttribute("class", "");
                menuDagger->SetAttribute("src", triRightSrc());
            }

            const float menuScale = std::min(vpW_dp / 1920.0f, vpH_dp / 1080.0f) *
                                    std::clamp(static_cast<float>(scalePct) * 0.01f, 0.85f, 1.15f);
            const float mcW = 1920.0f * menuScale;
            const float mcH = 1080.0f * menuScale;
            const float mcL = (vpW_dp - mcW) * 0.5f;
            const float mcT = (vpH_dp - mcH) * 0.5f;
            const float mcFontDp = 10.0f * menuScale;
            uint64_t mcSig = hashCombine(1u, static_cast<uint64_t>(std::lround(mcW * 10.0f)));
            mcSig = hashCombine(mcSig, static_cast<uint64_t>(std::lround(mcH * 10.0f)));
            mcSig = hashCombine(mcSig, static_cast<uint64_t>(std::lround(mcL * 10.0f)));
            mcSig = hashCombine(mcSig, static_cast<uint64_t>(std::lround(mcT * 10.0f)));
            if (mcSig != g_lastMenuCanvasSig)
            {
                g_lastMenuCanvasSig = mcSig;
                char mcStyle[160];
                std::snprintf(mcStyle, sizeof(mcStyle),
                              "left: %.2fdp; top: %.2fdp; width: %.2fdp; height: %.2fdp; font-size: %.3fdp;",
                              mcL, mcT, mcW, mcH, mcFontDp);
                menuCanvas->SetAttribute("style", mcStyle);
            }

            const uint64_t nowNs = SDL_GetTicksNS();
            if (g_menuOpenAnimNs == 0u || snap.commandMenuOpenSeq != g_lastMenuOpenSeqAnim)
            {
                g_lastMenuOpenSeqAnim = snap.commandMenuOpenSeq;
                g_menuOpenAnimNs = nowNs;
                g_menuOpenAnimSettled = false;
                g_daggerCurY = -1.0f;
            }
            const double openElapsedMs = g_testForceSettled ? 1000.0 : (static_cast<double>(nowNs - g_menuOpenAnimNs) / 1e6);

            const std::string titleTxt = "Menu";
            uint64_t titleSig = hashString(1u, titleTxt);
            if (titleSig != g_lastMenuTitleSig)
            {
                g_lastMenuTitleSig = titleSig;
                menuTitle->SetInnerRML(titleTxt);
            }

            uint64_t mPartySig = hashCombine(1u, snap.party.size());
            for (const auto &m : snap.party)
            {
                mPartySig = hashCombine(mPartySig, m.active ? 1u : 0u);
                mPartySig = hashCombine(mPartySig, m.isActiveActor ? 1u : 0u);
                mPartySig = hashString(mPartySig, m.name);
                mPartySig = hashString(mPartySig, m.subtitle);
                mPartySig = hashCombine(mPartySig, static_cast<uint64_t>(m.level));
                mPartySig = hashCombine(mPartySig, static_cast<uint64_t>(m.hp));
                mPartySig = hashCombine(mPartySig, static_cast<uint64_t>(m.maxHp));
                mPartySig = hashCombine(mPartySig, static_cast<uint64_t>(m.mp));
                mPartySig = hashCombine(mPartySig, static_cast<uint64_t>(m.maxMp));
                mPartySig = hashCombine(mPartySig, static_cast<uint64_t>(m.sp));
                mPartySig = hashCombine(mPartySig, static_cast<uint64_t>(m.maxSp));
                mPartySig = hashString(mPartySig, m.portrait.virtualPath);
                mPartySig = hashCombine(mPartySig, m.portrait.visible ? 1u : 0u);
            }
            const bool partyRebuilt = (mPartySig != g_lastMenuPartySig);
            if (partyRebuilt)
            {
                g_lastMenuPartySig = mPartySig;
                if (!g_testForceSettled && openElapsedMs < 440.0)
                    g_menuOpenAnimSettled = false;

                auto resolveHdPortrait = [](uint32_t portraitId, const std::string &charName, const std::string &fallbackPath) -> std::string {
                    static constexpr const char *kById[6] = {"yuri", "alice", "zhuzhen", "margarete", "keith", "halley"};
                    if (portraitId < 6u)
                    {
                        const std::string hdById = std::string("mem://hd_portrait_") + kById[portraitId] + ".png";
                        if (ps2gameui::hasVirtualFile(hdById))
                            return hdById;
                    }
                    std::string low;
                    for (char c : charName)
                    {
                        if (c == ' ' || c == '\t')
                            break;
                        low.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
                    }
                    if (!low.empty())
                    {
                        const std::string hdPath = "mem://hd_portrait_" + low + ".png";
                        if (ps2gameui::hasVirtualFile(hdPath))
                            return hdPath;
                    }
                    return fallbackPath;
                };

                std::string pRml;
                int slot = 0;
                for (const auto &m : snap.party)
                {
                    if (!m.active || slot >= 3)
                        continue;
                    const float hpPct = (m.maxHp > 0) ? std::clamp(100.0f * m.hp / m.maxHp, 0.0f, 100.0f) : 0.0f;
                    const float mpPct = (m.maxMp > 0) ? std::clamp(100.0f * m.mp / m.maxMp, 0.0f, 100.0f) : 0.0f;
                    const float spPct = (m.maxSp > 0) ? std::clamp(100.0f * m.sp / m.maxSp, 0.0f, 100.0f) : 0.0f;
                    const std::string portraitPath = resolveHdPortrait(m.portrait.portraitId, m.name, m.portrait.virtualPath);
                    pRml += "<div id=\"menu-party-slot-" + std::to_string(slot) + "\" class=\"menu-party-card menu-slot-" +
                            std::to_string(slot) + (m.isActiveActor ? " char-pick-selected" : "") + "\">";
                    pRml += "<div class=\"menu-portrait-holder\">";
                    if (!portraitPath.empty())
                    {
                        pRml += "<shcanvas class=\"menu-portrait-canvas\" kind=\"portrait\" src=\"";
                        appendXmlEscaped(pRml, portraitPath);
                        pRml += "\"></shcanvas>";
                    }
                    pRml += "</div>";
                    pRml += "<div class=\"menu-char-name\">";
                    appendXmlEscaped(pRml, toUpperUtf8(m.name.empty() ? "---" : m.name));
                    pRml += "</div>";
                    pRml += "<div class=\"menu-char-role\">";
                    appendXmlEscaped(pRml, m.subtitle);
                    pRml += "</div>";
                    pRml += "<div class=\"menu-char-lv\">LV. " + std::to_string(std::max(0, m.level)) + "</div>";
                    pRml += "<div class=\"menu-gauges-col\">";
                    auto addGauge = [&](const char *lbl, int rowIdx, float pct, int cur, int mx) {
                        char pctBuf[24];
                        std::snprintf(pctBuf, sizeof(pctBuf), "%.1f", pct);
                        pRml += "<div class=\"menu-gauge-row\"><span class=\"menu-gauge-lbl\">";
                        pRml += lbl;
                        pRml += "</span><shcanvas class=\"menu-gauge-bar\" kind=\"slash-bars\" row=\"";
                        pRml += std::to_string(rowIdx);
                        pRml += "\" pct=\"";
                        pRml += pctBuf;
                        pRml += "\"></shcanvas><span class=\"menu-gauge-val\">";
                        pRml += std::to_string(cur) + " / " + std::to_string(mx) + "</span></div>";
                    };
                    addGauge("HP", 0, hpPct, m.hp, m.maxHp);
                    addGauge("MP", 1, mpPct, m.mp, m.maxMp);
                    addGauge("SP", 2, spPct, m.sp, m.maxSp);
                    pRml += "</div></div>";
                    ++slot;
                }
                menuParty->SetInnerRML(pRml);
            }

            // Menu items inside parchment (separate structural sig from cursor so SetInnerRML never kills animations)
            uint64_t itemsStructSig = hashCombine(1u, snap.commandMenuItems.size());
            for (const auto &it : snap.commandMenuItems)
            {
                itemsStructSig = hashString(itemsStructSig, it.label);
                itemsStructSig = hashCombine(itemsStructSig, it.enabled ? 2u : 0u);
            }
            int activeIdx = snap.commandMenuCursor;
            if (activeIdx < 0 || activeIdx >= static_cast<int>(snap.commandMenuItems.size()))
            {
                for (size_t i = 0; i < snap.commandMenuItems.size(); ++i)
                {
                    if (snap.commandMenuItems[i].selected)
                    {
                        activeIdx = static_cast<int>(i);
                        break;
                    }
                }
            }
            if (itemsStructSig != g_lastMenuItemsSig)
            {
                g_lastMenuItemsSig = itemsStructSig;
                g_lastMenuCursor = activeIdx;
                ++g_menuUnderlineSeq;
                const bool sparse = (snap.commandMenuItems.size() <= 5u);
                menuItems->SetAttribute("class", sparse ? "sparse" : "");
                std::string iRml;
                for (size_t i = 0; i < snap.commandMenuItems.size(); ++i)
                {
                    const auto &it = snap.commandMenuItems[i];
                    const bool isSel = (static_cast<int>(i) == activeIdx);
                    iRml += "<div id=\"cmd-item-" + std::to_string(i) + "\" class=\"menu-cmd-row";
                    if (isSel)
                        iRml += " active";
                    if (!it.enabled)
                        iRml += " disabled";
                    iRml += "\">";
                    const auto lblFmt = ps2gameui::formatShTextToRml(toUpperUtf8(it.label), promptDev, btnMap);
                    iRml += "<span class=\"uf-opt-wrap\" id=\"cmd-wrap-" + std::to_string(i) + "\"><span class=\"menu-cmd-lbl\">";
                    iRml += lblFmt.rml;
                    iRml += "</span><shcanvas id=\"cmd-uf-" + std::to_string(i) + "\" class=\"uf-sel\" kind=\"underline\" seq=\"" +
                            std::to_string(g_menuUnderlineSeq) + "\"></shcanvas></span>";
                    iRml += "</div>";
                }
                menuItems->SetInnerRML(iRml);
            }
            else if (activeIdx != g_lastMenuCursor)
            {
                const int prevIdx = g_lastMenuCursor;
                g_lastMenuCursor = activeIdx;
                ++g_menuUnderlineSeq;
                g_daggerNudgeStartNs = nowNs;
                auto applyRowClass = [&](int idx, bool sel) {
                    if (idx < 0 || idx >= static_cast<int>(snap.commandMenuItems.size()))
                        return;
                    if (Rml::Element *row = g_hudDoc->GetElementById("cmd-item-" + std::to_string(idx)))
                    {
                        std::string cls = "menu-cmd-row";
                        if (sel)
                            cls += " active";
                        if (!snap.commandMenuItems[static_cast<size_t>(idx)].enabled)
                            cls += " disabled";
                        row->SetAttribute("class", cls);
                    }
                    if (sel)
                    {
                        if (Rml::Element *uf = g_hudDoc->GetElementById("cmd-uf-" + std::to_string(idx)))
                            uf->SetAttribute("seq", std::to_string(g_menuUnderlineSeq));
                    }
                };
                applyRowClass(prevIdx, false);
                applyRowClass(activeIdx, true);
            }

            // Smooth dagger positioning inside sidebar cavity (150ms ease + 110ms horizontal nudge)
            if (activeIdx >= 0 && activeIdx < static_cast<int>(snap.commandMenuItems.size()))
            {
                const bool sparse = (snap.commandMenuItems.size() <= 5u);
                const float rowStepPct = sparse ? (66.0f / 886.0f * 100.0f) : (50.5f / 886.0f * 100.0f);
                const float baseTopPct = 28.400f + rowStepPct * 0.5f - (22.5f / 886.0f * 50.0f);
                const float targetPct = baseTopPct + static_cast<float>(activeIdx) * rowStepPct;
                if (g_daggerCurY < 0.0f || g_testForceSettled)
                {
                    g_daggerCurY = targetPct;
                    g_daggerTargetY = targetPct;
                    g_daggerLastStepNs = nowNs;
                }
                else
                {
                    if (std::fabs(targetPct - g_daggerTargetY) > 0.05f)
                        g_daggerTargetY = targetPct;
                    const float dt = std::clamp(static_cast<float>(nowNs - g_daggerLastStepNs) * 1e-9f, 0.001f, 0.05f);
                    g_daggerLastStepNs = nowNs;
                    const float alpha = 1.0f - std::exp(-dt / 0.045f);
                    g_daggerCurY += (g_daggerTargetY - g_daggerCurY) * alpha;
                }
                float nudgePct = 0.0f;
                if (!g_testForceSettled && g_daggerNudgeStartNs > 0u)
                {
                    const double nMs = static_cast<double>(nowNs - g_daggerNudgeStartNs) / 1e6;
                    if (nMs < 110.0)
                        nudgePct = -1.35f * static_cast<float>(std::sin((nMs / 110.0) * 3.14159265));
                }
                char dagStyle[96];
                std::snprintf(dagStyle, sizeof(dagStyle), "left: %.2f%%; top: %.2f%%;", 1.80f + nudgePct, g_daggerCurY);
                menuDagger->SetAttribute("class", "menu-tri-edge");
                menuDagger->SetAttribute("style", dagStyle);
            }
            else
            {
                menuDagger->SetAttribute("class", "menu-tri-edge hidden");
            }

            // Staggered opening entrance animation (440ms total, matches part1_menu_interactive.html)
            if (!g_menuOpenAnimSettled || partyRebuilt)
            {
                auto easeOut = [](double ms, double startMs, double durMs) -> float {
                    if (ms <= startMs)
                        return 0.0f;
                    const double u = std::clamp((ms - startMs) / durMs, 0.0, 1.0);
                    const double inv = 1.0 - u;
                    return static_cast<float>(1.0 - inv * inv * inv);
                };
                if (g_testForceSettled || openElapsedMs >= 440.0)
                {
                    g_menuOpenAnimSettled = true;
                    menuVignette->SetProperty("opacity", "1.00");
                    menuParchmentWrap->SetProperty("opacity", "1.00");
                    menuParchmentWrap->SetProperty("left", "2.396%");
                    menuBottomBar->SetProperty("opacity", "1.00");
                    menuBottomBar->SetProperty("top", "86.481%");
                    for (int s = 0; s < 3; ++s)
                    {
                        if (Rml::Element *card = g_hudDoc->GetElementById("menu-party-slot-" + std::to_string(s)))
                        {
                            card->SetProperty("opacity", "1.00");
                            card->SetProperty("left", "0.00%");
                        }
                    }
                }
                else
                {
                    char buf[32];
                    const float vOp = easeOut(openElapsedMs, 0.0, 180.0);
                    std::snprintf(buf, sizeof(buf), "%.2f", vOp);
                    menuVignette->SetProperty("opacity", buf);

                    const float sbT = easeOut(openElapsedMs, 40.0, 240.0);
                    std::snprintf(buf, sizeof(buf), "%.2f", sbT);
                    menuParchmentWrap->SetProperty("opacity", buf);
                    std::snprintf(buf, sizeof(buf), "%.3f%%", 2.396f - 1.875f * (1.0f - sbT));
                    menuParchmentWrap->SetProperty("left", buf);

                    for (int s = 0; s < 3; ++s)
                    {
                        if (Rml::Element *card = g_hudDoc->GetElementById("menu-party-slot-" + std::to_string(s)))
                        {
                            const float cT = easeOut(openElapsedMs, 80.0 + s * 50.0, 220.0);
                            std::snprintf(buf, sizeof(buf), "%.2f", cT);
                            card->SetProperty("opacity", buf);
                            std::snprintf(buf, sizeof(buf), "%.3f%%", 3.167f * (1.0f - cT));
                            card->SetProperty("left", buf);
                        }
                    }

                    const float botT = easeOut(openElapsedMs, 160.0, 220.0);
                    std::snprintf(buf, sizeof(buf), "%.2f", botT);
                    menuBottomBar->SetProperty("opacity", buf);
                    std::snprintf(buf, sizeof(buf), "%.3f%%", 86.481f + 2.037f * (1.0f - botT));
                    menuBottomBar->SetProperty("top", buf);
                }
            }

            // Pager (1 / 2 > or < 2 / 2)
            uint64_t pagerSig = hashCombine(1u, static_cast<uint64_t>(snap.commandMenuPage));
            pagerSig = hashCombine(pagerSig, static_cast<uint64_t>(snap.commandMenuTotalPages));
            if (pagerSig != g_lastMenuPagerSig)
            {
                g_lastMenuPagerSig = pagerSig;
                if (snap.commandMenuTotalPages <= 1)
                {
                    menuPager->SetAttribute("class", "hidden");
                    menuPager->SetInnerRML("");
                }
                else
                {
                    menuPager->SetAttribute("class", "");
                    const int pg = std::clamp(snap.commandMenuPage + 1, 1, snap.commandMenuTotalPages);
                    std::string pgRml;
                    if (pg > 1)
                        pgRml += "<span id=\"menu-page-prev\" class=\"pager-arrow-btn\">&lt;</span>";
                    pgRml += "<span>" + std::to_string(pg) + " / " + std::to_string(snap.commandMenuTotalPages) + "</span>";
                    if (pg < snap.commandMenuTotalPages)
                        pgRml += "<span id=\"menu-page-next\" class=\"pager-arrow-btn\">&gt;</span>";
                    menuPager->SetInnerRML(pgRml);
                }
            }

            // Economy (Cash & PlayTime in 3-zone modular footer)
            uint64_t econSig = hashCombine(1u, static_cast<uint64_t>(snap.money));
            econSig = hashString(econSig, snap.playTimeText);
            econSig = hashCombine(econSig, pt ? 1u : 0u);
            if (econSig != g_lastMenuEconomySig)
            {
                g_lastMenuEconomySig = econSig;
                std::string cashRml = "<div class=\"menu-f-lbl\">";
                cashRml += pt ? "DINHEIRO" : "CASH";
                cashRml += "</div><div class=\"menu-f-val num gold\">";
                appendXmlEscaped(cashRml, formatMoney(snap.money, pt));
                cashRml += "</div>";
                menuFooterCash->SetInnerRML(cashRml);

                std::string timeRml = "<div class=\"menu-f-lbl\">";
                timeRml += pt ? "TEMPO" : "PLAY TIME";
                timeRml += "</div><div class=\"menu-f-val num\">";
                appendXmlEscaped(timeRml, snap.playTimeText.empty() ? "00:00:00" : snap.playTimeText);
                timeRml += "</div>";
                menuFooterTime->SetInnerRML(timeRml);
            }

            // Footer Note (Zone 1)
            std::string activeNote = snap.commandMenuNote;
            if (activeNote.empty() && activeIdx >= 0 && activeIdx < static_cast<int>(snap.commandMenuItems.size()))
                activeNote = snap.commandMenuItems[static_cast<size_t>(activeIdx)].note;
            uint64_t noteSig = hashString(1u, activeNote);
            noteSig = hashCombine(noteSig, pt ? 1u : 0u);
            if (noteSig != g_lastMenuNoteSig)
            {
                g_lastMenuNoteSig = noteSig;
                std::string nRml = "<div class=\"menu-f-lbl\">";
                nRml += pt ? "NOTA" : "NOTE";
                nRml += "</div><div class=\"menu-f-val\">";
                const auto nFmt = ps2gameui::formatShTextToRml(activeNote, promptDev, btnMap);
                nRml += nFmt.rml.empty() ? std::string("&#160;") : nFmt.rml;
                nRml += "</div>";
                menuFooterNote->SetInnerRML(nRml);
            }
        }

        // 4. BATALHA STAGE (Gótico 1913 — 1920x1080 1:1 com animações)
        if (!showBattle)
        {
            if (g_lastBattleStageSig != 1u)
            {
                g_lastBattleStageSig = 1u;
                g_lastBtlScaleSig = 0u;
                g_lastBtlBannerSig = 0u;
                g_lastBtlCmdSig = 0u;
                g_btlCmdCursor = -1;
                g_btlDaggerCurY = -1.0f;
                g_btlDaggerTargetY = -1.0f;
                g_btlDaggerLastStepNs = 0u;
                g_btlDaggerNudgeStartNs = 0u;
                g_btlCmdOpenAnimNs = 0u;
                g_btlBannerOpenAnimNs = 0u;
                g_btlPrevRingHit = false;
                g_btlPrevRingMiss = false;
                g_btlCalloutStartNs = 0u;
                g_btlCalloutKind = 0;
                g_lastBtlRingSig = 0u;
                g_lastBtlActiveSig = 0u;
                g_lastBtlFooterSig = 0u;
                g_lastBtlHintSig = 0u;
                g_lastBtlSubSig = 0u;
                g_lastBtlSearchSig = 0u;
                g_lastBtlEndSig = 0u;
                battleStage->SetAttribute("class", "hidden");
                btlBottomScrim->SetAttribute("class", "hidden");
                btlBanner->SetAttribute("class", "hidden");
                btlCmdBox->SetAttribute("class", "hidden");
                btlSubBox->SetAttribute("class", "hidden");
                btlSearchBox->SetAttribute("class", "hidden");
                btlRingWrap->SetAttribute("class", "hidden");
                btlRingCallout->SetAttribute("class", "hidden");
                btlActiveBars->SetAttribute("class", "hidden");
                btlFooterParty->SetAttribute("class", "hidden");
                btlHintBar->SetAttribute("class", "hidden");
                btlEndStage->SetAttribute("class", "hidden");
            }
        }
        else
        {
            if (g_lastBattleStageSig != 2u)
            {
                g_lastBattleStageSig = 2u;
                battleStage->SetAttribute("class", "");
            }

            const float btlScale = (is16_9
                                        ? std::min(vpW_dp / 1920.0f, vpH_dp / 1080.0f)
                                        : std::min(vpW_dp / 1600.0f, vpH_dp / 1080.0f)) *
                                   std::clamp(static_cast<float>(scalePct) * 0.01f, 0.85f, 1.15f);
            const float btlFontDp = 10.0f * btlScale;
            const uint64_t btlScaleSig = hashCombine(1u, static_cast<uint64_t>(std::lround(btlFontDp * 100.0f)));
            if (btlScaleSig != g_lastBtlScaleSig)
            {
                g_lastBtlScaleSig = btlScaleSig;
                char bsStyle[64];
                std::snprintf(bsStyle, sizeof(bsStyle), "font-size: %.3fdp;", btlFontDp);
                battleStage->SetAttribute("style", bsStyle);
            }

            const uint64_t nowNs = SDL_GetTicksNS();
            const bool hideHudForVictory = snap.battleEnd.active;
            const bool showRing = !hideHudForVictory && shouldShowJudgmentRing(snap);

            auto resolveBattleHdPortrait = [](uint32_t portraitId, const std::string &charName, const std::string &fallbackPath) -> std::string {
                std::string low;
                for (char c : charName)
                {
                    if (c == ' ' || c == '\t')
                        break;
                    low.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
                }
                if (!low.empty())
                {
                    const std::string hdPath = "mem://hd_portrait_" + low + ".png";
                    if (ps2gameui::hasVirtualFile(hdPath))
                        return hdPath;
                }
                static constexpr const char *kById[6] = {"yuri", "alice", "zhuzhen", "margarete", "keith", "halley"};
                if (portraitId < 6u)
                {
                    const std::string hdById = std::string("mem://hd_portrait_") + kById[portraitId] + ".png";
                    if (ps2gameui::hasVirtualFile(hdById))
                        return hdById;
                }
                return fallbackPath;
            };

            // 4a. Top Enemy / Action Banner
            const bool showBanner = !hideHudForVictory && !snap.battleBanner.empty();
            uint64_t bannerSig = hashCombine(1u, showBanner ? 1u : 0u);
            if (showBanner)
            {
                bannerSig = hashString(bannerSig, snap.battleBanner);
                bannerSig = hashCombine(bannerSig, static_cast<uint64_t>(promptDev));
            }
            if (bannerSig != g_lastBtlBannerSig)
            {
                g_lastBtlBannerSig = bannerSig;
                if (!showBanner)
                {
                    g_btlBannerOpenAnimNs = 0u;
                    btlBanner->SetAttribute("class", "hidden");
                    btlBanner->SetInnerRML("");
                }
                else
                {
                    g_btlBannerOpenAnimNs = nowNs;
                    btlBanner->SetAttribute("class", "");
                    const size_t nlPos = snap.battleBanner.find('\n');
                    std::string bRml;
                    if (nlPos == std::string::npos)
                    {
                        const auto bFmt = ps2gameui::formatShTextToRml(toUpperUtf8(snap.battleBanner), promptDev, btnMap);
                        bRml += "<div class=\"btl-banner-name\">" + bFmt.rml + "</div>";
                    }
                    else
                    {
                        const auto nFmt = ps2gameui::formatShTextToRml(toUpperUtf8(snap.battleBanner.substr(0, nlPos)), promptDev, btnMap);
                        const auto sFmt = ps2gameui::formatShTextToRml(snap.battleBanner.substr(nlPos + 1), promptDev, btnMap);
                        bRml += "<div class=\"btl-banner-name\">" + nFmt.rml + "</div>";
                        if (!sFmt.rml.empty())
                            bRml += "<div class=\"btl-banner-sub\">" + sFmt.rml + "</div>";
                    }
                    btlBanner->SetInnerRML(bRml);
                }
            }
            if (showBanner)
            {
                float bT = 1.0f;
                if (!g_testForceSettled && g_btlBannerOpenAnimNs > 0u)
                {
                    const double elMs = static_cast<double>(nowNs - g_btlBannerOpenAnimNs) / 1e6;
                    if (elMs < 240.0)
                    {
                        const double inv = 1.0 - std::clamp(elMs / 240.0, 0.0, 1.0);
                        bT = static_cast<float>(1.0 - inv * inv * inv);
                    }
                }
                char banStyle[48];
                std::snprintf(banStyle, sizeof(banStyle), "top: %.2fem;", -0.6f + 2.4f * bT);
                btlBanner->SetAttribute("style", banStyle);
            }

            // 4b. Left-mid Battle Command Box (hidden when Judgment Ring is rotating or !battleMenuOpen or Victory)
            const bool showCmd = !hideHudForVictory && snap.battleMenuOpen && !snap.battleCommands.empty() && !showRing;
            uint64_t cmdStructSig = hashCombine(1u, showCmd ? 1u : 0u);
            cmdStructSig = hashCombine(cmdStructSig, pt ? 1u : 0u);
            if (showCmd)
            {
                for (const auto &c : snap.battleCommands)
                {
                    cmdStructSig = hashString(cmdStructSig, c.label);
                    cmdStructSig = hashCombine(cmdStructSig, c.enabled ? 2u : 0u);
                }
            }
            int btlCmdActiveIdx = -1;
            if (showCmd)
            {
                for (size_t ci = 0; ci < snap.battleCommands.size(); ++ci)
                {
                    if (snap.battleCommands[ci].selected)
                    {
                        btlCmdActiveIdx = static_cast<int>(ci);
                        break;
                    }
                }
            }
            if (cmdStructSig != g_lastBtlCmdSig)
            {
                g_lastBtlCmdSig = cmdStructSig;
                if (!showCmd)
                {
                    g_btlCmdOpenAnimNs = 0u;
                    g_btlCmdCursor = -1;
                    g_btlDaggerCurY = -1.0f;
                    g_btlDaggerTargetY = -1.0f;
                    btlCmdBox->SetAttribute("class", "hidden");
                    btlCmdBox->SetInnerRML("");
                }
                else
                {
                    if (g_btlCmdOpenAnimNs == 0u)
                        g_btlCmdOpenAnimNs = nowNs;
                    g_btlCmdCursor = btlCmdActiveIdx;
                    ++g_btlCmdUnderlineSeq;
                    btlCmdBox->SetAttribute("class", snap.battleMenuDimmed ? "dimmed" : "");
                    std::string cRml = "<div class=\"btl-cmd-hdr\"><span class=\"btl-cmd-hdr-txt\">";
                    cRml += pt ? "AÇÕES" : "ACTIONS";
                    cRml += "</span></div><div class=\"btl-cmd-list";
                    if (snap.battleCommands.size() > 6u)
                        cRml += " compact";
                    cRml += "\">";
                    for (size_t ci = 0; ci < snap.battleCommands.size(); ++ci)
                    {
                        const auto &c = snap.battleCommands[ci];
                        const bool isSel = (static_cast<int>(ci) == btlCmdActiveIdx);
                        cRml += "<div id=\"btl-cmd-" + std::to_string(ci) + "\" class=\"btl-cmd-row";
                        if (isSel)
                            cRml += " active";
                        if (!c.enabled)
                            cRml += " disabled";
                        cRml += "\"><span class=\"uf-opt-wrap\"><span class=\"btl-cmd-lbl\">";
                        const auto lblFmt = ps2gameui::formatShTextToRml(toUpperUtf8(c.label), promptDev, btnMap);
                        cRml += lblFmt.rml;
                        cRml += "</span><shcanvas id=\"btl-uf-" + std::to_string(ci) + "\" class=\"uf-sel\" kind=\"underline\" seq=\"" +
                                std::to_string(g_btlCmdUnderlineSeq) + "\"></shcanvas></span></div>";
                    }
                    cRml += "</div>";
                    if (ps2gameui::hasVirtualFile("mem://sh_cursor_gold.png"))
                        cRml += "<img id=\"btl-cmd-dagger\" src=\"mem://sh_cursor_gold.png\"/>";
                    else
                        cRml += "<img id=\"btl-cmd-dagger\" src=\"" + std::string(triRightSrc()) + "\"/>";
                    btlCmdBox->SetInnerRML(cRml);
                }
            }
            else if (showCmd)
            {
                btlCmdBox->SetAttribute("class", snap.battleMenuDimmed ? "dimmed" : "");
                if (btlCmdActiveIdx != g_btlCmdCursor)
                {
                    const int prevIdx = g_btlCmdCursor;
                    g_btlCmdCursor = btlCmdActiveIdx;
                    ++g_btlCmdUnderlineSeq;
                    g_btlDaggerNudgeStartNs = nowNs;
                    auto applyBtlRow = [&](int idx, bool sel) {
                        if (idx < 0 || idx >= static_cast<int>(snap.battleCommands.size()))
                            return;
                        if (Rml::Element *row = g_hudDoc->GetElementById("btl-cmd-" + std::to_string(idx)))
                        {
                            std::string cls = "btl-cmd-row";
                            if (sel)
                                cls += " active";
                            if (!snap.battleCommands[static_cast<size_t>(idx)].enabled)
                                cls += " disabled";
                            row->SetAttribute("class", cls);
                        }
                        if (sel)
                        {
                            if (Rml::Element *uf = g_hudDoc->GetElementById("btl-uf-" + std::to_string(idx)))
                                uf->SetAttribute("seq", std::to_string(g_btlCmdUnderlineSeq));
                        }
                    };
                    applyBtlRow(prevIdx, false);
                    applyBtlRow(btlCmdActiveIdx, true);
                }
            }
            if (showCmd)
            {
                // Entrance slide (without animating opacity)
                float cT = 1.0f;
                if (!g_testForceSettled && g_btlCmdOpenAnimNs > 0u)
                {
                    const double elMs = static_cast<double>(nowNs - g_btlCmdOpenAnimNs) / 1e6;
                    if (elMs < 240.0)
                    {
                        const double inv = 1.0 - std::clamp(elMs / 240.0, 0.0, 1.0);
                        cT = static_cast<float>(1.0 - inv * inv * inv);
                    }
                }
                const float baseLeftEm = snap.battleMenuDimmed ? (is16_9 ? 2.2f : 1.4f) : (is16_9 ? 5.2f : 2.6f);
                char cbStyle[48];
                std::snprintf(cbStyle, sizeof(cbStyle), "left: %.2fem;", baseLeftEm - 3.6f * (1.0f - cT));
                btlCmdBox->SetAttribute("style", cbStyle);

                // Smooth dagger glide
                if (Rml::Element *dag = g_hudDoc->GetElementById("btl-cmd-dagger"))
                {
                    if (btlCmdActiveIdx >= 0 && !snap.battleMenuDimmed)
                    {
                        const float stepEm = (snap.battleCommands.size() > 6u) ? 4.3f : 5.2f;
                        const float targetEm = 14.2f + stepEm * 0.5f - 1.2f + static_cast<float>(btlCmdActiveIdx) * stepEm;
                        if (g_btlDaggerCurY < 0.0f || g_testForceSettled)
                        {
                            g_btlDaggerCurY = targetEm;
                            g_btlDaggerTargetY = targetEm;
                            g_btlDaggerLastStepNs = nowNs;
                        }
                        else
                        {
                            if (std::fabs(targetEm - g_btlDaggerTargetY) > 0.05f)
                                g_btlDaggerTargetY = targetEm;
                            const float dt = std::clamp(static_cast<float>(nowNs - g_btlDaggerLastStepNs) * 1e-9f, 0.001f, 0.05f);
                            g_btlDaggerLastStepNs = nowNs;
                            const float alpha = 1.0f - std::exp(-dt / 0.045f);
                            g_btlDaggerCurY += (g_btlDaggerTargetY - g_btlDaggerCurY) * alpha;
                        }
                        float nudgeEm = 0.0f;
                        if (!g_testForceSettled && g_btlDaggerNudgeStartNs > 0u)
                        {
                            const double nMs = static_cast<double>(nowNs - g_btlDaggerNudgeStartNs) / 1e6;
                            if (nMs < 110.0)
                                nudgeEm = -0.65f * static_cast<float>(std::sin((nMs / 110.0) * 3.14159265));
                        }
                        char dStyle[64];
                        std::snprintf(dStyle, sizeof(dStyle), "left: %.2fem; top: %.2fem;", 0.4f + nudgeEm, g_btlDaggerCurY);
                        dag->SetAttribute("class", "");
                        dag->SetAttribute("style", dStyle);
                    }
                    else
                    {
                        dag->SetAttribute("class", "hidden");
                    }
                }
            }

            // 4c. Judgment Ring HD centered container + Callout + Strike micro-shake
            if (showRing)
            {
                if (snap.judgmentRing.hitFlash && !g_btlPrevRingHit)
                {
                    g_btlCalloutStartNs = nowNs;
                    bool isStrike = false;
                    for (const auto &z : snap.judgmentRing.zones)
                    {
                        const float rel = std::fmod(std::fmod(snap.judgmentRing.pointerDeg - z.startDeg, 360.0f) + 360.0f, 360.0f);
                        if (z.isStrike && rel <= z.sweepDeg)
                        {
                            isStrike = true;
                            break;
                        }
                    }
                    g_btlCalloutKind = isStrike ? 2 : 1;
                }
                else if (snap.judgmentRing.missFlash && !g_btlPrevRingMiss)
                {
                    g_btlCalloutStartNs = nowNs;
                    g_btlCalloutKind = 3;
                }
                g_btlPrevRingHit = snap.judgmentRing.hitFlash;
                g_btlPrevRingMiss = snap.judgmentRing.missFlash;
            }
            else
            {
                g_btlPrevRingHit = false;
                g_btlPrevRingMiss = false;
                g_btlCalloutKind = 0;
            }

            uint64_t ringSig = hashCombine(1u, showRing ? 1u : 0u);
            if (ringSig != g_lastBtlRingSig)
            {
                g_lastBtlRingSig = ringSig;
                btlRingWrap->SetAttribute("class", showRing ? "" : "hidden");
                if (!showRing)
                    btlRingCallout->SetAttribute("class", "hidden");
            }
            if (showRing)
            {
                // Strike micro-shake (140ms)
                float shakeX = 0.0f, shakeY = 0.0f;
                if (!g_testForceSettled && g_btlCalloutKind == 2 && g_btlCalloutStartNs > 0u)
                {
                    const double sMs = static_cast<double>(nowNs - g_btlCalloutStartNs) / 1e6;
                    if (sMs < 140.0)
                    {
                        const float u = static_cast<float>(sMs / 140.0);
                        const float decay = 1.0f - u;
                        shakeX = -0.55f * decay * std::sin(u * 12.566f);
                        shakeY = 0.30f * decay * std::cos(u * 12.566f);
                    }
                }
                char rwStyle[80];
                std::snprintf(rwStyle, sizeof(rwStyle), "right: %.2fem; top: %.2fem;",
                              (is16_9 ? 15.0f : 4.0f) + shakeX,
                              (is16_9 ? 16.2f : 14.0f) + shakeY);
                btlRingWrap->SetAttribute("style", rwStyle);

                // Callout ("STRIKE!!" / "HIT!" / "MISS") for 480ms
                bool showCallout = false;
                if (!g_testForceSettled && g_btlCalloutKind != 0 && g_btlCalloutStartNs > 0u)
                {
                    const double cMs = static_cast<double>(nowNs - g_btlCalloutStartNs) / 1e6;
                    if (cMs < 480.0)
                    {
                        showCallout = true;
                        const float popT = std::clamp(static_cast<float>(cMs / 180.0), 0.0f, 1.0f);
                        const float ease = 1.0f - (1.0f - popT) * (1.0f - popT) * (1.0f - popT);
                        const float topEm = (is16_9 ? 27.4f : 23.4f) + 1.2f - 2.2f * ease;
                        const char *cls = (g_btlCalloutKind == 2) ? "strike" : (g_btlCalloutKind == 1) ? "hit" : "miss";
                        const char *txt = (g_btlCalloutKind == 2) ? "STRIKE!!" : (g_btlCalloutKind == 1) ? "HIT!" : "MISS";
                        btlRingCallout->SetAttribute("class", cls);
                        char coStyle[48];
                        std::snprintf(coStyle, sizeof(coStyle), "top: %.2fem;", topEm);
                        btlRingCallout->SetAttribute("style", coStyle);
                        btlRingCallout->SetInnerRML(txt);
                    }
                    else
                    {
                        g_btlCalloutKind = 0;
                    }
                }
                if (!showCallout)
                    btlRingCallout->SetAttribute("class", "hidden");
            }

            // 4d. Legacy Active Bars hidden in Gothic 1913 Battle HUD (kept in DOM for test compatibility)
            if (g_lastBtlActiveSig != 1u)
            {
                g_lastBtlActiveSig = 1u;
                btlActiveBars->SetAttribute("class", "hidden");
                btlActiveBars->SetInnerRML("");
            }

            // 4e. Bottom Cardless Floating Party Strip (hidden when battle dialogue or victory opens)
            const bool showFooter = !hideHudForVictory && !showDialog && !snap.party.empty();
            uint64_t ftrSig = hashCombine(1u, showFooter ? 1u : 0u);
            ftrSig = hashCombine(ftrSig, colorblind ? 2u : 0u);
            ftrSig = hashCombine(ftrSig, pt ? 4u : 0u);
            if (showFooter)
            {
                for (const auto &m : snap.party)
                {
                    ftrSig = hashCombine(ftrSig, m.active ? 1u : 0u);
                    ftrSig = hashCombine(ftrSig, m.isActiveActor ? 1u : 0u);
                    ftrSig = hashString(ftrSig, m.name);
                    ftrSig = hashCombine(ftrSig, static_cast<uint64_t>(m.level));
                    ftrSig = hashCombine(ftrSig, static_cast<uint64_t>(m.hp));
                    ftrSig = hashCombine(ftrSig, static_cast<uint64_t>(m.maxHp));
                    ftrSig = hashCombine(ftrSig, static_cast<uint64_t>(m.mp));
                    ftrSig = hashCombine(ftrSig, static_cast<uint64_t>(m.maxMp));
                    ftrSig = hashCombine(ftrSig, static_cast<uint64_t>(m.sp));
                    ftrSig = hashCombine(ftrSig, static_cast<uint64_t>(m.maxSp));
                    ftrSig = hashCombine(ftrSig, static_cast<uint64_t>(m.statusMask));
                    ftrSig = hashString(ftrSig, m.portrait.virtualPath);
                }
            }
            if (ftrSig != g_lastBtlFooterSig)
            {
                g_lastBtlFooterSig = ftrSig;
                if (!showFooter)
                {
                    btlBottomScrim->SetAttribute("class", "hidden");
                    btlFooterParty->SetAttribute("class", "hidden");
                    btlFooterParty->SetInnerRML("");
                }
                else
                {
                    auto pctOf = [](int cur, int maxV) -> int {
                        return (maxV > 0) ? std::clamp(cur * 100 / maxV, 0, 100) : 0;
                    };
                    std::string fRml;
                    int shown = 0;
                    for (const auto &m : snap.party)
                    {
                        if (!m.active || shown >= 3)
                            continue;
                        const int hpPct = pctOf(m.hp, m.maxHp);
                        const int mpPct = pctOf(m.mp, m.maxMp);
                        const int spPct = pctOf(m.sp, m.maxSp);
                        const std::string pPath = resolveBattleHdPortrait(m.portrait.portraitId, m.name, m.portrait.virtualPath);

                        fRml += "<div class=\"btl-party-card";
                        if (m.isActiveActor)
                            fRml += " active-turn";
                        fRml += "\">";
                        fRml += "<div class=\"btl-p-portrait-wrap\">";
                        if (!pPath.empty())
                        {
                            fRml += "<shcanvas class=\"btl-p-portrait\" kind=\"portrait\" src=\"";
                            appendXmlEscaped(fRml, pPath);
                            fRml += "\"></shcanvas>";
                        }
                        fRml += "</div>";
                        fRml += "<div class=\"btl-p-header\"><span class=\"btl-p-name\">";
                        if (colorblind && m.isActiveActor)
                            fRml += "* ";
                        appendXmlEscaped(fRml, toUpperUtf8(m.name.empty() ? "---" : m.name));
                        fRml += "</span><span class=\"btl-p-badge\">";
                        if (m.isActiveActor)
                            fRml += (pt ? "TURNO ATIVO" : "ACTIVE TURN");
                        else
                            fRml += ("LV. " + std::to_string(std::max(1, m.level)));
                        fRml += "</span></div>";

                        fRml += "<div class=\"btl-p-gauges\">";
                        auto addBtlGauge = [&](const char *lbl, int rowIdx, int pct, int cur, int mx, bool lowWarn) {
                            fRml += "<div class=\"btl-mg-row\"><span class=\"btl-mg-lbl\">";
                            fRml += lbl;
                            fRml += "</span><shcanvas class=\"btl-mg-bar\" kind=\"slash-bars\" row=\"";
                            fRml += std::to_string(rowIdx);
                            fRml += "\" pct=\"";
                            fRml += std::to_string(pct);
                            fRml += "\"></shcanvas><span class=\"btl-mg-val";
                            if (lowWarn)
                                fRml += " sp-low";
                            fRml += "\">";
                            fRml += std::to_string(cur) + " / " + std::to_string(mx) + "</span></div>";
                        };
                        addBtlGauge("HP", 0, hpPct, m.hp, m.maxHp, false);
                        addBtlGauge("MP", 1, mpPct, m.mp, m.maxMp, false);
                        addBtlGauge("SP", 2, spPct, m.sp, m.maxSp, (m.sp <= 2 && m.maxSp > 0));
                        fRml += "</div>";

                        if (m.statusMask != 0u)
                        {
                            static constexpr const char *kStNames[8] = {"PSN", "PET", "PAR", "SIL", "CNF", "BRK", "SLW", "STS"};
                            fRml += "<div class=\"btl-status-badges\">";
                            for (int b = 0; b < 16; ++b)
                            {
                                if (m.statusMask & (1u << b))
                                {
                                    fRml += "<span class=\"btl-st-badge\">";
                                    if (colorblind)
                                        fRml += "!";
                                    if (b < 8)
                                        fRml += kStNames[b];
                                    else
                                        fRml += "S" + std::to_string(b);
                                    fRml += "</span>";
                                }
                            }
                            fRml += "</div>";
                        }
                        fRml += "</div>";
                        ++shown;
                    }
                    btlBottomScrim->SetAttribute("class", shown > 0 ? "" : "hidden");
                    btlFooterParty->SetAttribute("class", shown > 0 ? "" : "hidden");
                    btlFooterParty->SetInnerRML(fRml);
                }
            }

            // 4f. Bottom Hint Bar
            const bool showHint = !hideHudForVictory && !showDialog && !snap.battleHint.empty();
            uint64_t hintSig = hashCombine(1u, showHint ? 1u : 0u);
            if (showHint)
            {
                hintSig = hashString(hintSig, snap.battleHint);
                hintSig = hashCombine(hintSig, static_cast<uint64_t>(promptDev));
                for (uint8_t b : snap.buttonMap)
                    hintSig = hashCombine(hintSig, b);
            }
            if (hintSig != g_lastBtlHintSig)
            {
                g_lastBtlHintSig = hintSig;
                if (!showHint)
                {
                    btlHintBar->SetAttribute("class", "hidden");
                    btlHintBar->SetInnerRML("");
                }
                else
                {
                    btlHintBar->SetAttribute("class", "");
                    const auto hFmt = ps2gameui::formatShTextToRml(snap.battleHint, promptDev, btnMap);
                    btlHintBar->SetInnerRML("<span>" + hFmt.rml + "</span>");
                }
            }

            // 4g. Battle Submenu (Fusion / Item / Special list)
            const bool showBtlSub = !hideHudForVictory && snap.battleSubmenuOpen && !snap.battleSubmenuItems.empty() && !showRing;
            uint64_t bsubSig = hashCombine(1u, showBtlSub ? 1u : 0u);
            if (showBtlSub)
            {
                bsubSig = hashCombine(bsubSig, static_cast<uint64_t>(snap.battleSubmenuCursor + 10));
                for (const auto &it : snap.battleSubmenuItems)
                {
                    bsubSig = hashString(bsubSig, it.label);
                    bsubSig = hashCombine(bsubSig, (it.selected ? 1u : 0u) | (it.enabled ? 2u : 0u));
                }
            }
            if (bsubSig != g_lastBtlSubSig)
            {
                g_lastBtlSubSig = bsubSig;
                if (!showBtlSub)
                {
                    btlSubBox->SetAttribute("class", "hidden");
                    btlSubBox->SetInnerRML("");
                }
                else
                {
                    std::string sRml;
                    for (size_t i = 0; i < snap.battleSubmenuItems.size(); ++i)
                    {
                        const auto &it = snap.battleSubmenuItems[i];
                        const bool sel = it.selected || (static_cast<int>(i) == snap.battleSubmenuCursor);
                        sRml += "<div id=\"btl-sub-" + std::to_string(i) + "\" class=\"btl-sub-row";
                        if (sel)
                            sRml += " active";
                        if (!it.enabled)
                            sRml += " disabled";
                        sRml += "\"><span class=\"btl-sub-tri\">";
                        if (sel)
                        {
                            sRml += "<img src=\"";
                            sRml += ps2gameui::hasVirtualFile("mem://sh_cursor_gold.png") ? "mem://sh_cursor_gold.png" : triRightSrc();
                            sRml += "\"/>";
                        }
                        sRml += "</span><span class=\"uf-opt-wrap\"><span class=\"btl-sub-lbl\">";
                        const auto lFmt = ps2gameui::formatShTextToRml(it.label, promptDev, btnMap);
                        sRml += lFmt.rml;
                        sRml += "</span><shcanvas class=\"uf-sel\" kind=\"underline\"></shcanvas></span></div>";
                    }
                    btlSubBox->SetAttribute("class", "");
                    btlSubBox->SetInnerRML(sRml);
                }
            }

            // 4h. CSearchWnd (Enemy scan panel)
            const bool showSearch = !hideHudForVictory && !snap.battleSearchText.empty();
            uint64_t srchSig = hashCombine(1u, showSearch ? 1u : 0u);
            if (showSearch)
                srchSig = hashString(srchSig, snap.battleSearchText);
            if (srchSig != g_lastBtlSearchSig)
            {
                g_lastBtlSearchSig = srchSig;
                if (!showSearch)
                {
                    btlSearchBox->SetAttribute("class", "hidden");
                    btlSearchBox->SetInnerRML("");
                }
                else
                {
                    const auto sFmt = ps2gameui::formatShTextToRml(snap.battleSearchText, promptDev, btnMap);
                    btlSearchBox->SetAttribute("class", "");
                    btlSearchBox->SetInnerRML(sFmt.rml);
                }
            }

            // 4i. Post-Battle Results (CBtlEnd — 1:1 Gothic 1913 Victory Overlay)
            const bool showBtlEnd = snap.battleEnd.active;
            uint64_t endSig = hashCombine(1u, showBtlEnd ? 1u : 0u);
            if (showBtlEnd)
            {
                endSig = hashCombine(endSig, pt ? 1u : 0u);
                endSig = hashCombine(endSig, snap.battleEnd.expGained);
                endSig = hashCombine(endSig, snap.battleEnd.cashGained);
                endSig = hashCombine(endSig, snap.battleEnd.totalCash);
                endSig = hashCombine(endSig, static_cast<uint64_t>(snap.battleEnd.soulElement + 2));
                endSig = hashCombine(endSig, snap.battleEnd.soulPts);
                for (const auto &d : snap.battleEnd.drops)
                    endSig = hashString(endSig, d);
                for (const auto &m : snap.battleEnd.members)
                {
                    endSig = hashString(endSig, m.name);
                    endSig = hashCombine(endSig, static_cast<uint64_t>(m.level) | (m.levelUp ? 0x1000u : 0u));
                    endSig = hashCombine(endSig, m.expCur);
                    endSig = hashCombine(endSig, m.expNext);
                }
            }
            if (endSig != g_lastBtlEndSig)
            {
                g_lastBtlEndSig = endSig;
                if (!showBtlEnd)
                {
                    btlEndStage->SetAttribute("class", "hidden");
                    btlEndStage->SetInnerRML("");
                }
                else
                {
                    static constexpr const char *kSoulEn[6] = {"DARK", "EARTH", "WATER", "FIRE", "WIND", "LIGHT"};
                    static constexpr const char *kSoulPt[6] = {"TREVAS", "TERRA", "ÁGUA", "FOGO", "VENTO", "LUZ"};
                    std::string eRml = "<div class=\"vic-banner\"><div class=\"vic-title\">";
                    eRml += pt ? "VITÓRIA" : "VICTORY";
                    eRml += "</div><div class=\"vic-sub\">";
                    eRml += pt ? "DESPOJOS DA BATALHA" : "SPOILS OF BATTLE";
                    eRml += "</div></div>";

                    eRml += "<div class=\"vic-rewards\">";
                    eRml += "<div class=\"vic-rew-col\"><span class=\"vic-rew-lbl\">";
                    eRml += pt ? "EXPERIÊNCIA" : "EXPERIENCE";
                    eRml += "</span><span class=\"vic-rew-val\">+" + std::to_string(snap.battleEnd.expGained) + "</span></div>";
                    eRml += "<div class=\"vic-rew-col\"><span class=\"vic-rew-lbl\">";
                    eRml += pt ? "DINHEIRO" : "CASH GAINED";
                    eRml += "</span><span class=\"vic-rew-val gold\">+" + std::to_string(snap.battleEnd.cashGained) + " (" +
                            formatMoney(static_cast<int64_t>(snap.battleEnd.totalCash), pt) + ")</span></div>";
                    if (snap.battleEnd.soulPts > 0 && snap.battleEnd.soulElement >= 0 && snap.battleEnd.soulElement < 6)
                    {
                        eRml += "<div class=\"vic-rew-col\"><span class=\"vic-rew-lbl\">";
                        eRml += pt ? "ENERGIA DA ALMA" : "SOUL ENERGY";
                        eRml += "</span><span class=\"vic-rew-val\">";
                        eRml += (pt ? kSoulPt[snap.battleEnd.soulElement] : kSoulEn[snap.battleEnd.soulElement]);
                        eRml += " +" + std::to_string(snap.battleEnd.soulPts) + "</span></div>";
                    }
                    eRml += "</div>";

                    eRml += "<div class=\"vic-party\">";
                    for (const auto &m : snap.battleEnd.members)
                    {
                        if (!m.active)
                            continue;
                        const uint32_t denom = std::max(1u, m.expMax);
                        const uint32_t pct = std::min(100u, (m.expCur * 100u) / denom);
                        const std::string pPath = resolveBattleHdPortrait(0u, m.name, "");
                        eRml += "<div class=\"vic-card\">";
                        if (!pPath.empty())
                        {
                            eRml += "<div class=\"vic-portrait-wrap\"><shcanvas class=\"btl-p-portrait\" kind=\"portrait\" src=\"";
                            appendXmlEscaped(eRml, pPath);
                            eRml += "\"></shcanvas></div>";
                        }
                        eRml += "<div class=\"vic-info\"><span class=\"vic-cname\">";
                        appendXmlEscaped(eRml, toUpperUtf8(m.name.empty() ? "---" : m.name));
                        eRml += "</span><div class=\"vic-clv-row\"><span class=\"vic-clv\">LV. " +
                                std::to_string(std::max(1, m.level)) + "</span>";
                        if (m.levelUp)
                            eRml += "<span class=\"vic-lvlup\">LEVEL UP!</span>";
                        eRml += "</div></div>";

                        eRml += "<div class=\"vic-exp-wrap\"><div class=\"vic-exp-top\"><span class=\"vic-exp-lbl\">EXP</span><span class=\"vic-exp-nums\">";
                        eRml += std::to_string(m.expTotal) + " / NEXT " + std::to_string(m.expNext);
                        eRml += "</span></div><shcanvas class=\"vic-exp-canvas\" kind=\"slash-bars\" row=\"2\" pct=\"" +
                                std::to_string(pct) + "\"></shcanvas></div></div>";
                    }
                    eRml += "</div>";

                    if (!snap.battleEnd.drops.empty())
                    {
                        eRml += "<div class=\"vic-spoils\"><span class=\"vic-spoils-lbl\">";
                        eRml += pt ? "ITENS OBTIDOS" : "SPOILS OBTAINED";
                        eRml += "</span><span class=\"vic-spoils-items\">";
                        for (size_t di = 0; di < snap.battleEnd.drops.size(); ++di)
                        {
                            if (di > 0)
                                eRml += "  ·  ";
                            const auto dFmt = ps2gameui::formatShTextToRml(snap.battleEnd.drops[di], promptDev, btnMap);
                            eRml += dFmt.rml;
                        }
                        eRml += "</span></div>";
                    }
                    btlEndStage->SetAttribute("class", "");
                    btlEndStage->SetInnerRML(eRml);
                }
            }
        }

        // 4.5 FIELD HUD (Malice, MAlarm, CMark, ScriptTimer)
        const bool showField = !showMenu && !showBattle && !snap.title.active &&
                               (snap.field.maliceVisible || snap.field.alarmVisible ||
                                snap.field.markVisible || snap.field.timerVisible);
        uint64_t fldSig = hashCombine(1u, showField ? 1u : 0u);
        if (showField)
        {
            fldSig = hashCombine(fldSig, pt ? 1u : 0u);
            fldSig = hashCombine(fldSig, (snap.field.maliceVisible ? 1u : 0u) |
                                             (snap.field.alarmVisible ? 2u : 0u) |
                                             (snap.field.markVisible ? 4u : 0u) |
                                             (snap.field.timerVisible ? 8u : 0u));
            fldSig = hashCombine(fldSig, (static_cast<uint64_t>(snap.field.maliceR) << 24) |
                                             (static_cast<uint64_t>(snap.field.maliceG) << 16) |
                                             (static_cast<uint64_t>(snap.field.maliceB) << 8) |
                                             static_cast<uint64_t>(snap.field.maliceA));
            fldSig = hashCombine(fldSig, static_cast<uint64_t>(snap.field.alarmPhase));
            fldSig = hashCombine(fldSig, static_cast<uint64_t>(std::lround(snap.field.alarmAlpha * 20.0f)));
            fldSig = hashCombine(fldSig, static_cast<uint64_t>(std::lround(snap.field.markX)));
            fldSig = hashCombine(fldSig, static_cast<uint64_t>(std::lround(snap.field.markY)));
            fldSig = hashCombine(fldSig, static_cast<uint64_t>(snap.field.markState));
            fldSig = hashCombine(fldSig, static_cast<uint64_t>(snap.field.timerSec));
            fldSig = hashString(fldSig, snap.field.timerText);
        }
        if (fldSig != g_lastFieldSig)
        {
            g_lastFieldSig = fldSig;
            if (!showField)
            {
                fieldStage->SetAttribute("class", "hidden");
                fieldMalice->SetAttribute("class", "hidden");
                fieldAlarm->SetAttribute("class", "hidden");
                fieldTimer->SetAttribute("class", "hidden");
                fieldMark->SetAttribute("class", "hidden");
            }
            else
            {
                const float fieldScale = std::min(vpW_dp / 1920.0f, vpH_dp / 1080.0f);
                const uint64_t fsSig = hashCombine(1u, static_cast<uint64_t>(std::lround(fieldScale * 1000.0f)));
                if (fsSig != g_lastFieldScaleSig)
                {
                    g_lastFieldScaleSig = fsSig;
                    char fsStyle[64];
                    std::snprintf(fsStyle, sizeof(fsStyle), "font-size: %.3fdp;", 10.0f * fieldScale);
                    fieldStage->SetAttribute("style", fsStyle);
                }
                fieldStage->SetAttribute("class", "");
                if (snap.field.maliceVisible)
                {
                    const bool isOverflow = snap.field.alarmVisible ||
                                            (snap.field.maliceR >= 180u && snap.field.maliceG < 95u && snap.field.maliceB < 95u);
                    const bool isRestless = !isOverflow &&
                                            (snap.field.maliceR >= 135u && snap.field.maliceG >= 90u && snap.field.maliceB < 120u);
                    std::string mRml = "<shcanvas id=\"field-malice-canvas\" kind=\"malice\"></shcanvas>";
                    mRml += "<div id=\"field-malice-txt\"";
                    if (isOverflow)
                        mRml += " class=\"overflow\"";
                    mRml += ">";
                    if (isOverflow)
                        mRml += pt ? "MALÍCIA — TRANSBORDANDO!" : "MALICE — OVERFLOWING!";
                    else if (isRestless)
                        mRml += pt ? "MALÍCIA — INQUIETA" : "MALICE — RESTLESS";
                    else
                        mRml += pt ? "MALÍCIA — CALMA" : "MALICE — CALM";
                    mRml += "</div>";
                    fieldMalice->SetAttribute("class", "");
                    fieldMalice->SetInnerRML(mRml);
                }
                else
                {
                    fieldMalice->SetAttribute("class", "hidden");
                }
                if (snap.field.alarmVisible)
                {
                    char alStyle[64];
                    std::snprintf(alStyle, sizeof(alStyle),
                                  "opacity: %.2f;",
                                  std::clamp(snap.field.alarmAlpha, 0.25f, 1.0f));
                    fieldAlarm->SetAttribute("class", "");
                    fieldAlarm->SetAttribute("style", alStyle);
                    fieldAlarm->SetInnerRML(pt ? "ALERTA DE MALÍCIA" : "MALICE ALARM");
                }
                else
                {
                    fieldAlarm->SetAttribute("class", "hidden");
                }
                if (snap.field.timerVisible)
                {
                    const bool urgent = (snap.field.timerSec >= 0 && snap.field.timerSec <= 15);
                    fieldTimer->SetAttribute("class", urgent ? "urgent" : "");
                    std::string tTxt = snap.field.timerText;
                    if (tTxt.empty())
                    {
                        const int mins = std::max(0, snap.field.timerSec) / 60;
                        const int secs = std::max(0, snap.field.timerSec) % 60;
                        char buf[32];
                        std::snprintf(buf, sizeof(buf), "%02d:%02d", mins, secs);
                        tTxt = buf;
                    }
                    std::string esc;
                    appendXmlEscaped(esc, tTxt);
                    fieldTimer->SetInnerRML(esc);
                }
                else
                {
                    fieldTimer->SetAttribute("class", "hidden");
                }
                if (snap.field.markVisible)
                {
                    const float px = std::clamp(snap.field.markX / 640.0f * 100.0f, 1.0f, 99.0f);
                    const float py = std::clamp(snap.field.markY / 448.0f * 100.0f, 1.0f, 99.0f);
                    char mkStyle[96];
                    std::snprintf(mkStyle, sizeof(mkStyle), "left: %.2f%%; top: %.2f%%;", px, py);
                    const bool hasMarkArt = ps2gameui::hasVirtualFile("mem://sh_field_mark.png");
                    std::string mkCls = hasMarkArt ? "" : "fallback";
                    if (snap.field.markState)
                        mkCls += mkCls.empty() ? "alt" : " alt";
                    fieldMark->SetAttribute("class", mkCls);
                    fieldMark->SetAttribute("style", mkStyle);
                    fieldMark->SetInnerRML(hasMarkArt ? "<img class=\"field-mark-img\" src=\"mem://sh_field_mark.png\"/>" : "");
                }
                else
                {
                    fieldMark->SetAttribute("class", "hidden");
                }
            }
        }

        // 4.6 TITLE SCREEN (Press Start / New Game / Continue / Option)
        const bool showTitle = snap.title.active && (snap.title.pressStart || snap.title.menuOpen);
        uint64_t ttlSig = hashCombine(1u, showTitle ? 1u : 0u);
        if (showTitle)
        {
            ttlSig = hashCombine(ttlSig, pt ? 1u : 0u);
            ttlSig = hashCombine(ttlSig, (snap.title.pressStart ? 1u : 0u) |
                                             (snap.title.menuOpen ? 2u : 0u) |
                                             (snap.title.hasSave ? 4u : 0u));
            ttlSig = hashCombine(ttlSig, static_cast<uint64_t>(snap.title.cursor + 4));
        }
        if (ttlSig != g_lastTitleSig)
        {
            g_lastTitleSig = ttlSig;
            Rml::Element *titleBgImg = g_hudDoc->GetElementById("title-bg-img");
            Rml::Element *titleLogoImg = g_hudDoc->GetElementById("title-logo-img");
            if (!showTitle)
            {
                titleStage->SetAttribute("class", "hidden");
                if (titleBgImg) titleBgImg->SetAttribute("class", "hidden");
                if (titleLogoImg) titleLogoImg->SetAttribute("class", "hidden");
                titlePressStart->SetAttribute("class", "hidden");
                titleMenu->SetAttribute("class", "hidden");
            }
            else
            {
                titleStage->SetAttribute("class", "");
                if (titleBgImg)
                {
                    if (ps2gameui::hasVirtualFile("mem://hd_title_bg.png"))
                    {
                        titleBgImg->SetAttribute("src", "mem://hd_title_bg.png");
                        titleBgImg->SetAttribute("class", "");
                    }
                    else if (ps2gameui::hasVirtualFile("mem://sh_gothic_backdrop.png"))
                    {
                        titleBgImg->SetAttribute("src", "mem://sh_gothic_backdrop.png");
                        titleBgImg->SetAttribute("class", "");
                    }
                    else
                    {
                        titleBgImg->SetAttribute("class", "hidden");
                    }
                }
                if (titleLogoImg)
                {
                    if (ps2gameui::hasVirtualFile("mem://hd_title_logo.png"))
                    {
                        titleLogoImg->SetAttribute("src", "mem://hd_title_logo.png");
                        titleLogoImg->SetAttribute("class", "");
                    }
                    else
                    {
                        titleLogoImg->SetAttribute("class", "hidden");
                    }
                }
                if (snap.title.pressStart && !snap.title.menuOpen)
                {
                    titlePressStart->SetAttribute("class", "");
                    titlePressStart->SetInnerRML(pt ? "PRESSIONE START" : "PRESS START");
                    titleMenu->SetAttribute("class", "hidden");
                }
                else
                {
                    titlePressStart->SetAttribute("class", "hidden");
                    static constexpr const char *kTtlEn[3] = {"New Game", "Continue", "Option"};
                    static constexpr const char *kTtlPt[3] = {"Novo Jogo", "Continuar", "Opções"};
                    std::string tmRml;
                    for (int i = 0; i < 3; ++i)
                    {
                        const bool sel = (snap.title.cursor == i);
                        const bool dis = (i == 1 && !snap.title.hasSave);
                        tmRml += "<div id=\"title-opt-" + std::to_string(i) + "\" class=\"title-opt";
                        if (sel)
                            tmRml += " active";
                        if (dis)
                            tmRml += " disabled";
                        tmRml += "\"><span class=\"btl-cmd-tri-slot\">";
                        if (sel)
                        {
                            tmRml += "<img class=\"tri-right-img\" src=\"";
                            tmRml += triRightSrc();
                            tmRml += "\"/>";
                        }
                        tmRml += "</span><span";
                        if (sel)
                            tmRml += " class=\"uf-opt-wrap\"";
                        tmRml += ">";
                        tmRml += pt ? kTtlPt[i] : kTtlEn[i];
                        if (sel)
                            tmRml += "<shcanvas class=\"uf-sel\" kind=\"underline\"></shcanvas>";
                        tmRml += "</span></div>";
                    }
                    titleMenu->SetAttribute("class", "");
                    titleMenu->SetInnerRML(tmRml);
                }
            }
        }

        // 4.7 SUBMENUS (Dedicated RDRAM custom views + fallback genericWindows)
        const bool hasCustomSubmenu = (snap.activeSubmenu != ps2gameui::SubmenuKind::None);
        const bool showGenericWins =
            !showMenu && !showBattle && !showTitle && (hasCustomSubmenu || !snap.genericWindows.empty());
        uint64_t gwSig = hashCombine(1u, showGenericWins ? 1u : 0u);
        if (showGenericWins)
        {
            gwSig = hashCombine(gwSig, hasCustomSubmenu ? 0x9E37u : 0u);
            if (hasCustomSubmenu)
            {
                gwSig = hashCombine(gwSig, ps2gameui::submenus::hashCustomSubmenu(snap, promptDev, pt));
                gwSig = hashCombine(gwSig, static_cast<uint64_t>(snap.money));
                gwSig = hashCombine(gwSig, snap.commandMenuItems.size());
                for (const auto &ci : snap.commandMenuItems)
                    gwSig = hashString(gwSig, ci.label);
                for (uint8_t b : snap.buttonMap)
                    gwSig = hashCombine(gwSig, b);
                gwSig = hashString(gwSig, snap.submenuHeader);
            }
            else
            {
                gwSig = hashCombine(gwSig, static_cast<uint64_t>(promptDev));
                for (uint8_t b : snap.buttonMap)
                    gwSig = hashCombine(gwSig, b);
                gwSig = hashCombine(gwSig, snap.genericWindows.size());
                for (const auto &w : snap.genericWindows)
                {
                    gwSig = hashCombine(gwSig, w.winAddr);
                    gwSig = hashCombine(gwSig, static_cast<uint64_t>(w.type + 16));
                    gwSig = hashCombine(gwSig, (w.active ? 1u : 0u) | (w.hasCursor ? 2u : 0u));
                    gwSig = hashCombine(gwSig, static_cast<uint64_t>(w.cursorIdx + 10));
                    gwSig = hashCombine(gwSig, static_cast<uint64_t>(std::lround(w.x)));
                    gwSig = hashCombine(gwSig, static_cast<uint64_t>(std::lround(w.y)));
                    gwSig = hashCombine(gwSig, static_cast<uint64_t>(std::lround(w.w)));
                    gwSig = hashCombine(gwSig, static_cast<uint64_t>(std::lround(w.h)));
                    gwSig = hashCombine(gwSig, static_cast<uint64_t>(std::lround(w.scrollX)));
                    gwSig = hashCombine(gwSig, static_cast<uint64_t>(std::lround(w.scrollY)));
                    for (const auto &it : w.items)
                    {
                        gwSig = hashString(gwSig, it.text);
                        gwSig = hashCombine(gwSig, (it.selected ? 1u : 0u) | (it.disabled ? 2u : 0u) | (it.selectable ? 4u : 0u));
                        gwSig = hashCombine(gwSig, it.rgba);
                        gwSig = hashCombine(gwSig, static_cast<uint64_t>(std::lround(it.x)));
                        gwSig = hashCombine(gwSig, static_cast<uint64_t>(std::lround(it.y)));
                    }
                }
            }
        }
        if (gwSig != g_lastGenericWinSig)
        {
            g_lastGenericWinSig = gwSig;
            Rml::Element *gwinCanvas = g_hudDoc->GetElementById("gwin-canvas");
            Rml::Element *gwinSidebar = g_hudDoc->GetElementById("gwin-sidebar");
            Rml::Element *gwinSbItems = g_hudDoc->GetElementById("gwin-sb-items");
            Rml::Element *gwinSbDagger = g_hudDoc->GetElementById("gwin-sb-dagger");
            Rml::Element *gwinBody = g_hudDoc->GetElementById("gwin-body");
            Rml::Element *gwinTopTitle = g_hudDoc->GetElementById("gwin-top-title");
            Rml::Element *gwinTopSub = g_hudDoc->GetElementById("gwin-top-sub");
            Rml::Element *gwinTopRight = g_hudDoc->GetElementById("gwin-top-right");
            Rml::Element *gwinBotLeft = g_hudDoc->GetElementById("gwin-bot-left");
            Rml::Element *gwinBotRight = g_hudDoc->GetElementById("gwin-bot-right");
            if (!showGenericWins)
            {
                g_lastGwinCanvasSig = 0u;
                g_lastGwinSbSig = 0u;
                g_lastGwinActiveSub = ps2gameui::SubmenuKind::None;
                g_subOpenAnimNs = 0u;
                g_subOpenAnimSettled = false;
                genericWinStage->SetAttribute("class", "hidden");
                if (gwinBody)
                {
                    gwinBody->SetProperty("opacity", "1.00");
                    gwinBody->SetProperty("top", "16.481%");
                    gwinBody->SetAttribute("class", "");
                    gwinBody->SetInnerRML("");
                }
            }
            else if (hasCustomSubmenu)
            {
                const bool useSidebar = (snap.activeSubmenu != ps2gameui::SubmenuKind::SaveLoad);
                if (gwinCanvas)
                    gwinCanvas->SetAttribute("class", useSidebar ? "with-sidebar" : "full-width");
                if (gwinSidebar)
                    gwinSidebar->SetAttribute("class", useSidebar ? "" : "hidden");

                if (useSidebar && gwinSbItems && gwinSbDagger)
                {
                    auto matchSubmenuRow = [](ps2gameui::SubmenuKind k, const std::string &lbl) -> bool {
                        std::string low;
                        for (char c : lbl)
                            low.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
                        switch (k)
                        {
                        case ps2gameui::SubmenuKind::Item: return low.find("item") != std::string::npos && low.find("key") == std::string::npos;
                        case ps2gameui::SubmenuKind::SpSkill: return low.find("skill") != std::string::npos || low.find("habil") != std::string::npos;
                        case ps2gameui::SubmenuKind::Equipment: return low.find("equip") != std::string::npos;
                        case ps2gameui::SubmenuKind::KeyItem: return low.find("val") != std::string::npos || low.find("key") != std::string::npos || low.find("chave") != std::string::npos;
                        case ps2gameui::SubmenuKind::Formation: return low.find("form") != std::string::npos || low.find("order") != std::string::npos || low.find("ordem") != std::string::npos;
                        case ps2gameui::SubmenuKind::Status: return low.find("stat") != std::string::npos;
                        case ps2gameui::SubmenuKind::Help: return low.find("help") != std::string::npos || low.find("ajuda") != std::string::npos;
                        case ps2gameui::SubmenuKind::Library: return low.find("lib") != std::string::npos || low.find("bib") != std::string::npos;
                        case ps2gameui::SubmenuKind::Score: return low.find("score") != std::string::npos || low.find("pont") != std::string::npos;
                        default: return false;
                        }
                    };
                    static constexpr const char *kDefaultSidebar[] = {
                        "Item", "Special Skills", "Equipment", "Graveyard", "Valuables",
                        "Formation", "Status", "Help", "Data"};
                    std::vector<std::string> sbLabels;
                    std::vector<bool> sbEnabled;
                    if (!snap.commandMenuItems.empty())
                    {
                        for (const auto &it : snap.commandMenuItems)
                        {
                            sbLabels.push_back(it.label);
                            sbEnabled.push_back(it.enabled);
                        }
                    }
                    else
                    {
                        for (const char *lbl : kDefaultSidebar)
                        {
                            sbLabels.emplace_back(lbl);
                            sbEnabled.push_back(true);
                        }
                    }
                    int activeSbIdx = -1;
                    for (size_t i = 0; i < sbLabels.size(); ++i)
                    {
                        if (matchSubmenuRow(snap.activeSubmenu, sbLabels[i]))
                        {
                            activeSbIdx = static_cast<int>(i);
                            break;
                        }
                    }
                    uint64_t sbSig = hashCombine(1u, static_cast<uint64_t>(activeSbIdx + 16));
                    sbSig = hashCombine(sbSig, sbLabels.size());
                    for (const auto &l : sbLabels)
                        sbSig = hashString(sbSig, l);
                    if (sbSig != g_lastGwinSbSig)
                    {
                        g_lastGwinSbSig = sbSig;
                        std::string sbRml;
                        for (size_t i = 0; i < sbLabels.size(); ++i)
                        {
                            const bool isAct = (static_cast<int>(i) == activeSbIdx);
                            sbRml += "<div class=\"menu-cmd-row";
                            if (isAct) sbRml += " active";
                            if (!sbEnabled[i]) sbRml += " disabled";
                            sbRml += "\">";
                            if (isAct)
                            {
                                sbRml += "<span class=\"uf-opt-wrap\"><span class=\"menu-cmd-lbl\">";
                                appendXmlEscaped(sbRml, sbLabels[i]);
                                sbRml += "</span><shcanvas class=\"uf-sel\" kind=\"underline\" seq=\"1\"></shcanvas></span>";
                            }
                            else
                            {
                                sbRml += "<span class=\"menu-cmd-lbl\">";
                                appendXmlEscaped(sbRml, sbLabels[i]);
                                sbRml += "</span>";
                            }
                            sbRml += "</div>";
                        }
                        gwinSbItems->SetInnerRML(sbRml);
                        if (activeSbIdx >= 0)
                        {
                            const bool sparse = (sbLabels.size() <= 5u);
                            const float rowStepPct = sparse ? (66.0f / 886.0f * 100.0f) : (50.5f / 886.0f * 100.0f);
                            const float baseTopPct = 28.400f + rowStepPct * 0.5f - (22.5f / 886.0f * 50.0f);
                            const float targetPct = baseTopPct + static_cast<float>(activeSbIdx) * rowStepPct;
                            char dagStyle[64];
                            std::snprintf(dagStyle, sizeof(dagStyle), "left: 1.80%%; top: %.2f%%;", targetPct);
                            gwinSbDagger->SetAttribute("src", triRightSrc());
                            gwinSbDagger->SetAttribute("class", "menu-tri-edge");
                            gwinSbDagger->SetAttribute("style", dagStyle);
                        }
                        else
                        {
                            gwinSbDagger->SetAttribute("class", "menu-tri-edge hidden");
                        }
                    }
                }

                std::string titleText = snap.submenuHeader;
                if (titleText.empty())
                {
                    switch (snap.activeSubmenu)
                    {
                    case ps2gameui::SubmenuKind::Status: titleText = "Status"; break;
                    case ps2gameui::SubmenuKind::Item: titleText = "Item"; break;
                    case ps2gameui::SubmenuKind::Equipment: titleText = pt ? "Equipamento" : "Equipment"; break;
                    case ps2gameui::SubmenuKind::SpSkill: titleText = pt ? "Habilidades" : "Special Skills"; break;
                    case ps2gameui::SubmenuKind::KeyItem: titleText = pt ? "Itens-Chave" : "Valuables"; break;
                    case ps2gameui::SubmenuKind::Formation: titleText = pt ? "Formação" : "Formation"; break;
                    case ps2gameui::SubmenuKind::Help: titleText = pt ? "Ajuda" : "Help"; break;
                    case ps2gameui::SubmenuKind::SaveLoad:
                        titleText = snap.saveLoadView.title.empty()
                                        ? (snap.saveLoadView.isSave ? (pt ? "Salvar" : "Save")
                                                                    : (pt ? "Carregar" : "Load"))
                                        : snap.saveLoadView.title;
                        break;
                    case ps2gameui::SubmenuKind::Library: titleText = pt ? "Biblioteca" : "Library"; break;
                    case ps2gameui::SubmenuKind::Score: titleText = pt ? "Pontuação" : "Score"; break;
                    default: titleText = "Submenu"; break;
                    }
                }
                if (gwinTopTitle)
                {
                    std::string tEsc;
                    appendXmlEscaped(tEsc, toUpperUtf8(titleText));
                    gwinTopTitle->SetInnerRML(tEsc);
                }
                std::string subText;
                std::string rightText;
                std::string botDesc;
                bool showBumpers = false;
                switch (snap.activeSubmenu)
                {
                case ps2gameui::SubmenuKind::Item:
                case ps2gameui::SubmenuKind::KeyItem:
                case ps2gameui::SubmenuKind::SpSkill:
                    subText = !snap.listDetailView.detailTitle.empty()
                                  ? snap.listDetailView.detailTitle
                                  : (pt ? "Inventário e Uso" : "Inventory & Usage");
                    botDesc = snap.listDetailView.footerDesc;
                    showBumpers = !snap.listDetailView.tabs.empty();
                    break;
                case ps2gameui::SubmenuKind::Equipment:
                    subText = !snap.equipmentView.name.empty() ? snap.equipmentView.name : (pt ? "Armas e Relíquias" : "Arms & Relics");
                    botDesc = snap.equipmentView.footerDesc;
                    showBumpers = !snap.equipmentView.partyTabs.empty();
                    break;
                case ps2gameui::SubmenuKind::Status:
                    subText = !snap.statusView.name.empty() ? snap.statusView.name : (pt ? "Parâmetros e Arte" : "Parameters & Art");
                    botDesc = snap.statusView.footerDesc;
                    showBumpers = !snap.statusView.partyTabs.empty();
                    break;
                case ps2gameui::SubmenuKind::Formation:
                    subText = pt ? "Ordem de Combate" : "Battle Order";
                    rightText = pt ? "FORMAÇÃO · GRUPO ATIVO" : "FORMATION · ACTIVE PARTY";
                    botDesc = snap.formationView.footerDesc;
                    break;
                case ps2gameui::SubmenuKind::Help:
                case ps2gameui::SubmenuKind::Library:
                case ps2gameui::SubmenuKind::Score:
                    subText = !snap.listDetailView.detailTitle.empty() ? snap.listDetailView.detailTitle : "";
                    botDesc = snap.listDetailView.footerDesc;
                    showBumpers = !snap.listDetailView.tabs.empty();
                    break;
                case ps2gameui::SubmenuKind::SaveLoad:
                    subText = snap.saveLoadView.headerNote;
                    rightText = snap.saveLoadView.isSave ? "SAVE" : "LOAD";
                    botDesc = pt ? "Cartão de Memória · Selecione um arquivo" : "Memory Card · Select a file";
                    break;
                default:
                    break;
                }
                if (rightText.empty() && snap.money >= 0)
                {
                    rightText = (pt ? "DINHEIRO  " : "CASH  ") + formatMoney(snap.money, pt);
                }
                if (gwinTopSub)
                {
                    std::string sEsc;
                    appendXmlEscaped(sEsc, subText);
                    gwinTopSub->SetInnerRML(sEsc);
                }
                if (gwinTopRight)
                {
                    std::string rEsc;
                    appendXmlEscaped(rEsc, rightText);
                    gwinTopRight->SetInnerRML(rEsc);
                }
                if (gwinBotLeft)
                {
                    std::string bEsc;
                    appendXmlEscaped(bEsc, botDesc.empty() ? titleText : botDesc);
                    gwinBotLeft->SetInnerRML(bEsc);
                }
                if (gwinBotRight)
                {
                    const std::string okIcon = ps2gameui::submenus::resolvePromptIconPath(1, promptDev, btnMap);
                    const std::string backIcon = ps2gameui::submenus::resolvePromptIconPath(2, promptDev, btnMap);
                    std::string hRml;
                    if (showBumpers)
                    {
                        const std::string l1 = ps2gameui::submenus::resolvePromptIconPath(5, promptDev, btnMap);
                        const std::string r1 = ps2gameui::submenus::resolvePromptIconPath(8, promptDev, btnMap);
                        hRml += "<span>";
                        if (!l1.empty()) hRml += "<img class=\"sh-btn-inline\" src=\"" + l1 + "\"/> ";
                        if (!r1.empty()) hRml += "<img class=\"sh-btn-inline\" src=\"" + r1 + "\"/> ";
                        hRml += pt ? "Alternar</span>" : "Switch</span>";
                    }
                    hRml += "<span>";
                    if (!okIcon.empty()) hRml += "<img class=\"sh-btn-inline\" src=\"" + okIcon + "\"/> ";
                    hRml += (pt ? "Confirmar</span>" : "Accept</span>");
                    hRml += "<span>";
                    if (!backIcon.empty()) hRml += "<img class=\"sh-btn-inline\" src=\"" + backIcon + "\"/> ";
                    hRml += (pt ? "Voltar</span>" : "Back</span>");
                    gwinBotRight->SetInnerRML(hRml);
                }
                std::string gRml;
                switch (snap.activeSubmenu)
                {
                case ps2gameui::SubmenuKind::Status:
                case ps2gameui::SubmenuKind::Help:
                case ps2gameui::SubmenuKind::Formation:
                case ps2gameui::SubmenuKind::Score:
                    gRml = ps2gameui::submenus::buildStatusHelpViewRml(snap, promptDev, btnMap, pt);
                    break;
                case ps2gameui::SubmenuKind::Item:
                case ps2gameui::SubmenuKind::KeyItem:
                case ps2gameui::SubmenuKind::Equipment:
                case ps2gameui::SubmenuKind::SpSkill:
                    gRml = ps2gameui::submenus::buildInventoryViewRml(snap, promptDev, btnMap, pt);
                    break;
                case ps2gameui::SubmenuKind::SaveLoad:
                case ps2gameui::SubmenuKind::Library:
                    gRml = ps2gameui::submenus::buildDataLibViewRml(snap, promptDev, btnMap, pt);
                    break;
                default:
                    break;
                }
                genericWinStage->SetAttribute("class", "");
                if (gwinBody)
                {
                    gwinBody->SetAttribute("class", "custom-submenu");
                    gwinBody->SetInnerRML(gRml);
                }
                if (snap.activeSubmenu != g_lastGwinActiveSub)
                {
                    g_lastGwinActiveSub = snap.activeSubmenu;
                    g_subOpenAnimNs = SDL_GetTicksNS();
                    g_subOpenAnimSettled = g_testForceSettled;
                }
            }
            else
            {
                if (gwinCanvas)
                    gwinCanvas->SetAttribute("class", "full-width");
                if (gwinSidebar)
                    gwinSidebar->SetAttribute("class", "hidden");
                // PS2 UI panels in GSDrawTag::Ui stay inside the centered 4:3 anchorRect even in 16:9+.
                const float vpAspect = vpW_dp / std::max(1.0f, vpH_dp);
                constexpr float kBaseUiAspect = 4.0f / 3.0f;
                const float uiWFrac = (vpAspect > kBaseUiAspect + 0.01f)
                                          ? std::clamp(kBaseUiAspect / vpAspect, 0.1f, 1.0f)
                                          : 1.0f;
                const float uiLFrac = (1.0f - uiWFrac) * 0.5f;
                if (gwinTopTitle)
                {
                    std::string tEsc;
                    appendXmlEscaped(tEsc, snap.submenuHeader.empty() ? "Submenu" : snap.submenuHeader);
                    gwinTopTitle->SetInnerRML(tEsc);
                }
                if (gwinTopSub) gwinTopSub->SetInnerRML("");
                if (gwinTopRight) gwinTopRight->SetInnerRML("");
                if (gwinBotLeft)
                {
                    gwinBotLeft->SetInnerRML(pt
                        ? "Mouse / Setas: Selecionar  ·  Clique / Confirmar: Aceitar"
                        : "Mouse / Arrows: Select  ·  Click / Confirm: Accept");
                }
                if (gwinBotRight)
                {
                    gwinBotRight->SetInnerRML(pt ? "Botão Direito / Voltar" : "Right-Click / Back");
                }
                std::string gRml;
                // Optional local HD Miyako Kato full-body character illustration on Status screen
                {
                    static constexpr const char *kChars[6] = {"yuri", "alice", "zhuzhen", "margarete", "keith", "halley"};
                    bool isStatusScreen = (snap.submenuHeader.find("Status") != std::string::npos ||
                                           snap.submenuHeader.find("STATUS") != std::string::npos);
                    std::string foundArt;
                    for (const auto &w : snap.genericWindows)
                    {
                        for (const auto &it : w.items)
                        {
                            if (!isStatusScreen && (it.text.find("Status") != std::string::npos ||
                                                    it.text.find("STATUS") != std::string::npos ||
                                                    it.text.find("Next Lv") != std::string::npos ||
                                                    it.text.find("Next Exp") != std::string::npos))
                                isStatusScreen = true;
                            if (foundArt.empty())
                            {
                                std::string low;
                                for (char ch : it.text)
                                    low.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
                                for (const char *cname : kChars)
                                {
                                    if (low.find(cname) != std::string::npos)
                                    {
                                        const std::string p = std::string("mem://hd_status_") + cname + ".png";
                                        if (ps2gameui::hasVirtualFile(p))
                                        {
                                            foundArt = p;
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if (isStatusScreen && !foundArt.empty())
                        gRml += "<img class=\"gwin-status-art\" src=\"" + foundArt + "\"/>";
                }
                for (size_t wi = 0; wi < snap.genericWindows.size(); ++wi)
                {
                    const auto &w = snap.genericWindows[wi];
                    bool overlapsOtherFramed = false;
                    for (size_t wj = 0; wj < snap.genericWindows.size(); ++wj)
                    {
                        if (wj == wi)
                            continue;
                        const auto &o = snap.genericWindows[wj];
                        if (o.x <= w.x + 2.0f && o.y <= w.y + 2.0f &&
                            o.x + o.w >= w.x + w.w - 2.0f && o.y + o.h >= w.y + w.h - 2.0f &&
                            o.w * o.h > w.w * w.h)
                        {
                            overlapsOtherFramed = true;
                            break;
                        }
                    }
                    const bool isFramed = !overlapsOtherFramed &&
                                          ((w.type >= 0) || (w.w >= 48.0f && w.h >= 30.0f && !w.items.empty()));
                    const float padPctX = isFramed ? 0.6f : 0.0f;
                    const float padPctY = isFramed ? 0.8f : 0.0f;
                    const float lPct = std::clamp((uiLFrac + (w.x / 640.0f) * uiWFrac) * 100.0f - padPctX, 0.4f, 95.0f);
                    const float tPct = std::clamp(w.y / 448.0f * 100.0f - padPctY, 0.4f, 95.0f);
                    const float wPct = std::clamp((w.w / 640.0f) * uiWFrac * 100.0f + padPctX * 2.0f, 4.0f, 99.6f - lPct);
                    const float hPct = std::clamp(w.h / 448.0f * 100.0f + padPctY * 2.0f, 4.0f, 99.6f - tPct);
                    char wStyle[128];
                    std::snprintf(wStyle, sizeof(wStyle),
                                  "left: %.2f%%; top: %.2f%%; width: %.2f%%; height: %.2f%%;",
                                  lPct, tPct, wPct, hPct);
                    const char *winCls = isFramed ? "gwin-frame"
                                         : (w.type <= -3) ? "gwin-dark"
                                                          : "gwin-clear";
                    gRml += "<div class=\"gwin ";
                    gRml += winCls;
                    gRml += "\" style=\"";
                    gRml += wStyle;
                    gRml += "\"><div class=\"gwin-inner\">";
                    const float effW = std::max(16.0f, w.w);
                    const float effH = std::max(16.0f, w.h);
                    const bool scrolledList = (w.scrollY > 0.5f || w.items.size() > 16u);
                    for (size_t ii = 0; ii < w.items.size(); ++ii)
                    {
                        const auto &it = w.items[ii];
                        const float iyLocal = it.y - w.scrollY;
                        if (scrolledList && (iyLocal < -4.0f || iyLocal > effH - 12.0f))
                            continue;
                        const float xLocal = it.x - w.scrollX;
                        float iyPct = iyLocal / effH * 100.0f;
                        const bool scrollEdgeDim =
                            (w.scrollY > 0.5f && !w.hasCursor && (iyLocal < 10.0f || iyLocal > effH * 0.55f));
                        char iStyle[128];
                        if (it.alignX == 2 || it.alignX == 3)
                        {
                            const float rightPct = std::clamp((effW - xLocal) / effW * 100.0f, 0.0f, 98.5f);
                            std::snprintf(iStyle, sizeof(iStyle),
                                          "right: %.2f%%; top: %.2f%%; text-align: right;",
                                          rightPct, iyPct);
                        }
                        else
                        {
                            // WinItem alignX == 1 is cursor-grid col in SH; PS2 already stores left-edge x.
                            float ixPct = xLocal / effW * 100.0f;
                            if (isFramed && it.y >= 0.0f && w.scrollY == 0.0f)
                            {
                                if (ixPct < 1.5f) ixPct = 1.5f;
                                if (w.items.size() == 1u && iyPct < 10.0f) iyPct = 10.0f;
                            }
                            std::snprintf(iStyle, sizeof(iStyle), "left: %.2f%%; top: %.2f%%;", ixPct, iyPct);
                        }
                        gRml += "<div id=\"gwin-" + std::to_string(wi) + "-item-" + std::to_string(ii) +
                                "\" class=\"gwin-item";
                        if (it.selected)
                            gRml += " sel";
                        if (it.disabled || scrollEdgeDim)
                            gRml += " dis";
                        gRml += "\" style=\"";
                        gRml += iStyle;
                        gRml += "\">";
                        if (it.selected && w.hasCursor)
                        {
                            gRml += "<img class=\"gwin-tri\" src=\"";
                            gRml += triRightSrc();
                            gRml += "\"/>";
                        }
                        std::string itemDisplayTxt = it.text;
                        if (it.selected && w.hasCursor)
                        {
                            while (!itemDisplayTxt.empty() && itemDisplayTxt.back() == ' ')
                                itemDisplayTxt.pop_back();
                        }
                        const auto iFmt = ps2gameui::formatShTextToRml(itemDisplayTxt, promptDev, btnMap);
                        if (it.selected && w.hasCursor)
                        {
                            gRml += "<span class=\"uf-opt-wrap\">";
                            gRml += iFmt.rml;
                            gRml += "<shcanvas class=\"uf-sel\" kind=\"underline\"></shcanvas></span>";
                        }
                        else
                        {
                            gRml += iFmt.rml;
                        }
                        gRml += "</div>";
                    }
                    gRml += "</div></div>";
                }
                genericWinStage->SetAttribute("class", "");
                if (gwinBody)
                {
                    gwinBody->SetAttribute("class", "");
                    gwinBody->SetInnerRML(gRml);
                }
            }
        }
        if (showGenericWins)
        {
            if (Rml::Element *gwinCanvas = g_hudDoc->GetElementById("gwin-canvas"))
            {
                const float gScale = std::min(vpW_dp / 1920.0f, vpH_dp / 1080.0f) *
                                     std::clamp(static_cast<float>(scalePct) * 0.01f, 0.85f, 1.15f);
                const float gcW = 1920.0f * gScale;
                const float gcH = 1080.0f * gScale;
                const float gcL = (vpW_dp - gcW) * 0.5f;
                const float gcT = (vpH_dp - gcH) * 0.5f;
                const float gcFontDp = 10.0f * gScale;
                uint64_t gcSig = hashCombine(1u, static_cast<uint64_t>(std::lround(gcW * 10.0f)));
                gcSig = hashCombine(gcSig, static_cast<uint64_t>(std::lround(gcH * 10.0f)));
                gcSig = hashCombine(gcSig, static_cast<uint64_t>(std::lround(gcL * 10.0f)));
                gcSig = hashCombine(gcSig, static_cast<uint64_t>(std::lround(gcT * 10.0f)));
                if (gcSig != g_lastGwinCanvasSig)
                {
                    g_lastGwinCanvasSig = gcSig;
                    char gcStyle[160];
                    std::snprintf(gcStyle, sizeof(gcStyle),
                                  "left: %.2fdp; top: %.2fdp; width: %.2fdp; height: %.2fdp; font-size: %.3fdp;",
                                  gcL, gcT, gcW, gcH, gcFontDp);
                    gwinCanvas->SetAttribute("style", gcStyle);
                }
            }
            if (hasCustomSubmenu && !g_subOpenAnimSettled)
            {
                if (Rml::Element *gwinBody = g_hudDoc->GetElementById("gwin-body"))
                {
                    const uint64_t nowNs = SDL_GetTicksNS();
                    const double elapsedMs = (g_subOpenAnimNs > 0u && nowNs >= g_subOpenAnimNs)
                                                 ? static_cast<double>(nowNs - g_subOpenAnimNs) / 1e6
                                                 : 1000.0;
                    if (g_testForceSettled || elapsedMs >= 220.0)
                    {
                        g_subOpenAnimSettled = true;
                        gwinBody->SetProperty("opacity", "1.00");
                        gwinBody->SetProperty("top", "16.481%");
                    }
                    else
                    {
                        const double u = std::clamp(elapsedMs / 220.0, 0.0, 1.0);
                        const double inv = 1.0 - u;
                        const float t = static_cast<float>(1.0 - inv * inv * inv);
                        char opBuf[16], topBuf[24];
                        std::snprintf(opBuf, sizeof(opBuf), "%.2f", t);
                        std::snprintf(topBuf, sizeof(topBuf), "%.3f%%", 16.481f + 1.25f * (1.0f - t));
                        gwinBody->SetProperty("opacity", opBuf);
                        gwinBody->SetProperty("top", topBuf);
                    }
                }
            }
            else if (!hasCustomSubmenu)
            {
                if (Rml::Element *gwinBody = g_hudDoc->GetElementById("gwin-body"))
                {
                    gwinBody->SetProperty("opacity", "1.00");
                    gwinBody->SetProperty("top", "16.481%");
                }
            }
        }

        // 5. Fallback prompt strip (only when no main screen is active)
        const bool showStandalonePrompts =
            !showDialog && !showMenu && !showBattle && !showTitle && !showGenericWins && !snap.prompts.empty();
        uint64_t stSig = hashCombine(1u, showStandalonePrompts ? 1u : 0u);
        if (showStandalonePrompts)
        {
            stSig = hashCombine(stSig, static_cast<uint64_t>(promptDev));
            stSig = hashCombine(stSig, highContrast ? 1u : 0u);
            stSig = hashCombine(stSig, colorblind ? 2u : 0u);
            for (const auto &entry : snap.prompts)
            {
                stSig = hashCombine(stSig, static_cast<uint64_t>(entry.actionType));
                stSig = hashString(stSig, entry.actionLabel);
            }
        }
        if (stSig != g_lastStandaloneSig)
        {
            g_lastStandaloneSig = stSig;
            if (!showStandalonePrompts)
            {
                standalonePrompts->SetAttribute("class", "hidden");
                standalonePrompts->SetInnerRML("");
            }
            else
            {
                const float spScale = std::min(vpW_dp / 1920.0f, vpH_dp / 1080.0f);
                const uint64_t spSig = hashCombine(1u, static_cast<uint64_t>(std::lround(spScale * 1000.0f)));
                if (spSig != g_lastFieldPromptScaleSig)
                {
                    g_lastFieldPromptScaleSig = spSig;
                    char spStyle[64];
                    std::snprintf(spStyle, sizeof(spStyle), "font-size: %.3fdp;", 10.0f * spScale);
                    standalonePrompts->SetAttribute("style", spStyle);
                }
                std::string prRml;
                for (const auto &entry : snap.prompts)
                {
                    const ps2gameui::PromptGlyph glyph =
                        ps2gameui::resolvePromptGlyph(entry.actionType, promptDev, btnMap, highContrast, colorblind);
                    const std::string gothicIcon =
                        (!highContrast && !colorblind)
                            ? ps2gameui::submenus::resolvePromptIconPath(entry.actionType, promptDev, btnMap)
                            : std::string{};
                    prRml += "<span class=\"prompt-item\"><span class=\"prompt-svg\">";
                    if (!gothicIcon.empty())
                    {
                        prRml += "<img class=\"sh-btn-inline\" src=\"";
                        appendXmlEscaped(prRml, gothicIcon);
                        prRml += "\"/>";
                    }
                    else
                    {
                        appendPromptImgRml(prRml, glyph, highContrast, colorblind);
                    }
                    prRml += "</span><span class=\"prompt-txt\">";
                    if (gothicIcon.empty() &&
                        (promptDev == ps2input::PromptDevice::Keyboard || entry.actionType == 0 || entry.actionType >= 5))
                    {
                        prRml += "[";
                        appendXmlEscaped(prRml, glyph.shortLabel);
                        prRml += "] ";
                    }
                    appendXmlEscaped(prRml, entry.actionLabel.empty() ? glyph.label : entry.actionLabel);
                    prRml += "</span></span>";
                }
                standalonePrompts->SetAttribute("class", "");
                standalonePrompts->SetInnerRML(prRml);
            }
        }
    }

    bool renderHudContextToDrawList(float width,
                                    float height,
                                    const ps2gameui::HudSnapshot &snap,
                                    ps2input::PromptDevice promptDev,
                                    int scalePct,
                                    bool highContrast,
                                    bool subtitleBg,
                                    bool colorblind,
                                    bool pt,
                                    bool progressiveReveal,
                                    float vpX,
                                    float vpY,
                                    float vpW,
                                    float vpH)
    {
        if (!g_hudCtx || !g_hudDoc || width <= 1.0f || height <= 1.0f)
            return false;

        const Rml::Vector2i dims(std::max(1, static_cast<int>(width)), std::max(1, static_cast<int>(height)));
        if (dims != g_hudCtx->GetDimensions())
            g_hudCtx->SetDimensions(dims);

        const float baseDip = std::max(0.5f, static_cast<float>(dims.y) / 720.0f);
        if (std::fabs(g_hudCtx->GetDensityIndependentPixelRatio() - baseDip) > 0.001f)
            g_hudCtx->SetDensityIndependentPixelRatio(baseDip);

        const float effVpW = (vpW > 1.0f) ? vpW : width;
        const float effVpH = (vpH > 1.0f) ? vpH : height;
        const float invDip = 1.0f / baseDip;

        float tearProgress = 1.0f;
        if (snap.commandMenuActive)
        {
            if (snap.commandMenuTearProgress >= 0.0f)
            {
                tearProgress = std::clamp(snap.commandMenuTearProgress, 0.0f, 1.0f);
                g_parchmentWasOpen = true;
                g_lastParchmentOpenSeq = snap.commandMenuOpenSeq;
            }
            else if (!g_parchmentWasOpen || snap.commandMenuOpenSeq != g_lastParchmentOpenSeq)
            {
                g_parchmentWasOpen = true;
                g_lastParchmentOpenSeq = snap.commandMenuOpenSeq;
                g_parchmentStartNs = SDL_GetTicksNS();
                tearProgress = 0.02f;
            }
            else
            {
                const uint64_t nowNs = SDL_GetTicksNS();
                const double elapsedMs = (nowNs >= g_parchmentStartNs)
                                             ? (static_cast<double>(nowNs - g_parchmentStartNs) / 1e6)
                                             : 0.0;
                tearProgress = std::clamp(static_cast<float>(elapsedMs / 520.0), 0.0f, 1.0f);
            }
        }
        else
        {
            g_parchmentWasOpen = false;
        }

        g_renderSnapPtr = &snap;
        g_renderParchmentProgress = tearProgress;
        g_renderHighContrast = highContrast;
        g_renderColorblind = colorblind;

        updateHudDomIfNeeded(snap, promptDev, scalePct, highContrast, subtitleBg, colorblind, pt, progressiveReveal,
                             vpX * invDip, vpY * invDip, effVpW * invDip, effVpH * invDip, tearProgress);

        ImDrawListSharedData *shared = ImGui::GetCurrentContext() ? ImGui::GetDrawListSharedData() : &g_fallbackSharedData;
        if (shared->CurveTessellationTol <= 0.0f)
            shared->CurveTessellationTol = 1.25f;
        if (shared->CircleSegmentMaxError <= 0.0f)
            shared->CircleSegmentMaxError = 0.30f;

        if (!g_hudDrawList || g_hudDrawList->_Data != shared)
            g_hudDrawList = std::make_unique<ImDrawList>(shared);

        g_hudDrawList->_ResetForNewFrame();
        g_hudDrawList->Flags = ImDrawListFlags_None;
        g_hudDrawList->_OwnerName = "ps2gameui_hud";
        g_hudDrawList->PushClipRect(ImVec2(0.0f, 0.0f), ImVec2(width, height), false);

        g_renderInterface->clearRingCallbacks();
        g_renderInterface->setTarget(g_hudDrawList.get(), width, height);
        g_hudCtx->Update();
        {
            std::vector<ps2gameui::HudHitRect> rects;
            auto recordRect = [&](const std::string &id, Rml::Element *el) {
                if (!el)
                    return;
                const float w = el->GetOffsetWidth() * invDip;
                const float h = el->GetOffsetHeight() * invDip;
                if (w > 1.0f && h > 1.0f)
                {
                    rects.push_back({id, el->GetAbsoluteLeft() * invDip, el->GetAbsoluteTop() * invDip, w, h});
                }
            };
            if (!snap.dialogChoices.empty())
            {
                for (size_t i = 0; i < snap.dialogChoices.size(); ++i)
                    if (snap.dialogChoices[i].enabled)
                        recordRect("choice_" + std::to_string(i), g_hudDoc->GetElementById("choice-" + std::to_string(i)));
            }
            else if (snap.keyWaitActive || snap.dialogActive)
            {
                recordRect("advance", g_hudDoc->GetElementById("dialog-band"));
            }
            if (snap.commandMenuActive)
            {
                for (size_t i = 0; i < snap.commandMenuItems.size(); ++i)
                    if (snap.commandMenuItems[i].enabled)
                        recordRect("cmd_" + std::to_string(i), g_hudDoc->GetElementById("cmd-item-" + std::to_string(i)));
                recordRect("cmd_prev", g_hudDoc->GetElementById("menu-page-prev"));
                recordRect("cmd_next", g_hudDoc->GetElementById("menu-page-next"));
            }
            if (snap.inBattle)
            {
                if (snap.battleEnd.active)
                {
                    recordRect("btl_end", g_hudDoc->GetElementById("btl-end-stage"));
                }
                else if (snap.judgmentRing.active && snap.judgmentRing.rotating)
                {
                    recordRect("ring_hit", g_hudDoc->GetElementById("btl-ring-wrap"));
                }
                else if (snap.battleSubmenuOpen && !snap.battleSubmenuItems.empty())
                {
                    for (size_t i = 0; i < snap.battleSubmenuItems.size(); ++i)
                        if (snap.battleSubmenuItems[i].enabled)
                            recordRect("btl_sub_" + std::to_string(i), g_hudDoc->GetElementById("btl-sub-" + std::to_string(i)));
                }
                else if (snap.battleMenuOpen && !snap.battleMenuDimmed)
                {
                    for (size_t i = 0; i < snap.battleCommands.size(); ++i)
                        if (snap.battleCommands[i].enabled)
                            recordRect("btl_cmd_" + std::to_string(i), g_hudDoc->GetElementById("btl-cmd-" + std::to_string(i)));
                }
            }
            if (snap.title.active)
            {
                if (snap.title.pressStart && !snap.title.menuOpen)
                    recordRect("title_start", g_hudDoc->GetElementById("title-press-start"));
                else if (snap.title.menuOpen)
                {
                    for (int i = 0; i < 3; ++i)
                        if (i != 1 || snap.title.hasSave)
                            recordRect("title_" + std::to_string(i), g_hudDoc->GetElementById("title-opt-" + std::to_string(i)));
                }
            }
            if (!snap.commandMenuActive && !snap.inBattle && !snap.title.active)
            {
                if (snap.activeSubmenu != ps2gameui::SubmenuKind::None)
                {
                    ps2gameui::submenus::collectCustomSubmenuHitRects(snap, g_hudDoc, invDip, rects);
                }
                else if (!snap.genericWindows.empty())
                {
                    for (size_t wi = 0; wi < snap.genericWindows.size(); ++wi)
                    {
                        const auto &w = snap.genericWindows[wi];
                        if (!w.active || !w.hasCursor)
                            continue;
                        const float effW = std::max(16.0f, w.w);
                        const float effH = std::max(16.0f, w.h);
                        for (size_t ii = 0; ii < w.items.size(); ++ii)
                        {
                            const auto &it = w.items[ii];
                            if (!it.selectable || it.disabled)
                                continue;
                            float ixPct = (it.x - w.scrollX) / effW * 100.0f;
                            float iyPct = (it.y - w.scrollY) / effH * 100.0f;
                            if (w.type >= 0 && w.items.size() == 1u && w.h <= 56.0f)
                            {
                                ixPct = std::max(ixPct, 3.0f);
                                iyPct = std::max(iyPct, 16.0f);
                            }
                            if (ixPct < -2.0f || ixPct > 98.0f || iyPct < -2.0f || iyPct > 98.0f)
                                continue;
                            recordRect("gwin_" + std::to_string(wi) + "_" + std::to_string(ii),
                                       g_hudDoc->GetElementById("gwin-" + std::to_string(wi) + "-item-" + std::to_string(ii)));
                        }
                    }
                }
            }
            std::lock_guard<std::mutex> lock(g_hitRectsMutex);
            g_dialogHitRects = std::move(rects);
        }
        g_hudCtx->Render();
        g_renderSnapPtr = nullptr;
        g_renderInterface->syncPlatformTextures();

        g_hudDrawData.Clear();
        g_hudDrawData.Valid = true;
        g_hudDrawData.DisplayPos = ImVec2(0.0f, 0.0f);
        g_hudDrawData.DisplaySize = ImVec2(width, height);
        g_hudDrawData.FramebufferScale = ImVec2(1.0f, 1.0f);
        g_hudDrawData.OwnerViewport = ImGui::GetCurrentContext() ? ImGui::GetMainViewport() : nullptr;
        g_hudDrawData.Textures = ImGui::GetCurrentContext() ? &ImGui::GetPlatformIO().Textures : nullptr;
        if (!g_hudDrawList->VtxBuffer.empty() && !g_hudDrawList->IdxBuffer.empty())
            g_hudDrawData.AddDrawList(g_hudDrawList.get());
        g_hudDrawDataValid = (g_hudDrawData.TotalVtxCount > 0);
        return g_hudDrawDataValid;
    }
} // namespace

namespace ps2gameui
{
    bool acquireRmlHost()
    {
        if (g_rmlHostRefs > 0)
        {
            ++g_rmlHostRefs;
            return g_rmlInitialised;
        }
        if (!g_fileInterface)
            g_fileInterface = std::make_unique<RmlHostFileInterface>();
        if (!g_renderInterface)
            g_renderInterface = std::make_unique<RmlImGuiRenderInterface>();
        g_renderInterface->shuttingDown = false;

        Rml::SetFileInterface(g_fileInterface.get());
        Rml::SetRenderInterface(g_renderInterface.get());
        if (!Rml::Initialise())
        {
            std::fprintf(stderr, "[gameui] Rml::Initialise failed\n");
            return false;
        }
        g_rmlInitialised = true;
        g_rmlHostRefs = 1;

        auto loadFont = [](const unsigned char *bytes, std::size_t size, const char *family,
                           Rml::Style::FontStyle style, Rml::Style::FontWeight weight, bool fallback) {
            if (!bytes || size == 0u)
                return;
            if (!Rml::LoadFontFace(Rml::Span<const Rml::byte>(bytes, size), family, style, weight, fallback))
                std::fprintf(stderr, "[gameui] embedded font %s failed to load\n", family);
        };
        loadFont(kPs2xLatoRegular, kPs2xLatoRegularSize, "LatoLatin",
                 Rml::Style::FontStyle::Normal, Rml::Style::FontWeight::Normal, false);
        loadFont(kPs2xLatoBold, kPs2xLatoBoldSize, "LatoLatin",
                 Rml::Style::FontStyle::Normal, Rml::Style::FontWeight::Bold, false);
        loadFont(kPs2xLatoItalic, kPs2xLatoItalicSize, "LatoLatin",
                 Rml::Style::FontStyle::Italic, Rml::Style::FontWeight::Normal, false);
        loadFont(kPs2xLatoBoldItalic, kPs2xLatoBoldItalicSize, "LatoLatin",
                 Rml::Style::FontStyle::Italic, Rml::Style::FontWeight::Bold, false);
        loadFont(kPs2xMenuFont, sizeof(kPs2xMenuFont), "Roboto",
                 Rml::Style::FontStyle::Normal, Rml::Style::FontWeight::Auto, true);

        auto loadOsFontFile = [&](const std::filesystem::path &path, const char *family,
                                  Rml::Style::FontStyle style, Rml::Style::FontWeight weight) -> bool {
            std::error_code ec;
            if (!std::filesystem::exists(path, ec))
                return false;
#if defined(_WIN32)
            std::FILE *fp = ::_wfopen(path.c_str(), L"rb");
#else
            std::FILE *fp = std::fopen(path.string().c_str(), "rb");
#endif
            if (!fp)
                return false;
            std::fseek(fp, 0, SEEK_END);
            const long len = std::ftell(fp);
            std::fseek(fp, 0, SEEK_SET);
            bool ok = false;
            if (len > 0 && len < (32L << 20))
            {
                std::vector<Rml::byte> buf(static_cast<size_t>(len));
                if (std::fread(buf.data(), 1u, buf.size(), fp) == buf.size())
                {
                    g_osFontBuffers.push_back(std::move(buf));
                    const auto &pinned = g_osFontBuffers.back();
                    ok = Rml::LoadFontFace(Rml::Span<const Rml::byte>(pinned.data(), pinned.size()), family, style, weight, false);
                    if (!ok)
                        g_osFontBuffers.pop_back();
                }
            }
            std::fclose(fp);
            return ok;
        };
        const char *sysRootEnv = std::getenv("SystemRoot");
        const std::filesystem::path winFontsDir =
            std::filesystem::path((sysRootEnv && *sysRootEnv) ? sysRootEnv : "C:\\Windows") / "Fonts";
        struct SerifFace
        {
            const char *file;
            const unsigned char *bytes;
            std::size_t size;
            Rml::Style::FontStyle style;
            Rml::Style::FontWeight weight;
        };
        const SerifFace kSerifFaces[] = {
            {"pala.ttf", kPs2xLatoRegular, kPs2xLatoRegularSize, Rml::Style::FontStyle::Normal, Rml::Style::FontWeight::Normal},
            {"palab.ttf", kPs2xLatoBold, kPs2xLatoBoldSize, Rml::Style::FontStyle::Normal, Rml::Style::FontWeight::Bold},
            {"palai.ttf", kPs2xLatoItalic, kPs2xLatoItalicSize, Rml::Style::FontStyle::Italic, Rml::Style::FontWeight::Normal},
            {"palabi.ttf", kPs2xLatoBoldItalic, kPs2xLatoBoldItalicSize, Rml::Style::FontStyle::Italic, Rml::Style::FontWeight::Bold},
        };
        for (const SerifFace &face : kSerifFaces)
        {
            if (!loadOsFontFile(winFontsDir / face.file, "ShSerif", face.style, face.weight))
                loadFont(face.bytes, face.size, "ShSerif", face.style, face.weight, false);
        }
        // Fallback faces for ShCinzel / ShCormorant when running unit tests without embedded sh_ui_assets.
        if (!ps2gameui::hasVirtualFile("mem://Cinzel-Bold.ttf"))
        {
            if (!loadOsFontFile(winFontsDir / "palab.ttf", "ShCinzel", Rml::Style::FontStyle::Normal, Rml::Style::FontWeight::Bold))
                loadFont(kPs2xLatoBold, kPs2xLatoBoldSize, "ShCinzel", Rml::Style::FontStyle::Normal, Rml::Style::FontWeight::Bold, false);
            if (!loadOsFontFile(winFontsDir / "pala.ttf", "ShCinzel", Rml::Style::FontStyle::Normal, Rml::Style::FontWeight::Normal))
                loadFont(kPs2xLatoRegular, kPs2xLatoRegularSize, "ShCinzel", Rml::Style::FontStyle::Normal, Rml::Style::FontWeight::Normal, false);
        }
        if (!ps2gameui::hasVirtualFile("mem://CormorantGaramond-Regular.ttf"))
        {
            if (!loadOsFontFile(winFontsDir / "pala.ttf", "ShCormorant", Rml::Style::FontStyle::Normal, Rml::Style::FontWeight::Normal))
                loadFont(kPs2xLatoRegular, kPs2xLatoRegularSize, "ShCormorant", Rml::Style::FontStyle::Normal, Rml::Style::FontWeight::Normal, false);
            if (!loadOsFontFile(winFontsDir / "palab.ttf", "ShCormorant", Rml::Style::FontStyle::Normal, Rml::Style::FontWeight::Bold))
                loadFont(kPs2xLatoBold, kPs2xLatoBoldSize, "ShCormorant", Rml::Style::FontStyle::Normal, Rml::Style::FontWeight::Bold, false);
        }
        g_shFxDecoratorInstancer = std::make_unique<ShFxDecoratorInstancer>();
        g_shCanvasInstancer = std::make_unique<Rml::ElementInstancerGeneric<ShCanvasElement>>();
        Rml::Factory::RegisterDecoratorInstancer("sh-fx", g_shFxDecoratorInstancer.get());
        Rml::Factory::RegisterElementInstancer("shcanvas", g_shCanvasInstancer.get());
        ensureStaticUiSvgs();
        return true;
    }

    void releaseRmlHost()
    {
        if (g_rmlHostRefs <= 0)
            return;
        --g_rmlHostRefs;
        if (g_rmlHostRefs == 0 && g_rmlInitialised)
        {
            resetPrewarmedTextures();
            if (g_renderInterface)
                g_renderInterface->prepareShutdown();
            Rml::Shutdown();
            g_osFontBuffers.clear();
            g_shCanvasInstancer.reset();
            g_shFxDecoratorInstancer.reset();
            g_rmlInitialised = false;
        }
    }

    void setRenderTargetDrawList(ImDrawList *dl, float width, float height)
    {
        if (g_renderInterface)
            g_renderInterface->setTarget(dl, width, height);
    }

    void collectTextures()
    {
        drainPendingTextureInvalidations();
        if (g_renderInterface)
            g_renderInterface->collect();
    }

    void prepareShutdownTextures()
    {
        if (g_renderInterface)
            g_renderInterface->prepareShutdown();
    }

    void freeTextures()
    {
        if (g_renderInterface)
        {
            g_renderInterface->freeAll();
            if (g_rmlHostRefs <= 0)
                g_renderInterface.reset();
        }
    }

    Rml::RenderInterface *sharedRenderInterface() { return g_renderInterface.get(); }
    Rml::FileInterface *sharedFileInterface() { return g_fileInterface.get(); }

    void registerVirtualFile(const std::string &virtualPath, std::string bytes)
    {
        invalidatePngCache(virtualPath);
        std::lock_guard<std::mutex> lock(g_virtualFileMutex);
        auto it = g_virtualFiles.find(virtualPath);
        if (it != g_virtualFiles.end() && it->second != bytes)
            queueVirtualSourceReleaseLocked(virtualPath);
        g_virtualFiles[virtualPath] = std::move(bytes);
    }

    bool hasVirtualFile(const std::string &virtualPath)
    {
        std::lock_guard<std::mutex> lock(g_virtualFileMutex);
        return g_virtualFiles.find(virtualPath) != g_virtualFiles.end();
    }

    bool readVirtualFile(const std::string &virtualPath, std::string &outBytes)
    {
        std::lock_guard<std::mutex> lock(g_virtualFileMutex);
        const auto it = g_virtualFiles.find(virtualPath);
        if (it == g_virtualFiles.end())
            return false;
        outBytes = it->second;
        return true;
    }

    void unregisterVirtualFile(const std::string &virtualPath)
    {
        if (virtualPath.empty())
            return;
        invalidatePngCache(virtualPath);
        if (virtualPath == "mem://sh_menu_parchment.png")
            resetPrewarmedTextures();
        std::lock_guard<std::mutex> lock(g_virtualFileMutex);
        if (g_virtualFiles.erase(virtualPath) > 0u)
            queueVirtualSourceReleaseLocked(virtualPath);
    }

    std::vector<HudHitRect> queryDialogHitRects()
    {
        std::lock_guard<std::mutex> lock(g_hitRectsMutex);
        return g_dialogHitRects;
    }

    void clearVirtualFiles()
    {
        resetPrewarmedTextures();
        invalidatePngCache("");
        std::lock_guard<std::mutex> lock(g_virtualFileMutex);
        for (const auto &kv : g_virtualFiles)
            queueVirtualSourceReleaseLocked(kv.first);
        g_virtualFiles.clear();
    }

    bool isPtLanguage()
    {
        int cached = g_cachedPtLang.load(std::memory_order_acquire);
        if (cached < 0)
        {
            cached = resolveMenuPtLanguage() ? 1 : 0;
            g_cachedPtLang.store(cached, std::memory_order_release);
        }
        return cached == 1;
    }

    void invalidateLanguageCache()
    {
        g_cachedPtLang.store(-1, std::memory_order_release);
    }

    static std::atomic<bool> g_pointerInputMode{false};
    static bool g_gothicFontLoaded = false;
    static bool g_cinzelFontLoaded = false;
    static bool g_cormorantFontLoaded = false;
    static SDL_Cursor *g_daggerCursor = nullptr;
    static std::vector<uint8_t> g_daggerCursorRgba;
    static SDL_Surface *g_daggerCursorSurface = nullptr;

    bool isPointerInputMode()
    {
        return g_pointerInputMode.load(std::memory_order_relaxed);
    }

    void setPointerInputMode(bool pointerMode)
    {
        g_pointerInputMode.store(pointerMode, std::memory_order_relaxed);
    }

    void ensureGothicAssetsReady()
    {
        if (!g_gothicFontLoaded && g_rmlInitialised && hasVirtualFile("mem://UnifrakturMaguntia.ttf"))
        {
            std::string ttf;
            if (readVirtualFile("mem://UnifrakturMaguntia.ttf", ttf) && !ttf.empty())
            {
                std::vector<Rml::byte> buf(ttf.begin(), ttf.end());
                g_osFontBuffers.push_back(std::move(buf));
                const auto &pinned = g_osFontBuffers.back();
                const bool ok = Rml::LoadFontFace(Rml::Span<const Rml::byte>(pinned.data(), pinned.size()),
                                                  "ShGothic", Rml::Style::FontStyle::Normal, Rml::Style::FontWeight::Auto, false);
                if (ok)
                {
                    Rml::LoadFontFace(Rml::Span<const Rml::byte>(pinned.data(), pinned.size()),
                                      "ShGothic", Rml::Style::FontStyle::Normal, Rml::Style::FontWeight::Bold, false);
                    g_gothicFontLoaded = true;
                }
                else
                {
                    g_osFontBuffers.pop_back();
                }
            }
        }
        auto loadEmbeddedVirtualFont = [&](const char *vpath, const char *family,
                                           Rml::Style::FontStyle style, Rml::Style::FontWeight weight) -> bool {
            if (!hasVirtualFile(vpath))
                return false;
            std::string ttf;
            if (!readVirtualFile(vpath, ttf) || ttf.empty())
                return false;
            std::vector<Rml::byte> buf(ttf.begin(), ttf.end());
            g_osFontBuffers.push_back(std::move(buf));
            const auto &pinned = g_osFontBuffers.back();
            if (Rml::LoadFontFace(Rml::Span<const Rml::byte>(pinned.data(), pinned.size()), family, style, weight, false))
                return true;
            g_osFontBuffers.pop_back();
            return false;
        };
        if (!g_cinzelFontLoaded && g_rmlInitialised &&
            hasVirtualFile("mem://Cinzel-SemiBold.ttf") && hasVirtualFile("mem://Cinzel-Bold.ttf"))
        {
            const bool okN = loadEmbeddedVirtualFont("mem://Cinzel-SemiBold.ttf", "ShCinzel",
                                                     Rml::Style::FontStyle::Normal, Rml::Style::FontWeight::Normal);
            const bool okB = loadEmbeddedVirtualFont("mem://Cinzel-Bold.ttf", "ShCinzel",
                                                     Rml::Style::FontStyle::Normal, Rml::Style::FontWeight::Bold);
            if (okN || okB)
                g_cinzelFontLoaded = true;
        }
        if (!g_cormorantFontLoaded && g_rmlInitialised &&
            hasVirtualFile("mem://CormorantGaramond-Regular.ttf") && hasVirtualFile("mem://CormorantGaramond-SemiBold.ttf"))
        {
            const bool okN = loadEmbeddedVirtualFont("mem://CormorantGaramond-Regular.ttf", "ShCormorant",
                                                     Rml::Style::FontStyle::Normal, Rml::Style::FontWeight::Normal);
            const bool okB = loadEmbeddedVirtualFont("mem://CormorantGaramond-SemiBold.ttf", "ShCormorant",
                                                     Rml::Style::FontStyle::Normal, Rml::Style::FontWeight::Bold);
            if (okN || okB)
                g_cormorantFontLoaded = true;
        }
        if (!g_daggerCursor && g_hudWindow && hasVirtualFile("mem://sh_mouse_dagger.png"))
        {
            if (auto img = loadVirtualPngRgba("mem://sh_mouse_dagger.png"))
            {
                g_daggerCursorRgba = img->pixels;
                g_daggerCursorSurface = SDL_CreateSurfaceFrom(
                    img->w, img->h, SDL_PIXELFORMAT_RGBA32,
                    g_daggerCursorRgba.data(), img->w * 4);
                if (g_daggerCursorSurface)
                {
                    g_daggerCursor = SDL_CreateColorCursor(g_daggerCursorSurface, 2, 2);
                    if (g_daggerCursor)
                    {
                        SDL_SetCursor(g_daggerCursor);
                        if (ImGui::GetCurrentContext())
                            ImGui::GetIO().ConfigFlags |= ImGuiConfigFlags_NoMouseCursorChange;
                    }
                }
            }
        }
    }

    std::string buttonIconPath(int actionType, ps2input::PromptDevice device)
    {
        const bool isPs = (device == ps2input::PromptDevice::PlayStation);
        const char *name = nullptr;
        switch (actionType)
        {
        case 1: name = isPs ? "ps_cross" : "xb_a"; break;
        case 2: name = isPs ? "ps_circle" : "xb_b"; break;
        case 3: name = isPs ? "ps_triangle" : "xb_y"; break;
        case 4: name = isPs ? "ps_square" : "xb_x"; break;
        case 5: name = isPs ? "ps_l1" : "xb_lb"; break;
        case 6: name = isPs ? "ps_l2" : "xb_lt"; break;
        case 7: name = isPs ? "ps_l3" : "xb_ls"; break;
        case 8: name = isPs ? "ps_r1" : "xb_rb"; break;
        case 9: name = isPs ? "ps_r2" : "xb_rt"; break;
        case 10: name = isPs ? "ps_r3" : "xb_rs"; break;
        case 11: name = isPs ? "ps_share" : "xb_view"; break;
        case 12: name = isPs ? "ps_options" : "xb_menu"; break;
        case 13:
        case 14: name = "shared_dpad"; break;
        default: break;
        }
        if (!name)
            return {};
        std::string path = std::string("mem://sh_btn_") + name + ".png";
        return hasVirtualFile(path) ? path : std::string{};
    }

    // ---- Text sanitization & Shadow Hearts tag conversion ----

    ShFormattedText formatShTextToRml(std::string_view raw,
                                      ps2input::PromptDevice promptDevice,
                                      const uint8_t *buttonMap0x100030,
                                      size_t maxPlainChars)
    {
        ShFormattedText out;
        out.rml.reserve(raw.size() + 32u);
        out.plain.reserve(raw.size());

        const bool treatAsUtf8 = isStrictValidUtf8(raw);
        bool spanOpen = false;
        size_t visibleCount = 0u;
        auto closeSpan = [&]() {
            if (spanOpen)
            {
                out.rml.append("</span>");
                spanOpen = false;
            }
        };
        auto appendEscapedChar = [&](char c) {
            out.plain.push_back(c);
            ++visibleCount;
            switch (c)
            {
            case '&': out.rml.append("&amp;"); break;
            case '<': out.rml.append("&lt;"); break;
            case '>': out.rml.append("&gt;"); break;
            case '"': out.rml.append("&quot;"); break;
            case '\'': out.rml.append("&#39;"); break;
            default: out.rml.push_back(c); break;
            }
        };

        for (size_t i = 0; i < raw.size() && visibleCount < maxPlainChars;)
        {
            const unsigned char ch = static_cast<unsigned char>(raw[i]);
            if (ch == 0)
                break;

            if (ch == '$')
            {
                if (i + 1 < raw.size() && raw[i + 1] == '$')
                {
                    appendEscapedChar('$');
                    i += 2;
                    continue;
                }
                out.hasLineBreak = true;
                out.plain.push_back('\n');
                out.rml.append("<br/>");
                ++i;
                continue;
            }

            if (ch == '\r')
            {
                if (i + 1 < raw.size() && raw[i + 1] == '\n')
                    ++i;
                out.hasLineBreak = true;
                out.plain.push_back('\n');
                out.rml.append("<br/>");
                ++i;
                continue;
            }

            if (ch == '\n')
            {
                out.hasLineBreak = true;
                out.plain.push_back('\n');
                out.rml.append("<br/>");
                ++i;
                continue;
            }

            if (ch == '@' && i + 1 < raw.size() && raw[i + 1] >= '0' && raw[i + 1] <= '9')
            {
                i += 2;
                continue;
            }

            if (ch == '%' && i + 1 < raw.size())
            {
                const char code = raw[i + 1];
                if (code == '%' )
                {
                    appendEscapedChar('%');
                    i += 2;
                    continue;
                }
                if (code == '#' || code == '!')
                {
                    closeSpan();
                    i += 2;
                    continue;
                }
                if (code == 'p' && i + 2 < raw.size() && raw[i + 2] >= '0' && raw[i + 2] <= '9')
                {
                    closeSpan();
                    const char idx = raw[i + 2];
                    if (idx != '0')
                    {
                        out.rml.append("<span class=\"sh-pal-");
                        out.rml.push_back(idx);
                        out.rml.append("\">");
                        spanOpen = true;
                    }
                    i += 3;
                    continue;
                }
                if (code == 'l' || code == 'w')
                {
                    ++out.waitTagCount;
                    i += 2;
                    continue;
                }
                if (code == 't')
                {
                    size_t j = i + 2;
                    while (j < raw.size() && std::isdigit(static_cast<unsigned char>(raw[j])))
                        ++j;
                    i = j;
                    continue;
                }
                if (code == 'C')
                {
                    i += 2;
                    continue;
                }
                if (code == 's' || code == 'd')
                {
                    out.plain.append("...");
                    out.rml.append("...");
                    visibleCount += 3u;
                    i += 2;
                    continue;
                }
                if (code == 'N')
                {
                    size_t j = i + 2;
                    while (j < raw.size() && std::isdigit(static_cast<unsigned char>(raw[j])))
                        ++j;
                    out.plain.append("...");
                    out.rml.append("...");
                    visibleCount += 3u;
                    i = j;
                    continue;
                }
                if (code == 'b' && i + 2 < raw.size() && std::isdigit(static_cast<unsigned char>(raw[i + 2])))
                {
                    size_t j = i + 2;
                    int actionType = 0;
                    while (j < raw.size() && std::isdigit(static_cast<unsigned char>(raw[j])))
                    {
                        actionType = actionType * 10 + (raw[j] - '0');
                        ++j;
                    }
                    // AddMessage %b0..%b3 are 0-based (0=Circle,1=Cross,2=Triangle,3=Square) whereas GetKeyIconTexPos uses 1..4.
                    const int glyphAction = (actionType >= 0 && actionType <= 3) ? (actionType + 1) : actionType;
                    const PromptGlyph g = resolvePromptGlyph(glyphAction, promptDevice, buttonMap0x100030, false, false);
                    out.plain.push_back('[');
                    out.plain.append(g.shortLabel);
                    out.plain.push_back(']');
                    out.rml.append("<span class=\"sh-btn-tag\" data-btn=\"[");
                    appendXmlEscaped(out.rml, g.shortLabel);
                    out.rml.append("]\"><span class=\"inline-prompt-svg\">");
                    appendPromptImgRml(out.rml, g, false, false);
                    out.rml.append("</span>");
                    if (promptDevice == ps2input::PromptDevice::Keyboard || glyphAction == 0 || glyphAction >= 5)
                    {
                        out.rml.append("<span class=\"sh-btn-lbl\">[");
                        appendXmlEscaped(out.rml, g.shortLabel);
                        out.rml.append("]</span>");
                    }
                    out.rml.append("</span>");
                    ++visibleCount;
                    i = j;
                    continue;
                }
            }

            if (ch < 0x20u)
            {
                if (ch == '\t')
                {
                    out.plain.push_back(' ');
                    out.rml.push_back(' ');
                    ++visibleCount;
                }
                ++i;
                continue;
            }

            if (ch < 0x80u)
            {
                appendEscapedChar(static_cast<char>(ch));
                ++i;
                continue;
            }

            if (treatAsUtf8)
            {
                const size_t n = validUtf8Len(raw, i);
                if (n > 0)
                {
                    out.plain.append(raw.data() + i, n);
                    out.rml.append(raw.data() + i, n);
                    ++visibleCount;
                    i += n;
                    continue;
                }
            }
            else
            {
                std::string decoded;
                const size_t n = decodeShiftJisCommon(raw, i, decoded);
                if (n > 0)
                {
                    out.plain.append(decoded);
                    appendXmlEscaped(out.rml, decoded);
                    ++visibleCount;
                    i += n;
                    continue;
                }
            }
            ++i;
        }

        closeSpan();
        out.visibleUnits = visibleCount;
        return out;
    }

    // ---- Dynamic prompt glyph resolver ----

    PromptGlyph resolvePromptGlyph(int actionType,
                                   ps2input::PromptDevice device,
                                   const uint8_t *buttonMap0x100030,
                                   bool highContrast,
                                   bool colorblindSymbols)
    {
        PromptGlyph g;
        const char *stroke = highContrast ? "#FFFFFF" : "#D6BA7A";
        const char *bg = highContrast ? "#000000" : "#1C1611";

        if (actionType >= 1 && actionType <= 4)
        {
            const int slot = resolveFaceSlot(actionType, buttonMap0x100030);
            if (device == ps2input::PromptDevice::PlayStation)
            {
                switch (slot)
                {
                case 0: // East = Circle
                    g.keyId = "ps_circle";
                    g.shortLabel = "Circle";
                    g.label = "Circle";
                    g.colorHex = "#FF6B6B";
                    g.svgMarkup = buildBadgeSvg(bg, "#FF6B6B",
                        "<circle cx=\"12\" cy=\"12\" r=\"5.4\" fill=\"none\" stroke=\"#FF6B6B\" stroke-width=\"2.1\"/>");
                    break;
                case 1: // South = Cross
                    g.keyId = "ps_cross";
                    g.shortLabel = "Cross";
                    g.label = "Cross";
                    g.colorHex = "#6CC5FF";
                    g.svgMarkup = buildBadgeSvg(bg, "#6CC5FF",
                        "<line x1=\"7.5\" y1=\"7.5\" x2=\"16.5\" y2=\"16.5\" stroke=\"#6CC5FF\" stroke-width=\"2.3\"/>"
                        "<line x1=\"16.5\" y1=\"7.5\" x2=\"7.5\" y2=\"16.5\" stroke=\"#6CC5FF\" stroke-width=\"2.3\"/>");
                    break;
                case 2: // North = Triangle
                    g.keyId = "ps_triangle";
                    g.shortLabel = "Triangle";
                    g.label = "Triangle";
                    g.colorHex = "#4FFFC7";
                    g.svgMarkup = buildBadgeSvg(bg, "#4FFFC7",
                        "<polygon points=\"12,6.2 17.5,16.2 6.5,16.2\" fill=\"none\" stroke=\"#4FFFC7\" stroke-width=\"2.1\"/>");
                    break;
                case 3: // West = Square
                default:
                    g.keyId = "ps_square";
                    g.shortLabel = "Square";
                    g.label = "Square";
                    g.colorHex = "#E58BFF";
                    g.svgMarkup = buildBadgeSvg(bg, "#E58BFF",
                        "<rect x=\"7.2\" y=\"7.2\" width=\"9.6\" height=\"9.6\" fill=\"none\" stroke=\"#E58BFF\" stroke-width=\"2.1\"/>");
                    break;
                }
                return g;
            }
            if (device == ps2input::PromptDevice::Nintendo)
            {
                static constexpr char kNinChar[4] = {'A', 'B', 'X', 'Y'};
                static constexpr const char *kNinText[4] = {"A", "B", "X", "Y"};
                static constexpr const char *kNinIds[4] = {"nin_a", "nin_b", "nin_x", "nin_y"};
                static constexpr const char *kNinCol[4] = {"#FF6B6B", "#FFD200", "#6CC5FF", "#5EE07E"};
                g.keyId = kNinIds[slot];
                g.shortLabel = kNinText[slot];
                g.label = kNinText[slot];
                g.colorHex = kNinCol[slot];
                g.svgMarkup = buildBadgeSvg(bg, g.colorHex, vectorLetterMarkup(kNinChar[slot], g.colorHex, colorblindSymbols));
                return g;
            }
            if (device == ps2input::PromptDevice::Keyboard)
            {
                static constexpr const char *kKbShort[4] = {"Esc", "Enter", "V", "Z"};
                static constexpr const char *kKbIds[4] = {"kb_esc", "kb_enter", "kb_v", "kb_z"};
                g.keyId = kKbIds[slot];
                g.shortLabel = kKbShort[slot];
                g.label = kKbShort[slot];
                g.colorHex = "#FFD200";
                // Keycap icon in vector SVG (paired with [Key] label in UI).
                const std::string cap =
                    "<rect x=\"6.5\" y=\"7\" width=\"23\" height=\"10\" rx=\"2\" fill=\"none\" stroke=\"#D6BA7A\" stroke-width=\"1.4\"/>"
                    "<circle cx=\"18\" cy=\"12\" r=\"2.2\" fill=\"#FFD200\"/>";
                g.svgMarkup = buildBadgeSvg(bg, stroke, cap, true);
                return g;
            }
            // Xbox (default gamepad)
            static constexpr char kXboxChar[4] = {'B', 'A', 'Y', 'X'};
            static constexpr const char *kXboxText[4] = {"B", "A", "Y", "X"};
            static constexpr const char *kXboxIds[4] = {"xbox_b", "xbox_a", "xbox_y", "xbox_x"};
            static constexpr const char *kXboxCol[4] = {"#FF6B6B", "#5EE07E", "#FFD200", "#6CC5FF"};
            g.keyId = kXboxIds[slot];
            g.shortLabel = kXboxText[slot];
            g.label = kXboxText[slot];
            g.colorHex = kXboxCol[slot];
            g.svgMarkup = buildBadgeSvg(bg, g.colorHex, vectorLetterMarkup(kXboxChar[slot], g.colorHex, colorblindSymbols));
            return g;
        }

        auto makeShoulderOrMeta = [&](const char *id, const char *txt) {
            g.keyId = id;
            g.shortLabel = txt;
            g.label = txt;
            g.colorHex = "#E6DEC8";
            const std::string shape =
                "<rect x=\"7\" y=\"8\" width=\"22\" height=\"8\" rx=\"3\" fill=\"none\" stroke=\"#E6DEC8\" stroke-width=\"1.5\"/>"
                "<line x1=\"11\" y1=\"12\" x2=\"25\" y2=\"12\" stroke=\"#FFD200\" stroke-width=\"1.6\"/>";
            g.svgMarkup = buildBadgeSvg(bg, stroke, shape, true);
        };

        switch (actionType)
        {
        case 0:
            makeShoulderOrMeta("none", "--");
            g.label.clear();
            break;
        case 5:
            makeShoulderOrMeta("l1", device == ps2input::PromptDevice::PlayStation ? "L1"
                                    : (device == ps2input::PromptDevice::Nintendo ? "L"
                                    : (device == ps2input::PromptDevice::Keyboard ? "Q" : "LB")));
            break;
        case 6:
            makeShoulderOrMeta("l2", device == ps2input::PromptDevice::PlayStation ? "L2"
                                    : (device == ps2input::PromptDevice::Nintendo ? "ZL"
                                    : (device == ps2input::PromptDevice::Keyboard ? "LShf" : "LT")));
            break;
        case 7:
            makeShoulderOrMeta("lstick", device == ps2input::PromptDevice::Keyboard ? "WASD" : "LS");
            break;
        case 8:
            makeShoulderOrMeta("r1", device == ps2input::PromptDevice::PlayStation ? "R1"
                                    : (device == ps2input::PromptDevice::Nintendo ? "R"
                                    : (device == ps2input::PromptDevice::Keyboard ? "E" : "RB")));
            break;
        case 9:
            makeShoulderOrMeta("r2", device == ps2input::PromptDevice::PlayStation ? "R2"
                                    : (device == ps2input::PromptDevice::Nintendo ? "ZR"
                                    : (device == ps2input::PromptDevice::Keyboard ? "RShf" : "RT")));
            break;
        case 10:
            makeShoulderOrMeta("rstick", device == ps2input::PromptDevice::Keyboard ? "Mouse" : "RS");
            break;
        case 11:
            makeShoulderOrMeta("select", device == ps2input::PromptDevice::PlayStation ? "Select"
                                        : (device == ps2input::PromptDevice::Nintendo ? "-"
                                        : (device == ps2input::PromptDevice::Keyboard ? "Tab" : "View")));
            break;
        case 12:
            makeShoulderOrMeta("start", device == ps2input::PromptDevice::PlayStation ? "Start"
                                       : (device == ps2input::PromptDevice::Nintendo ? "+"
                                       : (device == ps2input::PromptDevice::Keyboard ? "P" : "Menu")));
            break;
        case 13:
            makeShoulderOrMeta("dpad", device == ps2input::PromptDevice::Keyboard ? "Arrows" : "D-Pad");
            break;
        case 14:
        default:
            makeShoulderOrMeta("dpad_lr", device == ps2input::PromptDevice::Keyboard ? "A/D" : "L/R");
            break;
        }
        return g;
    }

    // ---- FocusGraph ----

    void FocusGraph::setScreen(const std::string &screenId,
                               std::vector<FocusNode> nodes,
                               const std::string &defaultId)
    {
        m_screenId = screenId;
        m_nodes = std::move(nodes);
        m_holdAccumSec = 0.0f;
        m_holdConsumed = false;

        std::string target;
        for (const auto &[scr, remembered] : m_rememberedByScreen)
        {
            if (scr == screenId)
            {
                target = remembered;
                break;
            }
        }
        if (!target.empty() && setFocusedId(target))
            return;
        if (!defaultId.empty() && setFocusedId(defaultId))
            return;
        m_focusedId.clear();
        for (const FocusNode &n : m_nodes)
        {
            if (n.enabled)
            {
                setFocusedId(n.id);
                return;
            }
        }
    }

    void FocusGraph::clearRememberedFocus(const std::string &screenId)
    {
        m_rememberedByScreen.erase(
            std::remove_if(m_rememberedByScreen.begin(),
                           m_rememberedByScreen.end(),
                           [&](const auto &kv) { return kv.first == screenId; }),
            m_rememberedByScreen.end());
    }

    void FocusGraph::resetAll()
    {
        m_screenId.clear();
        m_focusedId.clear();
        m_nodes.clear();
        m_rememberedByScreen.clear();
        m_holdAccumSec = 0.0f;
        m_holdConsumed = false;
    }

    const FocusNode *FocusGraph::findNode(const std::string &id) const
    {
        const int idx = findNodeIndex(id);
        return idx >= 0 ? &m_nodes[static_cast<size_t>(idx)] : nullptr;
    }

    int FocusGraph::findNodeIndex(const std::string &id) const
    {
        for (size_t i = 0; i < m_nodes.size(); ++i)
        {
            if (m_nodes[i].id == id)
                return static_cast<int>(i);
        }
        return -1;
    }

    bool FocusGraph::setFocusedId(const std::string &id)
    {
        const FocusNode *node = findNode(id);
        if (!node || !node->enabled)
            return false;
        if (m_focusedId != id)
        {
            m_holdAccumSec = 0.0f;
            m_holdConsumed = false;
        }
        m_focusedId = id;
        for (auto &[scr, rem] : m_rememberedByScreen)
        {
            if (scr == m_screenId)
            {
                rem = id;
                return true;
            }
        }
        m_rememberedByScreen.emplace_back(m_screenId, id);
        return true;
    }

    bool FocusGraph::updateNodeRect(const std::string &id, float x, float y, float w, float h, bool enabled)
    {
        const int idx = findNodeIndex(id);
        if (idx < 0)
            return false;
        FocusNode &n = m_nodes[static_cast<size_t>(idx)];
        n.x = x;
        n.y = y;
        n.w = w;
        n.h = h;
        n.enabled = enabled;
        if (!enabled && m_focusedId == id)
        {
            m_holdAccumSec = 0.0f;
            m_holdConsumed = false;
            m_focusedId.clear();
            for (const FocusNode &cand : m_nodes)
            {
                if (cand.enabled && setFocusedId(cand.id))
                    break;
            }
        }
        return true;
    }

    const FocusNode *FocusGraph::focusedNode() const
    {
        return findNode(m_focusedId);
    }

    bool FocusGraph::move(FocusDir dir)
    {
        const FocusNode *cur = focusedNode();
        if (!cur)
            return false;

        const size_t dIdx = static_cast<size_t>(dir);
        if (!cur->neighbors[dIdx].empty())
        {
            const FocusNode *step = cur;
            std::unordered_set<std::string> visited;
            for (size_t hops = 0; hops < m_nodes.size() && step; ++hops)
            {
                visited.insert(step->id);
                const std::string &nextId = step->neighbors[dIdx];
                if (nextId.empty() || visited.count(nextId) != 0u)
                    break;
                const FocusNode *cand = findNode(nextId);
                if (!cand)
                    break;
                if (cand->enabled)
                    return setFocusedId(cand->id);
                step = cand;
            }
            return false;
        }

        // Spatial fallback when explicit neighbor wasn't wired.
        const float cx = cur->x + cur->w * 0.5f;
        const float cy = cur->y + cur->h * 0.5f;
        const float dirX = (dir == FocusDir::Left) ? -1.0f : (dir == FocusDir::Right ? 1.0f : 0.0f);
        const float dirY = (dir == FocusDir::Up) ? -1.0f : (dir == FocusDir::Down ? 1.0f : 0.0f);

        const FocusNode *best = nullptr;
        float bestScore = std::numeric_limits<float>::max();
        for (const FocusNode &cand : m_nodes)
        {
            if (!cand.enabled || cand.id == cur->id)
                continue;
            const float tx = (cand.x + cand.w * 0.5f) - cx;
            const float ty = (cand.y + cand.h * 0.5f) - cy;
            const float along = tx * dirX + ty * dirY;
            if (along <= 1.0f)
                continue;
            const float perp = std::fabs(tx * (-dirY) + ty * dirX);
            const float score = along + perp * 2.5f;
            if (score < bestScore)
            {
                bestScore = score;
                best = &cand;
            }
        }
        return best ? setFocusedId(best->id) : false;
    }

    bool FocusGraph::handlePointerMove(float x, float y)
    {
        for (const FocusNode &n : m_nodes)
        {
            if (!n.enabled || n.w <= 0.0f || n.h <= 0.0f)
                continue;
            if (x >= n.x && x <= n.x + n.w && y >= n.y && y <= n.y + n.h)
                return setFocusedId(n.id);
        }
        return false;
    }

    FocusActionState FocusGraph::updateConfirm(bool heldNow, bool justPressed, float dtSec)
    {
        FocusActionState st;
        const FocusNode *cur = focusedNode();
        if (!cur || !cur->enabled)
        {
            m_holdAccumSec = 0.0f;
            m_holdConsumed = false;
            return st;
        }
        st.nodeId = cur->id;

        if (!cur->destructive || cur->holdDurationSec <= 0.0f)
        {
            m_holdAccumSec = 0.0f;
            m_holdConsumed = false;
            st.triggered = justPressed;
            return st;
        }

        if (!heldNow)
        {
            m_holdAccumSec = 0.0f;
            m_holdConsumed = false;
            return st;
        }

        if (m_holdConsumed)
        {
            st.holdProgress = 1.0f;
            return st;
        }

        m_holdAccumSec += std::max(0.0f, dtSec);
        st.holding = true;
        st.holdProgress = std::clamp(m_holdAccumSec / cur->holdDurationSec, 0.0f, 1.0f);
        if (m_holdAccumSec >= cur->holdDurationSec)
        {
            m_holdConsumed = true;
            st.triggered = true;
        }
        return st;
    }

    float FocusGraph::holdProgress() const
    {
        const FocusNode *cur = focusedNode();
        if (!cur || !cur->destructive || cur->holdDurationSec <= 0.0f)
            return 0.0f;
        return m_holdConsumed ? 1.0f : std::clamp(m_holdAccumSec / cur->holdDurationSec, 0.0f, 1.0f);
    }

    // ---- HUD Runtime Overlay Lifecycle ----

        static std::string buildFullHudDocumentRml()
        {
            std::string doc = std::string(kHudDocumentRml) + kHudDocumentRmlPart1b + kHudDocumentRmlPart1c + kHudDocumentRmlPart2 + kHudDocumentRmlPart3;
            const size_t styleEnd = doc.find("</style>");
            if (styleEnd != std::string::npos)
            {
                std::string extraCss;
                extraCss += ps2gameui::submenus::statusHelpCss();
                extraCss += ps2gameui::submenus::inventoryCss();
                extraCss += ps2gameui::submenus::dataLibCss();
                doc.insert(styleEnd, extraCss);
            }
            return doc;
        }

    namespace submenus
    {
        void appendXmlEscaped(std::string &out, std::string_view text)
        {
            ::appendXmlEscaped(out, text);
        }

        const char *triRightSrc()
        {
            return ::triRightSrc();
        }

        std::string hdStatusArtPathForCharId(int charId)
        {
            static constexpr const char *kChars[6] = {"yuri", "alice", "zhuzhen", "margarete", "keith", "halley"};
            if (charId < 0 || charId >= 6)
                return {};
            const std::string p = std::string("mem://hd_status_") + kChars[charId] + ".png";
            return ps2gameui::hasVirtualFile(p) ? p : std::string{};
        }

        std::string hdPortraitPathForCharId(int charId)
        {
            static constexpr const char *kChars[6] = {"yuri", "alice", "zhuzhen", "margarete", "keith", "halley"};
            if (charId < 0 || charId >= 6)
                return {};
            const std::string p = std::string("mem://hd_portrait_") + kChars[charId] + ".png";
            return ps2gameui::hasVirtualFile(p) ? p : std::string{};
        }

        std::string resolvePromptIconPath(int actionType, ps2input::PromptDevice dev, const uint8_t *btnMap)
        {
            int effectiveType = actionType;
            if (btnMap && actionType >= 1 && actionType <= 4)
            {
                static constexpr uint8_t kLogicalCodes[4] = {0x0Du, 0x0Eu, 0x0Cu, 0x0Fu};
                const uint8_t targetPhys = kLogicalCodes[actionType - 1];
                for (int slot = 0; slot < 4; ++slot)
                {
                    if (btnMap[slot] == targetPhys)
                    {
                        static constexpr int kSlotToAction[4] = {3, 1, 2, 4}; // 0x0C,0x0D,0x0E,0x0F
                        effectiveType = kSlotToAction[slot];
                        break;
                    }
                }
            }
            return ps2gameui::buttonIconPath(effectiveType, dev);
        }

        std::string buildModalRml(const SubmenuModalHud &modal, ps2input::PromptDevice dev, const uint8_t *btnMap)
        {
            if (!modal.active)
                return {};
            (void)dev;
            (void)btnMap;
            std::string rml = "<div class=\"sub-modal-backdrop\"><div class=\"sub-modal-box\">";
            if (!modal.prompt.empty())
            {
                rml += "<div class=\"sub-modal-prompt\">";
                appendXmlEscaped(rml, modal.prompt);
                rml += "</div>";
            }
            rml += "<div class=\"sub-modal-opts\">";
            for (const auto &opt : modal.options)
            {
                rml += "<div";
                if (!opt.hitId.empty())
                    rml += " id=\"" + opt.hitId + "\"";
                rml += " class=\"sub-modal-opt";
                if (opt.selected) rml += " sel";
                if (!opt.enabled) rml += " dis";
                rml += "\">";
                if (opt.selected)
                {
                    rml += "<img class=\"gwin-tri\" src=\"";
                    rml += triRightSrc();
                    rml += "\"/><span class=\"uf-opt-wrap\">";
                    appendXmlEscaped(rml, opt.label);
                    rml += "<shcanvas class=\"uf-sel\" kind=\"underline\"></shcanvas></span>";
                }
                else
                {
                    appendXmlEscaped(rml, opt.label);
                }
                rml += "</div>";
            }
            rml += "</div></div></div>";
            return rml;
        }

        std::string buildPartyTabsRml(const std::vector<SubmenuPartyTabHud> &tabs,
                                      ps2input::PromptDevice dev,
                                      const uint8_t *btnMap,
                                      bool includeBumpers)
        {
            if (tabs.empty())
                return {};
            (void)btnMap;
            std::string rml = "<div class=\"sub-party-tabs\">";
            if (includeBumpers)
            {
                const std::string l1 = ps2gameui::buttonIconPath(5, dev);
                rml += "<div id=\"sub-tab-l1\" class=\"sub-bumper-btn\">";
                if (!l1.empty())
                    rml += "<img class=\"sub-bumper-img\" src=\"" + l1 + "\"/>";
                else
                    rml += "L1";
                rml += "</div>";
            }
            for (size_t i = 0; i < tabs.size(); ++i)
            {
                const auto &t = tabs[i];
                rml += "<div";
                if (!t.hitId.empty())
                    rml += " id=\"" + t.hitId + "\"";
                rml += " class=\"sub-party-tab";
                if (t.selected) rml += " active";
                if (!t.active) rml += " dis";
                rml += "\">";
                appendXmlEscaped(rml, t.name);
                rml += "</div>";
            }
            if (includeBumpers)
            {
                const std::string r1 = ps2gameui::buttonIconPath(8, dev);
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
    } // namespace submenus

    void init(SDL_Window *window)
    {
        g_hudWindow = window;
        if (!g_hudHasRmlRef)
            g_hudHasRmlRef = acquireRmlHost();
        if (!g_hudHasRmlRef)
            return;

        int w = 1280, h = 720;
        if (window)
            SDL_GetWindowSize(window, &w, &h);
        w = std::max(w, 1);
        h = std::max(h, 1);

        if (!g_hudCtx)
        {
            g_hudCtx = Rml::CreateContext("hud", Rml::Vector2i(w, h));
            if (g_hudCtx)
            {
                g_hudCtx->SetDensityIndependentPixelRatio(std::max(0.5f, static_cast<float>(h) / 720.0f));
                const std::string docRml = buildFullHudDocumentRml();
                g_hudDoc = g_hudCtx->LoadDocumentFromMemory(docRml, "[nova hud]");
                if (g_hudDoc)
                    g_hudDoc->Show();
            }
        }
        resetCachedSignatures();
        prewarmStaticTexturesIfReady();
    }

    void shutdown()
    {
        resetPrewarmedTextures();
        g_hudDrawList.reset();
        g_hudDrawData.Clear();
        g_hudDrawDataValid = false;
        g_hudDrawDataPendingTex = false;
        g_hudDoc = nullptr;
        if (g_hudCtx)
        {
            Rml::RemoveContext("hud");
            g_hudCtx = nullptr;
        }
        if (g_hudHasRmlRef)
        {
            releaseRmlHost();
            g_hudHasRmlRef = false;
        }
        if (g_daggerCursor)
        {
            if (ImGui::GetCurrentContext())
                ImGui::GetIO().ConfigFlags &= ~ImGuiConfigFlags_NoMouseCursorChange;
            SDL_SetCursor(SDL_GetDefaultCursor());
            SDL_DestroyCursor(g_daggerCursor);
            g_daggerCursor = nullptr;
        }
        if (g_daggerCursorSurface)
        {
            SDL_DestroySurface(g_daggerCursorSurface);
            g_daggerCursorSurface = nullptr;
        }
        g_daggerCursorRgba.clear();
        g_gothicFontLoaded = false;
        g_cinzelFontLoaded = false;
        g_cormorantFontLoaded = false;
        g_hudWindow = nullptr;
        {
            std::lock_guard<std::mutex> lock(g_hitRectsMutex);
            g_dialogHitRects.clear();
        }
        resetCachedSignatures();
    }

    void setHudSnapshot(const HudSnapshot &snapshot)
    {
        std::lock_guard<std::mutex> lock(g_snapshotMutex);
        if (snapshotsEqual(g_snapshot, snapshot))
            return;
        g_snapshot = snapshot;
        ++g_snapshotVersion;
    }

    void clearHudSnapshot()
    {
        {
            std::lock_guard<std::mutex> lock(g_hitRectsMutex);
            g_dialogHitRects.clear();
        }
        std::lock_guard<std::mutex> lock(g_snapshotMutex);
        if (!g_snapshot.visible && g_snapshot.dialogText.empty() && g_snapshot.party.empty() && g_snapshot.prompts.empty() &&
            !g_snapshot.commandMenuActive && !g_snapshot.battleMenuOpen && !g_snapshot.judgmentRing.active &&
            g_snapshot.battleBanner.empty() && g_snapshot.battleHint.empty())
            return;
        g_snapshot = HudSnapshot{};
        ++g_snapshotVersion;
    }

    void setHudInputCallback(HudInputCallback cb, void *userData)
    {
        std::lock_guard<std::mutex> lock(g_inputCbMutex);
        g_inputCb = cb;
        g_inputCbUser = userData;
    }

    static void dispatchHudInput(const HudInputEvent &ev)
    {
        HudInputCallback cb = nullptr;
        void *user = nullptr;
        {
            std::lock_guard<std::mutex> lock(g_inputCbMutex);
            cb = g_inputCb;
            user = g_inputCbUser;
        }
        if (cb)
            cb(ev, user);
    }

    void pointerWindowToDp(float winX,
                           float winY,
                           int winW,
                           int winH,
                           int fbW,
                           int fbH,
                           float &outDpX,
                           float &outDpY)
    {
        const float effFbW = (fbW > 0) ? static_cast<float>(fbW) : 1280.0f;
        const float effFbH = (fbH > 0) ? static_cast<float>(fbH) : 720.0f;
        const float baseDip = std::max(0.5f, effFbH / 720.0f);
        const float effWinW = (winW > 0) ? static_cast<float>(winW) : effFbW;
        const float effWinH = (winH > 0) ? static_cast<float>(winH) : effFbH;
        const float physX = winX * (effFbW / effWinW);
        const float physY = winY * (effFbH / effWinH);
        outDpX = physX / baseDip;
        outDpY = physY / baseDip;
    }

    bool handleEvent(const SDL_Event &e)
    {
        if (!ps2post::isNovaUiActive() || !g_hudCtx || !shouldRender())
            return false;

        HudInputEvent ev;
        bool emit = false;
        const ps2input::MouseState ms = ps2input::mouseState();
        const Rml::Vector2i dims = g_hudCtx->GetDimensions();
        int winW = dims.x;
        int winH = dims.y;
        if (g_hudWindow)
            SDL_GetWindowSize(g_hudWindow, &winW, &winH);
        float ptrDpX = 0.0f;
        float ptrDpY = 0.0f;
        pointerWindowToDp(ms.x, ms.y, winW, winH, dims.x, dims.y, ptrDpX, ptrDpY);

        switch (e.type)
        {
        case SDL_EVENT_MOUSE_MOTION:
            setPointerInputMode(true);
            pointerWindowToDp((e.motion.x != 0.0f || e.motion.y != 0.0f) ? e.motion.x : ms.x,
                              (e.motion.x != 0.0f || e.motion.y != 0.0f) ? e.motion.y : ms.y,
                              winW, winH, dims.x, dims.y, ptrDpX, ptrDpY);
            ev.hasPointer = true;
            ev.pointerX = ptrDpX;
            ev.pointerY = ptrDpY;
            ev.confirmHeld = g_confirmHeld;
            emit = true;
            break;
        case SDL_EVENT_MOUSE_BUTTON_DOWN:
            setPointerInputMode(true);
            pointerWindowToDp((e.button.x != 0.0f || e.button.y != 0.0f) ? e.button.x : ms.x,
                              (e.button.x != 0.0f || e.button.y != 0.0f) ? e.button.y : ms.y,
                              winW, winH, dims.x, dims.y, ptrDpX, ptrDpY);
            if (e.button.button == SDL_BUTTON_LEFT)
            {
                ev.hasPointer = true;
                ev.pointerX = ptrDpX;
                ev.pointerY = ptrDpY;
                g_confirmHeld = true;
                ev.confirmHeld = true;
                ev.confirmJustPressed = true;
                ev.isPointerClick = true;
                emit = true;
            }
            else if (e.button.button == SDL_BUTTON_RIGHT)
            {
                ev.hasPointer = true;
                ev.pointerX = ptrDpX;
                ev.pointerY = ptrDpY;
                ev.cancelJustPressed = true;
                ev.isPointerClick = true;
                emit = true;
            }
            break;
        case SDL_EVENT_MOUSE_WHEEL:
            ev.hasPointer = true;
            ev.pointerX = ptrDpX;
            ev.pointerY = ptrDpY;
            ev.wheelDelta = e.wheel.y;
            emit = true;
            break;
        case SDL_EVENT_MOUSE_BUTTON_UP:
            if (e.button.button == SDL_BUTTON_LEFT)
            {
                g_confirmHeld = false;
                ev.confirmHeld = false;
                emit = true;
            }
            break;
        case SDL_EVENT_KEY_DOWN:
            setPointerInputMode(false);
            if (!e.key.repeat)
            {
                switch (e.key.scancode)
                {
                case SDL_SCANCODE_UP: ev.moveDir = static_cast<int>(FocusDir::Up); emit = true; break;
                case SDL_SCANCODE_DOWN: ev.moveDir = static_cast<int>(FocusDir::Down); emit = true; break;
                case SDL_SCANCODE_LEFT: ev.moveDir = static_cast<int>(FocusDir::Left); emit = true; break;
                case SDL_SCANCODE_RIGHT: ev.moveDir = static_cast<int>(FocusDir::Right); emit = true; break;
                case SDL_SCANCODE_RETURN:
                case SDL_SCANCODE_Z:
                    g_confirmHeld = true;
                    ev.confirmHeld = true;
                    ev.confirmJustPressed = true;
                    emit = true;
                    break;
                default: break;
                }
            }
            break;
        case SDL_EVENT_KEY_UP:
            if (e.key.scancode == SDL_SCANCODE_RETURN || e.key.scancode == SDL_SCANCODE_Z)
            {
                g_confirmHeld = false;
                ev.confirmHeld = false;
                emit = true;
            }
            break;
        case SDL_EVENT_GAMEPAD_BUTTON_DOWN:
            setPointerInputMode(false);
            switch (e.gbutton.button)
            {
            case SDL_GAMEPAD_BUTTON_DPAD_UP: ev.moveDir = static_cast<int>(FocusDir::Up); emit = true; break;
            case SDL_GAMEPAD_BUTTON_DPAD_DOWN: ev.moveDir = static_cast<int>(FocusDir::Down); emit = true; break;
            case SDL_GAMEPAD_BUTTON_DPAD_LEFT: ev.moveDir = static_cast<int>(FocusDir::Left); emit = true; break;
            case SDL_GAMEPAD_BUTTON_DPAD_RIGHT: ev.moveDir = static_cast<int>(FocusDir::Right); emit = true; break;
            case SDL_GAMEPAD_BUTTON_SOUTH:
                g_confirmHeld = true;
                ev.confirmHeld = true;
                ev.confirmJustPressed = true;
                emit = true;
                break;
            default: break;
            }
            break;
        case SDL_EVENT_GAMEPAD_BUTTON_UP:
            if (e.gbutton.button == SDL_GAMEPAD_BUTTON_SOUTH)
            {
                g_confirmHeld = false;
                ev.confirmHeld = false;
                emit = true;
            }
            break;
        default:
            break;
        }
        if (emit)
            dispatchHudInput(ev);
        // Phase 1 HUD overlay intentionally yields all events to gameplay input and pause menu.
        return false;
    }

    bool shouldRender()
    {
        if (!ps2post::isNovaUiActive())
            return false;
        std::lock_guard<std::mutex> lock(g_snapshotMutex);
        return g_snapshot.visible;
    }

    void renderFrame(float width, float height, float vpX, float vpY, float vpW, float vpH)
    {
        g_hudDrawDataValid = false;
        g_hudDrawDataPendingTex = false;
        drainPendingTextureInvalidations();

        const uint64_t nowNs = SDL_GetTicksNS();
        const float dtSec = (g_lastFrameStepNs > 0u && nowNs > g_lastFrameStepNs)
                                ? std::clamp(static_cast<float>(nowNs - g_lastFrameStepNs) / 1e9f, 0.0f, 0.25f)
                                : (1.0f / 60.0f);
        g_lastFrameStepNs = nowNs;
        g_renderTimeSec = std::fmod(g_renderTimeSec + dtSec, 3600.0f);

        prewarmStaticTexturesIfReady();

        if (!shouldRender())
        {
            if (g_renderInterface && g_renderInterface->hasPendingTextureOps())
            {
                g_renderInterface->syncPlatformTextures();
                g_hudDrawData.Clear();
                g_hudDrawData.Valid = true;
                g_hudDrawData.DisplayPos = ImVec2(0.0f, 0.0f);
                g_hudDrawData.DisplaySize = ImVec2(width, height);
                g_hudDrawData.FramebufferScale = ImVec2(1.0f, 1.0f);
                g_hudDrawData.OwnerViewport = ImGui::GetCurrentContext() ? ImGui::GetMainViewport() : nullptr;
                g_hudDrawData.Textures = ImGui::GetCurrentContext() ? &ImGui::GetPlatformIO().Textures : nullptr;
                g_hudDrawDataPendingTex = (g_hudDrawData.Textures != nullptr && g_hudDrawData.OwnerViewport != nullptr);
            }
            return;
        }
        if (g_confirmHeld)
        {
            HudInputEvent stepEv;
            stepEv.confirmHeld = true;
            stepEv.dtSec = dtSec;
            dispatchHudInput(stepEv);
        }
        if (!g_hudCtx && g_hudWindow)
            init(g_hudWindow);
        if (!g_hudCtx || !g_hudDoc)
            return;

        HudSnapshot snap;
        {
            std::lock_guard<std::mutex> lock(g_snapshotMutex);
            snap = g_snapshot;
        }
        const int promptChoice = ps2post::uiPromptMode.load(std::memory_order_relaxed);
        const ps2input::PromptDevice promptDev = ps2input::resolvedPromptDevice(promptChoice);
        const int scalePct = ps2post::clampUiTextScalePct(ps2post::uiTextScalePct.load(std::memory_order_relaxed));
        const bool hc = ps2post::uiHighContrast.load(std::memory_order_relaxed);
        const bool subBg = ps2post::uiSubtitleBg.load(std::memory_order_relaxed);
        const bool cb = ps2post::uiColorblindSymbols.load(std::memory_order_relaxed);
        const bool pt = isPtLanguage();

        renderHudContextToDrawList(width, height, snap, promptDev, scalePct, hc, subBg, cb, pt, true,
                                   vpX, vpY, vpW, vpH);
    }

    ImDrawData *drawData()
    {
        if ((g_hudDrawDataValid && g_hudDrawData.TotalVtxCount > 0) || g_hudDrawDataPendingTex)
            return &g_hudDrawData;
        return nullptr;
    }

    void setJudgmentRingShaderDrawFn(JudgmentRingShaderDrawFn fn, void *userData)
    {
        g_ringShaderDrawFn = fn;
        g_ringShaderUserData = userData;
    }

    bool renderSnapshotForTest(const HudSnapshot &snapshot,
                               float width,
                               float height,
                               size_t *outVtxCount,
                               size_t *outCmdCount,
                               float vpX,
                               float vpY,
                               float vpW,
                               float vpH)
    {
        drainPendingTextureInvalidations();
        bool tempOwned = false;
        if (!g_hudCtx)
        {
            if (!acquireRmlHost())
                return false;
            tempOwned = true;
            g_hudCtx = Rml::CreateContext("hud-test", Rml::Vector2i(std::max(1, static_cast<int>(width)),
                                                                     std::max(1, static_cast<int>(height))));
            if (!g_hudCtx)
            {
                releaseRmlHost();
                return false;
            }
            const std::string docRml = buildFullHudDocumentRml();
            g_hudDoc = g_hudCtx->LoadDocumentFromMemory(docRml, "[nova hud test]");
            if (g_hudDoc)
                g_hudDoc->Show();
        }
        const int scalePct = ps2post::clampUiTextScalePct(ps2post::uiTextScalePct.load(std::memory_order_relaxed));
        const ps2input::PromptDevice dev =
            ps2input::resolvedPromptDevice(ps2post::uiPromptMode.load(std::memory_order_relaxed));
        const bool hc = ps2post::uiHighContrast.load(std::memory_order_relaxed);
        const bool subBg = ps2post::uiSubtitleBg.load(std::memory_order_relaxed);
        const bool cb = ps2post::uiColorblindSymbols.load(std::memory_order_relaxed);

        g_testForceSettled = true;
        const bool ok = renderHudContextToDrawList(width, height, snapshot, dev, scalePct, hc, subBg, cb, true, false,
                                                   vpX, vpY, vpW, vpH);
        g_testForceSettled = false;
        if (outVtxCount)
            *outVtxCount = static_cast<size_t>(g_hudDrawData.TotalVtxCount);
        if (outCmdCount)
            *outCmdCount = g_hudDrawList ? static_cast<size_t>(g_hudDrawList->CmdBuffer.Size) : 0u;

        if (tempOwned)
        {
            resetPrewarmedTextures();
            g_hudDrawList.reset();
            g_hudDrawData.Clear();
            g_hudDrawDataValid = false;
            g_hudDrawDataPendingTex = false;
            g_hudDoc = nullptr;
            Rml::RemoveContext("hud-test");
            g_hudCtx = nullptr;
            releaseRmlHost();
            if (g_rmlHostRefs == 0)
                freeTextures();
            resetCachedSignatures();
        }
        return ok;
    }
} // namespace ps2gameui
