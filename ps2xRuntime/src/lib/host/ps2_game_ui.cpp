#include "ps2_game_ui.h"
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

    void appendNineSliceMesh(Rml::Mesh &mesh,
                             float w,
                             float h,
                             float cornerPx,
                             float uvMargin,
                             Rml::ColourbPremultiplied col)
    {
        if (w <= 1.0f || h <= 1.0f)
            return;
        const float c = std::min({cornerPx, w * 0.36f, h * 0.36f});
        const float cw = c;
        const float ch = c;
        const float xs[4] = {0.0f, cw, w - cw, w};
        const float ys[4] = {0.0f, ch, h - ch, h};
        const float us[4] = {0.0f, uvMargin, 1.0f - uvMargin, 1.0f};
        const float vs[4] = {0.0f, uvMargin, 1.0f - uvMargin, 1.0f};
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
                if (hasWash)
                    texPath = "mem://sh_wash_grain.png";
                appendMultiStopMesh(mesh, sz.x, sz.y, true,
                                    {{0.00f, {6, 6, 8, 0}},
                                     {0.11f, {8, 8, 12, 184}},
                                     {0.88f, {7, 7, 10, 198}},
                                     {1.00f, {6, 6, 8, 32}}},
                                    opacity);
                break;
            case Preset::DialogBandSubBg:
                if (hasWash)
                    texPath = "mem://sh_wash_grain.png";
                appendMultiStopMesh(mesh, sz.x, sz.y, true,
                                    {{0.00f, {4, 4, 6, 0}},
                                     {0.10f, {4, 4, 7, 214}},
                                     {0.89f, {4, 4, 7, 226}},
                                     {1.00f, {4, 4, 6, 44}}},
                                    opacity);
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
                if (hasWash)
                    texPath = "mem://sh_wash_grain.png";
                appendMultiStopMesh(mesh, sz.x, sz.y, false,
                                    {{0.00f, {52, 44, 36, 0}},
                                     {0.14f, {78, 66, 54, 226}},
                                     {0.86f, {112, 96, 78, 232}},
                                     {1.00f, {112, 96, 78, 0}}},
                                    opacity);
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
                if (hasWash)
                    texPath = "mem://sh_wash_grain.png";
                appendMultiStopMesh(mesh, sz.x, sz.y, true,
                                    {{0.00f, {132, 114, 92, 226}},
                                     {0.55f, {78, 66, 51, 216}},
                                     {0.88f, {26, 21, 16, 192}},
                                     {1.00f, {18, 15, 12, 0}}},
                                    opacity);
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
                if (hasWinFrame)
                {
                    texPath = "mem://sh_winframe_hd.png";
                    appendHollowShadow(shadowMesh, sz.x, sz.y, opacity);
                    appendNineSliceMesh(mesh, sz.x, sz.y, 6.5f, 0.117f, premulCol(255, 250, 240, 248, opacity));
                }
                break;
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
                changed.count("cb") || changed.count("hc"))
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
        }

    private:
        void renderPortrait(Rml::RenderManager &rm, Rml::Vector2f pos, Rml::Vector2f sz)
        {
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

            const bool hasRingArt = ps2gameui::hasVirtualFile("mem://sh_ring_dial.png") &&
                                    ps2gameui::hasVirtualFile("mem://sh_ring_hub.png");
            if (hasRingArt)
            {
                if (!m_ringDialTexSource)
                    m_ringDialTexSource = std::make_unique<Rml::TextureSource>("mem://sh_ring_dial.png", "");
                if (!m_ringHubTexSource)
                    m_ringHubTexSource = std::make_unique<Rml::TextureSource>("mem://sh_ring_hub.png", "");
            }
            Rml::Texture dialRmlTex = (hasRingArt && m_ringDialTexSource) ? m_ringDialTexSource->GetTexture(rm) : Rml::Texture{};
            Rml::Texture hubRmlTex = (hasRingArt && m_ringHubTexSource) ? m_ringHubTexSource->GetTexture(rm) : Rml::Texture{};
            if (dialRmlTex)
                (void)dialRmlTex.GetDimensions();
            if (hubRmlTex)
                (void)hubRmlTex.GetDimensions();
            ImTextureData *dialImgTex = (hasRingArt && g_renderInterface) ? g_renderInterface->findTextureBySource("mem://sh_ring_dial.png") : nullptr;
            ImTextureData *hubImgTex = (hasRingArt && g_renderInterface) ? g_renderInterface->findTextureBySource("mem://sh_ring_hub.png") : nullptr;

            const float cx = 0.5f * sz.x;
            const float cy = 0.5f * sz.y;
            const float R = std::min(sz.x, sz.y) * 0.415f;
            const float pitchDeg = 46.0f;
            const float pitchRad = pitchDeg * (3.14159265f / 180.0f);
            const float tiltY = std::cos(pitchRad);
            const float sinP = std::sin(pitchRad);
            const float camD = 3.2f;
            const float rotRad = -8.0f * (3.14159265f / 180.0f);
            const float cosR = std::cos(rotRad);
            const float sinR = std::sin(rotRad);

            auto projectNorm = [&](float nx, float ny, float radScale = 1.0f, float offY = 0.0f) -> Rml::Vector2f {
                float sx = nx;
                float sy = ny * tiltY;
                if (dialRmlTex)
                {
                    const float denom = camD + ny * sinP;
                    sx = (nx * camD) / denom;
                    sy = (sy * camD) / denom;
                }
                return {cx + (sx * cosR - sy * sinR) * (R * radScale),
                        cy + (sx * sinR + sy * cosR) * (R * radScale) + offY};
            };

            auto ringPt = [&](float r, float degClockwiseFromTop, float offY = 0.0f) -> Rml::Vector2f {
                const float rad = (degClockwiseFromTop - 90.0f) * (3.14159265f / 180.0f);
                const float n = r / std::max(1.0f, R);
                return projectNorm(n * std::cos(rad), n * std::sin(rad), 1.0f, offY);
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

            // Hardware Vulkan shader path (dynamic glow arcs, comet sweep, runes, shockwave, shatter)
            if (g_ringShaderDrawFn && g_renderInterface && dialImgTex && hubImgTex)
            {
                if (m_dirty || m_lastSize != sz || m_lastRingShaderShadow)
                {
                    m_lastSize = sz;
                    m_lastRingShaderShadow = false;
                    m_dirty = false;
                    Rml::Mesh shadowAnchor;
                    addAnnulus(shadowAnchor, 0.0f, R * 0.96f, {0, 0, 0, 56}, {0, 0, 0, 0}, sz.y * 0.04f);
                    m_geoShadow = shadowAnchor ? rm.MakeGeometry(std::move(shadowAnchor)) : Rml::Geometry{};
                }
                if (m_geoShadow)
                    m_geoShadow.Render(pos);

                ps2gameui::JudgmentRingShaderParams params;
                params.cx = pos.x + cx;
                params.cy = pos.y + cy;
                params.radius = R;
                params.pitchDeg = pitchDeg;
                params.rotRad = rotRad;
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
                return;
            }
            m_lastRingShaderShadow = true;

            // Textured tilted fallback (SDL / headless test when shader callback is unbound)
            uint64_t zonesSig = hashCombine(1u, (cb ? 1u : 0u) | (dialRmlTex ? 2u : 0u));
            zonesSig = hashCombine(zonesSig, static_cast<uint64_t>(ring.zones.size()));
            for (const auto &z : ring.zones)
            {
                zonesSig = hashCombine(zonesSig, z.isStrike ? 1u : 0u);
                zonesSig = hashCombine(zonesSig, static_cast<uint64_t>(std::llround(z.startDeg * 20.0f)));
                zonesSig = hashCombine(zonesSig, static_cast<uint64_t>(std::llround(z.sweepDeg * 20.0f)));
            }
            uint64_t overlaySig = hashCombine(1u, static_cast<uint64_t>(std::llround(ring.pointerDeg * 20.0f)));
            overlaySig = hashCombine(overlaySig, static_cast<uint64_t>(std::llround(ring.sweepTrailDeg * 10.0f)));
            overlaySig = hashCombine(overlaySig, (ring.hitFlash ? 1u : 0u) | (ring.missFlash ? 2u : 0u) | (hubRmlTex ? 4u : 0u));

            const bool staticDirty = m_dirty || m_lastSize != sz || m_lastCb != cb || m_lastRingZonesSig != zonesSig;
            if (staticDirty)
            {
                m_lastSize = sz;
                m_lastCb = cb;
                m_lastRingZonesSig = zonesSig;
                m_dirty = false;

                Rml::Mesh meshShadow;
                Rml::Mesh meshDial;
                Rml::Mesh meshZones;

                if (dialRmlTex)
                {
                    const auto addTiltedQuad = [&](Rml::Mesh &dst, float radScale, Rml::ColourbPremultiplied c, float offY) {
                        constexpr int kG = 6;
                        const int base = static_cast<int>(dst.vertices.size());
                        for (int gy = 0; gy <= kG; ++gy)
                        {
                            const float v = static_cast<float>(gy) / kG;
                            const float ly = v * 2.0f - 1.0f;
                            for (int gx = 0; gx <= kG; ++gx)
                            {
                                const float u = static_cast<float>(gx) / kG;
                                const float lx = u * 2.0f - 1.0f;
                                dst.vertices.push_back({projectNorm(lx, ly, radScale, offY), c, {u, v}});
                            }
                        }
                        for (int gy = 0; gy < kG; ++gy)
                        {
                            for (int gx = 0; gx < kG; ++gx)
                            {
                                const int v00 = base + gy * (kG + 1) + gx;
                                dst.indices.push_back(v00);
                                dst.indices.push_back(v00 + 1);
                                dst.indices.push_back(v00 + (kG + 1) + 1);
                                dst.indices.push_back(v00);
                                dst.indices.push_back(v00 + (kG + 1) + 1);
                                dst.indices.push_back(v00 + (kG + 1));
                            }
                        }
                    };
                    addTiltedQuad(meshShadow, 1.02f, premulCol(0, 0, 0, 145), sz.y * 0.045f);
                    addTiltedQuad(meshDial, 1.0f, premulCol(255, 255, 255, 255), 0.0f);
                }
                else
                {
                    constexpr int kSegs = 64;
                    const float step = 360.0f / kSegs;
                    addAnnulus(meshDial, 0.0f, R * 1.04f, {0, 0, 0, 175}, {0, 0, 0, 0}, sz.y * 0.045f);
                    addAnnulus(meshDial, 0.0f, R * 0.90f, {16, 14, 12, 120}, {12, 10, 8, 165});
                    for (int i = 0; i < kSegs; ++i)
                    {
                        const float d0 = i * step;
                        const float d1 = (i + 1) * step;
                        const float light0 = 0.5f + 0.5f * std::sin((d0 - 125.0f) * 3.14159265f / 180.0f);
                        const float light1 = 0.5f + 0.5f * std::sin((d1 - 125.0f) * 3.14159265f / 180.0f);
                        const auto rimC0 = lerpColourb({74, 63, 43, 255}, {234, 226, 208, 255}, light0);
                        const auto rimC1 = lerpColourb({74, 63, 43, 255}, {234, 226, 208, 255}, light1);
                        const int base = static_cast<int>(meshDial.vertices.size());
                        meshDial.vertices.push_back({ringPt(R * 0.85f, d0), rimC0.ToPremultiplied(), {0.f, 0.f}});
                        meshDial.vertices.push_back({ringPt(R * 0.98f, d0), rimC0.ToPremultiplied(), {0.f, 0.f}});
                        meshDial.vertices.push_back({ringPt(R * 0.98f, d1), rimC1.ToPremultiplied(), {0.f, 0.f}});
                        meshDial.vertices.push_back({ringPt(R * 0.85f, d1), rimC1.ToPremultiplied(), {0.f, 0.f}});
                        meshDial.indices.push_back(base + 0);
                        meshDial.indices.push_back(base + 1);
                        meshDial.indices.push_back(base + 2);
                        meshDial.indices.push_back(base + 0);
                        meshDial.indices.push_back(base + 2);
                        meshDial.indices.push_back(base + 3);
                    }
                    addAnnulus(meshDial, R * 0.72f, R * 0.75f, {35, 29, 21, 240}, {35, 29, 21, 240});
                }

                for (const auto &z : ring.zones)
                {
                    if (z.sweepDeg <= 0.1f)
                        continue;
                    const int segs = std::max(3, static_cast<int>(std::ceil(z.sweepDeg / 6.0f)));
                    const float dStep = z.sweepDeg / segs;
                    const Rml::Colourb c = z.isStrike
                                               ? (cb ? Rml::Colourb(255, 68, 128, 244) : Rml::Colourb(255, 32, 24, 242))
                                               : (cb ? Rml::Colourb(64, 198, 255, 224) : Rml::Colourb(224, 152, 64, 226));
                    const Rml::Colourb cDark = {31, 20, 6, 220};
                    const float rIn = R * (dialRmlTex ? 0.51f : 0.58f);
                    const float rOut = R * (dialRmlTex ? 0.70f : 0.88f);
                    Rml::Mesh &dst = dialRmlTex ? meshZones : meshDial;
                    for (int s = 0; s < segs; ++s)
                    {
                        const float a0 = z.startDeg + s * dStep;
                        const float a1 = z.startDeg + (s + 1) * dStep;
                        const int base = static_cast<int>(dst.vertices.size());
                        dst.vertices.push_back({ringPt(rIn, a0), lerpColourb(cDark, c, 0.75f).ToPremultiplied(), {0.f, 0.f}});
                        dst.vertices.push_back({ringPt(rOut, a0), c.ToPremultiplied(), {0.f, 0.f}});
                        dst.vertices.push_back({ringPt(rOut, a1), c.ToPremultiplied(), {0.f, 0.f}});
                        dst.vertices.push_back({ringPt(rIn, a1), lerpColourb(cDark, c, 0.75f).ToPremultiplied(), {0.f, 0.f}});
                        dst.indices.push_back(base + 0);
                        dst.indices.push_back(base + 1);
                        dst.indices.push_back(base + 2);
                        dst.indices.push_back(base + 0);
                        dst.indices.push_back(base + 2);
                        dst.indices.push_back(base + 3);
                    }
                }
                m_geoShadow = meshShadow ? rm.MakeGeometry(std::move(meshShadow)) : Rml::Geometry{};
                m_geoMain = meshDial ? rm.MakeGeometry(std::move(meshDial)) : Rml::Geometry{};
                m_geoRingZones = meshZones ? rm.MakeGeometry(std::move(meshZones)) : Rml::Geometry{};
            }

            if (staticDirty || m_lastRingOverlaySig != overlaySig)
            {
                m_lastRingOverlaySig = overlaySig;
                Rml::Mesh meshOverlay;
                const float trail = std::clamp(ring.sweepTrailDeg, 4.0f, 90.0f);
                constexpr int kTrailSegs = 12;
                const uint8_t trR = ring.missFlash ? 255u : (ring.hitFlash ? 235u : 64u);
                const uint8_t trG = ring.missFlash ? 72u : 255u;
                const uint8_t trB = ring.missFlash ? 64u : (ring.hitFlash ? 190u : 148u);
                for (int t = 0; t < kTrailSegs; ++t)
                {
                    const float f0 = static_cast<float>(t) / kTrailSegs;
                    const float f1 = static_cast<float>(t + 1) / kTrailSegs;
                    const float d0 = ring.pointerDeg - trail * (1.0f - f0);
                    const float d1 = ring.pointerDeg - trail * (1.0f - f1);
                    const auto ca = toStopPremul({trR, trG, trB, static_cast<uint8_t>(std::lround(f0 * 195.0f))}, 1.0f);
                    const auto cbCol = toStopPremul({trR, trG, trB, static_cast<uint8_t>(std::lround(f1 * 225.0f))}, 1.0f);
                    const int base = static_cast<int>(meshOverlay.vertices.size());
                    meshOverlay.vertices.push_back({{cx, cy}, premulCol(trR, trG, trB, 220), {0.f, 0.f}});
                    meshOverlay.vertices.push_back({ringPt(R * 0.90f, d0), ca, {0.f, 0.f}});
                    meshOverlay.vertices.push_back({ringPt(R * 0.90f, d1), cbCol, {0.f, 0.f}});
                    meshOverlay.indices.push_back(base + 0);
                    meshOverlay.indices.push_back(base + 1);
                    meshOverlay.indices.push_back(base + 2);
                }
                {
                    const int base = static_cast<int>(meshOverlay.vertices.size());
                    const auto cTip = ring.hitFlash ? premulCol(255, 255, 210, 255)
                                      : ring.missFlash ? premulCol(255, 80, 70, 255)
                                                       : premulCol(190, 255, 224, 255);
                    meshOverlay.vertices.push_back({ringPt(0.0f, ring.pointerDeg - 1.5f), cTip, {0.f, 0.f}});
                    meshOverlay.vertices.push_back({ringPt(R * 0.96f, ring.pointerDeg - 1.2f), cTip, {0.f, 0.f}});
                    meshOverlay.vertices.push_back({ringPt(R * 0.96f, ring.pointerDeg + 1.2f), cTip, {0.f, 0.f}});
                    meshOverlay.indices.push_back(base + 0);
                    meshOverlay.indices.push_back(base + 1);
                    meshOverlay.indices.push_back(base + 2);
                }
                if (!hubRmlTex)
                {
                    addAnnulus(meshOverlay, 0.0f, R * 0.11f, {235, 200, 110, 255}, {217, 180, 90, 255});
                    addAnnulus(meshOverlay, R * 0.10f, R * 0.125f, {30, 21, 8, 255}, {30, 21, 8, 255});
                }
                m_geoOverlay = meshOverlay ? rm.MakeGeometry(std::move(meshOverlay)) : Rml::Geometry{};
                Rml::Mesh hubMesh;
                if (hubRmlTex)
                {
                    const auto wc = premulCol(255, 255, 255, 255);
                    constexpr int kHg = 4;
                    for (int gy = 0; gy <= kHg; ++gy)
                    {
                        const float v = static_cast<float>(gy) / kHg;
                        const float ly = v * 2.0f - 1.0f;
                        for (int gx = 0; gx <= kHg; ++gx)
                        {
                            const float u = static_cast<float>(gx) / kHg;
                            const float lx = u * 2.0f - 1.0f;
                            hubMesh.vertices.push_back({projectNorm(lx * 0.215f, ly * 0.215f), wc, {u, v}});
                        }
                    }
                    for (int gy = 0; gy < kHg; ++gy)
                    {
                        for (int gx = 0; gx < kHg; ++gx)
                        {
                            const int v00 = gy * (kHg + 1) + gx;
                            hubMesh.indices.push_back(v00);
                            hubMesh.indices.push_back(v00 + 1);
                            hubMesh.indices.push_back(v00 + (kHg + 1) + 1);
                            hubMesh.indices.push_back(v00);
                            hubMesh.indices.push_back(v00 + (kHg + 1) + 1);
                            hubMesh.indices.push_back(v00 + (kHg + 1));
                        }
                    }
                }
                m_geoRingHub = hubMesh ? rm.MakeGeometry(std::move(hubMesh)) : Rml::Geometry{};
            }

            if (dialRmlTex)
            {
                if (m_geoShadow)
                    m_geoShadow.Render(pos, dialRmlTex);
                if (m_geoMain)
                    m_geoMain.Render(pos, dialRmlTex);
                if (m_geoRingZones)
                    m_geoRingZones.Render(pos);
            }
            else if (m_geoMain)
            {
                m_geoMain.Render(pos);
            }
            if (m_geoOverlay)
                m_geoOverlay.Render(pos);
            if (hubRmlTex && m_geoRingHub)
                m_geoRingHub.Render(pos, hubRmlTex);
        }

        Rml::String m_src;
        std::unique_ptr<Rml::TextureSource> m_texSource;
        std::unique_ptr<Rml::TextureSource> m_trackTexSource;
        std::unique_ptr<Rml::TextureSource> m_fillTexSource;
        std::unique_ptr<Rml::TextureSource> m_maliceTexSource;
        std::unique_ptr<Rml::TextureSource> m_ringDialTexSource;
        std::unique_ptr<Rml::TextureSource> m_ringHubTexSource;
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

/* ================= 1. DIALOGO ================= */
#dialog-stage {
  position: absolute;
  left: 0;
  top: 0;
  right: 0;
  bottom: 0;
  z-index: 4;
}
#dialog-stage.hidden { display: none; }

#dialog-portrait-box {
  position: absolute;
  bottom: 4.5%;
  z-index: 5;
}
#dialog-portrait-box.hidden { display: none; }
#dialog-portrait-canvas {
  display: block;
  width: 100%;
  height: 100%;
}
.ar-16-9 #dialog-portrait-box.pos-left  { left: 5%; }
.ar-16-9 #dialog-portrait-box.pos-right { right: 5%; }
.ar-4-3  #dialog-portrait-box.pos-left  { left: 4.8%; }
.ar-4-3  #dialog-portrait-box.pos-right { right: 4.8%; }

#dialog-band {
  position: absolute;
  bottom: 4.5%;
  min-height: 14%;
  z-index: 4;
  decorator: sh-fx(dialog-band);
}
#dialog-band.with-choices { min-height: 20%; }
#hud-viewport.subbg #dialog-band { decorator: sh-fx(dialog-band-subbg); }
#hud-viewport.hc #dialog-band    { decorator: sh-fx(dialog-band-hc); }

.ar-16-9 #dialog-band.band-p-left  { left: 19.5%; right: 6.5%; padding: 1.2% 2.4% 1.6% 3.2%; }
.ar-16-9 #dialog-band.band-p-right { left: 6.5%; right: 19.5%; padding: 1.2% 3.2% 1.6% 2.4%; }
.ar-16-9 #dialog-band.band-p-none  { left: 9%; right: 9%; padding: 1.2% 2.8% 1.6% 2.8%; }
.ar-4-3  #dialog-band.band-p-left  { left: 22.0%; right: 4.0%; padding: 1.4% 2.6% 1.8% 3.4%; }
.ar-4-3  #dialog-band.band-p-right { left: 4.0%; right: 22.0%; padding: 1.4% 3.4% 1.8% 2.6%; }
.ar-4-3  #dialog-band.band-p-none  { left: 6%; right: 6%; padding: 1.4% 3.0% 1.8% 3.0%; }
#dialog-band.info-box              { left: 10%; right: 10%; bottom: 6%; padding: 1.4% 3.0%; }

#dialog-head { margin-bottom: 0.22em; }
#dialog-head.hidden { display: none; }

#speaker-name {
  display: inline;
  color: #36f0d8;
  font-family: ShSerif;
  font-weight: bold;
  font-size: 1.14em;
  letter-spacing: 0.3dp;
  font-effect: shadow(2px 2px #000000);
}
#speaker-name.danger { color: #ff7870; }
#hud-viewport.hc #speaker-name { color: #4fffc7; }
#hud-viewport.hc #speaker-name.danger { color: #ff6666; }

#dialog-text {
  color: #eaeaea;
  font-size: 1.14em;
  line-height: 1.32;
  letter-spacing: -0.15dp;
  font-effect: shadow(2px 2px #000000);
}
#hud-viewport.hc #dialog-text { color: #ffffff; }

#dialog-choices {
  display: block;
  margin-top: 0.45em;
  margin-left: 4%;
}
#dialog-choices.hidden { display: none; }

.choice-item {
  position: relative;
  display: block;
  margin-bottom: 0.16em;
  color: #eaeaea;
  font-size: 0.96em;
  line-height: 1.30;
  font-effect: shadow(2px 2px #000000);
}
.choice-item.active {
  color: #4fffc7;
  font-weight: bold;
}
.choice-item.disabled { color: #8c877f; }

.choice-cursor {
  display: inline-block;
  width: 1.15em;
  margin-right: 0.25em;
  text-align: center;
}
.tri-right-img {
  display: inline-block;
  width: 1.22em;
  height: 1.12em;
  vertical-align: middle;
}

#dialog-footer {
  position: absolute;
  right: 2.2%;
  bottom: 12%;
  min-width: 24dp;
  min-height: 22dp;
}
#dialog-footer.hidden { display: none; }
#dialog-keywait {
  display: flex;
  flex-direction: row;
  align-items: center;
  justify-content: center;
  min-width: 24dp;
  min-height: 22dp;
}
.tri-down-img {
  display: block;
  width: 1.26em;
  height: 1.12em;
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

/* ================= 2. MENU PRINCIPAL ================= */
#menu-stage {
  position: absolute;
  left: 0;
  top: 0;
  right: 0;
  bottom: 0;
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
  decorator: sh-fx(menu-vignette);
}
#hud-viewport.hc #menu-vignette { decorator: sh-fx(menu-vignette-hc); }

#menu-title {
  position: absolute;
  left: 3.8%;
  top: 2.4%;
  z-index: 4;
  color: #38f2e6;
  font-family: ShSerif;
  font-style: italic;
  font-weight: bold;
  font-size: 2.70em;
  letter-spacing: 0.8dp;
  font-effect: shadow(2px 2px #000000);
}

#menu-party {
  position: absolute;
  left: 0;
  top: 0;
  right: 0;
  bottom: 0;
  z-index: 4;
}
.menu-party-card {
  position: absolute;
  display: flex;
  flex-direction: row;
  align-items: flex-start;
}
.ar-16-9 .menu-party-card { width: 32%; }
.ar-4-3  .menu-party-card { width: 34%; }
.menu-slot-0 { left: 3.5%; top: 15.5%; }
.ar-16-9 .menu-slot-1 { left: 36.0%; top: 15.5%; }
.ar-4-3  .menu-slot-1 { left: 34.5%; top: 15.5%; }
.menu-slot-2 { left: 3.5%; top: 48.5%; }
.ar-16-9 .menu-slot-3 { left: 36.0%; top: 48.5%; }
.ar-4-3  .menu-slot-3 { left: 34.5%; top: 48.5%; }

.menu-portrait-holder { flex: 0 0 auto; }
.menu-portrait-canvas { display: block; width: 100%; height: 100%; }

.menu-party-stats {
  color: #eaeaea;
  font-size: 1.46em;
  line-height: 1.24;
  padding-top: 1.2%;
  margin-left: 3.5%;
  white-space: nowrap;
  font-effect: shadow(2px 2px #000000);
}
.menu-char-name { color: #ffffff; font-weight: bold; }

#menu-parchment-wrap {
  position: absolute;
  right: 0;
  top: 0;
  bottom: 0;
  z-index: 4;
}
.ar-16-9 #menu-parchment-wrap { width: 31%; }
.ar-4-3  #menu-parchment-wrap { width: 34%; }

#menu-parchment-mesh {
  position: absolute;
  left: 0;
  top: 0;
  right: 0;
  bottom: 0;
}

#menu-parchment-content {
  position: absolute;
  left: 0;
  top: 0;
  right: 0;
  bottom: 0;
}

#menu-items {
  position: absolute;
  left: 22%;
  right: 4%;
  top: 3.0%;
  display: flex;
  flex-direction: column;
  gap: 0.14em;
}
#menu-items.sparse { gap: 0.36em; }

.menu-cmd-row {
  position: relative;
  display: block;
  font-size: 1.58em;
  color: #eaeaea;
  white-space: nowrap;
  font-effect: shadow(2px 2px #000000);
}
.menu-cmd-row.active {
  color: #4af6e8;
  font-weight: bold;
}
.menu-cmd-row.disabled { color: #8c877f; }
.menu-tri-edge {
  position: absolute;
  left: -17%;
  top: 0.04em;
  width: 1.48em;
  height: 1.38em;
}

#menu-pager {
  position: absolute;
  right: 6%;
  top: 68.5%;
  color: #eaeaea;
  font-size: 1.30em;
  white-space: nowrap;
  font-effect: shadow(2px 2px #000000);
}
#menu-pager.hidden { display: none; }
.pager-arrow-img {
  display: inline-block;
  width: 1.22em;
  height: 1.22em;
  vertical-align: middle;
  margin: 0dp 3dp;
}

#menu-economy {
  position: absolute;
  left: 19%;
  right: 5%;
  bottom: 3.5%;
  font-size: 1.26em;
  color: #eaeaea;
  line-height: 1.32;
  font-effect: shadow(2px 2px #000000);
}
.econ-row {
  display: flex;
  flex-direction: row;
  justify-content: space-between;
}
.econ-row span { display: block; }

#menu-footer-note {
  position: absolute;
  left: 3.8%;
  bottom: 3.2%;
  width: 62%;
  z-index: 4;
  font-size: 1.24em;
  color: #eaeaea;
  line-height: 1.30;
  font-effect: shadow(2px 2px #000000);
}
.note-hdr { margin-bottom: 0.15em; }

/* ================= 3. BATALHA ================= */
#battle-stage {
  position: absolute;
  left: 0;
  top: 0;
  right: 0;
  bottom: 0;
  z-index: 2;
}
#battle-stage.hidden { display: none; }

#btl-banner {
  position: absolute;
  right: 3%;
  top: 3.5%;
  padding: 0.7% 2%;
  text-align: center;
  color: #eaeaea;
  font-size: 0.96em;
  z-index: 4;
  font-effect: shadow(2px 2px #000000);
  decorator: sh-fx(btl-banner);
}
.ar-16-9 #btl-banner { width: 28%; }
.ar-4-3  #btl-banner { width: 34%; }
#hud-viewport.hc #btl-banner { decorator: sh-fx(btl-banner-hc); color: #ffffff; }
#btl-banner.hidden { display: none; }

#btl-cmd-box {
  position: absolute;
  top: 40%;
  padding: 1.0% 1.5%;
  z-index: 4;
  display: block;
  decorator: sh-fx(btl-cmd);
}
.ar-16-9 #btl-cmd-box { left: 13%; width: 20%; }
.ar-4-3  #btl-cmd-box { left: 14%; width: 25%; }
#hud-viewport.hc #btl-cmd-box { decorator: sh-fx(btl-cmd-hc); }
#btl-cmd-box.dimmed { opacity: 0.52; }
.ar-16-9 #btl-cmd-box.dimmed { left: 5%; width: 17%; }
.ar-4-3  #btl-cmd-box.dimmed { left: 4%; width: 20%; }
#btl-cmd-box.dimmed .btl-cmd-row.active { color: #b8d8d6; }
#btl-cmd-box.hidden { display: none; }

.btl-cmd-row {
  position: relative;
  display: block;
  margin-bottom: 0.16em;
  font-size: 1.04em;
  color: #eaeaea;
  line-height: 1.28;
  font-effect: shadow(2px 2px #000000);
}
.btl-cmd-row.active { color: #4af6e8; font-weight: bold; }
.btl-cmd-row.disabled { color: #8c877f; }
.btl-cmd-tri-slot { width: 1.26em; margin-right: 0.28em; display: inline-block; vertical-align: middle; }

#btl-ring-wrap {
  position: absolute;
  z-index: 5;
}
#btl-ring-wrap.hidden { display: none; }
#btl-ring-canvas {
  display: block;
  width: 100%;
  height: 100%;
}

#btl-active-bars {
  position: absolute;
  bottom: 27%;
  z-index: 4;
  display: flex;
  flex-direction: column;
  gap: 0.26em;
}
.ar-16-9 #btl-active-bars { right: 5%; width: 25%; }
.ar-4-3  #btl-active-bars { right: 4%; width: 31%; }
#btl-active-bars.hidden { display: none; }

.btl-slash-row { display: flex; flex-direction: column; gap: 1dp; }
.btl-slash-lbl {
  color: #4af6f0;
  font-family: ShSerif;
  font-style: italic;
  font-weight: bold;
  font-size: 0.92em;
  font-effect: shadow(2px 2px #000000);
}
.btl-slash-canvas { display: block; height: 14.5dp; }
.btl-slash-w0 { width: 75%; }
.btl-slash-w1 { width: 87.5%; }
.btl-slash-w2 { width: 100%; }

#btl-footer-party {
  position: absolute;
  bottom: 6.5%;
  display: flex;
  flex-direction: row;
  justify-content: flex-end;
  gap: 3.5%;
  z-index: 4;
}
.ar-16-9 #btl-footer-party { right: 4%; width: 50%; }
.ar-4-3  #btl-footer-party { right: 3%; width: 60%; }
#btl-footer-party.hidden { display: none; }

.btl-foot-col {
  flex: 0 0 31%;
  width: 31%;
  min-width: 0;
  display: flex;
  flex-direction: column;
  font-size: 0.76em;
  color: #eaeaea;
  line-height: 1.18;
  font-effect: shadow(2px 2px #000000);
}
.btl-foot-name { font-family: ShSerif; font-weight: bold; margin-bottom: 1dp; }
.btl-foot-name.actor { color: #4af6f0; }
.btl-foot-stat {
  display: flex;
  flex-direction: row;
  justify-content: space-between;
  white-space: nowrap;
}
.btl-foot-stat span { display: block; }
.btl-foot-canvas {
  display: block;
  width: 100%;
  height: 6.5dp;
  margin-bottom: 2dp;
}
.btl-foot-track {
  width: 100%;
  height: 3dp;
  background-color: #3a3530;
  margin-bottom: 2dp;
}
.btl-foot-fill { display: block; height: 100%; }
.bf-hp { decorator: horizontal-gradient(#bce8ff #2878d8); }
.bf-mp { decorator: horizontal-gradient(#f2b8ff #a828c0); }
.bf-sp { decorator: horizontal-gradient(#e8b878 #e01818); }
#hud-viewport.cb .bf-hp { decorator: horizontal-gradient(#7de4ff #1870c8); }
#hud-viewport.cb .bf-mp { decorator: horizontal-gradient(#d8a6ff #7030c8); }
#hud-viewport.cb .bf-sp { decorator: horizontal-gradient(#ffe680 #d88410); }

#btl-hint-bar {
  position: absolute;
  left: 3%;
  right: 3%;
  bottom: 1.2%;
  padding: 0.35% 1.4%;
  color: #eaeaea;
  font-size: 0.76em;
  z-index: 4;
  font-effect: shadow(2px 2px #000000);
  decorator: sh-fx(btl-hint);
}
#hud-viewport.hc #btl-hint-bar { decorator: sh-fx(btl-hint-hc); color: #ffffff; }
#btl-hint-bar.hidden { display: none; }

/* Standalone prompt bar only when no major HUD screen is mounted */
#standalone-prompts {
  position: absolute;
  left: 16dp;
  top: 14dp;
  padding: 5dp 14dp;
  background-color: transparent;
  decorator: sh-fx(prompt-strip);
  z-index: 2;
}
#hud-viewport.hc #standalone-prompts {
  decorator: none;
  background-color: #000000f4;
  border: 1.5dp #ffffff;
}
#standalone-prompts.hidden { display: none; }
.prompt-item { display: inline-block; margin-right: 9dp; white-space: nowrap; vertical-align: middle; }
.prompt-svg { display: inline-block; vertical-align: middle; margin-right: 4dp; }
.prompt-txt { display: inline-block; vertical-align: middle; color: #eaeaea; font-size: 0.72em; font-effect: shadow(1dp 1dp #000000); }

/* ---- FIELD HUD (Malice, MAlarm, CMark, ScriptTimer) ---- */
)";
    const char *kHudDocumentRmlPart2 = R"(
#field-stage { position: absolute; left: 0; top: 0; width: 100%; height: 100%; z-index: 3; }
#field-stage.hidden { display: none; }
#field-malice {
  position: absolute;
  left: 2.4%;
  top: 2.6%;
  width: 10.8em;
  height: 4.32em;
  padding: 0;
  color: #f4ead6;
}
#field-malice.hidden { display: none; }
#field-malice-canvas { position: absolute; left: 0; top: 0; width: 100%; height: 100%; z-index: 1; }
#field-malice-txt {
  position: absolute;
  left: 44%;
  top: 34%;
  right: 8%;
  font-family: ShSerif;
  font-size: 0.78em;
  font-weight: bold;
  color: #f4ead6;
  font-effect: shadow(1dp 1dp #000000);
  z-index: 2;
  white-space: nowrap;
}
#hud-viewport.hc #field-malice {
  width: auto;
  height: auto;
  padding: 0.25em 0.65em;
  background-color: #000000f4;
  border: 2dp #ffffff;
  color: #ffffff;
}
#hud-viewport.hc #field-malice-canvas { display: none; }
#hud-viewport.hc #field-malice-txt { position: relative; left: auto; top: auto; right: auto; color: #ffffff; }
#field-alarm {
  position: absolute;
  left: 2.8%;
  top: 12.2%;
  padding: 0.42em 0.96em;
  background-color: transparent;
  decorator: sh-fx(gothic-alarm);
  color: #ffd8d8;
  font-family: ShSerif;
  font-size: 0.76em;
  font-weight: bold;
  letter-spacing: 0.5dp;
  font-effect: shadow(2px 2px #000000);
}
#field-alarm.hidden { display: none; }
#hud-viewport.hc #field-alarm { decorator: none; background-color: #000000f8; border: 2dp #ff4444; color: #ffffff; }
#field-timer {
  position: absolute;
  right: 3.2%;
  top: 3.2%;
  padding: 0.36em 0.92em;
  background-color: transparent;
  decorator: sh-fx(gothic-timer);
  color: #ffdc68;
  font-family: ShSerif;
  font-size: 0.96em;
  font-weight: bold;
  font-effect: shadow(2px 2px #000000);
}
#field-timer.urgent { color: #ff5858; decorator: sh-fx(gothic-alarm); }
#field-timer.hidden { display: none; }
#hud-viewport.hc #field-timer { decorator: none; background-color: #000000f8; border: 2dp #ffffff; color: #ffff00; }
#field-mark {
  position: absolute;
  width: 1.65em;
  height: 1.65em;
  margin-left: -0.825em;
  margin-top: -0.825em;
}
#field-mark.fallback {
  width: 1.1em;
  height: 1.1em;
  margin-left: -0.55em;
  margin-top: -0.55em;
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
#title-press-start {
  position: absolute;
  left: 28%;
  width: 44%;
  bottom: 22.5%;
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
}
#title-press-start.hidden { display: none; }
#hud-viewport.hc #title-press-start { decorator: none; background-color: #000000f6; border: 2dp #ffffff; color: #ffff00; }
#title-menu {
  position: absolute;
  bottom: 20.0%;
  left: 33%;
  width: 34%;
  padding: 0.85em 1.45em 1.25em 1.45em;
  background-color: transparent;
  decorator: sh-fx(gothic-title-menu);
}
.ar-4-3 #title-menu { left: 29%; width: 42%; }
#title-menu.hidden { display: none; }
#hud-viewport.hc #title-menu { decorator: none; background-color: #000000f8; border: 2dp #ffffff; }
.title-opt {
  padding: 0.28em 0.35em;
  color: #ece6da;
  font-family: ShSerif;
  font-size: 1.06em;
  font-weight: bold;
  white-space: nowrap;
  font-effect: shadow(2px 2px #000000);
}
.title-opt.active { color: #4fffc7; }
.title-opt.disabled { color: #7a7670; }
#hud-viewport.hc .title-opt { color: #ffffff; }
#hud-viewport.hc .title-opt.active { color: #ffff00; }

/* ---- BATTLE EXTRAS (Submenu, Search, Status Badges, Post-Battle) ---- */
#btl-sub-box {
  position: absolute;
  top: 19%;
  left: 16%;
  width: 41%;
  max-height: 52%;
  padding: 0.72em 1.18em;
  background-color: transparent;
  decorator: sh-fx(gothic-panel);
  overflow: hidden;
  z-index: 6;
}
.ar-4-3 #btl-sub-box { left: 14%; width: 46%; }
#btl-sub-box.hidden { display: none; }
#hud-viewport.hc #btl-sub-box { decorator: none; background-color: #000000f8; border: 2dp #ffffff; }
.btl-sub-row {
  padding: 0.16em 0.25em;
  color: #eae4d8;
  font-size: 0.84em;
  white-space: nowrap;
  font-effect: shadow(2px 2px #000000);
}
.btl-sub-row.active { color: #4fffc7; font-weight: bold; }
.btl-sub-row.disabled { color: #7c766c; }
#hud-viewport.hc .btl-sub-row { color: #ffffff; }
#hud-viewport.hc .btl-sub-row.active { color: #ffff00; }

#btl-search-box {
  position: absolute;
  top: 11%;
  left: 25%;
  width: 50%;
  padding: 0.78em 1.25em;
  background-color: transparent;
  decorator: sh-fx(gothic-search);
  color: #eef6ff;
  font-size: 0.82em;
  line-height: 1.35;
  font-effect: shadow(2px 2px #000000);
  z-index: 7;
}
#btl-search-box.hidden { display: none; }
#hud-viewport.hc #btl-search-box { decorator: none; background-color: #000000f8; border: 2dp #ffffff; color: #ffffff; }

.btl-status-badges { margin-top: 0.18em; }
.btl-st-badge {
  display: inline-block;
  margin-right: 0.24em;
  padding: 0.14em 0.50em;
  background-color: transparent;
  decorator: sh-fx(status-seal);
  color: #ffeae6;
  font-size: 0.56em;
  font-weight: bold;
  font-effect: shadow(1dp 1dp #000000);
}
#hud-viewport.hc .btl-st-badge { decorator: none; background-color: #000000; border: 1dp #ffff00; color: #ffff00; }

#btl-end-stage {
  position: absolute;
  left: 9%;
  top: 9%;
  width: 82%;
  padding: 1.12em 1.50em;
  background-color: transparent;
  decorator: sh-fx(gothic-end);
  color: #f0ece4;
  font-effect: shadow(2px 2px #000000);
  z-index: 8;
}
#btl-end-stage.hidden { display: none; }
#hud-viewport.hc #btl-end-stage { decorator: none; background-color: #000000f8; border: 2dp #ffffff; color: #ffffff; }
.btlend-hdr { color: #4fffc7; font-family: ShSerif; font-size: 1.22em; font-weight: bold; margin-bottom: 0.22em; }
.btlend-flourish-img { display: block; width: 16em; height: 1.75em; margin-bottom: 0.35em; }
.btlend-rewards { margin-bottom: 0.55em; font-size: 0.88em; }
.btlend-rew-item { display: inline-block; margin-right: 1.3em; color: #ffd978; font-weight: bold; }
.btlend-party { margin-top: 0.35em; }
.btlend-member { display: inline-block; width: 30%; margin-right: 2%; vertical-align: top; padding: 0.58em 0.82em; background-color: transparent; decorator: sh-fx(gothic-panel); }
#hud-viewport.hc .btlend-member { decorator: none; background-color: #000000; border: 1dp #ffffff; }
.btlend-m-name { font-family: ShSerif; font-weight: bold; font-size: 0.88em; color: #ffffff; }
.btlend-lvup { color: #ffd200; font-weight: bold; font-size: 0.78em; margin-left: 0.4em; }
.btlend-exp-txt { font-size: 0.72em; color: #d0ccc4; margin-top: 0.14em; }
.btlend-exp-canvas { display: block; width: 100%; height: 6.5dp; margin-top: 0.26em; }
.btlend-exp-track { width: 100%; height: 5dp; background-color: #2c2622; margin-top: 0.2em; }
.btlend-exp-fill { height: 100%; background-color: #4fffc7; }
.btlend-drops { margin-top: 0.55em; padding-top: 0.35em; border-top: 1dp #c9a65e55; font-size: 0.82em; color: #ffe598; }
.btlend-drop-row { padding: 0.08em 0; }

/* ---- GENERIC MIGRATED SUBMENUS (Item, Skills, Equipment, Status, Shop, Smith, WorldMap...) ---- */
#generic-windows-stage { position: absolute; left: 0; top: 0; width: 100%; height: 100%; z-index: 6; }
#generic-windows-stage.hidden { display: none; }
.gwin {
  position: absolute;
  overflow: hidden;
  box-sizing: border-box;
  padding: 0;
}
.gwin-clear,
.gwin-dark {
  background-color: transparent;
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
  left: 4dp;
  top: 3dp;
  right: 4dp;
  bottom: 3dp;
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
  font-size: 0.76em;
  color: #e6e6e6;
  font-effect: shadow(1dp 1dp #000000);
}
.gwin-item.sel {
  color: #4fffc7;
  font-weight: bold;
}
.gwin-item.dis {
  color: #7c7872;
}
#hud-viewport.hc .gwin-item { color: #ffffff; }
#hud-viewport.hc .gwin-item.sel { color: #ffff00; }
.gwin-tri {
  display: inline-block;
  width: 0.86em;
  height: 0.82em;
  margin-right: 0.25em;
  vertical-align: middle;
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
      <div id="title-press-start" class="hidden"></div>
      <div id="title-menu" class="hidden"></div>
    </div>

    <div id="dialog-stage" class="hidden">
      <div id="dialog-portrait-box" class="hidden"></div>
      <div id="dialog-band" class="band-p-none">
        <div id="dialog-head" class="hidden"></div>
        <div id="dialog-text"></div>
        <div id="dialog-choices" class="hidden"></div>
        <div id="dialog-footer" class="hidden"><div id="dialog-keywait"></div></div>
      </div>
    </div>

    <div id="menu-stage" class="hidden">
      <div id="menu-vignette"></div>
      <div id="menu-title">Menu de Comando</div>
      <div id="menu-party"></div>
      <div id="menu-parchment-wrap">
        <shcanvas id="menu-parchment-mesh" kind="parchment" src="mem://sh_menu_parchment.png"></shcanvas>
        <div id="menu-parchment-content">
          <div id="menu-items"></div>
          <div id="menu-pager" class="hidden"></div>
          <div id="menu-economy"></div>
        </div>
      </div>
      <div id="menu-footer-note"></div>
    </div>

    <div id="generic-windows-stage" class="hidden"></div>

    <div id="battle-stage" class="hidden">
      <div id="btl-banner" class="hidden"></div>
      <div id="btl-cmd-box" class="hidden"></div>
      <div id="btl-sub-box" class="hidden"></div>
      <div id="btl-search-box" class="hidden"></div>
      <div id="btl-ring-wrap" class="hidden">
        <shcanvas id="btl-ring-canvas" kind="ring"></shcanvas>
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
    uint64_t g_lastDialogPortraitSig = 0u;
    uint64_t g_lastDialogHeadSig = 0u;
    uint64_t g_lastDialogTextSig = 0u;
    uint64_t g_lastDialogChoicesSig = 0u;
    uint64_t g_lastDialogKeyWaitSig = 0u;
    bool g_dialogFooterVisible = false;
    uint64_t g_lastMenuStageSig = 0u;
    uint64_t g_lastMenuTitleSig = 0u;
    uint64_t g_lastMenuPartySig = 0u;
    uint64_t g_lastMenuItemsSig = 0u;
    uint64_t g_lastMenuPagerSig = 0u;
    uint64_t g_lastMenuEconomySig = 0u;
    uint64_t g_lastMenuNoteSig = 0u;
    float g_lastMenuContentOpacity = -1.0f;
    uint64_t g_lastBattleStageSig = 0u;
    uint64_t g_lastBtlBannerSig = 0u;
    uint64_t g_lastBtlCmdSig = 0u;
    uint64_t g_lastBtlRingSig = 0u;
    uint64_t g_lastBtlActiveSig = 0u;
    uint64_t g_lastBtlFooterSig = 0u;
    uint64_t g_lastBtlHintSig = 0u;
    uint64_t g_lastBtlSubSig = 0u;
    uint64_t g_lastBtlSearchSig = 0u;
    uint64_t g_lastBtlEndSig = 0u;
    uint64_t g_lastFieldSig = 0u;
    uint64_t g_lastTitleSig = 0u;
    uint64_t g_lastGenericWinSig = 0u;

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
        static constexpr std::array<const char *, 23> kPrewarmPaths = {{
            "mem://sh_menu_parchment.png",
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
            kPagerPrevPath,
            kPagerNextPath,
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
        g_lastDialogPortraitSig = 0u;
        g_lastDialogHeadSig = 0u;
        g_lastDialogTextSig = 0u;
        g_lastDialogChoicesSig = 0u;
        g_lastDialogKeyWaitSig = 0u;
        g_dialogFooterVisible = false;
        g_lastMenuStageSig = 0u;
        g_lastMenuTitleSig = 0u;
        g_lastMenuPartySig = 0u;
        g_lastMenuItemsSig = 0u;
        g_lastMenuPagerSig = 0u;
        g_lastMenuEconomySig = 0u;
        g_lastMenuNoteSig = 0u;
        g_lastMenuContentOpacity = -1.0f;
        g_lastBattleStageSig = 0u;
        g_lastBtlBannerSig = 0u;
        g_lastBtlCmdSig = 0u;
        g_lastBtlRingSig = 0u;
        g_lastBtlActiveSig = 0u;
        g_lastBtlFooterSig = 0u;
        g_lastBtlHintSig = 0u;
        g_lastBtlSubSig = 0u;
        g_lastBtlSearchSig = 0u;
        g_lastBtlEndSig = 0u;
        g_lastFieldSig = 0u;
        g_lastTitleSig = 0u;
        g_lastGenericWinSig = 0u;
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
        Rml::Element *dialogPortraitBox = g_hudDoc->GetElementById("dialog-portrait-box");
        Rml::Element *dialogBand = g_hudDoc->GetElementById("dialog-band");
        Rml::Element *dialogHead = g_hudDoc->GetElementById("dialog-head");
        Rml::Element *dialogText = g_hudDoc->GetElementById("dialog-text");
        Rml::Element *dialogChoices = g_hudDoc->GetElementById("dialog-choices");
        Rml::Element *dialogFooter = g_hudDoc->GetElementById("dialog-footer");
        Rml::Element *dialogKeyWait = g_hudDoc->GetElementById("dialog-keywait");
        Rml::Element *menuStage = g_hudDoc->GetElementById("menu-stage");
        Rml::Element *menuTitle = g_hudDoc->GetElementById("menu-title");
        Rml::Element *menuParty = g_hudDoc->GetElementById("menu-party");
        Rml::Element *menuParchmentContent = g_hudDoc->GetElementById("menu-parchment-content");
        Rml::Element *menuItems = g_hudDoc->GetElementById("menu-items");
        Rml::Element *menuPager = g_hudDoc->GetElementById("menu-pager");
        Rml::Element *menuEconomy = g_hudDoc->GetElementById("menu-economy");
        Rml::Element *menuFooterNote = g_hudDoc->GetElementById("menu-footer-note");
        Rml::Element *battleStage = g_hudDoc->GetElementById("battle-stage");
        Rml::Element *btlBanner = g_hudDoc->GetElementById("btl-banner");
        Rml::Element *btlCmdBox = g_hudDoc->GetElementById("btl-cmd-box");
        Rml::Element *btlRingWrap = g_hudDoc->GetElementById("btl-ring-wrap");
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

        if (!vp || !dialogStage || !dialogPortraitBox || !dialogBand || !dialogHead || !dialogText ||
            !dialogChoices || !dialogFooter || !dialogKeyWait || !menuStage || !menuTitle || !menuParty ||
            !menuParchmentContent || !menuItems || !menuPager || !menuEconomy || !menuFooterNote ||
            !battleStage || !btlBanner || !btlCmdBox || !btlRingWrap || !btlActiveBars || !btlFooterParty ||
            !btlHintBar || !btlSubBox || !btlSearchBox || !btlEndStage ||
            !fieldStage || !fieldMalice || !fieldAlarm || !fieldTimer || !fieldMark ||
            !titleStage || !titlePressStart || !titleMenu || !genericWinStage || !standalonePrompts)
        {
            return;
        }

        const bool is16_9 = (vpW_dp / std::max(1.0f, vpH_dp)) >= 1.55f;

        // 1. Viewport geometry & class state (.ar-16-9 vs .ar-4-3, hc, subbg, cb)
        uint64_t rootSig = hashCombine(1u, is16_9 ? 16u : 4u);
        rootSig = hashCombine(rootSig, highContrast ? 1u : 0u);
        rootSig = hashCombine(rootSig, subtitleBg ? 2u : 0u);
        rootSig = hashCombine(rootSig, colorblind ? 4u : 0u);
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

        // 2. DIALOGO STAGE
        if (!showDialog)
        {
            if (g_lastDialogStageSig != 1u)
            {
                g_lastDialogStageSig = 1u;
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

            // 20-vertex torn sepia portrait overlapping bottom-left/right edge of band
            uint64_t portraitSig = hashCombine(1u, hasPortrait ? 1u : 0u);
            if (hasPortrait)
            {
                portraitSig = hashCombine(portraitSig, snap.dialogPortrait.portraitId);
                portraitSig = hashString(portraitSig, snap.dialogPortrait.virtualPath);
                portraitSig = hashCombine(portraitSig, snap.dialogPortrait.rightSide ? 1u : 0u);
                portraitSig = hashCombine(portraitSig, static_cast<uint64_t>(vpWInt));
                portraitSig = hashCombine(portraitSig, is16_9 ? 16u : 4u);
            }
            if (portraitSig != g_lastDialogPortraitSig)
            {
                g_lastDialogPortraitSig = portraitSig;
                if (hasPortrait)
                {
                    const float pw = vpW_dp * (is16_9 ? 0.132f : 0.162f);
                    const float ph = pw * (122.0f / 102.0f);
                    char boxStyle[96];
                    std::snprintf(boxStyle, sizeof(boxStyle), "width: %.1fdp; height: %.1fdp;", pw, ph);
                    dialogPortraitBox->SetAttribute("class", snap.dialogPortrait.rightSide ? "pos-right" : "pos-left");
                    dialogPortraitBox->SetAttribute("style", boxStyle);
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
                        chRml += "</span><span>";
                        const auto lblFmt = ps2gameui::formatShTextToRml(ch.label, promptDev, btnMap);
                        chRml += lblFmt.rml;
                        chRml += "</span></div>";
                    }
                    dialogChoices->SetInnerRML(chRml);
                }
            }

            // KeyWait gold down triangle (preserves #dialog-keywait hit rect for advance click/test)
            const bool showKeyWait = snap.keyWaitActive && snap.dialogChoices.empty() &&
                                     (revealLimit == std::string::npos);
            if (showKeyWait && g_lastDialogKeyWaitSig != 2u)
            {
                g_lastDialogKeyWaitSig = 2u;
                dialogKeyWait->SetInnerRML(std::string("<img class=\"tri-down-img\" src=\"") + triDownSrc() + "\"/>");
            }
            if (showKeyWait != g_dialogFooterVisible)
            {
                g_dialogFooterVisible = showKeyWait;
                dialogFooter->SetAttribute("class", showKeyWait ? "" : "hidden");
            }
        }

        // 3. MENU PRINCIPAL STAGE (Torn parchment + vignette + cyan italic title + loose party cards)
        if (!showMenu)
        {
            if (g_lastMenuStageSig != 1u)
            {
                g_lastMenuStageSig = 1u;
                g_lastMenuTitleSig = 0u;
                g_lastMenuPartySig = 0u;
                g_lastMenuItemsSig = 0u;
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
            }

            const float contentAlpha =
                (parchmentProgress <= 0.35f) ? 0.0f : std::clamp((parchmentProgress - 0.35f) / 0.65f, 0.0f, 1.0f);
            if (std::fabs(contentAlpha - g_lastMenuContentOpacity) > 0.02f)
            {
                g_lastMenuContentOpacity = contentAlpha;
                char opBuf[32];
                std::snprintf(opBuf, sizeof(opBuf), "%.2f", contentAlpha);
                menuParchmentContent->SetProperty("opacity", opBuf);
            }

            const std::string titleTxt =
                snap.commandMenuTitle.empty() ? (pt ? "Menu de Comando" : "Command Menu") : snap.commandMenuTitle;
            uint64_t titleSig = hashString(1u, titleTxt);
            if (titleSig != g_lastMenuTitleSig)
            {
                g_lastMenuTitleSig = titleSig;
                std::string tRml;
                appendXmlEscaped(tRml, titleTxt);
                menuTitle->SetInnerRML(tRml);
            }

            uint64_t mPartySig = hashCombine(1u, snap.party.size());
            mPartySig = hashCombine(mPartySig, static_cast<uint64_t>(vpWInt));
            mPartySig = hashCombine(mPartySig, is16_9 ? 16u : 4u);
            for (const auto &m : snap.party)
            {
                mPartySig = hashCombine(mPartySig, m.active ? 1u : 0u);
                mPartySig = hashString(mPartySig, m.name);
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
            if (mPartySig != g_lastMenuPartySig)
            {
                g_lastMenuPartySig = mPartySig;
                const float cardW = vpW_dp * (is16_9 ? 0.32f : 0.34f);
                const float maxPh = vpH_dp * 0.305f;
                const float ph = std::min(cardW * 0.58f * (122.0f / 102.0f), maxPh);
                const float pw = ph * (102.0f / 122.0f);
                char pStyle[96];
                std::snprintf(pStyle, sizeof(pStyle), "width: %.1fdp; height: %.1fdp;", pw, ph);

                std::string pRml;
                int slot = 0;
                for (const auto &m : snap.party)
                {
                    if (!m.active || slot >= 4)
                        continue;
                    pRml += "<div class=\"menu-party-card menu-slot-" + std::to_string(slot) + "\">";
                    pRml += "<div class=\"menu-portrait-holder\" style=\"" + std::string(pStyle) + "\">";
                    if (m.portrait.visible && !m.portrait.virtualPath.empty())
                    {
                        pRml += "<shcanvas class=\"menu-portrait-canvas\" kind=\"portrait\" src=\"";
                        appendXmlEscaped(pRml, m.portrait.virtualPath);
                        pRml += "\"></shcanvas>";
                    }
                    pRml += "</div><div class=\"menu-party-stats\">";
                    pRml += "<div class=\"menu-char-name\">";
                    appendXmlEscaped(pRml, m.name.empty() ? "---" : m.name);
                    pRml += "</div>";
                    pRml += "<div>Lv. " + std::to_string(std::max(0, m.level)) + "</div>";
                    pRml += "<div>HP. " + std::to_string(m.hp) + " / " + std::to_string(m.maxHp) + "</div>";
                    pRml += "<div>MP. " + std::to_string(m.mp) + " / " + std::to_string(m.maxMp) + "</div>";
                    pRml += "<div>SP. " + std::to_string(m.sp) + " / " + std::to_string(m.maxSp) + "</div>";
                    pRml += "</div></div>";
                    ++slot;
                }
                menuParty->SetInnerRML(pRml);
            }

            // Menu items inside parchment
            uint64_t itemsSig = hashCombine(1u, snap.commandMenuItems.size());
            itemsSig = hashCombine(itemsSig, static_cast<uint64_t>(snap.commandMenuCursor + 10));
            for (const auto &it : snap.commandMenuItems)
            {
                itemsSig = hashString(itemsSig, it.label);
                itemsSig = hashCombine(itemsSig, it.selected ? 1u : 0u);
                itemsSig = hashCombine(itemsSig, it.enabled ? 2u : 0u);
            }
            if (itemsSig != g_lastMenuItemsSig)
            {
                g_lastMenuItemsSig = itemsSig;
                const bool sparse = (snap.commandMenuItems.size() <= 5u);
                menuItems->SetAttribute("class", sparse ? "sparse" : "");
                std::string iRml;
                for (size_t i = 0; i < snap.commandMenuItems.size(); ++i)
                {
                    const auto &it = snap.commandMenuItems[i];
                    const bool isSel = (snap.commandMenuCursor >= 0 && snap.commandMenuItems.size() > 0u)
                                           ? (static_cast<int>(i) == snap.commandMenuCursor || it.selected)
                                           : it.selected;
                    iRml += "<div id=\"cmd-item-" + std::to_string(i) + "\" class=\"menu-cmd-row";
                    if (isSel)
                        iRml += " active";
                    if (!it.enabled)
                        iRml += " disabled";
                    iRml += "\">";
                    if (isSel)
                    {
                        iRml += "<img class=\"menu-tri-edge\" src=\"";
                        iRml += triRightSrc();
                        iRml += "\"/>";
                    }
                    const auto lblFmt = ps2gameui::formatShTextToRml(it.label, promptDev, btnMap);
                    iRml += lblFmt.rml;
                    iRml += "</div>";
                }
                menuItems->SetInnerRML(iRml);
            }

            // Pager (1/2 > or < 2/2)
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
                    {
                        pgRml += "<img id=\"menu-page-prev\" class=\"pager-arrow-img\" src=\"";
                        pgRml += pagerPrevSrc();
                        pgRml += "\"/>";
                    }
                    pgRml += "<span>" + std::to_string(pg) + "/" + std::to_string(snap.commandMenuTotalPages) + "</span>";
                    if (pg < snap.commandMenuTotalPages)
                    {
                        pgRml += "<img id=\"menu-page-next\" class=\"pager-arrow-img\" src=\"";
                        pgRml += pagerNextSrc();
                        pgRml += "\"/>";
                    }
                    menuPager->SetInnerRML(pgRml);
                }
            }

            // Economy (Cash & PlayTime)
            uint64_t econSig = hashCombine(1u, static_cast<uint64_t>(snap.money));
            econSig = hashString(econSig, snap.playTimeText);
            econSig = hashCombine(econSig, pt ? 1u : 0u);
            if (econSig != g_lastMenuEconomySig)
            {
                g_lastMenuEconomySig = econSig;
                std::string eRml = "<div class=\"econ-row\"><span>";
                eRml += pt ? "Dinheiro /" : "Cash /";
                eRml += "</span><span>";
                appendXmlEscaped(eRml, formatMoney(snap.money, pt));
                eRml += "</span></div><div class=\"econ-row\"><span>";
                eRml += pt ? "Tempo /" : "Time /";
                eRml += "</span><span>";
                appendXmlEscaped(eRml, snap.playTimeText.empty() ? "00:00:00" : snap.playTimeText);
                eRml += "</span></div>";
                menuEconomy->SetInnerRML(eRml);
            }

            // Footer Note
            std::string activeNote = snap.commandMenuNote;
            if (activeNote.empty())
            {
                for (const auto &it : snap.commandMenuItems)
                {
                    if (it.selected && !it.note.empty())
                    {
                        activeNote = it.note;
                        break;
                    }
                }
            }
            uint64_t noteSig = hashString(1u, activeNote);
            noteSig = hashCombine(noteSig, pt ? 1u : 0u);
            if (noteSig != g_lastMenuNoteSig)
            {
                g_lastMenuNoteSig = noteSig;
                std::string nRml = "<div class=\"note-hdr\">";
                nRml += pt ? "Nota" : "Note";
                nRml += "</div><div>";
                const auto nFmt = ps2gameui::formatShTextToRml(activeNote, promptDev, btnMap);
                nRml += nFmt.rml;
                nRml += "</div>";
                menuFooterNote->SetInnerRML(nRml);
            }
        }

        // 4. BATALHA STAGE
        if (!showBattle)
        {
            if (g_lastBattleStageSig != 1u)
            {
                g_lastBattleStageSig = 1u;
                g_lastBtlBannerSig = 0u;
                g_lastBtlCmdSig = 0u;
                g_lastBtlRingSig = 0u;
                g_lastBtlActiveSig = 0u;
                g_lastBtlFooterSig = 0u;
                g_lastBtlHintSig = 0u;
                g_lastBtlSubSig = 0u;
                g_lastBtlSearchSig = 0u;
                g_lastBtlEndSig = 0u;
                battleStage->SetAttribute("class", "hidden");
                btlBanner->SetAttribute("class", "hidden");
                btlCmdBox->SetAttribute("class", "hidden");
                btlSubBox->SetAttribute("class", "hidden");
                btlSearchBox->SetAttribute("class", "hidden");
                btlRingWrap->SetAttribute("class", "hidden");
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

            // 4a. Top-right Banner
            uint64_t bannerSig = hashString(1u, snap.battleBanner);
            bannerSig = hashCombine(bannerSig, static_cast<uint64_t>(promptDev));
            if (bannerSig != g_lastBtlBannerSig)
            {
                g_lastBtlBannerSig = bannerSig;
                if (snap.battleBanner.empty())
                {
                    btlBanner->SetAttribute("class", "hidden");
                    btlBanner->SetInnerRML("");
                }
                else
                {
                    btlBanner->SetAttribute("class", "");
                    const auto bFmt = ps2gameui::formatShTextToRml(snap.battleBanner, promptDev, btnMap);
                    btlBanner->SetInnerRML(bFmt.rml);
                }
            }

            // 4b. Left-mid Battle Command Box (hidden when Judgment Ring is rotating or !battleMenuOpen)
            const bool showRing = shouldShowJudgmentRing(snap);
            const bool showCmd = snap.battleMenuOpen && !snap.battleCommands.empty() && !showRing;
            uint64_t cmdSig = hashCombine(1u, (showCmd ? 1u : 0u) | (snap.battleMenuDimmed ? 2u : 0u));
            if (showCmd)
            {
                for (const auto &c : snap.battleCommands)
                {
                    cmdSig = hashString(cmdSig, c.label);
                    cmdSig = hashCombine(cmdSig, c.selected ? 1u : 0u);
                    cmdSig = hashCombine(cmdSig, c.enabled ? 2u : 0u);
                }
            }
            if (cmdSig != g_lastBtlCmdSig)
            {
                g_lastBtlCmdSig = cmdSig;
                if (!showCmd)
                {
                    btlCmdBox->SetAttribute("class", "hidden");
                    btlCmdBox->SetInnerRML("");
                }
                else
                {
                    btlCmdBox->SetAttribute("class", snap.battleMenuDimmed ? "dimmed" : "");
                    std::string cRml;
                    for (size_t ci = 0; ci < snap.battleCommands.size(); ++ci)
                    {
                        const auto &c = snap.battleCommands[ci];
                        cRml += "<div id=\"btl-cmd-" + std::to_string(ci) + "\" class=\"btl-cmd-row";
                        if (c.selected)
                            cRml += " active";
                        if (!c.enabled)
                            cRml += " disabled";
                        cRml += "\"><span class=\"btl-cmd-tri-slot\">";
                        if (c.selected)
                        {
                            cRml += "<img class=\"tri-right-img\" src=\"";
                            cRml += triRightSrc();
                            cRml += "\"/>";
                        }
                        cRml += "</span><span>";
                        const auto lblFmt = ps2gameui::formatShTextToRml(c.label, promptDev, btnMap);
                        cRml += lblFmt.rml;
                        cRml += "</span></div>";
                    }
                    btlCmdBox->SetInnerRML(cRml);
                }
            }

            // 4c. Judgment Ring HD centered container
            uint64_t ringSig = hashCombine(1u, showRing ? 1u : 0u);
            if (showRing)
            {
                ringSig = hashCombine(ringSig, static_cast<uint64_t>(vpWInt));
                ringSig = hashCombine(ringSig, static_cast<uint64_t>(vpHInt));
                ringSig = hashCombine(ringSig, is16_9 ? 16u : 4u);
            }
            if (ringSig != g_lastBtlRingSig)
            {
                g_lastBtlRingSig = ringSig;
                if (!showRing)
                {
                    btlRingWrap->SetAttribute("class", "hidden");
                }
                else
                {
                    const float ringSz = vpH_dp * (is16_9 ? 0.54f : 0.56f);
                    const float ringL = std::clamp((is16_9 ? 0.72f : 0.70f) * vpW_dp - 0.5f * ringSz, 0.0f,
                                                   std::max(0.0f, vpW_dp - ringSz));
                    const float ringT = std::clamp(0.38f * vpH_dp - 0.5f * ringSz, 0.0f,
                                                   std::max(0.0f, vpH_dp - ringSz));
                    char rStyle[128];
                    std::snprintf(rStyle, sizeof(rStyle),
                                  "left: %.1fdp; top: %.1fdp; width: %.1fdp; height: %.1fdp;",
                                  ringL, ringT, ringSz, ringSz);
                    btlRingWrap->SetAttribute("class", "");
                    btlRingWrap->SetAttribute("style", rStyle);
                }
            }

            // 4d. Active Actor Floating Skewed Slash Bars (hidden during active Judgment Ring to match PS2)
            const ps2gameui::PartyMemberHud *activeActor = nullptr;
            if (!showRing)
            {
                for (const auto &m : snap.party)
                {
                    if (m.active && m.isActiveActor)
                    {
                        activeActor = &m;
                        break;
                    }
                }
                if (!activeActor)
                {
                    for (const auto &m : snap.party)
                    {
                        if (m.active)
                        {
                            activeActor = &m;
                            break;
                        }
                    }
                }
            }
            uint64_t actSig = hashCombine(1u, activeActor ? 1u : 0u);
            if (activeActor)
            {
                actSig = hashCombine(actSig, static_cast<uint64_t>(activeActor->hp));
                actSig = hashCombine(actSig, static_cast<uint64_t>(activeActor->maxHp));
                actSig = hashCombine(actSig, static_cast<uint64_t>(activeActor->mp));
                actSig = hashCombine(actSig, static_cast<uint64_t>(activeActor->maxMp));
                actSig = hashCombine(actSig, static_cast<uint64_t>(activeActor->sp));
                actSig = hashCombine(actSig, static_cast<uint64_t>(activeActor->maxSp));
                actSig = hashCombine(actSig, colorblind ? 2u : 0u);
            }
            if (actSig != g_lastBtlActiveSig)
            {
                g_lastBtlActiveSig = actSig;
                if (!activeActor)
                {
                    btlActiveBars->SetAttribute("class", "hidden");
                    btlActiveBars->SetInnerRML("");
                }
                else
                {
                    auto pctOf = [](int cur, int maxV) -> int {
                        return (maxV > 0) ? std::clamp(cur * 100 / maxV, 0, 100) : 0;
                    };
                    const int hpPct = pctOf(activeActor->hp, activeActor->maxHp);
                    const int mpPct = pctOf(activeActor->mp, activeActor->maxMp);
                    const int spPct = pctOf(activeActor->sp, activeActor->maxSp);
                    btlActiveBars->SetAttribute("class", "");
                    std::string aRml;
                    aRml += "<div class=\"btl-slash-row\"><div class=\"btl-slash-lbl\">HP " +
                            std::to_string(activeActor->hp) +
                            "</div><shcanvas class=\"btl-slash-canvas btl-slash-w0\" kind=\"slash-bars\" row=\"0\" pct=\"" +
                            std::to_string(hpPct) + "\"></shcanvas></div>";
                    aRml += "<div class=\"btl-slash-row\"><div class=\"btl-slash-lbl\">MP " +
                            std::to_string(activeActor->mp) +
                            "</div><shcanvas class=\"btl-slash-canvas btl-slash-w1\" kind=\"slash-bars\" row=\"1\" pct=\"" +
                            std::to_string(mpPct) + "\"></shcanvas></div>";
                    aRml += "<div class=\"btl-slash-row\"><div class=\"btl-slash-lbl\">SP " +
                            std::to_string(activeActor->sp) +
                            "</div><shcanvas class=\"btl-slash-canvas btl-slash-w2\" kind=\"slash-bars\" row=\"2\" pct=\"" +
                            std::to_string(spPct) + "\"></shcanvas></div>";
                    btlActiveBars->SetInnerRML(aRml);
                }
            }

            // 4e. Bottom-right Party Footer (hidden cleanly when battle dialogue opens at bottom)
            const bool showFooter = !showDialog && !snap.party.empty();
            uint64_t ftrSig = hashCombine(1u, showFooter ? 1u : 0u);
            ftrSig = hashCombine(ftrSig, colorblind ? 2u : 0u);
            if (showFooter)
            {
                for (const auto &m : snap.party)
                {
                    ftrSig = hashCombine(ftrSig, m.active ? 1u : 0u);
                    ftrSig = hashCombine(ftrSig, m.isActiveActor ? 1u : 0u);
                    ftrSig = hashString(ftrSig, m.name);
                    ftrSig = hashCombine(ftrSig, static_cast<uint64_t>(m.hp));
                    ftrSig = hashCombine(ftrSig, static_cast<uint64_t>(m.maxHp));
                    ftrSig = hashCombine(ftrSig, static_cast<uint64_t>(m.mp));
                    ftrSig = hashCombine(ftrSig, static_cast<uint64_t>(m.maxMp));
                    ftrSig = hashCombine(ftrSig, static_cast<uint64_t>(m.sp));
                    ftrSig = hashCombine(ftrSig, static_cast<uint64_t>(m.maxSp));
                    ftrSig = hashCombine(ftrSig, static_cast<uint64_t>(m.statusMask));
                }
            }
            if (ftrSig != g_lastBtlFooterSig)
            {
                g_lastBtlFooterSig = ftrSig;
                if (!showFooter)
                {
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
                        fRml += "<div class=\"btl-foot-col\"><div class=\"btl-foot-name";
                        if (m.isActiveActor)
                            fRml += " actor";
                        fRml += "\">";
                        if (colorblind && m.isActiveActor)
                            fRml += "* ";
                        appendXmlEscaped(fRml, m.name.empty() ? "---" : m.name);
                        fRml += "</div>";
                        fRml += "<div class=\"btl-foot-stat\"><span>";
                        if (colorblind)
                            fRml += (hpPct <= 25 ? "[!] " : "[+] ");
                        fRml += "HP</span><span>" + std::to_string(m.hp) + " / " + std::to_string(m.maxHp) + "</span></div>";
                        fRml += "<shcanvas class=\"btl-foot-canvas\" kind=\"slash-bars\" mini=\"1\" row=\"0\" pct=\"" +
                                std::to_string(hpPct) + "\"></shcanvas>";
                        fRml += "<div class=\"btl-foot-stat\"><span>";
                        if (colorblind)
                            fRml += "[~] ";
                        fRml += "MP</span><span>" + std::to_string(m.mp) + " / " + std::to_string(m.maxMp) + "</span></div>";
                        fRml += "<shcanvas class=\"btl-foot-canvas\" kind=\"slash-bars\" mini=\"1\" row=\"1\" pct=\"" +
                                std::to_string(mpPct) + "\"></shcanvas>";
                        fRml += "<div class=\"btl-foot-stat\"><span>";
                        if (colorblind)
                            fRml += (m.sp <= 2 ? "[!!] " : "[^] ");
                        fRml += "SP</span><span>" + std::to_string(m.sp) + " / " + std::to_string(m.maxSp) + "</span></div>";
                        fRml += "<shcanvas class=\"btl-foot-canvas\" kind=\"slash-bars\" mini=\"1\" row=\"2\" pct=\"" +
                                std::to_string(spPct) + "\"></shcanvas>";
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
                    btlFooterParty->SetAttribute("class", shown > 0 ? "" : "hidden");
                    btlFooterParty->SetInnerRML(fRml);
                }
            }

            // 4f. Bottom Hint Bar
            const bool showHint = !showDialog && !snap.battleHint.empty();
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
                    btlHintBar->SetInnerRML(hFmt.rml);
                }
            }

            // 4g. Battle Submenu (Fusion / Item / Special list)
            const bool showBtlSub = snap.battleSubmenuOpen && !snap.battleSubmenuItems.empty() && !showRing && !snap.battleEnd.active;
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
                        sRml += "\"><span class=\"btl-cmd-tri-slot\">";
                        if (sel)
                        {
                            sRml += "<img class=\"tri-right-img\" src=\"";
                            sRml += triRightSrc();
                            sRml += "\"/>";
                        }
                        sRml += "</span><span>";
                        const auto lFmt = ps2gameui::formatShTextToRml(it.label, promptDev, btnMap);
                        sRml += lFmt.rml;
                        sRml += "</span></div>";
                    }
                    btlSubBox->SetAttribute("class", "");
                    btlSubBox->SetInnerRML(sRml);
                }
            }

            // 4h. CSearchWnd (Enemy scan panel)
            const bool showSearch = !snap.battleSearchText.empty() && !snap.battleEnd.active;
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

            // 4i. Post-Battle Results (CBtlEnd / CBtlEndStat / Drops)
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
                    static constexpr const char *kSoulEn[6] = {"Dark", "Earth", "Water", "Fire", "Wind", "Light"};
                    static constexpr const char *kSoulPt[6] = {"Trevas", "Terra", "Água", "Fogo", "Vento", "Luz"};
                    std::string eRml = "<div class=\"btlend-hdr\">";
                    eRml += pt ? "Resultado da Batalha" : "Battle Results";
                    eRml += "</div>";
                    if (ps2gameui::hasVirtualFile("mem://sh_title_flourish.png"))
                        eRml += "<img class=\"btlend-flourish-img\" src=\"mem://sh_title_flourish.png\"/>";
                    eRml += "<div class=\"btlend-rewards\">";
                    eRml += "<span class=\"btlend-rew-item\">EXP +" + std::to_string(snap.battleEnd.expGained) + "</span>";
                    eRml += "<span class=\"btlend-rew-item\">";
                    eRml += pt ? "Dinheiro +" : "Cash +";
                    eRml += std::to_string(snap.battleEnd.cashGained) + " (" +
                            formatMoney(static_cast<int64_t>(snap.battleEnd.totalCash), pt) + ")</span>";
                    if (snap.battleEnd.soulPts > 0 && snap.battleEnd.soulElement >= 0 && snap.battleEnd.soulElement < 6)
                    {
                        eRml += "<span class=\"btlend-rew-item\">Soul ";
                        eRml += pt ? kSoulPt[snap.battleEnd.soulElement] : kSoulEn[snap.battleEnd.soulElement];
                        eRml += " +" + std::to_string(snap.battleEnd.soulPts) + "</span>";
                    }
                    eRml += "</div><div class=\"btlend-party\">";
                    for (const auto &m : snap.battleEnd.members)
                    {
                        if (!m.active)
                            continue;
                        const uint32_t denom = std::max(1u, m.expMax);
                        const uint32_t pct = std::min(100u, (m.expCur * 100u) / denom);
                        eRml += "<div class=\"btlend-member\"><div class=\"btlend-m-name\">";
                        appendXmlEscaped(eRml, m.name.empty() ? "---" : m.name);
                        eRml += " Lv." + std::to_string(m.level);
                        if (m.levelUp)
                            eRml += "<span class=\"btlend-lvup\">LEVEL UP!</span>";
                        eRml += "</div><div class=\"btlend-exp-txt\">EXP " + std::to_string(m.expTotal) +
                                " / Next " + std::to_string(m.expNext) + "</div>";
                        eRml += "<shcanvas class=\"btlend-exp-canvas\" kind=\"slash-bars\" exp=\"1\" row=\"0\" pct=\"" +
                                std::to_string(pct) + "\"></shcanvas></div>";
                    }
                    eRml += "</div>";
                    if (!snap.battleEnd.drops.empty())
                    {
                        eRml += "<div class=\"btlend-drops\"><div>";
                        eRml += pt ? "Itens obtidos:" : "You get!!";
                        eRml += "</div>";
                        for (const auto &d : snap.battleEnd.drops)
                        {
                            eRml += "<div class=\"btlend-drop-row\">• ";
                            const auto dFmt = ps2gameui::formatShTextToRml(d, promptDev, btnMap);
                            eRml += dFmt.rml;
                            eRml += "</div>";
                        }
                        eRml += "</div>";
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
                fieldStage->SetAttribute("class", "");
                if (snap.field.maliceVisible)
                {
                    std::string mRml = "<shcanvas id=\"field-malice-canvas\" kind=\"malice\"></shcanvas>";
                    mRml += "<div id=\"field-malice-txt\">";
                    mRml += pt ? "Malícia" : "Malice";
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
            if (!showTitle)
            {
                titleStage->SetAttribute("class", "hidden");
                titlePressStart->SetAttribute("class", "hidden");
                titleMenu->SetAttribute("class", "hidden");
            }
            else
            {
                titleStage->SetAttribute("class", "");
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
                        tmRml += "</span><span>";
                        tmRml += pt ? kTtlPt[i] : kTtlEn[i];
                        tmRml += "</span></div>";
                    }
                    titleMenu->SetAttribute("class", "");
                    titleMenu->SetInnerRML(tmRml);
                }
            }
        }

        // 4.7 GENERIC MIGRATED SUBMENUS (Item, Skills, Equipment, Status, Shop, Smith, WorldMap...)
        const bool showGenericWins = !showMenu && !showBattle && !showTitle && !snap.genericWindows.empty();
        uint64_t gwSig = hashCombine(1u, showGenericWins ? 1u : 0u);
        if (showGenericWins)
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
        if (gwSig != g_lastGenericWinSig)
        {
            g_lastGenericWinSig = gwSig;
            if (!showGenericWins)
            {
                genericWinStage->SetAttribute("class", "hidden");
                genericWinStage->SetInnerRML("");
            }
            else
            {
                // PS2 UI panels in GSDrawTag::Ui stay inside the centered 4:3 anchorRect even in 16:9+.
                const float vpAspect = vpW_dp / std::max(1.0f, vpH_dp);
                constexpr float kBaseUiAspect = 4.0f / 3.0f;
                const float uiWFrac = (vpAspect > kBaseUiAspect + 0.01f)
                                          ? std::clamp(kBaseUiAspect / vpAspect, 0.1f, 1.0f)
                                          : 1.0f;
                const float uiLFrac = (1.0f - uiWFrac) * 0.5f;
                std::string gRml;
                for (size_t wi = 0; wi < snap.genericWindows.size(); ++wi)
                {
                    const auto &w = snap.genericWindows[wi];
                    const bool isFramed = (w.type >= 0);
                    const float lPct = std::clamp((uiLFrac + (w.x / 640.0f) * uiWFrac) * 100.0f, 0.5f, 95.0f);
                    const float tPct = std::clamp(w.y / 448.0f * 100.0f, 0.5f, 95.0f);
                    const float wPct = std::clamp((w.w / 640.0f) * uiWFrac * 100.0f, 4.0f, 99.5f - lPct);
                    const float hPct = std::clamp(w.h / 448.0f * 100.0f, 4.0f, 99.5f - tPct);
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
                        const auto iFmt = ps2gameui::formatShTextToRml(it.text, promptDev, btnMap);
                        gRml += iFmt.rml;
                        gRml += "</div>";
                    }
                    gRml += "</div></div>";
                }
                genericWinStage->SetAttribute("class", "");
                genericWinStage->SetInnerRML(gRml);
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
                std::string prRml;
                for (const auto &entry : snap.prompts)
                {
                    const ps2gameui::PromptGlyph glyph =
                        ps2gameui::resolvePromptGlyph(entry.actionType, promptDev, btnMap, highContrast, colorblind);
                    prRml += "<span class=\"prompt-item\"><span class=\"prompt-svg\">";
                    appendPromptImgRml(prRml, glyph, highContrast, colorblind);
                    prRml += "</span><span class=\"prompt-txt\">";
                    if (promptDev == ps2input::PromptDevice::Keyboard || entry.actionType == 0 || entry.actionType >= 5)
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
            if (!snap.commandMenuActive && !snap.inBattle && !snap.title.active && !snap.genericWindows.empty())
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
                const std::string docRml = std::string(kHudDocumentRml) + kHudDocumentRmlPart2;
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
            ev.hasPointer = true;
            ev.pointerX = ptrDpX;
            ev.pointerY = ptrDpY;
            ev.confirmHeld = g_confirmHeld;
            emit = true;
            break;
        case SDL_EVENT_MOUSE_BUTTON_DOWN:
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
            const std::string docRml = std::string(kHudDocumentRml) + kHudDocumentRmlPart2;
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

        const bool ok = renderHudContextToDrawList(width, height, snapshot, dev, scalePct, hc, subBg, cb, true, false,
                                                   vpX, vpY, vpW, vpH);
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
