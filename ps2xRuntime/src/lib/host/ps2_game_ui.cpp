#include "ps2_game_ui.h"
#include "ps2_postprocess.h"
#include "ps2_user_config.h"
#include "ps2_menu_font.h" // kPs2xMenuFont (Roboto-Medium.ttf with full PT-BR UTF-8 glyphs)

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
        if (c.alpha == 0)
            return 0;
        auto un = [&](Rml::byte v) { return std::min(255, v * 255 / c.alpha); };
        return IM_COL32(un(c.red), un(c.green), un(c.blue), c.alpha);
    }

    // ---- Virtual + Disk FileInterface for RmlUi SVG / images ----

    std::mutex g_virtualFileMutex;
    std::unordered_map<std::string, std::string> g_virtualFiles;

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
            if (!source.empty())
            {
                const auto it = m_sourceCache.find(source);
                if (it != m_sourceCache.end() && it->second.tex &&
                    it->second.tex->Status != ImTextureStatus_WantDestroy &&
                    it->second.tex->Status != ImTextureStatus_Destroyed)
                {
                    it->second.lastEpoch = ++m_cacheEpoch;
                    textureDimensions = it->second.dims;
                    return reinterpret_cast<Rml::TextureHandle>(it->second.tex);
                }
            }

            const Rml::TextureHandle handle = loadUncachedTexture(textureDimensions, source);
            if (handle != 0 && !source.empty())
                cacheLoadedTexture(source, reinterpret_cast<ImTextureData *>(handle), textureDimensions);
            return handle;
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
            if (!tex || shuttingDown || isTexCached(tex))
                return;
            queueDestroyTexture(tex);
        }

        void invalidateSource(std::string_view source)
        {
            if (source.empty())
                return;
            const auto it = m_sourceCache.find(std::string(source));
            if (it == m_sourceCache.end())
                return;
            ImTextureData *tex = it->second.tex;
            m_sourceCache.erase(it);
            if (!isTexCached(tex))
                queueDestroyTexture(tex);
        }

        void clearSourceCache()
        {
            std::vector<ImTextureData *> stale;
            stale.reserve(m_sourceCache.size());
            for (const auto &kv : m_sourceCache)
                stale.push_back(kv.second.tex);
            m_sourceCache.clear();
            for (ImTextureData *tex : stale)
                queueDestroyTexture(tex);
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
            m_sourceCache.clear();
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
        }

    private:
        static void eraseTextureFromImGui(ImTextureData *tex)
        {
            if (!tex || !ImGui::GetCurrentContext())
                return;
            if (tex->RefCount > 0)
                ImGui::UnregisterUserTexture(tex);
            ImGui::GetPlatformIO().Textures.find_erase(tex);
        }

        Rml::TextureHandle loadUncachedTexture(Rml::Vector2i &textureDimensions, const Rml::String &source)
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
                const int w = std::max(1, static_cast<int>(std::lround(doc->width() > 0.5 ? doc->width() : 64.0)));
                const int h = std::max(1, static_cast<int>(std::lround(doc->height() > 0.5 ? doc->height() : 64.0)));
                lunasvg::Bitmap bmp = doc->renderToBitmap(w, h);
                if (!bmp.valid() || !bmp.data())
                    return 0;
                const size_t byteCount = static_cast<size_t>(bmp.width()) * static_cast<size_t>(bmp.height()) * 4u;
                uint8_t *px = bmp.data();
                for (size_t i = 0; i < byteCount; i += 4u)
                    std::swap(px[i], px[i + 2u]);
                textureDimensions = {static_cast<int>(bmp.width()), static_cast<int>(bmp.height())};
                return createTextureFromPremultipliedRgba(px, textureDimensions.x, textureDimensions.y);
            }

            int w = 0, h = 0, comp = 0;
            if (stbi_uc *decoded = stbi_load_from_memory(fileBytes.data(), static_cast<int>(fileBytes.size()),
                                                         &w, &h, &comp, 4))
            {
                Rml::TextureHandle tex = 0;
                if (w > 0 && h > 0)
                {
                    textureDimensions = {w, h};
                    tex = createTextureFromStraightRgba(decoded, w, h);
                }
                stbi_image_free(decoded);
                return tex;
            }

            std::vector<uint8_t> tgaRgba;
            if (decodeUncompressedTga(fileBytes, tgaRgba, w, h))
            {
                textureDimensions = {w, h};
                return createTextureFromStraightRgba(tgaRgba.data(), w, h);
            }

            return 0;
        }

        bool isTexCached(const ImTextureData *tex) const
        {
            for (const auto &kv : m_sourceCache)
                if (kv.second.tex == tex)
                    return true;
            return false;
        }

        void queueDestroyTexture(ImTextureData *tex)
        {
            if (!tex || shuttingDown)
                return;
            m_textures.erase(std::remove(m_textures.begin(), m_textures.end(), tex), m_textures.end());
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

        void cacheLoadedTexture(const std::string &source, ImTextureData *tex, Rml::Vector2i dims)
        {
            if (!tex || source.empty())
                return;
            auto oldIt = m_sourceCache.find(source);
            if (oldIt != m_sourceCache.end())
            {
                ImTextureData *prev = oldIt->second.tex;
                m_sourceCache.erase(oldIt);
                if (prev != tex && !isTexCached(prev))
                    queueDestroyTexture(prev);
            }
            while (m_sourceCache.size() >= kMaxCachedSources)
            {
                auto victim = m_sourceCache.end();
                for (auto it = m_sourceCache.begin(); it != m_sourceCache.end(); ++it)
                {
                    if (m_usedThisFrame.count(it->second.tex) != 0u)
                        continue;
                    if (victim == m_sourceCache.end() || it->second.lastEpoch < victim->second.lastEpoch)
                        victim = it;
                }
                if (victim == m_sourceCache.end())
                {
                    for (auto it = m_sourceCache.begin(); it != m_sourceCache.end(); ++it)
                    {
                        if (victim == m_sourceCache.end() || it->second.lastEpoch < victim->second.lastEpoch)
                            victim = it;
                    }
                }
                if (victim == m_sourceCache.end())
                    break;
                ImTextureData *evictTex = victim->second.tex;
                m_sourceCache.erase(victim);
                if (!isTexCached(evictTex))
                    queueDestroyTexture(evictTex);
            }
            m_sourceCache[source] = CachedSourceTex{tex, dims, ++m_cacheEpoch};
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
        static constexpr size_t kMaxCachedSources = 64u;
        struct CachedSourceTex
        {
            ImTextureData *tex = nullptr;
            Rml::Vector2i dims{0, 0};
            uint64_t lastEpoch = 0u;
        };
        std::unordered_map<std::string, CachedSourceTex> m_sourceCache;
        uint64_t m_cacheEpoch = 1u;
        std::vector<ImTextureData *> m_textures;
        std::vector<ImTextureData *> m_dying;
        std::unordered_set<ImTextureData *> m_usedThisFrame;
    };

    std::unique_ptr<RmlHostFileInterface> g_fileInterface;
    std::unique_ptr<RmlImGuiRenderInterface> g_renderInterface;
    int g_rmlHostRefs = 0;
    bool g_rmlInitialised = false;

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
        std::string s;
        s.reserve(256);
        s += "<svg width=\"";
        s += std::to_string(w);
        s += "dp\" height=\"24dp\" viewBox=\"0 0 ";
        s += std::to_string(w);
        s += " 24\">";
        if (pillWide)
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
            s += "<path d=\"M8.4 17 L12 7 L15.6 17 M9.5 13.8 H14.5\" fill=\"none\" stroke=\"";
            s += colorHex;
            s += "\" stroke-width=\"2.1\" stroke-linecap=\"round\" stroke-linejoin=\"round\"/>";
            break;
        case 'B':
            s += "<path d=\"M9 7 V17 H13.2 C15.2 17 15.4 12.2 12.9 12 H9 M12.9 12 C15 11.8 14.8 7 12.7 7 H9\" fill=\"none\" stroke=\"";
            s += colorHex;
            s += "\" stroke-width=\"2.0\" stroke-linecap=\"round\" stroke-linejoin=\"round\"/>";
            break;
        case 'X':
            s += "<path d=\"M8.3 7.5 L15.7 16.5 M15.7 7.5 L8.3 16.5\" fill=\"none\" stroke=\"";
            s += colorHex;
            s += "\" stroke-width=\"2.2\" stroke-linecap=\"round\"/>";
            break;
        case 'Y':
            s += "<path d=\"M8.2 7.5 L12 12.6 L15.8 7.5 M12 12.6 V17.2\" fill=\"none\" stroke=\"";
            s += colorHex;
            s += "\" stroke-width=\"2.1\" stroke-linecap=\"round\" stroke-linejoin=\"round\"/>";
            break;
        default:
            s += "<circle cx=\"12\" cy=\"12\" r=\"4\" fill=\"";
            s += colorHex;
            s += "\"/>";
            break;
        }
        return s;
    }

    // ---- HUD Runtime Context & Snapshot Document ----

    constexpr const char *kHudDocumentRml = R"(<rml><head><style>
body {
  width: 100%;
  height: 100%;
  font-family: Roboto;
  font-size: 16dp;
  color: #f3ead3;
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
}

#hud-root.scale-80  { font-size: 12.8dp; }
#hud-root.scale-90  { font-size: 14.4dp; }
#hud-root.scale-100 { font-size: 16.0dp; }
#hud-root.scale-110 { font-size: 17.6dp; }
#hud-root.scale-125 { font-size: 20.0dp; }
#hud-root.scale-140 { font-size: 22.4dp; }
#hud-root.scale-150 { font-size: 24.0dp; }

/* Left dock groups badge, prompts, and party cards cleanly in the clear upper-left corridor (<= 36% width) */
#left-dock {
  position: absolute;
  left: 8dp;
  top: 6dp;
  width: 352dp;
  max-width: 35.5%;
  display: block;
}

/* Compact Nova UI phase badge inside #left-dock so it never collides with game top-right plates */
#top-strip {
  display: block;
  width: auto;
  margin-bottom: 5dp;
  white-space: nowrap;
  background-color: #14100de8;
  border-top: 1dp #c8aa6e55;
  border-bottom: 1dp #8a6c3c44;
  padding: 3dp 9dp;
  border-radius: 1dp;
  font-size: 12.5dp;
}

#hud-root.hc #top-strip {
  background-color: #090806f5;
  border-top: 2dp #ffffff;
  border-bottom: 2dp #ffffff;
}

.mode-badge {
  display: inline-block;
  color: #ffd200;
  font-size: 12.5dp;
  font-weight: bold;
  letter-spacing: 0.3dp;
  margin-right: 5dp;
  white-space: nowrap;
}

.focus-pill {
  display: inline-block;
  color: #4fffc7;
  font-size: 12dp;
  margin-left: 4dp;
  white-space: nowrap;
}

/* Phase 2 Dialogue Stage: bottom safe area, centered strip in 16:9 and 4:3, no hard box border */
#dialog-stage {
  position: absolute;
  left: 4%;
  right: 4%;
  bottom: 16dp;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: flex-end;
}

#dialog-stage.hidden {
  display: none;
}

#dialog-anchor {
  width: 100%;
  max-width: 920dp;
  display: block;
}

#dialog-portrait-row {
  width: auto;
  display: flex;
  flex-direction: row;
  justify-content: flex-start;
  align-items: flex-end;
  padding: 0dp 10dp;
  margin-bottom: 4dp;
}

#dialog-portrait-row.right {
  justify-content: flex-end;
}

#dialog-portrait-row.hidden {
  display: none;
}

#dialog-portrait-frame {
  display: block;
  flex: 0 0 auto;
  padding: 0dp;
}

#dialog-portrait-img {
  display: block;
}

#dialog-wrap {
  width: auto;
  padding: 12dp 20dp 14dp 20dp;
  background-color: #0908088c;
  border-radius: 2dp;
}

#hud-root.subbg #dialog-wrap {
  background-color: #0a0908d6;
}

#hud-root.hc #dialog-wrap {
  background-color: #000000f5;
  border-top: 2dp #ffffff;
  border-bottom: 2dp #ffffff;
}

#dialog-wrap.info-box {
  margin-left: auto;
  margin-right: auto;
  width: 82%;
  background-color: #100e0ce4;
}

#dialog-head {
  height: auto;
  margin-bottom: 5dp;
}

#dialog-head.hidden {
  display: none;
}

#speaker-pill {
  display: inline-block;
  padding: 2dp 11dp;
  margin-right: 10dp;
  background-color: #9e0000e6;
  border-left: 3dp #e10000;
  color: #f6efe2;
  font-weight: bold;
  font-size: 0.90em;
  letter-spacing: 0.3dp;
}

#hud-root.hc #speaker-pill {
  background-color: #000000;
  border: 1dp #e10000;
  border-left: 4dp #e10000;
  color: #ffd200;
}

#dialog-text {
  color: #e6e6e6;
  font-size: 1.05em;
  line-height: 1.34;
}

#hud-root.hc #dialog-text {
  color: #ffffff;
}

.inline-prompt-svg {
  display: inline-block;
  vertical-align: middle;
  margin: 0dp 3dp;
}

.sh-btn-lbl {
  color: #ffd200;
  font-weight: bold;
  font-size: 0.85em;
  margin-right: 3dp;
}

#dialog-choices {
  display: flex;
  flex-direction: column;
  gap: 4dp;
  margin-top: 8dp;
}

#dialog-choices.hidden {
  display: none;
}

.choice-item {
  display: flex;
  flex-direction: row;
  align-items: center;
  gap: 8dp;
  padding: 5dp 12dp;
  background-color: #181410aa;
  border-left: 3dp #ffffff22;
  color: #e6e6e6;
  font-size: 0.98em;
}

.choice-item.active {
  background-color: #10332b9e;
  border-left: 4dp #4fffc7;
  color: #4fffc7;
  font-weight: bold;
}

.choice-item.disabled {
  color: #88847c;
}

#hud-root.hc .choice-item {
  background-color: #080808;
  border-left: 3dp #666666;
  color: #ffffff;
}

#hud-root.hc .choice-item.active {
  background-color: #00382e;
  border: 1dp #4fffc7;
  border-left: 4dp #4fffc7;
  color: #4fffc7;
}

.choice-cursor {
  display: inline-block;
  width: 14dp;
  color: #4fffc7;
  font-weight: bold;
}

#dialog-footer {
  display: flex;
  flex-direction: row;
  justify-content: flex-end;
  align-items: center;
  margin-top: 5dp;
  min-height: 22dp;
}

#dialog-footer.hidden {
  display: none;
}

#dialog-keywait {
  display: flex;
  flex-direction: row;
  align-items: center;
  gap: 6dp;
  padding: 2dp 9dp;
  background-color: #14110ed4;
  border-radius: 2dp;
}

#hud-root.hc #dialog-keywait {
  background-color: #000000;
  border: 1dp #ffffff;
}

.kw-label {
  color: #ffd200;
  font-size: 0.78em;
  font-weight: bold;
}

/* Dialogue Palette tags %p0..%p9 */
.sh-pal-0 { color: #e6e6e6; }
.sh-pal-1 { color: #ff6b6b; }
.sh-pal-2 { color: #4fffc7; }
.sh-pal-3 { color: #ffd200; }
.sh-pal-4 { color: #6ef291; }
.sh-pal-5 { color: #f4a453; }
.sh-pal-6 { color: #c794ff; }
.sh-pal-7 { color: #dce3ee; }
.sh-pal-8 { color: #6cc5ff; }
.sh-pal-9 { color: #a79a86; }
.sh-btn-tag { color: #ffd200; font-weight: bold; }

/* Battle party status stack inside #left-dock: clears command wheel (Y>=51%), right plates, and bottom ticker */
#party-panel {
  width: 100%;
}

#party-panel.hidden {
  display: none;
}

.char-card {
  display: block;
  padding: 6dp 9dp;
  margin-top: 4dp;
  background-color: #16110ee8;
  border-left: 3dp #8a734a;
  border-bottom: 1dp #c8aa6e44;
  border-radius: 1dp;
}

.char-card.active {
  border-left: 4dp #ffd200;
  background-color: #211912ee;
}

#hud-root.hc .char-card {
  background-color: #060504f5;
  border-left: 4dp #4fffc7;
  border-bottom: 1dp #ffffff;
}

.char-head {
  display: flex;
  flex-direction: row;
  justify-content: space-between;
  align-items: center;
  gap: 6dp;
  margin-bottom: 4dp;
}

.char-name {
  color: #f6ebd5;
  font-weight: bold;
  font-size: 0.85em;
  white-space: nowrap;
}

.char-turn {
  color: #ffd200;
  font-size: 0.68em;
  font-weight: bold;
  white-space: nowrap;
}

.bars-row {
  display: flex;
  flex-direction: row;
  align-items: flex-end;
  gap: 7dp;
}

.stat-col {
  flex: 1;
  min-width: 0;
  display: flex;
  flex-direction: column;
  gap: 2dp;
}

.stat-lbl {
  font-size: 0.65em;
  color: #e4d8bd;
  white-space: nowrap;
}

.bar-track {
  width: 100%;
  height: 7dp;
  background-color: #14121b;
  border: 1dp #4c3d28aa;
}

.bar-fill {
  display: block;
  height: 100%;
}

.bar-hp { background-color: #4fffc7; }
.bar-hp.low { background-color: #df0029; }
.bar-mp { background-color: #f4a0bd; }
.bar-sp { background-color: #ffd200; }
.bar-sp.low { background-color: #df0029; }

/* Colorblind high-legibility tints & markers */
#hud-root.cb .bar-hp { background-color: #36c9ff; }
#hud-root.cb .bar-hp.low { background-color: #ff9436; }
#hud-root.cb .bar-mp { background-color: #a978ff; }
#hud-root.cb .bar-sp { background-color: #ffd200; }

/* Prompts row uses block flow + inline-block items so RmlUi measures exact multi-line height before #party-panel */
#prompt-bar {
  display: block;
  clear: both;
  width: auto;
  margin-bottom: 5dp;
  padding: 3dp 9dp;
  background-color: #14100de8;
  border-bottom: 1dp #c8aa6e55;
  border-radius: 1dp;
}

#prompt-bar.hidden {
  display: none;
}

#hud-root.hc #prompt-bar {
  background-color: #090806f5;
  border-bottom: 2dp #ffffff;
}

.prompt-item {
  display: inline-block;
  margin-right: 9dp;
  margin-top: 2dp;
  margin-bottom: 2dp;
  vertical-align: middle;
  white-space: nowrap;
}

.prompt-svg {
  display: inline-block;
  vertical-align: middle;
  margin-right: 4dp;
}

.prompt-txt {
  display: inline-block;
  vertical-align: middle;
  color: #f3ead3;
  font-size: 0.76em;
  white-space: nowrap;
}
</style></head><body><div id="hud-root" class="scale-100">
  <div id="left-dock">
    <div id="top-strip"></div>
    <div id="prompt-bar" class="hidden"></div>
    <div id="party-panel" class="hidden"></div>
  </div>
  <div id="dialog-stage" class="hidden">
    <div id="dialog-anchor">
      <div id="dialog-portrait-row" class="hidden"></div>
      <div id="dialog-wrap">
        <div id="dialog-head" class="hidden"></div>
        <div id="dialog-text"></div>
        <div id="dialog-choices" class="hidden"></div>
        <div id="dialog-footer" class="hidden"><div id="dialog-keywait"></div></div>
      </div>
    </div>
  </div>
</div></body></rml>)";

    SDL_Window *g_hudWindow = nullptr;
    Rml::Context *g_hudCtx = nullptr;
    Rml::ElementDocument *g_hudDoc = nullptr;
    bool g_hudHasRmlRef = false;
    ImDrawListSharedData g_fallbackSharedData;
    std::unique_ptr<ImDrawList> g_hudDrawList;
    ImDrawData g_hudDrawData;
    bool g_hudDrawDataValid = false;
    bool g_hudDrawDataPendingTex = false;

    std::mutex g_snapshotMutex;
    ps2gameui::HudSnapshot g_snapshot;
    uint64_t g_snapshotVersion = 1u;
    uint64_t g_lastRootSig = 0u;
    uint64_t g_lastTopSig = 0u;
    uint64_t g_lastPromptSig = 0u;
    uint64_t g_lastPartySig = 0u;
    uint64_t g_lastDialogStageSig = 0u;
    uint64_t g_lastDialogPortraitSig = 0u;
    uint64_t g_lastDialogHeadSig = 0u;
    uint64_t g_lastDialogTextSig = 0u;
    uint64_t g_lastDialogChoicesSig = 0u;
    uint64_t g_lastDialogKeyWaitSig = 0u;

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

    void resetCachedSignatures()
    {
        g_lastRootSig = 0u;
        g_lastTopSig = 0u;
        g_lastPromptSig = 0u;
        g_lastPartySig = 0u;
        g_lastDialogStageSig = 0u;
        g_lastDialogPortraitSig = 0u;
        g_lastDialogHeadSig = 0u;
        g_lastDialogTextSig = 0u;
        g_lastDialogChoicesSig = 0u;
        g_lastDialogKeyWaitSig = 0u;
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

    bool snapshotsEqual(const ps2gameui::HudSnapshot &a, const ps2gameui::HudSnapshot &b)
    {
        if (a.visible != b.visible || a.inBattle != b.inBattle || a.dialogActive != b.dialogActive ||
            a.keyWaitActive != b.keyWaitActive || a.keyWaitActionType != b.keyWaitActionType ||
            a.dialogIsInfo != b.dialogIsInfo || a.selectedChoiceIndex != b.selectedChoiceIndex ||
            a.dialogPortrait.visible != b.dialogPortrait.visible ||
            a.dialogPortrait.portraitId != b.dialogPortrait.portraitId ||
            a.dialogPortrait.virtualPath != b.dialogPortrait.virtualPath ||
            a.dialogPortrait.width != b.dialogPortrait.width ||
            a.dialogPortrait.height != b.dialogPortrait.height ||
            a.dialogPortrait.rightSide != b.dialogPortrait.rightSide ||
            a.hasButtonMap != b.hasButtonMap || a.buttonMap != b.buttonMap ||
            a.modeBadge != b.modeBadge || a.speaker != b.speaker || a.dialogText != b.dialogText ||
            a.focusHint != b.focusHint || std::fabs(a.holdProgress - b.holdProgress) > 0.005f ||
            a.party.size() != b.party.size() || a.prompts.size() != b.prompts.size() ||
            a.dialogChoices.size() != b.dialogChoices.size())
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
                pa.hp != pb.hp || pa.maxHp != pb.maxHp || pa.mp != pb.mp || pa.maxMp != pb.maxMp ||
                pa.sp != pb.sp || pa.maxSp != pb.maxSp)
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

    int snapTextScaleClass(int pct)
    {
        int best = ps2post::kUiTextScaleChoices[0];
        int bestDiff = std::abs(best - pct);
        for (int candidate : ps2post::kUiTextScaleChoices)
        {
            const int d = std::abs(candidate - pct);
            if (d < bestDiff)
            {
                bestDiff = d;
                best = candidate;
            }
        }
        return best;
    }

    void updateHudDomIfNeeded(const ps2gameui::HudSnapshot &snap,
                              ps2input::PromptDevice promptDev,
                              int scalePct,
                              bool highContrast,
                              bool subtitleBg,
                              bool colorblind,
                              bool pt,
                              bool progressiveReveal)
    {
        if (!g_hudDoc)
            return;

        Rml::Element *root = g_hudDoc->GetElementById("hud-root");
        Rml::Element *topStrip = g_hudDoc->GetElementById("top-strip");
        Rml::Element *promptBar = g_hudDoc->GetElementById("prompt-bar");
        Rml::Element *partyPanel = g_hudDoc->GetElementById("party-panel");
        Rml::Element *dialogStage = g_hudDoc->GetElementById("dialog-stage");
        Rml::Element *dialogPortraitRow = g_hudDoc->GetElementById("dialog-portrait-row");
        Rml::Element *dialogWrap = g_hudDoc->GetElementById("dialog-wrap");
        Rml::Element *dialogHead = g_hudDoc->GetElementById("dialog-head");
        Rml::Element *dialogText = g_hudDoc->GetElementById("dialog-text");
        Rml::Element *dialogChoices = g_hudDoc->GetElementById("dialog-choices");
        Rml::Element *dialogFooter = g_hudDoc->GetElementById("dialog-footer");
        Rml::Element *dialogKeyWait = g_hudDoc->GetElementById("dialog-keywait");
        if (!root || !topStrip || !promptBar || !partyPanel || !dialogStage || !dialogPortraitRow ||
            !dialogWrap || !dialogHead || !dialogText || !dialogChoices || !dialogFooter || !dialogKeyWait)
            return;

        // 1. Root classes
        const int snappedScale = snapTextScaleClass(scalePct);
        uint64_t rootSig = hashCombine(1u, static_cast<uint64_t>(snappedScale));
        rootSig = hashCombine(rootSig, highContrast ? 1u : 0u);
        rootSig = hashCombine(rootSig, subtitleBg ? 2u : 0u);
        rootSig = hashCombine(rootSig, colorblind ? 4u : 0u);
        if (rootSig != g_lastRootSig)
        {
            g_lastRootSig = rootSig;
            std::string cls = "scale-" + std::to_string(snappedScale);
            if (highContrast)
                cls += " hc";
            if (subtitleBg)
                cls += " subbg";
            if (colorblind)
                cls += " cb";
            root->SetAttribute("class", cls);
        }

        // 2. Top badge + filigree SVG ornament (only rebuilds if badge/focus/hold actually change)
        const std::string badge = snap.modeBadge.empty() ? (pt ? "UI NOVA · HD" : "NOVA UI · HD") : snap.modeBadge;
        const int holdPct = (snap.holdProgress > 0.01f)
                                ? std::clamp(static_cast<int>(std::lround(snap.holdProgress * 100.0f)), 0, 100)
                                : 0;
        uint64_t topSig = hashString(1u, badge);
        topSig = hashString(topSig, snap.focusHint);
        topSig = hashCombine(topSig, static_cast<uint64_t>(holdPct));
        if (topSig != g_lastTopSig)
        {
            g_lastTopSig = topSig;
            std::string topRml =
                "<svg class=\"prompt-svg\" width=\"18dp\" height=\"18dp\" viewBox=\"0 0 24 24\">"
                "<polygon points=\"12,2 22,12 12,22 2,12\" fill=\"none\" stroke=\"#ffd200\" stroke-width=\"1.8\"/>"
                "<circle cx=\"12\" cy=\"12\" r=\"3\" fill=\"#4fffc7\"/>"
                "</svg><span class=\"mode-badge\">";
            appendXmlEscaped(topRml, badge);
            topRml += "</span>";
            if (!snap.focusHint.empty())
            {
                topRml += "<span class=\"focus-pill\">";
                appendXmlEscaped(topRml, snap.focusHint);
                if (holdPct > 0)
                    topRml += " (" + std::to_string(holdPct) + "%)";
                topRml += "</span>";
            }
            topStrip->SetInnerRML(topRml);
        }

        // 3. Prompt bar (keeps SVG glyph textures warm unless prompt device, map, or labels change)
        const uint8_t *btnMap = snap.hasButtonMap ? snap.buttonMap.data() : nullptr;
        uint64_t promptSig = hashCombine(1u, static_cast<uint64_t>(promptDev));
        promptSig = hashCombine(promptSig, snap.hasButtonMap ? 1u : 0u);
        for (uint8_t b : snap.buttonMap)
            promptSig = hashCombine(promptSig, b);
        promptSig = hashCombine(promptSig, highContrast ? 1u : 0u);
        promptSig = hashCombine(promptSig, colorblind ? 2u : 0u);
        promptSig = hashCombine(promptSig, snap.prompts.size());
        for (const auto &entry : snap.prompts)
        {
            promptSig = hashCombine(promptSig, static_cast<uint64_t>(entry.actionType));
            promptSig = hashString(promptSig, entry.actionLabel);
        }
        if (promptSig != g_lastPromptSig)
        {
            g_lastPromptSig = promptSig;
            if (snap.prompts.empty())
            {
                promptBar->SetAttribute("class", "hidden");
                promptBar->SetInnerRML("");
            }
            else
            {
                std::string prRml;
                for (const auto &entry : snap.prompts)
                {
                    const ps2gameui::PromptGlyph glyph =
                        ps2gameui::resolvePromptGlyph(entry.actionType, promptDev, btnMap, highContrast, colorblind);
                    prRml += "<span class=\"prompt-item\"><span class=\"prompt-svg\">";
                    prRml += glyph.svgMarkup;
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
                promptBar->SetAttribute("class", "");
                promptBar->SetInnerRML(prRml);
            }
        }

        // 4. Party battle status cards
        uint64_t partySig = hashCombine(1u, pt ? 1u : 0u);
        partySig = hashCombine(partySig, colorblind ? 2u : 0u);
        partySig = hashCombine(partySig, snap.party.size());
        for (const auto &m : snap.party)
        {
            partySig = hashCombine(partySig, m.active ? 1u : 0u);
            partySig = hashCombine(partySig, m.isActiveActor ? 1u : 0u);
            partySig = hashString(partySig, m.name);
            partySig = hashCombine(partySig, static_cast<uint64_t>(m.hp));
            partySig = hashCombine(partySig, static_cast<uint64_t>(m.maxHp));
            partySig = hashCombine(partySig, static_cast<uint64_t>(m.mp));
            partySig = hashCombine(partySig, static_cast<uint64_t>(m.maxMp));
            partySig = hashCombine(partySig, static_cast<uint64_t>(m.sp));
            partySig = hashCombine(partySig, static_cast<uint64_t>(m.maxSp));
        }
        if (partySig != g_lastPartySig)
        {
            g_lastPartySig = partySig;
            std::string partyRml;
            for (const auto &m : snap.party)
            {
                if (!m.active)
                    continue;
                const auto pctOf = [](int cur, int maxV) -> int {
                    if (maxV <= 0)
                        return 0;
                    return std::clamp(cur * 100 / maxV, 0, 100);
                };
                const int hpPct = pctOf(m.hp, m.maxHp);
                const int mpPct = pctOf(m.mp, m.maxMp);
                const int spPct = pctOf(m.sp, m.maxSp);
                const bool lowHp = hpPct <= 25;
                const bool lowSp = m.sp <= 2;

                partyRml += "<div class=\"char-card";
                if (m.isActiveActor)
                    partyRml += " active";
                partyRml += "\"><div class=\"char-head\"><span class=\"char-name\">";
                if (colorblind && m.isActiveActor)
                    partyRml += "* ";
                appendXmlEscaped(partyRml, m.name.empty() ? "---" : m.name);
                partyRml += "</span>";
                if (m.isActiveActor)
                {
                    partyRml += "<span class=\"char-turn\">";
                    partyRml += pt ? "TURNO" : "TURN";
                    partyRml += "</span>";
                }
                partyRml += "</div><div class=\"bars-row\">";

                partyRml += "<div class=\"stat-col\"><span class=\"stat-lbl\">";
                if (colorblind)
                    partyRml += (lowHp ? "[!] " : "[+] ");
                partyRml += "HP " + std::to_string(m.hp) + "</span><div class=\"bar-track\"><div class=\"bar-fill bar-hp";
                if (lowHp)
                    partyRml += " low";
                partyRml += "\" style=\"width: " + std::to_string(hpPct) + "%;\"></div></div></div>";

                partyRml += "<div class=\"stat-col\"><span class=\"stat-lbl\">";
                if (colorblind)
                    partyRml += "[~] ";
                partyRml += "MP " + std::to_string(m.mp) + "</span><div class=\"bar-track\"><div class=\"bar-fill bar-mp\" style=\"width: " +
                            std::to_string(mpPct) + "%;\"></div></div></div>";

                partyRml += "<div class=\"stat-col\"><span class=\"stat-lbl\">";
                if (colorblind)
                    partyRml += (lowSp ? "[!!] " : "[^] ");
                partyRml += "SP " + std::to_string(m.sp) + "</span><div class=\"bar-track\"><div class=\"bar-fill bar-sp";
                if (lowSp)
                    partyRml += " low";
                partyRml += "\" style=\"width: " + std::to_string(spPct) + "%;\"></div></div></div>";

                partyRml += "</div></div>";
            }
            if (partyRml.empty())
            {
                partyPanel->SetAttribute("class", "hidden");
                partyPanel->SetInnerRML("");
            }
            else
            {
                partyPanel->SetAttribute("class", "");
                partyPanel->SetInnerRML(partyRml);
            }
        }

        // 5. Phase 2 Dialog stage (split sub-signatures so typewriter ticks don't rebuild portrait/choices/KeyWait DOM)
        const bool showDialog = snap.dialogActive || !snap.dialogText.empty() || !snap.dialogChoices.empty() ||
                                snap.dialogPortrait.visible;
        const size_t revealLimit = showDialog ? computeTypewriterLimit(snap.dialogText, promptDev, btnMap, progressiveReveal)
                                              : std::string::npos;
        const bool showKeyWait = snap.keyWaitActive && snap.dialogChoices.empty() &&
                                 (revealLimit == std::string::npos);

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
                dialogPortraitRow->SetAttribute("class", "hidden");
                dialogPortraitRow->SetInnerRML("");
                dialogWrap->SetAttribute("class", "");
                dialogHead->SetAttribute("class", "hidden");
                dialogHead->SetInnerRML("");
                dialogText->SetInnerRML("");
                dialogChoices->SetAttribute("class", "hidden");
                dialogChoices->SetInnerRML("");
                dialogFooter->SetAttribute("class", "hidden");
                dialogKeyWait->SetInnerRML("");
            }
        }
        else
        {
            const uint64_t stageSig = hashCombine(2u, snap.dialogIsInfo ? 1u : 0u);
            if (stageSig != g_lastDialogStageSig)
            {
                g_lastDialogStageSig = stageSig;
                dialogStage->SetAttribute("class", "");
                dialogWrap->SetAttribute("class", snap.dialogIsInfo ? "info-box" : "");
            }

            // Portrait row strictly above #dialog-wrap (never touches or overlaps dialogue text)
            uint64_t portraitSig = hashCombine(1u, snap.dialogPortrait.visible ? 1u : 0u);
            if (snap.dialogPortrait.visible && !snap.dialogPortrait.virtualPath.empty() &&
                snap.dialogPortrait.width > 0 && snap.dialogPortrait.height > 0)
            {
                portraitSig = hashCombine(portraitSig, snap.dialogPortrait.portraitId);
                portraitSig = hashString(portraitSig, snap.dialogPortrait.virtualPath);
                portraitSig = hashCombine(portraitSig, static_cast<uint64_t>(snap.dialogPortrait.width));
                portraitSig = hashCombine(portraitSig, static_cast<uint64_t>(snap.dialogPortrait.height));
                portraitSig = hashCombine(portraitSig, snap.dialogPortrait.rightSide ? 1u : 0u);
                portraitSig = hashCombine(portraitSig, static_cast<uint64_t>(snappedScale));
            }
            if (portraitSig != g_lastDialogPortraitSig)
            {
                g_lastDialogPortraitSig = portraitSig;
                if (snap.dialogPortrait.visible && !snap.dialogPortrait.virtualPath.empty() &&
                    snap.dialogPortrait.width > 0 && snap.dialogPortrait.height > 0)
                {
                    const float targetH = (snappedScale >= 140) ? 94.0f
                                        : (snappedScale >= 120) ? 106.0f
                                                                : 118.0f;
                    const float aspect = static_cast<float>(snap.dialogPortrait.width) /
                                         static_cast<float>(std::max(1, snap.dialogPortrait.height));
                    const int dispH = static_cast<int>(std::lround(targetH));
                    const int dispW = std::max(16, static_cast<int>(std::lround(targetH * aspect)));

                    dialogPortraitRow->SetAttribute("class", snap.dialogPortrait.rightSide ? "right" : "");
                    std::string pRml = "<div id=\"dialog-portrait-frame\" style=\"width: " +
                                       std::to_string(dispW) + "dp; height: " + std::to_string(dispH) +
                                       "dp;\"><img id=\"dialog-portrait-img\" src=\"";
                    appendXmlEscaped(pRml, snap.dialogPortrait.virtualPath);
                    pRml += "\" style=\"width: " + std::to_string(dispW) + "dp; height: " + std::to_string(dispH) + "dp;\"/></div>";
                    dialogPortraitRow->SetInnerRML(pRml);
                }
                else
                {
                    dialogPortraitRow->SetAttribute("class", "hidden");
                    dialogPortraitRow->SetInnerRML("");
                }
            }

            // Speaker name
            uint64_t headSig = hashString(1u, snap.speaker);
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
                    std::string spk = "<span id=\"speaker-pill\">";
                    const ps2gameui::ShFormattedText spkFmt =
                        ps2gameui::formatShTextToRml(snap.speaker, promptDev, btnMap);
                    appendXmlEscaped(spk, spkFmt.plain.empty() ? snap.speaker : spkFmt.plain);
                    spk += "</span>";
                    dialogHead->SetInnerRML(spk);
                }
            }

            // Multi-line dialogue body (with inline %b SVG prompts)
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

            // Choice items list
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
                        chRml += isSel ? "&#x25B6;" : " ";
                        chRml += "</span><span class=\"choice-lbl\">";
                        const auto lblFmt = ps2gameui::formatShTextToRml(ch.label, promptDev, btnMap);
                        chRml += lblFmt.rml;
                        chRml += "</span></div>";
                    }
                    dialogChoices->SetInnerRML(chRml);
                }
            }

            // KeyWait confirm glyph (dynamic 0x100030 + active device SVG)
            uint64_t kwSig = hashCombine(1u, showKeyWait ? 1u : 0u);
            kwSig = hashCombine(kwSig, static_cast<uint64_t>(snap.keyWaitActionType));
            kwSig = hashCombine(kwSig, static_cast<uint64_t>(promptDev));
            kwSig = hashCombine(kwSig, highContrast ? 1u : 0u);
            kwSig = hashCombine(kwSig, colorblind ? 2u : 0u);
            kwSig = hashCombine(kwSig, pt ? 4u : 0u);
            for (uint8_t b : snap.buttonMap)
                kwSig = hashCombine(kwSig, b);
            if (kwSig != g_lastDialogKeyWaitSig)
            {
                g_lastDialogKeyWaitSig = kwSig;
                if (showKeyWait)
                {
                    const ps2gameui::PromptGlyph kwGlyph =
                        ps2gameui::resolvePromptGlyph(snap.keyWaitActionType, promptDev, btnMap, highContrast, colorblind);
                    std::string kwRml = "<span class=\"kw-label\">";
                    if (promptDev == ps2input::PromptDevice::Keyboard || snap.keyWaitActionType == 0 || snap.keyWaitActionType >= 5)
                    {
                        kwRml += "[";
                        appendXmlEscaped(kwRml, kwGlyph.shortLabel);
                        kwRml += "] ";
                    }
                    appendXmlEscaped(kwRml, pt ? "Avançar" : "Next");
                    kwRml += "</span><span class=\"prompt-svg\">";
                    kwRml += kwGlyph.svgMarkup;
                    kwRml += "</span>";
                    dialogKeyWait->SetInnerRML(kwRml);
                    dialogFooter->SetAttribute("class", "");
                }
                else
                {
                    dialogFooter->SetAttribute("class", "hidden");
                    dialogKeyWait->SetInnerRML("");
                }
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
                                    bool progressiveReveal)
    {
        if (!g_hudCtx || !g_hudDoc || width <= 1.0f || height <= 1.0f)
            return false;

        const Rml::Vector2i dims(std::max(1, static_cast<int>(width)), std::max(1, static_cast<int>(height)));
        if (dims != g_hudCtx->GetDimensions())
            g_hudCtx->SetDimensions(dims);

        const float baseDip = std::max(0.5f, static_cast<float>(dims.y) / 720.0f);
        if (std::fabs(g_hudCtx->GetDensityIndependentPixelRatio() - baseDip) > 0.001f)
            g_hudCtx->SetDensityIndependentPixelRatio(baseDip);

        updateHudDomIfNeeded(snap, promptDev, scalePct, highContrast, subtitleBg, colorblind, pt, progressiveReveal);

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

        g_renderInterface->setTarget(g_hudDrawList.get(), width, height);
        g_hudCtx->Update();
        {
            std::vector<ps2gameui::HudHitRect> rects;
            const float invDip = 1.0f / baseDip;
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
                    recordRect("choice_" + std::to_string(i), g_hudDoc->GetElementById("choice-" + std::to_string(i)));
            }
            else if (snap.keyWaitActive)
            {
                recordRect("advance", g_hudDoc->GetElementById("dialog-keywait"));
            }
            std::lock_guard<std::mutex> lock(g_hitRectsMutex);
            g_dialogHitRects = std::move(rects);
        }
        g_hudCtx->Render();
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

        if (!Rml::LoadFontFace(Rml::Span<const Rml::byte>(kPs2xMenuFont, sizeof(kPs2xMenuFont)),
                               "Roboto",
                               Rml::Style::FontStyle::Normal,
                               Rml::Style::FontWeight::Auto,
                               true))
        {
            std::fprintf(stderr, "[gameui] embedded Roboto font failed to load\n");
        }
        return true;
    }

    void releaseRmlHost()
    {
        if (g_rmlHostRefs <= 0)
            return;
        --g_rmlHostRefs;
        if (g_rmlHostRefs == 0 && g_rmlInitialised)
        {
            if (g_renderInterface)
                g_renderInterface->prepareShutdown();
            Rml::Shutdown();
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
        {
            std::lock_guard<std::mutex> lock(g_virtualFileMutex);
            g_virtualFiles[virtualPath] = std::move(bytes);
        }
        if (g_renderInterface)
            g_renderInterface->invalidateSource(virtualPath);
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
        {
            std::lock_guard<std::mutex> lock(g_virtualFileMutex);
            g_virtualFiles.erase(virtualPath);
        }
        if (g_renderInterface)
            g_renderInterface->invalidateSource(virtualPath);
    }

    std::vector<HudHitRect> queryDialogHitRects()
    {
        std::lock_guard<std::mutex> lock(g_hitRectsMutex);
        return g_dialogHitRects;
    }

    void clearVirtualFiles()
    {
        {
            std::lock_guard<std::mutex> lock(g_virtualFileMutex);
            g_virtualFiles.clear();
        }
        if (g_renderInterface)
            g_renderInterface->clearSourceCache();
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
                    out.rml.append(g.svgMarkup);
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
                g_hudDoc = g_hudCtx->LoadDocumentFromMemory(kHudDocumentRml, "[nova hud]");
                if (g_hudDoc)
                    g_hudDoc->Show();
            }
        }
        resetCachedSignatures();
    }

    void shutdown()
    {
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
        if (!g_snapshot.visible && g_snapshot.dialogText.empty() && g_snapshot.party.empty() && g_snapshot.prompts.empty())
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
                emit = true;
            }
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

    void renderFrame(float width, float height)
    {
        g_hudDrawDataValid = false;
        g_hudDrawDataPendingTex = false;

        const uint64_t nowNs = SDL_GetTicksNS();
        const float dtSec = (g_lastFrameStepNs > 0u && nowNs > g_lastFrameStepNs)
                                ? std::clamp(static_cast<float>(nowNs - g_lastFrameStepNs) / 1e9f, 0.0f, 0.25f)
                                : (1.0f / 60.0f);
        g_lastFrameStepNs = nowNs;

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

        renderHudContextToDrawList(width, height, snap, promptDev, scalePct, hc, subBg, cb, pt, true);
    }

    ImDrawData *drawData()
    {
        if ((g_hudDrawDataValid && g_hudDrawData.TotalVtxCount > 0) || g_hudDrawDataPendingTex)
            return &g_hudDrawData;
        return nullptr;
    }

    bool renderSnapshotForTest(const HudSnapshot &snapshot,
                               float width,
                               float height,
                               size_t *outVtxCount,
                               size_t *outCmdCount)
    {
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
            g_hudDoc = g_hudCtx->LoadDocumentFromMemory(kHudDocumentRml, "[nova hud test]");
            if (g_hudDoc)
                g_hudDoc->Show();
        }
        const int scalePct = ps2post::clampUiTextScalePct(ps2post::uiTextScalePct.load(std::memory_order_relaxed));
        const ps2input::PromptDevice dev =
            ps2input::resolvedPromptDevice(ps2post::uiPromptMode.load(std::memory_order_relaxed));
        const bool hc = ps2post::uiHighContrast.load(std::memory_order_relaxed);
        const bool subBg = ps2post::uiSubtitleBg.load(std::memory_order_relaxed);
        const bool cb = ps2post::uiColorblindSymbols.load(std::memory_order_relaxed);

        const bool ok = renderHudContextToDrawList(width, height, snapshot, dev, scalePct, hc, subBg, cb, true, false);
        if (outVtxCount)
            *outVtxCount = static_cast<size_t>(g_hudDrawData.TotalVtxCount);
        if (outCmdCount)
            *outCmdCount = g_hudDrawList ? static_cast<size_t>(g_hudDrawList->CmdBuffer.Size) : 0u;

        if (tempOwned)
        {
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
