#include "runtime/gs/gs_hd_texture_manager.h"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#elif defined(__linux__)
#include <unistd.h>
#endif

#include <algorithm>
#include <bit>
#include <cstdio>
#include <filesystem>
#include <system_error>

namespace ps2gs
{
    namespace
    {
        namespace fs = std::filesystem;

        fs::path resolveExecutableDir()
        {
#if defined(_WIN32)
            wchar_t buf[MAX_PATH]{};
            const DWORD n = GetModuleFileNameW(nullptr, buf, MAX_PATH);
            if (n > 0u && n < MAX_PATH)
                return fs::path(buf).parent_path();
#elif defined(__linux__)
            char buf[4096]{};
            const ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
            if (n > 0)
                return fs::path(std::string(buf, static_cast<size_t>(n))).parent_path();
#endif
            return fs::current_path();
        }

        fs::path utf8ToPath(const std::string &s)
        {
#if defined(__cpp_char8_t)
            return fs::path(reinterpret_cast<const char8_t *>(s.data()),
                            reinterpret_cast<const char8_t *>(s.data() + s.size()));
#else
            return fs::u8path(s);
#endif
        }

        bool hasPackManifest(const fs::path &dir, bool requireIndex)
        {
            std::error_code ec;
            if (!fs::is_directory(dir, ec) || !fs::is_regular_file(dir / "pack.toml", ec))
                return false;
            return !requireIndex || fs::is_regular_file(dir / "textures.tsv", ec);
        }

        fs::path resolvePackDirectory(const std::string &packDir, const std::string &gameId)
        {
            if (!packDir.empty())
                return utf8ToPath(packDir);
            const fs::path base = resolveExecutableDir();
            if (!gameId.empty())
            {
                std::error_code cwdEc;
                const fs::path cwd = fs::current_path(cwdEc);
                const fs::path candidates[] = {
                    base / "textures" / gameId,
                    base / ".." / "textures" / gameId,
                    base / "Release" / "textures" / gameId,
                    cwdEc ? fs::path{} : (cwd / "textures" / gameId),
                    cwdEc ? fs::path{} : (cwd / "build" / "textures" / gameId),
                };
                for (const fs::path &cand : candidates)
                {
                    if (!cand.empty() && hasPackManifest(cand, true))
                        return cand;
                }
                for (const fs::path &cand : candidates)
                {
                    if (!cand.empty() && hasPackManifest(cand, false))
                        return cand;
                }
                const fs::path byId = base / "textures" / gameId;
                std::error_code ec;
                if (fs::is_directory(byId, ec))
                    return byId;
            }
            return base / "textures";
        }
    } // namespace

    GsHdTextureManager::~GsHdTextureManager()
    {
        shutdown();
    }

    void GsHdTextureManager::shutdown()
    {
        m_active.store(false, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            m_stop = true;
        }
        m_cv.notify_all();
        for (std::thread &w : m_workers)
            if (w.joinable())
                w.join();
        m_workers.clear();

        std::lock_guard<std::mutex> lock(m_mutex);
        m_stop = false;
        m_touchTick = 0u;
        m_layerTouchBc7.fill(0u);
        m_layerTouchRgba.fill(0u);
        m_loadedDir.clear();
        m_queue.clear();
        m_completed.clear();
        m_pending.clear();
        m_failed.clear();
        m_resident.clear();
        m_wsPending.clear();
        m_wsFailed.clear();
        m_wsResident.clear();
        m_depthPending.clear();
        m_depthFailed.clear();
        m_depthCache.clear();
        m_depthTouchTick = 0u;
        m_variantKeys.clear();
        m_pack.clear();
    }

    bool GsHdTextureManager::setPromptVariant(const std::string &variant, std::vector<uint64_t> *outInvalidatedKeys)
    {
        if (outInvalidatedKeys)
            outInvalidatedKeys->clear();
        std::lock_guard<std::mutex> lock(m_mutex);
        if (m_promptVariant == variant)
            return false;
        m_promptVariant = variant;
        if (m_variantKeys.empty())
            return true;

        if (outInvalidatedKeys)
            outInvalidatedKeys->reserve(m_variantKeys.size());
        for (uint64_t key : m_variantKeys)
        {
            m_resident.erase(key);
            m_pending.erase(key);
            m_failed.erase(key);
            if (outInvalidatedKeys)
                outInvalidatedKeys->push_back(key);
        }
        m_queue.erase(std::remove_if(m_queue.begin(), m_queue.end(), [&](const QueueItem &qi) {
                          return qi.kind == QueueItem::Kind::Texture &&
                                 m_variantKeys.find(qi.tex.key) != m_variantKeys.end();
                      }),
                      m_queue.end());
        m_completed.erase(std::remove_if(m_completed.begin(), m_completed.end(), [&](const CompletedHdImage &c) {
                              return !c.isWidescreen && m_variantKeys.find(c.key) != m_variantKeys.end();
                          }),
                          m_completed.end());
        return true;
    }

    std::string GsHdTextureManager::promptVariant() const
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        return m_promptVariant;
    }

    std::filesystem::path GsHdTextureManager::resolvePackDir(const std::string &packDir, const std::string &gameId)
    {
        return resolvePackDirectory(packDir, gameId).lexically_normal();
    }

    bool GsHdTextureManager::isSameLoadedPack(const std::string &packDir, const std::string &gameId) const
    {
        if (!m_active.load(std::memory_order_acquire) ||
            (m_pack.empty() && m_pack.widescreenSize() == 0u && m_pack.depthSize() == 0u && m_pack.lightsEntryCount() == 0u))
            return false;
        const fs::path targetDir = resolvePackDirectory(packDir, gameId).lexically_normal();
        if (targetDir != m_loadedDir)
            return false;
        if (!gameId.empty() && m_pack.manifest().gameId != gameId)
            return false;
        return true;
    }

    bool GsHdTextureManager::configure(bool enabled, const std::string &packDir, const std::string &gameId)
    {
        shutdown();
        if (!enabled)
            return false;

        const fs::path resolvedDir = resolvePackDirectory(packDir, gameId).lexically_normal();
        const HdPackVerifyResult res = m_pack.load(resolvedDir, {gameId, false});
        if (!res.ok)
        {
            std::fprintf(stderr, "[gs:hd] disabled (%s): %s\n",
                         resolvedDir.string().c_str(), res.error.c_str());
            m_pack.clear();
            return false;
        }
        if (m_pack.empty() && m_pack.widescreenSize() == 0u && m_pack.depthSize() == 0u && m_pack.lightsEntryCount() == 0u)
        {
            std::fprintf(stderr, "[gs:hd] disabled (%s): pack contains 0 entries\n",
                         resolvedDir.string().c_str());
            m_pack.clear();
            return false;
        }

        m_loadedDir = resolvedDir;
        std::unordered_set<uint64_t> varKeys;
        m_pack.collectVariantKeys(varKeys);
        const unsigned hc = std::thread::hardware_concurrency();
        const uint32_t workerCount = std::clamp(hc / 4u, 2u, 4u);
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            m_variantKeys = std::move(varKeys);
            m_stop = false;
            m_workers.reserve(workerCount);
            for (uint32_t i = 0u; i < workerCount; ++i)
                m_workers.emplace_back(&GsHdTextureManager::workerLoop, this);
        }
        m_active.store(true, std::memory_order_release);
        std::fprintf(stderr, "[gs:hd] loaded %zu entries (%zu widescreen, %zu depth, %zu lights) from %s\n",
                     m_pack.size(), m_pack.widescreenSize(), m_pack.depthSize(), m_pack.lightsEntryCount(),
                     resolvedDir.string().c_str());
        return true;
    }

    static uint8_t packLayerTag(uint32_t layer, bool isBc7, bool hasLinearAlphaBleed)
    {
        return (layer < 16u)
                   ? static_cast<uint8_t>(0x80u | (isBc7 ? 0x40u : 0u) | (hasLinearAlphaBleed ? 0x20u : 0u) | (layer & 0x0Fu))
                   : 0u;
    }

    void GsHdTextureManager::touchLayerUnlocked(uint32_t layer, bool isBc7) const
    {
        if (layer < kMaxTrackedLayers)
            (isBc7 ? m_layerTouchBc7 : m_layerTouchRgba)[layer] = ++m_touchTick;
    }

    int32_t GsHdTextureManager::lookupResident(uint64_t canonicalKey, uint8_t *outLayerTag,
                                               uint16_t *outAlphaBounds) const
    {
        if (outLayerTag)
            *outLayerTag = 0u;
        if (outAlphaBounds)
            *outAlphaBounds = 0xFF00u;
        if (canonicalKey == 0u || !m_active.load(std::memory_order_acquire))
            return 0;
        std::lock_guard<std::mutex> lock(m_mutex);
        const auto it = m_resident.find(canonicalKey);
        if (it == m_resident.end() || it->second.hdId == 0u)
            return 0;
        touchLayerUnlocked(it->second.layer, it->second.isBc7);
        if (outLayerTag)
            *outLayerTag = packLayerTag(it->second.layer, it->second.isBc7, it->second.hasLinearAlphaBleed);
        if (outAlphaBounds)
            *outAlphaBounds = it->second.alphaBounds;
        return static_cast<int32_t>(it->second.hdId);
    }

    int32_t GsHdTextureManager::lookupOrRequest(uint64_t canonicalKey, uint8_t *outLayerTag,
                                                uint16_t *outAlphaBounds)
    {
        if (outLayerTag)
            *outLayerTag = 0u;
        if (outAlphaBounds)
            *outAlphaBounds = 0xFF00u;
        if (canonicalKey == 0u || !m_active.load(std::memory_order_acquire))
            return -1;

        {
            std::lock_guard<std::mutex> lock(m_mutex);
            const auto it = m_resident.find(canonicalKey);
            if (it != m_resident.end() && it->second.hdId > 0u)
            {
                touchLayerUnlocked(it->second.layer, it->second.isBc7);
                if (outLayerTag)
                    *outLayerTag = packLayerTag(it->second.layer, it->second.isBc7, it->second.hasLinearAlphaBleed);
                if (outAlphaBounds)
                    *outAlphaBounds = it->second.alphaBounds;
                return static_cast<int32_t>(it->second.hdId);
            }
            if (m_failed.find(canonicalKey) != m_failed.end())
                return -1;
            if (m_pending.find(canonicalKey) != m_pending.end())
                return 0;
        }

        const HdTextureEntry *entry = m_pack.find(canonicalKey);
        if (!entry)
            return -1;

        {
            std::lock_guard<std::mutex> lock(m_mutex);
            if (m_stop)
                return -1;
            if (const auto it = m_resident.find(canonicalKey); it != m_resident.end() && it->second.hdId > 0u)
            {
                touchLayerUnlocked(it->second.layer, it->second.isBc7);
                if (outLayerTag)
                    *outLayerTag = packLayerTag(it->second.layer, it->second.isBc7, it->second.hasLinearAlphaBleed);
                if (outAlphaBounds)
                    *outAlphaBounds = it->second.alphaBounds;
                return static_cast<int32_t>(it->second.hdId);
            }
            if (m_failed.find(canonicalKey) != m_failed.end())
                return -1;
            if (!m_pending.emplace(canonicalKey).second)
                return 0;
            QueueItem qi{};
            qi.kind = QueueItem::Kind::Texture;
            qi.tex = *entry;
            if (!m_promptVariant.empty() && m_variantKeys.find(canonicalKey) != m_variantKeys.end())
                qi.variant = m_promptVariant;
            m_queue.push_back(std::move(qi));
        }
        m_cv.notify_one();
        return 0;
    }

    HdWidescreenResidency GsHdTextureManager::widescreenLookupResident(uint64_t canonicalKey) const
    {
        HdWidescreenResidency res{};
        if (canonicalKey == 0u || !m_active.load(std::memory_order_acquire))
            return res;
        const HdWidescreenEntry *entry = m_pack.findWidescreen(canonicalKey);
        if (!entry)
            return res;
        res.origW = entry->origW;
        res.origH = entry->origH;
        res.wideW = entry->wideW;
        res.anchorX = entry->anchorX;
        std::lock_guard<std::mutex> lock(m_mutex);
        const auto it = m_wsResident.find(canonicalKey);
        if (it != m_wsResident.end() && it->second.hdId > 0u)
        {
            touchLayerUnlocked(it->second.layer, it->second.isBc7);
            res.hdId = static_cast<int32_t>(it->second.hdId);
            res.layerTag = packLayerTag(it->second.layer, it->second.isBc7, it->second.hasLinearAlphaBleed);
            res.alphaBounds = it->second.alphaBounds;
        }
        else if (m_wsFailed.find(canonicalKey) == m_wsFailed.end())
        {
            res.hdId = 0;
        }
        return res;
    }

    HdWidescreenResidency GsHdTextureManager::widescreenLookupOrRequest(uint64_t canonicalKey)
    {
        HdWidescreenResidency res{};
        if (canonicalKey == 0u || !m_active.load(std::memory_order_acquire))
            return res;
        const HdWidescreenEntry *entry = m_pack.findWidescreen(canonicalKey);
        if (!entry)
            return res;
        res.origW = entry->origW;
        res.origH = entry->origH;
        res.wideW = entry->wideW;
        res.anchorX = entry->anchorX;
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            if (m_stop)
                return res;
            if (const auto it = m_wsResident.find(canonicalKey); it != m_wsResident.end() && it->second.hdId > 0u)
            {
                touchLayerUnlocked(it->second.layer, it->second.isBc7);
                res.hdId = static_cast<int32_t>(it->second.hdId);
                res.layerTag = packLayerTag(it->second.layer, it->second.isBc7, it->second.hasLinearAlphaBleed);
                res.alphaBounds = it->second.alphaBounds;
                return res;
            }
            if (m_wsFailed.find(canonicalKey) != m_wsFailed.end())
                return res;
            res.hdId = 0;
            if (!m_wsPending.emplace(canonicalKey).second)
                return res;
            QueueItem qi{};
            qi.kind = QueueItem::Kind::Widescreen;
            qi.ws = *entry;
            m_queue.push_back(std::move(qi));
        }
        m_cv.notify_one();
        return res;
    }

    bool GsHdTextureManager::hasDepthEntry(uint64_t canonicalKey) const
    {
        if (canonicalKey == 0u || !m_active.load(std::memory_order_acquire))
            return false;
        return m_pack.findDepth(canonicalKey) != nullptr;
    }

    std::shared_ptr<const GSEteDepthMap> GsHdTextureManager::depthLookupOrRequest(uint64_t canonicalKey)
    {
        if (canonicalKey == 0u || !m_active.load(std::memory_order_acquire))
            return nullptr;
        const HdDepthEntry *entry = m_pack.findDepth(canonicalKey);
        if (!entry)
            return nullptr;
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            if (m_stop)
                return nullptr;
            if (auto it = m_depthCache.find(canonicalKey); it != m_depthCache.end())
            {
                it->second.lastTouch = ++m_depthTouchTick;
                return it->second.map;
            }
            if (m_depthFailed.find(canonicalKey) != m_depthFailed.end())
                return nullptr;
            if (!m_depthPending.emplace(canonicalKey).second)
                return nullptr;
            QueueItem qi{};
            qi.kind = QueueItem::Kind::Depth;
            qi.depth = *entry;
            m_queue.push_front(std::move(qi));
        }
        m_cv.notify_one();
        return nullptr;
    }

    void GsHdTextureManager::queryLights(uint64_t canonicalKey, std::vector<GSSceneLight> &out) const
    {
        if (canonicalKey == 0u || !m_active.load(std::memory_order_acquire))
            return;
        const auto *entries = m_pack.findLights(canonicalKey);
        if (!entries || entries->empty())
            return;
        const size_t n = std::min(entries->size(), kHdPackMaxLightsPerScene);
        out.reserve(out.size() + n);
        for (size_t i = 0u; i < n; ++i)
        {
            const HdLightEntry &e = (*entries)[i];
            GSSceneLight lt{};
            lt.u = e.u;
            lt.v = e.v;
            lt.radius2d = e.radius2d;
            lt.intensity = e.intensity;
            lt.r = static_cast<float>(e.r) / 255.0f;
            lt.g = static_cast<float>(e.g) / 255.0f;
            lt.b = static_cast<float>(e.b) / 255.0f;
            lt.posX = e.posX;
            lt.posY = e.posY;
            lt.posZ = e.posZ;
            lt.radius3d = e.radius3d;
            lt.origW = e.origW;
            lt.origH = e.origH;
            lt.wideW = e.wideW;
            lt.anchorX = e.anchorX;
            lt.flags = e.flags | kSceneLightHas2d;
            if ((e.flags & kSceneLight2dOnly) == 0u && e.radius3d > 0.0f)
                lt.flags |= kSceneLightHas3d;
            out.push_back(lt);
        }
    }

    void GsHdTextureManager::touchLayersMask(uint32_t bc7Mask, uint32_t rgbaMask)
    {
        if (bc7Mask == 0u && rgbaMask == 0u)
            return;
        std::lock_guard<std::mutex> lock(m_mutex);
        for (uint32_t m = bc7Mask & ((1u << kMaxTrackedLayers) - 1u); m; m &= m - 1u)
            touchLayerUnlocked(static_cast<uint32_t>(std::countr_zero(m)), true);
        for (uint32_t m = rgbaMask & ((1u << kMaxTrackedLayers) - 1u); m; m &= m - 1u)
            touchLayerUnlocked(static_cast<uint32_t>(std::countr_zero(m)), false);
    }

    void GsHdTextureManager::drainCompleted(std::vector<CompletedHdImage> &out, size_t maxCount, size_t maxBytes)
    {
        out.clear();
        if (!m_active.load(std::memory_order_acquire))
            return;

        std::lock_guard<std::mutex> lock(m_mutex);
        size_t totalBytes = 0u;
        while (!m_completed.empty() && out.size() < maxCount)
        {
            const size_t itemBytes = m_completed.front().image.data.size();
            if (!out.empty() && totalBytes + itemBytes > maxBytes)
                break;
            totalBytes += itemBytes;
            out.push_back(std::move(m_completed.front()));
            m_completed.pop_front();
        }
    }

    void GsHdTextureManager::requeueCompleted(std::vector<CompletedHdImage> &items)
    {
        if (items.empty() || !m_active.load(std::memory_order_acquire))
        {
            items.clear();
            return;
        }
        std::lock_guard<std::mutex> lock(m_mutex);
        if (m_stop)
        {
            items.clear();
            return;
        }
        for (size_t i = items.size(); i > 0u; --i)
        {
            CompletedHdImage &item = items[i - 1u];
            const auto &pend = item.isWidescreen ? m_wsPending : m_pending;
            if (item.key != 0u && pend.find(item.key) != pend.end())
                m_completed.push_front(std::move(item));
        }
        items.clear();
    }

    void GsHdTextureManager::markResident(uint64_t key, uint32_t hdId, uint32_t layer, bool isBc7, bool isWidescreen,
                                          uint16_t alphaBounds, bool hasLinearAlphaBleed)
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        (isWidescreen ? m_wsPending : m_pending).erase(key);
        if (hdId > 0u)
        {
            (isWidescreen ? m_wsResident : m_resident)[key] = ResidentInfo{hdId, layer, isBc7, hasLinearAlphaBleed, alphaBounds};
            touchLayerUnlocked(layer, isBc7);
        }
    }

    void GsHdTextureManager::markFailed(uint64_t key, bool isWidescreen)
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        (isWidescreen ? m_wsPending : m_pending).erase(key);
        (isWidescreen ? m_wsFailed : m_failed).insert(key);
    }

    uint32_t GsHdTextureManager::pickEvictionLayer(bool isBc7, uint32_t layerCount, uint32_t curLayer, uint32_t nonEmptyMask) const
    {
        if (layerCount <= 1u)
            return 0u;
        std::lock_guard<std::mutex> lock(m_mutex);
        const auto &touches = isBc7 ? m_layerTouchBc7 : m_layerTouchRgba;
        const uint32_t limit = std::min<uint32_t>(layerCount, static_cast<uint32_t>(kMaxTrackedLayers));
        auto pickFromMask = [&](uint32_t mask, bool skipCur, uint32_t &outLayer) {
            uint64_t bestTick = UINT64_MAX;
            bool found = false;
            for (uint32_t l = 0u; l < limit; ++l)
            {
                if (skipCur && l == curLayer)
                    continue;
                if ((mask & (1u << l)) == 0u)
                    continue;
                if (!found || touches[l] < bestTick)
                {
                    bestTick = touches[l];
                    outLayer = l;
                    found = true;
                }
            }
            return found;
        };
        uint32_t best = (curLayer + 1u) % limit;
        if (pickFromMask(nonEmptyMask, true, best))
            return best;
        if (pickFromMask(nonEmptyMask, false, best))
            return best;
        (void)pickFromMask(0xFFFFFFFFu, true, best);
        return best;
    }

    void GsHdTextureManager::evictLayer(uint32_t layer, bool isBc7)
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        if (layer < kMaxTrackedLayers)
            (isBc7 ? m_layerTouchBc7 : m_layerTouchRgba)[layer] = 0u;
        for (auto it = m_resident.begin(); it != m_resident.end();)
        {
            if (it->second.layer == layer && it->second.isBc7 == isBc7)
                it = m_resident.erase(it);
            else
                ++it;
        }
        for (auto it = m_wsResident.begin(); it != m_wsResident.end();)
        {
            if (it->second.layer == layer && it->second.isBc7 == isBc7)
                it = m_wsResident.erase(it);
            else
                ++it;
        }
    }

    void GsHdTextureManager::resetResident()
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_touchTick = 0u;
        m_layerTouchBc7.fill(0u);
        m_layerTouchRgba.fill(0u);
        m_resident.clear();
        m_wsResident.clear();
        m_completed.clear();
        m_pending.clear();
        m_failed.clear();
        m_wsPending.clear();
        m_wsFailed.clear();
        m_depthPending.clear();
        m_depthFailed.clear();
        m_depthCache.clear();
        m_depthTouchTick = 0u;
        m_queue.clear();
    }

    HdStatsSnapshot GsHdTextureManager::statsSnapshot() const
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        return HdStatsSnapshot{
            m_resident.size() + m_wsResident.size(),
            m_queue.size(),
            m_completed.size(),
            m_pending.size() + m_wsPending.size(),
            m_failed.size() + m_wsFailed.size(),
        };
    }

    void GsHdTextureManager::workerLoop()
    {
        for (;;)
        {
            QueueItem item{};
            {
                std::unique_lock<std::mutex> lock(m_mutex);
                m_cv.wait(lock, [&] { return m_stop || !m_queue.empty(); });
                if (m_stop)
                    return;
                item = std::move(m_queue.front());
                m_queue.pop_front();
            }

            if (item.kind == QueueItem::Kind::Depth)
            {
                HdDecodedDepth decoded{};
                std::string err;
                const bool ok = m_pack.decodeDepthEntry(item.depth, decoded, &err);
                std::lock_guard<std::mutex> lock(m_mutex);
                if (m_stop)
                    return;
                m_depthPending.erase(item.depth.key);
                if (ok)
                {
                    auto map = std::make_shared<GSEteDepthMap>();
                    map->key = item.depth.key;
                    map->depthFormat = static_cast<uint8_t>(decoded.depthFormat);
                    map->normalFormat = static_cast<uint8_t>(decoded.normalFormat);
                    map->width = decoded.width;
                    map->height = decoded.height;
                    map->origW = decoded.origW;
                    map->origH = decoded.origH;
                    map->wideW = decoded.wideW;
                    map->anchorX = decoded.anchorX;
                    map->depthScale = decoded.depthScale;
                    map->depthBias = decoded.depthBias;
                    map->depthData = std::move(decoded.depthData);
                    // shortcut: normalData has no GPU pass yet; release host buffer until J.4 normal sampling
                    map->normalFormat = 0u;
                    map->normalData.clear();
                    if (m_depthCache.size() >= kMaxCachedDepthMaps)
                    {
                        auto oldest = m_depthCache.begin();
                        for (auto it = m_depthCache.begin(); it != m_depthCache.end(); ++it)
                            if (it->second.lastTouch < oldest->second.lastTouch)
                                oldest = it;
                        m_depthCache.erase(oldest);
                    }
                    m_depthCache[item.depth.key] = CachedDepthEntry{std::move(map), ++m_depthTouchTick};
                }
                else
                {
                    std::fprintf(stderr, "[gs:hd] depth decode failed for %016llx (%s): %s\n",
                                 static_cast<unsigned long long>(item.depth.key),
                                 item.depth.relPathDepth.c_str(),
                                 err.c_str());
                    m_depthFailed.insert(item.depth.key);
                }
                continue;
            }

            const bool isWs = (item.kind == QueueItem::Kind::Widescreen);
            HdDecodedImage decoded{};
            std::string err;
            const bool ok = isWs
                                ? m_pack.decodeWidescreenEntry(item.ws, decoded, &err)
                                : m_pack.decodeEntryWithVariant(item.tex, item.variant, decoded, &err);
            const uint64_t key = isWs ? item.ws.key : item.tex.key;
            const uint16_t origW = isWs ? item.ws.wideW : item.tex.origW;
            const uint16_t origH = isWs ? item.ws.origH : item.tex.origH;
            const char *relPath = isWs ? item.ws.relPath.c_str() : item.tex.relPath.c_str();

            std::lock_guard<std::mutex> lock(m_mutex);
            if (m_stop)
                return;
            // Discard stale variant decodes if prompt variant changed while the worker was decoding.
            if (!isWs && m_variantKeys.find(key) != m_variantKeys.end() && item.variant != m_promptVariant)
                continue;
            if (ok)
            {
                m_completed.push_back(CompletedHdImage{key, origW, origH, isWs, std::move(decoded)});
            }
            else
            {
                std::fprintf(stderr, "[gs:hd] decode failed for %016llx (%s): %s\n",
                             static_cast<unsigned long long>(key),
                             relPath,
                             err.c_str());
                (isWs ? m_wsPending : m_pending).erase(key);
                (isWs ? m_wsFailed : m_failed).insert(key);
            }
        }
    }
} // namespace ps2gs
