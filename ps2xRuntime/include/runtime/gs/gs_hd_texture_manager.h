#pragma once

#include "runtime/gs/gs_hd_texture_pack.h"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace ps2gs
{
    struct CompletedHdImage
    {
        uint64_t key = 0u;
        uint16_t origW = 0u;
        uint16_t origH = 0u;
        bool isWidescreen = false;
        HdDecodedImage image;
    };

    struct HdWidescreenResidency
    {
        int32_t hdId = -1;
        uint8_t layerTag = 0u;
        uint16_t origW = 0u;
        uint16_t origH = 0u;
        uint16_t wideW = 0u;
        uint16_t anchorX = 0u;
    };

    struct HdStatsSnapshot
    {
        size_t resident = 0u;
        size_t queued = 0u;
        size_t completed = 0u;
        size_t pending = 0u;
        size_t failed = 0u;
    };

    class GsHdTextureManager
    {
    public:
        GsHdTextureManager() = default;
        ~GsHdTextureManager();

        GsHdTextureManager(const GsHdTextureManager &) = delete;
        GsHdTextureManager &operator=(const GsHdTextureManager &) = delete;

        bool configure(bool enabled, const std::string &packDir, const std::string &gameId);
        bool isSameLoadedPack(const std::string &packDir, const std::string &gameId) const;
        static std::filesystem::path resolvePackDir(const std::string &packDir, const std::string &gameId);
        void shutdown();

        bool active() const { return m_active.load(std::memory_order_acquire); }
        size_t entryCount() const { return m_pack.size() + m_pack.widescreenSize(); }

        // Returns resident hdId (> 0), or 0 if not yet resident.
        int32_t lookupResident(uint64_t canonicalKey, uint8_t *outLayerTag = nullptr) const;

        // Returns: > 0 resident hdId, 0 pending/enqueued, -1 not in pack or failed/inactive.
        int32_t lookupOrRequest(uint64_t canonicalKey, uint8_t *outLayerTag = nullptr);

        HdWidescreenResidency widescreenLookupResident(uint64_t canonicalKey) const;
        HdWidescreenResidency widescreenLookupOrRequest(uint64_t canonicalKey);

        void touchLayersMask(uint32_t bc7Mask, uint32_t rgbaMask);

        void drainCompleted(std::vector<CompletedHdImage> &out,
                            size_t maxCount = 32u,
                            size_t maxBytes = 12u * 1024u * 1024u);
        void requeueCompleted(std::vector<CompletedHdImage> &items);

        void markResident(uint64_t key, uint32_t hdId, uint32_t layer, bool isBc7, bool isWidescreen = false);
        void markFailed(uint64_t key, bool isWidescreen = false);
        uint32_t pickEvictionLayer(bool isBc7, uint32_t layerCount, uint32_t curLayer,
                                   uint32_t nonEmptyMask = 0xFFFFFFFFu) const;
        void evictLayer(uint32_t layer, bool isBc7);
        void resetResident();
        HdStatsSnapshot statsSnapshot() const;

    private:
        struct ResidentInfo
        {
            uint32_t hdId = 0u;
            uint32_t layer = 0u;
            bool isBc7 = false;
        };

        static constexpr size_t kMaxTrackedLayers = 16u;
        void touchLayerUnlocked(uint32_t layer, bool isBc7) const;
        void workerLoop();

        HdTexturePack m_pack;
        std::filesystem::path m_loadedDir;
        std::atomic<bool> m_active{false};

        mutable std::mutex m_mutex;
        std::condition_variable m_cv;
        bool m_stop = false;
        std::vector<std::thread> m_workers;

        mutable uint64_t m_touchTick = 0u;
        mutable std::array<uint64_t, kMaxTrackedLayers> m_layerTouchBc7{};
        mutable std::array<uint64_t, kMaxTrackedLayers> m_layerTouchRgba{};

        struct QueueItem
        {
            bool isWidescreen = false;
            HdTextureEntry tex{};
            HdWidescreenEntry ws{};
        };

        std::deque<QueueItem> m_queue;
        std::deque<CompletedHdImage> m_completed;
        std::unordered_set<uint64_t> m_pending;
        std::unordered_set<uint64_t> m_failed;
        std::unordered_map<uint64_t, ResidentInfo> m_resident;
        std::unordered_set<uint64_t> m_wsPending;
        std::unordered_set<uint64_t> m_wsFailed;
        std::unordered_map<uint64_t, ResidentInfo> m_wsResident;
    };
} // namespace ps2gs
