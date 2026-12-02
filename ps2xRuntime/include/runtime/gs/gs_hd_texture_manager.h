#pragma once

#include "runtime/gs/gs_hd_texture_pack.h"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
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
        HdDecodedImage image;
    };

    class GsHdTextureManager
    {
    public:
        GsHdTextureManager() = default;
        ~GsHdTextureManager();

        GsHdTextureManager(const GsHdTextureManager &) = delete;
        GsHdTextureManager &operator=(const GsHdTextureManager &) = delete;

        bool configure(bool enabled, const std::string &packDir, const std::string &gameId);
        void shutdown();

        bool active() const { return m_active.load(std::memory_order_acquire); }
        size_t entryCount() const { return m_pack.size(); }

        // Returns resident hdId (> 0), or 0 if not yet resident.
        int32_t lookupResident(uint64_t canonicalKey) const;

        // Returns: > 0 resident hdId, 0 pending/enqueued, -1 not in pack or failed/inactive.
        int32_t lookupOrRequest(uint64_t canonicalKey);

        void drainCompleted(std::vector<CompletedHdImage> &out,
                            size_t maxCount = 32u,
                            size_t maxBytes = 12u * 1024u * 1024u);
        void requeueCompleted(std::vector<CompletedHdImage> &items);

        void markResident(uint64_t key, uint32_t hdId, uint32_t layer, bool isBc7);
        void markFailed(uint64_t key);
        void evictLayer(uint32_t layer, bool isBc7);
        void resetResident();

    private:
        struct ResidentInfo
        {
            uint32_t hdId = 0u;
            uint32_t layer = 0u;
            bool isBc7 = false;
        };

        void workerLoop();

        HdTexturePack m_pack;
        std::atomic<bool> m_active{false};

        mutable std::mutex m_mutex;
        std::condition_variable m_cv;
        bool m_stop = false;
        std::thread m_worker;

        std::deque<HdTextureEntry> m_queue;
        std::deque<CompletedHdImage> m_completed;
        std::unordered_set<uint64_t> m_pending;
        std::unordered_set<uint64_t> m_failed;
        std::unordered_map<uint64_t, ResidentInfo> m_resident;
    };
} // namespace ps2gs
