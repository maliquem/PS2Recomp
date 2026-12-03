#ifndef PS2_GIF_ARBITER_H
#define PS2_GIF_ARBITER_H

#include <cstdint>
#include <functional>
#include <vector>

namespace ps2x::state
{
    class Archive;
}

enum class GifPathId : uint8_t
{
    Path1 = 1,
    Path2 = 2,
    Path3 = 3,
};

// PS2X_GS_GPU (diagnosis): where the GS packet being processed came from. path 0 = not tagged; for PATH1 also the
// entry PC (bytes) of the VU1 program that kicked it. g_vu1ProgPc is the last MSCAL's.
struct GsSource
{
    uint8_t path = 0u;
    uint32_t vu1Pc = ~0u;
};
inline GsSource g_gsSource{};
inline uint32_t g_vu1ProgPc = ~0u;
enum class GSDrawTag : uint8_t;

struct GsDrawTagState
{
    uint8_t tag = 0; // GSDrawTag::Scene
    bool explicitTag = false;
};

inline thread_local GsDrawTagState g_gsDrawTag{};

struct GsDrawTagScope
{
    GsDrawTagState prev = g_gsDrawTag;
    explicit GsDrawTagScope(uint8_t tag, bool explicitTag = true)
    {
        g_gsDrawTag = GsDrawTagState{tag, explicitTag};
    }
    explicit GsDrawTagScope(GsDrawTagState state) { g_gsDrawTag = state; }
    ~GsDrawTagScope() { g_gsDrawTag = prev; }
};

struct GsSourceScope
{
    GsSource prev = g_gsSource;
    explicit GsSourceScope(GsSource s) { g_gsSource = s; }
    ~GsSourceScope() { g_gsSource = prev; }
};

struct GifArbiterPacket
{
    GifPathId pathId;
    bool path2DirectHl = false;
    bool path3Image = false;
    uint32_t offset = 0u;
    uint32_t size = 0u;
    GsDrawTagState drawTag{};
};

class GifArbiter
{
public:
    using ProcessPacketFn = std::function<void(const uint8_t *, uint32_t)>;

    GifArbiter() = default;
    explicit GifArbiter(ProcessPacketFn processFn);

    void setProcessPacketFn(ProcessPacketFn fn) { m_processFn = std::move(fn); }

    void submit(GifPathId pathId, const uint8_t *data, uint32_t sizeBytes, bool path2DirectHl = false);

    void drain();
    bool empty() const { return m_queue.empty(); }
    void stateIo(ps2x::state::Archive &ar);

private:
    ProcessPacketFn m_processFn;
    std::vector<GifArbiterPacket> m_queue;
    std::vector<uint8_t> m_arena;

    static bool isImagePacket(const uint8_t *data, uint32_t sizeBytes);
    static uint8_t pathPriority(GifPathId id);
};

#endif
