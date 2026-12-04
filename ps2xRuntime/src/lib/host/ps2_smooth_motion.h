#pragma once

#include "runtime/gs/gs_types.h"

#include <cstdint>
#include <vector>

namespace ps2host
{

struct SmoothMotionPacerConfig
{
    double refreshHz = 60.0;
    int targetFps = 0; // 0 = Auto (display refresh)
};

class SmoothMotionPacer
{
public:
    static constexpr int kMaxExtra = 7;

    void reset();
    void onRealFrame(double nowS, uint64_t vsyncTick, uint64_t drawSequence, bool canInterpolate,
                     const SmoothMotionPacerConfig &cfg);
    void recordRedrawCost(double costS);

    bool popDuePhase(double nowS, double &outPhaseT);
    double nextWakeupS(double nowS, double hostPeriodS) const;

    int plannedExtra() const { return m_extraCount; }
    bool breakerTripped() const { return m_breakerTripped; }
    double flipPeriodS() const { return m_flipS; }
    double costEmaS() const { return m_costEmaS; }

private:
    struct Slot
    {
        double phaseT = 0.0;
        double dueS = 0.0;
    };

    void plan(double nowS, bool canInterpolate, const SmoothMotionPacerConfig &cfg);

    bool m_hasPrevReal = false;
    uint64_t m_lastVsyncTick = 0u;
    uint64_t m_lastDrawSequence = 0u;
    double m_lastFlipS = 0.0;
    double m_flipS = 1.0 / 60.0;
    uint64_t m_flipCount = 0u;

    double m_costEmaS = 0.0;
    uint64_t m_costSamples = 0u;
    bool m_hasCost = false;

    bool m_breakerTripped = false;
    int m_overloadStreak = 0;
    int m_probeCounter = 0;
    int m_ceilingMaxExtra = kMaxExtra;

    double m_flipStartS = 0.0;
    double m_intervalS = 1.0 / 60.0;
    Slot m_slots[kMaxExtra]{};
    int m_extraCount = 0;
    int m_nextSlotIdx = 0;
};

class SmoothMotionMatcher
{
public:
    enum class DrawClass : uint8_t
    {
        Unchanged = 0,
        MatchedVertex = 1,
        CameraRigid = 2,
        BackgroundSprite = 3,
        Path2Perspective = 4,
    };

    struct DrawPlan
    {
        DrawClass cls = DrawClass::Unchanged;
        bool hasVertOlder[3]{};
        float olderX[3]{};
        float olderY[3]{};
        float olderZ[3]{};
        float olderS[3]{};
        float olderT[3]{};
        float olderQ[3]{};
        float bgDx = 0.0f;
        float bgDy = 0.0f;
    };

    struct FitResult
    {
        bool ok = false;
        bool hasCameraFit = false;
        double q[4]{1.0, 0.0, 0.0, 0.0};
        double R[3][3]{{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};
        double t[3]{0.0, 0.0, 0.0};
        double camAngleDeg = 0.0;
        double camTrans = 0.0;
        uint32_t matchedPairs = 0u;
        uint32_t inlierPairs = 0u;
        std::vector<DrawPlan> plans;
    };

    FitResult fit(const GSRedrawSnapshot &older, const GSRedrawSnapshot &newer,
                  const GSCameraData &olderCam, const GSCameraData &newerCam) const;

    void place(const GSRedrawSnapshot &newer, const GSCameraData &olderCam, const GSCameraData &newerCam,
               const FitResult &fitResult, double phaseT, std::vector<GSRedrawDraw> &outDraws) const;
};

} // namespace ps2host
