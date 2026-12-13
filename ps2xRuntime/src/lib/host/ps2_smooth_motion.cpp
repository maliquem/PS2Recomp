#include "ps2_smooth_motion.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <unordered_map>

namespace ps2host
{

namespace
{

static_assert(sizeof(GpuSpriteDraw) <= 256u, "GpuSpriteDraw exceeds GSRedrawDraw::gpuDraw");
static_assert(sizeof(GpuTriangleDraw) <= 256u, "GpuTriangleDraw exceeds GSRedrawDraw::gpuDraw");

constexpr double kBudgetRatio = 0.85;
constexpr uint64_t kColdFrames = 6u;
constexpr double kEmaAlpha = 0.15;
constexpr int kProbeInterval = 180;
constexpr int kOverloadThreshold = 2;
constexpr double kPi = 3.14159265358979323846;

struct Vec3
{
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
};

Vec3 operator+(const Vec3 &a, const Vec3 &b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
Vec3 operator-(const Vec3 &a, const Vec3 &b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
Vec3 operator*(double s, const Vec3 &a) { return {s * a.x, s * a.y, s * a.z}; }
double dot3(const Vec3 &a, const Vec3 &b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
Vec3 cross3(const Vec3 &a, const Vec3 &b)
{
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
double norm2(const Vec3 &a) { return dot3(a, a); }

void quatToMat(const double q[4], double R[3][3])
{
    const double w = q[0], x = q[1], y = q[2], z = q[3];
    R[0][0] = 1.0 - 2.0 * (y * y + z * z);
    R[0][1] = 2.0 * (x * y - w * z);
    R[0][2] = 2.0 * (x * z + w * y);
    R[1][0] = 2.0 * (x * y + w * z);
    R[1][1] = 1.0 - 2.0 * (x * x + z * z);
    R[1][2] = 2.0 * (y * z - w * x);
    R[2][0] = 2.0 * (x * z - w * y);
    R[2][1] = 2.0 * (y * z + w * x);
    R[2][2] = 1.0 - 2.0 * (x * x + y * y);
}

void slerpQuat(const double a[4], const double b[4], double t, double out[4])
{
    double dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
    double bb[4]{b[0], b[1], b[2], b[3]};
    if (dot < 0.0)
    {
        dot = -dot;
        for (int i = 0; i < 4; ++i)
            bb[i] = -bb[i];
    }
    if (dot > 0.9995)
    {
        double len2 = 0.0;
        for (int i = 0; i < 4; ++i)
        {
            out[i] = a[i] + t * (bb[i] - a[i]);
            len2 += out[i] * out[i];
        }
        const double inv = 1.0 / std::sqrt(std::max(len2, 1e-18));
        for (int i = 0; i < 4; ++i)
            out[i] *= inv;
        return;
    }
    const double theta0 = std::acos(std::clamp(dot, -1.0, 1.0));
    const double theta = theta0 * t;
    const double sinTheta = std::sin(theta);
    const double sinTheta0 = std::sin(theta0);
    const double s0 = std::cos(theta) - dot * sinTheta / sinTheta0;
    const double s1 = sinTheta / sinTheta0;
    for (int i = 0; i < 4; ++i)
        out[i] = s0 * a[i] + s1 * bb[i];
}

Vec3 applyMat(const double R[3][3], const Vec3 &v)
{
    return {
        R[0][0] * v.x + R[0][1] * v.y + R[0][2] * v.z,
        R[1][0] * v.x + R[1][1] * v.y + R[1][2] * v.z,
        R[2][0] * v.x + R[2][1] * v.y + R[2][2] * v.z,
    };
}

Vec3 applyMatT(const double R[3][3], const Vec3 &v)
{
    return {
        R[0][0] * v.x + R[1][0] * v.y + R[2][0] * v.z,
        R[0][1] * v.x + R[1][1] * v.y + R[2][1] * v.z,
        R[0][2] * v.x + R[1][2] * v.y + R[2][2] * v.z,
    };
}

// Horn's quaternion method: finds (q, t) minimizing sum || R(q)*p_i + t - q_i ||^2
bool hornFit(const Vec3 *p, const Vec3 *qPts, size_t n, double outQ[4], double outR[3][3], Vec3 &outT)
{
    if (n < 3u)
        return false;
    Vec3 cp{}, cq{};
    for (size_t i = 0; i < n; ++i)
    {
        cp = cp + p[i];
        cq = cq + qPts[i];
    }
    const double invN = 1.0 / static_cast<double>(n);
    cp = invN * cp;
    cq = invN * cq;

    double S[3][3]{};
    for (size_t i = 0; i < n; ++i)
    {
        const Vec3 dp = p[i] - cp;
        const Vec3 dq = qPts[i] - cq;
        S[0][0] += dp.x * dq.x; S[0][1] += dp.x * dq.y; S[0][2] += dp.x * dq.z;
        S[1][0] += dp.y * dq.x; S[1][1] += dp.y * dq.y; S[1][2] += dp.y * dq.z;
        S[2][0] += dp.z * dq.x; S[2][1] += dp.z * dq.y; S[2][2] += dp.z * dq.z;
    }

    double N[4][4]{};
    N[0][0] = S[0][0] + S[1][1] + S[2][2];
    N[0][1] = S[1][2] - S[2][1];
    N[0][2] = S[2][0] - S[0][2];
    N[0][3] = S[0][1] - S[1][0];
    N[1][0] = N[0][1];
    N[1][1] = S[0][0] - S[1][1] - S[2][2];
    N[1][2] = S[0][1] + S[1][0];
    N[1][3] = S[2][0] + S[0][2];
    N[2][0] = N[0][2];
    N[2][1] = N[1][2];
    N[2][2] = -S[0][0] + S[1][1] - S[2][2];
    N[2][3] = S[1][2] + S[2][1];
    N[3][0] = N[0][3];
    N[3][1] = N[1][3];
    N[3][2] = N[2][3];
    N[3][3] = -S[0][0] - S[1][1] + S[2][2];

    // Jacobi eigensolver for 4x4 symmetric matrix N
    double V[4][4]{
        {1.0, 0.0, 0.0, 0.0},
        {0.0, 1.0, 0.0, 0.0},
        {0.0, 0.0, 1.0, 0.0},
        {0.0, 0.0, 0.0, 1.0},
    };
    for (int iter = 0; iter < 32; ++iter)
    {
        int pIdx = 0, qIdx = 1;
        double maxOff = std::abs(N[0][1]);
        for (int r = 0; r < 4; ++r)
        {
            for (int c = r + 1; c < 4; ++c)
            {
                const double a = std::abs(N[r][c]);
                if (a > maxOff)
                {
                    maxOff = a;
                    pIdx = r;
                    qIdx = c;
                }
            }
        }
        if (maxOff < 1e-12)
            break;
        const double app = N[pIdx][pIdx];
        const double aqq = N[qIdx][qIdx];
        const double apq = N[pIdx][qIdx];
        const double tau = (aqq - app) / (2.0 * apq);
        const double t = (tau >= 0.0) ? 1.0 / (tau + std::sqrt(1.0 + tau * tau))
                                      : -1.0 / (-tau + std::sqrt(1.0 + tau * tau));
        const double c = 1.0 / std::sqrt(1.0 + t * t);
        const double s = t * c;
        N[pIdx][pIdx] = app - t * apq;
        N[qIdx][qIdx] = aqq + t * apq;
        N[pIdx][qIdx] = 0.0;
        N[qIdx][pIdx] = 0.0;
        for (int k = 0; k < 4; ++k)
        {
            if (k == pIdx || k == qIdx)
                continue;
            const double nkp = N[k][pIdx];
            const double nkq = N[k][qIdx];
            N[k][pIdx] = N[pIdx][k] = c * nkp - s * nkq;
            N[k][qIdx] = N[qIdx][k] = s * nkp + c * nkq;
        }
        for (int k = 0; k < 4; ++k)
        {
            const double vkp = V[k][pIdx];
            const double vkq = V[k][qIdx];
            V[k][pIdx] = c * vkp - s * vkq;
            V[k][qIdx] = s * vkp + c * vkq;
        }
    }

    int best = 0;
    for (int i = 1; i < 4; ++i)
    {
        if (N[i][i] > N[best][best])
            best = i;
    }
    double len2 = 0.0;
    for (int i = 0; i < 4; ++i)
    {
        outQ[i] = V[i][best];
        len2 += outQ[i] * outQ[i];
    }
    if (len2 < 1e-16)
        return false;
    const double inv = 1.0 / std::sqrt(len2);
    for (int i = 0; i < 4; ++i)
        outQ[i] *= inv;
    if (outQ[0] < 0.0)
    {
        for (int i = 0; i < 4; ++i)
            outQ[i] = -outQ[i];
    }
    quatToMat(outQ, outR);
    outT = cq - applyMat(outR, cp);
    return true;
}

bool invert4x4(const float *m, double out[16])
{
    double inv[16]{};
    inv[0] = m[5] * m[10] * m[15] - m[5] * m[11] * m[14] - m[9] * m[6] * m[15] + m[9] * m[7] * m[14] + m[13] * m[6] * m[11] - m[13] * m[7] * m[10];
    inv[4] = -m[4] * m[10] * m[15] + m[4] * m[11] * m[14] + m[8] * m[6] * m[15] - m[8] * m[7] * m[14] - m[12] * m[6] * m[11] + m[12] * m[7] * m[10];
    inv[8] = m[4] * m[9] * m[15] - m[4] * m[11] * m[13] - m[8] * m[5] * m[15] + m[8] * m[7] * m[13] + m[12] * m[5] * m[11] - m[12] * m[7] * m[9];
    inv[12] = -m[4] * m[9] * m[14] + m[4] * m[10] * m[13] + m[8] * m[5] * m[14] - m[8] * m[6] * m[13] - m[12] * m[5] * m[10] + m[12] * m[6] * m[9];
    inv[1] = -m[1] * m[10] * m[15] + m[1] * m[11] * m[14] + m[9] * m[2] * m[15] - m[9] * m[3] * m[14] - m[13] * m[2] * m[11] + m[13] * m[3] * m[10];
    inv[5] = m[0] * m[10] * m[15] - m[0] * m[11] * m[14] - m[8] * m[2] * m[15] + m[8] * m[3] * m[14] + m[12] * m[2] * m[11] - m[12] * m[3] * m[10];
    inv[9] = -m[0] * m[9] * m[15] + m[0] * m[11] * m[13] + m[8] * m[1] * m[15] - m[8] * m[3] * m[13] - m[12] * m[1] * m[11] + m[12] * m[3] * m[9];
    inv[13] = m[0] * m[9] * m[14] - m[0] * m[10] * m[13] - m[8] * m[1] * m[14] + m[8] * m[2] * m[13] + m[12] * m[1] * m[10] - m[12] * m[2] * m[9];
    inv[2] = m[1] * m[6] * m[15] - m[1] * m[7] * m[14] - m[5] * m[2] * m[15] + m[5] * m[3] * m[14] + m[13] * m[2] * m[7] - m[13] * m[3] * m[6];
    inv[6] = -m[0] * m[6] * m[15] + m[0] * m[7] * m[14] + m[4] * m[2] * m[15] - m[4] * m[3] * m[14] - m[12] * m[2] * m[7] + m[12] * m[3] * m[6];
    inv[10] = m[0] * m[5] * m[15] - m[0] * m[7] * m[13] - m[4] * m[1] * m[15] + m[4] * m[3] * m[13] + m[12] * m[1] * m[7] - m[12] * m[3] * m[5];
    inv[14] = -m[0] * m[5] * m[14] + m[0] * m[6] * m[13] + m[4] * m[1] * m[14] - m[4] * m[2] * m[13] - m[12] * m[1] * m[6] + m[12] * m[2] * m[5];
    inv[3] = -m[1] * m[6] * m[11] + m[1] * m[7] * m[10] + m[5] * m[2] * m[11] - m[5] * m[3] * m[10] - m[9] * m[2] * m[7] + m[9] * m[3] * m[6];
    inv[7] = m[0] * m[6] * m[11] - m[0] * m[7] * m[10] - m[4] * m[2] * m[11] + m[4] * m[3] * m[10] + m[8] * m[2] * m[7] - m[8] * m[3] * m[6];
    inv[11] = -m[0] * m[5] * m[11] + m[0] * m[7] * m[9] + m[4] * m[1] * m[11] - m[4] * m[3] * m[9] - m[8] * m[1] * m[7] + m[8] * m[3] * m[5];
    inv[15] = m[0] * m[5] * m[10] - m[0] * m[6] * m[9] - m[4] * m[1] * m[10] + m[4] * m[2] * m[9] + m[8] * m[1] * m[6] - m[8] * m[2] * m[5];
    const double det = m[0] * inv[0] + m[1] * inv[4] + m[2] * inv[8] + m[3] * inv[12];
    if (std::abs(det) < 1e-12)
        return false;
    const double invDet = 1.0 / det;
    for (int i = 0; i < 16; ++i)
        out[i] = inv[i] * invDet;
    return true;
}

void mulMat4Vec4(const float m[16], const double v[4], double out[4])
{
    for (int r = 0; r < 4; ++r)
        out[r] = m[r] * v[0] + m[4 + r] * v[1] + m[8 + r] * v[2] + m[12 + r] * v[3];
}

void mulMat4Vec4D(const double m[16], const double v[4], double out[4])
{
    for (int r = 0; r < 4; ++r)
        out[r] = m[r] * v[0] + m[4 + r] * v[1] + m[8 + r] * v[2] + m[12 + r] * v[3];
}

bool projectWorld(const GSCameraData &cam, const Vec3 &world, float &outX, float &outY, float &outQ)
{
    if (!cam.valid || std::abs(cam.viewport[2]) < 1.0f || std::abs(cam.viewport[3]) < 1.0f)
        return false;
    const double sx = static_cast<double>(cam.viewport[2]) * 0.5;
    const double sy = static_cast<double>(cam.viewport[3]) * 0.5;
    const double cx = static_cast<double>(cam.viewport[0]) + sx;
    const double cy = static_cast<double>(cam.viewport[1]) + sy;
    double v4[4]{world.x, world.y, world.z, 1.0};
    double clip[4]{};
    if (cam.clipSpace)
    {
        double viewV[4]{};
        mulMat4Vec4(cam.view, v4, viewV);
        mulMat4Vec4(cam.proj, viewV, clip);
    }
    else
    {
        mulMat4Vec4(cam.proj, v4, clip);
    }
    if (clip[3] <= 1e-5)
        return false;
    const double invW = 1.0 / clip[3];
    outX = static_cast<float>(clip[0] * invW * sx + cx);
    outY = static_cast<float>(clip[1] * invW * sy + cy);
    outQ = static_cast<float>(invW);
    return true;
}

int32_t ceilPixel(int32_t v124)
{
    return (v124 + 15) >> 4;
}

double divideBySampleArea(double invArea, uint32_t scale)
{
    if (scale <= 1u)
        return invArea;
    return invArea / static_cast<double>(scale * scale);
}

struct OlderVertexEntry
{
    float pos[3]{};
    float screenX = 0.0f;
    float screenY = 0.0f;
    float s = 0.0f;
    float t = 0.0f;
    float q = 1.0f;
    float z = 0.0f;
    GSVertexSourceKind kind = GSVertexSourceKind::None;
};

struct OlderBgSprite
{
    size_t drawIdx = 0u;
    int32_t x0 = 0;
    int32_t y0 = 0;
    int32_t w = 0;
    int32_t h = 0;
    uint32_t tbp0 = 0u;
    uint32_t texDim = 0u;
    uint32_t texMeta = 0u;
    uint64_t hdKey = 0u;
    bool used = false;
};

} // namespace

void SmoothMotionPacer::reset()
{
    m_hasPrevReal = false;
    m_lastVsyncTick = 0u;
    m_lastDrawSequence = 0u;
    m_lastFlipS = 0.0;
    m_flipS = 1.0 / 60.0;
    m_flipCount = 0u;
    m_costEmaS = 0.0;
    m_costSamples = 0u;
    m_hasCost = false;
    m_breakerTripped = false;
    m_overloadStreak = 0;
    m_probeCounter = 0;
    m_ceilingMaxExtra = kMaxExtra;
    m_flipStartS = 0.0;
    m_intervalS = 1.0 / 60.0;
    m_extraCount = 0;
    m_nextSlotIdx = 0;
}

void SmoothMotionPacer::onRealFrame(double nowS, uint64_t vsyncTick, uint64_t drawSequence, bool canInterpolate,
                                    const SmoothMotionPacerConfig &cfg)
{
    if (!m_hasPrevReal)
    {
        m_hasPrevReal = true;
        m_lastVsyncTick = vsyncTick;
        m_lastDrawSequence = drawSequence;
        m_lastFlipS = nowS;
        m_flipCount = 1u;
        plan(nowS, canInterpolate, cfg);
        return;
    }

    const bool sameFrame = (vsyncTick == m_lastVsyncTick && drawSequence == m_lastDrawSequence);
    if (sameFrame)
        return;

    const double dt = nowS - m_lastFlipS;
    m_lastFlipS = nowS;
    m_lastVsyncTick = vsyncTick;
    m_lastDrawSequence = drawSequence;
    ++m_flipCount;

    if (dt >= 0.004 && dt <= 0.12)
    {
        if (m_flipCount <= kColdFrames)
        {
            m_flipS = std::clamp(dt, 0.008, 0.05);
        }
        else
        {
            const bool overloaded = (m_extraCount > 0 && dt > m_flipS * 1.25);
            if (overloaded)
            {
                if (++m_overloadStreak >= kOverloadThreshold)
                {
                    m_breakerTripped = true;
                    m_ceilingMaxExtra = std::max(0, m_extraCount - 1);
                    m_probeCounter = 0;
                }
            }
            else
            {
                m_overloadStreak = 0;
                if (m_breakerTripped)
                {
                    if (++m_probeCounter >= kProbeInterval)
                    {
                        m_breakerTripped = false;
                        m_probeCounter = 0;
                        m_ceilingMaxExtra = std::max(1, m_ceilingMaxExtra);
                    }
                }
            }
            m_flipS = std::clamp((1.0 - kEmaAlpha) * m_flipS + kEmaAlpha * dt, 0.008, 0.05);
        }
    }

    plan(nowS, canInterpolate, cfg);
}

void SmoothMotionPacer::recordRedrawCost(double costS)
{
    if (costS <= 0.0 || costS > 0.25)
        return;
    ++m_costSamples;
    if (!m_hasCost || m_costSamples <= 2u)
    {
        m_costEmaS = costS;
        m_hasCost = true;
    }
    else
    {
        m_costEmaS = (1.0 - kEmaAlpha) * m_costEmaS + kEmaAlpha * costS;
    }
}

void SmoothMotionPacer::plan(double nowS, bool canInterpolate, const SmoothMotionPacerConfig &cfg)
{
    m_flipStartS = nowS;
    m_intervalS = m_flipS;
    m_extraCount = 0;
    m_nextSlotIdx = 0;

    if (!canInterpolate || m_breakerTripped)
        return;

    const double gameHz = (m_flipS > 1e-4) ? (1.0 / m_flipS) : 60.0;
    double targetHz = cfg.refreshHz > 1.0 ? cfg.refreshHz : 60.0;
    if (cfg.targetFps > 0)
        targetHz = std::min(targetHz, static_cast<double>(cfg.targetFps));

    if (targetHz <= gameHz + 1.0)
        return;

    const int desiredTotal = std::max(1, static_cast<int>(std::floor(targetHz / gameHz + 0.25)));
    int desiredExtra = std::clamp(desiredTotal - 1, 0, kMaxExtra);
    desiredExtra = std::min(desiredExtra, m_ceilingMaxExtra);

    if (m_hasCost && m_costEmaS > 1e-5)
    {
        const double budgetS = m_flipS * kBudgetRatio;
        const int maxByCost = std::max(0, static_cast<int>(std::floor((budgetS - m_costEmaS) / m_costEmaS)));
        desiredExtra = std::min(desiredExtra, maxByCost);
    }

    m_extraCount = desiredExtra;
    const double denom = static_cast<double>(m_extraCount + 1);
    for (int i = 0; i < m_extraCount; ++i)
    {
        const double t = static_cast<double>(i + 1) / denom;
        m_slots[i].phaseT = t;
        m_slots[i].dueS = nowS + t * m_intervalS;
    }
}

bool SmoothMotionPacer::popDuePhase(double nowS, double &outPhaseT)
{
    while (m_nextSlotIdx < m_extraCount)
    {
        const Slot &s = m_slots[m_nextSlotIdx];
        if (nowS >= m_flipStartS + m_intervalS * 0.92)
        {
            m_nextSlotIdx = m_extraCount;
            return false;
        }
        if (nowS + 0.0004 >= s.dueS)
        {
            outPhaseT = s.phaseT;
            ++m_nextSlotIdx;
            return true;
        }
        return false;
    }
    return false;
}

double SmoothMotionPacer::nextWakeupS(double nowS, double hostPeriodS) const
{
    double nextS = nowS + hostPeriodS;
    if (m_nextSlotIdx < m_extraCount)
        nextS = std::min(nextS, m_slots[m_nextSlotIdx].dueS);
    return std::max(nowS, nextS);
}

SmoothMotionMatcher::FitResult SmoothMotionMatcher::fit(const GSRedrawSnapshot &older, const GSRedrawSnapshot &newer,
                                                        const GSCameraData &olderCam, const GSCameraData &newerCam) const
{
    FitResult res{};
    res.plans.resize(newer.draws.size());
    if (older.draws.empty() || newer.draws.empty())
        return res;
    if (older.width != newer.width || older.height != newer.height)
        return res;
    if (older.psm != newer.psm)
        return res;
    const size_t minDraws = std::min(older.draws.size(), newer.draws.size());
    const size_t maxDraws = std::max(older.draws.size(), newer.draws.size());
    if (maxDraws > minDraws * 2u + 32u)
        return res;

    // 1. Index older VU1 vertices by vertexId
    std::unordered_map<uint64_t, std::vector<OlderVertexEntry>> olderVerts;
    olderVerts.reserve(older.draws.size() * 2u);
    for (const GSRedrawDraw &d : older.draws)
    {
        const int vCount = d.isTriangle ? 3 : 2;
        for (int i = 0; i < vCount; ++i)
        {
            const GSVertexSource &src = d.sources[i];
            if (src.kind == GSVertexSourceKind::None || src.vertexId == 0u)
                continue;
            OlderVertexEntry e{};
            e.pos[0] = src.pos[0];
            e.pos[1] = src.pos[1];
            e.pos[2] = src.pos[2];
            e.screenX = d.origX[i];
            e.screenY = d.origY[i];
            e.s = d.s[i];
            e.t = d.t[i];
            e.q = d.q[i];
            if (d.isTriangle)
            {
                GpuTriangleDraw tri{};
                std::memcpy(&tri, d.gpuDraw, sizeof(tri));
                e.z = static_cast<float>(i == 0 ? tri.z0 : (i == 1 ? tri.z1 : tri.z2));
            }
            e.kind = src.kind;
            olderVerts[src.vertexId].push_back(e);
        }
    }

    // 2. Match newer vertices to older vertices + collect rigid world pairs for RANSAC
    struct WorldPair
    {
        Vec3 pOld;
        Vec3 pNew;
    };
    std::vector<WorldPair> pairs;
    pairs.reserve(256u);

    for (size_t di = 0; di < newer.draws.size(); ++di)
    {
        const GSRedrawDraw &d = newer.draws[di];
        if (d.drawTag == GSDrawTag::Ui || d.drawTag == GSDrawTag::Transition)
            continue;
        DrawPlan &plan = res.plans[di];
        const int vCount = d.isTriangle ? 3 : 2;
        int matchedCount = 0;
        for (int i = 0; i < vCount; ++i)
        {
            const GSVertexSource &src = d.sources[i];
            if (src.kind == GSVertexSourceKind::None || src.vertexId == 0u)
                continue;
            auto it = olderVerts.find(src.vertexId);
            if (it == olderVerts.end())
                continue;
            const auto &cands = it->second;
            const OlderVertexEntry *best = &cands[0];
            if (cands.size() > 1u)
            {
                double bestDist = std::numeric_limits<double>::max();
                for (const OlderVertexEntry &cand : cands)
                {
                    const double dx = cand.screenX - d.origX[i];
                    const double dy = cand.screenY - d.origY[i];
                    const double d2 = dx * dx + dy * dy;
                    if (d2 < bestDist)
                    {
                        bestDist = d2;
                        best = &cand;
                    }
                }
            }
            plan.hasVertOlder[i] = true;
            plan.olderX[i] = best->screenX;
            plan.olderY[i] = best->screenY;
            plan.olderZ[i] = best->z;
            plan.olderS[i] = best->s;
            plan.olderT[i] = best->t;
            plan.olderQ[i] = best->q;
            ++matchedCount;

            if (src.kind == GSVertexSourceKind::Vu1World)
            {
                pairs.push_back({
                    Vec3{best->pos[0], best->pos[1], best->pos[2]},
                    Vec3{src.pos[0], src.pos[1], src.pos[2]},
                });
            }
        }
        if (matchedCount == vCount)
        {
            plan.cls = DrawClass::MatchedVertex;
            ++res.matchedPairs;
        }
    }

    // 3. RANSAC + Horn rigid camera fit on Vu1World pairs
    if (pairs.size() >= 3u)
    {
        const size_t stride = std::max<size_t>(1u, pairs.size() / 64u);
        std::vector<WorldPair> sample;
        sample.reserve(64u);
        for (size_t i = 0; i < pairs.size(); i += stride)
            sample.push_back(pairs[i]);

        double bestQ[4]{1.0, 0.0, 0.0, 0.0};
        double bestR[3][3]{{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};
        Vec3 bestT{};
        uint32_t bestInliers = 0u;
        const size_t n = sample.size();
        const uint32_t maxTrials = static_cast<uint32_t>(std::min<size_t>(24u, n / 3u + 1u));
        for (uint32_t trial = 0u; trial < maxTrials; ++trial)
        {
            const size_t i0 = (trial * 7u) % n;
            const size_t i1 = (trial * 13u + 1u) % n;
            const size_t i2 = (trial * 29u + 2u) % n;
            if (i0 == i1 || i1 == i2 || i0 == i2)
                continue;
            const Vec3 p3[3]{sample[i0].pOld, sample[i1].pOld, sample[i2].pOld};
            const Vec3 q3[3]{sample[i0].pNew, sample[i1].pNew, sample[i2].pNew};
            double qCand[4]{};
            double rCand[3][3]{};
            Vec3 tCand{};
            if (!hornFit(p3, q3, 3u, qCand, rCand, tCand))
                continue;
            uint32_t inliers = 0u;
            for (const WorldPair &wp : sample)
            {
                const Vec3 pred = applyMat(rCand, wp.pOld) + tCand;
                if (norm2(pred - wp.pNew) < 4.0)
                    ++inliers;
            }
            if (inliers > bestInliers)
            {
                bestInliers = inliers;
                std::memcpy(bestQ, qCand, sizeof(bestQ));
                std::memcpy(bestR, rCand, sizeof(bestR));
                bestT = tCand;
            }
        }

        if (bestInliers >= 3u)
        {
            std::vector<Vec3> inP, inQ;
            inP.reserve(pairs.size());
            inQ.reserve(pairs.size());
            for (const WorldPair &wp : pairs)
            {
                const Vec3 pred = applyMat(bestR, wp.pOld) + bestT;
                if (norm2(pred - wp.pNew) < 4.0)
                {
                    inP.push_back(wp.pOld);
                    inQ.push_back(wp.pNew);
                }
            }
            if (inP.size() >= 3u && hornFit(inP.data(), inQ.data(), inP.size(), res.q, res.R, bestT))
            {
                res.t[0] = bestT.x;
                res.t[1] = bestT.y;
                res.t[2] = bestT.z;
                res.hasCameraFit = true;
                res.inlierPairs = static_cast<uint32_t>(inP.size());
                const double wClamp = std::clamp(std::abs(res.q[0]), 0.0, 1.0);
                res.camAngleDeg = (2.0 * std::acos(wClamp)) * (180.0 / kPi);
                res.camTrans = std::sqrt(bestT.x * bestT.x + bestT.y * bestT.y + bestT.z * bestT.z);
            }
        }
    }

    // 4. Match Background sprites (pan/parallax) with bounded shift <= 32 px
    std::vector<OlderBgSprite> olderBg;
    for (size_t oi = 0; oi < older.draws.size(); ++oi)
    {
        const GSRedrawDraw &d = older.draws[oi];
        if (d.isTriangle || d.drawTag != GSDrawTag::Background)
            continue;
        GpuSpriteDraw spr{};
        std::memcpy(&spr, d.gpuDraw, sizeof(spr));
        olderBg.push_back({oi, spr.drawX0, spr.drawY0, spr.drawW, spr.drawH, d.tbp0, d.texDim, d.texMeta, d.hdKey, false});
    }
    for (size_t di = 0; di < newer.draws.size(); ++di)
    {
        const GSRedrawDraw &d = newer.draws[di];
        if (d.isTriangle || d.drawTag != GSDrawTag::Background)
            continue;
        GpuSpriteDraw spr{};
        std::memcpy(&spr, d.gpuDraw, sizeof(spr));
        int bestIdx = -1;
        int bestDist2 = 32 * 32 + 1;
        for (size_t bi = 0; bi < olderBg.size(); ++bi)
        {
            const OlderBgSprite &cand = olderBg[bi];
            if (cand.used)
                continue;
            if (cand.w != spr.drawW || cand.h != spr.drawH || cand.tbp0 != d.tbp0 || cand.texDim != d.texDim ||
                cand.hdKey != d.hdKey)
                continue;
            const int dx = spr.drawX0 - cand.x0;
            const int dy = spr.drawY0 - cand.y0;
            const int d2 = dx * dx + dy * dy;
            if (d2 < bestDist2)
            {
                bestDist2 = d2;
                bestIdx = static_cast<int>(bi);
            }
        }
        if (bestIdx >= 0)
        {
            olderBg[bestIdx].used = true;
            res.plans[di].cls = DrawClass::BackgroundSprite;
            res.plans[di].bgDx = static_cast<float>(spr.drawX0 - olderBg[bestIdx].x0);
            res.plans[di].bgDy = static_cast<float>(spr.drawY0 - olderBg[bestIdx].y0);
            ++res.matchedPairs;
        }
    }

    // 5. Mark remaining Scene draws for CameraRigid or Path2Perspective fallback
    const bool canPath2Proj = res.hasCameraFit && newerCam.valid && olderCam.valid && newerCam.clipSpace && olderCam.clipSpace;
    for (size_t di = 0; di < newer.draws.size(); ++di)
    {
        const GSRedrawDraw &d = newer.draws[di];
        if (res.plans[di].cls != DrawClass::Unchanged || d.drawTag != GSDrawTag::Scene)
            continue;
        if (res.hasCameraFit && d.isTriangle)
        {
            bool anyVu1World = false;
            for (int i = 0; i < 3; ++i)
            {
                if (d.sources[i].kind == GSVertexSourceKind::Vu1World)
                    anyVu1World = true;
            }
            if (anyVu1World)
            {
                res.plans[di].cls = DrawClass::CameraRigid;
                continue;
            }
        }
        if (canPath2Proj && d.isTriangle && !d.fst && d.q[0] > 1e-4f && d.q[1] > 1e-4f && d.q[2] > 1e-4f)
        {
            res.plans[di].cls = DrawClass::Path2Perspective;
        }
    }

    // 6. Verdict gate: reject scene cuts and unsupported frames
    if (newer.hasUnsupportedDraws && res.matchedPairs < 8u)
        return res;
    if (res.hasCameraFit && (res.camAngleDeg > 35.0 || res.camTrans > 5000.0))
        return res;
    if (res.matchedPairs == 0u && !res.hasCameraFit)
        return res;

    res.ok = true;
    return res;
}

void SmoothMotionMatcher::place(const GSRedrawSnapshot &newer, const GSCameraData &olderCam, const GSCameraData &newerCam,
                                const FitResult &fitResult, double phaseT, std::vector<GSRedrawDraw> &outDraws) const
{
    if (!fitResult.ok || fitResult.plans.size() != newer.draws.size())
    {
        outDraws = newer.draws;
        return;
    }

    outDraws.clear();
    outDraws.reserve(newer.draws.size());
    const double td = std::clamp(phaseT, 0.0, 1.0);
    const float t = static_cast<float>(td);
    double qIdent[4]{1.0, 0.0, 0.0, 0.0};
    double qInterp[4]{};
    double rInterp[3][3]{};
    Vec3 tInterp{};
    if (fitResult.hasCameraFit)
    {
        // pNew = R * pOld + t  ==>  pOld = R^T * (pNew - t) = R^T * pNew - R^T * t
        const double qInv[4]{fitResult.q[0], -fitResult.q[1], -fitResult.q[2], -fitResult.q[3]};
        slerpQuat(qIdent, qInv, 1.0 - td, qInterp);
        quatToMat(qInterp, rInterp);
        const Vec3 invT = applyMatT(fitResult.R, Vec3{-fitResult.t[0], -fitResult.t[1], -fitResult.t[2]});
        tInterp = (1.0 - td) * invT;
    }

    double invNewerProj[16]{};
    const bool hasInvNewerProj = fitResult.hasCameraFit && newerCam.valid && newerCam.clipSpace &&
                                 invert4x4(newerCam.proj, invNewerProj);

    auto toFixed124 = [](float px) -> int32_t {
        const double scaled = std::clamp(static_cast<double>(px) * 16.0, -16777216.0, 16777216.0);
        return static_cast<int32_t>(std::lround(scaled));
    };

    for (size_t di = 0; di < newer.draws.size(); ++di)
    {
        GSRedrawDraw d = newer.draws[di];
        const DrawPlan &plan = fitResult.plans[di];
        if (plan.cls == DrawClass::Unchanged)
        {
            outDraws.push_back(std::move(d));
            continue;
        }

        if (!d.isTriangle && plan.cls == DrawClass::BackgroundSprite)
        {
            const int32_t shiftX = static_cast<int32_t>(std::lround((1.0 - td) * (-plan.bgDx)));
            const int32_t shiftY = static_cast<int32_t>(std::lround((1.0 - td) * (-plan.bgDy)));
            if (shiftX == 0 && shiftY == 0)
            {
                outDraws.push_back(std::move(d));
                continue;
            }
            GpuSpriteDraw spr{};
            std::memcpy(&spr, d.gpuDraw, sizeof(spr));
            const int32_t newUnclipX = spr.unclippedX0 + shiftX;
            const int32_t newUnclipY = spr.unclippedY0 + shiftY;
            const int32_t newX0 = std::max(newUnclipX, d.scissorX0);
            const int32_t newY0 = std::max(newUnclipY, d.scissorY0);
            const int32_t newX1 = std::min(spr.drawX0 + spr.drawW - 1 + shiftX, d.scissorX1);
            const int32_t newY1 = std::min(spr.drawY0 + spr.drawH - 1 + shiftY, d.scissorY1);
            if (newX0 > newX1 || newY0 > newY1)
                continue;
            spr.unclippedX0 = newUnclipX;
            spr.unclippedY0 = newUnclipY;
            spr.drawX0 = newX0;
            spr.drawY0 = newY0;
            spr.drawW = newX1 - newX0 + 1;
            spr.drawH = newY1 - newY0 + 1;
            d.binX0 = newX0;
            d.binY0 = newY0;
            d.binX1 = newX1;
            d.binY1 = newY1;
            std::memcpy(d.gpuDraw, &spr, sizeof(spr));
            outDraws.push_back(std::move(d));
            continue;
        }

        if (!d.isTriangle)
        {
            outDraws.push_back(std::move(d));
            continue;
        }

        GpuTriangleDraw tri{};
        std::memcpy(&tri, d.gpuDraw, sizeof(tri));
        float newX[3]{d.origX[0], d.origX[1], d.origX[2]};
        float newY[3]{d.origY[0], d.origY[1], d.origY[2]};
        double newZ[3]{tri.z0, tri.z1, tri.z2};
        bool changed = false;

        if (plan.cls == DrawClass::MatchedVertex)
        {
            for (int i = 0; i < 3; ++i)
            {
                if (!plan.hasVertOlder[i])
                    continue;
                newX[i] = plan.olderX[i] + t * (d.origX[i] - plan.olderX[i]);
                newY[i] = plan.olderY[i] + t * (d.origY[i] - plan.olderY[i]);
                newZ[i] = plan.olderZ[i] + td * (newZ[i] - plan.olderZ[i]);
                tri.s[i] = plan.olderS[i] + t * (d.s[i] - plan.olderS[i]);
                tri.t[i] = plan.olderT[i] + t * (d.t[i] - plan.olderT[i]);
                tri.q[i] = plan.olderQ[i] + t * (d.q[i] - plan.olderQ[i]);
                changed = true;
            }
        }
        else if (plan.cls == DrawClass::CameraRigid && fitResult.hasCameraFit && newerCam.valid)
        {
            float candX[3]{newX[0], newX[1], newX[2]};
            float candY[3]{newY[0], newY[1], newY[2]};
            bool allOk = true;
            bool anyWorld = false;
            for (int i = 0; i < 3; ++i)
            {
                if (d.sources[i].kind != GSVertexSourceKind::Vu1World)
                    continue;
                anyWorld = true;
                const Vec3 pNew{d.sources[i].pos[0], d.sources[i].pos[1], d.sources[i].pos[2]};
                const Vec3 pOldEst = applyMatT(fitResult.R, pNew - Vec3{fitResult.t[0], fitResult.t[1], fitResult.t[2]});
                GSCameraData camProjOnly = olderCam;
                camProjOnly.clipSpace = false;
                float ox = 0.0f, oy = 0.0f, oq = 1.0f;
                if (!projectWorld(camProjOnly, pOldEst, ox, oy, oq))
                {
                    allOk = false;
                    break;
                }
                candX[i] = ox + t * (d.origX[i] - ox);
                candY[i] = oy + t * (d.origY[i] - oy);
            }
            if (anyWorld && allOk)
            {
                for (int i = 0; i < 3; ++i)
                {
                    newX[i] = candX[i];
                    newY[i] = candY[i];
                }
                changed = true;
            }
        }
        else if (plan.cls == DrawClass::Path2Perspective && hasInvNewerProj && std::abs(newerCam.viewport[2]) >= 1.0f &&
                 std::abs(newerCam.viewport[3]) >= 1.0f)
        {
            const double vpSx = static_cast<double>(newerCam.viewport[2]) * 0.5;
            const double vpSy = static_cast<double>(newerCam.viewport[3]) * 0.5;
            const double vpCx = static_cast<double>(newerCam.viewport[0]) + vpSx;
            const double vpCy = static_cast<double>(newerCam.viewport[1]) + vpSy;
            float candX[3]{};
            float candY[3]{};
            bool allOk = true;
            for (int i = 0; i < 3; ++i)
            {
                const double w = 1.0 / std::max(static_cast<double>(d.q[i]), 1e-5);
                const double ndcX = (d.origX[i] - vpCx) / vpSx;
                const double ndcY = (d.origY[i] - vpCy) / vpSy;
                const double clip[4]{ndcX * w, ndcY * w, 0.0, w};
                double view[4]{};
                mulMat4Vec4D(invNewerProj, clip, view);
                const Vec3 vShift = applyMat(rInterp, Vec3{view[0], view[1], view[2]}) + tInterp;
                double viewNew[4]{vShift.x, vShift.y, vShift.z, 1.0};
                double clipNew[4]{};
                mulMat4Vec4(newerCam.proj, viewNew, clipNew);
                if (clipNew[3] <= 1e-5)
                {
                    allOk = false;
                    break;
                }
                const double invW = 1.0 / clipNew[3];
                candX[i] = static_cast<float>(clipNew[0] * invW * vpSx + vpCx);
                candY[i] = static_cast<float>(clipNew[1] * invW * vpSy + vpCy);
                if (!std::isfinite(candX[i]) || !std::isfinite(candY[i]))
                {
                    allOk = false;
                    break;
                }
            }
            if (allOk)
            {
                for (int i = 0; i < 3; ++i)
                {
                    newX[i] = candX[i];
                    newY[i] = candY[i];
                }
                changed = true;
            }
        }

        if (!changed ||
            !std::isfinite(newX[0]) || !std::isfinite(newY[0]) || !std::isfinite(newZ[0]) ||
            !std::isfinite(newX[1]) || !std::isfinite(newY[1]) || !std::isfinite(newZ[1]) ||
            !std::isfinite(newX[2]) || !std::isfinite(newY[2]) || !std::isfinite(newZ[2]))
        {
            outDraws.push_back(std::move(d));
            continue;
        }

        const int32_t x0 = toFixed124(newX[0]);
        const int32_t y0 = toFixed124(newY[0]);
        const int32_t x1 = toFixed124(newX[1]);
        const int32_t y1 = toFixed124(newY[1]);
        const int32_t x2 = toFixed124(newX[2]);
        const int32_t y2 = toFixed124(newY[2]);

        const int64_t area = static_cast<int64_t>(x1 - x0) * (y2 - y0) - static_cast<int64_t>(y1 - y0) * (x2 - x0);
        if (area == 0)
            continue;
        const int32_t winding = area > 0 ? 1 : -1;
        const double invArea = 1.0 / static_cast<double>(area * winding);

        const int32_t minX = std::max<int32_t>(ceilPixel(std::min({x0, x1, x2})), d.scissorX0);
        const int32_t maxX = std::min<int32_t>(ceilPixel(std::max({x0, x1, x2})) - 1, d.scissorX1);
        const int32_t minY = std::max<int32_t>(ceilPixel(std::min({y0, y1, y2})), d.scissorY0);
        const int32_t maxY = std::min<int32_t>(ceilPixel(std::max({y0, y1, y2})) - 1, d.scissorY1);
        const int32_t binX0 = (newer.scale > 1u) ? std::max<int32_t>(std::min({x0, x1, x2}) >> 4, d.scissorX0) : minX;
        const int32_t binY0 = (newer.scale > 1u) ? std::max<int32_t>(std::min({y0, y1, y2}) >> 4, d.scissorY0) : minY;
        if (binX0 > maxX || binY0 > maxY)
            continue;

        tri.bounds[0] = minX;
        tri.bounds[1] = minY;
        tri.bounds[2] = maxX - minX + 1;
        tri.bounds[3] = maxY - minY + 1;
        tri.vx[0] = x0; tri.vx[1] = x1; tri.vx[2] = x2; tri.vx[3] = winding;
        tri.vy[0] = y0; tri.vy[1] = y1; tri.vy[2] = y2; tri.vy[3] = 0;
        tri.pad0 = static_cast<uint32_t>(binX0);
        tri.pad1 = static_cast<uint32_t>(binY0);
        tri.z0 = newZ[0];
        tri.z1 = newZ[1];
        tri.z2 = newZ[2];
        tri.invArea = invArea;
        tri.invAreaSample = divideBySampleArea(invArea, newer.scale);

        d.binX0 = binX0;
        d.binY0 = binY0;
        d.binX1 = maxX;
        d.binY1 = maxY;
        std::memcpy(d.gpuDraw, &tri, sizeof(tri));
        outDraws.push_back(std::move(d));
    }
}

} // namespace ps2host
