// Turbo time compressor (runtime/ps2_audio_turbo.h). WSOLA ported from the BoF4 recomp: grains of kN
// frames under a periodic Hann window, one every kHs output frames (the two halves add up to 1). The
// next grain's input position is the last one's plus the analysis hop kHs x ratio, moved by up to
// kDelta frames to where it best matches the last grain's natural continuation. The ratio is the
// measured input over the output asked for, corrected by how far the held input is from what the next
// grain needs, so the added delay stays small (~60 ms at 2x).

#include "runtime/ps2_audio_turbo.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#define PS2X_AUDIO_X86 1
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#else
#define PS2X_AUDIO_X86 0
#endif

namespace ps2x::audio
{
    namespace
    {
        struct HannWindow
        {
            std::array<float, 1024> w{};
            HannWindow()
            {
                for (size_t i = 0; i < w.size(); ++i)
                    w[i] = 0.5f - 0.5f * std::cos(6.283185307f * static_cast<float>(i) / static_cast<float>(w.size()));
            }
        };
        const HannWindow g_win;

        int16_t clamp16(float v)
        {
            v *= 32768.0f;
            if (v > 32767.0f)
                return 32767;
            if (v < -32768.0f)
                return -32768;
            return static_cast<int16_t>(std::lrintf(v));
        }

        float corrContigScalar(const float *x, const float *y, int n)
        {
            float xy = 0.0f, yy = 1e-9f;
            for (int i = 0; i < n; ++i)
            {
                const float yv = y[i];
                xy += x[i] * yv;
                yy += yv * yv;
            }
            return xy / std::sqrt(yy);
        }

        int64_t bestPosContigScalar(int64_t lo, int span, const float *xAll, const float *yAll,
                                    const float *xEven, const float *yEven, int lc)
        {
            const int lcHalf = lc / 2;
            float best = -1e30f;
            int bpOff = 0;
            for (int off = 0; off <= span; off += 4)
            {
                const float c = corrContigScalar(xEven, yEven + (off >> 1), lcHalf);
                if (c > best)
                {
                    best = c;
                    bpOff = off;
                }
            }
            const int a = std::max(0, bpOff - 3), b = std::min(span, bpOff + 3);
            best = -1e30f;
            for (int off = a; off <= b; ++off)
            {
                const float c = corrContigScalar(xAll, yAll + off, lc);
                if (c > best)
                {
                    best = c;
                    bpOff = off;
                }
            }
            return lo + bpOff;
        }

#if PS2X_AUDIO_X86
#if defined(_MSC_VER)
#if defined(__clang__)
        __attribute__((target("xsave")))
#endif
        unsigned long long readXcr0()
        {
            return _xgetbv(0);
        }
#endif

        bool hasAvx2Fma()
        {
#if defined(_MSC_VER)
            int regs[4]{};
            __cpuid(regs, 0);
            if (regs[0] < 7)
                return false;
            __cpuid(regs, 1);
            constexpr int kReq1 = (1 << 12) | (1 << 27) | (1 << 28); // FMA | OSXSAVE | AVX
            if ((regs[2] & kReq1) != kReq1)
                return false;
            if ((readXcr0() & 0x6ull) != 0x6ull)
                return false;
            __cpuidex(regs, 7, 0);
            return (regs[1] & (1 << 5)) != 0; // AVX2
#else
            return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
        }

#if defined(__GNUC__) || defined(__clang__)
#define PS2X_AUDIO_AVX2_INLINE __attribute__((target("avx2,fma"), always_inline)) inline
#define PS2X_AUDIO_AVX2_FN     __attribute__((target("avx2,fma")))
#elif defined(_MSC_VER)
#define PS2X_AUDIO_AVX2_INLINE __forceinline
#define PS2X_AUDIO_AVX2_FN     __declspec(noinline)
#else
#define PS2X_AUDIO_AVX2_INLINE inline
#define PS2X_AUDIO_AVX2_FN
#endif

        PS2X_AUDIO_AVX2_INLINE float hsum256(__m256 v)
        {
            const __m128 l = _mm256_castps256_ps128(v);
            const __m128 h = _mm256_extractf128_ps(v, 1);
            __m128 s = _mm_add_ps(l, h);
            s = _mm_add_ps(s, _mm_movehl_ps(s, s));
            s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
            return _mm_cvtss_f32(s);
        }

        PS2X_AUDIO_AVX2_INLINE float corrAvx2(const float *x, const float *y, int n)
        {
            __m256 xy0 = _mm256_setzero_ps(), xy1 = _mm256_setzero_ps();
            __m256 yy0 = _mm256_setzero_ps(), yy1 = _mm256_setzero_ps();
            int i = 0;
            for (; i + 16 <= n; i += 16)
            {
                const __m256 x0 = _mm256_load_ps(x + i);
                const __m256 x1 = _mm256_load_ps(x + i + 8);
                const __m256 y0 = _mm256_loadu_ps(y + i);
                const __m256 y1 = _mm256_loadu_ps(y + i + 8);
                xy0 = _mm256_fmadd_ps(x0, y0, xy0);
                xy1 = _mm256_fmadd_ps(x1, y1, xy1);
                yy0 = _mm256_fmadd_ps(y0, y0, yy0);
                yy1 = _mm256_fmadd_ps(y1, y1, yy1);
            }
            float xy = hsum256(_mm256_add_ps(xy0, xy1));
            float yy = hsum256(_mm256_add_ps(yy0, yy1)) + 1e-9f;
            for (; i < n; ++i)
            {
                const float yv = y[i];
                xy += x[i] * yv;
                yy += yv * yv;
            }
            return xy / std::sqrt(yy);
        }

        PS2X_AUDIO_AVX2_FN int64_t bestPosContigAvx2(int64_t lo, int span, const float *xAll, const float *yAll,
                                                     const float *xEven, const float *yEven, int lc)
        {
            const int lcHalf = lc / 2;
            float best = -1e30f;
            int bpOff = 0;
            for (int off = 0; off <= span; off += 4)
            {
                const float c = corrAvx2(xEven, yEven + (off >> 1), lcHalf);
                if (c > best)
                {
                    best = c;
                    bpOff = off;
                }
            }
            const int a = std::max(0, bpOff - 3), b = std::min(span, bpOff + 3);
            best = -1e30f;
            for (int off = a; off <= b; ++off)
            {
                const float c = corrAvx2(xAll, yAll + off, lc);
                if (c > best)
                {
                    best = c;
                    bpOff = off;
                }
            }
            return lo + bpOff;
        }
#undef PS2X_AUDIO_AVX2_INLINE
#undef PS2X_AUDIO_AVX2_FN
#endif
    }

    void TurboCompressor::reset()
    {
        m_end = m_rd = m_prev = 0;
        m_compressing = false;
        m_finN = m_finOff = 0;
        m_ratio = 1.0;
        m_inSince = m_outSince = 0;
        for (auto &p : m_pend)
            p = {0.0f, 0.0f};
    }

    void TurboCompressor::push(const int16_t *in, size_t frames)
    {
        for (size_t f = 0; f < frames; ++f)
        {
            auto &d = m_in[static_cast<size_t>(m_end & kMask)];
            d[0] = in[f * 2u];
            d[1] = in[f * 2u + 1u];
            ++m_end;
        }
        m_inSince += static_cast<int64_t>(frames);
        // Direct: keep the old ring's 0.5 s latency cap (drops the oldest). Compressing: pull() jumps
        // ahead when the backlog grows too large.
        if (!m_compressing && m_end - m_rd > kDirectCap)
            m_rd = m_end - kDirectCap;
    }

    float TurboCompressor::corr(int64_t p, int64_t nat, int step) const
    {
        float xy = 0.0f, yy = 1e-9f;
        for (int i = 0; i < kLc; i += step)
        {
            const float x = mono(nat + i), y = mono(p + i);
            xy += x * y;
            yy += y * y;
        }
        return xy / std::sqrt(yy);
    }

    int64_t TurboCompressor::bestPos(int64_t lo, int64_t hi, int64_t nat) const
    {
        if (hi < lo)
            return lo;
        constexpr int kMaxSpan = 2 * kDelta;
        static_assert(kLc % 32 == 0, "kLc and kLc/2 must stay 16-float aligned for AVX2 unrolling");
        const uint64_t uSpan = static_cast<uint64_t>(hi) - static_cast<uint64_t>(lo);
        if (uSpan > static_cast<uint64_t>(kMaxSpan))
        {
            float best = -1e30f;
            int64_t bp = lo;
            for (uint64_t d = 0;; d += 4u)
            {
                const int64_t p = static_cast<int64_t>(static_cast<uint64_t>(lo) + d);
                const float c = corr(p, nat, 2);
                if (c > best)
                {
                    best = c;
                    bp = p;
                }
                if (uSpan - d < 4u)
                    break;
            }
            const int64_t a = (static_cast<uint64_t>(bp) - static_cast<uint64_t>(lo) > 3u) ? (bp - 3) : lo;
            const int64_t b = (static_cast<uint64_t>(hi) - static_cast<uint64_t>(bp) > 3u) ? (bp + 3) : hi;
            best = -1e30f;
            for (int64_t p = a;; ++p)
            {
                const float c = corr(p, nat, 1);
                if (c > best)
                {
                    best = c;
                    bp = p;
                }
                if (p == b)
                    break;
            }
            return bp;
        }

        const int span = static_cast<int>(uSpan);
        const int yLen = span + kLc;
        alignas(32) float xAll[kLc];
        alignas(32) float yAll[kMaxSpan + kLc];
        alignas(32) float xEven[kLc / 2];
        alignas(32) float yEven[(kMaxSpan + kLc + 1) / 2];
        for (int i = 0; i < kLc; ++i)
            xAll[i] = mono(nat + i);
        for (int i = 0; i < kLc / 2; ++i)
            xEven[i] = xAll[i * 2];
        for (int i = 0; i < yLen; ++i)
            yAll[i] = mono(lo + i);
        for (int i = 0, nEven = (yLen + 1) / 2; i < nEven; ++i)
            yEven[i] = yAll[i * 2];

#if PS2X_AUDIO_X86
        static const bool kUseAvx2 = hasAvx2Fma();
        if (kUseAvx2)
            return bestPosContigAvx2(lo, span, xAll, yAll, xEven, yEven, kLc);
#endif
        return bestPosContigScalar(lo, span, xAll, yAll, xEven, yEven, kLc);
    }

    size_t TurboCompressor::takeFinished(int16_t *out, size_t room)
    {
        size_t n = static_cast<size_t>(std::max(0, m_finN - m_finOff));
        n = std::min(n, room);
        if (n == 0u)
            return 0u;
        std::memcpy(out, m_fin[static_cast<size_t>(m_finOff)].data(), n * 2u * sizeof(int16_t));
        m_finOff += static_cast<int>(n);
        return n;
    }

    void TurboCompressor::measure(size_t asked)
    {
        m_outSince += static_cast<int64_t>(asked);
        if (m_outSince < kMeasure)
            return;
        const double r = std::clamp(static_cast<double>(m_inSince) / static_cast<double>(m_outSince), 0.5, 64.0);
        m_ratio = 0.6 * m_ratio + 0.4 * r;
        m_inSince = m_outSince = 0;
    }

    size_t TurboCompressor::pull(int16_t *out, size_t want, bool compress)
    {
        const auto &win = g_win.w;
        size_t n = 0;
        if (!compress)
        {
            // Back to the input as it came: the hop in hand, then the last grain's natural continuation
            // (its pending falling half plus that input's rising half are the input itself).
            n = takeFinished(out, want);
            if (m_compressing && m_finOff >= m_finN)
            {
                m_compressing = false;
                const int64_t nat = m_prev + kHs;
                m_rd = nat;
                if (m_end - nat > 4 * kN)
                {
                    // Turbo left a backlog: jump near the newest input, crossfading out of the last grain
                    // at the best matching spot, so 1x play does not lag behind the game.
                    const int64_t target = m_end - 2 * kN;
                    const int64_t np = bestPos(target - kDelta, std::min<int64_t>(target + kDelta, m_end - kN), nat);
                    for (int i = 0; i < kHs; ++i)
                        for (int c = 0; c < 2; ++c)
                        {
                            const auto ii = static_cast<size_t>(i);
                            m_fin[ii][c] = clamp16(m_pend[ii][c] + sample(np + i, c) * win[ii]);
                        }
                    m_finN = kHs;
                    m_finOff = 0;
                    m_rd = np + kHs;
                    n += takeFinished(out + n * 2u, want - n);
                }
            }
            while (!m_compressing && n < want && m_rd < m_end)
            {
                const auto &d = m_in[static_cast<size_t>(m_rd & kMask)];
                out[n * 2u] = d[0];
                out[n * 2u + 1u] = d[1];
                ++m_rd;
                ++n;
            }
            measure(n);
            return n;
        }

        if (!m_compressing)
        {
            // Start as if a grain ended on what was just played: its falling half is the input from
            // here on, so the first grain overlaps in phase.
            if (m_end - m_rd < kHs)
                return takeFinished(out, want);
            n = takeFinished(out, want);
            for (int i = 0; i < kHs; ++i)
                for (int c = 0; c < 2; ++c)
                    m_pend[static_cast<size_t>(i)][c] = sample(m_rd + i, c) * win[static_cast<size_t>(kHs + i)];
            m_prev = m_rd - kHs;
            m_compressing = true;
        }
        else
        {
            n = takeFinished(out, want);
        }

        while (n < want)
        {
            // The pulls stalled and too much piled up: restart near the newest input.
            if (m_end - m_prev > kCap / 2)
                m_prev = m_end - static_cast<int64_t>(kHs * m_ratio) - kMargin;
            const int64_t nat = m_prev + kHs;
            const double target = static_cast<double>(kHs) * m_ratio + static_cast<double>(kMargin);
            double ha = static_cast<double>(kHs) * m_ratio + (static_cast<double>(m_end - m_prev) - target) * 0.25;
            ha = std::clamp(ha, 0.75 * kHs, 64.0 * kHs);
            int64_t p0 = m_prev + static_cast<int64_t>(ha);
            // The speed fell (the ratio still lags): take the grain from the input there is.
            if (p0 + kDelta + kN > m_end)
            {
                p0 = m_end - kDelta - kN;
                if (p0 < m_prev + static_cast<int64_t>(0.75 * kHs))
                    break; // wait for input
            }
            const int64_t lo = p0 - kDelta;
            const int64_t hi = std::min(p0 + kDelta, m_end - kN);
            if (hi < lo)
                break;
            const int64_t p = bestPos(lo, hi, nat);
            for (int i = 0; i < kHs; ++i)
            {
                const auto ii = static_cast<size_t>(i);
                for (int c = 0; c < 2; ++c)
                {
                    m_fin[ii][c] = clamp16(m_pend[ii][c] + sample(p + i, c) * win[ii]);
                    m_pend[ii][c] = sample(p + kHs + i, c) * win[static_cast<size_t>(kHs + i)];
                }
            }
            m_prev = p;
            m_finN = kHs;
            m_finOff = 0;
            n += takeFinished(out + n * 2u, want - n);
        }
        measure(want);
        return n;
    }
}
