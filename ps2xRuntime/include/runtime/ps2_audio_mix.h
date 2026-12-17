#pragma once

#include "runtime/ps2_audio_turbo.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <vector>

namespace ps2x::audio
{
    // Output buses. The SPU2 core tags each voice at key-on (game profile); a game with no profile
    // plays everything on the effects bus. All buses are pushed in step (silence included).
    enum : int
    {
        kBusEffects = 0, // also the default bus
        kBusMusic = 1,
        kBusVoice = 2,
        kBusFmv = 3,
        kBusCount = 4,
    };

    // Player volumes, linear (1 = as the game mixed it). Any thread.
    extern std::atomic<float> g_masterGain;
    extern std::array<std::atomic<float>, kBusCount> g_busGain;
    // "Music at normal speed in turbo": the music bus skips the time compressor and the core is asked
    // for less music instead (musicRatio).
    extern std::atomic<bool> g_musicWallClock;

    // For a game profile: keeps a sequencer on the music bus's clock. Asked once per sequencer tick
    // with how far the game-time bus and the music bus have advanced (IopSubsystem::spu2BusSamples),
    // it says when the music sequences must sit the tick out. At normal speed it never does.
    struct MusicTickGate
    {
        uint32_t lastGame = 0u, lastMusic = 0u;
        int64_t debt = 0; // samples the music bus fell behind game time

        bool skipTick(uint32_t gameSamples, uint32_t musicSamples, int64_t tickSamples)
        {
            debt += static_cast<int64_t>(gameSamples - lastGame) - static_cast<int64_t>(musicSamples - lastMusic);
            lastGame = gameSamples;
            lastMusic = musicSamples;
            debt = debt < 0 ? 0 : debt > 2 * tickSamples ? 2 * tickSamples : debt; // also swallows the jump of a loaded state
            if (debt < tickSamples)
                return false;
            debt -= tickSamples;
            return true;
        }
    };

    // True when the music bus runs on the wall clock at this speed (g_speedPercent: 100 = normal,
    // 0 = unlimited). shortcut: slow motion (<100) keeps the music on game time, it would need the
    // sequencer to repeat ticks; upgrade when a game ships slow motion as a feature.
    bool musicOnWallClock(uint32_t speedPercent);

    // Player settings, [audio] in ps2x_player.toml. Volumes in percent (0..100, the gain is its
    // square); index 0 is the master, 1 + bus the bus. The setters apply and save. Main thread.
    void loadSettings(); // PS2X_MUSIC_TURBO=0/1 wins over the file for the music clock
    [[nodiscard]] int volumePercent(int index);
    void setVolumePercent(int index, int percent);
    void setMusicWallClock(bool on);

    // Host side of the SPU2 output: one FIFO per bus, a prebuffer that refills after an underrun (one
    // clean gap instead of a crackle), the stream rate that keeps the fill level on target, and the
    // final mix (per-bus volume, float sum, limiter only above full scale). At volume 1 and below full
    // scale the mix is sample for sample the sum of the buses. Not thread safe: the caller locks.
    class OutputMixer
    {
    public:
        static constexpr size_t kPrebufferFrames = 2304u; // 48 ms

        OutputMixer();
        void reset();

        void push(int bus, const int16_t *interleaved, size_t frames);
        // Always writes `frames` frames. speedPercent as ps2x::pacing::g_speedPercent.
        void pull(int16_t *out, size_t frames, uint32_t speedPercent);

        // Playback rate for the output stream (SDL frequency ratio): 1 +-0.5 %, from the smoothed
        // fill level of the default bus. Exactly 1 in turbo (the compressor follows the input there).
        [[nodiscard]] double rateRatio() const { return m_rate; }
        // Music frames to render per game frame for the next chunk: exactly 1 unless the music runs
        // on the wall clock, then what keeps the music FIFO on target.
        [[nodiscard]] double musicRatio(uint32_t speedPercent) const;

        [[nodiscard]] size_t buffered(int bus) const;
        [[nodiscard]] uint64_t underruns() const { return m_underruns; }

        // Optional IEEE Float32 stereo tap captured pre-limiter and pre-clamp at 48 kHz.
        // Zero overhead when null; safe to arm/disarm across threads.
        using PreclampTapFn = void (*)(const float *interleavedStereo, size_t frames, void *user);
        static void setPreclampTap(PreclampTapFn fn, void *user);
        [[nodiscard]] static uint64_t totalUnderruns();

    private:
        struct Bus
        {
            std::unique_ptr<TurboCompressor> fifo;
            bool playing = false; // false: holding silence until the prebuffer fills
            bool fadeIn = false;
            std::array<int16_t, 2> last{}; // last frame handed out, where a gap's ramp starts
        };

        std::array<Bus, kBusCount> m_bus;
        std::vector<int16_t> m_scratch;
        std::vector<float> m_sum;
        std::vector<float> m_tapScratch;
        bool m_direct = true; // last pull was at normal speed
        double m_level = 0.0; // smoothed fill of the default bus, frames
        double m_rate = 1.0;
        float m_limiterGain = 1.0f;
        uint32_t m_limiterHold = 0u; // frames left before the gain may recover
        uint64_t m_underruns = 0;
        std::array<std::shared_ptr<std::FILE>, kBusCount> m_dump; // PS2X_AUDIO_DUMP=<prefix>: <prefix>bus<N>.raw
    };
}
