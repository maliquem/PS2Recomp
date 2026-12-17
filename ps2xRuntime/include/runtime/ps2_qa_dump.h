#pragma once

#include "runtime/rqa_dump.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ps2qa
{
    enum class State
    {
        Off = 0,
        WaitState,
        Warmup,
        Capture,
        Done,
        Error,
    };

    // Finds the first positional guest ELF argument in argv, skipping runtime flags
    // (--hidden-window, --qa-headless, and --state/--qa-dump/--qa-warmup/--qa-frames/--qa-audio-ms
    // in both "--opt val" and "--opt=val" forms). Returns nullptr when none is present.
    const char *findPositionalGuestElfArg(int argc, const char *const *argv);
    inline const char *findPositionalGuestElfArg(int argc, char *const *argv)
    {
        return findPositionalGuestElfArg(argc, const_cast<const char *const *>(argv));
    }

    // Resets all session state and disarms the audio tap (for clean shutdown / tests).
    void reset();

    // Parses --state / --qa-* options via rqa_parse_cli_options and prepares the dump session.
    // Returns false if any --qa-* / --state option is invalid (including --qa-frames 0).
    bool initFromCli(int argc, const char *const *argv, std::string *outError = nullptr);
    inline bool initFromCli(int argc, char *const *argv, std::string *outError = nullptr)
    {
        return initFromCli(argc, const_cast<const char *const *>(argv), outError);
    }

    // Fast lock-free checks for hot paths (zero overhead when inactive).
    bool isEnabled();
    bool isHeadlessRequested();
    bool isReadyToFinalize();
    bool isDone();
    bool hasFailed();
    State state();

    std::string statePath();
    std::string dumpDir();
    std::string lastError();

    // Optional metadata overrides (defaults are resolved automatically on initFromCli).
    void setProjectId(std::string projectId);
    void setBackend(std::string backend);
    void setSceneStatic(bool isStatic);
    void setFrameGraphOrder(std::vector<std::string> order);
    void recordValidationError(uint64_t delta = 1u);
    void recordNanVertexRejection(uint64_t delta = 1u);

    // State-machine hooks called from SaveState.cpp, PS2Runtime, and VkPresenter.
    void onStateLoaded();
    void onStateFailed(const char *reason);
    void fail(const char *reason);

    // Returns true during Capture while more video frames are needed, setting outFrameIdx.
    bool wantsVideoFrame(uint32_t &outFrameIdx);

    // Writes frames/f<frameIdx>_<semantic>.rqabuf and registers it in the manifest.
    bool writeBuffer(uint32_t frameIdx,
                     uint16_t semantic,
                     uint16_t pixelFormat,
                     uint32_t width,
                     uint32_t height,
                     uint32_t rowPitchBytes,
                     float scaleFactor,
                     float depthNear,
                     float depthFar,
                     uint32_t flags,
                     const void *payload,
                     size_t payloadSize);

    // Advances Warmup or Capture after a presented host frame.
    // Pass videoCaptured=true when buffers were written for this frame.
    void onFramePresented(bool videoCaptured = true);

    // Flushes audio/mixer_f32.wav (when requested) and writes manifest.json atomically.
    // Returns true on success.
    bool finalize();
} // namespace ps2qa
