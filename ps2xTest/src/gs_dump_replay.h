#ifndef PS2X_GS_DUMP_REPLAY_H
#define PS2X_GS_DUMP_REPLAY_H

// Replays a PCSX2 GS dump (.gs, uncompressed) through our GS, the same way the runtime feeds it
// (GS::processGIFPacket), and returns the frame presented at each VSync. Used by ps2x_gsdump (batch test
// against PCSX2 software-renderer screenshots) and by the synthetic-dump unit test.
// Format: PCSX2 GSDump.h / GSDump.cpp and GSState::Freeze (GPL-3.0+, PCSX2 Dev Team), state versions 7 to 9.

#include "runtime/gs/gs_backend.h"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace gsdump
{
    // One entry per VSync packet; empty rgba when nothing was on display.
    struct Frame
    {
        std::vector<uint8_t> rgba; // width * height * 4, tightly packed
        uint32_t width = 0;
        uint32_t height = 0;
        uint32_t displayFbp = 0;
        uint32_t sourceFbp = 0;
        uint32_t displayPsm = 0;    // DISPFB PSM of the shown circuit (16-bit frames get a wider tolerance)
        bool usedPreferred = false; // our presentation heuristic showed another buffer than DISPFB
        bool field = false;         // SMODE2 INT=1 FFMD=1: one field, half the height the TV shows
    };

    struct Result
    {
        bool ok = false;
        std::string error;
        std::vector<std::string> warnings;
        std::string serial;
        uint32_t stateVersion = 0;
        uint32_t transfers = 0;
        uint32_t readFifos = 0;
        std::vector<Frame> frames;
        uint32_t renderScale = 1;  // what the backend reports after SetRenderScale (1 when it has no scaled planes)
        std::vector<uint8_t> vram; // 1x eDRAM at the end (C2 invariant 2); empty when replay() got a null backend
    };

    struct ReplayOptions
    {
        uint32_t scale = 0; // 0 = leave the backend alone; 1..8 = GS::setRenderScale before the first packet
        GSScaleMode mode = GSScaleMode::Replicate;
        // Called with each VSync frame; the pixels are then dropped from Result::frames (an 8x frame is 80 MB).
        std::function<void(const Frame &)> onFrame;
    };

    // backend null = CPU backend.
    Result replay(const std::vector<uint8_t> &file, std::unique_ptr<GSRasterBackend> backend,
                  const ReplayOptions &options = {});
    bool readFile(const std::filesystem::path &path, std::vector<uint8_t> &out);

    // Scale oracle (etapa C2). Each returns "" when the check passes, otherwise where it first fails and how much.
    // Mode A: every SxS block of the scaled frame equals the 1x pixel, all 4 bytes of every subpixel.
    // firstOnly (mode B at a power-of-two S): only subpixel 0,0 of each block, which samples the 1x sample point.
    std::string compareReplicated(const Frame &one, const Frame &scaled, uint32_t scale, bool firstOnly = false);
    // Final eDRAM of the scaled replay against the 1x one, byte for byte (page = 8 KB, block = 256 B).
    std::string compareVram(const std::vector<uint8_t> &one, const std::vector<uint8_t> &scaled);
    uint64_t hashBytes(const std::vector<uint8_t> &bytes); // FNV-1a 64, printed so runs can be matched by eye
}

#endif
