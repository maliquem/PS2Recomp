// ps2x_hwbench --hw (ficha gs-hibrido-b step 1): one captured frame replayed in order into today's mode B (the
// reference) and a CPU state model, so the GPU-raster path gets the same draw records, VRAM and CLUT per draw.
#pragma once

#include "runtime/gs/gs_types.h"

#include <cstdint>
#include <vector>

struct HwEvent
{
    char tag;              // 'C' CLUT load, 'T' transfer start, 'U' transfer data, 'B' draw
    uint32_t batch;        // 'B': index into the frame's batches
    std::vector<uint8_t> data;
};

struct HwReplay
{
    std::vector<uint32_t> refC;              // mode B target samples (w1*S x h1*S)
    std::vector<uint8_t> records;            // per record: 0 sprite / 1 triangle, then 112 / 256 bytes
    std::vector<uint32_t> recBatch, recSeg;  // per record: its batch and its VRAM/CLUT segment
    std::vector<std::vector<uint8_t>> vram;  // per segment: 1x VRAM (uploads applied, not draws)
    std::vector<std::vector<uint8_t>> clut;  // per segment: 1024 bytes (the reference backend's)
    uint32_t clutMismatch = 0;               // segments where the CPU model's CLUT differs from the reference's
};

// keep[b]: batch b goes to both paths; the others are skipped by both. clutState: 1024 bytes + CBP0/CBP1 (or empty).
bool hwbenchReplay(const std::vector<uint8_t> &vram1x, const std::vector<uint8_t> &clutState,
                   const std::vector<HwEvent> &events, const std::vector<GSPrimitiveBatch> &batches,
                   const std::vector<char> &keep, uint32_t S, uint32_t psm, uint32_t base, uint32_t bw, uint32_t w,
                   uint32_t h, HwReplay &out);
