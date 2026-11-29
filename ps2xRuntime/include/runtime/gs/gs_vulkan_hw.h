#pragma once
// Ficha gs-hibrido-b, decision C hybrid (ela, 2026-11-28): mode B's subsamples of the eligible draws on the GPU's
// raster (gs_hw.vert/.frag), for GSVulkanBackend. Its own translation unit on the Khronos headers, since the
// backend's loader (gs_vulkan_loader.h) declares compute only; handles cross as void* / uint64_t.
#include <cstdint>
#include <memory>
#include <string>

namespace gshw
{
constexpr int kKeyTex = 1 << 10;    // gs_hw_key.h key + TME: the FS's kTex
constexpr int kKeySingle = 1 << 11; // the dual blend as one source: the FS's kSingle
constexpr int32_t kAtlasSize = 4096; // the textures of one batch, decoded at the batch's start

// A run of draw entries with one pipeline and scissor; entries index the frame's hw entry list.
struct Run
{
    int key;
    uint32_t first, count;
    int32_t x0, y0, x1, y1; // scissor in subsamples, end exclusive
};
// gs_hw_texdecode.comp's HwDecode: one texture's atlas rect and its TEX0 fields.
struct Decode
{
    int32_t x, y, w, h;
    uint32_t tbp0, texMeta, texDim, texaPacked, stagingTexOff, stagingTexRect;
};
static_assert(sizeof(Decode) == 40, "std430 stride of HwDecode");
// One tile batch on one target: its runs, its textures and the rect the planes go in and out of the image.
struct Batch
{
    uint32_t fbp, fbw, fpsm, zbp, zpsm; // fbp / zbp in blocks, as frameInfo / depthInfo
    bool z;                             // the batch tests or writes Z: Z goes in and out too
    int32_t x0, y0, x1, y1;             // 1x pixels, end exclusive
    uint32_t firstRun, runCount, firstDecode, decodeCount;
};
struct Buffers
{
    uint64_t vram, clut, staging, sprites, tris, entries, slots, decodes, scaleTable, scalePool;
};

class Raster
{
public:
    // imageW1x x imageH1x: the 1x area the target image covers (draws past it stay in the compute).
    static std::unique_ptr<Raster> Create(void *getInstanceProcAddr, void *instance, void *physicalDevice, void *device,
                                          uint32_t scale, uint32_t imageW1x, uint32_t imageH1x, std::string &why);
    virtual ~Raster() = default;
    // Records one batch into cmd, outside any render pass: its textures into the atlas, the planes of its rect into
    // the image, the runs, the image back into the planes. Barriers before, between and after cover every stage.
    // false: nothing recorded (a pipeline failed to build); the caller draws the batch in the compute.
    virtual bool record(void *cmd, const Buffers &b, const Batch &batch, const Run *runs, const Decode *decodes) = 0;
};
} // namespace gshw
