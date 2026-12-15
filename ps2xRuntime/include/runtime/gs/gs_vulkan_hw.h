#pragma once
// Ficha gs-hibrido-b, decision C hybrid (ela, 2026-11-28): mode B's subsamples of the eligible draws on the GPU's
// raster (gs_hw.vert/.frag), for GSVulkanBackend. Its own translation unit on the Khronos headers, since the
// backend's loader (gs_vulkan_loader.h) declares compute only; handles cross as void* / uint64_t.
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace gshw
{
constexpr int kKeyTex = 1 << 10;    // gs_hw_key.h key + TME: the FS's kTex
constexpr int kKeySingle = 1 << 11; // the dual blend as one source: the FS's kSingle
constexpr int kKeyFail = 1 << 14;   // second pass of a two-pass key (bits 12-13 AFAIL): the failing samples, AFAIL's writes
constexpr int kKeyMsk = 1 << 15;    // gs_hw_key.h kHwKeyMsk: partial FBMSK, pass AND (the key) then OR (| kKeyFail)
constexpr int kKeyUi = 1 << 16;     // premultiplied RGBA8 UI plane (gs_hw.frag kUiMode > 0)
constexpr int kKeyUiAdd = 1 << 17;  // additive UI blend (Cs * A + Cd, outA = 0)
constexpr int kKeyUiFade = 1 << 18; // Transition fade over drawn UI (DST_ALPHA / ONE_MINUS_SRC_ALPHA)
constexpr int kKeyUiSub = 1 << 19;  // subtractive UI blend (Cd - Cs * A, alpha preserved)
// Fragment shader specialization hints (bits 20..24): dead-code eliminate unused texture/primitive paths.
// TexKind (bits 20..22): 0 generic, 1 HD BC7 no-cutout, 2 HD BC7 cutout/nearest, 3 direct HW target,
//                        4 PS2 atlas, 5 HD RGBA no-cutout, 6 HD RGBA cutout/nearest.
// PrimKind (bits 23..24): 0 generic, 1 triangle, 2 sprite.
constexpr int kKeyTexKindShift = 20;
constexpr int kKeyTexKindMask = 7 << kKeyTexKindShift;
constexpr int kKeyPrimKindShift = 23;
constexpr int kKeyPrimKindMask = 3 << kKeyPrimKindShift;
constexpr int32_t kAtlasSize = 4096; // the decoded textures: the backend's cache and one batch's staging textures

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
constexpr int kTargets = 4;  // color images alive at once (LRU in the backend), 1024x512 x S^2 RGBA8 each
constexpr int kZTargets = 2; // depth images (D32), shared by the color images that use the same Z buffer
constexpr int kUiTargets = 4;
constexpr int kUiColorSlot = kTargets;
constexpr int kUiDepthSlot = kZTargets;
constexpr int kTotalTargets = kTargets + kUiTargets;
constexpr int kTotalZTargets = kZTargets + kUiTargets;

// A rect of a target image and the planes it goes from or to (ficha gs-hibrido-c passo 1): whole pages of the target.
struct Sync
{
    int32_t slot;               // the color image (kSyncColor) or the depth image (kSyncZ)
    uint32_t flags;             // kSyncColor or kSyncZ
    int32_t x0, y0, x1, y1;     // 1x pixels, end exclusive
    uint32_t fbp, fbw, fpsm, zbp, zpsm; // as Batch
    uint32_t blockMask = 0xFFFFFFFFu;   // 256B blocks of the page to write in gs_hw_store
};
// kSync1x (ficha imagem-autoridade passo 4): a store of subsample 0 straight into the 1x words, not into the planes.
constexpr uint32_t kSyncZ = 1u, kSyncColor = 2u, kSync1x = 4u;
// A 1x rect copy between two scaled color target images (Local->Local RTT fast path).
struct CopyRect
{
    int32_t sx, sy, dx, dy, w, h;
};

// One tile batch on one target image: its runs, its textures and the rects loaded from the planes first.
struct Batch
{
    uint32_t fbp, fbw, fpsm, zbp, zpsm; // fbp / zbp in blocks, as frameInfo / depthInfo
    bool z;                             // the batch tests or writes Z
    bool clearUi = false;               // clear UI color/depth slots before recording draws
    int32_t x0, y0, x1, y1;             // 1x pixels, end exclusive
    uint32_t firstRun, runCount, firstDecode, decodeCount;
    int32_t slot, zslot;                // the color image and the depth image (-1: the batch has no Z)
    uint32_t firstLoad, loadCount;      // Syncs loaded from the planes at the start of the render pass
    uint32_t readTargetMask = 0u;       // bitmask of color target slots (0..kTargets-1) sampled directly as textures
};
struct Buffers
{
    uint64_t vram, clut, staging, sprites, tris, entries, slots, decodes, scaleTable, scalePool;
};

// PS2X_GS_GPU: the backend's timestamp hook. record() calls it where the GPU time changes part (kPart*); null when off.
enum : int { kPartDecode = 1, kPartLoad = 2, kPartRuns = 3 };
inline void (*g_partHook)(void *cmd, int part) = nullptr;

struct HdMip
{
    uint32_t width = 0u, height = 0u;
    size_t offset = 0u, size = 0u;
};

struct HdUpload
{
    uint64_t key = 0u;
    uint32_t origW = 0u, origH = 0u, hdW = 0u, hdH = 0u, mipCount = 1u;
    bool isBc7 = false;
    bool alphaFull255 = false;
    bool isWidescreen = false;
    uint8_t rawMinAlpha = 0u;
    uint8_t rawMaxAlpha = 255u;
    bool hasLinearAlphaBleed = true;
    const uint8_t *data = nullptr;
    size_t dataBytes = 0u;
    const HdMip *mips = nullptr;
};

struct HdUploaded
{
    uint64_t key = 0u;
    uint32_t hdId = 0u;
    uint32_t layer = 0u;
    bool isBc7 = false;
    bool isWidescreen = false;
};

enum class HdUploadStatus : uint8_t
{
    Retry = 0,
    Uploaded = 1,
    Failed = 2,
};

struct HdUploadBatchResult
{
    std::vector<HdUploadStatus> statuses;
    std::vector<HdUploaded> uploaded;
    bool needsEvict = false;
    bool evictBc7 = false;
    bool needsGrow8k = false;
    bool growBc7 = false;
};

struct DynamicStateSupport
{
    bool eds1 = false;
    bool eds3 = false;
};

struct DynamicStateFeatureChain
{
    alignas(8) uint8_t storage[256]{};
    void *pNext = nullptr;
};

DynamicStateSupport queryDynamicStateSupport(void *vkGetInstanceProcAddr, void *instance, void *physDev);
void buildDynamicStateFeatureChain(bool eds1, bool eds3, DynamicStateFeatureChain &out);

struct PresentImage
{
    uint64_t image = 0u;
    uint64_t memory = 0u;
    uint64_t view = 0u;
    uint32_t capW = 0u;
    uint32_t capH = 0u;
    bool initialized = false;
};

void destroyPresentImage(void *getInstanceProcAddr, void *instance, void *device, PresentImage &img);

class Raster
{
public:
    // imageW1x x imageH1x: the 1x area a target image covers (draws past it stay in the compute).
    static std::unique_ptr<Raster> Create(void *getInstanceProcAddr, void *instance, void *physicalDevice, void *device,
                                          uint32_t scale, uint32_t imageW1x, uint32_t imageH1x, std::string &why,
                                          bool anisoCapable = false, bool bcCapable = false,
                                          bool extDynState1 = false, bool extDynState3 = false,
                                          uint32_t texFilter = 0u, uint32_t anisotropy = 1u);
    virtual ~Raster() = default;
    virtual void setTextureFilter(uint32_t filter, uint32_t anisotropy) = 0;
    virtual bool bcCompressionAvailable() const = 0;
    virtual uint32_t maxHdTextureDim() const = 0;
    virtual void uploadHdTextures(void *cmd,
                                  uint32_t frameSlotIdx,
                                  const HdUpload *uploads,
                                  uint32_t count,
                                  HdUploadBatchResult &outResult) = 0;
    virtual uint32_t hdPoolLayerCount(bool isBc7) const = 0;
    virtual uint32_t hdPoolCurLayer(bool isBc7) const = 0;
    virtual uint32_t hdPoolNonEmptyMask(bool isBc7) const = 0;
    virtual bool evictHdLayer(bool isBc7, uint32_t targetLayer) = 0;
    virtual bool evictNextHdLayer(bool isBc7, uint32_t &outEvictedLayer) = 0;
    virtual bool growHdPoolTo8k(bool isBc7) = 0;
    virtual void resetHdCache() = 0;
    // Color image slot (or depth image slot, z) exists (made on first use); false: no memory. Slot 0 always exists.
    virtual bool target(int slot, bool z) = 0;
    // The pipeline of a draw key builds; false: the draw stays in the compute.
    virtual bool pipeline(int key) = 0;
    // Records one batch into cmd, outside any render pass: its textures into the atlas, then one render pass on the
    // target image with the loads and the runs. A full barrier before; the one after waits for settle() when the batch
    // loads nothing (its render pass then reads nothing the batch's 1x pass writes, which overlaps it). false: nothing
    // recorded.
    virtual bool record(void *cmd, const Buffers &b, const Batch &batch, const Run *runs, const Decode *decodes,
                        const Sync *syncs) = 0;
    // The rects syncs[first, first + count) of their target images back into the planes, between full barriers.
    virtual void store(void *cmd, const Buffers &b, const Sync *syncs, uint32_t first, uint32_t count) = 0;
    // The decodes [first, first + count) into the atlas, outside any render pass and with no barrier of its own: an
    // open batch's textures before an upload or a CLUT load changes their words (ficha gpu-modo-c 3b). The batch's
    // record() reads them after its opening barrier.
    virtual void decode(void *cmd, const Buffers &b, const Decode *decodes, uint32_t first, uint32_t count) = 0;
    // The full barrier a record() left pending, before any command but a batch's 1x pass and the next record().
    virtual void settle(void *cmd) = 0;
    // gs_hw_store's descriptor set layout of a color image (one combined image sampler, binding 0), and color image
    // slot's set once a recorded batch drew it (null before): the scaled present reads the image through it.
    virtual void *colorSetLayout() = 0;
    virtual void *colorSet(int slot) = 0;
    // Transitions color image slot into SHADER_READ_ONLY_OPTIMAL before gs_present.comp samples it.
    virtual void prepareColorRead(void *cmd, int slot) = 0;
    virtual bool colorReady(int slot) const = 0;
    virtual void *depthSet(int zslot) = 0;
    // Transitions depth image zslot into DEPTH_STENCIL_READ_ONLY_OPTIMAL before gs_depth_resolve.comp samples it.
    virtual void prepareDepthRead(void *cmd, int zslot) = 0;
    virtual bool depthReady(int zslot) const = 0;
    virtual void copyColorToBuffer(void *cmd,
                                   int slot,
                                   uint64_t dstBuffer,
                                   uint32_t srcX,
                                   uint32_t srcY,
                                   uint32_t width,
                                   uint32_t height) = 0;
    // Copies rect from color slot into caller-owned DCC-capable optimal VkImage (TRANSFER_SRC_OPTIMAL).
    // If dst grows, the previous image is appended to retired instead of destroyed immediately.
    virtual bool copyColorToPresentImage(void *cmd,
                                         int slot,
                                         PresentImage &dst,
                                         uint32_t srcX,
                                         uint32_t srcY,
                                         uint32_t width,
                                         uint32_t height,
                                         std::vector<PresentImage> &retired) = 0;
    virtual void copyColorTarget(void *cmd,
                                 int srcSlot,
                                 int dstSlot,
                                 const CopyRect *rects,
                                 uint32_t count) = 0;
};

void clearRedrawSubRect(bool isTriangle, void *gpuDraw);
} // namespace gshw
