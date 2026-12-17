#pragma once

#include "runtime/gs/gs_backend.h"
#include "runtime/gs/gs_cpu_backend.h"
#include "runtime/gs/gs_hd_texture_manager.h"
#include "runtime/gs/gs_vulkan_loader.h"
#include "runtime/gs/gs_vulkan_hw.h"

#include <array>
#include <atomic>
#include <condition_variable>
#include <map>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace ps2gs
{
    class GsHdTextureManager;
}

// PS2X_GS_GPU: elements timed apart (11 sources x 6 state classes, gs_vulkan_backend.cpp).
inline constexpr int kGsElemCells = 66;

class GSVulkanBackend final : public GSRasterBackend
{
public:
    GSVulkanBackend();
    ~GSVulkanBackend() override;

    GSVulkanBackend(const GSVulkanBackend &) = delete;
    GSVulkanBackend &operator=(const GSVulkanBackend &) = delete;

    // Attempts to load Vulkan dynamically and initialize compute pipelines.
    // Returns nullptr if no hardware Vulkan compute device with shaderFloat64 and shaderInt64 is available.
    static std::unique_ptr<GSVulkanBackend> CreateIfAvailable(std::string *outReason = nullptr);

    const std::string &deviceName() const { return m_deviceName; }

    // Instance extensions a windowed host needs for its surface (from SDL). Set before CreateIfAvailable;
    // when non-empty the device also enables VK_KHR_swapchain so the host can present from it.
    static void SetHostInstanceExtensions(std::vector<std::string> extensions);
    static const std::vector<std::string> &GetHostInstanceExtensions();

    void Initialize(uint8_t *vram, uint32_t vramSize) override;
    uint64_t CpuFallbackSyncsForTests() const { return m_cpuSyncs; }
    void Reset() override;

    void Submit(const GSPrimitiveBatch &batch) override;
    void LoadClut(const GSTex0Reg &tex0, const GSTexClutReg &texclut) override;
    void BeginTransfer(const GSTransferCommand &command) override;
    void UploadImage(const uint8_t *data, uint32_t sizeBytes) override;

    void Flush() override;
    void TextureFlush() override;
    void Sync(GSSyncReason reason) override;
    PresentationFrame Present(const GSPresentationRequest &request) override;
    bool PresentGpu(const GSPresentationRequest &request, GSGpuFrame &out) override;
    PresentationFrame PresentWithCommit(const GSPresentationRequest &request,
                                        CommitCallback onCommitted, void *commitCtx) override;
    bool PresentGpuWithCommit(const GSPresentationRequest &request, GSGpuFrame &out,
                              CommitCallback onCommitted, void *commitCtx) override;
    const GSHostGpuContext *HostGpuContext() const override;

    bool ClearFramebuffer(const GSContext &context, uint32_t rgba) override;
    uint32_t ConsumeLocalToHostBytes(uint8_t *dst, uint32_t maxBytes) override;

    uint32_t ReadVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y) const override;
    void WriteVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y, uint32_t value) override;
    void SnapshotVram(std::vector<uint8_t> &out) const override;
    GSTransferSnapshot GetTransferSnapshot() const override;
    void stateIo(ps2x::state::Archive &ar) override;

    // Etapa C2: render scale S (1..8). Changing it drains the GPU and drops the scaled planes; safe between frames
    // from any thread. Hardware is mode B with its eligible batches on the GPU raster (Sample where unsupported).
    void SetRenderScale(uint32_t scale, GSScaleMode mode) override;
    uint32_t RenderScale() const override { return m_scale.load(std::memory_order_relaxed); }
    bool HardwareRasterAvailable() const override;
    void SetTextureFilter(GSTexFilter filter, uint32_t anisotropy) override;
    GSTexFilter TextureFilter() const override { return m_texFilter; }
    uint32_t TextureAnisotropy() const override { return m_texAnisotropy; }
    void SetHdTextures(bool enabled, const std::string &packDir, const std::string &gameId) override;
    bool HdTexturesEnabled() const override { return m_hdEnabled; }
    size_t HdTextureCount() const override;
    void SetPromptVariant(const std::string &variant) override;
    void SetSeparateUiMode(GSSeparateUiMode mode) override;
    GSSeparateUiMode SeparateUiMode() const override { return m_separateUiMode.load(std::memory_order_relaxed); }
    void SetSeparateUiChecker(bool (*fn)()) override;
    // shortcut: wired directly on GSVulkanBackend in PS2Runtime to keep GSRasterBackend ABI stable; mirror on GS if backends swap.
    void SetMovieActiveChecker(bool (*fn)());
    void SetUiFallbackHeuristic(bool enabled) override;
    bool UiFallbackHeuristic() const override { return m_uiFallbackHeuristic; }
    void RegisterDrawTagTextureHash(uint64_t hash, GSDrawTag tag) override;
    void ClearDrawTagTextureHashes() override;
    void NotifyDisplayFbp(uint32_t fbpBlock) override;
    ps2gs::HdWidescreenResidency QueryWidescreenBackdrop(uint64_t canonicalKey, bool requestIfMissing = true) const;
    std::shared_ptr<const GSEteDepthMap> QueryEteDepth(uint64_t canonicalKey) const;
    bool HasEteDepthEntry(uint64_t canonicalKey) const;
    void QueryEteLights(uint64_t canonicalKey, std::vector<GSSceneLight> &out) const;
    uint64_t LastBackgroundSetKey() const { return m_prevFrameBgSetKey.load(std::memory_order_relaxed); }
    void TouchHdLayerTag(uint8_t layerTag);
    uint32_t LastDrawTagMaskForTests() const { return m_lastDrawTagMask; }
    bool LastUiValidForTests() const { return m_lastUiValid; }
    // Scaled planes in use (pages with a slot) and the pool's size; for measurements and tests.
    uint32_t ScaledPagesForTests() const;
    // Ficha imagem-autoridade: above 1x the C hybrid has no 1x pass (decision hers, 2026-11-30); the 1x pages are
    // reduced from the planes (the raster's image is the authority) before anything reads them. PS2X_GS_PASS1X=1 keeps
    // the pass (the exact 1x eDRAM, for gate.ps1).
    static bool Pass1xAbove1x();
    bool ReadScaledForTests(uint32_t psm, uint32_t base, uint32_t bw, uint32_t w, uint32_t h, std::vector<uint32_t> &out);
    uint32_t ScaledPlaneMismatchesForTests();
    // Ficha gs-hibrido-b bench: the CLUT as a save state carries it, and every draw record built while keeping is on
    // (one byte 0 sprite / 1 triangle, then the record: 112 or 256 bytes, the shaders' SpriteDraw / TriangleDraw).
    void SetClutStateForTests(const uint8_t *clut, uint32_t cbp0, uint32_t cbp1);
    // The GPU's 1x VRAM back into the host buffer given to Initialize, and the CLUT (1024 bytes) when clutOut is set.
    void SyncVramForTests(uint8_t *clutOut = nullptr);
    void KeepDrawRecordsForTests(bool on) { m_keepRecords = on; }
    std::vector<uint8_t> TakeDrawRecordsForTests() { return std::move(m_keptRecords); }
    // GSScaleMode::Hardware: batches and draws that ran on the GPU raster since Initialize.
    uint64_t RasterBatchesForTests() const { return m_hwBatchesTotal; }
    uint64_t RasterDrawsForTests() const { return m_hwDrawsTotal; }
    uint64_t RasterTextureHitsForTests() const { return m_hwTexHitsTotal; } // atlas reuses across batches
    struct HwShape // a draw's outline in 1/16 px: a triangle, or a sprite's rect (n = 4)
    {
        int32_t x[4], y[4];
        int n;
    };
    // Two outlines share an inner point (touching does not count): a two-pass raster run splits there.
    static bool hwShapesOverlap(const HwShape &a, const HwShape &b);
    void RecordRedrawDrawForTests(const GSRedrawDraw &rd) { pushRedrawDrawUnlocked(rd); }
    size_t RedrawDrawCountForTests() const { return m_redrawDraws.size(); }
    const std::vector<GSRedrawDraw> &RedrawDrawsForTests() const { return m_redrawDraws; }
    bool RedrawOverflowForTests() const { return m_redrawOverflow; }
    uint32_t RedrawEpochForTests() const { return m_redrawEpoch; }
    void NoteRedrawTransferForTests(uint32_t dbp, uint32_t dbw, uint32_t dpsm,
                                    uint32_t dsax, uint32_t dsay, uint32_t rrw, uint32_t rrh,
                                    uint32_t startPixel, uint32_t pixelCount, bool markGpuWritten);
    void NoteRedrawGpuBatchForTests(uint32_t page, uint32_t blockMask = 0xFFFFFFFFu);
    std::shared_ptr<GSRedrawSnapshot> ConsumeRedrawSnapshotForTests(uint32_t displayFbp, uint32_t sourceFbp);
    void RefreshRedrawHazardsForTests(GSRedrawSnapshot &snap) const { redrawRefreshDrawHazardsUnlocked(snap); }
    friend void gshw::clearRedrawSubRect(bool isTriangle, void *gpuDraw);

private:
    struct GpuBuffer
    {
        ps2vk::VkBuffer buffer = nullptr;
        ps2vk::VkDeviceMemory memory = nullptr;
        void *mapped = nullptr;
        ps2vk::VkDeviceSize size = 0;
    };

    struct TransferPush
    {
        uint32_t mode;
        uint32_t dbp, dbw, dpsm;
        uint32_t dsax, dsay, rrw, rrh;
        uint32_t startPixel, pixelCount, stagingByteOffset, dir;
        uint32_t sbp, sbw, spsm, ssax;
        uint32_t ssay, csm, csa, texclutPacked;
    };

    using GpuSpriteDraw = ::GpuSpriteDraw;
    using GpuTriangleDraw = ::GpuTriangleDraw;

    struct GpuTileHeader
    {
        uint32_t tileX;
        uint32_t tileY;
        uint32_t offset;
        uint32_t count;
    };

    struct PresentCircuitPush
    {
        uint32_t width, height, baseBlock, pitch, originX, originY, psm;
    };

    struct PresentPush
    {
        PresentCircuitPush crt1, crt2;
        uint32_t pmode, background, field, parity, scale;
    };

    struct DepthResolvePush
    {
        uint32_t width = 0u;
        uint32_t height = 0u;
        uint32_t zbp = 0u;
        uint32_t fbw = 10u;
        uint32_t zpsm = 49u;
        uint32_t originX = 0u;
        uint32_t originY = 0u;
        uint32_t field = 0u;
        uint32_t parity = 0u;
        uint32_t scale = 1u;
        uint32_t hasImage = 0u;
        uint32_t pad = 0u;
    };

    struct DepthResolveRequest
    {
        DepthResolvePush push{};
        int zslot = -1;
        ps2vk::VkBuffer copyFromBuffer = nullptr;
        bool isReverseZ = true;
        bool valid = false;
    };

    struct SceneZTarget
    {
        uint32_t zbp = 0u;
        uint32_t fbw = 10u;
        uint32_t zpsm = GS_PSM_Z24;
        bool isReverseZ = true;
        bool valid = false;
    };

    struct SceneFogState
    {
        float r = 0.0f;
        float g = 0.0f;
        float b = 0.0f;
        bool enabled = false;
    };

    enum class CmdKind : uint8_t
    {
        Upload,
        TileBatch,
        ScaleFill,   // marks scaled pages [firstTile, firstTile + tileCount) stale in the page table
        ScaleExpand, // rebuilds page firstTile's scaled plane (slot tileCount) from the 1x page
        HwStore,     // GSScaleMode::Hardware: m_hwSyncs[firstTile, firstTile + tileCount) of the target images into the planes
        HwCopyColor, // GSScaleMode::Hardware: m_hwCopyRects[firstTile, firstTile + tileCount) copied directly between color target images
        HwDecode,    // GSScaleMode::Hardware: m_hwDecodes[firstTile, firstTile + tileCount) into the atlas (ficha gpu-modo-c 3b)
        Reduce,      // without the 1x pass: m_reduceCopies[firstTile, firstTile + tileCount) (page | slot << 16), each
                     // plane's subsample 0 into its 1x page (ficha imagem-autoridade passo 2)
        UiBatch,       // Etapa E: separated premultiplied RGBA8 UI raster batch into kUiColorSlot/kUiDepthSlot
        SnapshotDepth, // Etapa J: captures completed depth for an FBP before another FBP overwrites shared Z
        RedrawClutSnap // Etapa I.2: captures m_clutGpu into m_redrawClutRing before mid-frame CLUT overwrite
    };

    // CPU view of one 8 KB page's scaled plane (etapa C2). slot is fixed once given; valid mirrors the GPU table
    // as of the end of the recorded command stream; key is the last (psm, fbw, color/Z) the raster used it as.
    struct ScalePage
    {
        uint32_t slot = 0xFFFFFFFFu;
        uint32_t key = 0xFFFFFFFFu;
        uint32_t pendingKey = 0xFFFFFFFFu; // noted by the open batch, taken when its expansion is pushed
        bool valid = false;
    };

    struct PendingCmd
    {
        CmdKind kind = CmdKind::Upload;
        bool barrierBefore = false;
        bool readsOwnWrites = false; // tile batch whose textures overlap the pages it draws (mode B orders its passes)
        bool only1x = false;         // tile batch split off an open raster batch: its 1x pass only (ficha gpu-modo-c 3b)
        bool skip1x = false;         // without the 1x pass: every page the batch writes has a plane, the 1x pass is not run
        uint32_t firstTile = 0;
        uint32_t tileCount = 0;
        uint32_t groupsX = 0;
        int32_t hwBatch = -1; // GSScaleMode::Hardware: index in m_hwBatches (the raster replaces the subsample pass)
        int32_t cellIdx = -1; // PS2X_GS_GPU: its draws' subsamples by element (GpuParts::cells), -1 none
        TransferPush transfer{};
    };

    struct BinnedDraw
    {
        uint32_t encodedIdx = 0;
        uint16_t tx0 = 0, ty0 = 0, tx1 = 0, ty1 = 0;
    };

    struct DeferredUpload
    {
        uint32_t dbp = 0, dbw = 0, dpsm = 0;
        uint32_t dsax = 0, dsay = 0, rrw = 0, rrh = 0;
        uint32_t stagingByteOffset = 0;
        uint32_t totalPixels = 0;
        uint32_t firstPage = 0, lastPage = 0;
        uint64_t hash = 0; // of the staging words: a texture drawn from them is cached by it (hwBeginDrawUnlocked)
    };

    using PageMask = std::array<uint64_t, 8>;

    // Per-submission resources. Two slots let the EE record into one while the GPU runs the other.
    // PS2X_GS_GPU: one command buffer's timestamps; cat[i] owns the GPU time between its queries i and i + 1.
    // Elements: 11 sources (VU1 programs, PATH2, PATH3, untagged) x 6 state classes.
    static constexpr int kElemCells = kGsElemCells;
    struct GpuParts
    {
        uint32_t base = 0u, n = 0u;
        uint8_t cur = 0u;
        int32_t curCell = -1;
        std::vector<uint8_t> cat;
        std::vector<int32_t> seg;                            // the batch (cells index) of each part, -1 none
        std::vector<std::array<float, kElemCells>> cells;    // per batch of the submission, subsamples by element
    };
    struct FrameSlot
    {
        GpuBuffer uploadStaging{};
        GpuBuffer spriteBuf{};
        GpuBuffer triangleBuf{};
        GpuBuffer tileHeaderBuf{};
        GpuBuffer tileIndexBuf{};
        GpuBuffer hwEntryBuf{};  // GSScaleMode::Hardware: the raster's draw entries (record index | triangle bit)
        GpuBuffer hwSlotBuf{};   // each record's atlas rect origin: sprites at idx, triangles at 2^20 + idx
        GpuBuffer hwDecodeBuf{}; // the batches' textures (gshw::Decode)
        ps2vk::VkCommandBuffer cmdBuf = nullptr;
        ps2vk::VkFence fence = nullptr;
        ps2vk::VkDescriptorSet uploadDescSet = nullptr;
        ps2vk::VkDescriptorSet tileDescSet = nullptr;
        ps2vk::VkDescriptorSet tileScaledDescSet = nullptr; // tile set + page table + pool
        ps2vk::VkDescriptorSet expandDescSet = nullptr;     // vram, page table, pool
        uint32_t scaleGen = 0u;                             // m_scaleGen its scaled sets point at
        uint32_t tsQuery = 0u;                              // PS2X_GS_STATS: first of its two timestamp queries
        bool tsPending = false;                             // its last raster submission wrote them
        GpuParts parts{};                                   // PS2X_GS_GPU
    };

    bool initVulkan(std::string *outReason);
    void destroyVulkan();
    bool createBuffer(GpuBuffer &buf, ps2vk::VkDeviceSize size, ps2vk::VkFlags usage,
                      ps2vk::VkFlags requiredProps, ps2vk::VkFlags preferredProps = 0);
    void destroyBuffer(GpuBuffer &buf);
    bool createComputePipeline(const uint32_t *spv, size_t wordCount, uint32_t pushBytes,
                               ps2vk::VkDescriptorSetLayout descLayout,
                               ps2vk::VkPipelineLayout &outLayout, ps2vk::VkPipeline &outPipeline,
                               ps2vk::VkDescriptorSetLayout extraLayout = nullptr, uint32_t extraCount = 0u);

    void waitForInFlightUnlocked() const;
    bool beginCmdUnlocked(ps2vk::VkCommandBuffer cmd) const;
    void submitBufferCopyUnlocked(ps2vk::VkBuffer src, ps2vk::VkBuffer dst, ps2vk::VkDeviceSize size) const;
    void submitBufferCopyRegionsUnlocked(ps2vk::VkBuffer src, ps2vk::VkBuffer dst,
                                         const ps2vk::VkBufferCopy *regions, uint32_t regionCount) const;
    void uploadCpuVramPagesUnlocked(const PageMask &pages) const;
    struct UiCopyRequest
    {
        gshw::Raster *raster = nullptr;
        ps2vk::VkBuffer buffer = nullptr;
        uint32_t srcX = 0u;
        uint32_t srcY = 0u;
        uint32_t width = 0u;
        uint32_t height = 0u;
        int slot = 0;
    };
    void clearCurCountersUnlocked() const;
    void resetPendingSubmissionUnlocked() const;
    void submitPendingUnlocked(bool copyVramToReadback, bool waitForCompletion) const;
    bool submitPresentUnlocked(const PresentPush &presentPush, uint32_t width, uint32_t height, uint32_t scale,
                               bool also1x, bool readbackScaled, bool countFrame = true,
                               const UiCopyRequest *uiCopy = nullptr, bool captureRedraw = false,
                               const DepthResolveRequest *depthReq = nullptr,
                               const std::vector<uint64_t> *redrawClutIds = nullptr,
                               int directImgSlot = -1, gshw::PresentImage *outDirectImg = nullptr) const;
    bool ensureDepthResolveUnlocked(uint32_t scale, bool wantImage);
    DepthResolveRequest prepareDepthResolveUnlocked(uint32_t fbpBlock, uint32_t width, uint32_t height,
                                                    uint32_t originX, uint32_t originY, uint32_t field,
                                                    uint32_t parity, uint32_t scale, SceneZTarget &ioZTarget,
                                                    bool &ioPendingSubmitted);
    void syncGpuToCpuUnlocked() const;
    void syncCpuToGpuUnlocked();
    void readClutUnlocked(uint8_t *out) const;
    PresentationFrame presentImpl(const GSPresentationRequest &request, GSGpuFrame *gpuOut,
                                    CommitCallback onCommitted = nullptr, void *commitCtx = nullptr);
    // The VRAM (and mode B planes) the CPU fallback reads instead of m_vram: a copy taken at the present.
    struct FallbackView
    {
        uint8_t *vram = nullptr;
        const ScalePage *pages = nullptr; // null: no planes (the 1x expansion)
        uint32_t slots = 0u;
    };
    bool presentSamplesUnlocked(const GSPresentationRequest &request, const PresentationFrame &frame, uint32_t scale,
                            uint32_t *out, const FallbackView *view);
    uint32_t presentScaleUnlocked(const GSPresentationRequest &request, uint32_t width, uint32_t height) const;
    PresentationFrame presentCpuFallbackUnlocked(const GSPresentationRequest &request, GSGpuFrame *gpuOut,
                                                 const FallbackView *view = nullptr);
    bool presentHeldFallbackUnlocked(std::unique_lock<std::mutex> &lock, const GSPresentationRequest &request,
                                     GSGpuFrame *gpuOut, uint32_t scale, bool forceFallback,
                                     PresentationFrame &out);
    void waitPresentHoldUnlocked() const;

    // Etapa C2 (render scale) helpers.
    bool ensureScalePipelinesUnlocked();
    bool createScaleResourcesUnlocked(uint32_t scale);
    void releaseScaleResourcesUnlocked();
    void updateScaledSlotSetsUnlocked(FrameSlot &slot) const;
    void growScalePoolUnlocked(ps2vk::VkCommandBuffer cb) const;
    void submitFillUnlocked(ps2vk::VkBuffer buffer, ps2vk::VkDeviceSize offset, ps2vk::VkDeviceSize size, uint32_t value) const;
    void noteScaledTargetUnlocked(uint32_t firstPage, uint32_t lastPage, uint32_t key) const;
    void invalidateScaledRangeUnlocked(uint32_t firstPage, uint32_t lastPage) const;
    void invalidateScaledPagesUnlocked(const PageMask &pages) const;
    // Every CPU-side write to m_vram goes through this: the whole-VRAM copy to the GPU that follows also marks
    // every scaled plane stale (invariant 4).
    void markCpuVramDirtyUnlocked() const;
    void captureEventUnlocked(char tag, const void *data, uint32_t size) const; // PS2X_GS_CAPTURE
    bool pushScaleExpandsUnlocked() const;
    // Ficha imagem-autoridade passo 4: a slot for sp (false: the pool is full); a plane for each page of pages that has
    // none, before a store writes it (a raster page gets its plane only when something needs it).
    bool scaleSlotUnlocked(ScalePage &sp) const;
    void hwEnsurePlanesUnlocked(const PageMask &pages) const;
    bool hwHeldUnlocked(uint32_t page) const; // some image holds the page newer than its plane
    bool ensureHostBuffer(GpuBuffer &buf, ps2vk::VkDeviceSize bytes, ps2vk::VkFlags usage, bool hostVisible);
    bool ensurePresentOutUnlocked(size_t bytes);

    void flushPartialContiguousTransferUnlocked() const;
    void closeTileBatchUnlocked() const;
    void partBeginUnlocked(ps2vk::VkCommandBuffer cb, GpuParts &p) const;
    void partSwitchUnlocked(ps2vk::VkCommandBuffer cb, GpuParts &p, int cat, int32_t cell = -1) const;
    void partEndUnlocked(ps2vk::VkCommandBuffer cb, GpuParts &p) const;
    void partReadUnlocked(GpuParts &p) const;
    void materializeDeferredUploadsUnlocked(uint32_t firstPage, uint32_t lastPage, bool all) const;
    void emitUploadCmdUnlocked(const TransferPush &tr, uint32_t groupsX, uint32_t firstPage, uint32_t lastPage) const;

    // GSScaleMode::Hardware: the open batch's class for this draw (raster or compute), closing it on a flip, a new
    // target or a full atlas. Returns the pipeline key (gs_hw_key.h + gshw bits) and sets slot, or -1 (compute).
    struct HdUvRect
    {
        bool valid = false;
        int32_t minU = 0, minV = 0, maxU = 0, maxV = 0;
    };
    void hwOpenBatchUnlocked(const GSDrawState &st, bool ui, int uiIdx = -1) const;
    int hwResolveTextureUnlocked(const GSDrawState &st, uint32_t stagingTexOff, uint32_t stagingTexRect,
                                 uint64_t stagingHash, uint32_t stagingRrh, int key,
                                 bool uiBatch, uint32_t &slot,
                                 const HdUvRect *uvRect = nullptr, uint32_t *outHdSubRect = nullptr,
                                 uint64_t *outCanonicalKey = nullptr, uint32_t *outSubDim = nullptr,
                                 uint16_t *outAlphaBounds = nullptr,
                                 const HdUvRect *directUv = nullptr,
                                 uint8_t *outHdLayerTag = nullptr) const;
    int hwBeginDrawUnlocked(const GSDrawState &st, uint32_t minVertAlpha, uint32_t maxVertAlpha, int x1, int y1,
                            uint32_t stagingTexOff, uint32_t stagingTexRect, uint64_t stagingHash, uint32_t stagingRrh,
                            bool isSprite, uint32_t &slot,
                            const HdUvRect *uvRect = nullptr, uint32_t *outHdSubRect = nullptr,
                            uint64_t *outCanonicalKey = nullptr, uint32_t *outSubDim = nullptr,
                            const HdUvRect *directUv = nullptr) const;
    uint16_t computePs2TexAlphaBoundsUnlocked(const GSDrawState &st) const;
    int hwBeginUiDrawUnlocked(const GSDrawState &st, bool isFade, int x1, int y1, uint32_t stagingTexOff,
                              uint32_t stagingTexRect, uint64_t stagingHash, uint32_t stagingRrh,
                              bool &outUsesVramTex, uint32_t &outTexFirst, uint32_t &outTexLast,
                              uint32_t &slot,
                              const HdUvRect *uvRect = nullptr, uint32_t *outHdSubRect = nullptr,
                              uint32_t *outSubDim = nullptr) const;
    void hwEmitUiDrawUnlocked(uint32_t encodedIdx, int key, uint32_t slot, const GSDrawState &st, int x0, int y0,
                              int x1, int y1, const HwShape &shape, bool usesVramTex,
                              uint32_t texFirst, uint32_t texLast) const;
    void closeUiBatchUnlocked() const;
    void recordDisplayFbpUnlocked(uint32_t fbpBlock) const;
    bool isKnownDisplayFbpUnlocked(uint32_t fbpBlock) const;
    bool canRouteToUiPlaneUnlocked(const GSDrawState &st, uint32_t fbpBlock) const;
    int uiTargetForFbpUnlocked(uint32_t fbpBlock, bool allocate) const;
    void onSceneDrawToFbpUnlocked(uint32_t fbpBlock) const;
    bool onNonUiDrawToFbpUnlocked(GSDrawTag tag, uint32_t fbpBlock) const;
    void resetUiTargetsUnlocked(bool clearDisplayFbps = true) const;
    void commitUiPresentStateUnlocked(bool uiSepActive, bool hasUiDraws, int uiSlot, int uiIdx,
                                      bool uiCopied) const;
    bool shadowMirrorActiveUnlocked() const;
    bool movieActiveUnlocked() const;
    bool uiSeparationActiveUnlocked() const;
    gshw::Raster *uiRasterUnlocked() const { return m_hwRaster ? m_hwRaster.get() : m_uiRaster.get(); }
    gshw::Raster *ensureUiRasterUnlocked() const;
    GSDrawTag classifyBatchDrawTagUnlocked(const GSPrimitiveBatch &batch) const;
    void hwAddDrawUnlocked(uint32_t encodedIdx, int key, uint32_t slot, const GSDrawState &st, int x0, int y0, int x1,
                           int y1, const HwShape &shape) const;
    void hwDropOpenUnlocked() const;
    bool hwSplitUnlocked() const;
    void hwClearSubmissionUnlocked() const;
    // Ficha gs-hibrido-c passo 1, the persistent target images: which pages each holds newer than the planes, or as
    // the planes have them, kept in the order of m_cmds (see gs_vulkan_backend.cpp, "Target images").
    using BlockMask = std::array<uint32_t, 512>; // 32 x 256B blocks per 8KB page (Estudo 19 passo 3)
    struct HwTarget
    {
        bool used = false;
        uint32_t bp = 0, fbw = 0, psm = 0; // the buffer: FRAME (fbp, fpsm) of a color image, ZBUF of a depth image
        PageMask fresh{}, newer{}, stalePages{}; // fresh: holds planes (or newer); newer: planes behind; stalePages: staleBlocks[p]!=0
        BlockMask usedBlocks{}, staleBlocks{}; // 256B blocks used by draws / overwritten by uploads while fresh
        bool usedRectValid = false;
        int32_t usedX0 = 0, usedY0 = 0, usedX1 = -1, usedY1 = -1;
        uint64_t lastUse = 0;
    };
    void hwPagesUnlocked(const HwTarget &t, int32_t x0, int32_t y0, int32_t x1, int32_t y1, PageMask &out) const;
    uint32_t hwRectsUnlocked(int i, const PageMask &pages) const;
    // why (PS2X_GS_STATS [gs:hwsync]): store 0 compute, 1 evict color, 2 evict Z, 3 another image loads,
    // 4 submission / present / tests; planes changed 0 compute, 1 expand, 2 upload / transfer, 3 another image draws.
    bool hwStoreUnlocked(const PageMask &pages, int only, int except, int why, bool colorOnly = false) const;
    void hwPlanesChangedUnlocked(const PageMask &pages, int except, int why) const;
    int hwImageUnlocked(bool z, uint32_t bp, uint32_t fbw, uint32_t psm, int protectSlot = -1) const;
    int hwDirectTargetSlotUnlocked(const GSDrawState &st, int32_t texExtW, int32_t texExtH,
                                   const PageMask *excludePages = nullptr,
                                   const HdUvRect *sampleUv = nullptr,
                                   uint32_t *outSlotWord = nullptr) const;
    bool tryHwLocalCopyUnlocked(const GSTransferCommand &command, const PageMask &dst) const;
    void hwPrepareBatchUnlocked() const;
    bool hwFlushImagesUnlocked(const PageMask &pages, bool full) const;
    // Ficha imagem-autoridade passo 2: without the 1x pass, m_dirty1x holds the pages whose planes (or a target image)
    // are ahead of the 1x page; reduce writes the planes' subsample 0 of pages & m_dirty1x into the 1x pages (the
    // images' newer pages stored first). The caller closes an open batch that writes them. why: PS2X_GS_STATS cause.
    bool noPass1xUnlocked() const // the C hybrid above 1x without the 1x pass
    {
        return m_hwRaster && m_sampleMode && m_scale.load(std::memory_order_relaxed) > 1u && !m_pass1xAbove1x;
    }
    void reduceUnlocked(const PageMask &pages, int why) const;
    void reduceAllUnlocked(int why) const;
    void hwResetTargetsUnlocked() const;
    void hwPagesWrittenUnlocked(const PageMask &pages, uint8_t why, const BlockMask *blocks = nullptr) const; // the texture cache's page versions
    void hwTexFlushUnlocked() const;                          // the texture cache forgets every entry
    uint64_t hwClutReadSigUnlocked(uint32_t tpsm, uint32_t cpsm, uint32_t csa) const;
    static uint32_t hwClutGroupMask(uint32_t tpsm, uint32_t cpsm, uint32_t csa);

    bool uploadRectTrackingUnlocked() const;
    bool hdActiveUnlocked() const;
    void trackHostUploadRectsUnlocked(uint8_t dpsm, uint32_t dbp, uint32_t dbw,
                                      uint32_t dsax, uint32_t dsay, uint32_t rrw, uint32_t rrh,
                                      uint32_t startPixel, uint32_t pixelCount) const;
    void trackLocalCopyUploadRectsUnlocked(const GSTransferCommand &cmd) const;
    void hdSyncShadowStateOnLoadUnlocked(const uint8_t *clut1024) const;
    void hdMirrorHostUploadUnlocked(uint8_t dpsm, uint32_t dbp, uint32_t dbw,
                                    uint32_t dsax, uint32_t dsay, uint32_t rrw, uint32_t rrh,
                                    uint32_t startPixel, uint32_t pixelCount, const uint8_t *bytes) const;
    void hdMirrorLocalCopyUnlocked(const GSTransferCommand &cmd) const;
    void hdMirrorLoadClutUnlocked(const GSTex0Reg &tex0, const GSTexClutReg &texclut, uint32_t groupMask) const;
    void hdRecordUploadRectUnlocked(uint32_t dbp, uint8_t dpsm, uint32_t bw,
                                    uint32_t dsax, uint32_t dsay, uint32_t rrw, uint32_t rrh,
                                    uint32_t firstPage, uint32_t lastPage) const;
    void hdInvalidateUploadRectsUnlocked(const PageMask &pages, const BlockMask *blocks = nullptr) const;
    void hdInvalidateUploadRectsRangeUnlocked(uint32_t firstPage, uint32_t lastPage) const;
    void hdInvalidatePatchCacheUnlocked(const PageMask &pages, const BlockMask *blocks = nullptr) const;
    void hdClearGpuWrittenRangeUnlocked(uint32_t firstPage, uint32_t lastPage) const;
    void hdMarkGpuWrittenBlocksUnlocked(const PageMask &pages, const BlockMask *blocks) const;
    void hdClearGpuWrittenBlocksUnlocked(const BlockMask &clearBlocks) const;
    void hdClearAllGpuWrittenUnlocked() const;
    void hdTouchShadowPagesUnlocked(uint32_t firstPage, uint32_t lastPage) const;
    void hdResetShadowCacheUnlocked() const;
    void hdRefreshShadowClutHashUnlocked(uint32_t groupMask) const;
    uint64_t hdShadowClutHashUnlocked(uint32_t tpsm, uint32_t cpsm, uint32_t csm, uint32_t csa) const;

    bool hasBatchHazardUnlocked(uint32_t frameKey, bool texHazard,
                                uint32_t fbFirst, uint32_t fbLast,
                                uint32_t zFirst, uint32_t zLast, bool zmask) const;
    void recordSpriteUnlocked(const GSPrimitiveBatch &batch);
    void recordTriangleUnlocked(const GSPrimitiveBatch &batch);
    void recordLineUnlocked(const GSPrimitiveBatch &batch);

    static void setPageRange(PageMask &mask, uint32_t firstPage, uint32_t lastPage);
    static bool masksOverlap(const PageMask &a, const PageMask &b);
    static bool maskOverlapsRange(const PageMask &mask, uint32_t firstPage, uint32_t lastPage);
    static void mergeMasks(PageMask &dst, const PageMask &src);

    mutable std::mutex m_mutex;
    // Serializes Present() so the UI thread can wait on m_presentFence without holding m_mutex.
    // Lock order: m_presentMutex, then m_mutex.
    std::mutex m_presentMutex;
    // While a present that may fall back to the CPU waits on its fence without m_mutex, submissions from other threads
    // wait here (recording goes on), so the fallback sees the VRAM of the present (estudo 15, ficha cpu-ee-vu1 passo 1).
    mutable bool m_presentHold = false;
    mutable std::thread::id m_presentHoldOwner{};
    mutable uint32_t m_presentHoldParked = 0u; // submissions waiting on the hold, resumed before any other
    mutable std::condition_variable_any m_presentHoldCv;
    GpuBuffer m_fallbackVram{};
    std::array<ScalePage, 512> m_fallbackPages{};
    PageMask m_fallbackDirty1x{};
    uint32_t m_fallbackSlots = 0u;
    // The color images' rects whose planes were behind at the hold (presents read them from the images, passo 4):
    // the fallback stores them before it copies the pool.
    std::vector<gshw::Sync> m_fallbackSyncs;
    ps2vk::Dispatch m_vk{};
    ps2vk::VkInstance m_instance = nullptr;
    ps2vk::VkPhysicalDevice m_physicalDevice = nullptr;
    ps2vk::VkDevice m_device = nullptr;
    ps2vk::VkQueue m_queue = nullptr;
    uint32_t m_queueFamily = 0;
    // PS2X_GS_STATS only: two timestamps per raster submission (GPU ms in the [gs:stats] line).
    ps2vk::VkQueryPool m_tsPool = nullptr;
    double m_tsPeriodNs = 0.0;
    uint64_t m_tsMask = 0u;
    ps2vk::VkQueryPool m_partPool = nullptr; // PS2X_GS_GPU: 3 x kPartCap timestamps (m_cur, m_spare, the present)
    mutable GpuParts m_presentParts{};
    mutable std::array<float, kElemCells> m_batchCells{}; // the open batch's subsamples by element
    GSHostGpuContext m_hostContext{};
    ps2vk::VkPhysicalDeviceMemoryProperties m_memProps{};
    std::string m_deviceName;

    ps2vk::VkDescriptorSetLayout m_descLayout3 = nullptr;
    ps2vk::VkDescriptorSetLayout m_descLayout7 = nullptr;
    ps2vk::VkDescriptorPool m_descPool = nullptr;
    ps2vk::VkDescriptorSet m_presentDescSet = nullptr;

    ps2vk::VkPipelineLayout m_uploadLayout = nullptr;
    ps2vk::VkPipeline m_uploadPipeline = nullptr;
    ps2vk::VkPipelineLayout m_tileLayout = nullptr;
    ps2vk::VkPipeline m_tilePipeline = nullptr;
    ps2vk::VkPipelineLayout m_presentLayout = nullptr;
    ps2vk::VkPipeline m_presentPipeline = nullptr;

    ps2vk::VkCommandPool m_cmdPool = nullptr;
    // m_cur is always free for recording; m_spare is the previous submission, in flight while m_gpuInFlight.
    mutable FrameSlot m_cur{};
    mutable FrameSlot m_spare{};
    mutable bool m_gpuInFlight = false;
    ps2vk::VkCommandBuffer m_presentCmdBuf = nullptr;
    ps2vk::VkFence m_presentFence = nullptr;

    GpuBuffer m_vramGpu{};
    GpuBuffer m_clutGpu{};
    GpuBuffer m_presentOut{};
    GpuBuffer m_vramReadback{};

    uint8_t *m_vram = nullptr;
    uint32_t m_vramSize = 0;
    mutable bool m_gpuVramDirtyForCpu = false;
    mutable uint64_t m_cpuSyncs = 0u; // whole-VRAM readbacks for CPU work
    mutable bool m_cpuVramDirtyForGpu = false;
    mutable GSCpuBackend m_cpuFallback;

    std::array<uint32_t, 2> m_clutCbp{};
    GSTransferCommand m_transfer{};
    GSTransferSnapshot m_transferState{};
    mutable bool m_activeTransferContiguous = false;
    mutable uint32_t m_activeTransferStagingOff = 0;
    mutable uint32_t m_activeTransferStagingBytes = 0;

    mutable std::vector<PendingCmd> m_cmds;
    mutable std::vector<BinnedDraw> m_batchDraws;
    mutable std::vector<DeferredUpload> m_deferredUploads;
    mutable std::vector<uint32_t> m_tileCounts;
    mutable std::vector<uint32_t> m_tileCursor;
    mutable uint32_t m_stagingOffset = 0;
    mutable uint32_t m_spriteCount = 0;
    mutable uint32_t m_triangleCount = 0;
    mutable uint32_t m_tileHeaderCount = 0;
    mutable uint32_t m_tileIndexCount = 0;

    // Exact GPU-level and batch-level page hazard tracking (RAW + WAR + WAW).
    mutable PageMask m_gpuWritePages{};
    mutable PageMask m_cmdWritePages{}; // pages the batches in m_cmds write (cleared on submission, not on a barrier)
    mutable PageMask m_gpuReadPages{};
    mutable bool m_gpuClutDirty = false;

    mutable PageMask m_batchWritePages{};
    mutable PageMask m_batchReadPages{};
    mutable PageMask m_batchZReadPages{}; // the read pages of a Z the batch tests and does not write
    // The write pages of the open batch's draws since its last split (ficha gpu-modo-c 3b): a texture there waits for
    // their 1x pass; m_batchWritePages keeps the split draws' pages too, the target the batch still draws.
    mutable PageMask m_batchOwnWritePages{};
    mutable PageMask m_batchPlanePages{}; // pages whose planes the subsample pass reads or writes (frame, Z tested or written)
    mutable uint32_t m_batchFrameKey = 0xFFFFFFFFu;
    mutable bool m_batchReadsClut = false;
    mutable uint32_t m_batchEstimatedIndices = 0;

    // Etapa C2: scaled planes. Page p's plane is pool[(slot * S*S + sample) * 2048 + word] (S*S copies of the
    // page's words); the GPU page table maps page -> slot or 0xFFFFFFFF (stale: Present reads the 1x page).
    uint32_t m_maxImageDim2D = 4096u;
    uint64_t m_maxStorageBufferRange = 1ull << 27u;
    std::atomic<uint32_t> m_scale{1u};
    ps2vk::VkDescriptorSetLayout m_descLayout9 = nullptr;
    ps2vk::VkDescriptorSetLayout m_descLayout6 = nullptr;
    ps2vk::VkDescriptorPool m_scaleDescPool = nullptr;
    ps2vk::VkDescriptorSet m_presentScaledDescSet = nullptr;
    ps2vk::VkPipelineLayout m_tileScaledLayout = nullptr;
    ps2vk::VkPipeline m_tileScaledPipeline = nullptr;
    ps2vk::VkPipelineLayout m_tileSampleLayout = nullptr; // mode B: one subsample per workgroup row
    ps2vk::VkPipeline m_tileSamplePipeline = nullptr;
    bool m_sampleMode = false; // mode B at S > 1 (guarded by m_mutex)
    bool m_keepRecords = false;
    std::vector<uint8_t> m_keptRecords;
    ps2vk::VkPipelineLayout m_presentScaledLayout = nullptr;
    ps2vk::VkPipeline m_presentScaledPipeline = nullptr;
    // Ficha gpu-modo-c passo 4: the scaled present that reads the C hybrid's color images (sets 1-2: the raster's
    // gs_hw_store sets), for the pages a circuit's image holds; built with the raster, dropped with it.
    ps2vk::VkPipelineLayout m_presentImageLayout = nullptr;
    ps2vk::VkPipeline m_presentImagePipeline = nullptr;
    GpuBuffer m_presentImagePages{};      // gs_present.comp imagePages: 2 x 512 page bits (host-visible)
    int m_presentImageSlot[2] = {-1, -1}; // this present: the circuits' color images (-1: the planes only)
    ps2vk::VkBuffer m_presentImagePagesSet = nullptr; // the pages buffer m_presentScaledDescSet holds
    bool m_presentImageTried = false;                 // the pipeline was attempted for this raster
    bool presentImagePipelineUnlocked();
    // Etapa J: lazy depth resolve pipelines & outputs (Regra 1: stays null/unallocated while J effects are Off).
    ps2vk::VkDescriptorPool m_depthDescPool = nullptr;
    ps2vk::VkDescriptorSet m_depthResolve1xSet = nullptr;
    ps2vk::VkDescriptorSet m_depthResolveScaledSet = nullptr;
    ps2vk::VkPipelineLayout m_depthResolve1xLayout = nullptr;
    ps2vk::VkPipeline m_depthResolve1xPipeline = nullptr;
    ps2vk::VkPipelineLayout m_depthResolveScaledLayout = nullptr;
    ps2vk::VkPipeline m_depthResolveScaledPipeline = nullptr;
    ps2vk::VkPipelineLayout m_depthResolveImageLayout = nullptr;
    ps2vk::VkPipeline m_depthResolveImagePipeline = nullptr;
    bool m_depthImageTried = false;
    GpuBuffer m_presentDepth{};
    GpuBuffer m_depthImagePages{};
    ps2vk::VkBuffer m_depthBound1xBuf = nullptr;
    ps2vk::VkBuffer m_depthBoundScaledBuf = nullptr;
    ps2vk::VkBuffer m_depthBoundPagesBuf = nullptr;
    uint32_t m_depthScaledSetGen = 0xFFFFFFFFu;
    static constexpr uint32_t kMaxZSnapSlots = 6u;
    struct DepthSnapSlot
    {
        GpuBuffer buf{};
        GpuBuffer pages{};
        ps2vk::VkDescriptorSet set1x = nullptr;
        ps2vk::VkDescriptorSet setScaled = nullptr;
        ps2vk::VkBuffer bound1xBuf = nullptr;
        ps2vk::VkBuffer boundScaledBuf = nullptr;
        ps2vk::VkBuffer boundPagesBuf = nullptr;
        uint32_t scaledGen = 0xFFFFFFFFu;
        uint32_t fbpBlock = UINT32_MAX;
        uint32_t zbp = 0u;
        uint32_t fbw = 10u;
        uint32_t zpsm = GS_PSM_Z24;
        uint32_t width = 0u;
        uint32_t height = 0u;
        uint32_t scale = 1u;
        bool isReverseZ = true;
        bool valid = false;
        bool pendingSubmit = false;
        uint64_t seq = 0u;
        uint64_t lastSubmitSerial = 0u;
    };
    struct DepthSnapCmd
    {
        uint32_t slotIdx = 0u;
        DepthResolvePush push{};
        int zslot = -1;
    };
    struct ZBufferOwner
    {
        uint32_t fbpBlock = UINT32_MAX;
        uint32_t zbp = 0u;
        uint32_t fbw = 10u;
        uint32_t zpsm = GS_PSM_Z24;
        bool sawZTest = false;
        bool snapped = false;
    };
    mutable std::array<DepthSnapSlot, kMaxZSnapSlots> m_zSnapSlots{};
    mutable std::vector<DepthSnapCmd> m_zSnapCmds;
    mutable std::unordered_map<uint32_t, ZBufferOwner> m_zOwners;
    mutable uint32_t m_lastZOwnerKey = UINT32_MAX;
    mutable ZBufferOwner *m_lastZOwnerPtr = nullptr;
    mutable uint64_t m_zSnapSeq = 0u;
    mutable std::atomic<uint64_t> m_presentSnapBufBits{0u};
    mutable uint32_t m_lastPresentW = 640u;
    mutable uint32_t m_lastPresentH = 224u;
    mutable uint32_t m_lastPresentOx = 0u;
    mutable uint32_t m_lastPresentOy = 0u;
    mutable uint32_t m_lastPresentField = 0u;
    mutable uint32_t m_lastPresentParity = 0u;
    ps2vk::VkPipelineLayout m_expandLayout = nullptr;
    ps2vk::VkPipeline m_expandPipeline = nullptr;
    GpuBuffer m_scaleTable{};
    mutable GpuBuffer m_scalePool{};
    GpuBuffer m_presentScaled{};
    GpuBuffer m_presentScaledReadback{};
    GpuBuffer m_scaleCpuCopy{}; // mode B CPU fallback present: the pool read back (dropped with the planes)
    uint32_t m_presentScaledSetGen = 0xFFFFFFFFu;
    // Buffers replaced while still referenced by recorded or in-flight work; freed once that work is done.
    mutable std::vector<GpuBuffer> m_scaleGarbage;
    mutable uint64_t m_submitSerial = 0u;
    mutable uint64_t m_scaleGarbageSerial = 0u;
    std::vector<GpuBuffer> m_presentGarbage;
    std::vector<GpuBuffer> m_presentGarbagePrev;
    mutable gshw::PresentImage m_presentImgs[2]{};
    mutable uint32_t m_presentImgIdx = 0u;
    mutable std::vector<gshw::PresentImage> m_presentImgGarbage;
    mutable std::vector<gshw::PresentImage> m_presentImgGarbagePrev;
    mutable std::array<ScalePage, 512> m_scalePages{};
    mutable PageMask m_batchScaleExpand{};
    struct BatchBlockBox
    {
        bool valid = false;   // has unstamped rect [x0..x1, y0..y1]
        bool stamped = false; // [sx0..sx1, sy0..sy1] is already stamped into m_batchWriteBlocks for (psm, bp, bw)
        uint32_t psm = 0u, bp = 0u, bw = 1u;
        int32_t x0 = 0, y0 = 0, x1 = -1, y1 = -1;
        int32_t sx0 = 0, sy0 = 0, sx1 = -1, sy1 = -1;
    };
    struct BlockFootprintEntry
    {
        bool valid = false;
        uint32_t psm = 0u, bp = 0u, bw = 0u;
        int32_t x0 = 0, y0 = 0, x1 = -1, y1 = -1;
        PageMask pageMask{};
        std::vector<std::pair<uint16_t, uint32_t>> pageBlocks;
    };
    static constexpr size_t kBlockFootprintCacheSize = 256u;
    void addBatchBoxUnlocked(BatchBlockBox &box, uint32_t psm, uint32_t bp, uint32_t bw,
                             int32_t x0, int32_t y0, int32_t x1, int32_t y1) const;
    void flushBatchBoxesUnlocked() const;
    void clearBatchBoxesUnlocked() const;
    bool m_pass1xAbove1x = Pass1xAbove1x();
    mutable PageMask m_dirty1x{};                // ficha imagem-autoridade: see reduceUnlocked
    mutable BlockMask m_dirty1xBlocks{};         // fine 256B block mask synced with m_dirty1x
    mutable BatchBlockBox m_batchFbBox{};
    mutable BatchBlockBox m_batchZBox{};
    mutable BlockMask m_batchWriteBlocks{};
    mutable bool m_batchWriteBlocksUsed = false;
    mutable std::array<BlockFootprintEntry, kBlockFootprintCacheSize> m_blockFootprintCache{};
    mutable std::vector<uint32_t> m_reduceCopies; // Reduce commands' (page | slot << 16), cleared on submission
    mutable uint32_t m_scaleSlotsUsed = 0u;
    mutable uint32_t m_scalePoolSlots = 0u;
    mutable uint32_t m_scaleMaxSlots = 0u;
    mutable uint32_t m_scaleGen = 0u;
    mutable uint32_t m_scaleLoggedSlots = 0u;
    mutable bool m_scalePoolCapped = false;
    mutable bool m_scaleFillAllPending = false; // next whole-VRAM copy also fills the page table with stale

    // Ficha gs-hibrido-b, decision C hybrid: batches whose draws are all eligible (gs_hw_key.h) on one target run on
    // the GPU raster in place of the subsample pass; the 1x pass and the planes stay as in mode B.
    bool m_hwCapable = false;                 // dualSrcBlend and a graphics queue
    bool m_anisotropyCapable = false;
    bool m_bcCapable = false;
    bool m_extDynState1 = false;
    bool m_extDynState3 = false;
    GSTexFilter m_texFilter = GSTexFilter::Ps2;
    uint32_t m_texAnisotropy = 1u;
    bool m_hdEnabled = false;
    std::string m_hdPackDir;
    std::string m_hdGameId;
    mutable std::unique_ptr<ps2gs::GsHdTextureManager> m_hdMgr;
    mutable std::vector<uint8_t> m_hdShadowVram;
    mutable std::array<uint8_t, 1024> m_hdShadowClut{};
    struct HdUploadRect
    {
        uint16_t dsax = 0u, dsay = 0u, w = 0u, h = 0u;
        uint16_t firstPage = 0u, lastPage = 0u;
        uint16_t bw = 1u;
        uint8_t psm = 0u;
        std::vector<std::pair<uint16_t, uint32_t>> pageBlocks;
    };
    mutable std::unordered_map<uint32_t, std::vector<HdUploadRect>> m_hdUploadRects;
    struct HdReadbackRec
    {
        uint32_t sbp = 0u, sbw = 1u, rrw = 0u, rrh = 0u;
        uint8_t spsm = 0u;
    };
    struct HdPatchBase
    {
        uint64_t canonicalKey = 0u, clutHash = 0u;
        uint32_t tbw = 1u, origW = 0u, origH = 0u, accumChanged = 0u;
        uint16_t firstPage = 0u, lastPage = 0u;
        uint8_t psm = 0u, cpsm = 0u, csm = 0u, csa = 0u;
        std::vector<std::pair<uint16_t, uint32_t>> pageBlocks;
    };
    mutable std::array<HdReadbackRec, 8> m_hdReadbacks{};
    mutable uint32_t m_hdReadbackCount = 0u, m_hdReadbackNext = 0u;
    mutable std::unordered_map<uint32_t, HdPatchBase> m_hdLastMatchedByTbp;
    mutable std::unordered_map<uint32_t, HdPatchBase> m_hdRmwFallback;
    mutable bool m_hdTransferRmwActive = false;
    mutable uint32_t m_hdTransferRmwChangedPx = 0u, m_hdTransferRmwTotalPx = 0u;
    mutable HdPatchBase m_hdTransferRmwBase{};
    mutable PageMask m_hdGpuWrittenPages{};
    mutable BlockMask m_hdGpuWrittenBlocks{};
    mutable uint32_t m_hdGpuWrittenClutMask = 0u;
    struct HdKeyCacheKey
    {
        uint32_t tbp0 = 0u, tbw = 0u;
        uint16_t srcX = 0u, srcY = 0u, origW = 0u, origH = 0u;
        uint8_t psm = 0u, cpsm = 0u, csm = 0u, csa = 0u;
        uint64_t clutHash = 0u;
        bool operator==(const HdKeyCacheKey &) const = default;
    };
    struct HdKeyCacheKeyHash
    {
        size_t operator()(const HdKeyCacheKey &k) const noexcept;
    };
    struct HdKeyCacheEntry
    {
        uint64_t canonicalKey = 0u;
        uint64_t vramGen = 0u;
        uint16_t firstPage = 0u, lastPage = 0u;
        bool inPack = false;
    };
    mutable uint64_t m_hdShadowVramGen = 1u;
    mutable std::array<uint64_t, 512> m_hdShadowPageGen{};
    struct HdMirrorUploadMemo
    {
        uint64_t descKey = 0u;
        uint64_t dataHash = 0u;
        uint64_t shadowGen = 0u;
        uint16_t firstPage = 0u;
        uint16_t lastPage = 0u;
    };
    mutable std::array<HdMirrorUploadMemo, 16> m_hdMirrorUploadMemo{};
    mutable uint32_t m_hdMirrorUploadMemoNext = 0u;
    mutable std::array<uint64_t, 32> m_hdShadowClutGroupHash{};
    mutable std::array<uint64_t, 32> m_hdShadowClutGroupSrcSig{};
    mutable std::array<uint8_t, 32> m_hdShadowClut16Flags{};   // per 16-entry CT16 group: bit0=aBit1, bit1=aBit0&rgb!=0, bit2=u16==0
    mutable std::array<uint8_t, 16> m_hdShadowClut32MinA{};    // per 16-entry CT32 group: min raw 8-bit alpha
    mutable std::array<uint8_t, 16> m_hdShadowClut32MaxA{};    // per 16-entry CT32 group: max raw 8-bit alpha
    mutable std::array<uint8_t, 16> m_hdShadowClut24HasZero{}; // per 16-entry CT24 group: non-zero if any entry has rgb==0
    mutable std::unordered_map<HdKeyCacheKey, HdKeyCacheEntry, HdKeyCacheKeyHash> m_hdKeyCache;
    mutable uint32_t m_hdTouchedBc7Mask = 0u;
    mutable uint32_t m_hdTouchedRgbaMask = 0u;
    mutable std::vector<uint8_t> m_hdScratchRgba;
    mutable uint32_t m_hdStageParity = 0u;
    std::unique_ptr<gshw::Raster> m_hwRaster; // set while GSScaleMode::Hardware is on
    mutable int m_batchHw = -1;               // open batch: -1 no draws, 0 compute, 1 raster
    mutable gshw::Batch m_hwOpen{};
    // Ficha gpu-modo-c 3b: m_hwSplit, the open raster batch has draws split off (their 1x pass and decodes queued, their
    // runs still in m_hwOpen); m_hwSplitting, closeTileBatchUnlocked is splitting the batch, not closing it.
    mutable bool m_hwSplit = false;
    mutable bool m_hwSplitting = false;
    struct HwShelf
    {
        int32_t x = 0, y = 0, h = 0; // y from the half's top
    };
    // The atlas's shelf allocators: [0] the cache's top half, kept across batches; [1] the bottom half, the open
    // batch's scratch for staging textures (never cached, so they do not spread over the cache's texels).
    mutable std::array<HwShelf, 2> m_hwShelf{};
    struct HwTexSeenVal
    {
        uint32_t slot = 0u;
        uint64_t canonicalKey = 0u;
        uint16_t alphaBounds = 0xFF00u; // low byte: minPs2Alpha, high byte: maxPs2Alpha
        uint8_t hdLayerTag = 0u;        // bit 7 valid, bit 6 isBc7, bit 5 hasLinearAlphaBleed, bits 0..3 layer
    };
    mutable std::map<std::array<uint32_t, 8>, HwTexSeenVal> m_hwTexSeen; // open batch: texture fields -> resolved slot/bounds
    mutable bool m_hwTexLastValid = false;
    mutable std::array<uint32_t, 8> m_hwTexLastKey{};
    mutable HwTexSeenVal m_hwTexLastVal{};
    mutable uint64_t m_hwTexLastUploadGen = 0u;
    mutable uint32_t m_hwTexLastOrigW = 0u;
    mutable uint32_t m_hwTexLastOrigH = 0u;
    mutable uint32_t m_hwTexLastSubX = 0u;
    mutable uint32_t m_hwTexLastSubY = 0u;
    mutable uint32_t m_hwTexLastSubPacked = 0u;
    mutable bool m_hwTexLastAllowNonHdSub = false;
    mutable bool m_hwTexLastUploadNone = false;
    mutable bool m_hwTexLastUploadSingle = false;
    mutable bool m_hwTexLastIsPs2 = false;
    mutable bool m_hwTexLastHdActive = false;
    mutable uint64_t m_hdUploadRectsGen = 0u;
    void hdClearUploadRectsUnlocked() const
    {
        if (!m_hdUploadRects.empty())
        {
            m_hdUploadRects.clear();
            ++m_hdUploadRectsGen;
        }
    }
    // Texture cache (ficha gs-hibrido-c passo 3): a decoded texture stays in the atlas across batches and submissions
    // while no page it reads is written after its decode. Key: the decode fields without the staging words, plus the
    // CLUT groups it reads. m_hwTexNew: the open batch's entries, gone with it when it closes empty.
    struct HwTex
    {
        uint32_t slot, first, last, stamp; // atlas origin (or bit 31 = HD), pages read, m_hwGenTick at decode
        int32_t hdId = -1;                 // -1 none, 0 pending async decode, >0 resident hdId
        uint64_t canonicalKey = 0u;
        uint8_t hdLayerTag = 0u;           // bit 7: valid, bit 6: isBc7, bit 5: hasLinearAlphaBleed, bits 3..0: layer
        uint16_t decW = 0u;                // allocated atlas slot width (for safe in-place reuse)
        uint16_t decH = 0u;                // allocated atlas slot height (for safe in-place reuse)
        uint16_t alphaBounds = 0xFF00u;    // low byte: minPs2Alpha, high byte: maxPs2Alpha
        uint64_t lastBatchId = 0u;         // open batch id that last referenced this atlas slot
    };
    mutable uint64_t m_hwBatchId = 0u;
    struct DeferredClutCmd
    {
        PendingCmd cmd{};
        uint32_t writtenMask = 0u;
        uint32_t firstPage = 0u, lastPage = 0u;
    };
    void flushDeferredClutsUnlocked(bool splitOpenHwBatch) const;
    mutable std::vector<DeferredClutCmd> m_deferredClutCmds;
    mutable PageMask m_deferredClutReadPages{};
    using HwTexKey = std::array<uint32_t, 8>;
    mutable std::map<HwTexKey, HwTex> m_hwTexCache;
    mutable std::vector<HwTexKey> m_hwTexNew;
    mutable std::array<uint32_t, 512> m_hwPageGen{}; // per page: m_hwGenTick of its last write
    mutable std::array<uint8_t, 512> m_hwPageWhy{};  // per page: its last writer (stats: 0 upload, 1 batch, 2 copy)
    mutable uint32_t m_hwGenTick = 0u;
    mutable std::array<uint64_t, 32> m_hwClutSig{}; // per 16 CLUT u16 entries: what last wrote them
    mutable uint64_t m_hwClutResets = 0u;
    mutable std::vector<gshw::Batch> m_hwBatches;
    mutable std::vector<gshw::Run> m_hwRuns;
    mutable std::vector<gshw::Decode> m_hwDecodes;
    mutable std::vector<gshw::Sync> m_hwSyncs; // this submission's loads and stores
    mutable std::vector<gshw::CopyRect> m_hwCopyRects; // this submission's direct color-target copies
    struct HwGroupEntry
    {
        HwShape shape;
        int32_t minX, minY, maxX, maxY;
    };
    mutable std::vector<HwGroupEntry> m_hwGroup; // the last run's draws when its key takes two passes (none overlap)
    mutable std::array<HwTarget, gshw::kTargets + gshw::kZTargets> m_hwTargets{}; // color images, then depth images
    mutable uint64_t m_hwUse = 0u;
    mutable uint32_t m_hwEntryCount = 0u;
    mutable uint64_t m_hwBatchesTotal = 0u, m_hwDrawsTotal = 0u, m_hwTexHitsTotal = 0u;

    // Etapa E: 3-signal DrawTag classification & separated UI plane state.
    std::atomic<GSSeparateUiMode> m_separateUiMode{GSSeparateUiMode::Auto};
    std::atomic<bool (*)()> m_separateUiChecker{nullptr};
    std::atomic<bool (*)()> m_movieActiveChecker{nullptr};
    bool m_uiFallbackHeuristic = true;
    std::unordered_map<uint64_t, GSDrawTag> m_drawTagHashes;
    mutable std::map<HwTexKey, std::pair<uint32_t, uint64_t>> m_drawTagHashCache;
    mutable PageMask m_drawTagGpuWrittenPages{};
    mutable std::unique_ptr<gshw::Raster> m_uiRaster;
    GpuBuffer m_presentUi{};
    struct UiTarget
    {
        bool used = false;
        uint32_t fbp = 0u;
        bool hasDraws = false;
        bool sceneHasDraws = false;
        bool hadScene = false;
        bool needsClear = true;
        bool presented = false;
        bool valid = false;
        uint8_t uiOnlyPresents = 0u;
        uint32_t stamp = 0u;
    };
    mutable std::array<UiTarget, gshw::kUiTargets> m_uiTargets{};
    mutable std::array<uint32_t, 4> m_displayFbpBlocks{};
    mutable uint32_t m_displayFbpCount = 0u;
    mutable std::array<uint32_t, 8> m_sceneSeenFbpBlocks{};
    mutable uint32_t m_sceneSeenFbpCount = 0u;
    mutable uint32_t m_lastUiFbpBlock = UINT32_MAX;
    mutable int m_activeUiTarget = -1;
    mutable uint32_t m_uiLruTick = 0u;
    mutable bool m_sceneFrameHasDraws = false;
    mutable bool m_lastUiValid = false;
    mutable bool m_uiPendingSubmit = false;
    mutable uint32_t m_frameDrawTagMask = 0u;
    mutable uint32_t m_lastDrawTagMask = 0u;
    struct FbpSceneState
    {
        struct ZCandidate
        {
            uint32_t zbp = 0u;
            uint32_t fbw = 10u;
            uint32_t zpsm = GS_PSM_Z24;
            uint64_t areaWeight = 0u;
            bool sawZTest = false;
        };
        std::array<ZCandidate, 4> zCands{};
        uint32_t zCandCount = 0u;
        SceneZTarget committedZ{};
        bool hasNonUiDraw = false;
        uint64_t fogZWeight = 0u;
        uint64_t fogZr = 0u, fogZg = 0u, fogZb = 0u;
        uint64_t fogNzWeight = 0u;
        uint64_t fogNzr = 0u, fogNzg = 0u, fogNzb = 0u;
        SceneFogState committedFog{};
    };
    mutable std::unordered_map<uint32_t, FbpSceneState> m_fbpSceneState;
    mutable uint32_t m_lastFbpStateKey = UINT32_MAX;
    mutable FbpSceneState *m_lastFbpStatePtr = nullptr;
    int findCleanHwDepthSlotUnlocked(uint32_t zbp, uint32_t fbw, uint32_t zpsm,
                                     uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1,
                                     const PageMask &zPages, PageMask &outFromImage) const;
    bool bindDepthResolveBuffersUnlocked(ps2vk::VkDescriptorSet &ioSet1x, ps2vk::VkDescriptorSet &ioSetScaled,
                                         ps2vk::VkBuffer &ioBound1x, ps2vk::VkBuffer &ioBoundScaled,
                                         ps2vk::VkBuffer &ioBoundPages, uint32_t &ioScaledGen,
                                         const GpuBuffer &dstBuf, GpuBuffer &ioPagesBuf,
                                         const PageMask &fromImage, uint32_t scale);
    void dispatchDepthResolveCmdUnlocked(ps2vk::VkCommandBuffer cb, const DepthResolvePush &dp, int zslot,
                                         ps2vk::VkBuffer dstBuf, ps2vk::VkDescriptorSet set1x,
                                         ps2vk::VkDescriptorSet setScaled, int partSlot,
                                         bool preBarrier, ps2vk::VkPipeline &ioBoundPipe) const;
    void queueDepthSnapshotUnlocked(const ZBufferOwner &prev);
    const DepthSnapSlot *findValidDepthSnapUnlocked(uint32_t fbpBlock, uint32_t zbp, uint32_t width,
                                                    uint32_t height, uint32_t scale) const;
    void invalidateDepthSnapsUnlocked(bool destroyBufs);
    void recordSceneDepthAndFogDrawUnlocked(const GSPrimitiveBatch &batch, uint32_t fbpBlock, uint64_t area);
    SceneZTarget resolveFbpZTargetBlockUnlocked(uint32_t fbpBlock, bool commit) const;
    SceneFogState resolveFbpFogBlockUnlocked(uint32_t fbpBlock, bool commit) const;
    mutable SceneZTarget m_sceneZTarget{};
    mutable bool m_frameHasWidescreen2d = false;
    mutable std::vector<uint64_t> m_frameBgPs2tKeys;
    std::atomic<uint64_t> m_prevFrameBgSetKey{0u};

public:
    SceneZTarget LastSceneZTargetForTests() const
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        return m_sceneZTarget;
    }

    // Etapa I.2: Smooth Motion redraw draw-list & VRAM/CLUT snapshot.
    static constexpr uint32_t kRedrawBufCount = 4u;
    static constexpr uint32_t kRedrawClutRingSlots = 2048u;
    static constexpr uint32_t kRedrawMaxSnapCluts = 512u;
    GpuBuffer m_redrawVram[kRedrawBufCount]{};
    GpuBuffer m_redrawClut[kRedrawBufCount]{};
    GpuBuffer m_redrawClutRing{};
    mutable uint64_t m_redrawClutRingNext = 0u;
    mutable uint64_t m_redrawClutCurrentId = 0u;
    mutable bool m_redrawClutDirty = true;
    mutable std::shared_ptr<std::atomic<uint32_t>> m_redrawSlotLeases[kRedrawBufCount]{};
    mutable uint32_t m_redrawBufIdx = 0u;
    mutable std::vector<GSRedrawDraw> m_redrawDraws;
    mutable uint64_t m_redrawSeq = 0u;
    mutable uint32_t m_redrawEpoch = 0u;
    mutable bool m_redrawUnsupported = false;
    mutable bool m_redrawOverflow = false;
    mutable uint64_t m_redrawLastHdKey = 0u;
    mutable uint32_t m_redrawLastHdOrigW = 0u;
    mutable uint32_t m_redrawLastHdOrigH = 0u;
    mutable BlockMask m_redrawGpuWrittenBlocks{};
    mutable std::vector<uint32_t> m_redrawBlockGen;
    mutable std::array<uint32_t, 32> m_redrawClutGen{};
    void redrawNoteTransferWriteUnlocked(uint8_t dpsm, uint32_t dbp, uint32_t dbw,
                                         uint32_t dsax, uint32_t dsay, uint32_t rrw, uint32_t rrh,
                                         uint32_t startPixel, uint32_t pixelCount,
                                         bool markGpuWritten) const;
    void redrawNoteClutWriteUnlocked(uint32_t groupMask) const;
    uint64_t scanRedrawClutGenUnlocked(uint32_t texMeta) const;
    void scanRedrawTexBlocksUnlocked(const GSRedrawDraw &rd, uint32_t &outGen, bool &outGpuWritten) const;
    void redrawNoteGpuBatchUnlocked(const PageMask &pages, const BlockMask *blocks) const;
    void captureRedrawTexStateUnlocked(GSRedrawDraw &rd) const;
    void pushRedrawDrawUnlocked(GSRedrawDraw rd) const;
    void redrawRefreshDrawHazardsUnlocked(GSRedrawSnapshot &snap) const;
    std::shared_ptr<GSRedrawSnapshot> consumeRedrawSnapUnlocked(
        uint32_t displayFbp, uint32_t sourceFbp, uint32_t fbw, uint32_t width, uint32_t height,
        uint32_t psm, uint32_t originX, uint32_t originY, uint32_t scale,
        const std::vector<uint32_t> &candBlocks, std::vector<GSRedrawDraw> *heldCandOut,
        uint32_t &outRedrawEpoch, bool attachGpuBuffers,
        const std::vector<uint64_t> *snapClutIds = nullptr) const;

    // Etapa N: Additive scene light bounding boxes (1x GS coordinates) collected for HDR highlight boost.
    struct PendingHdrLight
    {
        uint32_t fbpBlock = 0u;
        int32_t x0 = 0;
        int32_t y0 = 0;
        int32_t x1 = 0;
        int32_t y1 = 0;
    };
    mutable std::vector<PendingHdrLight> m_hdrLights;
    void noteHdrDrawUnlocked(const GSPrimitiveBatch &batch, uint32_t fbpBlock,
                             int32_t x0, int32_t y0, int32_t x1, int32_t y1) const;
    std::vector<GSHdrLightBox> collectHdrLightsUnlocked(uint32_t srcBlock, uint32_t dispBlock,
                                                        int32_t originX, int32_t originY,
                                                        uint32_t width, uint32_t height) const;
};
