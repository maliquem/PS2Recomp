#pragma once

#include "runtime/gs/gs_backend.h"
#include "runtime/gs/gs_cpu_backend.h"
#include "runtime/gs/gs_vulkan_loader.h"
#include "runtime/gs/gs_vulkan_hw.h"

#include <array>
#include <bitset>
#include <atomic>
#include <condition_variable>
#include <map>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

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
    // Scaled planes in use (pages with a slot) and the pool's size; for measurements and tests.
    uint32_t ScaledPagesForTests() const;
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
    // Ficha gs-hibrido-b passo 5: the 1x pass of mode B / C at S > 1 waits until something reads its blocks
    // (PS2X_GS_LAZY1X, default 0 = runs with each batch: lazy measured slower at every level, 2026-11-29). Dropped: queued draws whose blocks were all redrawn.
    void SetLazy1xForTests(int level) { m_lazyLevel = level; }
    uint64_t Lazy1xDroppedForTests() const { return m_lazyDropped; }
    uint64_t RasterDrawsForTests() const { return m_hwDrawsTotal; }
    uint64_t RasterTextureHitsForTests() const { return m_hwTexHitsTotal; } // atlas reuses across batches
    struct HwShape // a draw's outline in 1/16 px: a triangle, or a sprite's rect (n = 4)
    {
        int32_t x[4], y[4];
        int n;
    };
    // Two outlines share an inner point (touching does not count): a two-pass raster run splits there.
    static bool hwShapesOverlap(const HwShape &a, const HwShape &b);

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

    struct GpuSpriteDraw
    {
        int32_t drawX0, drawY0, drawW, drawH;
        int32_t unclippedX0, unclippedY0, uBaseFixed, uStepFixed;
        float v0f, v1f, invH;
        uint32_t zVal;
        uint32_t rgba;
        uint32_t fogAndColor;
        uint32_t frameInfo;
        uint32_t fbmsk;
        uint32_t depthInfo;
        uint32_t testLo;
        uint32_t alphaLo;
        uint32_t alphaFix;
        uint32_t tbp0;
        uint32_t texMeta;
        uint32_t texDim;
        uint32_t clampLo;
        uint32_t clampHi;
        uint32_t texaPacked;
        uint32_t stagingTexOff;
        uint32_t stagingTexRect;
    };

    struct alignas(16) GpuTriangleDraw
    {
        int32_t bounds[4];
        int32_t vx[4];
        int32_t vy[4];
        float s[4];
        float t[4];
        float q[4];
        float uv01[4];
        float uv2_pad[4];
        double z0, z1, z2, invArea;
        uint32_t rgba[4];
        uint32_t fogColor;
        uint32_t frameInfo;
        uint32_t fbmsk;
        uint32_t depthInfo;
        uint32_t testLo;
        uint32_t alphaLo;
        uint32_t alphaFix;
        uint32_t tbp0;
        uint32_t texMeta;
        uint32_t texDim;
        uint32_t clampLo;
        uint32_t clampHi;
        uint32_t texaPacked;
        uint32_t pad0, pad1, pad2;
        double invAreaSample; // mode B: invArea / S^2 for subsamples k > 0 (edge values grow by S^2)
    };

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

    enum class CmdKind : uint8_t
    {
        Upload,
        TileBatch,
        ScaleFill,   // marks scaled pages [firstTile, firstTile + tileCount) stale in the page table
        ScaleExpand, // rebuilds page firstTile's scaled plane (slot tileCount) from the 1x page
        HwStore,     // GSScaleMode::Hardware: m_hwSyncs[firstTile, firstTile + tileCount) of the target images into the planes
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
        uint32_t firstTile = 0;
        uint32_t tileCount = 0;
        uint32_t groupsX = 0;
        int32_t hwBatch = -1; // GSScaleMode::Hardware: index in m_hwBatches (the raster replaces the subsample pass)
        bool skip1x = false;  // tile batch whose 1x pass waits in the lazy queue
        bool only1x = false;  // replay of queued 1x draws (no subsample pass)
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
                               ps2vk::VkPipelineLayout &outLayout, ps2vk::VkPipeline &outPipeline);

    void waitForInFlightUnlocked() const;
    bool beginCmdUnlocked(ps2vk::VkCommandBuffer cmd) const;
    void submitBufferCopyUnlocked(ps2vk::VkBuffer src, ps2vk::VkBuffer dst, ps2vk::VkDeviceSize size) const;
    void submitPendingUnlocked(bool copyVramToReadback, bool waitForCompletion) const;
    bool submitPresentUnlocked(const PresentPush &presentPush, uint32_t width, uint32_t height, uint32_t scale,
                               bool also1x, bool readbackScaled) const;
    void syncGpuToCpuUnlocked() const;
    void syncCpuToGpuUnlocked();
    void readClutUnlocked(uint8_t *out) const;
    PresentationFrame presentImpl(const GSPresentationRequest &request, GSGpuFrame *gpuOut);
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
    bool presentHeldFallbackUnlocked(const GSPresentationRequest &request, GSGpuFrame *gpuOut, uint32_t scale,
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
    // Every CPU-side write to m_vram goes through this: the whole-VRAM copy to the GPU that follows also marks
    // every scaled plane stale (invariant 4).
    void markCpuVramDirtyUnlocked() const;
    void captureEventUnlocked(char tag, const void *data, uint32_t size) const; // PS2X_GS_CAPTURE
    bool pushScaleExpandsUnlocked() const;
    bool ensureHostBuffer(GpuBuffer &buf, ps2vk::VkDeviceSize bytes, ps2vk::VkFlags usage, bool hostVisible);
    bool ensurePresentOutUnlocked(size_t bytes);

    void flushPartialContiguousTransferUnlocked() const;
    void closeTileBatchUnlocked() const;
    // Counting sort of draws into 16x16 tiles: headers and indices appended to m_cur; returns the tile count.
    uint32_t binTilesUnlocked(const std::vector<BinnedDraw> &draws, uint32_t &firstTile, uint64_t *batchMax) const;

    // Ficha gs-hibrido-b passo 5 (1x only when read). A lazy batch's draws wait here (bytes, tiles, blocks they write
    // and read) until a reader of those blocks: texture, CLUT load, transfer, expand, present at 1x, readback, scale
    // change. The flush replays the queue in order without the draws whose blocks are all redrawn later.
    struct LazyRec
    {
        union Rec
        {
            GpuSpriteDraw s;
            GpuTriangleDraw t;
        } d;
        bool tri = false, colorW = false, colorCover = false, colorR = false, zW = false, zCover = false, zR = false;
        bool usesVramTex = false, readsClut = false, staging = false;
        uint16_t tx0 = 0, ty0 = 0, tx1 = 0, ty1 = 0;
        uint16_t fb0 = 0, fb1 = 0, z0 = 0, z1 = 0, tex0 = 0, tex1 = 0; // page ranges
        uint32_t frameKey = 0, clutVer = 0;
        // Blocks in the owning block list: color [c, c + cAny) then the whole ones [.., + cFull); Z the same.
        uint32_t c = 0, cAny = 0, cFull = 0, z = 0, zAny = 0, zFull = 0;
        uint32_t tiles = 0;
    };
    bool lazyActiveUnlocked() const;
    // r: bytes, tiles, page ranges and texture fields set; adds the write/read flags and blocks of 1x rect [x0, x1] x
    // [y0, y1] and queues it in the open batch's list (a draw that writes nothing is left out).
    void lazyNoteDrawUnlocked(LazyRec &r, const GSDrawState &st, int x0, int y0, int x1, int y1) const;
    void lazyFlushUnlocked(int cause) const;
    void partBeginUnlocked(ps2vk::VkCommandBuffer cb, GpuParts &p) const;
    void partSwitchUnlocked(ps2vk::VkCommandBuffer cb, GpuParts &p, int cat, int32_t cell = -1) const;
    void partEndUnlocked(ps2vk::VkCommandBuffer cb, GpuParts &p) const;
    void partReadUnlocked(GpuParts &p) const;
    bool lazyHitsUnlocked(uint32_t psm, uint32_t bp, uint32_t bw, int x0, int y0, int x1, int y1) const;
    void materializeDeferredUploadsUnlocked(uint32_t firstPage, uint32_t lastPage, bool all) const;
    void emitUploadCmdUnlocked(const TransferPush &tr, uint32_t groupsX, uint32_t firstPage, uint32_t lastPage) const;

    // GSScaleMode::Hardware: the open batch's class for this draw (raster or compute), closing it on a flip, a new
    // target or a full atlas. Returns the pipeline key (gs_hw_key.h + gshw bits) and sets slot, or -1 (compute).
    int hwBeginDrawUnlocked(const GSDrawState &st, uint32_t maxAlpha, int x1, int y1, uint32_t stagingTexOff,
                            uint32_t stagingTexRect, uint32_t &slot) const;
    void hwAddDrawUnlocked(uint32_t encodedIdx, int key, uint32_t slot, const GSDrawState &st, int x0, int y0, int x1,
                           int y1, const HwShape &shape) const;
    void hwDropOpenUnlocked() const;
    void hwClearSubmissionUnlocked() const;
    // Ficha gs-hibrido-c passo 1, the persistent target images: which pages each holds newer than the planes, or as
    // the planes have them, kept in the order of m_cmds (see gs_vulkan_backend.cpp, "Target images").
    struct HwTarget
    {
        bool used = false;
        uint32_t bp = 0, fbw = 0, psm = 0; // the buffer: FRAME (fbp, fpsm) of a color image, ZBUF of a depth image
        PageMask fresh{}, newer{}; // fresh: the image holds the planes' content (or newer); newer: the planes are behind
        uint64_t lastUse = 0;
    };
    void hwPagesUnlocked(const HwTarget &t, int32_t x0, int32_t y0, int32_t x1, int32_t y1, PageMask &out) const;
    uint32_t hwRectsUnlocked(int i, const PageMask &pages) const;
    // why (PS2X_GS_STATS [gs:hwsync]): store 0 compute, 1 evict color, 2 evict Z, 3 another image loads,
    // 4 submission / present / tests; planes changed 0 compute, 1 expand, 2 upload / transfer, 3 another image draws.
    bool hwStoreUnlocked(const PageMask &pages, int only, int except, int why, bool colorOnly = false) const;
    void hwPlanesChangedUnlocked(const PageMask &pages, int except, int why) const;
    int hwImageUnlocked(bool z, uint32_t bp, uint32_t fbw, uint32_t psm) const;
    void hwPrepareBatchUnlocked() const;
    bool hwFlushImagesUnlocked(const PageMask &pages, bool full) const;
    void hwResetTargetsUnlocked() const;
    void hwPagesWrittenUnlocked(const PageMask &pages, uint8_t why) const; // the texture cache's page versions
    void hwTexFlushUnlocked() const;                          // the texture cache forgets every entry
    uint64_t hwClutReadSigUnlocked(uint32_t tpsm, uint32_t cpsm, uint32_t csa) const;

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
    uint32_t m_fallbackSlots = 0u;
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
    mutable PageMask m_gpuReadPages{};
    mutable bool m_gpuClutDirty = false;

    mutable PageMask m_batchWritePages{};
    mutable PageMask m_batchReadPages{};
    mutable PageMask m_batchPlanePages{}; // pages whose planes the subsample pass reads or writes (frame, Z tested or written)
    mutable uint32_t m_batchFrameKey = 0xFFFFFFFFu;
    mutable bool m_batchReadsClut = false;
    mutable uint32_t m_batchEstimatedIndices = 0;

    int m_lazyLevel = 0; // PS2X_GS_LAZY1X: 1 queue (flush at CLUT loads and submissions), 2 + CLUT history,
                         // 3 + across submissions, 4 + drops
    mutable bool m_batchLazy = false; // the open batch's draws go to m_lazyOpen
    mutable std::vector<LazyRec> m_lazyOpen, m_lazyQ, m_lazyTmp;
    mutable std::vector<uint16_t> m_lazyOpenBlocks, m_lazyQBlocks, m_lazyFull;
    mutable std::vector<uint8_t> m_lazyNeed;
    mutable std::vector<BinnedDraw> m_lazyGroup;
    mutable std::bitset<16384> m_lazyPendW;      // blocks queued draws write
    mutable PageMask m_lazyPendPages{};          // pages queued draws write
    mutable PageMask m_lazyReadPages{};          // pages queued draws read (texture, blend, DATE, Z test)
    mutable uint32_t m_lazyOpenIdx = 0, m_lazyQIdx = 0, m_lazyQStaging = 0;
    mutable uint32_t m_lazyQClutMin = 0, m_lazyQClutMax = 0; // CLUT versions of the queue's first and last readers
    mutable bool m_lazyQClut = false;
    mutable uint32_t m_clutVer = 0; // LoadClut count; m_clutGpu keeps old versions after the live one (ring)
    mutable uint64_t m_lazyDropped = 0;

    // Etapa C2: scaled planes. Page p's plane is pool[(slot * S*S + sample) * 2048 + word] (S*S copies of the
    // page's words); the GPU page table maps page -> slot or 0xFFFFFFFF (stale: Present reads the 1x page).
    uint32_t m_maxImageDim2D = 4096u;
    uint64_t m_maxStorageBufferRange = 1ull << 27u;
    std::atomic<uint32_t> m_scale{1u};
    ps2vk::VkDescriptorSetLayout m_descLayout9 = nullptr;
    ps2vk::VkDescriptorSetLayout m_descLayout5 = nullptr;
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
    mutable std::array<ScalePage, 512> m_scalePages{};
    mutable PageMask m_batchScaleExpand{};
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
    std::unique_ptr<gshw::Raster> m_hwRaster; // set while GSScaleMode::Hardware is on
    mutable int m_batchHw = -1;               // open batch: -1 no draws, 0 compute, 1 raster
    mutable gshw::Batch m_hwOpen{};
    struct HwShelf
    {
        int32_t x = 0, y = 0, h = 0; // y from the half's top
    };
    // The atlas's shelf allocators: [0] the cache's top half, kept across batches; [1] the bottom half, the open
    // batch's scratch for staging textures (never cached, so they do not spread over the cache's texels).
    mutable std::array<HwShelf, 2> m_hwShelf{};
    mutable std::map<std::array<uint32_t, 8>, uint32_t> m_hwTexSeen; // open batch: texture fields -> atlas origin
    // Texture cache (ficha gs-hibrido-c passo 3): a decoded texture stays in the atlas across batches and submissions
    // while no page it reads is written after its decode. Key: the decode fields without the staging words, plus the
    // CLUT groups it reads. m_hwTexNew: the open batch's entries, gone with it when it closes empty.
    struct HwTex
    {
        uint32_t slot, first, last, stamp; // atlas origin, pages read (first..last, wrapping), m_hwGenTick at decode
    };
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
    mutable std::vector<HwShape> m_hwGroup;    // the last run's draws when its key takes two passes (none overlap)
    mutable std::array<HwTarget, gshw::kTargets + gshw::kZTargets> m_hwTargets{}; // color images, then depth images
    mutable uint64_t m_hwUse = 0u;
    mutable uint32_t m_hwEntryCount = 0u;
    mutable uint64_t m_hwBatchesTotal = 0u, m_hwDrawsTotal = 0u, m_hwTexHitsTotal = 0u;
};
