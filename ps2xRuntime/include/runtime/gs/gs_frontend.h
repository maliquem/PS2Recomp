#ifndef PS2_GS_FRONTEND_H
#define PS2_GS_FRONTEND_H

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <vector>

#include "runtime/gs/gs_backend.h"
#include "runtime/gs/gs_hd_texture_manager.h"

struct GSDebugSnapshot
{
    GSContext ctx[2]{};
    GSPrimReg prim{};
    GSTexaReg texa{};
    GSTexClutReg texclut{};
    uint64_t scanmsk = 0;
    uint64_t dimx = 0;
    uint64_t dthe = 0;
    uint64_t colclamp = 0;
    GSBitBltBuf bitbltbuf{};
    GSTrxPos trxpos{};
    GSTrxReg trxreg{};
    uint32_t trxdir = 0;
    uint32_t transferX = 0;
    uint32_t transferY = 0;
    uint32_t transferTotalPixels = 0;
    uint32_t transferCopiedPixels = 0;
    uint32_t lastDisplayBaseBytes = 0;
    GSFrameReg preferredDisplaySourceFrame{};
    uint32_t preferredDisplayDestFbp = 0;
    bool hasPreferredDisplaySource = false;
    uint32_t hostPresentationWidth = 0;
    uint32_t hostPresentationHeight = 0;
    uint32_t hostPresentationDisplayFbp = 0;
    uint32_t hostPresentationSourceFbp = 0;
    bool hostPresentationUsedPreferred = false;
    bool hasHostPresentationFrame = false;
    size_t localToHostPendingBytes = 0;
};

enum class GSDebugEventKind : uint8_t
{
    GifTag = 0,
    Register = 1,
    Draw = 2,
    Transfer = 3,
    Present = 4,
};

struct GSDebugHistoryEntry
{
    uint64_t seq = 0;
    uint64_t vsyncTick = 0;
    uint32_t frameIndex = 0;
    GSDebugEventKind kind = GSDebugEventKind::Register;

    uint8_t reg = 0;
    uint64_t regValue = 0;

    uint32_t gifSizeBytes = 0;
    uint32_t gifNloop = 0;
    uint8_t gifFlg = 0;
    uint8_t gifNreg = 0;

    GSPrimReg prim{};
    GSFrameReg frame{};
    GSZbufReg zbuf{};
    GSTex0Reg tex0{};
    GSScissorReg scissor{};
    uint64_t test = 0;
    uint64_t alpha = 0;

    uint32_t vertexCount = 0;
    float xMin = 0.0f;
    float xMax = 0.0f;
    float yMin = 0.0f;
    float yMax = 0.0f;
    double zMin = 0.0;
    double zMax = 0.0;
    uint8_t aMin = 0;
    uint8_t aMax = 0;

    GSBitBltBuf bitbltbuf{};
    GSTrxPos trxpos{};
    GSTrxReg trxreg{};
    uint32_t trxdir = 0;
    uint32_t transferPixels = 0;

    uint32_t displayFbp = 0;
    uint32_t sourceFbp = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    bool usedPreferred = false;
};

class GS
{
public:
    GS();
    ~GS();

    void init(uint8_t *vram, uint32_t vramSize, struct GSRegisters *privRegs = nullptr, std::mutex *privRegsMutex = nullptr);
    void reset();
    void setRasterBackend(std::unique_ptr<GSRasterBackend> backend);
    // Etapa C2: forwards to the backend (1..8, mode A or B); 1 when the backend has no scaled planes.
    void setRenderScale(uint32_t scale, GSScaleMode mode);
    uint32_t renderScale() const;
    GSScaleMode renderScaleMode() const;
    bool hardwareRasterAvailable() const;
    void setTextureFilter(GSTexFilter filter, uint32_t anisotropy);
    GSTexFilter textureFilter() const;
    uint32_t textureAnisotropy() const;
    void setHdGameId(const std::string &gameId);
    const std::string &hdGameId() const;
    void setHdTextures(bool enabled, const std::string &packDir, const std::string &gameId);
    bool hdTexturesEnabled() const;
    size_t hdTextureCount() const;
    void setPromptVariant(const std::string &variant);
    // Game option, see GSDrawState::spriteFieldBlend. Set it before the game starts drawing.
    void setSpriteFieldBlend(bool on) { m_spriteFieldBlend = on; }

    void setSeparateUiMode(GSSeparateUiMode mode);
    GSSeparateUiMode separateUiMode() const;
    void setSeparateUiChecker(bool (*fn)());
    void setUiFallbackHeuristic(bool enabled);
    bool uiFallbackHeuristic() const;
    void registerDrawTagTextureHash(uint64_t hash, GSDrawTag tag);
    void clearDrawTagTextureHashes();
    void notifyDisplayFbp(uint32_t fbpBlock);
    void setFrameCamera(const GSCameraData &camera);
    void setFrameContentAspect(float aspect);
    float frameContentAspect() const;
    void setFrameBgSceneKey(uint64_t key);
    uint64_t frameBgSceneKey() const;
    void setFrameSceneLights(const GSSceneLight *lights, size_t count);
    void setDrawTagXScale(GSDrawTag tag, float scaleX, float centerPx = 320.0f);
    ps2gs::HdWidescreenResidency queryWidescreenBackdrop(uint64_t canonicalKey, bool requestIfMissing = true) const;
    uint64_t lastBackgroundSetKey() const;
    bool submitWidescreenWings(uint64_t sceneKey, float scrollY, float viewH = 448.0f,
                               GSDrawTag tag = GSDrawTag::Background);
    void setVu1KickSources(const GSVertexSource *sources, size_t count);
    void clearVu1KickSources();
    uint64_t frameCount() const { return m_frameCount.load(std::memory_order_relaxed); }

    void processGIFPacket(const uint8_t *data, uint32_t sizeBytes);
    bool processNativePackedGIFPacket(const uint8_t *data, uint32_t sizeBytes);
    void uploadImageNative(uint64_t bitbltbuf,
                           uint64_t trxpos,
                           uint64_t trxreg,
                           uint64_t trxdir,
                           const uint8_t *data,
                           uint32_t sizeBytes);
    void writeRegister(uint8_t regAddr, uint64_t value);

    const uint8_t *lockDisplaySnapshot(uint32_t &outSize);
    void unlockDisplaySnapshot();
    uint32_t getLastDisplayBaseBytes() const;
    const GSFrameReg &getContextFrame(int index) const
    {
        return m_ctx[(index != 0) ? 1 : 0].frame;
    }
    GSDebugSnapshot getDebugSnapshot() const;
    std::vector<GSDebugHistoryEntry> getDebugHistory() const;
    void clearDebugHistory();
    bool isDebugHistoryPaused() const;
    void setDebugHistoryPaused(bool paused);
    bool getPreferredDisplaySource(GSFrameReg &outSource, uint32_t &outDestFbp) const;
    // movie: an MPEG movie is on screen; the backend then presents at 1x (the host scales movies itself).
    void latchHostPresentationFrame(uint32_t fullFrameHeight = 0u,
                                    bool movie = false,
                                    std::optional<uint64_t> vsyncTickOverride = std::nullopt);
    // Latches the field into the backend's GPU buffer without reading it back; false when there is
    // no frame (out is cleared). Use only when hostGpuContext() is non-null.
    bool latchHostPresentationFrameGpu(uint32_t fullFrameHeight,
                                       GSGpuFrame &out,
                                       bool movie = false,
                                       std::optional<uint64_t> vsyncTickOverride = std::nullopt);
    bool latchHostFramePacketGpu(uint32_t fullFrameHeight,
                                 FramePacket &out,
                                 bool movie = false,
                                 std::optional<uint64_t> vsyncTickOverride = std::nullopt);
    const GSHostGpuContext *hostGpuContext() const;
    bool copyLatchedHostPresentationFrame(std::vector<uint8_t> &outPixels,
                                          uint32_t &outWidth,
                                          uint32_t &outHeight,
                                          uint32_t *outDisplayFbp = nullptr,
                                          uint32_t *outSourceFbp = nullptr,
                                          bool *outUsedPreferred = nullptr) const;
    bool clearFramebufferContext(uint32_t contextIndex, uint32_t rgba);
    bool clearActiveFramebuffer(uint32_t rgba);
    uint64_t nativeImageUploadCount() const { return m_nativeImageUploadCount; }
    uint64_t nativePackedGIFPacketCount() const { return m_nativePackedGIFPacketCount; }

    uint32_t consumeLocalToHostBytes(uint8_t *dst, uint32_t maxBytes);

    void refreshDisplaySnapshot();

    void WriteVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y, uint32_t value);
    uint32_t ReadVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y) const;

    // Save state (gs_backend_state.cpp): GS registers plus the backend's VRAM and CLUT.
    void stateIo(ps2x::state::Archive &ar);
    // Turbo frameskip (gs_backend_state.cpp): true when this draw/clear/transfer goes to a frame the host never shows.
    void frameskipReset() const;
    bool frameskipDropsDraw(const GSPrimitiveBatch &batch) const;
    bool frameskipDropsClear(const GSContext &context) const;
    // Turbo frameskip: a transfer that reads the back buffer stops the dropping unless it is intra-frame post-FX.
    void frameskipNoteTransfer(const GSTransferCommand &command) const;
    bool frameskipDropsTransfer(const GSTransferCommand &command) const;

private:
    void snapshotVRAM();
    void writeRegisterUnlocked(uint8_t regAddr, uint64_t value);
    void writeRegisterPacked(uint8_t regDesc, uint64_t lo, uint64_t hi);
    void uploadImageNativeUnlocked(uint64_t bitbltbuf,
                                   uint64_t trxpos,
                                   uint64_t trxreg,
                                   uint64_t trxdir,
                                   const uint8_t *data,
                                   uint32_t sizeBytes);
    void vertexKick(bool drawing);

    void recordDebugEventUnlocked(GSDebugHistoryEntry entry);
    GSDebugHistoryEntry makeDebugEventUnlocked(GSDebugEventKind kind) const;
    void recordGifTagDebugEventUnlocked(uint32_t sizeBytes, uint32_t nloop, uint8_t flg, uint32_t nreg);
    void recordRegisterDebugEventUnlocked(uint8_t regAddr, uint64_t value);
    void recordDrawDebugEventUnlocked(int vertexCount);
    void recordTransferDebugEventUnlocked();
    void recordPresentDebugEventUnlocked(uint32_t displayFbp, uint32_t sourceFbp, uint32_t width, uint32_t height, bool usedPreferred);

    void processImageData(const uint8_t *data, uint32_t sizeBytes);
    bool tryProcessNativeImageUploadPacket(const uint8_t *data, uint32_t sizeBytes);
    GSPrimitiveBatch buildDrawBatch(int vertexCount) const;
    void updatePreferredDisplaySourceForDraw(const GSPrimitiveBatch &batch);
    GSPresentationRequest buildPresentationRequestUnlocked() const;
    bool buildHostPresentationRequestUnlocked(uint32_t fullFrameHeight, bool movie, GSPresentationRequest &request);
    bool buildHostPresentationRequest(uint32_t fullFrameHeight, bool movie, GSPresentationRequest &request);
    void storeLatchedFrameInfo(std::vector<uint8_t> &&pixels, uint32_t width, uint32_t height,
                               uint32_t displayFbp, uint32_t sourceFbp, bool usedPreferred, bool hasFrame);


    GSContext &activeContext();

    uint8_t *m_localMemoryStorage = nullptr;
    uint32_t m_localMemorySize = 0u;
    struct GSRegisters *m_privRegs = nullptr;
    std::mutex *m_privRegsMutex = nullptr;
    mutable std::recursive_mutex m_stateMutex;
    mutable std::shared_mutex m_backendLifetimeMutex;
    mutable std::mutex m_presentationMutex;

    GSContext m_ctx[2];
    GSPrimReg m_prim{};
    GSPrimReg m_primRegister{};
    GSPrimReg m_prmodeRegister{};

    uint8_t m_curR = 0x80, m_curG = 0x80, m_curB = 0x80, m_curA = 0x80;
    float m_curQ = 1.0f;
    float m_curS = 0.0f, m_curT = 0.0f;
    uint16_t m_curU = 0, m_curV = 0;
    uint8_t m_curFog = 0;
    uint8_t m_fogR = 0, m_fogG = 0, m_fogB = 0;

    bool m_prmodecont = true;
    bool m_pabe = false;
    bool m_spriteFieldBlend = false;
    GSSeparateUiMode m_separateUiMode = GSSeparateUiMode::Auto;
    bool (*m_separateUiChecker)() = nullptr;
    bool m_uiFallbackHeuristic = true;
    std::vector<std::pair<uint64_t, GSDrawTag>> m_drawTagTextureHashes;
    uint64_t m_scanmsk = 0;
    uint64_t m_dimx = 0;
    uint64_t m_dthe = 0;
    uint64_t m_colclamp = 0;
    GSTexaReg m_texa{0u, false, 0u};
    GSTexClutReg m_texclut{0u, 0u, 0u};

    GSBitBltBuf m_bitbltbuf{};
    GSTrxPos m_trxpos{};
    GSTrxReg m_trxreg{};
    uint32_t m_trxdir = 3;
    // PSMCT24/PSMZ24 host->local upload: bytes of a 3-byte pixel that straddles two packets (processImageData).
    // shortcut: not in the save state (adding it changes the layout); a load in mid-pixel shifts the rest of that
    // transfer by those bytes, until the game uploads it again. Add it with the next save-state version bump.
    bool m_image24 = false;
    uint8_t m_imageCarryLen = 0;
    uint8_t m_imageCarry[3]{};


    static constexpr int kMaxVerts = 6;
    GSVertex m_vtxQueue[kMaxVerts];
    GSVertexSource m_vtxSourceQueue[kMaxVerts]{};
    std::vector<GSVertexSource> m_vu1KickSources;
    size_t m_vu1KickCursor = 0u;
    int m_vtxCount = 0;
    int m_vtxIndex = 0;

    std::vector<uint8_t> m_displaySnapshot;
    std::mutex m_snapshotMutex;
    uint32_t m_lastDisplayBaseBytes = 0;
    GSFrameReg m_preferredDisplaySourceFrame{};
    uint32_t m_preferredDisplayDestFbp = 0;
    bool m_hasPreferredDisplaySource = false;
    std::vector<uint8_t> m_hostPresentationFrame;
    uint32_t m_hostPresentationWidth = 0;
    uint32_t m_hostPresentationHeight = 0;
    uint32_t m_hostPresentationDisplayFbp = 0;
    uint32_t m_hostPresentationSourceFbp = 0;
    bool m_hostPresentationUsedPreferred = false;
    bool m_hasHostPresentationFrame = false;
    uint64_t m_nativeImageUploadCount = 0;
    uint64_t m_nativePackedGIFPacketCount = 0;

    static constexpr size_t kDebugHistoryCapacity = 512;
    std::array<GSDebugHistoryEntry, kDebugHistoryCapacity> m_debugHistory{};
    size_t m_debugHistoryWrite = 0;
    size_t m_debugHistoryCount = 0;
    uint64_t m_debugNextSeq = 1;
    uint32_t m_debugFrameIndex = 0;
    uint64_t m_debugLastVsyncTick = UINT64_MAX;
    bool m_debugHistoryPaused = true;

    std::atomic<uint8_t> m_scaleMode{static_cast<uint8_t>(GSScaleMode::Sample)};
    GSTexFilter m_texFilter = GSTexFilter::Ps2;
    uint32_t m_texAnisotropy = 1u;
    bool m_hdEnabled = false;
    std::string m_hdPackDir;
    std::string m_hdGameId;
    std::string m_promptVariant;

    GSCameraData m_frameCamera{};
    float m_frameContentAspect = 0.0f;
    uint64_t m_frameBgSceneKey = 0u;
    std::vector<GSSceneLight> m_frameSceneLights;
    std::array<float, 4> m_drawTagScaleX{1.0f, 1.0f, 1.0f, 1.0f};
    std::array<float, 4> m_drawTagCenterX{320.0f, 320.0f, 320.0f, 320.0f};
    std::atomic<uint64_t> m_frameCount{0u};

    std::unique_ptr<GSRasterBackend> m_backend;
};

#endif
