#pragma once

#include "runtime/gs/gs_backend.h"
#include "runtime/gs/gs_cpu_backend.h"

#include <array>
#include <atomic>
#include <bitset>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace ps2::gs_vk
{
    class VkGsRenderer;
}

class GSVkRovBackend final : public GSRasterBackend
{
public:
    GSVkRovBackend();
    ~GSVkRovBackend() override;

    GSVkRovBackend(const GSVkRovBackend &) = delete;
    GSVkRovBackend &operator=(const GSVkRovBackend &) = delete;

    static std::unique_ptr<GSVkRovBackend> CreateIfAvailable(std::string *outReason = nullptr);

    const std::string &deviceName() const { return m_deviceName; }

    void Initialize(uint8_t *vram, uint32_t vramSize) override;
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
    // When PS2X_ASYNC_GS=1 is active, Submit/LoadClut/BeginTransfer/UploadImage/ClearFramebuffer/TextureFlush
    // follow a strict single-producer contract (serialized by GS::m_stateMutex on the EE thread).
    bool ManagesOwnAsyncWorker() const override;

    bool ClearFramebuffer(const GSContext &context, uint32_t rgba) override;
    uint32_t ConsumeLocalToHostBytes(uint8_t *dst, uint32_t maxBytes) override;

    uint32_t ReadVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y) const override;
    void WriteVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y, uint32_t value) override;
    void SnapshotVram(std::vector<uint8_t> &out) const override;
    GSTransferSnapshot GetTransferSnapshot() const override;
    void stateIo(ps2x::state::Archive &ar) override;

    void SetRenderScale(uint32_t scale, GSScaleMode mode) override;
    uint32_t RenderScale() const override { return m_scale.load(std::memory_order_relaxed); }
    bool HardwareRasterAvailable() const override { return true; }

    void SetTextureFilter(GSTexFilter filter, uint32_t anisotropy) override
    {
        m_texFilter.store(filter, std::memory_order_relaxed);
        m_texAnisotropy.store(anisotropy, std::memory_order_relaxed);
    }
    GSTexFilter TextureFilter() const override { return m_texFilter.load(std::memory_order_relaxed); }
    uint32_t TextureAnisotropy() const override { return m_texAnisotropy.load(std::memory_order_relaxed); }

private:
    struct AsyncState;

    bool initRenderer(std::string *outReason);
    void startAsyncWorker();
    void stopAsyncWorker();
    void runOnWorkerSync(const std::function<void()> &fn) const;

    void submitImpl(const GSPrimitiveBatch &batch);
    void loadClutImpl(const GSTex0Reg &tex0, const GSTexClutReg &texclut);
    void beginTransferImpl(const GSTransferCommand &command);
    void uploadImageImpl(const uint8_t *data, uint32_t sizeBytes);
    bool clearFramebufferImpl(const GSContext &context, uint32_t rgba);
    bool presentGpuImpl(const GSPresentationRequest &request, GSGpuFrame &out);

    void flushPendingHostUpload() const;
    void materializeCpuVram(const std::bitset<512> &needPages) const;
    void syncPendingClutToMirror();
    void resetLazyCpuState();
    void logTelemetry(bool force = false);

    std::unique_ptr<ps2::gs_vk::VkGsRenderer> m_renderer;
    mutable std::unique_ptr<AsyncState> m_async;
    mutable std::recursive_mutex m_mutex;
    GSCpuBackend m_cpuMirror;
    GSHostGpuContext m_hostContext{};
    std::string m_deviceName;

    uint8_t *m_vram = nullptr;
    uint32_t m_vramSize = 0;
    std::atomic<uint32_t> m_scale{1u};
    std::atomic<GSTexFilter> m_texFilter{GSTexFilter::Ps2};
    std::atomic<uint32_t> m_texAnisotropy{1u};
    bool m_useShadowFloat = false;
    bool m_validationEnabled = false;
    bool m_asyncGsEnabled = false;

    struct PendingClutLoad
    {
        GSTex0Reg tex0{};
        GSTexClutReg texclut{};
        uint64_t seq = 0u;
        bool valid = false;
    };

    GSTransferCommand m_activeTransfer{};
    mutable std::vector<uint8_t> m_uploadAccum;
    mutable uint32_t m_expectedUploadBytes = 0;
    mutable std::bitset<512> m_cpuStalePages{};
    mutable GSTransferSnapshot m_transferState{};
    mutable std::vector<uint8_t> m_readbackScratch;
    mutable uint64_t m_vramReadbacks = 0u;
    bool m_cpuTransferDirty = false;
    std::array<PendingClutLoad, 3> m_pendingClut{};
    std::array<uint32_t, 2> m_shadowClutCbp{};
    std::array<bool, 2> m_shadowClutCbpKnown{};
    uint64_t m_clutLoadSeq = 0u;

    uint32_t m_lastDispW = 512u;
    uint32_t m_lastDispH = 448u;
    uint64_t m_presentCount = 0;
};
