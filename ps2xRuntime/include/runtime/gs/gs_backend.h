#pragma once

#include "runtime/gs/gs_types.h"

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace ps2x::state
{
    class Archive;
}

// Render scale (etapa C2). Replicate = mode A: every 1x pixel lands S×S times in the scaled planes (the oracle).
// Sample = mode B: every subpixel is sampled on its own. The 1x eDRAM stays the authority in both.
// Hardware = mode B with its eligible batches on the GPU raster (ficha gs-hibrido-b, C hybrid); B where unsupported.
enum class GSScaleMode : uint8_t
{
    Replicate = 0,
    Sample = 1,
    Hardware = 2,
};
// PS2X_GS_SCALE_MODE / video.gs_scale_mode: "replicate", "hw", anything else is "sample".
inline GSScaleMode gsScaleModeByName(const char *name)
{
    return std::strcmp(name, "replicate") == 0 ? GSScaleMode::Replicate
           : std::strcmp(name, "hw") == 0      ? GSScaleMode::Hardware
                                               : GSScaleMode::Sample;
}

// Configurable texture filtering in GS hardware raster (PS2X_TEX_FILTER / video.tex_filter).
enum class GSTexFilter : uint8_t
{
    Ps2 = 0,
    Nearest = 1,
    Bilinear = 2,
    SharpBilinear = 3,
    Bicubic = 4,
    Jinc2 = 5,
    Xbr = 6,
};

inline constexpr const char *kGsTexFilterNames[] = {
    "ps2", "nearest", "bilinear", "sharp_bilinear", "bicubic", "jinc2", "xbr",
};

inline const char *gsTexFilterName(GSTexFilter filter)
{
    const uint32_t idx = static_cast<uint32_t>(filter);
    return idx < 7u ? kGsTexFilterNames[idx] : "ps2";
}

inline GSTexFilter gsTexFilterByName(const char *name)
{
    if (!name || !*name)
        return GSTexFilter::Ps2;
    auto eq = [&](const char *target) {
        const char *a = name;
        const char *b = target;
        while (*a && *b)
        {
            char ca = *a >= 'A' && *a <= 'Z' ? static_cast<char>(*a + ('a' - 'A')) : *a;
            if (ca != *b)
                return false;
            ++a;
            ++b;
        }
        return *a == '\0' && *b == '\0';
    };
    for (uint32_t i = 0u; i < 7u; ++i)
        if (eq(kGsTexFilterNames[i]))
            return static_cast<GSTexFilter>(i);
    return GSTexFilter::Ps2;
}

inline uint32_t gsClampAnisotropy(int value)
{
    if (value >= 16)
        return 16u;
    if (value >= 8)
        return 8u;
    if (value >= 4)
        return 4u;
    if (value >= 2)
        return 2u;
    return 1u;
}

class GSRasterBackend
{
public:
    // scale 1..8, safe to call between frames from any thread; backends without scaled planes stay at 1x.
    virtual void SetRenderScale(uint32_t scale, GSScaleMode mode) { (void)scale; (void)mode; }
    virtual uint32_t RenderScale() const { return 1u; }
    // GSScaleMode::Hardware runs (else it falls back to Sample).
    virtual bool HardwareRasterAvailable() const { return false; }

    virtual void SetTextureFilter(GSTexFilter filter, uint32_t anisotropy) { (void)filter; (void)anisotropy; }
    virtual GSTexFilter TextureFilter() const { return GSTexFilter::Ps2; }
    virtual uint32_t TextureAnisotropy() const { return 1u; }
    virtual void SetHdTextures(bool enabled, const std::string &packDir, const std::string &gameId)
    {
        (void)enabled;
        (void)packDir;
        (void)gameId;
    }
    virtual bool HdTexturesEnabled() const { return false; }
    virtual size_t HdTextureCount() const { return 0u; }
    virtual void SetPromptVariant(const std::string &variant) { (void)variant; }

    virtual void SetSeparateUiMode(GSSeparateUiMode mode) { (void)mode; }
    virtual GSSeparateUiMode SeparateUiMode() const { return GSSeparateUiMode::Auto; }
    virtual void SetSeparateUiChecker(bool (*fn)()) { (void)fn; }
    virtual void SetUiFallbackHeuristic(bool enabled) { (void)enabled; }
    virtual bool UiFallbackHeuristic() const { return true; }
    virtual void RegisterDrawTagTextureHash(uint64_t hash, GSDrawTag tag)
    {
        (void)hash;
        (void)tag;
    }
    virtual void ClearDrawTagTextureHashes() {}
    virtual void NotifyDisplayFbp(uint32_t fbpBlock) { (void)fbpBlock; }

    virtual ~GSRasterBackend() = default;

    virtual void Initialize(uint8_t *vram, uint32_t vramSize) = 0;
    virtual void Reset() = 0;

    virtual void Submit(const GSPrimitiveBatch &batch) = 0;
    virtual void LoadClut(const GSTex0Reg &tex0, const GSTexClutReg &texclut) = 0;

    virtual void BeginTransfer(const GSTransferCommand &command) = 0;
    virtual void UploadImage(const uint8_t *data, uint32_t sizeBytes) = 0;

    virtual void Flush() = 0;
    virtual void TextureFlush() = 0;
    virtual void Sync(GSSyncReason reason) = 0;
    using CommitCallback = void (*)(void *);

    virtual PresentationFrame Present(const GSPresentationRequest &request) = 0;
    // GPU-resident present for a host presenter; false when the backend has no GPU output.
    virtual bool PresentGpu(const GSPresentationRequest &, GSGpuFrame &) { return false; }
    // Invokes onCommitted right after GPU work is queued and before any GPU wait.
    virtual PresentationFrame PresentWithCommit(const GSPresentationRequest &request,
                                                CommitCallback onCommitted, void *commitCtx)
    {
        (void)onCommitted;
        (void)commitCtx;
        return Present(request);
    }
    virtual bool PresentGpuWithCommit(const GSPresentationRequest &request, GSGpuFrame &out,
                                      CommitCallback onCommitted, void *commitCtx)
    {
        (void)onCommitted;
        (void)commitCtx;
        return PresentGpu(request, out);
    }
    virtual const GSHostGpuContext *HostGpuContext() const { return nullptr; }
    // True when the backend runs its own internal async worker and GSFrontend must not wrap it in GsAsyncWorker.
    virtual bool ManagesOwnAsyncWorker() const { return false; }

    virtual bool ClearFramebuffer(const GSContext &context, uint32_t rgba) = 0;
    virtual uint32_t ConsumeLocalToHostBytes(uint8_t *dst, uint32_t maxBytes) = 0;

    virtual uint32_t ReadVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y) const = 0;
    virtual void WriteVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y, uint32_t value) = 0;
    virtual void SnapshotVram(std::vector<uint8_t> &out) const = 0;
    virtual GSTransferSnapshot GetTransferSnapshot() const = 0;
    // Save state: VRAM, CLUT and transfer state (gs_backend_state.cpp). The default refuses.
    virtual void stateIo(ps2x::state::Archive &ar);
};
