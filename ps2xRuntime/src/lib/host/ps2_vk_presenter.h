#pragma once

#include "runtime/gs/gs_types.h"

#include <algorithm>
#include <memory>
#include <string>

struct SDL_Window;
struct ImDrawData;

// The fitted output rect centered in a w x h target; both presenters draw the field into it.
struct OutputRect
{
    float x, y, w, h;
};
inline OutputRect letterboxAspect(float w, float h, float aspect)
{
    if (w <= 0.0f || h <= 0.0f)
        return {};
    const float a = (aspect > 0.01f) ? aspect : (4.0f / 3.0f);
    float dw = w;
    float dh = w / a;
    if (dh > h)
    {
        dh = h;
        dw = h * a;
    }
    return {(w - dw) * 0.5f, (h - dh) * 0.5f, dw, dh};
}

inline OutputRect letterbox43(float w, float h)
{
    return letterboxAspect(w, h, 4.0f / 3.0f);
}

inline void computeUiAnchorRect(float contentAspect, float outAnchor[4])
{
    constexpr float kBaseAspect = 4.0f / 3.0f;
    if (contentAspect <= kBaseAspect + 1e-3f)
    {
        outAnchor[0] = 0.0f;
        outAnchor[1] = 0.0f;
        outAnchor[2] = 1.0f;
        outAnchor[3] = 1.0f;
        return;
    }
    const float w43 = std::clamp(kBaseAspect / contentAspect, 0.1f, 1.0f);
    outAnchor[0] = (1.0f - w43) * 0.5f;
    outAnchor[1] = 0.0f;
    outAnchor[2] = w43;
    outAnchor[3] = 1.0f;
}

// PS2X_PRESENT_DUMP_REQ: the prefix a test wrote in the request file, empty when nothing is asked. An empty or
// unreadable file is deleted here; a valid one stays until the caller has taken the dump and deletes it.
std::string readDumpRequest(const char *path);

// Presents the GS FramePacket through a Vulkan swapchain on the GS backend's device: buffer -> scene
// image -> modular FrameGraph (deinterlace, tonemap, FXAA, CAS, CRT, LUT) -> letterboxed blit -> ImGui pass -> present.
class VkPresenter
{
public:
    VkPresenter();
    ~VkPresenter();

    bool init(SDL_Window *window, const GSHostGpuContext &ctx, bool vsync, std::string &error);
    void shutdown();

    // Waits until the last present stopped reading the GS buffer; call before the GS writes it again.
    void waitFrame();
    // `packet` null or not fresh = draw the last scene again. `imgui` and `gameHud` may be null.
    void present(const FramePacket *packet, ImDrawData *imgui, ImDrawData *gameHud = nullptr);
    // Re-renders the scene at intermediate phase t in (0, 1) using the last two real snapshots.
    bool presentInterpolated(double phaseT, ImDrawData *imgui, double *outRedrawCostS = nullptr, ImDrawData *gameHud = nullptr);
    bool canInterpolate(uint64_t &outVsyncTick, uint64_t &outDrawSequence) const;
    static bool isRedrawSnapshotSelfContained(const GSRedrawSnapshot &snap);
    void resetSmoothMotion();
    void requestResize() { m_resizePending = true; }
    void setVsync(bool vsync);
    void setPreferImmediate(bool prefer);

    bool imguiInit();
    void imguiNewFrame();
    void imguiShutdown();

private:
    struct Impl;
    std::unique_ptr<Impl> m;
    bool m_resizePending = false;
};
