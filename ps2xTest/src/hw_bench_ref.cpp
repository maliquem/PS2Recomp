// ps2x_hwbench reference (ficha gs-hibrido-a): today's GSVulkanBackend in mode B on the kept draws. Own file because the
// runtime's Vulkan loader declares names that clash with <vulkan/vulkan.h> in hw_bench.cpp.
#include "runtime/gs/gs_vulkan_backend.h"

#include <cstdio>
#include <string>
#include <vector>

bool hwbenchReference(const std::vector<uint8_t> &vram1x, const std::vector<GSPrimitiveBatch> &batches, uint32_t S,
                      uint32_t psm, uint32_t base, uint32_t bw, uint32_t w, uint32_t h, std::vector<uint32_t> &out)
{
    std::string reason;
    auto ref = GSVulkanBackend::CreateIfAvailable(&reason);
    if (!ref)
    {
        std::fprintf(stderr, "reference backend: %s\n", reason.c_str());
        return false;
    }
    std::vector<uint8_t> vram = vram1x;
    ref->Initialize(vram.data(), uint32_t(vram.size()));
    ref->SetRenderScale(S, GSScaleMode::Sample);
    for (const auto &b : batches)
        ref->Submit(b);
    return ref->ReadScaledForTests(psm, base, bw, w, h, out);
}
