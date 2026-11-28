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

#include "hw_bench_replay.h"
#include "runtime/gs/gs_cpu_backend.h"

#include <cstring>

bool hwbenchReplay(const std::vector<uint8_t> &vram1x, const std::vector<uint8_t> &clutState,
                   const std::vector<HwEvent> &events, const std::vector<GSPrimitiveBatch> &batches,
                   const std::vector<char> &keep, uint32_t S, uint32_t psm, uint32_t base, uint32_t bw, uint32_t w,
                   uint32_t h, HwReplay &out)
{
    std::string reason;
    auto ref = GSVulkanBackend::CreateIfAvailable(&reason);
    if (!ref)
    {
        std::fprintf(stderr, "reference backend: %s\n", reason.c_str());
        return false;
    }
    std::vector<uint8_t> vramRef = vram1x, vramCpu = vram1x;
    ref->Initialize(vramRef.data(), uint32_t(vramRef.size()));
    GSCpuBackend cpu;
    cpu.Initialize(vramCpu.data(), uint32_t(vramCpu.size()));
    if (clutState.size() >= 1032)
    {
        uint32_t cbp[2];
        std::memcpy(cbp, clutState.data() + 1024, 8);
        ref->SetClutStateForTests(clutState.data(), cbp[0], cbp[1]);
        cpu.SetClutStateForTests(clutState.data(), cbp[0], cbp[1]);
    }
    ref->SetRenderScale(S, GSScaleMode::Sample);
    ref->KeepDrawRecordsForTests(true);
    bool dirty = true;
    for (const HwEvent &e : events)
    {
        if (e.tag == 'C' && e.data.size() == sizeof(GSTex0Reg) + sizeof(GSTexClutReg))
        {
            GSTex0Reg t0;
            GSTexClutReg tc;
            std::memcpy(&t0, e.data.data(), sizeof(t0));
            std::memcpy(&tc, e.data.data() + sizeof(t0), sizeof(tc));
            ref->LoadClut(t0, tc);
            cpu.LoadClut(t0, tc);
            dirty = true;
        }
        else if (e.tag == 'T' && e.data.size() == sizeof(GSTransferCommand))
        {
            GSTransferCommand c;
            std::memcpy(&c, e.data.data(), sizeof(c));
            ref->BeginTransfer(c);
            cpu.BeginTransfer(c);
            dirty = true;
        }
        else if (e.tag == 'U')
        {
            ref->UploadImage(e.data.data(), uint32_t(e.data.size()));
            cpu.UploadImage(e.data.data(), uint32_t(e.data.size()));
            dirty = true;
        }
        else if (e.tag == 'B' && e.batch < batches.size() && keep[e.batch])
        {
            ref->Submit(batches[e.batch]);
            std::vector<uint8_t> recs = ref->TakeDrawRecordsForTests();
            if (recs.empty())
                continue;
            if (dirty)
            {
                out.vram.push_back(vramCpu);
                const auto &c = cpu.ClutForTests();
                out.clut.emplace_back(reinterpret_cast<const uint8_t *>(c.data()), reinterpret_cast<const uint8_t *>(c.data()) + 1024);
                dirty = false;
            }
            for (size_t p = 0; p < recs.size(); p += 1 + (recs[p] ? 256 : 112))
            {
                out.recBatch.push_back(e.batch);
                out.recSeg.push_back(uint32_t(out.vram.size() - 1));
            }
            out.records.insert(out.records.end(), recs.begin(), recs.end());
        }
    }
    return ref->ReadScaledForTests(psm, base, bw, w, h, out.refC);
}
