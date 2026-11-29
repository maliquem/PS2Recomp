// ps2x_hwbench reference (ficha gs-hibrido-a): today's GSVulkanBackend in mode B on the kept draws. Own file because the
// runtime's Vulkan loader declares names that clash with <vulkan/vulkan.h> in hw_bench.cpp.
#include "runtime/gs/gs_vulkan_backend.h"

#include <algorithm>
#include <cstdio>
#include <memory>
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
    auto cpuBox = std::make_unique<GSCpuBackend>(); // heap: the texture page cache is 260 KB
    GSCpuBackend &cpu = *cpuBox;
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
    bool dirty = true, drawn = false; // drawn: kept draws since the last VRAM snapshot
    // Pages a kept draw writes (the target, PSMCT32/24 pages of 64 x 32); a textured draw over them needs their 1x
    // results, which the backend's 1x pass has and the snapshot then takes.
    const uint32_t tgtPage0 = base >> 5, tgtPage1 = tgtPage0 + bw * ((h + 31u) / 32u);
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
            const GSContext &bc = batches[e.batch].state.context;
            if (drawn && batches[e.batch].state.prim.tme)
            {
                // shortcut: page span of the texture as tbw x ceil(height / 32) pages from TBP0, any PSM.
                const uint32_t p0 = bc.tex0.tbp0 >> 5, p1 = p0 + std::max<uint32_t>(bc.tex0.tbw, 1u) * (((1u << bc.tex0.th) + 31u) / 32u);
                if (p0 < tgtPage1 && tgtPage0 < p1)
                    dirty = true;
            }
            if (dirty)
            {
                // The 1x VRAM of the reference as this draw sees it (before it): uploads and the earlier draws' 1x
                // results. A segment may end up unused when the draw leaves no record.
                std::vector<uint8_t> clut(1024);
                ref->SyncVramForTests(clut.data());
                out.vram.push_back(vramRef);
                drawn = false;
                const auto &c = cpu.ClutForTests();
                out.clutMismatch += std::memcmp(c.data(), clut.data(), 1024) != 0; // the CPU model's CLUT against the reference's
                out.clut.push_back(std::move(clut));
                dirty = false;
            }
            ref->Submit(batches[e.batch]);
            std::vector<uint8_t> recs = ref->TakeDrawRecordsForTests();
            if (recs.empty())
                continue;
            for (size_t p = 0; p < recs.size(); p += 1 + (recs[p] ? 256 : 112))
            {
                out.recBatch.push_back(e.batch);
                out.recSeg.push_back(uint32_t(out.vram.size() - 1));
            }
            out.records.insert(out.records.end(), recs.begin(), recs.end());
            drawn = true;
        }
    }
    return ref->ReadScaledForTests(psm, base, bw, w, h, out.refC);
}

// --modos (ficha gs-hibrido-b, C hybrid in the backend): the whole frame replayed into the backend in one mode, then
// the target's subsamples. Every event goes in, so mode B and GSScaleMode::Hardware see the same stream.
bool hwbenchMode(const std::vector<uint8_t> &vram1x, const std::vector<uint8_t> &clutState,
                 const std::vector<HwEvent> &events, const std::vector<GSPrimitiveBatch> &batches, uint32_t S,
                 GSScaleMode mode, uint32_t psm, uint32_t base, uint32_t bw, uint32_t w, uint32_t h,
                 std::vector<uint32_t> &out)
{
    std::string reason;
    auto ref = GSVulkanBackend::CreateIfAvailable(&reason);
    if (!ref)
    {
        std::fprintf(stderr, "backend: %s\n", reason.c_str());
        return false;
    }
    std::vector<uint8_t> vram = vram1x;
    ref->Initialize(vram.data(), uint32_t(vram.size()));
    if (clutState.size() >= 1032)
    {
        uint32_t cbp[2];
        std::memcpy(cbp, clutState.data() + 1024, 8);
        ref->SetClutStateForTests(clutState.data(), cbp[0], cbp[1]);
    }
    ref->SetRenderScale(S, mode);
    for (const HwEvent &e : events)
    {
        if (e.tag == 'C' && e.data.size() == sizeof(GSTex0Reg) + sizeof(GSTexClutReg))
        {
            GSTex0Reg t0;
            GSTexClutReg tc;
            std::memcpy(&t0, e.data.data(), sizeof(t0));
            std::memcpy(&tc, e.data.data() + sizeof(t0), sizeof(tc));
            ref->LoadClut(t0, tc);
        }
        else if (e.tag == 'T' && e.data.size() == sizeof(GSTransferCommand))
        {
            GSTransferCommand c;
            std::memcpy(&c, e.data.data(), sizeof(c));
            ref->BeginTransfer(c);
        }
        else if (e.tag == 'U')
            ref->UploadImage(e.data.data(), uint32_t(e.data.size()));
        else if (e.tag == 'B' && e.batch < batches.size())
            ref->Submit(batches[e.batch]);
    }
    const bool ok = ref->ReadScaledForTests(psm, base, bw, w, h, out);
    if (mode == GSScaleMode::Hardware)
        std::printf("  raster: %llu lotes, %llu draws de %zu, texturas do cache %llu\n", (unsigned long long)ref->RasterBatchesForTests(),
                    (unsigned long long)ref->RasterDrawsForTests(), batches.size(),
                    (unsigned long long)ref->RasterTextureHitsForTests());
    return ok;
}
