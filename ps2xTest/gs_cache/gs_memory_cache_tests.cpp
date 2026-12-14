#include "gs_test_support.h"
#include "runtime/gs/ps2_gs_memory.h"

using namespace GSTest;

namespace
{
    template<uint8_t Psm>
    void addressCoverage()
    {
        BackendFixture f;
        GSMem::TexturePageCache cache;
        uint32_t random = 0x51375A9Du;
        for (auto& byte : f.vram)
        {
            random ^= random << 13;
            random ^= random >> 17;
            random ^= random << 5;
            byte = static_cast<uint8_t>(random);
        }
        constexpr auto mode = static_cast<GSMem::PixelStorageMode>(Psm);
        constexpr auto extent = GSMem::PixelStorageTraits<mode>::PageExtent();
        uint32_t checked = 0;
        const auto check = [&](uint32_t base, uint32_t bw, uint32_t x, uint32_t y)
        {
            const auto direct = f.backend.ReadVram(Psm, base, bw, x, y);
            const auto cached = GSMem::ReadTexture(cache, f.vram.data(), Psm, base, bw, x, y);
            const auto uncached = GSMem::ReadTextureDirect(f.vram.data(), Psm, base, bw, x, y);
            if (cached != direct || uncached != direct)
            {
                std::ostringstream error;
                error << "PSM=" << unsigned(Psm) << " BP=" << base << " BW=" << bw << " XY=" << x << ',' << y;
                expectEqual(cached, direct, error.str());
                expectEqual(uncached, direct, error.str());
            }
            ++checked;
        };
        // Every local texel, for every 256-byte base offset inside an 8 KiB page.
        for (uint32_t offset = 0; offset < 32; ++offset)
            for (uint32_t y = 0; y < extent.y; ++y)
                for (uint32_t x = 0; x < extent.x; ++x)
                    check(32 + offset, 2, x, y);

        for (uint32_t base : {0u, 31u, 32u, 12160u, 16256u, 16383u})
            for (uint32_t bw : {0u, 1u, 2u, 3u, 7u, 8u, 10u, 63u})
                for (uint32_t y : {0u, 1u, 7u, 8u, 15u, 16u, 31u, 32u, 63u, 64u, 127u, 128u, 255u, 256u, 511u, 512u, 1023u, 2047u})
                    for (uint32_t x : {0u, 1u, 7u, 8u, 15u, 16u, 31u, 32u, 63u, 64u, 127u, 128u, 255u, 256u, 511u, 512u, 1023u, 2047u})
                        check(base, bw, x, y);
        std::cout << checked << " cached/direct comparisons\n";
    }

    void aliasLanes()
    {
        BackendFixture f;
        GSMem::TexturePageCache cache;
        constexpr uint32_t base = 31;
        const auto read = [&](uint32_t psm)
        {
            return GSMem::ReadTexture(cache, f.vram.data(), psm, base, 2, 8, 0);
        };
        f.backend.WriteVram(GS_PSM_CT32, base, 2, 8, 0, 0xAB123456);
        expectEqual(read(GS_PSM_T8H), 0xAB, "8H lane on a crossing page");
        f.backend.WriteVram(GS_PSM_CT24, base, 2, 8, 0, 0x654321);
        expectEqual(read(GS_PSM_CT32), 0xAB123456, "changing PSM does not refresh the physical page");
        cache.Invalidate();
        expectEqual(read(GS_PSM_CT32), 0xAB654321, "CT24 upload preserves alpha");
        f.backend.WriteVram(GS_PSM_T4HL, base, 2, 8, 0, 5);
        expectEqual(read(GS_PSM_T4HL), 11, "low nibble remains cached before flush");
        cache.Invalidate();
        expectEqual(read(GS_PSM_T4HL), 5, "low nibble after flush");
        expectEqual(read(GS_PSM_T4HH), 10, "high nibble preserved");
        expectEqual(read(GS_PSM_CT24), 0x654321, "RGB plane preserved");
    }

    void physicalTagAliases()
    {
        BackendFixture f;
        GSMem::TexturePageCache cache;
        f.backend.WriteVram(GS_PSM_CT32, 32, 2, 0, 0, kRed);
        expectEqual(GSMem::ReadTexture(cache, f.vram.data(), GS_PSM_CT32, 32, 2, 0, 0), kRed, "prime aligned view");
        f.backend.WriteVram(GS_PSM_CT32, 32, 2, 0, 0, kGreen);
        // Both descriptors resolve to the very same physical byte, so this is a hit.
        expectEqual(GSMem::ReadTexture(cache, f.vram.data(), GS_PSM_CT32, 31, 2, 8, 0), kRed, "alias descriptor keeps the same cached bytes");
        cache.Invalidate();
        expectEqual(GSMem::ReadTexture(cache, f.vram.data(), GS_PSM_CT32, 31, 2, 8, 0), kGreen, "alias after flush");
        expectEqual(GSMem::ReadTextureDirect(f.vram.data(), 0x3Fu, 32, 2, 0, 0), 0u, "invalid PSM returns 0");
    }

    void batchUploadAndDecodeParity()
    {
        std::array<uint32_t, 256> pal{};
        for (uint32_t i = 0; i < 256u; ++i)
            pal[i] = 0x80000000u | (i << 16u) | ((255u - i) << 8u) | ((i * 37u) & 0xFFu);

        const uint8_t psms[] = {
            GS_PSM_CT32, GS_PSM_CT24, GS_PSM_CT16, GS_PSM_CT16S,
            GS_PSM_T8, GS_PSM_T4, GS_PSM_T8H, GS_PSM_T4HL, GS_PSM_T4HH,
            GS_PSM_Z32, GS_PSM_Z24, GS_PSM_Z16, GS_PSM_Z16S
        };
        uint32_t rng = 0x13579BDFu;
        auto nextByte = [&]() -> uint8_t {
            rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
            return static_cast<uint8_t>(rng);
        };
        for (uint8_t psm : psms)
        {
            BackendFixture ref, fast;
            for (size_t i = 0; i < ref.vram.size(); ++i)
                ref.vram[i] = fast.vram[i] = nextByte();

            const uint32_t bp = 31u, bw = 4u, dsax = 57u, dsay = 29u, rrw = 141u, rrh = 39u;
            const uint32_t totalPx = rrw * rrh;
            const uint32_t startPx = 19u;
            const uint32_t chunkPx = totalPx - startPx;
            std::vector<uint8_t> payload(chunkPx * 4u);
            for (auto& b : payload) b = nextByte();

            // Reference per-pixel write
            uint32_t col = startPx % rrw, y = dsay + (startPx / rrw);
            for (uint32_t i = 0; i < chunkPx; ++i)
            {
                uint32_t v = 0u;
                if (psm == GS_PSM_CT32 || psm == GS_PSM_Z32) std::memcpy(&v, &payload[i * 4u], 4u);
                else if (psm == GS_PSM_CT24 || psm == GS_PSM_Z24) v = payload[i * 3u] | (payload[i * 3u + 1u] << 8u) | (payload[i * 3u + 2u] << 16u);
                else if (psm == GS_PSM_CT16 || psm == GS_PSM_CT16S || psm == GS_PSM_Z16 || psm == GS_PSM_Z16S) { uint16_t s = 0; std::memcpy(&s, &payload[i * 2u], 2u); v = s; }
                else if (psm == GS_PSM_T8 || psm == GS_PSM_T8H) v = payload[i];
                else { uint8_t b = payload[i >> 1u]; v = (i & 1u) ? ((b >> 4u) & 0xFu) : (b & 0xFu); }
                ref.backend.WriteVram(psm, bp, bw, dsax + col, y, v);
                if (++col == rrw) { col = 0; ++y; }
            }

            uint32_t changed1 = 0u, changed2 = 0u;
            const bool dirty1 = GSMem::WriteHostUploadRect(fast.vram.data(), psm, bp, bw, dsax, dsay, rrw, rrh, startPx, chunkPx, payload.data(), &changed1);
            expectEqual(static_cast<uint32_t>(dirty1 ? 1u : 0u), 1u, "first upload must mark dirty");
            expectEqual(static_cast<uint32_t>(fast.vram == ref.vram ? 1u : 0u), 1u, "batch upload matches per-pixel WriteVram");
            const bool dirty2 = GSMem::WriteHostUploadRect(fast.vram.data(), psm, bp, bw, dsax, dsay, rrw, rrh, startPx, chunkPx, payload.data(), &changed2);
            expectEqual(static_cast<uint32_t>(dirty2 ? 1u : 0u), 0u, "identical re-upload must not mark dirty");
            expectEqual(changed2, 0u, "identical re-upload must report 0 changed pixels");

            // Also verify the outChangedPx == nullptr hot path (includes 2x-unrolled P4 even-offset fast loop).
            BackendFixture refNull, fastNull;
            for (size_t i = 0; i < refNull.vram.size(); ++i)
                refNull.vram[i] = fastNull.vram[i] = nextByte();
            const uint32_t evenStart = 0u, evenPx = rrw * rrh;
            std::vector<uint8_t> payloadNull(evenPx * 4u);
            for (auto& b : payloadNull) b = nextByte();
            for (uint32_t i = 0, c = 0, yy = dsay; i < evenPx; ++i)
            {
                uint32_t v = 0u;
                if (psm == GS_PSM_CT32 || psm == GS_PSM_Z32) std::memcpy(&v, &payloadNull[i * 4u], 4u);
                else if (psm == GS_PSM_CT24 || psm == GS_PSM_Z24) v = payloadNull[i * 3u] | (payloadNull[i * 3u + 1u] << 8u) | (payloadNull[i * 3u + 2u] << 16u);
                else if (psm == GS_PSM_CT16 || psm == GS_PSM_CT16S || psm == GS_PSM_Z16 || psm == GS_PSM_Z16S) { uint16_t s = 0; std::memcpy(&s, &payloadNull[i * 2u], 2u); v = s; }
                else if (psm == GS_PSM_T8 || psm == GS_PSM_T8H) v = payloadNull[i];
                else { uint8_t b = payloadNull[i >> 1u]; v = (i & 1u) ? ((b >> 4u) & 0xFu) : (b & 0xFu); }
                refNull.backend.WriteVram(psm, bp, bw, dsax + c, yy, v);
                if (++c == rrw) { c = 0; ++yy; }
            }
            const bool dirtyNull1 = GSMem::WriteHostUploadRect(fastNull.vram.data(), psm, bp, bw, dsax, dsay, rrw, rrh, evenStart, evenPx, payloadNull.data(), nullptr);
            expectEqual(static_cast<uint32_t>(dirtyNull1 ? 1u : 0u), 1u, "nullptr-count first upload marks dirty");
            expectEqual(static_cast<uint32_t>(fastNull.vram == refNull.vram ? 1u : 0u), 1u, "nullptr-count upload matches WriteVram");
            const bool dirtyNull2 = GSMem::WriteHostUploadRect(fastNull.vram.data(), psm, bp, bw, dsax, dsay, rrw, rrh, evenStart, evenPx, payloadNull.data(), nullptr);
            expectEqual(static_cast<uint32_t>(dirtyNull2 ? 1u : 0u), 0u, "nullptr-count identical re-upload is clean");

            // Decode parity vs ReadTextureDirect
            std::vector<uint8_t> gotRgba(static_cast<size_t>(rrw) * rrh * 4u);
            const bool indexed = (psm == GS_PSM_T8 || psm == GS_PSM_T8H || psm == GS_PSM_T4 || psm == GS_PSM_T4HL || psm == GS_PSM_T4HH);
            const bool decOk = GSMem::DecodeTextureRectToRgba32(fast.vram.data(), psm, bp, bw, dsax, dsay, rrw, rrh, indexed ? pal.data() : nullptr, gotRgba.data());
            expectEqual(static_cast<uint32_t>(decOk ? 1u : 0u), 1u, "DecodeTextureRectToRgba32 succeeded");
            for (uint32_t dy = 0; dy < rrh; ++dy)
            {
                for (uint32_t dx = 0; dx < rrw; ++dx)
                {
                    const uint32_t raw = GSMem::ReadTextureDirect(fast.vram.data(), psm, bp, bw, dsax + dx, dsay + dy);
                    uint32_t expRgba = 0u;
                    if (indexed) expRgba = pal[raw & ((psm == GS_PSM_T4 || psm == GS_PSM_T4HL || psm == GS_PSM_T4HH) ? 0xFu : 0xFFu)];
                    else if (psm == GS_PSM_CT32 || psm == GS_PSM_Z32) expRgba = raw;
                    else if (psm == GS_PSM_CT24 || psm == GS_PSM_Z24) expRgba = raw & 0x00FFFFFFu;
                    else expRgba = (((raw >> 0u) & 0x1Fu) << 3u) | ((((raw >> 5u) & 0x1Fu) << 3u) << 8u) | ((((raw >> 10u) & 0x1Fu) << 3u) << 16u) | ((((raw >> 15u) & 1u) << 7u) << 24u);
                    uint32_t got = 0u;
                    std::memcpy(&got, &gotRgba[(static_cast<size_t>(dy) * rrw + dx) * 4u], 4u);
                    expectEqual(got, expRgba, "batch decode matches ReadTextureDirect");
                }
            }
        }
    }
}

int main(int argc, char** argv)
{
    return run(argc, argv, {
        {"ct32", addressCoverage<GS_PSM_CT32>}, {"ct24", addressCoverage<GS_PSM_CT24>},
        {"ct16", addressCoverage<GS_PSM_CT16>}, {"ct16s", addressCoverage<GS_PSM_CT16S>},
        {"t8", addressCoverage<GS_PSM_T8>}, {"t4", addressCoverage<GS_PSM_T4>},
        {"t8h", addressCoverage<GS_PSM_T8H>}, {"t4hl", addressCoverage<GS_PSM_T4HL>},
        {"t4hh", addressCoverage<GS_PSM_T4HH>}, {"z32", addressCoverage<GS_PSM_Z32>},
        {"z24", addressCoverage<GS_PSM_Z24>}, {"z16", addressCoverage<GS_PSM_Z16>},
        {"z16s", addressCoverage<GS_PSM_Z16S>}, {"alias_lanes", aliasLanes},
        {"physical_tag_aliases", physicalTagAliases}, {"batch_upload_decode_parity", batchUploadAndDecodeParity}
    });
}
