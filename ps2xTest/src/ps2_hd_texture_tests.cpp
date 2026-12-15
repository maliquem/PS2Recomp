#include "MiniTest.h"
#include "runtime/gs/gs_backend.h"
#include "runtime/gs/gs_frontend.h"
#include "runtime/gs/gs_hd_texture_manager.h"
#include "runtime/gs/gs_hd_texture_pack.h"
#include "runtime/gs/gs_texture_key.h"
#include "runtime/gs/gs_types.h"
#include "runtime/gs/gs_vulkan_backend.h"
#include "runtime/gs/ps2_gs_memory.h"
#include "runtime/ps2_memory.h"
#include "ps2_postprocess.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

namespace
{
    namespace fs = std::filesystem;

    struct TempDirGuard
    {
        fs::path dir;
        explicit TempDirGuard(const char *tag)
        {
            const auto tick = std::chrono::steady_clock::now().time_since_epoch().count();
            dir = fs::temp_directory_path() / ("ps2x_hdtex_" + std::string(tag) + "_" + std::to_string(tick));
            std::error_code ec;
            fs::remove_all(dir, ec);
            fs::create_directories(dir, ec);
        }
        ~TempDirGuard()
        {
            std::error_code ec;
            fs::remove_all(dir, ec);
        }
    };

    void pushU32Le(std::vector<uint8_t> &out, uint32_t v)
    {
        out.push_back(static_cast<uint8_t>(v & 0xFFu));
        out.push_back(static_cast<uint8_t>((v >> 8u) & 0xFFu));
        out.push_back(static_cast<uint8_t>((v >> 16u) & 0xFFu));
        out.push_back(static_cast<uint8_t>((v >> 24u) & 0xFFu));
    }

    void pushU32Be(std::vector<uint8_t> &out, uint32_t v)
    {
        out.push_back(static_cast<uint8_t>((v >> 24u) & 0xFFu));
        out.push_back(static_cast<uint8_t>((v >> 16u) & 0xFFu));
        out.push_back(static_cast<uint8_t>((v >> 8u) & 0xFFu));
        out.push_back(static_cast<uint8_t>(v & 0xFFu));
    }

    uint32_t crc32(const uint8_t *data, size_t len)
    {
        uint32_t crc = 0xFFFFFFFFu;
        for (size_t i = 0u; i < len; ++i)
        {
            crc ^= data[i];
            for (int b = 0; b < 8; ++b)
                crc = (crc & 1u) ? ((crc >> 1u) ^ 0xEDB88320u) : (crc >> 1u);
        }
        return crc ^ 0xFFFFFFFFu;
    }

    uint32_t adler32(const uint8_t *data, size_t len)
    {
        uint32_t s1 = 1u, s2 = 0u;
        for (size_t i = 0u; i < len; ++i)
        {
            s1 = (s1 + data[i]) % 65521u;
            s2 = (s2 + s1) % 65521u;
        }
        return (s2 << 16u) | s1;
    }

    void appendPngChunk(std::vector<uint8_t> &png, const char type[4], const std::vector<uint8_t> &payload)
    {
        pushU32Be(png, static_cast<uint32_t>(payload.size()));
        const size_t typePos = png.size();
        png.insert(png.end(), type, type + 4);
        png.insert(png.end(), payload.begin(), payload.end());
        pushU32Be(png, crc32(png.data() + typePos, 4u + payload.size()));
    }

    // Builds a valid uncompressed RGBA PNG of any size via stored deflate blocks.
    std::vector<uint8_t> makeTestPng(uint32_t w, uint32_t h, const std::vector<uint8_t> &rgba)
    {
        std::vector<uint8_t> png = {0x89u, 'P', 'N', 'G', '\r', '\n', 0x1Au, '\n'};
        std::vector<uint8_t> ihdr;
        pushU32Be(ihdr, w);
        pushU32Be(ihdr, h);
        ihdr.push_back(8u); // bit depth
        ihdr.push_back(6u); // RGBA
        ihdr.push_back(0u);
        ihdr.push_back(0u);
        ihdr.push_back(0u);
        appendPngChunk(png, "IHDR", ihdr);

        std::vector<uint8_t> raw;
        raw.reserve(static_cast<size_t>(h) * (1u + static_cast<size_t>(w) * 4u));
        for (uint32_t y = 0u; y < h; ++y)
        {
            raw.push_back(0u); // filter None
            const size_t rowOff = static_cast<size_t>(y) * w * 4u;
            raw.insert(raw.end(), rgba.begin() + static_cast<std::ptrdiff_t>(rowOff),
                       rgba.begin() + static_cast<std::ptrdiff_t>(rowOff + w * 4u));
        }

        std::vector<uint8_t> idat;
        idat.push_back(0x78u);
        idat.push_back(0x01u);
        size_t off = 0u;
        do
        {
            const size_t chunk = std::min<size_t>(raw.size() - off, 65535u);
            const bool finalBlk = (off + chunk >= raw.size());
            const uint16_t rawLen = static_cast<uint16_t>(chunk);
            const uint16_t nlen = static_cast<uint16_t>(~rawLen);
            idat.push_back(finalBlk ? 0x01u : 0x00u);
            idat.push_back(static_cast<uint8_t>(rawLen & 0xFFu));
            idat.push_back(static_cast<uint8_t>(rawLen >> 8u));
            idat.push_back(static_cast<uint8_t>(nlen & 0xFFu));
            idat.push_back(static_cast<uint8_t>(nlen >> 8u));
            if (chunk > 0u)
                idat.insert(idat.end(), raw.begin() + static_cast<std::ptrdiff_t>(off),
                            raw.begin() + static_cast<std::ptrdiff_t>(off + chunk));
            off += chunk;
        } while (off < raw.size());
        pushU32Be(idat, adler32(raw.data(), raw.size()));
        appendPngChunk(png, "IDAT", idat);
        appendPngChunk(png, "IEND", {});
        return png;
    }

    // Builds a valid DX10 BC7_UNORM DDS file with deterministic mip payload (or solid 16-byte block).
    std::vector<uint8_t> makeTestDdsBc7(uint32_t w,
                                        uint32_t h,
                                        uint32_t mipCount,
                                        uint32_t dxgiFormat = 98u,
                                        const std::array<uint8_t, 16> *solidBlock = nullptr)
    {
        std::vector<uint8_t> dds;
        dds.reserve(148u + 4096u);
        // "DDS "
        pushU32Le(dds, 0x20534444u);
        // DDS_HEADER (124 bytes = 31 uint32)
        pushU32Le(dds, 124u);                                  // dwSize
        pushU32Le(dds, 0x1u | 0x2u | 0x4u | 0x1000u | (mipCount > 1u ? 0x20000u : 0u)); // dwFlags
        pushU32Le(dds, h);                                     // dwHeight
        pushU32Le(dds, w);                                     // dwWidth
        pushU32Le(dds, ((w + 3u) / 4u) * 16u);                 // dwPitchOrLinearSize
        pushU32Le(dds, 0u);                                    // dwDepth
        pushU32Le(dds, mipCount);                              // dwMipMapCount
        for (int i = 0; i < 11; ++i)
            pushU32Le(dds, 0u);                                // dwReserved1[11]
        // DDS_PIXELFORMAT (32 bytes = 8 uint32)
        pushU32Le(dds, 32u);                                   // ddspf.dwSize
        pushU32Le(dds, 0x4u);                                  // ddspf.dwFlags = DDPF_FOURCC
        pushU32Le(dds, 0x30315844u);                           // ddspf.dwFourCC = "DX10"
        for (int i = 0; i < 5; ++i)
            pushU32Le(dds, 0u);                                // RGBBitCount + masks
        pushU32Le(dds, 0x1000u | (mipCount > 1u ? 0x400008u : 0u)); // dwCaps
        pushU32Le(dds, 0u);                                    // dwCaps2
        pushU32Le(dds, 0u);                                    // dwCaps3
        pushU32Le(dds, 0u);                                    // dwCaps4
        pushU32Le(dds, 0u);                                    // dwReserved2
        // DDS_HEADER_DXT10 (20 bytes = 5 uint32)
        pushU32Le(dds, dxgiFormat);                            // dxgiFormat
        pushU32Le(dds, 3u);                                    // resourceDimension = TEXTURE2D
        pushU32Le(dds, 0u);                                    // miscFlag
        pushU32Le(dds, 1u);                                    // arraySize
        pushU32Le(dds, 0u);                                    // miscFlags2

        uint32_t mw = w, mh = h;
        for (uint32_t m = 0u; m < mipCount; ++m)
        {
            const size_t blocks = static_cast<size_t>((mw + 3u) / 4u) * ((mh + 3u) / 4u);
            if (solidBlock)
            {
                for (size_t blk = 0u; blk < blocks; ++blk)
                    dds.insert(dds.end(), solidBlock->begin(), solidBlock->end());
            }
            else
            {
                const size_t sliceBytes = blocks * 16u;
                for (size_t b = 0u; b < sliceBytes; ++b)
                    dds.push_back(static_cast<uint8_t>((m * 37u + b) & 0xFFu));
            }
            mw = std::max(1u, mw >> 1u);
            mh = std::max(1u, mh >> 1u);
        }
        return dds;
    }

    std::string hex64(uint64_t v)
    {
        char buf[17]{};
        std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(v));
        return std::string(buf);
    }

    void writeBinaryFile(const fs::path &p, const std::vector<uint8_t> &bytes)
    {
        fs::create_directories(p.parent_path());
        std::ofstream f(p, std::ios::binary | std::ios::trunc);
        f.write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    }

    void writeTextFile(const fs::path &p, const std::string &text)
    {
        fs::create_directories(p.parent_path());
        std::ofstream f(p, std::ios::binary | std::ios::trunc);
        f.write(text.data(), static_cast<std::streamsize>(text.size()));
    }

    void writeClutEntry32(std::vector<uint8_t> &clut1024, uint32_t idx, uint32_t rgba)
    {
        const uint16_t lo = static_cast<uint16_t>(rgba & 0xFFFFu);
        const uint16_t hi = static_cast<uint16_t>(rgba >> 16u);
        const size_t loOff = static_cast<size_t>(idx & 0xFFu) * 2u;
        const size_t hiOff = static_cast<size_t>((idx & 0xFFu) + 256u) * 2u;
        std::memcpy(clut1024.data() + loOff, &lo, sizeof(lo));
        std::memcpy(clut1024.data() + hiOff, &hi, sizeof(hi));
    }

    uint32_t readU32Le(const uint8_t *p)
    {
        uint32_t v = 0u;
        std::memcpy(&v, p, sizeof(v));
        return v;
    }
} // namespace

void register_ps2_hd_texture_tests()
{
    MiniTest::Case("PS2HdTextures", [](TestCase &tc)
    {
        tc.Run("XXH3-64 and PS2T v1 canonical key", [](TestCase &t)
        {
            // Official XXH3_64bits("", 0) test vector.
            t.Equals(ps2gs::xxh3_64("", 0u), uint64_t{0x2d06800538d394c2ULL},
                     "XXH3_64bits empty string vector must match reference");

            std::vector<uint8_t> rgba(16u * 8u * 4u, 0u);
            for (size_t i = 0u; i < rgba.size(); i += 4u)
            {
                rgba[i + 0u] = static_cast<uint8_t>((i / 4u) & 0xFFu);
                rgba[i + 1u] = static_cast<uint8_t>(((i / 4u) * 3u) & 0xFFu);
                rgba[i + 2u] = 0x5Au;
                rgba[i + 3u] = 0x80u;
            }
            const uint64_t k1 = ps2gs::computeCanonicalTextureKey(16u, 8u, rgba.data());
            const uint64_t k2 = ps2gs::computeCanonicalTextureKey(16u, 8u, rgba.data());
            const uint64_t kDiffDim = ps2gs::computeCanonicalTextureKey(8u, 16u, rgba.data());
            t.IsTrue(k1 != 0u && k1 == k2, "PS2T key must be non-zero and deterministic");
            t.IsTrue(kDiffDim != k1, "PS2T key must encode width/height in 16B header");

            rgba[10] ^= 0x01u;
            const uint64_t kDiffPix = ps2gs::computeCanonicalTextureKey(16u, 8u, rgba.data());
            t.IsTrue(kDiffPix != k1, "PS2T key must change on any pixel bit flip");
            t.Equals(ps2gs::computeCanonicalTextureKey(0u, 8u, rgba.data()), uint64_t{0u},
                     "zero width must return 0");
        });

        tc.Run("ps2_128 alpha bijection across 0..128", [](TestCase &t)
        {
            t.Equals(ps2gs::ps2AlphaToDisk(0u), uint8_t{0u}, "0 must map to 0");
            t.Equals(ps2gs::ps2AlphaToDisk(64u), uint8_t{128u}, "64 must map to 128");
            t.Equals(ps2gs::ps2AlphaToDisk(128u), uint8_t{255u}, "128 must map to 255");
            for (uint32_t a = 0u; a <= 128u; ++a)
            {
                const uint8_t disk = ps2gs::ps2AlphaToDisk(static_cast<uint8_t>(a));
                const uint8_t back = ps2gs::diskAlphaToPs2(disk);
                t.Equals(static_cast<uint32_t>(back), a,
                         "ps2AlphaToDisk -> diskAlphaToPs2 must round-trip exact at alpha=" + std::to_string(a));
            }
        });

        tc.Run("VRAM decode matches PS2T canonical rules for CT32/CT24/CT16/T8/T4", [](TestCase &t)
        {
            GSMem::InitLookupTables();
            std::vector<uint8_t> vram(GSMem::MEMORY_SIZE, 0u);
            std::vector<uint8_t> clut(1024u, 0u);
            std::vector<uint8_t> decoded;

            // 1) CT32 4x2 at tbp0=0, tbw=1
            std::vector<uint32_t> expected32 = {
                0x80112233u, 0x40445566u, 0x00778899u, 0xFFAABBCCu,
                0x10203040u, 0x80506070u, 0x80010203u, 0x01FEFDFCu,
            };
            for (uint32_t y = 0u; y < 2u; ++y)
                for (uint32_t x = 0u; x < 4u; ++x)
                    GSMem::WriteCT32(vram.data(), 0u, 1u, x, y, expected32[y * 4u + x]);
            t.IsTrue(ps2gs::decodeVramTextureToCanonicalRgba32(
                         vram.data(), nullptr, 0u, 1u, GS_PSM_CT32, 4u, 2u, GS_PSM_CT32, 0u, 0u, decoded),
                     "CT32 decode must succeed");
            for (size_t i = 0u; i < expected32.size(); ++i)
                t.Equals(readU32Le(decoded.data() + i * 4u), expected32[i], "CT32 pre-TEXA pixel mismatch");

            // 2) CT24 2x2 at tbp0=32, tbw=1 -> canonical A=0 (pre-TEXA)
            GSMem::WriteCT24(vram.data(), 32u, 1u, 0u, 0u, 0x00ABCDEFu);
            GSMem::WriteCT24(vram.data(), 32u, 1u, 1u, 0u, 0xFF123456u);
            GSMem::WriteCT24(vram.data(), 32u, 1u, 0u, 1u, 0x00000000u);
            GSMem::WriteCT24(vram.data(), 32u, 1u, 1u, 1u, 0x80FEDCBAu);
            t.IsTrue(ps2gs::decodeVramTextureToCanonicalRgba32(
                         vram.data(), nullptr, 32u, 1u, GS_PSM_CT24, 2u, 2u, GS_PSM_CT32, 0u, 0u, decoded),
                     "CT24 decode must succeed");
            t.Equals(readU32Le(decoded.data() + 0u), 0x00ABCDEFu, "CT24 pixel 0 A must be 0");
            t.Equals(readU32Le(decoded.data() + 4u), 0x00123456u, "CT24 pixel 1 A must be 0");

            // 3) CT16 2x1 -> rgba5551To8888 (bit15 -> 0x80 in alpha)
            GSMem::WriteCT16(vram.data(), 64u, 1u, 0u, 0u, 0x801Fu); // R=31, A=1 -> 0x800000F8
            GSMem::WriteCT16(vram.data(), 64u, 1u, 1u, 0u, 0x03E0u); // G=31, A=0 -> 0x0000F800
            t.IsTrue(ps2gs::decodeVramTextureToCanonicalRgba32(
                         vram.data(), nullptr, 64u, 1u, GS_PSM_CT16, 2u, 1u, GS_PSM_CT32, 0u, 0u, decoded),
                     "CT16 decode must succeed");
            t.Equals(readU32Le(decoded.data() + 0u), 0x800000F8u, "CT16 pixel 0 mismatch");
            t.Equals(readU32Le(decoded.data() + 4u), 0x0000F800u, "CT16 pixel 1 mismatch");

            // 4) T8 + loaded CLUT (CSM=0, CSA=1 blocks of 16)
            for (uint32_t i = 0u; i < 256u; ++i)
                writeClutEntry32(clut, i, 0x80000000u | (i * 0x010101u));
            GSMem::WriteP8(vram.data(), 96u, 1u, 0u, 0u, 0x08u);
            GSMem::WriteP8(vram.data(), 96u, 1u, 1u, 0u, 0xF5u);
            t.IsTrue(ps2gs::decodeVramTextureToCanonicalRgba32(
                         vram.data(), clut.data(), 96u, 1u, GS_PSM_T8, 2u, 1u, GS_PSM_CT32, 0u, 1u, decoded),
                     "T8 decode must succeed");
            // CSA=1 -> clutBase=16: idx=0x08 -> blk=min(0+16,240)=16, ci=24; idx=0xF5 -> blk=min(0xF0+16,240)=240, ci=245
            t.Equals(readU32Le(decoded.data() + 0u), 0x80181818u, "T8 CSA=1 blk clamp pixel 0");
            t.Equals(readU32Le(decoded.data() + 4u), 0x80F5F5F5u, "T8 CSA=1 blk clamp pixel 1");

            // 5) T4 sub-palettes (CSA = 0..5, like BTLBG/BT_01.BG) produce distinct keys per bank
            writeClutEntry32(clut, 0x03u, 0x80102030u);
            writeClutEntry32(clut, 0x53u, 0x80A0B0C0u);
            GSMem::WriteP4(vram.data(), 128u, 1u, 0u, 0u, 0x03u);
            const uint64_t kCsa0 = ps2gs::computeCanonicalTextureKeyFromVram(
                vram.data(), clut.data(), 128u, 1u, GS_PSM_T4, 1u, 1u, GS_PSM_CT32, 0u, 0u);
            const uint64_t kCsa5 = ps2gs::computeCanonicalTextureKeyFromVram(
                vram.data(), clut.data(), 128u, 1u, GS_PSM_T4, 1u, 1u, GS_PSM_CT32, 0u, 5u);
            t.IsTrue(kCsa0 != 0u && kCsa5 != 0u && kCsa0 != kCsa5,
                     "T4 different CSA banks must yield distinct canonical keys");
        });

        tc.Run("DDS BC7 parser validation", [](TestCase &t)
        {
            ps2gs::DdsBc7Header hdr{};
            std::string err;
            auto good = makeTestDdsBc7(64u, 32u, 7u, 98u);
            t.IsTrue(ps2gs::parseDdsBc7Header(good.data(), good.size(), hdr, &err), "valid 64x32 7-mip BC7 must pass");
            t.Equals(hdr.width, 64u, "DDS width");
            t.Equals(hdr.height, 32u, "DDS height");
            t.Equals(hdr.mipCount, 7u, "DDS mipCount");
            t.Equals(hdr.mips.size(), size_t{7}, "DDS mip slice vector size");
            t.Equals(hdr.mips.back().width, 1u, "last mip width must be 1");
            t.Equals(hdr.mips.back().height, 1u, "last mip height must be 1");

            // Reject sRGB DXGI_FORMAT = 99
            auto badSrgb = makeTestDdsBc7(64u, 32u, 7u, 99u);
            t.IsFalse(ps2gs::parseDdsBc7Header(badSrgb.data(), badSrgb.size(), hdr, &err),
                      "sRGB BC7_UNORM_SRGB (99) must be rejected");

            // Reject non-multiple-of-4
            auto badOdd = makeTestDdsBc7(62u, 32u, 1u, 98u);
            t.IsFalse(ps2gs::parseDdsBc7Header(badOdd.data(), badOdd.size(), hdr, &err),
                      "non-multiple-of-4 DDS BC7 must be rejected");

            // Reject truncated payload
            auto truncated = good;
            truncated.pop_back();
            t.IsFalse(ps2gs::parseDdsBc7Header(truncated.data(), truncated.size(), hdr, &err),
                      "truncated DDS BC7 must be rejected");

            // Reject trailing garbage byte
            auto trailing = good;
            trailing.push_back(0u);
            t.IsFalse(ps2gs::parseDdsBc7Header(trailing.data(), trailing.size(), hdr, &err),
                      "DDS with trailing bytes must be rejected");
        });

        tc.Run("HdTexturePack manifest, decode, security and negative checks", [](TestCase &t)
        {
            TempDirGuard tmp("valid");
            const uint32_t pw = 16u, ph = 16u;
            std::vector<uint8_t> pngPixels(static_cast<size_t>(pw) * ph * 4u, 0u);
            for (size_t i = 0u; i < pngPixels.size(); i += 4u)
            {
                pngPixels[i + 0u] = static_cast<uint8_t>((i * 7u) & 0xFFu);
                pngPixels[i + 1u] = 0x90u;
                pngPixels[i + 2u] = 0x33u;
                pngPixels[i + 3u] = 0xFFu;
            }
            const auto pngBytes = makeTestPng(pw, ph, pngPixels);
            const auto ddsBytes = makeTestDdsBc7(64u, 32u, 7u, 98u);

            const uint64_t kPng = 0x0123456789abcdefULL;
            const uint64_t kDds = 0xfedcba9876543210ULL;
            const std::string hPng = hex64(ps2gs::xxh3_64(pngBytes.data(), pngBytes.size()));
            const std::string hDds = hex64(ps2gs::xxh3_64(ddsBytes.data(), ddsBytes.size()));

            const std::string relPng = "ui/" + hex64(kPng) + ".png";
            const std::string relDds = "mps/scene01/" + hex64(kDds) + ".dds";
            writeBinaryFile(tmp.dir / fs::path(relPng), pngBytes);
            writeBinaryFile(tmp.dir / fs::path(relDds), ddsBytes);

            const std::string packToml =
                "format_version = 1\n"
                "game_id = \"SLUS-20347\"\n"
                "hash = \"ps2t-v1-xxh3-64\"\n"
                "index = \"textures.tsv\"\n"
                "name = \"Unit Test Pack\"\n";
            const std::string validTsv =
                "key\torig_w\torig_h\tscale\tformat\tpsm\talpha_mode\tfile_xxh3\trel_path\n" +
                hex64(kPng) + "\t8\t8\t2\tpng\tct32\tfull_255\t" + hPng + "\t" + relPng + "\n" +
                hex64(kDds) + "\t16\t8\t4\tdds_bc7\tct32\tps2_128\t" + hDds + "\t" + relDds + "\r\n";

            writeTextFile(tmp.dir / "pack.toml", packToml);
            writeTextFile(tmp.dir / "textures.tsv", validTsv);

            ps2gs::HdTexturePack pack;
            const auto okRes = pack.load(tmp.dir, {"SLUS-20347", true});
            t.IsTrue(okRes.ok, "valid PNG + DDS BC7 pack must pass: " + okRes.error);
            t.Equals(okRes.entryCount, size_t{2}, "pack entryCount must be 2");
            t.Equals(okRes.totalFileBytes, static_cast<uint64_t>(pngBytes.size() + ddsBytes.size()),
                     "totalFileBytes mismatch");

            const auto *ePng = pack.find(kPng);
            const auto *eDds = pack.find(kDds);
            t.IsNotNull(ePng, "PNG entry lookup");
            t.IsNotNull(eDds, "DDS entry lookup");

            ps2gs::HdDecodedImage imgPng, imgDds;
            std::string decErr;
            t.IsTrue(pack.decodeEntry(*ePng, imgPng, &decErr), "PNG decodeEntry must succeed: " + decErr);
            t.Equals(imgPng.width, 16u, "decoded PNG width");
            t.Equals(imgPng.height, 16u, "decoded PNG height");
            t.IsTrue(imgPng.data == pngPixels, "decoded PNG RGBA must match original pixels");

            t.IsTrue(pack.decodeEntry(*eDds, imgDds, &decErr), "DDS BC7 decodeEntry must succeed: " + decErr);
            t.Equals(imgDds.width, 64u, "decoded DDS width");
            t.Equals(imgDds.height, 32u, "decoded DDS height");
            t.Equals(imgDds.mipCount, 7u, "decoded DDS mipCount");
            t.Equals(imgDds.data.size(), ddsBytes.size() - ps2gs::kDdsBc7HeaderBytes, "DDS payload size");

            // Wrong game_id
            const auto badGame = pack.load(tmp.dir, {"SLUS-99999", true});
            t.IsFalse(badGame.ok, "wrong expectedGameId must fail");
            t.IsTrue(pack.empty(), "failed load must clear previous entries");

            // Traversal '..' and backslash
            std::string dummyErr;
            t.IsFalse(ps2gs::isSafeRelativePackPath("../evil.png", &dummyErr), "'..' must be rejected");
            t.IsFalse(ps2gs::isSafeRelativePackPath("a\\b.png", &dummyErr), "backslash must be rejected");
            t.IsFalse(ps2gs::isSafeRelativePackPath("C:a.png", &dummyErr), "drive colon must be rejected");

            // Duplicate key
            const std::string dupKeyTsv =
                "key\torig_w\torig_h\tscale\tformat\tpsm\talpha_mode\tfile_xxh3\trel_path\n" +
                hex64(kPng) + "\t8\t8\t2\tpng\tct32\tfull_255\t" + hPng + "\tui/a.png\n" +
                hex64(kPng) + "\t8\t8\t2\tpng\tct32\tfull_255\t" + hPng + "\tui/b.png\n";
            writeBinaryFile(tmp.dir / "ui/a.png", pngBytes);
            writeBinaryFile(tmp.dir / "ui/b.png", pngBytes);
            writeTextFile(tmp.dir / "textures.tsv", dupKeyTsv);
            t.IsFalse(pack.load(tmp.dir, {"SLUS-20347", false}).ok, "duplicate key must fail");

            // Case-insensitive path collision
            const std::string dupPathTsv =
                "key\torig_w\torig_h\tscale\tformat\tpsm\talpha_mode\tfile_xxh3\trel_path\n" +
                hex64(kPng) + "\t8\t8\t2\tpng\tct32\tfull_255\t" + hPng + "\tui/Tex.png\n" +
                hex64(kDds) + "\t8\t8\t2\tpng\tct32\tfull_255\t" + hPng + "\tui/tex.png\n";
            writeTextFile(tmp.dir / "textures.tsv", dupPathTsv);
            t.IsFalse(pack.load(tmp.dir, {"SLUS-20347", false}).ok, "case-insensitive path collision must fail");

            // Non-multiple-of-4 DDS BC7
            const std::string oddDdsTsv =
                "key\torig_w\torig_h\tscale\tformat\tpsm\talpha_mode\tfile_xxh3\trel_path\n" +
                hex64(kDds) + "\t15\t8\t2\tdds_bc7\tct32\tps2_128\t" + hDds + "\t" + relDds + "\n";
            writeTextFile(tmp.dir / "textures.tsv", oddDdsTsv);
            t.IsFalse(pack.load(tmp.dir, {"SLUS-20347", false}).ok, "30x16 dds_bc7 must fail %4 check");

            // Hash mismatch
            const std::string badHashTsv =
                "key\torig_w\torig_h\tscale\tformat\tpsm\talpha_mode\tfile_xxh3\trel_path\n" +
                hex64(kPng) + "\t8\t8\t2\tpng\tct32\tfull_255\t0000000000000000\t" + relPng + "\n";
            writeTextFile(tmp.dir / "textures.tsv", badHashTsv);
            t.IsFalse(pack.load(tmp.dir, {"SLUS-20347", true}).ok, "file_xxh3 mismatch must fail");

            // Dimension mismatch (manifest says 32x32, PNG is 16x16)
            const std::string badDimTsv =
                "key\torig_w\torig_h\tscale\tformat\tpsm\talpha_mode\tfile_xxh3\trel_path\n" +
                hex64(kPng) + "\t16\t16\t2\tpng\tct32\tfull_255\t" + hPng + "\t" + relPng + "\n";
            writeTextFile(tmp.dir / "textures.tsv", badDimTsv);
            t.IsFalse(pack.load(tmp.dir, {"SLUS-20347", true}).ok, "PNG dimension mismatch must fail");

            // Corrupt DDS payload size (header mismatch)
            auto corruptDds = ddsBytes;
            corruptDds.pop_back();
            const std::string hCorruptDds = hex64(ps2gs::xxh3_64(corruptDds.data(), corruptDds.size()));
            writeBinaryFile(tmp.dir / "mps/scene01/bad.dds", corruptDds);
            const std::string badDdsTsv =
                "key\torig_w\torig_h\tscale\tformat\tpsm\talpha_mode\tfile_xxh3\trel_path\n" +
                hex64(kDds) + "\t16\t8\t4\tdds_bc7\tct32\tps2_128\t" + hCorruptDds + "\tmps/scene01/bad.dds\n";
            writeTextFile(tmp.dir / "textures.tsv", badDdsTsv);
            t.IsFalse(pack.load(tmp.dir, {"SLUS-20347", true}).ok, "corrupt DDS length must fail");

            // Symlink rejection (when OS permits creating symlinks without elevation)
            std::error_code symEc;
            const fs::path symTarget = tmp.dir / fs::path(relPng);
            const fs::path symLinkPath = tmp.dir / "ui/link.png";
            fs::create_symlink(symTarget, symLinkPath, symEc);
            if (!symEc)
            {
                const std::string symTsv =
                    "key\torig_w\torig_h\tscale\tformat\tpsm\talpha_mode\tfile_xxh3\trel_path\n" +
                    hex64(kPng) + "\t8\t8\t2\tpng\tct32\tfull_255\t" + hPng + "\tui/link.png\n";
                writeTextFile(tmp.dir / "textures.tsv", symTsv);
                t.IsFalse(pack.load(tmp.dir, {"SLUS-20347", true}).ok, "symlink inside pack must be rejected");
            }
        });

        tc.Run("GSTexFilter parsing, anisotropy clamping and GS forwarding", [](TestCase &t)
        {
            const struct { const char *input; GSTexFilter expected; const char *canon; } kCases[] = {
                {"ps2", GSTexFilter::Ps2, "ps2"},
                {"PS2", GSTexFilter::Ps2, "ps2"},
                {"nearest", GSTexFilter::Nearest, "nearest"},
                {"bilinear", GSTexFilter::Bilinear, "bilinear"},
                {"Sharp_Bilinear", GSTexFilter::SharpBilinear, "sharp_bilinear"},
                {"bicubic", GSTexFilter::Bicubic, "bicubic"},
                {"jinc2", GSTexFilter::Jinc2, "jinc2"},
                {"XBR", GSTexFilter::Xbr, "xbr"},
                {"unknown", GSTexFilter::Ps2, "ps2"},
                {"", GSTexFilter::Ps2, "ps2"},
            };
            for (const auto &c : kCases)
            {
                const GSTexFilter f = gsTexFilterByName(c.input);
                t.Equals(static_cast<int>(f), static_cast<int>(c.expected),
                         std::string("filter parse mismatch for ") + c.input);
                t.Equals(std::string(gsTexFilterName(f)), std::string(c.canon),
                         std::string("filter canon mismatch for ") + c.input);
            }

            t.Equals(gsClampAnisotropy(0), 1u, "aniso 0 -> 1");
            t.Equals(gsClampAnisotropy(1), 1u, "aniso 1 -> 1");
            t.Equals(gsClampAnisotropy(2), 2u, "aniso 2 -> 2");
            t.Equals(gsClampAnisotropy(3), 2u, "aniso 3 -> 2");
            t.Equals(gsClampAnisotropy(4), 4u, "aniso 4 -> 4");
            t.Equals(gsClampAnisotropy(7), 4u, "aniso 7 -> 4");
            t.Equals(gsClampAnisotropy(8), 8u, "aniso 8 -> 8");
            t.Equals(gsClampAnisotropy(12), 8u, "aniso 12 -> 8");
            t.Equals(gsClampAnisotropy(16), 16u, "aniso 16 -> 16");
            t.Equals(gsClampAnisotropy(32), 16u, "aniso 32 -> 16");

            GS gs;
            t.Equals(static_cast<int>(gs.textureFilter()), static_cast<int>(GSTexFilter::Ps2),
                     "default GS textureFilter must be Ps2");
            t.Equals(gs.textureAnisotropy(), 1u, "default GS textureAnisotropy must be 1");
            t.IsFalse(gs.hdTexturesEnabled(), "default GS hdTexturesEnabled must be false");

            gs.setTextureFilter(GSTexFilter::Bicubic, 12u);
            t.Equals(static_cast<int>(gs.textureFilter()), static_cast<int>(GSTexFilter::Bicubic),
                     "GS::setTextureFilter must store filter");
            t.Equals(gs.textureAnisotropy(), 8u, "GS::setTextureFilter must clamp anisotropy");

            TempDirGuard gidTmp("gs_gameid");
            const std::vector<uint8_t> png = makeTestPng(8u, 8u, std::vector<uint8_t>(8u * 8u * 4u, 255u));
            const std::string keyHex = hex64(0x1122334455667788ull);
            const std::string hHex = hex64(ps2gs::xxh3_64(png.data(), png.size()));
            writeBinaryFile(gidTmp.dir / "tex.png", png);
            writeTextFile(gidTmp.dir / "pack.toml",
                          "format_version = 1\ngame_id = \"SLUS-20347\"\nhash = \"ps2t-v1-xxh3-64\"\nindex = \"textures.tsv\"\n");
            writeTextFile(gidTmp.dir / "textures.tsv",
                          "key\torig_w\torig_h\tscale\tformat\tpsm\talpha_mode\tfile_xxh3\trel_path\n" +
                              keyHex + "\t4\t4\t2\tpng\tct32\tfull_255\t" + hHex + "\ttex.png\n");
            auto vkOwned = GSVulkanBackend::CreateIfAvailable();
            if (vkOwned)
            {
                std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
                PS2Memory mem;
                t.IsTrue(mem.initialize(), "memory initialize should succeed");
                gs.init(vram.data(), static_cast<uint32_t>(vram.size()), &mem.gs(), &mem.gsRegMutex());
                gs.setRasterBackend(std::move(vkOwned));
                gs.setHdGameId("SLUS-20347");
                gs.setHdTextures(true, gidTmp.dir.string(), "");
                t.IsTrue(gs.hdTexturesEnabled(), "setHdTextures with empty gameId must reuse setHdGameId");
                t.Equals(gs.hdTextureCount(), size_t{1}, "pack matching preserved gameId must load");
                gs.setHdTextures(false, "", "");
                gs.setRasterBackend(nullptr);
            }
        });

        auto runGpuHdReplacementTest = [](TestCase &t, bool useBc7, uint32_t bc7Mips) {
            auto vkOwned = GSVulkanBackend::CreateIfAvailable();
            if (!vkOwned || !vkOwned->HardwareRasterAvailable())
                return;

            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            PS2Memory mem;
            t.IsTrue(mem.initialize(), "memory initialize should succeed");

            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), &mem.gs(), &mem.gsRegMutex());
            GSVulkanBackend *vk = vkOwned.get();
            gs.setRasterBackend(std::move(vkOwned));
            gs.setRenderScale(2u, GSScaleMode::Hardware);

            // Upload a 16x8 solid blue (R=0, G=0, B=255, A=128) CT32 texture at tbp0=0x1900 (page 200).
            constexpr uint32_t kTexW = 16u, kTexH = 8u;
            std::vector<uint8_t> blueRgba(kTexW * kTexH * 4u, 0u);
            for (size_t i = 0u; i < blueRgba.size(); i += 4u)
            {
                blueRgba[i + 0u] = 0u;
                blueRgba[i + 1u] = 0u;
                blueRgba[i + 2u] = 255u;
                blueRgba[i + 3u] = 128u;
            }
            const uint64_t canonicalKey = ps2gs::computeCanonicalTextureKey(kTexW, kTexH, blueRgba.data());
            t.IsTrue(canonicalKey != 0u, "canonical key must be non-zero");

            const uint64_t bitblt = (0x1900ull << 32) | (1ull << 48) | (uint64_t(GS_PSM_CT32) << 56);
            gs.uploadImageNative(bitblt, 0ull, uint64_t(kTexW) | (uint64_t(kTexH) << 32), 0ull,
                                 blueRgba.data(), static_cast<uint32_t>(blueRgba.size()));

            auto drawTexturedSprite = [&]() {
                gs.writeRegister(GS_REG_FRAME_1, (70ull) | (10ull << 16) | (uint64_t(GS_PSM_CT32) << 24));
                gs.writeRegister(GS_REG_ZBUF_1, (140ull) | (uint64_t(GS_PSM_Z24) << 24) | (1ull << 32));
                gs.writeRegister(GS_REG_SCISSOR_1, (639ull << 16) | (223ull << 48));
                gs.writeRegister(GS_REG_XYOFFSET_1, 0ull);
                gs.writeRegister(GS_REG_TEST_1, (1ull << 16) | (1ull << 17)); // ZTE=1, ZTST=ALWAYS, ATE=0
                gs.writeRegister(GS_REG_CLAMP_1, 5ull);                      // CLAMP on both U and V
                gs.writeRegister(GS_REG_TEX1_1, 0ull);                       // Nearest
                // TEX0: tbp0=0x1900, tbw=1, psm=CT32, tw=4 (16), th=3 (8), tcc=1, tfx=1 (DECAL)
                const uint64_t tex0 = 0x1900ull | (1ull << 14) | (uint64_t(GS_PSM_CT32) << 20) |
                                      (4ull << 26) | (3ull << 30) | (1ull << 34) | (1ull << 35);
                gs.writeRegister(GS_REG_TEX0_1, tex0);
                gs.writeRegister(GS_REG_PRIM, 6ull | (1ull << 4) | (1ull << 8)); // SPRITE | TME | FST
                gs.writeRegister(GS_REG_RGBAQ, 0x80808080ull | (0x3F800000ull << 32));
                gs.writeRegister(GS_REG_UV, 0ull);
                gs.writeRegister(GS_REG_XYZ2, 0ull);
                gs.writeRegister(GS_REG_UV, (16ull << 4) | ((8ull << 4) << 16));
                gs.writeRegister(GS_REG_XYZ2, (64ull << 4) | ((64ull << 4) << 16));
            };

            GSPresentationRequest req{};
            req.pmode = (1ull << 1) | (1ull << 2) | (0x80ull << 8); // EN2=1, CRTMD=1, ALP=0x80
            req.smode2 = 1ull;
            req.dispfb2 = 70ull | (10ull << 9) | (uint64_t(GS_PSM_CT32) << 15);
            req.display2 = 636ull | (32ull << 12) | (3ull << 23) | (2559ull << 32) | (223ull << 44);

            // Baseline: HD OFF -> draws original blue sprite.
            t.IsTrue(gs.clearFramebufferContext(0u, 0x80000000u), "clear must succeed");
            drawTexturedSprite();
            const PresentationFrame baseFrame = vk->Present(req);
            const size_t sampleOff = (size_t(16u) * baseFrame.width + 16u) * 4u;
            const bool baseOk = static_cast<bool>(baseFrame) && baseFrame.width > 16u &&
                                baseFrame.pixels.size() > sampleOff + 3u;
            t.IsTrue(baseOk, "baseline present must succeed");
            if (baseOk)
            {
                const uint8_t *basePx = baseFrame.pixels.data() + sampleOff;
                t.IsTrue(basePx[0] < 8u && basePx[1] < 8u && basePx[2] > 240u,
                         "baseline sprite pixel must be blue before HD replacement");
            }

            // Prepare 2x (32x16) solid green PNG or BC7 DDS pack replacing canonicalKey.
            TempDirGuard tmp(useBc7 ? "gpu_hd_bc7" : "gpu_hd_png");
            constexpr uint32_t kHdW = 32u, kHdH = 16u;
            std::vector<uint8_t> hdBytes;
            if (useBc7)
            {
                // BC7 Mode 6 constant block (R=0, G=254, B=0, A=254) with 5 mip levels (32x16..2x1, testing <4 mips).
                std::array<uint8_t, 16> greenBlock{};
                const uint64_t lo64 = (1ull << 6u) | (0x3FFFull << 21u) | (0x3FFFull << 49u);
                std::memcpy(greenBlock.data(), &lo64, sizeof(lo64));
                hdBytes = makeTestDdsBc7(kHdW, kHdH, bc7Mips, 98u, &greenBlock);
            }
            else
            {
                std::vector<uint8_t> greenPixels(kHdW * kHdH * 4u, 0u);
                for (size_t i = 0u; i < greenPixels.size(); i += 4u)
                {
                    greenPixels[i + 1u] = 255u;
                    greenPixels[i + 3u] = 255u;
                }
                hdBytes = makeTestPng(kHdW, kHdH, greenPixels);
            }

            const std::string keyHex = hex64(canonicalKey);
            const std::string fileHash = hex64(ps2gs::xxh3_64(hdBytes.data(), hdBytes.size()));
            const std::string ext = useBc7 ? ".dds" : ".png";
            const std::string fmt = useBc7 ? "dds_bc7" : "png";
            const std::string relPath = "sprites/" + keyHex + ext;
            writeBinaryFile(tmp.dir / fs::path(relPath), hdBytes);
            writeTextFile(tmp.dir / "pack.toml",
                          "format_version = 1\ngame_id = \"SLUS-20347\"\nhash = \"ps2t-v1-xxh3-64\"\nindex = \"textures.tsv\"\n");
            writeTextFile(tmp.dir / "textures.tsv",
                          "key\torig_w\torig_h\tscale\tformat\tpsm\talpha_mode\tfile_xxh3\trel_path\n" +
                              keyHex + "\t16\t8\t2\t" + fmt + "\tct32\tfull_255\t" + fileHash + "\t" + relPath + "\n");

            gs.setHdTextures(true, tmp.dir.string(), "SLUS-20347");
            t.IsTrue(gs.hdTexturesEnabled(), "hdTexturesEnabled must be true");
            t.Equals(gs.hdTextureCount(), size_t{1}, "hdTextureCount must be 1");

            // Draw until async worker finishes decoding and GPU uploads the green HD texture.
            bool swappedToGreen = false;
            for (int attempt = 0; attempt < 25; ++attempt)
            {
                gs.clearFramebufferContext(0u, 0x80000000u);
                drawTexturedSprite();
                const PresentationFrame f = vk->Present(req);
                if (f && f.width > 16u && f.pixels.size() > (size_t(16u) * f.width + 16u) * 4u + 3u)
                {
                    const uint8_t *px = f.pixels.data() + (size_t(16u) * f.width + 16u) * 4u;
                    if (px[0] < 8u && px[1] > 240u && px[2] < 8u)
                    {
                        swappedToGreen = true;
                        break;
                    }
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            t.IsTrue(swappedToGreen, "GPU output must swap from blue 1x texture to green 2x HD texture");

            std::vector<uint32_t> scaledPixels;
            const bool readOk = vk->ReadScaledForTests(GS_PSM_CT32, 70u * 32u, 10u, 64u, 64u, scaledPixels) &&
                                scaledPixels.size() > (33u * 128u + 33u);
            t.IsTrue(readOk, "ReadScaledForTests must succeed");
            if (readOk)
            {
                const uint32_t sub11 = scaledPixels[(33u * 128u) + 33u];
                t.IsTrue((sub11 & 0xFFu) < 8u && ((sub11 >> 8u) & 0xFFu) > 240u && ((sub11 >> 16u) & 0xFFu) < 8u,
                         "2x scaled subsample must also contain HD green");
            }

            // Also verify hoisted vHd0..vHd3 + specialized fast BC7/RGBA kTexKind (1/5) + kPrimKind=1 (triangle)
            // + gsWrapFloatFast REPEAT wrap with negative and >1.0 STQ coordinates.
            gs.clearFramebufferContext(0u, 0x80000000u);
            gs.writeRegister(GS_REG_CLAMP_1, 0ull);       // REPEAT on U and V
            gs.writeRegister(GS_REG_TEX1_1, 1ull << 5);   // MMAG=1 (linear -> fast kTexKind 1/5)
            gs.writeRegister(GS_REG_PRIM, 3ull | (1ull << 4)); // TRIANGLE | TME (STQ)
            auto packST = [](float s, float tv) -> uint64_t {
                uint32_t sb = 0u, tb = 0u;
                std::memcpy(&sb, &s, 4u);
                std::memcpy(&tb, &tv, 4u);
                return uint64_t(sb) | (uint64_t(tb) << 32);
            };
            gs.writeRegister(GS_REG_RGBAQ, 0x80808080ull | (0x3F800000ull << 32));
            gs.writeRegister(GS_REG_ST, packST(-1.25f, -1.25f));
            gs.writeRegister(GS_REG_XYZ2, (64ull << 4) | ((0ull << 4) << 16));
            gs.writeRegister(GS_REG_ST, packST(2.25f, -1.25f));
            gs.writeRegister(GS_REG_XYZ2, (128ull << 4) | ((0ull << 4) << 16));
            gs.writeRegister(GS_REG_ST, packST(-1.25f, 2.25f));
            gs.writeRegister(GS_REG_XYZ2, (64ull << 4) | ((64ull << 4) << 16));
            const PresentationFrame triFrame = vk->Present(req);
            const uint32_t triScale = (triFrame.width >= 1280u) ? 2u : 1u;
            const size_t triOff = (size_t(16u * triScale) * triFrame.width + size_t(80u * triScale)) * 4u;
            const bool triOk = static_cast<bool>(triFrame) && triFrame.width > 80u * triScale &&
                               triFrame.pixels.size() > triOff + 3u;
            t.IsTrue(triOk, "HD REPEAT-wrapped bilinear triangle present must succeed");
            if (triOk)
            {
                const uint8_t *tpx = triFrame.pixels.data() + triOff;
                t.IsTrue(tpx[0] < 8u && tpx[1] > 240u && tpx[2] < 8u,
                         "HD fast-path specialized triangle with REPEAT wrap must render HD green (got " +
                             std::to_string(tpx[0]) + "," + std::to_string(tpx[1]) + "," + std::to_string(tpx[2]) + ")");
            }

            gs.setHdTextures(false, "", "");
            gs.setRasterBackend(nullptr);
        };

        tc.Run("Real Vulkan HD PNG replacement end-to-end", [&](TestCase &t) { runGpuHdReplacementTest(t, false, 1u); });

        tc.Run("Real Vulkan HD DDS BC7 replacement end-to-end", [&](TestCase &t) { runGpuHdReplacementTest(t, true, 5u); });

        tc.Run("All 7 GSTexFilter modes and anisotropy smoke on real Vulkan GPU", [](TestCase &t)
        {
            auto vkOwned = GSVulkanBackend::CreateIfAvailable();
            if (!vkOwned || !vkOwned->HardwareRasterAvailable())
                return;

            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            PS2Memory mem;
            t.IsTrue(mem.initialize(), "memory initialize should succeed");

            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), &mem.gs(), &mem.gsRegMutex());
            GSVulkanBackend *vk = vkOwned.get();
            gs.setRasterBackend(std::move(vkOwned));
            gs.setRenderScale(2u, GSScaleMode::Hardware);

            // Diagonal step texture (upper-left blue, lower-right red) so Bilinear/Bicubic/Jinc2/xBR visibly differ from Nearest.
            constexpr uint32_t kTexW = 16u, kTexH = 16u;
            std::vector<uint8_t> diagTex(kTexW * kTexH * 4u, 0u);
            for (uint32_t y = 0u; y < kTexH; ++y)
            {
                for (uint32_t x = 0u; x < kTexW; ++x)
                {
                    const size_t off = (static_cast<size_t>(y) * kTexW + x) * 4u;
                    const bool upperLeft = (x + y) < kTexW;
                    diagTex[off + 0u] = upperLeft ? 20u : 230u;
                    diagTex[off + 1u] = 20u;
                    diagTex[off + 2u] = upperLeft ? 230u : 20u;
                    diagTex[off + 3u] = 128u;
                }
            }
            const uint64_t bitblt = (0x1900ull << 32) | (1ull << 48) | (uint64_t(GS_PSM_CT32) << 56);
            gs.uploadImageNative(bitblt, 0ull, uint64_t(kTexW) | (uint64_t(kTexH) << 32), 0ull,
                                 diagTex.data(), static_cast<uint32_t>(diagTex.size()));

            GSPresentationRequest req{};
            req.pmode = (1ull << 1) | (1ull << 2) | (0x80ull << 8); // EN2=1, CRTMD=1, ALP=0x80
            req.smode2 = 1ull;
            req.dispfb2 = 70ull | (10ull << 9) | (uint64_t(GS_PSM_CT32) << 15);
            req.display2 = 636ull | (32ull << 12) | (3ull << 23) | (2559ull << 32) | (223ull << 44);

            std::array<PresentationFrame, 7> frames{};
            for (int f = 0; f <= 6; ++f)
            {
                const auto filter = static_cast<GSTexFilter>(f);
                gs.setTextureFilter(filter, 16u);
                gs.clearFramebufferContext(0u, 0x80000000u);
                gs.writeRegister(GS_REG_FRAME_1, (70ull) | (10ull << 16) | (uint64_t(GS_PSM_CT32) << 24));
                gs.writeRegister(GS_REG_ZBUF_1, (140ull) | (uint64_t(GS_PSM_Z24) << 24) | (1ull << 32));
                gs.writeRegister(GS_REG_SCISSOR_1, (639ull << 16) | (223ull << 48));
                gs.writeRegister(GS_REG_XYOFFSET_1, 0ull);
                gs.writeRegister(GS_REG_TEST_1, (1ull << 16) | (1ull << 17));
                gs.writeRegister(GS_REG_CLAMP_1, 5ull);
                gs.writeRegister(GS_REG_TEX1_1, (1ull << 5) | (1ull << 6)); // LINEAR
                const uint64_t tex0 = 0x1900ull | (1ull << 14) | (uint64_t(GS_PSM_CT32) << 20) |
                                      (4ull << 26) | (4ull << 30) | (1ull << 34) | (1ull << 35);
                gs.writeRegister(GS_REG_TEX0_1, tex0);
                gs.writeRegister(GS_REG_PRIM, 6ull | (1ull << 4) | (1ull << 8));
                gs.writeRegister(GS_REG_RGBAQ, 0x80808080ull | (0x3F800000ull << 32));
                gs.writeRegister(GS_REG_UV, 0ull);
                gs.writeRegister(GS_REG_XYZ2, 0ull);
                gs.writeRegister(GS_REG_UV, (16ull << 4) | ((16ull << 4) << 16));
                gs.writeRegister(GS_REG_XYZ2, (64ull << 4) | ((64ull << 4) << 16));

                frames[static_cast<size_t>(f)] = vk->Present(req);
                const PresentationFrame &frame = frames[static_cast<size_t>(f)];
                const size_t pxOff = (size_t(4u) * frame.width + 4u) * 4u;
                const bool frameOk = static_cast<bool>(frame) && frame.width > 64u && frame.height > 64u &&
                                     frame.pixels.size() > pxOff + 3u;
                t.IsTrue(frameOk, std::string("Present failed for filter ") + gsTexFilterName(filter));
                if (frameOk)
                {
                    const uint8_t *px = frame.pixels.data() + pxOff;
                    t.IsTrue(px[2] > 200u, std::string("Top-left filtered output must be blue for ") + gsTexFilterName(filter));
                }
            }

            auto countDiffVsNearest = [&](int filterIdx) -> size_t {
                const PresentationFrame &nearFrame = frames[1];
                const PresentationFrame &otherFrame = frames[static_cast<size_t>(filterIdx)];
                if (!nearFrame || !otherFrame || nearFrame.width != otherFrame.width ||
                    nearFrame.pixels.size() != otherFrame.pixels.size())
                    return 0u;
                size_t diffs = 0u;
                const uint32_t limW = std::min<uint32_t>(128u, nearFrame.width);
                const uint32_t limH = std::min<uint32_t>(128u, nearFrame.height);
                for (uint32_t y = 0u; y < limH; ++y)
                {
                    for (uint32_t x = 0u; x < limW; ++x)
                    {
                        const size_t off = (static_cast<size_t>(y) * nearFrame.width + x) * 4u;
                        const int dr = std::abs(int(nearFrame.pixels[off + 0u]) - int(otherFrame.pixels[off + 0u]));
                        const int db = std::abs(int(nearFrame.pixels[off + 2u]) - int(otherFrame.pixels[off + 2u]));
                        if (dr > 10 || db > 10)
                            ++diffs;
                    }
                }
                return diffs;
            };
            t.IsTrue(countDiffVsNearest(static_cast<int>(GSTexFilter::Bilinear)) > 0u,
                     "Bilinear must visibly interpolate diagonal step vs Nearest");
            t.IsTrue(countDiffVsNearest(static_cast<int>(GSTexFilter::Bicubic)) > 0u,
                     "Bicubic must visibly interpolate diagonal step vs Nearest");
            t.IsTrue(countDiffVsNearest(static_cast<int>(GSTexFilter::Jinc2)) > 0u,
                     "Jinc2 must visibly interpolate diagonal step vs Nearest");
            t.IsTrue(countDiffVsNearest(static_cast<int>(GSTexFilter::Xbr)) > 0u,
                     "xBR must visibly blend diagonal corners vs Nearest");

            gs.setTextureFilter(GSTexFilter::Ps2, 1u);
            gs.setRasterBackend(nullptr);
        });

        tc.Run("GsHdTextureManager requeueCompleted, evictLayer and shutdown lifecycle", [](TestCase &t)
        {
            TempDirGuard tmp("mgr_life");
            const uint64_t key1 = ps2gs::computeCanonicalTextureKey(2u, 2u, std::vector<uint8_t>(16u, 0x80u).data());
            const uint64_t key2 = ps2gs::computeCanonicalTextureKey(2u, 2u, std::vector<uint8_t>(16u, 0x40u).data());
            const auto png1 = makeTestPng(4u, 4u, std::vector<uint8_t>(4u * 4u * 4u, 200u));
            const auto png2 = makeTestPng(4u, 4u, std::vector<uint8_t>(4u * 4u * 4u, 100u));
            writeBinaryFile(tmp.dir / "a.png", png1);
            writeBinaryFile(tmp.dir / "b.png", png2);
            writeTextFile(tmp.dir / "pack.toml",
                          "format_version = 1\ngame_id = \"SLUS-20347\"\nhash = \"ps2t-v1-xxh3-64\"\nindex = \"textures.tsv\"\n");
            writeTextFile(tmp.dir / "textures.tsv",
                          "key\torig_w\torig_h\tscale\tformat\tpsm\talpha_mode\tfile_xxh3\trel_path\n" +
                              hex64(key1) + "\t2\t2\t2\tpng\tct32\tfull_255\t" + hex64(ps2gs::xxh3_64(png1.data(), png1.size())) + "\ta.png\n" +
                              hex64(key2) + "\t2\t2\t2\tpng\tct32\tfull_255\t" + hex64(ps2gs::xxh3_64(png2.data(), png2.size())) + "\tb.png\n");

            ps2gs::GsHdTextureManager mgr;
            t.IsTrue(mgr.configure(true, tmp.dir.string(), "SLUS-20347"), "manager configure must succeed");
            t.Equals(mgr.lookupOrRequest(key1), int32_t{0}, "first request must be pending");
            t.Equals(mgr.lookupOrRequest(key2), int32_t{0}, "second request must be pending");

            std::vector<ps2gs::CompletedHdImage> done;
            for (int i = 0; i < 100 && done.size() < 2u; ++i)
            {
                std::vector<ps2gs::CompletedHdImage> chunk;
                mgr.drainCompleted(chunk, 8u, 1024u * 1024u);
                for (auto &c : chunk)
                    done.push_back(std::move(c));
                if (done.size() < 2u)
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            t.Equals(done.size(), size_t{2}, "worker must decode both queued items");

            std::vector<ps2gs::CompletedHdImage> retry;
            if (done.size() == 2u)
            {
                mgr.markResident(done[0].key, 10u, 0u, false);
                retry.push_back(std::move(done[1]));
                mgr.requeueCompleted(retry);
                t.Equals(mgr.lookupResident(done[0].key), int32_t{10}, "marked item must be resident");
                t.Equals(mgr.lookupOrRequest(done[1].key), int32_t{0}, "requeued item must remain pending");

                std::vector<ps2gs::CompletedHdImage> redrained;
                mgr.drainCompleted(redrained, 8u, 1024u * 1024u);
                t.Equals(redrained.size(), size_t{1}, "requeueCompleted must return unconsumed item to queue front");
                mgr.markResident(redrained[0].key, 11u, 1u, false);
                t.Equals(mgr.lookupResident(redrained[0].key), int32_t{11}, "requeued item marked resident");

                mgr.evictLayer(0u, true);
                t.Equals(mgr.lookupResident(done[0].key), int32_t{10}, "evictLayer must ignore wrong format pool");
                mgr.evictLayer(0u, false);
                t.Equals(mgr.lookupResident(done[0].key), int32_t{0}, "evictLayer must evict matching layer+pool");
                t.Equals(mgr.lookupResident(redrained[0].key), int32_t{11}, "evictLayer must keep other layer resident");
            }
            mgr.shutdown();
            t.IsFalse(mgr.active(), "shutdown must deactivate manager");
        });

        tc.Run("Decode rejects tampered PNG IHDR before decode and load rejects overlong TSV line", [](TestCase &t)
        {
            TempDirGuard tmp("sec_ihdr");
            // Spoofed 33-byte PNG header claiming 20000x20000 (> kHdPackMaxDim = 8192).
            std::vector<uint8_t> spoofPng = {0x89u, 'P', 'N', 'G', '\r', '\n', 0x1Au, '\n'};
            pushU32Be(spoofPng, 13u);
            spoofPng.insert(spoofPng.end(), {'I', 'H', 'D', 'R'});
            pushU32Be(spoofPng, 20000u);
            pushU32Be(spoofPng, 20000u);
            spoofPng.insert(spoofPng.end(), {8u, 6u, 0u, 0u, 0u, 0u, 0u, 0u, 0u});
            writeBinaryFile(tmp.dir / "spoof.png", spoofPng);

            const std::string keyHex = hex64(0xCAFEBABEDEADBEEFull);
            const std::string hashHex = hex64(ps2gs::xxh3_64(spoofPng.data(), spoofPng.size()));
            writeTextFile(tmp.dir / "pack.toml",
                          "format_version = 1\ngame_id = \"SLUS-20347\"\nhash = \"ps2t-v1-xxh3-64\"\nindex = \"textures.tsv\"\n");
            writeTextFile(tmp.dir / "textures.tsv",
                          "key\torig_w\torig_h\tscale\tformat\tpsm\talpha_mode\tfile_xxh3\trel_path\n" +
                              keyHex + "\t4\t4\t2\tpng\tct32\tfull_255\t" + hashHex + "\tspoof.png\n");

            ps2gs::HdTexturePack pack;
            const auto res = pack.load(tmp.dir, {"SLUS-20347", false});
            t.IsTrue(res.ok, "verifyFiles=false load must open valid manifest");
            const auto *entry = pack.find(0xCAFEBABEDEADBEEFull);
            t.IsNotNull(entry, "entry must exist before decodeEntry");
            if (entry)
            {
                ps2gs::HdDecodedImage img{};
                std::string err;
                t.IsFalse(pack.decodeEntry(*entry, img, &err),
                          "decodeEntry must reject tampered IHDR > MAX_DIM before full PNG decode");
            }

            // Overlong TSV line (> 8192 bytes without newline) must fail bounded line read.
            writeTextFile(tmp.dir / "textures.tsv",
                          "key\torig_w\torig_h\tscale\tformat\tpsm\talpha_mode\tfile_xxh3\trel_path\n" +
                              std::string(9000u, 'a'));
            const auto longRes = pack.load(tmp.dir, {"SLUS-20347", false});
            t.IsFalse(longRes.ok, "overlong TSV line must be rejected cleanly");
        });

        tc.Run("GsHdTextureManager isSameLoadedPack, pickEvictionLayer LRU and buffered TSV edges", [](TestCase &t)
        {
            TempDirGuard tmp("mgr_lru");
            const uint64_t key1 = ps2gs::computeCanonicalTextureKey(2u, 2u, std::vector<uint8_t>(16u, 0x11u).data());
            const uint64_t key2 = ps2gs::computeCanonicalTextureKey(2u, 2u, std::vector<uint8_t>(16u, 0x22u).data());
            const uint64_t key3 = ps2gs::computeCanonicalTextureKey(2u, 2u, std::vector<uint8_t>(16u, 0x33u).data());
            const auto png1 = makeTestPng(4u, 4u, std::vector<uint8_t>(4u * 4u * 4u, 150u));
            const auto png2 = makeTestPng(4u, 4u, std::vector<uint8_t>(4u * 4u * 4u, 210u));
            const auto png3 = makeTestPng(4u, 4u, std::vector<uint8_t>(4u * 4u * 4u, 240u));
            writeBinaryFile(tmp.dir / "a.png", png1);
            writeBinaryFile(tmp.dir / "b.png", png2);
            writeBinaryFile(tmp.dir / "c.png", png3);
            writeTextFile(tmp.dir / "pack.toml",
                          "format_version = 1\ngame_id = \"SLUS-20347\"\nhash = \"ps2t-v1-xxh3-64\"\nindex = \"textures.tsv\"\n");
            // Exercise CRLF line endings, blank lines, and no trailing newline on final row.
            const std::string tsvCrlf =
                "key\torig_w\torig_h\tscale\tformat\tpsm\talpha_mode\tfile_xxh3\trel_path\r\n"
                "\r\n" +
                hex64(key1) + "\t2\t2\t2\tpng\tct32\tfull_255\t" + hex64(ps2gs::xxh3_64(png1.data(), png1.size())) + "\ta.png\r\n" +
                hex64(key2) + "\t2\t2\t2\tpng\tct32\tfull_255\t" + hex64(ps2gs::xxh3_64(png2.data(), png2.size())) + "\tb.png\r\n" +
                hex64(key3) + "\t2\t2\t2\tpng\tct32\tfull_255\t" + hex64(ps2gs::xxh3_64(png3.data(), png3.size())) + "\tc.png";
            writeBinaryFile(tmp.dir / "textures.tsv", std::vector<uint8_t>(tsvCrlf.begin(), tsvCrlf.end()));

            ps2gs::GsHdTextureManager mgr;
            t.IsTrue(mgr.configure(true, tmp.dir.string(), ""), "configure with empty gameId must succeed");
            t.Equals(mgr.entryCount(), size_t{3}, "buffered TSV must load CRLF/no-EOF-newline entries");
            t.IsTrue(mgr.isSameLoadedPack(tmp.dir.string(), ""), "same dir + empty gameId must match");
            t.IsTrue(mgr.isSameLoadedPack(tmp.dir.string(), "SLUS-20347"), "same dir + matching gameId must match");
            t.IsFalse(mgr.isSameLoadedPack(tmp.dir.string(), "SLUS-99999"), "mismatched gameId must not match");

            mgr.markResident(key1, 10u, 0u, true);
            mgr.markResident(key2, 11u, 1u, true, false, 0xFF00u, false);
            uint8_t layerTag = 0u;
            t.Equals(mgr.lookupResident(key1, &layerTag), int32_t{10}, "key1 must remain resident on layer 0");
            t.Equals(layerTag, uint8_t{0xE0u}, "lookupResident must pack valid+Bc7+bleed+layer0 tag by default");
            t.Equals(static_cast<uint8_t>(layerTag & 0xCFu), uint8_t{0xC0u}, "eviction tag mask 0xCF must ignore linear-bleed bit");
            t.Equals(mgr.lookupResident(key2, &layerTag), int32_t{11}, "key2 must remain resident on layer 1");
            t.Equals(layerTag, uint8_t{0xC1u}, "lookupResident must clear bleed bit when hasLinearAlphaBleed=false");
            t.Equals(static_cast<uint8_t>(layerTag & 0xCFu), uint8_t{0xC1u}, "eviction tag mask 0xCF must match layer1 without bleed bit");
            t.Equals(mgr.pickEvictionLayer(true, 4u, 2u), uint32_t{3}, "untouched layer 3 must evict before touched layers");

            // Add key3 on layer 3 -> layer 1 must now be oldest between {0,1,3} while curLayer=2.
            mgr.markResident(key3, 12u, 3u, true);
            t.Equals(mgr.lookupResident(key1), int32_t{10}, "touch key1 layer 0");
            t.Equals(mgr.pickEvictionLayer(true, 4u, 2u), uint32_t{1}, "LRU layer 1 must be oldest between {0,1,3}");

            // Touching layer 1 via cache-hit bitmask must make layer 3 oldest.
            mgr.touchLayersMask(1u << 1u, 0u);
            t.Equals(mgr.pickEvictionLayer(true, 4u, 2u), uint32_t{3}, "layer 3 must be oldest after layer 1 touchLayersMask");

            // Empty layers (2,3 excluded by nonEmptyMask=0b0011) must be skipped, falling back to non-empty curLayer only if needed.
            t.Equals(mgr.pickEvictionLayer(true, 4u, 0u, 0b0011u), uint32_t{1}, "must skip empty layers 2,3 and pick non-empty layer 1");
            t.Equals(mgr.pickEvictionLayer(true, 4u, 1u, 0b0010u), uint32_t{1}, "must pick curLayer when it is the only non-empty layer");
            mgr.shutdown();
        });

        tc.Run("Real Vulkan HD BlockMask page sharing and GPU vs Host CLUT invalidation", [](TestCase &t)
        {
            auto vkOwned = GSVulkanBackend::CreateIfAvailable();
            if (!vkOwned || !vkOwned->HardwareRasterAvailable())
                return;

            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            PS2Memory mem;
            t.IsTrue(mem.initialize(), "memory initialize should succeed");

            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), &mem.gs(), &mem.gsRegMutex());
            GSVulkanBackend *vk = vkOwned.get();
            gs.setRasterBackend(std::move(vkOwned));
            gs.setRenderScale(2u, GSScaleMode::Hardware);

            // Texture A: 16x8 solid blue CT32 at page 200 (tbp0=0x1900 -> blocks 0,1).
            constexpr uint32_t kTexW = 16u, kTexH = 8u;
            std::vector<uint8_t> blueRgba(kTexW * kTexH * 4u, 0u);
            for (size_t i = 0u; i < blueRgba.size(); i += 4u)
            {
                blueRgba[i + 2u] = 255u;
                blueRgba[i + 3u] = 128u;
            }
            const uint64_t keyA = ps2gs::computeCanonicalTextureKey(kTexW, kTexH, blueRgba.data());
            gs.uploadImageNative((0x1900ull << 32) | (1ull << 48) | (uint64_t(GS_PSM_CT32) << 56),
                                 0ull, uint64_t(kTexW) | (uint64_t(kTexH) << 32), 0ull,
                                 blueRgba.data(), static_cast<uint32_t>(blueRgba.size()));

            // Texture B: 16x8 T8 index-1 at tbp0=0x1A00 with CLUT at cbp=0x1B00 (entry 1 = magenta) -> resolves keyB.
            std::vector<uint8_t> idxTex(kTexW * kTexH, 1u);
            std::vector<uint8_t> clutHost(16u * 16u * 4u, 0u);
            clutHost[4u + 0u] = 255u;
            clutHost[4u + 2u] = 255u;
            clutHost[4u + 3u] = 128u;
            gs.uploadImageNative((0x1A00ull << 32) | (2ull << 48) | (uint64_t(GS_PSM_T8) << 56),
                                 0ull, uint64_t(kTexW) | (uint64_t(kTexH) << 32), 0ull,
                                 idxTex.data(), static_cast<uint32_t>(idxTex.size()));
            gs.uploadImageNative((0x1B00ull << 32) | (1ull << 48) | (uint64_t(GS_PSM_CT32) << 56),
                                 0ull, 16ull | (16ull << 32), 0ull,
                                 clutHost.data(), static_cast<uint32_t>(clutHost.size()));
            std::vector<uint8_t> magRgba(kTexW * kTexH * 4u, 0u);
            for (size_t i = 0u; i < magRgba.size(); i += 4u)
            {
                magRgba[i + 0u] = 255u;
                magRgba[i + 2u] = 255u;
                magRgba[i + 3u] = 128u;
            }
            const uint64_t keyB = ps2gs::computeCanonicalTextureKey(kTexW, kTexH, magRgba.data());

            TempDirGuard tmp("gpu_block_clut");
            std::vector<uint8_t> greenPixels(32u * 16u * 4u, 0u);
            for (size_t i = 0u; i < greenPixels.size(); i += 4u)
            {
                greenPixels[i + 1u] = 255u;
                greenPixels[i + 3u] = 255u;
            }
            const auto greenPng = makeTestPng(32u, 16u, greenPixels);
            const std::string pngHash = hex64(ps2gs::xxh3_64(greenPng.data(), greenPng.size()));
            writeBinaryFile(tmp.dir / "green_a.png", greenPng);
            writeBinaryFile(tmp.dir / "green_b.png", greenPng);
            writeTextFile(tmp.dir / "pack.toml",
                          "format_version = 1\ngame_id = \"SLUS-20347\"\nhash = \"ps2t-v1-xxh3-64\"\nindex = \"textures.tsv\"\n");
            writeTextFile(tmp.dir / "textures.tsv",
                          "key\torig_w\torig_h\tscale\tformat\tpsm\talpha_mode\tfile_xxh3\trel_path\n" +
                              hex64(keyA) + "\t16\t8\t2\tpng\tct32\tfull_255\t" + pngHash + "\tgreen_a.png\n" +
                              hex64(keyB) + "\t16\t8\t2\tpng\tt8\tfull_255\t" + pngHash + "\tgreen_b.png\n");
            gs.setHdTextures(true, tmp.dir.string(), "SLUS-20347");
            vk->SetSeparateUiMode(GSSeparateUiMode::Off);
            const uint32_t vramA = vk->ReadVram(GS_PSM_CT32, 0x1900u, 1u, 0u, 0u);
            const uint32_t vramC = vk->ReadVram(GS_PSM_CT32, 0x1B00u, 1u, 1u, 0u);
            t.Equals(vramA, 0x80FF0000u, "VRAM texA pixel(0,0) must be blue");
            t.Equals(vramC, 0x80FF00FFu, "VRAM CLUT entry(1,0) must be magenta");

            auto drawSolid = [&](uint64_t fbp, uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint32_t rgba) {
                gs.writeRegister(GS_REG_FRAME_1, fbp | (1ull << 16) | (uint64_t(GS_PSM_CT32) << 24));
                gs.writeRegister(GS_REG_ZBUF_1, (140ull) | (uint64_t(GS_PSM_Z24) << 24) | (1ull << 32));
                gs.writeRegister(GS_REG_SCISSOR_1, (uint64_t(x0) << 0) | (uint64_t(x1 - 1u) << 16) |
                                                       (uint64_t(y0) << 32) | (uint64_t(y1 - 1u) << 48));
                gs.writeRegister(GS_REG_XYOFFSET_1, 0ull);
                gs.writeRegister(GS_REG_TEST_1, (1ull << 16) | (1ull << 17));
                gs.writeRegister(GS_REG_PRIM, 6ull);
                gs.writeRegister(GS_REG_RGBAQ, uint64_t(rgba) | (0x3F800000ull << 32));
                gs.writeRegister(GS_REG_XYZ2, (uint64_t(x0) << 4) | ((uint64_t(y0) << 4) << 16));
                gs.writeRegister(GS_REG_XYZ2, (uint64_t(x1) << 4) | ((uint64_t(y1) << 4) << 16));
            };
            auto drawTex = [&](uint64_t tex0) {
                gs.writeRegister(GS_REG_FRAME_1, (70ull) | (10ull << 16) | (uint64_t(GS_PSM_CT32) << 24));
                gs.writeRegister(GS_REG_ZBUF_1, (140ull) | (uint64_t(GS_PSM_Z24) << 24) | (1ull << 32));
                gs.writeRegister(GS_REG_SCISSOR_1, (639ull << 16) | (223ull << 48));
                gs.writeRegister(GS_REG_XYOFFSET_1, 0ull);
                gs.writeRegister(GS_REG_TEST_1, (1ull << 16) | (1ull << 17));
                gs.writeRegister(GS_REG_CLAMP_1, 5ull);
                gs.writeRegister(GS_REG_TEX1_1, 0ull);
                gs.writeRegister(GS_REG_TEX0_1, tex0);
                gs.writeRegister(GS_REG_PRIM, 6ull | (1ull << 4) | (1ull << 8));
                gs.writeRegister(GS_REG_RGBAQ, 0x80808080ull | (0x3F800000ull << 32));
                gs.writeRegister(GS_REG_UV, 0ull);
                gs.writeRegister(GS_REG_XYZ2, 0ull);
                gs.writeRegister(GS_REG_UV, (16ull << 4) | ((8ull << 4) << 16));
                gs.writeRegister(GS_REG_XYZ2, (64ull << 4) | ((64ull << 4) << 16));
            };
            GSPresentationRequest req{};
            req.pmode = (1ull << 1) | (1ull << 2) | (0x80ull << 8);
            req.smode2 = 1ull;
            req.dispfb2 = 70ull | (10ull << 9) | (uint64_t(GS_PSM_CT32) << 15);
            req.display2 = 636ull | (32ull << 12) | (3ull << 23) | (2559ull << 32) | (223ull << 44);
            auto presentPixel = [&](auto &&fn) {
                gs.writeRegister(GS_REG_FRAME_1, (70ull) | (10ull << 16) | (uint64_t(GS_PSM_CT32) << 24));
                gs.writeRegister(GS_REG_SCISSOR_1, (639ull << 16) | (223ull << 48));
                gs.clearFramebufferContext(0u, 0x80000000u);
                fn();
                const PresentationFrame f = vk->Present(req);
                if (!f || f.width <= 16u || f.pixels.size() <= (size_t(16u) * f.width + 16u) * 4u + 3u)
                    return std::array<uint8_t, 3>{0u, 0u, 0u};
                const uint8_t *px = f.pixels.data() + (size_t(16u) * f.width + 16u) * 4u;
                return std::array<uint8_t, 3>{px[0], px[1], px[2]};
            };
            auto isGreen = [](std::array<uint8_t, 3> c) { return c[0] < 8u && c[1] > 240u && c[2] < 8u; };
            auto isYellow = [](std::array<uint8_t, 3> c) { return c[0] > 240u && c[1] > 240u && c[2] < 8u; };

            const uint64_t tex0A = 0x1900ull | (1ull << 14) | (uint64_t(GS_PSM_CT32) << 20) |
                                   (4ull << 26) | (3ull << 30) | (1ull << 34) | (1ull << 35);
            // GPU draw into blocks 8,9 (y=16..23) of page 200 leaves blocks 0,1 (y=0..7) HD-eligible.
            bool sawGreenDisjoint = false;
            std::array<uint8_t, 3> lastPxA{};
            for (int i = 0; i < 25 && !sawGreenDisjoint; ++i)
            {
                lastPxA = presentPixel([&] {
                    drawSolid(200ull, 0u, 16u, 16u, 24u, 0x8000FFFFu);
                    drawTex(tex0A);
                });
                sawGreenDisjoint = isGreen(lastPxA);
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            t.IsTrue(sawGreenDisjoint, "GPU draw on disjoint blocks of page 200 must keep texture A HD (got " +
                                           std::to_string(lastPxA[0]) + "," + std::to_string(lastPxA[1]) + "," +
                                           std::to_string(lastPxA[2]) + ")");

            // GPU draw directly over blocks 0,1 (y=0..7) of page 200 must skip HD and show GPU yellow.
            t.IsTrue(isYellow(presentPixel([&] {
                         drawSolid(200ull, 0u, 0u, 16u, 8u, 0x8000FFFFu);
                         drawTex(tex0A);
                     })),
                     "GPU draw overlapping texture A blocks must skip HD and fall back to GPU yellow");

            // Host-CLUT T8 texture B resolves HD green; GPU-written CLUT skips HD -> yellow; host restore recovers HD green.
            const uint64_t tex0B = 0x1A00ull | (2ull << 14) | (uint64_t(GS_PSM_T8) << 20) |
                                   (4ull << 26) | (3ull << 30) | (1ull << 34) | (1ull << 35) |
                                   (0x1B00ull << 37) | (1ull << 61);
            bool sawGreenB = false;
            std::array<uint8_t, 3> lastPxB{};
            for (int i = 0; i < 25 && !sawGreenB; ++i)
            {
                lastPxB = presentPixel([&] { drawTex(tex0B); });
                sawGreenB = isGreen(lastPxB);
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            t.IsTrue(sawGreenB, "Host CLUT T8 texture B must resolve HD green (got " +
                                    std::to_string(lastPxB[0]) + "," + std::to_string(lastPxB[1]) + "," +
                                    std::to_string(lastPxB[2]) + ")");
            t.IsTrue(isYellow(presentPixel([&] {
                         drawSolid(216ull, 0u, 0u, 16u, 16u, 0x8000FFFFu);
                         drawTex(tex0B);
                     })),
                     "LoadClut on GPU-written CLUT page 216 must skip HD without stall and render GPU yellow");
            gs.uploadImageNative((0x1B00ull << 32) | (1ull << 48) | (uint64_t(GS_PSM_CT32) << 56),
                                 0ull, 16ull | (16ull << 32), 0ull,
                                 clutHost.data(), static_cast<uint32_t>(clutHost.size()));
            t.IsTrue(isGreen(presentPixel([&] { drawTex(tex0B); })),
                     "Host CLUT restore + LoadClut must restore HD green");

            gs.setHdTextures(false, "", "");
            gs.setRasterBackend(nullptr);
        });

        tc.Run("Real Vulkan hdRgba keeps >=3 2048x2048 PNGs resident simultaneously without eviction", [](TestCase &t)
        {
            auto vkOwned = GSVulkanBackend::CreateIfAvailable();
            if (!vkOwned || !vkOwned->HardwareRasterAvailable())
                return;

            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            PS2Memory mem;
            t.IsTrue(mem.initialize(), "memory initialize should succeed");

            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), &mem.gs(), &mem.gsRegMutex());
            GSVulkanBackend *vk = vkOwned.get();
            gs.setRasterBackend(std::move(vkOwned));
            gs.setRenderScale(2u, GSScaleMode::Hardware);

            // 16x16 @ scale 128 => 2048x2048 (+16px pad = 2064x2064), forcing 1 4K layer per texture.
            constexpr uint32_t kOrig = 16u;
            constexpr uint32_t kHd = 2048u;
            const std::array<uint32_t, 3> pages = {0x1900u, 0x1920u, 0x1940u};
            const std::array<std::array<uint8_t, 3>, 3> hdColors = {{{255u, 0u, 0u}, {0u, 255u, 0u}, {0u, 0u, 255u}}};

            TempDirGuard tmp("gpu_hdrgba_layers");
            std::string tsv = "key\torig_w\torig_h\tscale\tformat\tpsm\talpha_mode\tfile_xxh3\trel_path\n";
            for (size_t i = 0u; i < 3u; ++i)
            {
                std::vector<uint8_t> vramTex(kOrig * kOrig * 4u, static_cast<uint8_t>(10u + i * 20u));
                for (size_t p = 3u; p < vramTex.size(); p += 4u)
                    vramTex[p] = 128u;
                const uint64_t key = ps2gs::computeCanonicalTextureKey(kOrig, kOrig, vramTex.data());
                gs.uploadImageNative((uint64_t(pages[i]) << 32) | (1ull << 48) | (uint64_t(GS_PSM_CT32) << 56),
                                     0ull, uint64_t(kOrig) | (uint64_t(kOrig) << 32), 0ull,
                                     vramTex.data(), static_cast<uint32_t>(vramTex.size()));

                std::vector<uint8_t> hdPx(kHd * kHd * 4u, 0u);
                for (size_t p = 0u; p < hdPx.size(); p += 4u)
                {
                    hdPx[p + 0u] = hdColors[i][0];
                    hdPx[p + 1u] = hdColors[i][1];
                    hdPx[p + 2u] = hdColors[i][2];
                    hdPx[p + 3u] = 255u;
                }
                const auto png = makeTestPng(kHd, kHd, hdPx);
                const std::string rel = "t" + std::to_string(i) + ".png";
                writeBinaryFile(tmp.dir / rel, png);
                tsv += hex64(key) + "\t16\t16\t128\tpng\tct32\tfull_255\t" +
                       hex64(ps2gs::xxh3_64(png.data(), png.size())) + "\t" + rel + "\n";
            }
            writeTextFile(tmp.dir / "pack.toml",
                          "format_version = 1\ngame_id = \"SLUS-20347\"\nhash = \"ps2t-v1-xxh3-64\"\nindex = \"textures.tsv\"\n");
            writeTextFile(tmp.dir / "textures.tsv", tsv);
            gs.setHdTextures(true, tmp.dir.string(), "SLUS-20347");
            vk->SetSeparateUiMode(GSSeparateUiMode::Off);

            auto drawSlot = [&](size_t i, uint32_t x0) {
                const uint64_t tex0 = uint64_t(pages[i]) | (1ull << 14) | (uint64_t(GS_PSM_CT32) << 20) |
                                      (4ull << 26) | (4ull << 30) | (1ull << 34) | (1ull << 35);
                gs.writeRegister(GS_REG_TEX0_1, tex0);
                gs.writeRegister(GS_REG_PRIM, 6ull | (1ull << 4) | (1ull << 8));
                gs.writeRegister(GS_REG_RGBAQ, 0x80808080ull | (0x3F800000ull << 32));
                gs.writeRegister(GS_REG_UV, 0ull);
                gs.writeRegister(GS_REG_XYZ2, (uint64_t(x0) << 4) | (0ull << 16));
                gs.writeRegister(GS_REG_UV, (16ull << 4) | ((16ull << 4) << 16));
                gs.writeRegister(GS_REG_XYZ2, (uint64_t(x0 + 32u) << 4) | ((64ull << 4) << 16));
            };
            GSPresentationRequest req{};
            req.pmode = (1ull << 1) | (1ull << 2) | (0x80ull << 8);
            req.smode2 = 1ull;
            req.dispfb2 = 70ull | (10ull << 9) | (uint64_t(GS_PSM_CT32) << 15);
            req.display2 = 636ull | (32ull << 12) | (3ull << 23) | (2559ull << 32) | (223ull << 44);

            bool allThreeResident = false;
            for (int f = 0; f < 30 && !allThreeResident; ++f)
            {
                gs.writeRegister(GS_REG_FRAME_1, (70ull) | (10ull << 16) | (uint64_t(GS_PSM_CT32) << 24));
                gs.writeRegister(GS_REG_ZBUF_1, (140ull) | (uint64_t(GS_PSM_Z24) << 24) | (1ull << 32));
                gs.writeRegister(GS_REG_SCISSOR_1, (639ull << 16) | (223ull << 48));
                gs.writeRegister(GS_REG_XYOFFSET_1, 0ull);
                gs.writeRegister(GS_REG_TEST_1, (1ull << 16) | (1ull << 17));
                gs.writeRegister(GS_REG_CLAMP_1, 5ull);
                gs.writeRegister(GS_REG_TEX1_1, 0ull);
                gs.clearFramebufferContext(0u, 0x80000000u);
                for (size_t i = 0u; i < 3u; ++i)
                    drawSlot(i, static_cast<uint32_t>(i * 32u));
                const PresentationFrame pf = vk->Present(req);
                if (pf && pf.width > 100u && pf.height > 20u)
                {
                    auto pxAt = [&](uint32_t x) {
                        const uint32_t sx = x * pf.width / 640u;
                        const uint32_t sy = 16u * pf.height / 224u;
                        const uint8_t *p = pf.pixels.data() + (size_t(sy) * pf.width + sx) * 4u;
                        return std::array<uint8_t, 3>{p[0], p[1], p[2]};
                    };
                    const auto c0 = pxAt(16u), c1 = pxAt(48u), c2 = pxAt(80u);
                    if (c0[0] > 240u && c0[1] < 8u && c0[2] < 8u &&
                        c1[1] > 240u && c1[0] < 8u && c1[2] < 8u &&
                        c2[2] > 240u && c2[0] < 8u && c2[1] < 8u)
                        allThreeResident = true;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            t.IsTrue(allThreeResident, "all three 2048x2048 RGBA PNGs must stay resident across >=3 hdRgba layers without eviction");

            gs.setHdTextures(false, "", "");
            gs.setRasterBackend(nullptr);
        });

        tc.Run("Real Vulkan HD PS2 !linear cutout avoids dark edge bleed", [](TestCase &t)
        {
            auto vkOwned = GSVulkanBackend::CreateIfAvailable();
            if (!vkOwned || !vkOwned->HardwareRasterAvailable())
                return;

            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            PS2Memory mem;
            t.IsTrue(mem.initialize(), "memory initialize should succeed");

            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), &mem.gs(), &mem.gsRegMutex());
            GSVulkanBackend *vk = vkOwned.get();
            gs.setRasterBackend(std::move(vkOwned));
            gs.setRenderScale(2u, GSScaleMode::Hardware);
            gs.setTextureFilter(GSTexFilter::Ps2, 16u);

            // Left half opaque green (0,255,0,128), right half transparent black (0,0,0,0).
            constexpr uint32_t kTexW = 16u, kTexH = 8u;
            std::vector<uint8_t> src(kTexW * kTexH * 4u, 0u);
            std::vector<uint8_t> hdPx(32u * 16u * 4u, 0u);
            for (uint32_t y = 0u; y < kTexH; ++y)
                for (uint32_t x = 0u; x < 8u; ++x)
                {
                    const size_t o = (size_t(y) * kTexW + x) * 4u;
                    src[o + 1u] = 255u;
                    src[o + 3u] = 128u;
                }
            for (uint32_t y = 0u; y < 16u; ++y)
                for (uint32_t x = 0u; x < 16u; ++x)
                {
                    const size_t o = (size_t(y) * 32u + x) * 4u;
                    hdPx[o + 1u] = 255u;
                    hdPx[o + 3u] = 255u;
                }
            const uint64_t key = ps2gs::computeCanonicalTextureKey(kTexW, kTexH, src.data());
            gs.uploadImageNative((0x1900ull << 32) | (1ull << 48) | (uint64_t(GS_PSM_CT32) << 56),
                                 0ull, uint64_t(kTexW) | (uint64_t(kTexH) << 32), 0ull,
                                 src.data(), static_cast<uint32_t>(src.size()));

            TempDirGuard tmp("gpu_cutout");
            const auto hdPng = makeTestPng(32u, 16u, hdPx);
            writeBinaryFile(tmp.dir / "cut.png", hdPng);
            writeTextFile(tmp.dir / "pack.toml",
                          "format_version = 1\ngame_id = \"SLUS-20347\"\nhash = \"ps2t-v1-xxh3-64\"\nindex = \"textures.tsv\"\n");
            writeTextFile(tmp.dir / "textures.tsv",
                          "key\torig_w\torig_h\tscale\tformat\tpsm\talpha_mode\tfile_xxh3\trel_path\n" +
                              hex64(key) + "\t16\t8\t2\tpng\tct32\tps2_128\t" +
                              hex64(ps2gs::xxh3_64(hdPng.data(), hdPng.size())) + "\tcut.png\n");
            gs.setHdTextures(true, tmp.dir.string(), "SLUS-20347");

            GSPresentationRequest req{};
            req.pmode = (1ull << 1) | (1ull << 2) | (0x80ull << 8);
            req.smode2 = 1ull;
            req.dispfb2 = 70ull | (10ull << 9) | (uint64_t(GS_PSM_CT32) << 15);
            req.display2 = 636ull | (32ull << 12) | (3ull << 23) | (2559ull << 32) | (223ull << 44);
            const uint64_t tex0 = 0x1900ull | (1ull << 14) | (uint64_t(GS_PSM_CT32) << 20) |
                                  (4ull << 26) | (3ull << 30) | (1ull << 34) | (1ull << 35);

            bool verified = false;
            uint32_t lastW = 0u, lastH = 0u;
            size_t lastG = 0u, lastB = 0u, lastD = 0u;
            std::array<uint8_t, 3> pLeft{}, pRight{};
            for (int i = 0; i < 25; ++i)
            {
                gs.writeRegister(GS_REG_FRAME_1, (70ull) | (10ull << 16) | (uint64_t(GS_PSM_CT32) << 24));
                gs.writeRegister(GS_REG_SCISSOR_1, (639ull << 16) | (223ull << 48));
                gs.clearFramebufferContext(0u, 0x80FF0000u); // bright blue background
                gs.writeRegister(GS_REG_ZBUF_1, (140ull) | (uint64_t(GS_PSM_Z24) << 24) | (1ull << 32));
                gs.writeRegister(GS_REG_XYOFFSET_1, 0ull);
                // ATE=1, ATST=GREATER(6), AREF=0, AFAIL=KEEP(0), ZTE=1, ZTST=ALWAYS(1)
                gs.writeRegister(GS_REG_TEST_1, 1ull | (6ull << 1) | (1ull << 16) | (1ull << 17));
                gs.writeRegister(GS_REG_CLAMP_1, 5ull);
                gs.writeRegister(GS_REG_TEX1_1, 0ull); // !linear
                gs.writeRegister(GS_REG_TEX0_1, tex0);
                gs.writeRegister(GS_REG_PRIM, 6ull | (1ull << 4) | (1ull << 8));
                gs.writeRegister(GS_REG_RGBAQ, 0x80808080ull | (0x3F800000ull << 32));
                gs.writeRegister(GS_REG_UV, (4u) | (4u << 16));
                gs.writeRegister(GS_REG_XYZ2, 0ull);
                gs.writeRegister(GS_REG_UV, (16ull << 4) | ((8ull << 4) << 16));
                gs.writeRegister(GS_REG_XYZ2, (64ull << 4) | ((64ull << 4) << 16));

                const PresentationFrame f = vk->Present(req);
                lastW = f.width;
                lastH = f.height;
                if (f && f.width >= 128u && f.height >= 40u)
                {
                    pLeft = {f.pixels[(size_t(32u) * f.width + 16u) * 4u + 0u],
                             f.pixels[(size_t(32u) * f.width + 16u) * 4u + 1u],
                             f.pixels[(size_t(32u) * f.width + 16u) * 4u + 2u]};
                    pRight = {f.pixels[(size_t(32u) * f.width + 100u) * 4u + 0u],
                              f.pixels[(size_t(32u) * f.width + 100u) * 4u + 1u],
                              f.pixels[(size_t(32u) * f.width + 100u) * 4u + 2u]};
                    size_t greens = 0u, blues = 0u, darkSeams = 0u;
                    for (uint32_t x = 4u; x < 124u; ++x)
                    {
                        const uint8_t *px = f.pixels.data() + (size_t(32u) * f.width + x) * 4u;
                        if (px[0] < 8u && px[1] > 240u && px[2] < 8u)
                            ++greens;
                        else if (px[0] < 8u && px[1] < 8u && px[2] > 240u)
                            ++blues;
                        else
                            ++darkSeams;
                    }
                    lastG = greens; lastB = blues; lastD = darkSeams;
                    if (greens > 15u && blues > 15u)
                    {
                        t.Equals(darkSeams, size_t{0}, "cutout boundary must have zero dark/black bleed pixels");
                        verified = true;
                        break;
                    }
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            t.IsTrue(verified, "PS2 !linear cutout must cleanly render HD green next to blue background (w=" +
                                   std::to_string(lastW) + " h=" + std::to_string(lastH) +
                                   " g=" + std::to_string(lastG) + " b=" + std::to_string(lastB) +
                                   " d=" + std::to_string(lastD) + " L=" + std::to_string(pLeft[0]) + "," +
                                   std::to_string(pLeft[1]) + "," + std::to_string(pLeft[2]) + " R=" +
                                   std::to_string(pRight[0]) + "," + std::to_string(pRight[1]) + "," +
                                   std::to_string(pRight[2]) + ")");

            gs.setHdTextures(false, "", "");
            gs.setRasterBackend(nullptr);
        });

        tc.Run("Real Vulkan HD VRAM sub-rect upload keys and UV offsets render disjoint strips", [](TestCase &t)
        {
            auto vkOwned = GSVulkanBackend::CreateIfAvailable();
            if (!vkOwned || !vkOwned->HardwareRasterAvailable())
                return;

            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            PS2Memory mem;
            t.IsTrue(mem.initialize(), "memory initialize should succeed");

            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), &mem.gs(), &mem.gsRegMutex());
            GSVulkanBackend *vk = vkOwned.get();
            gs.setRasterBackend(std::move(vkOwned));
            gs.setRenderScale(2u, GSScaleMode::Hardware);
            gs.setTextureFilter(GSTexFilter::Ps2, 16u);

            constexpr uint32_t kSubW = 16u, kSubH = 8u;
            std::vector<uint8_t> srcTop(kSubW * kSubH * 4u, 0u);
            std::vector<uint8_t> srcBot(kSubW * kSubH * 4u, 0u);
            std::vector<uint8_t> hdGreen(32u * 16u * 4u, 0u);
            std::vector<uint8_t> hdRed(32u * 16u * 4u, 0u);
            for (size_t i = 0u; i < srcTop.size(); i += 4u)
            {
                srcTop[i + 2u] = 255u;
                srcTop[i + 3u] = 128u;
                srcBot[i + 0u] = 255u;
                srcBot[i + 1u] = 255u;
                srcBot[i + 3u] = 128u;
            }
            for (size_t i = 0u; i < hdGreen.size(); i += 4u)
            {
                const size_t y = (i / 4u) / 32u;
                hdGreen[i + 1u] = 255u;
                hdGreen[i + 3u] = 255u;
                hdRed[i + 0u] = 255u;
                hdRed[i + 2u] = (y < 2u) ? 255u : 0u; // top 2 HD rows magenta (v=8..9) to prove triSub subtracts dsay=8
                hdRed[i + 3u] = 255u;
            }

            const uint64_t keyTop = ps2gs::computeCanonicalTextureKey(kSubW, kSubH, srcTop.data());
            const uint64_t keyBot = ps2gs::computeCanonicalTextureKey(kSubW, kSubH, srcBot.data());

            TempDirGuard tmp("gpu_subrect");
            const auto pngTop = makeTestPng(32u, 16u, hdGreen);
            const auto pngBot = makeTestPng(32u, 16u, hdRed);
            writeBinaryFile(tmp.dir / "top.png", pngTop);
            writeBinaryFile(tmp.dir / "bot.png", pngBot);
            writeTextFile(tmp.dir / "pack.toml",
                          "format_version = 1\ngame_id = \"SLUS-20347\"\nhash = \"ps2t-v1-xxh3-64\"\nindex = \"textures.tsv\"\n");
            writeTextFile(tmp.dir / "textures.tsv",
                          "key\torig_w\torig_h\tscale\tformat\tpsm\talpha_mode\tfile_xxh3\trel_path\n" +
                              hex64(keyTop) + "\t16\t8\t2\tpng\tct32\tfull_255\t" +
                              hex64(ps2gs::xxh3_64(pngTop.data(), pngTop.size())) + "\ttop.png\n" +
                              hex64(keyBot) + "\t16\t8\t2\tpng\tct32\tfull_255\t" +
                              hex64(ps2gs::xxh3_64(pngBot.data(), pngBot.size())) + "\tbot.png\n");
            gs.setHdTextures(true, tmp.dir.string(), "SLUS-20347");
            vk->SetSeparateUiMode(GSSeparateUiMode::Off);

            GSPresentationRequest req{};
            req.pmode = (1ull << 1) | (1ull << 2) | (0x80ull << 8);
            req.smode2 = 1ull;
            req.dispfb2 = 70ull | (10ull << 9) | (uint64_t(GS_PSM_CT32) << 15);
            req.display2 = 636ull | (32ull << 12) | (3ull << 23) | (2559ull << 32) | (223ull << 44);
            const uint64_t tex0 = 0x1900ull | (1ull << 14) | (uint64_t(GS_PSM_CT32) << 20) |
                                  (4ull << 26) | (4ull << 30) | (1ull << 34) | (1ull << 35);

            auto isGreen = [](std::array<uint8_t, 3> c) { return c[0] < 8u && c[1] > 240u && c[2] < 8u; };
            auto isRed = [](std::array<uint8_t, 3> c) { return c[0] > 240u && c[1] < 8u && c[2] < 8u; };

            bool ok = false;
            std::array<uint8_t, 3> topPx{}, botPx{};
            for (int i = 0; i < 25; ++i)
            {
                // Alternate disjoint Host->Local sub-rects inside page 200 (0x1900, 16x16 CT32).
                gs.uploadImageNative((0x1900ull << 32) | (1ull << 48) | (uint64_t(GS_PSM_CT32) << 56),
                                     0ull, uint64_t(kSubW) | (uint64_t(kSubH) << 32), 0ull,
                                     srcTop.data(), static_cast<uint32_t>(srcTop.size()));
                gs.uploadImageNative((0x1900ull << 32) | (1ull << 48) | (uint64_t(GS_PSM_CT32) << 56),
                                     8ull << 48, uint64_t(kSubW) | (uint64_t(kSubH) << 32), 0ull,
                                     srcBot.data(), static_cast<uint32_t>(srcBot.size()));

                gs.writeRegister(GS_REG_FRAME_1, (70ull) | (10ull << 16) | (uint64_t(GS_PSM_CT32) << 24));
                gs.writeRegister(GS_REG_SCISSOR_1, (639ull << 16) | (223ull << 48));
                gs.clearFramebufferContext(0u, 0x80000000u);

                // GPU draw touching page 200 disjoint blocks forces VRAM-backed texture resolution path.
                gs.writeRegister(GS_REG_FRAME_1, (200ull) | (1ull << 16) | (uint64_t(GS_PSM_CT32) << 24));
                gs.writeRegister(GS_REG_ZBUF_1, (200ull) | (uint64_t(GS_PSM_Z24) << 24));
                gs.writeRegister(GS_REG_SCISSOR_1, (15ull << 16) | (16ull << 32) | (23ull << 48));
                gs.writeRegister(GS_REG_XYOFFSET_1, 0ull);
                gs.writeRegister(GS_REG_TEST_1, (1ull << 16) | (1ull << 17));
                gs.writeRegister(GS_REG_PRIM, 6ull);
                gs.writeRegister(GS_REG_RGBAQ, 0x80FFFFFFull | (0x3F800000ull << 32));
                gs.writeRegister(GS_REG_XYZ2, (16ull << 4) << 16);
                gs.writeRegister(GS_REG_XYZ2, (16ull << 4) | ((24ull << 4) << 16));

                // Draw top (v=0..8) and bottom (v=8..16) strips using non-overlapping ZBUF page 140.
                gs.writeRegister(GS_REG_FRAME_1, (70ull) | (10ull << 16) | (uint64_t(GS_PSM_CT32) << 24));
                gs.writeRegister(GS_REG_ZBUF_1, (140ull) | (uint64_t(GS_PSM_Z24) << 24) | (1ull << 32));
                gs.writeRegister(GS_REG_SCISSOR_1, (639ull << 16) | (223ull << 48));
                gs.writeRegister(GS_REG_CLAMP_1, 5ull);
                gs.writeRegister(GS_REG_TEX1_1, 0ull);
                gs.writeRegister(GS_REG_TEX0_1, tex0);
                gs.writeRegister(GS_REG_PRIM, 6ull | (1ull << 4) | (1ull << 8));
                gs.writeRegister(GS_REG_RGBAQ, 0x80808080ull | (0x3F800000ull << 32));

                gs.writeRegister(GS_REG_UV, 0ull);
                gs.writeRegister(GS_REG_XYZ2, 0ull);
                gs.writeRegister(GS_REG_UV, (16ull << 4) | ((8ull << 4) << 16));
                gs.writeRegister(GS_REG_XYZ2, (64ull << 4) | ((32ull << 4) << 16));

                gs.writeRegister(GS_REG_UV, (8ull << 4) << 16);
                gs.writeRegister(GS_REG_XYZ2, (32ull << 4) << 16);
                gs.writeRegister(GS_REG_UV, (16ull << 4) | ((16ull << 4) << 16));
                gs.writeRegister(GS_REG_XYZ2, (64ull << 4) | ((64ull << 4) << 16));

                // Also draw a PRIM=3 triangle sampling top band (v=8.25..8.75) of the bottom sub-rect (dsay=8):
                // hoisted vHd3.z must subtract dsay=8 -> local v=0.25..0.75 (magenta, not clamped bottom red).
                gs.writeRegister(GS_REG_PRIM, 3ull | (1ull << 4) | (1ull << 8));
                gs.writeRegister(GS_REG_UV, (4ull << 4) | (((8ull << 4) + 4ull) << 16));
                gs.writeRegister(GS_REG_XYZ2, (64ull << 4) | ((0ull << 4) << 16));
                gs.writeRegister(GS_REG_UV, (12ull << 4) | (((8ull << 4) + 4ull) << 16));
                gs.writeRegister(GS_REG_XYZ2, (128ull << 4) | ((0ull << 4) << 16));
                gs.writeRegister(GS_REG_UV, (4ull << 4) | (((8ull << 4) + 12ull) << 16));
                gs.writeRegister(GS_REG_XYZ2, (64ull << 4) | ((64ull << 4) << 16));

                const PresentationFrame f = vk->Present(req);
                if (f && f.width >= 200u && f.height >= 100u)
                {
                    const uint8_t *pT = f.pixels.data() + (size_t(32u) * f.width + 64u) * 4u;
                    const uint8_t *pB = f.pixels.data() + (size_t(96u) * f.width + 64u) * 4u;
                    const uint8_t *pTri = f.pixels.data() + (size_t(32u) * f.width + 160u) * 4u;
                    topPx = {pT[0], pT[1], pT[2]};
                    botPx = {pB[0], pB[1], pB[2]};
                    const bool triMagenta = pTri[0] > 240u && pTri[1] < 8u && pTri[2] > 240u;
                    if (isGreen(topPx) && isRed(botPx) && triMagenta)
                    {
                        ok = true;
                        break;
                    }
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            t.IsTrue(ok, "Disjoint 16x8 sub-rects must render HD green top and HD red bottom (top=" +
                             std::to_string(topPx[0]) + "," + std::to_string(topPx[1]) + "," +
                             std::to_string(topPx[2]) + " bot=" + std::to_string(botPx[0]) + "," +
                             std::to_string(botPx[1]) + "," + std::to_string(botPx[2]) + ")");

            // Linear sprite and FST triangle sampling bottom dsay=8 sub-rect must also resolve HD red.
            gs.writeRegister(GS_REG_FRAME_1, (70ull) | (10ull << 16) | (uint64_t(GS_PSM_CT32) << 24));
            gs.writeRegister(GS_REG_ZBUF_1, (140ull) | (uint64_t(GS_PSM_Z24) << 24) | (1ull << 32));
            gs.writeRegister(GS_REG_SCISSOR_1, (639ull << 16) | (223ull << 48));
            gs.clearFramebufferContext(0u, 0x80000000u);
            gs.writeRegister(GS_REG_CLAMP_1, 5ull);
            gs.writeRegister(GS_REG_TEX1_1, (1ull << 5) | (1ull << 2)); // linear
            gs.writeRegister(GS_REG_TEX0_1, tex0);
            gs.writeRegister(GS_REG_PRIM, 6ull | (1ull << 4) | (1ull << 8));
            gs.writeRegister(GS_REG_RGBAQ, 0x80808080ull | (0x3F800000ull << 32));
            gs.writeRegister(GS_REG_UV, (8ull << 4) << 16);
            gs.writeRegister(GS_REG_XYZ2, 0ull);
            gs.writeRegister(GS_REG_UV, (16ull << 4) | ((16ull << 4) << 16));
            gs.writeRegister(GS_REG_XYZ2, (64ull << 4) | ((32ull << 4) << 16));

            gs.writeRegister(GS_REG_TEX1_1, 0ull);
            gs.writeRegister(GS_REG_PRIM, 3ull | (1ull << 4) | (1ull << 8)); // triangle + TME + FST
            gs.writeRegister(GS_REG_UV, (8ull << 4) << 16);
            gs.writeRegister(GS_REG_XYZ2, (32ull << 4) << 16);
            gs.writeRegister(GS_REG_UV, (16ull << 4) | ((8ull << 4) << 16));
            gs.writeRegister(GS_REG_XYZ2, (64ull << 4) | ((32ull << 4) << 16));
            gs.writeRegister(GS_REG_UV, (16ull << 4) << 16);
            gs.writeRegister(GS_REG_XYZ2, (64ull << 4) << 16);

            const PresentationFrame fLinTri = vk->Present(req);
            t.IsTrue(fLinTri && fLinTri.width >= 64u && fLinTri.height >= 100u,
                     "Linear/triangle sub-rect frame must present cleanly");
            if (fLinTri && fLinTri.width >= 64u && fLinTri.height >= 100u)
            {
                const uint8_t *pLin = fLinTri.pixels.data() + (size_t(32u) * fLinTri.width + 64u) * 4u;
                const uint8_t *pTri = fLinTri.pixels.data() + (size_t(80u) * fLinTri.width + 16u) * 4u;
                const std::array<uint8_t, 3> linPx{pLin[0], pLin[1], pLin[2]};
                const std::array<uint8_t, 3> triPx{pTri[0], pTri[1], pTri[2]};
                t.IsTrue(isRed(linPx), "Linear sprite sub-rect must resolve HD red (got " +
                                           std::to_string(linPx[0]) + "," + std::to_string(linPx[1]) + "," +
                                           std::to_string(linPx[2]) + ")");
                t.IsTrue(isRed(triPx), "Triangle sub-rect must resolve HD red (got " +
                                           std::to_string(triPx[0]) + "," + std::to_string(triPx[1]) + "," +
                                           std::to_string(triPx[2]) + ")");
            }

            gs.setHdTextures(false, "", "");
            gs.setRasterBackend(nullptr);
        });

        tc.Run("Real Vulkan HD PS2 !linear alpha-blended diagonal cutout preserves smooth edge and leaves Nearest untouched", [](TestCase &t)
        {
            auto vkOwned = GSVulkanBackend::CreateIfAvailable();
            if (!vkOwned || !vkOwned->HardwareRasterAvailable())
                return;

            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            PS2Memory mem;
            t.IsTrue(mem.initialize(), "memory initialize should succeed");

            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), &mem.gs(), &mem.gsRegMutex());
            GSVulkanBackend *vk = vkOwned.get();
            gs.setRasterBackend(std::move(vkOwned));
            gs.setRenderScale(2u, GSScaleMode::Hardware);
            gs.setTextureFilter(GSTexFilter::Ps2, 16u);

            constexpr uint32_t kTexW = 16u, kTexH = 8u;
            std::vector<uint8_t> src(kTexW * kTexH * 4u, 0u);
            std::vector<uint8_t> hdPx(64u * 32u * 4u, 0u);
            for (uint32_t y = 0u; y < kTexH; ++y)
                for (uint32_t x = 0u; x < 4u + y; ++x)
                {
                    const size_t o = (size_t(y) * kTexW + x) * 4u;
                    src[o + 0u] = 255u; // SD = red (distinct from HD green)
                    src[o + 3u] = 128u;
                }
            for (uint32_t y = 0u; y < 32u; ++y)
                for (uint32_t x = 0u; x < 16u + y; ++x)
                {
                    const size_t o = (size_t(y) * 64u + x) * 4u;
                    hdPx[o + 1u] = 255u;
                    hdPx[o + 3u] = 255u;
                }
            const uint64_t key = ps2gs::computeCanonicalTextureKey(kTexW, kTexH, src.data());
            gs.uploadImageNative((0x1900ull << 32) | (1ull << 48) | (uint64_t(GS_PSM_CT32) << 56),
                                 0ull, uint64_t(kTexW) | (uint64_t(kTexH) << 32), 0ull,
                                 src.data(), static_cast<uint32_t>(src.size()));

            TempDirGuard tmp("gpu_diag_cutout");
            const auto hdPng = makeTestPng(64u, 32u, hdPx);
            writeBinaryFile(tmp.dir / "diag.png", hdPng);
            writeTextFile(tmp.dir / "pack.toml",
                          "format_version = 1\ngame_id = \"SLUS-20347\"\nhash = \"ps2t-v1-xxh3-64\"\nindex = \"textures.tsv\"\n");
            writeTextFile(tmp.dir / "textures.tsv",
                          "key\torig_w\torig_h\tscale\tformat\tpsm\talpha_mode\tfile_xxh3\trel_path\n" +
                              hex64(key) + "\t16\t8\t4\tpng\tct32\tps2_128\t" +
                              hex64(ps2gs::xxh3_64(hdPng.data(), hdPng.size())) + "\tdiag.png\n");
            gs.setHdTextures(true, tmp.dir.string(), "SLUS-20347");
            vk->SetSeparateUiMode(GSSeparateUiMode::Off);

            GSPresentationRequest req{};
            req.pmode = (1ull << 1) | (1ull << 2) | (0x80ull << 8);
            req.smode2 = 1ull;
            req.dispfb2 = 70ull | (10ull << 9) | (uint64_t(GS_PSM_CT32) << 15);
            req.display2 = 636ull | (32ull << 12) | (3ull << 23) | (2559ull << 32) | (223ull << 44);
            const uint64_t tex0 = 0x1900ull | (1ull << 14) | (uint64_t(GS_PSM_CT32) << 20) |
                                  (4ull << 26) | (3ull << 30) | (1ull << 34) | (1ull << 35);

            auto drawAndScan = [&](size_t &greens, size_t &blues, size_t &blended, size_t &dark,
                                   size_t &step1Rows, size_t &maxJump) {
                gs.writeRegister(GS_REG_FRAME_1, (70ull) | (10ull << 16) | (uint64_t(GS_PSM_CT32) << 24));
                gs.writeRegister(GS_REG_SCISSOR_1, (639ull << 16) | (223ull << 48));
                gs.clearFramebufferContext(0u, 0x80FF0000u); // bright blue background
                gs.writeRegister(GS_REG_ZBUF_1, (140ull) | (uint64_t(GS_PSM_Z24) << 24) | (1ull << 32));
                gs.writeRegister(GS_REG_XYOFFSET_1, 0ull);
                // ATE=1, ATST=GREATER(6), AREF=0, AFAIL=KEEP(0), ZTE=1, ZTST=ALWAYS(1)
                gs.writeRegister(GS_REG_TEST_1, 1ull | (6ull << 1) | (1ull << 16) | (1ull << 17));
                gs.writeRegister(GS_REG_COLCLAMP, 1ull);
                gs.writeRegister(GS_REG_ALPHA_1, 0x44ull); // (Cs - Cd) * As + Cd
                gs.writeRegister(GS_REG_CLAMP_1, 5ull);
                gs.writeRegister(GS_REG_TEX1_1, 0ull); // !linear
                gs.writeRegister(GS_REG_TEX0_1, tex0);
                gs.writeRegister(GS_REG_PRIM, 6ull | (1ull << 4) | (1ull << 6) | (1ull << 8));
                gs.writeRegister(GS_REG_RGBAQ, 0x80808080ull | (0x3F800000ull << 32));
                // Offset U by +2 fixed (0.125 SD = 0.5 HD texel) and stay strictly inside [0, 16)x[0, 8).
                gs.writeRegister(GS_REG_UV, (2ull) | (0ull << 16));
                gs.writeRegister(GS_REG_XYZ2, 0ull);
                gs.writeRegister(GS_REG_UV, ((16ull << 4) - 2ull) | ((8ull << 4) << 16));
                gs.writeRegister(GS_REG_XYZ2, (128ull << 4) | ((64ull << 4) << 16));

                const PresentationFrame f = vk->Present(req);
                greens = blues = blended = dark = step1Rows = maxJump = 0u;
                if (!f || f.width < 240u || f.height < 96u)
                    return false;
                size_t prevRowG = 0u;
                bool hasPrev = false;
                for (uint32_t y = 20u; y < 88u; ++y)
                {
                    size_t rowG = 0u;
                    for (uint32_t x = 8u; x < 232u; ++x)
                    {
                        const uint8_t *px = f.pixels.data() + (size_t(y) * f.width + x) * 4u;
                        if (px[1] + px[2] < 220u || px[0] > 16u)
                            ++dark;
                        else if (px[1] > 240u && px[2] < 16u)
                        {
                            ++greens;
                            ++rowG;
                        }
                        else if (px[2] > 240u && px[1] < 16u)
                            ++blues;
                        else if (px[1] > 0u && px[1] < 240u && px[2] > 0u && px[2] < 240u)
                            ++blended;
                    }
                    if (hasPrev && rowG >= prevRowG)
                    {
                        const size_t jump = rowG - prevRowG;
                        if (jump == 1u)
                            ++step1Rows;
                        if (jump > maxJump)
                            maxJump = jump;
                    }
                    prevRowG = rowG;
                    hasPrev = true;
                }
                return greens > 500u && blues > 500u;
            };

            size_t gPs2 = 0u, bPs2 = 0u, blendPs2 = 0u, darkPs2 = 0u, step1Ps2 = 0u, jumpPs2 = 0u;
            bool okPs2 = false;
            for (int i = 0; i < 25; ++i)
            {
                if (drawAndScan(gPs2, bPs2, blendPs2, darkPs2, step1Ps2, jumpPs2) && step1Ps2 >= 20u)
                {
                    okPs2 = true;
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            t.IsTrue(okPs2, "PS2 !linear 4x cutout must have smooth 1px diagonal steps (g=" +
                                std::to_string(gPs2) + " b=" + std::to_string(bPs2) +
                                " blend=" + std::to_string(blendPs2) + " dark=" + std::to_string(darkPs2) +
                                " step1=" + std::to_string(step1Ps2) + " jump=" + std::to_string(jumpPs2) + ")");
            t.Equals(darkPs2, size_t{0}, "PS2 !linear 4x cutout must have zero dark edge bleed");
            t.Equals(blendPs2, size_t{0}, "PS2 !linear 4x cutout must keep binary Z-safe cutout alpha (zero fractional blend)");

            gs.setTextureFilter(GSTexFilter::Nearest, 1u);
            size_t gNear = 0u, bNear = 0u, blendNear = 0u, darkNear = 0u, step1Near = 0u, jumpNear = 0u;
            const bool okNear = drawAndScan(gNear, bNear, blendNear, darkNear, step1Near, jumpNear);
            t.IsTrue(okNear, "Nearest filter must still render diagonal cutout");
            t.Equals(blendNear, size_t{0}, "Nearest filter must remain crisp with zero intermediate blend pixels");
            t.Equals(darkNear, size_t{0}, "Nearest filter must have zero dark edge bleed");
            t.IsTrue(step1Near <= 4u && jumpNear >= 3u && step1Ps2 >= step1Near * 5u,
                     "Nearest filter must keep coarse texel staircase untouched (step1Near=" +
                         std::to_string(step1Near) + " jumpNear=" + std::to_string(jumpNear) +
                         " step1Ps2=" + std::to_string(step1Ps2) + ")");

            // Bilinear / non-PS2 filtered mode on !linear 4x cutout must preserve clean cutout alpha & zero dark halo (S1).
            gs.setTextureFilter(GSTexFilter::Bilinear, 16u);
            size_t gBil = 0u, bBil = 0u, blendBil = 0u, darkBil = 0u, step1Bil = 0u, jumpBil = 0u;
            const bool okBil = drawAndScan(gBil, bBil, blendBil, darkBil, step1Bil, jumpBil);
            t.IsTrue(okBil && step1Bil >= 20u, "Bilinear !linear 4x cutout must have smooth 1px diagonal steps");
            t.Equals(darkBil, size_t{0}, "Bilinear !linear 4x cutout must have zero dark edge bleed");
            t.Equals(blendBil, size_t{0}, "Bilinear !linear 4x cutout must keep binary cutout alpha");

            // HD Nearest with REGION_CLAMP must clamp UV to [minU..maxU] instead of spilling past the clamped window (S2).
            gs.setTextureFilter(GSTexFilter::Nearest, 1u);
            gs.writeRegister(GS_REG_FRAME_1, (70ull) | (10ull << 16) | (uint64_t(GS_PSM_CT32) << 24));
            gs.clearFramebufferContext(0u, 0x80000000u);
            gs.writeRegister(GS_REG_TEST_1, (1ull << 16) | (1ull << 17));
            gs.writeRegister(GS_REG_ALPHA_1, 0ull);
            // U clamped to [0..3], where left half [0..7] is green and bottom-right would be transparent/0 if not clamped.
            const uint64_t regionClamp03 = 2ull | (2ull << 2) | (0ull << 4) | (3ull << 14) | (0ull << 24) | (3ull << 26);
            gs.writeRegister(GS_REG_CLAMP_1, regionClamp03);
            gs.writeRegister(GS_REG_TEX1_1, 0ull);
            gs.writeRegister(GS_REG_TEX0_1, tex0);
            gs.writeRegister(GS_REG_PRIM, 6ull | (1ull << 4) | (1ull << 8));
            gs.writeRegister(GS_REG_RGBAQ, 0x80808080ull | (0x3F800000ull << 32));
            gs.writeRegister(GS_REG_UV, (12ull << 4) | (0ull << 16)); // past maxU=3 into transparent half
            gs.writeRegister(GS_REG_XYZ2, 0ull);
            gs.writeRegister(GS_REG_UV, (15ull << 4) | ((3ull << 4) << 16));
            gs.writeRegister(GS_REG_XYZ2, (32ull << 4) | ((32ull << 4) << 16));
            const PresentationFrame clampF = vk->Present(req);
            const bool clampOk = clampF && clampF.width > 32u && clampF.height > 32u &&
                                 clampF.pixels[(size_t(16u) * clampF.width + 16u) * 4u + 1u] > 200u;
            t.IsTrue(clampOk, "HD Nearest must obey REGION_CLAMP bounds instead of reading past maxU");
            gs.writeRegister(GS_REG_CLAMP_1, 5ull);

            // Low-alpha (!linear, alpha=64/255 < 0.5) edge at lod < 1.0 and minification lod >= 1.0 must survive.
            gs.setTextureFilter(GSTexFilter::Ps2, 16u);
            std::vector<uint8_t> srcLow(kTexW * kTexH * 4u, 0u);
            std::vector<uint8_t> hdLow(64u * 32u * 4u, 0u);
            for (size_t i = 0u; i < srcLow.size(); i += 4u)
            {
                if ((i / 4u) % kTexW < 8u)
                {
                    srcLow[i + 0u] = 255u;
                    srcLow[i + 3u] = 32u;
                }
            }
            for (size_t i = 0u; i < hdLow.size(); i += 4u)
            {
                if ((i / 4u) % 64u < 32u)
                {
                    hdLow[i + 1u] = 255u;
                    hdLow[i + 3u] = 64u;
                }
            }
            const uint64_t keyLow = ps2gs::computeCanonicalTextureKey(kTexW, kTexH, srcLow.data());
            const auto lowPng = makeTestPng(64u, 32u, hdLow);
            writeBinaryFile(tmp.dir / "low.png", lowPng);
            writeTextFile(tmp.dir / "textures.tsv",
                          "key\torig_w\torig_h\tscale\tformat\tpsm\talpha_mode\tfile_xxh3\trel_path\n" +
                              hex64(key) + "\t16\t8\t4\tpng\tct32\tps2_128\t" +
                              hex64(ps2gs::xxh3_64(hdPng.data(), hdPng.size())) + "\tdiag.png\n" +
                              hex64(keyLow) + "\t16\t8\t4\tpng\tct32\tps2_128\t" +
                              hex64(ps2gs::xxh3_64(lowPng.data(), lowPng.size())) + "\tlow.png\n");
            gs.setHdTextures(false, "", "");
            gs.setHdTextures(true, tmp.dir.string(), "SLUS-20347");
            gs.uploadImageNative((0x1A00ull << 32) | (1ull << 48) | (uint64_t(GS_PSM_CT32) << 56),
                                 0ull, uint64_t(kTexW) | (uint64_t(kTexH) << 32), 0ull,
                                 srcLow.data(), static_cast<uint32_t>(srcLow.size()));
            const uint64_t tex0Low = 0x1A00ull | (1ull << 14) | (uint64_t(GS_PSM_CT32) << 20) |
                                     (4ull << 26) | (3ull << 30) | (1ull << 34) | (1ull << 35);
            bool sawLowEdge = false, sawLowLod = false;
            for (int i = 0; i < 25 && !(sawLowEdge && sawLowLod); ++i)
            {
                gs.writeRegister(GS_REG_FRAME_1, (70ull) | (10ull << 16) | (uint64_t(GS_PSM_CT32) << 24));
                gs.writeRegister(GS_REG_SCISSOR_1, (639ull << 16) | (223ull << 48));
                gs.clearFramebufferContext(0u, 0x80FF0000u);
                gs.writeRegister(GS_REG_ZBUF_1, (140ull) | (uint64_t(GS_PSM_Z24) << 24) | (1ull << 32));
                gs.writeRegister(GS_REG_XYOFFSET_1, 0ull);
                gs.writeRegister(GS_REG_TEST_1, 1ull | (6ull << 1) | (1ull << 16) | (1ull << 17));
                gs.writeRegister(GS_REG_COLCLAMP, 1ull);
                gs.writeRegister(GS_REG_ALPHA_1, 0x44ull);
                gs.writeRegister(GS_REG_CLAMP_1, 5ull);
                gs.writeRegister(GS_REG_TEX1_1, 0ull);
                gs.writeRegister(GS_REG_TEX0_1, tex0Low);
                gs.writeRegister(GS_REG_PRIM, 6ull | (1ull << 4) | (1ull << 6) | (1ull << 8));
                gs.writeRegister(GS_REG_RGBAQ, 0x80808080ull | (0x3F800000ull << 32));
                // Magnified draw (lod < 1.0) at x=0..128 + minified draw (lod >= 1.0) at x=160..168.
                gs.writeRegister(GS_REG_UV, (2ull) | (0ull << 16));
                gs.writeRegister(GS_REG_XYZ2, 0ull);
                gs.writeRegister(GS_REG_UV, ((16ull << 4) - 2ull) | ((8ull << 4) << 16));
                gs.writeRegister(GS_REG_XYZ2, (128ull << 4) | ((64ull << 4) << 16));
                gs.writeRegister(GS_REG_UV, 0ull);
                gs.writeRegister(GS_REG_XYZ2, (160ull << 4) | (0ull << 16));
                gs.writeRegister(GS_REG_UV, (16ull << 4) | ((8ull << 4) << 16));
                gs.writeRegister(GS_REG_XYZ2, (168ull << 4) | ((4ull << 4) << 16));
                const PresentationFrame f = vk->Present(req);
                if (f && f.width >= 340u && f.height >= 40u)
                {
                    const uint8_t *pEdge = f.pixels.data() + (size_t(32u) * f.width + 127u) * 4u;
                    const uint8_t *pLod = f.pixels.data() + (size_t(4u) * f.width + 322u) * 4u;
                    if (pEdge[0] < 16u && pEdge[1] > 40u && pEdge[2] < 220u)
                        sawLowEdge = true;
                    if (pLod[0] < 16u && pLod[1] > 40u && pLod[2] < 220u)
                        sawLowLod = true;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            t.IsTrue(sawLowEdge, "Low-alpha !linear edge (maxA < 0.5) must not erode at lod < 1.0");
            t.IsTrue(sawLowLod, "Low-alpha !linear texture minified to lod >= 1.0 must preserve blended HD green");

            gs.setHdTextures(false, "", "");
            gs.setRasterBackend(nullptr);
        });

        tc.Run("Real Vulkan HD RMW readback plus small CPU patch stays HD and large patch falls back to SD", [](TestCase &t)
        {
            auto vkOwned = GSVulkanBackend::CreateIfAvailable();
            if (!vkOwned || !vkOwned->HardwareRasterAvailable())
                return;

            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            PS2Memory mem;
            t.IsTrue(mem.initialize(), "memory initialize should succeed");

            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), &mem.gs(), &mem.gsRegMutex());
            GSVulkanBackend *vk = vkOwned.get();
            gs.setRasterBackend(std::move(vkOwned));
            gs.setRenderScale(2u, GSScaleMode::Hardware);
            gs.setTextureFilter(GSTexFilter::Ps2, 16u);

            constexpr uint32_t kTexW = 16u, kTexH = 16u;
            std::vector<uint8_t> idxBase(kTexW * kTexH, 1u);
            std::vector<uint8_t> clutHost(16u * 16u * 4u, 0u);
            clutHost[4u + 0u] = 255u;
            clutHost[4u + 2u] = 255u;
            clutHost[4u + 3u] = 128u; // index 1 = magenta
            clutHost[8u + 1u] = 255u;
            clutHost[8u + 2u] = 255u;
            clutHost[8u + 3u] = 128u; // index 2 = cyan

            std::vector<uint8_t> magRgba(kTexW * kTexH * 4u, 0u);
            std::vector<uint8_t> hdGreen(32u * 32u * 4u, 0u);
            for (size_t i = 0u; i < magRgba.size(); i += 4u)
            {
                magRgba[i + 0u] = 255u;
                magRgba[i + 2u] = 255u;
                magRgba[i + 3u] = 128u;
            }
            for (size_t i = 0u; i < hdGreen.size(); i += 4u)
            {
                hdGreen[i + 1u] = 255u;
                hdGreen[i + 3u] = 255u;
            }
            const uint64_t key = ps2gs::computeCanonicalTextureKey(kTexW, kTexH, magRgba.data());

            gs.uploadImageNative((0x1A00ull << 32) | (2ull << 48) | (uint64_t(GS_PSM_T8) << 56),
                                 0ull, uint64_t(kTexW) | (uint64_t(kTexH) << 32), 0ull,
                                 idxBase.data(), static_cast<uint32_t>(idxBase.size()));
            gs.uploadImageNative((0x1B00ull << 32) | (1ull << 48) | (uint64_t(GS_PSM_CT32) << 56),
                                 0ull, 16ull | (16ull << 32), 0ull,
                                 clutHost.data(), static_cast<uint32_t>(clutHost.size()));

            TempDirGuard tmp("gpu_rmw_patch");
            const auto greenPng = makeTestPng(32u, 32u, hdGreen);
            writeBinaryFile(tmp.dir / "rmw.png", greenPng);
            writeTextFile(tmp.dir / "pack.toml",
                          "format_version = 1\ngame_id = \"SLUS-20347\"\nhash = \"ps2t-v1-xxh3-64\"\nindex = \"textures.tsv\"\n");
            writeTextFile(tmp.dir / "textures.tsv",
                          "key\torig_w\torig_h\tscale\tformat\tpsm\talpha_mode\tfile_xxh3\trel_path\n" +
                              hex64(key) + "\t16\t16\t2\tpng\tt8\tfull_255\t" +
                              hex64(ps2gs::xxh3_64(greenPng.data(), greenPng.size())) + "\trmw.png\n");
            gs.setHdTextures(true, tmp.dir.string(), "SLUS-20347");
            vk->SetSeparateUiMode(GSSeparateUiMode::Off);

            GSPresentationRequest req{};
            req.pmode = (1ull << 1) | (1ull << 2) | (0x80ull << 8);
            req.smode2 = 1ull;
            req.dispfb2 = 70ull | (10ull << 9) | (uint64_t(GS_PSM_CT32) << 15);
            req.display2 = 636ull | (32ull << 12) | (3ull << 23) | (2559ull << 32) | (223ull << 44);
            const uint64_t tex0 = 0x1A00ull | (2ull << 14) | (uint64_t(GS_PSM_T8) << 20) |
                                  (4ull << 26) | (4ull << 30) | (1ull << 34) | (1ull << 35) |
                                  (0x1B00ull << 37) | (1ull << 61);

            auto presentSample = [&]() {
                gs.writeRegister(GS_REG_FRAME_1, (70ull) | (10ull << 16) | (uint64_t(GS_PSM_CT32) << 24));
                gs.writeRegister(GS_REG_SCISSOR_1, (639ull << 16) | (223ull << 48));
                gs.clearFramebufferContext(0u, 0x80000000u);
                gs.writeRegister(GS_REG_ZBUF_1, (140ull) | (uint64_t(GS_PSM_Z24) << 24) | (1ull << 32));
                gs.writeRegister(GS_REG_XYOFFSET_1, 0ull);
                gs.writeRegister(GS_REG_TEST_1, (1ull << 16) | (1ull << 17));
                gs.writeRegister(GS_REG_CLAMP_1, 5ull);
                gs.writeRegister(GS_REG_TEX1_1, 0ull);
                gs.writeRegister(GS_REG_TEX0_1, tex0);
                gs.writeRegister(GS_REG_PRIM, 6ull | (1ull << 4) | (1ull << 8));
                gs.writeRegister(GS_REG_RGBAQ, 0x80808080ull | (0x3F800000ull << 32));
                gs.writeRegister(GS_REG_UV, 0ull);
                gs.writeRegister(GS_REG_XYZ2, 0ull);
                gs.writeRegister(GS_REG_UV, (16ull << 4) | ((16ull << 4) << 16));
                gs.writeRegister(GS_REG_XYZ2, (64ull << 4) | ((64ull << 4) << 16));
                const PresentationFrame f = vk->Present(req);
                if (!f || f.width <= 32u || f.height <= 32u)
                    return std::array<uint8_t, 3>{0u, 0u, 0u};
                const uint8_t *px = f.pixels.data() + (size_t(32u) * f.width + 32u) * 4u;
                return std::array<uint8_t, 3>{px[0], px[1], px[2]};
            };
            auto isGreen = [](std::array<uint8_t, 3> c) { return c[0] < 8u && c[1] > 240u && c[2] < 8u; };
            auto isMagenta = [](std::array<uint8_t, 3> c) { return c[0] > 240u && c[1] < 8u && c[2] > 240u; };

            bool sawGreen = false;
            std::array<uint8_t, 3> px0{};
            for (int i = 0; i < 25 && !sawGreen; ++i)
            {
                px0 = presentSample();
                sawGreen = isGreen(px0);
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            t.IsTrue(sawGreen, "Initial T8 texture must resolve HD green (got " +
                                   std::to_string(px0[0]) + "," + std::to_string(px0[1]) + "," +
                                   std::to_string(px0[2]) + ")");

            GSTransferCommand rb{};
            rb.bitbltbuf.sbp = 0x1A00u;
            rb.bitbltbuf.sbw = 2u;
            rb.bitbltbuf.spsm = GS_PSM_T8;
            rb.trxreg.rrw = kTexW;
            rb.trxreg.rrh = kTexH;
            rb.direction = 1u;

            // Small CPU patch (6 / 256 = 2.3% <= 5%): RMW keeps HD green fallback.
            vk->BeginTransfer(rb);
            std::vector<uint8_t> idxSmall = idxBase;
            for (size_t i = 0u; i < 6u; ++i)
                idxSmall[i] = 2u;
            gs.uploadImageNative((0x1A00ull << 32) | (2ull << 48) | (uint64_t(GS_PSM_T8) << 56),
                                 0ull, uint64_t(kTexW) | (uint64_t(kTexH) << 32), 0ull,
                                 idxSmall.data(), static_cast<uint32_t>(idxSmall.size()));
            const std::array<uint8_t, 3> pxSmall = presentSample();
            t.IsTrue(isGreen(pxSmall), "RMW small CPU patch (<=5%) must keep HD green (got " +
                                           std::to_string(pxSmall[0]) + "," + std::to_string(pxSmall[1]) + "," +
                                           std::to_string(pxSmall[2]) + ")");

            // Non-RMW small upload without prior readback (consumed above) must fall back to SD magenta.
            std::vector<uint8_t> idxNonRmw = idxSmall;
            idxNonRmw[6u] = 2u;
            gs.uploadImageNative((0x1A00ull << 32) | (2ull << 48) | (uint64_t(GS_PSM_T8) << 56),
                                 0ull, uint64_t(kTexW) | (uint64_t(kTexH) << 32), 0ull,
                                 idxNonRmw.data(), static_cast<uint32_t>(idxNonRmw.size()));
            const std::array<uint8_t, 3> pxNonRmw = presentSample();
            t.IsTrue(isMagenta(pxNonRmw), "Non-RMW upload after consumed readback must fall back to SD magenta (got " +
                                              std::to_string(pxNonRmw[0]) + "," + std::to_string(pxNonRmw[1]) + "," +
                                              std::to_string(pxNonRmw[2]) + ")");

            // Chunked CPU patch (startPixel=24 crossing rrw=16 row boundary, 4/256=1.6% <=5%): RMW must keep HD green.
            gs.uploadImageNative((0x1A00ull << 32) | (2ull << 48) | (uint64_t(GS_PSM_T8) << 56),
                                 0ull, uint64_t(kTexW) | (uint64_t(kTexH) << 32), 0ull,
                                 idxBase.data(), static_cast<uint32_t>(idxBase.size()));
            t.IsTrue(isGreen(presentSample()), "Chunked baseline upload must hit HD cache green");

            GSTransferCommand chunkUpload{};
            chunkUpload.bitbltbuf.dbp = 0x1A00u;
            chunkUpload.bitbltbuf.dbw = 2u;
            chunkUpload.bitbltbuf.dpsm = GS_PSM_T8;
            chunkUpload.trxreg.rrw = kTexW;
            chunkUpload.trxreg.rrh = kTexH;
            std::vector<uint8_t> idxChunked = idxBase;
            for (size_t i = 28u; i < 32u; ++i)
                idxChunked[i] = 2u;
            vk->BeginTransfer(rb);
            vk->BeginTransfer(chunkUpload);
            vk->UploadImage(idxChunked.data(), 24u);
            vk->UploadImage(idxChunked.data() + 24u, static_cast<uint32_t>(idxChunked.size() - 24u));
            const std::array<uint8_t, 3> pxChunked = presentSample();
            t.IsTrue(isGreen(pxChunked), "Chunked startPixel>0 RMW patch (<=5%) must keep HD green (got " +
                                             std::to_string(pxChunked[0]) + "," + std::to_string(pxChunked[1]) + "," +
                                             std::to_string(pxChunked[2]) + ")");

            // Large CPU patch (64 / 256 = 25% > 14%): RMW exceeds drift threshold and falls back to SD magenta.
            gs.uploadImageNative((0x1A00ull << 32) | (2ull << 48) | (uint64_t(GS_PSM_T8) << 56),
                                 0ull, uint64_t(kTexW) | (uint64_t(kTexH) << 32), 0ull,
                                 idxBase.data(), static_cast<uint32_t>(idxBase.size()));
            const std::array<uint8_t, 3> pxRestored = presentSample();
            t.IsTrue(isGreen(pxRestored), "Restored base upload must hit HD cache green");

            vk->BeginTransfer(rb);
            std::vector<uint8_t> idxLarge = idxBase;
            for (size_t i = 0u; i < 64u; ++i)
                idxLarge[i] = 2u;
            gs.uploadImageNative((0x1A00ull << 32) | (2ull << 48) | (uint64_t(GS_PSM_T8) << 56),
                                 0ull, uint64_t(kTexW) | (uint64_t(kTexH) << 32), 0ull,
                                 idxLarge.data(), static_cast<uint32_t>(idxLarge.size()));
            const std::array<uint8_t, 3> pxLarge = presentSample();
            t.IsTrue(isMagenta(pxLarge), "RMW large CPU patch (>14%) must fall back to SD magenta (got " +
                                             std::to_string(pxLarge[0]) + "," + std::to_string(pxLarge[1]) + "," +
                                             std::to_string(pxLarge[2]) + ")");

            gs.setHdTextures(false, "", "");
            gs.setRasterBackend(nullptr);
        });

        tc.Run("Vulkan HW dynamic state transitions and texture filter specialization stay exact", [](TestCase &t)
        {
            auto vkOwned = GSVulkanBackend::CreateIfAvailable();
            if (!vkOwned || !vkOwned->HardwareRasterAvailable())
                return;

            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            PS2Memory mem;
            t.IsTrue(mem.initialize(), "memory initialize should succeed");

            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), &mem.gs(), &mem.gsRegMutex());
            GSVulkanBackend *vk = vkOwned.get();
            gs.setRasterBackend(std::move(vkOwned));
            gs.setRenderScale(2u, GSScaleMode::Hardware);
            gs.setTextureFilter(GSTexFilter::Ps2, 16u);
            vk->SetSeparateUiMode(GSSeparateUiMode::Off);

            GSPresentationRequest req{};
            req.pmode = (1ull << 1) | (1ull << 2) | (0x80ull << 8);
            req.smode2 = 1ull;
            req.dispfb2 = 70ull | (10ull << 9) | (uint64_t(GS_PSM_CT32) << 15);
            req.display2 = 636ull | (32ull << 12) | (3ull << 23) | (2559ull << 32) | (223ull << 44);

            auto samplePx = [&](const PresentationFrame &f, uint32_t x1x, uint32_t y1x) -> std::array<uint8_t, 3> {
                const uint32_t sx = x1x * 2u + 1u;
                const uint32_t sy = y1x * 2u + 1u;
                if (!f || sx >= f.width || sy >= f.height)
                    return {0u, 0u, 0u};
                const uint8_t *px = f.pixels.data() + (size_t(sy) * f.width + sx) * 4u;
                return {px[0], px[1], px[2]};
            };
            auto drawSolidSprite = [&](uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1,
                                       uint8_t r, uint8_t g, uint8_t b, uint8_t a, uint32_t z, bool abe) {
                const uint64_t rgbaq = uint64_t(r) | (uint64_t(g) << 8) | (uint64_t(b) << 16) |
                                       (uint64_t(a) << 24) | (0x3F800000ull << 32);
                gs.writeRegister(GS_REG_PRIM, 6ull | (abe ? (1ull << 6) : 0ull) | (1ull << 8));
                gs.writeRegister(GS_REG_RGBAQ, rgbaq);
                gs.writeRegister(GS_REG_XYZ2, (uint64_t(x0 << 4)) | (uint64_t(y0 << 4) << 16) | (uint64_t(z) << 32));
                gs.writeRegister(GS_REG_XYZ2, (uint64_t(x1 << 4)) | (uint64_t(y1 << 4) << 16) | (uint64_t(z) << 32));
            };

            // Pass 1: ZTST/ZMSK + opaque + dual alpha + additive + subtractive + FBMSK toggles in one render pass.
            gs.writeRegister(GS_REG_FRAME_1, (70ull) | (10ull << 16) | (uint64_t(GS_PSM_CT32) << 24));
            gs.writeRegister(GS_REG_SCISSOR_1, (639ull << 16) | (223ull << 48));
            gs.clearFramebufferContext(0u, 0x80000000u);
            gs.writeRegister(GS_REG_ZBUF_1, (140ull) | (uint64_t(GS_PSM_Z24) << 24)); // ZMSK=0
            gs.writeRegister(GS_REG_XYOFFSET_1, 0ull);
            gs.writeRegister(GS_REG_COLCLAMP, 1ull);
            gs.writeRegister(GS_REG_TEST_1, (1ull << 16) | (1ull << 17)); // ZTST=ALWAYS
            drawSolidSprite(0u, 0u, 200u, 100u, 40u, 40u, 40u, 128u, 0x8000u, false);

            // Switch to ZTST=GEQUAL, ZMSK=1: shallow Z fails, deeper Z passes without updating Z.
            gs.writeRegister(GS_REG_ZBUF_1, (140ull) | (uint64_t(GS_PSM_Z24) << 24) | (1ull << 32)); // ZMSK=1
            gs.writeRegister(GS_REG_TEST_1, (1ull << 16) | (2ull << 17)); // ZTST=GEQUAL
            drawSolidSprite(0u, 0u, 40u, 40u, 240u, 0u, 0u, 128u, 0x4000u, false);    // fails -> stays 40,40,40
            drawSolidSprite(40u, 0u, 80u, 40u, 0u, 200u, 0u, 128u, 0xC000u, false);   // passes -> 0,200,0, Z remains 0x8000

            // Switch ZMSK=0 at Z=0xA000 (passes over 0x8000), then Z=0x9000 fails on half.
            gs.writeRegister(GS_REG_ZBUF_1, (140ull) | (uint64_t(GS_PSM_Z24) << 24)); // ZMSK=0
            drawSolidSprite(40u, 0u, 60u, 40u, 0u, 0u, 200u, 128u, 0xA000u, false);   // passes & writes Z=0xA000
            drawSolidSprite(40u, 0u, 80u, 20u, 220u, 220u, 0u, 128u, 0x9000u, false); // fails at [40..60), passes at [60..80)

            // Blend + FBMSK switches (back to ALWAYS, ZMSK=1).
            gs.writeRegister(GS_REG_ZBUF_1, (140ull) | (uint64_t(GS_PSM_Z24) << 24) | (1ull << 32));
            gs.writeRegister(GS_REG_TEST_1, (1ull << 16) | (1ull << 17));
            // Dual alpha (blend=1) with FBMSK=0 and FBMSK=0xFF000000 (no alpha write -> single-source path).
            gs.writeRegister(GS_REG_ALPHA_1, 0x44ull);
            drawSolidSprite(100u, 0u, 120u, 20u, 200u, 0u, 0u, 64u, 0x8000u, true); // 40 + (200-40)*0.5 = 120,20,20
            gs.writeRegister(GS_REG_FRAME_1, (70ull) | (10ull << 16) | (uint64_t(GS_PSM_CT32) << 24) | (0xFF000000ull << 32));
            drawSolidSprite(120u, 0u, 140u, 20u, 200u, 0u, 0u, 64u, 0x8000u, true); // colorMask RGB only -> 120,20,20
            // Color mask G disabled (FBMSK=0x0000FF00) over (40,40,40) -> green remains 40.
            gs.writeRegister(GS_REG_FRAME_1, (70ull) | (10ull << 16) | (uint64_t(GS_PSM_CT32) << 24) | (0x0000FF00ull << 32));
            drawSolidSprite(140u, 0u, 160u, 20u, 200u, 200u, 100u, 128u, 0x8000u, false); // 200,40,100
            // Restore FBMSK=0 and switch additive (blend=2) and subtractive (blend=3).
            gs.writeRegister(GS_REG_FRAME_1, (70ull) | (10ull << 16) | (uint64_t(GS_PSM_CT32) << 24));
            gs.writeRegister(GS_REG_ALPHA_1, 0x68ull | (0x80ull << 32)); // Cs * 1.0 + Cd
            drawSolidSprite(160u, 0u, 180u, 20u, 100u, 50u, 20u, 128u, 0x8000u, true); // 140,90,60
            gs.writeRegister(GS_REG_ALPHA_1, 0x62ull | (0x80ull << 32)); // Cd - Cs * 1.0
            drawSolidSprite(160u, 20u, 180u, 40u, 15u, 10u, 5u, 128u, 0x8000u, true);  // 25,30,35

            const PresentationFrame f1 = vk->Present(req);
            auto nearPx = [](std::array<uint8_t, 3> p, int r, int g, int b, int tol = 4) {
                return std::abs(int(p[0]) - r) <= tol && std::abs(int(p[1]) - g) <= tol && std::abs(int(p[2]) - b) <= tol;
            };
            const auto pFailZ = samplePx(f1, 20u, 20u);
            const auto pZmskPrev = samplePx(f1, 50u, 30u);
            const auto pZmskHalfFail = samplePx(f1, 50u, 10u);
            const auto pZmskHalfPass = samplePx(f1, 70u, 10u);
            const auto pBlendDual = samplePx(f1, 110u, 10u);
            const auto pBlendNoAlpha = samplePx(f1, 130u, 10u);
            const auto pMaskGreen = samplePx(f1, 150u, 10u);
            const auto pAdd = samplePx(f1, 170u, 10u);
            const auto pSub = samplePx(f1, 170u, 30u);
            t.IsTrue(nearPx(pFailZ, 40, 40, 40), "ZTST=GEQUAL fail check");
            t.IsTrue(nearPx(pZmskPrev, 0, 0, 200), "ZMSK=1 preserves old Z allowing 0xA000 over 0x8000");
            t.IsTrue(nearPx(pZmskHalfFail, 0, 0, 200), "Z=0x9000 fails after ZMSK=0 wrote 0xA000");
            t.IsTrue(nearPx(pZmskHalfPass, 220, 220, 0), "Z=0x9000 passes where Z stayed 0x8000");
            t.IsTrue(nearPx(pBlendDual, 120, 20, 20), "Dual alpha blend accuracy");
            t.IsTrue(nearPx(pBlendNoAlpha, 120, 20, 20), "FBMSK=0xFF000000 dynamic colorMask + single blend accuracy");
            t.IsTrue(nearPx(pMaskGreen, 200, 40, 100), "FBMSK=0x0000FF00 dynamic colorMask keeps green unchanged");
            t.IsTrue(nearPx(pAdd, 140, 90, 60), "Additive blend dynamic state accuracy");
            t.IsTrue(nearPx(pSub, 25, 30, 35), "Subtractive blend dynamic state accuracy");

            // Pass 2: kTexFilter specialization switch (Nearest vs Bilinear vs Ps2) on same 2x1 black/white texture.
            const std::array<uint8_t, 8> tex2x1 = {
                0u, 0u, 0u, 128u,
                255u, 255u, 255u, 128u,
            };
            gs.uploadImageNative((0x1A00ull << 32) | (1ull << 48) | (uint64_t(GS_PSM_CT32) << 56),
                                 0ull, 2ull | (1ull << 32), 0ull,
                                 tex2x1.data(), static_cast<uint32_t>(tex2x1.size()));
            const uint64_t tex0Bw = 0x1A00ull | (1ull << 14) | (uint64_t(GS_PSM_CT32) << 20) |
                                    (1ull << 26) | (0ull << 30) | (1ull << 34) | (1ull << 35);
            auto renderFilterSeam = [&](GSTexFilter filter, uint64_t tex1) -> std::array<uint8_t, 3> {
                gs.setTextureFilter(filter, 1u);
                gs.writeRegister(GS_REG_FRAME_1, (70ull) | (10ull << 16) | (uint64_t(GS_PSM_CT32) << 24));
                gs.writeRegister(GS_REG_SCISSOR_1, (639ull << 16) | (223ull << 48));
                gs.clearFramebufferContext(0u, 0x80000000u);
                gs.writeRegister(GS_REG_ZBUF_1, (140ull) | (uint64_t(GS_PSM_Z24) << 24) | (1ull << 32));
                gs.writeRegister(GS_REG_XYOFFSET_1, 0ull);
                gs.writeRegister(GS_REG_TEST_1, (1ull << 16) | (1ull << 17));
                gs.writeRegister(GS_REG_CLAMP_1, 5ull);
                gs.writeRegister(GS_REG_TEX1_1, tex1);
                gs.writeRegister(GS_REG_TEX0_1, tex0Bw);
                gs.writeRegister(GS_REG_PRIM, 6ull | (1ull << 4) | (1ull << 8));
                gs.writeRegister(GS_REG_RGBAQ, 0x80808080ull | (0x3F800000ull << 32));
                gs.writeRegister(GS_REG_UV, (8ull) | (8ull << 16)); // u=0.5 (left texel center)
                gs.writeRegister(GS_REG_XYZ2, 0ull);
                gs.writeRegister(GS_REG_UV, (24ull) | (8ull << 16)); // u=1.5 (right texel center)
                gs.writeRegister(GS_REG_XYZ2, (64ull << 4) | ((32ull << 4) << 16));
                const PresentationFrame f = vk->Present(req);
                if (!f || f.width <= 64u || f.height <= 32u)
                    return {0u, 0u, 0u};
                const uint8_t *px = f.pixels.data() + (size_t(32u) * f.width + 64u) * 4u; // exact midpoint x=32 (1x) -> 64 (2x)
                return {px[0], px[1], px[2]};
            };

            const auto pxNear = renderFilterSeam(GSTexFilter::Nearest, (1ull << 5) | (1ull << 6));
            const auto pxBil = renderFilterSeam(GSTexFilter::Bilinear, (1ull << 5) | (1ull << 6));
            const auto pxPs2Near = renderFilterSeam(GSTexFilter::Ps2, 0ull);
            const auto pxPs2Lin = renderFilterSeam(GSTexFilter::Ps2, (1ull << 5) | (1ull << 6));
            t.IsTrue(pxNear[0] < 8u || pxNear[0] > 247u, "Nearest filter specialization keeps hard texel step");
            t.IsTrue(pxBil[0] >= 100u && pxBil[0] <= 155u, "Bilinear filter specialization blends midpoint");
            t.IsTrue(pxPs2Near[0] < 8u || pxPs2Near[0] > 247u, "Ps2 filter respects TEX1 MMAG=NEAREST");
            t.IsTrue(pxPs2Lin[0] >= 100u && pxPs2Lin[0] <= 155u, "Ps2 filter respects TEX1 MMAG=LINEAR");

            // Pass 3: shared tbp0 16x8 disjoint uploads under non-HD filtered modes must stay sub-rect isolated (S3),
            // and !linear binary cutout vs smooth-alpha edges must preserve cutout without hurting soft alpha (S4).
            std::vector<uint8_t> topTileBlackTrans(16u * 8u * 4u, 0u);
            std::vector<uint8_t> botTileWhite(16u * 8u * 4u, 255u);
            for (size_t i = 3u; i < botTileWhite.size(); i += 4u)
                botTileWhite[i] = 128u;
            gs.uploadImageNative((0x1B00ull << 32) | (1ull << 48) | (uint64_t(GS_PSM_CT32) << 56),
                                 0ull, 16ull | (8ull << 32), 0ull,
                                 topTileBlackTrans.data(), static_cast<uint32_t>(topTileBlackTrans.size()));
            gs.uploadImageNative((0x1B00ull << 32) | (1ull << 48) | (uint64_t(GS_PSM_CT32) << 56),
                                 (8ull << 48), 16ull | (8ull << 32), 0ull,
                                 botTileWhite.data(), static_cast<uint32_t>(botTileWhite.size()));
            const uint64_t tex0Shared = 0x1B00ull | (1ull << 14) | (uint64_t(GS_PSM_CT32) << 20) |
                                        (4ull << 26) | (4ull << 30) | (1ull << 34) | (1ull << 35); // 16x16 tcc=1

            // Non-HD !linear binary cutout (0 vs 128) snaps cleanly, while smooth alpha (0, 64, 128) keeps gradient.
            const std::array<uint8_t, 16> tex4x1Mix = {
                0u, 255u, 0u, 0u,
                0u, 255u, 0u, 128u,
                0u, 255u, 0u, 64u,
                0u, 255u, 0u, 128u,
            };
            gs.uploadImageNative((0x1C00ull << 32) | (1ull << 48) | (uint64_t(GS_PSM_CT32) << 56),
                                 0ull, 4ull | (1ull << 32), 0ull,
                                 tex4x1Mix.data(), static_cast<uint32_t>(tex4x1Mix.size()));
            const uint64_t tex0Mix = 0x1C00ull | (1ull << 14) | (uint64_t(GS_PSM_CT32) << 20) |
                                     (2ull << 26) | (0ull << 30) | (1ull << 34) | (1ull << 35);

            for (GSTexFilter flt : {GSTexFilter::Bilinear, GSTexFilter::SharpBilinear, GSTexFilter::Bicubic,
                                    GSTexFilter::Jinc2, GSTexFilter::Xbr})
            {
                gs.setTextureFilter(flt, 16u);
                gs.writeRegister(GS_REG_FRAME_1, (70ull) | (10ull << 16) | (uint64_t(GS_PSM_CT32) << 24));
                gs.writeRegister(GS_REG_SCISSOR_1, (639ull << 16) | (223ull << 48));
                gs.clearFramebufferContext(0u, 0x80000000u);
                gs.writeRegister(GS_REG_ZBUF_1, (140ull) | (uint64_t(GS_PSM_Z24) << 24) | (1ull << 32));
                gs.writeRegister(GS_REG_XYOFFSET_1, 0ull);
                gs.writeRegister(GS_REG_TEST_1, (1ull << 16) | (1ull << 17));
                gs.writeRegister(GS_REG_COLCLAMP, 1ull);
                gs.writeRegister(GS_REG_ALPHA_1, 0x44ull);
                gs.writeRegister(GS_REG_CLAMP_1, 5ull);
                gs.writeRegister(GS_REG_TEX1_1, 0ull); // !linear
                gs.writeRegister(GS_REG_TEX0_1, tex0Shared);
                gs.writeRegister(GS_REG_PRIM, 6ull | (1ull << 4) | (1ull << 6) | (1ull << 8));
                gs.writeRegister(GS_REG_RGBAQ, 0x80808080ull | (0x3F800000ull << 32));
                gs.writeRegister(GS_REG_UV, (4ull) | (((8ull << 4) + 4ull) << 16));
                gs.writeRegister(GS_REG_XYZ2, 0ull);
                gs.writeRegister(GS_REG_UV, ((15ull << 4) + 12ull) | (((15ull << 4) + 12ull) << 16));
                gs.writeRegister(GS_REG_XYZ2, (64ull << 4) | ((64ull << 4) << 16));
                const PresentationFrame fSub = vk->Present(req);
                bool seamClean = fSub && fSub.width > 128u && fSub.height > 128u;
                for (uint32_t y = 0u; y < 64u && seamClean; ++y)
                {
                    const auto p = samplePx(fSub, 32u, y);
                    if (p[0] < 245u || p[1] < 245u || p[2] < 245u)
                        seamClean = false;
                }
                t.IsTrue(seamClean, "Non-HD filtered mode over shared 16x8 tiles must not bleed adjacent transparent tile");

                gs.clearFramebufferContext(0u, 0x80FF0000u); // bright blue bg
                gs.writeRegister(GS_REG_ALPHA_1, 0x44ull);
                gs.writeRegister(GS_REG_TEX1_1, 0ull);
                gs.writeRegister(GS_REG_TEX0_1, tex0Mix);
                gs.writeRegister(GS_REG_UV, (8ull) | (8ull << 16));
                gs.writeRegister(GS_REG_XYZ2, 0ull);
                gs.writeRegister(GS_REG_UV, ((3ull << 4) + 8ull) | (8ull << 16));
                gs.writeRegister(GS_REG_XYZ2, (96ull << 4) | ((32ull << 4) << 16));
                const PresentationFrame fCut = vk->Present(req);
                const auto pBin = samplePx(fCut, 16u, 16u);
                const auto pSmooth = samplePx(fCut, 80u, 16u);
                t.IsTrue((pBin[1] > 235u && pBin[2] < 20u) || (pBin[2] > 235u && pBin[1] < 20u),
                         "Non-HD filtered !linear binary 0/128 edge must avoid 50% background halo");
                if (flt == GSTexFilter::Bilinear || flt == GSTexFilter::Bicubic || flt == GSTexFilter::Jinc2)
                {
                    t.IsTrue(pSmooth[1] >= 100u && pSmooth[1] <= 235u && pSmooth[2] >= 20u && pSmooth[2] <= 155u,
                             "Non-HD filtered !linear smooth alpha ramp (64..128) must remain smoothly blended");
                }
            }

            // Pass 4: non-power-of-2 (24x24) deferred CT32 sprite with REPEAT (CLAMP=0) must wrap cleanly in Ps2 and Bilinear.
            std::vector<uint8_t> tex24(24u * 24u * 4u, 0u);
            for (uint32_t y = 0u; y < 24u; ++y)
            {
                for (uint32_t x = 0u; x < 24u; ++x)
                {
                    const size_t o = (size_t(y) * 24u + x) * 4u;
                    tex24[o + (x < 8u ? 0u : (x < 16u ? 1u : 2u))] = 255u;
                    tex24[o + 3u] = 128u;
                }
            }
            const uint64_t tex0Repeat24 = 0x1D00ull | (1ull << 14) | (uint64_t(GS_PSM_CT32) << 20) |
                                          (5ull << 26) | (5ull << 30) | (1ull << 34) | (1ull << 35); // 32x32 TEX0
            for (GSTexFilter flt : {GSTexFilter::Ps2, GSTexFilter::Bilinear})
            {
                gs.setTextureFilter(flt, 1u);
                gs.uploadImageNative((0x1D00ull << 32) | (1ull << 48) | (uint64_t(GS_PSM_CT32) << 56),
                                     0ull, 24ull | (24ull << 32), 0ull,
                                     tex24.data(), static_cast<uint32_t>(tex24.size()));
                gs.writeRegister(GS_REG_FRAME_1, (70ull) | (10ull << 16) | (uint64_t(GS_PSM_CT32) << 24));
                gs.writeRegister(GS_REG_SCISSOR_1, (639ull << 16) | (223ull << 48));
                gs.clearFramebufferContext(0u, 0x80000000u);
                gs.writeRegister(GS_REG_ALPHA_1, 0ull);
                gs.writeRegister(GS_REG_CLAMP_1, 0ull); // REPEAT (mode 0)
                gs.writeRegister(GS_REG_TEX1_1, 0ull);
                gs.writeRegister(GS_REG_TEX0_1, tex0Repeat24);
                gs.writeRegister(GS_REG_PRIM, 6ull | (1ull << 4) | (1ull << 8));
                gs.writeRegister(GS_REG_RGBAQ, 0x80808080ull | (0x3F800000ull << 32));
                gs.writeRegister(GS_REG_UV, (4ull) | (4ull << 16));
                gs.writeRegister(GS_REG_XYZ2, 0ull);
                gs.writeRegister(GS_REG_UV, ((23ull << 4) + 8ull) | (((23ull << 4) + 8ull) << 16));
                gs.writeRegister(GS_REG_XYZ2, (24ull << 4) | ((24ull << 4) << 16));
                const PresentationFrame fRep = vk->Present(req);
                const auto pMid = samplePx(fRep, 12u, 12u);
                const auto pRight = samplePx(fRep, 20u, 12u);
                t.IsTrue(pMid[1] > 230u && pMid[0] < 20u && pRight[2] > 230u && pRight[0] < 20u,
                         "Non-PoT 24x24 deferred sprite with CLAMP=REPEAT must keep bands intact");
            }

            // Pass 5: HD enabled + partial 8x8 upload inside 16x16 TEX0 + REGION_CLAMP must still decode full 16x16 on HD miss.
            std::vector<uint8_t> tex16Green(16u * 16u * 4u, 0u);
            for (size_t i = 0u; i < tex16Green.size(); i += 4u)
                tex16Green[i + 1u] = 255u, tex16Green[i + 3u] = 128u;
            std::vector<uint8_t> tex8Red(8u * 8u * 4u, 0u);
            for (size_t i = 0u; i < tex8Red.size(); i += 4u)
                tex8Red[i + 0u] = 255u, tex8Red[i + 3u] = 128u;
            gs.setTextureFilter(GSTexFilter::Bilinear, 1u);
            gs.uploadImageNative((0x1E80ull << 32) | (1ull << 48) | (uint64_t(GS_PSM_CT32) << 56),
                                 0ull, 16ull | (16ull << 32), 0ull,
                                 tex16Green.data(), static_cast<uint32_t>(tex16Green.size()));
            gs.uploadImageNative((0x1E80ull << 32) | (1ull << 48) | (uint64_t(GS_PSM_CT32) << 56),
                                 0ull, 8ull | (8ull << 32), 0ull,
                                 tex8Red.data(), static_cast<uint32_t>(tex8Red.size()));
            const uint64_t tex0Miss16 = 0x1E80ull | (1ull << 14) | (uint64_t(GS_PSM_CT32) << 20) |
                                        (4ull << 26) | (4ull << 30) | (1ull << 34) | (1ull << 35);
            const uint64_t regionClamp12 = 2ull | (2ull << 2) | (12ull << 4) | (12ull << 14) | (12ull << 24) | (12ull << 26);
            gs.writeRegister(GS_REG_FRAME_1, (70ull) | (10ull << 16) | (uint64_t(GS_PSM_CT32) << 24));
            gs.clearFramebufferContext(0u, 0x80000000u);
            gs.writeRegister(GS_REG_CLAMP_1, regionClamp12);
            gs.writeRegister(GS_REG_TEX0_1, tex0Miss16);
            gs.writeRegister(GS_REG_UV, (12ull << 4) | ((12ull << 4) << 16));
            gs.writeRegister(GS_REG_XYZ2, 0ull);
            gs.writeRegister(GS_REG_UV, (15ull << 4) | ((15ull << 4) << 16));
            gs.writeRegister(GS_REG_XYZ2, (32ull << 4) | ((32ull << 4) << 16));
            const PresentationFrame fMiss = vk->Present(req);
            const auto pMiss = samplePx(fMiss, 16u, 16u);
            t.IsTrue(pMiss[1] > 230u && pMiss[0] < 20u,
                     "HD miss with REGION_CLAMP past partial upload must still sample full 16x16 green region");

            // Pass 6: live filter switch between buffered draws flushes cleanly and stays responsive across prewarm.
            gs.setTextureFilter(GSTexFilter::Ps2, 1u);
            gs.clearFramebufferContext(0u, 0x80000000u);
            gs.writeRegister(GS_REG_CLAMP_1, 5ull);
            gs.writeRegister(GS_REG_TEX0_1, tex0Repeat24);
            gs.writeRegister(GS_REG_UV, (20ull << 4) | (4ull << 16)); // blue column
            gs.writeRegister(GS_REG_XYZ2, 0ull);
            gs.writeRegister(GS_REG_UV, (21ull << 4) | (5ull << 16));
            gs.writeRegister(GS_REG_XYZ2, (16ull << 4) | ((16ull << 4) << 16));
            gs.setTextureFilter(GSTexFilter::Bilinear, 16u);
            gs.writeRegister(GS_REG_UV, (12ull << 4) | (4ull << 16)); // green column
            gs.writeRegister(GS_REG_XYZ2, (16ull << 4) | (0ull << 16));
            gs.writeRegister(GS_REG_UV, (13ull << 4) | (5ull << 16));
            gs.writeRegister(GS_REG_XYZ2, (32ull << 4) | ((16ull << 4) << 16));
            const PresentationFrame fSw = vk->Present(req);
            const auto pLeft = samplePx(fSw, 8u, 8u);
            const auto pRight = samplePx(fSw, 24u, 8u);
            t.IsTrue(pLeft[2] > 220u && pRight[1] > 220u,
                     "Buffered draws before live setTextureFilter switch must flush with their original filter");

            gs.setTextureFilter(GSTexFilter::Ps2, 1u);
            gs.setRasterBackend(nullptr);
        });

        tc.Run("PS2W v1 scene key and widescreen.tsv manifest validation", [](TestCase &t)
        {
            const uint64_t kMps0 = ps2gs::computeCanonicalWidescreenSceneKey("mps:0");
            const uint64_t kMps12 = ps2gs::computeCanonicalWidescreenSceneKey("mps:12");
            t.IsTrue(kMps0 != 0u && kMps12 != 0u && kMps0 != kMps12,
                     "PS2W scene keys must be non-zero and distinct");
            t.Equals(ps2gs::computeCanonicalWidescreenSceneKey(""), uint64_t{0u},
                     "empty scene_id must return 0");
            t.Equals(ps2gs::computeCanonicalWidescreenSceneKey("mps:12"), kMps12,
                     "PS2W scene key must be deterministic");

            const fs::path baseDir = fs::temp_directory_path() / "ps2_ws_pack_test";
            std::error_code ec;
            fs::remove_all(baseDir, ec);

            const std::vector<uint8_t> ddsWs = makeTestDdsBc7(1708u, 896u, 1u, 98u);
            const uint64_t ddsHash = ps2gs::xxh3_64(ddsWs.data(), ddsWs.size());
            writeBinaryFile(baseDir / "widescreen/mps_012.dds", ddsWs);

            writeTextFile(baseDir / "pack.toml",
                          "format_version = 1\n"
                          "game_id = \"SLUS_203.47\"\n"
                          "hash = \"ps2t-v1-xxh3-64\"\n"
                          "index = \"textures.tsv\"\n"
                          "widescreen_index = \"widescreen.tsv\"\n");
            writeTextFile(baseDir / "textures.tsv",
                          "key\torig_w\torig_h\tscale\tformat\tpsm\talpha_mode\tfile_xxh3\trel_path\n");
            writeTextFile(baseDir / "widescreen.tsv",
                          "key\torig_w\torig_h\twide_w\tscale\tanchor_x\tformat\talpha_mode\tfile_xxh3\trel_path\n" +
                              hex64(kMps12) + "\t640\t448\t854\t2\t107\tdds_bc7\tps2_128\t" +
                              hex64(ddsHash) + "\twidescreen/mps_012.dds\n");

            ps2gs::HdTexturePack pack;
            const auto okRes = pack.load(baseDir, {"SLUS_203.47", true});
            t.IsTrue(okRes.ok, "valid widescreen.tsv pack must load: " + okRes.error);
            t.Equals(pack.widescreenSize(), size_t{1u}, "widescreenSize must be 1");
            const ps2gs::HdWidescreenEntry *entry = pack.findWidescreen(kMps12);
            t.IsTrue(entry != nullptr, "findWidescreen must resolve PS2W key");
            if (entry)
            {
                t.Equals(uint32_t{entry->wideW}, 854u, "wideW must match 854");
                t.Equals(uint32_t{entry->anchorX}, 107u, "anchorX must match 107");
                ps2gs::HdDecodedImage dec{};
                std::string err;
                t.IsTrue(pack.decodeWidescreenEntry(*entry, dec, &err), "decodeWidescreenEntry must succeed: " + err);
                t.Equals(dec.width, 1708u, "decoded width must be 854*2");
                t.Equals(dec.height, 896u, "decoded height must be 448*2");
            }

            // Reject invalid anchor_x > wide_w - orig_w
            writeTextFile(baseDir / "widescreen.tsv",
                          "key\torig_w\torig_h\twide_w\tscale\tanchor_x\tformat\talpha_mode\tfile_xxh3\trel_path\n" +
                              hex64(kMps12) + "\t640\t448\t854\t2\t300\tdds_bc7\tps2_128\t" +
                              hex64(ddsHash) + "\twidescreen/mps_012.dds\n");
            const auto badAnchor = pack.load(baseDir, {"SLUS_203.47", true});
            t.IsTrue(!badAnchor.ok, "anchor_x > wide_w - orig_w must be rejected");

            // Verify "set:" sorted canonical key matches contract spec.
            const uint64_t kSet = ps2gs::computeCanonicalWidescreenSceneKey("set:0123456789abcdef+fedcba9876543210");
            t.IsTrue(kSet != 0u && kSet != kMps12, "PS2W set: key must be non-zero and distinct");

            fs::remove_all(baseDir, ec);
        });

        tc.Run("widescreen.tsv single-texture backdrop expands in 16:9 and crops center in 4:3", [](TestCase &t)
        {
            auto vkOwned = GSVulkanBackend::CreateIfAvailable();
            if (!vkOwned || !vkOwned->HardwareRasterAvailable())
                return;

            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            PS2Memory mem;
            t.IsTrue(mem.initialize(), "memory initialize should succeed");

            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), &mem.gs(), &mem.gsRegMutex());
            gs.setRasterBackend(std::move(vkOwned));
            gs.setRenderScale(2u, GSScaleMode::Hardware);
            gs.setTextureFilter(GSTexFilter::Ps2, 1u);

            static constexpr uint32_t kOrigW = 640u, kOrigH = 448u, kWideW = 854u, kAnchorX = 107u;
            std::vector<uint8_t> src(kOrigW * kOrigH * 4u, 0u);
            for (size_t i = 0u; i < src.size(); i += 4u)
            {
                src[i + 2u] = 255u; // blue fallback if 1x
                src[i + 3u] = 128u;
            }
            const uint64_t texKey = ps2gs::computeCanonicalTextureKey(kOrigW, kOrigH, src.data());

            // Wings [0..107) and [747..854) = red; center [107..747) = green; bottom 16 rows = yellow.
            std::vector<uint8_t> wsRgba(kWideW * kOrigH * 4u, 0u);
            for (uint32_t y = 0u; y < kOrigH; ++y)
            {
                const bool inBottom = (y >= kOrigH - 16u);
                for (uint32_t x = 0u; x < kWideW; ++x)
                {
                    const size_t o = (size_t(y) * kWideW + x) * 4u;
                    const bool inCenter = (x >= kAnchorX && x < kAnchorX + kOrigW);
                    if (inBottom)
                    {
                        wsRgba[o + 0u] = 255u;
                        wsRgba[o + 1u] = 255u;
                    }
                    else
                    {
                        wsRgba[o + (inCenter ? 1u : 0u)] = 255u;
                    }
                    wsRgba[o + 3u] = 255u;
                }
            }
            const std::vector<uint8_t> wsPng = makeTestPng(kWideW, kOrigH, wsRgba);

            TempDirGuard tmp("ws_single_crop");
            writeBinaryFile(tmp.dir / "ws.png", wsPng);
            writeTextFile(tmp.dir / "pack.toml",
                          "format_version = 1\ngame_id = \"SLUS-20347\"\nhash = \"ps2t-v1-xxh3-64\"\n"
                          "index = \"textures.tsv\"\nwidescreen_index = \"widescreen.tsv\"\n");
            writeTextFile(tmp.dir / "textures.tsv",
                          "key\torig_w\torig_h\tscale\tformat\tpsm\talpha_mode\tfile_xxh3\trel_path\n");
            writeTextFile(tmp.dir / "widescreen.tsv",
                          "key\torig_w\torig_h\twide_w\tscale\tanchor_x\tformat\talpha_mode\tfile_xxh3\trel_path\n" +
                              hex64(texKey) + "\t640\t448\t854\t1\t107\tpng\tfull_255\t" +
                              hex64(ps2gs::xxh3_64(wsPng.data(), wsPng.size())) + "\tws.png\n");
            gs.setHdTextures(true, tmp.dir.string(), "SLUS-20347");

            gs.uploadImageNative((0x2400ull << 32) | (10ull << 48) | (uint64_t(GS_PSM_CT32) << 56),
                                 0ull, uint64_t(kOrigW) | (uint64_t(kOrigH) << 32), 0ull,
                                 src.data(), static_cast<uint32_t>(src.size()));
            mem.gs().pmode = 0x1ull;
            mem.gs().smode2 = 0x0ull;
            mem.gs().dispfb1 = 0ull | (10ull << 9) | (uint64_t(GS_PSM_CT32) << 15);
            mem.gs().display1 = (3ull << 23) | ((640ull * 4ull - 1ull) << 32) | (447ull << 44);
            // Draw context: 1024x512 CT32 texture (tw=10, th=9) with REGION_CLAMP [0..639] x [0..447]
            const uint64_t tex0 = 0x2400ull | (10ull << 14) | (uint64_t(GS_PSM_CT32) << 20) |
                                  (10ull << 26) | (9ull << 30) | (1ull << 34) | (1ull << 35);
            const uint64_t regionClamp = 2ull | (2ull << 2) | (639ull << 14) | (447ull << 34);
            auto drawScreen = [&](GSDrawTag tag = GSDrawTag::Background, uint32_t drawW = kOrigW, uint32_t drawH = kOrigH) {
                g_gsDrawTag.tag = static_cast<uint8_t>(tag);
                g_gsDrawTag.explicitTag = true;
                gs.writeRegister(GS_REG_FRAME_1, 0ull | (10ull << 16) | (uint64_t(GS_PSM_CT32) << 24));
                gs.writeRegister(GS_REG_SCISSOR_1, (639ull << 16) | (447ull << 48));
                gs.clearFramebufferContext(0u, 0x80000000u);
                gs.writeRegister(GS_REG_ZBUF_1, (140ull) | (uint64_t(GS_PSM_Z24) << 24) | (1ull << 32));
                gs.writeRegister(GS_REG_XYOFFSET_1, 0ull);
                gs.writeRegister(GS_REG_TEST_1, 0ull);
                gs.writeRegister(GS_REG_CLAMP_1, regionClamp);
                gs.writeRegister(GS_REG_TEX0_1, tex0);
                gs.writeRegister(GS_REG_PRIM, 6ull | (1ull << 4) | (1ull << 8));
                gs.writeRegister(GS_REG_RGBAQ, 0x80808080ull | (0x3F800000ull << 32));
                gs.writeRegister(GS_REG_UV, 0ull);
                gs.writeRegister(GS_REG_XYZ2, 0ull);
                gs.writeRegister(GS_REG_UV, (uint64_t(kOrigW) << 4) | ((uint64_t(kOrigH) << 4) << 16));
                gs.writeRegister(GS_REG_XYZ2, (uint64_t(drawW) << 4) | ((uint64_t(drawH) << 4) << 16));
                g_gsDrawTag = {};
            };

            ps2post::resetDefaults();
            ps2post::aspectMode.store(static_cast<int>(ps2post::AspectMode::SixteenNine), std::memory_order_relaxed);
            bool sawWide = false;
            for (int i = 0; i < 60; ++i)
            {
                drawScreen();
                gs.latchHostPresentationFrame(0u, false, static_cast<uint64_t>(i + 1));
                std::vector<uint8_t> px;
                uint32_t fw = 0u, fh = 0u;
                if (gs.copyLatchedHostPresentationFrame(px, fw, fh) && fw == 1280u && fh >= 896u)
                {
                    const size_t y = size_t(fh / 2u);
                    const size_t yBot = size_t(fh - 12u);
                    const uint8_t *lWing = px.data() + (y * fw + 20u) * 4u;
                    const uint8_t *rWing = px.data() + (y * fw + 1258u) * 4u;
                    const uint8_t *ctr = px.data() + (y * fw + 640u) * 4u;
                    const uint8_t *bot = px.data() + (yBot * fw + 640u) * 4u;
                    if (lWing[0] > 200u && lWing[1] < 40u &&
                        rWing[0] > 200u && rWing[1] < 40u &&
                        ctr[1] > 200u && ctr[0] < 40u &&
                        bot[0] > 200u && bot[1] > 200u && bot[2] < 40u)
                    {
                        sawWide = true;
                        break;
                    }
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            t.IsTrue(sawWide, "16:9 mode must expand widescreen.tsv with both red wings, green center, and intact bottom rows under REGION_CLAMP");

            // Check 16:9 and 16:10 Auto FramePacket contentAspect (never squashed to 1.6) and cleared set: key.
            ps2post::aspectMode.store(static_cast<int>(ps2post::AspectMode::Auto), std::memory_order_relaxed);
            ps2post::hostWindowAspect.store(1.6f, std::memory_order_relaxed);
            drawScreen();
            FramePacket widePkt{};
            t.IsTrue(gs.latchHostFramePacketGpu(0u, widePkt, false, 100ull), "latch 16:10/16:9 packet");
            t.IsTrue(widePkt.color.widescreen2dBackdrop && std::fabs(widePkt.contentAspect - (16.0f / 9.0f)) < 0.02f,
                     "full wideW widescreen2dBackdrop must report exact 16:9 contentAspect on 16:10 windows");
            t.Equals(gs.lastBackgroundSetKey(), uint64_t{0u},
                     "full-screen widescreen2dBackdrop must leave lastBackgroundSetKey cleared");

            // Non-fullscreen 1-texture Background draw must still populate single-key "set:<hex>" in lastBackgroundSetKey.
            drawScreen(GSDrawTag::Background, 320u, 224u);
            gs.latchHostPresentationFrame(0u, false, 1001ull);
            const uint64_t expectedSingleSet = ps2gs::computeCanonicalWidescreenSceneKey("set:" + hex64(texKey));
            t.Equals(gs.lastBackgroundSetKey(), expectedSingleSet,
                     "1-texture non-fullscreen Background draw must emit canonical set:<hex> key");

            // Switch to 4:3 mode -> must crop center [107..747) (all green across 0..640) and preserve bottom rows
            ps2post::aspectMode.store(static_cast<int>(ps2post::AspectMode::FourThree), std::memory_order_relaxed);
            drawScreen();
            gs.latchHostPresentationFrame(0u, false, 101ull);
            std::vector<uint8_t> px43;
            uint32_t fw43 = 0u, fh43 = 0u;
            t.IsTrue(gs.copyLatchedHostPresentationFrame(px43, fw43, fh43) && fw43 == 1280u && fh43 >= 896u,
                     "4:3 cropped present must succeed");
            const size_t y43 = size_t(fh43 / 2u);
            const size_t yBot43 = size_t(fh43 - 12u);
            const uint8_t *left43 = px43.data() + (y43 * fw43 + 20u) * 4u;
            const uint8_t *right43 = px43.data() + (y43 * fw43 + 1258u) * 4u;
            const uint8_t *bot43 = px43.data() + (yBot43 * fw43 + 640u) * 4u;
            t.IsTrue(left43[1] > 200u && left43[0] < 40u && right43[1] > 200u && right43[0] < 40u,
                     "4:3 mode must crop widescreen.tsv center across full width so wings do not appear");
            t.IsTrue(bot43[0] > 200u && bot43[1] > 200u && bot43[2] < 40u,
                     "4:3 cropped mode must keep bottom rows uncropped");

            drawScreen();
            FramePacket pkt43{};
            t.IsTrue(gs.latchHostFramePacketGpu(0u, pkt43, false, 102ull), "latch 4:3 packet");
            t.IsFalse(pkt43.color.widescreen2dBackdrop, "4:3 crop must not flag widescreen2dBackdrop");
            t.Equals(pkt43.contentAspect, 0.0f, "4:3 crop must leave contentAspect unset");

            ps2post::resetDefaults();
            gs.setRasterBackend(nullptr);
        });

        tc.Run("Etapa J.3 depth.tsv (png16, anti-8bit, shared peer paths) + lights.tsv (cap 16) + async GsHdTextureManager",
               [](TestCase &t)
        {
            auto makeTestPng16Gray = [](uint32_t w, uint32_t h, const std::vector<uint16_t> &vals) {
                std::vector<uint8_t> png = {0x89u, 'P', 'N', 'G', '\r', '\n', 0x1Au, '\n'};
                std::vector<uint8_t> ihdr;
                pushU32Be(ihdr, w);
                pushU32Be(ihdr, h);
                ihdr.push_back(16u); // bit depth 16
                ihdr.push_back(0u);  // grayscale
                ihdr.push_back(0u);
                ihdr.push_back(0u);
                ihdr.push_back(0u);
                appendPngChunk(png, "IHDR", ihdr);

                std::vector<uint8_t> raw;
                raw.reserve(static_cast<size_t>(h) * (1u + static_cast<size_t>(w) * 2u));
                for (uint32_t y = 0u; y < h; ++y)
                {
                    raw.push_back(0u);
                    for (uint32_t x = 0u; x < w; ++x)
                    {
                        const uint16_t v = vals[static_cast<size_t>(y) * w + x];
                        raw.push_back(static_cast<uint8_t>(v >> 8u));
                        raw.push_back(static_cast<uint8_t>(v & 0xFFu));
                    }
                }
                std::vector<uint8_t> z;
                z.push_back(0x78u);
                z.push_back(0x01u);
                size_t pos = 0u;
                while (pos < raw.size())
                {
                    const size_t chunk = std::min<size_t>(raw.size() - pos, 65535u);
                    const bool last = (pos + chunk == raw.size());
                    z.push_back(last ? 1u : 0u);
                    const uint16_t len16 = static_cast<uint16_t>(chunk);
                    const uint16_t nlen16 = static_cast<uint16_t>(~len16);
                    z.push_back(static_cast<uint8_t>(len16 & 0xFFu));
                    z.push_back(static_cast<uint8_t>(len16 >> 8u));
                    z.push_back(static_cast<uint8_t>(nlen16 & 0xFFu));
                    z.push_back(static_cast<uint8_t>(nlen16 >> 8u));
                    z.insert(z.end(), raw.begin() + static_cast<std::ptrdiff_t>(pos),
                             raw.begin() + static_cast<std::ptrdiff_t>(pos + chunk));
                    pos += chunk;
                }
                pushU32Be(z, adler32(raw.data(), raw.size()));
                appendPngChunk(png, "IDAT", z);
                appendPngChunk(png, "IEND", {});
                return png;
            };
            auto writeBin = [](const fs::path &p, const std::vector<uint8_t> &b) {
                fs::create_directories(p.parent_path());
                std::ofstream f(p, std::ios::binary);
                f.write(reinterpret_cast<const char *>(b.data()), static_cast<std::streamsize>(b.size()));
            };
            auto writeTxt = [](const fs::path &p, const std::string &s) {
                fs::create_directories(p.parent_path());
                std::ofstream f(p, std::ios::binary);
                f.write(s.data(), static_cast<std::streamsize>(s.size()));
            };

            TempDirGuard tmp("ete_j3");
            const uint32_t ow = 16u, oh = 8u, ww = 24u, sc = 2u;
            std::vector<uint16_t> dVals(size_t(ww * sc) * (oh * sc), 32768u);
            dVals[0] = 0u;
            dVals.back() = 65535u;
            const std::vector<uint8_t> png16 = makeTestPng16Gray(ww * sc, oh * sc, dVals);
            const uint64_t depthHash = ps2gs::xxh3_64(png16.data(), png16.size());
            writeBin(tmp.dir / "depth" / "S0.png", png16);

            const uint64_t k1 = ps2gs::computeCanonicalWidescreenSceneKey("mps:10");
            const uint64_t k2 = ps2gs::computeCanonicalWidescreenSceneKey("mps:11");
            writeTxt(tmp.dir / "pack.toml",
                     "format_version = 1\n"
                     "game_id = \"SLUS-20347\"\n"
                     "hash = \"ps2t-v1-xxh3-64\"\n"
                     "index = \"textures.tsv\"\n"
                     "depth_index = \"depth.tsv\"\n"
                     "lights_index = \"lights.tsv\"\n");
            writeTxt(tmp.dir / "textures.tsv",
                     "key\torig_w\torig_h\tscale\tformat\tpsm\talpha_mode\tfile_xxh3\trel_path\n");
            // Two peer keys sharing the same rel_path_depth + panoramic wide_w == orig_w row on k2.
            writeTxt(tmp.dir / "depth.tsv",
                     "key\torig_w\torig_h\twide_w\tscale\tanchor_x\tdepth_scale\tdepth_bias\t"
                     "format_depth\tformat_normal\tfile_depth_xxh3\trel_path_depth\tfile_normal_xxh3\trel_path_normal\n" +
                         hex64(k1) + "\t16\t8\t24\t2\t4\t100.0\t12.5\tpng16\tnone\t" + hex64(depthHash) +
                         "\tdepth/S0.png\t0000000000000000\t-\n" +
                         hex64(k2) + "\t24\t8\t24\t2\t0\t100.0\t12.5\tpng16\tnone\t" + hex64(depthHash) +
                         "\tdepth/S0.png\t0000000000000000\t-\n");

            // 18 lights for k1 -> must cap at 16 cleanly.
            std::string lts =
                "key\torig_w\torig_h\twide_w\tanchor_x\tu\tv\tradius_2d\tintensity\t"
                "r\tg\tb\tpos_x\tpos_y\tpos_z\tradius_3d\tkind\tflags\n";
            for (int i = 0; i < 18; ++i)
            {
                lts += hex64(k1) + "\t16\t8\t24\t4\t0.50\t0.25\t0.05\t1.2\t255\t180\t100\t1.0\t2.0\t3.0\t5.0\tlantern\t1\n";
            }
            writeTxt(tmp.dir / "lights.tsv", lts);

            ps2gs::HdTexturePack pack;
            const auto res = pack.load(tmp.dir, {"SLUS-20347", true});
            t.IsTrue(res.ok, "ETE pack with depth.tsv (shared peer paths + panoramic) and lights.tsv loads cleanly: " + res.error);
            t.Equals(pack.depthSize(), size_t(2u), "2 depth entries loaded");
            t.Equals(pack.lightsSceneCount(), size_t(1u), "1 scene with lights");
            t.Equals(pack.lightsEntryCount(), size_t(16u), "lights capped at 16 per scene");

            const ps2gs::HdDepthEntry *de = pack.findDepth(k1);
            t.IsTrue(de != nullptr, "findDepth locates k1");
            ps2gs::HdDecodedDepth dec{};
            std::string decErr;
            t.IsTrue(de && pack.decodeDepthEntry(*de, dec, &decErr), "decodeDepthEntry decodes png16: " + decErr);
            t.Equals(dec.width, ww * sc, "decoded depth width matches");
            t.Equals(dec.height, oh * sc, "decoded depth height matches");
            t.Equals(dec.depthData.size(), size_t(ww * sc) * (oh * sc) * 2u, "decoded png16 is 16-bit R16");

            // Async GsHdTextureManager lookup & queryLights
            ps2gs::GsHdTextureManager mgr;
            t.IsTrue(mgr.configure(true, tmp.dir.string(), "SLUS-20347"), "GsHdTextureManager configures depth+lights pack");
            t.IsTrue(mgr.hasDepthEntry(k1), "hasDepthEntry detects valid depth key");
            t.IsFalse(mgr.hasDepthEntry(0x9999ull), "hasDepthEntry rejects unknown key");
            std::shared_ptr<const GSEteDepthMap> asyncMap;
            for (int attempt = 0; attempt < 100 && !asyncMap; ++attempt)
            {
                asyncMap = mgr.depthLookupOrRequest(k1);
                if (!asyncMap)
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            t.IsTrue(asyncMap != nullptr && asyncMap->width == ww * sc && asyncMap->depthScale == 100.0f,
                     "GsHdTextureManager asynchronously decodes and caches ETE depth map");
            std::vector<GSSceneLight> queried;
            mgr.queryLights(k1, queried);
            t.Equals(queried.size(), size_t(16u), "GsHdTextureManager::queryLights returns capped 16 lights");
            mgr.shutdown();

            // 8-bit PNG in depth.tsv must be rejected!
            std::vector<uint8_t> rgba8(size_t(ww * sc) * (oh * sc) * 4u, 128u);
            const std::vector<uint8_t> png8 = makeTestPng(ww * sc, oh * sc, rgba8);
            const uint64_t h8 = ps2gs::xxh3_64(png8.data(), png8.size());
            writeBin(tmp.dir / "depth" / "BAD8.png", png8);
            writeTxt(tmp.dir / "depth.tsv",
                     "key\torig_w\torig_h\twide_w\tscale\tanchor_x\tdepth_scale\tdepth_bias\t"
                     "format_depth\tformat_normal\tfile_depth_xxh3\trel_path_depth\tfile_normal_xxh3\trel_path_normal\n" +
                         hex64(k1) + "\t16\t8\t24\t2\t4\t100.0\t12.5\tpng16\tnone\t" + hex64(h8) +
                         "\tdepth/BAD8.png\t0000000000000000\t-\n");
            const auto bad8 = pack.load(tmp.dir, {"SLUS-20347", true});
            t.IsFalse(bad8.ok, "8-bit PNG in depth.tsv must be rejected");
        });

        tc.Run("Multi-chunk T4 upload memo >=65536 px and dynamic GPU texture reuse", [](TestCase &t)
        {
            auto vkOwned = GSVulkanBackend::CreateIfAvailable();
            if (!vkOwned || !vkOwned->HardwareRasterAvailable())
                return;

            // Regression for startPixel>=65536 memo collision: upload 1024x128 T4 as two identical 65536-px chunks
            // overwriting a non-zero previous texture, then verify HD replacement matches the fully-overwritten texture.
            constexpr uint32_t kW = 1024u, kH = 128u, kHalfPx = 65536u;
            std::vector<uint8_t> clutBytes(16u * 4u, 0u);
            for (uint32_t i = 0; i < 16u; ++i)
            {
                clutBytes[i * 4u + 0u] = static_cast<uint8_t>(i * 16u + 8u);
                clutBytes[i * 4u + 1u] = static_cast<uint8_t>(240u - i * 12u);
                clutBytes[i * 4u + 2u] = 96u;
                clutBytes[i * 4u + 3u] = 128u;
            }
            std::vector<uint8_t> expectedRgba(static_cast<size_t>(kW) * kH * 4u, 0u);
            for (size_t i = 0; i < static_cast<size_t>(kW) * kH; ++i)
            {
                expectedRgba[i * 4u + 0u] = clutBytes[3u * 4u + 0u];
                expectedRgba[i * 4u + 1u] = clutBytes[3u * 4u + 1u];
                expectedRgba[i * 4u + 2u] = clutBytes[3u * 4u + 2u];
                expectedRgba[i * 4u + 3u] = clutBytes[3u * 4u + 3u];
            }
            const uint64_t expectedKey = ps2gs::computeCanonicalTextureKey(kW, kH, expectedRgba.data());

            TempDirGuard tmp("t4_chunk_memo");
            std::vector<uint8_t> hdPx(static_cast<size_t>(kW) * kH * 4u, 0u);
            for (size_t i = 0; i < static_cast<size_t>(kW) * kH; ++i)
            {
                hdPx[i * 4u + 0u] = 10u;
                hdPx[i * 4u + 1u] = 245u;
                hdPx[i * 4u + 2u] = 20u;
                hdPx[i * 4u + 3u] = 255u;
            }
            const auto hdPng = makeTestPng(kW, kH, hdPx);
            writeBinaryFile(tmp.dir / "green.png", hdPng);
            writeTextFile(tmp.dir / "pack.toml",
                          "format_version = 1\ngame_id = \"SLUS-20347\"\nhash = \"ps2t-v1-xxh3-64\"\nindex = \"textures.tsv\"\n");
            writeTextFile(tmp.dir / "textures.tsv",
                          "key\torig_w\torig_h\tscale\tformat\tpsm\talpha_mode\tfile_xxh3\trel_path\n" +
                              hex64(expectedKey) + "\t1024\t128\t1\tpng\tt4\tps2_128\t" +
                              hex64(ps2gs::xxh3_64(hdPng.data(), hdPng.size())) + "\tgreen.png\n");

            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            PS2Memory mem;
            t.IsTrue(mem.initialize(), "memory initialize should succeed");
            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), &mem.gs(), &mem.gsRegMutex());
            GSVulkanBackend *vk = vkOwned.get();
            gs.setRasterBackend(std::move(vkOwned));
            gs.setRenderScale(2u, GSScaleMode::Hardware);
            gs.setHdTextures(true, tmp.dir.string(), "SLUS-20347");
            t.IsTrue(gs.hdTexturesEnabled(), "HD pack configure should succeed");

            // Upload CLUT at block 0x1800 and prime T4 texture at 0x2000 with index 7 everywhere, then drain async GS.
            gs.uploadImageNative((0x1800ull << 32) | (1ull << 48) | (uint64_t(GS_PSM_CT32) << 56),
                                 0ull, 8ull | (2ull << 32), 0ull, clutBytes.data(), static_cast<uint32_t>(clutBytes.size()));
            std::vector<uint8_t> initT4(static_cast<size_t>(kW) * kH / 2u, 0x77u);
            gs.uploadImageNative((0x2000ull << 32) | (16ull << 48) | (uint64_t(GS_PSM_T4) << 56),
                                 0ull, uint64_t(kW) | (uint64_t(kH) << 32), 0ull, initT4.data(), static_cast<uint32_t>(initT4.size()));
            (void)gs.ReadVram(GS_PSM_CT32, 0u, 1u, 0u, 0u); // drains async GS queue before direct vk->BeginTransfer

            // Now overwrite via two identical 65536-pixel chunks (startPixel=0 and startPixel=65536) with index 3.
            std::vector<uint8_t> halfChunk(kHalfPx / 2u, 0x33u);
            GSTransferCommand xfer{};
            xfer.bitbltbuf.dbp = 0x2000u; xfer.bitbltbuf.dbw = 16u; xfer.bitbltbuf.dpsm = GS_PSM_T4;
            xfer.trxreg.rrw = kW; xfer.trxreg.rrh = kH;
            xfer.direction = 0u;
            vk->BeginTransfer(xfer);
            vk->UploadImage(halfChunk.data(), static_cast<uint32_t>(halfChunk.size()));
            vk->UploadImage(halfChunk.data(), static_cast<uint32_t>(halfChunk.size()));

            GSPresentationRequest req{};
            req.pmode = (1ull << 1) | (1ull << 2) | (0x80ull << 8);
            req.smode2 = 1ull;
            req.dispfb2 = 70ull | (10ull << 9) | (uint64_t(GS_PSM_CT32) << 15);
            req.display2 = 636ull | (32ull << 12) | (3ull << 23) | (2559ull << 32) | (223ull << 44);

            bool sawGreen = false;
            std::array<uint8_t, 4> lastPx{};
            for (int iter = 0; iter < 40 && !sawGreen; ++iter)
            {
                gs.clearFramebufferContext(0u, 0x80000000u);
                gs.writeRegister(GS_REG_FRAME_1, 70ull | (10ull << 16) | (uint64_t(GS_PSM_CT32) << 24));
                gs.writeRegister(GS_REG_ZBUF_1, 140ull | (uint64_t(GS_PSM_Z24) << 24) | (1ull << 32));
                gs.writeRegister(GS_REG_SCISSOR_1, (639ull << 16) | (223ull << 48));
                gs.writeRegister(GS_REG_XYOFFSET_1, 0ull);
                gs.writeRegister(GS_REG_TEST_1, (1ull << 16) | (1ull << 17));
                gs.writeRegister(GS_REG_CLAMP_1, 5ull);
                gs.writeRegister(GS_REG_TEX1_1, 0ull);
                const uint64_t tex0 = 0x2000ull | (16ull << 14) | (uint64_t(GS_PSM_T4) << 20) |
                                      (10ull << 26) | (7ull << 30) | (1ull << 34) | (1ull << 35) |
                                      (0x1800ull << 37) | (uint64_t(GS_PSM_CT32) << 51) | (1ull << 61);
                gs.writeRegister(GS_REG_TEX0_1, tex0);
                gs.writeRegister(GS_REG_PRIM, 6ull | (1ull << 4) | (1ull << 8));
                gs.writeRegister(GS_REG_RGBAQ, 0x80808080ull | (0x3F800000ull << 32));
                gs.writeRegister(GS_REG_UV, 0ull);
                gs.writeRegister(GS_REG_XYZ2, 0ull);
                gs.writeRegister(GS_REG_UV, (uint64_t(kW - 1u) << 4) | ((uint64_t(kH - 1u) << 4) << 16));
                gs.writeRegister(GS_REG_XYZ2, (64ull << 4) | ((64ull << 4) << 16));
                PresentationFrame f = vk->Present(req);
                if (f && f.width > 32u && f.height > 32u)
                {
                    const size_t off = (size_t(16u) * f.width + 16u) * 4u;
                    if (f.pixels.size() > off + 3u)
                    {
                        lastPx = {f.pixels[off + 0u], f.pixels[off + 1u], f.pixels[off + 2u], f.pixels[off + 3u]};
                        if (lastPx[1] > 200u && lastPx[0] < 40u)
                            sawGreen = true;
                    }
                }
                if (!sawGreen)
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            t.IsTrue(sawGreen, "multi-chunk T4 upload with startPixel>=65536 must update shadow VRAM and match HD pack (got " +
                                   std::to_string(lastPx[0]) + "," + std::to_string(lastPx[1]) + "," +
                                   std::to_string(lastPx[2]) + "," + std::to_string(lastPx[3]) + ")");
            gs.setRasterBackend(nullptr);
        });

        tc.Run("HD PNG and BC7 modes 0-7 alpha bounds and exact ATE/ABE elision parity", [](TestCase &t)
        {
            TempDirGuard tmp("alpha_bounds");
            // 1) PNG alpha bounds: opaque (255 -> 128 in Ps2_128, 255 in Full_255), semi (64 -> 32), cutout snap (<=12 -> 0).
            auto testPngBounds = [&](const std::string &name, uint8_t a0, uint8_t a1, const char *modeStr,
                                     uint8_t expMin, uint8_t expMax) {
                std::vector<uint8_t> px(4u * 4u * 4u, 200u);
                for (size_t i = 0; i < 16u; ++i)
                    px[i * 4u + 3u] = (i & 1u) ? a1 : a0;
                const auto png = makeTestPng(4u, 4u, px);
                writeBinaryFile(tmp.dir / (name + ".png"), png);
                const uint64_t key = ps2gs::xxh3_64(name.data(), name.size()) | 1ull;
                writeTextFile(tmp.dir / "pack.toml",
                              "format_version = 1\ngame_id = \"SLUS-20347\"\nhash = \"ps2t-v1-xxh3-64\"\nindex = \"textures.tsv\"\n");
                writeTextFile(tmp.dir / "textures.tsv",
                              "key\torig_w\torig_h\tscale\tformat\tpsm\talpha_mode\tfile_xxh3\trel_path\n" +
                                  hex64(key) + "\t2\t2\t2\tpng\tct32\t" + modeStr + "\t" +
                                  hex64(ps2gs::xxh3_64(png.data(), png.size())) + "\t" + name + ".png\n");
                ps2gs::HdTexturePack pack;
                const auto loadRes = pack.load(tmp.dir, {"SLUS-20347", true});
                t.IsTrue(loadRes.ok, "PNG bounds pack load: " + loadRes.error);
                const ps2gs::HdTextureEntry *e = pack.find(key);
                t.IsTrue(e != nullptr, "PNG bounds entry found");
                ps2gs::HdDecodedImage dec{};
                std::string err;
                t.IsTrue(e && pack.decodeEntry(*e, dec, &err), "PNG decode: " + err);
                t.Equals(dec.minPs2Alpha, expMin, name + " minPs2Alpha");
                t.Equals(dec.maxPs2Alpha, expMax, name + " maxPs2Alpha");
            };
            testPngBounds("png_opaque128", 255u, 255u, "ps2_128", 128u, 128u);
            testPngBounds("png_opaque255", 255u, 255u, "full_255", 255u, 255u);
            testPngBounds("png_cutout_snap", 10u, 255u, "ps2_128", 0u, 128u);

            // 2) BC7 modes 0-7 + invalid mode alpha bounds.
            auto testBc7Block = [&](const std::string &name, uint64_t lo, uint64_t hi, const char *modeStr,
                                    uint8_t expMin, uint8_t expMax) {
                std::array<uint8_t, 16> blk{};
                std::memcpy(blk.data(), &lo, 8u);
                std::memcpy(blk.data() + 8u, &hi, 8u);
                const auto dds = makeTestDdsBc7(4u, 4u, 1u, 98u, &blk);
                writeBinaryFile(tmp.dir / (name + ".dds"), dds);
                const uint64_t key = ps2gs::xxh3_64(name.data(), name.size()) | 1ull;
                writeTextFile(tmp.dir / "pack.toml",
                              "format_version = 1\ngame_id = \"SLUS-20347\"\nhash = \"ps2t-v1-xxh3-64\"\nindex = \"textures.tsv\"\n");
                writeTextFile(tmp.dir / "textures.tsv",
                              "key\torig_w\torig_h\tscale\tformat\tpsm\talpha_mode\tfile_xxh3\trel_path\n" +
                                  hex64(key) + "\t2\t2\t2\tdds_bc7\tct32\t" + modeStr + "\t" +
                                  hex64(ps2gs::xxh3_64(dds.data(), dds.size())) + "\t" + name + ".dds\n");
                ps2gs::HdTexturePack pack;
                t.IsTrue(pack.load(tmp.dir, {"SLUS-20347", true}).ok, name + " load");
                const ps2gs::HdTextureEntry *e = pack.find(key);
                ps2gs::HdDecodedImage dec{};
                t.IsTrue(e && pack.decodeEntry(*e, dec), name + " decode");
                t.Equals(dec.minPs2Alpha, expMin, name + " minPs2Alpha");
                t.Equals(dec.maxPs2Alpha, expMax, name + " maxPs2Alpha");
            };
            // Mode 1 (opaque 255)
            testBc7Block("bc7_m1", 1ull << 1u, 0ull, "ps2_128", 128u, 128u);
            // Mode 4 rot=0 a0=a1=0x3F (255) vs rot=1 r0=r1=0 (swapped with A -> 0!)
            testBc7Block("bc7_m4_rot0_opaque", (1ull << 4u) | (0xFFFull << 38u), 0ull, "ps2_128", 128u, 128u);
            testBc7Block("bc7_m4_rot1_zero", (1ull << 4u) | (1ull << 5u) | (0xFFFull << 38u), 0ull, "full_255", 0u, 0u);
            // Mode 5 rot=0 a0=a1=0xFF (255) vs rot=2 g0=g1=0x7F (255)
            testBc7Block("bc7_m5_rot0_opaque", (1ull << 5u) | (0x3FFFull << 50u), 0x3ull, "ps2_128", 128u, 128u);
            testBc7Block("bc7_m5_rot2_opaque", (1ull << 5u) | (2ull << 6u) | (0x3FFFull << 22u), 0ull, "ps2_128", 128u, 128u);
            // Mode 6 a0=a1=0x7F, p0=p1=1 -> A=255 -> Ps2 128; and a0=0, a1=0x7F, p0=0, p1=1 -> [0, 128]
            testBc7Block("bc7_m6_opaque", (1ull << 6u) | (0x3FFFull << 49u) | (1ull << 63u), 1ull, "ps2_128", 128u, 128u);
            testBc7Block("bc7_m6_mixed", (1ull << 6u) | (0x7Full << 56u), 1ull, "ps2_128", 0u, 128u);
            // Mode 7 all 4 alpha endpoints 0x1F + 4 p-bits = 1 -> 255
            testBc7Block("bc7_m7_opaque", 1ull << 7u, (0xFFFFFull << 10u) | (0xFull << 30u), "ps2_128", 128u, 128u);
            // Invalid mode (byte0 == 0) -> (0,0,0,0)
            testBc7Block("bc7_invalid", 0ull, 0ull, "full_255", 0u, 0u);

            // 3) Real Vulkan GPU parity check: ATE=GEQUAL AFAIL=FB_ONLY + ABE=1 opaque/semi/fail vs 1x compute reference.
            auto vkOwned = GSVulkanBackend::CreateIfAvailable();
            if (!vkOwned || !vkOwned->HardwareRasterAvailable())
                return;
            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            PS2Memory mem;
            t.IsTrue(mem.initialize(), "memory initialize");
            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), &mem.gs(), &mem.gsRegMutex());
            GSVulkanBackend *vk = vkOwned.get();
            gs.setRasterBackend(std::move(vkOwned));
            gs.setRenderScale(2u, GSScaleMode::Hardware);

            // Upload 16x16 CT24 texture (TA0=128, AEM=0 -> exact alpha 128) and 16x16 CT16 (TA0=0, TA1=128, mixed).
            std::vector<uint8_t> ct24(16u * 16u * 3u, 0u);
            for (size_t i = 0; i < 16u * 16u; ++i) { ct24[i * 3u + 0u] = 220u; ct24[i * 3u + 1u] = 40u; ct24[i * 3u + 2u] = 60u; }
            gs.uploadImageNative((0x1900ull << 32) | (1ull << 48) | (uint64_t(GS_PSM_CT24) << 56),
                                 0ull, 16ull | (16ull << 32), 0ull, ct24.data(), static_cast<uint32_t>(ct24.size()));
            std::vector<uint16_t> ct16(16u * 16u, 0u);
            for (size_t i = 0; i < 16u * 16u; ++i) ct16[i] = (i & 1u) ? 0x83E0u : 0x001Fu; // alternating A=1 green / A=0 red
            gs.uploadImageNative((0x1A00ull << 32) | (1ull << 48) | (uint64_t(GS_PSM_CT16) << 56),
                                 0ull, 16ull | (16ull << 32), 0ull, reinterpret_cast<const uint8_t *>(ct16.data()),
                                 static_cast<uint32_t>(ct16.size() * 2u));

            auto drawScene = [&](bool use1x) {
                gs.setRenderScale(use1x ? 1u : 2u, use1x ? GSScaleMode::Replicate : GSScaleMode::Hardware);
                gs.clearFramebufferContext(0u, 0x80102030u);
                gs.writeRegister(GS_REG_FRAME_1, 70ull | (10ull << 16) | (uint64_t(GS_PSM_CT32) << 24));
                gs.writeRegister(GS_REG_ZBUF_1, 140ull | (uint64_t(GS_PSM_Z24) << 24));
                gs.writeRegister(GS_REG_SCISSOR_1, (639ull << 16) | (223ull << 48));
                gs.writeRegister(GS_REG_XYOFFSET_1, 0ull);
                gs.writeRegister(GS_REG_CLAMP_1, 5ull);
                gs.writeRegister(GS_REG_TEX1_1, 0ull);
                gs.writeRegister(GS_REG_TEXA, 128ull | (128ull << 32)); // TA0=128, AEM=0, TA1=128
                gs.writeRegister(GS_REG_ALPHA_1, 0x44ull); // (Cs - Cd) * As + Cd
                // Draw 1: always-pass opaque (ATE=1, GEQUAL 126, FB_ONLY) + ABE=1 with As=128 -> elided to opaque!
                gs.writeRegister(GS_REG_TEST_1, 1ull | (5ull << 1) | (126ull << 4) | (1ull << 12) | (1ull << 16) | (2ull << 17));
                gs.writeRegister(GS_REG_TEX0_1, 0x1900ull | (1ull << 14) | (uint64_t(GS_PSM_CT24) << 20) |
                                                    (4ull << 26) | (4ull << 30) | (1ull << 34) | (0ull << 35));
                gs.writeRegister(GS_REG_PRIM, 6ull | (1ull << 4) | (1ull << 6) | (1ull << 8)); // SPRITE | TME | ABE | FST
                gs.writeRegister(GS_REG_RGBAQ, 0x80808080ull | (0x3F800000ull << 32));
                gs.writeRegister(GS_REG_UV, 0ull);
                gs.writeRegister(GS_REG_XYZ2, (0ull) | (500ull << 32));
                gs.writeRegister(GS_REG_UV, (16ull << 4) | ((16ull << 4) << 16));
                gs.writeRegister(GS_REG_XYZ2, (32ull << 4) | ((32ull << 4) << 16) | (500ull << 32));
                // Draw 2: always-fail (ATST=GREATER, AREF=128, AFAIL=FB_ONLY) at higher Z (1000) -> writes RGB, NOT Z!
                gs.writeRegister(GS_REG_TEST_1, 1ull | (6ull << 1) | (128ull << 4) | (1ull << 12) | (1ull << 16) | (2ull << 17));
                gs.writeRegister(GS_REG_RGBAQ, 0x8020E040ull | (0x3F800000ull << 32));
                gs.writeRegister(GS_REG_UV, 0ull);
                gs.writeRegister(GS_REG_XYZ2, (32ull << 4) | (1000ull << 32));
                gs.writeRegister(GS_REG_UV, (16ull << 4) | ((16ull << 4) << 16));
                gs.writeRegister(GS_REG_XYZ2, (64ull << 4) | ((32ull << 4) << 16) | (1000ull << 32));
                // Draw 3: mixed alpha CT16 (TA0=0, TA1=128) with GEQUAL 64, AFAIL=FB_ONLY -> must keep twoPass!
                gs.writeRegister(GS_REG_TEXA, 0ull | (128ull << 32));
                gs.writeRegister(GS_REG_TEST_1, 1ull | (5ull << 1) | (64ull << 4) | (1ull << 12) | (1ull << 16) | (2ull << 17));
                gs.writeRegister(GS_REG_TEX0_1, 0x1A00ull | (1ull << 14) | (uint64_t(GS_PSM_CT16) << 20) |
                                                    (4ull << 26) | (4ull << 30) | (1ull << 34) | (1ull << 35));
                gs.writeRegister(GS_REG_RGBAQ, 0x80808080ull | (0x3F800000ull << 32));
                gs.writeRegister(GS_REG_UV, 0ull);
                gs.writeRegister(GS_REG_XYZ2, (64ull << 4) | (800ull << 32));
                gs.writeRegister(GS_REG_UV, (16ull << 4) | ((16ull << 4) << 16));
                gs.writeRegister(GS_REG_XYZ2, (96ull << 4) | ((32ull << 4) << 16) | (800ull << 32));

                // Draw 4: T4 + CT32 CLUT opaque (alpha=128) + Gouraud triangle (iip=1) MODULATE + ABE=1 FIX=128
                std::vector<uint8_t> t4Clut(16u * 4u, 0u);
                for (uint32_t i = 0u; i < 16u; ++i) { t4Clut[i * 4u + 0u] = 40u; t4Clut[i * 4u + 1u] = 180u; t4Clut[i * 4u + 2u] = 220u; t4Clut[i * 4u + 3u] = 128u; }
                gs.uploadImageNative((0x1B00ull << 32) | (1ull << 48) | (uint64_t(GS_PSM_CT32) << 56),
                                     0ull, 8ull | (2ull << 32), 0ull, t4Clut.data(), static_cast<uint32_t>(t4Clut.size()));
                std::vector<uint8_t> t4Idx(16u * 16u / 2u, 0x22u);
                gs.uploadImageNative((0x1C00ull << 32) | (1ull << 48) | (uint64_t(GS_PSM_T4) << 56),
                                     0ull, 16ull | (16ull << 32), 0ull, t4Idx.data(), static_cast<uint32_t>(t4Idx.size()));
                gs.writeRegister(GS_REG_ALPHA_1, 0x64ull | (128ull << 32)); // A=0, B=1, C=FIX(2), D=1, FIX=128 -> opaque!
                gs.writeRegister(GS_REG_TEST_1, 1ull | (5ull << 1) | (126ull << 4) | (1ull << 12) | (1ull << 16) | (2ull << 17));
                gs.writeRegister(GS_REG_TEX0_1, 0x1C00ull | (1ull << 14) | (uint64_t(GS_PSM_T4) << 20) |
                                                    (4ull << 26) | (4ull << 30) | (1ull << 34) | (0ull << 35) |
                                                    (0x1B00ull << 37) | (uint64_t(GS_PSM_CT32) << 51) | (1ull << 61));
                gs.writeRegister(GS_REG_PRIM, 3ull | (1ull << 3) | (1ull << 4) | (1ull << 6) | (1ull << 8)); // TRI | IIP | TME | ABE | FST
                gs.writeRegister(GS_REG_RGBAQ, 0x80808080ull | (0x3F800000ull << 32));
                gs.writeRegister(GS_REG_UV, 0ull);
                gs.writeRegister(GS_REG_XYZ2, (96ull << 4) | (900ull << 32));
                gs.writeRegister(GS_REG_RGBAQ, 0x40808080ull | (0x3F800000ull << 32)); // varying vertex alpha 64 -> must NOT elide!
                gs.writeRegister(GS_REG_UV, (16ull << 4));
                gs.writeRegister(GS_REG_XYZ2, (128ull << 4) | (900ull << 32));
                gs.writeRegister(GS_REG_RGBAQ, 0x80808080ull | (0x3F800000ull << 32));
                gs.writeRegister(GS_REG_UV, (16ull << 4) | ((16ull << 4) << 16));
                gs.writeRegister(GS_REG_XYZ2, (128ull << 4) | ((32ull << 4) << 16) | (900ull << 32));

                // Draw 5: PABE=1 with As=64 (<128 -> skips blend -> ABE elided) + kKeySingle check (PABE=0, As=64)
                gs.writeRegister(GS_REG_ALPHA_1, 0x44ull);
                gs.writeRegister(GS_REG_PABE, 1ull);
                gs.writeRegister(GS_REG_TEST_1, (1ull << 16) | (2ull << 17));
                gs.writeRegister(GS_REG_PRIM, 6ull | (1ull << 6)); // untextured SPRITE | ABE
                gs.writeRegister(GS_REG_RGBAQ, 0x40D06020ull | (0x3F800000ull << 32));
                gs.writeRegister(GS_REG_XYZ2, (128ull << 4) | (950ull << 32));
                gs.writeRegister(GS_REG_XYZ2, (144ull << 4) | ((32ull << 4) << 16) | (950ull << 32));
                gs.writeRegister(GS_REG_PABE, 0ull);
                gs.writeRegister(GS_REG_PRIM, 6ull | (1ull << 4) | (1ull << 6) | (1ull << 8)); // textured SPRITE | ABE (As=64 -> kKeySingle)
                gs.writeRegister(GS_REG_RGBAQ, 0x40808080ull | (0x3F800000ull << 32));
                gs.writeRegister(GS_REG_UV, 0ull);
                gs.writeRegister(GS_REG_XYZ2, (144ull << 4) | (950ull << 32));
                gs.writeRegister(GS_REG_UV, (16ull << 4) | ((16ull << 4) << 16));
                gs.writeRegister(GS_REG_XYZ2, (160ull << 4) | ((32ull << 4) << 16) | (950ull << 32));
            };
            GSPresentationRequest req{};
            req.pmode = (1ull << 1) | (1ull << 2) | (0x80ull << 8);
            req.smode2 = 1ull;
            req.dispfb2 = 70ull | (10ull << 9) | (uint64_t(GS_PSM_CT32) << 15);
            req.display2 = 636ull | (32ull << 12) | (3ull << 23) | (2559ull << 32) | (223ull << 44);
            drawScene(true);
            const PresentationFrame ref1x = vk->Present(req);
            drawScene(false);
            const PresentationFrame hw2x = vk->Present(req);
            t.IsTrue(static_cast<bool>(ref1x) && static_cast<bool>(hw2x), "both 1x and 2x HW presents succeed");
            if (ref1x && hw2x && hw2x.width == ref1x.width * 2u && hw2x.height == ref1x.height * 2u)
            {
                uint32_t diffs = 0u;
                for (uint32_t y = 0u; y < 32u; ++y)
                {
                    for (uint32_t x = 0u; x < 160u; ++x)
                    {
                        const size_t o1 = (size_t(y) * ref1x.width + x) * 4u;
                        const size_t o2 = (size_t(y * 2u) * hw2x.width + x * 2u) * 4u;
                        for (int ch = 0; ch < 3; ++ch)
                            if (std::abs(int(ref1x.pixels[o1 + ch]) - int(hw2x.pixels[o2 + ch])) > 1)
                                ++diffs;
                    }
                }
                t.Equals(diffs, 0u, "2x HW ATE/ABE elision matches 1x compute reference across CT24/CT16/T4-CLUT/IIP/PABE/FIX/kKeySingle");
            }
            gs.setRasterBackend(nullptr);
        });

        tc.Run("HD linear alpha-bleed detector distinguishes uniform-RGB soft alpha from dark-transparent cutouts (PNG + BC7)", [](TestCase &t) {
            TempDirGuard tmp("linear_alpha_bleed");

            // 1. Uniform-RGB soft-alpha PNG (white RGB everywhere, alpha 0..255) -> hasLinearAlphaBleed must be false.
            std::vector<uint8_t> softPngPx(8u * 8u * 4u, 255u);
            for (uint32_t y = 0u; y < 8u; ++y)
                for (uint32_t x = 0u; x < 8u; ++x)
                    softPngPx[(y * 8u + x) * 4u + 3u] = (x < 4u) ? 0u : 255u;
            const auto softPng = makeTestPng(8u, 8u, softPngPx);
            const std::string softPngHash = hex64(ps2gs::xxh3_64(softPng.data(), softPng.size()));
            writeBinaryFile(tmp.dir / "soft.png", softPng);

            // 2. Dark-transparent cutout PNG (black a=0 bordering green a=255) -> hasLinearAlphaBleed must be true.
            std::vector<uint8_t> cutPngPx(8u * 8u * 4u, 0u);
            for (uint32_t y = 0u; y < 8u; ++y)
            {
                for (uint32_t x = 4u; x < 8u; ++x)
                {
                    const size_t o = (y * 8u + x) * 4u;
                    cutPngPx[o + 1u] = 220u;
                    cutPngPx[o + 3u] = 255u;
                }
            }
            const auto cutPng = makeTestPng(8u, 8u, cutPngPx);
            const std::string cutPngHash = hex64(ps2gs::xxh3_64(cutPng.data(), cutPng.size()));
            writeBinaryFile(tmp.dir / "cut.png", cutPng);

            // Helper: build minimal 8x4 DX10 BC7 DDS with 2 explicit 16-byte mip0 blocks.
            auto makeBc7Dds8x4 = [](std::array<uint8_t, 16> blk0, std::array<uint8_t, 16> blk1) {
                std::vector<uint8_t> dds(148u + 32u, 0u);
                std::memcpy(dds.data(), "DDS ", 4u);
                auto put32 = [&](size_t off, uint32_t v) { std::memcpy(dds.data() + off, &v, 4u); };
                put32(4u, 124u);       // dwSize
                put32(8u, 0x1007u);    // CAPS|HEIGHT|WIDTH|PIXELFORMAT
                put32(12u, 4u);        // height
                put32(16u, 8u);        // width
                put32(28u, 1u);        // mipMapCount
                put32(76u, 32u);       // ddspf.dwSize
                put32(80u, 0x4u);      // DDPF_FOURCC
                std::memcpy(dds.data() + 84u, "DX10", 4u);
                put32(108u, 0x1000u);  // DDSCAPS_TEXTURE
                put32(128u, 98u);      // DXGI_FORMAT_BC7_UNORM
                put32(132u, 3u);       // D3D10_RESOURCE_DIMENSION_TEXTURE2D
                put32(140u, 1u);       // arraySize
                std::memcpy(dds.data() + 148u, blk0.data(), 16u);
                std::memcpy(dds.data() + 164u, blk1.data(), 16u);
                return dds;
            };
            auto makeMode6Block = [](uint8_t r0, uint8_t g0, uint8_t b0, uint8_t a0,
                                     uint8_t r1, uint8_t g1, uint8_t b1, uint8_t a1) {
                uint64_t lo = 1ull << 6u; // mode 6
                uint64_t hi = 0ull;
                lo |= uint64_t(r0 >> 1u) << 7u;
                lo |= uint64_t(r1 >> 1u) << 14u;
                lo |= uint64_t(g0 >> 1u) << 21u;
                lo |= uint64_t(g1 >> 1u) << 28u;
                lo |= uint64_t(b0 >> 1u) << 35u;
                lo |= uint64_t(b1 >> 1u) << 42u;
                lo |= uint64_t(a0 >> 1u) << 49u;
                lo |= uint64_t(a1 >> 1u) << 56u;
                lo |= uint64_t(a0 & 1u) << 63u;
                hi |= uint64_t(a1 & 1u);
                std::array<uint8_t, 16> out{};
                std::memcpy(out.data(), &lo, 8u);
                std::memcpy(out.data() + 8u, &hi, 8u);
                return out;
            };

            // 3. Uniform-white soft-alpha BC7 (a0=0, a1=255, RGB=254..255) -> hasLinearAlphaBleed must be false.
            const auto softBlk = makeMode6Block(254u, 254u, 254u, 0u, 255u, 255u, 255u, 255u);
            const auto softDds = makeBc7Dds8x4(softBlk, softBlk);
            const std::string softDdsHash = hex64(ps2gs::xxh3_64(softDds.data(), softDds.size()));
            writeBinaryFile(tmp.dir / "soft.dds", softDds);

            // 4. Cross-block bleed BC7: all-transparent black block bordering all-opaque green block -> true.
            const auto zeroBlk = makeMode6Block(0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
            const auto greenBlk = makeMode6Block(0u, 220u, 0u, 255u, 0u, 220u, 0u, 255u);
            const auto bleedDds = makeBc7Dds8x4(zeroBlk, greenBlk);
            const std::string bleedDdsHash = hex64(ps2gs::xxh3_64(bleedDds.data(), bleedDds.size()));
            writeBinaryFile(tmp.dir / "bleed.dds", bleedDds);

            // 5. Intra-block bleed BC7 mode 6 (black a=0 and green a=255 in the same block) -> true.
            const auto intraBlk = makeMode6Block(0u, 0u, 0u, 0u, 0u, 220u, 0u, 255u);
            const auto intraDds = makeBc7Dds8x4(intraBlk, intraBlk);
            const std::string intraDdsHash = hex64(ps2gs::xxh3_64(intraDds.data(), intraDds.size()));
            writeBinaryFile(tmp.dir / "intra.dds", intraDds);

            auto makeRawBlock = [](uint64_t lo, uint64_t hi) {
                std::array<uint8_t, 16> out{};
                std::memcpy(out.data(), &lo, 8u);
                std::memcpy(out.data() + 8u, &hi, 8u);
                return out;
            };
            // 6. BC7 mode 4 rot=1 (swaps R & A): uniform green RGB=(0,255,0), a0=0, a1=255 -> false.
            const auto m4SoftBlk = makeRawBlock((1ull << 4u) | (1ull << 5u) | (31ull << 13u) | (31ull << 18u) | (31ull << 23u), 0ull);
            const auto m4SoftDds = makeBc7Dds8x4(m4SoftBlk, m4SoftBlk);
            const std::string m4SoftHash = hex64(ps2gs::xxh3_64(m4SoftDds.data(), m4SoftDds.size()));
            writeBinaryFile(tmp.dir / "m4_soft.dds", m4SoftDds);

            // 7. BC7 mode 4 rot=2 (swaps G & A): black a=0 vs red a=255 -> true.
            const auto m4BleedBlk = makeRawBlock((1ull << 4u) | (2ull << 5u) | (31ull << 13u) | (31ull << 23u), 0ull);
            const auto m4BleedDds = makeBc7Dds8x4(m4BleedBlk, m4BleedBlk);
            const std::string m4BleedHash = hex64(ps2gs::xxh3_64(m4BleedDds.data(), m4BleedDds.size()));
            writeBinaryFile(tmp.dir / "m4_bleed.dds", m4BleedDds);

            // 8. BC7 mode 5 rot=3 (swaps B & A): uniform red RGB=(255,0,0), a0=0, a1=255 -> false.
            const auto m5SoftBlk = makeRawBlock((1ull << 5u) | (3ull << 6u) | (127ull << 8u) | (127ull << 15u) | (127ull << 43u), 0ull);
            const auto m5SoftDds = makeBc7Dds8x4(m5SoftBlk, m5SoftBlk);
            const std::string m5SoftHash = hex64(ps2gs::xxh3_64(m5SoftDds.data(), m5SoftDds.size()));
            writeBinaryFile(tmp.dir / "m5_soft.dds", m5SoftDds);

            // 9. BC7 mode 7 uniform white mixed alpha -> false; 10. mode 7 black a=0 vs red a=255 -> true.
            auto makeMode7Block = [&](uint32_t r0, uint32_t g0, uint32_t b0, uint32_t a0, uint32_t p0,
                                      uint32_t r1, uint32_t g1, uint32_t b1, uint32_t a1, uint32_t p1) {
                uint64_t lo = 1ull << 7u;
                uint64_t hi = 0ull;
                auto putBits = [&](unsigned start, unsigned n, uint32_t v) {
                    const uint64_t m = uint64_t(v) & ((1ull << n) - 1ull);
                    if (start + n <= 64u) lo |= m << start;
                    else if (start >= 64u) hi |= m << (start - 64u);
                    else { const unsigned loN = 64u - start; lo |= (m & ((1ull << loN) - 1ull)) << start; hi |= m >> loN; }
                };
                for (unsigned k = 0u; k < 4u; ++k)
                {
                    putBits(14u + 5u * k, 5u, k == 0u ? r0 : r1);
                    putBits(34u + 5u * k, 5u, k == 0u ? g0 : g1);
                    putBits(54u + 5u * k, 5u, k == 0u ? b0 : b1);
                    putBits(74u + 5u * k, 5u, k == 0u ? a0 : a1);
                    putBits(94u + k, 1u, k == 0u ? p0 : p1);
                }
                return makeRawBlock(lo, hi);
            };
            const auto m7SoftBlk = makeMode7Block(31u, 31u, 31u, 0u, 0u, 31u, 31u, 31u, 31u, 1u);
            const auto m7SoftDds = makeBc7Dds8x4(m7SoftBlk, m7SoftBlk);
            const std::string m7SoftHash = hex64(ps2gs::xxh3_64(m7SoftDds.data(), m7SoftDds.size()));
            writeBinaryFile(tmp.dir / "m7_soft.dds", m7SoftDds);

            const auto m7BleedBlk = makeMode7Block(0u, 0u, 0u, 0u, 0u, 31u, 0u, 0u, 31u, 1u);
            const auto m7BleedDds = makeBc7Dds8x4(m7BleedBlk, m7BleedBlk);
            const std::string m7BleedHash = hex64(ps2gs::xxh3_64(m7BleedDds.data(), m7BleedDds.size()));
            writeBinaryFile(tmp.dir / "m7_bleed.dds", m7BleedDds);

            // 11. Opaque mode 1 BC7 -> fast pass-1 early return (hasLinearAlphaBleed=false, min=max=255).
            const auto m1OpaqueBlk = makeRawBlock(1ull << 1u, 0ull);
            const auto m1OpaqueDds = makeBc7Dds8x4(m1OpaqueBlk, m1OpaqueBlk);
            const std::string m1OpaqueHash = hex64(ps2gs::xxh3_64(m1OpaqueDds.data(), m1OpaqueDds.size()));
            writeBinaryFile(tmp.dir / "m1_opaque.dds", m1OpaqueDds);

            // Canonical keys for real Vulkan draw of 16x8 PS2 -> 32x16 (scale=2) HD soft & cutout PNGs.
            constexpr uint32_t kVkW = 16u, kVkH = 8u;
            std::vector<uint8_t> ps2Soft(kVkW * kVkH * 4u, 0x22u);
            std::vector<uint8_t> ps2Cut(kVkW * kVkH * 4u, 0x44u);
            for (size_t i = 0u; i < kVkW * kVkH; ++i) { ps2Soft[i * 4u + 3u] = 0x80u; ps2Cut[i * 4u + 3u] = 0x80u; }
            const uint64_t softKey = ps2gs::computeCanonicalTextureKey(kVkW, kVkH, ps2Soft.data());
            const uint64_t cutKey = ps2gs::computeCanonicalTextureKey(kVkW, kVkH, ps2Cut.data());
            std::vector<uint8_t> vkSoftPx(32u * 16u * 4u, 255u);
            std::vector<uint8_t> vkCutPx(32u * 16u * 4u, 0u);
            for (uint32_t y = 0u; y < 16u; ++y)
                for (uint32_t x = 0u; x < 32u; ++x)
                {
                    const size_t o = (size_t(y) * 32u + x) * 4u;
                    vkSoftPx[o + 3u] = (x < 16u) ? 0u : 255u;
                    if (x >= 16u) { vkCutPx[o + 1u] = 220u; vkCutPx[o + 3u] = 255u; }
                }
            const auto vkSoftPng = makeTestPng(32u, 16u, vkSoftPx);
            const auto vkCutPng = makeTestPng(32u, 16u, vkCutPx);
            const std::string vkSoftHash = hex64(ps2gs::xxh3_64(vkSoftPng.data(), vkSoftPng.size()));
            const std::string vkCutHash = hex64(ps2gs::xxh3_64(vkCutPng.data(), vkCutPng.size()));
            writeBinaryFile(tmp.dir / "vk_soft.png", vkSoftPng);
            writeBinaryFile(tmp.dir / "vk_cut.png", vkCutPng);

            writeTextFile(tmp.dir / "pack.toml",
                          "format_version = 1\ngame_id = \"SLUS-20347\"\nhash = \"ps2t-v1-xxh3-64\"\nindex = \"textures.tsv\"\n");
            writeTextFile(tmp.dir / "textures.tsv",
                          "key\torig_w\torig_h\tscale\tformat\tpsm\talpha_mode\tfile_xxh3\trel_path\n"
                          "0000000000000001\t8\t8\t1\tpng\tct32\tfull_255\t" + softPngHash + "\tsoft.png\n"
                          "0000000000000002\t8\t8\t1\tpng\tct32\tfull_255\t" + cutPngHash + "\tcut.png\n"
                          "0000000000000003\t8\t4\t1\tdds_bc7\tct32\tfull_255\t" + softDdsHash + "\tsoft.dds\n"
                          "0000000000000004\t8\t4\t1\tdds_bc7\tct32\tfull_255\t" + bleedDdsHash + "\tbleed.dds\n"
                          "0000000000000005\t8\t4\t1\tdds_bc7\tct32\tfull_255\t" + intraDdsHash + "\tintra.dds\n"
                          "0000000000000006\t8\t4\t1\tdds_bc7\tct32\tfull_255\t" + m4SoftHash + "\tm4_soft.dds\n"
                          "0000000000000007\t8\t4\t1\tdds_bc7\tct32\tfull_255\t" + m4BleedHash + "\tm4_bleed.dds\n"
                          "0000000000000008\t8\t4\t1\tdds_bc7\tct32\tfull_255\t" + m5SoftHash + "\tm5_soft.dds\n"
                          "0000000000000009\t8\t4\t1\tdds_bc7\tct32\tfull_255\t" + m7SoftHash + "\tm7_soft.dds\n"
                          "000000000000000a\t8\t4\t1\tdds_bc7\tct32\tfull_255\t" + m7BleedHash + "\tm7_bleed.dds\n"
                          "000000000000000b\t8\t4\t1\tdds_bc7\tct32\tfull_255\t" + m1OpaqueHash + "\tm1_opaque.dds\n" +
                          hex64(softKey) + "\t16\t8\t2\tpng\tct32\tps2_128\t" + vkSoftHash + "\tvk_soft.png\n" +
                          hex64(cutKey) + "\t16\t8\t2\tpng\tct32\tps2_128\t" + vkCutHash + "\tvk_cut.png\n");

            ps2gs::HdTexturePack pack;
            const auto vr = pack.load(tmp.dir, {"SLUS-20347", true});
            t.IsTrue(vr.ok, "Test bleed pack load must succeed: " + vr.error);

            ps2gs::HdDecodedImage dec{};
            std::string err;
            auto checkBleed = [&](uint64_t k, bool expected, const char *label) {
                const auto *e = pack.find(k);
                t.IsTrue(e && pack.decodeEntry(*e, dec, &err), std::string(label) + " decode: " + err);
                t.Equals(dec.hasLinearAlphaBleed, expected, label);
            };
            checkBleed(1u, false, "Uniform-RGB soft-alpha PNG");
            checkBleed(2u, true, "Black-transparent cutout PNG");
            checkBleed(3u, false, "Uniform-RGB soft-alpha BC7 mode 6");
            checkBleed(4u, true, "Cross-block black+green BC7 mode 6");
            checkBleed(5u, true, "Intra-block black+green BC7 mode 6");
            checkBleed(6u, false, "Uniform-green BC7 mode 4 rot=1");
            checkBleed(7u, true, "Black+red BC7 mode 4 rot=2");
            checkBleed(8u, false, "Uniform-red BC7 mode 5 rot=3");
            checkBleed(9u, false, "Uniform-white BC7 mode 7");
            checkBleed(10u, true, "Black+red BC7 mode 7");
            checkBleed(11u, false, "Opaque BC7 mode 1 fast early-out");
            checkBleed(softKey, false, "Vulkan test vk_soft.png");
            checkBleed(cutKey, true, "Vulkan test vk_cut.png");

            // Real Vulkan GPU check: magnified (maxGradSq <= 1.0 -> textureLod) linear HD draw of soft (fast texKind=5)
            // vs cutout (texKind=6) over blue background.
            auto vkOwned = GSVulkanBackend::CreateIfAvailable();
            if (!vkOwned || !vkOwned->HardwareRasterAvailable())
                return;
            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            PS2Memory mem;
            t.IsTrue(mem.initialize(), "memory initialize");
            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), &mem.gs(), &mem.gsRegMutex());
            GSVulkanBackend *vk = vkOwned.get();
            gs.setRasterBackend(std::move(vkOwned));
            gs.setRenderScale(2u, GSScaleMode::Hardware);
            gs.setTextureFilter(GSTexFilter::Ps2, 16u);
            vk->SetSeparateUiMode(GSSeparateUiMode::Off);
            gs.uploadImageNative((0x1900ull << 32) | (1ull << 48) | (uint64_t(GS_PSM_CT32) << 56),
                                 0ull, uint64_t(kVkW) | (uint64_t(kVkH) << 32), 0ull, ps2Soft.data(), static_cast<uint32_t>(ps2Soft.size()));
            gs.uploadImageNative((0x1A00ull << 32) | (1ull << 48) | (uint64_t(GS_PSM_CT32) << 56),
                                 0ull, uint64_t(kVkW) | (uint64_t(kVkH) << 32), 0ull, ps2Cut.data(), static_cast<uint32_t>(ps2Cut.size()));
            gs.setHdTextures(true, tmp.dir.string(), "SLUS-20347");
            t.IsTrue(gs.hdTexturesEnabled(), "Vulkan HD pack enable");
            const uint64_t vramSoftKey = ps2gs::computeCanonicalTextureKeyFromVram(
                vram.data(), nullptr, 0x1900u, 1u, GS_PSM_CT32, kVkW, kVkH, 0u, 0u, 0u);
            const uint64_t vramCutKey = ps2gs::computeCanonicalTextureKeyFromVram(
                vram.data(), nullptr, 0x1A00u, 1u, GS_PSM_CT32, kVkW, kVkH, 0u, 0u, 0u);
            t.Equals(vramSoftKey, softKey, "vramSoftKey must match softKey");
            t.Equals(vramCutKey, cutKey, "vramCutKey must match cutKey");

            GSPresentationRequest req{};
            req.pmode = (1ull << 1) | (1ull << 2) | (0x80ull << 8);
            req.smode2 = 1ull;
            req.dispfb2 = 70ull | (10ull << 9) | (uint64_t(GS_PSM_CT32) << 15);
            req.display2 = 636ull | (32ull << 12) | (3ull << 23) | (2559ull << 32) | (223ull << 44);

            bool gpuOk = false;
            std::string gpuDiag;
            for (int iter = 0; iter < 40 && !gpuOk; ++iter)
            {
                gs.writeRegister(GS_REG_FRAME_1, 70ull | (10ull << 16) | (uint64_t(GS_PSM_CT32) << 24));
                gs.writeRegister(GS_REG_SCISSOR_1, (639ull << 16) | (223ull << 48));
                gs.clearFramebufferContext(0u, 0x80C80000u); // solid blue (R=0,G=0,B=200)
                gs.writeRegister(GS_REG_ZBUF_1, 140ull | (uint64_t(GS_PSM_Z24) << 24) | (1ull << 32));
                gs.writeRegister(GS_REG_XYOFFSET_1, 0ull);
                gs.writeRegister(GS_REG_TEST_1, (1ull << 16) | (1ull << 17));
                gs.writeRegister(GS_REG_CLAMP_1, 5ull);
                gs.writeRegister(GS_REG_COLCLAMP, 1ull);
                gs.writeRegister(GS_REG_TEX1_1, (1ull << 5) | (1ull << 6)); // MMAG=linear, MMIN=linear
                gs.writeRegister(GS_REG_ALPHA_1, 0x44ull); // (Cs - Cd) * As + Cd
                auto drawMagnified = [&](uint32_t tbp, uint32_t x0) {
                    const uint64_t tex0 = uint64_t(tbp) | (1ull << 14) | (uint64_t(GS_PSM_CT32) << 20) |
                                          (4ull << 26) | (3ull << 30) | (1ull << 34) | (1ull << 35); // 16x8, TCC=1, DECAL
                    gs.writeRegister(GS_REG_TEX0_1, tex0);
                    gs.writeRegister(GS_REG_PRIM, 6ull | (1ull << 4) | (1ull << 6) | (1ull << 8)); // SPRITE|TME|ABE|FST
                    gs.writeRegister(GS_REG_RGBAQ, 0x80808080ull | (0x3F800000ull << 32));
                    gs.writeRegister(GS_REG_UV, 0ull);
                    gs.writeRegister(GS_REG_XYZ2, uint64_t(x0) << 4);
                    gs.writeRegister(GS_REG_UV, (16ull << 4) | ((8ull << 4) << 16));
                    gs.writeRegister(GS_REG_XYZ2, (uint64_t(x0 + 32u) << 4) | ((16ull << 4) << 16)); // 2x magnified
                };
                drawMagnified(0x1900u, 0u);  // vk_soft.png -> [0..64) at 2x HW scale (edge at x=32)
                drawMagnified(0x1A00u, 48u); // vk_cut.png  -> [96..160) at 2x HW scale (edge at x=128)
                PresentationFrame f = vk->Present(req);
                if (f && f.width >= 180u && f.height >= 32u)
                {
                    auto pxAt = [&](uint32_t x, uint32_t y) {
                        const size_t o = (size_t(y) * f.width + x) * 4u;
                        return std::array<uint8_t, 4>{f.pixels[o], f.pixels[o + 1u], f.pixels[o + 2u], f.pixels[o + 3u]};
                    };
                    const auto softOpaque = pxAt(48u, 16u);
                    const auto cutOpaque = pxAt(144u, 16u);
                    gpuDiag = "soft=(" + std::to_string(softOpaque[0]) + "," + std::to_string(softOpaque[1]) + "," + std::to_string(softOpaque[2]) + ")"
                              " cut=(" + std::to_string(cutOpaque[0]) + "," + std::to_string(cutOpaque[1]) + "," + std::to_string(cutOpaque[2]) + ")";
                    if (softOpaque[0] > 230u && softOpaque[1] > 230u && cutOpaque[1] > 200u && cutOpaque[0] < 20u)
                    {
                        bool softEdgeOk = false, cutEdgeOk = false;
                        for (uint32_t x = 28u; x <= 36u; ++x)
                        {
                            const auto p = pxAt(x, 16u);
                            if (p[0] > 30u && p[0] < 225u && std::abs(int(p[0]) - int(p[1])) <= 8 && p[2] >= 180u)
                                softEdgeOk = true;
                        }
                        for (uint32_t x = 124u; x <= 132u; ++x)
                        {
                            const auto p = pxAt(x, 16u);
                            if (p[1] > 40u && p[1] < 190u && p[0] < 20u && (int(p[1]) + int(p[2])) >= 185)
                                cutEdgeOk = true;
                        }
                        gpuOk = softEdgeOk && cutEdgeOk;
                        gpuDiag += " softEdgeOk=" + std::to_string(softEdgeOk) + " cutEdgeOk=" + std::to_string(cutEdgeOk);
                    }
                }
                if (!gpuOk)
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            t.IsTrue(gpuOk, "Magnified linear HD soft/cutout draw must render clean white blend + unbled green edge (" + gpuDiag + ")");
            gs.setRasterBackend(nullptr);
        });
    });
}
