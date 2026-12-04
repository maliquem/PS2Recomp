#include "runtime/gs/gs_texture_key.h"
#include "runtime/gs/gs_types.h"
#include "runtime/gs/ps2_gs_memory.h"

#define XXH_INLINE_ALL
#include "xxhash.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstring>
#include <fstream>
#include <mutex>

namespace ps2gs
{
    namespace
    {
        std::once_flag g_lookupTablesOnce;

        bool isIndexedPsm(uint8_t psm)
        {
            return psm == GS_PSM_T8 || psm == GS_PSM_T8H ||
                   psm == GS_PSM_T4 || psm == GS_PSM_T4HL || psm == GS_PSM_T4HH;
        }

        bool isSupportedTexturePsm(uint8_t psm)
        {
            switch (psm)
            {
            case GS_PSM_CT32:
            case GS_PSM_Z32:
            case GS_PSM_CT24:
            case GS_PSM_Z24:
            case GS_PSM_CT16:
            case GS_PSM_CT16S:
            case GS_PSM_Z16:
            case GS_PSM_Z16S:
            case GS_PSM_T8:
            case GS_PSM_T8H:
            case GS_PSM_T4:
            case GS_PSM_T4HL:
            case GS_PSM_T4HH:
                return true;
            default:
                return false;
            }
        }

        bool isSupportedClutPsm(uint8_t cpsm)
        {
            return cpsm == GS_PSM_CT32 || cpsm == GS_PSM_CT24 ||
                   cpsm == GS_PSM_CT16 || cpsm == GS_PSM_CT16S;
        }

        uint16_t readClutU16(const uint8_t *clut1024, uint32_t idx)
        {
            const uint32_t clamped = idx & 0x1FFu;
            uint16_t v = 0;
            std::memcpy(&v, clut1024 + clamped * 2u, sizeof(v));
            return v;
        }

        // Matches gs_common.glsl::lookupClut without applyTexa (pre-TEXA canonical colour).
        uint32_t resolveClutPreTexa(const uint8_t *clut1024,
                                    uint32_t rawIdx,
                                    uint8_t cpsm,
                                    uint8_t csm,
                                    uint8_t csa,
                                    uint8_t srcPsm)
        {
            const bool sixteen = (cpsm == GS_PSM_CT16 || cpsm == GS_PSM_CT16S);
            const bool fourBit = (srcPsm == GS_PSM_T4 || srcPsm == GS_PSM_T4HL || srcPsm == GS_PSM_T4HH);
            const bool eightBit = (srcPsm == GS_PSM_T8 || srcPsm == GS_PSM_T8H);
            const uint32_t csaMask = sixteen ? 0x1Fu : 0x0Fu;
            const uint32_t clutBase = (static_cast<uint32_t>(csa) & csaMask) << 4u;
            const uint32_t srcIdx = fourBit ? (rawIdx & 0x0Fu) : (rawIdx & 0xFFu);
            uint32_t ci = (clutBase + srcIdx) & (sixteen ? 0x1FFu : 0x0FFu);
            if (!sixteen && csm == 0u && eightBit)
            {
                const uint32_t blk = std::min((srcIdx & 0xF0u) + clutBase, 240u);
                ci = blk + (srcIdx & 0x0Fu);
            }
            if (cpsm == GS_PSM_CT32)
                return static_cast<uint32_t>(readClutU16(clut1024, ci)) |
                       (static_cast<uint32_t>(readClutU16(clut1024, ci + 256u)) << 16u);
            if (cpsm == GS_PSM_CT24)
                return (static_cast<uint32_t>(readClutU16(clut1024, ci)) |
                        (static_cast<uint32_t>(readClutU16(clut1024, ci + 256u)) << 16u)) & 0x00FFFFFFu;
            if (cpsm == GS_PSM_CT16 || cpsm == GS_PSM_CT16S)
                return rgba5551ToRgba8888(readClutU16(clut1024, ci));
            return 0u;
        }

        void writeU32Le(uint8_t *dst, uint32_t v)
        {
            dst[0] = static_cast<uint8_t>(v & 0xFFu);
            dst[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
            dst[2] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
            dst[3] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
        }

        std::string asciiLower(std::string_view sv)
        {
            std::string s(sv);
            for (char &ch : s)
                ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
            return s;
        }
    } // namespace

    uint64_t xxh3_64(const void *data, size_t size)
    {
        if (size == 0u)
            return static_cast<uint64_t>(XXH3_64bits("", 0u));
        if (!data)
            return 0u;
        return static_cast<uint64_t>(XXH3_64bits(data, size));
    }

    uint64_t xxh3_64_file(const std::filesystem::path &path,
                          uint64_t maxBytes,
                          uint64_t *outBytes,
                          bool *outOk)
    {
        if (outBytes)
            *outBytes = 0u;
        if (outOk)
            *outOk = false;

        std::ifstream f(path, std::ios::binary);
        if (!f.is_open())
            return 0u;

        XXH3_state_t state;
        XXH3_64bits_reset(&state);

        std::array<uint8_t, 65536> buf{};
        uint64_t total = 0u;
        while (f.good())
        {
            f.read(reinterpret_cast<char *>(buf.data()), static_cast<std::streamsize>(buf.size()));
            const std::streamsize got = f.gcount();
            if (got > 0)
            {
                const uint64_t ugot = static_cast<uint64_t>(got);
                if (total + ugot > maxBytes)
                    return 0u;
                XXH3_64bits_update(&state, buf.data(), static_cast<size_t>(ugot));
                total += ugot;
            }
            if (f.eof())
                break;
        }
        if (f.bad())
            return 0u;

        if (outBytes)
            *outBytes = total;
        if (outOk)
            *outOk = true;
        return static_cast<uint64_t>(XXH3_64bits_digest(&state));
    }

    uint64_t computeCanonicalTextureKey(uint32_t width, uint32_t height, const uint8_t *rgba32)
    {
        if (width == 0u || height == 0u || width > 1024u || height > 1024u || !rgba32)
            return 0u;

        uint8_t header[16]{};
        writeU32Le(header + 0, kCanonicalKeyMagic);
        header[4] = kCanonicalKeyVersion;
        header[5] = kCanonicalKeyFormatRgba32;
        header[6] = 0u;
        header[7] = 0u;
        writeU32Le(header + 8, width);
        writeU32Le(header + 12, height);

        XXH3_state_t state;
        XXH3_64bits_reset(&state);
        XXH3_64bits_update(&state, header, sizeof(header));
        XXH3_64bits_update(&state, rgba32, static_cast<size_t>(width) * static_cast<size_t>(height) * 4u);
        return static_cast<uint64_t>(XXH3_64bits_digest(&state));
    }

    uint64_t computeCanonicalWidescreenSceneKey(std::string_view sceneId)
    {
        if (sceneId.empty())
            return 0u;
        static constexpr uint8_t kPrefix[5] = {'P', 'S', '2', 'W', 0x01u};
        XXH3_state_t state;
        XXH3_64bits_reset(&state);
        XXH3_64bits_update(&state, kPrefix, sizeof(kPrefix));
        XXH3_64bits_update(&state, sceneId.data(), sceneId.size());
        return static_cast<uint64_t>(XXH3_64bits_digest(&state));
    }

    uint8_t ps2AlphaToDisk(uint8_t a)
    {
        if (a >= 128u)
            return 255u;
        return static_cast<uint8_t>((static_cast<uint32_t>(a) * 255u + 64u) >> 7u);
    }

    uint8_t diskAlphaToPs2(uint8_t d)
    {
        return static_cast<uint8_t>((static_cast<uint32_t>(d) * 128u + 127u) / 255u);
    }

    uint32_t rgba5551ToRgba8888(uint16_t c)
    {
        const uint32_t r = ((c >> 0u) & 0x1Fu) << 3u;
        const uint32_t g = ((c >> 5u) & 0x1Fu) << 3u;
        const uint32_t b = ((c >> 10u) & 0x1Fu) << 3u;
        const uint32_t a = ((c >> 15u) & 0x01u) << 7u;
        return r | (g << 8u) | (b << 16u) | (a << 24u);
    }

    bool decodeVramTextureToCanonicalRgba32(const uint8_t *vram,
                                            const uint8_t *clut1024,
                                            uint32_t tbp0,
                                            uint32_t tbw,
                                            uint8_t tpsm,
                                            uint32_t width,
                                            uint32_t height,
                                            uint8_t cpsm,
                                            uint8_t csm,
                                            uint8_t csa,
                                            std::vector<uint8_t> &outRgba32,
                                            uint32_t srcX,
                                            uint32_t srcY)
    {
        if (!vram || width == 0u || height == 0u || width > 1024u || height > 1024u ||
            srcX + width > 2048u || srcY + height > 2048u)
            return false;
        if (!isSupportedTexturePsm(tpsm))
            return false;
        const bool indexed = isIndexedPsm(tpsm);
        if (indexed && (!clut1024 || !isSupportedClutPsm(cpsm)))
            return false;

        std::call_once(g_lookupTablesOnce, [] { GSMem::InitLookupTables(); });

        const uint32_t strideBlocks = std::max(tbw, 1u);
        outRgba32.resize(static_cast<size_t>(width) * static_cast<size_t>(height) * 4u);

        std::array<uint32_t, 256> palette{};
        uint32_t idxMask = 0xFFu;
        if (indexed)
        {
            const bool fourBit = (tpsm == GS_PSM_T4 || tpsm == GS_PSM_T4HL || tpsm == GS_PSM_T4HH);
            const uint32_t palCount = fourBit ? 16u : 256u;
            idxMask = palCount - 1u;
            for (uint32_t i = 0u; i < palCount; ++i)
                palette[i] = resolveClutPreTexa(clut1024, i, cpsm, csm, csa, tpsm);
        }

        for (uint32_t y = 0u; y < height; ++y)
        {
            uint8_t *dstRow = outRgba32.data() + static_cast<size_t>(y) * width * 4u;
            for (uint32_t x = 0u; x < width; ++x)
            {
                const uint32_t raw = GSMem::ReadTextureDirect(vram, tpsm, tbp0, strideBlocks, srcX + x, srcY + y);
                uint32_t rgba = 0u;
                if (indexed)
                    rgba = palette[raw & idxMask];
                else if (tpsm == GS_PSM_CT32 || tpsm == GS_PSM_Z32)
                    rgba = raw;
                else if (tpsm == GS_PSM_CT24 || tpsm == GS_PSM_Z24)
                    rgba = raw & 0x00FFFFFFu;
                else
                    rgba = rgba5551ToRgba8888(static_cast<uint16_t>(raw));

                writeU32Le(dstRow + static_cast<size_t>(x) * 4u, rgba);
            }
        }
        return true;
    }

    uint64_t computeCanonicalTextureKeyFromVram(const uint8_t *vram,
                                                const uint8_t *clut1024,
                                                uint32_t tbp0,
                                                uint32_t tbw,
                                                uint8_t tpsm,
                                                uint32_t width,
                                                uint32_t height,
                                                uint8_t cpsm,
                                                uint8_t csm,
                                                uint8_t csa,
                                                std::vector<uint8_t> &scratchRgba,
                                                uint32_t srcX,
                                                uint32_t srcY)
    {
        if (!decodeVramTextureToCanonicalRgba32(vram, clut1024, tbp0, tbw, tpsm, width, height, cpsm, csm, csa,
                                                scratchRgba, srcX, srcY))
            return 0u;
        return computeCanonicalTextureKey(width, height, scratchRgba.data());
    }

    uint64_t computeCanonicalTextureKeyFromVram(const uint8_t *vram,
                                                const uint8_t *clut1024,
                                                uint32_t tbp0,
                                                uint32_t tbw,
                                                uint8_t tpsm,
                                                uint32_t width,
                                                uint32_t height,
                                                uint8_t cpsm,
                                                uint8_t csm,
                                                uint8_t csa)
    {
        std::vector<uint8_t> rgba;
        return computeCanonicalTextureKeyFromVram(vram, clut1024, tbp0, tbw, tpsm, width, height, cpsm, csm, csa, rgba);
    }

    bool parsePs2PsmName(std::string_view name, uint8_t &outPsm)
    {
        if (name.empty())
            return false;
        const std::string lower = asciiLower(name);
        if (lower == "ct32")  { outPsm = GS_PSM_CT32; return true; }
        if (lower == "ct24")  { outPsm = GS_PSM_CT24; return true; }
        if (lower == "ct16")  { outPsm = GS_PSM_CT16; return true; }
        if (lower == "ct16s") { outPsm = GS_PSM_CT16S; return true; }
        if (lower == "t8")    { outPsm = GS_PSM_T8; return true; }
        if (lower == "t4")    { outPsm = GS_PSM_T4; return true; }
        if (lower == "t8h")   { outPsm = GS_PSM_T8H; return true; }
        if (lower == "t4hl")  { outPsm = GS_PSM_T4HL; return true; }
        if (lower == "t4hh")  { outPsm = GS_PSM_T4HH; return true; }
        if (lower == "z32")   { outPsm = GS_PSM_Z32; return true; }
        if (lower == "z24")   { outPsm = GS_PSM_Z24; return true; }
        if (lower == "z16")   { outPsm = GS_PSM_Z16; return true; }
        if (lower == "z16s")  { outPsm = GS_PSM_Z16S; return true; }

        if (lower.size() >= 3 && lower[0] == '0' && lower[1] == 'x')
        {
            uint32_t val = 0u;
            for (size_t i = 2; i < lower.size(); ++i)
            {
                const char c = lower[i];
                uint32_t d = 0u;
                if (c >= '0' && c <= '9')
                    d = static_cast<uint32_t>(c - '0');
                else if (c >= 'a' && c <= 'f')
                    d = static_cast<uint32_t>(10 + (c - 'a'));
                else
                    return false;
                val = (val << 4u) | d;
                if (val > 0x3Fu)
                    return false;
            }
            const uint8_t psm = static_cast<uint8_t>(val);
            if (!isSupportedTexturePsm(psm))
                return false;
            outPsm = psm;
            return true;
        }
        return false;
    }

    const char *ps2PsmName(uint8_t psm)
    {
        switch (psm)
        {
        case GS_PSM_CT32:  return "ct32";
        case GS_PSM_CT24:  return "ct24";
        case GS_PSM_CT16:  return "ct16";
        case GS_PSM_CT16S: return "ct16s";
        case GS_PSM_T8:    return "t8";
        case GS_PSM_T4:    return "t4";
        case GS_PSM_T8H:   return "t8h";
        case GS_PSM_T4HL:  return "t4hl";
        case GS_PSM_T4HH:  return "t4hh";
        case GS_PSM_Z32:   return "z32";
        case GS_PSM_Z24:   return "z24";
        case GS_PSM_Z16:   return "z16";
        case GS_PSM_Z16S:  return "z16s";
        default:           return nullptr;
        }
    }
} // namespace ps2gs
