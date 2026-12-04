#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace ps2gs
{
    // Canonical PS2 HD texture key ("PS2T" v1): XXH3-64 (seed 0) over 16-byte LE header + pre-TEXA RGBA32 pixels.
    inline constexpr uint32_t kCanonicalKeyMagic = 0x54325350u; // "PS2T" little-endian
    inline constexpr uint8_t kCanonicalKeyVersion = 1u;
    inline constexpr uint8_t kCanonicalKeyFormatRgba32 = 1u;

    uint64_t xxh3_64(const void *data, size_t size);
    uint64_t xxh3_64_file(const std::filesystem::path &path,
                          uint64_t maxBytes,
                          uint64_t *outBytes = nullptr,
                          bool *outOk = nullptr);

    // Computes "PS2T" v1 key over row-major width*height*4 RGBA8 pixels. Returns 0 on invalid arguments.
    uint64_t computeCanonicalTextureKey(uint32_t width, uint32_t height, const uint8_t *rgba32);

    // Computes "PS2W" v1 widescreen scene key: XXH3-64 (seed 0) over "PS2W\x01" + sceneId.
    uint64_t computeCanonicalWidescreenSceneKey(std::string_view sceneId);

    // Bijective PS2 0..128 <-> disk 0..255 alpha mapping for ps2_128 mode.
    uint8_t ps2AlphaToDisk(uint8_t a);
    uint8_t diskAlphaToPs2(uint8_t d);

    // Matches gs_common.glsl::rgba5551To8888 (bit 15 -> bit 7 of alpha, 0 or 128).
    uint32_t rgba5551ToRgba8888(uint16_t c);

    // Decodes a texture from 4 MiB PS2 VRAM + 1024-byte loaded GS CLUT into row-major pre-TEXA RGBA32 bytes.
    // Returns false if parameters or pixel storage modes are invalid.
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
                                            uint32_t srcX = 0u,
                                            uint32_t srcY = 0u);

    uint64_t computeCanonicalTextureKeyFromVram(const uint8_t *vram,
                                                const uint8_t *clut1024,
                                                uint32_t tbp0,
                                                uint32_t tbw,
                                                uint8_t tpsm,
                                                uint32_t width,
                                                uint32_t height,
                                                uint8_t cpsm,
                                                uint8_t csm,
                                                uint8_t csa);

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
                                                uint32_t srcX = 0u,
                                                uint32_t srcY = 0u);

    bool parsePs2PsmName(std::string_view name, uint8_t &outPsm);
    const char *ps2PsmName(uint8_t psm);
} // namespace ps2gs
