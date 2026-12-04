#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace ps2gs
{
    inline constexpr uint32_t kHdPackFormatVersion = 1u;
    inline constexpr size_t kHdPackMaxEntries = 2097152u;
    inline constexpr uint64_t kHdPackMaxIndexBytes = 512ull * 1024ull * 1024ull;
    inline constexpr uint64_t kHdPackMaxFileBytes = 128ull * 1024ull * 1024ull;
    inline constexpr uint64_t kHdPackMaxTotalBytes = 64ull * 1024ull * 1024ull * 1024ull;
    inline constexpr uint32_t kHdPackMaxDim = 8192u;
    inline constexpr size_t kDdsBc7HeaderBytes = 148u;

    enum class HdTexFormat : uint8_t
    {
        Png = 0,
        DdsBc7 = 1,
    };

    enum class HdAlphaMode : uint8_t
    {
        Ps2_128 = 0,
        Full_255 = 1,
    };

    struct DdsMipSlice
    {
        uint32_t width = 0u;
        uint32_t height = 0u;
        size_t offset = 0u;
        size_t size = 0u;
    };

    struct DdsBc7Header
    {
        uint32_t width = 0u;
        uint32_t height = 0u;
        uint32_t mipCount = 0u;
        size_t totalPayloadBytes = 0u;
        std::vector<DdsMipSlice> mips;
    };

    struct HdTextureEntry
    {
        uint64_t key = 0u;
        uint64_t fileXxh3 = 0u;
        uint16_t origW = 0u;
        uint16_t origH = 0u;
        uint16_t scale = 0u;
        uint8_t psm = 0u;
        HdTexFormat format = HdTexFormat::Png;
        HdAlphaMode alphaMode = HdAlphaMode::Ps2_128;
        std::string relPath;
    };

    struct HdWidescreenEntry
    {
        uint64_t key = 0u;
        uint64_t fileXxh3 = 0u;
        uint16_t origW = 0u;
        uint16_t origH = 0u;
        uint16_t wideW = 0u;
        uint16_t scale = 0u;
        uint16_t anchorX = 0u;
        HdTexFormat format = HdTexFormat::Png;
        HdAlphaMode alphaMode = HdAlphaMode::Ps2_128;
        std::string relPath;
    };

    struct HdDecodedImage
    {
        HdTexFormat format = HdTexFormat::Png;
        HdAlphaMode alphaMode = HdAlphaMode::Ps2_128;
        uint32_t width = 0u;
        uint32_t height = 0u;
        uint32_t mipCount = 1u;
        std::vector<uint8_t> data;
        std::vector<DdsMipSlice> mips; // Empty for PNG; offsets relative to data[0] for DDS BC7.
    };

    struct HdPackManifestInfo
    {
        uint32_t formatVersion = 0u;
        std::string gameId;
        std::string hashSpec;
        std::string indexPath;
        std::string widescreenIndexPath;
        std::string name;
        std::string author;
        std::string version;
    };

    struct HdPackVerifyOptions
    {
        std::string expectedGameId;
        bool verifyFiles = true;
    };

    struct HdPackVerifyResult
    {
        bool ok = false;
        uint64_t totalFileBytes = 0u;
        size_t entryCount = 0u;
        std::string error;
    };

    // Validates the 148-byte DDS DX10 BC7_UNORM header against expectedTotalFileSize.
    bool parseDdsBc7HeaderPrefix(const uint8_t *bytes,
                                 size_t headerBytesSize,
                                 uint64_t expectedTotalFileSize,
                                 DdsBc7Header &out,
                                 std::string *err = nullptr);

    // Validates a complete in-memory DDS DX10 BC7_UNORM buffer (header + contiguous mip chain).
    bool parseDdsBc7Header(const uint8_t *bytes,
                           size_t size,
                           DdsBc7Header &out,
                           std::string *err = nullptr);

    // Reads IHDR dimensions from a PNG file header prefix (requires >= 24 bytes).
    bool inspectPngHeader(const uint8_t *bytes,
                          size_t size,
                          uint32_t &outW,
                          uint32_t &outH,
                          std::string *err = nullptr);

    // Checks that relPath uses '/' separators, has no drive/colon/backslash/./.., and no empty segments.
    bool isSafeRelativePackPath(std::string_view relPath, std::string *err = nullptr);

    // Resolves relPath inside rootDir while rejecting symlinks/reparse points on every path component.
    bool resolveNoSymlinkPath(const std::filesystem::path &rootDir,
                              std::string_view relPath,
                              std::filesystem::path &outPath,
                              std::string *err = nullptr);

    class HdTexturePack
    {
    public:
        HdPackVerifyResult load(const std::filesystem::path &packDir, const HdPackVerifyOptions &opts = {});
        void clear();

        const HdTextureEntry *find(uint64_t canonicalKey) const;
        bool decodeEntry(const HdTextureEntry &entry, HdDecodedImage &out, std::string *err = nullptr) const;

        const HdWidescreenEntry *findWidescreen(uint64_t canonicalKey) const;
        bool decodeWidescreenEntry(const HdWidescreenEntry &entry, HdDecodedImage &out, std::string *err = nullptr) const;

        const HdPackManifestInfo &manifest() const { return m_manifest; }
        const std::filesystem::path &packDir() const { return m_packDir; }
        size_t size() const { return m_entries.size(); }
        size_t widescreenSize() const { return m_widescreenEntries.size(); }
        bool empty() const { return m_entries.empty(); }

    private:
        std::filesystem::path m_packDir;
        HdPackManifestInfo m_manifest;
        std::vector<HdTextureEntry> m_entries;
        std::unordered_map<uint64_t, size_t> m_byKey;
        std::vector<HdWidescreenEntry> m_widescreenEntries;
        std::unordered_map<uint64_t, size_t> m_widescreenByKey;
    };
} // namespace ps2gs
