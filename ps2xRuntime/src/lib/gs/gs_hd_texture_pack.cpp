#include "runtime/gs/gs_hd_texture_pack.h"
#include "runtime/gs/gs_texture_key.h"

#include <toml.hpp>

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#define STBI_NO_STDIO
#include "stb_image.h"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <system_error>
#include <unordered_set>

namespace ps2gs
{
    namespace
    {
        namespace fs = std::filesystem;

        constexpr const char *kExpectedHashSpec = "ps2t-v1-xxh3-64";
        constexpr const char *kExpectedTsvHeader =
            "key\torig_w\torig_h\tscale\tformat\tpsm\talpha_mode\tfile_xxh3\trel_path";
        constexpr const char *kExpectedWidescreenTsvHeader =
            "key\torig_w\torig_h\twide_w\tscale\tanchor_x\tformat\talpha_mode\tfile_xxh3\trel_path";
        constexpr uint64_t kMaxManifestBytes = 1024ull * 1024ull;
        constexpr size_t kMaxTsvLineBytes = 8192u;
        constexpr uint32_t kDdsMagic = 0x20534444u;       // "DDS "
        constexpr uint32_t kDdsFourccDx10 = 0x30315844u;  // "DX10"
        constexpr uint32_t kDdpfFourcc = 0x4u;
        constexpr uint32_t kDdsdMipMapCount = 0x20000u;
        constexpr uint32_t kDxgiFormatBc7Unorm = 98u;
        constexpr uint32_t kD3d10ResourceDimTexture2D = 3u;

        bool setErr(std::string *err, const std::string &msg)
        {
            if (err)
                *err = msg;
            return false;
        }

        uint32_t readU32Le(const uint8_t *p)
        {
            return static_cast<uint32_t>(p[0]) |
                   (static_cast<uint32_t>(p[1]) << 8u) |
                   (static_cast<uint32_t>(p[2]) << 16u) |
                   (static_cast<uint32_t>(p[3]) << 24u);
        }

        uint32_t readU32Be(const uint8_t *p)
        {
            return (static_cast<uint32_t>(p[0]) << 24u) |
                   (static_cast<uint32_t>(p[1]) << 16u) |
                   (static_cast<uint32_t>(p[2]) << 8u) |
                   static_cast<uint32_t>(p[3]);
        }

        bool isSafePathComponent(const fs::path &p, bool mustExist, std::string *err)
        {
            std::error_code ec;
            const fs::file_status st = fs::symlink_status(p, ec);
            if (ec)
                return setErr(err, "failed to stat path: " + p.string());
            if (!fs::exists(st))
                return mustExist ? setErr(err, "path does not exist: " + p.string()) : true;
            if (fs::is_symlink(st))
                return setErr(err, "symlink rejected: " + p.string());
#ifdef _WIN32
            const DWORD attrs = GetFileAttributesW(p.c_str());
            if (attrs == INVALID_FILE_ATTRIBUTES)
                return setErr(err, "GetFileAttributesW failed: " + p.string());
            if ((attrs & FILE_ATTRIBUTE_REPARSE_POINT) != 0)
                return setErr(err, "reparse point/junction rejected: " + p.string());
#endif
            return true;
        }

        bool parseHex64Strict(std::string_view sv, uint64_t &outVal)
        {
            if (sv.size() != 16u)
                return false;
            uint64_t v = 0u;
            for (char c : sv)
            {
                uint64_t d = 0u;
                if (c >= '0' && c <= '9')
                    d = static_cast<uint64_t>(c - '0');
                else if (c >= 'a' && c <= 'f')
                    d = static_cast<uint64_t>(10 + (c - 'a'));
                else
                    return false;
                v = (v << 4u) | d;
            }
            outVal = v;
            return true;
        }

        bool parseUintStrict(std::string_view sv, uint32_t minVal, uint32_t maxVal, uint32_t &outVal)
        {
            if (sv.empty())
                return false;
            uint64_t v = 0u;
            for (char c : sv)
            {
                if (c < '0' || c > '9')
                    return false;
                v = v * 10u + static_cast<uint64_t>(c - '0');
                if (v > maxVal)
                    return false;
            }
            if (v < minVal)
                return false;
            outVal = static_cast<uint32_t>(v);
            return true;
        }

        std::string asciiLower(std::string_view sv)
        {
            std::string s(sv);
            for (char &ch : s)
                ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
            return s;
        }

        fs::path utf8Path(std::string_view sv)
        {
#if defined(__cpp_char8_t)
            return fs::path(reinterpret_cast<const char8_t *>(sv.data()),
                            reinterpret_cast<const char8_t *>(sv.data() + sv.size()));
#else
            return fs::u8path(sv.begin(), sv.end());
#endif
        }

        bool readFileBounded(const fs::path &path, uint64_t maxBytes, std::vector<uint8_t> &out, std::string *err)
        {
            std::error_code ec;
            const fs::file_status st = fs::symlink_status(path, ec);
            if (ec || !fs::is_regular_file(st))
                return setErr(err, "not a regular file: " + path.string());
            const uint64_t fsize = fs::file_size(path, ec);
            if (ec || fsize > maxBytes)
                return setErr(err, "file exceeds size limit: " + path.string());

            std::ifstream f(path, std::ios::binary);
            if (!f.is_open())
                return setErr(err, "failed to open file: " + path.string());
            out.resize(static_cast<size_t>(fsize));
            if (fsize > 0u)
            {
                f.read(reinterpret_cast<char *>(out.data()), static_cast<std::streamsize>(fsize));
                if (!f || static_cast<uint64_t>(f.gcount()) != fsize)
                    return setErr(err, "short read: " + path.string());
            }
            return true;
        }

        bool readPrefixBytes(const fs::path &path, size_t maxBytes, std::vector<uint8_t> &out, std::string *err)
        {
            std::ifstream f(path, std::ios::binary);
            if (!f.is_open())
                return setErr(err, "failed to open file header: " + path.string());
            out.resize(maxBytes);
            f.read(reinterpret_cast<char *>(out.data()), static_cast<std::streamsize>(maxBytes));
            const std::streamsize got = f.gcount();
            if (f.bad() || got < 0)
                return setErr(err, "failed to read file header: " + path.string());
            out.resize(static_cast<size_t>(got));
            return true;
        }

        template <size_t N>
        bool splitExactTabs(std::string_view line, std::string_view (&cols)[N])
        {
            static_assert(N >= 1u);
            size_t start = 0u;
            for (size_t i = 0u; i + 1u < N; ++i)
            {
                const size_t tab = line.find('\t', start);
                if (tab == std::string_view::npos)
                    return false;
                cols[i] = line.substr(start, tab - start);
                start = tab + 1u;
            }
            if (line.find('\t', start) != std::string_view::npos)
                return false;
            cols[N - 1u] = line.substr(start);
            return true;
        }

        // Scans a buffered TSV file line-by-line matching readLineBounded's kMaxTsvLineBytes rule.
        bool nextTsvLine(const char *&cur, const char *end, size_t maxBytes, std::string_view &out, bool &tooLong)
        {
            tooLong = false;
            if (cur >= end)
                return false;
            const char *nl = static_cast<const char *>(std::memchr(cur, '\n', static_cast<size_t>(end - cur)));
            const size_t rawLen = nl ? static_cast<size_t>(nl - cur) : static_cast<size_t>(end - cur);
            if (rawLen > maxBytes)
            {
                tooLong = true;
                return false;
            }
            if (!nl && rawLen == 0u)
                return false;
            out = std::string_view(cur, rawLen);
            if (!out.empty() && out.back() == '\r')
                out.remove_suffix(1u);
            cur = nl ? (nl + 1) : end;
            return true;
        }

        uint32_t maxMipLevels(uint32_t w, uint32_t h)
        {
            uint32_t m = std::max(w, h);
            uint32_t levels = 1u;
            while (m > 1u)
            {
                m >>= 1u;
                ++levels;
            }
            return levels;
        }
    } // namespace

    bool parseDdsBc7HeaderPrefix(const uint8_t *bytes,
                                 size_t headerBytesSize,
                                 uint64_t expectedTotalFileSize,
                                 DdsBc7Header &out,
                                 std::string *err)
    {
        out = {};
        if (!bytes || headerBytesSize < kDdsBc7HeaderBytes)
            return setErr(err, "DDS header truncated (< 148 bytes)");
        if (readU32Le(bytes + 0) != kDdsMagic)
            return setErr(err, "DDS invalid magic");
        if (readU32Le(bytes + 4) != 124u)
            return setErr(err, "DDS invalid header size");

        const uint32_t dwFlags = readU32Le(bytes + 8);
        const uint32_t height = readU32Le(bytes + 12);
        const uint32_t width = readU32Le(bytes + 16);
        const uint32_t dwMipMapCount = readU32Le(bytes + 28);
        const uint32_t pfSize = readU32Le(bytes + 76);
        const uint32_t pfFlags = readU32Le(bytes + 80);
        const uint32_t pfFourcc = readU32Le(bytes + 84);
        if (pfSize != 32u || (pfFlags & kDdpfFourcc) == 0u || pfFourcc != kDdsFourccDx10)
            return setErr(err, "DDS missing DX10 pixel format");

        const uint32_t dxgiFormat = readU32Le(bytes + 128);
        const uint32_t resourceDim = readU32Le(bytes + 132);
        const uint32_t miscFlag = readU32Le(bytes + 136);
        const uint32_t arraySize = readU32Le(bytes + 140);
        if (dxgiFormat != kDxgiFormatBc7Unorm)
            return setErr(err, "DDS DXGI format must be linear BC7_UNORM (98)");
        if (resourceDim != kD3d10ResourceDimTexture2D || arraySize != 1u || miscFlag != 0u)
            return setErr(err, "DDS must be a non-cubemap 2D texture with arraySize=1");

        if (width < 4u || height < 4u || width > kHdPackMaxDim || height > kHdPackMaxDim ||
            (width % 4u) != 0u || (height % 4u) != 0u)
            return setErr(err, "DDS BC7 dimensions invalid or not divisible by 4");

        const uint32_t mipCount = ((dwFlags & kDdsdMipMapCount) != 0u && dwMipMapCount > 0u) ? dwMipMapCount : 1u;
        const uint32_t maxMips = maxMipLevels(width, height);
        if (mipCount == 0u || mipCount > maxMips)
            return setErr(err, "DDS invalid mipmap count");

        uint64_t totalPayload = 0u;
        out.mips.reserve(mipCount);
        uint32_t mw = width;
        uint32_t mh = height;
        for (uint32_t m = 0u; m < mipCount; ++m)
        {
            const uint64_t bx = (static_cast<uint64_t>(mw) + 3u) / 4u;
            const uint64_t by = (static_cast<uint64_t>(mh) + 3u) / 4u;
            const uint64_t sliceBytes = bx * by * 16u;
            if (sliceBytes == 0u || totalPayload + sliceBytes > kHdPackMaxFileBytes)
                return setErr(err, "DDS mip payload exceeds limits");
            out.mips.push_back(DdsMipSlice{mw, mh, static_cast<size_t>(kDdsBc7HeaderBytes + totalPayload), static_cast<size_t>(sliceBytes)});
            totalPayload += sliceBytes;
            mw = std::max(1u, mw >> 1u);
            mh = std::max(1u, mh >> 1u);
        }

        if (expectedTotalFileSize != kDdsBc7HeaderBytes + totalPayload)
            return setErr(err, "DDS file size does not match BC7 mip chain length");

        out.width = width;
        out.height = height;
        out.mipCount = mipCount;
        out.totalPayloadBytes = static_cast<size_t>(totalPayload);
        return true;
    }

    bool parseDdsBc7Header(const uint8_t *bytes, size_t size, DdsBc7Header &out, std::string *err)
    {
        return parseDdsBc7HeaderPrefix(bytes, size, static_cast<uint64_t>(size), out, err);
    }

    bool inspectPngHeader(const uint8_t *bytes, size_t size, uint32_t &outW, uint32_t &outH, std::string *err)
    {
        outW = 0u;
        outH = 0u;
        static constexpr uint8_t kPngSig[8] = {0x89u, 'P', 'N', 'G', '\r', '\n', 0x1Au, '\n'};
        if (!bytes || size < 33u || std::memcmp(bytes, kPngSig, 8u) != 0)
            return setErr(err, "PNG invalid signature");
        if (readU32Be(bytes + 8) != 13u || std::memcmp(bytes + 12, "IHDR", 4u) != 0)
            return setErr(err, "PNG missing IHDR header");
        const uint32_t w = readU32Be(bytes + 16);
        const uint32_t h = readU32Be(bytes + 20);
        if (w == 0u || h == 0u || w > kHdPackMaxDim || h > kHdPackMaxDim)
            return setErr(err, "PNG dimensions out of range");
        outW = w;
        outH = h;
        return true;
    }

    bool isSafeRelativePackPath(std::string_view relPath, std::string *err)
    {
        if (relPath.empty())
            return setErr(err, "empty relative path");
        if (relPath.front() == '/' || relPath.back() == '/')
            return setErr(err, "leading or trailing slash rejected in rel_path");
        for (char ch : relPath)
        {
            const unsigned char uch = static_cast<unsigned char>(ch);
            if (uch < 0x20u || uch == 0x7Fu)
                return setErr(err, "control character rejected in rel_path");
            if (ch == '\\' || ch == ':')
                return setErr(err, "backslash or ':' rejected in rel_path");
        }
        size_t pos = 0u;
        while (pos <= relPath.size())
        {
            const size_t slash = relPath.find('/', pos);
            const size_t len = (slash == std::string_view::npos) ? (relPath.size() - pos) : (slash - pos);
            const std::string_view seg = relPath.substr(pos, len);
            if (seg.empty() || seg == "." || seg == "..")
                return setErr(err, "invalid path segment in rel_path");
            if (slash == std::string_view::npos)
                break;
            pos = slash + 1u;
        }
        return true;
    }

    bool resolveNoSymlinkPath(const fs::path &rootDir,
                              std::string_view relPath,
                              fs::path &outPath,
                              std::string *err)
    {
        outPath.clear();
        if (!isSafeRelativePackPath(relPath, err))
            return false;
        if (!isSafePathComponent(rootDir, true, err))
            return false;
        std::error_code ec;
        if (!fs::is_directory(rootDir, ec))
            return setErr(err, "pack root is not a directory");

        fs::path cur = rootDir;
        size_t pos = 0u;
        while (pos < relPath.size())
        {
            const size_t slash = relPath.find('/', pos);
            const size_t len = (slash == std::string_view::npos) ? (relPath.size() - pos) : (slash - pos);
            const std::string_view seg = relPath.substr(pos, len);
            cur /= utf8Path(seg);
            if (!isSafePathComponent(cur, true, err))
                return false;
            if (slash == std::string_view::npos)
                break;
            if (!fs::is_directory(cur, ec))
                return setErr(err, "non-directory intermediate component: " + cur.string());
            pos = slash + 1u;
        }
        outPath = std::move(cur);
        return true;
    }

    void HdTexturePack::clear()
    {
        m_packDir.clear();
        m_manifest = {};
        m_entries.clear();
        m_byKey.clear();
        m_widescreenEntries.clear();
        m_widescreenByKey.clear();
    }

    const HdTextureEntry *HdTexturePack::find(uint64_t canonicalKey) const
    {
        if (canonicalKey == 0u)
            return nullptr;
        const auto it = m_byKey.find(canonicalKey);
        if (it == m_byKey.end())
            return nullptr;
        return &m_entries[it->second];
    }

    const HdWidescreenEntry *HdTexturePack::findWidescreen(uint64_t canonicalKey) const
    {
        if (canonicalKey == 0u)
            return nullptr;
        const auto it = m_widescreenByKey.find(canonicalKey);
        if (it == m_widescreenByKey.end())
            return nullptr;
        return &m_widescreenEntries[it->second];
    }

    namespace
    {
        bool verifyPackImageFile(const fs::path &packDir,
                                 std::string_view relPath,
                                 HdTexFormat format,
                                 uint64_t expectedXxh3,
                                 uint64_t expectedW,
                                 uint64_t expectedH,
                                 size_t lineNo,
                                 uint64_t &totalBytes,
                                 std::string &outErr)
        {
            std::error_code ec;
            fs::path fullPath;
            if (!resolveNoSymlinkPath(packDir, relPath, fullPath, &outErr))
            {
                outErr = "file resolve error at line " + std::to_string(lineNo) + ": " + outErr;
                return false;
            }
            if (!fs::is_regular_file(fullPath, ec))
            {
                outErr = "not a regular file at line " + std::to_string(lineNo);
                return false;
            }

            uint64_t fbytes = 0u;
            bool hashOk = false;
            const uint64_t gotHash = xxh3_64_file(fullPath, kHdPackMaxFileBytes, &fbytes, &hashOk);
            if (!hashOk)
            {
                outErr = "failed to read/hash file at line " + std::to_string(lineNo);
                return false;
            }
            if (gotHash != expectedXxh3)
            {
                outErr = "file_xxh3 mismatch at line " + std::to_string(lineNo);
                return false;
            }
            if (totalBytes + fbytes > kHdPackMaxTotalBytes)
            {
                outErr = "pack total bytes exceed MAX_TOTAL_BYTES (64 GiB)";
                return false;
            }
            totalBytes += fbytes;

            std::vector<uint8_t> hdr;
            if (format == HdTexFormat::Png)
            {
                if (!readPrefixBytes(fullPath, 33u, hdr, &outErr))
                    return false;
                uint32_t pw = 0u, ph = 0u;
                if (!inspectPngHeader(hdr.data(), hdr.size(), pw, ph, &outErr))
                {
                    outErr = "line " + std::to_string(lineNo) + ": " + outErr;
                    return false;
                }
                if (pw != expectedW || ph != expectedH)
                {
                    outErr = "PNG dimension mismatch at line " + std::to_string(lineNo);
                    return false;
                }
            }
            else
            {
                if (!readPrefixBytes(fullPath, kDdsBc7HeaderBytes, hdr, &outErr))
                    return false;
                DdsBc7Header ddsHdr{};
                if (!parseDdsBc7HeaderPrefix(hdr.data(), hdr.size(), fbytes, ddsHdr, &outErr))
                {
                    outErr = "line " + std::to_string(lineNo) + ": " + outErr;
                    return false;
                }
                if (ddsHdr.width != expectedW || ddsHdr.height != expectedH)
                {
                    outErr = "DDS dimension mismatch at line " + std::to_string(lineNo);
                    return false;
                }
            }
            return true;
        }

        bool decodePackImageFile(const fs::path &packDir,
                                 std::string_view relPath,
                                 HdTexFormat format,
                                 HdAlphaMode alphaMode,
                                 uint64_t expectedXxh3,
                                 uint32_t expectedW,
                                 uint32_t expectedH,
                                 HdDecodedImage &out,
                                 std::string *err)
        {
            out = {};
            if (packDir.empty())
                return setErr(err, "pack is not loaded");

            fs::path fullPath;
            if (!resolveNoSymlinkPath(packDir, relPath, fullPath, err))
                return false;

            std::vector<uint8_t> fileBytes;
            if (!readFileBounded(fullPath, kHdPackMaxFileBytes, fileBytes, err))
                return false;

            if (xxh3_64(fileBytes.data(), fileBytes.size()) != expectedXxh3)
                return setErr(err, "file_xxh3 mismatch on decode");

            if (format == HdTexFormat::Png)
            {
                uint32_t hdrW = 0u, hdrH = 0u;
                if (!inspectPngHeader(fileBytes.data(), fileBytes.size(), hdrW, hdrH, err))
                    return false;
                if (hdrW != expectedW || hdrH != expectedH)
                    return setErr(err, "PNG header dimensions mismatch manifest");

                int w = 0, h = 0, comp = 0;
                if (fileBytes.size() > static_cast<size_t>(std::numeric_limits<int>::max()))
                    return setErr(err, "PNG exceeds stbi size limit");
                stbi_uc *pixels = stbi_load_from_memory(
                    fileBytes.data(), static_cast<int>(fileBytes.size()), &w, &h, &comp, 4);
                if (!pixels)
                    return setErr(err, "stbi_load_from_memory failed");

                if (w <= 0 || h <= 0 || static_cast<uint32_t>(w) != expectedW || static_cast<uint32_t>(h) != expectedH)
                {
                    stbi_image_free(pixels);
                    return setErr(err, "decoded PNG dimensions mismatch manifest");
                }

                const size_t byteCount = static_cast<size_t>(expectedW) * expectedH * 4u;
                out.data.resize(byteCount);
                std::memcpy(out.data.data(), pixels, byteCount);
                stbi_image_free(pixels);

                out.format = HdTexFormat::Png;
                out.alphaMode = alphaMode;
                out.width = expectedW;
                out.height = expectedH;
                out.mipCount = 1u;
                return true;
            }

            DdsBc7Header ddsHdr{};
            if (!parseDdsBc7Header(fileBytes.data(), fileBytes.size(), ddsHdr, err))
                return false;
            if (ddsHdr.width != expectedW || ddsHdr.height != expectedH)
                return setErr(err, "decoded DDS dimensions mismatch manifest");

            out.format = HdTexFormat::DdsBc7;
            out.alphaMode = alphaMode;
            out.width = ddsHdr.width;
            out.height = ddsHdr.height;
            out.mipCount = ddsHdr.mipCount;
            out.data.assign(fileBytes.begin() + static_cast<std::ptrdiff_t>(kDdsBc7HeaderBytes), fileBytes.end());
            out.mips = std::move(ddsHdr.mips);
            for (auto &m : out.mips)
                m.offset -= kDdsBc7HeaderBytes;
            return true;
        }
    } // namespace

    HdPackVerifyResult HdTexturePack::load(const fs::path &packDir, const HdPackVerifyOptions &opts)
    {
        HdPackVerifyResult res{};
        auto fail = [&](const std::string &msg) {
            clear();
            res.ok = false;
            res.error = msg;
            return res;
        };

        std::string err;
        if (!isSafePathComponent(packDir, true, &err))
            return fail(err);
        std::error_code ec;
        if (!fs::is_directory(packDir, ec))
            return fail("pack directory does not exist");

        fs::path packTomlPath;
        if (!resolveNoSymlinkPath(packDir, "pack.toml", packTomlPath, &err))
            return fail("pack.toml error: " + err);

        std::vector<uint8_t> tomlBytes;
        if (!readFileBounded(packTomlPath, kMaxManifestBytes, tomlBytes, &err))
            return fail(err);
        const std::string tomlText(reinterpret_cast<const char *>(tomlBytes.data()), tomlBytes.size());
        auto parsed = toml::try_parse_str(tomlText, toml::spec::default_version());
        if (parsed.is_err())
            return fail("invalid pack.toml syntax");
        const toml::value &root = parsed.unwrap();
        if (!root.is_table())
            return fail("pack.toml root must be a table");

        HdPackManifestInfo manifest{};
        if (!root.contains("format_version") || !root.at("format_version").is_integer())
            return fail("pack.toml missing integer format_version");
        const auto fv = root.at("format_version").as_integer();
        if (fv != static_cast<std::int64_t>(kHdPackFormatVersion))
            return fail("unsupported pack format_version");
        manifest.formatVersion = static_cast<uint32_t>(fv);

        if (!root.contains("game_id") || !root.at("game_id").is_string())
            return fail("pack.toml missing string game_id");
        manifest.gameId = root.at("game_id").as_string();
        if (manifest.gameId.empty())
            return fail("pack.toml game_id is empty");
        if (!opts.expectedGameId.empty() && manifest.gameId != opts.expectedGameId)
            return fail("pack game_id mismatch: expected " + opts.expectedGameId + ", got " + manifest.gameId);

        if (!root.contains("hash") || !root.at("hash").is_string())
            return fail("pack.toml missing hash");
        manifest.hashSpec = root.at("hash").as_string();
        if (manifest.hashSpec != kExpectedHashSpec)
            return fail("unsupported pack hash spec: " + manifest.hashSpec);

        manifest.indexPath = root.contains("index") && root.at("index").is_string()
                                 ? root.at("index").as_string()
                                 : std::string("textures.tsv");
        if (root.contains("widescreen_index"))
        {
            if (!root.at("widescreen_index").is_string())
                return fail("pack.toml widescreen_index must be a string");
            manifest.widescreenIndexPath = root.at("widescreen_index").as_string();
        }
        if (root.contains("name") && root.at("name").is_string())
            manifest.name = root.at("name").as_string();
        if (root.contains("author") && root.at("author").is_string())
            manifest.author = root.at("author").as_string();
        if (root.contains("version") && root.at("version").is_string())
            manifest.version = root.at("version").as_string();

        fs::path indexFullPath;
        if (!resolveNoSymlinkPath(packDir, manifest.indexPath, indexFullPath, &err))
            return fail("index path error: " + err);
        std::vector<uint8_t> tsvBytes;
        if (!readFileBounded(indexFullPath, kHdPackMaxIndexBytes, tsvBytes, &err))
            return fail("textures index error: " + err);
        if (tsvBytes.empty())
            return fail("textures index is empty");

        const char *cur = reinterpret_cast<const char *>(tsvBytes.data());
        const char *const end = cur + tsvBytes.size();
        std::string_view line;
        bool tooLong = false;
        if (!nextTsvLine(cur, end, kMaxTsvLineBytes, line, tooLong))
            return fail(tooLong ? "textures index header exceeds max length" : "textures index is empty");
        if (line != kExpectedTsvHeader)
            return fail("textures index header mismatch");

        const size_t estEntries = std::min<size_t>(kHdPackMaxEntries, tsvBytes.size() / 80u + 16u);
        std::vector<HdTextureEntry> entries;
        std::unordered_map<uint64_t, size_t> byKey;
        std::unordered_set<std::string> seenPathsLower;
        entries.reserve(estEntries);
        byKey.reserve(estEntries);
        seenPathsLower.reserve(estEntries);
        uint64_t totalBytes = 0u;
        size_t lineNo = 1u;

        while (nextTsvLine(cur, end, kMaxTsvLineBytes, line, tooLong))
        {
            ++lineNo;
            if (line.empty())
                continue;

            if (entries.size() >= kHdPackMaxEntries)
                return fail("entry count exceeds MAX_ENTRIES (2097152)");

            std::string_view cols[9];
            if (!splitExactTabs(line, cols))
                return fail("expected 9 TSV columns at line " + std::to_string(lineNo));

            HdTextureEntry entry{};
            if (!parseHex64Strict(cols[0], entry.key) || entry.key == 0u)
                return fail("invalid key hex at line " + std::to_string(lineNo));
            if (byKey.find(entry.key) != byKey.end())
                return fail("duplicate canonical key at line " + std::to_string(lineNo));

            uint32_t origW = 0u, origH = 0u, scale = 0u;
            if (!parseUintStrict(cols[1], 1u, 1024u, origW) ||
                !parseUintStrict(cols[2], 1u, 1024u, origH) ||
                !parseUintStrict(cols[3], 1u, kHdPackMaxDim, scale))
                return fail("invalid orig_w/orig_h/scale at line " + std::to_string(lineNo));

            const uint64_t hdW64 = static_cast<uint64_t>(origW) * scale;
            const uint64_t hdH64 = static_cast<uint64_t>(origH) * scale;
            if (hdW64 > kHdPackMaxDim || hdH64 > kHdPackMaxDim)
                return fail("scaled dimensions exceed MAX_DIM (8192) at line " + std::to_string(lineNo));
            entry.origW = static_cast<uint16_t>(origW);
            entry.origH = static_cast<uint16_t>(origH);
            entry.scale = static_cast<uint16_t>(scale);

            if (cols[4] == "png")
                entry.format = HdTexFormat::Png;
            else if (cols[4] == "dds_bc7")
            {
                entry.format = HdTexFormat::DdsBc7;
                if ((hdW64 % 4u) != 0u || (hdH64 % 4u) != 0u)
                    return fail("dds_bc7 dimensions must be multiples of 4 at line " + std::to_string(lineNo));
            }
            else
                return fail("unsupported format at line " + std::to_string(lineNo));

            if (!parsePs2PsmName(cols[5], entry.psm))
                return fail("invalid psm at line " + std::to_string(lineNo));

            if (cols[6] == "ps2_128")
                entry.alphaMode = HdAlphaMode::Ps2_128;
            else if (cols[6] == "full_255")
                entry.alphaMode = HdAlphaMode::Full_255;
            else
                return fail("invalid alpha_mode at line " + std::to_string(lineNo));

            if (!parseHex64Strict(cols[7], entry.fileXxh3))
                return fail("invalid file_xxh3 hex at line " + std::to_string(lineNo));

            if (!isSafeRelativePackPath(cols[8], &err))
                return fail("unsafe rel_path at line " + std::to_string(lineNo) + ": " + err);
            entry.relPath.assign(cols[8].begin(), cols[8].end());
            const std::string lowerRel = asciiLower(entry.relPath);
            if (!seenPathsLower.emplace(lowerRel).second)
                return fail("case-insensitive duplicate rel_path at line " + std::to_string(lineNo));

            if (opts.verifyFiles &&
                !verifyPackImageFile(packDir, entry.relPath, entry.format, entry.fileXxh3,
                                     hdW64, hdH64, lineNo, totalBytes, err))
                return fail(err);

            byKey.emplace(entry.key, entries.size());
            entries.push_back(std::move(entry));
        }

        if (tooLong)
            return fail("textures.tsv line exceeds max length at line " + std::to_string(lineNo + 1u));

        std::vector<HdWidescreenEntry> wsEntries;
        std::unordered_map<uint64_t, size_t> wsByKey;
        if (!manifest.widescreenIndexPath.empty())
        {
            fs::path wsFullPath;
            if (!resolveNoSymlinkPath(packDir, manifest.widescreenIndexPath, wsFullPath, &err))
                return fail("widescreen_index path error: " + err);
            std::vector<uint8_t> wsBytes;
            if (!readFileBounded(wsFullPath, kHdPackMaxIndexBytes, wsBytes, &err))
                return fail("widescreen index error: " + err);
            if (wsBytes.empty())
                return fail("widescreen index is empty");

            const char *wsCur = reinterpret_cast<const char *>(wsBytes.data());
            const char *const wsEnd = wsCur + wsBytes.size();
            std::string_view wsLine;
            bool wsTooLong = false;
            if (!nextTsvLine(wsCur, wsEnd, kMaxTsvLineBytes, wsLine, wsTooLong))
                return fail(wsTooLong ? "widescreen index header exceeds max length" : "widescreen index is empty");
            if (wsLine != kExpectedWidescreenTsvHeader)
                return fail("widescreen index header mismatch");

            std::unordered_set<std::string> wsSeenPathsLower;
            size_t wsLineNo = 1u;
            while (nextTsvLine(wsCur, wsEnd, kMaxTsvLineBytes, wsLine, wsTooLong))
            {
                ++wsLineNo;
                if (wsLine.empty())
                    continue;
                if (entries.size() + wsEntries.size() >= kHdPackMaxEntries)
                    return fail("entry count exceeds MAX_ENTRIES (2097152)");

                std::string_view cols[10];
                if (!splitExactTabs(wsLine, cols))
                    return fail("expected 10 TSV columns in widescreen index at line " + std::to_string(wsLineNo));

                HdWidescreenEntry w{};
                if (!parseHex64Strict(cols[0], w.key) || w.key == 0u)
                    return fail("invalid widescreen key hex at line " + std::to_string(wsLineNo));
                if (wsByKey.find(w.key) != wsByKey.end())
                    return fail("duplicate widescreen key at line " + std::to_string(wsLineNo));

                uint32_t origW = 0u, origH = 0u, wideW = 0u, scale = 0u, anchorX = 0u;
                if (!parseUintStrict(cols[1], 1u, 4095u, origW) ||
                    !parseUintStrict(cols[2], 1u, 4096u, origH) ||
                    !parseUintStrict(cols[3], origW + 1u, 4096u, wideW) ||
                    !parseUintStrict(cols[4], 1u, kHdPackMaxDim, scale) ||
                    !parseUintStrict(cols[5], 0u, wideW - origW, anchorX))
                    return fail("invalid widescreen dimensions/scale/anchor_x at line " + std::to_string(wsLineNo));

                const uint64_t hdW64 = static_cast<uint64_t>(wideW) * scale;
                const uint64_t hdH64 = static_cast<uint64_t>(origH) * scale;
                if (hdW64 > kHdPackMaxDim || hdH64 > kHdPackMaxDim)
                    return fail("widescreen scaled dimensions exceed MAX_DIM (8192) at line " + std::to_string(wsLineNo));

                w.origW = static_cast<uint16_t>(origW);
                w.origH = static_cast<uint16_t>(origH);
                w.wideW = static_cast<uint16_t>(wideW);
                w.scale = static_cast<uint16_t>(scale);
                w.anchorX = static_cast<uint16_t>(anchorX);

                if (cols[6] == "png")
                    w.format = HdTexFormat::Png;
                else if (cols[6] == "dds_bc7")
                {
                    w.format = HdTexFormat::DdsBc7;
                    if ((hdW64 % 4u) != 0u || (hdH64 % 4u) != 0u)
                        return fail("widescreen dds_bc7 dimensions must be multiples of 4 at line " + std::to_string(wsLineNo));
                }
                else
                    return fail("unsupported widescreen format at line " + std::to_string(wsLineNo));

                if (cols[7] == "ps2_128")
                    w.alphaMode = HdAlphaMode::Ps2_128;
                else if (cols[7] == "full_255")
                    w.alphaMode = HdAlphaMode::Full_255;
                else
                    return fail("invalid widescreen alpha_mode at line " + std::to_string(wsLineNo));

                if (!parseHex64Strict(cols[8], w.fileXxh3))
                    return fail("invalid widescreen file_xxh3 hex at line " + std::to_string(wsLineNo));

                if (!isSafeRelativePackPath(cols[9], &err))
                    return fail("unsafe widescreen rel_path at line " + std::to_string(wsLineNo) + ": " + err);
                w.relPath.assign(cols[9].begin(), cols[9].end());
                const std::string lowerRel = asciiLower(w.relPath);
                if (!wsSeenPathsLower.emplace(lowerRel).second)
                    return fail("case-insensitive duplicate widescreen rel_path at line " + std::to_string(wsLineNo));

                if (opts.verifyFiles &&
                    !verifyPackImageFile(packDir, w.relPath, w.format, w.fileXxh3,
                                         hdW64, hdH64, wsLineNo, totalBytes, err))
                    return fail(err);

                wsByKey.emplace(w.key, wsEntries.size());
                wsEntries.push_back(std::move(w));
            }
            if (wsTooLong)
                return fail("widescreen index line exceeds max length at line " + std::to_string(wsLineNo + 1u));
        }

        m_packDir = packDir;
        m_manifest = std::move(manifest);
        m_entries = std::move(entries);
        m_byKey = std::move(byKey);
        m_widescreenEntries = std::move(wsEntries);
        m_widescreenByKey = std::move(wsByKey);

        res.ok = true;
        res.entryCount = m_entries.size() + m_widescreenEntries.size();
        res.totalFileBytes = totalBytes;
        return res;
    }

    bool HdTexturePack::decodeEntry(const HdTextureEntry &entry, HdDecodedImage &out, std::string *err) const
    {
        return decodePackImageFile(m_packDir,
                                   entry.relPath,
                                   entry.format,
                                   entry.alphaMode,
                                   entry.fileXxh3,
                                   static_cast<uint32_t>(entry.origW) * entry.scale,
                                   static_cast<uint32_t>(entry.origH) * entry.scale,
                                   out,
                                   err);
    }

    bool HdTexturePack::decodeWidescreenEntry(const HdWidescreenEntry &entry, HdDecodedImage &out, std::string *err) const
    {
        return decodePackImageFile(m_packDir,
                                   entry.relPath,
                                   entry.format,
                                   entry.alphaMode,
                                   entry.fileXxh3,
                                   static_cast<uint32_t>(entry.wideW) * entry.scale,
                                   static_cast<uint32_t>(entry.origH) * entry.scale,
                                   out,
                                   err);
    }
} // namespace ps2gs
