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
#include <bit>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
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
        constexpr const char *kExpectedDepthTsvHeader =
            "key\torig_w\torig_h\twide_w\tscale\tanchor_x\tdepth_scale\tdepth_bias\t"
            "format_depth\tformat_normal\tfile_depth_xxh3\trel_path_depth\tfile_normal_xxh3\trel_path_normal";
        constexpr const char *kExpectedLightsTsvHeader =
            "key\torig_w\torig_h\twide_w\tanchor_x\tu\tv\tradius_2d\tintensity\t"
            "r\tg\tb\tpos_x\tpos_y\tpos_z\tradius_3d\tkind\tflags";
        constexpr uint64_t kMaxManifestBytes = 1024ull * 1024ull;
        constexpr size_t kMaxTsvLineBytes = 8192u;
        constexpr uint32_t kDdsMagic = 0x20534444u;       // "DDS "
        constexpr uint32_t kDdsFourccDx10 = 0x30315844u;  // "DX10"
        constexpr uint32_t kDdpfFourcc = 0x4u;
        constexpr uint32_t kDdsdMipMapCount = 0x20000u;
        constexpr uint32_t kDxgiFormatR16Float = 54u;
        constexpr uint32_t kDxgiFormatBc4Unorm = 80u;
        constexpr uint32_t kDxgiFormatBc5Unorm = 83u;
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

        bool parseFloatStrict(std::string_view sv, float &outVal)
        {
            if (sv.empty() || sv.size() > 64u)
                return false;
            for (char c : sv)
            {
                if (std::isspace(static_cast<unsigned char>(c)))
                    return false;
            }
            float val = 0.0f;
            const auto res = std::from_chars(sv.data(), sv.data() + sv.size(), val);
            if (res.ec != std::errc{} || res.ptr != sv.data() + sv.size() || !std::isfinite(val))
                return false;
            outVal = val;
            return true;
        }

        bool isValidLightKindSlug(std::string_view sv)
        {
            if (sv.empty() || sv.size() > 32u)
                return false;
            for (char ch : sv)
            {
                const unsigned char uch = static_cast<unsigned char>(ch);
                if (uch <= 0x20u || uch >= 0x7Fu)
                    return false;
            }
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
        bool parseDdsDx10HeaderPrefix(const uint8_t *bytes,
                                      size_t headerBytesSize,
                                      uint64_t expectedTotalFileSize,
                                      uint32_t expectedDxgiFormat,
                                      uint32_t unitBytes,
                                      bool blockCompressed,
                                      const char *formatLabel,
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
            if (dxgiFormat != expectedDxgiFormat)
                return setErr(err, std::string("DDS DXGI format must be ") + formatLabel);
            if (resourceDim != kD3d10ResourceDimTexture2D || arraySize != 1u || miscFlag != 0u)
                return setErr(err, "DDS must be a non-cubemap 2D texture with arraySize=1");

            if (blockCompressed)
            {
                if (width < 4u || height < 4u || width > kHdPackMaxDim || height > kHdPackMaxDim ||
                    (width % 4u) != 0u || (height % 4u) != 0u)
                    return setErr(err, "DDS block-compressed dimensions invalid or not divisible by 4");
            }
            else if (width == 0u || height == 0u || width > kHdPackMaxDim || height > kHdPackMaxDim)
            {
                return setErr(err, "DDS dimensions out of range");
            }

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
                const uint64_t unitsX = blockCompressed ? ((static_cast<uint64_t>(mw) + 3u) / 4u) : static_cast<uint64_t>(mw);
                const uint64_t unitsY = blockCompressed ? ((static_cast<uint64_t>(mh) + 3u) / 4u) : static_cast<uint64_t>(mh);
                const uint64_t sliceBytes = unitsX * unitsY * unitBytes;
                if (sliceBytes == 0u || totalPayload + sliceBytes > kHdPackMaxFileBytes)
                    return setErr(err, "DDS mip payload exceeds limits");
                out.mips.push_back(DdsMipSlice{mw, mh, static_cast<size_t>(kDdsBc7HeaderBytes + totalPayload), static_cast<size_t>(sliceBytes)});
                totalPayload += sliceBytes;
                mw = std::max(1u, mw >> 1u);
                mh = std::max(1u, mh >> 1u);
            }

            if (expectedTotalFileSize != kDdsBc7HeaderBytes + totalPayload)
                return setErr(err, "DDS file size does not match mip chain length");

            out.width = width;
            out.height = height;
            out.mipCount = mipCount;
            out.totalPayloadBytes = static_cast<size_t>(totalPayload);
            return true;
        }
    } // namespace

    bool parseDdsBc7HeaderPrefix(const uint8_t *bytes,
                                 size_t headerBytesSize,
                                 uint64_t expectedTotalFileSize,
                                 DdsBc7Header &out,
                                 std::string *err)
    {
        return parseDdsDx10HeaderPrefix(bytes, headerBytesSize, expectedTotalFileSize,
                                        kDxgiFormatBc7Unorm, 16u, true, "linear BC7_UNORM (98)", out, err);
    }

    bool parseDdsBc7Header(const uint8_t *bytes, size_t size, DdsBc7Header &out, std::string *err)
    {
        return parseDdsBc7HeaderPrefix(bytes, size, static_cast<uint64_t>(size), out, err);
    }

    bool inspectPngHeader(const uint8_t *bytes,
                          size_t size,
                          uint32_t &outW,
                          uint32_t &outH,
                          std::string *err,
                          uint8_t *outBitDepth,
                          uint8_t *outColorType)
    {
        outW = 0u;
        outH = 0u;
        if (outBitDepth)
            *outBitDepth = 0u;
        if (outColorType)
            *outColorType = 0u;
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
        if (outBitDepth)
            *outBitDepth = bytes[24];
        if (outColorType)
            *outColorType = bytes[25];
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
        m_depthEntries.clear();
        m_depthByKey.clear();
        m_lightsByKey.clear();
        m_lightsTotalCount = 0u;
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

    const HdDepthEntry *HdTexturePack::findDepth(uint64_t canonicalKey) const
    {
        if (canonicalKey == 0u)
            return nullptr;
        const auto it = m_depthByKey.find(canonicalKey);
        if (it == m_depthByKey.end())
            return nullptr;
        return &m_depthEntries[it->second];
    }

    const std::vector<HdLightEntry> *HdTexturePack::findLights(uint64_t canonicalKey) const
    {
        if (canonicalKey == 0u)
            return nullptr;
        const auto it = m_lightsByKey.find(canonicalKey);
        if (it == m_lightsByKey.end())
            return nullptr;
        return &it->second;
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

        void computeRgba8AlphaStats(const uint8_t *rgba, uint32_t w, uint32_t h, size_t byteCount,
                                    uint8_t &outMin, uint8_t &outMax, bool &outLinearBleed)
        {
            outLinearBleed = false;
            if (!rgba || w == 0u || h == 0u || byteCount < static_cast<size_t>(w) * h * 4u)
            {
                outMin = 0u;
                outMax = 255u;
                outLinearBleed = true;
                return;
            }
            uint8_t mn = 255u, mx = 0u;
            const size_t totalBytes = static_cast<size_t>(w) * h * 4u;
            for (size_t i = 3u; i < totalBytes; i += 4u)
            {
                const uint8_t a = rgba[i];
                if (a < mn) mn = a;
                if (a > mx) mx = a;
                if (mn == 0u && mx == 255u)
                    break;
            }
            outMin = mn;
            outMax = mx;
            if (mn > 12u || mx <= mn)
                return;
            // Bilinear RGB bleed occurs only when a transparent texel (a<=12) borders a visible texel (a>12) with different RGB.
            constexpr int kRgbTol = 12;
            for (uint32_t y = 0u; y < h; ++y)
            {
                const uint32_t y0 = (y > 0u) ? (y - 1u) : 0u;
                const uint32_t y1 = std::min(y + 1u, h - 1u);
                for (uint32_t x = 0u; x < w; ++x)
                {
                    const uint8_t *p = rgba + (static_cast<size_t>(y) * w + x) * 4u;
                    if (p[3] > 12u)
                        continue;
                    const uint32_t x0 = (x > 0u) ? (x - 1u) : 0u;
                    const uint32_t x1 = std::min(x + 1u, w - 1u);
                    for (uint32_t ny = y0; ny <= y1; ++ny)
                    {
                        for (uint32_t nx = x0; nx <= x1; ++nx)
                        {
                            const uint8_t *q = rgba + (static_cast<size_t>(ny) * w + nx) * 4u;
                            if (q[3] <= 12u)
                                continue;
                            if (std::abs(int(p[0]) - int(q[0])) > kRgbTol ||
                                std::abs(int(p[1]) - int(q[1])) > kRgbTol ||
                                std::abs(int(p[2]) - int(q[2])) > kRgbTol)
                            {
                                outLinearBleed = true;
                                return;
                            }
                        }
                    }
                }
            }
        }

        void computeBc7AlphaStats(const uint8_t *data, size_t byteCount, uint32_t mip0W, uint32_t mip0H,
                                  uint8_t &outMin, uint8_t &outMax, bool &outLinearBleed)
        {
            outLinearBleed = false;
            if (!data || byteCount < 16u || (byteCount & 15u) != 0u)
            {
                outMin = 0u;
                outMax = 255u;
                outLinearBleed = true;
                return;
            }
            auto getBits = [](uint64_t lo, uint64_t hi, unsigned start, unsigned n) -> uint32_t {
                const uint64_t mask = (1ull << n) - 1ull;
                if (start + n <= 64u)
                    return static_cast<uint32_t>((lo >> start) & mask);
                if (start >= 64u)
                    return static_cast<uint32_t>((hi >> (start - 64u)) & mask);
                const unsigned loN = 64u - start;
                return static_cast<uint32_t>(((lo >> start) & ((1ull << loN) - 1ull)) |
                                             ((hi & ((1ull << (n - loN)) - 1ull)) << loN));
            };
            auto exp5 = [](uint32_t v) -> uint8_t { return static_cast<uint8_t>((v << 3u) | (v >> 2u)); };
            auto exp6 = [](uint32_t v) -> uint8_t { return static_cast<uint8_t>((v << 2u) | (v >> 4u)); };
            auto exp7 = [](uint32_t v) -> uint8_t { return static_cast<uint8_t>((v << 1u) | (v >> 6u)); };
            const size_t totalBlocks = byteCount / 16u;

            // Pass 1: lightweight alpha-only scan across all mips (zero allocation, zero RGB decode for opaque BC7).
            uint8_t mn = 255u, mx = 0u;
            auto recordA = [&](uint8_t a) {
                if (a < mn) mn = a;
                if (a > mx) mx = a;
            };
            for (size_t bi = 0u; bi < totalBlocks; ++bi)
            {
                if (mn == 0u && mx == 255u)
                    break;
                uint64_t lo = 0u, hi = 0u;
                std::memcpy(&lo, data + bi * 16u, 8u);
                const uint32_t b0 = static_cast<uint32_t>(lo & 0xFFu);
                if (b0 == 0u)
                {
                    recordA(0u);
                    continue;
                }
                const unsigned mode = static_cast<unsigned>(std::countr_zero(b0));
                if (mode <= 3u)
                {
                    recordA(255u);
                    continue;
                }
                std::memcpy(&hi, data + bi * 16u + 8u, 8u);
                if (mode == 4u)
                {
                    const uint32_t rot = getBits(lo, hi, 5u, 2u);
                    if (rot == 0u)      { recordA(exp6(getBits(lo, hi, 38u, 6u))); recordA(exp6(getBits(lo, hi, 44u, 6u))); }
                    else if (rot == 1u) { recordA(exp5(getBits(lo, hi, 8u, 5u)));  recordA(exp5(getBits(lo, hi, 13u, 5u))); }
                    else if (rot == 2u) { recordA(exp5(getBits(lo, hi, 18u, 5u))); recordA(exp5(getBits(lo, hi, 23u, 5u))); }
                    else                { recordA(exp5(getBits(lo, hi, 28u, 5u))); recordA(exp5(getBits(lo, hi, 33u, 5u))); }
                }
                else if (mode == 5u)
                {
                    const uint32_t rot = getBits(lo, hi, 6u, 2u);
                    if (rot == 0u)      { recordA(static_cast<uint8_t>(getBits(lo, hi, 50u, 8u))); recordA(static_cast<uint8_t>(getBits(lo, hi, 58u, 8u))); }
                    else if (rot == 1u) { recordA(exp7(getBits(lo, hi, 8u, 7u)));  recordA(exp7(getBits(lo, hi, 15u, 7u))); }
                    else if (rot == 2u) { recordA(exp7(getBits(lo, hi, 22u, 7u))); recordA(exp7(getBits(lo, hi, 29u, 7u))); }
                    else                { recordA(exp7(getBits(lo, hi, 36u, 7u))); recordA(exp7(getBits(lo, hi, 43u, 7u))); }
                }
                else if (mode == 6u)
                {
                    const uint32_t p0 = getBits(lo, hi, 63u, 1u);
                    const uint32_t p1 = getBits(lo, hi, 64u, 1u);
                    recordA(static_cast<uint8_t>((getBits(lo, hi, 49u, 7u) << 1u) | p0));
                    recordA(static_cast<uint8_t>((getBits(lo, hi, 56u, 7u) << 1u) | p1));
                }
                else
                {
                    for (unsigned k = 0u; k < 4u; ++k)
                    {
                        const uint32_t p = getBits(lo, hi, 94u + k, 1u);
                        recordA(exp6((getBits(lo, hi, 74u + 5u * k, 5u) << 1u) | p));
                    }
                }
            }
            outMin = mn;
            outMax = mx;
            if (mn > 12u || mx <= mn)
                return;

            // Pass 2: texture has low-alpha + visible pixels; inspect mip-0 RGB endpoints for transparent-edge bleed.
            const uint32_t bw = (mip0W > 0u) ? ((mip0W + 3u) / 4u) : 0u;
            const uint32_t bh = (mip0H > 0u) ? ((mip0H + 3u) / 4u) : 0u;
            const size_t mip0Blocks = static_cast<size_t>(bw) * bh;
            if (mip0Blocks == 0u || mip0Blocks * 16u > byteCount)
            {
                outLinearBleed = true;
                return;
            }
            struct BlkStat
            {
                uint8_t flags = 0u; // bit0: hasLowA (<=12), bit1: hasHighA (>12)
                uint8_t minR = 255u, maxR = 0u;
                uint8_t minG = 255u, maxG = 0u;
                uint8_t minB = 255u, maxB = 0u;
            };
            std::vector<BlkStat> stats(mip0Blocks);
            constexpr int kBc7RgbTol = 16;
            for (size_t bi = 0u; bi < mip0Blocks; ++bi)
            {
                uint64_t lo = 0u, hi = 0u;
                std::memcpy(&lo, data + bi * 16u, 8u);
                std::memcpy(&hi, data + bi * 16u + 8u, 8u);
                const uint32_t b0 = static_cast<uint32_t>(lo & 0xFFu);
                BlkStat bs{};
                auto addA = [&](uint8_t a) { bs.flags |= (a <= 12u) ? 1u : 2u; };
                auto addRgb = [&](uint8_t r, uint8_t g, uint8_t b) {
                    if (r < bs.minR) bs.minR = r;
                    if (r > bs.maxR) bs.maxR = r;
                    if (g < bs.minG) bs.minG = g;
                    if (g > bs.maxG) bs.maxG = g;
                    if (b < bs.minB) bs.minB = b;
                    if (b > bs.maxB) bs.maxB = b;
                };
                if (b0 == 0u)
                {
                    addA(0u);
                    addRgb(0u, 0u, 0u);
                }
                else
                {
                    const unsigned mode = static_cast<unsigned>(std::countr_zero(b0));
                    if (mode == 0u)
                    {
                        addA(255u);
                        for (unsigned k = 0u; k < 6u; ++k)
                        {
                            const uint32_t p = getBits(lo, hi, 77u + k, 1u);
                            addRgb(exp5((getBits(lo, hi, 5u + 4u * k, 4u) << 1u) | p),
                                   exp5((getBits(lo, hi, 29u + 4u * k, 4u) << 1u) | p),
                                   exp5((getBits(lo, hi, 53u + 4u * k, 4u) << 1u) | p));
                        }
                    }
                    else if (mode == 1u)
                    {
                        addA(255u);
                        for (unsigned k = 0u; k < 4u; ++k)
                        {
                            const uint32_t p = getBits(lo, hi, 80u + (k >> 1u), 1u);
                            addRgb(exp7((getBits(lo, hi, 8u + 6u * k, 6u) << 1u) | p),
                                   exp7((getBits(lo, hi, 32u + 6u * k, 6u) << 1u) | p),
                                   exp7((getBits(lo, hi, 56u + 6u * k, 6u) << 1u) | p));
                        }
                    }
                    else if (mode == 2u)
                    {
                        addA(255u);
                        for (unsigned k = 0u; k < 6u; ++k)
                            addRgb(exp5(getBits(lo, hi, 9u + 5u * k, 5u)),
                                   exp5(getBits(lo, hi, 39u + 5u * k, 5u)),
                                   exp5(getBits(lo, hi, 69u + 5u * k, 5u)));
                    }
                    else if (mode == 3u)
                    {
                        addA(255u);
                        for (unsigned k = 0u; k < 4u; ++k)
                        {
                            const uint32_t p = getBits(lo, hi, 94u + k, 1u);
                            addRgb(static_cast<uint8_t>((getBits(lo, hi, 10u + 7u * k, 7u) << 1u) | p),
                                   static_cast<uint8_t>((getBits(lo, hi, 38u + 7u * k, 7u) << 1u) | p),
                                   static_cast<uint8_t>((getBits(lo, hi, 66u + 7u * k, 7u) << 1u) | p));
                        }
                    }
                    else if (mode == 4u)
                    {
                        const uint32_t rot = getBits(lo, hi, 5u, 2u);
                        uint8_t r0 = exp5(getBits(lo, hi, 8u, 5u)), r1 = exp5(getBits(lo, hi, 13u, 5u));
                        uint8_t g0 = exp5(getBits(lo, hi, 18u, 5u)), g1 = exp5(getBits(lo, hi, 23u, 5u));
                        uint8_t b0c = exp5(getBits(lo, hi, 28u, 5u)), b1c = exp5(getBits(lo, hi, 33u, 5u));
                        uint8_t a0 = exp6(getBits(lo, hi, 38u, 6u)), a1 = exp6(getBits(lo, hi, 44u, 6u));
                        if (rot == 1u) { std::swap(r0, a0); std::swap(r1, a1); }
                        else if (rot == 2u) { std::swap(g0, a0); std::swap(g1, a1); }
                        else if (rot == 3u) { std::swap(b0c, a0); std::swap(b1c, a1); }
                        addA(a0); addA(a1);
                        addRgb(r0, g0, b0c); addRgb(r1, g1, b1c);
                    }
                    else if (mode == 5u)
                    {
                        const uint32_t rot = getBits(lo, hi, 6u, 2u);
                        uint8_t r0 = exp7(getBits(lo, hi, 8u, 7u)), r1 = exp7(getBits(lo, hi, 15u, 7u));
                        uint8_t g0 = exp7(getBits(lo, hi, 22u, 7u)), g1 = exp7(getBits(lo, hi, 29u, 7u));
                        uint8_t b0c = exp7(getBits(lo, hi, 36u, 7u)), b1c = exp7(getBits(lo, hi, 43u, 7u));
                        uint8_t a0 = static_cast<uint8_t>(getBits(lo, hi, 50u, 8u));
                        uint8_t a1 = static_cast<uint8_t>(getBits(lo, hi, 58u, 8u));
                        if (rot == 1u) { std::swap(r0, a0); std::swap(r1, a1); }
                        else if (rot == 2u) { std::swap(g0, a0); std::swap(g1, a1); }
                        else if (rot == 3u) { std::swap(b0c, a0); std::swap(b1c, a1); }
                        addA(a0); addA(a1);
                        addRgb(r0, g0, b0c); addRgb(r1, g1, b1c);
                    }
                    else if (mode == 6u)
                    {
                        const uint32_t p0 = getBits(lo, hi, 63u, 1u);
                        const uint32_t p1 = getBits(lo, hi, 64u, 1u);
                        addA(static_cast<uint8_t>((getBits(lo, hi, 49u, 7u) << 1u) | p0));
                        addA(static_cast<uint8_t>((getBits(lo, hi, 56u, 7u) << 1u) | p1));
                        addRgb(static_cast<uint8_t>((getBits(lo, hi, 7u, 7u) << 1u) | p0),
                               static_cast<uint8_t>((getBits(lo, hi, 21u, 7u) << 1u) | p0),
                               static_cast<uint8_t>((getBits(lo, hi, 35u, 7u) << 1u) | p0));
                        addRgb(static_cast<uint8_t>((getBits(lo, hi, 14u, 7u) << 1u) | p1),
                               static_cast<uint8_t>((getBits(lo, hi, 28u, 7u) << 1u) | p1),
                               static_cast<uint8_t>((getBits(lo, hi, 42u, 7u) << 1u) | p1));
                    }
                    else
                    {
                        for (unsigned k = 0u; k < 4u; ++k)
                        {
                            const uint32_t p = getBits(lo, hi, 94u + k, 1u);
                            addA(exp6((getBits(lo, hi, 74u + 5u * k, 5u) << 1u) | p));
                            addRgb(exp6((getBits(lo, hi, 14u + 5u * k, 5u) << 1u) | p),
                                   exp6((getBits(lo, hi, 34u + 5u * k, 5u) << 1u) | p),
                                   exp6((getBits(lo, hi, 54u + 5u * k, 5u) << 1u) | p));
                        }
                    }
                }
                if ((bs.flags & 3u) == 3u &&
                    (int(bs.maxR) - int(bs.minR) > kBc7RgbTol ||
                     int(bs.maxG) - int(bs.minG) > kBc7RgbTol ||
                     int(bs.maxB) - int(bs.minB) > kBc7RgbTol))
                {
                    outLinearBleed = true;
                    return;
                }
                stats[bi] = bs;
            }
            // Check 8-neighbor mip-0 blocks in case an all-transparent 4x4 block borders a visible block with different RGB.
            for (uint32_t by = 0u; by < bh; ++by)
            {
                const uint32_t y0 = (by > 0u) ? (by - 1u) : 0u;
                const uint32_t y1 = std::min(by + 1u, bh - 1u);
                for (uint32_t bx = 0u; bx < bw; ++bx)
                {
                    const BlkStat &a = stats[static_cast<size_t>(by) * bw + bx];
                    if ((a.flags & 1u) == 0u)
                        continue;
                    const uint32_t x0 = (bx > 0u) ? (bx - 1u) : 0u;
                    const uint32_t x1 = std::min(bx + 1u, bw - 1u);
                    for (uint32_t ny = y0; ny <= y1; ++ny)
                    {
                        for (uint32_t nx = x0; nx <= x1; ++nx)
                        {
                            if (nx == bx && ny == by)
                                continue;
                            const BlkStat &b = stats[static_cast<size_t>(ny) * bw + nx];
                            if ((b.flags & 2u) == 0u)
                                continue;
                            if (std::max(std::abs(int(a.minR) - int(b.maxR)), std::abs(int(a.maxR) - int(b.minR))) > kBc7RgbTol ||
                                std::max(std::abs(int(a.minG) - int(b.maxG)), std::abs(int(a.maxG) - int(b.minG))) > kBc7RgbTol ||
                                std::max(std::abs(int(a.minB) - int(b.maxB)), std::abs(int(a.maxB) - int(b.minB))) > kBc7RgbTol)
                            {
                                outLinearBleed = true;
                                return;
                            }
                        }
                    }
                }
            }
        }

        void convertHdAlphaBoundsToPs2(uint8_t rawMin, uint8_t rawMax, HdAlphaMode mode,
                                       uint8_t &outMin, uint8_t &outMax)
        {
            // gs_shade.glsl::gsTextureHd snaps cutout alpha down to 0 when !linear && minA < 0.05 (raw <= 12).
            if (rawMin <= 12u)
                rawMin = 0u;
            const uint8_t hiCap = (mode == HdAlphaMode::Full_255) ? 255u : 128u;
            uint8_t mn = (mode == HdAlphaMode::Full_255)
                             ? rawMin
                             : static_cast<uint8_t>(std::clamp(static_cast<int>((rawMin / 255.0f) * 128.0f + 0.5f), 0, 128));
            uint8_t mx = (mode == HdAlphaMode::Full_255)
                             ? rawMax
                             : static_cast<uint8_t>(std::clamp(static_cast<int>((rawMax / 255.0f) * 128.0f + 0.5f), 0, 128));
            if (rawMin < rawMax)
            {
                if (mn > 0u) --mn;
                if (mx < hiCap) ++mx;
            }
            outMin = mn;
            outMax = mx;
        }

        bool decodePackImageFile(const fs::path &packDir,
                                 std::string_view relPath,
                                 HdTexFormat format,
                                 HdAlphaMode alphaMode,
                                 uint64_t expectedXxh3,
                                 uint32_t expectedW,
                                 uint32_t expectedH,
                                 HdDecodedImage &out,
                                 std::string *err,
                                 bool verifyHash = true)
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

            if (verifyHash && xxh3_64(fileBytes.data(), fileBytes.size()) != expectedXxh3)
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
                uint8_t rawMinA = 0u, rawMaxA = 255u;
                bool linearBleed = false;
                computeRgba8AlphaStats(out.data.data(), expectedW, expectedH, out.data.size(), rawMinA, rawMaxA, linearBleed);
                out.rawMinAlpha = rawMinA;
                out.rawMaxAlpha = rawMaxA;
                out.hasLinearAlphaBleed = linearBleed;
                convertHdAlphaBoundsToPs2(rawMinA, rawMaxA, alphaMode, out.minPs2Alpha, out.maxPs2Alpha);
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
            uint8_t rawMinA = 0u, rawMaxA = 255u;
            bool linearBleed = false;
            computeBc7AlphaStats(out.data.data(), out.data.size(), ddsHdr.width, ddsHdr.height, rawMinA, rawMaxA, linearBleed);
            out.rawMinAlpha = rawMinA;
            out.rawMaxAlpha = rawMaxA;
            out.hasLinearAlphaBleed = linearBleed;
            convertHdAlphaBoundsToPs2(rawMinA, rawMaxA, alphaMode, out.minPs2Alpha, out.maxPs2Alpha);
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
        if (root.contains("depth_index"))
        {
            if (!root.at("depth_index").is_string())
                return fail("pack.toml depth_index must be a string");
            manifest.depthIndexPath = root.at("depth_index").as_string();
        }
        if (root.contains("lights_index"))
        {
            if (!root.at("lights_index").is_string())
                return fail("pack.toml lights_index must be a string");
            manifest.lightsIndexPath = root.at("lights_index").as_string();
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
        std::unordered_map<std::string, uint64_t> seenPathsLower;
        entries.reserve(estEntries);
        byKey.reserve(estEntries);
        seenPathsLower.reserve(estEntries);
        uint64_t totalBytes = 0u;
        size_t lineNo = 1u;

        auto parseAndVerifyTail = [&](std::string_view fmtCol,
                                      std::string_view alphaCol,
                                      std::string_view xxh3Col,
                                      std::string_view relCol,
                                      uint64_t hdW64,
                                      uint64_t hdH64,
                                      size_t rowLine,
                                      const char *tag,
                                      std::unordered_map<std::string, uint64_t> &seenPaths,
                                      bool allowSharedPaths,
                                      HdTexFormat &outFmt,
                                      HdAlphaMode &outAlpha,
                                      uint64_t &outXxh3,
                                      std::string &outRel,
                                      std::string &outErr) -> bool {
            if (fmtCol == "png")
                outFmt = HdTexFormat::Png;
            else if (fmtCol == "dds_bc7")
            {
                outFmt = HdTexFormat::DdsBc7;
                if ((hdW64 % 4u) != 0u || (hdH64 % 4u) != 0u)
                {
                    outErr = std::string(tag) + "dds_bc7 dimensions must be multiples of 4 at line " + std::to_string(rowLine);
                    return false;
                }
            }
            else
            {
                outErr = "unsupported " + std::string(tag) + "format at line " + std::to_string(rowLine);
                return false;
            }
            if (alphaCol == "ps2_128")
                outAlpha = HdAlphaMode::Ps2_128;
            else if (alphaCol == "full_255")
                outAlpha = HdAlphaMode::Full_255;
            else
            {
                outErr = "invalid " + std::string(tag) + "alpha_mode at line " + std::to_string(rowLine);
                return false;
            }
            if (!parseHex64Strict(xxh3Col, outXxh3))
            {
                outErr = "invalid " + std::string(tag) + "file_xxh3 hex at line " + std::to_string(rowLine);
                return false;
            }
            std::string pathErr;
            if (!isSafeRelativePackPath(relCol, &pathErr))
            {
                outErr = "unsafe " + std::string(tag) + "rel_path at line " + std::to_string(rowLine) + ": " + pathErr;
                return false;
            }
            outRel.assign(relCol.begin(), relCol.end());
            const std::string lowerRel = asciiLower(outRel);
            const auto [itSeen, inserted] = seenPaths.emplace(lowerRel, outXxh3);
            if (!inserted)
            {
                if (!allowSharedPaths)
                {
                    outErr = "case-insensitive duplicate " + std::string(tag) + "rel_path at line " + std::to_string(rowLine);
                    return false;
                }
                if (itSeen->second != outXxh3)
                {
                    outErr = "conflicting hash for shared " + std::string(tag) + "rel_path at line " + std::to_string(rowLine);
                    return false;
                }
                return true;
            }
            if (opts.verifyFiles &&
                !verifyPackImageFile(packDir, outRel, outFmt, outXxh3, hdW64, hdH64, rowLine, totalBytes, outErr))
                return false;
            return true;
        };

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

            if (!parsePs2PsmName(cols[5], entry.psm))
                return fail("invalid psm at line " + std::to_string(lineNo));

            if (!parseAndVerifyTail(cols[4], cols[6], cols[7], cols[8], hdW64, hdH64, lineNo, "",
                                    seenPathsLower, false, entry.format, entry.alphaMode, entry.fileXxh3, entry.relPath, err))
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

            std::unordered_map<std::string, uint64_t> wsSeenPathsLower;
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

                if (!parseAndVerifyTail(cols[6], cols[7], cols[8], cols[9], hdW64, hdH64, wsLineNo, "widescreen ",
                                        wsSeenPathsLower, true, w.format, w.alphaMode, w.fileXxh3, w.relPath, err))
                    return fail(err);

                wsByKey.emplace(w.key, wsEntries.size());
                wsEntries.push_back(std::move(w));
            }
            if (wsTooLong)
                return fail("widescreen index line exceeds max length at line " + std::to_string(wsLineNo + 1u));
        }

        std::vector<HdDepthEntry> depthEntries;
        std::unordered_map<uint64_t, size_t> depthByKey;
        if (!manifest.depthIndexPath.empty())
        {
            fs::path dpFullPath;
            if (!resolveNoSymlinkPath(packDir, manifest.depthIndexPath, dpFullPath, &err))
                return fail("depth_index path error: " + err);
            std::vector<uint8_t> dpBytes;
            if (!readFileBounded(dpFullPath, kHdPackMaxIndexBytes, dpBytes, &err))
                return fail("depth index error: " + err);
            if (dpBytes.empty())
                return fail("depth index is empty");

            const char *dpCur = reinterpret_cast<const char *>(dpBytes.data());
            const char *const dpEnd = dpCur + dpBytes.size();
            std::string_view dpLine;
            bool dpTooLong = false;
            if (!nextTsvLine(dpCur, dpEnd, kMaxTsvLineBytes, dpLine, dpTooLong))
                return fail(dpTooLong ? "depth index header exceeds max length" : "depth index is empty");
            if (dpLine != kExpectedDepthTsvHeader)
                return fail("depth index header mismatch");

            struct VerifiedDepthAsset
            {
                uint64_t xxh3 = 0u;
                uint32_t w = 0u;
                uint32_t h = 0u;
                uint8_t kind = 0u; // 1=png16, 2=dds_r16f, 3=dds_bc4, 4=png_norm, 5=dds_bc5
            };
            std::unordered_map<std::string, VerifiedDepthAsset> verifiedAssets;
            size_t dpLineNo = 1u;

            auto verifyDepthAsset = [&](std::string_view relPath, uint64_t expectedHash, uint64_t expW, uint64_t expH,
                                        uint8_t kind, size_t rowNo, std::string &outErr) -> bool {
                const std::string keyLower = asciiLower(relPath);
                if (const auto it = verifiedAssets.find(keyLower); it != verifiedAssets.end())
                {
                    if (it->second.kind != kind || it->second.xxh3 != expectedHash ||
                        it->second.w != expW || it->second.h != expH)
                    {
                        outErr = "depth asset mismatch for shared path at line " + std::to_string(rowNo);
                        return false;
                    }
                    return true;
                }
                fs::path fullPath;
                if (!resolveNoSymlinkPath(packDir, relPath, fullPath, &outErr))
                {
                    outErr = "depth file resolve error at line " + std::to_string(rowNo) + ": " + outErr;
                    return false;
                }
                if (!fs::is_regular_file(fullPath, ec))
                {
                    outErr = "depth asset is not a regular file at line " + std::to_string(rowNo);
                    return false;
                }
                uint64_t fbytes = 0u;
                bool hashOk = false;
                const uint64_t gotHash = xxh3_64_file(fullPath, kHdPackMaxFileBytes, &fbytes, &hashOk);
                if (!hashOk || gotHash != expectedHash)
                {
                    outErr = "depth file_xxh3 mismatch at line " + std::to_string(rowNo);
                    return false;
                }
                if (totalBytes + fbytes > kHdPackMaxTotalBytes)
                {
                    outErr = "pack total bytes exceed MAX_TOTAL_BYTES (64 GiB)";
                    return false;
                }
                totalBytes += fbytes;

                std::vector<uint8_t> hdr;
                uint32_t aw = 0u, ah = 0u;
                if (kind == 1u || kind == 4u)
                {
                    if (!readPrefixBytes(fullPath, 33u, hdr, &outErr))
                        return false;
                    uint8_t bitDepth = 0u, colorType = 0u;
                    if (!inspectPngHeader(hdr.data(), hdr.size(), aw, ah, &outErr, &bitDepth, &colorType))
                    {
                        outErr = "depth line " + std::to_string(rowNo) + ": " + outErr;
                        return false;
                    }
                    if (kind == 1u && (bitDepth != 16u || colorType != 0u))
                    {
                        outErr = "depth png16 must be 16-bit grayscale (8-bit rejected) at line " + std::to_string(rowNo);
                        return false;
                    }
                }
                else
                {
                    if (!readPrefixBytes(fullPath, kDdsBc7HeaderBytes, hdr, &outErr))
                        return false;
                    DdsBc7Header ddsHdr{};
                    const uint32_t dxgi = (kind == 2u) ? kDxgiFormatR16Float
                                                       : ((kind == 3u) ? kDxgiFormatBc4Unorm : kDxgiFormatBc5Unorm);
                    const uint32_t uBytes = (kind == 2u) ? 2u : ((kind == 3u) ? 8u : 16u);
                    const bool isBc = (kind != 2u);
                    const char *lbl = (kind == 2u) ? "R16_FLOAT (54)" : ((kind == 3u) ? "BC4_UNORM (80)" : "BC5_UNORM (83)");
                    if (!parseDdsDx10HeaderPrefix(hdr.data(), hdr.size(), fbytes, dxgi, uBytes, isBc, lbl, ddsHdr, &outErr))
                    {
                        outErr = "depth line " + std::to_string(rowNo) + ": " + outErr;
                        return false;
                    }
                    aw = ddsHdr.width;
                    ah = ddsHdr.height;
                }
                if (aw != expW || ah != expH)
                {
                    outErr = "depth asset dimension mismatch at line " + std::to_string(rowNo);
                    return false;
                }
                verifiedAssets.emplace(keyLower, VerifiedDepthAsset{gotHash, aw, ah, kind});
                return true;
            };

            while (nextTsvLine(dpCur, dpEnd, kMaxTsvLineBytes, dpLine, dpTooLong))
            {
                ++dpLineNo;
                if (dpLine.empty())
                    continue;
                if (entries.size() + wsEntries.size() + depthEntries.size() >= kHdPackMaxEntries)
                    return fail("entry count exceeds MAX_ENTRIES (2097152)");

                std::string_view cols[14];
                if (!splitExactTabs(dpLine, cols))
                    return fail("expected 14 TSV columns in depth index at line " + std::to_string(dpLineNo));

                HdDepthEntry d{};
                if (!parseHex64Strict(cols[0], d.key) || d.key == 0u)
                    return fail("invalid depth key hex at line " + std::to_string(dpLineNo));
                if (depthByKey.find(d.key) != depthByKey.end())
                    return fail("duplicate depth key at line " + std::to_string(dpLineNo));

                uint32_t origW = 0u, origH = 0u, wideW = 0u, scale = 0u, anchorX = 0u;
                if (!parseUintStrict(cols[1], 1u, 4096u, origW) ||
                    !parseUintStrict(cols[2], 1u, 4096u, origH) ||
                    !parseUintStrict(cols[3], origW, 4096u, wideW) ||
                    !parseUintStrict(cols[4], 1u, kHdPackMaxDim, scale) ||
                    !parseUintStrict(cols[5], 0u, wideW - origW, anchorX))
                    return fail("invalid depth dimensions/scale/anchor_x at line " + std::to_string(dpLineNo));

                const uint64_t dpW64 = static_cast<uint64_t>(wideW) * scale;
                const uint64_t dpH64 = static_cast<uint64_t>(origH) * scale;
                if (dpW64 > kHdPackMaxDim || dpH64 > kHdPackMaxDim)
                    return fail("depth scaled dimensions exceed MAX_DIM (8192) at line " + std::to_string(dpLineNo));

                if (!parseFloatStrict(cols[6], d.depthScale) || d.depthScale <= 0.0f ||
                    !parseFloatStrict(cols[7], d.depthBias) || d.depthBias < 0.0f)
                    return fail("invalid depth_scale/depth_bias at line " + std::to_string(dpLineNo));

                uint8_t depthKind = 0u;
                if (cols[8] == "png16")
                {
                    d.depthFormat = HdDepthFormat::Png16;
                    depthKind = 1u;
                }
                else if (cols[8] == "dds_r16f")
                {
                    d.depthFormat = HdDepthFormat::DdsR16f;
                    depthKind = 2u;
                }
                else if (cols[8] == "dds_bc4")
                {
                    d.depthFormat = HdDepthFormat::DdsBc4;
                    depthKind = 3u;
                    if ((dpW64 % 4u) != 0u || (dpH64 % 4u) != 0u)
                        return fail("depth dds_bc4 dimensions must be multiples of 4 at line " + std::to_string(dpLineNo));
                }
                else
                {
                    return fail("unsupported depth format (8-bit rejected) at line " + std::to_string(dpLineNo));
                }

                uint8_t normalKind = 0u;
                if (cols[9] == "none")
                {
                    d.normalFormat = HdNormalFormat::None;
                }
                else if (cols[9] == "png")
                {
                    d.normalFormat = HdNormalFormat::Png;
                    normalKind = 4u;
                }
                else if (cols[9] == "dds_bc5")
                {
                    d.normalFormat = HdNormalFormat::DdsBc5;
                    normalKind = 5u;
                    if ((dpW64 % 4u) != 0u || (dpH64 % 4u) != 0u)
                        return fail("normal dds_bc5 dimensions must be multiples of 4 at line " + std::to_string(dpLineNo));
                }
                else
                {
                    return fail("unsupported normal format at line " + std::to_string(dpLineNo));
                }

                if (!parseHex64Strict(cols[10], d.fileDepthXxh3))
                    return fail("invalid file_depth_xxh3 hex at line " + std::to_string(dpLineNo));
                std::string pathErr;
                if (!isSafeRelativePackPath(cols[11], &pathErr))
                    return fail("unsafe rel_path_depth at line " + std::to_string(dpLineNo) + ": " + pathErr);
                d.relPathDepth.assign(cols[11].begin(), cols[11].end());

                if (!parseHex64Strict(cols[12], d.fileNormalXxh3))
                    return fail("invalid file_normal_xxh3 hex at line " + std::to_string(dpLineNo));
                if (d.normalFormat == HdNormalFormat::None)
                {
                    if (d.fileNormalXxh3 != 0u || cols[13] != "-")
                        return fail("normal none requires zero hash and '-' path at line " + std::to_string(dpLineNo));
                    d.relPathNormal = "-";
                }
                else
                {
                    if (!isSafeRelativePackPath(cols[13], &pathErr))
                        return fail("unsafe rel_path_normal at line " + std::to_string(dpLineNo) + ": " + pathErr);
                    d.relPathNormal.assign(cols[13].begin(), cols[13].end());
                }

                if (opts.verifyFiles)
                {
                    if (!verifyDepthAsset(d.relPathDepth, d.fileDepthXxh3, dpW64, dpH64, depthKind, dpLineNo, err))
                        return fail(err);
                    if (d.normalFormat != HdNormalFormat::None &&
                        !verifyDepthAsset(d.relPathNormal, d.fileNormalXxh3, dpW64, dpH64, normalKind, dpLineNo, err))
                        return fail(err);
                }

                d.origW = static_cast<uint16_t>(origW);
                d.origH = static_cast<uint16_t>(origH);
                d.wideW = static_cast<uint16_t>(wideW);
                d.scale = static_cast<uint16_t>(scale);
                d.anchorX = static_cast<uint16_t>(anchorX);
                depthByKey.emplace(d.key, depthEntries.size());
                depthEntries.push_back(std::move(d));
            }
            if (dpTooLong)
                return fail("depth index line exceeds max length at line " + std::to_string(dpLineNo + 1u));
        }

        std::unordered_map<uint64_t, std::vector<HdLightEntry>> lightsByKey;
        size_t lightsTotalCount = 0u;
        if (!manifest.lightsIndexPath.empty())
        {
            fs::path ltFullPath;
            if (!resolveNoSymlinkPath(packDir, manifest.lightsIndexPath, ltFullPath, &err))
                return fail("lights_index path error: " + err);
            std::vector<uint8_t> ltBytes;
            if (!readFileBounded(ltFullPath, kHdPackMaxIndexBytes, ltBytes, &err))
                return fail("lights index error: " + err);
            if (ltBytes.empty())
                return fail("lights index is empty");

            const char *ltCur = reinterpret_cast<const char *>(ltBytes.data());
            const char *const ltEnd = ltCur + ltBytes.size();
            std::string_view ltLine;
            bool ltTooLong = false;
            if (!nextTsvLine(ltCur, ltEnd, kMaxTsvLineBytes, ltLine, ltTooLong))
                return fail(ltTooLong ? "lights index header exceeds max length" : "lights index is empty");
            if (ltLine != kExpectedLightsTsvHeader)
                return fail("lights index header mismatch");

            size_t ltLineNo = 1u;
            while (nextTsvLine(ltCur, ltEnd, kMaxTsvLineBytes, ltLine, ltTooLong))
            {
                ++ltLineNo;
                if (ltLine.empty())
                    continue;
                if (entries.size() + wsEntries.size() + depthEntries.size() + lightsTotalCount >= kHdPackMaxEntries)
                    return fail("entry count exceeds MAX_ENTRIES (2097152)");

                std::string_view cols[18];
                if (!splitExactTabs(ltLine, cols))
                    return fail("expected 18 TSV columns in lights index at line " + std::to_string(ltLineNo));

                HdLightEntry lt{};
                if (!parseHex64Strict(cols[0], lt.key) || lt.key == 0u)
                    return fail("invalid lights key hex at line " + std::to_string(ltLineNo));

                uint32_t origW = 0u, origH = 0u, wideW = 0u, anchorX = 0u;
                if (!parseUintStrict(cols[1], 1u, 4096u, origW) ||
                    !parseUintStrict(cols[2], 1u, 4096u, origH) ||
                    !parseUintStrict(cols[3], origW, 4096u, wideW) ||
                    !parseUintStrict(cols[4], 0u, wideW - origW, anchorX))
                    return fail("invalid lights geometry at line " + std::to_string(ltLineNo));

                if (!parseFloatStrict(cols[5], lt.u) || lt.u < 0.0f || lt.u > 1.0f ||
                    !parseFloatStrict(cols[6], lt.v) || lt.v < 0.0f || lt.v > 1.0f ||
                    !parseFloatStrict(cols[7], lt.radius2d) || lt.radius2d < 0.005f || lt.radius2d > 1.0f ||
                    !parseFloatStrict(cols[8], lt.intensity) || lt.intensity < 0.05f || lt.intensity > 8.0f)
                    return fail("invalid lights 2D params at line " + std::to_string(ltLineNo));

                uint32_t r = 0u, g = 0u, b = 0u, flags = 0u;
                if (!parseUintStrict(cols[9], 0u, 255u, r) ||
                    !parseUintStrict(cols[10], 0u, 255u, g) ||
                    !parseUintStrict(cols[11], 0u, 255u, b))
                    return fail("invalid lights RGB at line " + std::to_string(ltLineNo));

                if (!parseFloatStrict(cols[12], lt.posX) ||
                    !parseFloatStrict(cols[13], lt.posY) ||
                    !parseFloatStrict(cols[14], lt.posZ) ||
                    !parseFloatStrict(cols[15], lt.radius3d) || lt.radius3d < 0.0f)
                    return fail("invalid lights 3D params at line " + std::to_string(ltLineNo));

                if (!isValidLightKindSlug(cols[16]))
                    return fail("invalid lights kind slug at line " + std::to_string(ltLineNo));
                if (!parseUintStrict(cols[17], 0u, 0xFFFFFFFFu, flags))
                    return fail("invalid lights flags at line " + std::to_string(ltLineNo));

                lt.origW = static_cast<uint16_t>(origW);
                lt.origH = static_cast<uint16_t>(origH);
                lt.wideW = static_cast<uint16_t>(wideW);
                lt.anchorX = static_cast<uint16_t>(anchorX);
                lt.r = static_cast<uint8_t>(r);
                lt.g = static_cast<uint8_t>(g);
                lt.b = static_cast<uint8_t>(b);
                lt.flags = flags;
                lt.kind.assign(cols[16].begin(), cols[16].end());

                auto &bucket = lightsByKey[lt.key];
                if (bucket.size() < kHdPackMaxLightsPerScene)
                {
                    bucket.push_back(std::move(lt));
                    ++lightsTotalCount;
                }
            }
            if (ltTooLong)
                return fail("lights index line exceeds max length at line " + std::to_string(ltLineNo + 1u));
        }

        m_packDir = packDir;
        m_manifest = std::move(manifest);
        m_entries = std::move(entries);
        m_byKey = std::move(byKey);
        m_widescreenEntries = std::move(wsEntries);
        m_widescreenByKey = std::move(wsByKey);
        m_depthEntries = std::move(depthEntries);
        m_depthByKey = std::move(depthByKey);
        m_lightsByKey = std::move(lightsByKey);
        m_lightsTotalCount = lightsTotalCount;

        res.ok = true;
        res.entryCount = m_entries.size() + m_widescreenEntries.size() + m_depthEntries.size();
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
                                   err,
                                   true);
    }

    bool HdTexturePack::decodeEntryWithVariant(const HdTextureEntry &entry,
                                               std::string_view variant,
                                               HdDecodedImage &out,
                                               std::string *err) const
    {
        if (!variant.empty() && !m_packDir.empty())
        {
            bool safeVariant = true;
            for (char ch : variant)
            {
                const bool okChar = (ch >= 'a' && ch <= 'z') || (ch >= '0' && ch <= '9') || ch == '_' || ch == '-';
                if (!okChar)
                {
                    safeVariant = false;
                    break;
                }
            }
            if (safeVariant)
            {
                std::string varRel = "variants/";
                varRel.append(variant.data(), variant.size());
                varRel.push_back('/');
                varRel.append(entry.relPath);
                fs::path fullPath;
                std::error_code ec;
                if (resolveNoSymlinkPath(m_packDir, varRel, fullPath, nullptr) && fs::is_regular_file(fullPath, ec) && !ec)
                {
                    if (decodePackImageFile(m_packDir,
                                            varRel,
                                            entry.format,
                                            entry.alphaMode,
                                            0u,
                                            static_cast<uint32_t>(entry.origW) * entry.scale,
                                            static_cast<uint32_t>(entry.origH) * entry.scale,
                                            out,
                                            nullptr,
                                            false))
                    {
                        return true;
                    }
                }
            }
        }
        return decodeEntry(entry, out, err);
    }

    void HdTexturePack::collectVariantKeys(std::unordered_set<uint64_t> &outKeys) const
    {
        outKeys.clear();
        if (m_packDir.empty() || m_entries.empty())
            return;
        const fs::path variantsRoot = m_packDir / "variants";
        std::error_code rootEc;
        if (!fs::is_directory(variantsRoot, rootEc) || rootEc)
            return;
        if (!isSafePathComponent(variantsRoot, true, nullptr))
            return;

        std::unordered_set<std::string> relsLower;
        std::error_code dirIterEc;
        fs::directory_iterator dirIt(variantsRoot, fs::directory_options::skip_permission_denied, dirIterEc);
        for (const fs::directory_iterator dirEnd; !dirIterEc && dirIt != dirEnd; dirIt.increment(dirIterEc))
        {
            const fs::directory_entry &varEntry = *dirIt;
            std::error_code dirEc;
            if (varEntry.is_symlink(dirEc) || dirEc)
                continue;
            if (!isSafePathComponent(varEntry.path(), true, nullptr))
                continue;
            std::error_code isDirEc;
            if (!varEntry.is_directory(isDirEc) || isDirEc)
                continue;

            const fs::path varBase = varEntry.path();
            std::error_code recIterEc;
            fs::recursive_directory_iterator recIt(varBase, fs::directory_options::skip_permission_denied, recIterEc);
            for (const fs::recursive_directory_iterator recEnd; !recIterEc && recIt != recEnd; recIt.increment(recIterEc))
            {
                const fs::directory_entry &entry = *recIt;
                std::error_code symEc;
                if (entry.is_symlink(symEc) || symEc || !isSafePathComponent(entry.path(), true, nullptr))
                {
                    recIt.disable_recursion_pending();
                    continue;
                }
                std::error_code fileEc;
                if (!entry.is_regular_file(fileEc) || fileEc)
                    continue;
                std::error_code relEc;
                const fs::path rel = fs::relative(entry.path(), varBase, relEc);
                if (relEc || rel.empty())
                    continue;
                relsLower.insert(asciiLower(rel.generic_string()));
            }
        }
        if (relsLower.empty())
            return;
        for (const HdTextureEntry &e : m_entries)
        {
            if (relsLower.find(asciiLower(e.relPath)) != relsLower.end())
                outKeys.insert(e.key);
        }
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

    bool HdTexturePack::decodeDepthEntry(const HdDepthEntry &entry, HdDecodedDepth &out, std::string *err) const
    {
        out = {};
        if (m_packDir.empty())
            return setErr(err, "pack is not loaded");

        const uint32_t expectedW = static_cast<uint32_t>(entry.wideW) * entry.scale;
        const uint32_t expectedH = static_cast<uint32_t>(entry.origH) * entry.scale;

        fs::path depthPath;
        if (!resolveNoSymlinkPath(m_packDir, entry.relPathDepth, depthPath, err))
            return false;
        std::vector<uint8_t> depthFile;
        if (!readFileBounded(depthPath, kHdPackMaxFileBytes, depthFile, err))
            return false;
        if (xxh3_64(depthFile.data(), depthFile.size()) != entry.fileDepthXxh3)
            return setErr(err, "depth file_xxh3 mismatch on decode");

        if (entry.depthFormat == HdDepthFormat::Png16)
        {
            uint32_t hdrW = 0u, hdrH = 0u;
            uint8_t bitDepth = 0u, colorType = 0u;
            if (!inspectPngHeader(depthFile.data(), depthFile.size(), hdrW, hdrH, err, &bitDepth, &colorType))
                return false;
            if (bitDepth != 16u || colorType != 0u)
                return setErr(err, "depth png16 must be 16-bit grayscale (8-bit rejected)");
            if (hdrW != expectedW || hdrH != expectedH)
                return setErr(err, "depth PNG16 dimensions mismatch manifest");
            if (depthFile.size() > static_cast<size_t>(std::numeric_limits<int>::max()))
                return setErr(err, "depth PNG16 exceeds stbi size limit");
            int w = 0, h = 0, comp = 0;
            stbi_us *pixels = stbi_load_16_from_memory(
                depthFile.data(), static_cast<int>(depthFile.size()), &w, &h, &comp, 1);
            if (!pixels)
                return setErr(err, "stbi_load_16_from_memory failed");
            if (w <= 0 || h <= 0 || static_cast<uint32_t>(w) != expectedW || static_cast<uint32_t>(h) != expectedH)
            {
                stbi_image_free(pixels);
                return setErr(err, "decoded PNG16 dimensions mismatch manifest");
            }
            const size_t byteCount = static_cast<size_t>(expectedW) * expectedH * sizeof(uint16_t);
            out.depthData.resize(byteCount);
            std::memcpy(out.depthData.data(), pixels, byteCount);
            stbi_image_free(pixels);
        }
        else
        {
            const bool isR16f = (entry.depthFormat == HdDepthFormat::DdsR16f);
            DdsBc7Header ddsHdr{};
            if (!parseDdsDx10HeaderPrefix(depthFile.data(), depthFile.size(), depthFile.size(),
                                          isR16f ? kDxgiFormatR16Float : kDxgiFormatBc4Unorm,
                                          isR16f ? 2u : 8u, !isR16f,
                                          isR16f ? "R16_FLOAT (54)" : "BC4_UNORM (80)", ddsHdr, err))
                return false;
            if (ddsHdr.width != expectedW || ddsHdr.height != expectedH || ddsHdr.mips.empty())
                return setErr(err, "decoded depth DDS dimensions mismatch manifest");
            const DdsMipSlice &mip0 = ddsHdr.mips[0];
            out.depthData.assign(depthFile.begin() + static_cast<std::ptrdiff_t>(mip0.offset),
                                 depthFile.begin() + static_cast<std::ptrdiff_t>(mip0.offset + mip0.size));
        }

        if (entry.normalFormat != HdNormalFormat::None)
        {
            fs::path normPath;
            if (!resolveNoSymlinkPath(m_packDir, entry.relPathNormal, normPath, err))
                return false;
            std::vector<uint8_t> normFile;
            if (!readFileBounded(normPath, kHdPackMaxFileBytes, normFile, err))
                return false;
            if (xxh3_64(normFile.data(), normFile.size()) != entry.fileNormalXxh3)
                return setErr(err, "normal file_xxh3 mismatch on decode");

            if (entry.normalFormat == HdNormalFormat::Png)
            {
                uint32_t hdrW = 0u, hdrH = 0u;
                if (!inspectPngHeader(normFile.data(), normFile.size(), hdrW, hdrH, err))
                    return false;
                if (hdrW != expectedW || hdrH != expectedH)
                    return setErr(err, "normal PNG dimensions mismatch manifest");
                int w = 0, h = 0, comp = 0;
                stbi_uc *pixels = stbi_load_from_memory(
                    normFile.data(), static_cast<int>(normFile.size()), &w, &h, &comp, 4);
                if (!pixels)
                    return setErr(err, "stbi_load_from_memory failed for normal map");
                if (w <= 0 || h <= 0 || static_cast<uint32_t>(w) != expectedW || static_cast<uint32_t>(h) != expectedH)
                {
                    stbi_image_free(pixels);
                    return setErr(err, "decoded normal PNG dimensions mismatch manifest");
                }
                const size_t byteCount = static_cast<size_t>(expectedW) * expectedH * 4u;
                out.normalData.resize(byteCount);
                std::memcpy(out.normalData.data(), pixels, byteCount);
                stbi_image_free(pixels);
            }
            else
            {
                DdsBc7Header ddsHdr{};
                if (!parseDdsDx10HeaderPrefix(normFile.data(), normFile.size(), normFile.size(),
                                              kDxgiFormatBc5Unorm, 16u, true, "BC5_UNORM (83)", ddsHdr, err))
                    return false;
                if (ddsHdr.width != expectedW || ddsHdr.height != expectedH || ddsHdr.mips.empty())
                    return setErr(err, "decoded normal DDS dimensions mismatch manifest");
                const DdsMipSlice &mip0 = ddsHdr.mips[0];
                out.normalData.assign(normFile.begin() + static_cast<std::ptrdiff_t>(mip0.offset),
                                      normFile.begin() + static_cast<std::ptrdiff_t>(mip0.offset + mip0.size));
            }
        }

        out.depthFormat = entry.depthFormat;
        out.normalFormat = entry.normalFormat;
        out.width = expectedW;
        out.height = expectedH;
        out.origW = entry.origW;
        out.origH = entry.origH;
        out.wideW = entry.wideW;
        out.anchorX = entry.anchorX;
        out.depthScale = entry.depthScale;
        out.depthBias = entry.depthBias;
        return true;
    }
} // namespace ps2gs
