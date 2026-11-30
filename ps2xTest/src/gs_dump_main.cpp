// ps2x_gsdump: replays a PCSX2 GS dump through our GS and writes the frame presented at each VSync.
//   ps2x_gsdump <dump.gs> <out_dir> [cpu|vulkan|both] [--scale S] [--mode replicate|sample|hw] [--keep N,N,...]
// Writes <out_dir>/<stem>.<backend>.<NNN>.ppm (RGB, one per VSync with a frame on display) and
// <out_dir>/<stem>.<backend>.json (frames, warnings). tools/gs-dump/compare.py reads both.
// --scale S (1..8, etapa C2 oracle, Vulkan only): after the 1x replay, the dump is replayed again at render scale S
// in the same process. replicate (mode A): every SxS block of each presented frame must equal the 1x pixel and the
// final 1x eDRAM must be byte-identical; sample (mode B): the frames are S times the size, subpixel 0 of each block
// equals the 1x pixel, and the eDRAM is identical.
// Prints one "oracle ..." line (on success it ends with "frames <hash>", a hash of every scaled frame, to tell two
// builds apart beyond subpixel 0); <out_dir>/<stem>.vulkan.oracle.txt holds every failing VSync. The other files written
// are those of the 1x replay, plus the last scaled frame, <stem>.vulkan.x<S>.<mode>.ppm. S=1 replays twice at 1x
// (determinism of the Vulkan replay). --keep also writes those scaled VSyncs, <stem>.vulkan.x<S>.<mode>.<NNN>.ppm.
// Exit: 0 done, 1 bad arguments or unreadable dump, 2 Vulkan asked for and not available, 3 oracle failed.

#include "gs_dump_replay.h"

#include "runtime/gs/gs_cpu_backend.h"
#include "runtime/gs/gs_vulkan_backend.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

namespace fs = std::filesystem;

namespace
{
    std::string jsonString(const std::string &s)
    {
        std::string out = "\"";
        for (const char ch : s)
        {
            const unsigned char c = static_cast<unsigned char>(ch);
            if (c == '"' || c == '\\')
            {
                out += '\\';
                out += ch;
            }
            else if (c < 0x20u)
            {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                out += buf;
            }
            else
                out += ch;
        }
        return out + "\"";
    }

    bool writePpm(const fs::path &path, const gsdump::Frame &f)
    {
        std::ofstream out(path, std::ios::binary);
        out << "P6\n" << f.width << " " << f.height << "\n255\n";
        std::string row(static_cast<size_t>(f.width) * 3u, '\0');
        for (uint32_t y = 0; y < f.height; ++y)
        {
            const uint8_t *src = f.rgba.data() + static_cast<size_t>(y) * f.width * 4u;
            for (uint32_t x = 0; x < f.width; ++x)
                for (int c = 0; c < 3; ++c)
                    row[x * 3u + c] = static_cast<char>(src[x * 4u + c]);
            out.write(row.data(), static_cast<std::streamsize>(row.size()));
        }
        return static_cast<bool>(out);
    }

    // Returns false when the output could not be written.
    bool writeResult(const fs::path &outDir, const std::string &stem, const char *backendName, const gsdump::Result &r)
    {
        std::ofstream js(outDir / (stem + "." + backendName + ".json"));
        js << "{\n  \"backend\": " << jsonString(backendName) << ",\n  \"ok\": " << (r.ok ? "true" : "false")
           << ",\n  \"error\": " << jsonString(r.error) << ",\n  \"serial\": " << jsonString(r.serial)
           << ",\n  \"state_version\": " << r.stateVersion << ",\n  \"transfers\": " << r.transfers
           << ",\n  \"read_fifos\": " << r.readFifos << ",\n  \"warnings\": [";
        for (size_t i = 0; i < r.warnings.size(); ++i)
            js << (i ? ", " : "") << jsonString(r.warnings[i]);
        js << "],\n  \"frames\": [";
        bool ok = true;
        for (size_t i = 0; i < r.frames.size(); ++i)
        {
            const gsdump::Frame &f = r.frames[i];
            char name[32];
            std::snprintf(name, sizeof(name), ".%03zu.ppm", i);
            const std::string file = f.rgba.empty() ? std::string() : stem + "." + backendName + name;
            if (!file.empty())
                ok = writePpm(outDir / file, f) && ok;
            js << (i ? "," : "") << "\n    {\"vsync\": " << i << ", \"file\": " << jsonString(file)
               << ", \"width\": " << f.width << ", \"height\": " << f.height << ", \"display_fbp\": " << f.displayFbp
               << ", \"source_fbp\": " << f.sourceFbp << ", \"display_psm\": " << f.displayPsm
               << ", \"used_preferred\": " << (f.usedPreferred ? "true" : "false")
               << ", \"field\": " << (f.field ? "true" : "false") << "}";
        }
        js << "\n  ]\n}\n";
        return ok && static_cast<bool>(js);
    }
}

int main(int argc, char **argv)
{
    std::vector<std::string> pos;
    uint32_t scale = 0;
    GSScaleMode mode = GSScaleMode::Replicate;
    bool badArgs = false;
    std::set<size_t> keep; // scaled VSyncs written besides the last one
    for (int i = 1; i < argc; ++i)
    {
        const std::string a = argv[i];
        if (a == "--scale" && i + 1 < argc)
        {
            scale = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
            badArgs = badArgs || scale < 1u || scale > 8u;
        }
        else if (a == "--mode" && i + 1 < argc)
        {
            const std::string m = argv[++i];
            mode = gsScaleModeByName(m.c_str());
            badArgs = badArgs || (m != "sample" && m != "replicate" && m != "hw");
        }
        else if (a == "--keep" && i + 1 < argc)
        {
            for (const char *p = argv[++i]; *p && !badArgs;)
            {
                char *end = nullptr;
                keep.insert(static_cast<size_t>(std::strtoul(p, &end, 10)));
                badArgs = end == p || (*end != ',' && *end != '\0');
                p = *end == ',' ? end + 1 : end;
            }
        }
        else
            pos.push_back(a);
    }
    if (badArgs || pos.size() < 2 || pos.size() > 3)
    {
        std::cerr << "usage: ps2x_gsdump <dump.gs> <out_dir> [cpu|vulkan|both] [--scale 1..8] [--mode replicate|sample|hw] [--keep N,N,...]\n";
        return 1;
    }
    const fs::path dumpPath = fs::u8path(pos[0]);
    const fs::path outDir = fs::u8path(pos[1]);
    const std::string which = (pos.size() == 3) ? pos[2] : "both";
    if (which != "cpu" && which != "vulkan" && which != "both")
    {
        std::cerr << "backend must be cpu, vulkan or both\n";
        return 1;
    }
    if (scale != 0u && which == "cpu")
    {
        std::cerr << "--scale needs the vulkan backend (the CPU backend stays at 1x)\n";
        return 1;
    }

    std::vector<uint8_t> file;
    if (!gsdump::readFile(dumpPath, file))
    {
        std::cerr << "cannot read " << dumpPath.string() << "\n";
        return 1;
    }
    std::error_code ec;
    fs::create_directories(outDir, ec);
    const std::string stem = dumpPath.stem().string();

    int exitCode = 0;
    gsdump::Result vulkan1x;
    const auto run = [&](const char *name, std::unique_ptr<GSRasterBackend> backend)
    {
        gsdump::Result r = gsdump::replay(file, std::move(backend));
        if (!writeResult(outDir, stem, name, r))
        {
            std::cerr << "cannot write the output in " << outDir.string() << "\n";
            exitCode = 1;
        }
        std::cout << stem << " [" << name << "]: " << (r.ok ? "ok" : "ERROR " + r.error) << ", " << r.frames.size()
                  << " vsyncs, " << r.transfers << " transfers, " << r.warnings.size() << " warnings\n";
        if (!r.ok)
            exitCode = 1;
        if (scale != 0u && std::strcmp(name, "vulkan") == 0)
            vulkan1x = std::move(r);
    };

    // Etapa C2 oracle: the scaled replay against the 1x one, frame by frame as they come (no scaled frame is kept).
    const auto oracle = [&](std::unique_ptr<GSRasterBackend> backend)
    {
        const char *modeName = mode == GSScaleMode::Sample ? "sample" : mode == GSScaleMode::Hardware ? "hw" : "replicate";
        std::ofstream log(outDir / (stem + ".vulkan.oracle.txt"));
        size_t vsync = 0, badFrames = 0, detailFrames = 0;
        std::string first;
        gsdump::ReplayOptions opt;
        opt.scale = scale;
        opt.mode = mode;
        gsdump::Frame last; // the last scaled frame on display, kept for <stem>.vulkan.x<S>.<mode>.ppm
        uint64_t framesHash = 0; // every scaled frame, so two builds can be matched beyond subpixel 0
        opt.onFrame = [&](const gsdump::Frame &f)
        {
            const size_t i = vsync++;
            if (!f.rgba.empty())
                last = f;
            if (keep.count(i) && !f.rgba.empty())
            {
                char name[48];
                std::snprintf(name, sizeof(name), ".vulkan.x%u.%s.%03zu.ppm", scale, modeName, i);
                writePpm(outDir / (stem + name), f);
            }
            framesHash = framesHash * 1099511628211ull ^ gsdump::hashBytes(f.rgba);
            // hw (mode C) is not exact at 8x: only its eDRAM is checked, and the frames hash tells two builds apart.
            if (mode == GSScaleMode::Hardware)
                log << "vsync " << i << " hash " << std::hex << gsdump::hashBytes(f.rgba) << std::dec << "\n";
            if (i >= vulkan1x.frames.size() || mode == GSScaleMode::Hardware)
                return;
            const gsdump::Frame &one = vulkan1x.frames[i];
            std::string why;
            if (mode == GSScaleMode::Replicate)
                why = gsdump::compareReplicated(one, f, scale);
            else if (!one.rgba.empty() && (f.width != one.width * scale || f.height != one.height * scale))
                why = "scaled frame is " + std::to_string(f.width) + "x" + std::to_string(f.height) + ", expected " +
                      std::to_string(one.width * scale) + "x" + std::to_string(one.height * scale);
            else
            {
                // Mode B: subpixel 0 is the 1x sample point and must equal the 1x pixel.
                why = gsdump::compareReplicated(one, f, scale, true);
                if (why.empty() && !gsdump::compareReplicated(one, f, scale).empty())
                    ++detailFrames;
            }
            if (why.empty())
                return;
            ++badFrames;
            log << "vsync " << i << ": " << why << "\n";
            if (first.empty())
                first = "vsync " + std::to_string(i) + ": " + why;
        };
        const gsdump::Result r = gsdump::replay(file, std::move(backend), opt);
        if (!last.rgba.empty())
            writePpm(outDir / (stem + ".vulkan.x" + std::to_string(scale) + "." + modeName + ".ppm"), last);
        std::vector<std::string> fails;
        if (!r.ok || !vulkan1x.ok)
            fails.push_back("replay error: " + (r.ok ? vulkan1x.error : r.error));
        if (r.renderScale != scale)
            fails.push_back("backend stayed at " + std::to_string(r.renderScale) + "x (SetRenderScale ignored)");
        if (r.frames.size() != vulkan1x.frames.size())
            fails.push_back(std::to_string(r.frames.size()) + " vsyncs, 1x had " + std::to_string(vulkan1x.frames.size()));
        if (badFrames)
            fails.push_back(std::to_string(badFrames) + " frames differ, first " + first);
        // Ficha imagem-autoridade: without the 1x pass (default; PS2X_GS_PASS1X=1 keeps it) the hw eDRAM is the planes reduced to 1x, not
        // the 1x math: the difference is only reported; the frames go through tools/gs-scale/regua.py.
        const bool vramExact = mode != GSScaleMode::Hardware || scale == 1u || GSVulkanBackend::Pass1xAbove1x();
        if (const std::string v = gsdump::compareVram(vulkan1x.vram, r.vram); !v.empty())
        {
            if (vramExact)
                fails.push_back(v);
            else
            {
                log << "eDRAM x 1x (informativo): " << v << "\n";
                std::cout << "eDRAM x 1x (informativo): " << v << "\n";
            }
        }
        char hash[32];
        std::snprintf(hash, sizeof(hash), "%016llx", static_cast<unsigned long long>(gsdump::hashBytes(r.vram)));
        std::string line = "oracle vulkan x" + std::to_string(scale) + " " + modeName + ": ";
        if (fails.empty())
        {
            line += "ok, " + std::to_string(r.frames.size()) + " vsyncs, eDRAM " + hash;
            if (mode == GSScaleMode::Sample)
                line += ", " + std::to_string(detailFrames) + " with sub-pixel detail";
            std::snprintf(hash, sizeof(hash), "%016llx", static_cast<unsigned long long>(framesHash));
            line += ", frames " + std::string(hash);
        }
        else
        {
            line += "FAIL";
            for (const std::string &f : fails)
                line += "; " + f;
            exitCode = 3;
        }
        log << line << "\n";
        std::cout << line << "\n";
    };

    if (which != "vulkan")
        run("cpu", std::make_unique<GSCpuBackend>());
    if (which != "cpu")
    {
        std::string reason;
        auto vk = GSVulkanBackend::CreateIfAvailable(&reason);
        if (vk)
        {
            run("vulkan", std::move(vk));
            if (scale != 0u)
            {
                if (auto vk2 = GSVulkanBackend::CreateIfAvailable(&reason))
                    oracle(std::move(vk2));
                else
                {
                    std::cout << "oracle vulkan x" << scale << ": FAIL; second Vulkan backend: " << reason << "\n";
                    exitCode = 3;
                }
            }
        }
        else
        {
            std::cerr << "Vulkan backend not available: " << reason << "\n";
            if (exitCode == 0)
                exitCode = 2;
        }
    }
    return exitCode;
}
