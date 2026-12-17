#define RQA_DUMP_IMPLEMENTATION
#include "runtime/rqa_dump.h"
#include "runtime/ps2_qa_dump.h"
#include "runtime/ps2_audio_mix.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__linux__)
#include <unistd.h>
#endif

namespace ps2qa
{
    namespace
    {
        constexpr uint32_t kAudioSampleRate = 48000u;

        struct Session
        {
            std::mutex mutex;
            State state = State::Off;
            bool enabled = false;
            bool headless = false;
            bool sceneStatic = false;
            std::string statePath;
            std::string dumpDir;
            std::string binaryPath;
            std::string projectId;
            std::string sceneId;
            std::string backend = "vulkan";
            std::string lastError;

            uint32_t warmupTotal = 0u;
            uint32_t warmupRemaining = 0u;
            uint32_t targetFrames = 2u;
            uint32_t capturedFrames = 0u;
            uint32_t targetAudioMs = 0u;
            size_t targetAudioFrames = 0u;

            uint64_t validationErrors = 0u;
            uint64_t nanVertexRejections = 0u;
            uint64_t audioUnderrunsStart = 0u;
            bool underrunsArmed = false;

            std::vector<std::string> frameGraphOrder;
            std::map<uint32_t, std::map<std::string, std::string>> frameBuffers;
            std::vector<float> audioInterleaved;
        };

        std::atomic<bool> g_enabled{false};
        std::atomic<bool> g_headless{false};
        std::atomic<bool> g_captureAudio{false};
        std::atomic<bool> g_readyToFinalize{false};
        std::atomic<bool> g_done{false};
        std::atomic<bool> g_failed{false};

        Session &sess()
        {
            static Session s;
            return s;
        }

        std::string u8ToString(const std::u8string &u8)
        {
            return std::string(reinterpret_cast<const char *>(u8.data()), u8.size());
        }

        std::string pathToUtf8(const std::filesystem::path &p)
        {
            return u8ToString(p.u8string());
        }

        std::string resolveSelfBinaryPathUtf8(const char *argv0)
        {
            std::error_code ec;
#if defined(_WIN32)
            std::wstring buf(512u, L'\0');
            for (;;)
            {
                const DWORD n = GetModuleFileNameW(nullptr, buf.data(), static_cast<DWORD>(buf.size()));
                if (n == 0u)
                {
                    buf.clear();
                    break;
                }
                if (n < buf.size() - 1u)
                {
                    buf.resize(n);
                    break;
                }
                buf.resize(buf.size() * 2u);
            }
            if (!buf.empty())
            {
                std::filesystem::path p(buf);
                std::filesystem::path canon = std::filesystem::weakly_canonical(p, ec);
                return pathToUtf8(ec ? p : canon);
            }
#elif defined(__linux__)
            std::string buf(512u, '\0');
            for (;;)
            {
                const ssize_t n = readlink("/proc/self/exe", buf.data(), buf.size() - 1u);
                if (n <= 0)
                {
                    buf.clear();
                    break;
                }
                if (static_cast<size_t>(n) < buf.size() - 1u)
                {
                    buf.resize(static_cast<size_t>(n));
                    break;
                }
                buf.resize(buf.size() * 2u);
            }
            if (!buf.empty())
            {
                std::filesystem::path p(buf);
                std::filesystem::path canon = std::filesystem::weakly_canonical(p, ec);
                return pathToUtf8(ec ? p : canon);
            }
#endif
            if (argv0 && *argv0)
            {
                std::filesystem::path p(argv0);
                std::filesystem::path canon = std::filesystem::weakly_canonical(p, ec);
                return pathToUtf8(ec ? p : canon);
            }
            return {};
        }

        const char *semanticCanonicalName(uint16_t semantic)
        {
            switch (semantic)
            {
            case RQA_SEM_SCENE_RAW:    return "scene_raw";
            case RQA_SEM_DEPTH:        return "depth";
            case RQA_SEM_FOG_TRANS:    return "fog_trans";
            case RQA_SEM_AO_RAW:       return "ao_raw";
            case RQA_SEM_SCENE_POSTFX: return "scene_postfx";
            case RQA_SEM_UI_PLANE:     return "ui_plane";
            case RQA_SEM_FINAL:        return "final";
            case RQA_SEM_NATIVE_1X:    return "native_1x";
            default:                   return nullptr;
            }
        }

        std::string jsonEscape(std::string_view s)
        {
            std::string out;
            out.reserve(s.size() + 8u);
            for (unsigned char c : s)
            {
                switch (c)
                {
                case '"':  out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\b': out += "\\b";  break;
                case '\f': out += "\\f";  break;
                case '\n': out += "\\n";  break;
                case '\r': out += "\\r";  break;
                case '\t': out += "\\t";  break;
                default:
                    if (c < 0x20u)
                    {
                        char hex[7];
                        std::snprintf(hex, sizeof(hex), "\\u%04x", static_cast<unsigned int>(c));
                        out += hex;
                    }
                    else
                    {
                        out.push_back(static_cast<char>(c));
                    }
                    break;
                }
            }
            return out;
        }

        void failLocked(Session &s, std::string reason)
        {
            g_captureAudio.store(false, std::memory_order_release);
            g_readyToFinalize.store(false, std::memory_order_release);
            if (s.state == State::Done || s.state == State::Error)
                return;
            s.state = State::Error;
            s.lastError = reason.empty() ? std::string("QA dump capture failed") : std::move(reason);
            g_failed.store(true, std::memory_order_release);
        }

        void updateCompletionLocked(Session &s)
        {
            if (s.state != State::Capture)
                return;
            const size_t audioFrames = s.audioInterleaved.size() / 2u;
            const bool videoDone = (s.capturedFrames >= s.targetFrames);
            const bool audioDone = (s.targetAudioFrames == 0u) || (audioFrames >= s.targetAudioFrames);
            if (audioDone)
                g_captureAudio.store(false, std::memory_order_release);
            if (videoDone && audioDone)
                g_readyToFinalize.store(true, std::memory_order_release);
        }

        void enterCaptureLocked(Session &s)
        {
            s.state = State::Capture;
            s.capturedFrames = 0u;
            s.audioInterleaved.clear();
            if (s.targetAudioFrames > 0u)
                s.audioInterleaved.reserve(s.targetAudioFrames * 2u);
            s.audioUnderrunsStart = ps2x::audio::OutputMixer::totalUnderruns();
            s.underrunsArmed = true;
            g_captureAudio.store(s.targetAudioFrames > 0u, std::memory_order_release);
            updateCompletionLocked(s);
        }

        void audioTapCallback(const float *interleavedStereo, size_t frames, void *)
        {
            if (!interleavedStereo || frames == 0u || !g_captureAudio.load(std::memory_order_acquire))
                return;
            Session &s = sess();
            std::lock_guard<std::mutex> lock(s.mutex);
            if (s.state != State::Capture || s.targetAudioFrames == 0u)
                return;
            const size_t have = s.audioInterleaved.size() / 2u;
            if (have >= s.targetAudioFrames)
            {
                g_captureAudio.store(false, std::memory_order_release);
                updateCompletionLocked(s);
                return;
            }
            const size_t take = std::min(frames, s.targetAudioFrames - have);
            s.audioInterleaved.insert(s.audioInterleaved.end(), interleavedStereo, interleavedStereo + take * 2u);
            updateCompletionLocked(s);
        }

        bool matchesOptWithValue(std::string_view arg, std::string_view opt, bool &hasInlineValue)
        {
            if (arg == opt)
            {
                hasInlineValue = false;
                return true;
            }
            if (arg.size() > opt.size() && arg.substr(0, opt.size()) == opt && arg[opt.size()] == '=')
            {
                hasInlineValue = true;
                return true;
            }
            return false;
        }
    } // namespace

    const char *findPositionalGuestElfArg(int argc, const char *const *argv)
    {
        if (argc <= 1 || argv == nullptr)
            return nullptr;
        static constexpr std::string_view kValueOpts[] = {
            "--state",
            "--qa-dump",
            "--qa-warmup",
            "--qa-frames",
            "--qa-audio-ms",
        };
        for (int i = 1; i < argc; ++i)
        {
            if (!argv[i] || argv[i][0] == '\0')
                continue;
            const std::string_view arg(argv[i]);
            if (arg == "--hidden-window" || arg == "--qa-headless")
                continue;

            bool matchedOpt = false;
            for (std::string_view opt : kValueOpts)
            {
                bool inlineVal = false;
                if (matchesOptWithValue(arg, opt, inlineVal))
                {
                    if (!inlineVal && i + 1 < argc)
                        ++i; // skip separate option value
                    matchedOpt = true;
                    break;
                }
            }
            if (matchedOpt)
                continue;
            return argv[i];
        }
        return nullptr;
    }

    void reset()
    {
        ps2x::audio::OutputMixer::setPreclampTap(nullptr, nullptr);
        g_captureAudio.store(false, std::memory_order_release);
        g_enabled.store(false, std::memory_order_release);
        g_headless.store(false, std::memory_order_release);
        g_readyToFinalize.store(false, std::memory_order_release);
        g_done.store(false, std::memory_order_release);
        g_failed.store(false, std::memory_order_release);

        Session &s = sess();
        std::lock_guard<std::mutex> lock(s.mutex);
        s.state = State::Off;
        s.enabled = false;
        s.headless = false;
        s.sceneStatic = false;
        s.statePath.clear();
        s.dumpDir.clear();
        s.binaryPath.clear();
        s.projectId.clear();
        s.sceneId.clear();
        s.backend = "vulkan";
        s.lastError.clear();
        s.warmupTotal = 0u;
        s.warmupRemaining = 0u;
        s.targetFrames = 2u;
        s.capturedFrames = 0u;
        s.targetAudioMs = 0u;
        s.targetAudioFrames = 0u;
        s.validationErrors = 0u;
        s.nanVertexRejections = 0u;
        s.audioUnderrunsStart = 0u;
        s.underrunsArmed = false;
        s.frameGraphOrder.clear();
        s.frameBuffers.clear();
        s.audioInterleaved.clear();
    }

    bool initFromCli(int argc, const char *const *argv, std::string *outError)
    {
        reset();

        RqaCliOptions opts{};
        const RqaResult rc = rqa_parse_cli_options(argc, argv, &opts);
        if (rc != RQA_OK)
        {
            const std::string err = "failed to parse --state / --qa-* CLI options";
            if (outError)
                *outError = err;
            return false;
        }
        if (opts.qa_frames == 0u)
        {
            const std::string err = "--qa-frames must be >= 1";
            if (outError)
                *outError = err;
            return false;
        }

        Session &s = sess();
        {
            std::lock_guard<std::mutex> lock(s.mutex);
            s.headless = opts.qa_headless;
            g_headless.store(opts.qa_headless, std::memory_order_release);

            if (opts.state_path && *opts.state_path)
                s.statePath = opts.state_path;

            if (!opts.enabled)
            {
                s.enabled = false;
                s.state = State::Off;
                return true;
            }

            s.enabled = true;
            s.dumpDir = opts.qa_dump_dir ? opts.qa_dump_dir : "";
            s.warmupTotal = opts.qa_warmup;
            s.warmupRemaining = opts.qa_warmup;
            s.targetFrames = opts.qa_frames;
            s.targetAudioMs = opts.qa_audio_ms;
            s.targetAudioFrames = (opts.qa_audio_ms > 0u)
                                      ? static_cast<size_t>(std::ceil(static_cast<double>(opts.qa_audio_ms) * 48.0))
                                      : 0u;

            if (const char *st = std::getenv("PS2X_QA_SCENE_STATIC"); st && *st && std::strcmp(st, "0") != 0)
                s.sceneStatic = true;

            std::error_code ec;
            const std::filesystem::path root(s.dumpDir);
            std::filesystem::create_directories(root / "frames", ec);
            if (!ec)
                std::filesystem::create_directories(root / "audio", ec);
            if (ec)
            {
                s.lastError = "failed to create --qa-dump directories: " + ec.message();
                s.state = State::Error;
                g_failed.store(true, std::memory_order_release);
                if (outError)
                    *outError = s.lastError;
                return false;
            }

            s.binaryPath = resolveSelfBinaryPathUtf8((argc > 0 && argv) ? argv[0] : nullptr);
            if (!s.binaryPath.empty())
            {
                const std::filesystem::path bp = std::filesystem::path(std::u8string(
                    reinterpret_cast<const char8_t *>(s.binaryPath.data()), s.binaryPath.size()));
                s.projectId = pathToUtf8(bp.stem());
            }
            if (s.projectId.empty())
                s.projectId = "PS2Recomp";

            if (!s.statePath.empty())
                s.sceneId = pathToUtf8(std::filesystem::path(s.statePath).stem());
            if (s.sceneId.empty())
                s.sceneId = "boot";

            if (!s.statePath.empty())
                s.state = State::WaitState;
            else if (s.warmupTotal > 0u)
                s.state = State::Warmup;
            else
                enterCaptureLocked(s);

            g_enabled.store(true, std::memory_order_release);
        }

        if (opts.qa_audio_ms > 0u)
            ps2x::audio::OutputMixer::setPreclampTap(&audioTapCallback, nullptr);

        return true;
    }

    bool isEnabled() { return g_enabled.load(std::memory_order_acquire); }
    bool isHeadlessRequested() { return g_headless.load(std::memory_order_acquire); }
    bool isReadyToFinalize() { return g_readyToFinalize.load(std::memory_order_acquire); }
    bool isDone() { return g_done.load(std::memory_order_acquire); }
    bool hasFailed() { return g_failed.load(std::memory_order_acquire); }

    State state()
    {
        Session &s = sess();
        std::lock_guard<std::mutex> lock(s.mutex);
        return s.state;
    }

    std::string statePath()
    {
        Session &s = sess();
        std::lock_guard<std::mutex> lock(s.mutex);
        return s.statePath;
    }

    std::string dumpDir()
    {
        Session &s = sess();
        std::lock_guard<std::mutex> lock(s.mutex);
        return s.dumpDir;
    }

    std::string lastError()
    {
        Session &s = sess();
        std::lock_guard<std::mutex> lock(s.mutex);
        return s.lastError;
    }

    void setProjectId(std::string projectId)
    {
        if (projectId.empty())
            return;
        Session &s = sess();
        std::lock_guard<std::mutex> lock(s.mutex);
        s.projectId = std::move(projectId);
    }

    void setBackend(std::string backend)
    {
        if (backend.empty())
            return;
        Session &s = sess();
        std::lock_guard<std::mutex> lock(s.mutex);
        s.backend = std::move(backend);
    }

    void setSceneStatic(bool isStatic)
    {
        Session &s = sess();
        std::lock_guard<std::mutex> lock(s.mutex);
        s.sceneStatic = isStatic;
    }

    void setFrameGraphOrder(std::vector<std::string> order)
    {
        Session &s = sess();
        std::lock_guard<std::mutex> lock(s.mutex);
        s.frameGraphOrder = std::move(order);
    }

    void recordValidationError(uint64_t delta)
    {
        if (!g_enabled.load(std::memory_order_acquire))
            return;
        Session &s = sess();
        std::lock_guard<std::mutex> lock(s.mutex);
        s.validationErrors += delta;
    }

    void recordNanVertexRejection(uint64_t delta)
    {
        if (!g_enabled.load(std::memory_order_acquire))
            return;
        Session &s = sess();
        std::lock_guard<std::mutex> lock(s.mutex);
        s.nanVertexRejections += delta;
    }

    void onStateLoaded()
    {
        if (!g_enabled.load(std::memory_order_acquire))
            return;
        Session &s = sess();
        std::lock_guard<std::mutex> lock(s.mutex);
        if (s.state != State::WaitState)
            return;
        if (s.warmupRemaining > 0u)
            s.state = State::Warmup;
        else
            enterCaptureLocked(s);
    }

    void onStateFailed(const char *reason)
    {
        const std::string msg = (reason && *reason) ? std::string("failed to load --state: ") + reason
                                                    : std::string("failed to load --state");
        fail(msg.c_str());
    }

    void fail(const char *reason)
    {
        if (!g_enabled.load(std::memory_order_acquire))
            return;
        g_captureAudio.store(false, std::memory_order_release);
        ps2x::audio::OutputMixer::setPreclampTap(nullptr, nullptr);
        Session &s = sess();
        std::lock_guard<std::mutex> lock(s.mutex);
        failLocked(s, (reason && *reason) ? std::string(reason) : std::string("QA dump capture failed"));
    }

    bool wantsVideoFrame(uint32_t &outFrameIdx)
    {
        if (!g_enabled.load(std::memory_order_acquire))
            return false;
        Session &s = sess();
        std::lock_guard<std::mutex> lock(s.mutex);
        if (s.state == State::Capture && s.capturedFrames < s.targetFrames)
        {
            outFrameIdx = s.capturedFrames;
            return true;
        }
        return false;
    }

    bool writeBuffer(uint32_t frameIdx,
                     uint16_t semantic,
                     uint16_t pixelFormat,
                     uint32_t width,
                     uint32_t height,
                     uint32_t rowPitchBytes,
                     float scaleFactor,
                     float depthNear,
                     float depthFar,
                     uint32_t flags,
                     const void *payload,
                     size_t payloadSize)
    {
        if (!g_enabled.load(std::memory_order_acquire))
            return false;
        const char *semName = semanticCanonicalName(semantic);
        if (!semName)
        {
            fail("invalid QA buffer semantic");
            return false;
        }

        RqaBufHeader hdr{};
        if (rqa_init_header(&hdr, width, height, rowPitchBytes, pixelFormat, semantic,
                            frameIdx, scaleFactor, depthNear, depthFar, flags) != RQA_OK)
        {
            const std::string msg = std::string("invalid QA buffer header for ") + semName;
            fail(msg.c_str());
            return false;
        }

        std::string relPath = "frames/f" + std::to_string(frameIdx) + "_" + semName + ".rqabuf";
        std::filesystem::path fullPath;
        {
            Session &s = sess();
            std::lock_guard<std::mutex> lock(s.mutex);
            if (!s.enabled || s.state == State::Error)
                return false;
            fullPath = std::filesystem::path(s.dumpDir) / relPath;
        }

        const std::string fullPathStr = fullPath.string();
        if (rqa_write_buf_file(fullPathStr.c_str(), &hdr, payload, payloadSize) != RQA_OK)
        {
            const std::string msg = "failed to write buffer file: " + relPath;
            fail(msg.c_str());
            return false;
        }

        Session &s = sess();
        std::lock_guard<std::mutex> lock(s.mutex);
        s.frameBuffers[frameIdx][semName] = std::move(relPath);
        return true;
    }

    void onFramePresented(bool videoCaptured)
    {
        if (!g_enabled.load(std::memory_order_acquire))
            return;
        Session &s = sess();
        std::lock_guard<std::mutex> lock(s.mutex);
        if (s.state == State::Warmup)
        {
            if (s.warmupRemaining > 0u)
                --s.warmupRemaining;
            if (s.warmupRemaining == 0u)
                enterCaptureLocked(s);
            return;
        }
        if (s.state == State::Capture)
        {
            if (videoCaptured && s.capturedFrames < s.targetFrames)
                ++s.capturedFrames;
            updateCompletionLocked(s);
        }
    }

    bool finalize()
    {
        g_captureAudio.store(false, std::memory_order_release);
        ps2x::audio::OutputMixer::setPreclampTap(nullptr, nullptr);

        Session &s = sess();
        std::lock_guard<std::mutex> lock(s.mutex);
        if (!s.enabled)
            return false;
        if (s.state == State::Done)
            return true;
        if (s.state == State::Error)
            return false;

        if (s.capturedFrames < s.targetFrames)
        {
            failLocked(s, "incomplete video capture: captured " + std::to_string(s.capturedFrames) +
                              " of " + std::to_string(s.targetFrames) + " frame(s)");
            return false;
        }

        const size_t audioFrames = s.audioInterleaved.size() / 2u;
        if (s.targetAudioFrames > 0u && audioFrames < s.targetAudioFrames)
        {
            failLocked(s, "incomplete audio capture: captured " + std::to_string(audioFrames) +
                              " of " + std::to_string(s.targetAudioFrames) + " frame(s)");
            return false;
        }

        const uint64_t totalUnderrunsNow = ps2x::audio::OutputMixer::totalUnderruns();
        const uint64_t underrunDelta =
            (s.underrunsArmed && totalUnderrunsNow >= s.audioUnderrunsStart)
                ? (totalUnderrunsNow - s.audioUnderrunsStart)
                : 0u;

        const bool writeAudio = (s.targetAudioFrames > 0u) || !s.audioInterleaved.empty();
        if (writeAudio)
        {
            const std::filesystem::path wavPath = std::filesystem::path(s.dumpDir) / "audio" / "mixer_f32.wav";
            const std::string wavPathStr = wavPath.string();
            const RqaResult wrc = rqa_write_wav_f32_stereo(
                wavPathStr.c_str(),
                kAudioSampleRate,
                audioFrames > 0u ? s.audioInterleaved.data() : nullptr,
                audioFrames);
            if (wrc != RQA_OK)
            {
                s.lastError = "failed to write audio/mixer_f32.wav";
                s.state = State::Error;
                g_failed.store(true, std::memory_order_release);
                return false;
            }
        }

        std::ostringstream js;
        js << "{\n";
        js << "  \"schema_version\": 1,\n";
        js << "  \"project_id\": \"" << jsonEscape(s.projectId) << "\",\n";
        if (!s.binaryPath.empty())
            js << "  \"binary_path\": \"" << jsonEscape(s.binaryPath) << "\",\n";
        js << "  \"scene_id\": \"" << jsonEscape(s.sceneId) << "\",\n";
        js << "  \"scene_static\": " << (s.sceneStatic ? "true" : "false") << ",\n";
        js << "  \"backend\": \"" << jsonEscape(s.backend) << "\",\n";

        js << "  \"frame_graph_order\": [";
        for (size_t i = 0; i < s.frameGraphOrder.size(); ++i)
        {
            if (i > 0u)
                js << ", ";
            js << "\"" << jsonEscape(s.frameGraphOrder[i]) << "\"";
        }
        js << "],\n";

        js << "  \"telemetry\": {\n";
        js << "    \"validation_errors\": " << s.validationErrors << ",\n";
        js << "    \"nan_vertex_rejections\": " << s.nanVertexRejections << ",\n";
        js << "    \"audio_ring_underruns\": " << underrunDelta << "\n";
        js << "  },\n";

        js << "  \"frames\": [\n";
        size_t fi = 0u;
        for (const auto &[frameIdx, bufs] : s.frameBuffers)
        {
            js << "    {\n";
            js << "      \"frame_index\": " << frameIdx << ",\n";
            js << "      \"buffers\": {\n";
            size_t bi = 0u;
            for (const auto &[semName, relPath] : bufs)
            {
                js << "        \"" << jsonEscape(semName) << "\": \"" << jsonEscape(relPath) << "\"";
                if (++bi < bufs.size())
                    js << ",";
                js << "\n";
            }
            js << "      }\n";
            js << "    }";
            if (++fi < s.frameBuffers.size())
                js << ",";
            js << "\n";
        }
        js << "  ]";

        if (writeAudio)
        {
            js << ",\n";
            js << "  \"audio\": {\n";
            js << "    \"wav_path\": \"audio/mixer_f32.wav\"\n";
            js << "  }\n";
        }
        else
        {
            js << "\n";
        }
        js << "}\n";

        const std::filesystem::path tmpPath = std::filesystem::path(s.dumpDir) / "manifest.json.tmp";
        const std::filesystem::path finalPath = std::filesystem::path(s.dumpDir) / "manifest.json";
        {
            std::ofstream ofs(tmpPath, std::ios::binary | std::ios::trunc);
            if (!ofs.is_open())
            {
                s.lastError = "failed to open manifest.json.tmp for writing";
                s.state = State::Error;
                g_failed.store(true, std::memory_order_release);
                return false;
            }
            const std::string body = js.str();
            ofs.write(body.data(), static_cast<std::streamsize>(body.size()));
            ofs.flush();
            if (!ofs.good())
            {
                s.lastError = "failed to write manifest.json.tmp";
                s.state = State::Error;
                g_failed.store(true, std::memory_order_release);
                return false;
            }
        }

        std::error_code ec;
        std::filesystem::rename(tmpPath, finalPath, ec);
        if (ec)
        {
            std::error_code rmEc;
            std::filesystem::remove(finalPath, rmEc);
            ec.clear();
            std::filesystem::rename(tmpPath, finalPath, ec);
            if (ec)
            {
                s.lastError = "failed to atomically rename manifest.json.tmp -> manifest.json: " + ec.message();
                s.state = State::Error;
                g_failed.store(true, std::memory_order_release);
                return false;
            }
        }

        s.state = State::Done;
        g_done.store(true, std::memory_order_release);
        g_readyToFinalize.store(false, std::memory_order_release);
        return true;
    }
} // namespace ps2qa
