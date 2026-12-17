#include "ps2_runtime.h"
#include "games_database.h"
#include "runtime/ps2_qa_dump.h"
#include "runtime/ps2_savestate.h"
#if !defined(PLATFORM_VITA) && !PS2X_HOST_RAYLIB
#include "ps2_menu.h"
#include "ps2_postprocess.h"
#include "ps2_user_config.h"
#include "runtime/gs/gs_hd_texture_manager.h"
#endif
#if defined(PS2X_ENABLE_DEBUG_UI) && !defined(PLATFORM_VITA)
#include "ps2_debug_panel.h"
#endif

#ifdef _DEBUG
#include "ps2_log.h"
#endif

#include <iostream>
#include <string>
#include <filesystem>
#include <exception>
#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>

#if defined(__ANDROID__)
#include <android/log.h>
#include <unistd.h>
#include <thread>
#include <cstdio>
#include <cstring>
#endif

namespace
{
#if defined(__ANDROID__)
    int g_logcatPipeFds[2]{-1, -1};
    std::thread g_logcatThread;

    void stopLogcatRedirect()
    {
        std::fflush(stdout);
        std::fflush(stderr);
        close(STDOUT_FILENO);
        close(STDERR_FILENO);
        if (g_logcatPipeFds[1] >= 0)
        {
            close(g_logcatPipeFds[1]);
            g_logcatPipeFds[1] = -1;
        }
        if (g_logcatThread.joinable())
        {
            g_logcatThread.join();
        }
    }

    void redirectStdioToLogcat()
    {
        if (pipe(g_logcatPipeFds) != 0)
        {
            return;
        }

        setvbuf(stdout, nullptr, _IOLBF, 0);
        setvbuf(stderr, nullptr, _IONBF, 0);
        dup2(g_logcatPipeFds[1], STDOUT_FILENO);
        dup2(g_logcatPipeFds[1], STDERR_FILENO);

        g_logcatThread = std::thread([]()
                                     {
                                         FILE *reader = fdopen(g_logcatPipeFds[0], "r");
                                         if (!reader)
                                         {
                                             return;
                                         }
                                         char line[1024];
                                         while (fgets(line, sizeof(line), reader))
                                         {
                                             size_t len = std::strlen(line);
                                             if (len > 0 && line[len - 1] == '\n')
                                             {
                                                 line[len - 1] = '\0';
                                             }
                                             __android_log_write(ANDROID_LOG_INFO, "ps2x", line);
                                         }
                                         fclose(reader);
                                         g_logcatPipeFds[0] = -1;
                                     });
        if (std::atexit(stopLogcatRedirect) != 0)
        {
            close(STDOUT_FILENO);
            close(STDERR_FILENO);
            close(g_logcatPipeFds[1]);
            g_logcatPipeFds[1] = -1;
            if (g_logcatThread.joinable())
            {
                g_logcatThread.join();
            }
        }
    }
#endif

    void setupTerminateLogger() // to help on release build crashs
    {
        std::set_terminate([]()
                           {
                               std::cerr << "[terminate] unhandled exception" << std::endl;
                               const std::exception_ptr ep = std::current_exception();
                               if (ep)
                               {
                                   try
                                   {
                                       std::rethrow_exception(ep);
                                   }
                                   catch (const std::system_error &e)
                                   {
                                       std::cerr << "[terminate] std::system_error code=" << e.code().value()
                                                 << " category=" << e.code().category().name()
                                                 << " message=" << e.what() << std::endl;
                                   }
                                   catch (const std::exception &e)
                                   {
                                       std::cerr << "[terminate] std::exception: " << e.what() << std::endl;
                                   }
                                   catch (...)
                                   {
                                       std::cerr << "[terminate] non-std exception" << std::endl;
                                   }
                               }
                               std::abort(); });
    }

    std::string normalizeGameId(const std::string &folderName)
    {
        std::string result = folderName;

        size_t underscore = result.find('_');
        if (underscore != std::string::npos)
            result[underscore] = '-';

        size_t dot = result.find('.');
        if (dot != std::string::npos)
            result.erase(dot, 1);

        std::ranges::transform(result, result.begin(), [](unsigned char character)
                               { return static_cast<char>(std::toupper(character)); });

        return result;
    }

    void setEnvVar(const char *name, const char *value)
    {
#if defined(_WIN32)
        _putenv_s(name, value);
#else
        setenv(name, value, 1);
#endif
    }

    std::filesystem::path getExecutablePath(int argc, char *argv[])
    {
        if (const char *bootArg = ps2qa::findPositionalGuestElfArg(argc, argv))
        {
            std::cout << "Using argv boot path" << std::endl;
            return std::filesystem::path(bootArg);
        }
#if defined(PS2X_DEFAULT_BOOT_ELF)
        std::cout << "Using default boot file" << std::endl;
        const std::filesystem::path configuredPath = std::filesystem::path(PS2X_DEFAULT_BOOT_ELF);
#if defined(PLATFORM_VITA)
        return configuredPath;
#endif
        if (configuredPath.is_absolute())
        {
            return configuredPath;
        }
        return (std::filesystem::current_path() / configuredPath).lexically_normal();
#else
        throw std::runtime_error("Unable to determine executable path. Pass the guest ELF as argv[1] or define PS2X_DEFAULT_BOOT_ELF.");
#endif
    }
#if !defined(PLATFORM_VITA) && !PS2X_HOST_RAYLIB
    void maybePromoteVkRovForHdPack(const std::string &normalizedId)
    {
        if (normalizedId.empty())
            return;

        auto toLower = [](std::string s) {
            std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
                return static_cast<char>(std::tolower(c));
            });
            return s;
        };
        auto isFalseVal = [&](const char *v) {
            if (!v || *v == '\0')
                return false;
            const std::string low = toLower(v);
            return low == "0" || low == "false" || low == "off" || low == "no";
        };

        const char *envBackend = std::getenv("PS2X_GS_BACKEND");
        if (envBackend && *envBackend != '\0')
            return;

        const char *envHd = std::getenv("PS2X_HD_TEXTURES");
        const bool envHdSet = (envHd && *envHd != '\0');
        if (envHdSet && isFalseVal(envHd))
            return;

        // Lazily loads ps2x_player.toml on first access.
        if (toLower(ps2cfg::getString("gs.backend", "vulkan")) != "vk_rov")
            return;

        const bool cfgHd = ps2cfg::getBool("video.hd_textures", false);
        bool wantHd = envHdSet || cfgHd;
#if defined(PS2X_AUTO_PROMOTE_HD_BACKEND)
        if (!envHdSet && !cfgHd && !ps2cfg::getBool("busin.hd_auto_applied", false))
            wantHd = true;
#endif
        if (!wantHd)
            return;

        const char *envHdPath = std::getenv("PS2X_HD_TEXTURES_PATH");
        const bool envHdPathSet = (envHdPath && *envHdPath != '\0');
        const std::string hdPath = ps2cfg::envString("PS2X_HD_TEXTURES_PATH", "video.hd_textures_path", "");
        const std::filesystem::path packDir = ps2gs::GsHdTextureManager::resolvePackDir(hdPath, normalizedId);
        std::error_code ec;
        if (packDir.empty() ||
            !std::filesystem::is_directory(packDir, ec) ||
            !std::filesystem::is_regular_file(packDir / "pack.toml", ec) ||
            !std::filesystem::is_regular_file(packDir / "textures.tsv", ec))
        {
            return;
        }

        // Temporary env overrides must not permanently mutate the player's ps2x_player.toml.
        if (envHdSet || envHdPathSet)
        {
#if defined(_WIN32)
            _putenv("PS2X_GS_BACKEND=vulkan");
#else
            setenv("PS2X_GS_BACKEND", "vulkan", 1);
#endif
            std::fprintf(stderr, "[main] promoted gs.backend from vk_rov to vulkan for HD texture pack (%s, session only)\n",
                         normalizedId.c_str());
            return;
        }

        ps2cfg::setString("gs.backend", "vulkan");
        std::fprintf(stderr, "[main] promoted gs.backend from vk_rov to vulkan for HD texture pack (%s)\n",
                     normalizedId.c_str());

        const char *envHidden = std::getenv("PS2X_HIDDEN_WINDOW");
        const bool hidden = (envHidden && *envHidden != '\0' && !isFalseVal(envHidden));
        if (!hidden)
            ps2cfg::save();
    }
#endif
}

int main(int argc, char *argv[])
{
#if defined(__ANDROID__)
    redirectStdioToLogcat();
#endif
    setupTerminateLogger();

    try
    {
        std::string qaCliErr;
        if (!ps2qa::initFromCli(argc, argv, &qaCliErr))
        {
            std::cerr << "[qa-dump] invalid CLI arguments: " << qaCliErr << std::endl;
            std::cout.flush();
            std::cerr.flush();
            return 1;
        }
        for (int i = 1; i < argc; ++i)
        {
            if (argv[i] && std::string_view(argv[i]) == "--hidden-window")
            {
                setEnvVar("PS2X_HIDDEN_WINDOW", "1");
            }
        }
        if (ps2qa::isEnabled() || ps2qa::isHeadlessRequested())
        {
            setEnvVar("PS2X_HIDDEN_WINDOW", "1");
        }
        if (ps2qa::isEnabled())
        {
            setEnvVar("PS2X_TURBO", "0");
            setEnvVar("PS2X_FRAMESKIP", "off");
            setEnvVar("PS2X_SMOOTH_MOTION", "0");
        }
        if (const std::string stPath = ps2qa::statePath(); !stPath.empty())
        {
            ps2x::savestate::setStartupLoadOverride(stPath);
        }
        std::filesystem::path pathObj = getExecutablePath(argc, argv);

        std::string filePathStr = pathObj.string();
        std::string elfName = pathObj.filename().string();
        std::string normalizedId = normalizeGameId(elfName);
#if !defined(PLATFORM_VITA) && !PS2X_HOST_RAYLIB
        maybePromoteVkRovForHdPack(normalizedId);
#endif

        std::string windowTitle = "PS2-Recomp | ";
        const char *gameName = getGameName(normalizedId);

#if !defined(PLATFORM_VITA)
        if (gameName)
        {
            windowTitle += std::string(gameName) + " | " + elfName;
        }
        else
#endif
        {
            windowTitle += elfName;
        }

        PS2Runtime runtime;
#if defined(PS2X_ENABLE_DEBUG_UI) && !defined(PLATFORM_VITA)
        // This hook is to prevent leak rlimgui deps to recompiler etc
        PS2DebugPanel debugPanel;
        runtime.setDebugUiCallbacks(
            [](PS2Runtime &rt, void *userData)
            {
                (void)rt;
                static_cast<PS2DebugPanel *>(userData)->initialize();
            },
            [](PS2Runtime &rt, void *userData)
            {
                static_cast<PS2DebugPanel *>(userData)->draw(rt);
            },
            [](PS2Runtime &rt, void *userData)
            {
                (void)rt;
                static_cast<PS2DebugPanel *>(userData)->shutdown();
            },
            &debugPanel);
#endif
#if defined(PS2X_NATIVE_MENU_MODE) && !defined(PLATFORM_VITA) && !PS2X_HOST_RAYLIB
        ps2menu::setNativeMenuMode(true);
#endif
        if (!runtime.initialize(windowTitle.c_str()))
        {
            std::cerr << "Failed to initialize PS2 runtime" << std::endl;
            return 1;
        }
#if !defined(PLATFORM_VITA) && !PS2X_HOST_RAYLIB
        if (ps2qa::isEnabled())
            ps2post::smoothMotion.store(false, std::memory_order_relaxed);
#endif

        if (!runtime.loadELF(filePathStr))
        {
            std::cerr << "Failed to load ELF file: " << filePathStr << std::endl;
            return 1;
        }

        runtime.run();

        int exitCode = 0;
        if (ps2qa::isEnabled())
        {
            bool ok = !ps2qa::hasFailed();
            if (ok && !ps2qa::isDone())
                ok = ps2qa::finalize();
            if (!ok)
            {
                std::cerr << "[qa-dump] capture failed: " << ps2qa::lastError() << std::endl;
                exitCode = 1;
            }
        }

#ifdef _DEBUG
        ps2_log::print_saved_location();
#endif
        std::cout.flush();
        std::cerr.flush();
        std::fflush(nullptr);
        std::_Exit(exitCode);
    }
    catch (const std::exception &e)
    {
        std::cerr << "[main] fatal exception: " << e.what() << std::endl;
    }
    catch (...)
    {
        std::cerr << "[main] fatal exception: unknown" << std::endl;
    }

    std::cout.flush();
    std::cerr.flush();
    std::_Exit(1);
}
