// PS2X_PROF sampling profiler (see ps2_prof.h).
#include "ps2_prof.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#include <algorithm>

namespace ps2x::prof
{
    thread_local ThreadPhase t_phase;
    std::atomic<uint64_t> g_counters[CntCount];
}

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <tlhelp32.h>
#include <dbghelp.h>
#include <psapi.h>
#pragma comment(lib, "dbghelp.lib")
#pragma comment(lib, "winmm.lib")
extern "C" __declspec(dllimport) unsigned int __stdcall timeBeginPeriod(unsigned int);

// Estudo 15 achado 7 (page faults): during the prof window, every C++ allocation of 256 KB or more records its call
// stack (a block that big comes straight from VirtualAlloc, so each one faults its pages in again).
namespace ps2x::prof
{
    struct BigAlloc
    {
        uint64_t frames[8];
        uint64_t count;
        uint64_t bytes;
    };
    constexpr int kBigAllocSlots = 64;
    BigAlloc g_bigAllocs[kBigAllocSlots];
    std::atomic<bool> g_bigAllocOn{false};
    std::atomic_flag g_bigAllocLock = ATOMIC_FLAG_INIT;

    void noteBigAlloc(size_t n)
    {
        void *fr[8] = {};
        CaptureStackBackTrace(2, 8, fr, nullptr);
        uint64_t key[8];
        for (int i = 0; i < 8; ++i)
            key[i] = reinterpret_cast<uint64_t>(fr[i]);
        while (g_bigAllocLock.test_and_set(std::memory_order_acquire))
        {
        }
        for (BigAlloc &b : g_bigAllocs)
        {
            if (b.count != 0u && std::memcmp(b.frames, key, sizeof(key)) != 0)
                continue;
            if (b.count == 0u)
                std::memcpy(b.frames, key, sizeof(key));
            ++b.count;
            b.bytes += n;
            break;
        }
        g_bigAllocLock.clear(std::memory_order_release);
    }
}

// Same as the CRT's: malloc, the new handler, bad_alloc. Only adds the trace above.
void *operator new(size_t n)
{
    if (n >= (256u << 10) && ps2x::prof::g_bigAllocOn.load(std::memory_order_relaxed))
        ps2x::prof::noteBigAlloc(n);
    for (;;)
    {
        if (void *p = std::malloc(n ? n : 1))
            return p;
        std::new_handler h = std::get_new_handler();
        if (!h)
            throw std::bad_alloc();
        h();
    }
}
void operator delete(void *p) noexcept { std::free(p); }
void operator delete(void *p, size_t) noexcept { std::free(p); }

namespace ps2x::prof
{
    namespace
    {
        std::atomic<DWORD> g_gameTid{0};
        std::atomic<ThreadPhase *> g_gamePhase{nullptr};
        std::atomic<bool> g_started{false};
        DWORD g_mainTid = 0;
        ThreadPhase *g_mainPhase = nullptr;

        const char *kPhaseNames[PhaseCount] = {"EE", "VIF", "VU1", "VU0", "GS", "GSLOCK"};

        struct Sample
        {
            uint64_t rip;
            uint32_t tick;
            uint32_t stack = UINT32_MAX; // first of kStackDepth frames in the stack pool, waits only
            uint16_t thread;
            uint8_t phase;
        };
        constexpr uint32_t kStackDepth = 16;

        // The syscall stubs a blocked thread sits in: only those samples get a stack (the thread holds no loader or
        // function-table lock there, so unwinding it while suspended cannot deadlock the sampler).
        struct WaitStubs
        {
            uint64_t addr[8] = {};
            int n = 0;
            WaitStubs()
            {
                HMODULE nt = GetModuleHandleW(L"ntdll.dll");
                for (const char *name : {"NtWaitForAlertByThreadId", "NtWaitForSingleObject", "NtWaitForMultipleObjects",
                                         "NtDelayExecution", "NtRemoveIoCompletion", "NtWaitForWorkViaWorkerFactory"})
                    if (FARPROC f = GetProcAddress(nt, name))
                        addr[n++] = uint64_t(f);
            }
            bool in(uint64_t rip) const
            {
                for (int i = 0; i < n; ++i)
                    if (rip >= addr[i] && rip < addr[i] + 32)
                        return true;
                return false;
            }
        };

        void unwind(CONTEXT ctx, uint64_t *out)
        {
            for (uint32_t d = 0; d < kStackDepth; ++d)
            {
                out[d] = ctx.Rip;
                if (!ctx.Rip)
                    break;
                DWORD64 base = 0;
                PRUNTIME_FUNCTION fe = RtlLookupFunctionEntry(ctx.Rip, &base, nullptr);
                if (!fe)
                {
                    ctx.Rip = *reinterpret_cast<DWORD64 *>(ctx.Rsp);
                    ctx.Rsp += 8;
                }
                else
                {
                    PVOID hd = nullptr;
                    DWORD64 est = 0;
                    RtlVirtualUnwind(UNW_FLAG_NHANDLER, base, ctx.Rip, fe, &ctx, &hd, &est, nullptr);
                }
            }
        }

        struct Thr
        {
            DWORD tid = 0;
            HANDLE h = nullptr;
            std::string name;
            uint64_t startAddr = 0;
            uint64_t cpu0 = 0, cpu1 = 0; // 100 ns units, kernel + user
            uint64_t kern0 = 0, kern1 = 0;
            bool alive = true;
            bool sampled = true;
            uint64_t samples = 0;
        };

        uint64_t ft(const FILETIME &f) { return (uint64_t(f.dwHighDateTime) << 32) | f.dwLowDateTime; }

        bool threadTimes(HANDLE h, uint64_t &cpu, uint64_t &kern)
        {
            FILETIME c, e, k, u;
            if (!GetThreadTimes(h, &c, &e, &k, &u))
                return false;
            kern = ft(k);
            cpu = ft(k) + ft(u);
            return true;
        }

        uint64_t envU64(const char *n, uint64_t d)
        {
            const char *v = std::getenv(n);
            return (v && *v) ? std::strtoull(v, nullptr, 10) : d;
        }

        std::string threadName(HANDLE h)
        {
            using Fn = HRESULT(WINAPI *)(HANDLE, PWSTR *);
            static Fn get = reinterpret_cast<Fn>(GetProcAddress(GetModuleHandleW(L"Kernel32.dll"), "GetThreadDescription"));
            std::string out;
            PWSTR w = nullptr;
            if (get && SUCCEEDED(get(h, &w)) && w)
            {
                for (const wchar_t *p = w; *p; ++p)
                    out.push_back(*p < 128 ? char(*p) : '?');
                LocalFree(w);
            }
            return out;
        }

        uint64_t startAddress(HANDLE h)
        {
            using Fn = LONG(NTAPI *)(HANDLE, int, PVOID, ULONG, PULONG);
            static Fn q = reinterpret_cast<Fn>(GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "NtQueryInformationThread"));
            PVOID a = nullptr;
            if (q && q(h, 9 /* ThreadQuerySetWin32StartAddress */, &a, sizeof(a), nullptr) == 0)
                return uint64_t(a);
            return 0;
        }

        void enumerate(std::vector<Thr> &thr, DWORD self)
        {
            HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
            if (snap == INVALID_HANDLE_VALUE)
                return;
            THREADENTRY32 te{};
            te.dwSize = sizeof(te);
            const DWORD pid = GetCurrentProcessId();
            for (BOOL ok = Thread32First(snap, &te); ok; ok = Thread32Next(snap, &te))
            {
                if (te.th32OwnerProcessID != pid || te.th32ThreadID == self)
                    continue;
                if (std::any_of(thr.begin(), thr.end(), [&](const Thr &t) { return t.tid == te.th32ThreadID; }))
                    continue;
                HANDLE h = OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION, FALSE, te.th32ThreadID);
                if (!h)
                    continue;
                Thr t;
                t.tid = te.th32ThreadID;
                t.h = h;
                t.name = threadName(h);
                t.startAddr = startAddress(h);
                threadTimes(h, t.cpu0, t.kern0);
                thr.push_back(std::move(t));
            }
            CloseHandle(snap);
        }

        struct Sym
        {
            std::string name;
            std::string module;
        };

        Sym resolve(HANDLE proc, uint64_t addr, uint64_t *symStart)
        {
            alignas(SYMBOL_INFO) char buf[sizeof(SYMBOL_INFO) + 512];
            auto *si = reinterpret_cast<SYMBOL_INFO *>(buf);
            si->SizeOfStruct = sizeof(SYMBOL_INFO);
            si->MaxNameLen = 511;
            DWORD64 disp = 0;
            Sym s;
            IMAGEHLP_MODULE64 mi{};
            mi.SizeOfStruct = sizeof(mi);
            if (SymGetModuleInfo64(proc, addr, &mi))
                s.module = mi.ModuleName;
            else
                s.module = "?";
            if (SymFromAddr(proc, addr, &disp, si))
            {
                s.name = si->Name;
                *symStart = si->Address;
            }
            else
            {
                char tmp[64];
                std::snprintf(tmp, sizeof(tmp), "%s+0x%llx", s.module.c_str(), (unsigned long long)(addr - mi.BaseOfImage));
                s.name = tmp;
                *symStart = addr & ~0xFFFull;
            }
            return s;
        }

        void run(std::function<uint64_t()> fields)
        {
            SetThreadDescription(GetCurrentThread(), L"ps2x-prof");
            SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL);
            timeBeginPeriod(1);
            const uint64_t delayMs = envU64("PS2X_PROF_DELAY", 2000);
            const uint64_t windowMs = envU64("PS2X_PROF_MS", 15000);
            std::string outPath = std::getenv("PS2X_PROF_OUT") ? std::getenv("PS2X_PROF_OUT") : "prof.txt";
            Sleep(DWORD(delayMs));

            const DWORD self = GetCurrentThreadId();
            std::vector<Thr> thr;
            thr.reserve(512);
            std::vector<Sample> samples;
            enumerate(thr, self);
            // Default: suspend only the game thread and the host (main) thread, so a lock holder elsewhere is not
            // frozen by the sampler; PS2X_PROF_ALL=1 samples every thread. CPU per thread comes from GetThreadTimes.
            const bool all = envU64("PS2X_PROF_ALL", 0) != 0;
            auto pick = [&](Thr &t) { t.sampled = all || t.tid == g_gameTid.load() || t.tid == g_mainTid; };
            for (Thr &t : thr)
                pick(t);
            samples.reserve(size_t(windowMs) * 2 * (thr.size() + 32));
            std::vector<uint64_t> stacks(size_t(windowMs) * 2 * 2 * kStackDepth, 0);
            uint32_t stackUsed = 0;
            const WaitStubs waits;

            LARGE_INTEGER qf, q0, q1;
            QueryPerformanceFrequency(&qf);
            QueryPerformanceCounter(&q0);
            FILETIME pc, pe, pk0, pu0, pk1, pu1;
            GetProcessTimes(GetCurrentProcess(), &pc, &pe, &pk0, &pu0);
            PROCESS_MEMORY_COUNTERS pm0{};
            GetProcessMemoryInfo(GetCurrentProcess(), &pm0, sizeof(pm0));
            const uint64_t f0 = fields();
            g_bigAllocOn.store(true);
            // PS2X_PROF_BIGALLOC_TEST=1: one known 512 KB allocation in the window proves the tracer fires.
            if (const char *t = std::getenv("PS2X_PROF_BIGALLOC_TEST"); t && *t == '1')
                delete new std::vector<char>(512u << 10);
            uint64_t c0[CntCount];
            for (int k = 0; k < CntCount; ++k)
                c0[k] = g_counters[k].load();
            const DWORD gameTid = g_gameTid.load();
            ThreadPhase *gamePhase = g_gamePhase.load();
            uint64_t ticks = 0;
            uint64_t lastEnum = GetTickCount64();
            const uint64_t endTick = lastEnum + windowMs;
            CONTEXT ctx{};
            // timeBeginPeriod is ignored for a process with a hidden window (Windows 11): a high-resolution waitable
            // timer keeps the 1 ms tick.
            HANDLE timer = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
            // PS2X_PROF=2: no sampling, only the counters and the thread times (to see what the sampler itself costs).
            const bool sampleOn = std::getenv("PS2X_PROF")[0] == '1';
            while (GetTickCount64() < endTick && samples.size() + thr.size() < samples.capacity())
            {
                for (size_t i = 0; sampleOn && i < thr.size(); ++i)
                {
                    Thr &t = thr[i];
                    if (!t.alive || !t.sampled)
                        continue;
                    if (SuspendThread(t.h) == DWORD(-1))
                    {
                        t.alive = false;
                        threadTimes(t.h, t.cpu1, t.kern1);
                        continue;
                    }
                    ctx.ContextFlags = CONTEXT_CONTROL | CONTEXT_INTEGER;
                    const BOOL got = GetThreadContext(t.h, &ctx);
                    uint32_t stackAt = UINT32_MAX;
                    if (got && waits.in(ctx.Rip) && (stackUsed + 1) * kStackDepth <= stacks.size())
                    {
                        stackAt = stackUsed++ * kStackDepth;
                        unwind(ctx, &stacks[stackAt]);
                    }
                    const uint8_t ph = (t.tid == gameTid && gamePhase) ? gamePhase->phase
                                       : (t.tid == g_mainTid && g_mainPhase) ? g_mainPhase->phase : uint8_t(0xFF);
                    ResumeThread(t.h);
                    if (got)
                    {
                        samples.push_back({ctx.Rip, uint32_t(ticks), stackAt, uint16_t(i), ph});
                        ++t.samples;
                    }
                }
                ++ticks;
                if (timer)
                {
                    LARGE_INTEGER due;
                    due.QuadPart = -10000; // 1 ms, relative
                    SetWaitableTimer(timer, &due, 0, nullptr, nullptr, FALSE);
                    WaitForSingleObject(timer, INFINITE);
                }
                else
                    Sleep(1);
                const uint64_t now = GetTickCount64();
                if (now - lastEnum > 500 && thr.size() < thr.capacity())
                {
                    lastEnum = now;
                    const size_t before = thr.size();
                    enumerate(thr, self); // capacity reserved: no reallocation while sampling
                    for (size_t k = before; k < thr.size(); ++k)
                        pick(thr[k]);
                }
            }
            if (timer)
                CloseHandle(timer);
            QueryPerformanceCounter(&q1);
            g_bigAllocOn.store(false);
            const uint64_t f1 = fields();
            uint64_t c1[CntCount];
            for (int k = 0; k < CntCount; ++k)
                c1[k] = g_counters[k].load();
            GetProcessTimes(GetCurrentProcess(), &pc, &pe, &pk1, &pu1);
            PROCESS_MEMORY_COUNTERS pm1{};
            GetProcessMemoryInfo(GetCurrentProcess(), &pm1, sizeof(pm1));
            for (Thr &t : thr)
                if (t.alive && !threadTimes(t.h, t.cpu1, t.kern1))
                    t.cpu1 = t.cpu0, t.kern1 = t.kern0;

            const double wallMs = double(q1.QuadPart - q0.QuadPart) * 1000.0 / double(qf.QuadPart);
            const double nFields = double(f1 - f0);
            const double msPerField = nFields > 0 ? wallMs / nFields : 0.0;

            HANDLE proc = GetCurrentProcess();
            SymSetOptions(SYMOPT_UNDNAME | SYMOPT_DEFERRED_LOADS);
            SymInitialize(proc, nullptr, TRUE);
            std::unordered_map<uint64_t, uint64_t> ripToSym; // rip -> symbol start
            std::unordered_map<uint64_t, Sym> syms;
            auto symOf = [&](uint64_t rip) -> uint64_t {
                auto it = ripToSym.find(rip);
                if (it != ripToSym.end())
                    return it->second;
                uint64_t start = 0;
                Sym s = resolve(proc, rip, &start);
                syms.emplace(start, std::move(s));
                ripToSym.emplace(rip, start);
                return start;
            };

            FILE *f = std::fopen(outPath.c_str(), "w");
            if (!f)
                return;
            std::fprintf(f, "# ps2x prof: window %.0f ms, %llu fields, %.4f ms/field wall, %llu ticks (%.0f Hz), %zu samples\n",
                         wallMs, (unsigned long long)(f1 - f0), msPerField, (unsigned long long)ticks,
                         ticks * 1000.0 / wallMs, samples.size());
            const double procCpuMs = double((ft(pk1) + ft(pu1)) - (ft(pk0) + ft(pu0))) / 1e4;
            std::fprintf(f, "# process CPU %.0f ms = %.2f cores, %.4f ms/field\n", procCpuMs, procCpuMs / wallMs,
                         nFields > 0 ? procCpuMs / nFields : 0.0);
            std::fprintf(f, "# process kernel %.0f ms, page faults %lu (%.1f per field)\n", double(ft(pk1) - ft(pk0)) / 1e4,
                         pm1.PageFaultCount - pm0.PageFaultCount, nFields > 0 ? (pm1.PageFaultCount - pm0.PageFaultCount) / nFields : 0.0);

            static const char *kCounterNames[CntCount] = {"present", "present_mayFallback", "present_fallbackTaken",
                                                           "vu1_fast_runs", "vu1_fast_pairs", "vu1_slow_runs", "vu1_slow_pairs",
                                                           "vu0_runs", "vu0_pairs", "ee_vu1_mem", "ee_vif1_stat", "ee_gs_csr",
                                                           "vu1_code_rebuild", "vu1_entry_build", "vu1_new_code",
                                                           "present_hold_park", "present_hold_park_us",
                                                           "vu1_jit_compile", "vu1_jit_runs", "vu1_budget_exits", "vu1_check_diff"};
            for (int k = 0; k < CntCount; ++k)
                std::fprintf(f, "# counter %s %llu (%.3f per field)\n", kCounterNames[k], (unsigned long long)(c1[k] - c0[k]),
                             nFields > 0 ? double(c1[k] - c0[k]) / nFields : 0.0);
            for (const BigAlloc &b : g_bigAllocs)
            {
                if (b.count == 0u)
                    continue;
                std::fprintf(f, "# big alloc %.3f per field, %.0f KB each:", nFields > 0 ? double(b.count) / nFields : 0.0,
                             double(b.bytes) / double(b.count) / 1024.0);
                for (uint64_t rip : b.frames)
                    if (rip)
                    {
                        const Sym &sy = syms[symOf(rip)];
                        std::fprintf(f, " %s!%s", sy.module.c_str(), sy.name.c_str());
                    }
                std::fprintf(f, "\n");
            }
            // Per thread: CPU from GetThreadTimes; the split by function comes from the samples (wall time).
            std::vector<size_t> order(thr.size());
            for (size_t i = 0; i < order.size(); ++i)
                order[i] = i;
            std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                return (thr[a].cpu1 - thr[a].cpu0) > (thr[b].cpu1 - thr[b].cpu0);
            });
            std::fprintf(f, "\n## threads (cpu ms/field = CPU time / fields; kern = kernel part)\n");
            for (size_t i : order)
            {
                const Thr &t = thr[i];
                const double cpu = double(t.cpu1 - t.cpu0) / 1e4;
                if (cpu < 1.0 && t.tid != gameTid)
                    continue;
                std::string nm = t.name;
                if (nm.empty() && t.startAddr)
                    nm = "start:" + syms[symOf(t.startAddr)].module + "!" + syms[symOf(t.startAddr)].name;
                std::fprintf(f, "T%-3zu tid %-6lu %-44s cpu %8.1f ms  %.4f ms/field  (%.0f%% of wall, kern %.0f%%)  samples %llu\n",
                             i, t.tid, nm.c_str(), cpu, nFields > 0 ? cpu / nFields : 0.0, 100.0 * cpu / wallMs,
                             cpu > 0 ? 100.0 * double(t.kern1 - t.kern0) / 1e4 / cpu : 0.0, (unsigned long long)t.samples);
            }

            // Per thread function tables (self, by samples = wall time on that thread).
            for (size_t i : order)
            {
                const Thr &t = thr[i];
                const double cpu = double(t.cpu1 - t.cpu0) / 1e4;
                if ((cpu < 0.02 * wallMs && t.tid != gameTid) || t.samples == 0)
                    continue;
                std::unordered_map<uint64_t, uint64_t> bySym;
                std::unordered_map<std::string, uint64_t> byMod;
                uint64_t byPhase[PhaseCount] = {};
                std::unordered_map<uint64_t, uint64_t> bySymPhase[PhaseCount];
                for (const Sample &s : samples)
                {
                    if (s.thread != i)
                        continue;
                    const uint64_t k = symOf(s.rip);
                    ++bySym[k];
                    ++byMod[syms[k].module];
                    if (s.phase < PhaseCount)
                    {
                        ++byPhase[s.phase];
                        ++bySymPhase[s.phase][k];
                    }
                }
                const double tot = double(t.samples);
                std::fprintf(f, "\n## T%zu %s (tid %lu): %llu samples; ms/field = share x %.4f\n", i, t.name.c_str(), t.tid,
                             (unsigned long long)t.samples, msPerField);
                std::vector<std::pair<std::string, uint64_t>> mods(byMod.begin(), byMod.end());
                std::sort(mods.begin(), mods.end(), [](auto &a, auto &b) { return a.second > b.second; });
                for (auto &m : mods)
                    if (m.second * 1000 >= t.samples)
                        std::fprintf(f, "  module %-28s %6.2f%%  %.4f ms/field\n", m.first.c_str(), 100.0 * m.second / tot,
                                     msPerField * m.second / tot);
                if (t.tid == gameTid || t.tid == g_mainTid)
                    for (int p = 0; p < PhaseCount; ++p)
                        std::fprintf(f, "  phase %-4s %6.2f%%  %.4f ms/field\n", kPhaseNames[p], 100.0 * byPhase[p] / tot,
                                     msPerField * byPhase[p] / tot);
                auto top = [&](const std::unordered_map<uint64_t, uint64_t> &m, size_t n, const char *title) {
                    std::vector<std::pair<uint64_t, uint64_t>> v(m.begin(), m.end());
                    std::sort(v.begin(), v.end(), [](auto &a, auto &b) { return a.second > b.second; });
                    std::fprintf(f, "  -- %s\n", title);
                    for (size_t j = 0; j < v.size() && j < n; ++j)
                        std::fprintf(f, "  %6.2f%%  %.4f  %s!%s\n", 100.0 * v[j].second / tot, msPerField * v[j].second / tot,
                                     syms[v[j].first].module.c_str(), syms[v[j].first].name.c_str());
                };
                top(bySym, t.tid == gameTid ? 120 : 25, "top functions (self, % of thread wall, ms/field)");
                if (t.tid == gameTid || t.tid == g_mainTid)
                    for (int p = 0; p < PhaseCount; ++p)
                        if (byPhase[p])
                        {
                            std::string title = std::string("phase ") + kPhaseNames[p];
                            top(bySymPhase[p], 40, title.c_str());
                        }
            }
            std::fclose(f);
            // Raw samples for offline classification (game and main thread side by side by tick).
            if (FILE *c = std::fopen((outPath + ".csv").c_str(), "w"))
            {
                std::fprintf(c, "tick\tthread\tphase\tmodule\tfunction\tstack\n");
                for (const Sample &s : samples)
                {
                    const Sym &sy = syms[symOf(s.rip)];
                    const Thr &t = thr[s.thread];
                    std::string st;
                    if (s.stack != UINT32_MAX)
                        for (uint32_t d = 1; d < kStackDepth && stacks[s.stack + d]; ++d)
                        {
                            const Sym &fr = syms[symOf(stacks[s.stack + d] - 1)]; // return address - 1: the call site
                            if (!st.empty())
                                st += " < ";
                            st += fr.module + "!" + fr.name;
                        }
                    std::fprintf(c, "%u\t%s\t%s\t%s\t%s\t%s\n", s.tick,
                                 t.tid == gameTid ? "GameThread" : (t.tid == g_mainTid ? "Main" : t.name.c_str()),
                                 s.phase < PhaseCount ? kPhaseNames[s.phase] : "-", sy.module.c_str(), sy.name.c_str(), st.c_str());
                }
                std::fclose(c);
            }
            std::fprintf(stderr, "[prof] wrote %s (%zu samples)\n", outPath.c_str(), samples.size());
        }
    }

    void registerGameThread()
    {
        g_gameTid.store(GetCurrentThreadId());
        g_gamePhase.store(&t_phase);
    }

    void registerMainThread()
    {
        g_mainTid = GetCurrentThreadId();
        g_mainPhase = &t_phase;
    }

    void start(std::function<uint64_t()> fieldCounter)
    {
        const char *v = std::getenv("PS2X_PROF");
        if (!v || (*v != '1' && *v != '2') || g_started.exchange(true))
            return;
        std::thread(run, std::move(fieldCounter)).detach();
    }
}
#else
namespace ps2x::prof
{
    void registerGameThread() {}
    void registerMainThread() {}
    void start(std::function<uint64_t()>) {}
}
#endif
