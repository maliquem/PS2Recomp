#pragma once
// PS2X_PROF=1 (estudo 15): in-process sampling profiler, no admin rights needed. After the save state loads it
// suspends every thread of the process about 1000 times a second, reads RIP and, on the game thread, the phase below;
// then names the functions from the PDB and writes PS2X_PROF_OUT (default prof.txt in the working directory).
// PS2X_PROF=2: no sampling, counters and thread times only. PS2X_PROF_DELAY (ms after the load, default 2000) and PS2X_PROF_MS (sampling window, default 15000).
#include <atomic>
#include <cstdint>
#include <functional>

namespace ps2x::prof
{
    enum Phase : uint8_t
    {
        PhaseEE = 0, // recompiled game code, syscalls, DMA, IOP: whatever is not tagged below
        PhaseVif,
        PhaseVu1,
        PhaseVu0,
        PhaseGs,
        PhaseGsLocked, // holding the Vulkan backend mutex (m_mutex)
        PhaseCount
    };

    // Event counters, always on (one relaxed add); the profile window reports their deltas.
    enum Counter : uint8_t
    {
        CntPresent = 0,      // GSVulkanBackend::presentImpl reaching the GPU present
        CntMayFallback,      // ... with the black-output CPU fallback possible (EE kept out during the fence wait)
        CntFallbackTaken,    // ... and the output was black: CPU present
        CntVu1FastRuns,      // VU1Interpreter::run calls taking runFastDirect
        CntVu1FastPairs,     // instruction pairs run by runFastDirect
        CntVu1SlowRuns,      // run calls on the cycle-by-cycle path
        CntVu1SlowPairs,     // pairs issued on that path
        CntVu0Runs,          // VU0 micro runs (same interpreter class, always the cycle-by-cycle path)
        CntVu0Pairs,
        CntEeVu1Mem,         // EE loads/stores into VU1 code or data memory (PS2Memory slow path)
        CntEeVif1Stat,       // EE reads of VIF1_STAT
        CntEeGsCsr,          // EE reads of GS CSR
        CntVu1CodeRebuild,   // VU1 decode cache rebuilt (code memory changed)
        CntVu1EntryBuild,    // fast-path graph built for a new entry
        CntPresentHoldPark,  // EE submissions parked while a present waits on its fence (ficha passo 1)
        CntPresentHoldParkUs,// their time parked, in us
        CntVu1JitCompile,    // VU1 entry graphs compiled to x64 (ficha passo 2)
        CntVu1JitRuns,       // fast runs taken by the JIT
        CntVu1BudgetExits,   // fast runs that stopped on the cycle budget (not at the E-bit)
        CntVu1CheckDiff,     // PS2X_VU1_CHECK: runs where the JIT and the interpreter differ
        CntVu1ProducerFallback, // VU1 fast/JIT MAC producer calls falling back to C++ execProducerUpper
        CntVif1Avx2Unpacks,     // VIF1 UNPACK commands routed to ps2_recomp_engine AVX2 unpacker
        CntVu1AotRuns,          // VU1 MSCAL/MSCNT runs dispatched to ps2_recomp_engine AOT kernels
        CntVu1AotFallbacks,     // VU1 AOT lookup misses falling back to JIT/interpreter
        CntCount
    };
    extern std::atomic<uint64_t> g_counters[CntCount];
    inline void count(Counter c) { g_counters[c].fetch_add(1, std::memory_order_relaxed); }

    struct ThreadPhase
    {
        volatile uint8_t phase = PhaseEE;
    };
    extern thread_local ThreadPhase t_phase;

    // Innermost scope wins (VIF -> VU1 -> XGKICK -> GS is counted as GS).
    struct Scope
    {
        uint8_t prev;
        explicit Scope(Phase p) : prev(t_phase.phase) { t_phase.phase = p; }
        ~Scope() { t_phase.phase = prev; }
        Scope(const Scope &) = delete;
        Scope &operator=(const Scope &) = delete;
    };

    // Called on the game thread: its phase is the one the sampler reads.
    void registerGameThread();
    // Called on the host thread (present, events): sampled next to the game thread.
    void registerMainThread();
    // Called when the start state has loaded (on the game thread); fieldCounter reads the field (vsync) count. No-op without PS2X_PROF=1.
    void start(std::function<uint64_t()> fieldCounter);
}
