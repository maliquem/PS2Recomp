#include "iop_emulator.h"
#include "imports/iop_cdvd.h"
#include "core/iop_cpu.h"
#include "imports/iop_heaplib.h"
#include "imports/iop_imports.h"
#include "imports/iop_intrman.h"
#include "imports/iop_ioman.h"
#include "core/iop_kernel.h"
#include "imports/iop_loadcore.h"
#include "core/iop_memory.h"
#include "services/iop_module_loader.h"
#include "services/iop_rpc.h"
#include "imports/iop_stdio.h"
#include "imports/iop_sysclib.h"
#include "imports/iop_sysmem.h"
#include "imports/iop_timrman.h"
#include "imports/iop_vblank.h"
#include "iop_emulator_const.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <map>
#include <optional>
#include <span>
#include <sstream>
#include <utility>
#include "ps2x/state_archive.h"

namespace ps2x::iop::detail
{
    namespace
    {
        constexpr uint32_t kRamSize = IopMemory::RamSize;
        constexpr uint32_t kKernelHeapBase = IopMemory::HeapBase;
        constexpr uint32_t kKernelHeapLimit = IopMemory::HeapLimit;
        constexpr uint32_t kCallStackBase = kKernelHeapLimit;
        constexpr uint32_t kCallStackLimit = 0x001FFF00u;
        constexpr uint32_t kCallStackSize = 0x2000u;
        constexpr uint32_t kCallStackCapacity = (kCallStackLimit - kCallStackBase) / kCallStackSize;
        constexpr uint64_t kCdvdCompletionCycles = 128u;

        uint32_t physicalAddress(uint32_t address)
        {
            return IopMemory::physicalAddress(address);
        }

        int32_t sign16(uint32_t value)
        {
            return static_cast<int16_t>(value & 0xFFFFu);
        }

        bool iequals(std::string_view lhs, std::string_view rhs)
        {
            if (lhs.size() != rhs.size())
                return false;
            for (size_t i = 0; i < lhs.size(); ++i)
            {
                if (std::tolower(static_cast<unsigned char>(lhs[i])) !=
                    std::tolower(static_cast<unsigned char>(rhs[i])))
                    return false;
            }
            return true;
        }

    }

    class IopEmulator::Impl final : public IopGuestExecutor
    {
    public:
        using CpuState = IopCpuState;

        struct Module
        {
            int id = 0;
            std::string path;
            std::string name;
            uint32_t base = 0;
            uint32_t size = 0;
            uint32_t entry = 0;
            uint32_t gp = 0;
            bool resident = false;
            uint64_t hash = 0; // FNV-1a of the IRX file, what code hooks are keyed by

            template <class A>
            void stateIo(A &ar) { ar(id, path, name, base, size, entry, gp, resident, hash); }
        };

        struct CodeHookEntry
        {
            uint64_t imageHash = 0;
            uint32_t offset = 0;
            CodeHook hook;
        };

        struct ActiveCodeHook
        {
            uint32_t address = 0; // physical
            uint32_t moduleBase = 0;
            size_t entry = 0; // index into codeHooks
        };

        struct GuestCallback
        {
            uint32_t function = 0;
            uint32_t gp = 0;
        };

        struct ScheduledGuestCallback
        {
            uint32_t function = 0u;
            uint32_t gp = 0u;
            uint32_t argument = 0u;
        };

        struct AutoDmaState
        {
            bool active = false;
            bool continuous = false;
            int irq = 0;
            uint32_t startMadr = 0u;
            uint32_t currentMadr = 0u;
            uint32_t totalBytes = 0u;
            uint32_t bytesRemaining = 0u;
        };

        static constexpr uint32_t kAudioChunkFrames = 256u;
        static constexpr uint64_t kAudioFrameCycles = 768u;
        static constexpr uint64_t kAudioChunkCycles = static_cast<uint64_t>(kAudioChunkFrames) * kAudioFrameCycles;

        explicit Impl(IopHost &hostRef)
            : host(hostRef),
              sysmem(host, memory),
              kernel(memory),
              cdvd(host, memory, kernel),
              vblank(kernel),
              rpc(host, memory, kernel),
              sysclib(memory),
              stdio(host, memory),
              heaplib(memory),
              intrman(memory),
              timrman(),
              ioman(memory),
              cpuCore(memory),
              imports(memory),
              loadcore(memory, imports)
        {
            reset();
        }

        void reset()
        {
            memory.reset();
            kernel.reset();
            modules.clear();
            rebuildCodeHooks();
            imports.reset();
            rpc.reset();
            cdvd.reset();
            intrman.reset();
            timrman.reset();
            ioman.reset();
            pendingDmaInterrupts.clear();
            pendingGuestCallbacks.clear();
            nextModuleId = 1;
            moduleCursor = kModuleLoadBase;
            totalCycles = 0;
            idleUntil = 0;
            totalInstructions = 0;
            eeCycleCarry = 0;
            cycleOvershoot = 0;
            nextAudioCycle = kAudioChunkCycles;
            audioChunkFrames = 0u;
            audioStreamActive = false;
            autoDma = {};
            activeCpu = nullptr;
            lastError.clear();
            servicingDmaInterrupts = false;
            servicingGuestCallbacks = false;
            callDepth = 0u;
            secrMcCommandHandler = {};
            secrMcDevIdHandler = {};
            checkKelfPathCallback = {};
        }

        uint8_t read8(uint32_t address) const
        {
            return memory.read8(address);
        }

        uint16_t read16(uint32_t address) const
        {
            return memory.read16(address);
        }

        uint32_t read32(uint32_t address) const
        {
            return memory.read32(address);
        }

        void write8(uint32_t address, uint8_t value)
        {
            memory.write8(address, value);
            if (memory.hasPendingDmaStart())
                schedulePendingDma();
        }

        void write16(uint32_t address, uint16_t value)
        {
            memory.write16(address, value);
            if (memory.hasPendingDmaStart())
                schedulePendingDma();
        }

        void write32(uint32_t address, uint32_t value)
        {
            memory.write32(address, value);
            if (memory.hasPendingDmaStart())
                schedulePendingDma();
        }

        void schedulePendingDma()
        {
            if (const auto dma = memory.takeDmaStart())
            {
                if (dma->autoDma && dma->byteSize >= 1024u)
                {
                    advanceSpu2Audio(); // the first block is read at the next chunk boundary from here
                    const uint32_t alignedBytes = dma->byteSize & ~1023u;
                    auto &state = autoDma[static_cast<size_t>(dma->core & 1)];
                    state.active = true;
                    state.continuous = dma->continuous;
                    state.irq = dma->irq;
                    state.startMadr = dma->madr;
                    state.currentMadr = dma->madr;
                    state.totalBytes = alignedBytes;
                    state.bytesRemaining = alignedBytes;
                }
                else
                {
                    if (dma->byteSize > 0u)
                    {
                        std::vector<uint8_t> buf(dma->byteSize);
                        if (dma->toSpu)
                        {
                            if (memory.readRam(dma->madr, buf.data(), dma->byteSize))
                                memory.spu2().dmaWrite(dma->core, buf.data(), dma->byteSize);
                        }
                        else
                        {
                            memory.spu2().dmaRead(dma->core, buf.data(), dma->byteSize);
                            (void)memory.writeRam(dma->madr, buf.data(), dma->byteSize);
                        }
                    }
                    pendingDmaInterrupts[dma->irq] = totalCycles + dma->delayCycles;
                }
            }
        }

        // Cycle at which the next sample of the current chunk is due. nextAudioCycle is the end of the
        // chunk, where the AutoDMA block is fed and the chunk goes to the host.
        [[nodiscard]] uint64_t nextSampleCycle() const noexcept
        {
            return nextAudioCycle - (kAudioChunkFrames - 1u - audioChunkFrames) * kAudioFrameCycles;
        }

        // Runs the SPU2 up to the current cycle. Called after every instruction that crosses a sample,
        // so a register write lands on its own sample and a read sees the state of that moment.
        void advanceSpu2Audio()
        {
            Spu2Synth &spu2 = memory.spu2();
            auto feedAutoDma = [&](int c)
            {
                AutoDmaState &state = autoDma[static_cast<size_t>(c)];
                if (!state.active)
                    return;

                if (!spu2.isAutoDmaEnabled(c))
                {
                    state.active = false;
                    return;
                }
                if (spu2.hasPendingInput(c))
                    return;

                // The block goes through the core's input area: it plays over the next chunk of its bus.
                uint8_t raw[1024]{};
                if (memory.readRam(state.currentMadr, raw, sizeof(raw)))
                {
                    spu2.setInputBlock(c, raw);
                    audioStreamActive = true;
                }

                state.currentMadr += 1024u;
                state.bytesRemaining = (state.bytesRemaining > 1024u) ? (state.bytesRemaining - 1024u) : 0u;
                const uint32_t madrReg = (c == 0) ? 0x1F8010C0u : 0x1F801500u;
                if (state.bytesRemaining == 0u)
                {
                    if (state.continuous)
                    {
                        state.currentMadr = state.startMadr;
                        state.bytesRemaining = state.totalBytes;
                    }
                    else
                    {
                        state.active = false;
                    }
                    memory.setHardwareRegister32(madrReg, state.currentMadr);
                    pendingDmaInterrupts[state.irq] = totalCycles;
                }
                else
                {
                    memory.setHardwareRegister32(madrReg, state.currentMadr);
                }
            };

            while (totalCycles >= nextSampleCycle())
            {
                uint32_t frames = static_cast<uint32_t>(std::min<uint64_t>(
                    kAudioChunkFrames - audioChunkFrames,
                    (totalCycles - nextSampleCycle()) / kAudioFrameCycles + 1u));
                bool admaPending[2] = {};
                for (int c = 0; c < 2; ++c)
                {
                    const uint32_t pending = autoDma[c].active ? spu2.pendingInputFrames(c) : 0u;
                    if (pending != 0u)
                    {
                        admaPending[c] = true;
                        frames = std::min(frames, pending);
                    }
                }
                audioChunkFrames += frames;
                if (spu2.render(frames))
                    audioStreamActive = true;
                if (spu2.takeIrq())
                    pendingDmaInterrupts[9] = totalCycles; // SPU2 interrupt
                for (int c = 0; c < 2; ++c)
                    if (admaPending[c] && !spu2.hasPendingInput(c))
                        feedAutoDma(c);
                if (audioChunkFrames < kAudioChunkFrames)
                    continue;
                audioChunkFrames = 0u;
                nextAudioCycle += kAudioChunkCycles;
                // The music bus follows the host's clock (1.0 unless the game runs faster than real time).
                spu2.setMusicRatio(static_cast<uint32_t>(std::lround(std::clamp(host.spu2MusicRatio(), 0.0, 1.0) * 65536.0)));

                for (int c = 0; c < 2; ++c)
                    feedAutoDma(c);

                if (audioStreamActive)
                    for (int bus = 0; bus < Spu2Synth::kBusCount; ++bus)
                        host.submitSpu2Pcm(bus, spu2.output(bus).data(), spu2.output(bus).size() / 2u);
                spu2.clearOutput();
            }
        }

        bool readRam(uint32_t address, void *destination, size_t size) const
        {
            return memory.readRam(address, destination, size);
        }

        bool writeRam(uint32_t address, const void *source, size_t size)
        {
            return memory.writeRam(address, source, size);
        }

        bool zeroRam(uint32_t address, size_t size)
        {
            return memory.zeroRam(address, size);
        }

        bool isHardwareAddress(uint32_t phys) const
        {
            return memory.isHardwareAddress(phys);
        }

        uint32_t allocate(uint32_t size, uint32_t alignment = 16u, std::optional<uint32_t> fixed = std::nullopt)
        {
            return memory.allocate(size, alignment, fixed);
        }

        bool freeAllocation(uint32_t address)
        {
            return memory.freeAllocation(address);
        }

        void log(LogLevel level, std::string_view text)
        {
            host.log(level, text);
        }

        bool checkInterrupt(CpuState &cpu)
        {
            const uint32_t status = cpu.cop0[12];
            if ((status & 1u) == 0u)
                return false;
            if ((status & 0x2u) != 0u)
                return false;
            const bool pending = memory.interruptControl() != 0u && (memory.interruptStatus() & memory.interruptMask()) != 0u;
            if (!pending)
                return false;
            cpu.cop0[13] |= 0x400u;
            cpuCore.raiseException(cpu, 0u, cpu.pc, false);
            return true;
        }

        enum class ImportDisposition
        {
            Handled,
            JumpToGuest,
            Missing,
        };

        ImportDisposition dispatchImport(const IopImportCall &call, CpuState &cpu)
        {
            const uint32_t a0 = cpu.gpr[4];
            auto setV0 = [&](uint32_t value)
            {
                cpu.gpr[2] = value;
            };

            if (iequals(call.library, "sysmem") && sysmem.dispatchImport(call.ordinal, cpu))
                return ImportDisposition::Handled;

            if (iequals(call.library, "cdvdman") && cdvd.dispatchImport(call.ordinal, cpu))
            {
                if (const auto callback = cdvd.takeCompletionCallback())
                {
                    pendingGuestCallbacks.emplace(
                        totalCycles + kCdvdCompletionCycles,
                        ScheduledGuestCallback{
                            callback->address,
                            callback->gp,
                            callback->reason,
                        });
                }
                return ImportDisposition::Handled;
            }

            if (iequals(call.library, "loadcore") && loadcore.dispatchImport(call.ordinal, cpu))
                return ImportDisposition::Handled;

            if (iequals(call.library, "thbase") || iequals(call.library, "threadman"))
            {
                return kernel.dispatchThreadImport(call.ordinal, cpu, totalCycles)
                           ? ImportDisposition::Handled
                           : ImportDisposition::Missing;
            }
            if (iequals(call.library, "thsemap"))
            {
                return kernel.dispatchSemaphoreImport(call.ordinal, cpu)
                           ? ImportDisposition::Handled
                           : ImportDisposition::Missing;
            }
            if (iequals(call.library, "thevent"))
            {
                return kernel.dispatchEventImport(call.ordinal, cpu)
                           ? ImportDisposition::Handled
                           : ImportDisposition::Missing;
            }
            if (iequals(call.library, "sifcmd"))
            {
                return rpc.dispatchSifCmdImport(call.ordinal, cpu)
                           ? ImportDisposition::Handled
                           : ImportDisposition::Missing;
            }
            if (iequals(call.library, "intrman") && intrman.dispatchImport(call.ordinal, cpu, *this))
                return ImportDisposition::Handled;
            if (iequals(call.library, "secrman"))
            {
                switch (call.ordinal)
                {
                case 4: // SecrSetMcCommandHandler
                    secrMcCommandHandler = {a0, cpu.gpr[28]};
                    setV0(0);
                    return ImportDisposition::Handled;
                case 5: // SecrSetMcDevIDHandler
                    secrMcDevIdHandler = {a0, cpu.gpr[28]};
                    setV0(0);
                    return ImportDisposition::Handled;
                default:
                    break;
                }
            }
            if (iequals(call.library, "modload") && call.ordinal == 13u)
            {
                checkKelfPathCallback = {a0, cpu.gpr[28]};
                setV0(0);
                return ImportDisposition::Handled;
            }
            if (iequals(call.library, "ioman") && ioman.dispatchImport(call.ordinal, cpu, *this))
                return ImportDisposition::Handled;
            if (iequals(call.library, "sifman"))
            {
                return rpc.dispatchSifManImport(call.ordinal, cpu)
                           ? ImportDisposition::Handled
                           : ImportDisposition::Missing;
            }
            if (iequals(call.library, "vblank") && vblank.dispatchImport(call.ordinal, cpu, totalCycles))
                return ImportDisposition::Handled;
            if (iequals(call.library, "timrman") && timrman.dispatchImport(call.ordinal, cpu, totalCycles))
                return ImportDisposition::Handled;
            if (iequals(call.library, "dmacman"))
            {
                setV0(0);
                return ImportDisposition::Handled;
            }
            if (iequals(call.library, "stdio") && stdio.dispatchImport(call.ordinal, cpu))
                return ImportDisposition::Handled;
            if (iequals(call.library, "sysclib"))
            {
                return sysclib.dispatchImport(call.ordinal, cpu)
                           ? ImportDisposition::Handled
                           : ImportDisposition::Missing;
            }
            if (iequals(call.library, "heaplib") && heaplib.dispatchImport(call.ordinal, cpu))
                return ImportDisposition::Handled;

            const uint32_t target = imports.resolve(call.library, call.ordinal, call.version);
            if (target != 0u)
            {
                cpu.pc = target;
                cpu.branchPending = false;
                return ImportDisposition::JumpToGuest;
            }

            std::ostringstream out;
            out << "[IOP] unhandled import " << call.library << ':' << call.ordinal
                << " version=0x" << std::hex << call.version << " pc=0x" << cpu.pc;
            log(LogLevel::Warning, out.str());
            setV0(0);
            return ImportDisposition::Missing;
        }

        bool step(CpuState &cpu)
        {
            if (cpu.stopped)
                return false;
            if (cpu.pc == kThreadReturnSentinel || cpu.pc == kCallReturnSentinel)
            {
                cpu.stopped = true;
                return false;
            }
            if (physicalAddress(cpu.pc) >= kRamSize)
            {
                std::ostringstream out;
                out << "[IOP] execution outside RAM pc=0x" << std::hex << cpu.pc;
                log(LogLevel::Error, out.str());
                cpu.stopped = true;
                return false;
            }
            if (checkInterrupt(cpu))
                return true;
            if (physicalAddress(cpu.pc) - codeHookLow < codeHookSpan)
                runCodeHooks(cpu);

            if (const auto import = imports.decode(cpu.pc))
            {
                const ImportDisposition disposition = dispatchImport(*import, cpu);
                ++totalInstructions;
                ++totalCycles;
                if (totalCycles >= nextSampleCycle())
                    advanceSpu2Audio();
                if (disposition == ImportDisposition::JumpToGuest)
                    return true;
                cpu.pc = cpu.gpr[31];
                cpu.branchPending = false;
                return !cpu.stopped;
            }

            const bool running = cpuCore.executeInstruction(cpu);
            if (memory.hasPendingDmaStart())
                schedulePendingDma();
            ++totalInstructions;
            ++totalCycles;
            if (totalCycles >= nextSampleCycle())
                advanceSpu2Audio();
            return running;
        }

        // The hooks of the modules loaded now, as addresses. Call whenever `modules` or `codeHooks` change.
        void rebuildCodeHooks()
        {
            activeCodeHooks.clear();
            uint32_t low = UINT32_MAX;
            uint32_t high = 0u;
            for (const auto &[id, module] : modules)
            {
                for (size_t i = 0; i < codeHooks.size(); ++i)
                {
                    if (codeHooks[i].imageHash != module.hash || codeHooks[i].offset >= module.size)
                        continue;
                    const uint32_t address = physicalAddress(module.base + codeHooks[i].offset);
                    activeCodeHooks.push_back({address, module.base, i});
                    low = std::min(low, address);
                    high = std::max(high, address);
                }
            }
            codeHookLow = activeCodeHooks.empty() ? 0u : low;
            codeHookSpan = activeCodeHooks.empty() ? 0u : high - low + 1u;
        }

        void runCodeHooks(CpuState &cpu)
        {
            const uint32_t address = physicalAddress(cpu.pc);
            // shortcut: linear scan, right for the handful of hooks a profile has; index by address
            // if one ever needs dozens.
            for (const ActiveCodeHook &active : activeCodeHooks)
            {
                if (active.address != address)
                    continue;
                CodeHookContext context{cpu.gpr.data(), cpu.pc, active.moduleBase};
                codeHooks[active.entry].hook(context);
                if (context.pc != cpu.pc)
                {
                    cpu.pc = context.pc; // the hook sent execution elsewhere
                    return;
                }
            }
        }

        uint32_t runCpu(CpuState &cpu, uint32_t instructionBudget)
        {
            CpuState *previous = activeCpu;
            activeCpu = &cpu;
            const uint64_t start = totalInstructions;
            while (!cpu.stopped && !cpu.yielded && totalInstructions - start < instructionBudget)
            {
                if (!step(cpu))
                    break;
                if (!servicingDmaInterrupts && !pendingDmaInterrupts.empty())
                    servicePendingDmaInterrupts();
                if (!servicingGuestCallbacks && !pendingGuestCallbacks.empty())
                    servicePendingGuestCallbacks();
            }
            activeCpu = previous;
            return static_cast<uint32_t>(totalInstructions - start);
        }

        uint32_t callFunction(uint32_t address,
                              uint32_t a0,
                              uint32_t a1,
                              uint32_t a2,
                              uint32_t a3,
                              uint32_t gp,
                              uint32_t budget = kMaxCallInstructions)
        {
            idleUntil = 0;
            struct CallDepthGuard
            {
                uint32_t &depth;
                ~CallDepthGuard() { --depth; }
            };

            const uint32_t depth = callDepth++;
            const CallDepthGuard depthGuard{callDepth};
            CpuState cpu{};
            cpu.pc = address;
            cpu.gpr[4] = a0;
            cpu.gpr[5] = a1;
            cpu.gpr[6] = a2;
            cpu.gpr[7] = a3;
            cpu.gpr[28] = gp;
            if (depth < kCallStackCapacity)
            {
                const uint32_t stackTop = kCallStackLimit - depth * kCallStackSize;
                cpu.gpr[29] = stackTop - 32u;
            }
            else if (activeCpu && activeCpu->gpr[29] > kCallStackBase + kStackGuardBytes)
            {
                // Extremely deep re-entrancy borrows unused space below the
                // suspended caller's live frame. Stack growth remains away
                // from the caller, so its saved registers stay intact.
                cpu.gpr[29] = (activeCpu->gpr[29] - kStackGuardBytes) & ~15u;
            }
            else
            {
                cpu.gpr[29] = kCallStackBase - 32u;
            }
            cpu.gpr[31] = kCallReturnSentinel;
            runCpu(cpu, budget);
            return cpu.gpr[2];
        }

        uint32_t executeGuestFunction(uint32_t address,
                                      uint32_t a0,
                                      uint32_t a1,
                                      uint32_t a2,
                                      uint32_t a3,
                                      uint32_t gp) override
        {
            return callFunction(address, a0, a1, a2, a3, gp);
        }

        uint32_t executeGuestFunctionWithBudget(uint32_t address,
                                                uint32_t a0,
                                                uint32_t a1,
                                                uint32_t a2,
                                                uint32_t a3,
                                                uint32_t gp,
                                                uint32_t instructionBudget) override
        {
            return callFunction(address, a0, a1, a2, a3, gp, instructionBudget);
        }

        uint32_t executeRpcFunction(uint32_t address,
                                    uint32_t a0,
                                    uint32_t a1,
                                    uint32_t a2,
                                    uint32_t a3,
                                    uint32_t gp,
                                    int32_t queueThreadId) override
        {
            // Nested inside an already running IOP thread: stay on direct call stack.
            if (kernel.currentThread() != nullptr)
                return callFunction(address, a0, a1, a2, a3, gp);

            idleUntil = 0;
            struct CallDepthGuard
            {
                uint32_t &depth;
                ~CallDepthGuard() { --depth; }
            };
            const uint32_t depth = callDepth++;
            const CallDepthGuard depthGuard{callDepth};

            uint32_t sp = kCallStackBase - 32u;
            if (depth < kCallStackCapacity)
                sp = (kCallStackLimit - depth * kCallStackSize) - 32u;
            else if (activeCpu && activeCpu->gpr[29] > kCallStackBase + kStackGuardBytes)
                sp = (activeCpu->gpr[29] - kStackGuardBytes) & ~15u;

            // On real IOP, RPC handlers execute in their sceSifRpcLoop thread so WaitSema/WaitEventFlag/DelayThread work.
            IopThread *rpcThread = nullptr;
            IopThread savedQueueThread{};
            bool reusedQueueThread = false;
            int transientId = 0;
            if (queueThreadId > 0)
            {
                if (IopThread *candidate = kernel.findThread(queueThreadId);
                    candidate && candidate->state == IopThreadState::Sleep)
                {
                    savedQueueThread = *candidate;
                    rpcThread = candidate;
                    reusedQueueThread = true;
                }
            }
            if (!rpcThread)
            {
                transientId = -1 - static_cast<int>(depth);
                rpcThread = &kernel.createTransientThread(transientId, 0x20u);
            }
            const int rpcThreadId = reusedQueueThread ? queueThreadId : transientId;

            struct RpcThreadGuard
            {
                IopKernel &kernel;
                int threadId;
                IopThread saved;
                bool reused;
                ~RpcThreadGuard()
                {
                    IopThread *live = kernel.findThread(threadId);
                    if (live && kernel.currentThread() == live)
                        kernel.setCurrentThread(nullptr);
                    if (reused)
                    {
                        if (live)
                            *live = saved;
                    }
                    else
                    {
                        kernel.removeTransientThread(threadId);
                    }
                }
            } threadGuard{kernel, rpcThreadId, savedQueueThread, reusedQueueThread};

            rpcThread->cpu = {};
            rpcThread->cpu.pc = address;
            rpcThread->cpu.gpr[4] = a0;
            rpcThread->cpu.gpr[5] = a1;
            rpcThread->cpu.gpr[6] = a2;
            rpcThread->cpu.gpr[7] = a3;
            rpcThread->cpu.gpr[28] = gp;
            rpcThread->cpu.gpr[29] = sp;
            rpcThread->cpu.gpr[31] = kCallReturnSentinel;
            rpcThread->waitId = 0;
            rpcThread->waitBits = 0u;
            rpcThread->waitMode = 0u;
            rpcThread->waitResultAddress = 0u;
            rpcThread->wakeCycle = 0u;
            rpcThread->state = IopThreadState::Running;

            const auto rpcDone = [&]() {
                IopThread *live = kernel.findThread(rpcThreadId);
                return !live ||
                       live->cpu.stopped ||
                       live->cpu.pc == kCallReturnSentinel ||
                       live->state == IopThreadState::Dormant ||
                       live->state == IopThreadState::Dead;
            };

            // Fast path: run handler directly so non-blocking RPCs keep exact instruction timing.
            const uint64_t startInstructions = totalInstructions;
            const uint64_t startCycles = totalCycles;
            kernel.setCurrentThread(rpcThread);
            runCpu(rpcThread->cpu, kMaxCallInstructions);
            kernel.endTimeslice(*rpcThread, kCallReturnSentinel);

            // Blocking path: pump other IOP threads/timers/DMAs until the RPC handler resumes and returns.
            constexpr uint64_t kMaxRpcInstructions = 4'000'000ull;
            constexpr uint64_t kMaxRpcCycles = 36'864'000ull;
            while (!rpcDone() &&
                   totalInstructions - startInstructions < kMaxRpcInstructions &&
                   totalCycles - startCycles < kMaxRpcCycles)
            {
                advanceSpu2Audio();
                servicePendingDmaInterrupts();
                servicePendingGuestCallbacks();
                timrman.serviceDue(totalCycles, *this);
                IopThread *next = kernel.beginNextReady(totalCycles);
                if (!next)
                {
                    uint64_t nextWake = kernel.nextWakeCycle(UINT64_MAX);
                    if (nextAudioCycle > totalCycles)
                        nextWake = std::min(nextWake, nextAudioCycle);
                    for (const auto &[irq, completionCycle] : pendingDmaInterrupts)
                        nextWake = std::min(nextWake, completionCycle);
                    if (!pendingGuestCallbacks.empty())
                        nextWake = std::min(nextWake, pendingGuestCallbacks.begin()->first);
                    nextWake = timrman.nextEventCycle(nextWake);
                    if (nextWake == UINT64_MAX)
                        break;
                    totalCycles = std::max(totalCycles + 1u, std::min(startCycles + kMaxRpcCycles, nextWake));
                    continue;
                }
                const uint64_t before = totalCycles;
                const bool isRpcThread = (next->id == rpcThreadId);
                runCpu(next->cpu, kDefaultSlice);
                kernel.endTimeslice(*next, isRpcThread ? kCallReturnSentinel : kThreadReturnSentinel);
                if (totalCycles == before)
                    ++totalCycles;
            }

            IopThread *live = kernel.findThread(rpcThreadId);
            return live ? live->cpu.gpr[2] : 0u;
        }

        // Not that good to use exception handling for control flow but will do for now
        void servicePendingDmaInterrupts()
        {
            if (servicingDmaInterrupts || pendingDmaInterrupts.empty())
                return;

            servicingDmaInterrupts = true;

            std::vector<int> completed;
            for (auto it = pendingDmaInterrupts.begin(); it != pendingDmaInterrupts.end();)
            {
                if (it->second > totalCycles)
                {
                    ++it;
                    continue;
                }
                completed.push_back(it->first);
                it = pendingDmaInterrupts.erase(it);
            }
            try
            {
                for (const int irq : completed)
                    (void)intrman.dispatchInterrupt(irq, *this);
            }
            catch (...)
            {
                servicingDmaInterrupts = false;
                throw;
            }
            servicingDmaInterrupts = false;
        }

        void servicePendingGuestCallbacks()
        {
            if (servicingGuestCallbacks || pendingGuestCallbacks.empty())
                return;

            std::vector<ScheduledGuestCallback> callbacks;
            for (auto it = pendingGuestCallbacks.begin(); it != pendingGuestCallbacks.end();)
            {
                if (it->first > totalCycles)
                    break;
                callbacks.push_back(it->second);
                it = pendingGuestCallbacks.erase(it);
            }
            if (callbacks.empty())
                return;

            servicingGuestCallbacks = true;
            try
            {
                for (const ScheduledGuestCallback &callback : callbacks)
                {
                    if (callback.function != 0u)
                    {
                        (void)callFunction(callback.function,
                                           callback.argument,
                                           0u,
                                           0u,
                                           0u,
                                           callback.gp,
                                           100000u);
                    }
                }
            }
            catch (...)
            {
                servicingGuestCallbacks = false;
                throw;
            }
            servicingGuestCallbacks = false;
        }

        void runCycles(uint64_t cycles) noexcept
        {
            const uint64_t target = totalCycles + cycles;
            if (target <= totalCycles)
                return;
            if (target <= idleUntil)
            {
                totalCycles = target;
                return;
            }
            idleUntil = 0;
            ++runDepth;
            try
            {
                while (totalCycles < target)
                {
                    advanceSpu2Audio();
                    servicePendingDmaInterrupts();
                    servicePendingGuestCallbacks();
                    timrman.serviceDue(totalCycles, *this);
                    IopThread *next = kernel.beginNextReady(totalCycles);
                    if (!next)
                    {
                        uint64_t nextWake = kernel.nextWakeCycle(UINT64_MAX);
                        if (nextAudioCycle > totalCycles)
                            nextWake = std::min(nextWake, nextAudioCycle);
                        for (const auto &[irq, completionCycle] : pendingDmaInterrupts)
                            nextWake = std::min(nextWake, completionCycle);
                        if (!pendingGuestCallbacks.empty())
                            nextWake = std::min(nextWake, pendingGuestCallbacks.begin()->first);
                        nextWake = timrman.nextEventCycle(nextWake);
                        // A deadline at the end of the budget is serviced on the next advance.
                        if (target <= nextWake && nextAudioCycle > totalCycles && runDepth == 1u && !activeCpu)
                            idleUntil = nextWake;
                        totalCycles = std::max(totalCycles + 1u, std::min(target, nextWake));
                        continue;
                    }
                    const uint64_t before = totalCycles;
                    runCpu(next->cpu, static_cast<uint32_t>(std::min<uint64_t>(kDefaultSlice, target - totalCycles)));
                    kernel.endTimeslice(*next, kThreadReturnSentinel);
                    if (totalCycles == before)
                        ++totalCycles;
                }
            }
            catch (...)
            {
                // Runtime scheduling must never throw through EeScheduler::accountCycles().
            }
            --runDepth;
        }

        ModuleLoadResult loadImage(std::string path, std::span<const uint8_t> image, const void *arguments, uint32_t argumentSize)
        {
            ModuleLoadResult result{true, -1, -1};
            const IopImageLoadResult loaded = IopModuleLoader::load(image, memory, moduleCursor);
            moduleCursor = loaded.nextModuleCursor;
            if (!loaded)
            {
                if (loaded.error == IopImageLoadError::InvalidElf)
                    log(LogLevel::Error, "[IOP] rejected invalid/non-MIPS IRX ELF");
                else if (loaded.error == IopImageLoadError::ArenaExhausted)
                    log(LogLevel::Error, "[IOP] module arena exhausted");
                return result;
            }
            if (!loaded.relocationsComplete)
                log(LogLevel::Warning, "[IOP] one or more IRX relocations were unsupported");

            Module module;
            module.id = nextModuleId++;
            module.path = std::move(path);
            const size_t slash = module.path.find_last_of("/\\:");
            module.name = slash == std::string::npos ? module.path : module.path.substr(slash + 1u);
            module.base = loaded.base;
            module.size = loaded.size;
            module.entry = loaded.entry;
            module.gp = loaded.gp;
            module.hash = 0xcbf29ce484222325ull;
            for (const uint8_t byte : image)
                module.hash = (module.hash ^ byte) * 0x100000001b3ull;

            uint32_t args = 0u;
            if (arguments && argumentSize)
            {
                args = allocate(argumentSize + 1u, 16u);
                if (args)
                {
                    writeRam(args, arguments, argumentSize);
                    write8(args + argumentSize, 0u);
                }
            }
            const uint32_t startResult = callFunction(module.entry, argumentSize, args, 0u, 0u, module.gp);
            if (args)
                freeAllocation(args);
            module.resident = startResult == 0u || startResult == 2u;
            result.moduleId = module.id;
            result.startResult = static_cast<int32_t>(startResult);
            modules[module.id] = std::move(module);
            rebuildCodeHooks();

            std::ostringstream out;
            out << "[IOP] loaded IRX id=" << result.moduleId
                << " entry=0x" << std::hex << modules[result.moduleId].entry
                << " base=0x" << modules[result.moduleId].base
                << " hash=0x" << modules[result.moduleId].hash
                << " start=" << std::dec << result.startResult;
            log(LogLevel::Info, out.str());
            return result;
        }

        ModuleLoadResult loadModule(std::string_view path, const void *arguments, uint32_t argumentSize)
        {
            std::vector<uint8_t> image;
            if (!IopModuleLoader::readWholeHostFile(host, path, image))
            {
                log(LogLevel::Warning, std::string("[IOP] failed to open IRX '") + std::string(path) + "'");
                return {true, -1, -1};
            }
            return loadImage(std::string(path), image, arguments, argumentSize);
        }

        ModuleLoadResult loadModuleBuffer(uint32_t guestAddress, const void *arguments, uint32_t argumentSize)
        {
            std::vector<uint8_t> image;
            if (!IopModuleLoader::readElfFromGuest(host, guestAddress, image))
                return {true, -1, -1};
            std::ostringstream tag;
            tag << "buffer@0x" << std::hex << guestAddress;
            return loadImage(tag.str(), image, arguments, argumentSize);
        }

        bool stopModule(int32_t moduleId, int32_t *result)
        {
            auto it = modules.find(moduleId);
            if (it == modules.end())
                return false;
            // A removable IRX normally exposes a stop entry through module metadata. We do not guess it; terminate owned execution and release the image cleanly.
            kernel.terminateThreadsInRange(it->second.base, it->second.size);
            rpc.removeServersInRange(it->second.base, it->second.size);
            imports.eraseRange(it->second.base, it->second.size);
            modules.erase(it);
            rebuildCodeHooks();
            kernel.cleanupDeadThreads();
            if (result)
                *result = 0;
            return true;
        }

        IopHost &host;
        IopMemory memory;
        IopSysmem sysmem;
        IopKernel kernel;
        IopCdvd cdvd;
        IopVblank vblank;
        IopRpcBridge rpc;
        IopSysclib sysclib;
        IopStdio stdio;
        IopHeaplib heaplib;
        IopIntrman intrman;
        IopTimrman timrman;
        IopIoman ioman;
        IopCpuCore cpuCore;
        IopImportRegistry imports;
        IopLoadcore loadcore;
        std::map<int, Module> modules;
        std::vector<CodeHookEntry> codeHooks; // registered by the game profile, kept across reset()
        std::vector<ActiveCodeHook> activeCodeHooks;
        uint32_t codeHookLow = 0u; // physical address range of the active hooks; span 0 = none
        uint32_t codeHookSpan = 0u;
        std::map<int, uint64_t> pendingDmaInterrupts;
        std::multimap<uint64_t, ScheduledGuestCallback> pendingGuestCallbacks;
        uint32_t nextModuleId = 1;
        uint32_t moduleCursor = kModuleLoadBase;
        uint64_t totalCycles = 0;
        uint64_t idleUntil = 0;
        uint32_t runDepth = 0;
        uint64_t totalInstructions = 0;
        uint64_t eeCycleCarry = 0;
        uint64_t cycleOvershoot = 0;
        uint64_t nextAudioCycle = kAudioChunkCycles;
        uint32_t audioChunkFrames = 0u; // samples of the current chunk already rendered
        bool audioStreamActive = false;
        std::array<AutoDmaState, 2> autoDma{};
        CpuState *activeCpu = nullptr;
        std::string lastError;
        bool servicingDmaInterrupts = false;
        bool servicingGuestCallbacks = false;
        uint32_t callDepth = 0u;
        GuestCallback secrMcCommandHandler;
        GuestCallback secrMcDevIdHandler;
        GuestCallback checkKelfPathCallback;
    };

    IopEmulator::IopEmulator(IopHost &host)
        : m_impl(std::make_unique<Impl>(host))
    {
    }

    IopEmulator::~IopEmulator() = default;

    void IopEmulator::reset()
    {
        m_impl->reset();
    }

    void IopEmulator::stateIo(ps2x::state::Archive &ar)
    {
        Impl &d = *m_impl;
        // Saved only between IOP runs: nothing of the guest may be on the host stack.
        if (!ar.loading() && (d.runDepth != 0u || d.activeCpu != nullptr || d.callDepth != 0u ||
                              d.servicingDmaInterrupts || d.servicingGuestCallbacks))
            throw std::runtime_error("IOP is executing");
        ar(d.memory, d.kernel, d.cdvd, d.rpc, d.intrman, d.timrman, d.ioman, d.imports,
           d.modules, d.pendingDmaInterrupts, d.pendingGuestCallbacks, d.nextModuleId, d.moduleCursor,
           d.totalCycles, d.idleUntil, d.totalInstructions, d.eeCycleCarry, d.cycleOvershoot,
           d.nextAudioCycle, d.audioChunkFrames, d.audioStreamActive, d.autoDma,
           d.secrMcCommandHandler, d.secrMcDevIdHandler, d.checkKelfPathCallback);
        if (ar.loading())
            d.rebuildCodeHooks();
    }

    void IopEmulator::addCodeHook(uint64_t imageHash, uint32_t offset, CodeHook hook)
    {
        m_impl->codeHooks.push_back({imageHash, offset, std::move(hook)});
        m_impl->rebuildCodeHooks();
    }

    void IopEmulator::setSpu2VoiceBus(int core, uint32_t voice, int bus)
    {
        m_impl->memory.spu2().setVoiceBus(core, voice, bus);
    }

    void IopEmulator::setSpu2InputBus(int core, int bus)
    {
        m_impl->memory.spu2().setInputBus(core, bus);
    }

    uint32_t IopEmulator::spu2BusSamples(int bus) const noexcept
    {
        return bus >= 0 && bus < Spu2Synth::kBusCount ? m_impl->memory.spu2().busSamples(bus) : 0u;
    }

    ModuleLoadResult IopEmulator::loadModule(std::string_view path, const void *arguments, uint32_t argumentSize)
    {
        m_impl->idleUntil = 0;
        return m_impl->loadModule(path, arguments, argumentSize);
    }

    ModuleLoadResult IopEmulator::loadModuleBuffer(uint32_t guestAddress, const void *arguments, uint32_t argumentSize)
    {
        m_impl->idleUntil = 0;
        return m_impl->loadModuleBuffer(guestAddress, arguments, argumentSize);
    }

    bool IopEmulator::stopModule(int32_t moduleId, int32_t *result)
    {
        m_impl->idleUntil = 0;
        return m_impl->stopModule(moduleId, result);
    }

    void IopEmulator::runEeCycles(uint64_t eeCycles) noexcept
    {
        const uint64_t total = m_impl->eeCycleCarry + eeCycles;
        const uint64_t iopCycles = total / 8u;
        m_impl->eeCycleCarry = total % 8u;
        if (iopCycles == 0u)
            return;
        if (m_impl->cycleOvershoot >= iopCycles)
        {
            m_impl->cycleOvershoot -= iopCycles;
            return;
        }
        const uint64_t budget = iopCycles - m_impl->cycleOvershoot;
        m_impl->cycleOvershoot = 0u;
        const uint64_t before = m_impl->totalCycles;
        m_impl->runCycles(budget);
        const uint64_t elapsed = m_impl->totalCycles - before;
        if (elapsed > budget)
            m_impl->cycleOvershoot = elapsed - budget;
    }

    uint64_t IopEmulator::idleEeCycleHorizon() const noexcept
    {
        // runEeCycles() of up to this many EE cycles only consumes overshoot and moves totalCycles
        // inside the idle window, so one call of the sum equals any split of it.
        const uint64_t idle = m_impl->idleUntil > m_impl->totalCycles ? m_impl->idleUntil - m_impl->totalCycles : 0u;
        const uint64_t iopCycles = std::min<uint64_t>(m_impl->cycleOvershoot + idle, 1ull << 40);
        return iopCycles * 8u + 7u - m_impl->eeCycleCarry;
    }

    RpcResult IopEmulator::handleRpc(const RpcRequest &request)
    {
        m_impl->idleUntil = 0;
        return m_impl->rpc.handleRpc(request, *m_impl);
    }

    bool IopEmulator::hasRpcServer(uint32_t sid) const noexcept
    {
        return m_impl->rpc.hasServer(sid);
    }

    void IopEmulator::onSifTransfer(const SifTransfer &transfer)
    {
        m_impl->idleUntil = 0;
        m_impl->rpc.onSifTransfer(transfer);
    }

    void IopEmulator::completeEeRpc(uint32_t completionToken,
                                    uint32_t endFunction,
                                    uint32_t endParameter,
                                    uint32_t endGp)
    {
        m_impl->idleUntil = 0;
        if (completionToken != 0u)
        {
            (void)m_impl->kernel.wakeExternal(completionToken);
        }
        if (endFunction != 0u)
        {
            m_impl->pendingGuestCallbacks.emplace(
                m_impl->totalCycles,
                Impl::ScheduledGuestCallback{endFunction, endGp, endParameter});
        }
    }

    uint32_t IopEmulator::allocateMemory(uint32_t size, uint32_t alignment)
    {
        return m_impl->memory.allocate(size, alignment);
    }

    bool IopEmulator::freeMemory(uint32_t address)
    {
        return m_impl->memory.freeAllocation(address);
    }

    bool IopEmulator::readMemory(uint32_t address, void *destination, size_t size) const
    {
        return isMemoryRange(address, size) &&
               m_impl->memory.readRam(address, destination, size);
    }

    bool IopEmulator::writeMemory(uint32_t address, const void *source, size_t size)
    {
        return isMemoryRange(address, size) &&
               m_impl->memory.writeRam(address, source, size);
    }

    bool IopEmulator::zeroMemory(uint32_t address, size_t size)
    {
        return isMemoryRange(address, size) &&
               m_impl->memory.zeroRam(address, size);
    }

    bool IopEmulator::isMemoryRange(uint32_t address, size_t size) const
    {
        const bool physicalSegment = address < IopMemory::RamSize;
        const bool cachedSegment = address >= 0x80000000u && address < 0x80200000u;
        const bool uncachedSegment = address >= 0xA0000000u && address < 0xA0200000u;
        if (!physicalSegment && !cachedSegment && !uncachedSegment)
            return false;
        const uint32_t physical = IopMemory::physicalAddress(address);
        return physical <= IopMemory::RamSize && size <= IopMemory::RamSize - physical;
    }

    uint64_t IopEmulator::cycles() const noexcept
    {
        return m_impl->totalCycles;
    }

    uint64_t IopEmulator::instructions() const noexcept
    {
        return m_impl->totalInstructions;
    }

    uint32_t IopEmulator::loadedModuleCount() const noexcept
    {
        return static_cast<uint32_t>(m_impl->modules.size());
    }

    uint32_t IopEmulator::threadCount() const noexcept
    {
        return static_cast<uint32_t>(m_impl->kernel.threadCount());
    }

    uint32_t IopEmulator::rpcServerCount() const noexcept
    {
        return static_cast<uint32_t>(m_impl->rpc.serverCount());
    }

}
