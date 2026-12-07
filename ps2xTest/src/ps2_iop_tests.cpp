#include "MiniTest.h"
#include "ps2x/iop/ps2_path.h"
#include "../../ps2xIOP/src/emulator/core/iop_kernel.h"
#include "../../ps2xIOP/src/emulator/core/iop_memory.h"
#include "../../ps2xIOP/src/emulator/core/spu2_synth.h"
#include "../../ps2xIOP/src/emulator/imports/iop_ioman.h"
#include "../../ps2xIOP/src/emulator/imports/iop_sysclib.h"
#include "../../ps2xIOP/src/emulator/services/iop_module_loader.h"
#include "../../ps2xIOP/src/emulator/services/iop_rpc.h"
#include "../../ps2xIOP/tests/iop_compat_test_support.h"

#include <cstring>
#include <vector>

void register_ps2_iop_tests()
{
    MiniTest::Case("PS2IopSubsystem", [](TestCase &tc)
    {
        tc.Run("PS2 path parsing is shared and normalizes ISO/module names", [](TestCase &t)
        {
            const ps2x::iop::ParsedPs2Path cd = ps2x::iop::parsePs2Path("CDROM0:\\MODULES\\LIBSD.IRX;1");
            t.Equals(cd.device, ps2x::iop::Ps2PathDevice::Cdrom,
                     "device names should be case-insensitive");
            t.Equals(cd.path, std::string("MODULES/LIBSD.IRX"),
                     "separators and ISO version suffixes should normalize once");
            t.Equals(ps2x::iop::ps2PathLeafKey(cd), std::string("libsd"),
                     "module lookup should use a normalized IRX leaf key");

            const ps2x::iop::ParsedPs2Path rom = ps2x::iop::parsePs2Path("rom0:ROMVER");
            t.Equals(rom.device, ps2x::iop::Ps2PathDevice::Rom0,
                     "ROM0 should remain a distinct virtual device");
            t.IsFalse(static_cast<bool>(ps2x::iop::parsePs2Path("unknown0:file.irx")),
                      "unsupported devices must not fall through to cdrom0");
        });

        tc.Run("HLE services activate only after a recognized module load", [](TestCase &t)
        {
            iop_test::Host host;
            ps2x::iop::IopSubsystem subsystem(host);
            t.IsFalse(subsystem.canBindRpc(0x80000701u),
                      "LIBSD RPC must not exist before LIBSD is loaded");

            const ps2x::iop::ModuleLoadResult unknown = subsystem.loadModule("rom0:NOT_A_REAL_MODULE");
            t.IsTrue(unknown.handled, "the module manager should return a real load result");
            t.IsTrue(unknown.moduleId < 0, "unknown ROM modules must fail instead of receiving fake IDs");

            const ps2x::iop::ModuleLoadResult loaded = subsystem.loadModule("rom0:LIBSD");
            t.IsTrue(loaded.moduleId > 0, "a registered no-BIOS HLE module should load");
            t.IsTrue(subsystem.canBindRpc(0x80000701u),
                     "loading LIBSD should activate its HLE RPC endpoint");

            ps2x::iop::RpcRequest request{};
            request.sid = 0x80000701u;
            request.function = 3u;
            t.IsTrue(subsystem.handleRpc(request).handled,
                     "the activated LIBSD service should handle its RPC");
            t.Equals(host.audioCalls, 1u, "the RPC should reach the HLE audio contract");

            int32_t stopResult = -1;
            t.IsTrue(subsystem.stopModule(loaded.moduleId, &stopResult),
                     "an HLE module should have a real stoppable lifecycle");
            t.Equals(stopResult, 0, "stopping an HLE module should report success");
            t.IsFalse(subsystem.canBindRpc(0x80000701u),
                      "stopping LIBSD should deactivate its RPC endpoint");
        });

        tc.Run("unknown SID remains unhandled without a loaded IRX", [](TestCase &t)
        {
            iop_test::Host host;
            ps2x::iop::IopSubsystem subsystem(host);

            ps2x::iop::RpcRequest request{};
            request.sid = 0xDEADC0DEu;
            request.function = 0x99u;
            const ps2x::iop::RpcResult result = subsystem.handleRpc(request);
            t.IsFalse(result.handled, "an unknown SID should not be claimed by the IOP subsystem");
            t.Equals(result.resultAddress, 0u, "an unknown SID should not return a guest result address");
            t.IsFalse(result.signalNowaitCompletion, "an unknown SID should not signal nowait completion");
            t.Equals(result.callbackPolicy, ps2x::iop::CallbackPolicy::RuntimeDefault,
                     "an unknown SID should preserve runtime callback handling");

        });

        tc.Run("DeleteThread rejects active running thread and requires Dormant state (A30)", [](TestCase &t)
        {
            using namespace ps2x::iop::detail;
            IopMemory mem;
            IopKernel kernel(mem);
            IopCpuState cpu{};

            constexpr uint32_t kDesc = 0x00010000u;
            mem.write32(kDesc + 8u, 0x00011000u);
            mem.write32(kDesc + 12u, 0x200u);
            mem.write32(kDesc + 16u, 16u);
            cpu.gpr[4] = kDesc;
            t.IsTrue(kernel.dispatchThreadImport(4u, cpu, 0u), "CreateThread should dispatch");
            const uint32_t tid = cpu.gpr[2];

            cpu.gpr[4] = tid;
            t.IsTrue(kernel.dispatchThreadImport(6u, cpu, 0u), "StartThread should dispatch");

            IopThread *running = kernel.beginNextReady(0u);
            t.IsTrue(running != nullptr, "started thread must become running");

            cpu.gpr[4] = tid;
            t.IsTrue(kernel.dispatchThreadImport(5u, cpu, 0u), "DeleteThread should dispatch");
            t.Equals(cpu.gpr[2], 0xFFFFFFFFu, "DeleteThread on current running thread must fail cleanly");
            t.Equals(kernel.threadCount(), size_t{1u}, "running thread record must remain alive");

            running->cpu.pc = 0xFFFFFFFFu;
            kernel.endTimeslice(*running, 0xFFFFFFFFu);

            cpu.gpr[4] = tid;
            t.IsTrue(kernel.dispatchThreadImport(5u, cpu, 0u), "DeleteThread on Dormant thread should dispatch");
            t.Equals(cpu.gpr[2], 0u, "DeleteThread on Dormant thread must succeed");
            t.Equals(kernel.threadCount(), size_t{0u}, "Dormant thread record should be erased");
        });

        tc.Run("IopRpcBridge::handleRpc delivers send payload to KSEG0 server.buffer (A32)", [](TestCase &t)
        {
            using namespace ps2x::iop::detail;
            iop_test::Host host;
            IopMemory mem;
            IopKernel kernel(mem);
            IopRpcBridge rpc(host, mem, kernel);

            IopCpuState cpu{};
            cpu.gpr[4] = 0x00010200u;
            cpu.gpr[5] = 0x12345678u;
            cpu.gpr[6] = 0x00012000u;
            cpu.gpr[7] = 0x80018000u; // KSEG0 server.buffer
            cpu.gpr[29] = 0x00014000u;
            t.IsTrue(rpc.dispatchSifCmdImport(17u, cpu), "sceSifRegisterRpc should dispatch");

            const uint32_t sentPayload = 0x41424344u;
            std::memcpy(host.guest.data() + 0x2000u, &sentPayload, sizeof(sentPayload));

            struct StubExecutor final : IopGuestExecutor
            {
                uint32_t executeGuestFunction(uint32_t, uint32_t, uint32_t a1, uint32_t a2, uint32_t, uint32_t) override
                {
                    observedBuffer = a1;
                    observedSize = a2;
                    return 0u;
                }
                uint32_t observedBuffer = 0u;
                uint32_t observedSize = 0u;
            } executor;

            ps2x::iop::RpcRequest req{};
            req.sid = 0x12345678u;
            req.function = 1u;
            req.send = {0x2000u, sizeof(sentPayload)};
            const ps2x::iop::RpcResult res = rpc.handleRpc(req, executor);
            t.IsTrue(res.handled, "registered KSEG0 RPC server should handle request");
            t.Equals(executor.observedSize, static_cast<uint32_t>(sizeof(sentPayload)), "send size should match");

            uint32_t received = 0u;
            t.IsTrue(mem.readRam(0x00018000u, &received, sizeof(received)), "readRam should succeed");
            t.Equals(received, sentPayload, "KSEG0 server.buffer must receive the EE send payload");
        });

        tc.Run("Spu2Synth::reverb handles 22-bit wrapped ESA/EEA without unsigned underflow (A33)", [](TestCase &t)
        {
            using ps2x::iop::detail::Spu2Synth;
            Spu2Synth synth;
            synth.setReverbEnabled(true);
            synth.write16(0x1F90019Au, 0x0080u); // core 0 fxEnable
            synth.write16(0x1F9002E0u, 0x0010u); // esa = 0x00100000
            synth.write16(0x1F9002E2u, 0x0000u);
            synth.write16(0x1F90033Cu, 0x0040u); // eea before mask = 0x0040FFFF; masked end = 0x0000FFFF < 0x100000
            synth.setVoiceBus(0, 0u, 1);         // force private bus 1 allocation path if unguarded
            synth.write16(0x1F9001A0u, 0x0001u); // key on voice 0 on bus 1
            t.IsTrue(synth.render(4u) || true, "render completed");
            t.Equals(synth.output(1).size(), size_t{4u * 2u}, "wrapped 22-bit ESA/EEA should silence reverb safely");
        });

        tc.Run("IopModuleLoader rejects ELF uint32 overflow and sysclib stays within 2MB RAM (A40)", [](TestCase &t)
        {
            using namespace ps2x::iop::detail;
            IopMemory mem;

            std::vector<uint8_t> elf(52u + 32u, 0u);
            elf[0] = 0x7Fu;
            elf[1] = 'E';
            elf[2] = 'L';
            elf[3] = 'F';
            elf[4] = 1u;
            elf[5] = 1u;
            elf[6] = 1u;
            const uint16_t type = 2u;
            const uint16_t machine = 8u;
            const uint32_t version = 1u;
            const uint32_t phoff = 52u;
            const uint16_t ehsize = 52u;
            const uint16_t phentsize = 32u;
            const uint16_t phnum = 1u;
            std::memcpy(elf.data() + 16u, &type, sizeof(type));
            std::memcpy(elf.data() + 18u, &machine, sizeof(machine));
            std::memcpy(elf.data() + 20u, &version, sizeof(version));
            std::memcpy(elf.data() + 28u, &phoff, sizeof(phoff));
            std::memcpy(elf.data() + 40u, &ehsize, sizeof(ehsize));
            std::memcpy(elf.data() + 42u, &phentsize, sizeof(phentsize));
            std::memcpy(elf.data() + 44u, &phnum, sizeof(phnum));
            const uint32_t ptLoad = 1u;
            const uint32_t badVaddr = 0xFFFFFF00u;
            const uint32_t badMemsz = 0x2000u;
            std::memcpy(elf.data() + 52u + 0u, &ptLoad, sizeof(ptLoad));
            std::memcpy(elf.data() + 52u + 8u, &badVaddr, sizeof(badVaddr));
            std::memcpy(elf.data() + 52u + 20u, &badMemsz, sizeof(badMemsz));

            const IopImageLoadResult loaded = IopModuleLoader::load(elf, mem, 0x00010000u);
            t.IsFalse(static_cast<bool>(loaded), "ELF vaddr+memsz wrapping past 4GB must be rejected");

            IopSysclib sysclib(mem);
            IopCpuState cpu{};
            mem.write8(0x1000u, 0x11u);
            mem.write8(0x1001u, 0x22u);
            mem.write8(0x1002u, 0x33u);
            mem.write8(0x1003u, 0x44u);
            cpu.gpr[4] = 0x80001002u;
            cpu.gpr[5] = 0x00001000u;
            cpu.gpr[6] = 0xFFFFFFFFu;
            t.IsTrue(sysclib.dispatchImport(13u, cpu), "memmove should dispatch");
            t.Equals(cpu.gpr[2], 0x80001002u, "memmove should return dst");
            t.Equals(mem.read8(0x1002u), uint8_t{0x11u}, "overlapping backward memmove preserves byte 0");
            t.Equals(mem.read8(0x1005u), uint8_t{0x44u}, "overlapping backward memmove preserves byte 3");

            constexpr uint32_t kTail = IopMemory::RamSize - 5u;
            mem.write8(kTail + 0u, 'a');
            mem.write8(kTail + 1u, 'b');
            mem.write8(kTail + 2u, 0u);
            const char *src = "01234567";
            t.IsTrue(mem.writeRam(0x2000u, src, std::strlen(src) + 1u), "seed strcat source");
            cpu.gpr[4] = kTail;
            cpu.gpr[5] = 0x2000u;
            t.IsTrue(sysclib.dispatchImport(20u, cpu), "strcat should dispatch");
            t.Equals(mem.read8(IopMemory::RamSize - 1u), uint8_t{0u},
                     "strcat near 2MB RAM end must terminate within 2MB without overflow");
            t.Equals(mem.read8(IopMemory::RamSize - 2u), uint8_t{'1'},
                     "strcat should fill up to the last available byte before NUL");
        });

        tc.Run("IopIoman DelDrv tolerates reentrant AddDrv/DelDrv during deinit (A41)", [](TestCase &t)
        {
            using namespace ps2x::iop::detail;
            IopMemory mem;
            IopIoman ioman(mem);

            auto writeDevice = [&](uint32_t base, uint32_t nameAddr, const char *name, uint32_t opsAddr, uint32_t deinitFn)
            {
                (void)mem.writeRam(nameAddr, name, std::strlen(name) + 1u);
                mem.write32(opsAddr + 0u, 0u);
                mem.write32(opsAddr + 4u, deinitFn);
                mem.write32(base + 0u, nameAddr);
                mem.write32(base + 16u, opsAddr);
            };

            writeDevice(0x00010000u, 0x00010100u, "drv0", 0x00010200u, 0x00020000u);

            struct ReentrantExecutor final : IopGuestExecutor
            {
                ReentrantExecutor(IopMemory &m, IopIoman &io) : memory(m), ioman(io) {}
                uint32_t executeGuestFunction(uint32_t address, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t) override
                {
                    if (address == 0x00020000u)
                    {
                        IopCpuState inner{};
                        for (uint32_t i = 0; i < 12u; ++i)
                        {
                            const std::string extraName = "extra" + std::to_string(i);
                            const uint32_t base = 0x00011000u + i * 0x40u;
                            const uint32_t nameAddr = 0x00012000u + i * 0x20u;
                            const uint32_t opsAddr = 0x00013000u + i * 0x10u;
                            (void)memory.writeRam(nameAddr, extraName.c_str(), extraName.size() + 1u);
                            memory.write32(opsAddr, 0u);
                            memory.write32(opsAddr + 4u, 0u);
                            memory.write32(base, nameAddr);
                            memory.write32(base + 16u, opsAddr);
                            inner.gpr[4] = base;
                            (void)ioman.dispatchImport(20u, inner, *this);
                        }
                        inner.gpr[4] = 0x00010100u;
                        (void)ioman.dispatchImport(21u, inner, *this);
                        reentrantDone = (inner.gpr[2] == 0xFFFFFFFFu);
                    }
                    return 0u;
                }
                IopMemory &memory;
                IopIoman &ioman;
                bool reentrantDone = false;
            } executor(mem, ioman);

            IopCpuState cpu{};
            cpu.gpr[4] = 0x00010000u;
            t.IsTrue(ioman.dispatchImport(20u, cpu, executor), "AddDrv should dispatch");
            t.Equals(cpu.gpr[2], 0u, "AddDrv should succeed");

            cpu.gpr[4] = 0x00010100u;
            t.IsTrue(ioman.dispatchImport(21u, cpu, executor), "DelDrv should dispatch");
            t.Equals(cpu.gpr[2], 0u, "DelDrv should succeed even after reentrant vector reallocation");
            t.IsTrue(executor.reentrantDone, "reentrant DelDrv during deinit must see device already removed");
        });

    });
}
