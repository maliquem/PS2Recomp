#include "MiniTest.h"
#include "ps2recomp/code_generator.h"
#include "ps2recomp/instructions.h"
#include "ps2recomp/r5900_decoder.h"
#include "ps2recomp/types.h"
#include "ps2_runtime.h"
#include "runtime/ps2_memory.h"
#include "ps2_syscalls.h"
#include "ps2_stubs.h"
#include "runtime/gs/gs_frontend.h"
#include "runtime/ee_scheduler.h"
#include "runtime/gs/ps2_gs_psmct32.h"
#include "ps2_runtime_macros.h"
#include "Stubs/MPEG.h"
#include "Stubs/CD.h"
#include "Stubs/Audio.h"
#include "Stubs/GS.h"
#include "Stubs/VU.h"
#include "ps2_postprocess.h"
#include "ps2x/state_archive.h"
#include "runtime/gs/gs_vulkan_backend.h"
#include "../../ps2xRuntime/src/lib/host/ps2_smooth_motion.h"
#include "../../ps2xRuntime/src/lib/host/ps2_vk_presenter.h"

#include <atomic>
#include <cstdint>
#include <cstring>
#include <exception>
#include <string>
#include <thread>
#include <vector>

using namespace ps2recomp;
using namespace ps2_syscalls;

namespace
{
    constexpr uint32_t COP0_CAUSE_BD = 0x80000000u;
    constexpr uint32_t COP0_CAUSE_EXCCODE_MASK = 0x0000007Cu;
    constexpr uint32_t COP0_STATUS_EXL = 0x00000002u;
    constexpr uint32_t COP0_STATUS_BEV = 0x00400000u;
    constexpr uint32_t EXCEPTION_VECTOR_GENERAL = 0x80000080u;
    constexpr uint32_t EXCEPTION_VECTOR_BOOT = 0xBFC00200u;

    constexpr int KE_OK = 0;

    void setRegU32(R5900Context &ctx, int reg, uint32_t value)
    {
        ctx.r[reg] = _mm_set_epi64x(0, static_cast<int64_t>(value));
    }

    int32_t getRegS32(const R5900Context &ctx, int reg)
    {
        return static_cast<int32_t>(::getRegU32(&ctx, reg));
    }

    uint32_t makeVifCmd(uint8_t opcode, uint8_t num, uint16_t imm)
    {
        return (static_cast<uint32_t>(opcode) << 24) |
               (static_cast<uint32_t>(num) << 16) |
               static_cast<uint32_t>(imm);
    }

    uint32_t makeVuLq(uint8_t dest, uint8_t targetVf, uint8_t baseVi, int16_t imm)
    {
        return (static_cast<uint32_t>(dest & 0xFu) << 21) |
               (static_cast<uint32_t>(targetVf & 0x1Fu) << 16) |
               (static_cast<uint32_t>(baseVi & 0x1Fu) << 11) |
               (static_cast<uint32_t>(imm) & 0x7FFu);
    }

    uint32_t makeVuSq(uint8_t dest, uint8_t sourceVf, uint8_t baseVi, int16_t imm)
    {
        return (0x01u << 25) |
               (static_cast<uint32_t>(dest & 0xFu) << 21) |
               (static_cast<uint32_t>(baseVi & 0x1Fu) << 16) |
               (static_cast<uint32_t>(sourceVf & 0x1Fu) << 11) |
               (static_cast<uint32_t>(imm) & 0x7FFu);
    }

    uint32_t makeVuAdd(uint8_t dest, uint8_t fd, uint8_t fs, uint8_t ft)
    {
        return (static_cast<uint32_t>(dest & 0xFu) << 21) |
               (static_cast<uint32_t>(ft & 0x1Fu) << 16) |
               (static_cast<uint32_t>(fs & 0x1Fu) << 11) |
               (static_cast<uint32_t>(fd & 0x1Fu) << 6) |
               0x28u;
    }

    uint32_t makeVuIaddiu(uint8_t it, uint8_t is, int16_t immediate)
    {
        return (0x08u << 25) |
               (static_cast<uint32_t>(it & 0xFu) << 16) |
               (static_cast<uint32_t>(is & 0xFu) << 11) |
               (static_cast<uint32_t>(immediate) & 0x7FFu);
    }

    uint32_t makeVuLowerSpecial(uint8_t specialOp, uint8_t is,
                                uint8_t it = 0u, uint8_t dest = 0u)
    {
        return (0x40u << 25) |
               (static_cast<uint32_t>(dest & 0xFu) << 21) |
               (static_cast<uint32_t>(it & 0x1Fu) << 16) |
               (static_cast<uint32_t>(is & 0x1Fu) << 11) |
               (static_cast<uint32_t>(specialOp & 0x7Cu) << 4) |
               static_cast<uint32_t>(specialOp & 0x3u) |
               0x3Cu;
    }

    void writeVuInstructionPair(uint8_t *code, uint32_t pc, uint32_t lower, uint32_t upper)
    {
        std::memcpy(code + pc, &lower, sizeof(lower));
        std::memcpy(code + pc + sizeof(lower), &upper, sizeof(upper));
    }

    uint64_t packVuInstructionPair(uint32_t lower, uint32_t upper)
    {
        return static_cast<uint64_t>(lower) |
               (static_cast<uint64_t>(upper) << 32);
    }

    bool hasSignedRdWrite(const std::string &generated, uint8_t rd)
    {
        if (rd == 0u)
        {
            return false;
        }

        const std::string needle = "SET_GPR_S32(ctx, " + std::to_string(rd) + ",";
        return generated.find(needle) != std::string::npos;
    }

    uint32_t frameOffsetBytes(uint32_t x, uint32_t y, uint32_t fbw)
    {
        return GSPSMCT32::addrPSMCT32(0u, (fbw != 0u) ? fbw : 1u, x, y);
    }

    void testResumeOwnerFallbackHandler(uint8_t *, R5900Context *ctx, PS2Runtime *)
    {
        if (ctx)
        {
            setRegU32(*ctx, 2, 0x00ABC123u);
            ctx->pc = 0u;
        }
    }

    void testResumeNextFunctionHandler(uint8_t *, R5900Context *ctx, PS2Runtime *)
    {
        if (ctx)
        {
            setRegU32(*ctx, 2, 0x00555555u);
            ctx->pc = 0u;
        }
    }

    void testGuestBranchImplicitReturnHandler(uint8_t *, R5900Context *ctx, PS2Runtime *)
    {
        if (ctx)
        {
            setRegU32(*ctx, 2, 0x00FACE42u);
            // Leave ctx->pc at the entry point. dispatchGuestBranch should convert
            // unchanged call PC into the supplied fallthrough PC for call-like edges.
        }
    }

    void testGuestBranchTransferHandler(uint8_t *, R5900Context *ctx, PS2Runtime *)
    {
        if (ctx)
        {
            setRegU32(*ctx, 2, 0x00BEEFu);
            ctx->pc = 0x33330000u;
        }
    }

    std::atomic<uint32_t> gGuestJumpTargetCount{0u};

    void testGuestJumpTargetHandler(uint8_t *, R5900Context *, PS2Runtime *)
    {
        gGuestJumpTargetCount.fetch_add(1u, std::memory_order_relaxed);
    }

    std::atomic<uint32_t> gMpegStreamCallbackCount{0u};
    std::atomic<uint32_t> gMpegStreamCallbackMpeg{0u};
    std::atomic<uint32_t> gMpegStreamCallbackType{0u};
    std::atomic<uint32_t> gMpegStreamCallbackDataAddr{0u};
    std::atomic<uint32_t> gMpegStreamCallbackLen{0u};
    std::atomic<uint32_t> gMpegStreamCallbackUserData{0u};
    std::array<uint8_t, 16> gMpegStreamCallbackPayload{};
    constexpr uint32_t kMpegCallbackStopPc = 0x00124FF0u;
    std::atomic<int32_t> gMpegWaitResult{-999};
    std::atomic<uint32_t> gMpegWaitStage{0u};
    std::atomic<uint32_t> gMpegNoDuplicateStage{0u};
    std::atomic<uint32_t> gMpegNoDuplicateProducerStage{0u};

    constexpr uint32_t kMpegWaitMainPc = 0x00125000u;
    constexpr uint32_t kMpegWaitResumePc = 0x00125010u;
    constexpr uint32_t kMpegWaitProducerPc = 0x00125020u;
    constexpr uint32_t kMpegWaitHandle = 0x00123000u;
    constexpr uint32_t kMpegWaitImage = 0x00130000u;
    constexpr uint32_t kMpegNoDuplicateMainPc = 0x00125030u;
    constexpr uint32_t kMpegNoDuplicateResumePc = 0x00125040u;
    constexpr uint32_t kMpegNoDuplicateProducerPc = 0x00125050u;
    constexpr uint32_t kMpegNoDuplicateHandle = 0x00124000u;
    constexpr uint32_t kMpegNoDuplicateImage = 0x00131000u;
    constexpr uint32_t kIpuInitMainPc = 0x00125100u;
    constexpr uint32_t kIpuInitResumePc = 0x00125104u;
    constexpr uint32_t kIpuSetD4Pc = 0x00126428u;
    std::atomic<uint32_t> gIpuSetD4Hits{0u};
    std::atomic<uint32_t> gIpuSetD4Argument{0u};
    std::atomic<int32_t> gIpuInitResult{-999};

    void testIpuSetD4(uint8_t *, R5900Context *ctx, PS2Runtime *)
    {
        gIpuSetD4Hits.fetch_add(1u, std::memory_order_acq_rel);
        gIpuSetD4Argument.store(::getRegU32(ctx, 4), std::memory_order_release);
        ctx->pc = 0u;
    }

    void testIpuInitMain(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        ctx->pc = kIpuInitResumePc;
        ps2_stubs::sceIpuInit(rdram, ctx, runtime);
    }

    void testIpuInitResume(uint8_t *, R5900Context *ctx, PS2Runtime *runtime)
    {
        gIpuInitResult.store(getRegS32(*ctx, 2), std::memory_order_release);
        ctx->pc = 0u;
        runtime->requestStop();
    }

    void testMpegWaitMain(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        gMpegWaitStage.store(1u, std::memory_order_release);
        setRegU32(*ctx, 4, kMpegWaitHandle);
        setRegU32(*ctx, 5, kMpegWaitImage);
        ctx->pc = kMpegWaitResumePc;
        ps2_stubs::sceMpegGetPicture(rdram, ctx, runtime);
    }

    void testMpegWaitResume(uint8_t *, R5900Context *ctx, PS2Runtime *runtime)
    {
        gMpegWaitStage.store(3u, std::memory_order_release);
        gMpegWaitResult.store(static_cast<int32_t>(::getRegU32(ctx, 2)), std::memory_order_release);
        ctx->pc = 0u;
        runtime->requestStop();
    }

    void testStopAfterMpegCallback(uint8_t *, R5900Context *ctx, PS2Runtime *runtime)
    {
        ctx->pc = 0u;
        runtime->requestStop();
    }

    void testMpegWaitProducer(uint8_t *, R5900Context *ctx, PS2Runtime *runtime)
    {
        gMpegWaitStage.store(2u, std::memory_order_release);
        ps2_stubs::notifyMpegCdStreamEof(runtime);
        ctx->pc = 0u;
    }

    void testMpegNoDuplicateMain(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        setRegU32(*ctx, 4, kMpegNoDuplicateHandle);
        setRegU32(*ctx, 5, kMpegNoDuplicateImage);
        ps2_stubs::sceMpegGetPicture(rdram, ctx, runtime);

        gMpegNoDuplicateStage.store(1u, std::memory_order_release);
        ctx->pc = kMpegNoDuplicateResumePc;
        ps2_stubs::sceMpegGetPicture(rdram, ctx, runtime);

        gMpegNoDuplicateStage.store(4u, std::memory_order_release);
        ctx->pc = 0u;
        runtime->requestStop();
    }

    void testMpegNoDuplicateResume(uint8_t *, R5900Context *ctx, PS2Runtime *runtime)
    {
        gMpegNoDuplicateStage.store(3u, std::memory_order_release);
        ctx->pc = 0u;
        runtime->requestStop();
    }

    void testMpegNoDuplicateProducer(uint8_t *, R5900Context *ctx, PS2Runtime *runtime)
    {
        gMpegNoDuplicateProducerStage.store(
            gMpegNoDuplicateStage.load(std::memory_order_acquire),
            std::memory_order_release);
        gMpegNoDuplicateStage.store(2u, std::memory_order_release);
        ps2_stubs::notifyMpegCdStreamEof(runtime);
        ctx->pc = 0u;
    }

    void testRecordMpegStreamCallback(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        if (!rdram || !ctx)
        {
            return;
        }

        const uint32_t cbData = ::getRegU32(ctx, 5);
        uint32_t type = 0u;
        uint32_t dataAddr = 0u;
        uint32_t len = 0u;
        std::memcpy(&type, rdram + cbData + 0x00u, sizeof(type));
        std::memcpy(&dataAddr, rdram + cbData + 0x08u, sizeof(dataAddr));
        std::memcpy(&len, rdram + cbData + 0x0Cu, sizeof(len));

        gMpegStreamCallbackMpeg.store(::getRegU32(ctx, 4), std::memory_order_release);
        gMpegStreamCallbackType.store(type, std::memory_order_release);
        gMpegStreamCallbackDataAddr.store(dataAddr, std::memory_order_release);
        gMpegStreamCallbackLen.store(len, std::memory_order_release);
        gMpegStreamCallbackUserData.store(::getRegU32(ctx, 6), std::memory_order_release);
        if (dataAddr < PS2_RAM_SIZE && len <= PS2_RAM_SIZE - dataAddr)
            std::memcpy(gMpegStreamCallbackPayload.data(), rdram + dataAddr,
                        std::min<size_t>(len, gMpegStreamCallbackPayload.size()));
        gMpegStreamCallbackCount.fetch_add(1u, std::memory_order_acq_rel);
        ctx->pc = 0u;
        runtime->requestStop();
    }

}

void register_ps2_runtime_expansion_tests()
{
    MiniTest::Case("PS2RuntimeExpansion", [](TestCase &tc)
    {
        tc.Run("differential decoder/codegen gpr-write contract for MULT and DIV families", [](TestCase &t)
        {
            R5900Decoder decoder;
            CodeGenerator generator({}, {});

            const struct
            {
                const char *name;
                uint32_t raw;
            } cases[] = {
                {"MULT rd!=0", (OPCODE_SPECIAL << 26) | (4u << 21) | (5u << 16) | (3u << 11) | SPECIAL_MULT},
                {"MULT rd==0", (OPCODE_SPECIAL << 26) | (4u << 21) | (5u << 16) | (0u << 11) | SPECIAL_MULT},
                {"DIV rd!=0", (OPCODE_SPECIAL << 26) | (6u << 21) | (7u << 16) | (9u << 11) | SPECIAL_DIV},
                {"MMI MULT1 rd!=0", (OPCODE_MMI << 26) | (8u << 21) | (9u << 16) | (10u << 11) | MMI_MULT1},
                {"MMI DIV1 rd!=0", (OPCODE_MMI << 26) | (8u << 21) | (9u << 16) | (10u << 11) | MMI_DIV1},
            };

            for (size_t i = 0; i < std::size(cases); ++i)
            {
                const Instruction inst = decoder.decodeInstruction(0x1000u + static_cast<uint32_t>(i * 4u), cases[i].raw);
                const std::string generated = generator.translateInstruction(inst);
                const bool emittedRdWrite = hasSignedRdWrite(generated, inst.rd);

                t.Equals(emittedRdWrite, inst.modificationInfo.modifiesGPR,
                         std::string("decoder/codegen mismatch for ") + cases[i].name);
                t.IsTrue(inst.modificationInfo.modifiesControl,
                         std::string("HI/LO control side-effect missing for ") + cases[i].name);
            }
        });

        tc.Run("lookupFunction rejects internal resume PCs without exact registration", [](TestCase &t)
        {
            PS2Runtime runtime;
            runtime.setMissingFunctionPolicy(PS2Runtime::MissingFunctionPolicy::Stop);
            runtime.registerFunction(0x1000u, &testResumeOwnerFallbackHandler);
            runtime.registerFunction(0x1100u, &testResumeNextFunctionHandler);

            R5900Context ctx{};
            ctx.pc = 0x1010u;
            auto fn = runtime.lookupFunction(ctx.pc);
            fn(nullptr, &ctx, &runtime);

            t.Equals(::getRegU32(&ctx, 2), 0u,
                     "unregistered resume PC should not alias to the nearest owner");
            t.IsTrue(runtime.isStopRequested(),
                     "missing exact dispatch target should request runtime stop");
        });

        tc.Run("lookupFunction rejects final-function PCs inside code regions without exact registration", [](TestCase &t)
        {
            PS2Runtime runtime;
            runtime.setMissingFunctionPolicy(PS2Runtime::MissingFunctionPolicy::Stop);
            runtime.memory().registerCodeRegion(0x2000u, 0x2100u);
            runtime.registerFunction(0x2000u, &testResumeOwnerFallbackHandler);

            R5900Context ctx{};
            ctx.pc = 0x2010u;
            auto fn = runtime.lookupFunction(ctx.pc);
            fn(nullptr, &ctx, &runtime);

            t.Equals(::getRegU32(&ctx, 2), 0u,
                     "code-region membership alone should not alias to the previous function");
            t.IsTrue(runtime.isStopRequested(),
                     "missing exact final-function target should request runtime stop");
        });

        tc.Run("dispatchGuestBranch call normalizes unchanged callee PC to fallthrough", [](TestCase &t)
        {
            PS2Runtime runtime;
            runtime.registerFunction(0x3000u, &testGuestBranchImplicitReturnHandler);

            R5900Context ctx{};
            ctx.pc = 0x2000u;

            const bool returnedToFallthrough = runtime.dispatchGuestBranch(
                nullptr,
                &ctx,
                0x3000u,
                0x2000u,
                0x2008u,
                PS2Runtime::GuestBranchKind::IndirectCall,
                "test-jalr");

            t.IsTrue(returnedToFallthrough,
                     "call-like dispatch should report true when it resumes at fallthrough");
            t.Equals(ctx.pc, 0x2008u,
                     "unchanged callee PC should be converted to call fallthrough");
            t.Equals(::getRegU32(&ctx, 2), 0x00FACE42u,
                     "callee should still execute normally");
        });

        tc.Run("dispatchGuestBranch jump returns to central dispatcher without nesting", [](TestCase &t)
        {
            PS2Runtime runtime;
            runtime.registerFunction(0x3400u, &testGuestJumpTargetHandler);
            gGuestJumpTargetCount.store(0u, std::memory_order_relaxed);

            R5900Context ctx{};
            ctx.pc = 0x2000u;

            const bool continuedInCaller = runtime.dispatchGuestBranch(
                nullptr,
                &ctx,
                0x3400u,
                0x2000u,
                0u,
                PS2Runtime::GuestBranchKind::IndirectJump,
                "test-jr");

            t.IsFalse(continuedInCaller,
                      "jump should stop the current generated wrapper");
            t.Equals(gGuestJumpTargetCount.load(std::memory_order_relaxed), 0u,
                     "jump target must not execute on a nested host stack frame");
            t.Equals(ctx.pc, 0x3400u,
                     "central dispatcher should receive the exact jump target");
        });

        tc.Run("dispatchGuestBranch call returns false when callee transfers elsewhere", [](TestCase &t)
        {
            PS2Runtime runtime;
            runtime.registerFunction(0x3100u, &testGuestBranchTransferHandler);

            R5900Context ctx{};
            ctx.pc = 0x2000u;

            const bool returnedToFallthrough = runtime.dispatchGuestBranch(
                nullptr,
                &ctx,
                0x3100u,
                0x2000u,
                0x2008u,
                PS2Runtime::GuestBranchKind::IndirectCall,
                "test-jalr-transfer");

            t.IsFalse(returnedToFallthrough,
                      "call-like dispatch should stop caller flow when callee transfers elsewhere");
            t.Equals(ctx.pc, 0x33330000u,
                     "callee transfer PC should be preserved");
        });

        tc.Run("dispatchGuestBranch rejects missing exact targets", [](TestCase &t)
        {
            PS2Runtime runtime;
            runtime.setMissingFunctionPolicy(PS2Runtime::MissingFunctionPolicy::Stop);
            runtime.registerFunction(0x3200u, &testGuestBranchImplicitReturnHandler);

            R5900Context ctx{};
            ctx.pc = 0x2000u;

            const bool returnedToFallthrough = runtime.dispatchGuestBranch(
                nullptr,
                &ctx,
                0x3210u,
                0x2000u,
                0x2008u,
                PS2Runtime::GuestBranchKind::IndirectCall,
                "test-missing");

            t.IsFalse(returnedToFallthrough,
                      "missing target should not resume caller flow");
            t.IsTrue(runtime.isStopRequested(),
                     "missing exact target should request runtime stop");
            t.Equals(ctx.pc, 0x3210u,
                     "missing target should remain visible in ctx->pc for diagnostics");
        });

        tc.Run("ContinueToTarget unwinds a missing call without skipping it", [](TestCase &t)
        {
            PS2Runtime runtime;
            runtime.setMissingFunctionPolicy(
                PS2Runtime::MissingFunctionPolicy::ContinueToTarget);

            R5900Context ctx{};
            ctx.pc = 0x2000u;

            const bool continuedInCaller = runtime.dispatchGuestBranch(
                nullptr,
                &ctx,
                0x3210u,
                0x2000u,
                0x2008u,
                PS2Runtime::GuestBranchKind::IndirectCall,
                "test-missing-unwind");

            t.IsFalse(continuedInCaller,
                      "ContinueToTarget must unwind the generated caller");
            t.Equals(ctx.pc, 0x3210u,
                     "the unresolved target should remain visible to the dispatcher");
            t.IsFalse(runtime.isStopRequested(),
                      "ContinueToTarget should remain a non-stopping debug policy");
        });

        tc.Run("MPEG init and callback stubs return success instead of TODO errors", [](TestCase &t)
        {
            std::vector<uint8_t> rdram(PS2_RAM_SIZE, 0u);
            ps2_stubs::resetMpegStubState();

            R5900Context initCtx{};
            ps2_stubs::sceMpegInit(rdram.data(), &initCtx, nullptr);
            t.Equals(getRegS32(initCtx, 2), 0,
                     "sceMpegInit should succeed so games can continue through movie setup");

            R5900Context addCtx0{};
            setRegU32(addCtx0, 4, 0x00123000u);
            setRegU32(addCtx0, 5, 1u);
            setRegU32(addCtx0, 6, 0x00124000u);
            setRegU32(addCtx0, 7, 0u);
            ps2_stubs::sceMpegAddCallback(rdram.data(), &addCtx0, nullptr);
            t.Equals(getRegS32(addCtx0, 2), 1,
                     "first sceMpegAddCallback should hand back a non-error callback handle");

            R5900Context addCtx1{};
            setRegU32(addCtx1, 4, 0x00123000u);
            setRegU32(addCtx1, 5, 2u);
            setRegU32(addCtx1, 6, 0x00124010u);
            setRegU32(addCtx1, 7, 0u);
            ps2_stubs::sceMpegAddCallback(rdram.data(), &addCtx1, nullptr);
            t.Equals(getRegS32(addCtx1, 2), 2,
                     "subsequent sceMpegAddCallback calls should keep succeeding");

            R5900Context reinitCtx{};
            ps2_stubs::sceMpegInit(rdram.data(), &reinitCtx, nullptr);

            R5900Context addAfterReinit{};
            setRegU32(addAfterReinit, 4, 0x00123000u);
            setRegU32(addAfterReinit, 5, 3u);
            setRegU32(addAfterReinit, 6, 0x00124020u);
            setRegU32(addAfterReinit, 7, 0u);
            ps2_stubs::sceMpegAddCallback(rdram.data(), &addAfterReinit, nullptr);
            t.Equals(getRegS32(addAfterReinit, 2), 1,
                     "sceMpegInit should reset MPEG callback bookkeeping between runs");
        });

        tc.Run("sceMpegDemuxPssRing dispatches registered video and audio stream callbacks", [](TestCase &t)
        {
            PS2Runtime runtime;
            std::vector<uint8_t> rdram(PS2_RAM_SIZE, 0u);
            ps2_stubs::resetMpegStubState();

            constexpr uint32_t kMpegAddr = 0x00123000u;
            constexpr uint32_t kCallbackEntry = 0x00124000u;
            constexpr uint32_t kVideoUserData = 0x11223344u;
            constexpr uint32_t kAudioUserData = 0x55667788u;
            constexpr uint32_t kVideoPacketAddr = 0x00128000u;
            constexpr uint32_t kAudioPacketAddr = 0x00129000u;

            runtime.registerFunction(kCallbackEntry, &testRecordMpegStreamCallback);
            runtime.registerFunction(kMpegCallbackStopPc, &testStopAfterMpegCallback);
            auto prepareCallbackDispatch = [&]()
            {
                R5900Context idleContext{};
                idleContext.pc = kMpegCallbackStopPc;
                runtime.eeScheduler().reset(rdram.data(), idleContext);
            };

            auto registerGenericCallback = [&](uint32_t callbackType, uint32_t userData)
            {
                R5900Context addCtx{};
                setRegU32(addCtx, 4, kMpegAddr);
                setRegU32(addCtx, 5, callbackType);
                setRegU32(addCtx, 6, kCallbackEntry);
                setRegU32(addCtx, 7, userData);
                ps2_stubs::sceMpegAddCallback(rdram.data(), &addCtx, &runtime);
            };

            auto registerStreamCallback = [&](uint32_t streamType, uint32_t userData)
            {
                R5900Context addCtx{};
                setRegU32(addCtx, 4, kMpegAddr);
                setRegU32(addCtx, 5, streamType);
                setRegU32(addCtx, 6, 0u);
                setRegU32(addCtx, 7, kCallbackEntry);
                setRegU32(addCtx, 8, userData);
                ps2_stubs::sceMpegAddStrCallback(rdram.data(), &addCtx, &runtime);
            };

            auto writePesPacket = [&](uint32_t addr, uint8_t streamId, const std::vector<uint8_t> &payload)
            {
                const uint16_t packetLen = static_cast<uint16_t>(payload.size() + 3u);
                std::vector<uint8_t> packet = {
                    0x00u, 0x00u, 0x01u, streamId,
                    static_cast<uint8_t>(packetLen >> 8u),
                    static_cast<uint8_t>(packetLen & 0xFFu),
                    0x80u, 0x00u, 0x00u};
                packet.insert(packet.end(), payload.begin(), payload.end());
                std::memcpy(rdram.data() + addr, packet.data(), packet.size());
                return static_cast<uint32_t>(packet.size());
            };

            registerGenericCallback(0u, 0xDEAD0000u);
            registerGenericCallback(2u, 0xDEAD0002u);
            registerStreamCallback(0u, kVideoUserData);
            registerStreamCallback(2u, kAudioUserData);
            registerStreamCallback(4u, kAudioUserData);

            const std::vector<uint8_t> videoPayload = {
                0x00u, 0x00u, 0x01u, 0xB3u, 0x14u, 0x00u, 0xF0u, 0x13u};
            const uint32_t videoPacketSize = writePesPacket(kVideoPacketAddr, 0xE0u, videoPayload);
            ps2_stubs::notifyMpegCdStreamDataProduced(videoPacketSize, false);

            gMpegStreamCallbackCount.store(0u, std::memory_order_release);
            prepareCallbackDispatch();
            R5900Context videoDemuxCtx{};
            setRegU32(videoDemuxCtx, 4, kMpegAddr);
            setRegU32(videoDemuxCtx, 5, kVideoPacketAddr);
            setRegU32(videoDemuxCtx, 6, videoPacketSize);
            setRegU32(videoDemuxCtx, 7, kVideoPacketAddr);
            setRegU32(videoDemuxCtx, 8, videoPacketSize);
            ps2_stubs::sceMpegDemuxPssRing(rdram.data(), &videoDemuxCtx, &runtime);
            runtime.eeScheduler().run();

            t.Equals(getRegS32(videoDemuxCtx, 2), static_cast<int32_t>(videoPacketSize),
                     "sceMpegDemuxPssRing should consume the video PES packet");
            t.Equals(gMpegStreamCallbackCount.load(std::memory_order_acquire), 1u,
                     "registered video stream callback should be invoked");
            t.Equals(gMpegStreamCallbackMpeg.load(std::memory_order_acquire), kMpegAddr,
                     "video callback should receive the MPEG handle");
            t.Equals(gMpegStreamCallbackType.load(std::memory_order_acquire), 0u,
                     "video callback data should report M2V stream type");
            t.Equals(gMpegStreamCallbackDataAddr.load(std::memory_order_acquire), kVideoPacketAddr + 9u,
                     "video callback data should point at PES payload");
            t.Equals(gMpegStreamCallbackLen.load(std::memory_order_acquire),
                     static_cast<uint32_t>(videoPayload.size()),
                     "video callback data should report PES payload length");
            t.Equals(gMpegStreamCallbackUserData.load(std::memory_order_acquire), kVideoUserData,
                     "video callback should receive registered user data");

            auto checkAudioPacket = [&](const std::vector<uint8_t> &payload, uint32_t expectedStreamType)
            {
                const uint32_t audioPacketSize = writePesPacket(kAudioPacketAddr, 0xBDu, payload);
                const bool privatePcm = expectedStreamType == 4u;
                ps2_stubs::notifyMpegCdStreamDataProduced(audioPacketSize, false);
                if (privatePcm)
                    ps2_stubs::notifyMpegCdStreamEof();
                constexpr uint32_t kRingSize = 64u;
                constexpr uint32_t kBytesBeforeWrap = 14u;
                uint32_t packetAddr = kAudioPacketAddr;
                if (privatePcm)
                {
                    packetAddr += kRingSize - kBytesBeforeWrap;
                    std::memcpy(rdram.data() + packetAddr, rdram.data() + kAudioPacketAddr, kBytesBeforeWrap);
                    std::memmove(rdram.data() + kAudioPacketAddr, rdram.data() + kAudioPacketAddr + kBytesBeforeWrap,
                                 audioPacketSize - kBytesBeforeWrap);
                }
                gMpegStreamCallbackCount.store(0u, std::memory_order_release);
                prepareCallbackDispatch();
                R5900Context audioDemuxCtx{};
                setRegU32(audioDemuxCtx, 4, kMpegAddr);
                setRegU32(audioDemuxCtx, 5, packetAddr);
                setRegU32(audioDemuxCtx, 6, audioPacketSize);
                setRegU32(audioDemuxCtx, 7, kAudioPacketAddr);
                setRegU32(audioDemuxCtx, 8, privatePcm ? kRingSize : audioPacketSize);
                ps2_stubs::sceMpegDemuxPssRing(rdram.data(), &audioDemuxCtx, &runtime);
                if (privatePcm)
                    std::memset(rdram.data() + kAudioPacketAddr, 0xCC, kRingSize);
                runtime.eeScheduler().run();

                t.Equals(getRegS32(audioDemuxCtx, 2), static_cast<int32_t>(audioPacketSize),
                         "sceMpegDemuxPssRing should consume the audio PES packet");
                t.Equals(gMpegStreamCallbackCount.load(std::memory_order_acquire), 1u,
                         "only the matching audio stream callback should be invoked");
                t.Equals(gMpegStreamCallbackType.load(std::memory_order_acquire), expectedStreamType,
                         "audio callback data should report the matching stream type");
                if (!privatePcm)
                    t.Equals(gMpegStreamCallbackDataAddr.load(std::memory_order_acquire), kAudioPacketAddr + 9u,
                             "legacy audio callback data should point at the PES payload");
                t.IsTrue(std::equal(payload.begin(), payload.end(), gMpegStreamCallbackPayload.begin()),
                         "audio callback should read intact payload even after a private PCM ring wrap and reuse");
                t.Equals(gMpegStreamCallbackLen.load(std::memory_order_acquire), static_cast<uint32_t>(payload.size()),
                         "audio callback data should report PES payload length");
                t.Equals(gMpegStreamCallbackUserData.load(std::memory_order_acquire), kAudioUserData,
                         "audio callback should receive registered user data");
            };
            checkAudioPacket({0x80u, 0x01u, 0x02u, 0x03u, 0x04u, 0x05u}, 2u);
            checkAudioPacket({0xFFu, 0x90u, 0x00u, 0x00u, 0x34u, 0x12u}, 4u);

            ps2_stubs::notifyMpegCdStreamEof();

            gMpegStreamCallbackCount.store(0u, std::memory_order_release);
            R5900Context afterEofDemuxCtx{};
            setRegU32(afterEofDemuxCtx, 4, kMpegAddr);
            setRegU32(afterEofDemuxCtx, 5, kVideoPacketAddr);
            setRegU32(afterEofDemuxCtx, 6, videoPacketSize);
            setRegU32(afterEofDemuxCtx, 7, kVideoPacketAddr);
            setRegU32(afterEofDemuxCtx, 8, videoPacketSize);
            ps2_stubs::sceMpegDemuxPssRing(rdram.data(), &afterEofDemuxCtx, &runtime);

            t.Equals(getRegS32(afterEofDemuxCtx, 2), static_cast<int32_t>(videoPacketSize),
                     "post-EOF demux should continue consuming caller data");
            t.Equals(gMpegStreamCallbackCount.load(std::memory_order_acquire), 0u,
                     "post-EOF demux should not feed callbacks again");

            R5900Context resetCtx{};
            setRegU32(resetCtx, 4, kMpegAddr);
            ps2_stubs::sceMpegReset(rdram.data(), &resetCtx, &runtime);

            gMpegStreamCallbackCount.store(0u, std::memory_order_release);
            R5900Context afterResetDemuxCtx{};
            setRegU32(afterResetDemuxCtx, 4, kMpegAddr);
            setRegU32(afterResetDemuxCtx, 5, kVideoPacketAddr);
            setRegU32(afterResetDemuxCtx, 6, videoPacketSize);
            setRegU32(afterResetDemuxCtx, 7, kVideoPacketAddr);
            setRegU32(afterResetDemuxCtx, 8, videoPacketSize);
            ps2_stubs::sceMpegDemuxPssRing(rdram.data(), &afterResetDemuxCtx, &runtime);

            t.Equals(getRegS32(afterResetDemuxCtx, 2), static_cast<int32_t>(videoPacketSize),
                     "post-EOF reset demux should still drain caller data");
            t.Equals(gMpegStreamCallbackCount.load(std::memory_order_acquire), 0u,
                     "post-EOF reset demux should not restart callbacks on stale data");

            ps2_stubs::notifyMpegCdStreamStart();

            gMpegStreamCallbackCount.store(0u, std::memory_order_release);
            prepareCallbackDispatch();
            R5900Context afterNewStreamDemuxCtx{};
            setRegU32(afterNewStreamDemuxCtx, 4, kMpegAddr);
            setRegU32(afterNewStreamDemuxCtx, 5, kVideoPacketAddr);
            setRegU32(afterNewStreamDemuxCtx, 6, videoPacketSize);
            setRegU32(afterNewStreamDemuxCtx, 7, kVideoPacketAddr);
            setRegU32(afterNewStreamDemuxCtx, 8, videoPacketSize);
            ps2_stubs::sceMpegDemuxPssRing(rdram.data(), &afterNewStreamDemuxCtx, &runtime);
            runtime.eeScheduler().run();

            t.Equals(getRegS32(afterNewStreamDemuxCtx, 2), static_cast<int32_t>(videoPacketSize),
                     "new CD stream demux should reopen an ended MPEG handle");
            t.Equals(gMpegStreamCallbackCount.load(std::memory_order_acquire), 1u,
                     "new CD stream demux should allow callbacks on a reused MPEG handle");

            constexpr uint32_t kMpegWorkAddr = 0x00130000u;
            R5900Context createCtx{};
            setRegU32(createCtx, 4, kMpegAddr);
            setRegU32(createCtx, 5, kMpegWorkAddr);
            setRegU32(createCtx, 6, 0x2000u);
            ps2_stubs::sceMpegCreate(rdram.data(), &createCtx, &runtime);
            t.IsTrue(::getRegU32(&createCtx, 2) != 0u,
                     "sceMpegCreate should reopen the MPEG handle after an ended reset");

            gMpegStreamCallbackCount.store(0u, std::memory_order_release);
            prepareCallbackDispatch();
            R5900Context afterCreateDemuxCtx{};
            setRegU32(afterCreateDemuxCtx, 4, kMpegAddr);
            setRegU32(afterCreateDemuxCtx, 5, kVideoPacketAddr);
            setRegU32(afterCreateDemuxCtx, 6, videoPacketSize);
            setRegU32(afterCreateDemuxCtx, 7, kVideoPacketAddr);
            setRegU32(afterCreateDemuxCtx, 8, videoPacketSize);
            ps2_stubs::sceMpegDemuxPssRing(rdram.data(), &afterCreateDemuxCtx, &runtime);
            runtime.eeScheduler().run();

            t.Equals(gMpegStreamCallbackCount.load(std::memory_order_acquire), 1u,
                     "new MPEG create should allow callbacks for the next stream");

            runtime.requestStop();
        });

        tc.Run("sceMpegGetPicture blocks as a typed scheduler wait and resumes on EOF", [](TestCase &t)
        {
            PS2Runtime runtime;
            std::vector<uint8_t> rdram(PS2_RAM_SIZE, 0u);
            ps2_stubs::resetMpegStubState();
            ps2_stubs::notifyMpegCdStreamStart();
            runtime.registerFunction(kMpegWaitMainPc, testMpegWaitMain);
            runtime.registerFunction(kMpegWaitResumePc, testMpegWaitResume);
            runtime.registerFunction(kMpegWaitProducerPc, testMpegWaitProducer);
            gMpegWaitResult.store(-999, std::memory_order_release);
            gMpegWaitStage.store(0u, std::memory_order_release);

            R5900Context mainContext{};
            mainContext.pc = kMpegWaitMainPc;
            EeScheduler &ee = runtime.eeScheduler();
            ee.reset(rdram.data(), mainContext);
            const int producerId = ee.createThread(EeThreadCreateParams{
                0u, kMpegWaitProducerPc, 0u, 0u, 0u, 10, 0u});
            t.IsTrue(producerId > 1, "MPEG producer guest thread should be created");
            t.Equals(ee.startThread(producerId, 0u, mainContext, false), 0,
                     "MPEG producer guest thread should become ready");
            ee.run();

            t.Equals(gMpegWaitResult.load(std::memory_order_acquire), 0,
                     "EOF completion should resume GetPicture with success");
            t.Equals(gMpegWaitStage.load(std::memory_order_acquire), 3u,
                     "MPEG waiter should reach its continuation after the producer posts EOF");
            t.Equals(Ps2FastRead32(rdram.data(), kMpegWaitHandle + 0x00u), 320u,
                     "resumed GetPicture should publish the configured width");
            t.Equals(Ps2FastRead32(rdram.data(), kMpegWaitHandle + 0x04u), 240u,
                     "resumed GetPicture should publish the configured height");
        });

        tc.Run("sceMpegGetPicture waits for new decoder output instead of duplicating the last frame", [](TestCase &t)
        {
            PS2Runtime runtime;
            std::vector<uint8_t> rdram(PS2_RAM_SIZE, 0u);
            ps2_stubs::resetMpegStubState();
            ps2_stubs::notifyMpegCdStreamStart();
            ps2_stubs::enqueueMpegDecodedFrameForTesting(kMpegNoDuplicateHandle);
            runtime.registerFunction(kMpegNoDuplicateMainPc, testMpegNoDuplicateMain);
            runtime.registerFunction(kMpegNoDuplicateResumePc, testMpegNoDuplicateResume);
            runtime.registerFunction(kMpegNoDuplicateProducerPc, testMpegNoDuplicateProducer);
            gMpegNoDuplicateStage.store(0u, std::memory_order_release);
            gMpegNoDuplicateProducerStage.store(0u, std::memory_order_release);

            R5900Context mainContext{};
            mainContext.pc = kMpegNoDuplicateMainPc;
            EeScheduler &ee = runtime.eeScheduler();
            ee.reset(rdram.data(), mainContext);
            const int producerId = ee.createThread(EeThreadCreateParams{
                0u, kMpegNoDuplicateProducerPc, 0u, 0u, 0u, 10, 0u});
            t.IsTrue(producerId > 1, "MPEG producer guest thread should be created");
            t.Equals(ee.startThread(producerId, 0u, mainContext, false), 0,
                     "MPEG producer guest thread should become ready");
            ee.run();

            t.Equals(gMpegNoDuplicateProducerStage.load(std::memory_order_acquire), 1u,
                     "the producer should run while the second GetPicture is waiting");
            t.Equals(gMpegNoDuplicateStage.load(std::memory_order_acquire), 3u,
                     "EOF should resume the blocked GetPicture continuation");
            t.Equals(Ps2FastRead32(rdram.data(), kMpegNoDuplicateHandle + 0x08u), 1u,
                     "only the injected decoder frame should be counted as served");
        });

        tc.Run("sceDmaRecvN preserves Dn_TADR and CHCR.TTE while clearing DIR/MOD/STR", [](TestCase &t)
        {
            PS2Runtime runtime;
            t.IsTrue(runtime.initialize(), "runtime should initialize for sceDmaRecvN test");
            std::vector<uint8_t> rdram(PS2_RAM_SIZE, 0u);
            constexpr uint32_t kVif1Chan = 0x10009000u;
            constexpr uint32_t kSavedTadr = 0x00123450u;
            constexpr uint32_t kDstAddr = 0x00200000u;
            runtime.memory().writeIORegister(kVif1Chan + 0x00u, 0x00000145u); // STR|TTE|MOD=1|DIR=1
            runtime.memory().writeIORegister(kVif1Chan + 0x30u, kSavedTadr);

            R5900Context ctx{};
            setRegU32(ctx, 4, kVif1Chan);
            setRegU32(ctx, 5, kDstAddr);
            setRegU32(ctx, 6, 4u); // 4 qwords = 64 bytes
            ps2_stubs::sceDmaRecvN(rdram.data(), &ctx, &runtime);

            t.Equals(static_cast<int32_t>(getRegU32(&ctx, 2)), 0, "sceDmaRecvN should return 0");
            t.Equals(runtime.memory().readIORegister(kVif1Chan + 0x30u), kSavedTadr,
                     "sceDmaRecvN must preserve Dn_TADR for subsequent chain resume");
            t.Equals(runtime.memory().readIORegister(kVif1Chan + 0x00u), 0x00000040u,
                     "sceDmaRecvN must preserve CHCR.TTE while clearing DIR, MOD, and STR");
            t.Equals(runtime.memory().readIORegister(kVif1Chan + 0x10u), kDstAddr + 64u,
                     "sceDmaRecvN should advance MADR by qwc * 16");
            t.Equals(runtime.memory().readIORegister(kVif1Chan + 0x20u), 0u,
                     "sceDmaRecvN should zero QWC");
        });

        tc.Run("sceMpegAddBs aligns chunkSize-0x13 safely and ignores stale CD EOF generation", [](TestCase &t)
        {
            PS2Runtime runtime;
            t.IsTrue(runtime.initialize(), "runtime should initialize for MPEG AddBs/nodata test");
            std::vector<uint8_t> rdram(PS2_RAM_SIZE, 0u);
            ps2_stubs::resetMpegStubState();

            // Simulate a previous CD stream reaching EOF before a new MPEG handle is created.
            ps2_stubs::notifyMpegCdStreamStart();
            ps2_stubs::notifyMpegCdStreamEof();
            ps2_stubs::notifyMpegCdStreamStart();

            constexpr uint32_t kHandle = 0x00130000u;
            constexpr uint32_t kBsBuf = 0x00131000u;
            constexpr uint32_t kNodataPc = 0x00132000u;
            static std::atomic<uint32_t> sNodataCalls{0u};
            sNodataCalls.store(0u, std::memory_order_release);
            runtime.registerFunction(kNodataPc, [](uint8_t *, R5900Context *c, PS2Runtime *) {
                sNodataCalls.fetch_add(1u, std::memory_order_acq_rel);
                setRegU32(*c, 2, 0u); // signal EOF to terminate test cleanly
                c->pc = getRegU32(c, 31);
            });

            // 1) sceMpegAddBs with rawLen = 0x100 - 0x13 (Busin 0 convention) and INT32_MAX overflow safety.
            R5900Context ctx{};
            setRegU32(ctx, 4, kHandle);
            setRegU32(ctx, 5, kBsBuf);
            setRegU32(ctx, 6, 0x100u - 0x13u);
            ps2_stubs::sceMpegAddBs(rdram.data(), &ctx, &runtime);
            t.Equals(static_cast<int32_t>(getRegU32(&ctx, 2)), 0x100,
                     "sceMpegAddBs should align (chunkSize - 0x13 + 19) / 16 * 16 to chunkSize");

            setRegU32(ctx, 4, kHandle);
            setRegU32(ctx, 5, kBsBuf);
            setRegU32(ctx, 6, 0x7FFFFFFFu); // INT32_MAX: must not trigger signed overflow UB
            ps2_stubs::sceMpegAddBs(rdram.data(), &ctx, &runtime);
            t.IsTrue(static_cast<int32_t>(getRegU32(&ctx, 2)) >= 0,
                     "sceMpegAddBs with INT32_MAX must clamp safely without signed overflow");

            // 2) Register nodataCb and verify GetPicture invokes it despite an earlier stream's EOF.
            setRegU32(ctx, 4, kHandle);
            setRegU32(ctx, 5, 1u); // sceMpegCbNodata
            setRegU32(ctx, 6, kNodataPc);
            setRegU32(ctx, 7, 0u);
            ps2_stubs::sceMpegAddCallback(rdram.data(), &ctx, &runtime);

            constexpr uint32_t kMainPc = 0x00132100u;
            runtime.registerFunction(kMainPc, [](uint8_t *r, R5900Context *c, PS2Runtime *rt) {
                setRegU32(*c, 4, kHandle);
                setRegU32(*c, 5, 0x00134000u);
                setRegU32(*c, 31, 0u);
                ps2_stubs::sceMpegGetPicture(r, c, rt);
                rt->requestStop();
            });
            R5900Context mainCtx{};
            mainCtx.pc = kMainPc;
            runtime.eeScheduler().reset(rdram.data(), mainCtx);
            runtime.eeScheduler().run();
            t.Equals(sNodataCalls.load(std::memory_order_acquire), 1u,
                     "sceMpegGetPicture should invoke nodataCb for a fresh stream generation");
        });

        tc.Run("sceSdRemote isolates voice transfers from block streaming state", [](TestCase &t)
        {
            std::vector<uint8_t> rdram(PS2_RAM_SIZE, 0u);
            constexpr uint32_t kStackAddr = 0x00100000u;
            constexpr uint32_t kBlockBase = 0x00012340u;
            constexpr uint32_t kBlockSize = 0x00003000u;
            constexpr uint32_t kBlockPause = 0x00012740u;

            R5900Context initCtx{};
            ps2_stubs::sceSdRemoteInit(rdram.data(), &initCtx, nullptr);

            R5900Context blockCtx{};
            setRegU32(blockCtx, 29, kStackAddr);
            setRegU32(blockCtx, 4, 1u);
            setRegU32(blockCtx, 5, 0x80E0u);
            setRegU32(blockCtx, 6, 1u);
            setRegU32(blockCtx, 7, 0x13u);
            setRegU32(blockCtx, 8, kBlockBase);
            setRegU32(blockCtx, 9, kBlockSize);
            setRegU32(blockCtx, 10, kBlockPause);
            ps2_stubs::sceSdRemote(rdram.data(), &blockCtx, nullptr);

            R5900Context blockStatusCtx{};
            setRegU32(blockStatusCtx, 29, kStackAddr);
            setRegU32(blockStatusCtx, 4, 1u);
            setRegU32(blockStatusCtx, 5, 0x8100u);
            setRegU32(blockStatusCtx, 6, 1u);
            setRegU32(blockStatusCtx, 7, 0u);
            ps2_stubs::sceSdRemote(rdram.data(), &blockStatusCtx, nullptr);
            t.Equals(getRegU32(&blockStatusCtx, 2), 0x00012B40u,
                     "initial block-status poll should advance the streaming ring");

            R5900Context voiceCtx{};
            setRegU32(voiceCtx, 29, kStackAddr);
            setRegU32(voiceCtx, 4, 1u);
            setRegU32(voiceCtx, 5, 0x80D0u);
            setRegU32(voiceCtx, 6, 0u);
            setRegU32(voiceCtx, 7, 0u);
            setRegU32(voiceCtx, 8, 0x00022000u);
            setRegU32(voiceCtx, 9, 0x00004000u);
            setRegU32(voiceCtx, 10, 0x00000800u);
            ps2_stubs::sceSdRemote(rdram.data(), &voiceCtx, nullptr);
            t.Equals(getRegU32(&voiceCtx, 2), 0x00000800u,
                     "DMA voice transfer should report its transferred byte count");

            R5900Context voiceStatusCtx{};
            setRegU32(voiceStatusCtx, 29, kStackAddr);
            setRegU32(voiceStatusCtx, 4, 1u);
            setRegU32(voiceStatusCtx, 5, 0x80F0u);
            setRegU32(voiceStatusCtx, 6, 0u);
            setRegU32(voiceStatusCtx, 7, 1u);
            ps2_stubs::sceSdRemote(rdram.data(), &voiceStatusCtx, nullptr);
            t.Equals(getRegU32(&voiceStatusCtx, 2), 1u,
                     "voice-transfer status should complete independently from block position");

            ps2_stubs::sceSdRemote(rdram.data(), &blockStatusCtx, nullptr);
            t.Equals(getRegU32(&blockStatusCtx, 2), 0x00012F40u,
                     "voice transfer should not replace or advance the block-streaming ring");
        });

        tc.Run("sceSdRemote keeps block cursors and loop banks isolated per core", [](TestCase &t)
        {
            std::vector<uint8_t> rdram(PS2_RAM_SIZE, 0u);
            constexpr uint32_t kStackAddr = 0x00100000u;

            R5900Context initCtx{};
            ps2_stubs::sceSdRemoteInit(rdram.data(), &initCtx, nullptr);

            auto remote = [&](uint32_t command,
                              uint32_t core,
                              uint32_t mode,
                              uint32_t arg4 = 0u,
                              uint32_t arg5 = 0u,
                              uint32_t arg6 = 0u)
            {
                R5900Context ctx{};
                setRegU32(ctx, 29, kStackAddr);
                setRegU32(ctx, 4, 1u);
                setRegU32(ctx, 5, command);
                setRegU32(ctx, 6, core);
                setRegU32(ctx, 7, mode);
                setRegU32(ctx, 8, arg4);
                setRegU32(ctx, 9, arg5);
                setRegU32(ctx, 10, arg6);
                ps2_stubs::sceSdRemote(rdram.data(), &ctx, nullptr);
                return getRegU32(&ctx, 2);
            };

            t.Equals(remote(0x80E0u, 0u, 0x10u, 0x00010000u, 0x00001000u, 0x00010000u), 0u,
                     "core 0 block stream should start successfully");
            t.Equals(remote(0x80E0u, 1u, 0x13u, 0x00020000u, 0x00002000u, 0x00020800u), 0u,
                     "core 1 block stream should start independently");

            t.Equals(remote(0x8100u, 0u, 0u), 0x00010400u,
                     "core 0 status should advance only the core 0 cursor");
            t.Equals(remote(0x8100u, 1u, 0u), 0x00020C00u,
                     "core 1 status should retain its independent pause position");
            t.Equals(remote(0x8100u, 0u, 0u), 0x01010800u,
                     "loop status should expose the second buffer in the high byte");

            t.Equals(remote(0x80E0u, 0u, 0x02u), 0x01010800u,
                     "block STOP should return the final core 0 cursor");
            t.Equals(remote(0x8100u, 0u, 0u), 0u,
                     "stopped block status should no longer expose a live cursor");
            t.Equals(remote(0x8100u, 1u, 0u), 0x01021000u,
                     "stopping core 0 should not stop or advance core 1");

            ps2_stubs::sceSdRemoteInit(rdram.data(), &initCtx, nullptr);
            t.Equals(remote(0x8100u, 1u, 0u), 0u,
                     "sceSdRemoteInit should reset block state for both cores");
            t.Equals(remote(0x80F0u, 1u, 0u), 1u,
                     "sceSdRemoteInit should restore idle voice status to complete");
        });

        tc.Run("IPU init skips missing optional helper instead of dispatching the default trap", [](TestCase &t)
        {
            PS2Runtime runtime;
            std::vector<uint8_t> rdram(PS2_RAM_SIZE, 0u);
            R5900Context ctx{};
            ctx.pc = 0x0010B470u;

            ps2_stubs::sceIpuInit(rdram.data(), &ctx, &runtime);

            t.IsFalse(runtime.isStopRequested(),
                      "sceIpuInit should tolerate the missing optional SetD4 helper");
            t.Equals(runtime.memory().read32(0x10002010u), 0x40000000u,
                     "sceIpuInit should still program IPU_CTRL");
            t.Equals(runtime.memory().read32(0x10002000u), 0u,
                     "sceIpuInit should leave IPU_CMD reset after initialization");
        });

        tc.Run("IPU init executes its guest helper as a scheduler invocation", [](TestCase &t)
        {
            PS2Runtime runtime;
            std::vector<uint8_t> rdram(PS2_RAM_SIZE, 0u);
            runtime.registerFunction(kIpuInitMainPc, testIpuInitMain);
            runtime.registerFunction(kIpuInitResumePc, testIpuInitResume);
            runtime.registerFunction(kIpuSetD4Pc, testIpuSetD4);
            gIpuSetD4Hits.store(0u, std::memory_order_release);
            gIpuSetD4Argument.store(0u, std::memory_order_release);
            gIpuInitResult.store(-999, std::memory_order_release);

            R5900Context context{};
            context.pc = kIpuInitMainPc;
            runtime.eeScheduler().reset(rdram.data(), context);
            runtime.eeScheduler().run();

            t.Equals(gIpuSetD4Hits.load(std::memory_order_acquire), 1u,
                     "the optional guest helper should execute exactly once through the dispatcher");
            t.Equals(gIpuSetD4Argument.load(std::memory_order_acquire), 1u,
                     "the invocation should receive the SetD4 enable argument");
            t.Equals(gIpuInitResult.load(std::memory_order_acquire), 0,
                     "the HLE completion should resume the preserved base context with success");
            t.Equals(runtime.memory().read32(0x10002010u), 0x40000000u,
                     "IPU initialization should finish only after the guest invocation completes");
        });

        tc.Run("sprintf consumes EE varargs from a2 a3 t0 and preserves width formatting", [](TestCase &t)
        {
            PS2Runtime runtime;
            std::vector<uint8_t> rdram(PS2_RAM_SIZE, 0u);
            R5900Context ctx{};

            constexpr uint32_t kDestAddr = 0x00002000u;
            constexpr uint32_t kFormatAddr = 0x00002100u;
            constexpr char kFormat[] = "rm_%1d%02d%1d.rdx";

            std::memcpy(rdram.data() + kFormatAddr, kFormat, sizeof(kFormat));
            setRegU32(ctx, 4, kDestAddr);
            setRegU32(ctx, 5, kFormatAddr);
            setRegU32(ctx, 6, 0u); // a2
            setRegU32(ctx, 7, 3u); // a3
            setRegU32(ctx, 8, 1u); // t0

            ps2_stubs::sprintf(rdram.data(), &ctx, &runtime);

            const std::string rendered(reinterpret_cast<const char *>(rdram.data() + kDestAddr));
            t.Equals(rendered, std::string("rm_0031.rdx"),
                     "sprintf should read the third variadic integer from t0 and honor %02d");
            t.Equals(getRegS32(ctx, 2), static_cast<int32_t>(rendered.size()),
                     "sprintf should return the rendered length");
        });

        tc.Run("multiply-add matrix writes rd only when R5900 requires it", [](TestCase &t)
        {
            R5900Decoder decoder;
            CodeGenerator generator({}, {});

            const struct
            {
                const char *name;
                uint32_t raw;
                bool expectedRdWrite;
            } cases[] = {
                {"MULTU rd!=0", (OPCODE_SPECIAL << 26) | (2u << 21) | (3u << 16) | (11u << 11) | SPECIAL_MULTU, true},
                {"MMI MADD rd!=0", (OPCODE_MMI << 26) | (2u << 21) | (3u << 16) | (12u << 11) | MMI_MADD, true},
                {"MMI MADDU rd!=0", (OPCODE_MMI << 26) | (2u << 21) | (3u << 16) | (13u << 11) | MMI_MADDU, true},
                {"MMI MADD1 rd!=0", (OPCODE_MMI << 26) | (2u << 21) | (3u << 16) | (14u << 11) | MMI_MADD1, true},
                {"MMI MADDU1 rd!=0", (OPCODE_MMI << 26) | (2u << 21) | (3u << 16) | (15u << 11) | MMI_MADDU1, true},
                {"MMI DIVU1 rd!=0", (OPCODE_MMI << 26) | (2u << 21) | (3u << 16) | (16u << 11) | MMI_DIVU1, false},
            };

            for (size_t i = 0; i < std::size(cases); ++i)
            {
                const Instruction inst = decoder.decodeInstruction(0x2000u + static_cast<uint32_t>(i * 4u), cases[i].raw);
                const std::string generated = generator.translateInstruction(inst);
                const bool emittedRdWrite = hasSignedRdWrite(generated, inst.rd);

                t.Equals(inst.modificationInfo.modifiesGPR, cases[i].expectedRdWrite,
                         std::string("decoder rd-write metadata mismatch for ") + cases[i].name);
                t.Equals(emittedRdWrite, cases[i].expectedRdWrite,
                         std::string("codegen rd-write mismatch for ") + cases[i].name);
            }
        });

        tc.Run("SignalException marks EPC and BD for delay-slot exceptions", [](TestCase &t)
        {
            PS2Runtime runtime;
            R5900Context ctx{};

            ctx.pc = 0x2000u;
            ctx.branch_pc = 0x1FFCu;
            ctx.in_delay_slot = true;
            ctx.cop0_status = 0u;
            ctx.cop0_cause = 0u;

            runtime.SignalException(&ctx, EXCEPTION_ADDRESS_ERROR_LOAD);

            t.Equals(ctx.cop0_epc, 0x1FFCu, "delay-slot exception should capture branch_pc in EPC");
            t.IsTrue((ctx.cop0_cause & COP0_CAUSE_BD) != 0u, "delay-slot exception should set CAUSE.BD");
            t.Equals(ctx.cop0_cause & COP0_CAUSE_EXCCODE_MASK,
                     (static_cast<uint32_t>(EXCEPTION_ADDRESS_ERROR_LOAD) << 2) & COP0_CAUSE_EXCCODE_MASK,
                     "CAUSE.EXCCODE should match exception");
            t.IsTrue((ctx.cop0_status & COP0_STATUS_EXL) != 0u, "exception should set STATUS.EXL");
            t.Equals(ctx.pc, EXCEPTION_VECTOR_GENERAL, "exception should jump to general vector when BEV=0");
            t.IsFalse(ctx.in_delay_slot, "exception delivery should clear delay-slot state");
        });

        tc.Run("SignalException uses current pc without BD and honors BEV vector", [](TestCase &t)
        {
            PS2Runtime runtime;
            R5900Context ctx{};

            ctx.pc = 0x3000u;
            ctx.in_delay_slot = false;
            ctx.cop0_status = COP0_STATUS_BEV;
            ctx.cop0_cause = COP0_CAUSE_BD;

            runtime.SignalException(&ctx, EXCEPTION_ADDRESS_ERROR_STORE);

            t.Equals(ctx.cop0_epc, 0x3000u, "non-delay exception should capture current pc in EPC");
            t.IsTrue((ctx.cop0_cause & COP0_CAUSE_BD) == 0u, "non-delay exception should clear CAUSE.BD");
            t.Equals(ctx.pc, EXCEPTION_VECTOR_BOOT, "BEV=1 should route exception to boot vector");
        });

        tc.Run("handleSyscall rejects invocation in delay slot", [](TestCase &t)
        {
            PS2Runtime runtime;
            std::vector<uint8_t> rdram(PS2_RAM_SIZE, 0u);
            R5900Context ctx{};
            ctx.in_delay_slot = true;

            bool threw = false;
            try
            {
                runtime.handleSyscall(rdram.data(), &ctx, 0x3Cu);
            }
            catch (const std::runtime_error &)
            {
                threw = true;
            }

            t.IsTrue(threw, "syscall from delay slot should throw to preserve block atomicity");
        });

        tc.Run("VIF MSCAL and MSCNT toggle DBF and keep TOPS/ITOPS coherent", [](TestCase &t)
        {
            PS2Memory mem;
            t.IsTrue(mem.initialize(), "PS2Memory initialize should succeed");

            mem.vif1_regs.base = 4u;
            mem.vif1_regs.ofst = 2u;
            mem.vif1_regs.tops = 4u;
            mem.vif1_regs.itops = 0x21u;
            mem.vif1_regs.stat &= ~(1u << 7); // DBF = 0

            uint32_t callbackPc = 0xFFFFFFFFu;
            uint32_t callbackTop = 0xFFFFFFFFu;
            uint32_t callbackItop = 0xFFFFFFFFu;
            uint32_t callbackCount = 0u;
            mem.setVu1MscalCallback([&](uint32_t startPC, uint32_t top, uint32_t itop)
            {
                callbackPc = startPC;
                callbackTop = top;
                callbackItop = itop;
                ++callbackCount;
            });

            const uint32_t mscal = makeVifCmd(0x14u, 0u, 3u); // start PC = 3 * 8
            mem.processVIF1Data(reinterpret_cast<const uint8_t *>(&mscal), sizeof(mscal));

            t.Equals(callbackCount, 1u, "MSCAL should invoke VU1 callback exactly once");
            t.Equals(callbackPc, 24u, "MSCAL should pass startPC=imm*8");
            t.Equals(callbackTop, 4u, "MSCAL callback should receive current TOPS");
            t.Equals(callbackItop, 0x21u, "MSCAL callback should receive pending ITOPS");
            t.Equals(mem.vif1_regs.top, 4u, "MSCAL should latch TOP from TOPS");
            t.Equals(mem.vif1_regs.itop, 0x21u, "MSCAL should latch ITOP from ITOPS");
            t.IsTrue((mem.vif1_regs.stat & (1u << 7)) != 0u, "MSCAL should toggle DBF on");
            t.Equals(mem.vif1_regs.tops, 6u, "DBF=1 should make TOPS=BASE+OFST");

            const uint32_t mscnt = makeVifCmd(0x17u, 0u, 0u);
            mem.processVIF1Data(reinterpret_cast<const uint8_t *>(&mscnt), sizeof(mscnt));

            t.Equals(callbackCount, 1u, "MSCNT should not invoke MSCAL callback");
            t.IsTrue((mem.vif1_regs.stat & (1u << 7)) == 0u, "MSCNT should toggle DBF back off");
            t.Equals(mem.vif1_regs.tops, 4u, "DBF=0 should make TOPS=BASE");
            t.Equals(mem.vif1_regs.top, 6u, "MSCNT should latch TOP from current TOPS before toggling");
            t.Equals(mem.vif1_regs.itop, 0x21u, "MSCNT should keep latching ITOP from ITOPS");
        });

        tc.Run("VU0 microprogram executes against VU0 code and data memory", [](TestCase &t)
        {
            PS2Runtime runtime;
            t.IsTrue(runtime.memory().initialize(), "PS2Memory initialize should succeed");
            t.IsTrue(runtime.syncCoreSubsystems(), "runtime core subsystems should bind");

            uint8_t *const code = runtime.memory().getVU0Code();
            uint8_t *const data = runtime.memory().getVU0Data();
            std::memset(code, 0, PS2_VU0_CODE_SIZE);
            std::memset(data, 0, PS2_VU0_DATA_SIZE);

            const float input[4] = {1.0f, 2.0f, 3.0f, 4.0f};
            std::memcpy(data, input, sizeof(input));

            constexpr uint32_t kVuNop = 0x0000003Fu;
            constexpr uint32_t kVuEndNop = 0x4000003Fu;
            writeVuInstructionPair(code, 0u, makeVuLq(0xFu, 1u, 0u, 0), kVuNop);
            writeVuInstructionPair(code, 8u, 0u, makeVuAdd(0xFu, 2u, 1u, 1u));
            writeVuInstructionPair(code, 16u, makeVuSq(0xFu, 2u, 0u, 1), kVuEndNop);

            R5900Context ctx{};
            runtime.executeVU0Microprogram(runtime.memory().getRDRAM(), &ctx, 0u);

            float output[4]{};
            std::memcpy(output, data + 16u, sizeof(output));
            t.Equals(output[0], 2.0f, "VU0 output x should be doubled");
            t.Equals(output[1], 4.0f, "VU0 output y should be doubled");
            t.Equals(output[2], 6.0f, "VU0 output z should be doubled");
            t.Equals(output[3], 8.0f, "VU0 output w should be doubled");

            alignas(16) float vf2[4]{};
            _mm_storeu_ps(vf2, ctx.vu0_vf[2]);
            t.Equals(vf2[0], 2.0f, "VU0 VF2.x should copy back to CPU context");
            t.Equals(static_cast<uint32_t>(ctx.vi[0]), 0u, "VU0 VI0 should remain zero");
        });

        tc.Run("VU0 microprogram preserves the architectural RNG state", [](TestCase &t)
        {
            PS2Runtime runtime;
            t.IsTrue(runtime.memory().initialize(), "PS2Memory initialize should succeed");
            t.IsTrue(runtime.syncCoreSubsystems(), "runtime core subsystems should bind");

            uint8_t *const code = runtime.memory().getVU0Code();
            std::memset(code, 0, PS2_VU0_CODE_SIZE);
            constexpr uint32_t kVuUpperNop = 0x000002FFu;
            constexpr uint32_t kVuUpperEndNop = 0x400002FFu;
            writeVuInstructionPair(
                code, 0u,
                makeVuLowerSpecial(0x40u, 0u, 1u, 0x8u),
                kVuUpperEndNop); // RNEXT.x vf1
            writeVuInstructionPair(code, 8u, 0u, kVuUpperNop);

            constexpr uint32_t seed = 0x3FC00000u;
            const uint32_t x = (seed >> 4) & 1u;
            const uint32_t y = (seed >> 22) & 1u;
            const uint32_t expected =
                (((seed << 1) ^ x ^ y) & 0x007FFFFFu) | 0x3F800000u;
            R5900Context ctx{};
            ctx.vu0_r = _mm_castsi128_ps(
                _mm_set1_epi32(static_cast<int32_t>(seed)));
            runtime.executeVU0Microprogram(runtime.memory().getRDRAM(), &ctx, 0u);

            alignas(16) uint32_t rWords[4]{};
            _mm_storeu_si128(reinterpret_cast<__m128i *>(rWords),
                             _mm_castps_si128(ctx.vu0_r));
            t.Equals(rWords[0], expected, "VU0 micro RNG should advance the imported R seed");
            t.Equals(rWords[1], expected, "VU0 R should remain replicated for macro-mode access");
            alignas(16) uint32_t vf1Words[4]{};
            _mm_storeu_si128(reinterpret_cast<__m128i *>(vf1Words),
                             _mm_castps_si128(ctx.vu0_vf[1]));
            t.Equals(vf1Words[0], expected, "RNEXT should expose the same R value through VF1.x");
        });

        tc.Run("VU0 direct MicroMem writes invalidate the fixed decode cache", [](TestCase &t)
        {
            PS2Runtime runtime;
            t.IsTrue(runtime.memory().initialize(), "PS2Memory initialize should succeed");
            t.IsTrue(runtime.syncCoreSubsystems(), "runtime core subsystems should bind");

            constexpr uint32_t kVuUpperNop = 0x000002FFu;
            constexpr uint32_t kVuUpperEndNop = 0x400002FFu;
            runtime.memory().write64(
                PS2_VU0_CODE_BASE,
                packVuInstructionPair(makeVuIaddiu(1u, 0u, 1), kVuUpperEndNop));
            runtime.memory().write64(
                PS2_VU0_CODE_BASE + 8u,
                packVuInstructionPair(0u, kVuUpperNop));

            R5900Context first{};
            runtime.executeVU0Microprogram(runtime.memory().getRDRAM(), &first, 0u);
            t.Equals(static_cast<uint32_t>(first.vi[1]), 1u,
                     "first cached VU0 microprogram should execute");

            runtime.memory().write64(
                PS2_VU0_CODE_BASE,
                packVuInstructionPair(makeVuIaddiu(1u, 0u, 2), kVuUpperEndNop));
            R5900Context second{};
            runtime.executeVU0Microprogram(runtime.memory().getRDRAM(), &second, 0u);
            t.Equals(static_cast<uint32_t>(second.vi[1]), 2u,
                     "VU0 cache should rebuild after a direct MicroMem write");
        });

        tc.Run("VU0 FBRST TE gates a T-bit microprogram stop", [](TestCase &t)
        {
            PS2Runtime runtime;
            t.IsTrue(runtime.memory().initialize(), "PS2Memory initialize should succeed");
            t.IsTrue(runtime.syncCoreSubsystems(), "runtime core subsystems should bind");

            uint8_t *const code = runtime.memory().getVU0Code();
            std::memset(code, 0, PS2_VU0_CODE_SIZE);
            constexpr uint32_t kVuUpperNop = 0x000002FFu;
            writeVuInstructionPair(
                code, 0u, makeVuIaddiu(1u, 0u, 7),
                kVuUpperNop | 0x08000000u);
            writeVuInstructionPair(
                code, 8u, makeVuIaddiu(2u, 0u, 9),
                kVuUpperNop);

            R5900Context ctx{};
            ctx.vu0_fbrst = 1u << 3; // TE0
            runtime.executeVU0Microprogram(runtime.memory().getRDRAM(), &ctx, 0u);

            t.Equals(static_cast<uint32_t>(ctx.vi[1]), 7u,
                     "the T-marked instruction should execute");
            t.Equals(static_cast<uint32_t>(ctx.vi[2]), 0u,
                     "TE0 should stop VU0 before the following instruction");
            t.IsTrue((ctx.vu0_vpu_stat & (1u << 2)) != 0u,
                     "VPU-STAT should report a VU0 T-bit stop");
            t.Equals(ctx.vu0_tpc, 8u,
                     "TPC should point at the first instruction not executed");
        });

        tc.Run("GS sprite draw applies XYOFFSET and fully-outside scissor should not render", [](TestCase &t)
        {
            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), nullptr);

            const uint64_t frame1 =
                (0ull << 0) |   // FBP
                (1ull << 16) |  // FBW
                (0ull << 24) |  // PSM CT32
                (0ull << 32);   // FBMSK

            const uint64_t zbuf1 = (1ull << 32);

            gs.writeRegister(GS_REG_FRAME_1, frame1);
            gs.writeRegister(GS_REG_ZBUF_1, zbuf1);
            gs.writeRegister(GS_REG_TEST_1, 0x30000ull);

            // XYOFFSET=1,1 pixels (16.4 fixed point).
            const uint64_t xyoffset = (16ull) | (16ull << 32);
            gs.writeRegister(GS_REG_XYOFFSET_1, xyoffset);

            // Scissor initially includes pixel (1,1).
            const uint64_t scissorInside = (0ull) | (3ull << 16) | (0ull << 32) | (3ull << 48);
            gs.writeRegister(GS_REG_SCISSOR_1, scissorInside);

            gs.writeRegister(GS_REG_PRIM, static_cast<uint64_t>(GS_PRIM_SPRITE));
            gs.writeRegister(GS_REG_RGBAQ, 0xFF3214C8ull); // RGBA=(200,20,50,255)

            // With XYOFFSET=(1,1), vertex at (2,2) draws to pixel (1,1).
            const uint64_t xyz = (32ull) | (32ull << 16) | (0ull << 32);
            gs.writeRegister(GS_REG_XYZ2, xyz);
            gs.writeRegister(GS_REG_XYZ2, xyz + 0x100010ull); // 1 px: an empty sprite draws nothing (PCSX2)

            const uint32_t insideOff = frameOffsetBytes(1u, 1u, 1u);
            t.Equals(vram[insideOff + 0u], static_cast<uint8_t>(200u), "inside draw should write R");
            t.Equals(vram[insideOff + 1u], static_cast<uint8_t>(20u), "inside draw should write G");
            t.Equals(vram[insideOff + 2u], static_cast<uint8_t>(50u), "inside draw should write B");
            t.Equals(vram[insideOff + 3u], static_cast<uint8_t>(255u), "inside draw should write A");

            std::memset(vram.data(), 0, 1024u);

            // Move scissor so target pixel is fully outside.
            const uint64_t scissorOutside = (3ull) | (4ull << 16) | (3ull << 32) | (4ull << 48);
            gs.writeRegister(GS_REG_SCISSOR_1, scissorOutside);
            gs.writeRegister(GS_REG_XYZ2, xyz);
            gs.writeRegister(GS_REG_XYZ2, xyz + 0x100010ull); // 1 px: an empty sprite draws nothing (PCSX2)

            bool anyWrite = false;
            for (size_t i = 0; i < 1024u; ++i)
            {
                if (vram[i] != 0u)
                {
                    anyWrite = true;
                    break;
                }
            }
            t.IsFalse(anyWrite, "fully-outside sprite should not render any pixel");
        });

        tc.Run("GS alpha blend uses ALPHA register FIX factor", [](TestCase &t)
        {
            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), nullptr);

            const uint64_t frame1 =
                (0ull << 0) |   // FBP
                (1ull << 16) |  // FBW
                (0ull << 24) |  // PSM CT32
                (0ull << 32);   // FBMSK
            const uint64_t zbuf1 = (1ull << 32);
            gs.writeRegister(GS_REG_FRAME_1, frame1);
            gs.writeRegister(GS_REG_ZBUF_1, zbuf1);
            gs.writeRegister(GS_REG_SCISSOR_1, (0ull) | (4ull << 16) | (0ull << 32) | (4ull << 48));
            gs.writeRegister(GS_REG_XYOFFSET_1, 0ull);
            gs.writeRegister(GS_REG_TEST_1, 0x30000ull);

            const uint32_t pxOff = frameOffsetBytes(1u, 1u, 1u);
            vram[pxOff + 0u] = 40u;
            vram[pxOff + 1u] = 40u;
            vram[pxOff + 2u] = 40u;
            vram[pxOff + 3u] = 255u;

            // ABE on sprite prim.
            gs.writeRegister(GS_REG_PRIM, static_cast<uint64_t>(GS_PRIM_SPRITE) | (1ull << 6));

            // ALPHA: (A-B)*FIX/128 + D
            // A=Cs(0), B=Cd(1), C=FIX(2), D=Cd(1), FIX=64.
            const uint64_t alpha = (0ull << 0) | (1ull << 2) | (2ull << 4) | (1ull << 6) | (64ull << 32);
            gs.writeRegister(GS_REG_ALPHA_1, alpha);
            gs.writeRegister(GS_REG_RGBAQ, 0xFFC8C8C8ull); // src RGB = 200

            const uint64_t xyz = (16ull) | (16ull << 16) | (0ull << 32); // pixel (1,1)
            gs.writeRegister(GS_REG_XYZ2, xyz);
            gs.writeRegister(GS_REG_XYZ2, xyz + 0x100010ull); // 1 px: an empty sprite draws nothing (PCSX2)

            // ((200 - 40) * 64 >> 7) + 40 = 120
            t.Equals(vram[pxOff + 0u], static_cast<uint8_t>(120u), "alpha blend should update R with FIX factor");
            t.Equals(vram[pxOff + 1u], static_cast<uint8_t>(120u), "alpha blend should update G with FIX factor");
            t.Equals(vram[pxOff + 2u], static_cast<uint8_t>(120u), "alpha blend should update B with FIX factor");
        });

        tc.Run("sceVu0ApplyMatrix uses libvux matrix math with the imported EE ABI", [](TestCase &t)
        {
            std::vector<uint8_t> rdram(PS2_RAM_SIZE, 0u);
            R5900Context ctx{};

            constexpr uint32_t kOutAddr = 0x00100000u;
            constexpr uint32_t kMatrixAddr = 0x00100040u;
            constexpr uint32_t kSrcAddr = 0x00100080u;

            const float matrix[16] = {
                1.0f, 2.0f, 3.0f, 4.0f,
                5.0f, 6.0f, 7.0f, 8.0f,
                9.0f, 10.0f, 11.0f, 12.0f,
                13.0f, 14.0f, 15.0f, 16.0f,
            };
            const float src[4] = {1.0f, 2.0f, 3.0f, 1.0f};
            std::memcpy(rdram.data() + kMatrixAddr, matrix, sizeof(matrix));
            std::memcpy(rdram.data() + kSrcAddr, src, sizeof(src));

            setRegU32(ctx, 4, kOutAddr);
            setRegU32(ctx, 5, kMatrixAddr);
            setRegU32(ctx, 6, kSrcAddr);

            ps2_stubs::sceVu0ApplyMatrix(rdram.data(), &ctx, nullptr);

            float out[4]{};
            std::memcpy(out, rdram.data() + kOutAddr, sizeof(out));
            t.Equals(out[0], 51.0f, "sceVu0ApplyMatrix should compute X with libvux layout");
            t.Equals(out[1], 58.0f, "sceVu0ApplyMatrix should compute Y with libvux layout");
            t.Equals(out[2], 65.0f, "sceVu0ApplyMatrix should compute Z with libvux layout");
            t.Equals(out[3], 72.0f, "sceVu0ApplyMatrix should compute W with libvux layout");
            t.Equals(getRegS32(ctx, 2), 0, "sceVu0ApplyMatrix should report success");
        });

        tc.Run("sceVu0TransposeMatrix transposes a 4x4 matrix with dst/src ABI", [](TestCase &t)
        {
            std::vector<uint8_t> rdram(PS2_RAM_SIZE, 0u);
            R5900Context ctx{};

            constexpr uint32_t kDstAddr = 0x00100100u;
            constexpr uint32_t kSrcAddr = 0x00100140u;
            const float src[16] = {
                1.0f, 2.0f, 3.0f, 4.0f,
                5.0f, 6.0f, 7.0f, 8.0f,
                9.0f, 10.0f, 11.0f, 12.0f,
                13.0f, 14.0f, 15.0f, 16.0f,
            };
            std::memcpy(rdram.data() + kSrcAddr, src, sizeof(src));

            setRegU32(ctx, 4, kDstAddr);
            setRegU32(ctx, 5, kSrcAddr);

            ps2_stubs::sceVu0TransposeMatrix(rdram.data(), &ctx, nullptr);

            float out[16]{};
            std::memcpy(out, rdram.data() + kDstAddr, sizeof(out));
            t.Equals(out[0], 1.0f, "transpose should preserve [0][0]");
            t.Equals(out[1], 5.0f, "transpose should swap row 0 col 1");
            t.Equals(out[2], 9.0f, "transpose should swap row 0 col 2");
            t.Equals(out[3], 13.0f, "transpose should swap row 0 col 3");
            t.Equals(out[4], 2.0f, "transpose should swap row 1 col 0");
            t.Equals(out[5], 6.0f, "transpose should preserve [1][1]");
            t.Equals(out[10], 11.0f, "transpose should preserve [2][2]");
            t.Equals(out[12], 4.0f, "transpose should swap row 3 col 0");
            t.Equals(out[15], 16.0f, "transpose should preserve [3][3]");
            t.Equals(getRegS32(ctx, 2), 0, "sceVu0TransposeMatrix should report success");
        });

        tc.Run("sceVif1PkReset preserves the packet base pointer and clears open tag state", [](TestCase &t)
        {
            std::vector<uint8_t> rdram(PS2_RAM_SIZE, 0u);
            R5900Context ctx{};

            constexpr uint32_t kStateAddr = 0x00100200u;
            constexpr uint32_t kBaseAddr = 0x00101000u;

            setRegU32(ctx, 4, kStateAddr);
            setRegU32(ctx, 5, kBaseAddr);
            ps2_stubs::sceVif1PkInit(rdram.data(), &ctx, nullptr);

            const uint32_t dirtyCurrent = kBaseAddr + 0x40u;
            const uint32_t dirtyPending = 0x12345678u;
            const uint32_t dirtyDirectOpen = 0x00ABCDEFu;
            const uint32_t dirtyGifOpen = 0x00112233u;
            std::memcpy(rdram.data() + kStateAddr + 0u, &dirtyCurrent, sizeof(dirtyCurrent));
            std::memcpy(rdram.data() + kStateAddr + 8u, &dirtyPending, sizeof(dirtyPending));
            std::memcpy(rdram.data() + kStateAddr + 12u, &dirtyDirectOpen, sizeof(dirtyDirectOpen));
            std::memcpy(rdram.data() + kStateAddr + 20u, &dirtyGifOpen, sizeof(dirtyGifOpen));

            std::memset(&ctx, 0, sizeof(ctx));
            setRegU32(ctx, 4, kStateAddr);
            ps2_stubs::sceVif1PkReset(rdram.data(), &ctx, nullptr);

            uint32_t current = 0u;
            uint32_t base = 0u;
            uint32_t pending = 0u;
            uint32_t directOpen = 0u;
            uint32_t gifOpen = 0u;
            std::memcpy(&current, rdram.data() + kStateAddr + 0u, sizeof(current));
            std::memcpy(&base, rdram.data() + kStateAddr + 4u, sizeof(base));
            std::memcpy(&pending, rdram.data() + kStateAddr + 8u, sizeof(pending));
            std::memcpy(&directOpen, rdram.data() + kStateAddr + 12u, sizeof(directOpen));
            std::memcpy(&gifOpen, rdram.data() + kStateAddr + 20u, sizeof(gifOpen));

            t.Equals(current, kBaseAddr, "sceVif1PkReset should restore current pointer to the packet base");
            t.Equals(base, kBaseAddr, "sceVif1PkReset should preserve the packet base pointer");
            t.Equals(pending, 0u, "sceVif1PkReset should clear pending count tracking");
            t.Equals(directOpen, 0u, "sceVif1PkReset should clear direct-code open state");
            t.Equals(gifOpen, 0u, "sceVif1PkReset should clear GIF-tag open state");
            t.Equals(::getRegU32(&ctx, 2), kBaseAddr, "sceVif1PkReset should return the packet base pointer");
        });

        tc.Run("sceVif1PkCloseDirectCode encodes DIRECT length in qwords", [](TestCase &t)
        {
            std::vector<uint8_t> rdram(PS2_RAM_SIZE, 0u);
            R5900Context ctx{};

            constexpr uint32_t kStateAddr = 0x00100400u;
            constexpr uint32_t kBaseAddr = 0x00102000u;

            setRegU32(ctx, 4, kStateAddr);
            setRegU32(ctx, 5, kBaseAddr);
            ps2_stubs::sceVif1PkInit(rdram.data(), &ctx, nullptr);

            std::memset(&ctx, 0, sizeof(ctx));
            setRegU32(ctx, 4, kStateAddr);
            setRegU32(ctx, 5, 0u);
            ps2_stubs::sceVif1PkCnt(rdram.data(), &ctx, nullptr);

            std::memset(&ctx, 0, sizeof(ctx));
            setRegU32(ctx, 4, kStateAddr);
            setRegU32(ctx, 5, 0u);
            ps2_stubs::sceVif1PkOpenDirectCode(rdram.data(), &ctx, nullptr);

            std::memset(&ctx, 0, sizeof(ctx));
            setRegU32(ctx, 4, kStateAddr);
            setRegU32(ctx, 5, 4u); // reserve one qword worth of GIF payload
            ps2_stubs::sceVif1PkReserve(rdram.data(), &ctx, nullptr);

            std::memset(&ctx, 0, sizeof(ctx));
            setRegU32(ctx, 4, kStateAddr);
            ps2_stubs::sceVif1PkCloseDirectCode(rdram.data(), &ctx, nullptr);

            uint32_t directCmd = 0u;
            std::memcpy(&directCmd, rdram.data() + kBaseAddr + 12u, sizeof(directCmd));
            t.Equals(directCmd, 0x50000001u, "sceVif1PkCloseDirectCode should store a 1-QW DIRECT length");
        });

        tc.Run("SmoothMotionPacer schedules extra phases within 85% budget and trips breaker on overload", [](TestCase &t)
        {
            ps2host::SmoothMotionPacer pacer;
            ps2host::SmoothMotionPacerConfig cfg{};
            cfg.refreshHz = 120.0;
            cfg.targetFps = 120;

            double nowS = 1.0;
            for (int i = 1; i <= 8; ++i)
            {
                nowS += 1.0 / 60.0;
                pacer.onRealFrame(nowS, static_cast<uint64_t>(i), static_cast<uint64_t>(i), true, cfg);
                pacer.recordRedrawCost(0.002);
            }
            t.IsTrue(pacer.plannedExtra() == 1, "120 Hz over 60 Hz should plan 1 extra frame");
            double phaseT = 0.0;
            t.IsTrue(pacer.popDuePhase(nowS + 0.009, phaseT), "extra phase should become due mid-interval");
            t.IsTrue(phaseT > 0.4 && phaseT < 0.6, "single extra frame should be at phase ~0.5");

            // Simulate consecutive late real flips -> overload breaker trips
            nowS += 0.030;
            pacer.onRealFrame(nowS, 9u, 9u, true, cfg);
            nowS += 0.030;
            pacer.onRealFrame(nowS, 10u, 10u, true, cfg);
            t.IsTrue(pacer.breakerTripped(), "breaker should trip after 2 late flips");
            t.Equals(pacer.plannedExtra(), 0, "tripped breaker should schedule 0 extra frames");
        });

        tc.Run("SmoothMotionMatcher fits rigid camera, interpolates scene triangle/background, and keeps UI unchanged", [](TestCase &t)
        {
            struct GpuTriMirror
            {
                int32_t bounds[4];
                int32_t vx[4];
                int32_t vy[4];
                float s[4];
                float t[4];
                float q[4];
                float uv01[4];
                float uv2_pad[4];
                double z0, z1, z2, invArea;
                uint32_t rgba[4];
                uint32_t fogColor;
                uint32_t frameInfo;
                uint32_t fbmsk;
                uint32_t depthInfo;
                uint32_t testLo;
                uint32_t alphaLo;
                uint32_t alphaFix;
                uint32_t tbp0;
                uint32_t texMeta;
                uint32_t texDim;
                uint32_t clampLo;
                uint32_t clampHi;
                uint32_t texaPacked;
                uint32_t pad0, pad1, hdSubRect;
                double invAreaSample;
            };
            static_assert(sizeof(GpuTriMirror) <= 256u, "GpuTriMirror size");

            GSRedrawSnapshot older{}, newer{};
            older.displayFbp = newer.displayFbp = 0u;
            older.width = newer.width = 640u;
            older.height = newer.height = 448u;
            older.scale = newer.scale = 1u;

            auto makeTri = [](float x0, float y0, float x1, float y1, float x2, float y2,
                              float wx0, float wy0, float wz0, float wx1, float wy1, float wz1, float wx2, float wy2, float wz2,
                              GSDrawTag tag) {
                GSRedrawDraw d{};
                d.isTriangle = true;
                d.drawTag = tag;
                d.scissorX1 = 639;
                d.scissorY1 = 447;
                d.origX[0] = x0; d.origY[0] = y0;
                d.origX[1] = x1; d.origY[1] = y1;
                d.origX[2] = x2; d.origY[2] = y2;
                d.sources[0] = {101u, {wx0, wy0, wz0}, 1.0f, 0, 0, GSVertexSourceKind::Vu1World};
                d.sources[1] = {102u, {wx1, wy1, wz1}, 1.0f, 0, 0, GSVertexSourceKind::Vu1World};
                d.sources[2] = {103u, {wx2, wy2, wz2}, 1.0f, 0, 0, GSVertexSourceKind::Vu1World};
                GpuTriMirror tri{};
                tri.vx[0] = static_cast<int32_t>(x0 * 16.0f); tri.vy[0] = static_cast<int32_t>(y0 * 16.0f);
                tri.vx[1] = static_cast<int32_t>(x1 * 16.0f); tri.vy[1] = static_cast<int32_t>(y1 * 16.0f);
                tri.vx[2] = static_cast<int32_t>(x2 * 16.0f); tri.vy[2] = static_cast<int32_t>(y2 * 16.0f);
                std::memcpy(d.gpuDraw, &tri, sizeof(tri));
                return d;
            };

            older.draws.push_back(makeTri(100.0f, 100.0f, 200.0f, 100.0f, 100.0f, 200.0f,
                                          0.0f, 0.0f, 10.0f, 10.0f, 0.0f, 10.0f, 0.0f, 10.0f, 10.0f, GSDrawTag::Scene));
            newer.draws.push_back(makeTri(120.0f, 100.0f, 220.0f, 100.0f, 120.0f, 200.0f,
                                          2.0f, 0.0f, 10.0f, 12.0f, 0.0f, 10.0f, 2.0f, 10.0f, 10.0f, GSDrawTag::Scene));
            // UI triangle must remain untouched
            older.draws.push_back(makeTri(10.0f, 10.0f, 40.0f, 10.0f, 10.0f, 40.0f,
                                          0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, GSDrawTag::Ui));
            newer.draws.push_back(makeTri(30.0f, 10.0f, 60.0f, 10.0f, 30.0f, 40.0f,
                                          0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, GSDrawTag::Ui));

            ps2host::SmoothMotionMatcher matcher;
            GSCameraData cam{};
            const auto fit = matcher.fit(older, newer, cam, cam);
            t.IsTrue(fit.ok, "matcher fit should succeed");
            t.IsTrue(fit.hasCameraFit, "Horn rigid camera fit should succeed with 3 world pairs");

            std::vector<GSRedrawDraw> placed;
            matcher.place(newer, cam, cam, fit, 0.5, placed);
            GpuTriMirror outScene{}, outUi{};
            std::memcpy(&outScene, placed[0].gpuDraw, sizeof(outScene));
            std::memcpy(&outUi, placed[1].gpuDraw, sizeof(outUi));
            t.Equals(outScene.vx[0], static_cast<int32_t>(110.0f * 16.0f), "scene triangle vx[0] should interpolate to midpoint 110");
            t.Equals(outUi.vx[0], static_cast<int32_t>(30.0f * 16.0f), "UI triangle must not be interpolated");
        });

        tc.Run("GSVulkanBackend captures GSRedrawSnapshot for SmoothMotionMatcher at 2x scale", [](TestCase &t)
        {
            auto vk = GSVulkanBackend::CreateIfAvailable();
            if (!vk)
                return;

            ps2post::resetDefaults();
            ps2post::smoothMotion.store(true, std::memory_order_relaxed);

            GSVulkanBackend *rawVk = static_cast<GSVulkanBackend *>(vk.get());
            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            GSRegisters regs{};
            regs.pmode = 0x1ull;
            regs.dispfb1 = 0ull | (10ull << 9u) | (static_cast<uint64_t>(GS_PSM_CT32) << 15u);
            regs.display1 = (3ull << 23u) | ((64ull * 4ull - 1ull) << 32u) | (63ull << 44u);
            regs.smode2 = 0x3ull;

            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), &regs);
            gs.setRasterBackend(std::move(vk));
            rawVk->SetRenderScale(2u, GSScaleMode::Hardware);
            rawVk->SetSeparateUiChecker(&ps2post::isUiSeparationActive);

            auto makeFrame = [&](float dx, uint64_t vsyncTick, FramePacket &outPkt) {
                GSPrimitiveBatch tri{};
                tri.vertexCount = 3u;
                tri.state.prim.type = GS_PRIM_TRIANGLE;
                tri.state.prim.fst = true;
                tri.state.context.frame.fbp = 0u;
                tri.state.context.frame.fbw = 10u;
                tri.state.context.frame.psm = GS_PSM_CT32;
                tri.state.context.zbuf.zbp = 140u;
                tri.state.context.zbuf.psm = GS_PSM_Z24;
                tri.state.context.zbuf.zmask = true;
                tri.state.context.scissor = {0u, 63u, 0u, 63u};
                tri.state.drawTag = GSDrawTag::Scene;
                tri.state.drawTagExplicit = true;
                tri.vertices[0] = {10.0f + dx, 10.0f, 100.0, 255, 0, 0, 128, 1.0f, 0, 0, 0, 0, 0};
                tri.vertices[1] = {40.0f + dx, 10.0f, 100.0, 255, 0, 0, 128, 1.0f, 0, 0, 0, 0, 0};
                tri.vertices[2] = {10.0f + dx, 40.0f, 100.0, 255, 0, 0, 128, 1.0f, 0, 0, 0, 0, 0};
                tri.vertexSources[0] = {1001u, {1.0f + dx, 1.0f, 10.0f}, 1.0f, 0, 0, GSVertexSourceKind::Vu1World};
                tri.vertexSources[1] = {1002u, {4.0f + dx, 1.0f, 10.0f}, 1.0f, 0, 0, GSVertexSourceKind::Vu1World};
                tri.vertexSources[2] = {1003u, {1.0f + dx, 4.0f, 10.0f}, 1.0f, 0, 0, GSVertexSourceKind::Vu1World};

                GSPrimitiveBatch ui{};
                ui.vertexCount = 2u;
                ui.state.prim.type = GS_PRIM_SPRITE;
                ui.state.prim.fst = true;
                ui.state.context.frame = tri.state.context.frame;
                ui.state.context.zbuf = tri.state.context.zbuf;
                ui.state.context.scissor = tri.state.context.scissor;
                ui.state.drawTag = GSDrawTag::Ui;
                ui.state.drawTagExplicit = true;
                ui.vertices[0] = {4.0f, 4.0f, 1.0, 255, 255, 255, 128, 1.0f, 0, 0, 0, 0, 0};
                ui.vertices[1] = {12.0f, 12.0f, 1.0, 255, 255, 255, 128, 1.0f, 0, 0, 0, 0, 0};

                rawVk->Submit(tri);
                rawVk->Submit(ui);
                return gs.latchHostFramePacketGpu(0u, outPkt, false, vsyncTick);
            };

            FramePacket pkt1{}, pkt2{};
            t.IsTrue(makeFrame(0.0f, 1ull, pkt1), "frame 1 Vulkan present should succeed");
            t.IsTrue(makeFrame(10.0f, 2ull, pkt2), "frame 2 Vulkan present should succeed");
            t.IsTrue(pkt1.redraw != nullptr && pkt2.redraw != nullptr, "both frames should carry GSRedrawSnapshot");
            t.IsTrue(pkt2.redraw->vramBuffer != 0u && pkt2.redraw->clutBuffer != 0u, "snapshot must hold VRAM/CLUT buffers");
            t.Equals(pkt2.redraw->scale, 2u, "snapshot must capture 2x scale");
            t.IsTrue(pkt2.ui.valid, "UI separation must remain active while Smooth Motion is enabled");
            t.Equals(pkt2.redraw->draws.size(), size_t{1u}, "UI draw must be excluded from scene redraw snapshot");

            ps2host::SmoothMotionMatcher matcher;
            const auto fit = matcher.fit(*pkt1.redraw, *pkt2.redraw, pkt1.camera, pkt2.camera);
            t.IsTrue(fit.ok && fit.hasCameraFit, "matcher should fit rigid transform from live GSVulkanBackend snapshots");

            std::vector<GSRedrawDraw> placed;
            matcher.place(*pkt2.redraw, pkt1.camera, pkt2.camera, fit, 0.5, placed);
            t.Equals(placed.size(), size_t{1u}, "placed draws count");
            int32_t vx0 = 0;
            std::memcpy(&vx0, placed[0].gpuDraw + 16u, sizeof(vx0));
            t.Equals(vx0, static_cast<int32_t>(15.0f * 16.0f), "placed triangle vx[0] should be midpoint 15.0 * 16");

            ps2post::resetDefaults();
        });

        tc.Run("GSVulkanBackend concurrent Submit and SmoothMotion present does not race on m_redrawDraws", [](TestCase &t)
        {
            auto vk = GSVulkanBackend::CreateIfAvailable();
            if (!vk)
                return;

            ps2post::resetDefaults();
            ps2post::smoothMotion.store(true, std::memory_order_relaxed);

            GSVulkanBackend *rawVk = static_cast<GSVulkanBackend *>(vk.get());
            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            GSRegisters regs{};
            regs.pmode = 0x1ull;
            regs.dispfb1 = 0ull | (10ull << 9u) | (static_cast<uint64_t>(GS_PSM_CT32) << 15u);
            regs.display1 = (3ull << 23u) | ((64ull * 4ull - 1ull) << 32u) | (63ull << 44u);
            regs.smode2 = 0x3ull;

            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), &regs);
            gs.setRasterBackend(std::move(vk));
            rawVk->SetRenderScale(2u, GSScaleMode::Hardware);

            GSPrimitiveBatch tri{};
            tri.vertexCount = 3u;
            tri.state.prim.type = GS_PRIM_TRIANGLE;
            tri.state.prim.fst = true;
            tri.state.context.frame.fbp = 0u;
            tri.state.context.frame.fbw = 10u;
            tri.state.context.frame.psm = GS_PSM_CT32;
            tri.state.context.zbuf.zbp = 140u;
            tri.state.context.zbuf.psm = GS_PSM_Z24;
            tri.state.context.zbuf.zmask = true;
            tri.state.context.scissor = {0u, 63u, 0u, 63u};
            tri.state.drawTag = GSDrawTag::Scene;
            tri.state.drawTagExplicit = true;
            tri.vertices[0] = {10.0f, 10.0f, 100.0, 255, 0, 0, 128, 1.0f, 0, 0, 0, 0, 0};
            tri.vertices[1] = {40.0f, 10.0f, 100.0, 255, 0, 0, 128, 1.0f, 0, 0, 0, 0, 0};
            tri.vertices[2] = {10.0f, 40.0f, 100.0, 255, 0, 0, 128, 1.0f, 0, 0, 0, 0, 0};
            tri.vertexSources[0] = {1001u, {1.0f, 1.0f, 10.0f}, 1.0f, 0, 0, GSVertexSourceKind::Vu1World};
            tri.vertexSources[1] = {1002u, {4.0f, 1.0f, 10.0f}, 1.0f, 0, 0, GSVertexSourceKind::Vu1World};
            tri.vertexSources[2] = {1003u, {1.0f, 4.0f, 10.0f}, 1.0f, 0, 0, GSVertexSourceKind::Vu1World};

            std::atomic<bool> stop{false};
            std::thread producer([&]() {
                while (!stop.load(std::memory_order_relaxed))
                {
                    for (int i = 0; i < 64; ++i)
                        rawVk->Submit(tri);
                    std::this_thread::yield();
                }
            });

            bool allOk = true;
            for (uint64_t tick = 1ull; tick <= 80ull; ++tick)
            {
                FramePacket pkt{};
                if (!gs.latchHostFramePacketGpu(0u, pkt, false, tick) || !pkt.redraw)
                {
                    allOk = false;
                    break;
                }
            }
            stop.store(true, std::memory_order_relaxed);
            producer.join();

            t.IsTrue(allOk, "concurrent Submit and SmoothMotion present must keep m_redrawDraws safe");

            // Also cover hold + gpuCandFallback path (dispfb1 points to black fbp=0 while context frame points to 0x46).
            GSPrimitiveBatch triAlt = tri;
            triAlt.state.context.frame.fbp = 0x46u;
            triAlt.state.context.test = 0x30000ull; // ZTE=1, ZTST=ALWAYS
            gs.writeRegister(0x4Cu, 0x46ull | (10ull << 16u) | (static_cast<uint64_t>(GS_PSM_CT32) << 24u));
            GSPrimitiveBatch blk = tri;
            blk.state.prim.type = GS_PRIM_SPRITE;
            blk.state.context.test = 0x30000ull;
            blk.state.drawTag = GSDrawTag::Background;
            blk.vertices[0] = {0.0f, 0.0f, 1.0, 0, 0, 0, 128, 1.0f, 0, 0, 0, 0, 0};
            blk.vertices[1] = {64.0f, 64.0f, 1.0, 0, 0, 0, 128, 1.0f, 0, 0, 0, 0, 0};
            blk.vertexCount = 2u;

            std::atomic<bool> stopCand{false};
            std::thread candProducer([&]() {
                while (!stopCand.load(std::memory_order_relaxed))
                {
                    for (int i = 0; i < 16; ++i)
                        rawVk->Submit(triAlt);
                    std::this_thread::yield();
                }
            });

            bool candOk = true;
            for (uint64_t tick = 81ull; tick <= 105ull; ++tick)
            {
                rawVk->Submit(blk);
                rawVk->Submit(triAlt);
                FramePacket pktCand{};
                if (!gs.latchHostFramePacketGpu(0u, pktCand, false, tick) || !pktCand.redraw ||
                    pktCand.redraw->sourceFbp != 0x46u || pktCand.redraw->draws.empty())
                {
                    candOk = false;
                    break;
                }
            }
            stopCand.store(true, std::memory_order_relaxed);
            candProducer.join();

            t.IsTrue(candOk, "gpuCandFallback concurrent SmoothMotion must update sourceFbp and preserve candidate draws");
            ps2post::resetDefaults();
        });

        tc.Run("SmoothMotion keeps stagingTexOff active and materializes deferred uploads for redraw", [](TestCase &t)
        {
            auto vk = GSVulkanBackend::CreateIfAvailable();
            if (!vk)
                return;

            ps2post::resetDefaults();
            ps2post::smoothMotion.store(true, std::memory_order_relaxed);

            GSVulkanBackend *rawVk = static_cast<GSVulkanBackend *>(vk.get());
            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            GSRegisters regs{};
            regs.pmode = 0x1ull;
            regs.dispfb1 = 0ull | (10ull << 9u) | (static_cast<uint64_t>(GS_PSM_CT32) << 15u);
            regs.display1 = (3ull << 23u) | ((64ull * 4ull - 1ull) << 32u) | (63ull << 44u);
            regs.smode2 = 0x3ull;

            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), &regs);
            gs.setRasterBackend(std::move(vk));
            rawVk->SetRenderScale(2u, GSScaleMode::Hardware);

            // Upload an 8x8 PSMCT32 texture at tbp0=0x2000 (block 0x2000, page 0x100) via BITBLTBUF/HWREG
            // so it enters m_deferredUploads.
            const uint64_t bitblt = (0x2000ull << 32u) | (1ull << 48u) | (static_cast<uint64_t>(GS_PSM_CT32) << 56u);
            gs.writeRegister(GS_REG_BITBLTBUF, bitblt);
            gs.writeRegister(GS_REG_TRXPOS, 0ull);
            gs.writeRegister(GS_REG_TRXREG, 8ull | (8ull << 32u));
            gs.writeRegister(GS_REG_TRXDIR, 0ull);
            const uint64_t texQword = 0xFF112233FF112233ull;
            for (int i = 0; i < 32; ++i)
                gs.writeRegister(GS_REG_HWREG, texQword);

            // Draw a textured sprite reading that deferred PSMCT32 upload (uses stagingTexOff).
            GSPrimitiveBatch spr{};
            spr.vertexCount = 2u;
            spr.state.prim.type = GS_PRIM_SPRITE;
            spr.state.prim.tme = true;
            spr.state.prim.fst = true;
            spr.state.context.frame.fbp = 0u;
            spr.state.context.frame.fbw = 10u;
            spr.state.context.frame.psm = GS_PSM_CT32;
            spr.state.context.tex0.tbp0 = 0x2000u;
            spr.state.context.tex0.tbw = 1u;
            spr.state.context.tex0.psm = GS_PSM_CT32;
            spr.state.context.tex0.tw = 3u;
            spr.state.context.tex0.th = 3u;
            spr.state.context.scissor = {0u, 639u, 0u, 447u};
            spr.state.drawTag = GSDrawTag::Background;
            spr.state.drawTagExplicit = true;
            spr.vertices[0] = {0.0f, 0.0f, 1.0, 128, 128, 128, 128, 1.0f, 0.0f, 0.0f, 0, 0, 0};
            spr.vertices[1] = {8.0f, 8.0f, 1.0, 128, 128, 128, 128, 1.0f, 0.0f, 0.0f, 7 << 4, 7 << 4, 0};
            rawVk->Submit(spr);

            // Also submit an offscreen-FBP draw so m_redrawDraws compaction retains keep > 0.
            GSPrimitiveBatch offscreen = spr;
            offscreen.state.context.frame.fbp = 0x46u;
            offscreen.state.prim.tme = false;
            rawVk->Submit(offscreen);

            // Call PresentGpu directly (without GS::Flush) so m_deferredUploads is still pending on entry.
            GSPresentationRequest req{};
            req.pmode = regs.pmode;
            req.smode2 = regs.smode2;
            req.dispfb1 = regs.dispfb1;
            req.display1 = regs.display1;
            req.vsyncTick = 1ull;
            GSGpuFrame gpuOut{};
            t.IsTrue(rawVk->PresentGpu(req, gpuOut), "PresentGpu should succeed with pending deferred uploads");
            t.IsTrue(gpuOut.redraw != nullptr && gpuOut.redraw->draws.size() == 1u,
                     "redraw snapshot should contain only the display FBP sprite draw");
            t.IsTrue(gpuOut.redraw && gpuOut.redraw->vramBuffer != 0u && gpuOut.redraw->clutBuffer != 0u,
                     "redraw snapshot should provide VRAM/CLUT buffers after deferred upload materialization");

            // Now present the offscreen FBP and verify the retained offscreen draw was preserved by compaction.
            req.dispfb1 = 0x46ull | (10ull << 9u) | (static_cast<uint64_t>(GS_PSM_CT32) << 15u);
            req.vsyncTick = 2ull;
            GSGpuFrame gpuOutOff{};
            t.IsTrue(rawVk->PresentGpu(req, gpuOutOff), "PresentGpu on offscreen FBP should succeed");
            t.IsTrue(gpuOutOff.redraw != nullptr && gpuOutOff.redraw->draws.size() == 1u &&
                         gpuOutOff.redraw->draws.front().fbp == 0x46u * 32u,
                     "m_redrawDraws in-place compaction must retain unconsumed offscreen draws");
            ps2post::resetDefaults();
        });

        tc.Run("Solid-color clears alone do not promote FramePacket contentAspect to 16:9", [](TestCase &t)
        {
            auto vk = GSVulkanBackend::CreateIfAvailable();
            if (!vk)
                return;

            GSVulkanBackend *rawVk = static_cast<GSVulkanBackend *>(vk.get());
            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            GSRegisters regs{};
            regs.pmode = 0x1ull;
            regs.dispfb1 = 0ull | (10ull << 9u) | (static_cast<uint64_t>(GS_PSM_CT32) << 15u);
            regs.display1 = (3ull << 23u) | ((640ull * 4ull - 1ull) << 32u) | (447ull << 44u);
            regs.smode2 = 0x3ull;

            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), &regs);
            gs.setRasterBackend(std::move(vk));
            rawVk->SetRenderScale(2u, GSScaleMode::Hardware);

            ps2post::resetDefaults();
            ps2post::aspectMode.store(static_cast<int>(ps2post::AspectMode::SixteenNine), std::memory_order_relaxed);
            gs.setFrameContentAspect(0.0f);

            GSPrimitiveBatch solidClear{};
            solidClear.vertexCount = 2u;
            solidClear.state.prim.type = GS_PRIM_SPRITE;
            solidClear.state.prim.tme = false;
            solidClear.state.prim.abe = false;
            solidClear.state.context.frame.fbp = 0u;
            solidClear.state.context.frame.fbw = 10u;
            solidClear.state.context.frame.psm = GS_PSM_CT32;
            solidClear.state.context.scissor = {0u, 639u, 0u, 447u};
            solidClear.state.drawTag = GSDrawTag::Scene;
            solidClear.state.drawTagExplicit = true;
            solidClear.vertices[0] = {0.0f, 0.0f, 1.0, 255, 255, 255, 128, 1.0f, 0.0f, 0.0f, 0, 0, 0};
            solidClear.vertices[1] = {640.0f, 448.0f, 1.0, 255, 255, 255, 128, 1.0f, 0.0f, 0.0f, 0, 0, 0};
            rawVk->Submit(solidClear);

            FramePacket pkt{};
            t.IsTrue(gs.latchHostFramePacketGpu(0u, pkt, false, 1ull), "solid clear packet should latch");
            t.IsFalse(pkt.color.widescreen2dBackdrop, "solid clear must not flag widescreen2dBackdrop");
            t.Equals(pkt.contentAspect, 0.0f, "solid clear alone must not dynamically promote contentAspect to 16:9");

            ps2post::resetDefaults();
            gs.setRasterBackend(nullptr);
        });

        tc.Run("smooth redraw regression guards retained overlays, multi-frame concatenation, epoch growth, and texture hazards", [](TestCase &t)
        {
            auto makeClearSprite = [](uint32_t fbpBlock) {
                GSRedrawDraw d{};
                d.isTriangle = false;
                d.drawTag = GSDrawTag::Scene;
                d.hwKey = (0xF << 2) | (1 << 6) | (1 << 8); // 0x17c: blend=0, rgba=F, ztst=ALWAYS, zwrt=1, no tex/ate/msk
                d.fbp = fbpBlock;
                d.fbw = 10u;
                d.binX0 = 0;
                d.binY0 = 0;
                d.binX1 = 640;
                d.binY1 = 224;
                d.scissorX0 = 0;
                d.scissorY0 = 0;
                d.scissorX1 = 639;
                d.scissorY1 = 223;
                d.origX[0] = 0.0f;
                d.origY[0] = 0.0f;
                d.origX[1] = 640.0f;
                d.origY[1] = 224.0f;
                return d;
            };

            // 1. Self-contained check rejects empty, truncated, small overlay, blended pass, and invalidated VRAM textures.
            {
                GSRedrawSnapshot snap{};
                snap.width = 640u;
                snap.height = 224u;
                t.IsFalse(VkPresenter::isRedrawSnapshotSelfContained(snap), "empty draws must be rejected");

                GSRedrawDraw overlay = makeClearSprite(0u);
                overlay.scissorX1 = 120;
                overlay.scissorY1 = 80;
                overlay.origX[1] = 120.0f;
                overlay.origY[1] = 80.0f;
                snap.draws.push_back(overlay);
                t.IsFalse(VkPresenter::isRedrawSnapshotSelfContained(snap), "small UI/overlay pass must be rejected");

                snap.draws.clear();
                GSRedrawDraw blended = makeClearSprite(0u);
                blended.hwKey |= 1; // alpha blended fade
                snap.draws.push_back(blended);
                t.IsFalse(VkPresenter::isRedrawSnapshotSelfContained(snap), "blended full-screen draw must be rejected");

                snap.draws.clear();
                GSRedrawDraw opaque = makeClearSprite(0u);
                snap.draws.push_back(opaque);
                t.IsTrue(VkPresenter::isRedrawSnapshotSelfContained(snap), "full opaque scene clear is self-contained");

                snap.hasTruncatedDraws = true;
                t.IsFalse(VkPresenter::isRedrawSnapshotSelfContained(snap), "truncated draw list must be rejected");
                snap.hasTruncatedDraws = false;

                GSRedrawDraw texDraw = makeClearSprite(0u);
                texDraw.hwKey |= 0x400; // gshw::kKeyTex
                texDraw.vramTexInvalidated = true;
                texDraw.hdKey = 0u;
                snap.draws.push_back(texDraw);
                t.IsFalse(VkPresenter::isRedrawSnapshotSelfContained(snap), "invalidated non-HD VRAM texture must be rejected");
            }

            // 2. Per-FBP full clear prunes concatenated stale frames on that FBP while preserving partner buffers.
            {
                GSVulkanBackend vk;
                auto makeSceneTri = [](uint32_t fbpBlock) {
                    GSRedrawDraw tri{};
                    tri.isTriangle = true;
                    tri.drawTag = GSDrawTag::Scene;
                    tri.hwKey = (0xF << 2) | (2 << 6) | 1;
                    tri.fbp = fbpBlock;
                    tri.fbw = 10u;
                    return tri;
                };
                for (int i = 0; i < 4; ++i)
                    vk.RecordRedrawDrawForTests(makeSceneTri(0u));
                for (int i = 0; i < 3; ++i)
                    vk.RecordRedrawDrawForTests(makeSceneTri(0x46u));
                t.Equals(vk.RedrawDrawCountForTests(), size_t(7u), "draws on both buffers accumulate before clear");

                vk.RecordRedrawDrawForTests(makeClearSprite(0u));
                t.Equals(vk.RedrawDrawCountForTests(), size_t(4u),
                         "full opaque clear on fbp=0 must prune stale fbp=0 draws while keeping partner fbp=0x46");
            }

            // 3. Epoch pruning drops abandoned offscreen FBP draws after >2 consume epochs.
            {
                GSVulkanBackend vk;
                vk.RecordRedrawDrawForTests(makeClearSprite(0x1680u)); // offscreen 0x1680 block
                t.Equals(vk.RedrawDrawCountForTests(), size_t(1u), "offscreen draw recorded");
                for (int e = 0; e < 2; ++e)
                    (void)vk.ConsumeRedrawSnapshotForTests(0u, 0u);
                t.Equals(vk.RedrawDrawCountForTests(), size_t(1u), "offscreen draw kept within 2 consume epochs");
                (void)vk.ConsumeRedrawSnapshotForTests(0u, 0u);
                t.Equals(vk.RedrawDrawCountForTests(), size_t(0u), "abandoned offscreen draw pruned after >2 consume epochs");
            }

            // 4. Mid-frame host->VRAM texture overwrite and GPU offscreen batch write flag vramTexInvalidated.
            {
                ps2post::resetDefaults();
                ps2post::smoothMotion.store(true, std::memory_order_relaxed);
                GSVulkanBackend vk;
                const uint32_t texBlock = 0x1544u;
                const uint32_t texPage = texBlock >> 5u;
                GSRedrawDraw texDraw = makeClearSprite(0u);
                texDraw.hwKey |= 0x400; // kKeyTex
                texDraw.usesVramTex = true;
                texDraw.tbp0 = texBlock;
                texDraw.texMeta = 1u | (static_cast<uint32_t>(GS_PSM_CT32) << 6u);
                texDraw.texDim = 64u | (64u << 16u);
                texDraw.texFirst = texPage;
                texDraw.texLast = texPage;
                vk.RecordRedrawDrawForTests(texDraw);
                vk.NoteRedrawTransferForTests(texBlock, 1u, GS_PSM_CT32, 0u, 0u, 64u, 64u, 0u, 4096u, false);
                auto snap = vk.ConsumeRedrawSnapshotForTests(0u, 0u);
                t.Equals(snap->draws.size(), size_t(1u), "snapshot contains recorded draw");
                t.IsTrue(snap->draws[0].vramTexInvalidated, "overwritten VRAM texture block must flag vramTexInvalidated");
                t.IsFalse(VkPresenter::isRedrawSnapshotSelfContained(*snap), "snapshot with overwritten texture must be rejected");

                GSVulkanBackend vkGpu;
                const uint32_t offBlock = 0x1680u;
                const uint32_t offPage = offBlock >> 5u;
                GSRedrawDraw gpuTex = makeClearSprite(0u);
                gpuTex.hwKey |= 0x400;
                gpuTex.usesVramTex = true;
                gpuTex.texFromGpuFb = false;
                gpuTex.tbp0 = offBlock;
                gpuTex.texMeta = 1u | (static_cast<uint32_t>(GS_PSM_CT32) << 6u);
                gpuTex.texDim = 64u | (64u << 16u);
                gpuTex.texFirst = offPage;
                gpuTex.texLast = offPage;
                vkGpu.NoteRedrawGpuBatchForTests(offPage);
                vkGpu.RecordRedrawDrawForTests(gpuTex);
                auto snapGpu = vkGpu.ConsumeRedrawSnapshotForTests(0u, 0u);
                t.Equals(snapGpu->draws.size(), size_t(1u), "gpu hazard snapshot contains draw");
                t.IsTrue(snapGpu->draws[0].vramTexInvalidated, "GPU-written block without texFromGpuFb must flag vramTexInvalidated");
                ps2post::resetDefaults();
            }
        });

        tc.Run("SmoothMotionMatcher::place culls out-of-scissor/zero-area draws and rejects partial w<=1e-5 clipping", [](TestCase &t)
        {
            GSRedrawSnapshot newer{};
            newer.width = 640u;
            newer.height = 448u;
            newer.scale = 1u;

            ps2host::SmoothMotionMatcher::FitResult fit{};
            fit.ok = true;

            // 1. BackgroundSprite shifted completely outside scissor -> culled from outDraws.
            GSRedrawDraw bg{};
            bg.isTriangle = false;
            bg.drawTag = GSDrawTag::Background;
            bg.scissorX0 = 0; bg.scissorY0 = 0;
            bg.scissorX1 = 63; bg.scissorY1 = 63;
            GpuSpriteDraw spr{};
            spr.drawX0 = 0; spr.drawY0 = 0; spr.drawW = 32; spr.drawH = 32;
            spr.unclippedX0 = 0; spr.unclippedY0 = 0;
            std::memcpy(bg.gpuDraw, &spr, sizeof(spr));
            newer.draws.push_back(bg);
            ps2host::SmoothMotionMatcher::DrawPlan bgPlan{};
            bgPlan.cls = ps2host::SmoothMotionMatcher::DrawClass::BackgroundSprite;
            bgPlan.bgDx = -200.0f; // at phaseT=0.5 shifts +100px right, past scissorX1=63
            fit.plans.push_back(bgPlan);

            // 2. MatchedVertex triangle that collapses to zero area at phaseT=0.5 -> culled from outDraws.
            GSRedrawDraw triCollapse{};
            triCollapse.isTriangle = true;
            triCollapse.drawTag = GSDrawTag::Scene;
            triCollapse.scissorX0 = 0; triCollapse.scissorY0 = 0;
            triCollapse.scissorX1 = 639; triCollapse.scissorY1 = 447;
            triCollapse.origX[0] = 10.0f; triCollapse.origY[0] = 10.0f;
            triCollapse.origX[1] = 20.0f; triCollapse.origY[1] = 20.0f;
            triCollapse.origX[2] = 30.0f; triCollapse.origY[2] = 10.0f;
            newer.draws.push_back(triCollapse);
            ps2host::SmoothMotionMatcher::DrawPlan colPlan{};
            colPlan.cls = ps2host::SmoothMotionMatcher::DrawClass::MatchedVertex;
            colPlan.hasVertOlder[0] = true;
            colPlan.hasVertOlder[1] = true;
            colPlan.hasVertOlder[2] = true;
            // Average of older and newer puts all 3 vertices on y=20 -> area == 0 at phaseT=0.5
            colPlan.olderX[0] = 10.0f; colPlan.olderY[0] = 30.0f;
            colPlan.olderX[1] = 20.0f; colPlan.olderY[1] = 20.0f;
            colPlan.olderX[2] = 30.0f; colPlan.olderY[2] = 30.0f;
            fit.plans.push_back(colPlan);

            // 3. Path2Perspective triangle where 1 vertex lands behind camera (w <= 1e-5) -> keep original triangle intact.
            GSRedrawDraw triPersp{};
            triPersp.isTriangle = true;
            triPersp.drawTag = GSDrawTag::Scene;
            triPersp.scissorX0 = 0; triPersp.scissorY0 = 0;
            triPersp.scissorX1 = 639; triPersp.scissorY1 = 447;
            // Viewport [0,0,640,480]; z = +2 for v0,v1 and z = +0.5 for v2 while tInterp.z = -1.0 moves v2 behind w<=0.
            triPersp.origX[0] = 320.0f; triPersp.origY[0] = 240.0f; triPersp.q[0] = 0.5f;
            triPersp.origX[1] = 480.0f; triPersp.origY[1] = 240.0f; triPersp.q[1] = 0.5f;
            triPersp.origX[2] = 320.0f; triPersp.origY[2] = 360.0f; triPersp.q[2] = 2.0f;
            GpuTriangleDraw triP{};
            triP.vx[0] = static_cast<int32_t>(triPersp.origX[0] * 16.0f);
            triP.vy[0] = static_cast<int32_t>(triPersp.origY[0] * 16.0f);
            triP.vx[1] = static_cast<int32_t>(triPersp.origX[1] * 16.0f);
            triP.vy[1] = static_cast<int32_t>(triPersp.origY[1] * 16.0f);
            triP.vx[2] = static_cast<int32_t>(triPersp.origX[2] * 16.0f);
            triP.vy[2] = static_cast<int32_t>(triPersp.origY[2] * 16.0f);
            std::memcpy(triPersp.gpuDraw, &triP, sizeof(triP));
            newer.draws.push_back(triPersp);
            ps2host::SmoothMotionMatcher::DrawPlan pPlan{};
            pPlan.cls = ps2host::SmoothMotionMatcher::DrawClass::Path2Perspective;
            fit.plans.push_back(pPlan);

            fit.hasCameraFit = true;
            fit.q[0] = 1.0;
            fit.R[0][0] = fit.R[1][1] = fit.R[2][2] = 1.0;
            fit.t[2] = 2.0; // invT.z = -2.0 -> at phaseT=0.5, tInterp.z = -1.0 (v2 z: 0.5 - 1.0 = -0.5 <= 1e-5)

            GSCameraData cam{};
            cam.valid = true;
            cam.clipSpace = true;
            cam.viewport[2] = 640.0f;
            cam.viewport[3] = 480.0f;
            // Simple invertible projection: x'=x, y'=y, z'=1, w'=z.
            cam.proj[0] = 1.0f;
            cam.proj[5] = 1.0f;
            cam.proj[11] = 1.0f;
            cam.proj[14] = 1.0f;

            ps2host::SmoothMotionMatcher matcher;
            std::vector<GSRedrawDraw> placed;
            matcher.place(newer, cam, cam, fit, 0.5, placed);

            t.Equals(placed.size(), size_t{1u},
                     "culled out-of-scissor sprite and zero-area triangle must be removed, leaving only unclipped triangle");
            if (placed.size() == 1u)
            {
                GpuTriangleDraw outTri{};
                std::memcpy(&outTri, placed[0].gpuDraw, sizeof(outTri));
                t.Equals(outTri.vx[0], triP.vx[0], "partially clipped Path2Perspective rejects reprojection for all vertices");
                t.Equals(outTri.vx[1], triP.vx[1], "front vertices must not tear away from behind-camera vertex");
                t.Equals(outTri.vy[2], triP.vy[2], "clipped vertex remains intact");
            }
        });

        tc.Run("GSVulkanBackend BeginTransfer dir=2 non-overlapping and mid-frame LoadClut track SmoothMotion hazards", [](TestCase &t)
        {
            auto vk = GSVulkanBackend::CreateIfAvailable();
            if (!vk)
                return;

            ps2post::resetDefaults();
            ps2post::smoothMotion.store(true, std::memory_order_relaxed);
            GSVulkanBackend *rawVk = static_cast<GSVulkanBackend *>(vk.get());
            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            rawVk->Initialize(vram.data(), static_cast<uint32_t>(vram.size()));

            auto submitTexSprite = [&](uint32_t tbp0, uint8_t psm, uint8_t cpsm, uint8_t csa) {
                GSPrimitiveBatch spr{};
                spr.vertexCount = 2u;
                spr.state.prim.type = GS_PRIM_SPRITE;
                spr.state.prim.tme = true;
                spr.state.prim.fst = true;
                spr.state.context.frame.fbp = 0u;
                spr.state.context.frame.fbw = 10u;
                spr.state.context.frame.psm = GS_PSM_CT32;
                spr.state.context.tex0.tbp0 = tbp0;
                spr.state.context.tex0.tbw = 1u;
                spr.state.context.tex0.psm = psm;
                spr.state.context.tex0.tw = 6u;
                spr.state.context.tex0.th = 6u;
                spr.state.context.tex0.cpsm = cpsm;
                spr.state.context.tex0.csa = csa;
                spr.state.context.zbuf.psm = GS_PSM_Z24;
                spr.state.context.zbuf.zmask = true;
                spr.state.textureWidth = 64u;
                spr.state.textureHeight = 64u;
                spr.state.context.scissor = {0, 639, 0, 447};
                spr.state.drawTag = GSDrawTag::Background;
                spr.state.drawTagExplicit = true;
                spr.vertices[0] = {0.0f, 0.0f, 1.0, 128u, 128u, 128u, 128u, 1.0f, 0.0f, 0.0f, 0u, 0u, 0u};
                spr.vertices[1] = {64.0f, 64.0f, 1.0, 128u, 128u, 128u, 128u, 1.0f, 0.0f, 0.0f,
                                   static_cast<uint16_t>(63u << 4u), static_cast<uint16_t>(63u << 4u), 0u};
                rawVk->Submit(spr);
            };

            const uint32_t srcBlock = 0x1000u; // page 128
            const uint32_t dstBlock = 0x2000u; // page 256 (disjoint from srcBlock)
            GSTransferCommand trLocal{};
            trLocal.bitbltbuf.sbp = srcBlock;
            trLocal.bitbltbuf.sbw = 1u;
            trLocal.bitbltbuf.spsm = GS_PSM_CT32;
            trLocal.bitbltbuf.dbp = dstBlock;
            trLocal.bitbltbuf.dbw = 1u;
            trLocal.bitbltbuf.dpsm = GS_PSM_CT32;
            trLocal.trxreg.rrw = 64u;
            trLocal.trxreg.rrh = 64u;
            trLocal.direction = 2u;

            // 1a. Mid-frame non-overlapping dir=2 overwrite invalidates earlier sprite sampling dstBlock.
            submitTexSprite(dstBlock, GS_PSM_CT32, GS_PSM_CT16, 0u);
            rawVk->BeginTransfer(trLocal);
            auto snap1 = rawVk->ConsumeRedrawSnapshotForTests(0u, 0u);
            t.Equals(snap1->draws.size(), size_t{1u}, "dir=2 mid-frame snapshot has sprite");
            t.IsTrue(snap1->draws[0].vramTexInvalidated,
                     "non-overlapping dir=2 copy must invalidate earlier draw sampling destination");

            // 1b. Non-overlapping dir=2 from CPU-uploaded srcBlock keeps post-copy sprite valid (not poisoned as GPU FB).
            GSTransferCommand trHost{};
            trHost.bitbltbuf.dbp = srcBlock;
            trHost.bitbltbuf.dbw = 1u;
            trHost.bitbltbuf.dpsm = GS_PSM_CT32;
            trHost.trxreg.rrw = 64u;
            trHost.trxreg.rrh = 64u;
            trHost.direction = 0u;
            std::vector<uint8_t> zeros(64u * 64u * 4u, 0u);
            rawVk->BeginTransfer(trHost);
            rawVk->UploadImage(zeros.data(), static_cast<uint32_t>(zeros.size()));
            rawVk->BeginTransfer(trLocal);
            submitTexSprite(dstBlock, GS_PSM_CT32, GS_PSM_CT16, 0u);
            auto snap2 = rawVk->ConsumeRedrawSnapshotForTests(0u, 0u);
            t.Equals(snap2->draws.size(), size_t{1u}, "dir=2 cpu-source snapshot has sprite");
            t.IsFalse(snap2->draws[0].vramTexInvalidated,
                      "non-overlapping dir=2 from CPU-uploaded source must stay valid for post-copy draws");

            // 1c. Non-overlapping dir=2 from GPU-written srcBlock propagates GPU-written hazard to dstBlock.
            rawVk->NoteRedrawGpuBatchForTests(srcBlock >> 5u);
            rawVk->BeginTransfer(trLocal);
            submitTexSprite(dstBlock, GS_PSM_CT32, GS_PSM_CT16, 0u);
            auto snap3 = rawVk->ConsumeRedrawSnapshotForTests(0u, 0u);
            t.Equals(snap3->draws.size(), size_t{1u}, "dir=2 gpu-source snapshot has sprite");
            t.IsTrue(snap3->draws[0].vramTexInvalidated,
                     "non-overlapping dir=2 from GPU-written source must mark destination invalidated");

            // 2. Mid-frame LoadClut invalidates earlier indexed draw on same csa while sparing disjoint csa & post-load draws.
            const uint32_t idxBlock = 0x3000u;
            trHost.bitbltbuf.dbp = idxBlock;
            trHost.bitbltbuf.dpsm = GS_PSM_T4;
            trHost.trxreg.rrw = 64u;
            trHost.trxreg.rrh = 64u;
            std::vector<uint8_t> zeros4(64u * 64u / 2u, 0u);
            rawVk->BeginTransfer(trHost);
            rawVk->UploadImage(zeros4.data(), static_cast<uint32_t>(zeros4.size()));

            GSTex0Reg clutTex{};
            clutTex.psm = GS_PSM_T4;
            clutTex.cbp = 0x3400u;
            clutTex.cpsm = GS_PSM_CT16;
            clutTex.csm = 0u;
            clutTex.csa = 0u;
            clutTex.cld = 1u;
            rawVk->LoadClut(clutTex, GSTexClutReg{});

            submitTexSprite(idxBlock, GS_PSM_T4, GS_PSM_CT16, 0u); // [0] csa=0 before overwrite
            submitTexSprite(idxBlock, GS_PSM_T4, GS_PSM_CT16, 1u); // [1] csa=1 disjoint

            clutTex.cbp = 0x3500u;
            rawVk->LoadClut(clutTex, GSTexClutReg{});               // mid-frame overwrite of csa=0
            submitTexSprite(idxBlock, GS_PSM_T4, GS_PSM_CT16, 0u); // [2] csa=0 after overwrite

            auto snapClut = rawVk->ConsumeRedrawSnapshotForTests(0u, 0u);
            t.Equals(snapClut->draws.size(), size_t{3u}, "LoadClut test recorded all 3 indexed sprites");
            if (snapClut->draws.size() == 3u)
            {
                t.IsTrue(snapClut->draws[0].vramTexInvalidated,
                         "earlier draw using overwritten csa=0 CLUT must be invalidated");
                t.IsFalse(snapClut->draws[1].vramTexInvalidated,
                          "disjoint csa=1 draw must stay valid across csa=0 LoadClut");
                t.IsFalse(snapClut->draws[2].vramTexInvalidated,
                          "post-LoadClut csa=0 draw must stay valid");
            }

            // A draw carrying a valid captured CLUT slot stays valid across a mid-frame CLUT overwrite,
            // while a texture VRAM overwrite still invalidates it.
            submitTexSprite(idxBlock, GS_PSM_T4, GS_PSM_CT16, 0u);
            clutTex.cbp = 0x3540u;
            rawVk->LoadClut(clutTex, GSTexClutReg{});
            auto snapWithClut = rawVk->ConsumeRedrawSnapshotForTests(0u, 0u);
            if (!snapWithClut->draws.empty())
            {
                GSRedrawDraw &d = snapWithClut->draws[0];
                t.IsTrue(d.clutSnapId != 0u, "captureRedrawTexStateUnlocked must assign a non-zero clutSnapId when ring is ready");
                t.IsTrue(d.vramTexInvalidated, "without clutSnapSlot, mid-frame LoadClut invalidates draw");
                d.clutSnapSlot = 1u;
                d.vramTexInvalidated = false;
                rawVk->RefreshRedrawHazardsForTests(*snapWithClut);
                t.IsFalse(d.vramTexInvalidated,
                          "captured clutSnapSlot keeps draw valid across mid-frame LoadClut");
                rawVk->NoteRedrawTransferForTests(idxBlock, 1u, GS_PSM_T4, 0u, 0u, 16u, 16u, 0u, 256u, false);
                rawVk->RefreshRedrawHazardsForTests(*snapWithClut);
                t.IsTrue(d.vramTexInvalidated,
                         "VRAM texture overwrite still invalidates draw even when clutSnapSlot != 0");
            }

            rawVk->Flush();
            ps2post::resetDefaults();
        });
    });
}
