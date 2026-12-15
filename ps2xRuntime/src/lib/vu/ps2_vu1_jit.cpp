// VU1 fast-path JIT: each entry's FastNode graph becomes x64 code that does what the interpreter loop in
// VU1Interpreter::runFastDirect does, pair for pair, on the same FastCtx. Ops are emitted inline with the same
// SSE instructions the interpreter's intrinsics use (same MXCSR), so results match bit for bit; the rare ops call
// back into the interpreter's own lambdas. PS2X_VU1_CHECK=1 runs both and compares.
#include "runtime/ps2_vu1.h"
#include "ps2_vu1_fast.h"
#include "ps2_prof.h"

#include <bit>
#include <cstdlib>
#include <cstddef>
#include <cstring>
#include <vector>

#if defined(_WIN64)
#define NOMINMAX
#include <windows.h>
#include <intrin.h>
#endif

using namespace ps2x::vu1fast;

#if defined(_WIN64)

struct VU1Interpreter::FastJitArena
{
    static constexpr size_t kSize = 32u << 20;
    uint8_t *base = nullptr;
    size_t used = 0;
    size_t bodyStart = 0;
    size_t exitOffset = 0; // common exit inside the entry stub
    RUNTIME_FUNCTION unwindFn{};
    bool tableAdded = false;
};

void VU1Interpreter::FastJitArenaDeleter::operator()(FastJitArena *arena) const
{
    if (!arena)
        return;
    if (arena->tableAdded)
        RtlDeleteFunctionTable(&arena->unwindFn);
    if (arena->base)
        VirtualFree(arena->base, 0, MEM_RELEASE);
    delete arena;
}

namespace
{
    constexpr int32_t kOffVf = static_cast<int32_t>(offsetof(VU1Interpreter::FastCtx, vf));
    constexpr int32_t kOffAcc = static_cast<int32_t>(offsetof(VU1Interpreter::FastCtx, acc));
    constexpr int32_t kOffVi = static_cast<int32_t>(offsetof(VU1Interpreter::FastCtx, vi));
    constexpr int32_t kOffCycles = static_cast<int32_t>(offsetof(VU1Interpreter::FastCtx, cycles));
    constexpr int32_t kOffIssue = static_cast<int32_t>(offsetof(VU1Interpreter::FastCtx, issueCycle));
    constexpr int32_t kOffProf = static_cast<int32_t>(offsetof(VU1Interpreter::FastCtx, profPairs));
    constexpr int32_t kOffMacIssue = static_cast<int32_t>(offsetof(VU1Interpreter::FastCtx, macIssue));
    constexpr int32_t kOffMacValue = static_cast<int32_t>(offsetof(VU1Interpreter::FastCtx, macValue));
    constexpr int32_t kOffMacCount = static_cast<int32_t>(offsetof(VU1Interpreter::FastCtx, macCount));
    constexpr int32_t kOffQ = static_cast<int32_t>(offsetof(VU1Interpreter::FastCtx, q));
    constexpr int32_t kOffP = static_cast<int32_t>(offsetof(VU1Interpreter::FastCtx, p));
    constexpr int32_t kOffI = static_cast<int32_t>(offsetof(VU1Interpreter::FastCtx, iReg));
    constexpr int32_t kOffClip = static_cast<int32_t>(offsetof(VU1Interpreter::FastCtx, clip));
    constexpr int32_t kOffExitKind = static_cast<int32_t>(offsetof(VU1Interpreter::FastCtx, exitKind));
    constexpr int32_t kOffExitNode = static_cast<int32_t>(offsetof(VU1Interpreter::FastCtx, exitNode));
    constexpr int32_t kOffExitTaken = static_cast<int32_t>(offsetof(VU1Interpreter::FastCtx, exitTaken));
    constexpr int32_t kOffOldVi = static_cast<int32_t>(offsetof(VU1Interpreter::FastCtx, delayOldVi));
    constexpr int32_t kOffHelperObj = static_cast<int32_t>(offsetof(VU1Interpreter::FastCtx, helperObj));
    constexpr int32_t kOffHelperUpper = static_cast<int32_t>(offsetof(VU1Interpreter::FastCtx, helperUpper));
    constexpr int32_t kOffHelperLower = static_cast<int32_t>(offsetof(VU1Interpreter::FastCtx, helperLower));
    constexpr int32_t kOffHelperProducer = static_cast<int32_t>(offsetof(VU1Interpreter::FastCtx, helperProducer));
    constexpr int32_t kOffVuData = static_cast<int32_t>(offsetof(VU1Interpreter::FastCtx, vuData));
    constexpr int32_t kOffBudget = static_cast<int32_t>(offsetof(VU1Interpreter::FastCtx, budgetEnd));
    constexpr int32_t kOffMask = static_cast<int32_t>(offsetof(VU1Interpreter::FastCtx, dataMask));

    int32_t vfOff(uint32_t reg, uint32_t lane = 0u) { return kOffVf + static_cast<int32_t>(reg * 16u + lane * 4u); }
    int32_t viOff(uint32_t reg) { return kOffVi + static_cast<int32_t>(reg * 4u); }

    // blendps takes lane i from the source when imm bit i is set; dest bit 8 is x (lane 0).
    uint8_t blendImm(uint8_t dest)
    {
        return static_cast<uint8_t>(((dest >> 3) & 1u) | (((dest >> 2) & 1u) << 1) | (((dest >> 1) & 1u) << 2) |
                                    ((dest & 1u) << 3));
    }

    uint32_t normalizeOperandBits(uint32_t bits)
    {
        const uint32_t exponent = (bits >> 23) & 0xFFu;
        if (exponent == 0u)
            return bits & 0x80000000u;
        if (exponent == 0xFFu)
            return (bits & 0x80000000u) | 0x7F7FFFFFu;
        return bits;
    }

    // Minimal x64 encoder. Registers: rbx = FastCtx, rsi = vuData, edi = dataMask, r12 = cycles, r13 = budgetEnd,
    // r14d = branch taken, r15 = pairs run. Scratch: rax, rcx, rdx, r8, xmm0-xmm5 (all volatile in Win64).
    struct Emitter
    {
        std::vector<uint8_t> &b;

        void u8(uint32_t v) { b.push_back(static_cast<uint8_t>(v)); }
        void u32(uint32_t v)
        {
            for (int i = 0; i < 4; ++i)
                u8(v >> (i * 8));
        }
        void u64(uint64_t v)
        {
            for (int i = 0; i < 8; ++i)
                u8(static_cast<uint32_t>(v >> (i * 8)));
        }
        // ModRM (+disp) for [rbx + disp] with reg field r.
        void mrbx(uint32_t r, int32_t disp)
        {
            if (disp >= -128 && disp <= 127)
            {
                u8(0x43u | ((r & 7u) << 3));
                u8(static_cast<uint32_t>(disp));
            }
            else
            {
                u8(0x83u | ((r & 7u) << 3));
                u32(static_cast<uint32_t>(disp));
            }
        }
        // ModRM+SIB for [rsi + rax + disp8] with reg field r.
        void mdata(uint32_t r, int32_t disp)
        {
            if (disp == 0)
            {
                u8(0x04u | ((r & 7u) << 3));
                u8(0x06u);
            }
            else
            {
                u8(0x44u | ((r & 7u) << 3));
                u8(0x06u);
                u8(static_cast<uint32_t>(disp));
            }
        }
        void sseM(uint32_t prefix, uint32_t op, uint32_t x, int32_t disp)
        {
            if (prefix)
                u8(prefix);
            u8(0x0Fu);
            u8(op);
            mrbx(x, disp);
        }
        void sseR(uint32_t prefix, uint32_t op, uint32_t d, uint32_t s)
        {
            if (prefix)
                u8(prefix);
            u8(0x0Fu);
            u8(op);
            u8(0xC0u | (d << 3) | s);
        }
        void movapsLoad(uint32_t x, int32_t disp) { sseM(0, 0x28, x, disp); }
        void movapsStore(int32_t disp, uint32_t x) { sseM(0, 0x29, x, disp); }
        void movapsRR(uint32_t d, uint32_t s) { sseR(0, 0x28, d, s); }
        void movssLoad(uint32_t x, int32_t disp) { sseM(0xF3, 0x10, x, disp); }
        void shufps(uint32_t d, uint32_t s, uint32_t imm)
        {
            sseR(0, 0xC6, d, s);
            u8(imm);
        }
        void pshufd(uint32_t d, uint32_t s, uint32_t imm)
        {
            sseR(0x66, 0x70, d, s);
            u8(imm);
        }
        void blendps(uint32_t d, uint32_t s, uint32_t imm)
        {
            u8(0x66);
            u8(0x0F);
            u8(0x3A);
            u8(0x0C);
            u8(0xC0u | (d << 3) | s);
            u8(imm);
        }
        void pminsd(uint32_t d, uint32_t s)
        {
            u8(0x66);
            u8(0x0F);
            u8(0x38);
            u8(0x39);
            u8(0xC0u | (d << 3) | s);
        }
        void movdFromEax(uint32_t x) { sseR(0x66, 0x6E, x, 0); }
        // xmm x = broadcast imm32 (clobbers eax).
        void broadcastImm(uint32_t x, uint32_t imm)
        {
            u8(0xB8);
            u32(imm);
            movdFromEax(x);
            pshufd(x, x, 0);
        }
        // xmm x = broadcast imm64 (clobbers rax).
        void broadcastImm64(uint32_t x, uint64_t imm)
        {
            u8(0x48); u8(0xB8); u64(imm);                                 // mov rax, imm64
            u8(0x66); u8(0x48); u8(0x0F); u8(0x6E); u8(0xC0u | (x << 3)); // movq xmmX, rax
            sseR(0x66, 0x6C, x, x);                                       // punpcklqdq xmmX, xmmX
        }
        void movEaxM(uint32_t r, int32_t disp) // mov r32, [rbx+disp]
        {
            u8(0x8B);
            mrbx(r, disp);
        }
        void movMEax(int32_t disp, uint32_t r) // mov [rbx+disp], r32
        {
            u8(0x89);
            mrbx(r, disp);
        }
        void movsxWordM(uint32_t r, int32_t disp) // movsx r32, word [rbx+disp]
        {
            u8(0x0F);
            u8(0xBF);
            mrbx(r, disp);
        }
        void movMImm(int32_t disp, uint32_t imm) // mov dword [rbx+disp], imm32
        {
            u8(0xC7);
            mrbx(0, disp);
            u32(imm);
        }
        void movsxEaxAx() { u8(0x0F); u8(0xBF); u8(0xC0); }
        // eax = ((eax) << 4) & dataMask: a qword index to a byte offset in VU1 data.
        void qwordToAddr()
        {
            u8(0xC1); u8(0xE0); u8(0x04); // shl eax, 4
            u8(0x21); u8(0xF8);           // and eax, edi
        }
        // Writes xmm r into the vector at [rbx+disp] under the dest mask (sseApplyMask); clobbers xmm5.
        void storeMasked(int32_t disp, uint32_t r, uint8_t dest)
        {
            if (dest == 0u)
                return;
            if (dest == 0xFu)
            {
                movapsStore(disp, r);
                return;
            }
            movapsLoad(5, disp);
            blendps(5, r, blendImm(dest));
            movapsStore(disp, 5);
        }
        size_t jcc32(uint32_t cc) // returns the rel32 position
        {
            u8(0x0F);
            u8(0x80u | cc);
            const size_t at = b.size();
            u32(0);
            return at;
        }
        size_t jmp32()
        {
            u8(0xE9);
            const size_t at = b.size();
            u32(0);
            return at;
        }
        void patch(size_t at, size_t target)
        {
            const int32_t rel = static_cast<int32_t>(static_cast<int64_t>(target) - static_cast<int64_t>(at + 4u));
            std::memcpy(b.data() + at, &rel, 4);
        }
    };

    constexpr uint32_t kCcE = 0x4, kCcNe = 0x5, kCcBe = 0x6, kCcA = 0x7, kCcL = 0xC, kCcGe = 0xD, kCcLe = 0xE, kCcG = 0xF;

    enum Arith : uint8_t { A_ADD, A_SUB, A_MUL, A_MAX, A_MIN, A_MADD, A_MSUB };
    enum TSrc : uint8_t { T_BC, T_Q, T_I, T_FULL };
    struct UpperForm
    {
        bool valid;
        Arith arith;
        TSrc t;
        bool toAcc;
    };

    UpperForm upperForm(uint8_t op)
    {
        switch (op)
        {
        case FU_ADDbc: return {true, A_ADD, T_BC, false};
        case FU_SUBbc: return {true, A_SUB, T_BC, false};
        case FU_MADDbc: return {true, A_MADD, T_BC, false};
        case FU_MSUBbc: return {true, A_MSUB, T_BC, false};
        case FU_MAXbc: return {true, A_MAX, T_BC, false};
        case FU_MINIbc: return {true, A_MIN, T_BC, false};
        case FU_MULbc: return {true, A_MUL, T_BC, false};
        case FU_MULq: return {true, A_MUL, T_Q, false};
        case FU_MAXi: return {true, A_MAX, T_I, false};
        case FU_MULi: return {true, A_MUL, T_I, false};
        case FU_MINIi: return {true, A_MIN, T_I, false};
        case FU_ADDq: return {true, A_ADD, T_Q, false};
        case FU_MADDq: return {true, A_MADD, T_Q, false};
        case FU_ADDi: return {true, A_ADD, T_I, false};
        case FU_MADDi: return {true, A_MADD, T_I, false};
        case FU_SUBq: return {true, A_SUB, T_Q, false};
        case FU_MSUBq: return {true, A_MSUB, T_Q, false};
        case FU_SUBi: return {true, A_SUB, T_I, false};
        case FU_MSUBi: return {true, A_MSUB, T_I, false};
        case FU_ADD: return {true, A_ADD, T_FULL, false};
        case FU_MADD: return {true, A_MADD, T_FULL, false};
        case FU_MUL: return {true, A_MUL, T_FULL, false};
        case FU_MAX: return {true, A_MAX, T_FULL, false};
        case FU_SUB: return {true, A_SUB, T_FULL, false};
        case FU_MSUB: return {true, A_MSUB, T_FULL, false};
        case FU_MINI: return {true, A_MIN, T_FULL, false};
        case FU_ADDAbc: return {true, A_ADD, T_BC, true};
        case FU_SUBAbc: return {true, A_SUB, T_BC, true};
        case FU_MADDAbc: return {true, A_MADD, T_BC, true};
        case FU_MSUBAbc: return {true, A_MSUB, T_BC, true};
        case FU_MULAbc: return {true, A_MUL, T_BC, true};
        case FU_MULAq: return {true, A_MUL, T_Q, true};
        case FU_MULAi: return {true, A_MUL, T_I, true};
        case FU_ADDAq: return {true, A_ADD, T_Q, true};
        case FU_MADDAq: return {true, A_MADD, T_Q, true};
        case FU_ADDAi: return {true, A_ADD, T_I, true};
        case FU_MADDAi: return {true, A_MADD, T_I, true};
        case FU_SUBAq: return {true, A_SUB, T_Q, true};
        case FU_MSUBAq: return {true, A_MSUB, T_Q, true};
        case FU_SUBAi: return {true, A_SUB, T_I, true};
        case FU_MSUBAi: return {true, A_MSUB, T_I, true};
        case FU_ADDA: return {true, A_ADD, T_FULL, true};
        case FU_MADDA: return {true, A_MADD, T_FULL, true};
        case FU_MULA: return {true, A_MUL, T_FULL, true};
        case FU_SUBA: return {true, A_SUB, T_FULL, true};
        case FU_MSUBA: return {true, A_MSUB, T_FULL, true};
        default: return {false, A_ADD, T_FULL, false};
        }
    }

    // PS2X_VU1_JIT_INLINE (CHECK bisect): bit 0 inline lower ops, bit 1 inline upper ops; the rest goes through the
    // interpreter's helpers. Default 3.
    uint32_t inlineMask()
    {
        static const uint32_t m = [] { const char *v = std::getenv("PS2X_VU1_JIT_INLINE"); return v && *v ? uint32_t(std::atoi(v)) : 3u; }();
        return m;
    }

    struct PairEmitter
    {
        Emitter &e;
        bool entryReadsStatus = false;

        void storeIssueCycle()
        {
            // issueCycle = r12 - 1 (r12 already holds the cycle after this pair).
            e.u8(0x49); e.u8(0x8D); e.u8(0x44); e.u8(0x24); e.u8(0xFF); // lea rax, [r12-1]
            e.u8(0x48); e.u8(0x89); e.mrbx(0, kOffIssue);               // mov [rbx+issue], rax
        }
        void callHelper(int32_t fnOff, const void *pair)
        {
            storeIssueCycle();
            e.u8(0x4C); e.u8(0x89); e.mrbx(4, kOffCycles); // mov [rbx+cycles], r12
            e.u8(0x48); e.u8(0x8B); e.mrbx(1, kOffHelperObj); // mov rcx, [rbx+helperObj]
            e.u8(0x48); e.u8(0xBA); e.u64(reinterpret_cast<uint64_t>(pair)); // mov rdx, imm64
            e.u8(0xFF); e.mrbx(2, fnOff);                     // call [rbx+fn]
            e.u8(0x4C); e.u8(0x8B); e.mrbx(4, kOffCycles); // mov r12, [rbx+cycles]
        }
        void callProducer(uint32_t pairIdx)
        {
            storeIssueCycle();
            e.u8(0x48); e.u8(0x8B); e.mrbx(1, kOffHelperObj);
            e.u8(0xBA); e.u32(pairIdx); // mov edx, imm32
            e.u8(0xFF); e.mrbx(2, kOffHelperProducer);
        }

        // Inline SSE2 MAC/status producer: computes result in xmm r, checks every enabled lane has a normal
        // non-zero finite exponent (1 <= exp <= 254) or guaranteed exact zero, and falls back to exact callProducer otherwise.
        void macProducerUpper(const VU1Interpreter::FastPair &cachedPair, uint32_t pairIdx, uint32_t rawUpper)
        {
            if (!(inlineMask() & 2u) || cachedPair.uDest == 0u)
            {
                callProducer(pairIdx);
                return;
            }
            // buildFastPair collapses fd==0 FMAC ops (uop <= 0x2F) to FU_NOP so non-producer fast paths skip them;
            // restore upperOp/uAux in a local copy here (never taking its address) so fd==0 MAC producers stay inline.
            VU1Interpreter::FastPair p = cachedPair;
            if (p.upperOp == FU_NOP && p.uFd == 0u)
            {
                const uint8_t uop = static_cast<uint8_t>(rawUpper & 0x3Fu);
                if (uop <= 0x03u)      { p.upperOp = FU_ADDbc; p.uAux = uop & 3u; }
                else if (uop <= 0x07u) { p.upperOp = FU_SUBbc; p.uAux = uop & 3u; }
                else if (uop <= 0x0Bu) { p.upperOp = FU_MADDbc; p.uAux = uop & 3u; }
                else if (uop <= 0x0Fu) { p.upperOp = FU_MSUBbc; p.uAux = uop & 3u; }
                else if (uop >= 0x18u && uop <= 0x1Bu) { p.upperOp = FU_MULbc; p.uAux = uop & 3u; }
                else
                {
                    switch (uop)
                    {
                    case 0x1Cu: p.upperOp = FU_MULq; break;
                    case 0x1Eu: p.upperOp = FU_MULi; break;
                    case 0x20u: p.upperOp = FU_ADDq; break;
                    case 0x21u: p.upperOp = FU_MADDq; break;
                    case 0x22u: p.upperOp = FU_ADDi; break;
                    case 0x23u: p.upperOp = FU_MADDi; break;
                    case 0x24u: p.upperOp = FU_SUBq; break;
                    case 0x25u: p.upperOp = FU_MSUBq; break;
                    case 0x26u: p.upperOp = FU_SUBi; break;
                    case 0x27u: p.upperOp = FU_MSUBi; break;
                    case 0x28u: p.upperOp = FU_ADD; break;
                    case 0x29u: p.upperOp = FU_MADD; break;
                    case 0x2Au: p.upperOp = FU_MUL; break;
                    case 0x2Cu: p.upperOp = FU_SUB; break;
                    case 0x2Du: p.upperOp = FU_MSUB; break;
                    case 0x2Eu: p.upperOp = FU_OPMSUB; break;
                    default: break;
                    }
                }
            }
            uint32_t r = 0;
            uint32_t exactZeroOkReg = 2; // register holding mask of lanes where exp(r)==0 is guaranteed exact zero (not underflow)
            bool toAcc = false;
            bool hasSubnormProdMask = false; // xmm1 holds lane mask where non-zero inputs underflowed or overflowed in prod
            bool hasProdExtraSticky = false; // r9d holds extraSticky (bit0=prodZero, bit1=prodSign) for product-sum ops
            const uint8_t laneMask = blendImm(p.uDest);
            // Helper for MADD/MSUB/OPMSUB: compute product xmm0 = xmm0 * xmm1 and flag any lane where
            // |fs|!=0 && |ft|!=0 && exp(prod)==0 in xmm1 (preserves bit-exact RZ rounding vs non-FTZ interpreter).
            auto mulAndTrackSubnorm = [&]() {
                e.broadcastImm(4, 0x7FFFFFFFu);
                e.movapsRR(3, 0);
                e.sseR(0x66, 0xDB, 3, 4); // pand xmm3, 0x7FFFFFFF (|fs|)
                e.movapsRR(5, 1);
                e.sseR(0x66, 0xDB, 5, 4); // pand xmm5, 0x7FFFFFFF (|ft|)
                e.sseR(0x66, 0xEF, 4, 4); // pxor xmm4, xmm4 (0)
                e.sseR(0x66, 0x76, 3, 4); // pcmpeqd xmm3, 0 (fs == +-0)
                e.sseR(0x66, 0x76, 5, 4); // pcmpeqd xmm5, 0 (ft == +-0)
                e.sseR(0x66, 0xEB, 3, 5); // por xmm3, xmm5 (either input is +-0)
                e.sseR(0, 0x59, 0, 1);    // mulps xmm0, xmm1
                e.broadcastImm(4, 0x7F800000u);
                e.movapsRR(5, 0);
                e.sseR(0x66, 0xDB, 5, 4); // pand xmm5, 0x7F800000 (exp(prod))
                e.sseR(0x66, 0xEF, 1, 1); // pxor xmm1, xmm1 (0)
                e.sseR(0x66, 0x76, 5, 1); // pcmpeqd xmm5, 0 (exp(prod) == 0, preserved for extraSticky)
                e.sseR(0x66, 0xDF, 3, 5); // pandn xmm3, xmm5 (~eitherZero & (exp(prod)==0))
                // Under RZ, product overflow saturates to 0x7F7FFFFF (exp==254), not 0x7F800000; reject |prod| >= 0x7F7FFFFF.
                e.broadcastImm(4, 0x7FFFFFFFu);
                e.sseR(0x66, 0xDB, 4, 0); // pand xmm4, xmm0 (|prod|)
                e.broadcastImm(1, 0x7F7FFFFEu);
                e.sseR(0x66, 0x66, 4, 1); // pcmpgtd xmm4, 0x7F7FFFFE (|prod| >= 0x7F7FFFFF)
                e.sseR(0x66, 0xEB, 3, 4); // por xmm3, xmm4
                e.movapsRR(1, 3);
                if (entryReadsStatus)
                {
                    // Compute extraSticky from prod (xmm0 sign, xmm5 zero) into r9d.
                    e.u8(0x0F); e.u8(0x50); e.u8(0xC0); // movmskps eax, xmm0
                    e.u8(0xA8); e.u8(laneMask);         // test al, laneMask
                    e.u8(0x41); e.u8(0x0F); e.u8(0x95); e.u8(0xC1); // setnz r9b
                    e.u8(0x45); e.u8(0x0F); e.u8(0xB6); e.u8(0xC9); // movzx r9d, r9b
                    e.u8(0x45); e.u8(0x01); e.u8(0xC9);             // add r9d, r9d (bit 1 = S)
                    e.u8(0x0F); e.u8(0x50); e.u8(0xC5); // movmskps eax, xmm5 (exp(prod)==0)
                    e.u8(0xA8); e.u8(laneMask);         // test al, laneMask
                    e.u8(0x0F); e.u8(0x95); e.u8(0xC0); // setnz al
                    e.u8(0x0F); e.u8(0xB6); e.u8(0xC0); // movzx eax, al
                    e.u8(0x41); e.u8(0x09); e.u8(0xC1); // or r9d, eax (bit 0 = Z)
                    hasProdExtraSticky = true;
                }
                hasSubnormProdMask = true;
            };
            // Flag any non-zero acc+-prod lane with exp(r)==1 (|r|<2^-125) or exp(prod) > exp(r)+20, where a 1-ULP
            // float32 product error could mask exact underflow/overflow (matches ps2_vu1_upper.cpp:120-122).
            // Consumes xmm0 (prod); preserves xmm2 (r) and xmm3 (exactZeroOk); ORs mask into xmm1.
            auto trackAccGap = [&]() {
                e.broadcastImm(4, 0x7F800000u);
                e.sseR(0x66, 0xDB, 0, 4); // pand xmm0, 0x7F800000
                e.u8(0x66); e.u8(0x0F); e.u8(0x72); e.u8(0xD0); e.u8(23); // psrld xmm0, 23 (exp(prod))
                e.movapsRR(5, 2);
                e.sseR(0x66, 0xDB, 5, 4); // pand xmm5, 0x7F800000
                e.u8(0x66); e.u8(0x0F); e.u8(0x72); e.u8(0xD5); e.u8(23); // psrld xmm5, 23 (exp(r))
                e.broadcastImm(4, 20u);
                e.sseR(0x66, 0xFE, 5, 4); // paddd xmm5, 20 (exp(r) + 20)
                e.sseR(0x66, 0x66, 0, 5); // pcmpgtd xmm0, xmm5 (exp(prod) > exp(r) + 20)
                e.sseR(0x66, 0x76, 4, 5); // pcmpeqd xmm4, xmm5 (exp(r) == 0)
                e.sseR(0x66, 0xDF, 4, 0); // pandn xmm4, xmm0 (~(exp(r)==0) & (exp(prod) > exp(r) + 20))
                e.sseR(0x66, 0xEB, 1, 4); // por xmm1, xmm4
                e.broadcastImm(4, 21u);
                e.sseR(0x66, 0x76, 5, 4); // pcmpeqd xmm5, 21 (exp(r) == 1)
                e.sseR(0x66, 0xEB, 1, 5); // por xmm1, xmm5
            };
            // Helper for MADD/MSUB/OPMSUB exact-zero mask: both |acc|==0 and |prod|==0 (with subnormProdMask already checked).
            auto computeAccExactZeroOk = [&]() {
                e.broadcastImm(4, 0x7FFFFFFFu);
                e.movapsRR(3, 2);
                e.sseR(0x66, 0xDB, 3, 4); // pand xmm3, 0x7FFFFFFF (|acc|)
                e.movapsRR(5, 0);
                e.sseR(0x66, 0xDB, 5, 4); // pand xmm5, 0x7FFFFFFF (|prod|)
                e.sseR(0x66, 0xEB, 3, 5); // por xmm3, xmm5
                e.sseR(0x66, 0xEF, 5, 5); // pxor xmm5, xmm5 (0)
                e.sseR(0x66, 0x76, 3, 5); // pcmpeqd xmm3, 0
            };
            const UpperForm f = upperForm(p.upperOp);
            const bool isFmacSimpleOp = f.valid && (f.arith == A_ADD || f.arith == A_SUB || f.arith == A_MUL);
            const bool isFmacAccOp = (f.valid && (f.arith == A_MADD || f.arith == A_MSUB)) ||
                                     (p.upperOp == FU_OPMSUB && (p.uDest & 1u) == 0u);
            const bool isAccSub = (f.valid && f.arith == A_MSUB) || (p.upperOp == FU_OPMSUB);
            auto loadFsFt = [&]() {
                if (p.upperOp == FU_OPMSUB)
                {
                    e.movapsLoad(0, vfOff(p.uFs));
                    e.shufps(0, 0, 0xC9);
                    e.movapsLoad(1, vfOff(p.uFt));
                    e.shufps(1, 1, 0xD2);
                    return;
                }
                e.movapsLoad(0, vfOff(p.uFs));
                switch (f.t)
                {
                case T_BC:
                    e.movapsLoad(1, vfOff(p.uFt));
                    e.shufps(1, 1, p.uAux * 0x55u);
                    break;
                case T_Q:
                    e.movssLoad(1, kOffQ);
                    e.shufps(1, 1, 0);
                    break;
                case T_I:
                    e.movssLoad(1, kOffI);
                    e.shufps(1, 1, 0);
                    break;
                case T_FULL:
                    e.movapsLoad(1, vfOff(p.uFt));
                    break;
                }
            };
            if (f.valid && f.arith != A_MAX && f.arith != A_MIN)
            {
                loadFsFt();
                switch (f.arith)
                {
                case A_ADD:
                case A_SUB:
                    // |fs| == |ft| guarantees exp(fs +- ft) == 0 is exact zero, never subnormal cancellation underflow.
                    e.broadcastImm(4, 0x7FFFFFFFu);
                    e.movapsRR(2, 0);
                    e.sseR(0x66, 0xDB, 2, 4); // pand xmm2, 0x7FFFFFFF
                    e.movapsRR(3, 1);
                    e.sseR(0x66, 0xDB, 3, 4); // pand xmm3, 0x7FFFFFFF
                    e.sseR(0x66, 0x76, 2, 3); // pcmpeqd xmm2, xmm3
                    e.sseR(0, f.arith == A_ADD ? 0x58 : 0x5C, 0, 1);
                    r = 0;
                    exactZeroOkReg = 2;
                    break;
                case A_MUL:
                    // exp(fs)==0 || exp(ft)==0 guarantees exp(fs*ft)==0 is exact zero (Inf*0 gives NaN, caught by exp==0xFF).
                    e.broadcastImm(4, 0x7F800000u);
                    e.movapsRR(2, 0);
                    e.sseR(0x66, 0xDB, 2, 4); // pand xmm2, 0x7F800000
                    e.movapsRR(3, 1);
                    e.sseR(0x66, 0xDB, 3, 4); // pand xmm3, 0x7F800000
                    e.sseR(0x66, 0xEF, 5, 5); // pxor xmm5, xmm5
                    e.sseR(0x66, 0x76, 2, 5); // pcmpeqd xmm2, 0
                    e.sseR(0x66, 0x76, 3, 5); // pcmpeqd xmm3, 0
                    e.sseR(0x66, 0xEB, 2, 3); // por xmm2, xmm3
                    e.sseR(0, 0x59, 0, 1);
                    r = 0;
                    exactZeroOkReg = 2;
                    break;
                case A_MADD:
                case A_MSUB:
                    mulAndTrackSubnorm();
                    e.movapsLoad(2, kOffAcc);
                    computeAccExactZeroOk();
                    e.sseR(0, f.arith == A_MADD ? 0x58 : 0x5C, 2, 0);
                    trackAccGap();
                    e.movapsRR(0, 3); // move exactZeroOk into free xmm0
                    r = 2;
                    exactZeroOkReg = 0;
                    break;
                default:
                    callProducer(pairIdx);
                    return;
                }
                toAcc = f.toAcc;
            }
            else if (p.upperOp == FU_OPMULA || p.upperOp == FU_OPMSUB)
            {
                if ((p.uDest & 1u) != 0u)
                {
                    callProducer(pairIdx);
                    return;
                }
                e.movapsLoad(0, vfOff(p.uFs));
                e.shufps(0, 0, 0xC9);
                e.movapsLoad(1, vfOff(p.uFt));
                e.shufps(1, 1, 0xD2);
                if (p.upperOp == FU_OPMSUB)
                {
                    mulAndTrackSubnorm();
                    e.movapsLoad(2, kOffAcc);
                    computeAccExactZeroOk();
                    e.sseR(0, 0x5C, 2, 0);
                    trackAccGap();
                    e.movapsRR(0, 3);
                    r = 2;
                    exactZeroOkReg = 0;
                }
                else
                {
                    e.broadcastImm(4, 0x7F800000u);
                    e.movapsRR(2, 0);
                    e.sseR(0x66, 0xDB, 2, 4);
                    e.movapsRR(3, 1);
                    e.sseR(0x66, 0xDB, 3, 4);
                    e.sseR(0x66, 0xEF, 5, 5);
                    e.sseR(0x66, 0x76, 2, 5);
                    e.sseR(0x66, 0x76, 3, 5);
                    e.sseR(0x66, 0xEB, 2, 3);
                    e.sseR(0, 0x59, 0, 1);
                    r = 0;
                    exactZeroOkReg = 2;
                }
                toAcc = (p.upperOp == FU_OPMULA);
            }
            else
            {
                callProducer(pairIdx);
                return;
            }

            // Reject any enabled lane with |r| >= maxSafeMag (catches RZ saturation to 0x7F7FFFFF as well as Inf/NaN),
            // exp == 0 unless guaranteed exact zero, or a flagged intermediate product / exponent gap in xmm1.
            e.movapsRR(3, r);
            e.broadcastImm(4, 0x7F800000u);
            e.sseR(0x66, 0xDB, 3, 4); // pand xmm3, xmm4 (exponent bits)
            e.sseR(0x66, 0xEF, 5, 5); // pxor xmm5, xmm5 (0)
            e.sseR(0x66, 0x76, 5, 3); // pcmpeqd xmm5, xmm3 (exp == 0 -> Z lane mask, preserved for MAC flags)
            e.broadcastImm(4, 0x7FFFFFFFu);
            e.sseR(0x66, 0xDB, 4, r); // pand xmm4, r (|r|)
            e.broadcastImm(3, isFmacAccOp ? 0x7EFFFFFFu : 0x7F7FFFFEu);
            e.sseR(0x66, 0x66, 4, 3); // pcmpgtd xmm4, maxSafeMag (|r| >= 0x7F000000 or 0x7F7FFFFF)
            e.movapsRR(3, exactZeroOkReg);
            e.sseR(0x66, 0xDF, 3, 5); // pandn xmm3, xmm5 (~exactZeroOk & (exp == 0))
            e.sseR(0x66, 0xEB, 4, 3); // por xmm4, xmm3
            if (hasSubnormProdMask)
                e.sseR(0x66, 0xEB, 4, 1); // por xmm4, xmm1
            e.u8(0x0F); e.u8(0x50); e.u8(0xC4); // movmskps eax, xmm4
            e.u8(0xA8); e.u8(blendImm(p.uDest)); // test al, laneMask
            const size_t jFallback = e.jcc32(kCcNe);

            // Fast path: extract sign (eax) + zero (r10d) masks BEFORE storeMasked (which clobbers xmm5), then write dst and push ring.
            e.u8(0x0F); e.u8(0x50); e.u8(0xC0u | r);               // movmskps eax, xmmR
            e.u8(0x44); e.u8(0x0F); e.u8(0x50); e.u8(0xD5);        // movmskps r10d, xmm5 (Z lanes)
            const size_t fastWriteLabel = e.b.size();
            e.u8(0xC1); e.u8(0xE0); e.u8(0x02);                    // shl eax, 2
            e.u8(0x89); e.u8(0xC1);                                // mov ecx, eax
            e.u8(0x48); e.u8(0xBA); e.u64(0xF7B3D591E6A2C480ull);  // mov rdx, bitrev4_lut
            e.u8(0x49); e.u8(0x89); e.u8(0xD0);                    // mov r8, rdx
            e.u8(0x48); e.u8(0xD3); e.u8(0xEA);                    // shr rdx, cl
            e.u8(0xC1); e.u8(0xE2); e.u8(0x04);                    // shl edx, 4
            e.u8(0x81); e.u8(0xE2); e.u32(uint32_t(p.uDest) << 4); // and edx, uDest << 4
            e.u8(0x41); e.u8(0xC1); e.u8(0xE2); e.u8(0x02);        // shl r10d, 2
            e.u8(0x44); e.u8(0x89); e.u8(0xD1);                    // mov ecx, r10d
            e.u8(0x49); e.u8(0xD3); e.u8(0xE8);                    // shr r8, cl
            e.u8(0x41); e.u8(0x83); e.u8(0xE0); e.u8(p.uDest);     // and r8d, uDest
            e.u8(0x44); e.u8(0x09); e.u8(0xC2);                    // or edx, r8d
            const bool writesDst = toAcc || p.uFd != 0u;
            if (writesDst)
                e.storeMasked(toAcc ? kOffAcc : vfOff(p.uFd), r, p.uDest);
            const size_t macPushLabel = e.b.size();
            e.movEaxM(1, kOffMacCount);                         // mov ecx, [rbx+macCount]
            e.u8(0x41); e.u8(0x89); e.u8(0xC8);                 // mov r8d, ecx
            e.u8(0x41); e.u8(0x83); e.u8(0xE0); e.u8(0x07);     // and r8d, 7
            e.u8(0x42); e.u8(0x89); e.u8(0x94); e.u8(0x83); e.u32(static_cast<uint32_t>(kOffMacValue)); // mov [rbx+r8*4+macValue], edx
            e.u8(0x49); e.u8(0x8D); e.u8(0x44); e.u8(0x24); e.u8(0xFF); // lea rax, [r12-1]
            e.u8(0x4A); e.u8(0x89); e.u8(0x84); e.u8(0xC3); e.u32(static_cast<uint32_t>(kOffMacIssue)); // mov [rbx+r8*8+macIssue], rax
            e.u8(0xFF); e.u8(0xC1);                             // inc ecx
            e.movMEax(kOffMacCount, 1);                         // mov [rbx+macCount], ecx
            if (entryReadsStatus)
            {
                // Pack ecx = stVal | (extraSticky << 16) where stVal bit0 = (mac & 0xF)!=0, bit1 = (mac & 0xF0)!=0.
                e.u8(0x31); e.u8(0xC9);                                     // xor ecx, ecx
                e.u8(0xF6); e.u8(0xC2); e.u8(0x0F);                         // test dl, 0x0F
                e.u8(0x0F); e.u8(0x95); e.u8(0xC1);                         // setnz cl
                e.u8(0xF6); e.u8(0xC2); e.u8(0xF0);                         // test dl, 0xF0
                e.u8(0x0F); e.u8(0x95); e.u8(0xC0);                         // setnz al
                e.u8(0x0F); e.u8(0xB6); e.u8(0xC0);                         // movzx eax, al
                e.u8(0x8D); e.u8(0x0C); e.u8(0x41);                         // lea ecx, [rcx + rax*2]
                if (hasProdExtraSticky)
                {
                    e.u8(0x41); e.u8(0xC1); e.u8(0xE1); e.u8(0x10);         // shl r9d, 16
                    e.u8(0x44); e.u8(0x09); e.u8(0xC9);                     // or ecx, r9d
                }
                e.u8(0x48); e.u8(0x8B); e.mrbx(0, kOffHelperObj);           // mov rax, [rbx+helperObj]
                e.u8(0x48); e.u8(0x8B); e.u8(0x00);                         // mov rax, [rax] (FastStatusRing*)
                e.u8(0x44); e.u8(0x8B); e.u8(0x10);                         // mov r10d, [rax] (count)
                e.u8(0x45); e.u8(0x89); e.u8(0xD3);                         // mov r11d, r10d
                e.u8(0x41); e.u8(0x83); e.u8(0xE3); e.u8(0x1F);             // and r11d, 31
                e.u8(0x41); e.u8(0xC1); e.u8(0xE3); e.u8(0x04);             // shl r11d, 4 (slot*16)
                e.u8(0x4E); e.u8(0x8D); e.u8(0x44); e.u8(0x18); e.u8(0x08); // lea r8, [rax + r11 + 8]
                e.u8(0x41); e.u8(0x83); e.u8(0xFA); e.u8(0x20);             // cmp r10d, 32
                const size_t jSkipEvict = e.jcc32(0x2u);                    // jb skipEvict
                e.u8(0x8B); e.u8(0x50); e.u8(0x04);                         // mov edx, [rax + 4] (base)
                e.u8(0x41); e.u8(0x80); e.u8(0x78); e.u8(0x0C); e.u8(0x00); // cmp byte [r8+12], 0 (writesStatus)
                const size_t jCheckSticky = e.jcc32(kCcE);
                e.u8(0x45); e.u8(0x0F); e.u8(0xB7); e.u8(0x48); e.u8(0x08); // movzx r9d, word [r8+8] (ev.status)
                e.u8(0x41); e.u8(0x83); e.u8(0xE1); e.u8(0x0F);             // and r9d, 0x0F
                e.u8(0x45); e.u8(0x0F); e.u8(0xB7); e.u8(0x58); e.u8(0x0A); // movzx r11d, word [r8+10] (ev.extraSticky)
                e.u8(0x45); e.u8(0x09); e.u8(0xCB);                         // or r11d, r9d
                e.u8(0x41); e.u8(0xC1); e.u8(0xE3); e.u8(0x06);             // shl r11d, 6
                e.u8(0x81); e.u8(0xE2); e.u32(0xFF0u);                      // and edx, 0xFF0
                e.u8(0x44); e.u8(0x09); e.u8(0xCA);                         // or edx, r9d
                e.u8(0x44); e.u8(0x09); e.u8(0xDA);                         // or edx, r11d
                e.patch(jCheckSticky, e.b.size());
                e.u8(0x41); e.u8(0x80); e.u8(0x78); e.u8(0x0D); e.u8(0x00); // cmp byte [r8+13], 0 (writesSticky)
                const size_t jDoneEvict = e.jcc32(kCcE);
                e.u8(0x45); e.u8(0x0F); e.u8(0xB7); e.u8(0x48); e.u8(0x08); // movzx r9d, word [r8+8]
                e.u8(0x41); e.u8(0x81); e.u8(0xE1); e.u32(0xFC0u);          // and r9d, 0xFC0
                e.u8(0x83); e.u8(0xE2); e.u8(0x3F);                         // and edx, 0x3F
                e.u8(0x44); e.u8(0x09); e.u8(0xCA);                         // or edx, r9d
                e.patch(jDoneEvict, e.b.size());
                e.u8(0x89); e.u8(0x50); e.u8(0x04);                         // mov [rax + 4], edx
                e.patch(jSkipEvict, e.b.size());
                e.u8(0x49); e.u8(0x8D); e.u8(0x54); e.u8(0x24); e.u8(0xFF); // lea rdx, [r12-1]
                e.u8(0x49); e.u8(0x89); e.u8(0x10);                         // mov [r8], rdx (issueCycle)
                e.u8(0x41); e.u8(0x89); e.u8(0x48); e.u8(0x08);             // mov [r8+8], ecx (status | extraSticky<<16)
                e.u8(0x41); e.u8(0xC7); e.u8(0x40); e.u8(0x0C); e.u32(1u);  // mov dword [r8+12], 1 (writesStatus=1, writesSticky=0)
                e.u8(0x41); e.u8(0xFF); e.u8(0xC2);                         // inc r10d
                e.u8(0x44); e.u8(0x89); e.u8(0x10);                         // mov [rax], r10d (count)
            }
            const size_t jDone = e.jmp32();

            e.patch(jFallback, e.b.size());
            if (!writesDst && !entryReadsStatus && (isFmacAccOp || isFmacSimpleOp))
            {
                // Complete inline SSE2 binary64 MAC-flag handler for discard-destination (fd==0) FMAC producers
                // when status flags are not read (e.g. backface-cull OPMSUB.xyz vf0, vf2, vf1). Normalizes inputs
                // identically to VU1Interpreter::normalizeOperand and computes exact Z/S/U/O in double under RZ.
                auto normalizeVec = [&](uint32_t x) {
                    e.broadcastImm(3, 0x7F800000u);
                    e.movapsRR(4, x);
                    e.sseR(0x66, 0xDB, 4, 3); // pand xmm4, 0x7F800000 (exp)
                    e.sseR(0x66, 0xEF, 5, 5); // pxor xmm5, xmm5
                    e.sseR(0x66, 0x76, 5, 4); // pcmpeqd xmm5, xmm4 (exp == 0)
                    e.sseR(0x66, 0x76, 4, 3); // pcmpeqd xmm4, xmm3 (exp == 0xFF)
                    e.sseR(0x66, 0xEB, 5, 4); // por xmm5, xmm4 (special = exp==0 | exp==0xFF)
                    e.broadcastImm(3, 0x7FFFFFFFu);
                    e.sseR(0x66, 0xDB, 5, 3); // pand xmm5, 0x7FFFFFFF
                    e.sseR(0x66, 0xDF, 5, x); // pandn xmm5, x (ordinary ? x : sign(x))
                    e.broadcastImm(3, 0x7F7FFFFFu);
                    e.sseR(0x66, 0xDB, 4, 3); // pand xmm4, 0x7F7FFFFF (exp==0xFF ? FLT_MAX : 0)
                    e.sseR(0x66, 0xEB, 5, 4); // por xmm5, xmm4
                    e.movapsRR(x, 5);
                };
                loadFsFt();
                normalizeVec(0);
                normalizeVec(1);
                if (isFmacAccOp)
                {
                    e.movapsLoad(2, kOffAcc);
                    normalizeVec(2);
                }

                const uint32_t dpOp = isFmacAccOp
                                          ? (isAccSub ? 0x5Cu : 0x58u)
                                          : (f.arith == A_ADD ? 0x58u : (f.arith == A_SUB ? 0x5Cu : 0x59u));
                // Evaluates 2 lanes in binary64 into r8d=S, r9d=Z0 (|exact|==0), r10d=Z (|exact|<FLT_MIN), r11d=O (|exact|>FLT_MAX).
                // Preserves xmm0 (fs), xmm1 (ft), xmm2 (acc).
                auto evalMacPair = [&](bool isHi) {
                    auto collectPdMask = [&](uint32_t dstReg, uint32_t xmm) {
                        if (!isHi)
                        {
                            e.u8(0x66);
                            if (dstReg >= 8u)
                                e.u8(0x44);
                            e.u8(0x0F); e.u8(0x50); e.u8(0xC0u | ((dstReg & 7u) << 3) | xmm);
                        }
                        else
                        {
                            e.u8(0x66); e.u8(0x0F); e.u8(0x50); e.u8(0xC0u | xmm); // movmskpd eax, xmm
                            e.u8(0xC1); e.u8(0xE0); e.u8(0x02);                    // shl eax, 2
                            if (dstReg >= 8u)
                                e.u8(0x41);
                            e.u8(0x09); e.u8(0xC0u | (dstReg & 7u));               // or dstReg, eax
                        }
                    };
                    if (!isHi)
                    {
                        e.movapsRR(3, 0);
                        e.movapsRR(4, 1);
                    }
                    else
                    {
                        e.sseR(0, 0x12, 3, 0); // movhlps xmm3, xmm0
                        e.sseR(0, 0x12, 4, 1); // movhlps xmm4, xmm1
                    }
                    e.sseR(0, 0x5A, 3, 3); // cvtps2pd xmm3, xmm3
                    e.sseR(0, 0x5A, 4, 4); // cvtps2pd xmm4, xmm4
                    if (isFmacAccOp)
                    {
                        e.sseR(0x66, 0x59, 3, 4); // mulpd xmm3, xmm4 (exact product)
                        if (!isHi)
                            e.movapsRR(4, 2);
                        else
                            e.sseR(0, 0x12, 4, 2); // movhlps xmm4, xmm2
                        e.sseR(0, 0x5A, 4, 4);     // cvtps2pd xmm4, xmm4 (acc)
                        e.sseR(0x66, dpOp, 4, 3);  // addpd/subpd xmm4, xmm3 (exact)
                    }
                    else
                    {
                        e.sseR(0x66, dpOp, 3, 4);  // addpd/subpd/mulpd xmm3, xmm4 (exact)
                        e.movapsRR(4, 3);
                    }
                    collectPdMask(8u, 4u); // r8d = S (signbit)
                    e.broadcastImm64(3, 0x7FFFFFFFFFFFFFFFull);
                    e.sseR(0x66, 0x54, 4, 3); // andpd xmm4, xmm3 (|exact|)
                    e.sseR(0x66, 0x57, 3, 3); // xorpd xmm3, xmm3 (0.0)
                    e.sseR(0x66, 0xC2, 3, 4); e.u8(0x00); // cmpeqpd xmm3, xmm4 (|exact| == 0.0)
                    collectPdMask(9u, 3u); // r9d = Z0
                    e.broadcastImm64(3, 0x3810000000000000ull); // FLT_MIN (2^-126)
                    e.movapsRR(5, 4);
                    e.sseR(0x66, 0xC2, 5, 3); e.u8(0x01); // cmpltpd xmm5, xmm3 (|exact| < FLT_MIN)
                    collectPdMask(10u, 5u); // r10d = Z (Z0 | U)
                    e.broadcastImm64(3, 0x47EFFFFFE0000000ull); // FLT_MAX
                    e.sseR(0x66, 0xC2, 3, 4); e.u8(0x01); // cmpltpd xmm3, xmm4 (FLT_MAX < |exact|)
                    collectPdMask(11u, 3u); // r11d = O
                };
                evalMacPair(false);
                if ((laneMask & 0xCu) != 0u)
                    evalMacPair(true);

                // U = Z & ~Z0 (0 < |exact| < FLT_MIN)
                e.u8(0x41); e.u8(0xF7); e.u8(0xD1); // not r9d
                e.u8(0x45); e.u8(0x21); e.u8(0xD1); // and r9d, r10d

                auto packMacNibble = [&](uint32_t srcReg, uint32_t shift, bool first) {
                    e.u8(0x44); e.u8(0x89); e.u8(0xC1u | ((srcReg & 7u) << 3)); // mov ecx, r<src>d
                    e.u8(0xC1); e.u8(0xE1); e.u8(0x02);                         // shl ecx, 2
                    e.u8(0x48); e.u8(0xB8); e.u64(0xF7B3D591E6A2C480ull);       // mov rax, bitrev4_lut
                    e.u8(0x48); e.u8(0xD3); e.u8(0xE8);                         // shr rax, cl
                    e.u8(0x83); e.u8(0xE0); e.u8(p.uDest);                      // and eax, uDest
                    if (shift > 0u)
                    {
                        e.u8(0xC1); e.u8(0xE0); e.u8(shift);                    // shl eax, shift
                    }
                    if (first)
                    {
                        e.u8(0x89); e.u8(0xC2);                                 // mov edx, eax
                    }
                    else
                    {
                        e.u8(0x09); e.u8(0xC2);                                 // or edx, eax
                    }
                };
                packMacNibble(10u, 0u, true);  // Z (bits 0..3)
                packMacNibble(8u, 4u, false);  // S (bits 4..7)
                packMacNibble(9u, 8u, false);  // U (bits 8..11)
                packMacNibble(11u, 12u, false); // O (bits 12..15)
                e.patch(e.jmp32(), macPushLabel);
            }
            else if (isFmacAccOp)
            {
                // Cold SSE2 double handler for exact-zero AND normal near-cancellation (|exact| >= 2^-125) without
                // calling C++/x87. With |exact| >= 2^-125 and exp(r)==0, exp(prod_f32) >= -102 so acc and prod_f32
                // are multiples of 2^-126 and acc +- prod_f32 == +0.0f identically (never subnormal in FTZ=0 ref).
                // Preserves xmm2 (r), xmm5 (exp(r)==0), and r9d (extraSticky) on jump to fastWriteLabel.
                e.movapsRR(3, 5);
                e.sseR(0x66, 0xDF, 3, 4); // pandn xmm3, xmm4 (~exp0 & failMask)
                if (hasSubnormProdMask)
                    e.sseR(0x66, 0xEB, 3, 1); // por xmm3, xmm1 (subnorm/overflow prod)
                e.u8(0x0F); e.u8(0x50); e.u8(0xC3); // movmskps eax, xmm3
                e.u8(0xA8); e.u8(laneMask);         // test al, laneMask
                const size_t jRealFb1 = e.jcc32(kCcNe);

                // Reject if any failing lane has exp(acc)==0 (rules out subnormal acc/fs/ft under DAZ=1).
                e.movapsLoad(3, kOffAcc);
                e.broadcastImm(0, 0x7F800000u);
                e.movapsRR(1, 3);
                e.sseR(0x66, 0xDB, 1, 0); // pand xmm1, 0x7F800000
                e.sseR(0x66, 0xEF, 0, 0); // pxor xmm0, xmm0
                e.sseR(0x66, 0x76, 1, 0); // pcmpeqd xmm1, 0
                e.sseR(0x66, 0xDB, 1, 4); // pand xmm1, xmm4
                e.u8(0x0F); e.u8(0x50); e.u8(0xC1); // movmskps eax, xmm1
                e.u8(0xA8); e.u8(laneMask);         // test al, laneMask
                const size_t jRealFb2 = e.jcc32(kCcNe);

                // Extract failMask into r8d so xmm4 can hold the double abs-mask across lo/hi lane pairs.
                e.u8(0x44); e.u8(0x0F); e.u8(0x50); e.u8(0xC4); // movmskps r8d, xmm4
                e.broadcastImm64(4, 0x7FFFFFFFFFFFFFFFull);

                const uint32_t dpOp = isAccSub ? 0x5Cu : 0x58u; // subpd / addpd
                // Evaluates 2 lanes in binary64 into: ecx = exactZeroMask, r10d = normalNearMask (|exact|>=2^-125),
                // r11d = exactSignMask. Preserves r8d, r9d, xmm2, xmm4, xmm5.
                auto evalTwoLanes = [&](bool isHi) {
                    auto collectPdMask = [&](uint32_t dstReg, uint32_t xmm) {
                        if (!isHi)
                        {
                            e.u8(0x66);
                            if (dstReg >= 8u)
                                e.u8(0x44);
                            e.u8(0x0F); e.u8(0x50); e.u8(0xC0u | ((dstReg & 7u) << 3) | xmm);
                        }
                        else
                        {
                            e.u8(0x66); e.u8(0x0F); e.u8(0x50); e.u8(0xC0u | xmm); // movmskpd eax, xmm
                            e.u8(0xC1); e.u8(0xE0); e.u8(0x02);                    // shl eax, 2
                            if (dstReg >= 8u)
                                e.u8(0x41);
                            e.u8(0x09); e.u8(0xC0u | (dstReg & 7u));               // or dstReg, eax
                        }
                    };
                    loadFsFt();
                    if (isHi)
                    {
                        e.sseR(0, 0x12, 0, 0); // movhlps xmm0, xmm0
                        e.sseR(0, 0x12, 1, 1); // movhlps xmm1, xmm1
                    }
                    e.sseR(0, 0x5A, 0, 0);    // cvtps2pd xmm0, xmm0
                    e.sseR(0, 0x5A, 1, 1);    // cvtps2pd xmm1, xmm1
                    e.sseR(0x66, 0x59, 0, 1); // mulpd xmm0, xmm1
                    e.movapsLoad(3, kOffAcc);
                    if (isHi)
                        e.sseR(0, 0x12, 3, 3); // movhlps xmm3, xmm3
                    e.sseR(0, 0x5A, 3, 3);    // cvtps2pd xmm3, xmm3
                    e.sseR(0x66, dpOp, 3, 0); // addpd/subpd xmm3, xmm0
                    collectPdMask(11u, 3u);   // r11d = exactSignMask
                    e.sseR(0x66, 0x57, 0, 0); // xorpd xmm0, xmm0
                    e.movapsRR(1, 3);
                    e.sseR(0x66, 0xC2, 1, 0); e.u8(0x00); // cmpeqpd xmm1, xmm0
                    collectPdMask(1u, 1u);    // ecx = exactZeroMask
                    e.sseR(0x66, 0x54, 3, 4); // andpd xmm3, xmm4 (|exact|)
                    e.broadcastImm64(0, 0x3820000000000000ull); // 2^-125 in binary64
                    e.sseR(0x66, 0xC2, 0, 3); e.u8(0x02); // cmplepd xmm0, xmm3 (2^-125 <= |exact|)
                    collectPdMask(10u, 0u);   // r10d = normalNearMask
                };
                evalTwoLanes(false);
                if ((laneMask & 0xCu) != 0u)
                    evalTwoLanes(true);

                // Reject if any enabled failing lane is neither exact zero nor |exact| >= 2^-125.
                e.u8(0x89); e.u8(0xCA);             // mov edx, ecx
                e.u8(0x44); e.u8(0x09); e.u8(0xD2); // or edx, r10d
                e.u8(0xF7); e.u8(0xD2);             // not edx
                e.u8(0x44); e.u8(0x21); e.u8(0xC2); // and edx, r8d
                e.u8(0xF6); e.u8(0xC2); e.u8(laneMask); // test dl, laneMask
                const size_t jRealFb3 = e.jcc32(kCcNe);

                // Merge near-cancellation lanes (nearFailMask = normalNearMask & failMask):
                // keep xmm2 (+0.0f) untouched for dst store, clear MAC Z, set MAC S = signbit(exact).
                e.u8(0x45); e.u8(0x21); e.u8(0xC2); // and r10d, r8d (nearFailMask)
                e.u8(0x44); e.u8(0x89); e.u8(0xD1); // mov ecx, r10d
                e.u8(0xF7); e.u8(0xD1);             // not ecx (~nearFailMask)
                e.u8(0x0F); e.u8(0x50); e.u8(0xD5); // movmskps edx, xmm5 (rawZMask)
                e.u8(0x21); e.u8(0xCA);             // and edx, ecx (finalZMask)
                e.u8(0x0F); e.u8(0x50); e.u8(0xC0u | r); // movmskps eax, xmmR (rawSMask)
                e.u8(0x21); e.u8(0xC8);             // and eax, ecx
                e.u8(0x45); e.u8(0x21); e.u8(0xD3); // and r11d, r10d (exactSignMask & nearFailMask)
                e.u8(0x44); e.u8(0x09); e.u8(0xD8); // or eax, r11d (finalSMask)
                e.u8(0x41); e.u8(0x89); e.u8(0xD2); // mov r10d, edx (finalZMask)
                e.patch(e.jmp32(), fastWriteLabel);

                e.patch(jRealFb1, e.b.size());
                e.patch(jRealFb2, e.b.size());
                e.patch(jRealFb3, e.b.size());
            }
            callProducer(pairIdx);
            e.patch(jDone, e.b.size());
        }

        void upper(const VU1Interpreter::FastPair &p)
        {
            if (p.upperOp == FU_NOP)
                return;
            if (!(inlineMask() & 2u))
            {
                callHelper(kOffHelperUpper, &p);
                return;
            }
            const UpperForm f = upperForm(p.upperOp);
            if (f.valid)
            {
                if (p.uDest == 0u)
                    return; // sseApplyMask with an empty mask
                e.movapsLoad(0, vfOff(p.uFs));
                switch (f.t)
                {
                case T_BC:
                    e.movapsLoad(1, vfOff(p.uFt));
                    e.shufps(1, 1, p.uAux * 0x55u);
                    break;
                case T_Q:
                    e.movssLoad(1, kOffQ);
                    e.shufps(1, 1, 0);
                    break;
                case T_I:
                    e.movssLoad(1, kOffI);
                    e.shufps(1, 1, 0);
                    break;
                case T_FULL:
                    e.movapsLoad(1, vfOff(p.uFt));
                    break;
                }
                uint32_t r = 0;
                switch (f.arith)
                {
                case A_ADD: e.sseR(0, 0x58, 0, 1); break;
                case A_SUB: e.sseR(0, 0x5C, 0, 1); break;
                case A_MUL: e.sseR(0, 0x59, 0, 1); break;
                case A_MAX: e.sseR(0, 0x5F, 0, 1); break;
                case A_MIN: e.sseR(0, 0x5D, 0, 1); break;
                case A_MADD:
                case A_MSUB:
                    e.sseR(0, 0x59, 0, 1);
                    e.movapsLoad(2, kOffAcc);
                    e.sseR(0, f.arith == A_MADD ? 0x58 : 0x5C, 2, 0);
                    r = 2;
                    break;
                }
                e.storeMasked(f.toAcc ? kOffAcc : vfOff(p.uFd), r, p.uDest);
                return;
            }
            switch (p.upperOp)
            {
            case FU_OPMULA:
            case FU_OPMSUB:
            {
                if (p.uDest == 0u)
                    return;
                e.movapsLoad(0, vfOff(p.uFs));
                e.shufps(0, 0, 0xC9); // _MM_SHUFFLE(3, 0, 2, 1)
                e.movapsLoad(1, vfOff(p.uFt));
                e.shufps(1, 1, 0xD2); // _MM_SHUFFLE(3, 1, 0, 2)
                e.sseR(0, 0x59, 0, 1);
                uint32_t r = 0;
                if (p.upperOp == FU_OPMSUB)
                {
                    e.movapsLoad(2, kOffAcc);
                    e.sseR(0, 0x5C, 2, 0);
                    r = 2;
                }
                if (p.uDest & 1u)
                {
                    e.sseR(0, 0x57, 4, 4); // xorps xmm4, xmm4
                    e.blendps(r, 4, 0x8);  // w = +0
                }
                e.storeMasked(p.upperOp == FU_OPMULA ? kOffAcc : vfOff(p.uFd), r, p.uDest);
                return;
            }
            case FU_ITOF0:
            case FU_ITOF4:
            case FU_ITOF12:
            case FU_ITOF15:
            {
                e.sseM(0, 0x5B, 0, vfOff(p.uFs)); // cvtdq2ps xmm0, [fs]
                if (p.upperOp != FU_ITOF0)
                {
                    const float inv = p.upperOp == FU_ITOF4 ? (1.0f / 16.0f)
                                      : p.upperOp == FU_ITOF12 ? (1.0f / 4096.0f) : (1.0f / 32768.0f);
                    e.broadcastImm(1, std::bit_cast<uint32_t>(inv));
                    e.sseR(0, 0x59, 0, 1);
                }
                e.storeMasked(vfOff(p.uFd), 0, p.uDest);
                return;
            }
            case FU_FTOI0:
            case FU_FTOI4:
            case FU_FTOI12:
            case FU_FTOI15:
            {
                // fastVuFloatToInt(normalizeOperand(x), scale): under DAZ+RZ the product is exact or saturates,
                // cvttps2dq gives 0x80000000 out of range, which becomes 0x7FFFFFFF for a positive input.
                e.movapsLoad(0, vfOff(p.uFs));
                e.movapsRR(1, 0);
                if (p.upperOp != FU_FTOI0)
                {
                    const float scale = p.upperOp == FU_FTOI4 ? 16.0f : p.upperOp == FU_FTOI12 ? 4096.0f : 32768.0f;
                    e.broadcastImm(2, std::bit_cast<uint32_t>(scale));
                    e.sseR(0, 0x59, 0, 2);
                }
                e.sseR(0xF3, 0x5B, 0, 0);   // cvttps2dq xmm0, xmm0
                e.broadcastImm(2, 0x80000000u);
                e.sseR(0x66, 0x76, 2, 0);   // pcmpeqd xmm2, xmm0
                e.sseR(0x66, 0x72, 4, 1);   // psrad xmm1, 31
                e.u8(31);
                e.sseR(0x66, 0xDF, 1, 2);   // pandn xmm1, xmm2: out of range and input not negative
                e.sseR(0x66, 0xEF, 0, 1);   // pxor xmm0, xmm1
                e.storeMasked(vfOff(p.uFd), 0, p.uDest);
                return;
            }
            case FU_ABS:
                // and(sseClampVuInf(x), 0x7FFFFFFF) == min(|x| bits, 0x7F7FFFFF) as signed ints.
                e.movapsLoad(0, vfOff(p.uFs));
                e.broadcastImm(1, 0x7FFFFFFFu);
                e.sseR(0x66, 0xDB, 0, 1); // pand
                e.broadcastImm(1, 0x7F7FFFFFu);
                e.pminsd(0, 1);
                e.storeMasked(vfOff(p.uFd), 0, p.uDest);
                return;
            case FU_CLIPw:
            {
                if ((p.flags & kFastFlagPipelinedClip) != 0u)
                {
                    callHelper(kOffHelperUpper, &p);
                    return;
                }
                // eax = limit, ecx = flags, edx = lane bits, r8d = bit.
                e.movEaxM(0, vfOff(p.uFt, 3));
                e.u8(0x89); e.u8(0xC2);                     // mov edx, eax
                e.u8(0x25); e.u32(0x7FFFFFFFu);             // and eax, 0x7FFFFFFF
                e.u8(0xB9); e.u32(0x007FFFFFu);             // mov ecx, 0x007FFFFF
                e.u8(0xF7); e.u8(0xC2); e.u32(0x7F800000u); // test edx, 0x7F800000
                e.u8(0x0F); e.u8(0x44); e.u8(0xC1);         // cmovz eax, ecx
                e.u8(0x31); e.u8(0xC9);                     // xor ecx, ecx
                for (uint32_t c = 0u; c < 3u; ++c)
                {
                    e.movEaxM(2, vfOff(p.uFs, c));
                    for (uint32_t neg = 0u; neg < 2u; ++neg)
                    {
                        if (neg)
                        {
                            e.u8(0x81); e.u8(0xF2); e.u32(0x80000000u); // xor edx, 0x80000000
                        }
                        e.u8(0x45); e.u8(0x31); e.u8(0xC0);             // xor r8d, r8d
                        e.u8(0x39); e.u8(0xC2);                         // cmp edx, eax
                        e.u8(0x41); e.u8(0x0F); e.u8(0x9F); e.u8(0xC0); // setg r8b
                        const uint32_t bit = c * 2u + neg;
                        if (bit)
                        {
                            e.u8(0x41); e.u8(0xC1); e.u8(0xE0); e.u8(bit); // shl r8d, bit
                        }
                        e.u8(0x44); e.u8(0x09); e.u8(0xC1);             // or ecx, r8d
                    }
                }
                e.movEaxM(0, kOffClip);
                e.u8(0xC1); e.u8(0xE0); e.u8(0x06);     // shl eax, 6
                e.u8(0x09); e.u8(0xC8);                 // or eax, ecx
                e.u8(0x25); e.u32(0x00FFFFFFu);         // and eax, 0xFFFFFF
                e.movMEax(kOffClip, 0);
                return;
            }
            default:
                return; // execFastUpper ignores unknown ops too
            }
        }

        // eax = byte offset of the qword vi[reg] (+imm).
        void addrFromVi(uint8_t reg, int32_t imm, bool withImm)
        {
            e.movEaxM(0, viOff(reg));
            if (withImm && imm != 0)
            {
                e.u8(0x05); e.u32(static_cast<uint32_t>(imm)); // add eax, imm32
            }
            e.qwordToAddr();
        }
        void stepVi(uint8_t reg, int32_t delta)
        {
            if (reg == 0u)
                return;
            e.movEaxM(0, viOff(reg));
            e.u8(0x83); e.u8(0xC0); e.u8(static_cast<uint32_t>(delta)); // add eax, imm8
            e.movsxEaxAx();
            e.movMEax(viOff(reg), 0);
        }
        void loadVf(uint8_t reg, uint8_t dest) // from [rsi+rax]
        {
            if (reg == 0u || dest == 0u)
                return;
            e.u8(0x0F); e.u8(0x10); e.mdata(0, 0); // movups xmm0, [rsi+rax]
            e.storeMasked(vfOff(reg), 0, dest);
        }
        void storeVf(uint8_t reg, uint8_t dest) // to [rsi+rax]
        {
            if (dest == 0u)
                return;
            e.movapsLoad(0, vfOff(reg));
            if (dest != 0xFu)
            {
                e.u8(0x0F); e.u8(0x10); e.mdata(1, 0); // movups xmm1, [rsi+rax]
                e.blendps(1, 0, blendImm(dest));
                e.u8(0x0F); e.u8(0x11); e.mdata(1, 0); // movups [rsi+rax], xmm1
                return;
            }
            e.u8(0x0F); e.u8(0x11); e.mdata(0, 0);
        }
        void viBinary(const VU1Interpreter::FastPair &p, uint32_t opcode) // vi[r1] = int16(vi[r2] op vi[r3])
        {
            if (p.lReg1 == 0u)
                return;
            e.movEaxM(0, viOff(p.lReg2));
            e.u8(opcode);
            e.mrbx(0, viOff(p.lReg3));
            e.movsxEaxAx();
            e.movMEax(viOff(p.lReg1), 0);
        }
        void viImm(const VU1Interpreter::FastPair &p, int32_t imm) // vi[r1] = int16(vi[r2] + imm)
        {
            if (p.lReg1 == 0u)
                return;
            e.movEaxM(0, viOff(p.lReg2));
            e.u8(0x05); e.u32(static_cast<uint32_t>(imm));
            e.movsxEaxAx();
            e.movMEax(viOff(p.lReg1), 0);
        }
        void setTaken(uint32_t cc) // r14d = cc after cmp/test
        {
            e.u8(0x41); e.u8(0x0F); e.u8(0x90u | cc); e.u8(0xC6); // setcc r14b
        }
        void clearTaken() { e.u8(0x45); e.u8(0x31); e.u8(0xF6); } // xor r14d, r14d

        void lower(const VU1Interpreter::FastPair &p)
        {
            const bool branch = p.lowerOp == FL_B || (p.lowerOp >= FL_IBEQ && p.lowerOp <= FL_IBGEZ);
            if (!(inlineMask() & 1u) && !branch && p.lowerOp != FL_NOP && p.lowerOp != FL_WAITQ && p.lowerOp != FL_WAITP)
            {
                callHelper(kOffHelperLower, &p);
                return;
            }
            switch (p.lowerOp)
            {
            case FL_NOP:
            case FL_WAITQ:
            case FL_WAITP:
                return;
            case FL_LOI:
                e.movMImm(kOffI, normalizeOperandBits(p.imm24));
                return;
            case FL_LQ:
                addrFromVi(p.lReg2, p.imm, true);
                loadVf(p.lReg1, p.lDest);
                return;
            case FL_SQ:
                addrFromVi(p.lReg2, p.imm, true);
                storeVf(p.lReg1, p.lDest);
                return;
            case FL_LQI:
                addrFromVi(p.lReg2, 0, false);
                loadVf(p.lReg1, p.lDest);
                stepVi(p.lReg2, 1);
                return;
            case FL_SQI:
                addrFromVi(p.lReg2, 0, false);
                storeVf(p.lReg1, p.lDest);
                stepVi(p.lReg2, 1);
                return;
            case FL_LQD:
                stepVi(p.lReg2, -1);
                addrFromVi(p.lReg2, 0, false);
                loadVf(p.lReg1, p.lDest);
                return;
            case FL_SQD:
                stepVi(p.lReg2, -1);
                addrFromVi(p.lReg2, 0, false);
                storeVf(p.lReg1, p.lDest);
                return;
            case FL_ILW:
            case FL_ILWR:
            {
                if (p.lReg1 == 0u)
                    return;
                addrFromVi(p.lReg2, p.imm, p.lowerOp == FL_ILW);
                const uint32_t comp = (p.lDest & 8u) ? 0u : (p.lDest & 4u) ? 1u : (p.lDest & 2u) ? 2u : 3u;
                e.u8(0x0F); e.u8(0xBF); e.mdata(1, static_cast<int32_t>(comp * 4u)); // movsx ecx, word [rsi+rax+c]
                e.movMEax(viOff(p.lReg1), 1);
                return;
            }
            case FL_ISW:
            case FL_ISWR:
            {
                addrFromVi(p.lReg2, p.imm, p.lowerOp == FL_ISW);
                e.u8(0x0F); e.u8(0xB7); e.mrbx(1, viOff(p.lReg1)); // movzx ecx, word [vi]
                for (uint32_t c = 0u; c < 4u; ++c)
                    if ((p.lDest & (8u >> c)) != 0u)
                    {
                        e.u8(0x89); e.mdata(1, static_cast<int32_t>(c * 4u)); // mov [rsi+rax+c], ecx
                    }
                return;
            }
            case FL_MOVE:
                e.movapsLoad(0, vfOff(p.lReg2));
                e.storeMasked(vfOff(p.lReg1), 0, p.lDest);
                return;
            case FL_MR32:
                e.movapsLoad(0, vfOff(p.lReg2));
                e.shufps(0, 0, 0x39); // _MM_SHUFFLE(0, 3, 2, 1)
                e.storeMasked(vfOff(p.lReg1), 0, p.lDest);
                return;
            case FL_MTIR:
                if (p.lReg1 == 0u)
                    return;
                e.movsxWordM(0, vfOff(p.lReg2, p.lDest));
                e.movMEax(viOff(p.lReg1), 0);
                return;
            case FL_MFIR:
                if (p.lReg1 == 0u)
                    return;
                e.movsxWordM(0, viOff(p.lReg2));
                e.movdFromEax(0);
                e.pshufd(0, 0, 0);
                e.storeMasked(vfOff(p.lReg1), 0, p.lDest);
                return;
            case FL_MFP:
                if (p.lReg1 == 0u || p.lDest == 0u)
                    return;
                e.movssLoad(0, kOffP);
                e.shufps(0, 0, 0);
                e.storeMasked(vfOff(p.lReg1), 0, p.lDest);
                return;
            case FL_IADD: viBinary(p, 0x03); return;
            case FL_ISUB: viBinary(p, 0x2B); return;
            case FL_IAND: viBinary(p, 0x23); return;
            case FL_IOR: viBinary(p, 0x0B); return;
            case FL_IADDI:
            case FL_IADDIU: viImm(p, p.imm); return;
            case FL_ISUBIU: viImm(p, -static_cast<int32_t>(p.imm)); return;
            case FL_FCAND:
                if ((p.flags & kFastFlagPipelinedClip) != 0u)
                {
                    callHelper(kOffHelperLower, &p);
                    return;
                }
                e.movEaxM(0, kOffClip);
                e.u8(0x31); e.u8(0xC9);                         // xor ecx, ecx
                e.u8(0xA9); e.u32(p.imm24);                     // test eax, imm
                e.u8(0x0F); e.u8(0x95); e.u8(0xC1);             // setnz cl
                e.movMEax(viOff(1), 1);
                return;
            case FL_FCEQ:
                if ((p.flags & kFastFlagPipelinedClip) != 0u)
                {
                    callHelper(kOffHelperLower, &p);
                    return;
                }
                e.movEaxM(0, kOffClip);
                e.u8(0x25); e.u32(0x00FFFFFFu);                 // and eax, 0xFFFFFF
                e.u8(0x31); e.u8(0xC9);
                e.u8(0x3D); e.u32(p.imm24);                     // cmp eax, imm
                e.u8(0x0F); e.u8(0x94); e.u8(0xC1);             // sete cl
                e.movMEax(viOff(1), 1);
                return;
            case FL_FCOR:
                if ((p.flags & kFastFlagPipelinedClip) != 0u)
                {
                    callHelper(kOffHelperLower, &p);
                    return;
                }
                e.movEaxM(0, kOffClip);
                e.u8(0x0D); e.u32(p.imm24);                     // or eax, imm
                e.u8(0x31); e.u8(0xC9);
                e.u8(0x3D); e.u32(0x00FFFFFFu);                 // cmp eax, 0xFFFFFF
                e.u8(0x0F); e.u8(0x94); e.u8(0xC1);
                e.movMEax(viOff(1), 1);
                return;
            case FL_FCSET:
                if ((p.flags & kFastFlagPipelinedClip) != 0u)
                {
                    callHelper(kOffHelperLower, &p);
                    return;
                }
                e.movMImm(kOffClip, p.imm24);
                return;
            case FL_FCGET:
                if ((p.flags & kFastFlagPipelinedClip) != 0u)
                {
                    callHelper(kOffHelperLower, &p);
                    return;
                }
                if (p.lReg1 != 0u)
                {
                    e.movEaxM(0, kOffClip);
                    e.u8(0x25); e.u32(0x00000FFFu); // and eax, 0xFFF
                    e.movMEax(viOff(p.lReg1), 0);
                }
                return;
            case FL_FMEQ:
            case FL_FMAND:
            case FL_FMOR:
            {
                if (p.lReg1 == 0u)
                    return;
                e.movEaxM(1, kOffMacCount);                     // mov ecx, [rbx+macCount]
                e.u8(0x85); e.u8(0xC9);                         // test ecx, ecx
                const size_t jEmpty = e.jcc32(kCcE);
                e.u8(0x41); e.u8(0xB9); e.u32(8u);              // mov r9d, 8
                e.u8(0x44); e.u8(0x39); e.u8(0xC9);             // cmp ecx, r9d
                e.u8(0x44); e.u8(0x0F); e.u8(0x42); e.u8(0xC9); // cmovb r9d, ecx
                e.u8(0x4D); e.u8(0x8D); e.u8(0x54); e.u8(0x24); e.u8(0xFF); // lea r10, [r12-1]
                const size_t loopHead = e.b.size();
                e.u8(0xFF); e.u8(0xC9);                         // dec ecx
                e.u8(0x41); e.u8(0x89); e.u8(0xC8);             // mov r8d, ecx
                e.u8(0x41); e.u8(0x83); e.u8(0xE0); e.u8(0x07); // and r8d, 7
                e.u8(0x4A); e.u8(0x8B); e.u8(0x84); e.u8(0xC3); e.u32(static_cast<uint32_t>(kOffMacIssue)); // mov rax, [rbx+r8*8+macIssue]
                e.u8(0x48); e.u8(0x83); e.u8(0xC0); e.u8(0x04); // add rax, 4
                e.u8(0x4C); e.u8(0x39); e.u8(0xD0);             // cmp rax, r10
                const size_t jFound = e.jcc32(kCcBe);
                e.u8(0x41); e.u8(0xFF); e.u8(0xC9);             // dec r9d
                e.patch(e.jcc32(kCcNe), loopHead);

                e.patch(jEmpty, e.b.size());
                callHelper(kOffHelperLower, &p);
                const size_t jDone = e.jmp32();

                e.patch(jFound, e.b.size());
                e.u8(0x42); e.u8(0x8B); e.u8(0x84); e.u8(0x83); e.u32(static_cast<uint32_t>(kOffMacValue)); // mov eax, [rbx+r8*4+macValue]
                e.u8(0x0F); e.u8(0xB7); e.mrbx(1, viOff(p.lReg2)); // movzx ecx, word [rbx+vi(r2)]
                if (p.lowerOp == FL_FMEQ)
                {
                    e.u8(0x25); e.u32(0xFFFFu);                 // and eax, 0xFFFF
                    e.u8(0x31); e.u8(0xD2);                     // xor edx, edx
                    e.u8(0x39); e.u8(0xC8);                     // cmp eax, ecx
                    e.u8(0x0F); e.u8(0x94); e.u8(0xC2);         // sete dl
                    e.movMEax(viOff(p.lReg1), 2);               // mov [rbx+vi(r1)], edx
                }
                else
                {
                    e.u8(p.lowerOp == FL_FMAND ? 0x21 : 0x09); e.u8(0xC8); // and/or eax, ecx
                    e.movsxEaxAx();
                    e.movMEax(viOff(p.lReg1), 0);
                }
                e.patch(jDone, e.b.size());
                return;
            }
            case FL_B:
                e.u8(0x41); e.u8(0xBE); e.u32(1u); // mov r14d, 1
                return;
            case FL_JALR:
                if (p.lReg2 != 0u)
                    e.movMImm(viOff(p.lReg2), static_cast<uint32_t>(static_cast<int32_t>(p.imm)));
                e.u8(0x41); e.u8(0xBE); e.u32(1u); // mov r14d, 1
                return;
            case FL_IBEQ:
            case FL_IBNE:
                e.movsxWordM(0, viOff(p.lReg1));
                e.movsxWordM(1, viOff(p.lReg2));
                clearTaken();
                e.u8(0x39); e.u8(0xC8); // cmp eax, ecx
                setTaken(p.lowerOp == FL_IBEQ ? kCcE : kCcNe);
                return;
            case FL_IBLTZ:
            case FL_IBGTZ:
            case FL_IBLEZ:
            case FL_IBGEZ:
                e.movsxWordM(0, viOff(p.lReg1));
                clearTaken();
                e.u8(0x85); e.u8(0xC0); // test eax, eax
                setTaken(p.lowerOp == FL_IBLTZ ? kCcL : p.lowerOp == FL_IBGTZ ? kCcG
                                                  : p.lowerOp == FL_IBLEZ ? kCcLe : kCcGe);
                return;
            case FL_XTOP:
            case FL_XITOP:
                if (p.lReg1 != 0u)
                {
                    e.u8(0x48); e.u8(0x8B); e.mrbx(0, kOffHelperObj); // mov rax, [rbx+helperObj]
                    e.u8(0x0F); e.u8(0xB7); e.u8(0x40); e.u8(p.lowerOp == FL_XTOP ? 8u : 10u); // movzx eax, word [rax+8/10]
                    e.movMEax(viOff(p.lReg1), 0);
                }
                return;
            case FL_DIV:
            {
                e.movEaxM(0, vfOff(p.lReg2, p.lDest & 3u));
                e.movEaxM(1, vfOff(p.lReg1, (p.lDest >> 2u) & 3u));
                e.u8(0x89); e.u8(0xC2); e.u8(0x81); e.u8(0xE2); e.u32(0x7F800000u); // edx = num & 0x7F800000
                e.u8(0x81); e.u8(0xFA); e.u32(0x7F800000u);
                const size_t jFb1 = e.jcc32(kCcE);
                e.u8(0x89); e.u8(0xCA); e.u8(0x81); e.u8(0xE2); e.u32(0x7F800000u); // edx = den & 0x7F800000
                e.u8(0x85); e.u8(0xD2);
                const size_t jFb2 = e.jcc32(kCcE);
                e.u8(0x81); e.u8(0xFA); e.u32(0x7F800000u);
                const size_t jFb3 = e.jcc32(kCcE);
                e.sseR(0x66, 0x6E, 0, 0); // movd xmm0, eax
                e.sseR(0x66, 0x6E, 1, 1); // movd xmm1, ecx
                e.sseR(0xF3, 0x5E, 0, 1); // divss xmm0, xmm1
                e.sseR(0x66, 0x7E, 0, 0); // movd eax, xmm0
                e.u8(0x89); e.u8(0xC2); e.u8(0x81); e.u8(0xE2); e.u32(0x7F800000u);
                e.u8(0x81); e.u8(0xFA); e.u32(0x7F800000u);
                const size_t jFb4 = e.jcc32(kCcE);
                e.movMEax(kOffQ, 0);
                const size_t jDone = e.jmp32();
                e.patch(jFb1, e.b.size());
                e.patch(jFb2, e.b.size());
                e.patch(jFb3, e.b.size());
                e.patch(jFb4, e.b.size());
                callHelper(kOffHelperLower, &p);
                e.patch(jDone, e.b.size());
                return;
            }
            case FL_SQRT:
            {
                e.movEaxM(0, vfOff(p.lReg1, p.lDest & 3u));
                e.u8(0x25); e.u32(0x7FFFFFFFu); // fabs
                e.u8(0x89); e.u8(0xC2); e.u8(0x81); e.u8(0xE2); e.u32(0x7F800000u);
                e.u8(0x81); e.u8(0xFA); e.u32(0x7F800000u);
                const size_t jFb = e.jcc32(kCcE);
                e.sseR(0x66, 0x6E, 0, 0); // movd xmm0, eax
                e.sseR(0xF3, 0x51, 0, 0); // sqrtss xmm0, xmm0
                e.sseR(0x66, 0x7E, 0, 0); // movd eax, xmm0
                e.movMEax(kOffQ, 0);
                const size_t jDone = e.jmp32();
                e.patch(jFb, e.b.size());
                callHelper(kOffHelperLower, &p);
                e.patch(jDone, e.b.size());
                return;
            }
            case FL_RSQRT:
            {
                e.movEaxM(0, vfOff(p.lReg2, p.lDest & 3u));
                e.movEaxM(1, vfOff(p.lReg1, (p.lDest >> 2u) & 3u));
                e.u8(0x81); e.u8(0xE1); e.u32(0x7FFFFFFFu); // fabs(den)
                e.u8(0x89); e.u8(0xC2); e.u8(0x81); e.u8(0xE2); e.u32(0x7F800000u);
                e.u8(0x81); e.u8(0xFA); e.u32(0x7F800000u);
                const size_t jFb1 = e.jcc32(kCcE);
                e.u8(0x89); e.u8(0xCA); e.u8(0x81); e.u8(0xE2); e.u32(0x7F800000u);
                e.u8(0x85); e.u8(0xD2);
                const size_t jFb2 = e.jcc32(kCcE);
                e.u8(0x81); e.u8(0xFA); e.u32(0x7F800000u);
                const size_t jFb3 = e.jcc32(kCcE);
                e.sseR(0x66, 0x6E, 0, 0); // movd xmm0, eax
                e.sseR(0x66, 0x6E, 1, 1); // movd xmm1, ecx
                e.sseR(0xF3, 0x51, 1, 1); // sqrtss xmm1, xmm1
                e.sseR(0xF3, 0x5E, 0, 1); // divss xmm0, xmm1
                e.sseR(0x66, 0x7E, 0, 0); // movd eax, xmm0
                e.u8(0x89); e.u8(0xC2); e.u8(0x81); e.u8(0xE2); e.u32(0x7F800000u);
                e.u8(0x81); e.u8(0xFA); e.u32(0x7F800000u);
                const size_t jFb4 = e.jcc32(kCcE);
                e.movMEax(kOffQ, 0);
                const size_t jDone = e.jmp32();
                e.patch(jFb1, e.b.size());
                e.patch(jFb2, e.b.size());
                e.patch(jFb3, e.b.size());
                e.patch(jFb4, e.b.size());
                callHelper(kOffHelperLower, &p);
                e.patch(jDone, e.b.size());
                return;
            }
            default:
                // XGKICK, FSSET/FSAND, EFU: the interpreter's own code.
                callHelper(kOffHelperLower, &p);
                return;
            }
        }

        void pair(const VU1Interpreter::FastPair &p, const VU1Interpreter::FastNode &n, uint32_t rawUpper)
        {
            const bool lowerFirst = (p.flags & kFastFlagShadowLowerFirst) != 0u;
            if (n.macProducer)
            {
                if (lowerFirst)
                {
                    lower(p);
                    macProducerUpper(p, n.pair, rawUpper);
                    return;
                }
                macProducerUpper(p, n.pair, rawUpper);
                lower(p);
                return;
            }
            if (lowerFirst)
            {
                lower(p);
                upper(p);
                return;
            }
            upper(p);
            lower(p);
        }
    };

    // Entry stub: void stub(FastCtx *ctx, void *body). It owns the only frame; bodies jump to its common exit, so
    // one RUNTIME_FUNCTION covering the whole arena unwinds every body.
    void emitEntryStub(std::vector<uint8_t> &b, size_t &exitOffset, uint8_t &prologSize)
    {
        Emitter e{b};
        const size_t start = b.size();
        e.u8(0x53);              // push rbx
        e.u8(0x56);              // push rsi
        e.u8(0x57);              // push rdi
        e.u8(0x41); e.u8(0x54);  // push r12
        e.u8(0x41); e.u8(0x55);  // push r13
        e.u8(0x41); e.u8(0x56);  // push r14
        e.u8(0x41); e.u8(0x57);  // push r15
        e.u8(0x48); e.u8(0x83); e.u8(0xEC); e.u8(0x20); // sub rsp, 32
        prologSize = static_cast<uint8_t>(b.size() - start);
        e.u8(0x48); e.u8(0x89); e.u8(0xCB);             // mov rbx, rcx
        e.u8(0x48); e.u8(0x8B); e.mrbx(6, kOffVuData);  // mov rsi, [rbx+vuData]
        e.u8(0x8B); e.mrbx(7, kOffMask);                // mov edi, [rbx+dataMask]
        e.u8(0x4C); e.u8(0x8B); e.mrbx(4, kOffCycles);  // mov r12, [rbx+cycles]
        e.u8(0x4C); e.u8(0x8B); e.mrbx(5, kOffBudget);  // mov r13, [rbx+budgetEnd]
        e.u8(0x4C); e.u8(0x8B); e.mrbx(7, kOffProf);    // mov r15, [rbx+profPairs]
        e.u8(0x45); e.u8(0x31); e.u8(0xF6);             // xor r14d, r14d
        e.u8(0xFF); e.u8(0xE2);                         // jmp rdx
        exitOffset = b.size() - start;
        e.u8(0x4C); e.u8(0x89); e.mrbx(4, kOffCycles);  // mov [rbx+cycles], r12
        e.u8(0x4C); e.u8(0x89); e.mrbx(7, kOffProf);    // mov [rbx+profPairs], r15
        e.u8(0x48); e.u8(0x83); e.u8(0xC4); e.u8(0x20); // add rsp, 32
        e.u8(0x41); e.u8(0x5F);
        e.u8(0x41); e.u8(0x5E);
        e.u8(0x41); e.u8(0x5D);
        e.u8(0x41); e.u8(0x5C);
        e.u8(0x5F);
        e.u8(0x5E);
        e.u8(0x5B);
        e.u8(0xC3);
    }

    bool hasSse41()
    {
        int info[4] = {};
        __cpuid(info, 1);
        return (info[2] & (1 << 19)) != 0;
    }
}

bool VU1Interpreter::compileFastJit(uint32_t entryPair, std::vector<uint8_t> &out, std::vector<uint32_t> &exitJumps)
{
    const std::vector<FastNode> &nodes = *m_fastNodes;
    const uint32_t entry = m_fastEntryNode[entryPair];
    const uint32_t nodeCount = static_cast<uint32_t>(nodes.size());
    if (entry >= nodeCount)
        return false;

    Emitter e{out};
    PairEmitter pe{e, m_fastEntryStatus[entryPair] == 3u};
    std::vector<int64_t> label(nodeCount, -1);
    std::vector<std::pair<size_t, uint32_t>> fixups; // rel32 position -> node
    struct Stub
    {
        uint32_t kind;
        uint32_t node;
        bool zeroTaken;
        size_t at;
    };
    std::vector<Stub> stubs;
    std::vector<uint32_t> work{entry};

    // Budget check before a pair: rax = r12 + step; exit to a stub when rax > budgetEnd; then r12 = rax.
    auto budget = [&](uint32_t step, uint32_t kind, uint32_t node, bool zeroTaken)
    {
        if (step <= 127u)
        {
            e.u8(0x49); e.u8(0x8D); e.u8(0x44); e.u8(0x24); e.u8(step); // lea rax, [r12+step]
        }
        else
        {
            e.u8(0x49); e.u8(0x8D); e.u8(0x84); e.u8(0x24); e.u32(step);
        }
        e.u8(0x4C); e.u8(0x39); e.u8(0xE8); // cmp rax, r13
        stubs.push_back({kind, node, zeroTaken, e.jcc32(kCcA)});
        e.u8(0x49); e.u8(0x89); e.u8(0xC4); // mov r12, rax
        e.u8(0x49); e.u8(0xFF); e.u8(0xC7); // inc r15
    };
    auto jumpTo = [&](uint32_t node)
    {
        if (label[node] >= 0)
            e.patch(e.jmp32(), static_cast<size_t>(label[node]));
        else
        {
            fixups.emplace_back(e.jmp32(), node);
            work.push_back(node);
        }
    };

    while (!work.empty())
    {
        uint32_t n = work.back();
        work.pop_back();
        // Emit a chain of fallthrough nodes.
        while (label[n] < 0)
        {
            label[n] = static_cast<int64_t>(out.size());
            const FastNode &node = nodes[n];
            const FastPair &p = m_fastCodeCache[node.pair];
            budget(node.cycleStep, FastExitBudget, n, false);
            pe.pair(p, node, m_decodedCodeCache[node.pair].upper);

            if ((p.flags & (kFastFlagIsBranch | kFastFlagEBit)) == 0u)
            {
                if (node.next >= nodeCount)
                    return false;
                n = node.next;
                if (label[n] >= 0)
                {
                    jumpTo(n); // the chain meets code already emitted (a loop head): without the jump it fell into the next stub
                    break;
                }
                continue;
            }

            if (node.next >= nodeCount)
                return false;
            const FastNode &dn = nodes[node.next];
            const FastPair &delay = m_fastCodeCache[dn.pair];
            const bool ebit = (p.flags & kFastFlagEBit) != 0u;
            budget(dn.cycleStep, FastExitBudgetDelay, n, ebit);
            if (ebit)
            {
                const InstructionUsage &delayLower = m_decodedCodeCache[dn.pair].lowerUsage;
                const uint32_t delayViWrite = delayLower.delaysNextBranchRead ? (delayLower.viWrite & ~1u) : 0u;
                if (delayViWrite != 0u)
                {
                    e.movEaxM(0, viOff(static_cast<uint32_t>(std::countr_zero(delayViWrite))));
                    e.movMEax(kOffOldVi, 0);
                }
            }
            pe.pair(delay, dn, m_decodedCodeCache[dn.pair].upper);
            if (ebit)
            {
                stubs.push_back({FastExitEnd, n, false, e.jmp32()});
                break;
            }
            if (dn.next >= nodeCount || dn.nextTaken >= nodeCount)
                return false;
            if (dn.nextTaken != dn.next)
            {
                e.u8(0x45); e.u8(0x85); e.u8(0xF6); // test r14d, r14d
                const size_t at = e.jcc32(kCcNe);
                if (label[dn.nextTaken] >= 0)
                    e.patch(at, static_cast<size_t>(label[dn.nextTaken]));
                else
                {
                    fixups.emplace_back(at, dn.nextTaken);
                    work.push_back(dn.nextTaken);
                }
            }
            if (label[dn.next] >= 0)
            {
                jumpTo(dn.next);
                break;
            }
            n = dn.next;
        }
    }
    for (const auto &[at, node] : fixups)
        e.patch(at, static_cast<size_t>(label[node]));

    // Exit stubs: record the exit, then jump to the entry stub's common exit (patched by the caller).
    for (const Stub &s : stubs)
    {
        e.patch(s.at, out.size());
        if (s.kind == FastExitBudgetDelay)
        {
            if (s.zeroTaken)
                e.movMImm(kOffExitTaken, 0u);
            else
            {
                e.u8(0x44); e.u8(0x89); e.mrbx(6, kOffExitTaken); // mov [rbx+exitTaken], r14d
            }
        }
        e.movMImm(kOffExitNode, s.node);
        e.movMImm(kOffExitKind, s.kind);
        exitJumps.push_back(static_cast<uint32_t>(e.jmp32()));
    }
    return true;
}

void *VU1Interpreter::fastJitBody(uint32_t entryPair)
{
    if (m_activeProgram == nullptr || entryPair >= kMaxDecodedPairs)
        return nullptr;
    CodeProgram &prog = *m_activeProgram;
    if (prog.jitStatus[entryPair] == 1u)
        return prog.jitBody[entryPair];
    if (prog.jitStatus[entryPair] == 2u)
        return nullptr;

    static const bool supported = hasSse41();
    prog.jitStatus[entryPair] = 2u;
    if (!supported)
        return nullptr;

    if (!m_fastJit)
    {
        auto arena = std::unique_ptr<FastJitArena, FastJitArenaDeleter>(new FastJitArena());
        arena->base = static_cast<uint8_t *>(
            VirtualAlloc(nullptr, FastJitArena::kSize, MEM_RESERVE | MEM_COMMIT, PAGE_EXECUTE_READWRITE));
        if (!arena->base)
            return nullptr;
        // [UNWIND_INFO][entry stub][bodies...]
        std::vector<uint8_t> head;
        head.resize(32u, 0u);
        size_t exitOffset = 0;
        uint8_t prologSize = 0;
        std::vector<uint8_t> stub;
        emitEntryStub(stub, exitOffset, prologSize);
        // Unwind codes, last prolog instruction first: sub rsp,32; push r15..rbx.
        const uint8_t unwind[] = {
            0x01, prologSize, 8, 0x00,
            15, 0x32, // UWOP_ALLOC_SMALL (32 bytes)
            11, 0xF0, // UWOP_PUSH_NONVOL r15
            9, 0xE0,  // r14
            7, 0xD0,  // r13
            5, 0xC0,  // r12
            3, 0x70,  // rdi
            2, 0x60,  // rsi
            1, 0x30,  // rbx
        };
        std::memcpy(head.data(), unwind, sizeof(unwind));
        std::memcpy(arena->base, head.data(), head.size());
        std::memcpy(arena->base + head.size(), stub.data(), stub.size());
        arena->exitOffset = head.size() + exitOffset;
        arena->used = (head.size() + stub.size() + 63u) & ~size_t(63);
        arena->bodyStart = arena->used;
        arena->unwindFn.BeginAddress = static_cast<DWORD>(head.size());
        arena->unwindFn.EndAddress = static_cast<DWORD>(FastJitArena::kSize);
        arena->unwindFn.UnwindData = 0;
        arena->tableAdded = RtlAddFunctionTable(&arena->unwindFn, 1, reinterpret_cast<DWORD64>(arena->base)) != FALSE;
        m_fastJit = std::move(arena);
    }

    std::vector<uint8_t> code;
    std::vector<uint32_t> exitJumps;
    const bool compiled = compileFastJit(entryPair, code, exitJumps);
    if (!compiled)
        return nullptr;
    FastJitArena &arena = *m_fastJit;
    if (arena.used + code.size() > FastJitArena::kSize)
    {
        // Full: drop every program's code (none is running; compiles happen between runs).
        for (auto &p : m_codePrograms)
        {
            p->jitBody.fill(nullptr);
            for (uint8_t &st : p->jitStatus)
                if (st == 1u)
                    st = 0u;
        }
        prog.jitStatus[entryPair] = 2u;
        arena.used = arena.bodyStart;
        if (arena.used + code.size() > FastJitArena::kSize)
            return nullptr;
    }
    uint8_t *dst = arena.base + arena.used;
    for (uint32_t at : exitJumps)
    {
        const int64_t rel = static_cast<int64_t>(arena.exitOffset) - static_cast<int64_t>(arena.used + at + 4u);
        const int32_t rel32 = static_cast<int32_t>(rel);
        std::memcpy(code.data() + at, &rel32, 4);
    }
    std::memcpy(dst, code.data(), code.size());
    FlushInstructionCache(GetCurrentProcess(), dst, code.size());
    arena.used = (arena.used + code.size() + 63u) & ~size_t(63);
    prog.jitBody[entryPair] = dst;
    prog.jitStatus[entryPair] = 1u;
    ps2x::prof::count(ps2x::prof::CntVu1JitCompile);
    return dst;
}

void VU1Interpreter::runFastJit(FastCtx &ctx, void *body)
{
    using Stub = void (*)(FastCtx *, void *);
    reinterpret_cast<Stub>(m_fastJit->base + m_fastJit->unwindFn.BeginAddress)(&ctx, body);
}

#else

struct VU1Interpreter::FastJitArena
{
};

void VU1Interpreter::FastJitArenaDeleter::operator()(FastJitArena *arena) const
{
    delete arena;
}

bool VU1Interpreter::compileFastJit(uint32_t, std::vector<uint8_t> &, std::vector<uint32_t> &)
{
    return false;
}

void *VU1Interpreter::fastJitBody(uint32_t)
{
    return nullptr;
}

void VU1Interpreter::runFastJit(FastCtx &, void *)
{
}

#endif
