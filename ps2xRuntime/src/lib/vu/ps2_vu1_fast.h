#ifndef PS2_VU1_FAST_H
#define PS2_VU1_FAST_H

#include <cstdint>

// Lowered VU1 ops of the fast path, shared by the interpreter loop (ps2_vu1_core.cpp) and the JIT (ps2_vu1_jit.cpp).
namespace ps2x::vu1fast
{
    enum FastUpperOp : uint8_t
    {
        FU_NOP = 0,
        FU_ADDbc,
        FU_SUBbc,
        FU_MADDbc,
        FU_MSUBbc,
        FU_MAXbc,
        FU_MINIbc,
        FU_MULbc,
        FU_MULq,
        FU_MAXi,
        FU_MULi,
        FU_MINIi,
        FU_ADDq,
        FU_MADDq,
        FU_ADDi,
        FU_MADDi,
        FU_SUBq,
        FU_MSUBq,
        FU_SUBi,
        FU_MSUBi,
        FU_ADD,
        FU_MADD,
        FU_MUL,
        FU_MAX,
        FU_SUB,
        FU_MSUB,
        FU_OPMSUB,
        FU_MINI,
        FU_ADDAbc,
        FU_SUBAbc,
        FU_MADDAbc,
        FU_MSUBAbc,
        FU_MULAbc,
        FU_MULAq,
        FU_MULAi,
        FU_ADDAq,
        FU_MADDAq,
        FU_ADDAi,
        FU_MADDAi,
        FU_SUBAq,
        FU_MSUBAq,
        FU_SUBAi,
        FU_MSUBAi,
        FU_ADDA,
        FU_MADDA,
        FU_MULA,
        FU_SUBA,
        FU_MSUBA,
        FU_OPMULA,
        FU_ITOF0,
        FU_ITOF4,
        FU_ITOF12,
        FU_ITOF15,
        FU_FTOI0,
        FU_FTOI4,
        FU_FTOI12,
        FU_FTOI15,
        FU_ABS,
        FU_CLIPw
    };

    enum FastLowerOp : uint8_t
    {
        FL_NOP = 0,
        FL_LOI,
        FL_LQ,
        FL_SQ,
        FL_ILW,
        FL_ISW,
        FL_LQI,
        FL_SQI,
        FL_LQD,
        FL_SQD,
        FL_ILWR,
        FL_ISWR,
        FL_MOVE,
        FL_MR32,
        FL_MTIR,
        FL_MFIR,
        FL_IADD,
        FL_ISUB,
        FL_IADDI,
        FL_IAND,
        FL_IOR,
        FL_IADDIU,
        FL_ISUBIU,
        FL_DIV,
        FL_SQRT,
        FL_RSQRT,
        FL_WAITQ,
        FL_FCEQ,
        FL_FCAND,
        FL_FCOR,
        FL_B,
        FL_JALR,
        FL_IBEQ,
        FL_IBNE,
        FL_IBLTZ,
        FL_IBGTZ,
        FL_IBLEZ,
        FL_IBGEZ,
        FL_XTOP,
        FL_XITOP,
        FL_XGKICK,
        FL_FCSET,
        FL_FCGET,
        FL_FSSET,
        FL_FSAND,
        FL_FMEQ,
        FL_FMAND,
        FL_FMOR,
        FL_MFP,
        FL_ERSQRT,
        FL_ESQRT,
        FL_ESIN,
        FL_ERCPR,
        FL_WAITP
    };

    constexpr uint8_t kFastFlagEBit = 1u << 0;
    constexpr uint8_t kFastFlagShadowLowerFirst = 1u << 1;
    constexpr uint8_t kFastFlagIsBranch = 1u << 2;
    constexpr uint8_t kFastFlagUncondBranch = 1u << 3;
    constexpr uint8_t kFastFlagReadsQ = 1u << 4;
    constexpr uint8_t kFastFlagIsStore = 1u << 5;
    constexpr uint8_t kFastFlagReadsP = 1u << 6;
    constexpr uint8_t kFastFlagPipelinedClip = 1u << 7;

    // Power-of-two sized status ring shared between runFastDirect (ps2_vu1_core.cpp) and the JIT (ps2_vu1_jit.cpp).
    struct FastStatusEvent
    {
        uint64_t issueCycle = 0u;
        uint16_t status = 0u;
        uint16_t extraSticky = 0u;
        uint8_t writesStatus = 0u;
        uint8_t writesSticky = 0u;
        uint8_t pad[2]{};
    };
    static_assert(sizeof(FastStatusEvent) == 16u);

    struct FastStatusRing
    {
        uint32_t count = 0u;
        uint32_t base = 0u;
        FastStatusEvent ev[32]{};
    };
}

#endif
