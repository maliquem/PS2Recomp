#include "MiniTest.h"
#include "runtime/gs/ps2_gif_arbiter.h"
#include "runtime/gs/gs_frontend.h"
#include "runtime/gs/ps2_gs_psmct32.h"
#include "runtime/ps2_memory.h"
#include "runtime/ps2_vu1.h"
#include "ps2_prof.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace
{
    constexpr uint32_t kVuUpperNop = 0x000002FFu;

    struct Vu1Fixture
    {
        PS2Memory mem;
        GS gs;
        uint8_t *code = nullptr;
        uint8_t *data = nullptr;

        bool initialize()
        {
            if (!mem.initialize())
                return false;
            gs.init(mem.getGSVRAM(), static_cast<uint32_t>(PS2_GS_VRAM_SIZE), &mem.gs());
            code = mem.getVU1Code();
            data = mem.getVU1Data();
            std::memset(code, 0, PS2_VU1_CODE_SIZE);
            std::memset(data, 0, PS2_VU1_DATA_SIZE);
            return code != nullptr && data != nullptr;
        }
    };

    uint32_t makeVifCmd(uint8_t opcode, uint8_t num, uint16_t imm)
    {
        return (static_cast<uint32_t>(opcode) << 24) |
               (static_cast<uint32_t>(num) << 16) |
               static_cast<uint32_t>(imm);
    }

    uint64_t makeGifTag(uint16_t nloop, uint8_t flg, uint8_t nreg, bool eop = true)
    {
        uint64_t tag = static_cast<uint64_t>(nloop & 0x7FFFu);
        if (eop)
            tag |= (1ull << 15);
        tag |= (static_cast<uint64_t>(flg & 0x3u) << 58);
        tag |= (static_cast<uint64_t>(nreg & 0xFu) << 60);
        return tag;
    }

    uint32_t makeVuLowerSpecial(uint8_t specialOp, uint8_t is, uint8_t it = 0u, uint8_t id = 0u, uint8_t dest = 0u)
    {
        return (0x40u << 25) |
               (static_cast<uint32_t>(dest & 0xFu) << 21) |
               (static_cast<uint32_t>(it & 0x1Fu) << 16) |
               (static_cast<uint32_t>(is & 0x1Fu) << 11) |
               (static_cast<uint32_t>(id & 0x1Fu) << 6) |
               (static_cast<uint32_t>(specialOp & 0x7Cu) << 4) |
               static_cast<uint32_t>(specialOp & 0x3u) |
               0x3Cu;
    }

    uint32_t makeVuLowerDirect(uint8_t funct, uint8_t is, uint8_t it = 0u, uint8_t id = 0u, uint8_t dest = 0u)
    {
        return (0x40u << 25) |
               (static_cast<uint32_t>(dest & 0xFu) << 21) |
               (static_cast<uint32_t>(it & 0x1Fu) << 16) |
               (static_cast<uint32_t>(is & 0x1Fu) << 11) |
               (static_cast<uint32_t>(id & 0x1Fu) << 6) |
               static_cast<uint32_t>(funct & 0x3Fu);
    }

    uint32_t makeVuUpper(uint8_t op, uint8_t dest, uint8_t ft, uint8_t fs, uint8_t fd)
    {
        return (static_cast<uint32_t>(dest & 0xFu) << 21) |
               (static_cast<uint32_t>(ft & 0x1Fu) << 16) |
               (static_cast<uint32_t>(fs & 0x1Fu) << 11) |
               (static_cast<uint32_t>(fd & 0x1Fu) << 6) |
               static_cast<uint32_t>(op & 0x3Fu);
    }

    uint32_t makeVuUpperSpecial(uint8_t specialOp, uint8_t dest, uint8_t ft, uint8_t fs)
    {
        return (static_cast<uint32_t>(dest & 0xFu) << 21) |
               (static_cast<uint32_t>(ft & 0x1Fu) << 16) |
               (static_cast<uint32_t>(fs & 0x1Fu) << 11) |
               (static_cast<uint32_t>(specialOp & 0x7Cu) << 4) |
               static_cast<uint32_t>(specialOp & 0x3u) |
               0x3Cu;
    }

    uint32_t makeVuFlagImmediate(uint8_t opcode, uint8_t targetVi, uint16_t immediate)
    {
        return (static_cast<uint32_t>(opcode & 0x7Fu) << 25) |
               (static_cast<uint32_t>((immediate >> 11) & 0x1u) << 21) |
               (static_cast<uint32_t>(targetVi & 0xFu) << 16) |
               static_cast<uint32_t>(immediate & 0x7FFu);
    }

    uint32_t makeVuFlagRegister(uint8_t opcode, uint8_t targetVi, uint8_t sourceVi)
    {
        return (static_cast<uint32_t>(opcode & 0x7Fu) << 25) |
               (static_cast<uint32_t>(targetVi & 0xFu) << 16) |
               (static_cast<uint32_t>(sourceVi & 0xFu) << 11);
    }

    uint32_t makeVuLq(uint8_t dest, uint8_t targetVf, uint8_t baseVi, int16_t imm)
    {
        return (static_cast<uint32_t>(dest & 0xFu) << 21) |
               (static_cast<uint32_t>(targetVf & 0x1Fu) << 16) |
               (static_cast<uint32_t>(baseVi & 0xFu) << 11) |
               (static_cast<uint32_t>(imm) & 0x7FFu);
    }

    uint32_t makeVuSq(uint8_t dest, uint8_t sourceVf, uint8_t baseVi, int16_t imm)
    {
        return (0x01u << 25) |
               (static_cast<uint32_t>(dest & 0xFu) << 21) |
               (static_cast<uint32_t>(baseVi & 0xFu) << 16) |
               (static_cast<uint32_t>(sourceVf & 0x1Fu) << 11) |
               (static_cast<uint32_t>(imm) & 0x7FFu);
    }

    uint32_t makeVuIaddiu(uint8_t it, uint8_t is, int16_t imm)
    {
        return (0x08u << 25) |
               (static_cast<uint32_t>(it & 0xFu) << 16) |
               (static_cast<uint32_t>(is & 0xFu) << 11) |
               (static_cast<uint32_t>(imm) & 0x7FFu);
    }

    uint32_t makeVuBranch(int16_t imm)
    {
        return (0x20u << 25) | (static_cast<uint32_t>(imm) & 0x7FFu);
    }

    uint32_t makeVuJr(uint8_t is)
    {
        return (0x24u << 25) |
               (static_cast<uint32_t>(is & 0xFu) << 11);
    }

    uint32_t makeVuIbne(uint8_t is, uint8_t it, int16_t imm)
    {
        return (0x29u << 25) |
               (static_cast<uint32_t>(it & 0xFu) << 16) |
               (static_cast<uint32_t>(is & 0xFu) << 11) |
               (static_cast<uint32_t>(imm) & 0x7FFu);
    }

    uint32_t makeVuIlw(uint8_t dest, uint8_t targetVi, uint8_t baseVi, int16_t imm)
    {
        return (0x04u << 25) |
               (static_cast<uint32_t>(dest & 0xFu) << 21) |
               (static_cast<uint32_t>(targetVi & 0xFu) << 16) |
               (static_cast<uint32_t>(baseVi & 0xFu) << 11) |
               (static_cast<uint32_t>(imm) & 0x7FFu);
    }

    uint32_t makeVuDiv(uint8_t fs, uint8_t ft, uint8_t fsf, uint8_t ftf)
    {
        return makeVuLowerSpecial(0x38u, fs, ft, 0u, static_cast<uint8_t>(((ftf & 0x3u) << 2) | (fsf & 0x3u)));
    }

    uint32_t makeVuSqrt(uint8_t ft, uint8_t ftf)
    {
        return makeVuLowerSpecial(0x39u, 0u, ft, 0u, static_cast<uint8_t>((ftf & 0x3u) << 2));
    }

    void writeVuInstructionPair(uint8_t *code, uint32_t pc, uint32_t lower, uint32_t upper)
    {
        std::memcpy(code + pc, &lower, sizeof(lower));
        std::memcpy(code + pc + sizeof(lower), &upper, sizeof(upper));
    }

    uint64_t packVuInstructionPair(uint32_t lower, uint32_t upper)
    {
        return static_cast<uint64_t>(lower) | (static_cast<uint64_t>(upper) << 32);
    }

    void writeTrackedVuInstructionPair(Vu1Fixture &fx, uint32_t pc, uint32_t lower, uint32_t upper)
    {
        fx.mem.write64(PS2_VU1_CODE_BASE + pc, packVuInstructionPair(lower, upper));
    }

    void appendU32(std::vector<uint8_t> &bytes, uint32_t value)
    {
        const uint8_t *src = reinterpret_cast<const uint8_t *>(&value);
        bytes.insert(bytes.end(), src, src + sizeof(value));
    }

    void uploadVu1Mpg(PS2Memory &mem, uint16_t instructionAddress, uint32_t lower, uint32_t upper)
    {
        std::vector<uint8_t> packet;
        appendU32(packet, makeVifCmd(0x4Au, 1u, instructionAddress));
        appendU32(packet, lower);
        appendU32(packet, upper);
        mem.processVIF1Data(packet.data(), static_cast<uint32_t>(packet.size()));
    }

    void writeVuQword(uint8_t *data, uint32_t qwordIndex, const float values[4])
    {
        std::memcpy(data + qwordIndex * 16u, values, sizeof(float) * 4u);
    }

    void readVuQword(const uint8_t *data, uint32_t qwordIndex, float values[4])
    {
        std::memcpy(values, data + qwordIndex * 16u, sizeof(float) * 4u);
    }
}

void register_ps2_vu1_tests()
{
    MiniTest::Case("PS2VU1", [](TestCase &tc)
    {
        tc.Run("upper ADD applies the destination mask", [](TestCase &t)
        {
            Vu1Fixture fx;
            t.IsTrue(fx.initialize(), "VU1 fixture should initialize");

            writeVuInstructionPair(fx.code, 0u, 0u, makeVuUpper(0x28u, 0xAu, 2u, 1u, 3u)); // ADD.xz vf3, vf1, vf2

            VU1Interpreter vu1;
            vu1.state().vf[1][0] = 1.0f;
            vu1.state().vf[1][1] = 2.0f;
            vu1.state().vf[1][2] = 3.0f;
            vu1.state().vf[1][3] = 4.0f;
            vu1.state().vf[2][0] = 10.0f;
            vu1.state().vf[2][1] = 20.0f;
            vu1.state().vf[2][2] = 30.0f;
            vu1.state().vf[2][3] = 40.0f;
            vu1.state().vf[3][0] = -1.0f;
            vu1.state().vf[3][1] = -2.0f;
            vu1.state().vf[3][2] = -3.0f;
            vu1.state().vf[3][3] = -4.0f;

            vu1.execute(fx.code, PS2_VU1_CODE_SIZE, fx.data, PS2_VU1_DATA_SIZE, fx.gs, &fx.mem, 0u, 0u, 0u, 1u);

            t.Equals(vu1.state().vf[3][0], -1.0f,
                     "FMAC destination must remain hidden before its four-cycle writeback");
            vu1.resume(fx.code, PS2_VU1_CODE_SIZE, fx.data, PS2_VU1_DATA_SIZE,
                       fx.gs, &fx.mem, 0u, 0u, 3u);
            t.Equals(vu1.state().vf[3][0], 11.0f, "ADD.x should write x");
            t.Equals(vu1.state().vf[3][1], -2.0f, "ADD.xz should preserve y");
            t.Equals(vu1.state().vf[3][2], 33.0f, "ADD.xz should write z");
            t.Equals(vu1.state().vf[3][3], -4.0f, "ADD.xz should preserve w");
        });

        tc.Run("LOI commits the lower immediate after the upper instruction", [](TestCase &t)
        {
            Vu1Fixture fx;
            t.IsTrue(fx.initialize(), "VU1 fixture should initialize");

            const float newI = 7.0f;
            uint32_t lowerImmediate = 0u;
            std::memcpy(&lowerImmediate, &newI, sizeof(newI));
            const uint32_t upperAddiWithIBit = makeVuUpper(0x22u, 0xFu, 0u, 1u, 2u) | 0x80000000u; // ADDi.xyzw vf2, vf1
            writeVuInstructionPair(fx.code, 0u, lowerImmediate, upperAddiWithIBit);

            VU1Interpreter vu1;
            vu1.state().i = 2.0f;
            vu1.state().vf[1][0] = 1.0f;
            vu1.state().vf[1][1] = 2.0f;
            vu1.state().vf[1][2] = 3.0f;
            vu1.state().vf[1][3] = 4.0f;

            vu1.execute(fx.code, PS2_VU1_CODE_SIZE, fx.data, PS2_VU1_DATA_SIZE, fx.gs, &fx.mem, 0u, 0u, 0u, 1u);

            t.Equals(vu1.state().vf[2][0], 0.0f,
                     "ADDi result should remain in the FMAC pipeline");
            t.Equals(vu1.state().i, 7.0f,
                     "LOI should become visible after the upper from the same pair");
            vu1.resume(fx.code, PS2_VU1_CODE_SIZE, fx.data, PS2_VU1_DATA_SIZE,
                       fx.gs, &fx.mem, 0u, 0u, 3u);
            t.Equals(vu1.state().vf[2][0], 3.0f, "ADDi should use old I for x");
            t.Equals(vu1.state().vf[2][1], 4.0f, "ADDi should use old I for y");
            t.Equals(vu1.state().vf[2][2], 5.0f, "ADDi should use old I for z");
            t.Equals(vu1.state().vf[2][3], 6.0f, "ADDi should use old I for w");
            t.Equals(vu1.state().i, 7.0f, "LOI should commit lower immediate into I after upper execution");
        });

        tc.Run("ITOF converts the raw signed integer bits without float normalization", [](TestCase &t)
        {
            Vu1Fixture fx;
            t.IsTrue(fx.initialize(), "VU1 fixture should initialize");

            writeVuInstructionPair(
                fx.code, 0u, 0u,
                makeVuUpperSpecial(0x10u, 0xFu, 2u, 1u));

            VU1Interpreter vu1;
            const int32_t raw[4] = {1, -16, 4096, -32768};
            std::memcpy(vu1.state().vf[1], raw, sizeof(raw));
            vu1.execute(fx.code, PS2_VU1_CODE_SIZE,
                        fx.data, PS2_VU1_DATA_SIZE, fx.gs, &fx.mem,
                        0u, 0u, 0u, 4u);

            t.Equals(vu1.state().vf[2][0], 1.0f,
                     "ITOF0 must not flush an integer bit pattern that resembles a denormal");
            t.Equals(vu1.state().vf[2][1], -16.0f,
                     "ITOF0 must preserve negative integer bit patterns");
            t.Equals(vu1.state().vf[2][2], 4096.0f,
                     "ITOF0 should convert positive fixed-point source bits");
            t.Equals(vu1.state().vf[2][3], -32768.0f,
                     "ITOF0 should convert negative fixed-point source bits");
        });

        tc.Run("MTIR decodes fsf as a component selector", [](TestCase &t)
        {
            Vu1Fixture fx;
            t.IsTrue(fx.initialize(), "VU1 fixture should initialize");

            for (uint32_t component = 0; component < 4u; ++component)
            {
                writeVuInstructionPair(
                    fx.code, component * 8u,
                    makeVuLowerSpecial(0x3Cu, 1u,
                                       static_cast<uint8_t>(component + 2u),
                                       0u,
                                       static_cast<uint8_t>(component)),
                    kVuUpperNop);
            }

            VU1Interpreter vu1;
            const uint32_t raw[4] = {0x00001111u, 0x00002222u, 0x00003333u, 0x00004444u};
            std::memcpy(vu1.state().vf[1], raw, sizeof(raw));
            vu1.execute(fx.code, PS2_VU1_CODE_SIZE,
                        fx.data, PS2_VU1_DATA_SIZE, fx.gs, &fx.mem,
                        0u, 0u, 0u, 4u);

            t.Equals(vu1.state().vi[2], 0x1111,
                     "MTIR fsf=x should read VF.x");
            t.Equals(vu1.state().vi[3], 0x2222,
                     "MTIR fsf=y should read VF.y");
            t.Equals(vu1.state().vi[4], 0x3333,
                     "MTIR fsf=z should read VF.z");
            t.Equals(vu1.state().vi[5], 0x4444,
                     "MTIR fsf=w should read VF.w");
        });

        tc.Run("LQ and SQ use VI qword addressing and destination masks", [](TestCase &t)
        {
            Vu1Fixture fx;
            t.IsTrue(fx.initialize(), "VU1 fixture should initialize");

            const float sourceQw[4] = {10.0f, 20.0f, 30.0f, 40.0f};
            const float destQw[4] = {-1.0f, -2.0f, -3.0f, -4.0f};
            writeVuQword(fx.data, 3u, sourceQw);
            writeVuQword(fx.data, 5u, destQw);
            writeVuInstructionPair(fx.code, 0u, makeVuLq(0x5u, 4u, 1u, 1), kVuUpperNop); // LQ.yw vf4, 1(vi1)
            writeVuInstructionPair(fx.code, 8u, makeVuSq(0xAu, 4u, 2u, 1), kVuUpperNop); // SQ.xz vf4, 1(vi2)

            VU1Interpreter vu1;
            vu1.state().vi[1] = 2;
            vu1.state().vi[2] = 4;
            vu1.state().vf[4][0] = 100.0f;
            vu1.state().vf[4][1] = 200.0f;
            vu1.state().vf[4][2] = 300.0f;
            vu1.state().vf[4][3] = 400.0f;

            vu1.execute(fx.code, PS2_VU1_CODE_SIZE, fx.data, PS2_VU1_DATA_SIZE, fx.gs, &fx.mem, 0u, 0u, 0u, 3u);

            t.Equals(vu1.state().vf[4][1], 200.0f,
                     "LQ result should remain hidden before its fourth cycle");
            vu1.resume(fx.code, PS2_VU1_CODE_SIZE, fx.data, PS2_VU1_DATA_SIZE,
                       fx.gs, &fx.mem, 0u, 0u, 1u);
            t.Equals(vu1.state().vf[4][0], 100.0f, "LQ.yw should preserve x");
            t.Equals(vu1.state().vf[4][1], 20.0f, "LQ.yw should load y");
            t.Equals(vu1.state().vf[4][2], 300.0f, "LQ.yw should preserve z");
            t.Equals(vu1.state().vf[4][3], 40.0f, "LQ.yw should load w");

            float stored[4] = {};
            readVuQword(fx.data, 5u, stored);
            t.Equals(stored[0], 100.0f, "SQ.xz should store x");
            t.Equals(stored[1], -2.0f, "SQ.xz should preserve y");
            t.Equals(stored[2], 300.0f, "SQ.xz should store z");
            t.Equals(stored[3], -4.0f, "SQ.xz should preserve w");
            t.Equals(vu1.state().cycles, static_cast<uint64_t>(4u),
                     "disjoint LQ/SQ lanes should issue without delaying LQ writeback");
        });

        tc.Run("integer lower ops keep VI0 hardwired to zero", [](TestCase &t)
        {
            Vu1Fixture fx;
            t.IsTrue(fx.initialize(), "VU1 fixture should initialize");

            writeVuInstructionPair(fx.code, 0u, makeVuIaddiu(2u, 1u, 5), kVuUpperNop);      // IADDIU vi2, vi1, 5
            writeVuInstructionPair(fx.code, 8u, makeVuIaddiu(0u, 2u, 7), kVuUpperNop);      // IADDIU vi0, vi2, 7
            writeVuInstructionPair(fx.code, 16u, makeVuLowerDirect(0x30u, 2u, 1u, 3u), kVuUpperNop); // IADD vi3, vi2, vi1

            VU1Interpreter vu1;
            vu1.state().vi[0] = 99;
            vu1.state().vi[1] = 10;

            vu1.execute(fx.code, PS2_VU1_CODE_SIZE, fx.data, PS2_VU1_DATA_SIZE, fx.gs, &fx.mem, 0u, 0u, 0u, 3u);

            t.Equals(vu1.state().vi[2], 15, "IADDIU should add signed immediate to VI source");
            t.Equals(vu1.state().vi[3], 25, "IADD should add VI source registers");
            t.Equals(vu1.state().vi[0], 0, "VI0 should remain hardwired to zero");
        });

        tc.Run("XTOP and XITOP expose VIF TOP values to VI registers", [](TestCase &t)
        {
            Vu1Fixture fx;
            t.IsTrue(fx.initialize(), "VU1 fixture should initialize");

            writeVuInstructionPair(fx.code, 0u, makeVuLowerSpecial(0x68u, 0u, 2u), kVuUpperNop); // XTOP vi2
            writeVuInstructionPair(fx.code, 8u, makeVuLowerSpecial(0x69u, 0u, 3u), kVuUpperNop); // XITOP vi3

            VU1Interpreter vu1;
            vu1.execute(fx.code, PS2_VU1_CODE_SIZE, fx.data, PS2_VU1_DATA_SIZE, fx.gs, &fx.mem, 0u, 0x123u, 0x2ABu, 2u);

            t.Equals(vu1.state().vi[2], 0x123, "XTOP should move TOP into the target VI register");
            t.Equals(vu1.state().vi[3], 0x2AB, "XITOP should move ITOP into the target VI register");
        });

        tc.Run("lower branch commits after one delay-slot instruction", [](TestCase &t)
        {
            Vu1Fixture fx;
            t.IsTrue(fx.initialize(), "VU1 fixture should initialize");

            writeVuInstructionPair(fx.code, 0u, makeVuBranch(2), kVuUpperNop);              // target pc = 24
            writeVuInstructionPair(fx.code, 8u, makeVuIaddiu(1u, 0u, 1), kVuUpperNop);      // delay slot
            writeVuInstructionPair(fx.code, 16u, makeVuIaddiu(2u, 0u, 99), kVuUpperNop);    // skipped
            writeVuInstructionPair(fx.code, 24u, makeVuIaddiu(3u, 0u, 7), kVuUpperNop);     // branch target

            VU1Interpreter vu1;
            vu1.execute(fx.code, PS2_VU1_CODE_SIZE, fx.data, PS2_VU1_DATA_SIZE, fx.gs, &fx.mem, 0u, 0u, 0u, 3u);

            t.Equals(vu1.state().vi[1], 1, "branch delay slot should execute");
            t.Equals(vu1.state().vi[2], 0, "instruction between delay slot and target should be skipped");
            t.Equals(vu1.state().vi[3], 7, "branch target should execute after the delay slot");
        });

        tc.Run("lower side sees old VF value when upper writes the same register", [](TestCase &t)
        {
            Vu1Fixture fx;
            t.IsTrue(fx.initialize(), "VU1 fixture should initialize");

            writeVuInstructionPair(fx.code,
                                   0u,
                                   makeVuSq(0xFu, 1u, 1u, 0),                 // SQ.xyzw vf1, 0(vi1)
                                   makeVuUpper(0x28u, 0xFu, 3u, 2u, 1u));     // ADD.xyzw vf1, vf2, vf3

            VU1Interpreter vu1;
            vu1.state().vi[1] = 6;
            vu1.state().vf[1][0] = 1.0f;
            vu1.state().vf[1][1] = 2.0f;
            vu1.state().vf[1][2] = 3.0f;
            vu1.state().vf[1][3] = 4.0f;
            vu1.state().vf[2][0] = 10.0f;
            vu1.state().vf[2][1] = 20.0f;
            vu1.state().vf[2][2] = 30.0f;
            vu1.state().vf[2][3] = 40.0f;
            vu1.state().vf[3][0] = 100.0f;
            vu1.state().vf[3][1] = 200.0f;
            vu1.state().vf[3][2] = 300.0f;
            vu1.state().vf[3][3] = 400.0f;

            vu1.execute(fx.code, PS2_VU1_CODE_SIZE, fx.data, PS2_VU1_DATA_SIZE, fx.gs, &fx.mem, 0u, 0u, 0u, 2u);

            float stored[4] = {};
            readVuQword(fx.data, 6u, stored);
            t.Equals(stored[0], 1.0f, "SQ should observe old VF value for x");
            t.Equals(stored[1], 2.0f, "SQ should observe old VF value for y");
            t.Equals(stored[2], 3.0f, "SQ should observe old VF value for z");
            t.Equals(stored[3], 4.0f, "SQ should observe old VF value for w");
            vu1.resume(fx.code, PS2_VU1_CODE_SIZE, fx.data, PS2_VU1_DATA_SIZE,
                       fx.gs, &fx.mem, 0u, 0u, 2u);
            t.Equals(vu1.state().vf[1][0], 110.0f, "upper ADD should write x after lower read");
            t.Equals(vu1.state().vf[1][1], 220.0f, "upper ADD should write y after lower read");
            t.Equals(vu1.state().vf[1][2], 330.0f, "upper ADD should write z after lower read");
            t.Equals(vu1.state().vf[1][3], 440.0f, "upper ADD should write w after lower read");
        });

        tc.Run("upper suppresses only the colliding lower VF write", [](TestCase &t)
        {
            Vu1Fixture fx;
            t.IsTrue(fx.initialize(), "VU1 fixture should initialize");

            const float loaded[4] = {90.0f, 91.0f, 92.0f, 93.0f};
            writeVuQword(fx.data, 5u, loaded);
            writeVuInstructionPair(
                fx.code,
                0u,
                makeVuLowerSpecial(0x34u, 1u, 1u, 0u, 0xFu),
                makeVuUpper(0x28u, 0x8u, 3u, 2u, 1u));

            VU1Interpreter vu1;
            vu1.state().vi[1] = 5;
            vu1.state().vf[1][0] = 1.0f;
            vu1.state().vf[1][1] = 2.0f;
            vu1.state().vf[1][2] = 3.0f;
            vu1.state().vf[1][3] = 4.0f;
            vu1.state().vf[2][0] = 10.0f;
            vu1.state().vf[3][0] = 100.0f;

            vu1.execute(fx.code, PS2_VU1_CODE_SIZE,
                        fx.data, PS2_VU1_DATA_SIZE, fx.gs, &fx.mem,
                        0u, 0u, 0u, 1u);

            t.Equals(vu1.state().vf[1][0], 1.0f,
                     "upper write should remain pending until the FMAC writeback cycle");
            t.Equals(vu1.state().vi[1], 6,
                     "LQI post-increment should commit after one cycle");
            vu1.resume(fx.code, PS2_VU1_CODE_SIZE,
                       fx.data, PS2_VU1_DATA_SIZE, fx.gs, &fx.mem,
                       0u, 0u, 3u);
            t.Equals(vu1.state().vf[1][0], 110.0f,
                     "upper x should be written");
            t.Equals(vu1.state().vf[1][1], 2.0f,
                     "discarded lower must not leak y into the upper result");
            t.Equals(vu1.state().vf[1][2], 3.0f,
                     "discarded lower must not leak z into the upper result");
            t.Equals(vu1.state().vf[1][3], 4.0f,
                      "discarded lower must not leak w into the upper result");
            t.Equals(vu1.state().vi[1], 6,
                     "LQI post-increment must survive suppression of its colliding VF write");
        });

        tc.Run("upper and lower both read the pre-pair VF state", [](TestCase &t)
        {
            Vu1Fixture fx;
            t.IsTrue(fx.initialize(), "VU1 fixture should initialize");

            writeVuInstructionPair(
                fx.code, 0u,
                makeVuLowerSpecial(0x30u, 1u, 2u, 0u, 0x8u),
                makeVuUpper(0x28u, 0x8u, 3u, 2u, 1u));

            VU1Interpreter vu1;
            vu1.state().vf[1][0] = 10.0f;
            vu1.state().vf[2][0] = 20.0f;
            vu1.state().vf[3][0] = 1.0f;
            vu1.execute(fx.code, PS2_VU1_CODE_SIZE,
                        fx.data, PS2_VU1_DATA_SIZE, fx.gs, &fx.mem,
                        0u, 0u, 0u, 1u);

            vu1.resume(fx.code, PS2_VU1_CODE_SIZE,
                       fx.data, PS2_VU1_DATA_SIZE, fx.gs, &fx.mem,
                       0u, 0u, 3u);
            t.Equals(vu1.state().vf[1][0], 21.0f,
                     "upper must read vf2 before lower MOVE overwrites it");
            t.Equals(vu1.state().vf[2][0], 10.0f,
                     "lower must read vf1 before upper ADD overwrites it");
        });

        tc.Run("FMAC dependency stalls only the lanes that are read", [](TestCase &t)
        {
            Vu1Fixture fx;
            t.IsTrue(fx.initialize(), "VU1 fixture should initialize");

            writeVuInstructionPair(
                fx.code, 0u, 0u,
                makeVuUpper(0x28u, 0x8u, 2u, 1u, 3u));
            writeVuInstructionPair(
                fx.code, 8u, 0u,
                makeVuUpper(0x28u, 0x8u, 2u, 3u, 4u));

            VU1Interpreter vu1;
            vu1.state().vf[1][0] = 1.0f;
            vu1.state().vf[2][0] = 2.0f;
            vu1.execute(fx.code, PS2_VU1_CODE_SIZE,
                        fx.data, PS2_VU1_DATA_SIZE, fx.gs, &fx.mem,
                        0u, 0u, 0u, 5u);

            t.Equals(vu1.state().vf[4][0], 0.0f,
                     "the dependent result should remain pending until its own writeback");
            vu1.resume(fx.code, PS2_VU1_CODE_SIZE,
                       fx.data, PS2_VU1_DATA_SIZE, fx.gs, &fx.mem,
                       0u, 0u, 3u);
            t.Equals(vu1.state().vf[4][0], 5.0f,
                     "dependent ADD should consume the completed x lane");
            t.Equals(vu1.state().cycles, static_cast<uint64_t>(8u),
                     "dependency stall and the dependent FMAC writeback must both consume cycles");
        });

        tc.Run("ACC forwarding feeds the next upper instruction without a dependency stall", [](TestCase &t)
        {
            Vu1Fixture fx;
            t.IsTrue(fx.initialize(), "VU1 fixture should initialize");

            writeVuInstructionPair(
                fx.code, 0u, 0u,
                makeVuUpperSpecial(0x28u, 0x8u, 2u, 1u)); // ADDA.x acc, vf1, vf2
            writeVuInstructionPair(
                fx.code, 8u, 0u,
                makeVuUpper(0x29u, 0x8u, 4u, 3u, 5u)); // MADD.x vf5, vf3, vf4

            VU1Interpreter vu1;
            vu1.state().vf[1][0] = 1.0f;
            vu1.state().vf[2][0] = 10.0f;
            vu1.state().vf[3][0] = 2.0f;
            vu1.state().vf[4][0] = 3.0f;
            vu1.state().acc[1] = 7.0f;
            vu1.state().mac = 0xFF00u;
            vu1.execute(fx.code, PS2_VU1_CODE_SIZE,
                        fx.data, PS2_VU1_DATA_SIZE, fx.gs, &fx.mem,
                        0u, 0u, 0u, 1u);

            t.Equals(vu1.state().acc[0], 11.0f,
                     "ADDA should forward ACC at the next cycle boundary");
            t.Equals(vu1.state().acc[1], 7.0f,
                     "ADDA should preserve accumulator lanes outside its destination mask");
            t.Equals(vu1.state().mac, 0xFF00u,
                     "ACC forwarding should preserve the FMAC flag latency");
            vu1.resume(fx.code, PS2_VU1_CODE_SIZE,
                       fx.data, PS2_VU1_DATA_SIZE, fx.gs, &fx.mem,
                       0u, 0u, 4u);
            t.Equals(vu1.state().vf[5][0], 17.0f,
                     "MADD should consume the forwarded ACC value without stalling");
            t.Equals(vu1.state().cycles, static_cast<uint64_t>(5u),
                     "ACC forwarding must not introduce a four-cycle dependency stall");
        });

        tc.Run("ILW result becomes visible after four cycles before IALU consumes it", [](TestCase &t)
        {
            Vu1Fixture fx;
            t.IsTrue(fx.initialize(), "VU1 fixture should initialize");

            const uint32_t source[4] = {0x1234u, 0u, 0u, 0u};
            std::memcpy(fx.data + 2u * 16u, source, sizeof(source));
            writeVuInstructionPair(
                fx.code, 0u, makeVuIlw(0x8u, 2u, 1u, 0), kVuUpperNop);
            writeVuInstructionPair(
                fx.code, 8u, makeVuIaddiu(3u, 2u, 1), kVuUpperNop);

            VU1Interpreter vu1;
            vu1.state().vi[1] = 2;
            vu1.execute(fx.code, PS2_VU1_CODE_SIZE,
                        fx.data, PS2_VU1_DATA_SIZE, fx.gs, &fx.mem,
                        0u, 0u, 0u, 5u);

            t.Equals(vu1.state().vi[2], 0x1234,
                     "ILW should commit the selected word after four cycles");
            t.Equals(vu1.state().vi[3], 0x1235,
                     "IADDIU should wait for and consume the ILW result");
            t.Equals(vu1.state().cycles, static_cast<uint64_t>(5u),
                     "ILW-to-IALU dependency should account for all stalled cycles");
        });

        tc.Run("DIV and SQRT update the Q register from selected vector components", [](TestCase &t)
        {
            Vu1Fixture fx;
            t.IsTrue(fx.initialize(), "VU1 fixture should initialize");

            writeVuInstructionPair(fx.code, 0u, makeVuDiv(1u, 2u, 1u, 2u), kVuUpperNop);              // Q = vf1.y / vf2.z
            writeVuInstructionPair(fx.code, 8u, makeVuLowerSpecial(0x3Bu, 0u), kVuUpperNop);          // WAITQ
            writeVuInstructionPair(fx.code, 16u, makeVuSqrt(3u, 3u), kVuUpperNop);                    // Q = sqrt(abs(vf3.w))
            writeVuInstructionPair(fx.code, 24u, makeVuLowerSpecial(0x3Bu, 0u), kVuUpperNop);         // WAITQ

            VU1Interpreter vu1;
            vu1.state().vf[1][1] = 18.0f;
            vu1.state().vf[2][2] = 3.0f;
            vu1.state().vf[3][3] = 25.0f;

            vu1.execute(fx.code, PS2_VU1_CODE_SIZE, fx.data, PS2_VU1_DATA_SIZE, fx.gs, &fx.mem, 0u, 0u, 0u, 8u);
            t.Equals(vu1.state().q, 6.0f, "WAITQ should expose DIV after its seven-cycle latency");
            t.Equals(vu1.state().cycles, static_cast<uint64_t>(8u),
                     "maxCycles should count FDIV stalls as elapsed VU cycles");

            vu1.resume(fx.code, PS2_VU1_CODE_SIZE, fx.data, PS2_VU1_DATA_SIZE, fx.gs, &fx.mem, 0u, 0u, 8u);
            t.Equals(vu1.state().q, 5.0f, "WAITQ should expose SQRT after its seven-cycle latency");
        });

        tc.Run("FDIV resource serializes back-to-back scalar operations", [](TestCase &t)
        {
            Vu1Fixture fx;
            t.IsTrue(fx.initialize(), "VU1 fixture should initialize");

            writeVuInstructionPair(
                fx.code, 0u,
                makeVuDiv(1u, 2u, 0u, 0u),
                kVuUpperNop); // Q = vf1.x / vf2.x
            writeVuInstructionPair(
                fx.code, 8u,
                makeVuSqrt(3u, 0u),
                kVuUpperNop); // Must wait for the shared FDIV unit.
            writeVuInstructionPair(
                fx.code, 16u,
                makeVuLowerSpecial(0x3Bu, 0u),
                kVuUpperNop); // WAITQ

            VU1Interpreter vu1;
            vu1.state().vf[1][0] = 18.0f;
            vu1.state().vf[2][0] = 3.0f;
            vu1.state().vf[3][0] = 25.0f;
            vu1.execute(fx.code, PS2_VU1_CODE_SIZE,
                        fx.data, PS2_VU1_DATA_SIZE, fx.gs, &fx.mem,
                        0u, 0u, 0u, 15u);

            t.Equals(vu1.state().q, 5.0f,
                     "the second FDIV operation should commit the final Q value");
            t.Equals(vu1.state().cycles, static_cast<uint64_t>(15u),
                     "back-to-back FDIV operations should include the resource stall");
        });

        tc.Run("FDIV commits current and sticky divide-invalid status", [](TestCase &t)
        {
            Vu1Fixture fx;
            t.IsTrue(fx.initialize(), "VU1 fixture should initialize");

            writeVuInstructionPair(
                fx.code, 0u, makeVuDiv(1u, 2u, 0u, 0u),
                kVuUpperNop);
            writeVuInstructionPair(
                fx.code, 8u, makeVuLowerSpecial(0x3Bu, 0u),
                kVuUpperNop);

            VU1Interpreter vu1;
            vu1.state().vf[1][0] = 0.0f;
            vu1.state().vf[2][0] = 0.0f;
            vu1.execute(fx.code, PS2_VU1_CODE_SIZE,
                        fx.data, PS2_VU1_DATA_SIZE, fx.gs, &fx.mem,
                        0u, 0u, 0u, 8u);
            t.Equals(vu1.state().status, 0x410u,
                     "zero divided by zero should set current and sticky I");

            vu1.reset();
            vu1.state().vf[1][0] = 1.0f;
            vu1.state().vf[2][0] = 0.0f;
            vu1.execute(fx.code, PS2_VU1_CODE_SIZE,
                        fx.data, PS2_VU1_DATA_SIZE, fx.gs, &fx.mem,
                        0u, 0u, 0u, 8u);
            t.Equals(vu1.state().status, 0x820u,
                     "a nonzero numerator divided by zero should set current and sticky D");
        });

        tc.Run("EFU WAITP and RNG execute with architectural latency and state", [](TestCase &t)
        {
            Vu1Fixture fx;
            t.IsTrue(fx.initialize(), "VU1 fixture should initialize");

            writeVuInstructionPair(
                fx.code, 0u,
                makeVuLowerSpecial(0x70u, 1u),
                kVuUpperNop); // ESADD P, vf1
            writeVuInstructionPair(
                fx.code, 8u,
                makeVuLowerSpecial(0x7Bu, 0u),
                kVuUpperNop); // WAITP
            writeVuInstructionPair(
                fx.code, 16u,
                makeVuLowerSpecial(0x42u, 2u, 0u, 0u, 0x8u),
                kVuUpperNop); // RINIT R, vf2.x
            writeVuInstructionPair(
                fx.code, 24u,
                makeVuLowerSpecial(0x40u, 0u, 3u, 0u, 0x8u),
                kVuUpperNop); // RNEXT.x vf3

            VU1Interpreter vu1;
            vu1.state().vf[1][0] = 1.0f;
            vu1.state().vf[1][1] = 2.0f;
            vu1.state().vf[1][2] = 3.0f;
            vu1.state().vf[2][0] = 1.5f;
            vu1.execute(fx.code, PS2_VU1_CODE_SIZE,
                        fx.data, PS2_VU1_DATA_SIZE, fx.gs, &fx.mem,
                        0u, 0u, 0u, 14u);

            t.Equals(vu1.state().p, 14.0f,
                     "WAITP should expose ESADD after eleven cycles");
            t.Equals(vu1.state().vf[3][0], 0.0f,
                     "RNEXT vector result should respect FMAC writeback latency");
            vu1.resume(fx.code, PS2_VU1_CODE_SIZE,
                       fx.data, PS2_VU1_DATA_SIZE, fx.gs, &fx.mem,
                       0u, 0u, 3u);
            t.IsTrue(vu1.state().vf[3][0] >= 1.0f &&
                         vu1.state().vf[3][0] < 2.0f &&
                         vu1.state().vf[3][0] != 1.5f,
                      "RNEXT should advance the 23-bit R LFSR and write a 1.x value");
        });

        tc.Run("EFU resource observes throughput separately from P visibility", [](TestCase &t)
        {
            Vu1Fixture fx;
            t.IsTrue(fx.initialize(), "VU1 fixture should initialize");

            writeVuInstructionPair(
                fx.code, 0u,
                makeVuLowerSpecial(0x70u, 1u),
                kVuUpperNop); // ESADD: result at cycle 11, resource free at 10.
            writeVuInstructionPair(
                fx.code, 8u,
                makeVuLowerSpecial(0x72u, 1u),
                kVuUpperNop); // ELENG: must issue at cycle 10.
            writeVuInstructionPair(
                fx.code, 16u,
                makeVuLowerSpecial(0x7Bu, 0u),
                kVuUpperNop); // WAITP waits for ELENG at cycle 28.

            VU1Interpreter vu1;
            vu1.state().vf[1][0] = 1.0f;
            vu1.state().vf[1][1] = 2.0f;
            vu1.state().vf[1][2] = 3.0f;
            vu1.execute(fx.code, PS2_VU1_CODE_SIZE,
                        fx.data, PS2_VU1_DATA_SIZE, fx.gs, &fx.mem,
                        0u, 0u, 0u, 29u);

            t.IsTrue(vu1.state().p > 3.7f && vu1.state().p < 3.8f,
                     "WAITP should expose the second EFU result");
            t.Equals(vu1.state().cycles, static_cast<uint64_t>(29u),
                     "EFU scheduling should use opcode throughput and result latency");
        });

        tc.Run("all EFU opcodes produce P at their architectural latency", [](TestCase &t)
        {
            Vu1Fixture fx;
            t.IsTrue(fx.initialize(), "VU1 fixture should initialize");

            struct EfuCase
            {
                uint8_t opcode;
                uint32_t latency;
            };
            constexpr EfuCase cases[] = {
                {0x70u, 11u}, {0x71u, 18u}, {0x72u, 18u}, {0x73u, 24u},
                {0x74u, 54u}, {0x75u, 54u}, {0x76u, 12u}, {0x77u, 18u},
                {0x78u, 12u}, {0x79u, 29u}, {0x7Au, 12u}, {0x7Cu, 54u},
                {0x7Du, 44u}};

            for (const EfuCase &efu : cases)
            {
                std::memset(fx.code, 0, PS2_VU1_CODE_SIZE);
                writeVuInstructionPair(
                    fx.code, 0u,
                    makeVuLowerSpecial(efu.opcode, 1u, 0u, 0u, 0u),
                    kVuUpperNop);
                writeVuInstructionPair(
                    fx.code, 8u,
                    makeVuLowerSpecial(0x7Bu, 0u),
                    kVuUpperNop);

                VU1Interpreter vu1;
                vu1.state().vf[1][0] = 0.25f;
                vu1.state().vf[1][1] = 0.5f;
                vu1.state().vf[1][2] = 0.75f;
                vu1.state().vf[1][3] = 1.0f;
                vu1.execute(fx.code, PS2_VU1_CODE_SIZE,
                            fx.data, PS2_VU1_DATA_SIZE, fx.gs, &fx.mem,
                            0u, 0u, 0u, efu.latency + 1u);

                t.Equals(vu1.state().cycles,
                         static_cast<uint64_t>(efu.latency + 1u),
                         "WAITP should count every EFU stall as an elapsed VU cycle");
                t.IsTrue(std::isfinite(vu1.state().p),
                         "architected EFU opcode should commit a finite P result");
            }
        });

        tc.Run("E and enabled D/T stop with their architectural delay rules", [](TestCase &t)
        {
            Vu1Fixture fx;
            t.IsTrue(fx.initialize(), "VU1 fixture should initialize");

            writeVuInstructionPair(
                fx.code, 0u, 0u,
                kVuUpperNop | 0x40000000u);
            writeVuInstructionPair(
                fx.code, 8u, makeVuIaddiu(1u, 0u, 7),
                kVuUpperNop);
            writeVuInstructionPair(
                fx.code, 16u, makeVuIaddiu(2u, 0u, 9),
                kVuUpperNop);

            VU1Interpreter vu1;
            vu1.execute(fx.code, PS2_VU1_CODE_SIZE,
                        fx.data, PS2_VU1_DATA_SIZE, fx.gs, &fx.mem,
                        0u, 0u, 0u, 32u);
            t.Equals(vu1.state().vi[1], 7,
                     "E should execute exactly one sequential delay slot");
            t.Equals(vu1.state().vi[2], 0,
                     "E should stop before the instruction after its delay slot");

            vu1.reset();
            writeTrackedVuInstructionPair(
                fx, 0u, makeVuIaddiu(1u, 0u, 3),
                kVuUpperNop | 0x08000000u);
            writeTrackedVuInstructionPair(
                fx, 8u, makeVuIaddiu(2u, 0u, 5),
                kVuUpperNop);
            vu1.execute(fx.code, PS2_VU1_CODE_SIZE,
                        fx.data, PS2_VU1_DATA_SIZE, fx.gs, &fx.mem,
                        0u, 0u, 0u, 2u);
            t.Equals(vu1.state().vi[2], 5,
                     "T must be ignored while TE is disabled");

            vu1.reset();
            vu1.state().tBitEnabled = true;
            vu1.execute(fx.code, PS2_VU1_CODE_SIZE,
                        fx.data, PS2_VU1_DATA_SIZE, fx.gs, &fx.mem,
                        0u, 0u, 0u, 32u);
            t.Equals(vu1.state().vi[1], 3,
                     "T instruction itself should complete");
            t.Equals(vu1.state().vi[2], 0,
                     "enabled T should stop without an ordinary delay slot");
            t.IsTrue(vu1.state().stoppedByT,
                     "the stop reason should identify T");

            vu1.reset();
            vu1.state().dBitEnabled = true;
            writeTrackedVuInstructionPair(
                fx, 0u, makeVuIaddiu(1u, 0u, 4),
                kVuUpperNop | 0x10000000u);
            writeTrackedVuInstructionPair(
                fx, 8u, makeVuIaddiu(2u, 0u, 6),
                kVuUpperNop);
            vu1.execute(fx.code, PS2_VU1_CODE_SIZE,
                        fx.data, PS2_VU1_DATA_SIZE, fx.gs, &fx.mem,
                        0u, 0u, 0u, 32u);
            t.Equals(vu1.state().vi[1], 4,
                     "D instruction itself should complete");
            t.Equals(vu1.state().vi[2], 0,
                     "enabled D should stop without an ordinary delay slot");
            t.IsTrue(vu1.state().stoppedByD,
                     "the stop reason should identify D");

            vu1.resume(fx.code, PS2_VU1_CODE_SIZE,
                       fx.data, PS2_VU1_DATA_SIZE, fx.gs, &fx.mem,
                       0u, 0u, 1u);
            t.Equals(vu1.state().vi[2], 6,
                     "MSCNT-style resume should continue at the stopped TPC");
            t.IsTrue(!vu1.state().stoppedByD && !vu1.state().stoppedByT,
                     "resuming should clear the previous D/T stop reason");

            vu1.reset();
            vu1.state().tBitEnabled = true;
            writeTrackedVuInstructionPair(
                fx, 0u, makeVuBranch(1),
                kVuUpperNop | 0x08000000u);
            writeTrackedVuInstructionPair(
                fx, 8u, makeVuIaddiu(2u, 0u, 11),
                kVuUpperNop);
            writeTrackedVuInstructionPair(
                fx, 16u, makeVuIaddiu(3u, 0u, 13),
                kVuUpperNop);
            vu1.execute(fx.code, PS2_VU1_CODE_SIZE,
                        fx.data, PS2_VU1_DATA_SIZE, fx.gs, &fx.mem,
                        0u, 0u, 0u, 32u);
            t.Equals(vu1.state().vi[2], 11,
                     "T on a branch should still execute its branch delay slot");
            t.Equals(vu1.state().vi[3], 0,
                     "T on a branch should stop before executing the branch target");
            t.Equals(vu1.state().pc, 16u,
                     "the stopped TPC should be the branch destination");
        });

        tc.Run("conditional branch sees the previous VI value for one instruction", [](TestCase &t)
        {
            Vu1Fixture fx;
            t.IsTrue(fx.initialize(), "VU1 fixture should initialize");

            writeVuInstructionPair(
                fx.code, 0u, makeVuIaddiu(1u, 0u, 1),
                kVuUpperNop);
            writeVuInstructionPair(
                fx.code, 8u, makeVuIbne(1u, 0u, 2),
                kVuUpperNop);
            writeVuInstructionPair(
                fx.code, 16u, makeVuIaddiu(2u, 0u, 2),
                kVuUpperNop);
            writeVuInstructionPair(
                fx.code, 24u, makeVuIaddiu(3u, 0u, 3),
                kVuUpperNop);
            writeVuInstructionPair(
                fx.code, 32u, makeVuIaddiu(4u, 0u, 4),
                kVuUpperNop);

            VU1Interpreter vu1;
            vu1.execute(fx.code, PS2_VU1_CODE_SIZE,
                        fx.data, PS2_VU1_DATA_SIZE, fx.gs, &fx.mem,
                        0u, 0u, 0u, 4u);

            t.Equals(vu1.state().vi[2], 2,
                     "the instruction after a conditional branch remains its delay slot");
            t.Equals(vu1.state().vi[3], 3,
                     "an immediately following branch should see the pre-write VI value");

            vu1.reset();
            writeTrackedVuInstructionPair(fx, 8u, 0u, kVuUpperNop);
            writeTrackedVuInstructionPair(
                fx, 16u, makeVuIbne(1u, 0u, 2),
                kVuUpperNop);
            writeTrackedVuInstructionPair(
                fx, 40u, makeVuIaddiu(5u, 0u, 5),
                kVuUpperNop);
            vu1.execute(fx.code, PS2_VU1_CODE_SIZE,
                        fx.data, PS2_VU1_DATA_SIZE, fx.gs, &fx.mem,
                        0u, 0u, 0u, 5u);
            t.Equals(vu1.state().vi[3], 3,
                     "taken branch should still execute its delay slot");
            t.Equals(vu1.state().vi[4], 0,
                     "after one intervening instruction the branch should observe and branch on the new VI value");
            t.Equals(vu1.state().vi[5], 5,
                     "taken branch should arrive at its target after the delay slot");

            vu1.reset();
            writeTrackedVuInstructionPair(
                fx, 0u, makeVuIaddiu(1u, 0u, 1),
                makeVuUpper(0x28u, 0x8u, 2u, 1u, 3u));
            writeTrackedVuInstructionPair(
                fx, 8u, makeVuIbne(1u, 0u, 2),
                makeVuUpper(0x28u, 0x8u, 0u, 3u, 4u));
            writeTrackedVuInstructionPair(
                fx, 16u, makeVuIaddiu(2u, 0u, 2),
                kVuUpperNop);
            writeTrackedVuInstructionPair(
                fx, 24u, makeVuIaddiu(3u, 0u, 3),
                kVuUpperNop);
            writeTrackedVuInstructionPair(
                fx, 32u, makeVuIaddiu(4u, 0u, 4),
                kVuUpperNop);
            vu1.execute(fx.code, PS2_VU1_CODE_SIZE,
                        fx.data, PS2_VU1_DATA_SIZE, fx.gs, &fx.mem,
                        0u, 0u, 0u, 7u);
            t.Equals(vu1.state().vi[2], 2,
                     "a stalled conditional branch should retain its delay slot");
            t.Equals(vu1.state().vi[3], 3,
                     "the VI bypass must survive VF hazard stalls before the next pair issues");
            t.Equals(vu1.state().vi[4], 0,
                     "elapsed stall cycles must not expire the one-instruction VI bypass");
        });

        tc.Run("flag checks are visible to an immediately following branch", [](TestCase &t)
        {
            Vu1Fixture fx;
            t.IsTrue(fx.initialize(), "VU1 fixture should initialize");

            writeVuInstructionPair(
                fx.code, 0u,
                makeVuFlagImmediate(0x16u, 1u, 0x001u),
                kVuUpperNop);
            writeVuInstructionPair(
                fx.code, 8u, makeVuIbne(1u, 0u, 2),
                kVuUpperNop);
            writeVuInstructionPair(
                fx.code, 16u, makeVuIaddiu(2u, 0u, 2),
                kVuUpperNop);
            writeVuInstructionPair(
                fx.code, 24u, makeVuIaddiu(3u, 0u, 3),
                kVuUpperNop);
            writeVuInstructionPair(
                fx.code, 32u, makeVuIaddiu(4u, 0u, 4),
                kVuUpperNop);

            VU1Interpreter vu1;
            vu1.state().status = 0x001u;
            vu1.execute(fx.code, PS2_VU1_CODE_SIZE,
                        fx.data, PS2_VU1_DATA_SIZE, fx.gs, &fx.mem,
                        0u, 0u, 0u, 4u);

            t.Equals(vu1.state().vi[1], 1,
                     "FSAND should publish its result after one cycle");
            t.Equals(vu1.state().vi[2], 2,
                     "the taken branch should still execute its delay slot");
            t.Equals(vu1.state().vi[3], 0,
                     "the immediately following branch must consume the flag-check result");
            t.Equals(vu1.state().vi[4], 4,
                     "the flag-driven branch should arrive at its target");
        });

        tc.Run("JR observes an immediately preceding IADDIU VI write", [](TestCase &t)
        {
            Vu1Fixture fx;
            t.IsTrue(fx.initialize(), "VU1 fixture should initialize");

            writeVuInstructionPair(
                fx.code, 0u, makeVuIaddiu(1u, 0u, 4),
                kVuUpperNop);
            writeVuInstructionPair(
                fx.code, 8u, makeVuJr(1u),
                kVuUpperNop);
            writeVuInstructionPair(
                fx.code, 16u, makeVuIaddiu(2u, 0u, 2),
                kVuUpperNop);
            writeVuInstructionPair(
                fx.code, 24u, makeVuIaddiu(3u, 0u, 3),
                kVuUpperNop);
            writeVuInstructionPair(
                fx.code, 32u, makeVuIaddiu(4u, 0u, 4),
                kVuUpperNop);

            VU1Interpreter vu1;
            vu1.state().vi[1] = 3;
            vu1.execute(fx.code, PS2_VU1_CODE_SIZE,
                        fx.data, PS2_VU1_DATA_SIZE, fx.gs, &fx.mem,
                        0u, 0u, 0u, 4u);

            t.Equals(vu1.state().vi[1], 4,
                     "the preceding IALU write should commit");
            t.Equals(vu1.state().vi[2], 2,
                     "JR should execute exactly one delay-slot pair");
            t.Equals(vu1.state().vi[3], 0,
                     "JR should skip the stale target after its delay slot");
            t.Equals(vu1.state().vi[4], 4,
                     "JR immediately after IADDIU should jump to the newly written VI target");
        });

        tc.Run("MPG upload invalidates cached VU1 decode before MSCAL", [](TestCase &t)
        {
            Vu1Fixture fx;
            t.IsTrue(fx.initialize(), "VU1 fixture should initialize");

            VU1Interpreter vu1;
            fx.mem.setVu1MscalCallback([&](uint32_t startPC, uint32_t top, uint32_t itop)
            {
                vu1.execute(fx.code,
                            PS2_VU1_CODE_SIZE,
                            fx.data,
                            PS2_VU1_DATA_SIZE,
                            fx.gs,
                            &fx.mem,
                            startPC,
                            top,
                            itop,
                            1u);
            });

            uploadVu1Mpg(fx.mem, 0u, makeVuIaddiu(1u, 0u, 1), kVuUpperNop);
            const uint32_t firstMscal = makeVifCmd(0x14u, 0u, 0u);
            fx.mem.processVIF1Data(reinterpret_cast<const uint8_t *>(&firstMscal), sizeof(firstMscal));
            t.Equals(vu1.state().vi[1], 1, "first MSCAL should execute the first uploaded program");

            uploadVu1Mpg(fx.mem, 0u, makeVuIaddiu(1u, 0u, 2), kVuUpperNop);
            const uint32_t secondMscal = makeVifCmd(0x14u, 0u, 0u);
            fx.mem.processVIF1Data(reinterpret_cast<const uint8_t *>(&secondMscal), sizeof(secondMscal));
            t.Equals(vu1.state().vi[1], 2, "second MSCAL should see the MPG-updated instruction");
        });

        tc.Run("direct VU1 code writes invalidate cached decode", [](TestCase &t)
        {
            Vu1Fixture fx;
            t.IsTrue(fx.initialize(), "VU1 fixture should initialize");

            VU1Interpreter vu1;
            fx.mem.write64(PS2_VU1_CODE_BASE, packVuInstructionPair(makeVuIaddiu(1u, 0u, 1), kVuUpperNop));
            vu1.execute(fx.code, PS2_VU1_CODE_SIZE, fx.data, PS2_VU1_DATA_SIZE, fx.gs, &fx.mem, 0u, 0u, 0u, 1u);
            t.Equals(vu1.state().vi[1], 1, "first execution should use the original direct write");

            fx.mem.write64(PS2_VU1_CODE_BASE, packVuInstructionPair(makeVuIaddiu(1u, 0u, 2), kVuUpperNop));
            vu1.execute(fx.code, PS2_VU1_CODE_SIZE, fx.data, PS2_VU1_DATA_SIZE, fx.gs, &fx.mem, 0u, 0u, 0u, 1u);
            t.Equals(vu1.state().vi[1], 2, "second execution should rebuild decode after the direct write");
        });

        tc.Run("XGKICK sends a VU memory GIF packet through PATH1", [](TestCase &t)
        {
            PS2Memory mem;
            t.IsTrue(mem.initialize(), "PS2Memory initialize should succeed");

            std::vector<std::vector<uint8_t>> captured;
            mem.setGifPacketCallback([&](const uint8_t *data, uint32_t sizeBytes)
            {
                captured.emplace_back(data, data + sizeBytes);
            });

            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), nullptr);

            uint8_t *vuCode = mem.getVU1Code();
            uint8_t *vuData = mem.getVU1Data();
            std::memset(vuCode, 0, PS2_VU1_CODE_SIZE);
            std::memset(vuData, 0, PS2_VU1_DATA_SIZE);

            constexpr uint32_t kLastQw = (PS2_VU1_DATA_SIZE / 16u) - 1u;
            const uint32_t tagOffset = kLastQw * 16u;

            const uint64_t imageTag = makeGifTag(1u, GIF_FMT_IMAGE, 0u, true);
            std::memcpy(vuData + tagOffset, &imageTag, sizeof(imageTag));

            for (uint32_t i = 0; i < 16u; ++i)
            {
                vuData[i] = static_cast<uint8_t>(0xC0u + i);
            }

            const uint32_t lower = makeVuLowerSpecial(0x6Cu, 1u);
            std::memcpy(vuCode + 0u, &lower, sizeof(lower));
            const uint32_t upper = 0u;
            std::memcpy(vuCode + 4u, &upper, sizeof(upper));

            VU1Interpreter vu1;
            vu1.state().vi[1] = static_cast<int32_t>(kLastQw);
            vu1.execute(vuCode,
                        PS2_VU1_CODE_SIZE,
                        vuData,
                        PS2_VU1_DATA_SIZE,
                        gs,
                        &mem,
                        0u,
                        0u,
                        0u,
                        3u);

            t.Equals(captured.size(), static_cast<size_t>(1u), "XGKICK should emit one wrapped GIF packet");
            if (!captured.empty())
            {
                t.Equals(captured[0].size(), static_cast<size_t>(32u), "wrapped packet should include tag plus one qword payload");
                bool payloadOk = true;
                for (uint32_t i = 0; i < 16u; ++i)
                {
                    if (captured[0].size() < 32u || captured[0][16u + i] != static_cast<uint8_t>(0xC0u + i))
                    {
                        payloadOk = false;
                        break;
                    }
                }
                t.IsTrue(payloadOk, "wrapped payload should be copied from start of VU1 memory");
            }
        });

        tc.Run("XGKICK observes stores committed before a future PATH1 qword", [](TestCase &t)
        {
            PS2Memory mem;
            t.IsTrue(mem.initialize(), "PS2Memory initialize should succeed");

            std::vector<std::vector<uint8_t>> captured;
            mem.setGifPacketCallback([&](const uint8_t *packet, uint32_t sizeBytes)
            {
                captured.emplace_back(packet, packet + sizeBytes);
            });

            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), nullptr);

            uint8_t *code = mem.getVU1Code();
            uint8_t *data = mem.getVU1Data();
            std::memset(code, 0, PS2_VU1_CODE_SIZE);
            std::memset(data, 0xFF, PS2_VU1_DATA_SIZE);

            const uint64_t imageTag = makeGifTag(1u, GIF_FMT_IMAGE, 0u, true);
            std::memset(data, 0, 16u);
            std::memcpy(data, &imageTag, sizeof(imageTag));
            writeVuInstructionPair(
                code, 0u,
                makeVuLowerSpecial(0x6Cu, 1u),
                kVuUpperNop);
            writeVuInstructionPair(
                code, 8u,
                makeVuSq(0xFu, 4u, 2u, 0),
                kVuUpperNop);
            writeVuInstructionPair(code, 16u, 0u, kVuUpperNop);

            VU1Interpreter vu1;
            vu1.state().vi[1] = 0;
            vu1.state().vi[2] = 1;
            const float replacement[4] = {0.0f, 0.0f, 0.0f, 1.0f};
            std::memcpy(vu1.state().vf[4], replacement, sizeof(replacement));
            vu1.execute(code, PS2_VU1_CODE_SIZE,
                        data, PS2_VU1_DATA_SIZE, gs, &mem,
                        0u, 0u, 0u, 3u);

            t.Equals(captured.size(), static_cast<size_t>(1u),
                     "PATH1 should finish after consuming the updated payload");
            if (!captured.empty())
            {
                t.IsTrue(captured[0].size() >= 32u &&
                             std::memcmp(captured[0].data() + 16u,
                                         replacement,
                                         sizeof(replacement)) == 0,
                         "XGKICK must read each qword in its transfer cycle");
            }
        });

        tc.Run("a second XGKICK stalls until the active PATH1 transfer completes", [](TestCase &t)
        {
            PS2Memory mem;
            t.IsTrue(mem.initialize(), "PS2Memory initialize should succeed");

            std::vector<std::vector<uint8_t>> captured;
            mem.setGifPacketCallback([&](const uint8_t *packet, uint32_t sizeBytes)
            {
                captured.emplace_back(packet, packet + sizeBytes);
            });

            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), nullptr);
            uint8_t *code = mem.getVU1Code();
            uint8_t *data = mem.getVU1Data();
            std::memset(code, 0, PS2_VU1_CODE_SIZE);
            std::memset(data, 0, PS2_VU1_DATA_SIZE);

            const uint64_t imageTag = makeGifTag(1u, GIF_FMT_IMAGE, 0u, true);
            std::memcpy(data + 0u, &imageTag, sizeof(imageTag));
            std::memcpy(data + 32u, &imageTag, sizeof(imageTag));
            std::memset(data + 16u, 0x11, 16u);
            std::memset(data + 48u, 0x22, 16u);
            writeVuInstructionPair(
                code, 0u,
                makeVuLowerSpecial(0x6Cu, 1u),
                kVuUpperNop);
            writeVuInstructionPair(
                code, 8u,
                makeVuLowerSpecial(0x6Cu, 2u),
                kVuUpperNop);
            writeVuInstructionPair(code, 16u, 0u, kVuUpperNop);
            writeVuInstructionPair(code, 24u, 0u, kVuUpperNop);

            VU1Interpreter vu1;
            vu1.state().vi[1] = 0;
            vu1.state().vi[2] = 2;
            vu1.execute(code, PS2_VU1_CODE_SIZE,
                        data, PS2_VU1_DATA_SIZE, gs, &mem,
                        0u, 0u, 0u, 6u);

            t.Equals(captured.size(), static_cast<size_t>(2u),
                     "both PATH1 transfers should complete in issue order");
            if (captured.size() == 2u)
            {
                t.IsTrue(captured[0].size() >= 32u && captured[0][16u] == 0x11u,
                         "the first XGKICK payload should be delivered first");
                t.IsTrue(captured[1].size() >= 32u && captured[1][16u] == 0x22u,
                         "the stalled XGKICK should retain its own source address");
            }
            t.Equals(vu1.state().cycles, static_cast<uint64_t>(6u),
                     "XGKICK resource stalls should consume VU cycles");
        });

        tc.Run("synthetic Code Veronica text packet preserves black-frame PATH1 data", [](TestCase &t)
        {
            PS2Memory mem;
            t.IsTrue(mem.initialize(), "PS2Memory initialize should succeed");

            std::vector<std::vector<uint8_t>> captured;
            mem.setGifPacketCallback([&](const uint8_t *data, uint32_t sizeBytes)
            {
                captured.emplace_back(data, data + sizeBytes);
            });

            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), nullptr);

            uint8_t *code = mem.getVU1Code();
            uint8_t *data = mem.getVU1Data();
            std::memset(code, 0, PS2_VU1_CODE_SIZE);
            std::memset(data, 0, PS2_VU1_DATA_SIZE);

            const uint64_t imageTag = makeGifTag(1u, GIF_FMT_IMAGE, 0u, true);
            std::memcpy(data, &imageTag, sizeof(imageTag));
            writeVuInstructionPair(
                code, 0u, 0u,
                makeVuUpper(0x28u, 0xFu, 3u, 2u, 4u));
            writeVuInstructionPair(
                code, 8u,
                makeVuSq(0xFu, 4u, 2u, 0),
                kVuUpperNop);
            writeVuInstructionPair(
                code, 16u,
                makeVuLowerSpecial(0x6Cu, 1u),
                kVuUpperNop);

            VU1Interpreter vu1;
            vu1.state().vi[1] = 0;
            vu1.state().vi[2] = 1;
            const float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const float b[4] = {0.0f, 0.0f, 0.0f, 1.0f};
            std::memcpy(vu1.state().vf[2], a, sizeof(a));
            std::memcpy(vu1.state().vf[3], b, sizeof(b));

            vu1.execute(code, PS2_VU1_CODE_SIZE,
                        data, PS2_VU1_DATA_SIZE, gs, &mem,
                        0u, 0u, 0u, 10u);

            t.Equals(captured.size(), static_cast<size_t>(1u),
                     "the synthetic scene should emit exactly one PATH1 packet");
            if (!captured.empty())
            {
                const float expected[4] = {0.0f, 0.0f, 0.0f, 1.0f};
                t.Equals(captured[0].size(), static_cast<size_t>(32u),
                         "text regression packet should contain one image qword");
                t.IsTrue(captured[0].size() >= 32u &&
                             std::memcmp(captured[0].data() + 16u,
                                         expected,
                                         sizeof(expected)) == 0,
                         "PATH1 must observe the post-FMAC store, not stale blue/magenta data");
            }
        });

        tc.Run("MSCAL can start a VU1 XGKICK program and update GS VRAM", [](TestCase &t)
        {
            PS2Memory mem;
            t.IsTrue(mem.initialize(), "PS2Memory initialize should succeed");

            GS gs;
            gs.init(mem.getGSVRAM(), static_cast<uint32_t>(PS2_GS_VRAM_SIZE), &mem.gs());
            GifArbiter arbiter([&](const uint8_t *data, uint32_t sizeBytes)
            {
                gs.processGIFPacket(data, sizeBytes);
            });
            mem.setGifArbiter(&arbiter);

            const uint64_t bitblt =
                (static_cast<uint64_t>(0u) << 0) |
                (static_cast<uint64_t>(1u) << 16) |
                (static_cast<uint64_t>(0u) << 24) |
                (static_cast<uint64_t>(0u) << 32) |
                (static_cast<uint64_t>(1u) << 48) |
                (static_cast<uint64_t>(0u) << 56);
            gs.writeRegister(GS_REG_BITBLTBUF, bitblt);
            gs.writeRegister(GS_REG_TRXPOS, 0ull);
            gs.writeRegister(GS_REG_TRXREG, (4ull << 0) | (1ull << 32));
            gs.writeRegister(GS_REG_TRXDIR, 0ull);

            uint8_t *vuCode = mem.getVU1Code();
            uint8_t *vuData = mem.getVU1Data();
            std::memset(vuCode, 0, PS2_VU1_CODE_SIZE);
            std::memset(vuData, 0, PS2_VU1_DATA_SIZE);

            const uint32_t lower = makeVuLowerSpecial(0x6Cu, 0u);
            std::memcpy(vuCode + 0u, &lower, sizeof(lower));
            const uint32_t upper = 0u;
            std::memcpy(vuCode + 4u, &upper, sizeof(upper));

            const uint64_t gifTag = makeGifTag(1u, GIF_FMT_IMAGE, 0u, true);
            std::memcpy(vuData + 0u, &gifTag, sizeof(gifTag));
            const uint64_t tagHi = 0u;
            std::memcpy(vuData + 8u, &tagHi, sizeof(tagHi));
            for (uint32_t i = 0; i < 16u; ++i)
            {
                vuData[16u + i] = static_cast<uint8_t>(0x90u + i);
            }

            VU1Interpreter vu1;
            mem.setVu1MscalCallback([&](uint32_t startPC, uint32_t top, uint32_t itop)
            {
                vu1.execute(vuCode,
                            PS2_VU1_CODE_SIZE,
                            vuData,
                            PS2_VU1_DATA_SIZE,
                            gs,
                            &mem,
                            startPC,
                            top,
                            itop,
                            3u);
            });

            const uint32_t mscalCmd = makeVifCmd(0x14u, 0u, 0u);
            mem.processVIF1Data(reinterpret_cast<const uint8_t *>(&mscalCmd), sizeof(mscalCmd));

            const uint8_t *vramOut = mem.getGSVRAM();
            bool imageOk = true;
            for (uint32_t x = 0; x < 4u && imageOk; ++x)
            {
                const uint32_t off = GSPSMCT32::addrPSMCT32(0u, 1u, x, 0u);
                for (uint32_t c = 0; c < 4u; ++c)
                {
                    if (vramOut[off + c] != static_cast<uint8_t>(0x90u + x * 4u + c))
                    {
                        imageOk = false;
                        break;
                    }
                }
            }
            t.IsTrue(imageOk, "MSCAL-triggered XGKICK should route PATH1 packet into GS VRAM");
        });

        tc.Run("standalone VU1 code honors the nullable PS2Memory API", [](TestCase &t)
        {
            std::vector<uint8_t> code(8u, 0u);
            std::vector<uint8_t> data(16u, 0u);
            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), nullptr);

            VU1Interpreter vu1;
            vu1.execute(code.data(), static_cast<uint32_t>(code.size()),
                        data.data(), static_cast<uint32_t>(data.size()),
                        gs, nullptr, 0u, 0u, 0u, 1u);

            t.Equals(vu1.state().pc, 0u,
                     "external code should execute and wrap without dereferencing a null memory tracker");
        });

        tc.Run("VU1 status-immediate ops decode IMM12 and their target VI", [](TestCase &t)
        {
            Vu1Fixture fx;
            t.IsTrue(fx.initialize(), "VU1 fixture should initialize");

            writeVuInstructionPair(fx.code, 0u,
                                   makeVuFlagImmediate(0x14u, 5u, 0x812u),
                                   kVuUpperNop);
            writeVuInstructionPair(fx.code, 8u,
                                   makeVuFlagImmediate(0x16u, 6u, 0x810u),
                                   kVuUpperNop);
            writeVuInstructionPair(fx.code, 16u,
                                   makeVuFlagImmediate(0x17u, 7u, 0x040u),
                                   kVuUpperNop);

            VU1Interpreter vu1;
            vu1.state().status = 0x812u;
            vu1.execute(fx.code, PS2_VU1_CODE_SIZE,
                        fx.data, PS2_VU1_DATA_SIZE, fx.gs, &fx.mem,
                        0u, 0u, 0u, 3u);

            t.Equals(vu1.state().vi[5], 1,
                     "FSEQ should compare all 12 immediate bits and write IT");
            t.Equals(vu1.state().vi[6], 0x810,
                     "FSAND should return the masked 12-bit status in IT");
            t.Equals(vu1.state().vi[7], 0x852,
                     "FSOR should return the 12-bit OR value rather than a boolean");
            t.Equals(vu1.state().vi[1], 0,
                     "status-immediate ops should not hardcode VI1");
        });

        tc.Run("VU1 FSSET enters the four-cycle flag pipeline", [](TestCase &t)
        {
            Vu1Fixture fx;
            t.IsTrue(fx.initialize(), "VU1 fixture should initialize");

            writeVuInstructionPair(fx.code, 0u,
                                   makeVuFlagImmediate(0x15u, 0u, 0xA80u),
                                   kVuUpperNop);

            VU1Interpreter vu1;
            vu1.state().status = 0x015u;
            vu1.execute(fx.code, PS2_VU1_CODE_SIZE,
                        fx.data, PS2_VU1_DATA_SIZE, fx.gs, &fx.mem,
                        0u, 0u, 0u, 3u);
            t.Equals(vu1.state().status, 0x015u,
                     "FSSET should not be visible before four cycles elapse");

            vu1.resume(fx.code, PS2_VU1_CODE_SIZE,
                       fx.data, PS2_VU1_DATA_SIZE, fx.gs, &fx.mem,
                       0u, 0u, 1u);
            t.Equals(vu1.state().status, 0xA95u,
                     "FSSET should replace sticky bits while preserving current and D/I bits");
        });

        tc.Run("VU1 has one flag pipeline and FSSET wins a same-pair conflict", [](TestCase &t)
        {
            Vu1Fixture fx;
            t.IsTrue(fx.initialize(), "VU1 fixture should initialize");

            writeVuInstructionPair(fx.code, 0u,
                                   makeVuFlagImmediate(0x15u, 0u, 0xA80u),
                                   makeVuUpper(0x28u, 0xAu, 2u, 1u, 3u));
            for (uint32_t pc = 8u; pc <= 32u; pc += 8u)
                writeVuInstructionPair(fx.code, pc, 0u, kVuUpperNop);

            VU1Interpreter vu1;
            vu1.state().vf[1][0] = 1.0f;
            vu1.state().vf[1][2] = -3.0f;
            vu1.state().vf[2][0] = -1.0f;
            vu1.state().vf[2][2] = 1.0f;

            vu1.execute(fx.code, PS2_VU1_CODE_SIZE,
                        fx.data, PS2_VU1_DATA_SIZE, fx.gs, &fx.mem,
                        0u, 0u, 0u, 5u);

            t.Equals(vu1.state().mac, 0x28u,
                     "same-pair FSSET should suppress only STATUS, not the upper MAC result");
            t.Equals(vu1.state().status, 0xA80u,
                     "the single runtime pipeline should commit FSSET sticky bits");
        });

        tc.Run("VU1 FMAC flags respect destination lanes and become visible after four cycles", [](TestCase &t)
        {
            Vu1Fixture fx;
            t.IsTrue(fx.initialize(), "VU1 fixture should initialize");

            writeVuInstructionPair(fx.code, 0u, 0u,
                                   makeVuUpper(0x28u, 0xAu, 2u, 1u, 3u));
            writeVuInstructionPair(fx.code, 8u,
                                   makeVuFlagRegister(0x18u, 6u, 7u),
                                   kVuUpperNop);
            writeVuInstructionPair(fx.code, 16u,
                                   0u,
                                   kVuUpperNop);
            writeVuInstructionPair(fx.code, 24u,
                                   0u,
                                   kVuUpperNop);
            writeVuInstructionPair(fx.code, 32u,
                                   makeVuFlagRegister(0x1Au, 4u, 5u),
                                   kVuUpperNop);

            VU1Interpreter vu1;
            vu1.state().vf[1][0] = 1.0f;
            vu1.state().vf[1][2] = -3.0f;
            vu1.state().vf[2][0] = -1.0f;
            vu1.state().vf[2][2] = 1.0f;
            vu1.state().vi[5] = 0xFFFF;
            vu1.state().vi[7] = 0;

            vu1.execute(fx.code, PS2_VU1_CODE_SIZE,
                        fx.data, PS2_VU1_DATA_SIZE, fx.gs, &fx.mem,
                        0u, 0u, 0u, 3u);

            t.Equals(vu1.state().mac, 0u,
                     "FMAC flags should remain hidden before four cycles elapse");
            t.Equals(vu1.state().vi[6], 1,
                     "FMEQ before the commit cycle should observe the old MAC flags");

            vu1.resume(fx.code, PS2_VU1_CODE_SIZE,
                       fx.data, PS2_VU1_DATA_SIZE, fx.gs, &fx.mem,
                       0u, 0u, 2u);

            t.Equals(vu1.state().mac, 0x28u,
                     "ADD.xz should report zero on x and sign on z only");
            t.Equals(vu1.state().status, 0xC3u,
                     "FMAC commit should update current Z/S and accumulate their sticky bits");
            t.Equals(vu1.state().vi[4], 0x28,
                      "FMAND on the commit cycle should observe the new MAC flags");
        });

        tc.Run("VU1 CLIP and FCGET share the four-cycle flag timeline", [](TestCase &t)
        {
            Vu1Fixture fx;
            t.IsTrue(fx.initialize(), "VU1 fixture should initialize");

            writeVuInstructionPair(
                fx.code, 0u, 0u,
                makeVuUpperSpecial(0x1Fu, 0u, 2u, 1u));
            writeVuInstructionPair(
                fx.code, 8u,
                makeVuFlagRegister(0x1Cu, 3u, 0u),
                kVuUpperNop);
            writeVuInstructionPair(fx.code, 16u, 0u, kVuUpperNop);
            writeVuInstructionPair(fx.code, 24u, 0u, kVuUpperNop);
            writeVuInstructionPair(
                fx.code, 32u,
                makeVuFlagRegister(0x1Cu, 4u, 0u),
                kVuUpperNop);

            VU1Interpreter vu1;
            vu1.state().vf[1][0] = 2.0f;
            vu1.state().vf[2][3] = 1.0f;
            vu1.execute(fx.code, PS2_VU1_CODE_SIZE,
                        fx.data, PS2_VU1_DATA_SIZE, fx.gs, &fx.mem,
                        0u, 0u, 0u, 5u);

            t.Equals(vu1.state().vi[3], 0,
                     "FCGET before cycle four should observe the previous CLIP value");
            t.Equals(vu1.state().vi[4], 1,
                     "FCGET on cycle four should observe the committed +X CLIP bit");
            t.Equals(vu1.state().clip, 1u,
                     "CLIP should shift and commit the six new comparison bits");
        });

        tc.Run("VU1 FMAC normalizes overflow and underflow before writing results", [](TestCase &t)
        {
            Vu1Fixture fx;
            t.IsTrue(fx.initialize(), "VU1 fixture should initialize");

            writeVuInstructionPair(fx.code, 0u, 0u,
                                   makeVuUpper(0x2Au, 0xFu, 2u, 1u, 3u));

            VU1Interpreter vu1;
            vu1.state().vf[1][0] = std::numeric_limits<float>::max();
            vu1.state().vf[1][1] = std::numeric_limits<float>::min();
            vu1.state().vf[1][2] = -2.0f;
            vu1.state().vf[1][3] = 0.0f;
            vu1.state().vf[2][0] = 2.0f;
            vu1.state().vf[2][1] = 0.5f;
            vu1.state().vf[2][2] = 1.0f;
            vu1.state().vf[2][3] = 1.0f;

            vu1.execute(fx.code, PS2_VU1_CODE_SIZE,
                        fx.data, PS2_VU1_DATA_SIZE, fx.gs, &fx.mem,
                        0u, 0u, 0u, 5u);

            t.Equals(vu1.state().mac, 0x8425u,
                     "MUL should report x overflow, y underflow+zero, z sign and w zero");
            t.Equals(vu1.state().status, 0x3CFu,
                     "current and sticky status should summarize Z/S/U/O");
            t.Equals(vu1.state().vf[3][0], std::numeric_limits<float>::max(),
                     "overflow should clamp to the largest finite VU value");
            t.Equals(vu1.state().vf[3][1], 0.0f,
                     "underflow should flush to signed zero before writeback");
        });

        tc.Run("FMAC product contributes Z/S/U/O sticky flags", [](TestCase &t)
        {
            Vu1Fixture fx;
            t.IsTrue(fx.initialize(), "VU1 fixture should initialize");

            writeVuInstructionPair(
                fx.code, 0u, 0u,
                makeVuUpper(0x29u, 0x8u, 2u, 1u, 3u)); // MADD.x

            VU1Interpreter vu1;
            vu1.state().acc[0] = 1.0f;
            vu1.state().vf[1][0] = std::numeric_limits<float>::min();
            vu1.state().vf[2][0] = 0.5f;
            vu1.execute(fx.code, PS2_VU1_CODE_SIZE,
                        fx.data, PS2_VU1_DATA_SIZE, fx.gs, &fx.mem,
                        0u, 0u, 0u, 5u);

            t.Equals(vu1.state().vf[3][0], 1.0f,
                     "the accumulated FMAC result should remain normal");
            t.Equals(vu1.state().mac, 0u,
                     "MAC flags should describe the final accumulated value");
            t.Equals(vu1.state().status, 0x140u,
                     "the underflowing product should set sticky Z and U");
        });

        tc.Run("broadcast MUL and MADD match vector results, masks and flags", [](TestCase &t)
        {
            Vu1Fixture fx;
            t.IsTrue(fx.initialize(), "VU1 fixture should initialize");

            constexpr uint8_t mask = 0xEu;
            struct Operands
            {
                float multiplier;
                float source[3];
                float accumulator[3];
            };
            constexpr float minimum = std::numeric_limits<float>::min();
            constexpr float maximum = std::numeric_limits<float>::max();
            const Operands inputs[] = {
                {-0.5f, {minimum, 2.0f, maximum}, {1.0f, 1.0f, -maximum}},
                {-2.0f, {minimum, 2.0f, maximum}, {1.0f, 4.0f, -maximum}},
                {-0.75f, {4.0f, -2.0f, 8.0f}, {2.0f, 0.75f, -0.5f}},
                {std::nextafter(1.0f, 0.0f), {std::nextafter(2.0f * minimum, maximum), 1.0f, -0.0f},
                 {-2.0f * minimum, -1.0f, -0.0f}},
            };
            for (bool writeAcc : {false, true})
            {
                for (bool add : {false, true})
                {
                    const uint8_t broadcastFunction = add ? 0x0Au : 0x1Au;
                    const uint8_t vectorFunction = add ? 0x29u : 0x2Au;
                    const uint32_t broadcastOp = writeAcc ? makeVuUpperSpecial(broadcastFunction, mask, 2u, 1u)
                                                          : makeVuUpper(broadcastFunction, mask, 2u, 1u, 3u);
                    const uint32_t vectorOp = writeAcc ? makeVuUpperSpecial(vectorFunction, mask, 2u, 1u)
                                                       : makeVuUpper(vectorFunction, mask, 2u, 1u, 3u);
                    for (const auto &input : inputs)
                    {
                        const auto run = [&](VU1Interpreter &vu, uint32_t op)
                        {
                            auto &state = vu.state();
                            std::memcpy(state.vf[1], input.source, sizeof(input.source));
                            std::memcpy(state.acc, input.accumulator, sizeof(input.accumulator));
                            for (float &lane : state.vf[2])
                                lane = input.multiplier;
                            state.vf[1][3] = -2.0f;
                            state.acc[3] = 8.0f;
                            state.vf[3][3] = 9.0f;
                            writeVuInstructionPair(fx.code, 0u, 0u, op);
                            for (uint32_t pc = 8u; pc < 40u; pc += 8u)
                                writeVuInstructionPair(fx.code, pc, 0u, kVuUpperNop);
                            vu.execute(fx.code, PS2_VU1_CODE_SIZE, fx.data, PS2_VU1_DATA_SIZE, fx.gs,
                                       nullptr, 0u, 0u, 0u, 5u);
                        };
                        VU1Interpreter broadcast, vector;
                        run(broadcast, broadcastOp);
                        run(vector, vectorOp);
                        const auto &actual = broadcast.state();
                        const auto &expected = vector.state();
                        t.Equals(std::memcmp(actual.vf[3], expected.vf[3], sizeof(actual.vf[3])), 0,
                                 "destination bits must match the generic vector operation");
                        t.Equals(std::memcmp(actual.acc, expected.acc, sizeof(actual.acc)), 0,
                                 "accumulator bits must match the generic vector operation");
                        t.Equals(actual.mac, expected.mac, "current flags must match");
                        t.Equals(actual.status, expected.status, "current and product sticky flags must match");
                    }
                }
            }
        });

        tc.Run("VU1 fast direct path matches cycle-accurate interpreter on eligible XGKICK loop", [](TestCase &t)
        {
            auto runProgram = [&](uint32_t maxCycles, VU1Interpreter &vuOut, std::vector<uint8_t> &vuDataOut,
                                  std::vector<std::vector<uint8_t>> &packetsOut)
            {
                Vu1Fixture fx;
                t.IsTrue(fx.initialize(), "VU1 fixture should initialize");
                fx.mem.setGifPacketCallback([&](const uint8_t *data, uint32_t sizeBytes)
                {
                    packetsOut.emplace_back(data, data + sizeBytes);
                });

                // Prepare VU1 data: qw0=GIFtag (NLOOP=2, PACKED, NREG=1, EOP=1), qw1=header (count=2),
                // qw2..qw5 = 4x4 matrix, qw6..qw7 = 2 input vertices, qw10..qw11 = output buffer.
                const uint64_t gifTag = makeGifTag(2u, GIF_FMT_PACKED, 1u, true);
                std::memcpy(fx.data + 0u, &gifTag, sizeof(gifTag));
                const uint32_t header[4] = {2u, 10u, 0u, 0u};
                std::memcpy(fx.data + 16u, header, sizeof(header));
                const float mat[4][4] = {
                    {1.25f, 0.25f, 0.0f, 0.0f},
                    {-0.5f, 1.5f, 0.125f, 0.0f},
                    {0.0f, -0.25f, 2.0f, 0.0f},
                    {10.5f, -3.25f, 4.0f, 1.0f},
                };
                std::memcpy(fx.data + 32u, mat, sizeof(mat));
                const float verts[2][4] = {
                    {2.0f, -1.5f, 0.5f, 1.0f},
                    {-3.0f, 4.25f, -1.0f, 1.0f},
                };
                std::memcpy(fx.data + 96u, verts, sizeof(verts));

                auto makeIsubiu = [](uint8_t it, uint8_t is, int16_t imm) -> uint32_t
                {
                    return (0x09u << 25) | (static_cast<uint32_t>(it & 0xFu) << 16) |
                           (static_cast<uint32_t>(is & 0xFu) << 11) | (static_cast<uint32_t>(imm) & 0x7FFu);
                };
                auto makeIbgtz = [](uint8_t is, int16_t imm) -> uint32_t
                {
                    return (0x2Du << 25) | (static_cast<uint32_t>(is & 0xFu) << 11) |
                           (static_cast<uint32_t>(imm) & 0x7FFu);
                };
                auto makeFcand = [](uint32_t imm24) -> uint32_t
                {
                    return (0x12u << 25) | (imm24 & 0xFFFFFFu);
                };
                auto makeDiv = [](uint8_t fs, uint8_t fsf, uint8_t ft, uint8_t ftf) -> uint32_t
                {
                    return makeVuLowerSpecial(0x38u, fs, ft, 0u, static_cast<uint8_t>((fsf & 3u) | ((ftf & 3u) << 2)));
                };
                auto makeMtir = [](uint8_t it, uint8_t fs, uint8_t fsf) -> uint32_t
                {
                    return makeVuLowerSpecial(0x3Cu, fs, it, 0u, fsf & 3u);
                };

                uint32_t pc = 0u;
                auto emit = [&](uint32_t lower, uint32_t upper)
                {
                    writeVuInstructionPair(fx.code, pc, lower, upper);
                    pc += 8u;
                };

                // Prologue with deterministic straight-line LQ -> MTIR stall and matrix loads.
                emit(makeVuLq(0xFu, 1u, 0u, 1), kVuUpperNop);            // 0x00: LQ vf1, 1(vi0)
                emit(makeMtir(2u, 1u, 0u), kVuUpperNop);                 // 0x08: MTIR vi2, vf1.x (stalls 3 cycles)
                emit(makeVuLq(0xFu, 10u, 0u, 2), kVuUpperNop);           // 0x10: matrix rows vf10..vf13
                emit(makeVuLq(0xFu, 11u, 0u, 3), kVuUpperNop);           // 0x18
                emit(makeVuLq(0xFu, 12u, 0u, 4), kVuUpperNop);           // 0x20
                emit(makeVuLq(0xFu, 13u, 0u, 5), kVuUpperNop);           // 0x28
                emit(makeVuIaddiu(3u, 0u, 6), kVuUpperNop);              // 0x30: vi3 = input ptr (6)
                emit(makeVuIaddiu(4u, 0u, 10), kVuUpperNop);             // 0x38: vi4 = output ptr (10)
                emit(makeVuLq(0xFu, 20u, 3u, 0), kVuUpperNop);           // 0x40: preload first vertex

                // Loop (pc = 0x48 = pair 9): transform, DIV/MULq, CLIP/FCAND, shadow SUB|SQ, branch.
                const uint32_t loopPc = pc;
                emit(0u, kVuUpperNop);                                   // pad to ensure vf20 ready
                emit(0u, kVuUpperNop);
                emit(0u, kVuUpperNop);
                emit(0u, makeVuUpperSpecial(0x18u, 0xFu, 20u, 10u));     // MULAx ACC, vf10, vf20x
                emit(0u, makeVuUpperSpecial(0x09u, 0xFu, 20u, 11u));     // MADDAy ACC, vf11, vf20y
                emit(0u, makeVuUpperSpecial(0x0Au, 0xFu, 20u, 12u));     // MADDAz ACC, vf12, vf20z
                emit(0u, makeVuUpper(0x0Bu, 0xFu, 20u, 13u, 21u));       // MADDw vf21, vf13, vf20w
                emit(0u, kVuUpperNop);
                emit(0u, kVuUpperNop);
                emit(0u, kVuUpperNop);
                emit(makeDiv(0u, 3u, 21u, 3u), makeVuUpperSpecial(0x1Fu, 0u, 21u, 21u)); // DIV Q, vf0w, vf21w | CLIPw vf21, vf21w
                emit(makeVuIaddiu(3u, 3u, 1), kVuUpperNop);
                emit(makeVuLq(0xFu, 20u, 3u, 0), kVuUpperNop);           // preload next vertex
                emit(0u, kVuUpperNop);
                emit(makeFcand(0x3Fu), kVuUpperNop);                     // FCAND vi1, 0x3F (4 cycles after CLIPw)
                emit(0u, kVuUpperNop);
                emit(0u, kVuUpperNop);
                emit(0u, makeVuUpper(0x1Cu, 0xEu, 0u, 21u, 22u));        // MULq.xyz vf22, vf21, Q (7 cycles after DIV)
                emit(0u, kVuUpperNop);
                emit(0u, kVuUpperNop);
                emit(0u, kVuUpperNop);
                emit(0u, makeVuUpperSpecial(0x15u, 0xEu, 23u, 22u));     // FTOI4.xyz vf23, vf22
                emit(makeIsubiu(2u, 2u, 1), kVuUpperNop);                // vi2 -= 1
                emit(0u, kVuUpperNop);
                emit(0u, kVuUpperNop);
                // Same-pair shadow: upper writes vf23 while lower stores old vf23!
                emit(makeVuSq(0xFu, 23u, 4u, 0), makeVuUpper(0x2Cu, 0xCu, 13u, 23u, 23u)); // SUB.xy vf23, vf23, vf13 | SQ vf23, 0(vi4)
                const int16_t branchImm = static_cast<int16_t>((static_cast<int32_t>(loopPc) - static_cast<int32_t>(pc + 8u)) / 8);
                emit(makeIbgtz(2u, branchImm), kVuUpperNop);             // IBGTZ vi2, loop
                emit(makeVuIaddiu(4u, 4u, 1), kVuUpperNop);              // delay slot: vi4 += 1

                // Copy GIFtag into output and XGKICK + E-bit.
                emit(makeVuIaddiu(5u, 0u, 0), kVuUpperNop);
                emit(makeVuLowerSpecial(0x6Cu, 5u), kVuUpperNop);        // XGKICK vi5
                emit(0u, kVuUpperNop | 0x40000000u);                     // [E] NOP
                emit(0u, kVuUpperNop);                                   // delay slot

                vuOut.execute(fx.code, PS2_VU1_CODE_SIZE,
                              fx.data, PS2_VU1_DATA_SIZE, fx.gs, &fx.mem,
                              0u, 0u, 0u, maxCycles);
                vuDataOut.assign(fx.data, fx.data + PS2_VU1_DATA_SIZE);
            };

            VU1Interpreter refVu, fastVu;
            std::vector<uint8_t> refData, fastData;
            std::vector<std::vector<uint8_t>> refPkts, fastPkts;
            runProgram(16383u, refVu, refData, refPkts);
            runProgram(16384u, fastVu, fastData, fastPkts);

            t.IsTrue(refVu.state().status != 0u, "reference interpreter should record FMAC status flags");
            t.Equals(fastVu.state().status, 0u, "fast direct path should have executed (skipping dead STATUS flags)");
            t.Equals(fastVu.state().cycles, refVu.state().cycles, "fast path cycles must match reference exactly");
            t.Equals(fastVu.state().pc, refVu.state().pc, "fast path final PC must match reference");
            t.Equals(fastVu.state().clip, refVu.state().clip, "fast path CLIP flags must match reference");
            t.Equals(std::memcmp(fastVu.state().vf, refVu.state().vf, sizeof(refVu.state().vf)), 0,
                     "fast path VF registers must match reference bit-for-bit");
            t.Equals(std::memcmp(fastVu.state().acc, refVu.state().acc, sizeof(refVu.state().acc)), 0,
                     "fast path ACC must match reference bit-for-bit");
            t.Equals(std::memcmp(fastVu.state().vi, refVu.state().vi, sizeof(refVu.state().vi)), 0,
                     "fast path VI registers must match reference");
            t.Equals(std::memcmp(&fastVu.state().q, &refVu.state().q, sizeof(float)), 0,
                     "fast path Q register must match reference bit-for-bit");
            t.Equals(fastData == refData, true, "fast path VU1 data memory must match reference byte-for-byte");
            t.Equals(fastPkts == refPkts, true, "fast path XGKICK GIF packet must match reference byte-for-byte");
        });

        tc.Run("VU1 JIT matches reference on every op it emits inline", [](TestCase &t)
        {
            // One pass over each upper and lower op the JIT emits itself (ps2_vu1_jit.cpp PairEmitter::upper/lower),
            // plus taken and not-taken branches of each kind; the result must match the cycle-accurate interpreter.
            // The fast path only takes programs that end in an XGKICK, so one empty packet closes it.
            constexpr int16_t kPoison = 999;
            auto runProgram = [&](uint32_t maxCycles, VU1Interpreter &vuOut, std::vector<uint8_t> &dataOut,
                                  std::vector<std::vector<uint8_t>> &packetsOut)
            {
                Vu1Fixture fx;
                t.IsTrue(fx.initialize(), "VU1 fixture should initialize");
                fx.mem.setGifPacketCallback([&](const uint8_t *data, uint32_t sizeBytes) { packetsOut.emplace_back(data, data + sizeBytes); });
                const uint64_t gifTag = makeGifTag(0u, GIF_FMT_PACKED, 1u, true);
                std::memcpy(fx.data, &gifTag, sizeof(gifTag));
                const float q1[4] = {1.5f, -2.25f, 3.0f, 0.5f};
                const float q2[4] = {-7.75f, 4.0f, -0.125f, 2.0f};
                const int32_t q3[4] = {7, -12, 4096, 100000};
                const float q4[4] = {1e10f, -1e10f, 0.4999f, -3.75f};
                const int32_t q5[4] = {5, -3, 77, 0x7FFF};
                std::memcpy(fx.data + 16u, q1, 16u);
                std::memcpy(fx.data + 32u, q2, 16u);
                std::memcpy(fx.data + 48u, q3, 16u);
                std::memcpy(fx.data + 64u, q4, 16u);
                std::memcpy(fx.data + 80u, q5, 16u);

                auto viImm = [](uint8_t op, uint8_t it, uint8_t is, int16_t imm) -> uint32_t
                {
                    return (static_cast<uint32_t>(op) << 25) | (static_cast<uint32_t>(it & 0xFu) << 16) |
                           (static_cast<uint32_t>(is & 0xFu) << 11) | (static_cast<uint32_t>(imm) & 0x7FFu);
                };
                auto isw = [](uint8_t dest, uint8_t it, uint8_t is, int16_t imm) -> uint32_t
                {
                    return (0x05u << 25) | (static_cast<uint32_t>(dest & 0xFu) << 21) |
                           (static_cast<uint32_t>(it & 0xFu) << 16) | (static_cast<uint32_t>(is & 0xFu) << 11) |
                           (static_cast<uint32_t>(imm) & 0x7FFu);
                };
                auto flagOp = [](uint8_t op, uint32_t imm24) -> uint32_t { return (static_cast<uint32_t>(op) << 25) | (imm24 & 0xFFFFFFu); };
                constexpr uint32_t kIBit = 0x80000000u;
                constexpr uint32_t kEBit = 0x40000000u;
                uint32_t pc = 0u;
                auto emit = [&](uint32_t lower, uint32_t upper)
                {
                    writeVuInstructionPair(fx.code, pc, lower, upper);
                    pc += 8u;
                };
                auto nops = [&](int n) { for (int i = 0; i < n; ++i) emit(0u, kVuUpperNop); };
                // Branch (no immediate yet) over one pair: branch, empty delay slot, `skipped`, then the target.
                auto branchOver = [&](uint32_t branch, uint32_t skipped)
                {
                    emit(branch | 2u, kVuUpperNop);
                    emit(0u, kVuUpperNop);
                    emit(skipped, kVuUpperNop);
                };

                // Setup: IADDIU, LQ, LQI, LQD, ILW, ILWR.
                emit(makeVuIaddiu(1u, 0u, 1), kVuUpperNop);
                emit(makeVuIaddiu(2u, 0u, 2), kVuUpperNop);
                emit(makeVuIaddiu(3u, 0u, 3), kVuUpperNop);
                emit(makeVuIaddiu(4u, 0u, 4), kVuUpperNop);
                emit(makeVuIaddiu(5u, 0u, 5), kVuUpperNop);
                emit(makeVuIaddiu(6u, 0u, 8), kVuUpperNop);
                emit(makeVuIaddiu(7u, 0u, 14), kVuUpperNop);
                emit(makeVuIaddiu(8u, 0u, 3), kVuUpperNop);
                emit(makeVuLq(0xFu, 1u, 1u, 0), kVuUpperNop);                     // LQ vf1, 0(vi1)
                emit(makeVuLowerSpecial(0x34u, 2u, 2u, 0u, 0xFu), kVuUpperNop);   // LQI vf2, (vi2++)
                emit(makeVuLq(0xFu, 3u, 3u, 0), kVuUpperNop);                     // LQ vf3, 0(vi3)
                emit(makeVuLowerSpecial(0x36u, 5u, 4u, 0u, 0xFu), kVuUpperNop);   // LQD vf4, (--vi5)
                emit(makeVuIlw(0x4u, 9u, 4u, 1), kVuUpperNop);                    // ILW.y vi9, 1(vi4)
                emit(makeVuLowerSpecial(0x3Eu, 4u, 10u, 0u, 0x2u), kVuUpperNop);  // ILWR.z vi10, (vi4)
                nops(3);

                // Upper: ITOF*, FTOI* (with saturation), ABS, OPMULA/OPMSUB, and the arithmetic in each operand form.
                emit(0u, makeVuUpperSpecial(0x10u, 0xFu, 5u, 3u));   // ITOF0 vf5, vf3
                emit(0u, makeVuUpperSpecial(0x11u, 0xFu, 6u, 3u));   // ITOF4
                emit(0u, makeVuUpperSpecial(0x12u, 0xFu, 7u, 3u));   // ITOF12
                emit(0u, makeVuUpperSpecial(0x13u, 0xFu, 8u, 3u));   // ITOF15
                emit(0u, makeVuUpperSpecial(0x14u, 0xFu, 9u, 4u));   // FTOI0 vf9, vf4
                emit(0u, makeVuUpperSpecial(0x15u, 0xFu, 10u, 1u));  // FTOI4 vf10, vf1
                emit(0u, makeVuUpperSpecial(0x16u, 0xFu, 11u, 2u));  // FTOI12 vf11, vf2
                emit(0u, makeVuUpperSpecial(0x17u, 0xBu, 12u, 4u));  // FTOI15.xyw vf12, vf4
                emit(0u, makeVuUpperSpecial(0x1Du, 0xFu, 13u, 2u));  // ABS vf13, vf2
                emit(0u, makeVuUpperSpecial(0x2Eu, 0xEu, 2u, 1u));   // OPMULA.xyz ACC, vf1, vf2
                emit(0u, makeVuUpper(0x2Eu, 0xEu, 1u, 2u, 14u));     // OPMSUB.xyz vf14, vf2, vf1
                emit(0u, makeVuUpper(0x2Bu, 0xFu, 2u, 1u, 15u));     // MAX vf15, vf1, vf2
                emit(0u, makeVuUpper(0x2Fu, 0x9u, 2u, 1u, 16u));     // MINI.xw vf16, vf1, vf2
                emit(0u, makeVuUpper(0x11u, 0xFu, 2u, 1u, 17u));     // MAXy vf17, vf1, vf2y
                emit(0u, makeVuUpper(0x16u, 0xFu, 2u, 1u, 18u));     // MINIz vf18, vf1, vf2z
                emit(0x3F400000u, kIBit | kVuUpperNop);               // LOI 0.75
                emit(0u, makeVuUpper(0x1Eu, 0xFu, 0u, 1u, 19u));     // MULi vf19, vf1, I
                emit(0u, makeVuUpper(0x1Du, 0xFu, 0u, 2u, 20u));     // MAXi vf20, vf2, I
                emit(0u, makeVuUpper(0x1Fu, 0xFu, 0u, 2u, 21u));     // MINIi vf21, vf2, I
                emit(makeVuDiv(1u, 2u, 0u, 1u), makeVuUpper(0x00u, 0xFu, 2u, 1u, 22u)); // DIV Q, vf1x, vf2y | ADDx vf22
                emit(makeVuLowerSpecial(0x3Bu, 0u), makeVuUpper(0x1Cu, 0xFu, 0u, 1u, 23u)); // WAITQ | MULq vf23, vf1, Q
                emit(0u, makeVuUpperSpecial(0x1Bu, 0xFu, 2u, 1u));   // MULAw ACC, vf1, vf2w
                emit(0u, makeVuUpperSpecial(0x29u, 0xFu, 1u, 2u));   // MADDA ACC, vf2, vf1
                emit(0u, makeVuUpperSpecial(0x27u, 0xFu, 0u, 1u));   // MSUBAi ACC, vf1, I
                emit(0u, makeVuUpper(0x21u, 0xFu, 0u, 2u, 24u));     // MADDq vf24, vf2, Q
                emit(0u, makeVuUpper(0x2Du, 0x7u, 2u, 1u, 25u));     // MSUB.yzw vf25, vf1, vf2
                emit(0u, makeVuUpper(0x24u, 0xFu, 0u, 2u, 26u));     // SUBq vf26, vf2, Q

                // Lower: MOVE, MR32, MTIR, MFIR, VI arithmetic.
                emit(makeVuLowerSpecial(0x30u, 1u, 27u, 0u, 0xAu), kVuUpperNop);  // MOVE.xz vf27, vf1
                emit(makeVuLowerSpecial(0x31u, 2u, 28u, 0u, 0xFu), kVuUpperNop);  // MR32 vf28, vf2
                emit(makeVuLowerSpecial(0x3Cu, 3u, 11u, 0u, 0x1u), kVuUpperNop);  // MTIR vi11, vf3y
                emit(makeVuLowerSpecial(0x3Du, 9u, 29u, 0u, 0x9u), kVuUpperNop);  // MFIR.xw vf29, vi9
                emit(makeVuLowerDirect(0x30u, 9u, 10u, 12u), kVuUpperNop);        // IADD vi12, vi9, vi10
                emit(makeVuLowerDirect(0x31u, 9u, 10u, 13u), kVuUpperNop);        // ISUB vi13, vi9, vi10
                emit(makeVuLowerDirect(0x34u, 9u, 10u, 14u), kVuUpperNop);        // IAND vi14, vi9, vi10
                emit(makeVuLowerDirect(0x35u, 9u, 10u, 15u), kVuUpperNop);        // IOR vi15, vi9, vi10
                emit(makeVuLowerDirect(0x32u, 12u, 12u, 0x1Du), kVuUpperNop);     // IADDI vi12, vi12, -3
                emit(viImm(0x09u, 13u, 13u, 100), kVuUpperNop);                    // ISUBIU vi13, vi13, 100

                // Clip flags: CLIP, then FCAND/FCEQ/FCOR/FCSET with each result stored by ISW/ISWR.
                emit(0u, makeVuUpperSpecial(0x1Fu, 0xEu, 2u, 1u));                 // CLIPw vf1, vf2w
                nops(3);
                emit(flagOp(0x12u, 0x3Fu), kVuUpperNop);                           // FCAND vi1, 0x3F
                emit(isw(0x8u, 1u, 6u, 0), kVuUpperNop);                           // ISW.x vi1, 0(vi6)
                emit(flagOp(0x10u, 0x000002u), kVuUpperNop);                       // FCEQ vi1, 2
                emit(isw(0x4u, 1u, 6u, 0), kVuUpperNop);                           // ISW.y
                emit(flagOp(0x13u, 0xFFFFC0u), kVuUpperNop);                       // FCOR vi1, ~0x3F
                emit(isw(0x2u, 1u, 6u, 0), kVuUpperNop);                           // ISW.z
                emit(flagOp(0x11u, 0x123456u), kVuUpperNop);                       // FCSET
                nops(4);                                                           // the fast path refuses a CLIP read in flight
                emit(flagOp(0x12u, 0x000040u), kVuUpperNop);                       // FCAND vi1, 0x40
                emit(makeVuLowerSpecial(0x3Fu, 6u, 1u, 0u, 0x1u), kVuUpperNop);    // ISWR.w vi1, (vi6)

                // Stores: SQ, SQI, SQD.
                emit(makeVuSq(0xFu, 5u, 6u, 1), kVuUpperNop);                      // SQ vf5, 1(vi6)
                emit(makeVuLowerSpecial(0x35u, 9u, 7u, 0u, 0xFu), kVuUpperNop);    // SQI vf9, (vi7++)
                emit(makeVuLowerSpecial(0x37u, 12u, 7u, 0u, 0x5u), kVuUpperNop);   // SQD.yw vf12, (--vi7)
                emit(makeVuSq(0xFu, 14u, 6u, 2), kVuUpperNop);                     // SQ vf14, 2(vi6)

                // Branches: an IBNE loop, then each kind taken over a poisoning IADDIU or not taken.
                const uint32_t loopPc = pc;
                emit(viImm(0x09u, 8u, 8u, 1), makeVuUpper(0x00u, 0xFu, 1u, 30u, 30u)); // ISUBIU vi8 | ADDx vf30, vf30, vf1x
                nops(1);
                emit(makeVuIbne(8u, 0u, static_cast<int16_t>((static_cast<int32_t>(loopPc) - static_cast<int32_t>(pc + 8u)) / 8)), kVuUpperNop);
                emit(makeVuIaddiu(3u, 3u, 1), kVuUpperNop);                                        // delay slot
                const uint32_t poison = makeVuIaddiu(15u, 0u, kPoison);
                branchOver((0x28u << 25) | (8u << 11), poison);                        // IBEQ vi8, vi0: taken
                branchOver((0x2Cu << 25) | (9u << 11), poison);                        // IBLTZ vi9 (-3): taken
                branchOver((0x2Du << 25) | (9u << 11), makeVuIaddiu(2u, 2u, 7));       // IBGTZ vi9: not taken
                branchOver((0x2Eu << 25) | (0u << 11), poison);                        // IBLEZ vi0: taken
                branchOver((0x2Fu << 25) | (9u << 11), makeVuIaddiu(4u, 4u, 7));       // IBGEZ vi9: not taken
                branchOver((0x29u << 25) | (8u << 11), makeVuIaddiu(5u, 5u, 7));       // IBNE vi8, vi0: not taken
                branchOver(0x20u << 25, poison);                                       // B
                emit(makeVuLowerSpecial(0x6Cu, 0u), kVuUpperNop);                      // XGKICK vi0
                emit(0u, kVuUpperNop | kEBit);
                emit(0u, kVuUpperNop);

                vuOut.execute(fx.code, PS2_VU1_CODE_SIZE, fx.data, PS2_VU1_DATA_SIZE, fx.gs, &fx.mem, 0u, 0u, 0u, maxCycles);
                dataOut.assign(fx.data, fx.data + PS2_VU1_DATA_SIZE);
            };

            VU1Interpreter refVu, jitVu;
            std::vector<uint8_t> refData, jitData;
            std::vector<std::vector<uint8_t>> refPkts, jitPkts;
            runProgram(16383u, refVu, refData, refPkts);
            const uint64_t jitRuns0 = ps2x::prof::g_counters[ps2x::prof::CntVu1JitRuns].load();
            runProgram(16384u, jitVu, jitData, jitPkts);
#if defined(_WIN64)
            t.IsTrue(ps2x::prof::g_counters[ps2x::prof::CntVu1JitRuns].load() > jitRuns0, "the 16384-cycle run must take the JIT");
#else
            (void)jitRuns0;
#endif
            t.IsTrue(refVu.state().vi[15] != kPoison, "every taken branch must skip its poisoning IADDIU");
            t.Equals(jitVu.state().cycles, refVu.state().cycles, "JIT cycles must match reference exactly");
            t.Equals(jitVu.state().pc, refVu.state().pc, "JIT final PC must match reference");
            t.Equals(jitVu.state().clip, refVu.state().clip, "JIT CLIP flags must match reference");
            t.Equals(std::memcmp(jitVu.state().vf, refVu.state().vf, sizeof(refVu.state().vf)), 0, "JIT VF must match reference bit-for-bit");
            t.Equals(std::memcmp(jitVu.state().acc, refVu.state().acc, sizeof(refVu.state().acc)), 0, "JIT ACC must match reference bit-for-bit");
            t.Equals(std::memcmp(jitVu.state().vi, refVu.state().vi, sizeof(refVu.state().vi)), 0, "JIT VI must match reference");
            t.Equals(std::memcmp(&jitVu.state().q, &refVu.state().q, sizeof(float)), 0, "JIT Q must match reference bit-for-bit");
            t.Equals(std::memcmp(&jitVu.state().i, &refVu.state().i, sizeof(float)), 0, "JIT I must match reference bit-for-bit");
            t.Equals(jitData == refData, true, "JIT VU1 data memory must match reference byte-for-byte");
            t.Equals(refPkts.size(), size_t(1), "the reference must kick one packet");
            t.Equals(jitPkts == refPkts, true, "JIT XGKICK packet must match reference byte-for-byte");
        });

        tc.Run("VU1 fast path matches reference on culling loop with FCSET, FMAND, MULq|WAITQ and path-dependent stalls",
               [](TestCase &t)
        {
            // Synthetic transform/cull loop: FCSET; FMAND reading the MAC of a SUB issued 4 cycles earlier while
            // other FMACs are in flight; a cull branch whose two paths reach a DIV with different stalls; MULq in
            // the same pair as WAITQ; a stall only on the first vertex; MSCNT-style resumes with new batches.
            struct Batch
            {
                int32_t count;
                float verts[6][4];
            };
            const Batch batches[3] = {
                {4, {{0.5f, 0.0f, 1.0f, 0.0f}, {1.5f, 0.0f, 3.0f, 0.0f}, {-2.0f, 0.0f, 3.0f, 0.0f}, {0.25f, 0.0f, 2.0f, 0.0f}}},
                {6, {{3.0f, 1.0f, 5.0f, 0.0f}, {-0.5f, 0.0f, -1.0f, 0.0f}, {0.75f, 0.0f, -1.0f, 0.0f},
                     {2.5f, -2.0f, 4.0f, 0.0f}, {0.0f, 0.0f, 6.0f, 0.0f}, {-1.25f, 1.0f, 0.5f, 0.0f}}},
                {2, {{1.0f, 0.0f, 0.5f, 0.0f}, {-3.0f, 0.0f, 0.5f, 0.0f}}},
            };

            // resumeReadsVi: the resume entry is a branch on the VI written in the [E] delay slot, so it must see
            // the old value (slow resume); otherwise it is a plain B and every run takes the fast path.
            auto runProgram = [&](bool resumeReadsVi, uint32_t maxCycles, VU1Interpreter &vu, std::vector<uint8_t> &dataOut,
                                  std::vector<std::vector<uint8_t>> &packetsOut)
            {
                Vu1Fixture fx;
                t.IsTrue(fx.initialize(), "VU1 fixture should initialize");
                fx.mem.setGifPacketCallback([&](const uint8_t *data, uint32_t sizeBytes)
                {
                    packetsOut.emplace_back(data, data + sizeBytes);
                });

                const float mat[4][4] = {
                    {1.0f, 0.5f, 0.0f, 0.0f},
                    {0.0f, 1.0f, 0.25f, 0.0f},
                    {0.25f, 0.0f, 1.0f, 0.0f},
                    {0.5f, -0.75f, 1.0f, 1.0f},
                };
                std::memcpy(fx.data, mat, sizeof(mat)); // qw0..qw3
                auto loadBatch = [&](const Batch &b)
                {
                    const uint32_t header[4] = {static_cast<uint32_t>(b.count), 0u, 0u, 0u};
                    std::memcpy(fx.data + 4u * 16u, header, sizeof(header)); // qw4
                    const uint64_t tag[2] = {makeGifTag(static_cast<uint16_t>(b.count), GIF_FMT_PACKED, 2u, true), 0x51ull};
                    std::memcpy(fx.data + 5u * 16u, tag, sizeof(tag)); // qw5
                    std::memcpy(fx.data + 6u * 16u, b.verts, sizeof(float) * 4u * static_cast<uint32_t>(b.count));
                };

                auto lowerOp = [](uint32_t op, uint32_t it, uint32_t is, int32_t imm) -> uint32_t
                {
                    return (op << 25) | ((it & 0xFu) << 16) | ((is & 0xFu) << 11) | (static_cast<uint32_t>(imm) & 0x7FFu);
                };
                std::vector<std::pair<uint32_t, uint32_t>> prog;
                auto emit = [&](uint32_t lower, uint32_t upper = kVuUpperNop)
                {
                    prog.emplace_back(lower, upper);
                    return static_cast<int32_t>(prog.size() - 1u);
                };
                auto branchTo = [&](int32_t at, int32_t target) // patch imm11 = target - (at + 1)
                {
                    prog[at].first |= static_cast<uint32_t>(target - (at + 1)) & 0x7FFu;
                };

                emit(0x11u << 25 | 0x000FC0u);                          // FCSET 0xFC0
                emit(lowerOp(0x09u, 7u, 0u, 1));                        // ISUBIU vi7 = -1 (FMOR sign extension)
                emit(makeVuLq(0xFu, 4u, 0u, 0));                        // matrix -> vf4..vf7
                emit(makeVuLq(0xFu, 5u, 0u, 1));
                emit(makeVuLq(0xFu, 6u, 0u, 2));
                emit(makeVuLq(0xFu, 7u, 0u, 3));
                const int32_t batchStart = emit(makeVuIlw(0x8u, 2u, 0u, 4)); // vi2 = count
                emit(makeVuLq(0xFu, 12u, 0u, 5), makeVuUpper(0x2Cu, 0xFu, 0u, 0u, 2u)); // vf12 = GIFtag | SUB vf2 = 0
                emit(makeVuIaddiu(3u, 0u, 0));                          // vi3 = 0
                emit(makeVuIaddiu(14u, 0u, 0x40));                      // vi14 = vi4 = output
                emit(makeVuIaddiu(4u, 0u, 0x40));
                emit(makeVuIaddiu(5u, 0u, 6));                          // vi5 = input
                emit(makeVuLowerSpecial(0x35u, 12u, 14u, 0u, 0xFu));    // SQI vf12, (vi14++)
                emit(makeVuLq(0xEu, 13u, 5u, 0));                       // LQ.xyz vf13
                const int32_t loop =
                    emit(makeVuIaddiu(5u, 5u, 1), makeVuUpperSpecial(0x18u, 0xFu, 13u, 4u)); // MULAx (stalls 1st vertex only)
                emit(0u, makeVuUpperSpecial(0x09u, 0xFu, 13u, 5u));     // MADDAy
                emit(0u, makeVuUpperSpecial(0x0Au, 0xFu, 13u, 6u));     // MADDAz
                emit(0u, makeVuUpper(0x0Bu, 0xFu, 0u, 7u, 15u));        // MADDw vf15, vf7, vf0w
                emit(makeVuIaddiu(1u, 0u, 0x22), makeVuUpper(0x2Cu, 0xEu, 2u, 15u, 1u)); // SUB.xyz vf1 = vf15 - prev (MAC)
                emit(makeVuLq(0xEu, 13u, 5u, 0), makeVuUpper(0x2Au, 0xEu, 6u, 5u, 20u)); // prefetch | MUL (in flight)
                emit(0u, makeVuUpper(0x28u, 0xEu, 5u, 6u, 21u));        // ADD (in flight)
                emit(0u, makeVuUpper(0x2Cu, 0xEu, 7u, 5u, 22u));        // SUB (in flight)
                emit(makeVuFlagRegister(0x1Au, 1u, 1u), makeVuUpperSpecial(0x1Fu, 0xEu, 15u, 15u)); // FMAND | CLIPw
                const int32_t cull = emit(lowerOp(0x28u, 0u, 1u, 0), makeVuUpper(0x28u, 0xFu, 0u, 15u, 3u)); // IBEQ | ADD vf3
                emit(makeVuIaddiu(11u, 0u, 0));                         // delay slot
                emit(makeVuIaddiu(11u, 0u, 0x400), makeVuUpper(0x28u, 0xFu, 15u, 15u, 8u)); // fall path only: vf8
                const int32_t merge = emit(makeVuDiv(0u, 3u, 3u, 3u));  // DIV Q, vf0w, vf3w (stall depends on path)
                branchTo(cull, merge);
                emit(makeVuLowerSpecial(0x30u, 15u, 2u, 0u, 0xFu), makeVuUpper(0x28u, 0xEu, 0u, 8u, 9u)); // MOVE vf2 | ADD vf9
                emit(0x12u << 25 | 0x3Fu);                              // FCAND vi1, 0x3F
                emit(makeVuLowerDirect(0x35u, 11u, 1u, 11u));           // IOR vi11, vi11, vi1
                emit(makeVuFlagRegister(0x1Bu, 6u, 7u));                // FMOR vi6, vi7
                emit(makeVuLowerSpecial(0x3Bu, 0u), makeVuUpper(0x1Cu, 0xEu, 0u, 15u, 16u)); // WAITQ | MULq.xyz vf16
                emit(0u, makeVuUpperSpecial(0x15u, 0xEu, 16u, 16u));    // FTOI4.xyz vf16
                emit(makeVuLowerSpecial(0x3Du, 11u, 16u, 0u, 0x1u));    // MFIR.w vf16, vi11
                emit(makeVuLowerDirect(0x32u, 2u, 2u, 0x1Fu));          // IADDI vi2, vi2, -1
                emit(makeVuSq(0xFu, 16u, 14u, 0));
                emit(makeVuSq(0xFu, 9u, 14u, 1));
                branchTo(emit(lowerOp(0x2Du, 0u, 2u, 0)), loop);        // IBGTZ vi2, loop
                emit(makeVuIaddiu(14u, 14u, 2));                        // delay slot
                emit(makeVuLowerSpecial(0x6Cu, 4u), kVuUpperNop | 0x40000000u); // [E] XGKICK vi4
                emit(makeVuIaddiu(3u, 0u, 1));                          // delay slot: vi3 = 1 (old 0 kept for a branch)
                branchTo(emit(resumeReadsVi ? lowerOp(0x28u, 0u, 3u, 0) : makeVuBranch(0)), batchStart); // resume entry
                emit(0u);
                emit(0u, kVuUpperNop | 0x40000000u);                    // reached only if IBEQ saw the new vi3
                emit(0u);

                for (size_t i = 0; i < prog.size(); ++i)
                    writeVuInstructionPair(fx.code, static_cast<uint32_t>(i * 8u), prog[i].first, prog[i].second);

                loadBatch(batches[0]);
                vu.execute(fx.code, PS2_VU1_CODE_SIZE, fx.data, PS2_VU1_DATA_SIZE, fx.gs, &fx.mem, 0u, 0u, 0u, maxCycles);
                for (uint32_t b = 1u; b < 3u; ++b)
                {
                    loadBatch(batches[b]);
                    vu.resume(fx.code, PS2_VU1_CODE_SIZE, fx.data, PS2_VU1_DATA_SIZE, fx.gs, &fx.mem, 0u, 0u, maxCycles);
                }
                dataOut.assign(fx.data, fx.data + PS2_VU1_DATA_SIZE);
            };

            for (const bool resumeReadsVi : {false, true})
            {
                VU1Interpreter refVu, fastVu;
                std::vector<uint8_t> refData, fastData;
                std::vector<std::vector<uint8_t>> refPkts, fastPkts;
                runProgram(resumeReadsVi, 16383u, refVu, refData, refPkts);
                runProgram(resumeReadsVi, 16384u, fastVu, fastData, fastPkts);

                t.Equals(refPkts.size(), static_cast<size_t>(3u), "reference should kick one packet per batch");
                bool culled = false, kept = false;
                for (const auto &pkt : refPkts)
                {
                    for (size_t off = 16u; off + 32u <= pkt.size(); off += 32u)
                    {
                        int32_t w = 0;
                        std::memcpy(&w, pkt.data() + off + 12u, sizeof(w));
                        ((w & 0x400) != 0 ? kept : culled) = true;
                    }
                }
                t.IsTrue(culled && kept, "batches should take both sides of the cull branch");

                t.IsTrue(refVu.state().status != 0u, "reference interpreter should record FMAC status flags");
                if (!resumeReadsVi)
                    t.Equals(fastVu.state().status, 0u, "fast direct path should have executed every run");
                t.Equals(fastVu.state().cycles, refVu.state().cycles, "fast path cycles must match reference exactly");
                t.Equals(fastVu.state().pc, refVu.state().pc, "fast path final PC must match reference");
                t.Equals(fastVu.state().clip, refVu.state().clip, "fast path CLIP flags must match reference");
                t.Equals(std::memcmp(fastVu.state().vf, refVu.state().vf, sizeof(refVu.state().vf)), 0,
                         "fast path VF registers must match reference bit-for-bit");
                t.Equals(std::memcmp(fastVu.state().acc, refVu.state().acc, sizeof(refVu.state().acc)), 0,
                         "fast path ACC must match reference bit-for-bit");
                t.Equals(std::memcmp(fastVu.state().vi, refVu.state().vi, sizeof(refVu.state().vi)), 0,
                         "fast path VI registers must match reference");
                t.Equals(std::memcmp(&fastVu.state().q, &refVu.state().q, sizeof(float)), 0,
                         "fast path Q register must match reference bit-for-bit");
                t.Equals(fastData == refData, true, "fast path VU1 data memory must match reference byte-for-byte");
                t.Equals(fastPkts == refPkts, true, "fast path XGKICK GIF packets must match reference byte-for-byte");
            }
        });

        tc.Run("VU1 fast path rejects cross-pair hazards and preserves exact fallback parity", [](TestCase &t)
        {
            auto checkFallbackParity = [&](auto buildCode, const char *label)
            {
                auto runOne = [&](uint32_t maxCycles, VU1Interpreter &vuOut, std::vector<uint8_t> &dataOut)
                {
                    Vu1Fixture fx;
                    t.IsTrue(fx.initialize(), label);
                    const uint64_t gifTag = makeGifTag(0u, GIF_FMT_PACKED, 1u, true);
                    std::memcpy(fx.data, &gifTag, sizeof(gifTag));
                    buildCode(fx);
                    vuOut.state().vf[1][0] = 3.0f;
                    vuOut.state().vf[2][0] = 2.0f;
                    vuOut.execute(fx.code, PS2_VU1_CODE_SIZE,
                                  fx.data, PS2_VU1_DATA_SIZE, fx.gs, &fx.mem,
                                  0u, 0u, 0u, maxCycles);
                    dataOut.assign(fx.data, fx.data + 64u);
                };

                VU1Interpreter refVu, testVu;
                std::vector<uint8_t> refData, testData;
                runOne(16383u, refVu, refData);
                runOne(16384u, testVu, testData);

                t.Equals(testVu.state().cycles, refVu.state().cycles, label);
                t.Equals(std::memcmp(testVu.state().vf, refVu.state().vf, sizeof(refVu.state().vf)), 0, label);
                t.Equals(std::memcmp(testVu.state().vi, refVu.state().vi, sizeof(refVu.state().vi)), 0, label);
                t.Equals(testData == refData, true, label);
            };

            // Case 1: Non-stalling CLIP -> FCAND hazard (d=1 < 4) must fall back and match reference.
            checkFallbackParity([](Vu1Fixture &fx)
            {
                writeVuInstructionPair(fx.code, 0u, 0u, makeVuUpperSpecial(0x1Fu, 0u, 1u, 1u)); // CLIPw
                writeVuInstructionPair(fx.code, 8u, (0x12u << 25) | 0x3Fu, kVuUpperNop);        // FCAND at d=1
                writeVuInstructionPair(fx.code, 16u, makeVuLowerSpecial(0x6Cu, 0u), kVuUpperNop);
                writeVuInstructionPair(fx.code, 24u, 0u, kVuUpperNop | 0x40000000u);
                writeVuInstructionPair(fx.code, 32u, 0u, kVuUpperNop);
            }, "CLIP->FCAND hazard must fall back cleanly");

            // Case 2: Non-stalling DIV -> MULq hazard (d=1 < 7) must fall back and match reference.
            checkFallbackParity([](Vu1Fixture &fx)
            {
                writeVuInstructionPair(fx.code, 0u, makeVuLowerSpecial(0x38u, 1u, 2u, 0u, 0u), kVuUpperNop); // DIV
                writeVuInstructionPair(fx.code, 8u, 0u, makeVuUpper(0x1Cu, 0x8u, 0u, 1u, 3u));               // MULq at d=1
                writeVuInstructionPair(fx.code, 16u, makeVuLowerSpecial(0x6Cu, 0u), kVuUpperNop);
                writeVuInstructionPair(fx.code, 24u, 0u, kVuUpperNop | 0x40000000u);
                writeVuInstructionPair(fx.code, 32u, 0u, kVuUpperNop);
            }, "DIV->MULq hazard must fall back cleanly");

            // Case 3: Post-XGKICK store must fall back and preserve PATH1 timing/data order.
            checkFallbackParity([](Vu1Fixture &fx)
            {
                writeVuInstructionPair(fx.code, 0u, makeVuLowerSpecial(0x6Cu, 0u), kVuUpperNop);
                writeVuInstructionPair(fx.code, 8u, makeVuSq(0xFu, 1u, 0u, 1), kVuUpperNop);
                writeVuInstructionPair(fx.code, 16u, 0u, kVuUpperNop | 0x40000000u);
                writeVuInstructionPair(fx.code, 24u, 0u, kVuUpperNop);
            }, "post-XGKICK store must fall back cleanly");

            // Case 4: Overlapping entries with different stalls at a shared block must not corrupt committed cache.
            {
                Vu1Fixture fx;
                t.IsTrue(fx.initialize(), "overlapping entry fixture should initialize");
                const uint64_t gifTag = makeGifTag(0u, GIF_FMT_PACKED, 1u, true);
                std::memcpy(fx.data, &gifTag, sizeof(gifTag));
                // Entry A at pc=0x08 (no stall at pc=0x08); Entry B at pc=0x00 (LQ vf1 stalls pc=0x08 by 3 cycles).
                writeVuInstructionPair(fx.code, 0u, makeVuLq(0xFu, 1u, 0u, 0), kVuUpperNop);
                writeVuInstructionPair(fx.code, 8u, makeVuLowerSpecial(0x3Cu, 1u, 2u, 0u, 0u), kVuUpperNop); // MTIR vi2, vf1.x
                writeVuInstructionPair(fx.code, 16u, makeVuLowerSpecial(0x6Cu, 0u), kVuUpperNop);             // XGKICK vi0
                writeVuInstructionPair(fx.code, 24u, 0u, kVuUpperNop | 0x40000000u);                          // [E] NOP
                writeVuInstructionPair(fx.code, 32u, 0u, kVuUpperNop);

                VU1Interpreter vu, refA, refB;
                vu.execute(fx.code, PS2_VU1_CODE_SIZE, fx.data, PS2_VU1_DATA_SIZE, fx.gs, &fx.mem, 8u, 0u, 0u, 16384u);
                const uint64_t cA1 = vu.state().cycles;
                refA.execute(fx.code, PS2_VU1_CODE_SIZE, fx.data, PS2_VU1_DATA_SIZE, fx.gs, &fx.mem, 8u, 0u, 0u, 16383u);
                t.Equals(cA1, refA.state().cycles, "entry A initial fast cycles must match reference");

                vu.execute(fx.code, PS2_VU1_CODE_SIZE, fx.data, PS2_VU1_DATA_SIZE, fx.gs, &fx.mem, 0u, 0u, 0u, 16384u);
                const uint64_t cB = vu.state().cycles - cA1;
                refB.execute(fx.code, PS2_VU1_CODE_SIZE, fx.data, PS2_VU1_DATA_SIZE, fx.gs, &fx.mem, 0u, 0u, 0u, 16383u);
                t.Equals(cB, refB.state().cycles, "entry B with a different stall at the shared pair must keep exact cycles");

                const uint64_t beforeA2 = vu.state().cycles;
                vu.execute(fx.code, PS2_VU1_CODE_SIZE, fx.data, PS2_VU1_DATA_SIZE, fx.gs, &fx.mem, 8u, 0u, 0u, 16384u);
                const uint64_t cA2 = vu.state().cycles - beforeA2;
                t.Equals(cA2, refA.state().cycles, "entry A fast cache must remain uncorrupted after entry B");
            }
        });

        tc.Run("VU1 fast path and JIT cover JR/JALR, non-XGKICK, pipelined CLIP/FCGET, multi-XGKICK, EFU, and FSSET/FSAND", [](TestCase &t)
        {
            auto verifyFastJitParity = [&](auto buildCode, auto initState, bool captureGif, const char *label)
            {
                auto runOne = [&](uint32_t maxCycles, VU1Interpreter &vuOut, std::vector<uint8_t> &dataOut,
                                  std::vector<std::vector<uint8_t>> &pktsOut, uint64_t &slowDelta)
                {
                    Vu1Fixture fx;
                    t.IsTrue(fx.initialize(), label);
                    if (captureGif)
                    {
                        fx.mem.setGifPacketCallback([&](const uint8_t *pkt, uint32_t size)
                        {
                            pktsOut.emplace_back(pkt, pkt + size);
                        });
                    }
                    buildCode(fx);
                    initState(vuOut, fx.data);
                    const uint64_t slowBefore = ps2x::prof::g_counters[ps2x::prof::CntVu1SlowRuns].load(std::memory_order_relaxed);
                    vuOut.execute(fx.code, PS2_VU1_CODE_SIZE,
                                  fx.data, PS2_VU1_DATA_SIZE, fx.gs, &fx.mem,
                                  0u, 0u, 0u, maxCycles);
                    const uint64_t slowAfter = ps2x::prof::g_counters[ps2x::prof::CntVu1SlowRuns].load(std::memory_order_relaxed);
                    slowDelta = slowAfter - slowBefore;
                    dataOut.assign(fx.data, fx.data + 256u);
                };

                VU1Interpreter refVu, fastVu;
                std::vector<uint8_t> refData, fastData;
                std::vector<std::vector<uint8_t>> refPkts, fastPkts;
                uint64_t refSlow = 0u, fastSlow = 0u;
                runOne(16383u, refVu, refData, refPkts, refSlow);
                runOne(16384u, fastVu, fastData, fastPkts, fastSlow);

                t.Equals(fastSlow, static_cast<uint64_t>(0u), label);
                t.Equals(fastVu.state().cycles, refVu.state().cycles, label);
                t.Equals(fastVu.state().pc, refVu.state().pc, label);
                t.Equals(fastVu.state().clip, refVu.state().clip, label);
                t.Equals(std::memcmp(&fastVu.state().p, &refVu.state().p, sizeof(float)), 0, label);
                t.Equals(std::memcmp(fastVu.state().vf, refVu.state().vf, sizeof(refVu.state().vf)), 0, label);
                t.Equals(std::memcmp(fastVu.state().vi, refVu.state().vi, sizeof(refVu.state().vi)), 0, label);
                t.Equals(fastData == refData, true, label);
                if (captureGif)
                    t.Equals(fastPkts == refPkts, true, label);
            };

            // 1. JR trampoline + JALR/JR subroutine + non-XGKICK transform-only entry.
            verifyFastJitParity(
                [](Vu1Fixture &fx)
                {
                    writeVuInstructionPair(fx.code, 0u, makeVuBranch(3), kVuUpperNop);                          // B -> pair 4 (pc=32)
                    writeVuInstructionPair(fx.code, 8u, makeVuIaddiu(1u, 0u, 6), kVuUpperNop);                 // delay: vi1 = 6
                    writeVuInstructionPair(fx.code, 32u, (0x24u << 25) | (1u << 11), kVuUpperNop);              // JR vi1
                    writeVuInstructionPair(fx.code, 40u, makeVuIaddiu(2u, 0u, 10), kVuUpperNop);                // delay: vi2 = 10
                    writeVuInstructionPair(fx.code, 48u, (0x25u << 25) | (15u << 16) | (2u << 11), kVuUpperNop);// JALR vi15, vi2
                    writeVuInstructionPair(fx.code, 56u, 0u, kVuUpperNop);                                      // delay
                    writeVuInstructionPair(fx.code, 64u, makeVuSq(0xFu, 3u, 0u, 2), kVuUpperNop | 0x40000000u); // [E] SQ vf3 -> q2
                    writeVuInstructionPair(fx.code, 72u, 0u, kVuUpperNop);                                      // E-delay
                    writeVuInstructionPair(fx.code, 80u, (0x24u << 25) | (15u << 11), kVuUpperNop);             // sub @ pair 10: JR vi15
                    writeVuInstructionPair(fx.code, 88u, 0u, makeVuUpper(0x28u, 0xFu, 2u, 1u, 3u));             // delay: ADD vf3, vf1, vf2
                },
                [](VU1Interpreter &vu, uint8_t *)
                {
                    vu.state().vf[1][0] = 1.5f; vu.state().vf[1][1] = 2.5f;
                    vu.state().vf[2][0] = 3.0f; vu.state().vf[2][1] = -0.5f;
                },
                false, "JR trampoline + JALR/JR + non-XGKICK must run in fast/JIT and match reference");

            // 2. Pipelined CLIPw -> FCGET (1-cycle gap) and same-pair CLIPw | FCGET.
            verifyFastJitParity(
                [](Vu1Fixture &fx)
                {
                    writeVuInstructionPair(fx.code, 0u, 0u, makeVuUpperSpecial(0x1Fu, 0u, 2u, 1u));           // CLIPw vf1, vf2.w
                    writeVuInstructionPair(fx.code, 8u, (0x1Cu << 25) | (4u << 16), kVuUpperNop);             // FCGET vi4 (gap 1 -> sees old clip)
                    writeVuInstructionPair(fx.code, 16u, (0x1Cu << 25) | (5u << 16),
                                           makeVuUpperSpecial(0x1Fu, 0u, 2u, 3u));                            // same-pair CLIPw | FCGET vi5
                    for (uint32_t pc = 24u; pc <= 56u; pc += 8u)
                        writeVuInstructionPair(fx.code, pc, 0u, kVuUpperNop);
                    writeVuInstructionPair(fx.code, 64u, (0x1Cu << 25) | (6u << 16), kVuUpperNop | 0x40000000u); // [E] FCGET vi6
                    writeVuInstructionPair(fx.code, 72u, 0u, kVuUpperNop);
                },
                [](VU1Interpreter &vu, uint8_t *)
                {
                    vu.state().clip = 0x123u;
                    vu.state().vf[1][0] = 5.0f; vu.state().vf[3][1] = -5.0f; vu.state().vf[2][3] = 2.0f;
                },
                false, "pipelined CLIPw->FCGET and same-pair CLIPw|FCGET must run in fast/JIT and match reference");

            // 3. Multi-XGKICK loop + post-XGKICK store + back-to-back XGKICK stall.
            verifyFastJitParity(
                [](Vu1Fixture &fx)
                {
                    writeVuInstructionPair(fx.code, 0u, makeVuIaddiu(3u, 0u, 2), kVuUpperNop);                 // vi3 = 2
                    writeVuInstructionPair(fx.code, 8u, makeVuLowerSpecial(0x6Cu, 0u), kVuUpperNop);           // loop: XGKICK vi0
                    writeVuInstructionPair(fx.code, 16u, makeVuLowerDirect(0x32u, 3u, 3u, 0x1Fu), kVuUpperNop); // IADDI vi3, vi3, -1
                    writeVuInstructionPair(fx.code, 24u, makeVuSq(0xFu, 1u, 0u, 8), kVuUpperNop);              // post-XGKICK SQ vf1 -> q8 (1 pair gap before IBNE)
                    writeVuInstructionPair(fx.code, 32u, (0x29u << 25) | (3u << 11) | (static_cast<uint32_t>(-4) & 0x7FFu), kVuUpperNop); // IBNE vi3, vi0 -> loop
                    writeVuInstructionPair(fx.code, 40u, 0u, kVuUpperNop);                                     // delay
                    writeVuInstructionPair(fx.code, 48u, 0u, kVuUpperNop | 0x40000000u);                       // [E]
                    writeVuInstructionPair(fx.code, 56u, 0u, kVuUpperNop);
                },
                [](VU1Interpreter &vu, uint8_t *data)
                {
                    const uint64_t tag = makeGifTag(2u, GIF_FMT_PACKED, 1u, true);
                    std::memcpy(data, &tag, sizeof(tag));
                    vu.state().vf[1][0] = 7.0f;
                },
                true, "multi-XGKICK loop + post-XGKICK store must run in fast/JIT and match reference");

            // 4. EFU: ERCPR + ESIN + WAITP + MFP.
            verifyFastJitParity(
                [](Vu1Fixture &fx)
                {
                    writeVuInstructionPair(fx.code, 0u, makeVuLowerSpecial(0x7Au, 1u), kVuUpperNop);           // ERCPR vf1.x
                    writeVuInstructionPair(fx.code, 8u, makeVuLowerSpecial(0x7Bu, 0u), kVuUpperNop);           // WAITP
                    writeVuInstructionPair(fx.code, 16u, makeVuLowerSpecial(0x64u, 0u, 3u, 0u, 0xFu), kVuUpperNop); // MFP vf3, P
                    writeVuInstructionPair(fx.code, 24u, makeVuLowerSpecial(0x79u, 2u), kVuUpperNop);          // ESIN vf2.x
                    writeVuInstructionPair(fx.code, 32u, makeVuLowerSpecial(0x7Bu, 0u), kVuUpperNop);          // WAITP
                    writeVuInstructionPair(fx.code, 40u, makeVuLowerSpecial(0x64u, 0u, 4u, 0u, 0xFu), kVuUpperNop | 0x40000000u); // [E] MFP vf4, P
                    writeVuInstructionPair(fx.code, 48u, 0u, kVuUpperNop);
                },
                [](VU1Interpreter &vu, uint8_t *)
                {
                    vu.state().vf[1][0] = 4.0f;
                    vu.state().vf[2][0] = 0.5f;
                },
                false, "EFU ERCPR/ESIN/WAITP/MFP must run in fast/JIT and match reference");

            // 5. FSSET + FMACs + FSAND sticky sign bit (0x080).
            verifyFastJitParity(
                [](Vu1Fixture &fx)
                {
                    writeVuInstructionPair(fx.code, 0u, makeVuFlagImmediate(0x15u, 0u, 0x000u), kVuUpperNop);  // FSSET 0x000
                    writeVuInstructionPair(fx.code, 8u, 0u, makeVuUpper(0x28u, 0xCu, 2u, 1u, 3u));             // ADD.xy vf3, vf1, vf2 (neg result)
                    for (uint32_t pc = 16u; pc <= 40u; pc += 8u)
                        writeVuInstructionPair(fx.code, pc, 0u, kVuUpperNop);
                    writeVuInstructionPair(fx.code, 48u, makeVuFlagImmediate(0x16u, 10u, 0x080u), kVuUpperNop | 0x40000000u); // [E] FSAND vi10, 0x080
                    writeVuInstructionPair(fx.code, 56u, 0u, kVuUpperNop);
                },
                [](VU1Interpreter &vu, uint8_t *)
                {
                    vu.state().vf[1][0] = -5.0f; vu.state().vf[2][0] = 1.0f;
                },
                false, "FSSET + FMAC + FSAND sticky sign must run in fast/JIT and match reference");

            // 6. Contextual specViReg specialization: 2-caller JALR/JR helper returning to 2 distinct PCs.
            verifyFastJitParity(
                [](Vu1Fixture &fx)
                {
                    auto makeJalr = [](uint8_t linkVi, uint8_t tgtVi) -> uint32_t {
                        return (0x25u << 25) | (static_cast<uint32_t>(linkVi & 0xFu) << 16) | (static_cast<uint32_t>(tgtVi & 0xFu) << 11);
                    };
                    // 0: IADDIU vi4, vi0, 9 (helper at pair 9); 1: JALR vi15, vi4; 2: delay vi2=7;
                    // 3: JALR vi15, vi4; 4: delay vi3=9; 5: [E]; 6: delay;
                    // 9: JR vi15; 10: delay IADDI vi1, vi1, 1
                    writeVuInstructionPair(fx.code, 0u, makeVuIaddiu(4u, 0u, 9), kVuUpperNop);
                    writeVuInstructionPair(fx.code, 8u, makeJalr(15u, 4u), kVuUpperNop);
                    writeVuInstructionPair(fx.code, 16u, makeVuIaddiu(2u, 0u, 7), kVuUpperNop);
                    writeVuInstructionPair(fx.code, 24u, makeJalr(15u, 4u), kVuUpperNop);
                    writeVuInstructionPair(fx.code, 32u, makeVuIaddiu(3u, 0u, 9), kVuUpperNop);
                    writeVuInstructionPair(fx.code, 40u, 0u, kVuUpperNop | 0x40000000u);
                    writeVuInstructionPair(fx.code, 48u, 0u, kVuUpperNop);
                    writeVuInstructionPair(fx.code, 72u, makeVuJr(15u), kVuUpperNop);
                    writeVuInstructionPair(fx.code, 80u, makeVuLowerDirect(0x32u, 1u, 1u, 1u), kVuUpperNop);
                },
                [](VU1Interpreter &, uint8_t *) {},
                false, "2-caller JALR/JR helper must specialize vi15 in fast/JIT and match reference");

            // 7. macProducerUpper subnormal MADD product fallback + normal inline macProducer + inline FMAND/FMEQ/FMOR.
            verifyFastJitParity(
                [](Vu1Fixture &fx)
                {
                    // 0: MADD.x vf3, vf1, vf2 (1.0 + 1e-20 * -1e-20 -> 0x3F7FFFFF, macProducer for pair 4 FMAND)
                    writeVuInstructionPair(fx.code, 0u, 0u, makeVuUpper(0x29u, 0x8u, 2u, 1u, 3u));
                    for (uint32_t pc = 8u; pc <= 24u; pc += 8u)
                        writeVuInstructionPair(fx.code, pc, 0u, kVuUpperNop);
                    // 4: FMAND vi4, vi1 (reads MADD MAC flags, triggering macProducerUpper subnormal fallback)
                    writeVuInstructionPair(fx.code, 32u, makeVuFlagRegister(0x1Au, 4u, 1u), kVuUpperNop);
                    // 5: ADD.x vf4, vf5, vf6 (negative -> MAC sign flag 0x80, normal inline macProducerUpper fast path)
                    writeVuInstructionPair(fx.code, 40u, 0u, makeVuUpper(0x28u, 0x8u, 6u, 5u, 4u));
                    for (uint32_t pc = 48u; pc <= 64u; pc += 8u)
                        writeVuInstructionPair(fx.code, pc, 0u, kVuUpperNop);
                    // 9: FMEQ vi5, vi2; 10: [E] FMOR vi6, vi3
                    writeVuInstructionPair(fx.code, 72u, makeVuFlagRegister(0x18u, 5u, 2u), kVuUpperNop);
                    writeVuInstructionPair(fx.code, 80u, makeVuFlagRegister(0x1Bu, 6u, 3u), kVuUpperNop | 0x40000000u);
                    writeVuInstructionPair(fx.code, 88u, 0u, kVuUpperNop);
                },
                [](VU1Interpreter &vu, uint8_t *)
                {
                    vu.state().acc[0] = 1.0f;
                    vu.state().vf[1][0] = 1.0e-20f;
                    vu.state().vf[2][0] = -1.0e-20f;
                    vu.state().vf[5][0] = -4.0f;
                    vu.state().vf[6][0] = 1.0f;
                    vu.state().vi[1] = 0x080;
                    vu.state().vi[2] = 0x080;
                    vu.state().vi[3] = 0x001;
                },
                false, "subnormal MADD product + FMAND/FMEQ/FMOR must preserve bit-exact parity in fast/JIT");
        });

        tc.Run("VU1 specViReg safely rejects JR targeting another branch delay slot", [](TestCase &t)
        {
            Vu1Fixture fxRef, fxFast;
            t.IsTrue(fxRef.initialize() && fxFast.initialize(), "fixtures should initialize");
            auto loadProg = [](Vu1Fixture &fx)
            {
                auto makeBal = [](uint8_t linkVi, int16_t imm) -> uint32_t {
                    return (0x21u << 25) | (static_cast<uint32_t>(linkVi & 0xFu) << 16) | (static_cast<uint32_t>(imm) & 0x7FFu);
                };
                // Pair 0: BAL vi15 -> pair 5 (helper), link=2; pair 1: delay;
                // pair 2: IADDIU vi15, vi0, 10 (pair 9's delay slot); pair 3: IBNE vi0, vi0, +5 (static edge -> 9, never taken);
                // pair 4: NOP (delay of IBNE); pair 5: JR vi15 (1st returns to 2, 2nd jumps to 10);
                // pair 6: delay IADDIU vi3, vi3, 1; pair 7: [E]; pair 8: delay;
                // pair 9: B +3 (-> 13); pair 10: delay IADDIU vi2, vi0, 11 (targeted by JR!);
                // pair 11: B -5 (-> 7 [E]); pair 12: NOP (delay of 11); pair 13: IADDIU vi4, vi0, 22; pair 14: [E]; pair 15: delay.
                writeVuInstructionPair(fx.code, 0u, makeBal(15u, 4), kVuUpperNop);            // 0 -> 5, link=2
                writeVuInstructionPair(fx.code, 8u, makeVuIaddiu(1u, 0u, 1), kVuUpperNop);    // 1: delay
                writeVuInstructionPair(fx.code, 16u, makeVuIaddiu(15u, 0u, 10), kVuUpperNop); // 2: vi15 = 10
                writeVuInstructionPair(fx.code, 24u, makeVuIbne(0u, 0u, 5), kVuUpperNop);     // 3: static edge -> 9 (never taken)
                writeVuInstructionPair(fx.code, 32u, 0u, kVuUpperNop);                        // 4: delay of IBNE
                writeVuInstructionPair(fx.code, 40u, makeVuJr(15u), kVuUpperNop);             // 5: JR vi15
                writeVuInstructionPair(fx.code, 48u, makeVuIaddiu(3u, 3u, 1), kVuUpperNop);   // 6: delay
                writeVuInstructionPair(fx.code, 56u, 0u, kVuUpperNop | 0x40000000u);          // 7: [E]
                writeVuInstructionPair(fx.code, 64u, 0u, kVuUpperNop);                        // 8: delay
                writeVuInstructionPair(fx.code, 72u, makeVuBranch(3), kVuUpperNop);           // 9: B -> 13
                writeVuInstructionPair(fx.code, 80u, makeVuIaddiu(2u, 0u, 11), kVuUpperNop);  // 10: delay of 9, JR target!
                writeVuInstructionPair(fx.code, 88u, makeVuBranch(-5), kVuUpperNop);          // 11: B -> 7 [E]
                writeVuInstructionPair(fx.code, 96u, 0u, kVuUpperNop);                        // 12: delay of 11
                writeVuInstructionPair(fx.code, 104u, makeVuIaddiu(4u, 0u, 22), kVuUpperNop); // 13: target of 9 (unreached)
                writeVuInstructionPair(fx.code, 112u, 0u, kVuUpperNop | 0x40000000u);         // 14: [E]
                writeVuInstructionPair(fx.code, 120u, 0u, kVuUpperNop);                       // 15: delay
            };
            loadProg(fxRef);
            loadProg(fxFast);
            VU1Interpreter refVu, fastVu;
            refVu.execute(fxRef.code, PS2_VU1_CODE_SIZE, fxRef.data, PS2_VU1_DATA_SIZE, fxRef.gs, &fxRef.mem, 0u, 0u, 0u, 64u);
            fastVu.execute(fxFast.code, PS2_VU1_CODE_SIZE, fxFast.data, PS2_VU1_DATA_SIZE, fxFast.gs, &fxFast.mem, 0u, 0u, 0u, 200u);
            t.Equals(fastVu.state().vi[2], static_cast<uint16_t>(11u), "JR landing on branch delay slot must execute pair 10");
            t.Equals(fastVu.state().vi[2], refVu.state().vi[2], "JR landing on branch delay slot must match reference vi2");
            t.Equals(fastVu.state().vi[3], refVu.state().vi[3], "JR delay slot count must match reference vi3");
            t.Equals(fastVu.state().vi[4], refVu.state().vi[4], "JR landing on branch delay slot must not jump to pair 13");
        });

        tc.Run("VIF1 fast UNPACK handles V4_32 wrap, V3_16 signed/unsigned and V2_8", [](TestCase &t)
        {
            PS2Memory mem;
            t.IsTrue(mem.initialize(), "PS2Memory should initialize");
            uint8_t *vuData = mem.getVU1Data();
            std::memset(vuData, 0, PS2_VU1_DATA_SIZE);

            // 1) V4_32 (cmd 0x6C) num=3 starting at qw 1022 -> writes qw 1022, 1023, 0 (wraps at 1024).
            std::vector<uint32_t> pkt;
            pkt.push_back(makeVifCmd(0x01u, 0u, 0x0101u)); // STCYCL cl=1 wl=1
            pkt.push_back(makeVifCmd(0x6Cu, 3u, 1022u));   // UNPACK V4_32, num=3, addr=1022
            for (uint32_t q = 0u; q < 3u; ++q)
                for (uint32_t c = 0u; c < 4u; ++c)
                    pkt.push_back(0x100u * (q + 1u) + c);
            // 2) V3_16 signed (cmd 0x69, usn=0) + unsigned (usn=1 -> bit14) at qw 10 and 11.
            pkt.push_back(makeVifCmd(0x69u, 1u, 10u));
            pkt.push_back(0x0002FFFEu); // x=-2, y=2
            pkt.push_back(0x0000FFFFu); // z=-1
            pkt.push_back(makeVifCmd(0x69u, 1u, static_cast<uint16_t>(0x4000u | 11u)));
            pkt.push_back(0x0002FFFEu); // x=65534, y=2
            pkt.push_back(0x0000FFFFu); // z=65535
            // 3) V2_8 unsigned (cmd 0x66, usn=1) at qw 12.
            pkt.push_back(makeVifCmd(0x66u, 1u, static_cast<uint16_t>(0x4000u | 12u)));
            pkt.push_back(0x000080FEu); // x=0xFE, y=0x80

            mem.processVIF1Data(reinterpret_cast<const uint8_t *>(pkt.data()),
                                static_cast<uint32_t>(pkt.size() * sizeof(uint32_t)));

            auto readU32At = [&](uint32_t qw, uint32_t lane) {
                uint32_t v = 0u;
                std::memcpy(&v, vuData + (qw * 16u) + (lane * 4u), 4u);
                return v;
            };
            t.Equals(readU32At(1022u, 0u), 0x100u, "V4_32 qw 1022 lane 0");
            t.Equals(readU32At(1023u, 3u), 0x203u, "V4_32 qw 1023 lane 3");
            t.Equals(readU32At(0u, 2u), 0x302u, "V4_32 wrapped qw 0 lane 2");
            t.Equals(readU32At(10u, 0u), 0xFFFFFFFEu, "V3_16 signed extends -2");
            t.Equals(readU32At(10u, 2u), 0xFFFFFFFFu, "V3_16 signed extends -1");
            t.Equals(readU32At(11u, 0u), 0x0000FFFEu, "V3_16 unsigned zero-extends 0xFFFE");
            t.Equals(readU32At(11u, 2u), 0x0000FFFFu, "V3_16 unsigned zero-extends 0xFFFF");
            t.Equals(readU32At(12u, 0u), 0x000000FEu, "V2_8 unsigned zero-extends 0xFE");
            t.Equals(readU32At(12u, 1u), 0x00000080u, "V2_8 unsigned zero-extends 0x80");

            // 4) SSE2 V4_16 (cmd 0x6D) signed/unsigned & V4_8 (cmd 0x6E) signed/unsigned via zero-copy REF+TTE DMA chain.
            const uint32_t refPayloadAddr = 0x120000u;
            const uint32_t tagListAddr = 0x121000u;
            uint8_t *rdram = mem.getRDRAM();
            // Payload 0 (16 bytes): two V4_16 vectors (signed) -> {-1, 2, -32768, 32767} and {0, -2, 100, -100}.
            const int16_t v416[8] = {-1, 2, -32768, 32767, 0, -2, 100, -100};
            std::memcpy(rdram + refPayloadAddr, v416, sizeof(v416));
            // Payload 1 (16 bytes): four V4_8 vectors (signed/unsigned test at qw 22..25).
            const uint8_t v48[16] = {0xFFu, 0x80u, 0x7Fu, 0x01u, 0xFEu, 0x00u, 0x10u, 0x90u,
                                     0x01u, 0x02u, 0x03u, 0x04u, 0x81u, 0x82u, 0x83u, 0x84u};
            std::memcpy(rdram + refPayloadAddr + 16u, v48, sizeof(v48));
            // DMAtag 0: REF (id=3), qwc=1, addr=refPayloadAddr, TTE = [STCYCL 1/1, UNPACK V4_16 signed num=2 @ qw 20]
            const uint64_t tag0Lo = 1ull | (3ull << 28) | (static_cast<uint64_t>(refPayloadAddr) << 32);
            const uint64_t tag0Hi = static_cast<uint64_t>(makeVifCmd(0x01u, 0u, 0x0101u)) |
                                    (static_cast<uint64_t>(makeVifCmd(0x6Du, 2u, 20u)) << 32);
            // DMAtag 1: REF (id=3), qwc=1, addr=refPayloadAddr, TTE = [NOP, UNPACK V4_16 unsigned num=2 @ qw 22]
            const uint64_t tag1Lo = 1ull | (3ull << 28) | (static_cast<uint64_t>(refPayloadAddr) << 32);
            const uint64_t tag1Hi = static_cast<uint64_t>(makeVifCmd(0x6Du, 2u, static_cast<uint16_t>(0x4000u | 22u))) << 32;
            // DMAtag 2: REF (id=3), qwc=1, addr=refPayloadAddr+16, TTE = [NOP, UNPACK V4_8 signed num=2 @ qw 24]
            const uint64_t tag2Lo = 1ull | (3ull << 28) | (static_cast<uint64_t>(refPayloadAddr + 16u) << 32);
            const uint64_t tag2Hi = static_cast<uint64_t>(makeVifCmd(0x6Eu, 2u, 24u)) << 32;
            // DMAtag 3: REFE (id=0), qwc=1, addr=refPayloadAddr+16, TTE = [NOP, UNPACK V4_8 unsigned num=2 @ qw 26]
            const uint64_t tag3Lo = 1ull | (0ull << 28) | (static_cast<uint64_t>(refPayloadAddr + 16u) << 32);
            const uint64_t tag3Hi = static_cast<uint64_t>(makeVifCmd(0x6Eu, 2u, static_cast<uint16_t>(0x4000u | 26u))) << 32;
            std::memcpy(rdram + tagListAddr + 0u, &tag0Lo, 8u);
            std::memcpy(rdram + tagListAddr + 8u, &tag0Hi, 8u);
            std::memcpy(rdram + tagListAddr + 16u, &tag1Lo, 8u);
            std::memcpy(rdram + tagListAddr + 24u, &tag1Hi, 8u);
            std::memcpy(rdram + tagListAddr + 32u, &tag2Lo, 8u);
            std::memcpy(rdram + tagListAddr + 40u, &tag2Hi, 8u);
            std::memcpy(rdram + tagListAddr + 48u, &tag3Lo, 8u);
            std::memcpy(rdram + tagListAddr + 56u, &tag3Hi, 8u);
            mem.writeIORegister(0x10009030u, tagListAddr);
            mem.writeIORegister(0x10009020u, 0u);
            mem.writeIORegister(0x10009000u, 0x145u); // STR=1, TTE=1, MODE=1 (chain), DIR=1

            t.Equals(readU32At(20u, 0u), 0xFFFFFFFFu, "V4_16 signed lane 0 (-1)");
            t.Equals(readU32At(20u, 2u), 0xFFFF8000u, "V4_16 signed lane 2 (-32768)");
            t.Equals(readU32At(20u, 3u), 0x00007FFFu, "V4_16 signed lane 3 (32767)");
            t.Equals(readU32At(22u, 0u), 0x0000FFFFu, "V4_16 unsigned lane 0 (0xFFFF)");
            t.Equals(readU32At(22u, 2u), 0x00008000u, "V4_16 unsigned lane 2 (0x8000)");
            t.Equals(readU32At(24u, 0u), 0xFFFFFFFFu, "V4_8 signed lane 0 (-1)");
            t.Equals(readU32At(24u, 1u), 0xFFFFFF80u, "V4_8 signed lane 1 (-128)");
            t.Equals(readU32At(24u, 2u), 0x0000007Fu, "V4_8 signed lane 2 (+127)");
            t.Equals(readU32At(26u, 0u), 0x000000FFu, "V4_8 unsigned lane 0 (0xFF)");
            t.Equals(readU32At(26u, 1u), 0x00000080u, "V4_8 unsigned lane 1 (0x80)");

            // 5) Identical VIF_MPG re-upload must NOT bump VU1 code generation.
            std::vector<uint32_t> mpgPkt;
            mpgPkt.push_back(makeVifCmd(0x4Au, 2u, 0u)); // MPG num=2 (16 bytes) at addr 0
            mpgPkt.push_back(0x11223344u);
            mpgPkt.push_back(0x55667788u);
            mpgPkt.push_back(0x99AABBCCu);
            mpgPkt.push_back(0xDDEEFF00u);
            mem.processVIF1Data(reinterpret_cast<const uint8_t *>(mpgPkt.data()),
                                static_cast<uint32_t>(mpgPkt.size() * 4u));
            const uint64_t genAfterFirst = mem.getVU1CodeGeneration();
            mem.processVIF1Data(reinterpret_cast<const uint8_t *>(mpgPkt.data()),
                                static_cast<uint32_t>(mpgPkt.size() * 4u));
            t.Equals(mem.getVU1CodeGeneration(), genAfterFirst,
                     "Identical VIF_MPG re-upload must not bump vu1CodeGeneration");

            // 6) VIF_DIRECT PACKED split across 2 non-contiguous REF DMA slices + IRQ bit rollback must deliver intact packet.
            std::vector<std::vector<uint8_t>> capturedGif;
            mem.setGifPacketCallback([&](const uint8_t *d, uint32_t n) {
                capturedGif.emplace_back(d, d + n);
            });
            const uint32_t dirA = 0x122000u;
            const uint32_t dirB = 0x123000u;
            const uint32_t dirTagAddr = 0x124000u;
            // Slice A: [NOP, NOP, NOP, VIF_DIRECT(irq=1, imm=2)] (16B) + GIFtag PACKED NLOOP=1 (16B) = 32B (2 qwords).
            const uint32_t sliceA[8] = {
                0u, 0u, 0u, 0x80000000u | makeVifCmd(0x50u, 0u, 2u),
                0x00008001u, 0x10000000u, 0x0000000Eu, 0x00000000u
            };
            // Slice B: 1 qword A+D payload (16B) at non-contiguous address dirB.
            const uint32_t sliceB[4] = {0x12345678u, 0x9ABCDEF0u, 0x00000000u, 0x00000000u};
            std::memcpy(rdram + dirA, sliceA, sizeof(sliceA));
            std::memcpy(rdram + dirB, sliceB, sizeof(sliceB));
            const uint64_t dt0Lo = 2ull | (3ull << 28) | (static_cast<uint64_t>(dirA) << 32); // REF 2 qw @ dirA
            const uint64_t dt1Lo = 1ull | (0ull << 28) | (static_cast<uint64_t>(dirB) << 32); // REFE 1 qw @ dirB
            const uint64_t zero64 = 0ull;
            std::memcpy(rdram + dirTagAddr + 0u, &dt0Lo, 8u);
            std::memcpy(rdram + dirTagAddr + 8u, &zero64, 8u);
            std::memcpy(rdram + dirTagAddr + 16u, &dt1Lo, 8u);
            std::memcpy(rdram + dirTagAddr + 24u, &zero64, 8u);
            mem.writeIORegister(0x10009030u, dirTagAddr);
            mem.writeIORegister(0x10009020u, 0u);
            mem.writeIORegister(0x10009000u, 0x105u); // STR=1, TTE=0, MODE=1, DIR=1
            t.Equals(capturedGif.size(), size_t(1u),
                     "Split VIF_DIRECT PACKED across 2 non-contiguous DMA slices must emit 1 intact GIF packet");
            if (capturedGif.size() == 1u)
                t.Equals(capturedGif[0].size(), size_t(32u), "Split VIF_DIRECT PACKED packet must contain full 32 bytes");
            t.IsTrue((mem.vif1_regs.stat & (1u << 11)) != 0u, "VIF1 IRQ flag preserved after rollback+tail replay");
        });

        tc.Run("reserved opcodes stop before executing or corrupting state", [](TestCase &t)
        {
            Vu1Fixture fx;
            t.IsTrue(fx.initialize(), "VU1 fixture should initialize");

            writeVuInstructionPair(fx.code, 0u, 0u, 0x30u);
            writeVuInstructionPair(
                fx.code, 8u, makeVuIaddiu(1u, 0u, 7),
                kVuUpperNop);

            VU1Interpreter vu1;
            vu1.execute(fx.code, PS2_VU1_CODE_SIZE,
                        fx.data, PS2_VU1_DATA_SIZE, fx.gs, &fx.mem,
                        0u, 0u, 0u, 8u);

            t.Equals(vu1.state().cycles, static_cast<uint64_t>(0u),
                     "reserved opcode should stop before consuming its issue cycle");
            t.Equals(vu1.state().pc, 0u,
                     "reserved opcode should retain the diagnostic PC");
            t.Equals(vu1.state().vi[1], 0,
                     "instruction following a reserved opcode must not execute");
        });

        tc.Run("VU1 JIT exact-zero OPMSUB/MADD/MSUB cancellation and VF dirty masks match reference", [](TestCase &t)
        {
            auto runProg = [&](uint32_t maxCycles, VU1Interpreter &vuOut)
            {
                Vu1Fixture fx;
                t.IsTrue(fx.initialize(), "VU1 fixture should initialize");
                // Data layout:
                // qw 1: vf1 = {2.0, 3.0, 4.0, 1.0}
                // qw 2: vf2 = {2.0, 3.0, 4.0, 1.0} (parallel -> OPMULA+OPMSUB cancels exact zero on x,y,z!)
                // qw 3: vf3 = {1.0+2^-23, -2.0, 0.5, 1.0}
                // qw 4: vf4 = {1.0-2^-23,  1.0, 2.0, 1.0} (x: float(vf3.x*vf4.x)==1.0 under RZ, exact 1.0-2^-46 != 1.0!)
                // qw 5: vf5 = {1.0,        2.0, -1.0, 1.0} (for MADD/MSUB exact cancellation vs near-cancellation)
                const float d1[4] = {2.0f, 3.0f, 4.0f, 1.0f};
                const float d2[4] = {2.0f, 3.0f, 4.0f, 1.0f};
                const float d3[4] = {std::bit_cast<float>(0x3F800001u), -2.0f, 0.5f, 1.0f};
                const float d4[4] = {std::bit_cast<float>(0x3F7FFFFFu), 1.0f, 2.0f, 1.0f};
                const float d5[4] = {1.0f, 2.0f, -1.0f, 1.0f};
                std::memcpy(fx.data + 16u, d1, 16u);
                std::memcpy(fx.data + 32u, d2, 16u);
                std::memcpy(fx.data + 48u, d3, 16u);
                std::memcpy(fx.data + 64u, d4, 16u);
                std::memcpy(fx.data + 80u, d5, 16u);

                uint32_t pc = 0u;
                auto emit = [&](uint32_t lower, uint32_t upper) {
                    writeVuInstructionPair(fx.code, pc, lower, upper);
                    pc += 8u;
                };
                auto nops = [&](int n) { for (int i = 0; i < n; ++i) emit(0u, kVuUpperNop); };

                // Pre-seed VF registers (including untouched vf20 and partial/untaken vf10, vf12).
                for (int r = 1; r < 32; ++r)
                    for (int c = 0; c < 4; ++c)
                        vuOut.state().vf[r][c] = static_cast<float>(r * 10 + c);

                emit(makeVuFlagImmediate(0x15u, 0u, 0u), kVuUpperNop); // FSSET 0 (clear sticky status for fast path)
                nops(4);
                emit(makeVuIaddiu(9u, 0u, 0xFF), kVuUpperNop);
                emit(makeVuLq(0xFu, 1u, 0u, 1), kVuUpperNop);
                emit(makeVuLq(0xFu, 2u, 0u, 2), kVuUpperNop);
                emit(makeVuLq(0xFu, 3u, 0u, 3), kVuUpperNop);
                emit(makeVuLq(0xFu, 4u, 0u, 4), kVuUpperNop);
                emit(makeVuLq(0xFu, 5u, 0u, 5), kVuUpperNop);
                nops(3);
                // 1) OPMSUB exact-zero cancellation on x, y, z with FMAND + FSAND status checks.
                emit(0u, makeVuUpperSpecial(0x2Eu, 0xEu, 2u, 1u));   // OPMULA.xyz ACC, vf1, vf2
                nops(3);
                emit(0u, makeVuUpper(0x2Eu, 0xEu, 1u, 2u, 6u));      // OPMSUB.xyz vf6, vf2, vf1 -> exact +0
                nops(4);
                emit(makeVuFlagRegister(0x1Au, 1u, 9u), kVuUpperNop);    // FMAND vi1, vi9
                emit(makeVuFlagImmediate(0x16u, 6u, 0x3C0u), kVuUpperNop); // FSAND vi6, 0x3C0
                // 2) MADD exact-zero on y (2 + (-2)*1 = 0) & z (-1 + 0.5*2 = 0), near-cancel on x (MSUB 1 - (1+2^-23)*(1-2^-23)).
                emit(0u, makeVuUpperSpecial(0x28u, 0xFu, 0u, 5u));   // ADDA.xyzw ACC, vf5, vf0
                nops(3);
                emit(0u, makeVuUpper(0x29u, 0xFu, 4u, 3u, 7u));      // MADD.xyzw vf7, vf3, vf4 (y=0, z=0 exact)
                nops(4);
                emit(makeVuFlagRegister(0x1Au, 2u, 9u), kVuUpperNop);    // FMAND vi2, vi9
                emit(makeVuFlagImmediate(0x16u, 3u, 0x3C0u), kVuUpperNop); // FSAND vi3, 0x3C0
                emit(0u, makeVuUpper(0x2Du, 0xFu, 4u, 3u, 8u));      // MSUB.xyzw vf8, vf3, vf4 (x near-cancel: 1 - (1-2^-46) != 0!)
                nops(4);
                emit(makeVuFlagRegister(0x1Au, 4u, 9u), kVuUpperNop);    // FMAND vi4, vi9
                emit(makeVuFlagImmediate(0x16u, 5u, 0x3C0u), kVuUpperNop); // FSAND vi5, 0x3C0
                // 3) Partial write to vf10.xy (must preserve .zw) + skipped branch over write to vf12 (must preserve vf12).
                emit(0u, makeVuUpper(0x28u, 0xCu, 2u, 1u, 10u));     // ADD.xy vf10, vf1, vf2
                emit((0x28u << 25) | 2u, kVuUpperNop);               // IBEQ vi0, vi0, +2 (always taken, skips next pair!)
                emit(0u, kVuUpperNop);
                emit(0u, makeVuUpper(0x28u, 0xFu, 2u, 1u, 12u));     // SKIPPED write to vf12!
                nops(4);
                emit(0u, kVuUpperNop | 0x40000000u);                 // [E]
                emit(0u, kVuUpperNop);

                vuOut.execute(fx.code, PS2_VU1_CODE_SIZE, fx.data, PS2_VU1_DATA_SIZE,
                              fx.gs, &fx.mem, 0u, 0u, 0u, maxCycles);
            };

            VU1Interpreter refVu, fastVu;
            runProg(16383u, refVu);
            const uint64_t jitRuns0 = ps2x::prof::g_counters[ps2x::prof::CntVu1JitRuns].load();
            runProg(16384u, fastVu);
#if defined(_WIN64)
            t.IsTrue(ps2x::prof::g_counters[ps2x::prof::CntVu1JitRuns].load() > jitRuns0,
                     "exact-zero cancellation test must execute via VU1 JIT");
#else
            (void)jitRuns0;
#endif
            for (int r = 1; r < 32; ++r)
            {
                for (int c = 0; c < 4; ++c)
                {
                    t.Equals(std::bit_cast<uint32_t>(fastVu.state().vf[r][c]),
                             std::bit_cast<uint32_t>(refVu.state().vf[r][c]),
                             "VF[" + std::to_string(r) + "][" + std::to_string(c) + "] matches reference");
                }
            }
            for (int i = 1; i <= 6; ++i)
                t.Equals(fastVu.state().vi[i], refVu.state().vi[i],
                         "MAC/STATUS vi[" + std::to_string(i) + "] matches reference");
            t.Equals(std::bit_cast<uint32_t>(fastVu.state().vf[10][2]),
                     std::bit_cast<uint32_t>(102.0f),
                     "partial-dest VF10.z preserved across VF read/write mask");
            t.Equals(std::bit_cast<uint32_t>(fastVu.state().vf[12][0]),
                     std::bit_cast<uint32_t>(120.0f),
                     "skipped-branch VF12 preserved across VF read/write mask");
            t.Equals(std::bit_cast<uint32_t>(fastVu.state().vf[20][3]),
                     std::bit_cast<uint32_t>(203.0f),
                     "untouched VF20 preserved across VF read/write mask");
        });

        tc.Run("VU1 JIT inline near-cancellation (OPMSUB/MADD/MSUB) and subnormal boundary match reference", [](TestCase &t)
        {
            auto runProg = [&](uint32_t maxCycles, VU1Interpreter &vuOut)
            {
                Vu1Fixture fx;
                t.IsTrue(fx.initialize(), "VU1 fixture should initialize");
                // qw 1: non-exact floats whose OPMULA+OPMSUB self-cross yields float +0.0f but negative double residual.
                const float d1[4] = {1.3f, 2.7f, 3.1f, 1.0f};
                // qw 2..4: mixed 4-lane MADD:
                //   x: acc=+(1+2^-22), fs=-(1+2^-23), ft=+(1+2^-23) -> prod_f32=-(1+2^-22), r=+0.0f, exact=-2^-46 (neg near-cancel)
                //   y: acc=-(1+2^-22), fs=+(1+2^-23), ft=+(1+2^-23) -> prod_f32=+(1+2^-22), r=+0.0f, exact=+2^-46 (pos near-cancel)
                //   z: acc=-2.0f, fs=1.0f, ft=2.0f -> exact=0.0 (exact zero)
                //   w: acc=-6.0f (+ vf0.w=1 -> -5.0f), fs=1.0f, ft=1.0f -> r=-4.0f (normal negative)
                const float d2[4] = {-std::bit_cast<float>(0x3F800001u), std::bit_cast<float>(0x3F800001u), 1.0f, 1.0f};
                const float d3[4] = {std::bit_cast<float>(0x3F800001u), std::bit_cast<float>(0x3F800001u), 2.0f, 1.0f};
                const float d4[4] = {std::bit_cast<float>(0x3F800002u), -std::bit_cast<float>(0x3F800002u), -2.0f, -6.0f};
                // qw 5..7: subnormal boundary & true underflow (both must fall back to C++):
                //   x: fs=0x25C00001, ft=0x25AAAAAB -> prod_f32=2^-103 (0x0C000000), exact=2^-103+0.9167*2^-126;
                //      acc=2^-103-2^-127 (0x0BFFFFFF) -> acc-prod_f32=-2^-127 (0x80400000 subnormal!), |exact|=1.4167*2^-126 in [2^-126, 2^-125).
                //   y: true underflow (0 < |exact| < FLT_MIN): acc=2^-126, fs=2^-126*(1+2^-23), ft=1.0f -> U+Z+S.
                const float d5[4] = {std::bit_cast<float>(0x25C00001u), std::bit_cast<float>(0x00800001u), 1.0f, 1.0f};
                const float d6[4] = {std::bit_cast<float>(0x25AAAAABu), 1.0f, 1.0f, 1.0f};
                const float d7[4] = {std::bit_cast<float>(0x0BFFFFFFu), std::bit_cast<float>(0x00800000u), -1.0f, 2.0f};
                std::memcpy(fx.data + 16u, d1, 16u);
                std::memcpy(fx.data + 32u, d2, 16u);
                std::memcpy(fx.data + 48u, d3, 16u);
                std::memcpy(fx.data + 64u, d4, 16u);
                std::memcpy(fx.data + 80u, d5, 16u);
                std::memcpy(fx.data + 96u, d6, 16u);
                std::memcpy(fx.data + 112u, d7, 16u);

                uint32_t pc = 0u;
                auto emit = [&](uint32_t lower, uint32_t upper) {
                    writeVuInstructionPair(fx.code, pc, lower, upper);
                    pc += 8u;
                };
                auto nops = [&](int n) { for (int i = 0; i < n; ++i) emit(0u, kVuUpperNop); };

                emit(makeVuFlagImmediate(0x15u, 0u, 0u), kVuUpperNop); // FSSET 0
                nops(4);
                emit(makeVuIaddiu(9u, 0u, 0xFFFF), kVuUpperNop);
                for (uint8_t r = 1u; r <= 7u; ++r)
                    emit(makeVuLq(0xFu, r, 0u, static_cast<int16_t>(r)), kVuUpperNop);
                nops(3);

                // 1) Real-float OPMULA + OPMSUB self-cross (negative near-cancellation on x, y, z)
                emit(0u, makeVuUpperSpecial(0x2Eu, 0xEu, 1u, 1u));   // OPMULA.xyz ACC, vf1, vf1
                nops(3);
                emit(0u, makeVuUpper(0x2Eu, 0xEu, 1u, 1u, 8u));      // OPMSUB.xyz vf8, vf1, vf1
                nops(4);
                emit(makeVuFlagRegister(0x1Au, 1u, 9u), kVuUpperNop);    // FMAND vi1, vi9
                emit(makeVuFlagImmediate(0x16u, 2u, 0x3C0u), kVuUpperNop); // FSAND vi2, 0x3C0

                // 2) Mixed 4-lane MADD (x=neg near, y=pos near, z=exact zero, w=normal neg)
                emit(makeVuFlagImmediate(0x15u, 0u, 0u), kVuUpperNop); // FSSET 0
                nops(4);
                emit(0u, makeVuUpperSpecial(0x28u, 0xFu, 0u, 4u));   // ADDA.xyzw ACC, vf4, vf0
                nops(3);
                emit(0u, makeVuUpper(0x29u, 0xFu, 3u, 2u, 9u));      // MADD.xyzw vf9, vf2, vf3
                nops(4);
                emit(makeVuFlagRegister(0x1Au, 3u, 9u), kVuUpperNop);    // FMAND vi3, vi9
                emit(makeVuFlagImmediate(0x16u, 4u, 0x3C0u), kVuUpperNop); // FSAND vi4, 0x3C0

                // 3) Subnormal boundary & true underflow MSUB (must fall back and match reference bit-for-bit)
                emit(makeVuFlagImmediate(0x15u, 0u, 0u), kVuUpperNop); // FSSET 0
                nops(4);
                emit(0u, makeVuUpperSpecial(0x28u, 0xFu, 0u, 7u));   // ADDA.xyzw ACC, vf7, vf0
                nops(3);
                emit(0u, makeVuUpper(0x2Du, 0xFu, 6u, 5u, 10u));     // MSUB.xyzw vf10, vf5, vf6
                nops(4);
                emit(makeVuFlagRegister(0x1Au, 5u, 9u), kVuUpperNop);    // FMAND vi5, vi9
                emit(makeVuFlagImmediate(0x16u, 6u, 0x3C0u), kVuUpperNop); // FSAND vi6, 0x3C0

                emit(0u, kVuUpperNop | 0x40000000u);                 // [E]
                emit(0u, kVuUpperNop);

                vuOut.execute(fx.code, PS2_VU1_CODE_SIZE, fx.data, PS2_VU1_DATA_SIZE,
                              fx.gs, &fx.mem, 0u, 0u, 0u, maxCycles);
            };

            VU1Interpreter refVu, fastVu;
            runProg(16383u, refVu);
            const uint64_t jitRuns0 = ps2x::prof::g_counters[ps2x::prof::CntVu1JitRuns].load();
            runProg(16384u, fastVu);
#if defined(_WIN64)
            t.IsTrue(ps2x::prof::g_counters[ps2x::prof::CntVu1JitRuns].load() > jitRuns0,
                     "near-cancellation test must execute via VU1 JIT");
#else
            (void)jitRuns0;
#endif
            for (int r : {8, 9, 10})
            {
                for (int c = 0; c < 4; ++c)
                {
                    t.Equals(std::bit_cast<uint32_t>(fastVu.state().vf[r][c]),
                             std::bit_cast<uint32_t>(refVu.state().vf[r][c]),
                             "near-cancel VF[" + std::to_string(r) + "][" + std::to_string(c) + "] matches reference");
                }
            }
            // Verify expected MAC flags explicitly:
            // vi1 (OPMSUB self-cross): Z=0, S=xyz (0xE0)
            t.Equals(refVu.state().vi[1], 0xE0, "ref OPMSUB self-cross should set S_xyz and clear Z");
            // vi3 (mixed MADD): x=S (0x80), y=none, z=Z (0x02), w=S (0x10) -> 0x92
            t.Equals(refVu.state().vi[3], 0x92, "ref mixed MADD should report x=S, y=0, z=Z, w=S (0x92)");
            // vi5 (subnormal boundary x + true underflow y): x preserves subnormal -2^-127 (0x80400000) with S_x=1/Z_x=0/U_x=0; y sets U_y.
            t.Equals(std::bit_cast<uint32_t>(refVu.state().vf[10][0]), 0x80400000u,
                     "ref MSUB x lane must produce subnormal -2^-127 (0x80400000) to guard [2^-126, 2^-125) threshold");
            t.Equals(refVu.state().vi[5] & 0x0888, 0x0080,
                     "ref MSUB x lane must report S_x=1, Z_x=0, U_x=0 (0x0080)");
            t.IsTrue((refVu.state().vi[5] & 0x0400) != 0, "ref MSUB y lane should set underflow U_y (0x0400)");
            for (int i = 1; i <= 6; ++i)
                t.Equals(fastVu.state().vi[i], refVu.state().vi[i],
                         "near-cancel MAC/STATUS vi[" + std::to_string(i) + "] matches reference");
        });

        tc.Run("VU1 JIT fd==0 binary64 MAC handler covers OPMSUB/MADD/MSUB/SUB/MUL underflow, overflow, subnorm and Inf/NaN", [](TestCase &t)
        {
            auto runProg = [&](uint32_t maxCycles, VU1Interpreter &vuOut)
            {
                Vu1Fixture fx;
                t.IsTrue(fx.initialize(), "VU1 fixture should initialize");
                const float fMax = std::bit_cast<float>(0x7F7FFFFFu);
                const float fMin = std::bit_cast<float>(0x00800000u);      // 2^-126
                const float f2Min = std::bit_cast<float>(0x01000000u);     // 2^-125
                const float fMinNext = std::bit_cast<float>(0x00800001u);  // 2^-126 + 2^-149
                const float posSub = std::bit_cast<float>(0x00000001u);    // +subnormal -> +0.0f
                const float negSub = std::bit_cast<float>(0x80000001u);    // -subnormal -> -0.0f
                const float posInf = std::bit_cast<float>(0x7F800000u);    // +Inf -> +FLT_MAX
                const float negNan = std::bit_cast<float>(0xFFC12345u);    // -NaN -> -FLT_MAX
                const float negZero = std::bit_cast<float>(0x80000000u);

                // qw 1..2: OPMSUB.xyz vf0, vf2, vf1 (acc=0):
                //   x: 0 - (q2.y * q1.z) = 0 - (1e-20 * 1e-20) -> -1e-40 (U|Z|S)
                //   y: 0 - (q2.z * q1.x) = 0 - (-1e-20 * 1e-20) -> +1e-40 (U|Z)
                //   z: 0 - (q2.x * q1.y) = 0 - (1e20 * -1e20) -> +1e40 (O)
                const float q1[4] = {1e-20f, -1e20f, 1e-20f, 1.0f};
                const float q2[4] = {1e20f, 1e-20f, -1e-20f, 1.0f};
                // qw 3..5: MSUB.xyzw vf0, vf3, vf4 with acc=vf5:
                //   x: 2^-125 - 2^-126 * 1.0 = +2^-126 == FLT_MIN (normal, NO Z/U!)
                //   y: -3e38 - 3e38 * 1.0 = -6e38 (O|S)
                //   z: -0.0 - (+0.0) * 1.0 = -0.0 (Z|S, NO U!)
                //   w: +Inf (norm +FLT_MAX) - +FLT_MAX * 1.0 = +0.0 (Z, NO O!)
                const float q3[4] = {fMin, 3e38f, 0.0f, fMax};
                const float q4[4] = {1.0f, 1.0f, 1.0f, 1.0f};
                const float q5[4] = {f2Min, -3e38f, negZero, posInf};
                // qw 6..8: MADD.xyzw vf0, vf6, vf7 with acc=vf8 (subnormal & -NaN inputs):
                //   x: -sub (-0.0) + (-sub * 1.0) = -0.0 (Z|S)
                //   y: +sub (+0.0) + (-NaN * 2.0) = -2*FLT_MAX (O|S)
                //   z: 1.0 + (1e-20 * -1e-20) -> normal positive (0)
                //   w: -1.0 + (1e-20 * 1e-20) -> normal negative (S)
                const float q6[4] = {negSub, negNan, 1e-20f, 1e-20f};
                const float q7[4] = {1.0f, 2.0f, -1e-20f, 1e-20f};
                const float q8[4] = {negSub, posSub, 1.0f, -1.0f};
                // qw 9..10: SUB.xyzw vf0, vf9, vf10:
                //   x: fMin - fMinNext = -2^-149 (U|Z|S)
                //   y: +FLT_MAX - (-FLT_MAX) = +2*FLT_MAX (O)
                //   z: 3.5 - 3.5 = +0.0 (Z)
                //   w: 1.0 - 2.0 = -1.0 (S)
                const float q9[4] = {fMin, fMax, 3.5f, 1.0f};
                const float q10[4] = {fMinNext, -fMax, 3.5f, 2.0f};
                // qw 11..12: MUL.xy vf0, vf11, vf12 (2-lane uDest=0xC, skips hi evalMacPair):
                //   x: 1e-20 * 1e-20 (U|Z)
                //   y: 1e20 * -1e20 (O|S)
                const float q11[4] = {1e-20f, 1e20f, 1.0f, 1.0f};
                const float q12[4] = {1e-20f, -1e20f, 1.0f, 1.0f};
                // qw 13..15: Isolated RZ-saturation overflow (0x7F7FFFFF, exp==254) on z while x,y are normal,
                // plus isolated exp(prod) > exp(r)+20 underflow on z while x,y are normal:
                //   OPMSUB.xyz vf0, vf14, vf13 with acc=vf15:
                //     x: 2.0 - 1.0*1.0 = +1.0 (0)
                //     y: 1.0 - 2.0*1.0 = -1.0 (S_y)
                //     z: 3e38 - (-3e38 * 1.0) = +6e38 (RZ float32 = 0x7F7FFFFF, exp==254 -> MUST set O_z!)
                const float q13[4] = {1.0f, -3e38f, 1.0f, 1.0f};
                const float q14[4] = {1.0f, 1.0f, 2.0f, 1.0f};
                const float q15[4] = {2.0f, 1.0f, 3e38f, 1.0f};
                // qw 16..18: Isolated exp(prod)>exp(r)+20 underflow on z (exp(r)==2, exp(prod)==25 > 22):
                //   fs = 0x0D000001 (2^-101 + 2^-124), ft = 0x3F7FFFFE (1 - 2^-23), acc = 0x0D000000 (2^-101):
                //   RZ(prod) = 2^-101 - 2^-125 -> r = +2^-125 (exp==2), exact = +2^-147 (< FLT_MIN -> U|Z).
                // qw 19..21: Isolated exp(r)==1 underflow on z (exp(prod)==21 <= exp(r)+20==21):
                //   fs = 0x0A800001 (2^-106 + 2^-129), ft = 0x3F7FFFFF (1 - 2^-24), acc = 0x0A800008 (2^-106 + 2^-126):
                //   RZ(prod) = 2^-106 (exp==21) -> r = +2^-126 (exp==1), exact = 2^-126 - 2^-130 + 2^-153 (< FLT_MIN -> U|Z).
                const float q16[4] = {2.0f, 1.0f, std::bit_cast<float>(0x0D000001u), 1.0f};
                const float q17[4] = {1.0f, 2.0f, std::bit_cast<float>(0x3F7FFFFEu), 1.0f};
                const float q18[4] = {5.0f, 1.0f, std::bit_cast<float>(0x0D000000u), 1.0f};
                const float q19[4] = {2.0f, 1.0f, std::bit_cast<float>(0x0A800001u), 1.0f};
                const float q20[4] = {1.0f, 2.0f, std::bit_cast<float>(0x3F7FFFFFu), 1.0f};
                const float q21[4] = {5.0f, 1.0f, std::bit_cast<float>(0x0A800008u), 1.0f};

                const float *qs[21] = {q1, q2, q3, q4, q5, q6, q7, q8, q9, q10, q11, q12,
                                       q13, q14, q15, q16, q17, q18, q19, q20, q21};
                for (int k = 0; k < 21; ++k)
                    std::memcpy(fx.data + (k + 1) * 16u, qs[k], 16u);

                uint32_t pc = 0u;
                auto emit = [&](uint32_t lower, uint32_t upper) {
                    writeVuInstructionPair(fx.code, pc, lower, upper);
                    pc += 8u;
                };
                auto nops = [&](int n) { for (int i = 0; i < n; ++i) emit(0u, kVuUpperNop); };

                for (int k = 1; k <= 21; ++k)
                    emit(makeVuLq(0xFu, static_cast<uint8_t>(k), 0u, static_cast<int16_t>(k)), kVuUpperNop);
                nops(3);

                // 1) OPMSUB.xyz vf0, vf2, vf1 (ACC = 0 via SUBA vf0, vf0) -> FMOR vi1, vi0
                emit(0u, makeVuUpperSpecial(0x2Cu, 0xFu, 0u, 0u)); // SUBA.xyzw ACC, vf0, vf0 -> 0
                nops(3);
                emit(0u, makeVuUpper(0x2Eu, 0xEu, 1u, 2u, 0u));    // OPMSUB.xyz vf0, vf2, vf1
                nops(4);
                emit(makeVuFlagRegister(0x1Bu, 1u, 0u), kVuUpperNop); // FMOR vi1, vi0

                // 2) MSUB.xyzw vf0, vf3, vf4 (ACC = vf5 via SUBAx with vf0.x == +0.0, preserving -0.0) -> FMOR vi2, vi0
                emit(0u, makeVuUpperSpecial(0x04u, 0xFu, 0u, 5u)); // SUBAx.xyzw ACC, vf5, vf0x
                nops(3);
                emit(0u, makeVuUpper(0x2Du, 0xFu, 4u, 3u, 0u));    // MSUB.xyzw vf0, vf3, vf4
                nops(4);
                emit(makeVuFlagRegister(0x1Bu, 2u, 0u), kVuUpperNop); // FMOR vi2, vi0

                // 3) MADD.xyzw vf0, vf6, vf7 (ACC = vf8 via SUBAx with vf0.x == +0.0, preserving -0.0) -> FMOR vi3, vi0
                emit(0u, makeVuUpperSpecial(0x04u, 0xFu, 0u, 8u)); // SUBAx.xyzw ACC, vf8, vf0x
                nops(3);
                emit(0u, makeVuUpper(0x29u, 0xFu, 7u, 6u, 0u));    // MADD.xyzw vf0, vf6, vf7
                nops(4);
                emit(makeVuFlagRegister(0x1Bu, 3u, 0u), kVuUpperNop); // FMOR vi3, vi0

                // 4) SUB.xyzw vf0, vf9, vf10 -> FMOR vi4, vi0
                emit(0u, makeVuUpper(0x2Cu, 0xFu, 10u, 9u, 0u));   // SUB.xyzw vf0, vf9, vf10
                nops(4);
                emit(makeVuFlagRegister(0x1Bu, 4u, 0u), kVuUpperNop); // FMOR vi4, vi0

                // 5) MUL.xy vf0, vf11, vf12 -> FMOR vi5, vi0
                emit(0u, makeVuUpper(0x2Au, 0xCu, 12u, 11u, 0u));  // MUL.xy vf0, vf11, vf12
                nops(4);
                emit(makeVuFlagRegister(0x1Bu, 5u, 0u), kVuUpperNop); // FMOR vi5, vi0

                // 6) Isolated RZ-saturation overflow (0x7F7FFFFF, exp==254) on z while x,y are normal -> FMOR vi6, vi0
                emit(0u, makeVuUpperSpecial(0x04u, 0xFu, 0u, 15u)); // SUBAx.xyzw ACC, vf15, vf0x
                nops(3);
                emit(0u, makeVuUpper(0x2Eu, 0xEu, 13u, 14u, 0u));   // OPMSUB.xyz vf0, vf14, vf13
                nops(4);
                emit(makeVuFlagRegister(0x1Bu, 6u, 0u), kVuUpperNop); // FMOR vi6, vi0

                // 7) Isolated exp(prod)>exp(r)+20 underflow on z (exp(r)==2, exp(prod)==25) -> FMOR vi7, vi0
                emit(0u, makeVuUpperSpecial(0x04u, 0xFu, 0u, 18u)); // SUBAx.xyzw ACC, vf18, vf0x
                nops(3);
                emit(0u, makeVuUpper(0x2Du, 0xEu, 17u, 16u, 0u));   // MSUB.xyz vf0, vf16, vf17
                nops(4);
                emit(makeVuFlagRegister(0x1Bu, 7u, 0u), kVuUpperNop); // FMOR vi7, vi0

                // 8) Isolated exp(r)==1 underflow on z (exp(prod)==21 <= exp(r)+20) -> FMOR vi8, vi0
                emit(0u, makeVuUpperSpecial(0x04u, 0xFu, 0u, 21u)); // SUBAx.xyzw ACC, vf21, vf0x
                nops(3);
                emit(0u, makeVuUpper(0x2Du, 0xEu, 20u, 19u, 0u));   // MSUB.xyz vf0, vf19, vf20
                nops(4);
                emit(makeVuFlagRegister(0x1Bu, 8u, 0u), kVuUpperNop); // FMOR vi8, vi0

                // 9) Non-producer fd==0 FMAC: must remain collapsed to FU_NOP and never corrupt vf0 ({0,0,0,1}).
                emit(0u, makeVuUpper(0x28u, 0xFu, 4u, 3u, 0u));    // ADD.xyzw vf0, vf3, vf4 (not a MAC producer)
                nops(4);

                emit(0u, kVuUpperNop | 0x40000000u); // [E]
                emit(0u, kVuUpperNop);

                vuOut.execute(fx.code, PS2_VU1_CODE_SIZE, fx.data, PS2_VU1_DATA_SIZE,
                              fx.gs, &fx.mem, 0u, 0u, 0u, maxCycles);
            };

            VU1Interpreter refVu, fastVu;
            runProg(16383u, refVu);
            const uint64_t jitRuns0 = ps2x::prof::g_counters[ps2x::prof::CntVu1JitRuns].load();
            const uint64_t fb0 = ps2x::prof::g_counters[ps2x::prof::CntVu1ProducerFallback].load();
            runProg(16384u, fastVu);
#if defined(_WIN64)
            t.IsTrue(ps2x::prof::g_counters[ps2x::prof::CntVu1JitRuns].load() > jitRuns0,
                     "fd==0 binary64 MAC test must execute via VU1 JIT");
            t.Equals(ps2x::prof::g_counters[ps2x::prof::CntVu1ProducerFallback].load() - fb0, uint64_t{0},
                     "fd==0 binary64 MAC test must run 100% inline in JIT with zero C++ producer fallbacks");
#else
            (void)jitRuns0;
            (void)fb0;
#endif
            for (int c = 0; c < 4; ++c)
                t.Equals(std::bit_cast<uint32_t>(fastVu.state().vf[0][c]),
                         std::bit_cast<uint32_t>(c == 3 ? 1.0f : 0.0f),
                         "vf[0][" + std::to_string(c) + "] must stay immutable {0,0,0,1}");
            // Explicit sanity checks on reference 16-bit MAC values (Z=0..3, S=4..7, U=8..11, O=12..15):
            // vi1 (OPMSUB.xyz): x=U|Z|S (0x0888), y=U|Z (0x0404), z=O (0x2000) -> 0x2C8C
            t.Equals(static_cast<uint16_t>(refVu.state().vi[1]), uint16_t{0x2C8Cu}, "ref OPMSUB.xyz vf0 MAC flags");
            // vi2 (MSUB.xyzw): x=0, y=O|S (0x4040), z=Z|S (0x0022), w=Z (0x0001) -> 0x4063
            t.Equals(static_cast<uint16_t>(refVu.state().vi[2]), uint16_t{0x4063u}, "ref MSUB.xyzw vf0 MAC flags");
            // vi3 (MADD.xyzw): x=Z|S (0x0088), y=O|S (0x4040), z=0, w=S (0x0010) -> 0x40D8
            t.Equals(static_cast<uint16_t>(refVu.state().vi[3]), uint16_t{0x40D8u}, "ref MADD.xyzw vf0 MAC flags");
            // vi4 (SUB.xyzw): x=U|Z|S (0x0888), y=O (0x4000), z=Z (0x0002), w=S (0x0010) -> 0x489A
            t.Equals(static_cast<uint16_t>(refVu.state().vi[4]), uint16_t{0x489Au}, "ref SUB.xyzw vf0 MAC flags");
            // vi5 (MUL.xy): x=U|Z (0x0808), y=O|S (0x4040) -> 0x4848
            t.Equals(static_cast<uint16_t>(refVu.state().vi[5]), uint16_t{0x4848u}, "ref MUL.xy vf0 MAC flags");
            // vi6 (OPMSUB.xyz RZ-saturated overflow on z): x=0, y=S (0x0040), z=O (0x2000) -> 0x2040
            t.Equals(static_cast<uint16_t>(refVu.state().vi[6]), uint16_t{0x2040u}, "ref isolated RZ-saturation OPMSUB.xyz MAC flags");
            // vi7 (MSUB.xyz exp(r)==2, exp(prod)>exp(r)+20 underflow on z): x=0, y=S (0x0040), z=U|Z (0x0202) -> 0x0242
            t.Equals(static_cast<uint16_t>(refVu.state().vi[7]), uint16_t{0x0242u}, "ref isolated exp-gap underflow MSUB.xyz MAC flags");
            // vi8 (MSUB.xyz exp(r)==1, exp(prod)<=exp(r)+20 underflow on z): x=0, y=S (0x0040), z=U|Z (0x0202) -> 0x0242
            t.Equals(static_cast<uint16_t>(refVu.state().vi[8]), uint16_t{0x0242u}, "ref isolated exp(r)==1 underflow MSUB.xyz MAC flags");

            for (int i = 1; i <= 8; ++i)
                t.Equals(static_cast<uint16_t>(fastVu.state().vi[i]), static_cast<uint16_t>(refVu.state().vi[i]),
                         "fd==0 binary64 MAC vi[" + std::to_string(i) + "] must match reference bit-for-bit");
        });
    });
}
