#include "MiniTest.h"
#include "runtime/ps2_memory.h"
#include "ps2_runtime.h"
#include "ps2_stubs.h"
#include "ps2_syscalls.h"
#include "runtime/gs/gs_frontend.h"
#include "runtime/gs/gs_cpu_backend.h"
#include "runtime/gs/gs_vulkan_backend.h"
#include "runtime/gs/gs_vulkan_hw.h"
#include "runtime/gs/gs_hw_key.h"
#include "runtime/ee_scheduler.h"
#include "runtime/gs/ps2_gs_common.h"
#include "runtime/gs/ps2_gs_memory.h"
#include "runtime/gs/ps2_gs_psmct16.h"
#include "runtime/gs/ps2_gs_psmct32.h"
#include "runtime/gs/ps2_gs_psmt4.h"
#include "runtime/gs/ps2_gs_psmt8.h"
#include "Stubs/Helpers/Support.h"
#include "Stubs/GS.h"
#include "ps2_prof.h"
#include "ps2x/state_archive.h"
#include "ps2_postprocess.h"

#include <vulkan/vulkan.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <cstring>
#include <map>
#include <utility>
#include <thread>
#include <memory>
#include <vector>

using namespace ps2_syscalls;

namespace
{
    std::atomic<uint32_t> g_gsSyncCallbackHits{0u};
    std::atomic<uint32_t> g_gsSyncCallbackLastTick{0u};
    std::atomic<int32_t> g_gsSyncFirstField{-1};
    std::atomic<int32_t> g_gsSyncSecondField{-1};
    std::atomic<uint32_t> g_gsSyncCallbackSp{0u};
    std::atomic<uint32_t> g_gsSyncCallbackGp{0u};
    std::atomic<uint32_t> g_gsSyncCallbackPrevious{0u};

    constexpr uint32_t kGsSyncWait0Pc = 0x0011F000u;
    constexpr uint32_t kGsSyncResume0Pc = 0x0011F010u;
    constexpr uint32_t kGsSyncWait1Pc = 0x0011F020u;
    constexpr uint32_t kGsSyncResume1Pc = 0x0011F030u;
    constexpr uint32_t kGsCallbackMainPc = 0x0011F040u;
    constexpr uint32_t kGsCallbackResumePc = 0x0011F050u;
    constexpr uint32_t kGsCallbackPc = 0x00120000u;
    constexpr uint32_t kGsCallbackGp = 0x0036A7F0u;
    constexpr uint32_t kGsCallbackCallerSp = 0x00123450u;

    static_assert(sizeof(GsImageMem) == 12, "GsImageMem size mismatch");

    void setRegU32(R5900Context &ctx, int reg, uint32_t value)
    {
        ctx.r[reg] = _mm_set_epi64x(0, static_cast<int64_t>(value));
    }

    void setRegU64(R5900Context &ctx, int reg, uint64_t value)
    {
        ctx.r[reg] = _mm_set_epi64x(0, static_cast<int64_t>(value));
    }

    uint32_t getRegU32Test(const R5900Context &ctx, int reg)
    {
        return ::getRegU32(&ctx, reg);
    }

    uint64_t getReturnU64(const R5900Context &ctx)
    {
        const uint64_t lo = static_cast<uint64_t>(getRegU32Test(ctx, 2));
        const uint64_t hi = static_cast<uint64_t>(getRegU32Test(ctx, 3));
        return lo | (hi << 32);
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

    void appendU64(std::vector<uint8_t> &dst, uint64_t value)
    {
        const size_t pos = dst.size();
        dst.resize(pos + sizeof(uint64_t));
        std::memcpy(dst.data() + pos, &value, sizeof(uint64_t));
    }

    void appendGifAd(std::vector<uint8_t> &dst, uint64_t value, uint64_t reg)
    {
        appendU64(dst, value);
        appendU64(dst, reg);
    }

    template <typename Predicate>
    bool waitUntil(Predicate pred, std::chrono::milliseconds timeout)
    {
        const auto deadline = std::chrono::steady_clock::now() + timeout;
        while (std::chrono::steady_clock::now() < deadline)
        {
            if (pred())
            {
                return true;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }

        return pred();
    }

    void testGsSyncVCallback(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        (void)rdram;
        (void)runtime;

        g_gsSyncCallbackLastTick.store(getRegU32(ctx, 4), std::memory_order_relaxed);
        g_gsSyncCallbackSp.store(getRegU32(ctx, 29), std::memory_order_relaxed);
        g_gsSyncCallbackGp.store(getRegU32(ctx, 28), std::memory_order_relaxed);
        g_gsSyncCallbackHits.fetch_add(1u, std::memory_order_relaxed);
        ctx->pc = 0u;
    }

    void testGsSyncWait0(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        ctx->pc = kGsSyncResume0Pc;
        ps2_stubs::sceGsSyncV(rdram, ctx, runtime);
    }

    void testGsSyncResume0(uint8_t *, R5900Context *ctx, PS2Runtime *)
    {
        g_gsSyncFirstField.store(static_cast<int32_t>(getRegU32(ctx, 2)), std::memory_order_release);
        ctx->pc = kGsSyncWait1Pc;
    }

    void testGsSyncWait1(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        ctx->pc = kGsSyncResume1Pc;
        ps2_stubs::sceGsSyncV(rdram, ctx, runtime);
    }

    void testGsSyncResume1(uint8_t *, R5900Context *ctx, PS2Runtime *runtime)
    {
        g_gsSyncSecondField.store(static_cast<int32_t>(getRegU32(ctx, 2)), std::memory_order_release);
        ctx->pc = 0u;
        runtime->requestStop();
    }

    void testGsCallbackMain(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        setRegU32(*ctx, 4, kGsCallbackPc);
        setRegU32(*ctx, 28, kGsCallbackGp);
        setRegU32(*ctx, 29, kGsCallbackCallerSp);
        ctx->pc = kGsCallbackResumePc;
        ps2_stubs::sceGsSyncVCallback(rdram, ctx, runtime);
        g_gsSyncCallbackPrevious.store(getRegU32(ctx, 2), std::memory_order_release);
        ps2_syscalls::WaitVSyncTick(rdram, ctx, runtime, -1);
    }

    void testGsCallbackResume(uint8_t *, R5900Context *ctx, PS2Runtime *runtime)
    {
        ctx->pc = 0u;
        runtime->requestStop();
    }

    constexpr uint32_t kVSyncNoCbWaitPc = 0x00120100u;
    constexpr uint32_t kVSyncNoCbDonePc = 0x00120110u;
    constexpr uint32_t kVSyncCbMainPc = 0x00120120u;
    constexpr uint32_t kVSyncCbFnPc = 0x00120130u;
    constexpr uint32_t kVSyncCbAfterPc = 0x00120140u;
    constexpr uint32_t kVSyncCbAfterClearPc = 0x00120150u;

    struct VSyncGateTrace
    {
        std::atomic<uint64_t> noCbCurrent{0};
        std::atomic<uint64_t> noCbPresentable{0};
        std::atomic<uint64_t> inCbCurrent{0};
        std::atomic<uint64_t> inCbPresentable{0};
        std::atomic<uint64_t> afterCbCurrent{0};
        std::atomic<uint64_t> afterCbPresentable{0};
        std::atomic<uint64_t> afterClearCurrent{0};
        std::atomic<uint64_t> afterClearPresentable{0};
    };
    VSyncGateTrace g_vsyncGateTrace;

    void testVSyncNoCbWait(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        ctx->pc = kVSyncNoCbDonePc;
        ps2_syscalls::WaitVSyncTick(rdram, ctx, runtime, -1);
    }

    void testVSyncNoCbDone(uint8_t *, R5900Context *ctx, PS2Runtime *runtime)
    {
        g_vsyncGateTrace.noCbCurrent.store(runtime->eeScheduler().currentVSyncTick(), std::memory_order_release);
        g_vsyncGateTrace.noCbPresentable.store(runtime->eeScheduler().presentableVSyncTick(), std::memory_order_release);
        ctx->pc = 0u;
        runtime->requestStop();
    }

    void testVSyncCbFn(uint8_t *, R5900Context *ctx, PS2Runtime *runtime)
    {
        g_vsyncGateTrace.inCbCurrent.store(runtime->eeScheduler().currentVSyncTick(), std::memory_order_release);
        g_vsyncGateTrace.inCbPresentable.store(runtime->eeScheduler().presentableVSyncTick(), std::memory_order_release);
        ctx->pc = 0u;
    }

    void testVSyncCbMain(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        setRegU32(*ctx, 4, kVSyncCbFnPc);
        setRegU32(*ctx, 28, kGsCallbackGp);
        setRegU32(*ctx, 29, kGsCallbackCallerSp);
        ps2_stubs::sceGsSyncVCallback(rdram, ctx, runtime);
        ctx->pc = kVSyncCbAfterPc;
        ps2_syscalls::WaitVSyncTick(rdram, ctx, runtime, -1);
    }

    void testVSyncCbAfter(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        g_vsyncGateTrace.afterCbCurrent.store(runtime->eeScheduler().currentVSyncTick(), std::memory_order_release);
        g_vsyncGateTrace.afterCbPresentable.store(runtime->eeScheduler().presentableVSyncTick(), std::memory_order_release);
        setRegU32(*ctx, 4, 0u);
        ps2_stubs::sceGsSyncVCallback(rdram, ctx, runtime);
        ctx->pc = kVSyncCbAfterClearPc;
        ps2_syscalls::WaitVSyncTick(rdram, ctx, runtime, -1);
    }

    void testVSyncCbAfterClear(uint8_t *, R5900Context *ctx, PS2Runtime *runtime)
    {
        g_vsyncGateTrace.afterClearCurrent.store(runtime->eeScheduler().currentVSyncTick(), std::memory_order_release);
        g_vsyncGateTrace.afterClearPresentable.store(runtime->eeScheduler().presentableVSyncTick(), std::memory_order_release);
        ctx->pc = 0u;
        runtime->requestStop();
    }

    struct NullRasterBackend : GSRasterBackend
    {
        void Initialize(uint8_t *, uint32_t) override {}
        void Reset() override {}
        void Submit(const GSPrimitiveBatch &) override {}
        void LoadClut(const GSTex0Reg &, const GSTexClutReg &) override {}
        void BeginTransfer(const GSTransferCommand &) override {}
        void UploadImage(const uint8_t *, uint32_t) override {}
        void Flush() override {}
        void TextureFlush() override {}
        void Sync(GSSyncReason) override {}
        bool ClearFramebuffer(const GSContext &, uint32_t) override { return true; }
        uint32_t ConsumeLocalToHostBytes(uint8_t *, uint32_t) override { return 0u; }
        uint32_t ReadVram(uint32_t, uint32_t, uint32_t, uint32_t, uint32_t) const override { return 0u; }
        void WriteVram(uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t) override {}
        void SnapshotVram(std::vector<uint8_t> &) const override {}
        GSTransferSnapshot GetTransferSnapshot() const override { return {}; }
        PresentationFrame Present(const GSPresentationRequest &) override { return {}; }
    };

    void writeGsImageTest(uint8_t *rdram, uint32_t addr, const GsImageMem &image)
    {
        std::memcpy(rdram + addr, &image, sizeof(image));
    }

    void writeGsImageTest(std::vector<uint8_t> &rdram, uint32_t addr, const GsImageMem &image)
    {
        writeGsImageTest(rdram.data(), addr, image);
    }

    void writePSMT4Texel(std::vector<uint8_t> &vram, uint32_t tbp, uint32_t tbw, uint32_t x, uint32_t y, uint8_t index)
    {
        const uint32_t nibbleAddr = GSPSMT4::addrPSMT4(tbp, tbw, x, y);
        const uint32_t byteOff = nibbleAddr >> 1;
        uint8_t &packed = vram[byteOff];
        if ((nibbleAddr & 1u) != 0u)
        {
            packed = static_cast<uint8_t>((packed & 0x0Fu) | ((index & 0x0Fu) << 4));
        }
        else
        {
            packed = static_cast<uint8_t>((packed & 0xF0u) | (index & 0x0Fu));
        }
    }

    uint32_t referenceAddrPSMT4(uint32_t block, uint32_t width, uint32_t x, uint32_t y)
    {
        static constexpr uint8_t kBlockTable4[8][4] = {
            {0, 2, 8, 10},
            {1, 3, 9, 11},
            {4, 6, 12, 14},
            {5, 7, 13, 15},
            {16, 18, 24, 26},
            {17, 19, 25, 27},
            {20, 22, 28, 30},
            {21, 23, 29, 31},
        };

        static constexpr uint16_t kColumnTable4[16][32] = {
            {0, 8, 32, 40, 64, 72, 96, 104, 2, 10, 34, 42, 66, 74, 98, 106, 4, 12, 36, 44, 68, 76, 100, 108, 6, 14, 38, 46, 70, 78, 102, 110},
            {16, 24, 48, 56, 80, 88, 112, 120, 18, 26, 50, 58, 82, 90, 114, 122, 20, 28, 52, 60, 84, 92, 116, 124, 22, 30, 54, 62, 86, 94, 118, 126},
            {65, 73, 97, 105, 1, 9, 33, 41, 67, 75, 99, 107, 3, 11, 35, 43, 69, 77, 101, 109, 5, 13, 37, 45, 71, 79, 103, 111, 7, 15, 39, 47},
            {81, 89, 113, 121, 17, 25, 49, 57, 83, 91, 115, 123, 19, 27, 51, 59, 85, 93, 117, 125, 21, 29, 53, 61, 87, 95, 119, 127, 23, 31, 55, 63},
            {192, 200, 224, 232, 128, 136, 160, 168, 194, 202, 226, 234, 130, 138, 162, 170, 196, 204, 228, 236, 132, 140, 164, 172, 198, 206, 230, 238, 134, 142, 166, 174},
            {208, 216, 240, 248, 144, 152, 176, 184, 210, 218, 242, 250, 146, 154, 178, 186, 212, 220, 244, 252, 148, 156, 180, 188, 214, 222, 246, 254, 150, 158, 182, 190},
            {129, 137, 161, 169, 193, 201, 225, 233, 131, 139, 163, 171, 195, 203, 227, 235, 133, 141, 165, 173, 197, 205, 229, 237, 135, 143, 167, 175, 199, 207, 231, 239},
            {145, 153, 177, 185, 209, 217, 241, 249, 147, 155, 179, 187, 211, 219, 243, 251, 149, 157, 181, 189, 213, 221, 245, 253, 151, 159, 183, 191, 215, 223, 247, 255},
            {256, 264, 288, 296, 320, 328, 352, 360, 258, 266, 290, 298, 322, 330, 354, 362, 260, 268, 292, 300, 324, 332, 356, 364, 262, 270, 294, 302, 326, 334, 358, 366},
            {272, 280, 304, 312, 336, 344, 368, 376, 274, 282, 306, 314, 338, 346, 370, 378, 276, 284, 308, 316, 340, 348, 372, 380, 278, 286, 310, 318, 342, 350, 374, 382},
            {321, 329, 353, 361, 257, 265, 289, 297, 323, 331, 355, 363, 259, 267, 291, 299, 325, 333, 357, 365, 261, 269, 293, 301, 327, 335, 359, 367, 263, 271, 295, 303},
            {337, 345, 369, 377, 273, 281, 305, 313, 339, 347, 371, 379, 275, 283, 307, 315, 341, 349, 373, 381, 277, 285, 309, 317, 343, 351, 375, 383, 279, 287, 311, 319},
            {448, 456, 480, 488, 384, 392, 416, 424, 450, 458, 482, 490, 386, 394, 418, 426, 452, 460, 484, 492, 388, 396, 420, 428, 454, 462, 486, 494, 390, 398, 422, 430},
            {464, 472, 496, 504, 400, 408, 432, 440, 466, 474, 498, 506, 402, 410, 434, 442, 468, 476, 500, 508, 404, 412, 436, 444, 470, 478, 502, 510, 406, 414, 438, 446},
            {385, 393, 417, 425, 449, 457, 481, 489, 387, 395, 419, 427, 451, 459, 483, 491, 389, 397, 421, 429, 453, 461, 485, 493, 391, 399, 423, 431, 455, 463, 487, 495},
            {401, 409, 433, 441, 465, 473, 497, 505, 403, 411, 435, 443, 467, 475, 499, 507, 405, 413, 437, 445, 469, 477, 501, 509, 407, 415, 439, 447, 471, 479, 503, 511},
        };

        const uint32_t pagesPerRow = ((width >> 1u) != 0u) ? (width >> 1u) : 1u;
        const uint32_t page = (block >> 5u) + (y >> 7u) * pagesPerRow + (x >> 7u);
        const uint32_t blockId = (block & 0x1Fu) + kBlockTable4[(y >> 4u) & 7u][(x >> 5u) & 3u];
        const uint32_t pageOffset = (blockId >> 5u) << 14u;
        const uint32_t localBlock = blockId & 0x1Fu;
        return (page << 14u) + pageOffset + localBlock * 512u + kColumnTable4[y & 0x0Fu][x & 0x1Fu];
    }

    void writeReferencePSMT4Texel(std::vector<uint8_t> &vram, uint32_t tbp, uint32_t tbw, uint32_t x, uint32_t y, uint8_t index)
    {
        const uint32_t nibbleAddr = referenceAddrPSMT4(tbp, tbw, x, y);
        const uint32_t byteOff = nibbleAddr >> 1;
        uint8_t &packed = vram[byteOff];
        if ((nibbleAddr & 1u) != 0u)
        {
            packed = static_cast<uint8_t>((packed & 0x0Fu) | ((index & 0x0Fu) << 4));
        }
        else
        {
            packed = static_cast<uint8_t>((packed & 0xF0u) | (index & 0x0Fu));
        }
    }

    uint32_t referenceAddrPSMT8(uint32_t block, uint32_t width, uint32_t x, uint32_t y)
    {
        static constexpr uint8_t kBlockTable8[4][8] = {
            {0, 1, 4, 5, 16, 17, 20, 21},
            {2, 3, 6, 7, 18, 19, 22, 23},
            {8, 9, 12, 13, 24, 25, 28, 29},
            {10, 11, 14, 15, 26, 27, 30, 31},
        };

        static constexpr uint8_t kColumnTable8[16][16] = {
            {0, 4, 16, 20, 32, 36, 48, 52, 2, 6, 18, 22, 34, 38, 50, 54},
            {8, 12, 24, 28, 40, 44, 56, 60, 10, 14, 26, 30, 42, 46, 58, 62},
            {33, 37, 49, 53, 1, 5, 17, 21, 35, 39, 51, 55, 3, 7, 19, 23},
            {41, 45, 57, 61, 9, 13, 25, 29, 43, 47, 59, 63, 11, 15, 27, 31},
            {96, 100, 112, 116, 64, 68, 80, 84, 98, 102, 114, 118, 66, 70, 82, 86},
            {104, 108, 120, 124, 72, 76, 88, 92, 106, 110, 122, 126, 74, 78, 90, 94},
            {65, 69, 81, 85, 97, 101, 113, 117, 67, 71, 83, 87, 99, 103, 115, 119},
            {73, 77, 89, 93, 105, 109, 121, 125, 75, 79, 91, 95, 107, 111, 123, 127},
            {128, 132, 144, 148, 160, 164, 176, 180, 130, 134, 146, 150, 162, 166, 178, 182},
            {136, 140, 152, 156, 168, 172, 184, 188, 138, 142, 154, 158, 170, 174, 186, 190},
            {161, 165, 177, 181, 129, 133, 145, 149, 163, 167, 179, 183, 131, 135, 147, 151},
            {169, 173, 185, 189, 137, 141, 153, 157, 171, 175, 187, 191, 139, 143, 155, 159},
            {224, 228, 240, 244, 192, 196, 208, 212, 226, 230, 242, 246, 194, 198, 210, 214},
            {232, 236, 248, 252, 200, 204, 216, 220, 234, 238, 250, 254, 202, 206, 218, 222},
            {193, 197, 209, 213, 225, 229, 241, 245, 195, 199, 211, 215, 227, 231, 243, 247},
            {201, 205, 217, 221, 233, 237, 249, 253, 203, 207, 219, 223, 235, 239, 251, 255},
        };

        const uint32_t pagesPerRow = ((width >> 1u) != 0u) ? (width >> 1u) : 1u;
        const uint32_t page = (block >> 5u) + (y >> 6u) * pagesPerRow + (x >> 7u);
        const uint32_t blockId = (block & 0x1Fu) + kBlockTable8[(y >> 4u) & 3u][(x >> 4u) & 7u];
        const uint32_t pageOffset = (blockId >> 5u) << 13u;
        const uint32_t localBlock = blockId & 0x1Fu;
        return (page << 13u) + pageOffset + localBlock * 256u + kColumnTable8[y & 0x0Fu][x & 0x0Fu];
    }

    uint32_t referenceAddrPSMCT32(uint32_t block, uint32_t width, uint32_t x, uint32_t y)
    {
        static constexpr uint8_t kBlockTable32[4][8] = {
            {0, 1, 4, 5, 16, 17, 20, 21},
            {2, 3, 6, 7, 18, 19, 22, 23},
            {8, 9, 12, 13, 24, 25, 28, 29},
            {10, 11, 14, 15, 26, 27, 30, 31},
        };

        static constexpr uint8_t kColumnTable32[8][8] = {
            {0, 1, 4, 5, 8, 9, 12, 13},
            {2, 3, 6, 7, 10, 11, 14, 15},
            {16, 17, 20, 21, 24, 25, 28, 29},
            {18, 19, 22, 23, 26, 27, 30, 31},
            {32, 33, 36, 37, 40, 41, 44, 45},
            {34, 35, 38, 39, 42, 43, 46, 47},
            {48, 49, 52, 53, 56, 57, 60, 61},
            {50, 51, 54, 55, 58, 59, 62, 63},
        };

        const uint32_t pagesPerRow = (width != 0u) ? width : 1u;
        const uint32_t page = (block >> 5u) + (y >> 5u) * pagesPerRow + (x >> 6u);
        const uint32_t blockId = (block & 0x1Fu) + kBlockTable32[(y >> 3u) & 3u][(x >> 3u) & 7u];
        const uint32_t pageOffset = (blockId >> 5u) << 13u;
        const uint32_t localBlock = blockId & 0x1Fu;
        return (page << 13u) + pageOffset + localBlock * 256u +
               static_cast<uint32_t>(kColumnTable32[y & 0x7u][x & 0x7u]) * 4u;
    }

    void writeReferencePSMCT32Pixel(std::vector<uint8_t> &vram,
                                    uint32_t fbp,
                                    uint32_t fbw,
                                    uint32_t x,
                                    uint32_t y,
                                    uint32_t pixel)
    {
        const uint32_t off = referenceAddrPSMCT32(fbp, (fbw != 0u) ? fbw : 1u, x, y);
        std::memcpy(vram.data() + off, &pixel, sizeof(pixel));
    }

    uint32_t readReferencePSMCT32Pixel(const std::vector<uint8_t> &vram,
                                       uint32_t fbp,
                                       uint32_t fbw,
                                       uint32_t x,
                                       uint32_t y)
    {
        const uint32_t off = referenceAddrPSMCT32(fbp, (fbw != 0u) ? fbw : 1u, x, y);
        uint32_t pixel = 0u;
        std::memcpy(&pixel, vram.data() + off, sizeof(pixel));
        return pixel;
    }

    uint32_t frameBaseToBlock(uint32_t fbp)
    {
        return fbp << 5u;
    }

    void writeReferenceFramePSMCT32Pixel(std::vector<uint8_t> &vram,
                                         uint32_t fbp,
                                         uint32_t fbw,
                                         uint32_t x,
                                         uint32_t y,
                                         uint32_t pixel)
    {
        writeReferencePSMCT32Pixel(vram, frameBaseToBlock(fbp), fbw, x, y, pixel);
    }

    uint32_t readReferenceFramePSMCT32Pixel(const std::vector<uint8_t> &vram,
                                            uint32_t fbp,
                                            uint32_t fbw,
                                            uint32_t x,
                                            uint32_t y)
    {
        return readReferencePSMCT32Pixel(vram, frameBaseToBlock(fbp), fbw, x, y);
    }

    void expectGuestHeapReusable(TestCase &t, PS2Runtime &runtime, const char *message)
    {
        const uint32_t expectedBase = runtime.guestHeapBase();
        const uint32_t probe = runtime.guestMalloc(16u, 16u);
        t.Equals(probe, expectedBase, message);
        runtime.guestFree(probe);
    }

    struct GsPixelTestResult
    {
        uint32_t framebuffer = 0u;
        uint32_t depth = 0u;
    };

    GsPixelTestResult drawGsPixelForTests(uint8_t framePsm,
                                          uint64_t testReg,
                                          bool zmask,
                                          uint32_t initialFramebuffer,
                                          uint32_t initialDepth,
                                          uint8_t sourceAlpha)
    {
        constexpr uint32_t kFrameBlock = 0u;
        constexpr uint32_t kDepthBlock = 32u;
        constexpr uint32_t kSourceDepth = 0x22222222u;

        std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
        GS gs;
        gs.init(vram.data(), static_cast<uint32_t>(vram.size()), nullptr);

        gs.WriteVram(framePsm, kFrameBlock, 1u, 0u, 0u, initialFramebuffer);
        gs.WriteVram(GS_PSM_Z32, kDepthBlock, 1u, 0u, 0u, initialDepth);

        const uint64_t frame =
            (1ull << 16) |
            (static_cast<uint64_t>(framePsm) << 24);
        const uint64_t zbuf =
            1ull |
            (static_cast<uint64_t>(zmask ? 1u : 0u) << 32);
        const uint64_t rgbaq =
            (0x12ull << 0) |
            (0x34ull << 8) |
            (0x56ull << 16) |
            (static_cast<uint64_t>(sourceAlpha) << 24) |
            (0x3F800000ull << 32);

        gs.writeRegister(GS_REG_FRAME_1, frame);
        gs.writeRegister(GS_REG_ZBUF_1, zbuf);
        gs.writeRegister(GS_REG_SCISSOR_1, 0ull);
        gs.writeRegister(GS_REG_TEST_1, testReg);
        gs.writeRegister(GS_REG_PRIM, static_cast<uint64_t>(GS_PRIM_POINT));
        gs.writeRegister(GS_REG_RGBAQ, rgbaq);
        gs.writeRegister(GS_REG_XYZ2, static_cast<uint64_t>(kSourceDepth) << 32);

        return {
            gs.ReadVram(framePsm, kFrameBlock, 1u, 0u, 0u),
            gs.ReadVram(GS_PSM_Z32, kDepthBlock, 1u, 0u, 0u),
        };
    }

    // Runs fn on a GS with the CPU backend, then (when a Vulkan compute device exists) on one with the Vulkan
    // backend; vk is null for the CPU run. Rules checked against PCSX2 must hold on both, not only agree.
    template <typename Fn>
    void onEachGsBackend(Fn &&fn)
    {
        for (int i = 0; i < 2; ++i)
        {
            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), nullptr);
            GSVulkanBackend *vk = nullptr;
            if (i == 1)
            {
                auto backend = GSVulkanBackend::CreateIfAvailable();
                if (!backend)
                {
                    std::cout << "  [skip] no Vulkan compute GPU: only the CPU backend was checked" << std::endl;
                    return;
                }
                vk = backend.get();
                gs.setRasterBackend(std::move(backend));
            }
            fn(gs, std::string(i == 0 ? "cpu: " : "vulkan: "), vk);
        }
    }

    uint64_t gsXyz(uint32_t x16, uint32_t y16, uint32_t z)
    {
        return static_cast<uint64_t>(x16 & 0xFFFFu) | (static_cast<uint64_t>(y16 & 0xFFFFu) << 16) |
               (static_cast<uint64_t>(z) << 32);
    }

    uint64_t gsScissor(uint32_t x0, uint32_t x1, uint32_t y0, uint32_t y1)
    {
        return static_cast<uint64_t>(x0) | (static_cast<uint64_t>(x1) << 16) | (static_cast<uint64_t>(y0) << 32) |
               (static_cast<uint64_t>(y1) << 48);
    }

    bool readGpuFloatBuffer(const GSHostGpuContext *ctx, uint64_t bufHandle, size_t count, std::vector<float> &out)
    {
        if (!ctx || !ctx->device || !ctx->instance || !ctx->physicalDevice || !ctx->queue ||
            !ctx->getInstanceProcAddr || bufHandle == 0u || count == 0u)
            return false;
        auto gipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(ctx->getInstanceProcAddr);
        auto inst = static_cast<VkInstance>(ctx->instance);
        auto phys = static_cast<VkPhysicalDevice>(ctx->physicalDevice);
        auto dev = static_cast<VkDevice>(ctx->device);
        auto queue = static_cast<VkQueue>(ctx->queue);
        auto gdpa = reinterpret_cast<PFN_vkGetDeviceProcAddr>(gipa(inst, "vkGetDeviceProcAddr"));
        auto vkGetMemProps = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(
            gipa(inst, "vkGetPhysicalDeviceMemoryProperties"));
        if (!gdpa || !vkGetMemProps)
            return false;

#define LOAD_GS_VK(fn) auto p_##fn = reinterpret_cast<PFN_##fn>(gdpa(dev, #fn)); if (!p_##fn) return false;
        LOAD_GS_VK(vkCreateBuffer)
        LOAD_GS_VK(vkDestroyBuffer)
        LOAD_GS_VK(vkGetBufferMemoryRequirements)
        LOAD_GS_VK(vkAllocateMemory)
        LOAD_GS_VK(vkFreeMemory)
        LOAD_GS_VK(vkBindBufferMemory)
        LOAD_GS_VK(vkMapMemory)
        LOAD_GS_VK(vkCreateCommandPool)
        LOAD_GS_VK(vkDestroyCommandPool)
        LOAD_GS_VK(vkAllocateCommandBuffers)
        LOAD_GS_VK(vkBeginCommandBuffer)
        LOAD_GS_VK(vkEndCommandBuffer)
        LOAD_GS_VK(vkCmdCopyBuffer)
        LOAD_GS_VK(vkQueueSubmit)
        LOAD_GS_VK(vkCreateFence)
        LOAD_GS_VK(vkDestroyFence)
        LOAD_GS_VK(vkWaitForFences)
#undef LOAD_GS_VK

        const VkDeviceSize bytes = static_cast<VkDeviceSize>(count) * sizeof(float);
        VkBuffer stg = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        VkCommandPool pool = VK_NULL_HANDLE;
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        VkFence fence = VK_NULL_HANDLE;
        auto cleanup = [&]() {
            if (fence) p_vkDestroyFence(dev, fence, nullptr);
            if (pool) p_vkDestroyCommandPool(dev, pool, nullptr);
            if (stg) p_vkDestroyBuffer(dev, stg, nullptr);
            if (mem) p_vkFreeMemory(dev, mem, nullptr);
        };

        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bi.size = bytes;
        bi.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        if (p_vkCreateBuffer(dev, &bi, nullptr, &stg) != VK_SUCCESS)
        {
            cleanup();
            return false;
        }
        VkMemoryRequirements req{};
        p_vkGetBufferMemoryRequirements(dev, stg, &req);
        VkPhysicalDeviceMemoryProperties props{};
        vkGetMemProps(phys, &props);
        uint32_t typeIdx = UINT32_MAX;
        const VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        for (uint32_t i = 0; i < props.memoryTypeCount && typeIdx == UINT32_MAX; ++i)
            if ((req.memoryTypeBits & (1u << i)) && (props.memoryTypes[i].propertyFlags & want) == want)
                typeIdx = i;
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = typeIdx;
        void *mapped = nullptr;
        if (typeIdx == UINT32_MAX || p_vkAllocateMemory(dev, &ai, nullptr, &mem) != VK_SUCCESS ||
            p_vkBindBufferMemory(dev, stg, mem, 0) != VK_SUCCESS ||
            p_vkMapMemory(dev, mem, 0, bytes, 0, &mapped) != VK_SUCCESS || !mapped)
        {
            cleanup();
            return false;
        }
        VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cpi.queueFamilyIndex = ctx->queueFamily;
        if (p_vkCreateCommandPool(dev, &cpi, nullptr, &pool) != VK_SUCCESS)
        {
            cleanup();
            return false;
        }
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cbai.commandPool = pool;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1u;
        VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        if (p_vkAllocateCommandBuffers(dev, &cbai, &cmd) != VK_SUCCESS ||
            p_vkCreateFence(dev, &fi, nullptr, &fence) != VK_SUCCESS)
        {
            cleanup();
            return false;
        }
        VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        cbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        p_vkBeginCommandBuffer(cmd, &cbi);
        VkBufferCopy cp{0u, 0u, bytes};
        p_vkCmdCopyBuffer(cmd, reinterpret_cast<VkBuffer>(bufHandle), stg, 1u, &cp);
        p_vkEndCommandBuffer(cmd);

        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1u;
        si.pCommandBuffers = &cmd;
        VkResult sub = VK_SUCCESS;
        if (ctx->queueLock)
        {
            std::lock_guard<std::mutex> lk(*ctx->queueLock);
            sub = p_vkQueueSubmit(queue, 1u, &si, fence);
        }
        else
        {
            sub = p_vkQueueSubmit(queue, 1u, &si, fence);
        }
        if (sub != VK_SUCCESS || p_vkWaitForFences(dev, 1u, &fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS)
        {
            cleanup();
            return false;
        }
        out.resize(count);
        std::memcpy(out.data(), mapped, static_cast<size_t>(bytes));
        cleanup();
        return true;
    }
}

void register_ps2_gs_tests()
{
    MiniTest::Case("PS2GS", [](TestCase &tc)
    {
        tc.Run("gsHwKey: raster eligibility and pipeline key", [](TestCase &t)
        {
            // One draw state per case: CT32 target, Z24 buffer, no test, no blend unless set (key bits: gs_hw_key.h).
            struct Case
            {
                const char *name;
                uint8_t fpsm;
                uint32_t fbmsk;
                uint64_t test, alpha;
                bool abe, pabe, tme, primOk;
                uint64_t colclamp, dthe;
                uint8_t zpsm;
                int key;
            };
            const uint64_t zGeq = 1ull << 16 | 2ull << 17, zGeqW = zGeq; // ZTE, ZTST GEQUAL (Z written: no ZMSK)
            const uint64_t atNever = 1u, atGeq = 1u | 6u << 1;
            const Case cases[] = {
                {"not a triangle or sprite", GS_PSM_CT32, 0, 0, 0, false, false, false, false, 1, 0, GS_PSM_Z24, -kHwPrim},
                {"plain CT32", GS_PSM_CT32, 0, 0, 0, false, false, false, true, 1, 0, GS_PSM_Z24, 0xF << 2},
                {"CT24 leaves A", GS_PSM_CT24, 0, 0, 0, false, false, false, true, 1, 0, GS_PSM_Z24, 0x7 << 2},
                {"CT16 target", GS_PSM_CT16, 0, 0, 0, false, false, false, true, 1, 0, GS_PSM_Z24, -kHwFpsm},
                {"Z32 tested", GS_PSM_CT32, 0, zGeq, 0, false, false, false, true, 1, 0, GS_PSM_Z32, -kHwZ32},
                {"Z24 GEQUAL written", GS_PSM_CT32, 0, zGeqW, 0, false, false, false, true, 1, 0, GS_PSM_Z24,
                 0xF << 2 | 2 << 6 | 1 << 8},
                {"DATE", GS_PSM_CT32, 0, 1ull << 14, 0, false, false, false, true, 1, 0, GS_PSM_Z24, -kHwDate},
                {"NEVER + KEEP writes nothing", GS_PSM_CT32, 0, atNever, 0, false, false, false, true, 1, 0, GS_PSM_Z24, 0},
                {"NEVER + RGB_ONLY", GS_PSM_CT32, 0, atNever | 3u << 12 | zGeqW, 0, false, false, false, true, 1, 0, GS_PSM_Z24,
                 0x7 << 2 | 2 << 6},
                {"NEVER + ZB_ONLY", GS_PSM_CT32, 0, atNever | 2u << 12 | zGeqW, 0, false, false, false, true, 1, 0, GS_PSM_Z24,
                 2 << 6 | 1 << 8},
                {"GEQUAL + KEEP", GS_PSM_CT32, 0, atGeq, 0, false, false, false, true, 1, 0, GS_PSM_Z24, 0xF << 2 | 1 << 9},
                {"GEQUAL + RGB_ONLY with Z written: two passes", GS_PSM_CT32, 0, atGeq | 3u << 12 | zGeqW, 0, false, false, false,
                 true, 1, 0, GS_PSM_Z24, 0xF << 2 | 2 << 6 | 1 << 8 | 1 << 9 | 3 << 12},
                {"GEQUAL + FB_ONLY without Z: as passing", GS_PSM_CT32, 0, atGeq | 1u << 12, 0, false, false, false, true, 1, 0,
                 GS_PSM_Z24, 0xF << 2},
                {"(Cs - Cd) * As + Cd", GS_PSM_CT32, 0, 0, 0x44, true, false, false, true, 1, 0, GS_PSM_Z24, 1 | 0xF << 2},
                {"Cs * As + Cd with PABE", GS_PSM_CT32, 0, 0, 0x48, true, true, false, true, 1, 0, GS_PSM_Z24, -kHwPabe},
                {"Cd - Cs * As", GS_PSM_CT32, 0, 0, 0x42, true, false, false, true, 1, 0, GS_PSM_Z24, 3 | 0xF << 2},
                {"C = Ad", GS_PSM_CT32, 0, 0, 0x54, true, false, false, true, 1, 0, GS_PSM_Z24, -kHwBlend},
                {"blend without COLCLAMP", GS_PSM_CT32, 0, 0, 0x44, true, false, false, true, 0, 0, GS_PSM_Z24, -kHwWrap},
                {"DTHE", GS_PSM_CT32, 0, 0, 0, false, false, false, true, 1, 1, GS_PSM_Z24, -kHwDither},
                {"texture is the frame", GS_PSM_CT32, 0, 0, 0, false, false, true, true, 1, 0, GS_PSM_Z24, -kHwTexFb},
                {"partial FBMSK, no blend: logic op", GS_PSM_CT32, 0xF0, 0, 0, false, false, false, true, 1, 0, GS_PSM_Z24,
                 0xF << 2 | kHwKeyMsk},
                {"partial FBMSK 4 with blend: ignored at 8x", GS_PSM_CT32, 0x04, 0, 0x44, true, false, false, true, 1, 0, GS_PSM_Z24,
                 1 | 0xF << 2},
                {"partial FBMSK 8 with blend", GS_PSM_CT32, 0x08, 0, 0x44, true, false, false, true, 1, 0, GS_PSM_Z24, -kHwFbmsk},
                {"CT24: a partial A byte does not matter", GS_PSM_CT24, 0x10000000u, 0, 0x44, true, false, false, true, 1, 0,
                 GS_PSM_Z24, 1 | 0x7 << 2},
            };
            for (const Case &k : cases)
            {
                GSDrawState st{};
                st.context.frame.psm = k.fpsm;
                st.context.frame.fbmsk = k.fbmsk;
                st.context.zbuf.psm = k.zpsm;
                st.context.test = k.test;
                st.context.alpha = k.alpha;
                st.prim.abe = k.abe;
                st.prim.tme = k.tme;
                st.pabe = k.pabe;
                st.colclamp = k.colclamp;
                st.dthe = k.dthe;
                t.Equals(gsHwKey(st, k.primOk), k.key, k.name);
            }
        });

        tc.Run("GSMem::BlockOf matches the per-format byte addresses", [](TestCase &t)
        {
            GSMem::InitLookupTables();
            const uint32_t pts[][4] = {{0u, 10u, 0u, 0u}, {0x1A40u, 10u, 637u, 223u}, {0x2300u, 4u, 129u, 77u}, {0x8Cu * 32u, 10u, 9u, 300u}};
            for (const auto &p : pts)
            {
                t.Equals(GSMem::BlockOf(GS_PSM_CT32, p[0], p[1], p[2], p[3]), GSPSMCT32::addrPSMCT32(p[0], p[1], p[2], p[3]) >> 8,
                         "CT32 block");
                t.Equals(GSMem::BlockOf(GS_PSM_CT16, p[0], p[1], p[2], p[3]), GSPSMCT16::addrPSMCT16(p[0], p[1], p[2], p[3]) >> 8,
                         "CT16 block");
                t.Equals(GSMem::BlockOf(GS_PSM_Z16S, p[0], p[1], p[2], p[3]), GSPSMCT16::addrPSMZ16S(p[0], p[1], p[2], p[3]) >> 8,
                         "Z16S block");
                t.Equals(GSMem::BlockOf(GS_PSM_T8, p[0], p[1], p[2], p[3]), GSPSMT8::addrPSMT8(p[0], p[1], p[2], p[3]) >> 8,
                         "T8 block");
            }
        });

        tc.Run("GS CSR/IMR support coherent 64-bit and 32-bit access", [](TestCase &t)
        {
            PS2Memory mem;
            t.IsTrue(mem.initialize(), "PS2Memory initialize should succeed");

            constexpr uint32_t kGsCsr = 0x12001000u;
            constexpr uint32_t kGsImr = 0x12001010u;

            t.Equals(mem.read32(kGsCsr) >> 16, 0x551Bu, "CSR should report a retail GS (ID 0x55, REV 0x1B) after reset");

            // Bits 16..31 (REV/ID) are read-only; every other non-status bit keeps what was written.
            const uint64_t csrPattern = 0xA1B2C3D4E5F60718ull;
            mem.write64(kGsCsr, csrPattern);
            t.Equals(mem.read64(kGsCsr), 0xA1B2C3D4551B0718ull, "64-bit CSR read should match prior 64-bit write except REV/ID");
            t.Equals(mem.read32(kGsCsr), 0x551B0718u, "CSR low dword read should match");
            t.Equals(mem.read32(kGsCsr + 4u), static_cast<uint32_t>(csrPattern >> 32), "CSR high dword read should match");

            mem.write32(kGsCsr, 0x11223344u);
            t.Equals(mem.read64(kGsCsr), 0xA1B2C3D4551B3344ull, "32-bit low write should preserve CSR high dword and REV/ID");

            mem.write32(kGsCsr + 4u, 0x55667788u);
            t.Equals(mem.read64(kGsCsr), 0x55667788551B3344ull, "32-bit high write should preserve CSR low dword");

            const uint64_t imrPattern = 0x0123456789ABCDEFull;
            mem.write64(kGsImr, imrPattern);
            t.Equals(mem.read64(kGsImr), imrPattern, "IMR 64-bit read should match prior write");
            t.Equals(mem.read32(kGsImr), 0x89ABCDEFu, "IMR low dword should match");
            t.Equals(mem.read32(kGsImr + 4u), 0x01234567u, "IMR high dword should match");
        });

        tc.Run("unknown GS privileged offsets are no-op and read as zero", [](TestCase &t)
        {
            PS2Memory mem;
            t.IsTrue(mem.initialize(), "PS2Memory initialize should succeed");

            constexpr uint32_t kKnownBusdir = 0x12001040u;
            constexpr uint32_t kUnknown = 0x12001008u; // inside GS priv range, but not mapped by gsRegPtr.

            mem.write64(kKnownBusdir, 0xCAFEBABE12345678ull);
            const uint64_t before = mem.read64(kKnownBusdir);
            mem.write32(kUnknown, 0xDEADBEEFu);
            t.Equals(mem.read32(kUnknown), 0u, "unknown GS offset should read as zero");
            t.Equals(mem.read64(kKnownBusdir), before, "unknown GS writes should not corrupt mapped GS registers");
        });

        tc.Run("GS writeIORegister increments GS write counter", [](TestCase &t)
        {
            PS2Memory mem;
            t.IsTrue(mem.initialize(), "PS2Memory initialize should succeed");

            constexpr uint32_t kGsPmode = 0x12000000u;
            constexpr uint32_t kGsImr = 0x12001010u;

            const uint64_t countBefore = mem.gsWriteCount();
            t.IsTrue(mem.writeIORegister(kGsPmode, 0x11u), "writeIORegister PMODE should succeed");
            t.IsTrue(mem.writeIORegister(kGsImr, 0x22u), "writeIORegister IMR should succeed");
            t.Equals(mem.gsWriteCount(), countBefore + 2ull, "GS IO writes should increment GS write counter");

            t.Equals(mem.readIORegister(kGsPmode), 0x11u, "writeIORegister PMODE value should be readable");
            t.Equals(mem.readIORegister(kGsImr), 0x22u, "writeIORegister IMR value should be readable");
        });

        tc.Run("GsPutIMR and GsGetIMR roundtrip old and new values", [](TestCase &t)
        {
            PS2Runtime runtime;
            t.IsTrue(runtime.memory().initialize(), "runtime memory initialize should succeed");
            runtime.memory().gs().imr = 0xAAAABBBBCCCCDDDDull;

            std::vector<uint8_t> rdram(PS2_RAM_SIZE, 0u);
            R5900Context ctx{};

            setRegU64(ctx, 4, 0x3333444411112222ull);
            GsPutIMR(rdram.data(), &ctx, &runtime);

            const uint64_t oldImr = getReturnU64(ctx);
            t.Equals(oldImr, 0xAAAABBBBCCCCDDDDull, "GsPutIMR should return previous IMR");
            t.Equals(runtime.memory().gs().imr, 0x3333444411112222ull, "GsPutIMR should update GS IMR");

            std::memset(&ctx, 0, sizeof(ctx));
            GsGetIMR(rdram.data(), &ctx, &runtime);
            const uint64_t currentImr = getReturnU64(ctx);
            t.Equals(currentImr, 0x3333444411112222ull, "GsGetIMR should return current GS IMR");
        });

        tc.Run("GsSetCrt updates SMODE2 for host presentation mode", [](TestCase &t)
        {
            PS2Runtime runtime;
            t.IsTrue(runtime.memory().initialize(), "runtime memory initialize should succeed");

            std::vector<uint8_t> rdram(PS2_RAM_SIZE, 0u);
            R5900Context ctx{};
            setRegU32(ctx, 4, 1u); // interlaced
            setRegU32(ctx, 5, 0u); // NTSC
            setRegU32(ctx, 6, 0u); // field mode

            runtime.memory().gs().pmode = 0u;
            runtime.memory().gs().smode2 = 0u;
            GsSetCrt(rdram.data(), &ctx, &runtime);

            t.Equals(runtime.memory().gs().smode2, 0x1ull,
                     "GsSetCrt should publish interlaced field mode through SMODE2");
            t.Equals(runtime.memory().gs().pmode & 0x3ull, 0x1ull,
                     "GsSetCrt should leave CRT1 enabled for presentation");
            t.Equals(getRegU32Test(ctx, 2), 0u,
                     "GsSetCrt should return success");
        });

        tc.Run("sceGsSetDefDBuffDc seeds display envs and swap applies the selected page", [](TestCase &t)
        {
            PS2Runtime runtime;
            t.IsTrue(runtime.memory().initialize(), "runtime memory initialize should succeed");

            std::vector<uint8_t> rdram(PS2_RAM_SIZE, 0u);
            constexpr uint32_t kEnvAddr = 0x4000u;
            constexpr uint32_t kDispEnvSize = 40u;
            constexpr uint32_t kDBuffSize = 0x330u;
            constexpr uint32_t kDispFbOffset = 16u;
            constexpr uint32_t kDisplayOffset = 24u;
            constexpr uint32_t kDraw01Offset = 0x60u;
            constexpr uint32_t kFrame1Offset = kDraw01Offset + 0x00u;
            constexpr uint32_t kFrame1AddrOffset = kDraw01Offset + 0x08u;
            constexpr uint32_t kXYOffset1Offset = kDraw01Offset + 0x20u;
            constexpr uint32_t kXYOffset1AddrOffset = kDraw01Offset + 0x28u;

            R5900Context ctx{};
            setRegU32(ctx, 4, kEnvAddr);
            setRegU32(ctx, 5, 0u);
            setRegU32(ctx, 6, 640u);
            setRegU32(ctx, 7, 448u);
            std::memset(rdram.data() + kEnvAddr, 0xCD, kDBuffSize);
            ps2_stubs::sceGsSetDefDBuffDc(rdram.data(), &ctx, &runtime);

            uint64_t dispfb0 = 0u;
            uint64_t display0 = 0u;
            uint64_t frame10 = 0u;
            uint64_t frame10Addr = 0u;
            uint64_t xyoffset10 = 0u;
            uint64_t xyoffset10Addr = 0u;
            std::memcpy(&dispfb0, rdram.data() + kEnvAddr + kDispFbOffset, sizeof(dispfb0));
            std::memcpy(&display0, rdram.data() + kEnvAddr + kDisplayOffset, sizeof(display0));
            std::memcpy(&frame10, rdram.data() + kEnvAddr + kFrame1Offset, sizeof(frame10));
            std::memcpy(&frame10Addr, rdram.data() + kEnvAddr + kFrame1AddrOffset, sizeof(frame10Addr));
            std::memcpy(&xyoffset10, rdram.data() + kEnvAddr + kXYOffset1Offset, sizeof(xyoffset10));
            std::memcpy(&xyoffset10Addr, rdram.data() + kEnvAddr + kXYOffset1AddrOffset, sizeof(xyoffset10Addr));

            t.Equals((dispfb0 >> 9) & 0x3Fu, 10ull, "dbuff display env should seed FBW from width");
            t.Equals((display0 >> 32) & 0x0FFFull, 639ull, "dbuff display env should seed DW from width");
            t.Equals((display0 >> 44) & 0x07FFull, 447ull, "dbuff display env should seed DH from height");
            t.Equals((frame10 >> 16) & 0x3Full, 10ull, "dbuff draw env should seed FRAME FBW from width");
            t.Equals(frame10Addr, 0x4Cull, "dbuff draw env should seed FRAME_1 register id");
            t.Equals(xyoffset10 & 0xFFFFull, 0x6C00ull, "dbuff draw env should seed OFX in 12.4 fixed point");
            t.Equals((xyoffset10 >> 32) & 0xFFFFull, 0x7200ull, "dbuff draw env should seed OFY in 12.4 fixed point");
            t.Equals(xyoffset10Addr, 0x18ull, "dbuff draw env should seed XYOFFSET_1 register id");

            dispfb0 = (dispfb0 & ~0x1FFull) | 150ull;
            std::memcpy(rdram.data() + kEnvAddr + kDispFbOffset, &dispfb0, sizeof(dispfb0));

            uint64_t dispfb1 = dispfb0;
            dispfb1 = (dispfb1 & ~0x1FFull) | 151ull;
            std::memcpy(rdram.data() + kEnvAddr + kDispEnvSize + kDispFbOffset, &dispfb1, sizeof(dispfb1));

            std::memset(&ctx, 0, sizeof(ctx));
            setRegU32(ctx, 4, kEnvAddr);
            setRegU32(ctx, 5, 1u);
            ps2_stubs::sceGsSwapDBuffDc(rdram.data(), &ctx, &runtime);

            t.Equals(runtime.memory().gs().dispfb1 & 0x1FFull, 151ull,
                     "sceGsSwapDBuffDc should program GS to the selected display page");
            t.Equals((runtime.memory().gs().display1 >> 32) & 0x0FFFull, 639ull,
                     "sceGsSwapDBuffDc should preserve the display width from the seeded env");
        });

        tc.Run("sceGsSetDefDBuffDc seeds a clear packet and swap clears the draw buffer", [](TestCase &t)
        {
            PS2Runtime runtime;
            t.IsTrue(runtime.memory().initialize(), "runtime memory initialize should succeed");

            std::vector<uint8_t> rdram(PS2_RAM_SIZE, 0u);
            constexpr uint32_t kEnvAddr = 0x5000u;
            constexpr uint32_t kDBuffSize = 0x330u;
            constexpr uint32_t kClear0Offset = 0x160u;
            constexpr uint32_t kTestAAddrOffset = kClear0Offset + 0x08u;
            constexpr uint32_t kPrimAddrOffset = kClear0Offset + 0x18u;
            constexpr uint32_t kRgbaqOffset = kClear0Offset + 0x20u;
            constexpr uint32_t kRgbaqAddrOffset = kClear0Offset + 0x28u;
            constexpr uint32_t kXyz2AAddrOffset = kClear0Offset + 0x38u;
            constexpr uint32_t kXyz2BAddrOffset = kClear0Offset + 0x48u;
            constexpr uint32_t kTestBAddrOffset = kClear0Offset + 0x58u;
            constexpr uint32_t kClearColor = 0x80402010u;
            constexpr uint32_t kStackAddr = 0x900u;
            const uint32_t kZTest = 2u;
            const uint32_t kEnableClear = 1u;

            R5900Context ctx{};
            setRegU32(ctx, 4, kEnvAddr);
            setRegU32(ctx, 5, 0u);
            setRegU32(ctx, 6, 640u);
            setRegU32(ctx, 7, 448u);
            setRegU32(ctx, 29, kStackAddr);
            std::memset(rdram.data() + kEnvAddr, 0xCD, kDBuffSize);
            std::memcpy(rdram.data() + kStackAddr + 16u, &kZTest, sizeof(kZTest));
            std::memcpy(rdram.data() + kStackAddr + 24u, &kEnableClear, sizeof(kEnableClear));
            std::memset(runtime.memory().getGSVRAM(), 0xAB, 16u);
            ps2_stubs::sceGsSetDefDBuffDc(rdram.data(), &ctx, &runtime);

            uint64_t testAAddr = 0u;
            uint64_t primAddr = 0u;
            uint64_t rgbaqAddr = 0u;
            uint64_t xyz2AAddr = 0u;
            uint64_t xyz2BAddr = 0u;
            uint64_t testBAddr = 0u;
            std::memcpy(&testAAddr, rdram.data() + kEnvAddr + kTestAAddrOffset, sizeof(testAAddr));
            std::memcpy(&primAddr, rdram.data() + kEnvAddr + kPrimAddrOffset, sizeof(primAddr));
            std::memcpy(&rgbaqAddr, rdram.data() + kEnvAddr + kRgbaqAddrOffset, sizeof(rgbaqAddr));
            std::memcpy(&xyz2AAddr, rdram.data() + kEnvAddr + kXyz2AAddrOffset, sizeof(xyz2AAddr));
            std::memcpy(&xyz2BAddr, rdram.data() + kEnvAddr + kXyz2BAddrOffset, sizeof(xyz2BAddr));
            std::memcpy(&testBAddr, rdram.data() + kEnvAddr + kTestBAddrOffset, sizeof(testBAddr));

            t.Equals(testAAddr, 0x47ull, "dbuff clear packet should program TEST_1 before clearing");
            t.Equals(primAddr, 0x00ull, "dbuff clear packet should program PRIM before clearing");
            t.Equals(rgbaqAddr, 0x01ull, "dbuff clear packet should expose RGBAQ for runtime color updates");
            t.Equals(xyz2AAddr, 0x05ull, "dbuff clear packet should seed the first clear vertex as XYZ2");
            t.Equals(xyz2BAddr, 0x05ull, "dbuff clear packet should seed the second clear vertex as XYZ2");
            t.Equals(testBAddr, 0x47ull, "dbuff clear packet should restore TEST_1 after clearing");

            uint64_t rgbaq = static_cast<uint64_t>(kClearColor);
            std::memcpy(rdram.data() + kEnvAddr + kRgbaqOffset, &rgbaq, sizeof(rgbaq));

            std::memset(&ctx, 0, sizeof(ctx));
            setRegU32(ctx, 4, kEnvAddr);
            setRegU32(ctx, 5, 0u);
            ps2_stubs::sceGsSwapDBuffDc(rdram.data(), &ctx, &runtime);

            const uint32_t clearedPixel = runtime.gs().ReadVram(GS_PSM_CT32, 0u, 10u, 0u, 0u);
            t.Equals(clearedPixel, kClearColor,
                     "sceGsSwapDBuffDc should execute the seeded clear packet against the active draw buffer");

            constexpr uint32_t kMidX = 320u;
            constexpr uint32_t kMidY = 200u;
            const uint32_t clearedMidPixel = runtime.gs().ReadVram(GS_PSM_CT32, 0u, 10u, kMidX, kMidY);
            t.Equals(clearedMidPixel, kClearColor,
                     "sceGsSwapDBuffDc should clear the interior of the active draw buffer, not just the first pixel");
        });

        tc.Run("sceGsSetDefDBuffDc accepts trailing args from the recompiler register ABI", [](TestCase &t)
        {
            PS2Runtime runtime;
            t.IsTrue(runtime.memory().initialize(), "runtime memory initialize should succeed");

            std::vector<uint8_t> rdram(PS2_RAM_SIZE, 0u);
            constexpr uint32_t kEnvAddr = 0x5400u;
            constexpr uint32_t kDBuffSize = 0x330u;
            constexpr uint32_t kClear0Offset = 0x160u;
            constexpr uint32_t kRgbaqOffset = kClear0Offset + 0x20u;
            constexpr uint32_t kRgbaqAddrOffset = kClear0Offset + 0x28u;
            constexpr uint32_t kStackAddr = 0xA00u;
            constexpr uint32_t kClearColor = 0x40201008u;

            R5900Context ctx{};
            setRegU32(ctx, 4, kEnvAddr);
            setRegU32(ctx, 5, 0u);
            setRegU32(ctx, 6, 640u);
            setRegU32(ctx, 7, 448u);
            setRegU32(ctx, 8, 2u);
            setRegU32(ctx, 9, 58u);
            setRegU32(ctx, 10, 1u);
            setRegU32(ctx, 29, kStackAddr);
            std::memset(rdram.data() + kEnvAddr, 0xCD, kDBuffSize);
            std::memset(runtime.memory().getGSVRAM(), 0xAB, 16u);

            ps2_stubs::sceGsSetDefDBuffDc(rdram.data(), &ctx, &runtime);

            uint64_t rgbaqAddr = 0u;
            std::memcpy(&rgbaqAddr, rdram.data() + kEnvAddr + kRgbaqAddrOffset, sizeof(rgbaqAddr));
            t.Equals(rgbaqAddr, 0x01ull,
                     "sceGsSetDefDBuffDc should seed the clear packet when trailing args arrive in t0-t2");

            const uint64_t rgbaq = static_cast<uint64_t>(kClearColor);
            std::memcpy(rdram.data() + kEnvAddr + kRgbaqOffset, &rgbaq, sizeof(rgbaq));

            std::memset(&ctx, 0, sizeof(ctx));
            setRegU32(ctx, 4, kEnvAddr);
            setRegU32(ctx, 5, 0u);
            ps2_stubs::sceGsSwapDBuffDc(rdram.data(), &ctx, &runtime);

            const uint32_t clearedPixel = runtime.gs().ReadVram(GS_PSM_CT32, 0u, 10u, 0u, 0u);
            t.Equals(clearedPixel, kClearColor,
                     "sceGsSwapDBuffDc should honor a clear packet seeded from register-based trailing args");
        });

        tc.Run("clearFramebufferContext clears the requested context even if another context is active", [](TestCase &t)
        {
            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), nullptr);

            constexpr uint32_t kCtx0Color = 0x11223344u;
            constexpr uint32_t kCtx1Sentinel = 0xAABBCCDDu;

            gs.writeRegister(GS_REG_FRAME_1, (1ull << 16)); // FBP=0, FBW=1, PSMCT32
            gs.writeRegister(GS_REG_SCISSOR_1, (0ull << 0) | (0ull << 16) | (1ull << 32) | (1ull << 48));
            gs.writeRegister(GS_REG_FRAME_2, 150ull | (1ull << 16));
            gs.writeRegister(GS_REG_SCISSOR_2, (0ull << 0) | (0ull << 16) | (1ull << 32) | (1ull << 48));
            gs.writeRegister(GS_REG_PRIM, static_cast<uint64_t>(GS_PRIM_POINT) | (1ull << 9));

            writeReferenceFramePSMCT32Pixel(vram, 150u, 1u, 0u, 1u, kCtx1Sentinel);

            t.IsTrue(gs.clearFramebufferContext(0u, kCtx0Color),
                     "context-targeted clear should succeed for a configured CT32 framebuffer");

            const uint32_t ctx0Pixel = readReferenceFramePSMCT32Pixel(vram, 0u, 1u, 0u, 1u);
            t.Equals(ctx0Pixel, kCtx0Color,
                     "context-targeted clear should write the requested context even when PRIM.ctxt points elsewhere");

            const uint32_t ctx1Pixel = readReferenceFramePSMCT32Pixel(vram, 150u, 1u, 0u, 1u);
            t.Equals(ctx1Pixel, kCtx1Sentinel,
                     "context-targeted clear should leave the other context framebuffer untouched");
        });

        tc.Run("XYZ3 culls a triangle strip primitive without desynchronizing the vertex queue", [](TestCase &t)
        {
            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), nullptr);

            constexpr uint32_t kColor = 0xFF0000FFu;
            constexpr uint64_t kFrame =
                (1ull << 16) |
                (static_cast<uint64_t>(GS_PSM_CT32) << 24);
            constexpr uint64_t kZbuf = (1ull << 32);
            constexpr uint64_t kScissor =
                (6ull << 16) |
                (6ull << 48);

            auto xyz = [](uint32_t x, uint32_t y) -> uint64_t
            {
                return static_cast<uint64_t>(x * 16u) |
                       (static_cast<uint64_t>(y * 16u) << 16);
            };

            gs.writeRegister(GS_REG_FRAME_1, kFrame);
            gs.writeRegister(GS_REG_ZBUF_1, kZbuf);
            gs.writeRegister(GS_REG_SCISSOR_1, kScissor);
            gs.writeRegister(GS_REG_XYOFFSET_1, 0ull);
            gs.writeRegister(GS_REG_TEST_1, 0x30000ull);
            gs.writeRegister(GS_REG_PRIM, static_cast<uint64_t>(GS_PRIM_TRISTRIP));
            gs.writeRegister(GS_REG_RGBAQ, kColor);

            // ABC is rejected by XYZ3. D must then draw BCD, not stale ABC.
            gs.writeRegister(GS_REG_XYZ2, xyz(0u, 0u));
            gs.writeRegister(GS_REG_XYZ2, xyz(6u, 0u));
            gs.writeRegister(GS_REG_XYZ3, xyz(0u, 6u));
            gs.writeRegister(GS_REG_XYZ2, xyz(6u, 6u));

            t.Equals(readReferencePSMCT32Pixel(vram, 0u, 1u, 1u, 1u), 0u,
                     "XYZ3 should suppress the completed ABC triangle");
            t.Equals(readReferencePSMCT32Pixel(vram, 0u, 1u, 4u, 4u), kColor,
                     "the next XYZ2 should draw BCD from the advanced strip queue");
        });

        tc.Run("Packed XYZ2 preserves constant 32-bit triangle depth", [](TestCase &t)
        {
            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), nullptr);
            gs.writeRegister(GS_REG_FRAME_1, 1ull << 16);
            gs.writeRegister(GS_REG_ZBUF_1, 1ull);
            gs.writeRegister(GS_REG_SCISSOR_1, (7ull << 16) | (7ull << 48));
            gs.writeRegister(GS_REG_TEST_1, 0x30000ull);
            gs.writeRegister(GS_REG_PRIM, GS_PRIM_TRIANGLE);

            constexpr uint32_t kDepth = 0xFEDCBA97u;
            const uint64_t packet[] = {
                (1ull << 60) | 0x8003ull, GS_REG_XYZ2,
                0ull, kDepth,
                112ull, kDepth,
                112ull << 32, kDepth,
            };
            gs.processGIFPacket(reinterpret_cast<const uint8_t *>(packet), sizeof(packet));

            t.Equals(gs.ReadVram(GS_PSM_Z32, 32u, 1u, 1u, 1u), kDepth,
                     "packed vertex depth should survive assembly and interpolation");
            t.Equals(gs.ReadVram(GS_PSM_Z32, 32u, 1u, 4u, 1u), kDepth,
                     "other pixels in a flat triangle should retain the same depth");
        });

        tc.Run("GS blended triangles cover shared edges once", [](TestCase &t)
        {
            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), nullptr);
            gs.writeRegister(GS_REG_FRAME_1, 1ull << 16);
            gs.writeRegister(GS_REG_ZBUF_1, 1ull << 32);
            gs.writeRegister(GS_REG_SCISSOR_1, (4ull << 16) | (4ull << 48));
            gs.writeRegister(GS_REG_TEST_1, 0x30000ull);
            gs.writeRegister(GS_REG_ALPHA_1, (0x80ull << 32) | 0x68ull);
            gs.writeRegister(GS_REG_PRIM, GS_PRIM_TRIANGLE | (1ull << 6));
            gs.writeRegister(GS_REG_RGBAQ, 0x20ull);

            constexpr uint64_t kRight = 64ull;
            constexpr uint64_t kBottom = 64ull << 16;
            gs.writeRegister(GS_REG_XYZ2, 0ull);
            gs.writeRegister(GS_REG_XYZ2, kRight);
            gs.writeRegister(GS_REG_XYZ2, kBottom);
            gs.writeRegister(GS_REG_XYZ2, kRight);
            gs.writeRegister(GS_REG_XYZ2, kBottom);
            gs.writeRegister(GS_REG_XYZ2, kRight | kBottom);

            t.Equals(gs.ReadVram(GS_PSM_CT32, 0u, 1u, 0u, 0u), 0x20u,
                     "the top-left pixel is covered");
            t.Equals(gs.ReadVram(GS_PSM_CT32, 0u, 1u, 2u, 2u), 0x20u,
                     "the diagonal receives exactly one additive blend");
            t.Equals(gs.ReadVram(GS_PSM_CT32, 0u, 1u, 4u, 2u), 0u,
                     "the outer right boundary is excluded");
        });

        tc.Run("GS fog blends the shaded color toward FOGCOL before framebuffer blending", [](TestCase &t)
        {
            auto renderFoggedPoint = [](bool fogEnabled, uint8_t fog, uint32_t fogColor = 0u) -> uint32_t
            {
                std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
                GS gs;
                gs.init(vram.data(), static_cast<uint32_t>(vram.size()), nullptr);

                constexpr uint64_t kFrame =
                    (1ull << 16) |
                    (static_cast<uint64_t>(GS_PSM_CT32) << 24);
                constexpr uint64_t kZbuf = (1ull << 32);
                constexpr uint64_t kWhite = 0x80FFFFFFull;

                gs.writeRegister(GS_REG_FRAME_1, kFrame);
                gs.writeRegister(GS_REG_ZBUF_1, kZbuf);
                gs.writeRegister(GS_REG_SCISSOR_1, 0ull);
                gs.writeRegister(GS_REG_XYOFFSET_1, 0ull);
                gs.writeRegister(GS_REG_TEST_1, 0x30000ull);
                gs.writeRegister(GS_REG_FOGCOL, fogColor);
                gs.writeRegister(
                    GS_REG_PRIM,
                    static_cast<uint64_t>(GS_PRIM_POINT) |
                        (static_cast<uint64_t>(fogEnabled ? 1u : 0u) << 5));
                gs.writeRegister(GS_REG_RGBAQ, kWhite);
                gs.writeRegister(GS_REG_FOG, static_cast<uint64_t>(fog) << 56);
                gs.writeRegister(GS_REG_XYZ2, 0ull);

                return readReferencePSMCT32Pixel(vram, 0u, 1u, 0u, 0u);
            };

            t.Equals(renderFoggedPoint(false, 0x80u), 0x80FFFFFFu,
                     "FOG and FOGCOL must not affect primitives with FGE disabled");
            t.Equals(renderFoggedPoint(true, 0x80u), 0x807F7F7Fu,
                     "F=0x80 over black FOGCOL should halve the point RGB and preserve alpha");
            t.Equals(renderFoggedPoint(true, 0x00u), 0x80000000u,
                     "F=0 should replace the point RGB with black FOGCOL");
            t.Equals(renderFoggedPoint(true, 0x00u, 0x00302010u), 0x802F1F0Fu,
                     "F=0 should replace point RGB with the programmed FOGCOL");
        });

        tc.Run("PRMODE supplies primitive attributes while PRMODECONT AC is clear", [](TestCase &t)
        {
            auto renderPoint = [](bool usePrmodeAttributes) -> uint32_t
            {
                std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
                GS gs;
                gs.init(vram.data(), static_cast<uint32_t>(vram.size()), nullptr);

                constexpr uint64_t kFrame =
                    (1ull << 16) |
                    (static_cast<uint64_t>(GS_PSM_CT32) << 24);
                constexpr uint64_t kZbuf = (1ull << 32);

                gs.writeRegister(GS_REG_FRAME_1, kFrame);
                gs.writeRegister(GS_REG_ZBUF_1, kZbuf);
                gs.writeRegister(GS_REG_SCISSOR_1, 0ull);
                gs.writeRegister(GS_REG_XYOFFSET_1, 0ull);
                gs.writeRegister(GS_REG_TEST_1, 0x30000ull);
                gs.writeRegister(GS_REG_FOGCOL, 0ull);
                gs.writeRegister(GS_REG_RGBAQ, 0x80FFFFFFull);
                gs.writeRegister(GS_REG_FOG, 0ull);
                gs.writeRegister(GS_REG_PRMODE, 1ull << 5);
                gs.writeRegister(GS_REG_PRMODECONT, usePrmodeAttributes ? 0ull : 1ull);

                // FGE is clear in PRIM. AC decides whether that clear bit or
                // PRMODE's set bit supplies the effective fog enable.
                gs.writeRegister(GS_REG_PRIM, static_cast<uint64_t>(GS_PRIM_POINT));
                gs.writeRegister(GS_REG_XYZ2, 0ull);

                return readReferencePSMCT32Pixel(vram, 0u, 1u, 0u, 0u);
            };

            t.Equals(renderPoint(true), 0x80000000u,
                     "AC=0 should retain FGE from PRMODE across a PRIM write");
            t.Equals(renderPoint(false), 0x80FFFFFFu,
                     "AC=1 should source FGE from PRIM instead of PRMODE");
        });

        tc.Run("PABE bypasses alpha blend for low-alpha source pixels", [](TestCase &t)
        {
            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), nullptr);

            gs.writeRegister(GS_REG_FRAME_1, (1ull << 16)); // FBW=1, PSMCT32, FBP=0
            gs.writeRegister(GS_REG_ZBUF_1, (1ull << 32));
            gs.writeRegister(GS_REG_SCISSOR_1, 0ull);
            gs.writeRegister(GS_REG_ALPHA_1, 0x6000000064ull);
            gs.writeRegister(GS_REG_TEST_1, 0x30000ull);
            gs.writeRegister(GS_REG_PRIM, static_cast<uint64_t>(GS_PRIM_POINT) | (1ull << 6));

            const uint32_t dstWhite = 0xFFFFFFFFu;
            std::memcpy(vram.data(), &dstWhite, sizeof(dstWhite));

            gs.writeRegister(GS_REG_PABE, 0ull);
            gs.writeRegister(GS_REG_RGBAQ, 0x01000000ull);
            gs.writeRegister(GS_REG_XYZ2, 0ull);

            uint32_t blendedPixel = 0u;
            std::memcpy(&blendedPixel, vram.data(), sizeof(blendedPixel));
            t.Equals(blendedPixel, 0x013F3F3Fu,
                     "without PABE, low-alpha fullscreen copies should still apply ALPHA blending");

            std::memcpy(vram.data(), &dstWhite, sizeof(dstWhite));

            gs.writeRegister(GS_REG_PRIM, static_cast<uint64_t>(GS_PRIM_POINT) | (1ull << 6));
            gs.writeRegister(GS_REG_PABE, 1ull);
            gs.writeRegister(GS_REG_RGBAQ, 0x01000000ull);
            gs.writeRegister(GS_REG_XYZ2, 0ull);

            uint32_t pabeBypassedPixel = 0u;
            std::memcpy(&pabeBypassedPixel, vram.data(), sizeof(pabeBypassedPixel));
            t.Equals(pabeBypassedPixel, 0x01000000u,
                     "with PABE enabled, low-alpha source pixels should bypass ALPHA blending and overwrite the destination");

            std::memcpy(vram.data(), &dstWhite, sizeof(dstWhite));

            gs.writeRegister(GS_REG_PRIM, static_cast<uint64_t>(GS_PRIM_POINT) | (1ull << 6));
            gs.writeRegister(GS_REG_PABE, 1ull);
            gs.writeRegister(GS_REG_RGBAQ, 0x80000000ull);
            gs.writeRegister(GS_REG_XYZ2, 0ull);

            uint32_t highAlphaPixel = 0u;
            std::memcpy(&highAlphaPixel, vram.data(), sizeof(highAlphaPixel));
            t.Equals(highAlphaPixel, 0x803F3F3Fu,
                     "with PABE enabled, high-alpha source pixels should still use the configured ALPHA blend");
        });

        tc.Run("FBA forces the framebuffer alpha high bit on CT32 writes", [](TestCase &t)
        {
            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), nullptr);

            gs.writeRegister(GS_REG_FRAME_1, (1ull << 16));
            gs.writeRegister(GS_REG_ZBUF_1, (1ull) << 32);
            gs.writeRegister(GS_REG_SCISSOR_1, 0ull);
            gs.writeRegister(GS_REG_TEST_1, 0x30000ull);

            gs.writeRegister(GS_REG_PRIM, static_cast<uint64_t>(GS_PRIM_POINT));
            gs.writeRegister(GS_REG_FBA_1, 0ull);
            gs.writeRegister(GS_REG_RGBAQ, 0x01112233ull);
            gs.writeRegister(GS_REG_XYZ2, 0ull);

            uint32_t pixelWithoutFba = 0u;
            std::memcpy(&pixelWithoutFba, vram.data(), sizeof(pixelWithoutFba));
            t.Equals(pixelWithoutFba, 0x01112233u,
                     "without FBA, CT32 writes should preserve the source alpha byte");

            std::memset(vram.data(), 0, sizeof(uint32_t));

            gs.writeRegister(GS_REG_PRIM, static_cast<uint64_t>(GS_PRIM_POINT));
            gs.writeRegister(GS_REG_FBA_1, 1ull);
            gs.writeRegister(GS_REG_RGBAQ, 0x01112233ull);
            gs.writeRegister(GS_REG_XYZ2, 0ull);

            uint32_t pixelWithFba = 0u;
            std::memcpy(&pixelWithFba, vram.data(), sizeof(pixelWithFba));
            t.Equals(pixelWithFba, 0x81112233u,
                     "with FBA enabled, CT32 writes should force the framebuffer alpha high bit");
        });

        tc.Run("CT32 raster writes alias cleanly into later CT32 texture sampling", [](TestCase &t)
        {
            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), nullptr);

            constexpr uint64_t kFrame1 =
                (0ull << 0) |
                (1ull << 16) |
                (static_cast<uint64_t>(GS_PSM_CT32) << 24);
            constexpr uint64_t kZbuf1 = (1ull << 32);
            constexpr uint64_t kScissor1 =
                (0ull << 0) |
                (1ull << 16) |
                (0ull << 32) |
                (1ull << 48);
            constexpr uint64_t kFrame2 =
                (150ull << 0) |
                (1ull << 16) |
                (static_cast<uint64_t>(GS_PSM_CT32) << 24);
            constexpr uint64_t kZbuf2 = (1ull << 32);
            constexpr uint64_t kScissor2 = 0ull;
            constexpr uint64_t kTex0_2 =
                (0ull << 0) |
                (1ull << 14) |
                (static_cast<uint64_t>(GS_PSM_CT32) << 20) |
                (0ull << 26) |
                (1ull << 30) |
                (1ull << 34) |
                (1ull << 35);
            constexpr uint64_t kPointPrim = static_cast<uint64_t>(GS_PRIM_POINT);
            constexpr uint64_t kCopyPrim =
                static_cast<uint64_t>(GS_PRIM_SPRITE) |
                (1ull << 4) |
                (1ull << 8) |
                (1ull << 9);
            constexpr uint64_t kSourceColor = 0x80665544ull;
            constexpr uint64_t kPointXyz =
                (0ull << 0) |
                (16ull << 16);
            constexpr uint64_t kUvRow1 =
                (0ull << 0) |
                (16ull << 16);

            gs.writeRegister(GS_REG_FRAME_1, kFrame1);
            gs.writeRegister(GS_REG_ZBUF_1, kZbuf1);
            gs.writeRegister(GS_REG_SCISSOR_1, kScissor1);
            gs.writeRegister(GS_REG_XYOFFSET_1, 0ull);
            gs.writeRegister(GS_REG_TEST_1, 0x30000ull);
            gs.writeRegister(GS_REG_PRIM, kPointPrim);
            gs.writeRegister(GS_REG_RGBAQ, kSourceColor);
            gs.writeRegister(GS_REG_XYZ2, kPointXyz);

            gs.writeRegister(GS_REG_FRAME_2, kFrame2);
            gs.writeRegister(GS_REG_ZBUF_2, kZbuf2);
            gs.writeRegister(GS_REG_SCISSOR_2, kScissor2);
            gs.writeRegister(GS_REG_XYOFFSET_2, 0ull);
            gs.writeRegister(GS_REG_TEST_2, 0x30000ull);
            gs.writeRegister(GS_REG_TEX0_2, kTex0_2);
            gs.writeRegister(GS_REG_PRIM, kCopyPrim);
            gs.writeRegister(GS_REG_RGBAQ, 0x80808080ull);
            gs.writeRegister(GS_REG_UV, kUvRow1);
            gs.writeRegister(GS_REG_XYZ2, 0ull);
            gs.writeRegister(GS_REG_UV, kUvRow1);
            gs.writeRegister(GS_REG_XYZ2, 16ull | (16ull << 16)); // 1 px: an empty sprite draws nothing (PCSX2)

            const uint32_t dstPixel = readReferenceFramePSMCT32Pixel(vram, 150u, 1u, 0u, 0u);
            t.Equals(dstPixel, static_cast<uint32_t>(kSourceColor),
                     "CT32 primitives should land in the same local-memory layout that later CT32 texture sampling expects");
        });

        tc.Run("FST sprite 1:1 CT32 copies preserve source texels at the right and bottom edges", [](TestCase &t)
        {
            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), nullptr);

            constexpr uint32_t kTexTbp = 64u;
            constexpr uint64_t kFrame =
                (150ull << 0) |
                (1ull << 16) |
                (static_cast<uint64_t>(GS_PSM_CT32) << 24);
            constexpr uint64_t kZbuf = (1ull << 32);
            constexpr uint64_t kScissor =
                (0ull << 0) |
                (3ull << 16) |
                (0ull << 32) |
                (3ull << 48);
            constexpr uint64_t kTex0 =
                (static_cast<uint64_t>(kTexTbp) << 0) |
                (1ull << 14) |
                (static_cast<uint64_t>(GS_PSM_CT32) << 20) |
                (2ull << 26) |
                (2ull << 30) |
                (1ull << 34);
            constexpr uint64_t kPrim =
                static_cast<uint64_t>(GS_PRIM_SPRITE) |
                (1ull << 4) |
                (1ull << 8);
            constexpr uint64_t kXyz0 = 0ull;
            constexpr uint64_t kXyz1 =
                (static_cast<uint64_t>(4u << 4) << 0) |
                (static_cast<uint64_t>(4u << 4) << 16);
            constexpr uint64_t kUv0 = 0ull;
            constexpr uint64_t kUv1 =
                ((4ull * 16ull) << 0) |
                ((4ull * 16ull) << 16);
            constexpr uint32_t kSourcePixels[4] = {
                0x800000FFu,
                0x8000FF00u,
                0x80FF0000u,
                0x80FFFFFFu,
            };

            for (uint32_t y = 0u; y < 4u; ++y)
            {
                for (uint32_t x = 0u; x < 4u; ++x)
                {
                    writeReferencePSMCT32Pixel(vram, kTexTbp, 1u, x, y, kSourcePixels[x]);
                }
            }

            gs.writeRegister(GS_REG_FRAME_1, kFrame);
            gs.writeRegister(GS_REG_ZBUF_1, kZbuf);
            gs.writeRegister(GS_REG_SCISSOR_1, kScissor);
            gs.writeRegister(GS_REG_XYOFFSET_1, 0ull);
            gs.writeRegister(GS_REG_TEST_1, 0x30000ull);
            gs.writeRegister(GS_REG_ALPHA_1, 0ull);
            gs.writeRegister(GS_REG_TEX0_1, kTex0);
            gs.writeRegister(GS_REG_TEX1_1, 0ull);
            gs.writeRegister(GS_REG_PRIM, kPrim);
            gs.writeRegister(GS_REG_RGBAQ, 0x80808080ull);
            gs.writeRegister(GS_REG_UV, kUv0);
            gs.writeRegister(GS_REG_XYZ2, kXyz0);
            gs.writeRegister(GS_REG_UV, kUv1);
            gs.writeRegister(GS_REG_XYZ2, kXyz1);

            for (uint32_t y = 0u; y < 4u; ++y)
            {
                for (uint32_t x = 0u; x < 4u; ++x)
                {
                    const uint32_t pixel = readReferenceFramePSMCT32Pixel(vram, 150u, 1u, x, y);
                    t.Equals(pixel, kSourcePixels[x],
                             "1:1 FST sprite copies should preserve each source texel without off-by-one edge skew");
                }
            }
        });

        tc.Run("sprite field blend shows every texture row of a squeezed nearest sprite", [](TestCase &t)
        {
            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), nullptr);

            // 24 texture rows drawn into 13 lines (the game's 448-line font in a 224-line field). Row r is red 8*r.
            constexpr uint32_t kTexTbp = 64u;
            constexpr uint32_t kRows = 24u;
            constexpr uint32_t kLines = 13u;
            constexpr uint64_t kFrame = 150ull | (1ull << 16) | (static_cast<uint64_t>(GS_PSM_CT32) << 24);
            constexpr uint64_t kTex0 =
                static_cast<uint64_t>(kTexTbp) | (1ull << 14) | (static_cast<uint64_t>(GS_PSM_CT32) << 20) |
                (1ull << 26) | (5ull << 30) | (1ull << 34);
            constexpr uint64_t kPrim = static_cast<uint64_t>(GS_PRIM_SPRITE) | (1ull << 4) | (1ull << 8);
            for (uint32_t y = 0u; y < 32u; ++y)
                for (uint32_t x = 0u; x < 2u; ++x)
                    writeReferencePSMCT32Pixel(vram, kTexTbp, 1u, x, y, 0x80000000u | (y * 8u));

            gs.writeRegister(GS_REG_FRAME_1, kFrame);
            gs.writeRegister(GS_REG_ZBUF_1, 1ull << 32);
            gs.writeRegister(GS_REG_SCISSOR_1, (7ull << 16) | (15ull << 48));
            gs.writeRegister(GS_REG_XYOFFSET_1, 0ull);
            gs.writeRegister(GS_REG_TEST_1, 0x30000ull);
            gs.writeRegister(GS_REG_ALPHA_1, 0ull);
            gs.writeRegister(GS_REG_TEX0_1, kTex0);
            gs.writeRegister(GS_REG_TEX1_1, 0ull);
            gs.writeRegister(GS_REG_PRIM, kPrim);
            gs.writeRegister(GS_REG_RGBAQ, 0x80808080ull);

            auto drawAt = [&](uint32_t x0)
            {
                gs.writeRegister(GS_REG_UV, 0ull);
                gs.writeRegister(GS_REG_XYZ2, static_cast<uint64_t>(x0 << 4));
                gs.writeRegister(GS_REG_UV, (2ull * 16ull) | ((static_cast<uint64_t>(kRows) * 16ull) << 16));
                gs.writeRegister(GS_REG_XYZ2, static_cast<uint64_t>((x0 + 2u) << 4) | (static_cast<uint64_t>(kLines << 4) << 16));
            };
            drawAt(0u);
            gs.setSpriteFieldBlend(true);
            drawAt(2u);
            // Not squeezed (13 rows in 13 lines): the option must leave it alone.
            gs.writeRegister(GS_REG_UV, 0ull);
            gs.writeRegister(GS_REG_XYZ2, static_cast<uint64_t>(4u << 4));
            gs.writeRegister(GS_REG_UV, (2ull * 16ull) | ((static_cast<uint64_t>(kLines) * 16ull) << 16));
            gs.writeRegister(GS_REG_XYZ2, static_cast<uint64_t>(6u << 4) | (static_cast<uint64_t>(kLines << 4) << 16));

            bool rowSeen[kRows] = {};
            for (uint32_t line = 0u; line < kLines; ++line)
            {
                const uint32_t rowHalf = ((2u * line + 1u) * kRows) / (2u * kLines); // sampled half a line down
                const uint32_t rowLine = (line * kRows) / kLines;                    // the other field's row
                t.Equals(readReferenceFramePSMCT32Pixel(vram, 150u, 1u, 0u, line), 0x80000000u | (rowHalf * 8u),
                         "without the option a squeezed nearest sprite keeps its single row per line");
                t.Equals(readReferenceFramePSMCT32Pixel(vram, 150u, 1u, 2u, line), 0x80000000u | ((rowHalf + rowLine) * 4u),
                         "with the option each line is the average of the rows of the two fields");
                t.Equals(readReferenceFramePSMCT32Pixel(vram, 150u, 1u, 4u, line), 0x80000000u | (line * 8u),
                         "a sprite that does not squeeze rows is unchanged by the option");
                rowSeen[rowHalf] = rowSeen[rowLine] = true;
            }
            for (uint32_t row = 0u; row < kRows; ++row)
                t.IsTrue(rowSeen[row], "every texture row must reach the screen");
        });

        tc.Run("FST sprite skips texture cache fill for depth-rejected texels", [](TestCase &t)
        {
            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), nullptr);
            constexpr uint32_t framePage = 1u;
            constexpr uint32_t depthPage = 2u;
            constexpr uint32_t textureBlock = 96u;
            constexpr uint32_t red = 0x800000FFu;
            constexpr uint32_t green = 0x8000FF00u;
            constexpr uint32_t blue = 0x80FF0000u;
            constexpr uint16_t depth = 5u;
            for (uint32_t y = 0; y < 8; ++y)
            {
                for (uint32_t x = 8; x < 16; ++x)
                {
                    const auto address = GSPSMCT16::addrPSMZ16S(depthPage * 32u, 1u, x, y);
                    std::memcpy(vram.data() + address, &depth, sizeof(depth));
                }
            }
            gs.writeRegister(GS_REG_FRAME_1, framePage | (1ull << 16));
            gs.writeRegister(GS_REG_ZBUF_1, depthPage | (0xAull << 24));
            gs.writeRegister(GS_REG_SCISSOR_1, (15ull << 16) | (7ull << 48));
            gs.writeRegister(GS_REG_XYOFFSET_1, 0ull);
            gs.writeRegister(GS_REG_TEST_1, 0x5000dull);
            gs.writeRegister(GS_REG_ALPHA_1, 0x44ull);
            gs.writeRegister(GS_REG_CLAMP_1, 5ull);
            gs.writeRegister(GS_REG_TEX0_1, textureBlock | (1ull << 14) | (4ull << 26) | (4ull << 30) | (1ull << 34));
            gs.writeRegister(GS_REG_TEX1_1, 0ull);
            gs.writeRegister(GS_REG_PRIM, GS_PRIM_SPRITE | (1ull << 4) | (1ull << 6) | (1ull << 8));
            gs.writeRegister(GS_REG_RGBAQ, 0x80808080ull);
            const auto draw = [&](uint64_t z) {
                gs.writeRegister(GS_REG_UV, 0ull);
                gs.writeRegister(GS_REG_XYZ2, 0ull);
                gs.writeRegister(GS_REG_UV, 256ull | (128ull << 16));
                gs.writeRegister(GS_REG_XYZ2, 256ull | (128ull << 16) | (z << 32));
            };
            writeReferencePSMCT32Pixel(vram, textureBlock, 1u, 0u, 0u, red);
            writeReferencePSMCT32Pixel(vram, textureBlock, 1u, 8u, 0u, green);
            draw(3u);
            t.Equals(readReferenceFramePSMCT32Pixel(vram, framePage, 1u, 8u, 0u), 0u,
                     "Earlier depth must reject the right texture block");

            writeReferencePSMCT32Pixel(vram, textureBlock, 1u, 0u, 0u, green);
            writeReferencePSMCT32Pixel(vram, textureBlock, 1u, 8u, 0u, blue);
            draw(depth);
            t.Equals(readReferenceFramePSMCT32Pixel(vram, framePage, 1u, 0u, 0u), red,
                     "The left block should retain the cached texel without TEXFLUSH");
            t.Equals(readReferenceFramePSMCT32Pixel(vram, framePage, 1u, 8u, 0u), blue,
                     "The right block should first fill the cache after depth passes");
        });

        tc.Run("fullscreen display copy tracks the preferred presentation source frame", [](TestCase &t)
        {
            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), nullptr);

            constexpr uint64_t kFrame2 =
                150ull |
                (10ull << 16) |
                (static_cast<uint64_t>(GS_PSM_CT32) << 24);
            constexpr uint64_t kScissor2 =
                (0ull << 0) |
                (639ull << 16) |
                (0ull << 32) |
                (479ull << 48);
            constexpr uint64_t kXYOffset2 =
                (static_cast<uint64_t>(1728u << 4) << 0) |
                (static_cast<uint64_t>(1808u << 4) << 32);
            constexpr uint64_t kAlpha2 = 0x6000000064ull;
            constexpr uint64_t kTest2 = 0x30000ull;
            constexpr uint64_t kTex0_2 =
                (0ull << 0) |
                (10ull << 14) |
                (static_cast<uint64_t>(GS_PSM_CT32) << 20) |
                (10ull << 26) |
                (9ull << 30) |
                (1ull << 34);
            constexpr uint64_t kPrimCopy =
                static_cast<uint64_t>(GS_PRIM_SPRITE) |
                (1ull << 4) |
                (1ull << 6) |
                (1ull << 8) |
                (1ull << 9);
            constexpr uint64_t kXyz0 =
                (static_cast<uint64_t>(1728u << 4) << 0) |
                (static_cast<uint64_t>(1808u << 4) << 16) |
                (256ull << 32);
            constexpr uint64_t kXyz1 =
                (static_cast<uint64_t>(2368u << 4) << 0) |
                (static_cast<uint64_t>(2288u << 4) << 16) |
                (256ull << 32);
            constexpr uint64_t kUv0 =
                (8ull << 0) |
                (8ull << 16);
            constexpr uint64_t kUv1 =
                ((8ull + (640ull * 16ull)) << 0) |
                ((8ull + (480ull * 16ull)) << 16);

            gs.writeRegister(GS_REG_FRAME_2, kFrame2);
            gs.writeRegister(GS_REG_SCISSOR_2, kScissor2);
            gs.writeRegister(GS_REG_XYOFFSET_2, kXYOffset2);
            gs.writeRegister(GS_REG_ALPHA_2, kAlpha2);
            gs.writeRegister(GS_REG_TEST_2, kTest2);
            gs.writeRegister(GS_REG_TEX0_2, kTex0_2);
            gs.writeRegister(GS_REG_PRIM, kPrimCopy);
            gs.writeRegister(GS_REG_RGBAQ, 0x80808080ull);
            gs.writeRegister(GS_REG_UV, kUv0);
            gs.writeRegister(GS_REG_XYZ2, kXyz0);
            gs.writeRegister(GS_REG_UV, kUv1);
            gs.writeRegister(GS_REG_XYZ2, kXyz1);

            GSFrameReg preferredSource{};
            uint32_t preferredDestFbp = 0u;
            t.IsTrue(gs.getPreferredDisplaySource(preferredSource, preferredDestFbp),
                     "fullscreen display-copy sprites should record their source frame for host presentation");
            t.Equals(preferredDestFbp, 150u,
                     "preferred presentation tracking should target the copied display page");
            t.Equals(preferredSource.fbp, 0u,
                     "preferred presentation tracking should expose the copy source frame base");
            t.Equals(preferredSource.fbw, 10u,
                     "preferred presentation tracking should expose the copy source width");
            t.Equals(static_cast<uint32_t>(preferredSource.psm), static_cast<uint32_t>(GS_PSM_CT32),
                     "preferred presentation tracking should expose the copy source format");

            gs.writeRegister(GS_REG_PRIM, static_cast<uint64_t>(GS_PRIM_POINT) | (1ull << 9));
            gs.writeRegister(GS_REG_RGBAQ, 0xFFFFFFFFull);
            gs.writeRegister(GS_REG_XYZ2, kXyz0);

            t.IsFalse(gs.getPreferredDisplaySource(preferredSource, preferredDestFbp),
                      "non-copy primitives that touch the display target should invalidate the preferred presentation source");
        });

        tc.Run("latched host presentation frame stays stable until the next latch", [](TestCase &t)
        {
            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            GSRegisters regs{};
            regs.pmode = 1ull;
            regs.dispfb1 =
                150ull |
                (10ull << 9) |
                (static_cast<uint64_t>(GS_PSM_CT32) << 15);
            regs.display1 =
                (639ull << 32) |
                (447ull << 44);

            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), &regs);

            constexpr uint32_t kDisplayPixel = 0x00332211u;
            constexpr uint32_t kSourcePixel = 0x00665544u;
            constexpr uint32_t kUpdatedSourcePixel = 0x00998877u;
            writeReferenceFramePSMCT32Pixel(vram, 150u, 10u, 0u, 0u, kDisplayPixel);
            std::memcpy(vram.data() + 0u, &kSourcePixel, sizeof(kSourcePixel));

            constexpr uint64_t kFrame2 =
                150ull |
                (10ull << 16) |
                (static_cast<uint64_t>(GS_PSM_CT32) << 24);
            constexpr uint64_t kZbuf2 = (1ull << 32);
            constexpr uint64_t kScissor2 =
                (0ull << 0) |
                (639ull << 16) |
                (0ull << 32) |
                (479ull << 48);
            constexpr uint64_t kXYOffset2 =
                (static_cast<uint64_t>(1728u << 4) << 0) |
                (static_cast<uint64_t>(1808u << 4) << 32);
            constexpr uint64_t kAlpha2 = 0x6000000064ull;
            constexpr uint64_t kTest2 = 0x30000ull;
            constexpr uint64_t kTex0_2 =
                (0ull << 0) |
                (10ull << 14) |
                (static_cast<uint64_t>(GS_PSM_CT32) << 20) |
                (10ull << 26) |
                (9ull << 30) |
                (1ull << 34);
            constexpr uint64_t kPrimCopy =
                static_cast<uint64_t>(GS_PRIM_SPRITE) |
                (1ull << 4) |
                (1ull << 6) |
                (1ull << 8) |
                (1ull << 9);
            constexpr uint64_t kXyz0 =
                (static_cast<uint64_t>(1728u << 4) << 0) |
                (static_cast<uint64_t>(1808u << 4) << 16) |
                (256ull << 32);
            constexpr uint64_t kXyz1 =
                (static_cast<uint64_t>(2368u << 4) << 0) |
                (static_cast<uint64_t>(2288u << 4) << 16) |
                (256ull << 32);
            constexpr uint64_t kUv0 =
                (8ull << 0) |
                (8ull << 16);
            constexpr uint64_t kUv1 =
                ((8ull + (640ull * 16ull)) << 0) |
                ((8ull + (480ull * 16ull)) << 16);

            gs.writeRegister(GS_REG_FRAME_2, kFrame2);
            gs.writeRegister(GS_REG_ZBUF_2, kZbuf2);
            gs.writeRegister(GS_REG_SCISSOR_2, kScissor2);
            gs.writeRegister(GS_REG_XYOFFSET_2, kXYOffset2);
            gs.writeRegister(GS_REG_ALPHA_2, kAlpha2);
            gs.writeRegister(GS_REG_TEST_2, kTest2);
            gs.writeRegister(GS_REG_TEX0_2, kTex0_2);
            gs.writeRegister(GS_REG_PRIM, kPrimCopy);
            gs.writeRegister(GS_REG_RGBAQ, 0x80808080ull);
            gs.writeRegister(GS_REG_UV, kUv0);
            gs.writeRegister(GS_REG_XYZ2, kXyz0);
            gs.writeRegister(GS_REG_UV, kUv1);
            gs.writeRegister(GS_REG_XYZ2, kXyz1);

            gs.latchHostPresentationFrame();

            std::vector<uint8_t> latchedFrame;
            uint32_t latchedWidth = 0u;
            uint32_t latchedHeight = 0u;
            uint32_t displayFbp = 0u;
            uint32_t sourceFbp = 0u;
            bool usedPreferred = false;
            t.IsTrue(gs.copyLatchedHostPresentationFrame(latchedFrame,
                                                         latchedWidth,
                                                         latchedHeight,
                                                         &displayFbp,
                                                         &sourceFbp,
                                                         &usedPreferred),
                     "host presentation latch should produce a readable frame");
            t.Equals(displayFbp, 150u,
                     "latched host presentation should remember the selected display page");
            t.Equals(sourceFbp, 0u,
                     "latched host presentation should switch to the fullscreen copy source");
            t.IsTrue(usedPreferred,
                     "latched host presentation should record when it used the preferred copy source");
            t.Equals(latchedWidth, 640u,
                     "latched host presentation should preserve display width");
            t.Equals(latchedHeight, 448u,
                     "latched host presentation should preserve display height");
            t.Equals(static_cast<uint32_t>(latchedFrame[0]), 0x44u,
                     "latched host presentation should expose the source frame RGB data");
            t.Equals(static_cast<uint32_t>(latchedFrame[1]), 0x55u,
                     "latched host presentation should preserve the source frame green channel");
            t.Equals(static_cast<uint32_t>(latchedFrame[2]), 0x66u,
                     "latched host presentation should preserve the source frame blue channel");
            t.Equals(static_cast<uint32_t>(latchedFrame[3]), 0xFFu,
                     "latched host presentation should normalize framebuffer alpha for host upload");

            std::memcpy(vram.data() + 0u, &kUpdatedSourcePixel, sizeof(kUpdatedSourcePixel));

            std::vector<uint8_t> staleFrame;
            uint32_t staleWidth = 0u;
            uint32_t staleHeight = 0u;
            t.IsTrue(gs.copyLatchedHostPresentationFrame(staleFrame, staleWidth, staleHeight),
                     "latched host presentation should remain readable without relatching");
            t.Equals(static_cast<uint32_t>(staleFrame[0]), 0x44u,
                     "latched host presentation should stay stable until the next latch");

            gs.latchHostPresentationFrame();

            std::vector<uint8_t> refreshedFrame;
            uint32_t refreshedWidth = 0u;
            uint32_t refreshedHeight = 0u;
            t.IsTrue(gs.copyLatchedHostPresentationFrame(refreshedFrame, refreshedWidth, refreshedHeight),
                     "latched host presentation should refresh after a new latch");
            t.Equals(static_cast<uint32_t>(refreshedFrame[0]), 0x77u,
                     "relatching should pick up the updated source frame contents");
        });

        tc.Run("latched host presentation frame is returned tightly packed for narrower display widths", [](TestCase &t)
        {
            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            GSRegisters regs{};
            regs.pmode = 1ull;
            regs.dispfb1 =
                150ull |
                (1ull << 9) |
                (static_cast<uint64_t>(GS_PSM_CT32) << 15);
            regs.display1 =
                (63ull << 32) |
                (63ull << 44);

            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), &regs);

            constexpr uint32_t kTopLeft = 0xFF332211u;
            constexpr uint32_t kTopRight = 0xFF665544u;
            constexpr uint32_t kBottomLeft = 0xFF998877u;
            constexpr uint32_t kBottomRight = 0xFFCCBBAAu;
            writeReferenceFramePSMCT32Pixel(vram, 150u, 1u, 0u, 0u, kTopLeft);
            writeReferenceFramePSMCT32Pixel(vram, 150u, 1u, 1u, 0u, kTopRight);
            writeReferenceFramePSMCT32Pixel(vram, 150u, 1u, 0u, 1u, kBottomLeft);
            writeReferenceFramePSMCT32Pixel(vram, 150u, 1u, 1u, 1u, kBottomRight);

            gs.latchHostPresentationFrame();

            std::vector<uint8_t> latchedFrame;
            uint32_t latchedWidth = 0u;
            uint32_t latchedHeight = 0u;
            t.IsTrue(gs.copyLatchedHostPresentationFrame(latchedFrame, latchedWidth, latchedHeight),
                     "latched host presentation should be readable for narrow display widths");
            t.Equals(latchedWidth, 64u,
                     "latched host presentation should preserve the decoded display width");
            t.Equals(latchedHeight, 64u,
                     "latched host presentation should preserve the decoded display height");
            t.Equals(static_cast<uint32_t>(latchedFrame.size()), 64u * 64u * 4u,
                     "latched host presentation should return a tightly packed RGBA buffer");

            uint32_t pixel = 0u;
            std::memcpy(&pixel, latchedFrame.data() + 0u, sizeof(pixel));
            t.Equals(pixel, kTopLeft,
                     "latched host presentation should keep the first row intact");
            std::memcpy(&pixel, latchedFrame.data() + 4u, sizeof(pixel));
            t.Equals(pixel, kTopRight,
                     "latched host presentation should pack the first row contiguously");
            std::memcpy(&pixel, latchedFrame.data() + (64u * 4u), sizeof(pixel));
            t.Equals(pixel, kBottomLeft,
                     "latched host presentation should start the second row immediately after the first");
            std::memcpy(&pixel, latchedFrame.data() + (64u * 4u) + 4u, sizeof(pixel));
            t.Equals(pixel, kBottomRight,
                     "latched host presentation should preserve subsequent rows without the internal 640-pixel stride");
        });

        tc.Run("latched host presentation reads preferred CT32 source with GS swizzle", [](TestCase &t)
        {
            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            GSRegisters regs{};
            regs.pmode = 1ull;
            regs.dispfb1 =
                150ull |
                (10ull << 9) |
                (static_cast<uint64_t>(GS_PSM_CT32) << 15);
            regs.display1 =
                (639ull << 32) |
                (447ull << 44);

            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), &regs);

            constexpr uint32_t kSourceTbp0 = 64u;
            constexpr uint32_t kSourcePixelRow1 = 0x00665544u;
            constexpr uint32_t kDisplayPixelRow1 = 0x00CCBBAAu;
            const uint32_t swizzledSourceOff = GSPSMCT32::addrPSMCT32(kSourceTbp0, 10u, 0u, 1u);
            std::memcpy(vram.data() + swizzledSourceOff, &kSourcePixelRow1, sizeof(kSourcePixelRow1));
            writeReferenceFramePSMCT32Pixel(vram, 150u, 10u, 0u, 1u, kDisplayPixelRow1);

            constexpr uint64_t kFrame2 =
                150ull |
                (10ull << 16) |
                (static_cast<uint64_t>(GS_PSM_CT32) << 24);
            constexpr uint64_t kZbuf2 = (static_cast<uint64_t>(1) << 32);
            constexpr uint64_t kScissor2 =
                (0ull << 0) |
                (639ull << 16) |
                (0ull << 32) |
                (479ull << 48);
            constexpr uint64_t kXYOffset2 =
                (static_cast<uint64_t>(1728u << 4) << 0) |
                (static_cast<uint64_t>(1808u << 4) << 32);
            constexpr uint64_t kAlpha2 = 0x6000000064ull;
            constexpr uint64_t kTest2 = 0x30000ull;
            constexpr uint64_t kTex0_2 =
                (static_cast<uint64_t>(kSourceTbp0) << 0) |
                (10ull << 14) |
                (static_cast<uint64_t>(GS_PSM_CT32) << 20) |
                (10ull << 26) |
                (9ull << 30) |
                (1ull << 34);
            constexpr uint64_t kPrimCopy =
                static_cast<uint64_t>(GS_PRIM_SPRITE) |
                (1ull << 4) |
                (1ull << 6) |
                (1ull << 8) |
                (1ull << 9);
            constexpr uint64_t kXyz0 =
                (static_cast<uint64_t>(1728u << 4) << 0) |
                (static_cast<uint64_t>(1808u << 4) << 16) |
                (256ull << 32);
            constexpr uint64_t kXyz1 =
                (static_cast<uint64_t>(2368u << 4) << 0) |
                (static_cast<uint64_t>(2288u << 4) << 16) |
                (256ull << 32);
            constexpr uint64_t kUv0 =
                (8ull << 0) |
                (8ull << 16);
            constexpr uint64_t kUv1 =
                ((8ull + (640ull * 16ull)) << 0) |
                ((8ull + (480ull * 16ull)) << 16);

            gs.writeRegister(GS_REG_FRAME_2, kFrame2);
            gs.writeRegister(GS_REG_ZBUF_2, kZbuf2);
            gs.writeRegister(GS_REG_SCISSOR_2, kScissor2);
            gs.writeRegister(GS_REG_XYOFFSET_2, kXYOffset2);
            gs.writeRegister(GS_REG_ALPHA_2, kAlpha2);
            gs.writeRegister(GS_REG_TEST_2, kTest2);
            gs.writeRegister(GS_REG_TEX0_2, kTex0_2);
            gs.writeRegister(GS_REG_PRIM, kPrimCopy);
            gs.writeRegister(GS_REG_RGBAQ, 0x80808080ull);
            gs.writeRegister(GS_REG_UV, kUv0);
            gs.writeRegister(GS_REG_XYZ2, kXyz0);
            gs.writeRegister(GS_REG_UV, kUv1);
            gs.writeRegister(GS_REG_XYZ2, kXyz1);

            gs.latchHostPresentationFrame();

            std::vector<uint8_t> latchedFrame;
            uint32_t latchedWidth = 0u;
            uint32_t latchedHeight = 0u;
            uint32_t displayFbp = 0u;
            uint32_t sourceFbp = 0u;
            bool usedPreferred = false;
            t.IsTrue(gs.copyLatchedHostPresentationFrame(latchedFrame,
                                                         latchedWidth,
                                                         latchedHeight,
                                                         &displayFbp,
                                                         &sourceFbp,
                                                         &usedPreferred),
                     "preferred-source presentation should produce a host frame");
            t.IsTrue(usedPreferred,
                     "preferred-source presentation should use the fullscreen copy source");
            t.Equals(displayFbp, 150u,
                     "preferred-source presentation should still target the display page");
            t.Equals(sourceFbp, kSourceTbp0,
                     "preferred-source presentation should report the CT32 source frame");

            const size_t row1Off = 640u * 4u;
            t.Equals(static_cast<uint32_t>(latchedFrame[row1Off + 0u]), 0x44u,
                     "preferred-source presentation should read row 1 red from the swizzled CT32 source");
            t.Equals(static_cast<uint32_t>(latchedFrame[row1Off + 1u]), 0x55u,
                     "preferred-source presentation should read row 1 green from the swizzled CT32 source");
            t.Equals(static_cast<uint32_t>(latchedFrame[row1Off + 2u]), 0x66u,
                     "preferred-source presentation should read row 1 blue from the swizzled CT32 source");
            t.Equals(static_cast<uint32_t>(latchedFrame[row1Off + 3u]), 0xFFu,
                     "preferred-source presentation should normalize row 1 alpha for the host frame");
        });

        tc.Run("latched host presentation reads direct CT32 display frames with GS swizzle", [](TestCase &t)
        {
            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            GSRegisters regs{};
            regs.pmode = 0x0001ull;
            regs.dispfb1 =
                150ull |
                (10ull << 9) |
                (static_cast<uint64_t>(GS_PSM_CT32) << 15);
            regs.display1 =
                (639ull << 32) |
                (447ull << 44);

            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), &regs);

            constexpr uint32_t kRow1Pixel =
                0x44u |
                (0x55u << 8) |
                (0x66u << 16) |
                (0x77u << 24);
            constexpr uint32_t kLinearGarbageRow1 =
                0xAAu |
                (0xBBu << 8) |
                (0xCCu << 16) |
                (0xDDu << 24);
            constexpr size_t kHostRow1Off = 640u * 4u;

            writeReferenceFramePSMCT32Pixel(vram, 150u, 10u, 0u, 1u, kRow1Pixel);
            std::memcpy(vram.data() + (150u * 8192u) + kHostRow1Off, &kLinearGarbageRow1, sizeof(kLinearGarbageRow1));

            gs.latchHostPresentationFrame();

            std::vector<uint8_t> latchedFrame;
            uint32_t latchedWidth = 0u;
            uint32_t latchedHeight = 0u;
            uint32_t displayFbp = 0u;
            bool usedPreferred = false;
            t.IsTrue(gs.copyLatchedHostPresentationFrame(latchedFrame,
                                                         latchedWidth,
                                                         latchedHeight,
                                                         &displayFbp,
                                                         nullptr,
                                                         &usedPreferred),
                     "direct CT32 display presentation should produce a host frame");
            t.Equals(displayFbp, 150u,
                     "direct CT32 presentation should report the active display page");
            t.IsFalse(usedPreferred,
                      "direct CT32 presentation should not claim it used a preferred copy source");
            t.Equals(static_cast<uint32_t>(latchedFrame[kHostRow1Off + 0u]), 0x44u,
                     "direct CT32 presentation should read row 1 red from the GS-swizzled display page");
            t.Equals(static_cast<uint32_t>(latchedFrame[kHostRow1Off + 1u]), 0x55u,
                     "direct CT32 presentation should read row 1 green from the GS-swizzled display page");
            t.Equals(static_cast<uint32_t>(latchedFrame[kHostRow1Off + 2u]), 0x66u,
                     "direct CT32 presentation should read row 1 blue from the GS-swizzled display page");
            t.Equals(static_cast<uint32_t>(latchedFrame[kHostRow1Off + 3u]), 0xFFu,
                     "direct CT32 presentation should normalize row 1 alpha for the host frame");
        });

        tc.Run("latched host presentation merges both enabled PMODE circuits", [](TestCase &t)
        {
            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            GSRegisters regs{};
            regs.pmode = 0x8007ull;
            regs.dispfb1 =
                150ull |
                (10ull << 9) |
                (static_cast<uint64_t>(GS_PSM_CT32) << 15);
            regs.display1 =
                (639ull << 32) |
                (447ull << 44);
            regs.dispfb2 =
                0ull |
                (10ull << 9) |
                (static_cast<uint64_t>(GS_PSM_CT32) << 15);
            regs.display2 = regs.display1;

            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), &regs);

            constexpr uint32_t kCircuit1Pixel =
                200u |
                (0u << 8) |
                (0u << 16) |
                (64u << 24);
            constexpr uint32_t kCircuit2Pixel =
                0u |
                (0u << 8) |
                (200u << 16) |
                (255u << 24);

            writeReferenceFramePSMCT32Pixel(vram, 150u, 10u, 0u, 0u, kCircuit1Pixel);
            std::memcpy(vram.data(), &kCircuit2Pixel, sizeof(kCircuit2Pixel));

            gs.latchHostPresentationFrame();

            std::vector<uint8_t> latchedFrame;
            uint32_t latchedWidth = 0u;
            uint32_t latchedHeight = 0u;
            uint32_t displayFbp = 0u;
            bool usedPreferred = false;
            t.IsTrue(gs.copyLatchedHostPresentationFrame(latchedFrame,
                                                         latchedWidth,
                                                         latchedHeight,
                                                         &displayFbp,
                                                         nullptr,
                                                         &usedPreferred),
                     "dual-circuit PMODE presentation should produce a host frame");
            t.Equals(displayFbp, 150u,
                     "dual-circuit presentation should still report the primary display page");
            t.IsFalse(usedPreferred,
                      "dual-circuit PMODE presentation should not bypass the first circuit with the preferred-copy shortcut");
            t.Equals(latchedWidth, 640u,
                     "dual-circuit presentation should preserve the display width");
            t.Equals(latchedHeight, 448u,
                     "dual-circuit presentation should preserve the display height");
            t.Equals(static_cast<uint32_t>(latchedFrame[0]), 100u,
                     "dual-circuit presentation should blend the first circuit red channel over the second circuit");
            t.Equals(static_cast<uint32_t>(latchedFrame[1]), 0u,
                     "dual-circuit presentation should preserve a zero green channel");
            t.Equals(static_cast<uint32_t>(latchedFrame[2]), 100u,
                     "dual-circuit presentation should blend the second circuit blue channel under the first circuit");
            t.Equals(static_cast<uint32_t>(latchedFrame[3]), 0xFFu,
                     "dual-circuit presentation should normalize the final host alpha");
        });

        tc.Run("full movie presentation preserves framebuffer lines below the configured field", [](TestCase &t)
        {
            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            GSRegisters regs{};
            regs.pmode = 1u;
            regs.smode2 = 1u;
            regs.dispfb1 = 10ull << 9u;
            regs.display1 = (639ull << 32u) | (223ull << 44u);
            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), &regs);
            writeReferenceFramePSMCT32Pixel(vram, 0u, 10u, 0u, 300u, 0x800000A5u);

            std::vector<uint8_t> frame;
            uint32_t width = 0, height = 0;
            gs.latchHostPresentationFrame();
            t.IsTrue(gs.copyLatchedHostPresentationFrame(frame, width, height), "the ordinary field is readable");
            t.Equals(height, 224u, "ordinary presentation retains the configured field height");

            gs.latchHostPresentationFrame(448u);
            t.IsTrue(gs.copyLatchedHostPresentationFrame(frame, width, height), "the entire movie surface is readable");
            t.Equals(height, 448u, "movie presentation exposes the complete frame");
            t.IsTrue(frame.size() > 300u * 640u * 4u && frame[300u * 640u * 4u] == 0xA5u,
                     "movie presentation keeps a source pixel below the first field");
            t.Equals(regs.display1, (639ull << 32u) | (223ull << 44u), "the override only affects host presentation");
        });

        tc.Run("latched host presentation normalizes alpha for single-circuit display", [](TestCase &t)
        {
            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            GSRegisters regs{};
            regs.pmode = 0x0001ull;
            regs.dispfb1 =
                150ull |
                (10ull << 9) |
                (static_cast<uint64_t>(GS_PSM_CT32) << 15);
            regs.display1 =
                (639ull << 32) |
                (447ull << 44);

            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), &regs);

            constexpr uint32_t kPixel =
                0x22u |
                (0x44u << 8) |
                (0x66u << 16) |
                (0x01u << 24);
            writeReferenceFramePSMCT32Pixel(vram, 150u, 10u, 0u, 0u, kPixel);

            gs.latchHostPresentationFrame();

            std::vector<uint8_t> latchedFrame;
            uint32_t latchedWidth = 0u;
            uint32_t latchedHeight = 0u;
            t.IsTrue(gs.copyLatchedHostPresentationFrame(latchedFrame, latchedWidth, latchedHeight),
                     "single-circuit presentation should produce a host frame");
            t.Equals(static_cast<uint32_t>(latchedFrame[0]), 0x22u,
                     "single-circuit presentation should preserve the red channel");
            t.Equals(static_cast<uint32_t>(latchedFrame[1]), 0x44u,
                     "single-circuit presentation should preserve the green channel");
            t.Equals(static_cast<uint32_t>(latchedFrame[2]), 0x66u,
                     "single-circuit presentation should preserve the blue channel");
            t.Equals(static_cast<uint32_t>(latchedFrame[3]), 0xFFu,
                     "single-circuit presentation should upload an opaque host alpha");
        });

        tc.Run("latched host presentation preserves 480-line display height", [](TestCase &t)
        {
            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            GSRegisters regs{};
            regs.pmode = 0x0001ull;
            regs.dispfb1 =
                150ull |
                (10ull << 9) |
                (static_cast<uint64_t>(GS_PSM_CT32) << 15);
            regs.display1 =
                (639ull << 32) |
                (479ull << 44);

            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), &regs);

            constexpr uint32_t kLastRowPixel =
                0x12u |
                (0x34u << 8) |
                (0x56u << 16) |
                (0x78u << 24);
            writeReferenceFramePSMCT32Pixel(vram, 150u, 10u, 0u, 479u, kLastRowPixel);

            gs.latchHostPresentationFrame();

            std::vector<uint8_t> latchedFrame;
            uint32_t latchedWidth = 0u;
            uint32_t latchedHeight = 0u;
            t.IsTrue(gs.copyLatchedHostPresentationFrame(latchedFrame, latchedWidth, latchedHeight),
                     "480-line single-circuit presentation should produce a host frame");
            t.Equals(latchedWidth, 640u,
                     "480-line presentation should preserve the display width");
            t.Equals(latchedHeight, 480u,
                     "480-line presentation should preserve the full display height");

            const size_t lastRowOffset = static_cast<size_t>(479u) * 640u * 4u;
            t.Equals(static_cast<uint32_t>(latchedFrame[lastRowOffset + 0u]), 0x12u,
                     "480-line presentation should keep the last row red channel");
            t.Equals(static_cast<uint32_t>(latchedFrame[lastRowOffset + 1u]), 0x34u,
                     "480-line presentation should keep the last row green channel");
            t.Equals(static_cast<uint32_t>(latchedFrame[lastRowOffset + 2u]), 0x56u,
                     "480-line presentation should keep the last row blue channel");
            t.Equals(static_cast<uint32_t>(latchedFrame[lastRowOffset + 3u]), 0xFFu,
                     "single-circuit presentation should normalize the last row alpha");
        });

        tc.Run("latched host presentation line-doubles interlaced field output", [](TestCase &t)
        {
            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            GSRegisters regs{};
            regs.pmode = 0x0001ull;
            regs.smode2 = 0x0001ull; // interlaced, field mode
            regs.dispfb1 =
                0ull |
                (10ull << 9) |
                (static_cast<uint64_t>(GS_PSM_CT32) << 15);
            regs.display1 =
                (639ull << 32) |
                (447ull << 44);

            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), &regs);

            constexpr uint32_t kLine0 = 0x000000FFu;
            constexpr uint32_t kLine1 = 0x0000FF00u;
            constexpr uint32_t kLine2 = 0x00FF0000u;
            constexpr uint32_t kLine3 = 0x00FFFF00u;
            writeReferencePSMCT32Pixel(vram, 0u, 10u, 0u, 0u, kLine0);
            writeReferencePSMCT32Pixel(vram, 0u, 10u, 0u, 1u, kLine1);
            writeReferencePSMCT32Pixel(vram, 0u, 10u, 0u, 2u, kLine2);
            writeReferencePSMCT32Pixel(vram, 0u, 10u, 0u, 3u, kLine3);

            gs.latchHostPresentationFrame();

            std::vector<uint8_t> latchedFrame;
            uint32_t latchedWidth = 0u;
            uint32_t latchedHeight = 0u;
            t.IsTrue(gs.copyLatchedHostPresentationFrame(latchedFrame, latchedWidth, latchedHeight),
                     "interlaced field presentation should produce a host frame");
            t.Equals(latchedWidth, 640u,
                     "field presentation should preserve display width");
            t.Equals(latchedHeight, 448u,
                     "field presentation should preserve display height");

            auto pixelAtRow = [&](uint32_t row) -> uint32_t
            {
                const size_t off = static_cast<size_t>(row) * 640u * 4u;
                return static_cast<uint32_t>(latchedFrame[off + 0u]) |
                       (static_cast<uint32_t>(latchedFrame[off + 1u]) << 8) |
                       (static_cast<uint32_t>(latchedFrame[off + 2u]) << 16);
            };

            const uint32_t row0 = pixelAtRow(0u);
            const uint32_t row1 = pixelAtRow(1u);
            const uint32_t row2 = pixelAtRow(2u);
            const uint32_t row3 = pixelAtRow(3u);

            t.Equals(row0, row1,
                     "field presentation should duplicate the active field into the next scanline");
            t.Equals(row2, row3,
                     "field presentation should duplicate later field scanlines as well");
            t.IsTrue(row0 != row2,
                     "field presentation should still preserve different source content across field rows");
        });

        tc.Run("GIF PACKED A+D writes DISPFB1 and DISPLAY1 privileged registers", [](TestCase &t)
        {
            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            GSRegisters regs{};
            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), &regs);

            std::vector<uint8_t> packet;
            appendU64(packet, makeGifTag(2u, GIF_FMT_PACKED, 1u, true));
            appendU64(packet, 0x0Eull); // REGS[0] = A+D

            const uint64_t dispfb1 = 0x0123456789ABCDEFull;
            const uint64_t display1 = 0x1111222233334444ull;
            appendU64(packet, dispfb1);
            appendU64(packet, 0x59ull); // DISPFB1
            appendU64(packet, display1);
            appendU64(packet, 0x5Aull); // DISPLAY1

            gs.processGIFPacket(packet.data(), static_cast<uint32_t>(packet.size()));

            t.Equals(regs.dispfb1, dispfb1, "A+D should write GS DISPFB1");
            t.Equals(regs.display1, display1, "A+D should write GS DISPLAY1");
        });

        tc.Run("GIF PACKED A+D writes DISPFB2 and DISPLAY2 privileged registers", [](TestCase &t)
        {
            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            GSRegisters regs{};
            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), &regs);

            std::vector<uint8_t> packet;
            appendU64(packet, makeGifTag(2u, GIF_FMT_PACKED, 1u, true));
            appendU64(packet, 0x0Eull); // REGS[0] = A+D

            const uint64_t dispfb2 = 0x2222333344445555ull;
            const uint64_t display2 = 0x6666777788889999ull;
            appendU64(packet, dispfb2);
            appendU64(packet, 0x5Bull); // DISPFB2
            appendU64(packet, display2);
            appendU64(packet, 0x5Cull); // DISPLAY2

            gs.processGIFPacket(packet.data(), static_cast<uint32_t>(packet.size()));

            t.Equals(regs.dispfb2, dispfb2, "A+D should write GS DISPFB2");
            t.Equals(regs.display2, display2, "A+D should write GS DISPLAY2");
        });

        tc.Run("reserved PSM 0x3F uses null VRAM handlers", [](TestCase &t)
        {
            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0xA5u);
            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), nullptr);

            t.Equals(gs.ReadVram(0x3Fu, 0u, 1u, 0u, 0u), 0u,
                     "reserved PSM reads should use the null handler");

            gs.WriteVram(0x3Fu, 0u, 1u, 0u, 0u, 0x0005180Bu);
            t.Equals(static_cast<uint32_t>(vram[0]), 0xA5u,
                     "reserved PSM writes should leave VRAM unchanged");
        });

        tc.Run("PSMT4 address mapping matches GS manual layout", [](TestCase &t)
        {
            constexpr uint32_t kBaseBlock = 0u;
            constexpr uint32_t kWidth = 2u; // One 128x128 PSMT4 page.

            t.Equals(GSPSMT4::addrPSMT4(kBaseBlock, kWidth, 0u, 0u), 0u,
                     "PSMT4 origin should map to nibble offset 0");
            t.Equals(GSPSMT4::addrPSMT4(kBaseBlock, kWidth, 1u, 0u), 8u,
                     "PSMT4 x=1 should advance to the next packed nibble group");
            t.Equals(GSPSMT4::addrPSMT4(kBaseBlock, kWidth, 0u, 1u), 16u,
                     "PSMT4 second source row should follow the manual's row packing");
            t.Equals(GSPSMT4::addrPSMT4(kBaseBlock, kWidth, 0u, 2u), 65u,
                     "PSMT4 third source row should include the manual's odd-row permutation");
            t.Equals(GSPSMT4::addrPSMT4(kBaseBlock, kWidth, 0u, 3u), 81u,
                     "PSMT4 fourth source row should stay in the first block's manual column layout");
            t.Equals(GSPSMT4::addrPSMT4(kBaseBlock, kWidth, 31u, 15u), 511u,
                     "PSMT4 final texel in the first 32x16 block should land at the end of the block");
            t.Equals(GSPSMT4::addrPSMT4(kBaseBlock, kWidth, 32u, 0u), 1024u,
                     "PSMT4 x=32 should advance to the next swizzled block in the page");
            t.Equals(GSPSMT4::addrPSMT4(kBaseBlock, kWidth, 32u, 16u), 1536u,
                     "PSMT4 x=32,y=16 should follow the manual's second block-row permutation");
            t.Equals(GSPSMT4::addrPSMT4(kBaseBlock, kWidth, 64u, 0u), 4096u,
                     "PSMT4 x=64 should advance to the third swizzled block column in the page");
            t.Equals(GSPSMT4::addrPSMT4(kBaseBlock, kWidth, 96u, 112u), 15872u,
                     "PSMT4 bottom-right block origin should match the manual's page permutation");
            t.Equals(GSPSMT4::addrPSMT4(kBaseBlock, kWidth, 127u, 127u), 16383u,
                     "PSMT4 final texel in a 128x128 page should land at the end of the page");
            t.Equals(GSPSMT4::addrPSMT4(kBaseBlock, kWidth, 128u, 0u), 16384u,
                     "PSMT4 x=128 should advance to the next page of nibble addresses");
        });

        tc.Run("PSMT4 large atlases keep manual page layout across 512x512 textures", [](TestCase &t)
        {
            constexpr uint32_t kBaseBlock = 64u;
            constexpr uint32_t kWidth = 8u; // 512 pixel-wide T4 atlas, like Veronica font pages.
            constexpr uint32_t kCoords[][2] = {
                {0u, 0u},
                {31u, 15u},
                {32u, 0u},
                {95u, 31u},
                {127u, 127u},
                {128u, 0u},
                {255u, 127u},
                {256u, 0u},
                {383u, 127u},
                {384u, 128u},
                {511u, 511u},
            };

            for (const auto &coord : kCoords)
            {
                const uint32_t x = coord[0];
                const uint32_t y = coord[1];
                t.Equals(GSPSMT4::addrPSMT4(kBaseBlock, kWidth, x, y),
                         referenceAddrPSMT4(kBaseBlock, kWidth, x, y),
                         "PSMT4 512x512 atlas mapping should match the GS manual for every sampled page boundary");
            }
        });

        tc.Run("GS T4 triangle sampling reads manual-layout texels from a 512x512 atlas", [](TestCase &t)
        {
            constexpr uint32_t kTexTbp = 64u;
            constexpr uint32_t kClutCbp = 128u;
            constexpr uint64_t kFrame =
                (0ull << 0) |
                (1ull << 16) |
                (static_cast<uint64_t>(GS_PSM_CT32) << 24);
            constexpr uint64_t kZbuf = (1ull << 32);
            constexpr uint64_t kScissor =
                (0ull << 0) |
                (4ull << 16) |
                (0ull << 32) |
                (4ull << 48);
            constexpr uint64_t kTex0 =
                (static_cast<uint64_t>(kTexTbp) << 0) |
                (8ull << 14) |
                (static_cast<uint64_t>(GS_PSM_T4) << 20) |
                (9ull << 26) |
                (9ull << 30) |
                (1ull << 34) |
                (1ull << 35) |
                (static_cast<uint64_t>(kClutCbp) << 37) |
                (static_cast<uint64_t>(GS_PSM_CT32) << 51) |
                (1ull << 55) |
                (1ull << 61);
            constexpr uint64_t kPrim =
                static_cast<uint64_t>(GS_PRIM_TRIANGLE) |
                (1ull << 4);
            constexpr uint64_t kRgbaq = 0x3F80000080808080ull;

            auto packFloat = [](float value) -> uint32_t
            {
                uint32_t bits = 0u;
                std::memcpy(&bits, &value, sizeof(bits));
                return bits;
            };

            auto packSt = [&](float s, float tVal) -> uint64_t
            {
                return static_cast<uint64_t>(packFloat(s)) |
                       (static_cast<uint64_t>(packFloat(tVal)) << 32);
            };

            const struct SampleCase
            {
                uint32_t x;
                uint32_t y;
                uint8_t index;
                uint32_t color;
            } cases[] = {
                {5u, 5u, 1u, 0xFF0000FFu},
                {129u, 5u, 2u, 0xFF00FF00u},
                {257u, 5u, 3u, 0xFFFF0000u},
                {385u, 129u, 4u, 0xFFFFFFFFu},
            };

            for (const auto &sample : cases)
            {
                std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
                GS gs;
                gs.init(vram.data(), static_cast<uint32_t>(vram.size()), nullptr);

                writeReferencePSMT4Texel(vram, kTexTbp, 8u, sample.x, sample.y, sample.index);
                const uint32_t clutOff = referenceAddrPSMCT32(kClutCbp, 1u, sample.index, 0u);
                std::memcpy(vram.data() + clutOff, &sample.color, sizeof(sample.color));

                gs.writeRegister(GS_REG_FRAME_1, kFrame);
                gs.writeRegister(GS_REG_ZBUF_1, kZbuf);
                gs.writeRegister(GS_REG_SCISSOR_1, kScissor);
                gs.writeRegister(GS_REG_XYOFFSET_1, 0ull);
                gs.writeRegister(GS_REG_TEST_1, 0x30000ull);
                gs.writeRegister(GS_REG_ALPHA_1, 0ull);
                gs.writeRegister(GS_REG_TEX0_1, kTex0);
                gs.writeRegister(GS_REG_TEX1_1, 0ull);
                gs.writeRegister(GS_REG_PRIM, kPrim);
                gs.writeRegister(GS_REG_RGBAQ, kRgbaq);

                const float s = (static_cast<float>(sample.x) + 0.25f) / 512.0f;
                const float tVal = (static_cast<float>(sample.y) + 0.25f) / 512.0f;
                gs.writeRegister(GS_REG_ST, packSt(s, tVal));
                gs.writeRegister(GS_REG_XYZ2, 0ull);
                gs.writeRegister(GS_REG_ST, packSt(s, tVal));
                gs.writeRegister(GS_REG_XYZ2, (64ull << 0) | (0ull << 16));
                gs.writeRegister(GS_REG_ST, packSt(s, tVal));
                gs.writeRegister(GS_REG_XYZ2, (0ull << 0) | (64ull << 16));

                const uint32_t pixel = readReferencePSMCT32Pixel(vram, 0u, 1u, 1u, 1u);
                t.Equals(pixel, sample.color,
                         "T4 triangle sampling should fetch the manual-layout atlas texel from the correct 128x128 page");
            }
        });

        tc.Run("PSMT8 address mapping matches Veronica Conv8to32 layout", [](TestCase &t)
        {
            constexpr uint32_t kBaseBlock = 0u;
            constexpr uint32_t kWidth = 2u; // One 128x64 PSMT8 page.

            t.Equals(GSPSMT8::addrPSMT8(kBaseBlock, kWidth, 0u, 0u), 0u,
                     "PSMT8 origin should map to byte offset 0");
            t.Equals(GSPSMT8::addrPSMT8(kBaseBlock, kWidth, 1u, 0u), 4u,
                     "PSMT8 x=1 should follow Veronica's Conv8to32 byte interleave");
            t.Equals(GSPSMT8::addrPSMT8(kBaseBlock, kWidth, 0u, 1u), 8u,
                     "PSMT8 second source row should land on the next Conv8to32 row stride");
            t.Equals(GSPSMT8::addrPSMT8(kBaseBlock, kWidth, 0u, 2u), 33u,
                     "PSMT8 third source row should preserve Veronica's odd-row shuffle");
            t.Equals(GSPSMT8::addrPSMT8(kBaseBlock, kWidth, 0u, 3u), 41u,
                     "PSMT8 fourth source row should preserve Veronica's alternating block rows");
            t.Equals(GSPSMT8::addrPSMT8(kBaseBlock, kWidth, 15u, 15u), 255u,
                     "PSMT8 final texel in the first 16x16 block should end at byte 255");
            t.Equals(GSPSMT8::addrPSMT8(kBaseBlock, kWidth, 16u, 0u), 256u,
                     "PSMT8 x=16 should advance to the next 16x16 block");
            t.Equals(GSPSMT8::addrPSMT8(kBaseBlock, kWidth, 16u, 16u), 768u,
                     "PSMT8 x=16,y=16 should include both block-column and block-row offsets");
            t.Equals(GSPSMT8::addrPSMT8(kBaseBlock, kWidth, 32u, 0u), 1024u,
                     "PSMT8 x=32 should advance to the third block column in the page");
            t.Equals(GSPSMT8::addrPSMT8(kBaseBlock, kWidth, 64u, 0u), 4096u,
                     "PSMT8 x=64 should advance to the second page half");
            t.Equals(GSPSMT8::addrPSMT8(kBaseBlock, kWidth, 96u, 48u), 7680u,
                     "PSMT8 lower-right interior block should follow Veronica's page permutation");
            t.Equals(GSPSMT8::addrPSMT8(kBaseBlock, kWidth, 127u, 63u), 8191u,
                     "PSMT8 final texel in a 128x64 page should land at the final byte");
        });

        tc.Run("GIF REGLIST with odd register count consumes 128-bit padding before next tag", [](TestCase &t)
        {
            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), nullptr);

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

            std::vector<uint8_t> packet;
            appendU64(packet, makeGifTag(1u, GIF_FMT_REGLIST, 1u, false));
            appendU64(packet, 0x0ull); // REGS[0] = PRIM
            appendU64(packet, 0x0000000000000006ull); // PRIM write
            appendU64(packet, 0xDEADBEEFCAFEBABEull); // required REGLIST pad qword

            appendU64(packet, makeGifTag(1u, GIF_FMT_IMAGE, 0u, true));
            appendU64(packet, 0ull);
            const uint8_t payload[16] = {
                0x31u, 0x32u, 0x33u, 0x34u,
                0x35u, 0x36u, 0x37u, 0x38u,
                0x39u, 0x3Au, 0x3Bu, 0x3Cu,
                0x3Du, 0x3Eu, 0x3Fu, 0x40u,
            };
            packet.insert(packet.end(), payload, payload + sizeof(payload));

            gs.processGIFPacket(packet.data(), static_cast<uint32_t>(packet.size()));

            bool imageOk = true;
            for (uint32_t x = 0; x < 4u && imageOk; ++x)
            {
                const uint32_t off = referenceAddrPSMCT32(0u, 1u, x, 0u);
                for (uint32_t c = 0; c < 4u; ++c)
                {
                    if (vram[off + c] != payload[x * 4u + c])
                    {
                        imageOk = false;
                        break;
                    }
                }
            }
            t.IsTrue(imageOk, "odd REGLIST payload should not corrupt alignment of the following IMAGE tag");
        });

        tc.Run("GIF REGLIST NREG=0 is treated as sixteen descriptors", [](TestCase &t)
        {
            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), nullptr);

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

            std::vector<uint8_t> packet;
            appendU64(packet, makeGifTag(1u, GIF_FMT_REGLIST, 0u, false)); // NREG=0 -> 16 regs
            appendU64(packet, 0ull); // 16x PRIM descriptors
            for (uint32_t i = 0; i < 16u; ++i)
            {
                appendU64(packet, static_cast<uint64_t>(i));
            }

            appendU64(packet, makeGifTag(1u, GIF_FMT_IMAGE, 0u, true));
            appendU64(packet, 0ull);
            const uint8_t payload[16] = {
                0x51u, 0x52u, 0x53u, 0x54u,
                0x55u, 0x56u, 0x57u, 0x58u,
                0x59u, 0x5Au, 0x5Bu, 0x5Cu,
                0x5Du, 0x5Eu, 0x5Fu, 0x60u,
            };
            packet.insert(packet.end(), payload, payload + sizeof(payload));

            gs.processGIFPacket(packet.data(), static_cast<uint32_t>(packet.size()));

            bool imageOk = true;
            for (uint32_t x = 0; x < 4u && imageOk; ++x)
            {
                const uint32_t off = referenceAddrPSMCT32(0u, 1u, x, 0u);
                for (uint32_t c = 0; c < 4u; ++c)
                {
                    if (vram[off + c] != payload[x * 4u + c])
                    {
                        imageOk = false;
                        break;
                    }
                }
            }
            t.IsTrue(imageOk, "NREG=0 REGLIST should consume 16 data words and keep following tag aligned");
        });

        tc.Run("GS SIGNAL and FINISH set CSR bits that clear by CSR write-one acknowledge", [](TestCase &t)
        {
            PS2Memory mem;
            t.IsTrue(mem.initialize(), "PS2Memory initialize should succeed");

            GS gs;
            gs.init(mem.getGSVRAM(), static_cast<uint32_t>(PS2_GS_VRAM_SIZE), &mem.gs());

            const uint64_t signalValue = (0xFFFFFFFFull << 32) | 0x11223344ull;
            gs.writeRegister(GS_REG_SIGNAL, signalValue);
            gs.writeRegister(GS_REG_FINISH, 0u);

            t.IsTrue((mem.gs().csr & 0x1ull) != 0ull, "SIGNAL should raise CSR.SIGNAL");
            t.IsTrue((mem.gs().csr & 0x2ull) != 0ull, "FINISH should raise CSR.FINISH");
            t.Equals(static_cast<uint32_t>(mem.gs().siglblid & 0xFFFFFFFFull), 0x11223344u, "SIGNAL should update SIGLBLID low dword");

            mem.write64(0x12001000u, 0x1ull);
            t.IsTrue((mem.gs().csr & 0x1ull) == 0ull, "writing CSR bit0 should acknowledge SIGNAL");
            t.IsTrue((mem.gs().csr & 0x2ull) != 0ull, "acknowledging SIGNAL should not clear FINISH");

            mem.write32(0x12001000u, 0x2u);
            t.IsTrue((mem.gs().csr & 0x2ull) == 0ull, "writing CSR bit1 should acknowledge FINISH");
        });

        tc.Run("GIF IMAGE packet writes host-to-local data into GS VRAM", [](TestCase &t)
        {
            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), nullptr);

            // Setup for host->local transfer to DBP=0, DBW=1, PSMCT32, rect 2x2.
            const uint64_t bitblt =
                (static_cast<uint64_t>(0u) << 0) |      // SBP
                (static_cast<uint64_t>(1u) << 16) |     // SBW
                (static_cast<uint64_t>(0u) << 24) |     // SPSM
                (static_cast<uint64_t>(0u) << 32) |     // DBP
                (static_cast<uint64_t>(1u) << 48) |     // DBW
                (static_cast<uint64_t>(0u) << 56);      // DPSM (CT32)
            gs.writeRegister(GS_REG_BITBLTBUF, bitblt);
            gs.writeRegister(GS_REG_TRXPOS, 0ull);
            gs.writeRegister(GS_REG_TRXREG, (2ull << 0) | (2ull << 32));
            gs.writeRegister(GS_REG_TRXDIR, 0ull);

            std::vector<uint8_t> packet;
            appendU64(packet, makeGifTag(1u, GIF_FMT_IMAGE, 0u, true));
            appendU64(packet, 0ull);

            const uint8_t payload[16] = {
                0x10u, 0x11u, 0x12u, 0x13u,
                0x20u, 0x21u, 0x22u, 0x23u,
                0x30u, 0x31u, 0x32u, 0x33u,
                0x40u, 0x41u, 0x42u, 0x43u,
            };
            packet.insert(packet.end(), payload, payload + sizeof(payload));

            gs.processGIFPacket(packet.data(), static_cast<uint32_t>(packet.size()));

            bool same = true;
            for (uint32_t y = 0; y < 2u && same; ++y)
            {
                for (uint32_t x = 0; x < 2u; ++x)
                {
                    const uint32_t pixelIndex = y * 2u + x;
                    const uint32_t off = referenceAddrPSMCT32(0u, 1u, x, y);
                    for (uint32_t c = 0; c < 4u; ++c)
                    {
                        if (vram[off + c] != payload[pixelIndex * 4u + c])
                        {
                            same = false;
                            break;
                        }
                    }
                    if (!same)
                        break;
                }
            }
            t.IsTrue(same, "GIF IMAGE transfer should write payload bytes into GS VRAM");
        });

        tc.Run("GIF FLG=3 (IMAGE2) packet writes host-to-local data like IMAGE", [](TestCase &t)
        {
            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), nullptr);

            // Setup for host->local transfer to DBP=0, DBW=1, PSMCT32, rect 2x2.
            const uint64_t bitblt =
                (static_cast<uint64_t>(0u) << 0) |      // SBP
                (static_cast<uint64_t>(1u) << 16) |     // SBW
                (static_cast<uint64_t>(0u) << 24) |     // SPSM
                (static_cast<uint64_t>(0u) << 32) |     // DBP
                (static_cast<uint64_t>(1u) << 48) |     // DBW
                (static_cast<uint64_t>(0u) << 56);      // DPSM (CT32)
            gs.writeRegister(GS_REG_BITBLTBUF, bitblt);
            gs.writeRegister(GS_REG_TRXPOS, 0ull);
            gs.writeRegister(GS_REG_TRXREG, (2ull << 0) | (2ull << 32));
            gs.writeRegister(GS_REG_TRXDIR, 0ull);

            std::vector<uint8_t> packet;
            appendU64(packet, makeGifTag(1u, GIF_FMT_DISABLED, 0u, true));
            appendU64(packet, 0ull);

            const uint8_t payload[16] = {
                0x10u, 0x11u, 0x12u, 0x13u,
                0x20u, 0x21u, 0x22u, 0x23u,
                0x30u, 0x31u, 0x32u, 0x33u,
                0x40u, 0x41u, 0x42u, 0x43u,
            };
            packet.insert(packet.end(), payload, payload + sizeof(payload));

            gs.processGIFPacket(packet.data(), static_cast<uint32_t>(packet.size()));

            bool same = true;
            for (uint32_t y = 0; y < 2u && same; ++y)
            {
                for (uint32_t x = 0; x < 2u; ++x)
                {
                    const uint32_t pixelIndex = y * 2u + x;
                    const uint32_t off = referenceAddrPSMCT32(0u, 1u, x, y);
                    for (uint32_t c = 0; c < 4u; ++c)
                    {
                        if (vram[off + c] != payload[pixelIndex * 4u + c])
                        {
                            same = false;
                            break;
                        }
                    }
                    if (!same)
                        break;
                }
            }
            t.IsTrue(same, "GIF FLG=3 transfer should write payload bytes into GS VRAM like IMAGE");
        });

        tc.Run("GIF load-image packet uses native upload fast path", [](TestCase &t)
        {
            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), nullptr);

            const uint64_t bitblt =
                (static_cast<uint64_t>(0u) << 0) |
                (static_cast<uint64_t>(1u) << 16) |
                (static_cast<uint64_t>(0u) << 24) |
                (static_cast<uint64_t>(0u) << 32) |
                (static_cast<uint64_t>(1u) << 48) |
                (static_cast<uint64_t>(0u) << 56);
            const uint64_t trxpos = 0ull;
            const uint64_t trxreg = (2ull << 0) | (2ull << 32);
            const uint64_t trxdir = 0ull;

            const uint8_t payload[16] = {
                0x10u, 0x11u, 0x12u, 0x13u,
                0x20u, 0x21u, 0x22u, 0x23u,
                0x30u, 0x31u, 0x32u, 0x33u,
                0x40u, 0x41u, 0x42u, 0x43u,
            };

            std::vector<uint8_t> packet;
            appendU64(packet, makeGifTag(4u, GIF_FMT_PACKED, 1u, false));
            appendU64(packet, 0x0Eull);
            appendGifAd(packet, bitblt, GS_REG_BITBLTBUF);
            appendGifAd(packet, trxpos, GS_REG_TRXPOS);
            appendGifAd(packet, trxreg, GS_REG_TRXREG);
            appendGifAd(packet, trxdir, GS_REG_TRXDIR);
            appendU64(packet, makeGifTag(1u, GIF_FMT_IMAGE, 0u, true));
            appendU64(packet, 0ull);
            packet.insert(packet.end(), payload, payload + sizeof(payload));

            gs.processGIFPacket(packet.data(), static_cast<uint32_t>(packet.size()));

            t.Equals(gs.nativeImageUploadCount(), 1ull, "load-image packet should use the native image upload fast path");

            bool same = true;
            for (uint32_t y = 0; y < 2u && same; ++y)
            {
                for (uint32_t x = 0; x < 2u; ++x)
                {
                    const uint32_t pixelIndex = y * 2u + x;
                    const uint32_t off = referenceAddrPSMCT32(0u, 1u, x, y);
                    for (uint32_t c = 0; c < 4u; ++c)
                    {
                        if (vram[off + c] != payload[pixelIndex * 4u + c])
                        {
                            same = false;
                            break;
                        }
                    }
                    if (!same)
                        break;
                }
            }
            t.IsTrue(same, "native load-image upload should preserve pixel payload");
        });

        tc.Run("GS local-to-host transfer supports partial incremental reads", [](TestCase &t)
        {
            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), nullptr);

            for (uint32_t x = 0; x < 4u; ++x)
            {
                const uint32_t off = referenceAddrPSMCT32(0u, 1u, x, 0u);
                for (uint32_t c = 0; c < 4u; ++c)
                {
                    vram[off + c] = static_cast<uint8_t>(0xA0u + x * 4u + c);
                }
            }

            const uint64_t bitblt =
                (static_cast<uint64_t>(0u) << 0) |      // SBP
                (static_cast<uint64_t>(1u) << 16) |     // SBW
                (static_cast<uint64_t>(0u) << 24) |     // SPSM (CT32)
                (static_cast<uint64_t>(0u) << 32) |
                (static_cast<uint64_t>(1u) << 48) |
                (static_cast<uint64_t>(0u) << 56);
            gs.writeRegister(GS_REG_BITBLTBUF, bitblt);
            gs.writeRegister(GS_REG_TRXPOS, 0ull);
            gs.writeRegister(GS_REG_TRXREG, (4ull << 0) | (1ull << 32)); // 4 pixels, 1 row -> 16 bytes
            gs.writeRegister(GS_REG_TRXDIR, 1ull);

            uint8_t bufA[8] = {};
            uint8_t bufB[16] = {};

            const uint32_t nA = gs.consumeLocalToHostBytes(bufA, 6u);
            const uint32_t nB = gs.consumeLocalToHostBytes(bufB, 16u);
            const uint32_t nC = gs.consumeLocalToHostBytes(bufB, 4u);

            t.Equals(nA, 6u, "first partial read should consume requested bytes");
            t.Equals(nB, 10u, "second read should consume the remaining bytes");
            t.Equals(nC, 0u, "buffer should be empty after all bytes are consumed");

            bool bytesOk = true;
            for (uint32_t i = 0; i < 6u; ++i)
            {
                if (bufA[i] != static_cast<uint8_t>(0xA0u + i))
                    bytesOk = false;
            }
            for (uint32_t i = 0; i < 10u; ++i)
            {
                if (bufB[i] != static_cast<uint8_t>(0xA6u + i))
                    bytesOk = false;
            }
            t.IsTrue(bytesOk, "partial reads should return local->host data in-order");
        });

        tc.Run("GS CT24 host-local-host transfer preserves 24-bit RGB payload", [](TestCase &t)
        {
            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), nullptr);

            const uint64_t bitblt =
                (static_cast<uint64_t>(0u) << 0) |      // SBP
                (static_cast<uint64_t>(1u) << 16) |     // SBW
                (static_cast<uint64_t>(1u) << 24) |     // SPSM CT24
                (static_cast<uint64_t>(0u) << 32) |     // DBP
                (static_cast<uint64_t>(1u) << 48) |     // DBW
                (static_cast<uint64_t>(1u) << 56);      // DPSM CT24
            gs.writeRegister(GS_REG_BITBLTBUF, bitblt);
            gs.writeRegister(GS_REG_TRXPOS, 0ull);
            gs.writeRegister(GS_REG_TRXREG, (2ull << 0) | (1ull << 32)); // 2 pixels
            gs.writeRegister(GS_REG_TRXDIR, 0ull);

            std::vector<uint8_t> packet;
            appendU64(packet, makeGifTag(1u, GIF_FMT_IMAGE, 0u, true));
            appendU64(packet, 0ull);
            const uint8_t rgbData[16] = {
                0x11u, 0x22u, 0x33u,
                0x44u, 0x55u, 0x66u,
                0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u
            };
            packet.insert(packet.end(), rgbData, rgbData + sizeof(rgbData));
            gs.processGIFPacket(packet.data(), static_cast<uint32_t>(packet.size()));

            // Read back from local to host in CT24.
            gs.writeRegister(GS_REG_TRXDIR, 1ull);
            uint8_t out[16] = {};
            const uint32_t outBytes = gs.consumeLocalToHostBytes(out, sizeof(out));

            t.Equals(outBytes, 6u, "CT24 local->host read should output 3 bytes per pixel");
            t.Equals(out[0], static_cast<uint8_t>(0x11u), "pixel0 R should roundtrip");
            t.Equals(out[1], static_cast<uint8_t>(0x22u), "pixel0 G should roundtrip");
            t.Equals(out[2], static_cast<uint8_t>(0x33u), "pixel0 B should roundtrip");
            t.Equals(out[3], static_cast<uint8_t>(0x44u), "pixel1 R should roundtrip");
            t.Equals(out[4], static_cast<uint8_t>(0x55u), "pixel1 G should roundtrip");
            t.Equals(out[5], static_cast<uint8_t>(0x66u), "pixel1 B should roundtrip");
        });

        tc.Run("GS PSMT4 host-local-host keeps nibble packing stable", [](TestCase &t)
        {
            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), nullptr);

            const uint64_t bitblt =
                (static_cast<uint64_t>(0u) << 0) |      // SBP
                (static_cast<uint64_t>(1u) << 16) |     // SBW
                (static_cast<uint64_t>(20u) << 24) |    // SPSM PSMT4
                (static_cast<uint64_t>(0u) << 32) |     // DBP
                (static_cast<uint64_t>(1u) << 48) |     // DBW
                (static_cast<uint64_t>(20u) << 56);     // DPSM PSMT4
            gs.writeRegister(GS_REG_BITBLTBUF, bitblt);
            gs.writeRegister(GS_REG_TRXPOS, 0ull);
            gs.writeRegister(GS_REG_TRXREG, (4ull << 0) | (1ull << 32)); // 4 texels => 2 bytes
            gs.writeRegister(GS_REG_TRXDIR, 0ull);

            std::vector<uint8_t> packet;
            appendU64(packet, makeGifTag(1u, GIF_FMT_IMAGE, 0u, true));
            appendU64(packet, 0ull);
            const uint8_t nibbleData[16] = {0x21u, 0x43u};
            packet.insert(packet.end(), nibbleData, nibbleData + sizeof(nibbleData));
            gs.processGIFPacket(packet.data(), static_cast<uint32_t>(packet.size()));

            gs.writeRegister(GS_REG_TRXDIR, 1ull);
            uint8_t out[8] = {};
            const uint32_t outBytes = gs.consumeLocalToHostBytes(out, sizeof(out));

            t.Equals(outBytes, 2u, "PSMT4 local->host should return packed nibble bytes");
            t.Equals(out[0], static_cast<uint8_t>(0x21u), "packed nibble byte 0 should roundtrip");
            t.Equals(out[1], static_cast<uint8_t>(0x43u), "packed nibble byte 1 should roundtrip");
        });

        tc.Run("GS PSMT4 host-local upload keeps position across split IMAGE packets", [](TestCase &t)
        {
            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), nullptr);

            const uint64_t bitblt =
                (static_cast<uint64_t>(0u) << 0) |
                (static_cast<uint64_t>(1u) << 16) |
                (static_cast<uint64_t>(GS_PSM_T4) << 24) |
                (static_cast<uint64_t>(0u) << 32) |
                (static_cast<uint64_t>(1u) << 48) |
                (static_cast<uint64_t>(GS_PSM_T4) << 56);
            gs.writeRegister(GS_REG_BITBLTBUF, bitblt);
            gs.writeRegister(GS_REG_TRXPOS, 0ull);
            gs.writeRegister(GS_REG_TRXREG, (8ull << 0) | (8ull << 32)); // 64 texels => 32 bytes
            gs.writeRegister(GS_REG_TRXDIR, 0ull);

            uint8_t packedSource[32] = {};
            for (uint32_t i = 0; i < 32u; ++i)
            {
                packedSource[i] = static_cast<uint8_t>(0x10u + i);
            }

            std::vector<uint8_t> packetA;
            appendU64(packetA, makeGifTag(1u, GIF_FMT_IMAGE, 0u, true));
            appendU64(packetA, 0ull);
            packetA.insert(packetA.end(), packedSource, packedSource + 16u);

            std::vector<uint8_t> packetB;
            appendU64(packetB, makeGifTag(1u, GIF_FMT_IMAGE, 0u, true));
            appendU64(packetB, 0ull);
            packetB.insert(packetB.end(), packedSource + 16u, packedSource + 32u);

            gs.processGIFPacket(packetA.data(), static_cast<uint32_t>(packetA.size()));
            gs.processGIFPacket(packetB.data(), static_cast<uint32_t>(packetB.size()));

            gs.writeRegister(GS_REG_TRXDIR, 1ull);
            uint8_t out[32] = {};
            const uint32_t outBytes = gs.consumeLocalToHostBytes(out, sizeof(out));

            t.Equals(outBytes, 32u, "split T4 IMAGE upload should fill the full packed byte range");
            for (uint32_t i = 0; i < 32u; ++i)
            {
                t.Equals(out[i], packedSource[i], "split T4 IMAGE upload should preserve packed nibble order");
            }
        });

        tc.Run("GS CT32 upload aliases cleanly into later PSMT8 sampling", [](TestCase &t)
        {
            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), nullptr);

            constexpr uint32_t kTexWidth = 128u;
            constexpr uint32_t kTexHeight = 64u;
            constexpr uint32_t kUploadWidth = 64u;
            constexpr uint32_t kUploadHeight = 32u;
            constexpr uint32_t kTexTbp = 0u;
            constexpr uint32_t kTexTbw = 2u;

            std::vector<uint8_t> source(kTexWidth * kTexHeight, 0u);
            for (uint32_t i = 0; i < source.size(); ++i)
            {
                source[i] = static_cast<uint8_t>((i * 37u + 11u) & 0xFFu);
            }

            std::vector<uint16_t> rawToUpload(8192u, 0xFFFFu);
            for (uint32_t y = 0; y < kUploadHeight; ++y)
            {
                for (uint32_t x = 0; x < kUploadWidth; ++x)
                {
                    const uint32_t rawBase = referenceAddrPSMCT32(kTexTbp, 1u, x, y);
                    const uint32_t uploadBase = ((y * kUploadWidth) + x) * 4u;
                    for (uint32_t c = 0; c < 4u; ++c)
                    {
                        rawToUpload[rawBase + c] = static_cast<uint16_t>(uploadBase + c);
                    }
                }
            }

            bool inverseComplete = true;
            for (uint16_t byteOff : rawToUpload)
            {
                if (byteOff == 0xFFFFu)
                {
                    inverseComplete = false;
                    break;
                }
            }
            t.IsTrue(inverseComplete,
                     "reference CT32 raw-to-upload map should cover every byte in a 64x32 CT32 page");

            std::vector<uint8_t> upload(kUploadWidth * kUploadHeight * 4u, 0u);
            for (uint32_t y = 0; y < kTexHeight; ++y)
            {
                for (uint32_t x = 0; x < kTexWidth; ++x)
                {
                    const uint32_t texelIndex = y * kTexWidth + x;
                    const uint32_t rawOff = referenceAddrPSMT8(kTexTbp, kTexTbw, x, y);
                    const uint32_t uploadOff = rawToUpload[rawOff];
                    upload[uploadOff] = source[texelIndex];
                }
            }

            const uint64_t bitblt =
                (static_cast<uint64_t>(0u) << 0) |
                (static_cast<uint64_t>(1u) << 16) |
                (static_cast<uint64_t>(GS_PSM_CT32) << 24) |
                (static_cast<uint64_t>(kTexTbp) << 32) |
                (static_cast<uint64_t>(1u) << 48) |
                (static_cast<uint64_t>(GS_PSM_CT32) << 56);
            gs.writeRegister(GS_REG_BITBLTBUF, bitblt);
            gs.writeRegister(GS_REG_TRXPOS, 0ull);
            gs.writeRegister(GS_REG_TRXREG, (static_cast<uint64_t>(kUploadWidth) << 0) |
                                            (static_cast<uint64_t>(kUploadHeight) << 32));
            gs.writeRegister(GS_REG_TRXDIR, 0ull);

            std::vector<uint8_t> packet;
            appendU64(packet, makeGifTag(static_cast<uint16_t>(upload.size() / 16u), GIF_FMT_IMAGE, 0u, true));
            appendU64(packet, 0ull);
            packet.insert(packet.end(), upload.begin(), upload.end());
            gs.processGIFPacket(packet.data(), static_cast<uint32_t>(packet.size()));

            bool aliasOk = true;
            uint32_t badX = 0u;
            uint32_t badY = 0u;
            uint32_t got = 0u;
            uint32_t expected = 0u;
            for (uint32_t y = 0; y < kTexHeight && aliasOk; ++y)
            {
                for (uint32_t x = 0; x < kTexWidth; ++x)
                {
                    const uint32_t texelOff = GSPSMT8::addrPSMT8(kTexTbp, kTexTbw, x, y);
                    got = vram[texelOff];
                    expected = source[y * kTexWidth + x];
                    if (got != expected)
                    {
                        aliasOk = false;
                        badX = x;
                        badY = y;
                        break;
                    }
                }
            }

            if (!aliasOk)
            {
                t.Fail("CT32 image upload should preserve Veronica's later PSMT8 sampling layout "
                       "(first mismatch at x=" + std::to_string(badX) +
                       ", y=" + std::to_string(badY) +
                       ", got " + std::to_string(got) +
                       ", expected " + std::to_string(expected) + ")");
            }
        });

        tc.Run("GS PSMT4 local-local copy respects swizzled page layout", [](TestCase &t)
        {
            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), nullptr);

            constexpr uint32_t kSrcBp = 64u;
            constexpr uint32_t kDstBp = 96u;
            constexpr uint64_t kUploadBitblt =
                (static_cast<uint64_t>(0u) << 0) |
                (static_cast<uint64_t>(2u) << 16) |
                (static_cast<uint64_t>(GS_PSM_T4) << 24) |
                (static_cast<uint64_t>(kSrcBp) << 32) |
                (static_cast<uint64_t>(2u) << 48) |
                (static_cast<uint64_t>(GS_PSM_T4) << 56);
            constexpr uint64_t kCopyBitblt =
                (static_cast<uint64_t>(kSrcBp) << 0) |
                (static_cast<uint64_t>(2u) << 16) |
                (static_cast<uint64_t>(GS_PSM_T4) << 24) |
                (static_cast<uint64_t>(kDstBp) << 32) |
                (static_cast<uint64_t>(2u) << 48) |
                (static_cast<uint64_t>(GS_PSM_T4) << 56);
            constexpr uint64_t kCopyPos =
                (static_cast<uint64_t>(0u) << 0) |
                (static_cast<uint64_t>(0u) << 16) |
                (static_cast<uint64_t>(32u) << 32) |
                (static_cast<uint64_t>(16u) << 48);
            constexpr uint64_t kReadBitblt =
                (static_cast<uint64_t>(kDstBp) << 0) |
                (static_cast<uint64_t>(2u) << 16) |
                (static_cast<uint64_t>(GS_PSM_T4) << 24) |
                (static_cast<uint64_t>(0u) << 32) |
                (static_cast<uint64_t>(2u) << 48) |
                (static_cast<uint64_t>(GS_PSM_T4) << 56);
            constexpr uint64_t kReadPos =
                (static_cast<uint64_t>(32u) << 0) |
                (static_cast<uint64_t>(16u) << 16);
            constexpr uint64_t kRect = (8ull << 0) | (4ull << 32);
            const uint8_t packedSource[16] = {
                0x10u, 0x32u, 0x54u, 0x76u,
                0x98u, 0xBAu, 0xDCu, 0xFEu,
                0x01u, 0x23u, 0x45u, 0x67u,
                0x89u, 0xABu, 0xCDu, 0xEFu
            };

            gs.writeRegister(GS_REG_BITBLTBUF, kUploadBitblt);
            gs.writeRegister(GS_REG_TRXPOS, 0ull);
            gs.writeRegister(GS_REG_TRXREG, kRect);
            gs.writeRegister(GS_REG_TRXDIR, 0ull);

            std::vector<uint8_t> packet;
            appendU64(packet, makeGifTag(1u, GIF_FMT_IMAGE, 0u, true));
            appendU64(packet, 0ull);
            packet.insert(packet.end(), packedSource, packedSource + sizeof(packedSource));
            gs.processGIFPacket(packet.data(), static_cast<uint32_t>(packet.size()));

            gs.writeRegister(GS_REG_BITBLTBUF, kCopyBitblt);
            gs.writeRegister(GS_REG_TRXPOS, kCopyPos);
            gs.writeRegister(GS_REG_TRXREG, kRect);
            gs.writeRegister(GS_REG_TRXDIR, 2ull);

            gs.writeRegister(GS_REG_BITBLTBUF, kReadBitblt);
            gs.writeRegister(GS_REG_TRXPOS, kReadPos);
            gs.writeRegister(GS_REG_TRXREG, kRect);
            gs.writeRegister(GS_REG_TRXDIR, 1ull);

            uint8_t out[16] = {};
            const uint32_t outBytes = gs.consumeLocalToHostBytes(out, sizeof(out));
            t.Equals(outBytes, 16u, "PSMT4 local-local copy should preserve the full packed byte count");
            for (size_t i = 0; i < sizeof(packedSource); ++i)
            {
                t.Equals(out[i], packedSource[i], "PSMT4 local-local copy should preserve packed nibble order");
            }
        });

        tc.Run("GS T4 CSM1 CLUT cache survives source VRAM reuse", [](TestCase &t)
        {
            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), nullptr);

            constexpr uint32_t kTexTbp = 64u;
            constexpr uint32_t kClutCbp = 128u;
            constexpr uint32_t kFrameReg =
                (0ull << 0) |
                (1ull << 16) |
                (static_cast<uint64_t>(GS_PSM_CT32) << 24);
            constexpr uint64_t kZbuf = (1ull << 32);
            constexpr uint64_t kTex0 =
                (static_cast<uint64_t>(kTexTbp) << 0) |
                (1ull << 14) |
                (static_cast<uint64_t>(GS_PSM_T4) << 20) |
                (0ull << 26) |
                (0ull << 30) |
                (1ull << 34) |
                (1ull << 35) |
                (static_cast<uint64_t>(kClutCbp) << 37) |
                (static_cast<uint64_t>(GS_PSM_CT32) << 51) |
                (2ull << 61); // CLD=2: load and remember CBP0
            constexpr uint64_t kTex0LoadIfCbp0Changed =
                (kTex0 & ~(7ull << 61)) | (4ull << 61);
            constexpr uint64_t kPrim =
                static_cast<uint64_t>(GS_PRIM_SPRITE) |
                (1ull << 4) |  // TME
                (1ull << 8);   // FST
            constexpr uint32_t kExpectedColor = 0x800000FFu; // RGBA = (255,0,0,128)
            constexpr uint32_t kWrongColor = 0x8000FF00u;    // RGBA = (0,255,0,128)

            const uint32_t texNibbleAddr = GSPSMT4::addrPSMT4(kTexTbp, 1u, 0u, 0u);
            const uint32_t texByteOff = texNibbleAddr >> 1;
            vram[texByteOff] = static_cast<uint8_t>((vram[texByteOff] & 0xF0u) | 0x08u);

            // CSM1 stores logical entry 8 at row 1, column 0 after the CLUT swizzle.
            const uint32_t wrongClutOff = GSPSMCT32::addrPSMCT32(kClutCbp, 1u, 8u, 0u);
            const uint32_t expectedClutOff = GSPSMCT32::addrPSMCT32(kClutCbp, 1u, 0u, 1u);
            std::memcpy(vram.data() + wrongClutOff, &kWrongColor, sizeof(kWrongColor));
            std::memcpy(vram.data() + expectedClutOff, &kExpectedColor, sizeof(kExpectedColor));

            gs.writeRegister(GS_REG_FRAME_1, kFrameReg);
            gs.writeRegister(GS_REG_ZBUF_1, kZbuf);
            gs.writeRegister(GS_REG_SCISSOR_1, 0ull);
            gs.writeRegister(GS_REG_XYOFFSET_1, 0ull);
            gs.writeRegister(GS_REG_TEST_1, 0x30000ull);
            gs.writeRegister(GS_REG_ALPHA_1, 0ull);
            gs.writeRegister(GS_REG_TEX0_1, kTex0);

            // TEX0 loads the palette into the GS CLUT temporary buffer. The
            // source VRAM can subsequently be reused without changing the
            // palette seen by this draw.
            std::memcpy(vram.data() + expectedClutOff, &kWrongColor, sizeof(kWrongColor));
            gs.writeRegister(GS_REG_TEX0_1, kTex0LoadIfCbp0Changed);

            gs.writeRegister(GS_REG_PRIM, kPrim);
            gs.writeRegister(GS_REG_RGBAQ, 0x80808080ull);
            gs.writeRegister(GS_REG_UV, 0ull);
            gs.writeRegister(GS_REG_XYZ2, 0ull);
            gs.writeRegister(GS_REG_UV, 0ull);
            gs.writeRegister(GS_REG_XYZ2, 16ull | (16ull << 16)); // 1 px: an empty sprite draws nothing (PCSX2)

            uint32_t pixel = 0u;
            std::memcpy(&pixel, vram.data(), sizeof(pixel));
            t.Equals(pixel, kExpectedColor,
                     "T4 CSM1 lookup should keep the cached palette after its source VRAM is reused");
        });

        tc.Run("GS texture page buffer hides local-memory writes until TEXFLUSH", [](TestCase &t)
        {
            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), nullptr);

            constexpr uint32_t kTextureTbp = 32u; // Physical GS page 1.
            constexpr uint64_t kFrame =
                (0ull << 0) |
                (1ull << 16) |
                (static_cast<uint64_t>(GS_PSM_CT32) << 24);
            constexpr uint64_t kZbuf = (1ull << 32);
            constexpr uint64_t kScissor = 2ull << 16;
            constexpr uint64_t kTex0 =
                (static_cast<uint64_t>(kTextureTbp) << 0) |
                (1ull << 14) |
                (static_cast<uint64_t>(GS_PSM_CT32) << 20) |
                (1ull << 34) |
                (1ull << 35);
            constexpr uint64_t kPrim =
                static_cast<uint64_t>(GS_PRIM_SPRITE) |
                (1ull << 4) | // TME
                (1ull << 8);  // FST
            constexpr uint32_t kInitialColor = 0x80112233u;
            constexpr uint32_t kUpdatedColor = 0x80445566u;

            gs.WriteVram(GS_PSM_CT32, kTextureTbp, 1u, 0u, 0u, kInitialColor);
            gs.writeRegister(GS_REG_FRAME_1, kFrame);
            gs.writeRegister(GS_REG_ZBUF_1, kZbuf);
            gs.writeRegister(GS_REG_SCISSOR_1, kScissor);
            gs.writeRegister(GS_REG_XYOFFSET_1, 0ull);
            gs.writeRegister(GS_REG_TEST_1, 0x30000ull);
            gs.writeRegister(GS_REG_ALPHA_1, 0ull);
            gs.writeRegister(GS_REG_TEX0_1, kTex0);
            gs.writeRegister(GS_REG_PRIM, kPrim);
            gs.writeRegister(GS_REG_RGBAQ, 0x80808080ull);

            const auto drawPixel = [&gs](uint32_t x)
            {
                const uint64_t xy0 = static_cast<uint64_t>(x * 16u);
                const uint64_t xy1 = static_cast<uint64_t>((x + 1u) * 16u) |
                                     (static_cast<uint64_t>(16u) << 16u);
                gs.writeRegister(GS_REG_UV, 0ull);
                gs.writeRegister(GS_REG_XYZ2, xy0);
                gs.writeRegister(GS_REG_UV, 0ull);
                gs.writeRegister(GS_REG_XYZ2, xy1);
            };

            drawPixel(0u); // Fills the hardware texture page buffer.
            gs.WriteVram(GS_PSM_CT32, kTextureTbp, 1u, 0u, 0u, kUpdatedColor);
            drawPixel(1u);
            gs.writeRegister(GS_REG_TEXFLUSH, 0ull);
            drawPixel(2u);

            t.Equals(gs.ReadVram(GS_PSM_CT32, 0u, 1u, 0u, 0u), kInitialColor,
                     "the first sample should read the original texture page");
            t.Equals(gs.ReadVram(GS_PSM_CT32, 0u, 1u, 1u, 0u), kInitialColor,
                     "writes to local memory must remain hidden by the cached texture page");
            t.Equals(gs.ReadVram(GS_PSM_CT32, 0u, 1u, 2u, 0u), kUpdatedColor,
                     "TEXFLUSH must make the updated local-memory page visible to texture reads");
        });

        tc.Run("GS T8 CT32-uploaded CSM1 CLUT follows swizzled palette layout", [](TestCase &t)
        {
            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), nullptr);

            constexpr uint32_t kTexTbp = 64u;
            constexpr uint32_t kClutCbp = 128u;
            constexpr uint64_t kFrameReg =
                (0ull << 0) |
                (1ull << 16) |
                (static_cast<uint64_t>(GS_PSM_CT32) << 24);
            constexpr uint64_t kZbuf = (1ull << 32);
            constexpr uint64_t kTex0 =
                (static_cast<uint64_t>(kTexTbp) << 0) |
                (1ull << 14) |
                (static_cast<uint64_t>(GS_PSM_T8) << 20) |
                (0ull << 26) |
                (0ull << 30) |
                (1ull << 34) |
                (1ull << 35) |
                (static_cast<uint64_t>(kClutCbp) << 37) |
                (static_cast<uint64_t>(GS_PSM_CT32) << 51) |
                (1ull << 61);
            constexpr uint64_t kPrim =
                static_cast<uint64_t>(GS_PRIM_SPRITE) |
                (1ull << 4) |  // TME
                (1ull << 8);   // FST
            constexpr uint64_t kClutBitblt =
                (0ull << 0) |
                (1ull << 16) |
                (static_cast<uint64_t>(GS_PSM_CT32) << 24) |
                (static_cast<uint64_t>(kClutCbp) << 32) |
                (1ull << 48) |
                (static_cast<uint64_t>(GS_PSM_CT32) << 56);
            constexpr uint64_t kClutRect =
                (16ull << 0) |
                (2ull << 32);
            constexpr uint32_t kExpectedColor = 0x80FFFFFFu;

            const uint32_t texOff = GSPSMT8::addrPSMT8(kTexTbp, 1u, 0u, 0u);
            vram[texOff] = 8u;

            std::vector<uint32_t> clut(32u, 0u);
            clut[16] = kExpectedColor;

            gs.writeRegister(GS_REG_BITBLTBUF, kClutBitblt);
            gs.writeRegister(GS_REG_TRXPOS, 0ull);
            gs.writeRegister(GS_REG_TRXREG, kClutRect);
            gs.writeRegister(GS_REG_TRXDIR, 0ull);

            std::vector<uint8_t> packet;
            appendU64(packet,
                      makeGifTag(static_cast<uint16_t>((clut.size() * sizeof(uint32_t)) / 16u),
                                 GIF_FMT_IMAGE,
                                 0u,
                                 true));
            appendU64(packet, 0ull);
            const size_t payloadOffset = packet.size();
            packet.resize(payloadOffset + clut.size() * sizeof(uint32_t));
            std::memcpy(packet.data() + payloadOffset, clut.data(), clut.size() * sizeof(uint32_t));
            gs.processGIFPacket(packet.data(), static_cast<uint32_t>(packet.size()));

            gs.writeRegister(GS_REG_FRAME_1, kFrameReg);
            gs.writeRegister(GS_REG_ZBUF_1, kZbuf);
            gs.writeRegister(GS_REG_SCISSOR_1, 0ull);
            gs.writeRegister(GS_REG_XYOFFSET_1, 0ull);
            gs.writeRegister(GS_REG_TEST_1, 0x30000ull);
            gs.writeRegister(GS_REG_ALPHA_1, 0ull);
            gs.writeRegister(GS_REG_TEX0_1, kTex0);
            gs.writeRegister(GS_REG_PRIM, kPrim);
            gs.writeRegister(GS_REG_RGBAQ, 0x80808080ull);
            gs.writeRegister(GS_REG_UV, 0ull);
            gs.writeRegister(GS_REG_XYZ2, 0ull);
            gs.writeRegister(GS_REG_UV, 0ull);
            gs.writeRegister(GS_REG_XYZ2, 16ull | (16ull << 16)); // 1 px: an empty sprite draws nothing (PCSX2)

            uint32_t pixel = 0u;
            std::memcpy(&pixel, vram.data(), sizeof(pixel));
            t.Equals(pixel, kExpectedColor,
                     "T8 CSM1 CLUT sampling should read CT32-uploaded palette entries through GS swizzled addressing");
        });

        tc.Run("GS T8 CSM1 applies CSA and masks CSA bit 4 for CT32 CLUTs", [](TestCase &t)
        {
            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), nullptr);

            constexpr uint32_t kTexTbp = 64u;
            constexpr uint32_t kClutCbp = 128u;
            constexpr uint64_t kFrameReg =
                (0ull << 0) |
                (1ull << 16) |
                (static_cast<uint64_t>(GS_PSM_CT32) << 24);
            constexpr uint64_t kZbuf = (1ull << 32);
            constexpr uint64_t kTex0 =
                (static_cast<uint64_t>(kTexTbp) << 0) |
                (1ull << 14) |
                (static_cast<uint64_t>(GS_PSM_T8) << 20) |
                (0ull << 26) |
                (0ull << 30) |
                (1ull << 34) |
                (1ull << 35) |
                (static_cast<uint64_t>(kClutCbp) << 37) |
                (static_cast<uint64_t>(GS_PSM_CT32) << 51) |
                (17ull << 56) |
                (1ull << 61);
            constexpr uint64_t kPrim =
                static_cast<uint64_t>(GS_PRIM_SPRITE) |
                (1ull << 4) |
                (1ull << 8);
            constexpr uint32_t kExpectedColor = 0xFF204080u;
            constexpr uint32_t kWrongNoCsaColor = 0xFF00FF00u;
            constexpr uint32_t kWrongBit4Color = 0xFFFF0000u;

            const uint32_t texOff = GSPSMT8::addrPSMT8(kTexTbp, 1u, 0u, 0u);
            vram[texOff] = 0u;

            // CSA=17 is CSA=1 for a CT32 CLUT. Logical entry 16 is at
            // physical CSM1 entry 8 after address bits 3 and 4 are swapped.
            gs.WriteVram(GS_PSM_CT32, kClutCbp, 1u, 0u, 0u, kWrongNoCsaColor);
            gs.WriteVram(GS_PSM_CT32, kClutCbp, 1u, 8u, 0u, kExpectedColor);
            gs.WriteVram(GS_PSM_CT32, kClutCbp, 1u, 8u, 16u, kWrongBit4Color);

            gs.writeRegister(GS_REG_FRAME_1, kFrameReg);
            gs.writeRegister(GS_REG_ZBUF_1, kZbuf);
            gs.writeRegister(GS_REG_SCISSOR_1, 0ull);
            gs.writeRegister(GS_REG_XYOFFSET_1, 0ull);
            gs.writeRegister(GS_REG_TEST_1, 0x30000ull);
            gs.writeRegister(GS_REG_ALPHA_1, 0ull);
            gs.writeRegister(GS_REG_TEX0_1, kTex0);
            gs.writeRegister(GS_REG_PRIM, kPrim);
            gs.writeRegister(GS_REG_RGBAQ, 0x80808080ull);
            gs.writeRegister(GS_REG_UV, 0ull);
            gs.writeRegister(GS_REG_XYZ2, 0ull);
            gs.writeRegister(GS_REG_UV, 0ull);
            gs.writeRegister(GS_REG_XYZ2, 16ull | (16ull << 16)); // 1 px: an empty sprite draws nothing (PCSX2)

            uint32_t pixel = 0u;
            std::memcpy(&pixel, vram.data(), sizeof(pixel));
            t.Equals(pixel, kExpectedColor,
                     "T8 CSM1 should offset by CSA while CT32 ignores the fifth CSA bit");
        });

        tc.Run("GS T4 CSM1 preserves CSA bit 4 for CT16 CLUTs", [](TestCase &t)
        {
            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), nullptr);

            constexpr uint32_t kTexTbp = 64u;
            constexpr uint32_t kClutCbp = 128u;
            constexpr uint64_t kFrameReg =
                (0ull << 0) |
                (1ull << 16) |
                (static_cast<uint64_t>(GS_PSM_CT32) << 24);
            constexpr uint64_t kZbuf = (1ull << 32);
            constexpr uint64_t kTex0 =
                (static_cast<uint64_t>(kTexTbp) << 0) |
                (1ull << 14) |
                (static_cast<uint64_t>(GS_PSM_T4) << 20) |
                (0ull << 26) |
                (0ull << 30) |
                (1ull << 34) |
                (1ull << 35) |
                (static_cast<uint64_t>(kClutCbp) << 37) |
                (static_cast<uint64_t>(GS_PSM_CT16) << 51) |
                (16ull << 56) |
                (1ull << 61);
            constexpr uint64_t kTexa = (0x80ull << 32);
            constexpr uint64_t kPrim =
                static_cast<uint64_t>(GS_PRIM_SPRITE) |
                (1ull << 4) |
                (1ull << 8);
            constexpr uint16_t kExpectedRed = 0x801Fu;
            constexpr uint16_t kWrongGreen = 0x83E0u;
            constexpr uint32_t kExpectedColor = 0x800000F8u;

            writePSMT4Texel(vram, kTexTbp, 1u, 0u, 0u, 1u);

            // CSA selects the destination in the temporary buffer, not a
            // different source coordinate. Seed the lower half first, then
            // replace the same source palette before loading CSA=16.
            gs.WriteVram(GS_PSM_CT16, kClutCbp, 1u, 1u, 0u, kWrongGreen);
            const uint64_t kTex0Lower = kTex0 & ~(0x1Full << 56);
            gs.writeRegister(GS_REG_TEX0_1, kTex0Lower);
            gs.WriteVram(GS_PSM_CT16, kClutCbp, 1u, 1u, 0u, kExpectedRed);
            gs.writeRegister(GS_REG_TEXFLUSH, 0ull);

            gs.writeRegister(GS_REG_FRAME_1, kFrameReg);
            gs.writeRegister(GS_REG_ZBUF_1, kZbuf);
            gs.writeRegister(GS_REG_SCISSOR_1, 0ull);
            gs.writeRegister(GS_REG_XYOFFSET_1, 0ull);
            gs.writeRegister(GS_REG_TEST_1, 0x30000ull);
            gs.writeRegister(GS_REG_ALPHA_1, 0ull);
            gs.writeRegister(GS_REG_TEX0_1, kTex0);
            gs.writeRegister(GS_REG_TEXA, kTexa);
            gs.writeRegister(GS_REG_PRIM, kPrim);
            gs.writeRegister(GS_REG_RGBAQ, 0x80808080ull);
            gs.writeRegister(GS_REG_UV, 0ull);
            gs.writeRegister(GS_REG_XYZ2, 0ull);
            gs.writeRegister(GS_REG_UV, 0ull);
            gs.writeRegister(GS_REG_XYZ2, 16ull | (16ull << 16)); // 1 px: an empty sprite draws nothing (PCSX2)

            uint32_t pixel = 0u;
            std::memcpy(&pixel, vram.data(), sizeof(pixel));
            t.Equals(pixel, kExpectedColor,
                     "CT16 CSM1 should retain CSA[4] instead of aliasing the upper palette onto the lower one");
        });

        tc.Run("GS TEX0 dimensions saturate at 1024 pixels", [](TestCase &t)
        {
            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), nullptr);

            constexpr uint32_t kTexTbp = 64u;
            constexpr uint64_t kFrameReg =
                (0ull << 0) |
                (1ull << 16) |
                (static_cast<uint64_t>(GS_PSM_CT32) << 24);
            constexpr uint64_t kZbuf = (1ull << 32);
            constexpr uint64_t kTex0 =
                (static_cast<uint64_t>(kTexTbp) << 0) |
                (16ull << 14) |
                (static_cast<uint64_t>(GS_PSM_CT32) << 20) |
                (15ull << 26) |
                (15ull << 30) |
                (1ull << 34) |
                (1ull << 35);
            constexpr uint64_t kPrim =
                static_cast<uint64_t>(GS_PRIM_SPRITE) |
                (1ull << 4);
            constexpr uint32_t kExpectedColor = 0xFF3366CCu;
            constexpr uint32_t kUnsaturatedColor = 0xFF00FF00u;

            auto packFloat = [](float value) -> uint32_t
            {
                uint32_t bits = 0u;
                std::memcpy(&bits, &value, sizeof(bits));
                return bits;
            };
            auto packSt = [&](float s, float tValue) -> uint64_t
            {
                return static_cast<uint64_t>(packFloat(s)) |
                       (static_cast<uint64_t>(packFloat(tValue)) << 32u);
            };

            gs.WriteVram(GS_PSM_CT32, kTexTbp, 16u, 1u, 0u, kExpectedColor);
            gs.WriteVram(GS_PSM_CT32, kTexTbp, 16u, 32u, 0u, kUnsaturatedColor);
            gs.writeRegister(GS_REG_FRAME_1, kFrameReg);
            gs.writeRegister(GS_REG_ZBUF_1, kZbuf);
            gs.writeRegister(GS_REG_SCISSOR_1, 0ull);
            gs.writeRegister(GS_REG_XYOFFSET_1, 0ull);
            gs.writeRegister(GS_REG_TEST_1, 0x30000ull);
            gs.writeRegister(GS_REG_TEX0_1, kTex0);
            gs.writeRegister(GS_REG_PRIM, kPrim);
            gs.writeRegister(GS_REG_RGBAQ, 0x3F80000080808080ull);
            gs.writeRegister(GS_REG_ST, packSt(1.0f / 1024.0f, 0.0f));
            gs.writeRegister(GS_REG_XYZ2, 0ull);
            gs.writeRegister(GS_REG_ST, packSt(1.0f / 1024.0f, 0.0f));
            gs.writeRegister(GS_REG_XYZ2, (16ull << 0) | (16ull << 16));

            const uint32_t sampled = gs.ReadVram(GS_PSM_CT32, 0u, 1u, 0u, 0u);
            t.Equals(sampled, kExpectedColor,
                     "TW/TH values above 10 should address a 1024-pixel texture instead of growing beyond GS limits");
        });

        tc.Run("GS backend replacement preserves canonical local memory", [](TestCase &t)
        {
            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), nullptr);

            constexpr uint32_t kColor = 0xA55A33CCu;
            gs.WriteVram(GS_PSM_CT32, 64u, 1u, 3u, 2u, kColor);
            gs.setRasterBackend(nullptr);

            t.Equals(gs.ReadVram(GS_PSM_CT32, 64u, 1u, 3u, 2u), kColor,
                     "switching raster backends must retain the logical 4 MiB GS local memory");
        });

        tc.Run("GS TEX2 updates CLUT state independently from TEX0", [](TestCase &t)
        {
            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), nullptr);

            constexpr uint32_t kTexTbp = 64u;
            constexpr uint32_t kWrongClutCbp = 128u;
            constexpr uint32_t kExpectedClutCbp = 192u;
            constexpr uint64_t kFrameReg =
                (0ull << 0) |
                (1ull << 16) |
                (static_cast<uint64_t>(GS_PSM_CT32) << 24);
            constexpr uint64_t kZbuf = (1ull << 32);
            constexpr uint64_t kTex0 =
                (static_cast<uint64_t>(kTexTbp) << 0) |
                (1ull << 14) |
                (static_cast<uint64_t>(GS_PSM_T8) << 20) |
                (0ull << 26) |
                (0ull << 30) |
                (1ull << 34) |
                (1ull << 35) |
                (static_cast<uint64_t>(kWrongClutCbp) << 37) |
                (static_cast<uint64_t>(GS_PSM_CT32) << 51) |
                (1ull << 55) |
                (1ull << 61);
            constexpr uint64_t kTex2 =
                (static_cast<uint64_t>(GS_PSM_T8) << 20) |
                (static_cast<uint64_t>(kExpectedClutCbp) << 37) |
                (static_cast<uint64_t>(GS_PSM_CT32) << 51) |
                (1ull << 55) |
                (1ull << 61);
            constexpr uint64_t kPrim =
                static_cast<uint64_t>(GS_PRIM_SPRITE) |
                (1ull << 4) |
                (1ull << 8);
            constexpr uint32_t kWrongColor = 0xFF00FF00u;
            constexpr uint32_t kExpectedColor = 0xFF0000FFu;

            const uint32_t texOff = GSPSMT8::addrPSMT8(kTexTbp, 1u, 0u, 0u);
            vram[texOff] = 8u;

            const uint32_t wrongClutOff = GSPSMCT32::addrPSMCT32(kWrongClutCbp, 1u, 8u, 0u);
            const uint32_t expectedClutOff = GSPSMCT32::addrPSMCT32(kExpectedClutCbp, 1u, 8u, 0u);
            std::memcpy(vram.data() + wrongClutOff, &kWrongColor, sizeof(kWrongColor));
            std::memcpy(vram.data() + expectedClutOff, &kExpectedColor, sizeof(kExpectedColor));

            gs.writeRegister(GS_REG_FRAME_1, kFrameReg);
            gs.writeRegister(GS_REG_ZBUF_1, kZbuf);
            gs.writeRegister(GS_REG_SCISSOR_1, 0ull);
            gs.writeRegister(GS_REG_XYOFFSET_1, 0ull);
            gs.writeRegister(GS_REG_TEST_1, 0x30000ull);
            gs.writeRegister(GS_REG_ALPHA_1, 0ull);
            gs.writeRegister(GS_REG_TEX0_1, kTex0);
            gs.writeRegister(GS_REG_TEX2_1, kTex2);
            gs.writeRegister(GS_REG_PRIM, kPrim);
            gs.writeRegister(GS_REG_RGBAQ, 0x80808080ull);
            gs.writeRegister(GS_REG_UV, 0ull);
            gs.writeRegister(GS_REG_XYZ2, 0ull);
            gs.writeRegister(GS_REG_UV, 0ull);
            gs.writeRegister(GS_REG_XYZ2, (16ull << 0) | (16ull << 16));

            uint32_t pixel = 0u;
            std::memcpy(&pixel, vram.data(), sizeof(pixel));
            t.Equals(pixel, kExpectedColor,
                     "TEX2 should override the active CLUT base and format state without requiring a new TEX0 write");
        });

        tc.Run("GS TEXCLUT offsets T8 CLUT fetch coordinates", [](TestCase &t)
        {
            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), nullptr);

            constexpr uint32_t kTexTbp = 64u;
            constexpr uint32_t kClutCbp = 128u;
            constexpr uint64_t kFrameReg =
                (0ull << 0) |
                (1ull << 16) |
                (static_cast<uint64_t>(GS_PSM_CT32) << 24);
            constexpr uint64_t kZbuf = (1ull << 32);
            constexpr uint64_t kTex0 =
                (static_cast<uint64_t>(kTexTbp) << 0) |
                (1ull << 14) |
                (static_cast<uint64_t>(GS_PSM_T8) << 20) |
                (0ull << 26) |
                (0ull << 30) |
                (1ull << 34) |
                (1ull << 35) |
                (static_cast<uint64_t>(kClutCbp) << 37) |
                (static_cast<uint64_t>(GS_PSM_CT32) << 51) |
                (1ull << 55) |
                (1ull << 61);
            constexpr uint64_t kTexClut =
                (1ull << 0) |
                (3ull << 6) |
                (2ull << 12);
            constexpr uint64_t kPrim =
                static_cast<uint64_t>(GS_PRIM_SPRITE) |
                (1ull << 4) |
                (1ull << 8);
            constexpr uint32_t kWrongColor = 0xFF00FF00u;
            constexpr uint32_t kExpectedColor = 0xFF3366CCu;

            const uint32_t texOff = GSPSMT8::addrPSMT8(kTexTbp, 1u, 0u, 0u);
            vram[texOff] = 0u;

            const uint32_t wrongClutOff = GSPSMCT32::addrPSMCT32(kClutCbp, 1u, 0u, 0u);
            const uint32_t expectedClutOff = GSPSMCT32::addrPSMCT32(kClutCbp, 1u, 48u, 2u);
            std::memcpy(vram.data() + wrongClutOff, &kWrongColor, sizeof(kWrongColor));
            std::memcpy(vram.data() + expectedClutOff, &kExpectedColor, sizeof(kExpectedColor));

            gs.writeRegister(GS_REG_FRAME_1, kFrameReg);
            gs.writeRegister(GS_REG_ZBUF_1, kZbuf);
            gs.writeRegister(GS_REG_SCISSOR_1, 0ull);
            gs.writeRegister(GS_REG_XYOFFSET_1, 0ull);
            gs.writeRegister(GS_REG_TEST_1, 0x30000ull);
            gs.writeRegister(GS_REG_ALPHA_1, 0ull);
            gs.writeRegister(GS_REG_TEXCLUT, kTexClut);
            gs.writeRegister(GS_REG_TEX0_1, kTex0);
            gs.writeRegister(GS_REG_PRIM, kPrim);
            gs.writeRegister(GS_REG_RGBAQ, 0x80808080ull);
            gs.writeRegister(GS_REG_UV, 0ull);
            gs.writeRegister(GS_REG_XYZ2, 0ull);
            gs.writeRegister(GS_REG_UV, 0ull);
            gs.writeRegister(GS_REG_XYZ2, (16ull << 0) | (16ull << 16));

            uint32_t pixel = 0u;
            std::memcpy(&pixel, vram.data(), sizeof(pixel));
            t.Equals(pixel, kExpectedColor,
                     "TEXCLUT should offset the CLUT lookup coordinates instead of always starting from the CLUT base");
        });

        tc.Run("GS TEXA expands CT24 alpha and honors AEM for black texels", [](TestCase &t)
        {
            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), nullptr);

            constexpr uint32_t kTexTbp = 64u;
            constexpr uint64_t kFrameReg =
                (0ull << 0) |
                (1ull << 16) |
                (static_cast<uint64_t>(GS_PSM_CT32) << 24);
            constexpr uint64_t kZbuf = (1ull << 32);
            constexpr uint64_t kScissor =
                (0ull << 0) |
                (1ull << 16) |
                (0ull << 32) |
                (0ull << 48);
            constexpr uint64_t kTex0 =
                (static_cast<uint64_t>(kTexTbp) << 0) |
                (1ull << 14) |
                (static_cast<uint64_t>(GS_PSM_CT24) << 20) |
                (1ull << 26) |
                (0ull << 30) |
                (1ull << 34) |
                (1ull << 35);
            constexpr uint64_t kTexa =
                (0x55ull << 0) |
                (1ull << 15) |
                (0xAAull << 32);
            constexpr uint64_t kPrim =
                static_cast<uint64_t>(GS_PRIM_SPRITE) |
                (1ull << 4) |
                (1ull << 8);
            constexpr uint32_t kExpectedRed = 0x550000FFu;
            constexpr uint32_t kExpectedBlack = 0x00000000u;

            const uint32_t redOff = GSPSMCT32::addrPSMCT32(kTexTbp, 1u, 0u, 0u);
            vram[redOff + 0u] = 0xFFu;
            vram[redOff + 1u] = 0x00u;
            vram[redOff + 2u] = 0x00u;
            vram[redOff + 3u] = 0x00u;

            const uint32_t blackOff = GSPSMCT32::addrPSMCT32(kTexTbp, 1u, 1u, 0u);
            vram[blackOff + 0u] = 0x00u;
            vram[blackOff + 1u] = 0x00u;
            vram[blackOff + 2u] = 0x00u;
            vram[blackOff + 3u] = 0x00u;

            gs.writeRegister(GS_REG_FRAME_1, kFrameReg);
            gs.writeRegister(GS_REG_ZBUF_1, kZbuf);
            gs.writeRegister(GS_REG_SCISSOR_1, kScissor);
            gs.writeRegister(GS_REG_XYOFFSET_1, 0ull);
            gs.writeRegister(GS_REG_TEST_1, 0x30000ull);
            gs.writeRegister(GS_REG_ALPHA_1, 0ull);
            gs.writeRegister(GS_REG_TEX0_1, kTex0);
            gs.writeRegister(GS_REG_TEXA, kTexa);
            gs.writeRegister(GS_REG_PRIM, kPrim);
            gs.writeRegister(GS_REG_RGBAQ, 0x80808080ull);

            gs.writeRegister(GS_REG_UV, 0ull);
            gs.writeRegister(GS_REG_XYZ2, 0ull);
            gs.writeRegister(GS_REG_UV, 0ull);
            gs.writeRegister(GS_REG_XYZ2, (16ull << 0) | (16ull << 16));

            gs.writeRegister(GS_REG_UV, (16ull << 0));
            gs.writeRegister(GS_REG_XYZ2, (16ull << 0));
            gs.writeRegister(GS_REG_UV, (16ull << 0));
            gs.writeRegister(GS_REG_XYZ2, (32ull << 0) | (16ull << 16));

            const uint32_t redPixel = readReferencePSMCT32Pixel(vram, 0u, 1u, 0u, 0u);
            const uint32_t blackPixel = readReferencePSMCT32Pixel(vram, 0u, 1u, 1u, 0u);
            t.Equals(redPixel, kExpectedRed,
                     "TEXA should supply TA0 as the alpha for non-alpha CT24 texels");
            t.Equals(blackPixel, kExpectedBlack,
                     "TEXA AEM should force zero alpha when a CT24 texel is RGB=0");
        });

        tc.Run("GS TCC=0 MODULATE uses texture RGB and keeps vertex alpha", [](TestCase &t)
        {
            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), nullptr);

            constexpr uint32_t kTexTbp = 64u;
            constexpr uint64_t kFrameReg =
                (0ull << 0) |
                (1ull << 16) |
                (static_cast<uint64_t>(GS_PSM_CT32) << 24);
            constexpr uint64_t kZbuf = (1ull << 32);
            constexpr uint64_t kScissor =
                (0ull << 0) |
                (0ull << 16) |
                (0ull << 32) |
                (0ull << 48);
            constexpr uint64_t kTex0 =
                (static_cast<uint64_t>(kTexTbp) << 0) |
                (1ull << 14) |
                (static_cast<uint64_t>(GS_PSM_CT32) << 20) |
                (0ull << 26) |
                (0ull << 30) |
                (0ull << 34) |
                (0ull << 35);
            constexpr uint64_t kPrim =
                static_cast<uint64_t>(GS_PRIM_SPRITE) |
                (1ull << 4) |
                (1ull << 8);
            constexpr uint32_t kTexturePixel =
                0x12u |
                (0x34u << 8) |
                (0x56u << 16) |
                (0x78u << 24);
            constexpr uint32_t kExpectedPixel =
                0x12u |
                (0x34u << 8) |
                (0x56u << 16) |
                (0x44u << 24);

            const uint32_t texOff = GSPSMCT32::addrPSMCT32(kTexTbp, 1u, 0u, 0u);
            std::memcpy(vram.data() + texOff, &kTexturePixel, sizeof(kTexturePixel));

            gs.writeRegister(GS_REG_FRAME_1, kFrameReg);
            gs.writeRegister(GS_REG_ZBUF_1, kZbuf);
            gs.writeRegister(GS_REG_SCISSOR_1, kScissor);
            gs.writeRegister(GS_REG_XYOFFSET_1, 0ull);
            gs.writeRegister(GS_REG_TEST_1, 0x30000ull);
            gs.writeRegister(GS_REG_ALPHA_1, 0ull);
            gs.writeRegister(GS_REG_TEX0_1, kTex0);
            gs.writeRegister(GS_REG_PRIM, kPrim);
            gs.writeRegister(GS_REG_RGBAQ, 0x44808080ull);
            gs.writeRegister(GS_REG_UV, 0ull);
            gs.writeRegister(GS_REG_XYZ2, 0ull);
            gs.writeRegister(GS_REG_UV, 0ull);
            gs.writeRegister(GS_REG_XYZ2, (16ull << 0) | (16ull << 16));

            const uint32_t pixel = readReferencePSMCT32Pixel(vram, 0u, 1u, 0u, 0u);
            t.Equals(pixel, kExpectedPixel,
                     "TCC=0 MODULATE should still use texture RGB while sourcing alpha from the shaded vertex");
        });

        tc.Run("GS HIGHLIGHT adds vertex alpha into RGB and texture alpha into A", [](TestCase &t)
        {
            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), nullptr);

            constexpr uint32_t kTexTbp = 64u;
            constexpr uint64_t kFrameReg =
                (0ull << 0) |
                (1ull << 16) |
                (static_cast<uint64_t>(GS_PSM_CT32) << 24);
            constexpr uint64_t kZbuf = (1ull << 32);
            constexpr uint64_t kScissor =
                (0ull << 0) |
                (0ull << 16) |
                (0ull << 32) |
                (0ull << 48);
            constexpr uint64_t kTex0 =
                (static_cast<uint64_t>(kTexTbp) << 0) |
                (1ull << 14) |
                (static_cast<uint64_t>(GS_PSM_CT32) << 20) |
                (0ull << 26) |
                (0ull << 30) |
                (1ull << 34) |
                (2ull << 35);
            constexpr uint64_t kPrim =
                static_cast<uint64_t>(GS_PRIM_SPRITE) |
                (1ull << 4) |
                (1ull << 8);
            constexpr uint32_t kTexturePixel =
                0x20u |
                (0x40u << 8) |
                (0x60u << 16) |
                (0x10u << 24);
            constexpr uint32_t kExpectedPixel =
                0x40u |
                (0x60u << 8) |
                (0x80u << 16) |
                (0x30u << 24);

            const uint32_t texOff = GSPSMCT32::addrPSMCT32(kTexTbp, 1u, 0u, 0u);
            std::memcpy(vram.data() + texOff, &kTexturePixel, sizeof(kTexturePixel));

            gs.writeRegister(GS_REG_FRAME_1, kFrameReg);
            gs.writeRegister(GS_REG_ZBUF_1, kZbuf);
            gs.writeRegister(GS_REG_SCISSOR_1, kScissor);
            gs.writeRegister(GS_REG_XYOFFSET_1, 0ull);
            gs.writeRegister(GS_REG_TEST_1, 0x30000ull);
            gs.writeRegister(GS_REG_ALPHA_1, 0ull);
            gs.writeRegister(GS_REG_TEX0_1, kTex0);
            gs.writeRegister(GS_REG_PRIM, kPrim);
            gs.writeRegister(GS_REG_RGBAQ, 0x20808080ull);
            gs.writeRegister(GS_REG_UV, 0ull);
            gs.writeRegister(GS_REG_XYZ2, 0ull);
            gs.writeRegister(GS_REG_UV, 0ull);
            gs.writeRegister(GS_REG_XYZ2, (16ull << 0) | (16ull << 16));

            const uint32_t pixel = readReferencePSMCT32Pixel(vram, 0u, 1u, 0u, 0u);
            t.Equals(pixel, kExpectedPixel,
                     "HIGHLIGHT should add the shaded vertex alpha into RGB and accumulate texture plus vertex alpha");
        });

        tc.Run("GS HIGHLIGHT2 keeps texture alpha while adding vertex alpha into RGB", [](TestCase &t)
        {
            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), nullptr);

            constexpr uint32_t kTexTbp = 64u;
            constexpr uint64_t kFrameReg =
                (0ull << 0) |
                (1ull << 16) |
                (static_cast<uint64_t>(GS_PSM_CT32) << 24);
            constexpr uint64_t kZbuf = (1ull << 32);
            constexpr uint64_t kScissor =
                (0ull << 0) |
                (0ull << 16) |
                (0ull << 32) |
                (0ull << 48);
            constexpr uint64_t kTex0 =
                (static_cast<uint64_t>(kTexTbp) << 0) |
                (1ull << 14) |
                (static_cast<uint64_t>(GS_PSM_CT32) << 20) |
                (0ull << 26) |
                (0ull << 30) |
                (1ull << 34) |
                (3ull << 35);
            constexpr uint64_t kPrim =
                static_cast<uint64_t>(GS_PRIM_SPRITE) |
                (1ull << 4) |
                (1ull << 8);
            constexpr uint32_t kTexturePixel =
                0x20u |
                (0x40u << 8) |
                (0x60u << 16) |
                (0x10u << 24);
            constexpr uint32_t kExpectedPixel =
                0x40u |
                (0x60u << 8) |
                (0x80u << 16) |
                (0x10u << 24);

            const uint32_t texOff = GSPSMCT32::addrPSMCT32(kTexTbp, 1u, 0u, 0u);
            std::memcpy(vram.data() + texOff, &kTexturePixel, sizeof(kTexturePixel));

            gs.writeRegister(GS_REG_FRAME_1, kFrameReg);
            gs.writeRegister(GS_REG_ZBUF_1, kZbuf);
            gs.writeRegister(GS_REG_SCISSOR_1, kScissor);
            gs.writeRegister(GS_REG_XYOFFSET_1, 0ull);
            gs.writeRegister(GS_REG_TEST_1, 0x30000ull);
            gs.writeRegister(GS_REG_ALPHA_1, 0ull);
            gs.writeRegister(GS_REG_TEX0_1, kTex0);
            gs.writeRegister(GS_REG_PRIM, kPrim);
            gs.writeRegister(GS_REG_RGBAQ, 0x20808080ull);
            gs.writeRegister(GS_REG_UV, 0ull);
            gs.writeRegister(GS_REG_XYZ2, 0ull);
            gs.writeRegister(GS_REG_UV, 0ull);
            gs.writeRegister(GS_REG_XYZ2, (16ull << 0) | (16ull << 16));

            const uint32_t pixel = readReferencePSMCT32Pixel(vram, 0u, 1u, 0u, 0u);
            t.Equals(pixel, kExpectedPixel,
                     "HIGHLIGHT2 should add the shaded vertex alpha into RGB while preserving the texture alpha");
        });

        tc.Run("GS TEX1 linear filter blends T4 STQ triangle samples", [](TestCase &t)
        {
            auto renderSamplePixel = [](uint64_t tex1Reg) -> uint32_t
            {
                std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
                GS gs;
                gs.init(vram.data(), static_cast<uint32_t>(vram.size()), nullptr);

                constexpr uint32_t kTexTbp = 64u;
                constexpr uint32_t kClutCbp = 128u;
                constexpr uint64_t kFrame =
                    (0ull << 0) |
                    (1ull << 16) |
                    (static_cast<uint64_t>(GS_PSM_CT32) << 24);
                constexpr uint64_t kZbuf = (1ull << 32);
                constexpr uint64_t kScissor =
                    (0ull << 0) |
                    (4ull << 16) |
                    (0ull << 32) |
                    (4ull << 48);
                constexpr uint64_t kTex0 =
                    (static_cast<uint64_t>(kTexTbp) << 0) |
                    (1ull << 14) |
                    (static_cast<uint64_t>(GS_PSM_T4) << 20) |
                    (1ull << 26) |
                    (0ull << 30) |
                    (1ull << 34) |
                    (1ull << 35) |
                    (static_cast<uint64_t>(kClutCbp) << 37) |
                    (static_cast<uint64_t>(GS_PSM_CT32) << 51) |
                    (1ull << 61);
                constexpr uint64_t kPrim =
                    static_cast<uint64_t>(GS_PRIM_TRIANGLE) |
                    (1ull << 4) |
                    (0ull << 8);
                constexpr uint64_t kRgbaq = 0x3F80000080808080ull;
                constexpr uint32_t kBlack = 0x80000000u;
                constexpr uint32_t kWhite = 0x80FFFFFFu;

                writePSMT4Texel(vram, kTexTbp, 1u, 0u, 0u, 0u);
                writePSMT4Texel(vram, kTexTbp, 1u, 1u, 0u, 1u);
                std::memcpy(vram.data() + kClutCbp * 256u + 0u * 4u, &kBlack, sizeof(kBlack));
                std::memcpy(vram.data() + kClutCbp * 256u + 1u * 4u, &kWhite, sizeof(kWhite));

                auto packFloat = [](float value) -> uint32_t
                {
                    uint32_t bits = 0u;
                    std::memcpy(&bits, &value, sizeof(bits));
                    return bits;
                };

                auto packSt = [&](float s, float tVal) -> uint64_t
                {
                    return static_cast<uint64_t>(packFloat(s)) |
                           (static_cast<uint64_t>(packFloat(tVal)) << 32);
                };

                gs.writeRegister(GS_REG_FRAME_1, kFrame);
                gs.writeRegister(GS_REG_ZBUF_1, kZbuf);
                gs.writeRegister(GS_REG_SCISSOR_1, kScissor);
                gs.writeRegister(GS_REG_XYOFFSET_1, 0ull);
                gs.writeRegister(GS_REG_TEST_1, 0x30000ull);
                gs.writeRegister(GS_REG_ALPHA_1, 0ull);
                gs.writeRegister(GS_REG_TEX0_1, kTex0);
                gs.writeRegister(GS_REG_TEX1_1, tex1Reg);
                gs.writeRegister(GS_REG_PRIM, kPrim);
                gs.writeRegister(GS_REG_RGBAQ, kRgbaq);
                gs.writeRegister(GS_REG_ST, packSt(0.0f, 0.0f));
                gs.writeRegister(GS_REG_XYZ2, 0ull);
                gs.writeRegister(GS_REG_ST, packSt(1.0f, 0.0f));
                gs.writeRegister(GS_REG_XYZ2, 128ull);
                gs.writeRegister(GS_REG_ST, packSt(0.0f, 0.0f));
                gs.writeRegister(GS_REG_XYZ2, (0ull << 0) | (64ull << 16));

                return readReferencePSMCT32Pixel(vram, 0u, 1u, 3u, 1u);
            };

            constexpr uint64_t kTex1Linear =
                (1ull << 5) |
                (1ull << 6);

            const uint32_t nearestPixel = renderSamplePixel(0ull);
            const uint32_t linearPixel = renderSamplePixel(kTex1Linear);

            t.Equals(nearestPixel, 0x80000000u,
                     "point sampling should keep the sampled STQ triangle pixel on texel 0");

            const uint8_t linearR = static_cast<uint8_t>(linearPixel & 0xFFu);
            const uint8_t linearA = static_cast<uint8_t>((linearPixel >> 24) & 0xFFu);
            t.IsTrue(linearR > 0x10u && linearR < 0x70u,
                     "linear filtering should blend the STQ triangle sample between black and white T4 texels");
            t.Equals(linearA, static_cast<uint8_t>(0x80u),
                     "linear filtering should preserve the shared opaque alpha from the CLUT entries");
        });

        tc.Run("GS CLAMP modes transform texture coordinates before sampling", [](TestCase &t)
        {
            auto renderConstantUv = [](uint64_t clampReg,
                                       uint16_t fixedU,
                                       uint16_t fixedV) -> uint32_t
            {
                std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
                GS gs;
                gs.init(vram.data(), static_cast<uint32_t>(vram.size()), nullptr);

                constexpr uint32_t kTexTbp = 64u;
                constexpr uint32_t kTexel0 = 0x800000FFu;
                constexpr uint32_t kTexel1 = 0x8000FF00u;
                constexpr uint32_t kTexel2 = 0x80FF0000u;
                constexpr uint32_t kTexel3 = 0x80FFFFFFu;
                constexpr uint32_t kTexelV3 = 0x80FFFF00u;
                constexpr uint64_t kFrame =
                    (1ull << 16) |
                    (static_cast<uint64_t>(GS_PSM_CT32) << 24);
                constexpr uint64_t kZbuf = (1ull << 32);
                constexpr uint64_t kTex0 =
                    (static_cast<uint64_t>(kTexTbp) << 0) |
                    (1ull << 14) |
                    (static_cast<uint64_t>(GS_PSM_CT32) << 20) |
                    (2ull << 26) |
                    (2ull << 30) |
                    (1ull << 34) |
                    (1ull << 35);
                constexpr uint64_t kPrim =
                    static_cast<uint64_t>(GS_PRIM_TRIANGLE) |
                    (1ull << 4) |
                    (1ull << 8);
                constexpr uint64_t kRgbaq = 0x3F80000080808080ull;

                writeReferencePSMCT32Pixel(vram, kTexTbp, 1u, 0u, 0u, kTexel0);
                writeReferencePSMCT32Pixel(vram, kTexTbp, 1u, 1u, 0u, kTexel1);
                writeReferencePSMCT32Pixel(vram, kTexTbp, 1u, 2u, 0u, kTexel2);
                writeReferencePSMCT32Pixel(vram, kTexTbp, 1u, 3u, 0u, kTexel3);
                writeReferencePSMCT32Pixel(vram, kTexTbp, 1u, 0u, 3u, kTexelV3);

                gs.writeRegister(GS_REG_FRAME_1, kFrame);
                gs.writeRegister(GS_REG_ZBUF_1, kZbuf);
                gs.writeRegister(GS_REG_SCISSOR_1, (3ull << 16) | (3ull << 48));
                gs.writeRegister(GS_REG_XYOFFSET_1, 0ull);
                gs.writeRegister(GS_REG_TEST_1, 0x30000ull);
                gs.writeRegister(GS_REG_TEX0_1, kTex0);
                gs.writeRegister(GS_REG_CLAMP_1, clampReg);
                gs.writeRegister(GS_REG_PRIM, kPrim);
                gs.writeRegister(GS_REG_RGBAQ, kRgbaq);

                const uint64_t uv =
                    static_cast<uint64_t>(fixedU) |
                    (static_cast<uint64_t>(fixedV) << 16);
                gs.writeRegister(GS_REG_UV, uv);
                gs.writeRegister(GS_REG_XYZ2, 0ull);
                gs.writeRegister(GS_REG_UV, uv);
                gs.writeRegister(GS_REG_XYZ2, 32ull);
                gs.writeRegister(GS_REG_UV, uv);
                gs.writeRegister(GS_REG_XYZ2, (32ull << 16));

                return readReferencePSMCT32Pixel(vram, 0u, 1u, 0u, 0u);
            };

            constexpr uint64_t kClamp = 1ull;
            constexpr uint64_t kRegionClamp =
                2ull |
                (1ull << 4) |
                (2ull << 14);
            constexpr uint64_t kRegionRepeat =
                3ull |
                (1ull << 4) |
                (2ull << 14);

            t.Equals(renderConstantUv(0ull, 4u * 16u, 0u), 0x800000FFu,
                     "REPEAT should wrap texel 4 to texel 0 for a four-wide texture");
            t.Equals(renderConstantUv(0ull, 0u, 4u * 16u), 0x800000FFu,
                     "REPEAT should wrap texel row 4 to row 0 for a four-high texture");
            t.Equals(renderConstantUv(kClamp, 4u * 16u, 0u), 0x80FFFFFFu,
                     "CLAMP should hold texel 4 at the last texel");
            t.Equals(renderConstantUv(kRegionClamp, 3u * 16u, 0u), 0x80FF0000u,
                     "REGION_CLAMP should hold texel 3 at MAXU=2");
            t.Equals(renderConstantUv(kRegionRepeat, 4u * 16u, 0u), 0x80FF0000u,
                     "REGION_REPEAT should calculate (U & UMSK) | UFIX");
        });

        tc.Run("GS STQ triangle interpolation divides homogeneous coordinates after DDA", [](TestCase &t)
        {
            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), nullptr);

            constexpr uint32_t kTexTbp = 64u;
            constexpr uint64_t kFrame =
                (1ull << 16) |
                (static_cast<uint64_t>(GS_PSM_CT32) << 24);
            constexpr uint64_t kZbuf = (1ull << 32);
            constexpr uint64_t kTex0 =
                (static_cast<uint64_t>(kTexTbp) << 0) |
                (1ull << 14) |
                (static_cast<uint64_t>(GS_PSM_CT32) << 20) |
                (2ull << 26) |
                (1ull << 34) |
                (1ull << 35);
            constexpr uint64_t kPrim =
                static_cast<uint64_t>(GS_PRIM_TRIANGLE) |
                (1ull << 4);
            constexpr uint32_t kAffineTexel = 0x800000FFu;
            constexpr uint32_t kHomogeneousTexel = 0x8000FF00u;

            auto packFloat = [](float value) -> uint32_t
            {
                uint32_t bits = 0u;
                std::memcpy(&bits, &value, sizeof(bits));
                return bits;
            };
            auto packSt = [&](float s, float tVal) -> uint64_t
            {
                return static_cast<uint64_t>(packFloat(s)) |
                       (static_cast<uint64_t>(packFloat(tVal)) << 32);
            };
            auto packRgbaq = [&](float q) -> uint64_t
            {
                return 0x80808080ull |
                       (static_cast<uint64_t>(packFloat(q)) << 32);
            };

            writeReferencePSMCT32Pixel(vram, kTexTbp, 1u, 1u, 0u, kAffineTexel);
            writeReferencePSMCT32Pixel(vram, kTexTbp, 1u, 2u, 0u, kHomogeneousTexel);

            gs.writeRegister(GS_REG_FRAME_1, kFrame);
            gs.writeRegister(GS_REG_ZBUF_1, kZbuf);
            gs.writeRegister(GS_REG_SCISSOR_1, (4ull << 16) | (4ull << 48));
            gs.writeRegister(GS_REG_XYOFFSET_1, 0ull);
            gs.writeRegister(GS_REG_TEST_1, 0x30000ull);
            gs.writeRegister(GS_REG_TEX0_1, kTex0);
            gs.writeRegister(GS_REG_CLAMP_1, 1ull);
            gs.writeRegister(GS_REG_PRIM, kPrim);

            gs.writeRegister(GS_REG_ST, packSt(0.0f, 0.0f));
            gs.writeRegister(GS_REG_RGBAQ, packRgbaq(1.0f));
            gs.writeRegister(GS_REG_XYZ2, 0ull);
            gs.writeRegister(GS_REG_ST, packSt(2.0f, 0.0f));
            gs.writeRegister(GS_REG_RGBAQ, packRgbaq(2.0f));
            gs.writeRegister(GS_REG_XYZ2, 128ull);
            gs.writeRegister(GS_REG_ST, packSt(0.0f, 0.0f));
            gs.writeRegister(GS_REG_RGBAQ, packRgbaq(1.0f));
            gs.writeRegister(GS_REG_XYZ2, (64ull << 16));

            const uint32_t pixel =
                readReferencePSMCT32Pixel(vram, 0u, 1u, 3u, 1u);
            t.Equals(pixel, kHomogeneousTexel,
                     "the DDA should interpolate S=0.75 and Q=1.375, selecting texel 2 after S/Q");
        });

        tc.Run("GS ZTE=0 disables the depth test even when ZTST is NEVER", [](TestCase &t)
        {
            // Shadow Hearts' battle menu panel: TEST = ATE, ATST=GEQUAL, AREF=0, ZTE=0, ZTST=NEVER.
            const GsPixelTestResult panel =
                drawGsPixelForTests(GS_PSM_CT32, 0xBull, false, 0xAB030201u, 0x11111111u, 0x78u);
            t.Equals(panel.framebuffer, 0x78563412u, "with ZTE=0 the pixel must be drawn whatever ZTST says");
            t.Equals(panel.depth, 0x11111111u, "with ZTE=0 depth is not written even with ZMSK clear");

            const GsPixelTestResult never =
                drawGsPixelForTests(GS_PSM_CT32, (1ull << 16), false, 0xAB030201u, 0x11111111u, 0x78u);
            t.Equals(never.framebuffer, 0xAB030201u, "with ZTE=1 ZTST=NEVER still rejects the pixel");
        });

        tc.Run("GS line runs cover exactly the line walk's pixels and merge flat rows and columns", [](TestCase &t)
        {
            GSPrimitiveBatch ln{};
            ln.vertexCount = 2u;
            ln.state.prim.type = GS_PRIM_LINE;
            auto check = [&](float x0, float y0, float x1, float y1, bool iip, size_t expectRuns)
            {
                ln.state.prim.iip = iip;
                ln.vertices[0] = {x0, y0, 10.0, 0, 50, 100, 0x80, 1.0f, 0.0f, 0.0f, 0, 0, 0};
                ln.vertices[1] = {x1, y1, 10.0, 255, 50, 100, 0x80, 1.0f, 0.0f, 0.0f, 0, 0, 0};
                std::map<std::pair<int, int>, uint8_t> walked, covered;
                GSInternal::walkLine(ln, [&](int x, int y, uint32_t, uint8_t r, uint8_t, uint8_t, uint8_t, uint8_t)
                                     { walked[{x, y}] = r; });
                size_t runs = 0u;
                bool once = true;
                GSInternal::lineRuns(ln, [&](const GSInternal::LineRun &run)
                {
                    ++runs;
                    for (int y = run.y0; y <= run.y1; ++y)
                        for (int x = run.x0; x <= run.x1; ++x)
                            once = covered.emplace(std::make_pair(x, y), run.r).second && once;
                });
                t.IsTrue(once, "no pixel is covered twice");
                t.IsTrue(covered == walked, "runs cover the walked pixels with their colour");
                if (expectRuns)
                    t.Equals(runs, expectRuns, "run count");
            };
            check(5.0f, 7.0f, 40.0f, 7.0f, false, 1u);   // flat row
            check(9.0f, 30.0f, 9.0f, 2.0f, false, 1u);   // flat column, upwards
            check(0.0f, 0.0f, 20.0f, 3.0f, false, 4u);   // shallow: one run per row
            check(0.0f, 0.0f, 30.0f, 17.0f, true, 0u);   // Gouraud diagonal
        });

        tc.Run("GS alpha-test AFAIL independently masks framebuffer and depth", [](TestCase &t)
        {
            constexpr uint32_t kInitialFramebuffer = 0xAB030201u;
            constexpr uint32_t kInitialDepth = 0x11111111u;
            constexpr uint64_t kTestBase =
                1ull |                  // ATE
                (5ull << 1) |           // ATST = GEQUAL
                (0x80ull << 4) |       // AREF
                (1ull << 16) |         // ZTE
                (1ull << 17);          // ZTST = ALWAYS

            const GsPixelTestResult keep =
                drawGsPixelForTests(GS_PSM_CT32, kTestBase | (0ull << 12), false,
                                    kInitialFramebuffer, kInitialDepth, 0x00u);
            t.Equals(keep.framebuffer, kInitialFramebuffer,
                     "AFAIL=KEEP should preserve the framebuffer");
            t.Equals(keep.depth, kInitialDepth,
                     "AFAIL=KEEP should preserve depth");

            const GsPixelTestResult framebufferOnly =
                drawGsPixelForTests(GS_PSM_CT32, kTestBase | (1ull << 12), false,
                                    kInitialFramebuffer, kInitialDepth, 0x00u);
            t.Equals(framebufferOnly.framebuffer, 0x00563412u,
                     "AFAIL=FB_ONLY should update RGBA");
            t.Equals(framebufferOnly.depth, kInitialDepth,
                     "AFAIL=FB_ONLY should preserve depth");

            const GsPixelTestResult depthOnly =
                drawGsPixelForTests(GS_PSM_CT32, kTestBase | (2ull << 12), false,
                                    kInitialFramebuffer, kInitialDepth, 0x00u);
            t.Equals(depthOnly.framebuffer, kInitialFramebuffer,
                     "AFAIL=ZB_ONLY should preserve the framebuffer");
            t.Equals(depthOnly.depth, 0x22222222u,
                     "AFAIL=ZB_ONLY should update depth");

            const GsPixelTestResult rgbOnly =
                drawGsPixelForTests(GS_PSM_CT32, kTestBase | (3ull << 12), false,
                                    kInitialFramebuffer, kInitialDepth, 0x00u);
            t.Equals(rgbOnly.framebuffer, 0xAB563412u,
                     "AFAIL=RGB_ONLY should preserve destination alpha on CT32");
            t.Equals(rgbOnly.depth, kInitialDepth,
                     "AFAIL=RGB_ONLY should preserve depth");
        });

        tc.Run("GS RGB_ONLY falls back to FB_ONLY outside CT32", [](TestCase &t)
        {
            constexpr uint32_t kInitialDepth = 0x11111111u;
            constexpr uint64_t kTest =
                1ull |
                (5ull << 1) |
                (0x80ull << 4) |
                (3ull << 12) |
                (1ull << 16) |
                (1ull << 17);

            const GsPixelTestResult ct24 =
                drawGsPixelForTests(GS_PSM_CT24, kTest, false,
                                    0x00030201u, kInitialDepth, 0x00u);
            t.Equals(ct24.framebuffer, 0x00563412u,
                     "RGB_ONLY should write the full CT24 framebuffer pixel");
            t.Equals(ct24.depth, kInitialDepth,
                     "RGB_ONLY-as-FB_ONLY should preserve CT24 depth");

            const GsPixelTestResult ct16 =
                drawGsPixelForTests(GS_PSM_CT16, kTest, false,
                                    0x8001u, kInitialDepth, 0x00u);
            t.Equals(ct16.framebuffer, 0x28C2u,
                     "RGB_ONLY should write RGB and alpha for CT16");
            t.Equals(ct16.depth, kInitialDepth,
                     "RGB_ONLY-as-FB_ONLY should preserve CT16 depth");
        });

        tc.Run("GS ZMSK suppresses depth without suppressing framebuffer writes", [](TestCase &t)
        {
            constexpr uint64_t kTest =
                1ull |
                (5ull << 1) |
                (0x80ull << 4) |
                (1ull << 16) |
                (1ull << 17);
            const GsPixelTestResult result =
                drawGsPixelForTests(GS_PSM_CT32, kTest, true,
                                    0xAB030201u, 0x11111111u, 0x80u);

            t.Equals(result.framebuffer, 0x80563412u,
                     "a passing alpha test should write the framebuffer");
            t.Equals(result.depth, 0x11111111u,
                     "ZMSK should preserve depth");
        });

        tc.Run("GS DATE and DATM inspect the framebuffer-format alpha bit", [](TestCase &t)
        {
            constexpr uint32_t kInitialDepth = 0x11111111u;
            constexpr uint64_t kTestBase =
                (1ull << 14) |          // DATE
                (1ull << 16) |          // ZTE
                (1ull << 17);           // ZTST = ALWAYS

            const GsPixelTestResult ct32ZeroPass =
                drawGsPixelForTests(GS_PSM_CT32, kTestBase, false,
                                    0x00030201u, kInitialDepth, 0x80u);
            t.Equals(ct32ZeroPass.framebuffer, 0x80563412u,
                     "DATM=0 should accept a clear CT32 alpha bit");
            t.Equals(ct32ZeroPass.depth, 0x22222222u,
                     "a passing CT32 DATE should allow depth");

            const GsPixelTestResult ct32OneFail =
                drawGsPixelForTests(GS_PSM_CT32, kTestBase, false,
                                    0x80030201u, kInitialDepth, 0x80u);
            t.Equals(ct32OneFail.framebuffer, 0x80030201u,
                     "DATM=0 should reject a set CT32 alpha bit");
            t.Equals(ct32OneFail.depth, kInitialDepth,
                     "a failing CT32 DATE should reject depth");

            const GsPixelTestResult ct32OnePass =
                drawGsPixelForTests(GS_PSM_CT32, kTestBase | (1ull << 15), false,
                                    0x80030201u, kInitialDepth, 0x80u);
            t.Equals(ct32OnePass.framebuffer, 0x80563412u,
                     "DATM=1 should accept a set CT32 alpha bit");

            const GsPixelTestResult ct16ZeroPass =
                drawGsPixelForTests(GS_PSM_CT16, kTestBase, false,
                                    0x0001u, kInitialDepth, 0x80u);
            t.Equals(ct16ZeroPass.framebuffer, 0xA8C2u,
                     "DATM=0 should accept a clear CT16 alpha bit");

            const GsPixelTestResult ct16OneFail =
                drawGsPixelForTests(GS_PSM_CT16, kTestBase, false,
                                    0x8001u, kInitialDepth, 0x80u);
            t.Equals(ct16OneFail.framebuffer, 0x8001u,
                     "DATM=0 should reject a set CT16 alpha bit");
            t.Equals(ct16OneFail.depth, kInitialDepth,
                     "a failing CT16 DATE should reject depth");

            const GsPixelTestResult ct16OnePass =
                drawGsPixelForTests(GS_PSM_CT16, kTestBase | (1ull << 15), false,
                                    0x8001u, kInitialDepth, 0x80u);
            t.Equals(ct16OnePass.framebuffer, 0xA8C2u,
                     "DATM=1 should accept a set CT16 alpha bit");

            const GsPixelTestResult ct24DatmZero =
                drawGsPixelForTests(GS_PSM_CT24, kTestBase, false,
                                    0x00030201u, kInitialDepth, 0x80u);
            const GsPixelTestResult ct24DatmOne =
                drawGsPixelForTests(GS_PSM_CT24, kTestBase | (1ull << 15), false,
                                    0x00030201u, kInitialDepth, 0x80u);
            t.Equals(ct24DatmZero.framebuffer, 0x00563412u,
                     "CT24 DATE should pass for DATM=0");
            t.Equals(ct24DatmOne.framebuffer, 0x00563412u,
                     "CT24 DATE should pass for DATM=1");
            t.Equals(ct24DatmOne.depth, 0x22222222u,
                     "CT24 DATE should not block depth");
        });

        tc.Run("GS triangle fan subpixel quad fills rows without interior holes", [](TestCase &t)
        {
            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), nullptr);

            constexpr uint64_t kFrame =
                (0ull << 0) |
                (1ull << 16) |
                (static_cast<uint64_t>(GS_PSM_CT32) << 24);
            constexpr uint64_t kZbuf = (1ull << 32);
            constexpr uint64_t kScissor =
                (0ull << 0) |
                (31ull << 16) |
                (0ull << 32) |
                (31ull << 48);
            constexpr uint64_t kPrim =
                static_cast<uint64_t>(GS_PRIM_TRIFAN);
            constexpr uint64_t kRgbaq =
                0xFFull |
                (0xFFull << 8) |
                (0xFFull << 16) |
                (0x80ull << 24) |
                (0x3F800000ull << 32); // q = 1.0f
            auto makeXyzf = [](uint16_t x, uint16_t y) -> uint64_t
            {
                return static_cast<uint64_t>(x) |
                       (static_cast<uint64_t>(y) << 16);
            };

            gs.writeRegister(GS_REG_FRAME_1, kFrame);
            gs.writeRegister(GS_REG_ZBUF_1, kZbuf);
            gs.writeRegister(GS_REG_SCISSOR_1, kScissor);
            gs.writeRegister(GS_REG_XYOFFSET_1, 0ull);
            gs.writeRegister(GS_REG_TEST_1, 0x30000ull);
            gs.writeRegister(GS_REG_PRIM, kPrim);
            gs.writeRegister(GS_REG_RGBAQ, kRgbaq);
            gs.writeRegister(GS_REG_XYZF2, makeXyzf(102u, 102u));
            gs.writeRegister(GS_REG_XYZF2, makeXyzf(420u, 102u));
            gs.writeRegister(GS_REG_XYZF2, makeXyzf(420u, 420u));
            gs.writeRegister(GS_REG_XYZF2, makeXyzf(102u, 420u));

            bool matchesCoverage = true;
            for (uint32_t y = 6u; y <= 27u; ++y)
            {
                for (uint32_t x = 6u; x <= 27u; ++x)
                {
                    const uint32_t pixel = readReferencePSMCT32Pixel(vram, 0u, 1u, x, y);
                    const bool covered = x >= 7u && x <= 26u && y >= 7u && y <= 26u;
                    matchesCoverage &= pixel == (covered ? 0x80FFFFFFu : 0u);
                }
            }
            t.IsTrue(matchesCoverage, "subpixel quad should cover every integer sample from (7, 7) through (26, 26)");
        });

        tc.Run("sceGsExecLoadImage and sceGsExecStoreImage roundtrip and free guest packets", [](TestCase &t)
        {
            PS2Runtime runtime;
            t.IsTrue(runtime.memory().initialize(), "runtime memory initialize should succeed");
            uint8_t *const rdram = runtime.memory().getRDRAM();
            constexpr uint32_t kImageAddr = 0x4000u;
            constexpr uint32_t kSrcAddr = 0x5000u;
            constexpr uint32_t kDstAddr = 0x6000u;
            constexpr uint16_t kImageBlock = 6796u; // past 2048, where a page-unit reading would wrap

            const GsImageMem image{0u, 0u, 2u, 2u, kImageBlock, 1u, 0u};
            const uint8_t pixels[16] = {
                0x10u, 0x20u, 0x30u, 0x40u,
                0x50u, 0x60u, 0x70u, 0x80u,
                0x90u, 0xA0u, 0xB0u, 0xC0u,
                0xD0u, 0xE0u, 0xF0u, 0xFFu,
            };

            writeGsImageTest(rdram, kImageAddr, image);
            std::memcpy(rdram + kSrcAddr, pixels, sizeof(pixels));

            R5900Context loadCtx{};
            setRegU32(loadCtx, 4, kImageAddr);
            setRegU32(loadCtx, 5, kSrcAddr);
            ps2_stubs::sceGsExecLoadImage(rdram, &loadCtx, &runtime);
            t.Equals(static_cast<int32_t>(getRegU32Test(loadCtx, 2)), 0,
                     "sceGsExecLoadImage should succeed for a simple CT32 upload");
            uint64_t loadTag = 0u;
            std::memcpy(&loadTag, rdram + runtime.guestHeapBase(), sizeof(loadTag));
            t.Equals(loadTag, 0x1000000000008004ull,
                     "sceGsExecLoadImage should populate the packed A+D GIF tag in guest RAM");
            uint64_t loadReg1 = 0u;
            uint64_t loadReg2 = 0u;
            uint64_t loadReg3 = 0u;
            uint64_t loadReg4 = 0u;
            std::memcpy(&loadReg1, rdram + runtime.guestHeapBase() + 24u, sizeof(loadReg1));
            std::memcpy(&loadReg2, rdram + runtime.guestHeapBase() + 40u, sizeof(loadReg2));
            std::memcpy(&loadReg3, rdram + runtime.guestHeapBase() + 56u, sizeof(loadReg3));
            std::memcpy(&loadReg4, rdram + runtime.guestHeapBase() + 72u, sizeof(loadReg4));
            t.Equals(loadReg1, 0x50ull, "sceGsExecLoadImage should encode BITBLTBUF as A+D register 0x50");
            uint64_t loadBitblt = 0u;
            std::memcpy(&loadBitblt, rdram + runtime.guestHeapBase() + 16u, sizeof(loadBitblt));
            t.Equals(static_cast<uint32_t>((loadBitblt >> 32u) & 0x3FFFu), static_cast<uint32_t>(kImageBlock),
                     "sceGsExecLoadImage should pass the base pointer in blocks, the unit BITBLTBUF uses");
            t.Equals(loadReg2, 0x51ull, "sceGsExecLoadImage should encode TRXPOS as A+D register 0x51");
            t.Equals(loadReg3, 0x52ull, "sceGsExecLoadImage should encode TRXREG as A+D register 0x52");
            t.Equals(loadReg4, 0x53ull, "sceGsExecLoadImage should encode TRXDIR as A+D register 0x53");
            expectGuestHeapReusable(t, runtime,
                                    "sceGsExecLoadImage should free its temporary GIF packet");

            R5900Context storeCtx{};
            setRegU32(storeCtx, 4, kImageAddr);
            setRegU32(storeCtx, 5, kDstAddr);
            ps2_stubs::sceGsExecStoreImage(rdram, &storeCtx, &runtime);
            t.Equals(static_cast<int32_t>(getRegU32Test(storeCtx, 2)), 0,
                     "sceGsExecStoreImage should succeed for a matching CT32 readback");
            uint64_t storeTag = 0u;
            std::memcpy(&storeTag, rdram + runtime.guestHeapBase(), sizeof(storeTag));
            t.Equals(storeTag, 0x1000000000008004ull,
                     "sceGsExecStoreImage should populate the packed A+D GIF tag in guest RAM");
            uint64_t storeReg1 = 0u;
            uint64_t storeReg2 = 0u;
            uint64_t storeReg3 = 0u;
            uint64_t storeReg4 = 0u;
            std::memcpy(&storeReg1, rdram + runtime.guestHeapBase() + 24u, sizeof(storeReg1));
            std::memcpy(&storeReg2, rdram + runtime.guestHeapBase() + 40u, sizeof(storeReg2));
            std::memcpy(&storeReg3, rdram + runtime.guestHeapBase() + 56u, sizeof(storeReg3));
            std::memcpy(&storeReg4, rdram + runtime.guestHeapBase() + 72u, sizeof(storeReg4));
            t.Equals(storeReg1, 0x50ull, "sceGsExecStoreImage should encode BITBLTBUF as A+D register 0x50");
            uint64_t storeBitblt = 0u;
            std::memcpy(&storeBitblt, rdram + runtime.guestHeapBase() + 16u, sizeof(storeBitblt));
            t.Equals(static_cast<uint32_t>(storeBitblt & 0x3FFFu), static_cast<uint32_t>(kImageBlock),
                     "sceGsExecStoreImage should pass the base pointer in blocks, the unit BITBLTBUF uses");
            t.Equals(storeReg2, 0x51ull, "sceGsExecStoreImage should encode TRXPOS as A+D register 0x51");
            t.Equals(storeReg3, 0x52ull, "sceGsExecStoreImage should encode TRXREG as A+D register 0x52");
            t.Equals(storeReg4, 0x53ull, "sceGsExecStoreImage should encode TRXDIR as A+D register 0x53");
            expectGuestHeapReusable(t, runtime,
                                    "sceGsExecStoreImage should free its temporary GIF packet");

            bool roundtripOk = true;
            size_t mismatchIndex = 0u;
            for (size_t i = 0; i < sizeof(pixels); ++i)
            {
                if (rdram[kDstAddr + i] != pixels[i])
                {
                    roundtripOk = false;
                    mismatchIndex = i;
                    break;
                }
            }
            if (!roundtripOk)
            {
                t.Fail("sceGsExecLoadImage/sceGsExecStoreImage should roundtrip CT32 pixel data "
                       "(first mismatch at byte " + std::to_string(mismatchIndex) +
                       ", got " + std::to_string(rdram[kDstAddr + mismatchIndex]) +
                       ", expected " + std::to_string(pixels[mismatchIndex]) + ")");
            }
        });

        tc.Run("sceGifPkRefLoadImage seeds A+D GIFtag nloop once (no double-count)", [](TestCase &t)
        {
            std::vector<uint8_t> rdram(PS2_RAM_SIZE, 0u);
            PS2Runtime runtime;
            R5900Context ctx{};

            constexpr uint32_t stateAddr = 0x1000u;
            constexpr uint32_t baseAddr = 0x2000u;
            constexpr uint32_t spAddr = 0x8000u;

            setRegU32(ctx, 4, stateAddr);
            setRegU32(ctx, 5, baseAddr);
            ps2_stubs::sceGifPkInit(rdram.data(), &ctx, &runtime);

            setRegU32(ctx, 29, spAddr);
            const uint32_t width = 16u;
            const uint32_t height = 1u;
            std::memcpy(rdram.data() + spAddr, &width, sizeof(width));
            std::memcpy(rdram.data() + spAddr + 8u, &height, sizeof(height));

            const uint32_t dbp = 0x3fc0u;
            const uint32_t dpsm = 0u;
            const uint32_t dbw = 1u;
            const uint32_t dataAddr = 0u;
            const uint32_t dsax = 0u;
            const uint32_t dsay = 0u;

            setRegU32(ctx, 4, stateAddr);
            setRegU32(ctx, 5, dbp);
            setRegU32(ctx, 6, dpsm);
            setRegU32(ctx, 7, dbw);
            setRegU32(ctx, 8, dataAddr);
            setRegU32(ctx, 9, 0u); // qwcRemaining: setup only, no image body
            setRegU32(ctx, 10, dsax);
            setRegU32(ctx, 11, dsay);
            ps2_stubs::sceGifPkRefLoadImage(rdram.data(), &ctx, &runtime);

            uint64_t tagLo = 0u;
            uint64_t tagHi = 0u;
            std::memcpy(&tagLo, rdram.data() + baseAddr + 16u, sizeof(tagLo));
            std::memcpy(&tagHi, rdram.data() + baseAddr + 24u, sizeof(tagHi));
            t.Equals(tagLo, static_cast<uint64_t>(0x1000000000000004ULL),
                      "header GIFtag lo must be nloop=4 nreg=1 A+D eop=0 (double-count would give ...0008)");
            t.Equals(tagHi, static_cast<uint64_t>(0xEULL),
                      "header GIFtag hi must be A+D register descriptor 0xE");

            uint64_t reg1Desc = 0u;
            uint64_t reg2Desc = 0u;
            uint64_t reg3Desc = 0u;
            uint64_t reg4Desc = 0u;
            std::memcpy(&reg1Desc, rdram.data() + baseAddr + 32u + 0u * 16u + 8u, sizeof(reg1Desc));
            std::memcpy(&reg2Desc, rdram.data() + baseAddr + 32u + 1u * 16u + 8u, sizeof(reg2Desc));
            std::memcpy(&reg3Desc, rdram.data() + baseAddr + 32u + 2u * 16u + 8u, sizeof(reg3Desc));
            std::memcpy(&reg4Desc, rdram.data() + baseAddr + 32u + 3u * 16u + 8u, sizeof(reg4Desc));
            t.Equals(reg1Desc, static_cast<uint64_t>(0x50ULL), "first register qword should be BITBLTBUF (0x50)");
            t.Equals(reg2Desc, static_cast<uint64_t>(0x51ULL), "second register qword should be TRXPOS (0x51)");
            t.Equals(reg3Desc, static_cast<uint64_t>(0x52ULL), "third register qword should be TRXREG (0x52)");
            t.Equals(reg4Desc, static_cast<uint64_t>(0x53ULL), "fourth register qword should be TRXDIR (0x53)");

            uint64_t reg1Payload = 0u;
            uint64_t reg2Payload = 0u;
            uint64_t reg3Payload = 0u;
            uint64_t reg4Payload = 0u;
            std::memcpy(&reg1Payload, rdram.data() + baseAddr + 32u + 0u * 16u + 0u, sizeof(reg1Payload));
            std::memcpy(&reg2Payload, rdram.data() + baseAddr + 32u + 1u * 16u + 0u, sizeof(reg2Payload));
            std::memcpy(&reg3Payload, rdram.data() + baseAddr + 32u + 2u * 16u + 0u, sizeof(reg3Payload));
            std::memcpy(&reg4Payload, rdram.data() + baseAddr + 32u + 3u * 16u + 0u, sizeof(reg4Payload));
            // BITBLTBUF: dbp=0x3fc0 (bits 32-45), dbw=1 (bits 48-53), dpsm=0 (bits 56-61).
            t.Equals(reg1Payload, static_cast<uint64_t>(0x00013FC000000000ULL),
                      "BITBLTBUF payload must encode dbp=0x3fc0, dbw=1, dpsm=0");
            // TRXPOS: dsax=0, dsay=0.
            t.Equals(reg2Payload, static_cast<uint64_t>(0x0ULL),
                      "TRXPOS payload must encode dsax=0, dsay=0");
            // TRXREG: width=16 (bits 0-31), height=1 (bits 32-63).
            t.Equals(reg3Payload, static_cast<uint64_t>(0x0000000100000010ULL),
                      "TRXREG payload must encode width=16, height=1");
            // TRXDIR: host-to-local transfer, dir=0.
            t.Equals(reg4Payload, static_cast<uint64_t>(0x0ULL),
                      "TRXDIR payload must encode dir=0 (host-to-local)");
        });

        tc.Run("sceGsResetGraph frees its temporary GIF packet", [](TestCase &t)
        {
            PS2Runtime runtime;
            t.IsTrue(runtime.memory().initialize(), "runtime memory initialize should succeed");

            std::vector<uint8_t> rdram(PS2_RAM_SIZE, 0u);
            R5900Context ctx{};
            setRegU32(ctx, 4, 0u);
            setRegU32(ctx, 5, 1u);
            setRegU32(ctx, 6, 2u);
            setRegU32(ctx, 7, 1u);
            ps2_stubs::sceGsResetGraph(rdram.data(), &ctx, &runtime);

            t.Equals(static_cast<int32_t>(getRegU32Test(ctx, 2)), 0,
                     "sceGsResetGraph should succeed in reset mode");
            expectGuestHeapReusable(t, runtime,
                                    "sceGsResetGraph should free its temporary GIF packet");
        });

        tc.Run("sceGsSyncV resumes through the scheduler with deterministic field parity", [](TestCase &t)
        {
            PS2Runtime runtime;
            t.IsTrue(runtime.memory().initialize(), "runtime memory initialize should succeed");
            std::vector<uint8_t> rdram(PS2_RAM_SIZE, 0u);

            R5900Context resetCtx{};
            setRegU32(resetCtx, 4, 0u);
            setRegU32(resetCtx, 5, 1u);
            setRegU32(resetCtx, 6, 2u);
            setRegU32(resetCtx, 7, 1u);
            ps2_stubs::sceGsResetGraph(rdram.data(), &resetCtx, &runtime);
            runtime.registerFunction(kGsSyncWait0Pc, testGsSyncWait0);
            runtime.registerFunction(kGsSyncResume0Pc, testGsSyncResume0);
            runtime.registerFunction(kGsSyncWait1Pc, testGsSyncWait1);
            runtime.registerFunction(kGsSyncResume1Pc, testGsSyncResume1);
            g_gsSyncFirstField.store(-1, std::memory_order_release);
            g_gsSyncSecondField.store(-1, std::memory_order_release);

            R5900Context mainContext{};
            mainContext.pc = kGsSyncWait0Pc;
            runtime.eeScheduler().reset(rdram.data(), mainContext);
            runtime.eeScheduler().run();

            t.Equals(g_gsSyncFirstField.load(std::memory_order_acquire), 0,
                     "first interlaced VBlank should report even field");
            t.Equals(g_gsSyncSecondField.load(std::memory_order_acquire), 1,
                     "second interlaced VBlank should report odd field");
        });

        tc.Run("sceGsSyncVCallback runs as a scheduler invocation on its callback stack", [](TestCase &t)
        {
            g_gsSyncCallbackHits.store(0u, std::memory_order_relaxed);
            g_gsSyncCallbackLastTick.store(0u, std::memory_order_relaxed);
            g_gsSyncCallbackSp.store(0u, std::memory_order_relaxed);
            g_gsSyncCallbackGp.store(0u, std::memory_order_relaxed);
            g_gsSyncCallbackPrevious.store(0xFFFFFFFFu, std::memory_order_relaxed);

            PS2Runtime runtime;
            t.IsTrue(runtime.memory().initialize(), "runtime memory initialize should succeed");
            std::vector<uint8_t> rdram(PS2_RAM_SIZE, 0u);
            runtime.configureGuestHeap(0x01F00000u, 0x01F00000u);
            runtime.registerFunction(kGsCallbackMainPc, testGsCallbackMain);
            runtime.registerFunction(kGsCallbackResumePc, testGsCallbackResume);
            runtime.registerFunction(kGsCallbackPc, testGsSyncVCallback);

            R5900Context mainContext{};
            mainContext.pc = kGsCallbackMainPc;
            runtime.eeScheduler().reset(rdram.data(), mainContext);
            runtime.eeScheduler().run();

            t.Equals(g_gsSyncCallbackPrevious.load(std::memory_order_acquire), 0u,
                     "first callback registration should return no previous callback");
            t.Equals(g_gsSyncCallbackHits.load(std::memory_order_acquire), 1u,
                     "the callback should execute once at the next VBlank boundary");
            t.IsTrue(g_gsSyncCallbackLastTick.load(std::memory_order_acquire) > 0u,
                     "VSync callback should receive a positive tick value");
            t.Equals(g_gsSyncCallbackGp.load(std::memory_order_acquire), kGsCallbackGp,
                     "callback invocation should preserve the registered GP");
            t.IsTrue(g_gsSyncCallbackSp.load(std::memory_order_acquire) >= 0x01F00000u,
                     "callback invocation should use the reserved async stack pool");
            t.IsTrue(g_gsSyncCallbackSp.load(std::memory_order_acquire) != kGsCallbackCallerSp,
                     "callback invocation must not reuse the caller stack");
        });

        tc.Run("GS T4HL/T4HH shared-plane upload preserves both index planes via RMW", [](TestCase &t)
        {
            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), nullptr);

            constexpr uint32_t kDbp = 64u;
            constexpr uint32_t kDbw = 1u;
            constexpr uint32_t kRrw = 8u;
            constexpr uint32_t kRrh = 8u;
            constexpr uint64_t kRect = (static_cast<uint64_t>(kRrw) << 0) | (static_cast<uint64_t>(kRrh) << 32);

            // Two independent, differing index patterns for the T4HL and T4HH planes.
            auto indexA = [](uint32_t x, uint32_t y) -> uint8_t
            {
                return static_cast<uint8_t>((x * 3u + y * 5u + 1u) & 0xFu);
            };
            auto indexB = [](uint32_t x, uint32_t y) -> uint8_t
            {
                return static_cast<uint8_t>((x * 7u + y * 2u + 9u) & 0xFu);
            };

            auto buildPacked = [&](const auto &indexFn) -> std::vector<uint8_t>
            {
                std::vector<uint8_t> packed((kRrw * kRrh) / 2u, 0u);
                for (uint32_t y = 0; y < kRrh; ++y)
                {
                    for (uint32_t x = 0; x < kRrw; x += 2u)
                    {
                        const uint8_t lo = indexFn(x, y) & 0xFu;
                        const uint8_t hi = indexFn(x + 1u, y) & 0xFu;
                        packed[(y * kRrw + x) / 2u] = static_cast<uint8_t>(lo | (hi << 4));
                    }
                }
                return packed;
            };

            const std::vector<uint8_t> packedA = buildPacked(indexA);
            const std::vector<uint8_t> packedB = buildPacked(indexB);

            constexpr uint64_t kUploadHLBitblt =
                (static_cast<uint64_t>(kDbp) << 32) |
                (static_cast<uint64_t>(kDbw) << 48) |
                (static_cast<uint64_t>(GS_PSM_T4HL) << 56);
            constexpr uint64_t kUploadHHBitblt =
                (static_cast<uint64_t>(kDbp) << 32) |
                (static_cast<uint64_t>(kDbw) << 48) |
                (static_cast<uint64_t>(GS_PSM_T4HH) << 56);

            gs.writeRegister(GS_REG_BITBLTBUF, kUploadHLBitblt);
            gs.writeRegister(GS_REG_TRXPOS, 0ull);
            gs.writeRegister(GS_REG_TRXREG, kRect);
            gs.writeRegister(GS_REG_TRXDIR, 0ull);

            std::vector<uint8_t> packetA;
            appendU64(packetA, makeGifTag(static_cast<uint16_t>(packedA.size() / 16u), GIF_FMT_IMAGE, 0u, true));
            appendU64(packetA, 0ull);
            packetA.insert(packetA.end(), packedA.begin(), packedA.end());
            gs.processGIFPacket(packetA.data(), static_cast<uint32_t>(packetA.size()));

            gs.writeRegister(GS_REG_BITBLTBUF, kUploadHHBitblt);
            gs.writeRegister(GS_REG_TRXPOS, 0ull);
            gs.writeRegister(GS_REG_TRXREG, kRect);
            gs.writeRegister(GS_REG_TRXDIR, 0ull);

            std::vector<uint8_t> packetB;
            appendU64(packetB, makeGifTag(static_cast<uint16_t>(packedB.size() / 16u), GIF_FMT_IMAGE, 0u, true));
            appendU64(packetB, 0ull);
            packetB.insert(packetB.end(), packedB.begin(), packedB.end());
            gs.processGIFPacket(packetB.data(), static_cast<uint32_t>(packetB.size()));

            bool planesMatch = true;
            bool memReadersMatch = true;
            for (uint32_t y = 0; y < kRrh; ++y)
            {
                for (uint32_t x = 0; x < kRrw; ++x)
                {
                    const uint32_t off = GSPSMCT32::addrPSMCT32(kDbp, kDbw, x, y);
                    uint32_t word = 0u;
                    std::memcpy(&word, vram.data() + off, sizeof(word));

                    const uint8_t expectedA = indexA(x, y);
                    const uint8_t expectedB = indexB(x, y);
                    const uint8_t gotA = static_cast<uint8_t>((word >> 24) & 0xFu);
                    const uint8_t gotB = static_cast<uint8_t>((word >> 28) & 0xFu);
                    if (gotA != expectedA || gotB != expectedB)
                        planesMatch = false;

                    const uint32_t memA = GSMem::ReadP4HL(vram.data(), kDbp, kDbw, x, y);
                    const uint32_t memB = GSMem::ReadP4HH(vram.data(), kDbp, kDbw, x, y);
                    if (memA != expectedA || memB != expectedB)
                        memReadersMatch = false;
                }
            }
            t.IsTrue(planesMatch,
                     "T4HL and T4HH uploads to the same shared CT32 word must not clobber each other's nibble");
            t.IsTrue(memReadersMatch,
                     "GSMem::ReadP4HL/ReadP4HH should agree with the raw shared-word nibble extraction");

            // --- T8H coverage: full-byte upload, round-trip via GSMem::ReadP8H, and the
            // --- clobber interaction when a later T4HL nibble upload lands on the same word.

            constexpr uint32_t kDbpT8H = 128u;
            constexpr uint32_t kDbwT8H = 1u;

            // Full 0..255 range so both nibbles of the uploaded byte vary independently.
            auto byteT8H = [](uint32_t x, uint32_t y) -> uint8_t
            {
                return static_cast<uint8_t>((x * 11u + y * 13u + 7u) & 0xFFu);
            };

            std::vector<uint8_t> packedT8H(kRrw * kRrh, 0u);
            for (uint32_t y = 0; y < kRrh; ++y)
            {
                for (uint32_t x = 0; x < kRrw; ++x)
                {
                    packedT8H[y * kRrw + x] = byteT8H(x, y);
                }
            }

            constexpr uint64_t kUploadT8HBitblt =
                (static_cast<uint64_t>(kDbpT8H) << 32) |
                (static_cast<uint64_t>(kDbwT8H) << 48) |
                (static_cast<uint64_t>(GS_PSM_T8H) << 56);

            gs.writeRegister(GS_REG_BITBLTBUF, kUploadT8HBitblt);
            gs.writeRegister(GS_REG_TRXPOS, 0ull);
            gs.writeRegister(GS_REG_TRXREG, kRect);
            gs.writeRegister(GS_REG_TRXDIR, 0ull);

            std::vector<uint8_t> packetT8H;
            appendU64(packetT8H, makeGifTag(static_cast<uint16_t>(packedT8H.size() / 16u), GIF_FMT_IMAGE, 0u, true));
            appendU64(packetT8H, 0ull);
            packetT8H.insert(packetT8H.end(), packedT8H.begin(), packedT8H.end());
            gs.processGIFPacket(packetT8H.data(), static_cast<uint32_t>(packetT8H.size()));

            bool t8hByteMatches = true;
            bool t8hMemReaderMatches = true;
            for (uint32_t y = 0; y < kRrh; ++y)
            {
                for (uint32_t x = 0; x < kRrw; ++x)
                {
                    const uint32_t off = GSPSMCT32::addrPSMCT32(kDbpT8H, kDbwT8H, x, y);
                    uint32_t word = 0u;
                    std::memcpy(&word, vram.data() + off, sizeof(word));

                    const uint8_t expected = byteT8H(x, y);
                    const uint8_t got = static_cast<uint8_t>((word >> 24) & 0xFFu);
                    if (got != expected)
                        t8hByteMatches = false;

                    const uint32_t memByte = GSMem::ReadP8H(vram.data(), kDbpT8H, kDbwT8H, x, y);
                    if (memByte != expected)
                        t8hMemReaderMatches = false;
                }
            }
            t.IsTrue(t8hByteMatches,
                     "T8H upload must land the full byte in bits 24-31 of the shared CT32 word");
            t.IsTrue(t8hMemReaderMatches,
                     "GSMem::ReadP8H should agree with the raw shared-word byte extraction after a T8H upload");

            // Clobber interaction: upload a T8H byte plane, then upload a T4HL nibble plane to
            // the same shared word. WriteP4HL's nibble RMW should overwrite bits 24-27 with the
            // new nibble while preserving bits 28-31 (the T8H byte's high nibble).
            constexpr uint32_t kDbpMix = 192u;
            constexpr uint32_t kDbwMix = 1u;

            auto byteMix = [](uint32_t x, uint32_t y) -> uint8_t
            {
                return static_cast<uint8_t>((x * 7u + y * 5u + 3u) & 0xFFu);
            };
            auto nibbleN = [](uint32_t x, uint32_t y) -> uint8_t
            {
                return static_cast<uint8_t>((x * 3u + y + 1u) & 0xFu);
            };

            std::vector<uint8_t> packedMixT8H(kRrw * kRrh, 0u);
            for (uint32_t y = 0; y < kRrh; ++y)
            {
                for (uint32_t x = 0; x < kRrw; ++x)
                {
                    packedMixT8H[y * kRrw + x] = byteMix(x, y);
                }
            }

            constexpr uint64_t kUploadMixT8HBitblt =
                (static_cast<uint64_t>(kDbpMix) << 32) |
                (static_cast<uint64_t>(kDbwMix) << 48) |
                (static_cast<uint64_t>(GS_PSM_T8H) << 56);

            gs.writeRegister(GS_REG_BITBLTBUF, kUploadMixT8HBitblt);
            gs.writeRegister(GS_REG_TRXPOS, 0ull);
            gs.writeRegister(GS_REG_TRXREG, kRect);
            gs.writeRegister(GS_REG_TRXDIR, 0ull);

            std::vector<uint8_t> packetMixT8H;
            appendU64(packetMixT8H,
                      makeGifTag(static_cast<uint16_t>(packedMixT8H.size() / 16u), GIF_FMT_IMAGE, 0u, true));
            appendU64(packetMixT8H, 0ull);
            packetMixT8H.insert(packetMixT8H.end(), packedMixT8H.begin(), packedMixT8H.end());
            gs.processGIFPacket(packetMixT8H.data(), static_cast<uint32_t>(packetMixT8H.size()));

            std::vector<uint8_t> packedMixNibble((kRrw * kRrh) / 2u, 0u);
            for (uint32_t y = 0; y < kRrh; ++y)
            {
                for (uint32_t x = 0; x < kRrw; x += 2u)
                {
                    const uint8_t lo = nibbleN(x, y) & 0xFu;
                    const uint8_t hi = nibbleN(x + 1u, y) & 0xFu;
                    packedMixNibble[(y * kRrw + x) / 2u] = static_cast<uint8_t>(lo | (hi << 4));
                }
            }

            constexpr uint64_t kUploadMixHLBitblt =
                (static_cast<uint64_t>(kDbpMix) << 32) |
                (static_cast<uint64_t>(kDbwMix) << 48) |
                (static_cast<uint64_t>(GS_PSM_T4HL) << 56);

            gs.writeRegister(GS_REG_BITBLTBUF, kUploadMixHLBitblt);
            gs.writeRegister(GS_REG_TRXPOS, 0ull);
            gs.writeRegister(GS_REG_TRXREG, kRect);
            gs.writeRegister(GS_REG_TRXDIR, 0ull);

            std::vector<uint8_t> packetMixNibble;
            appendU64(packetMixNibble,
                      makeGifTag(static_cast<uint16_t>(packedMixNibble.size() / 16u), GIF_FMT_IMAGE, 0u, true));
            appendU64(packetMixNibble, 0ull);
            packetMixNibble.insert(packetMixNibble.end(), packedMixNibble.begin(), packedMixNibble.end());
            gs.processGIFPacket(packetMixNibble.data(), static_cast<uint32_t>(packetMixNibble.size()));

            bool mixClobberMatches = true;
            for (uint32_t y = 0; y < kRrh; ++y)
            {
                for (uint32_t x = 0; x < kRrw; ++x)
                {
                    const uint32_t off = GSPSMCT32::addrPSMCT32(kDbpMix, kDbwMix, x, y);
                    uint32_t word = 0u;
                    std::memcpy(&word, vram.data() + off, sizeof(word));

                    const uint8_t gotLow = static_cast<uint8_t>((word >> 24) & 0xFu);
                    const uint8_t gotHigh = static_cast<uint8_t>((word >> 28) & 0xFu);
                    const uint8_t expectedLow = nibbleN(x, y);
                    const uint8_t expectedHigh = static_cast<uint8_t>((byteMix(x, y) >> 4) & 0xFu);
                    if (gotLow != expectedLow || gotHigh != expectedHigh)
                        mixClobberMatches = false;
                }
            }
            t.IsTrue(mixClobberMatches,
                     "T4HL nibble upload over a T8H byte must overwrite bits 24-27 with the nibble and preserve "
                     "bits 28-31 from the T8H byte's high nibble");
        });

        tc.Run("GS T4HL/T4HH sampling reads only its own plane through independent CLUTs", [](TestCase &t)
        {
            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), nullptr);

            constexpr uint32_t kTexTbp = 64u;
            constexpr uint32_t kClutCbpA = 128u;
            constexpr uint32_t kClutCbpB = 192u;
            constexpr uint8_t kIndexA = 4u; // T4HL plane index at the sampled texel (0..7 -> identity swizzle)
            constexpr uint8_t kIndexB = 0u; // T4HH plane index at the sampled texel; must differ from kIndexA

            // Shared CT32 word at texel (0,0): T4HL nibble occupies bits 24-27, T4HH bits 28-31.
            const uint32_t sharedWordOff = GSPSMCT32::addrPSMCT32(kTexTbp, 1u, 0u, 0u);
            const uint32_t sharedWord =
                (static_cast<uint32_t>(kIndexB) << 28) | (static_cast<uint32_t>(kIndexA) << 24);
            std::memcpy(vram.data() + sharedWordOff, &sharedWord, sizeof(sharedWord));

            constexpr uint32_t kExpectedColorA = 0x800000FFu; // RGBA = (255,0,0,128)
            constexpr uint32_t kExpectedColorB = 0x8000FF00u; // RGBA = (0,255,0,128)
            constexpr uint32_t kDistractorColor = 0x800000AAu;

            // Place each plane's expected color at its own CLUT's entry for the sampled index.
            const uint32_t clutAOff = GSPSMCT32::addrPSMCT32(kClutCbpA, 1u, kIndexA, 0u);
            const uint32_t clutBOff = GSPSMCT32::addrPSMCT32(kClutCbpB, 1u, kIndexB, 0u);
            std::memcpy(vram.data() + clutAOff, &kExpectedColorA, sizeof(kExpectedColorA));
            std::memcpy(vram.data() + clutBOff, &kExpectedColorB, sizeof(kExpectedColorB));

            // Seed distractor entries at the *other* plane's index in each CLUT so that a
            // cross-plane nibble read (a bug reading the wrong plane, or the wrong CLUT) would
            // resolve to a non-matching color instead of accidentally matching by coincidence.
            const uint32_t clutADistractorOff = GSPSMCT32::addrPSMCT32(kClutCbpA, 1u, kIndexB, 0u);
            const uint32_t clutBDistractorOff = GSPSMCT32::addrPSMCT32(kClutCbpB, 1u, kIndexA, 0u);
            std::memcpy(vram.data() + clutADistractorOff, &kDistractorColor, sizeof(kDistractorColor));
            std::memcpy(vram.data() + clutBDistractorOff, &kDistractorColor, sizeof(kDistractorColor));

            constexpr uint64_t kFrameReg =
                (0ull << 0) |
                (1ull << 16) |
                (static_cast<uint64_t>(GS_PSM_CT32) << 24);
            constexpr uint64_t kZbuf = (1ull << 32);
            constexpr uint64_t kPrim =
                static_cast<uint64_t>(GS_PRIM_SPRITE) |
                (1ull << 4) |  // TME
                (1ull << 8);   // FST

            const uint64_t kTex0HL =
                (static_cast<uint64_t>(kTexTbp) << 0) |
                (1ull << 14) |
                (static_cast<uint64_t>(GS_PSM_T4HL) << 20) |
                (0ull << 26) |
                (0ull << 30) |
                (1ull << 34) |
                (1ull << 35) |
                (static_cast<uint64_t>(kClutCbpA) << 37) |
                (static_cast<uint64_t>(GS_PSM_CT32) << 51) |
                (1ull << 61);

            gs.writeRegister(GS_REG_FRAME_1, kFrameReg);
            gs.writeRegister(GS_REG_ZBUF_1, kZbuf);
            gs.writeRegister(GS_REG_SCISSOR_1, 0ull);
            gs.writeRegister(GS_REG_XYOFFSET_1, 0ull);
            gs.writeRegister(GS_REG_TEST_1, 0x30000ull);
            gs.writeRegister(GS_REG_ALPHA_1, 0ull);
            gs.writeRegister(GS_REG_TEX0_1, kTex0HL);
            gs.writeRegister(GS_REG_PRIM, kPrim);
            gs.writeRegister(GS_REG_RGBAQ, 0x80808080ull);
            gs.writeRegister(GS_REG_UV, 0ull);
            gs.writeRegister(GS_REG_XYZ2, 0ull);
            gs.writeRegister(GS_REG_UV, 0ull);
            gs.writeRegister(GS_REG_XYZ2, 16ull | (16ull << 16)); // 1 px: an empty sprite draws nothing (PCSX2)

            uint32_t pixelHL = 0u;
            std::memcpy(&pixelHL, vram.data(), sizeof(pixelHL));
            t.Equals(pixelHL, kExpectedColorA,
                     "T4HL sampling should resolve through its own CLUT plane, unaffected by the co-resident T4HH nibble");

            const uint64_t kTex0HH =
                (static_cast<uint64_t>(kTexTbp) << 0) |
                (1ull << 14) |
                (static_cast<uint64_t>(GS_PSM_T4HH) << 20) |
                (0ull << 26) |
                (0ull << 30) |
                (1ull << 34) |
                (1ull << 35) |
                (static_cast<uint64_t>(kClutCbpB) << 37) |
                (static_cast<uint64_t>(GS_PSM_CT32) << 51) |
                (1ull << 61);

            gs.writeRegister(GS_REG_TEX0_1, kTex0HH);
            gs.writeRegister(GS_REG_UV, 0ull);
            gs.writeRegister(GS_REG_XYZ2, 0ull);
            gs.writeRegister(GS_REG_UV, 0ull);
            gs.writeRegister(GS_REG_XYZ2, 16ull | (16ull << 16)); // 1 px: an empty sprite draws nothing (PCSX2)

            uint32_t pixelHH = 0u;
            std::memcpy(&pixelHH, vram.data(), sizeof(pixelHH));
            t.Equals(pixelHH, kExpectedColorB,
                     "T4HH sampling should resolve through its own CLUT plane, unaffected by the co-resident T4HL nibble");
        });

        tc.Run("GS T4HL upload deactivates the transfer at total_pixels and discards excess bytes", [](TestCase &t)
        {
            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), nullptr);

            constexpr uint32_t kDbw = 1u;
            constexpr uint32_t kRrw = 8u;
            constexpr uint32_t kRrh = 8u;
            constexpr uint64_t kRect = (static_cast<uint64_t>(kRrw) << 0) | (static_cast<uint64_t>(kRrh) << 32);

            auto buildPacked = [&](const auto &indexFn) -> std::vector<uint8_t>
            {
                std::vector<uint8_t> packed((kRrw * kRrh) / 2u, 0u);
                for (uint32_t y = 0; y < kRrh; ++y)
                {
                    for (uint32_t x = 0; x < kRrw; x += 2u)
                    {
                        const uint8_t lo = indexFn(x, y) & 0xFu;
                        const uint8_t hi = indexFn(x + 1u, y) & 0xFu;
                        packed[(y * kRrw + x) / 2u] = static_cast<uint8_t>(lo | (hi << 4));
                    }
                }
                return packed;
            };

            // --- First transfer: an ~8x oversized IMAGE payload (256 bytes / 16 qwords) for a
            // rect that only needs 32 bytes (64 texels). The first 32 bytes carry a known
            // pattern; the remaining 224 bytes are a 0xFF sentinel that must be discarded.
            constexpr uint32_t kDbp1 = 0u;
            constexpr uint64_t kUploadBitblt1 =
                (static_cast<uint64_t>(kDbp1) << 32) |
                (static_cast<uint64_t>(kDbw) << 48) |
                (static_cast<uint64_t>(GS_PSM_T4HL) << 56);

            auto indexPattern1 = [](uint32_t x, uint32_t y) -> uint8_t
            {
                return static_cast<uint8_t>((x + y * 3u + 2u) & 0xFu);
            };
            const std::vector<uint8_t> packed1 = buildPacked(indexPattern1);
            t.Equals(packed1.size(), static_cast<size_t>(32), "sanity: packed rect should be 32 bytes (64 texels)");

            gs.writeRegister(GS_REG_BITBLTBUF, kUploadBitblt1);
            gs.writeRegister(GS_REG_TRXPOS, 0ull);
            gs.writeRegister(GS_REG_TRXREG, kRect);
            gs.writeRegister(GS_REG_TRXDIR, 0ull);

            constexpr uint32_t kOversizedBytes = 256u; // 16 qwords, 8x the required 32 bytes
            std::vector<uint8_t> packet;
            appendU64(packet, makeGifTag(static_cast<uint16_t>(kOversizedBytes / 16u), GIF_FMT_IMAGE, 0u, true));
            appendU64(packet, 0ull);
            const size_t payloadOffset = packet.size();
            packet.resize(payloadOffset + kOversizedBytes, 0xFFu);
            std::memcpy(packet.data() + payloadOffset, packed1.data(), packed1.size());
            gs.processGIFPacket(packet.data(), static_cast<uint32_t>(packet.size()));

            const GSDebugSnapshot snap1 = gs.getDebugSnapshot();
            t.Equals(snap1.transferCopiedPixels, 64u, "T4HL transfer should stop after copying exactly rrw*rrh texels");
            t.Equals(snap1.trxdir, 3u, "T4HL transfer should deactivate (trxdir=3) once total_pixels is reached");

            bool pattern1Ok = true;
            for (uint32_t y = 0; y < kRrh; ++y)
            {
                for (uint32_t x = 0; x < kRrw; ++x)
                {
                    const uint32_t off = GSPSMCT32::addrPSMCT32(kDbp1, kDbw, x, y);
                    uint32_t word = 0u;
                    std::memcpy(&word, vram.data() + off, sizeof(word));
                    if (((word >> 24) & 0xFu) != indexPattern1(x, y))
                        pattern1Ok = false;
                }
            }
            t.IsTrue(pattern1Ok,
                     "the first 64 texels of the oversized T4HL transfer should match the known pattern; sentinel bytes must not leak in");

            // --- Second, correctly-sized transfer to a different DBP: proves the discarded
            // excess bytes from the first transfer were not mis-accounted into later state.
            constexpr uint32_t kDbp2 = 128u;
            constexpr uint64_t kUploadBitblt2 =
                (static_cast<uint64_t>(kDbp2) << 32) |
                (static_cast<uint64_t>(kDbw) << 48) |
                (static_cast<uint64_t>(GS_PSM_T4HL) << 56);

            auto indexPattern2 = [](uint32_t x, uint32_t y) -> uint8_t
            {
                return static_cast<uint8_t>((x * 5u + y + 3u) & 0xFu);
            };
            const std::vector<uint8_t> packed2 = buildPacked(indexPattern2);

            gs.writeRegister(GS_REG_BITBLTBUF, kUploadBitblt2);
            gs.writeRegister(GS_REG_TRXPOS, 0ull);
            gs.writeRegister(GS_REG_TRXREG, kRect);
            gs.writeRegister(GS_REG_TRXDIR, 0ull);

            std::vector<uint8_t> packet2;
            appendU64(packet2, makeGifTag(static_cast<uint16_t>(packed2.size() / 16u), GIF_FMT_IMAGE, 0u, true));
            appendU64(packet2, 0ull);
            packet2.insert(packet2.end(), packed2.begin(), packed2.end());
            gs.processGIFPacket(packet2.data(), static_cast<uint32_t>(packet2.size()));

            const GSDebugSnapshot snap2 = gs.getDebugSnapshot();
            t.Equals(snap2.transferCopiedPixels, 64u, "second, correctly-sized T4HL transfer should copy exactly rrw*rrh texels");
            t.Equals(snap2.trxdir, 3u, "second T4HL transfer should also deactivate cleanly");

            bool pattern2Ok = true;
            for (uint32_t y = 0; y < kRrh; ++y)
            {
                for (uint32_t x = 0; x < kRrw; ++x)
                {
                    const uint32_t off = GSPSMCT32::addrPSMCT32(kDbp2, kDbw, x, y);
                    uint32_t word = 0u;
                    std::memcpy(&word, vram.data() + off, sizeof(word));
                    if (((word >> 24) & 0xFu) != indexPattern2(x, y))
                        pattern2Ok = false;
                }
            }
            t.IsTrue(pattern2Ok,
                     "second T4HL transfer to a different DBP should be byte-correct, proving the discarded excess bytes from the first transfer did not leak into subsequent transfer state");
        });

        tc.Run("GS Z24 and Z16 depth saturates at the format maximum instead of wrapping (PCSX2 zclamp)", [](TestCase &t)
        {
            onEachGsBackend([&](GS &gs, const std::string &who, GSVulkanBackend *)
            {
                struct DepthCase { uint32_t zbufPsm; uint32_t z; uint32_t zmax; };
                const DepthCase cases[] = {{1u, 0x01000005u, 0x00FFFFFFu}, {2u, 0x00012345u, 0x0000FFFFu}};
                for (const DepthCase &c : cases)
                {
                    const uint32_t zpsm = 0x30u | c.zbufPsm;
                    const std::string fmt = who + (c.zbufPsm == 1u ? "Z24 " : "Z16 ");
                    gs.writeRegister(GS_REG_FRAME_1, 1ull << 16);                                    // FBP 0, FBW 1, CT32
                    gs.writeRegister(GS_REG_ZBUF_1, 1ull | (static_cast<uint64_t>(c.zbufPsm) << 24)); // ZBP page 1
                    gs.writeRegister(GS_REG_SCISSOR_1, gsScissor(0u, 15u, 0u, 15u));
                    gs.writeRegister(GS_REG_TEST_1, (1ull << 16) | (1ull << 17));                    // ZTE, ALWAYS
                    gs.writeRegister(GS_REG_PRIM, GS_PRIM_SPRITE);
                    gs.writeRegister(GS_REG_RGBAQ, 0x80102030ull);
                    gs.writeRegister(GS_REG_XYZ2, gsXyz(0u, 0u, c.z));
                    gs.writeRegister(GS_REG_XYZ2, gsXyz(8u << 4, 8u << 4, c.z));
                    t.Equals(gs.ReadVram(zpsm, 32u, 1u, 2u, 2u), c.zmax, fmt + "Z above the maximum stores the maximum");

                    // GREATER with Z one past the maximum: saturated, it equals the stored maximum and fails.
                    gs.writeRegister(GS_REG_TEST_1, (1ull << 16) | (3ull << 17));
                    gs.writeRegister(GS_REG_PRIM, GS_PRIM_TRIANGLE);
                    gs.writeRegister(GS_REG_RGBAQ, 0x80C0C0C0ull);
                    gs.writeRegister(GS_REG_XYZ2, gsXyz(0u, 0u, c.zmax + 1u));
                    gs.writeRegister(GS_REG_XYZ2, gsXyz(16u << 4, 0u, c.zmax + 1u));
                    gs.writeRegister(GS_REG_XYZ2, gsXyz(0u, 16u << 4, c.zmax + 1u));
                    t.Equals(gs.ReadVram(GS_PSM_CT32, 0u, 1u, 2u, 2u), 0x80102030u, fmt + "saturated Z fails GREATER against the maximum");
                    t.Equals(gs.ReadVram(zpsm, 32u, 1u, 2u, 2u), c.zmax, fmt + "a failed depth test leaves Z alone");
                }
            });
        });

        tc.Run("GS sprite edges round up like PCSX2 (fractional vertices and XYOFFSET, empty sprites draw nothing)", [](TestCase &t)
        {
            onEachGsBackend([&](GS &gs, const std::string &who, GSVulkanBackend *)
            {
                gs.writeRegister(GS_REG_FRAME_1, 1ull << 16);
                gs.writeRegister(GS_REG_ZBUF_1, 1ull | (1ull << 32)); // Z masked
                gs.writeRegister(GS_REG_SCISSOR_1, gsScissor(0u, 63u, 0u, 31u));
                gs.writeRegister(GS_REG_TEST_1, (1ull << 16) | (1ull << 17));
                gs.writeRegister(GS_REG_PRIM, GS_PRIM_SPRITE);
                gs.writeRegister(GS_REG_RGBAQ, 0x80FFFFFFull);
                auto sprite = [&](uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1) // 12.4
                {
                    gs.writeRegister(GS_REG_XYZ2, gsXyz(x0, y0, 0u));
                    gs.writeRegister(GS_REG_XYZ2, gsXyz(x1, y1, 0u));
                };
                auto lit = [&](uint32_t x, uint32_t y) { return gs.ReadVram(GS_PSM_CT32, 0u, 1u, x, y) != 0u; };

                // (0.5,0.5)-(4.5,2.5) covers pixels x 1..4, y 1..2.
                sprite(8u, 8u, 72u, 40u);
                t.IsTrue(!lit(0u, 0u) && !lit(0u, 1u) && !lit(1u, 0u), who + "pixels before ceil(start) stay empty");
                t.IsTrue(lit(1u, 1u) && lit(4u, 2u), who + "pixels ceil(start)..ceil(end)-1 are drawn");
                t.IsTrue(!lit(5u, 1u) && !lit(1u, 3u), who + "ceil(end) is exclusive");

                // XYOFFSET (100.5, 100.5) and vertices at 110.75 / 113.75: window 10.25..13.25 covers 11..13.
                gs.writeRegister(GS_REG_XYOFFSET_1, ((100ull << 4) | 8u) | (((100ull << 4) | 8u) << 32));
                sprite((110u << 4) | 12u, (110u << 4) | 12u, (113u << 4) | 12u, (111u << 4) | 12u);
                t.IsTrue(lit(11u, 11u) && lit(13u, 11u), who + "a fractional XYOFFSET is subtracted before rounding up");
                t.IsTrue(!lit(10u, 11u) && !lit(14u, 11u) && !lit(11u, 10u) && !lit(11u, 12u), who + "nothing outside 11..13 x 11");
                gs.writeRegister(GS_REG_XYOFFSET_1, 0ull);

                // Both edges round to the same pixel: empty, as in PCSX2 (it used to draw one column).
                sprite((20u << 4) | 4u, 16u, (20u << 4) | 12u, 80u);
                sprite(30u << 4, 16u, 30u << 4, 80u);
                t.IsTrue(!lit(20u, 2u) && !lit(21u, 2u) && !lit(30u, 2u), who + "sprites narrower than a pixel centre draw nothing");
            });
        });

        tc.Run("GS PSMCT24 and PSMZ24 uploads keep a pixel split across IMAGE packets and HWREG writes", [](TestCase &t)
        {
            onEachGsBackend([&](GS &gs, const std::string &who, GSVulkanBackend *)
            {
                uint8_t bytes[32];
                for (uint32_t i = 0u; i < 32u; ++i)
                    bytes[i] = static_cast<uint8_t>(0x10u + i * 7u);
                auto pixel = [&](uint32_t i)
                {
                    return static_cast<uint32_t>(bytes[i * 3u]) | (static_cast<uint32_t>(bytes[i * 3u + 1u]) << 8) |
                           (static_cast<uint32_t>(bytes[i * 3u + 2u]) << 16);
                };
                auto begin = [&](uint32_t dbp, uint32_t dpsm, uint32_t width)
                {
                    gs.writeRegister(GS_REG_BITBLTBUF, (static_cast<uint64_t>(dbp) << 32) | (1ull << 48) |
                                                           (static_cast<uint64_t>(dpsm) << 56));
                    gs.writeRegister(GS_REG_TRXPOS, 0ull);
                    gs.writeRegister(GS_REG_TRXREG, width | (1ull << 32));
                    gs.writeRegister(GS_REG_TRXDIR, 0ull);
                };

                // 10 CT24 pixels in two one-qword IMAGE packets: pixel 5 straddles them.
                begin(0u, GS_PSM_CT24, 10u);
                for (uint32_t q = 0u; q < 2u; ++q)
                {
                    std::vector<uint8_t> packet;
                    appendU64(packet, makeGifTag(1u, GIF_FMT_IMAGE, 0u, true));
                    appendU64(packet, 0ull);
                    packet.insert(packet.end(), bytes + q * 16u, bytes + q * 16u + 16u);
                    gs.processGIFPacket(packet.data(), static_cast<uint32_t>(packet.size()));
                }
                for (uint32_t i = 0u; i < 10u; ++i)
                    t.Equals(gs.ReadVram(GS_PSM_CT24, 0u, 1u, i, 0u), pixel(i), who + "IMAGE CT24 pixel " + std::to_string(i));

                // 5 Z24 pixels by HWREG, 8 bytes per write: pixels 2 and 5 straddle writes.
                begin(32u, GS_PSM_Z24, 5u);
                for (uint32_t w = 0u; w < 2u; ++w)
                {
                    uint64_t value = 0u;
                    std::memcpy(&value, bytes + w * 8u, sizeof(value));
                    gs.writeRegister(GS_REG_HWREG, value);
                }
                for (uint32_t i = 0u; i < 5u; ++i)
                    t.Equals(gs.ReadVram(GS_PSM_Z24, 32u, 1u, i, 0u), pixel(i), who + "HWREG Z24 pixel " + std::to_string(i));
            });
        });

        tc.Run("GS draws past x=1024 stay on the GPU (lines, sprites and triangles up to the 2047 scissor)", [](TestCase &t)
        {
            onEachGsBackend([&](GS &gs, const std::string &who, GSVulkanBackend *vk)
            {
                gs.writeRegister(GS_REG_FRAME_1, 32ull << 16); // FBW 32: 2048 px wide
                gs.writeRegister(GS_REG_ZBUF_1, 300ull | (1ull << 32));
                gs.writeRegister(GS_REG_SCISSOR_1, gsScissor(0u, 2047u, 0u, 63u));
                gs.writeRegister(GS_REG_TEST_1, (1ull << 16) | (1ull << 17));
                gs.writeRegister(GS_REG_RGBAQ, 0x80405060ull);
                const uint64_t syncsBefore = vk ? vk->CpuFallbackSyncsForTests() : 0u;
                // A GPU draw left pending, so a CPU fallback would have to read VRAM back (which the counter sees).
                gs.writeRegister(GS_REG_PRIM, GS_PRIM_SPRITE);
                gs.writeRegister(GS_REG_XYZ2, gsXyz(0u, 0u, 0u));
                gs.writeRegister(GS_REG_XYZ2, gsXyz(4u << 4, 4u << 4, 0u));
                gs.writeRegister(GS_REG_PRIM, GS_PRIM_LINE);
                gs.writeRegister(GS_REG_XYZ2, gsXyz(1000u << 4, 5u << 4, 0u));
                gs.writeRegister(GS_REG_XYZ2, gsXyz(1100u << 4, 5u << 4, 0u));
                gs.writeRegister(GS_REG_PRIM, GS_PRIM_SPRITE);
                gs.writeRegister(GS_REG_XYZ2, gsXyz(1010u << 4, 10u << 4, 0u));
                gs.writeRegister(GS_REG_XYZ2, gsXyz(1040u << 4, 13u << 4, 0u));
                gs.writeRegister(GS_REG_PRIM, GS_PRIM_TRIANGLE);
                gs.writeRegister(GS_REG_XYZ2, gsXyz(1000u << 4, 20u << 4, 0u));
                gs.writeRegister(GS_REG_XYZ2, gsXyz(2000u << 4, 20u << 4, 0u));
                gs.writeRegister(GS_REG_XYZ2, gsXyz(1000u << 4, 60u << 4, 0u));
                if (vk)
                    t.Equals(vk->CpuFallbackSyncsForTests(), syncsBefore, who + "no whole-VRAM readback for draws past 1024 px");
                const std::pair<uint32_t, uint32_t> drawn[] = {{1000u, 5u}, {1050u, 5u}, {1100u, 5u}, {1030u, 12u}, {1500u, 21u}};
                for (const auto &p : drawn)
                    t.Equals(gs.ReadVram(GS_PSM_CT32, 0u, 32u, p.first, p.second), 0x80405060u,
                             who + "pixel " + std::to_string(p.first) + "," + std::to_string(p.second) + " drawn");
                t.Equals(gs.ReadVram(GS_PSM_CT32, 0u, 32u, 1101u, 5u), 0u, who + "the line stops at its end");
            });
        });

        tc.Run("GS Z24 and Z16 read as textures expand alpha through TEXA like CT24 and CT16", [](TestCase &t)
        {
            onEachGsBackend([&](GS &gs, const std::string &who, GSVulkanBackend *)
            {
                struct TexCase { uint32_t psm; uint32_t texel; uint32_t alpha; const char *name; };
                // Z24: TA0. Z16 with bit 15 set: TA1.
                const TexCase cases[] = {{GS_PSM_Z24, 0x123456u, 0x40u, "Z24 "}, {GS_PSM_Z16, 0x8000u | 0x1234u, 0x70u, "Z16 "}};
                for (const TexCase &c : cases)
                {
                    for (uint32_t y = 0u; y < 8u; ++y)
                        for (uint32_t x = 0u; x < 8u; ++x)
                            gs.WriteVram(c.psm, 64u, 1u, x, y, c.texel);
                    gs.writeRegister(GS_REG_FRAME_1, 1ull << 16);
                    gs.writeRegister(GS_REG_ZBUF_1, 1ull | (1ull << 32));
                    gs.writeRegister(GS_REG_SCISSOR_1, gsScissor(0u, 15u, 0u, 15u));
                    gs.writeRegister(GS_REG_TEST_1, (1ull << 16) | (1ull << 17));
                    gs.writeRegister(GS_REG_TEXA, 0x40ull | (0x70ull << 32));
                    gs.writeRegister(GS_REG_TEXFLUSH, 0ull); // the Z24 case left block 64 in the texture cache
                    // TBP0 64, TBW 1, 8x8, TCC, DECAL.
                    gs.writeRegister(GS_REG_TEX0_1, 64ull | (1ull << 14) | (static_cast<uint64_t>(c.psm) << 20) |
                                                        (3ull << 26) | (3ull << 30) | (1ull << 34) | (1ull << 35));
                    gs.writeRegister(GS_REG_PRIM, GS_PRIM_SPRITE | (1u << 4) | (1u << 8)); // TME, FST
                    gs.writeRegister(GS_REG_UV, 0ull);
                    gs.writeRegister(GS_REG_XYZ2, gsXyz(0u, 0u, 0u));
                    gs.writeRegister(GS_REG_UV, (8ull << 4) | ((8ull << 4) << 16));
                    gs.writeRegister(GS_REG_XYZ2, gsXyz(8u << 4, 8u << 4, 0u));
                    t.Equals(gs.ReadVram(GS_PSM_CT32, 0u, 1u, 3u, 3u) >> 24, c.alpha, who + c.name + "alpha comes from TEXA");
                }
            });
        });

        tc.Run("GS nearest STQ sampling floors negative texture coordinates", [](TestCase &t)
        {
            onEachGsBackend([&](GS &gs, const std::string &who, GSVulkanBackend *)
            {
                for (uint32_t y = 0u; y < 8u; ++y)
                    for (uint32_t x = 0u; x < 8u; ++x)
                        gs.WriteVram(GS_PSM_CT32, 64u, 1u, x, y, x == 7u ? 0x80FF0000u : 0x800000FFu);
                gs.writeRegister(GS_REG_FRAME_1, 1ull << 16);
                gs.writeRegister(GS_REG_ZBUF_1, 1ull | (1ull << 32));
                gs.writeRegister(GS_REG_SCISSOR_1, gsScissor(0u, 15u, 0u, 15u));
                gs.writeRegister(GS_REG_TEST_1, (1ull << 16) | (1ull << 17));
                gs.writeRegister(GS_REG_TEX0_1, 64ull | (1ull << 14) | (static_cast<uint64_t>(GS_PSM_CT32) << 20) |
                                                    (3ull << 26) | (3ull << 30) | (1ull << 34) | (1ull << 35));
                gs.writeRegister(GS_REG_CLAMP_1, 0ull); // REPEAT
                gs.writeRegister(GS_REG_PRIM, GS_PRIM_TRIANGLE | (1u << 4)); // TME, STQ
                // s = -0.05 everywhere: u = -0.4 texels, which is texel -1 = 7 with REPEAT (toward zero gave 0).
                const float s = -0.05f, tt = 0.5f, q = 1.0f;
                uint32_t sBits = 0u, tBits = 0u, qBits = 0u;
                std::memcpy(&sBits, &s, 4);
                std::memcpy(&tBits, &tt, 4);
                std::memcpy(&qBits, &q, 4);
                gs.writeRegister(GS_REG_RGBAQ, 0x80808080ull | (static_cast<uint64_t>(qBits) << 32));
                gs.writeRegister(GS_REG_ST, sBits | (static_cast<uint64_t>(tBits) << 32));
                gs.writeRegister(GS_REG_XYZ2, gsXyz(0u, 0u, 0u));
                gs.writeRegister(GS_REG_XYZ2, gsXyz(16u << 4, 0u, 0u));
                gs.writeRegister(GS_REG_XYZ2, gsXyz(0u, 16u << 4, 0u));
                t.Equals(gs.ReadVram(GS_PSM_CT32, 0u, 1u, 2u, 2u), 0x80FF0000u, who + "u = -0.4 samples texel 7");
            });
        });

        tc.Run("GSVulkanBackend::hwShapesOverlap splits overlapping draws only", [](TestCase &t)
        {
            using S = GSVulkanBackend::HwShape;
            const S a{{0, 160, 0, 0}, {0, 0, 160, 0}, 3}, shareEdge{{160, 160, 0, 0}, {0, 160, 160, 0}, 3};
            const S cross{{80, 240, 80, 0}, {-80, 80, 80, 0}, 3}, far{{400, 500, 400, 0}, {0, 0, 100, 0}, 3};
            const S rect{{160, 320, 320, 160}, {0, 0, 160, 160}, 4}, rectIn{{16, 48, 48, 16}, {16, 16, 48, 48}, 4};
            t.Equals(GSVulkanBackend::hwShapesOverlap(a, shareEdge), false, "triangles sharing an edge");
            t.Equals(GSVulkanBackend::hwShapesOverlap(a, cross), true, "crossing triangles");
            t.Equals(GSVulkanBackend::hwShapesOverlap(a, far), false, "disjoint triangles");
            t.Equals(GSVulkanBackend::hwShapesOverlap(a, rect), false, "triangle touching a rect at a vertex");
            t.Equals(GSVulkanBackend::hwShapesOverlap(rectIn, a), true, "rect inside a triangle");
            t.Equals(GSVulkanBackend::hwShapesOverlap(shareEdge, rect), false, "triangle and rect sharing an edge");
        });

        tc.Run("GSVulkanBackend mode C matches mode B with AFAIL two-pass draws and more targets than its images", [](TestCase &t)
        {
            // Ficha gs-hibrido-c (revisão): 5 color targets and 3 Z buffers take turns (the raster keeps 4 and 2, so
            // images go back to the planes and are reused), and textured sprites fail an alpha test with KEEP,
            // FB_ONLY, ZB_ONLY and RGB_ONLY (two passes on the raster). The 1x VRAM must equal the CPU's; the 4x
            // color and Z planes stay within rule (c) of mode B's.
            auto hw = GSVulkanBackend::CreateIfAvailable();
            auto smp = GSVulkanBackend::CreateIfAvailable();
            if (!hw || !smp || !hw->HardwareRasterAvailable())
                return;
            std::vector<uint8_t> vCpu(PS2_GS_VRAM_SIZE, 0u), vHw(PS2_GS_VRAM_SIZE, 0u), vSmp(PS2_GS_VRAM_SIZE, 0u);
            GSCpuBackend cpu;
            cpu.Initialize(vCpu.data(), static_cast<uint32_t>(vCpu.size()));
            hw->Initialize(vHw.data(), static_cast<uint32_t>(vHw.size()));
            smp->Initialize(vSmp.data(), static_cast<uint32_t>(vSmp.size()));
            hw->SetRenderScale(4u, GSScaleMode::Hardware);
            smp->SetRenderScale(4u, GSScaleMode::Sample);
            auto all = [&](auto &&fn) {
                fn(static_cast<GSRasterBackend &>(cpu));
                fn(static_cast<GSRasterBackend &>(*hw));
                fn(static_cast<GSRasterBackend &>(*smp));
            };

            // A 16x16 CT32 texture whose alpha is 0x20 or 0x60 in 2x2 checks: a GEQUAL 0x40 test passes and fails.
            std::vector<uint8_t> tex(16u * 16u * 4u);
            for (uint32_t y = 0; y < 16u; ++y)
                for (uint32_t x = 0; x < 16u; ++x)
                {
                    uint8_t *px = &tex[(y * 16u + x) * 4u];
                    px[0] = uint8_t(x * 16u);
                    px[1] = uint8_t(y * 16u);
                    px[2] = uint8_t(255u - x * 8u);
                    px[3] = ((x ^ y) & 2u) ? 0x60u : 0x20u;
                }
            all([&](GSRasterBackend &b) {
                GSTransferCommand tr{};
                tr.direction = 0u;
                tr.bitbltbuf = {0u, 0u, 0u, 6400u, 1u, GS_PSM_CT32};
                tr.trxpos = {0u, 0u, 0u, 0u, 0u};
                tr.trxreg = {16u, 16u};
                b.BeginTransfer(tr);
                b.UploadImage(tex.data(), static_cast<uint32_t>(tex.size()));
            });

            const uint32_t kFbp[5] = {10u, 12u, 14u, 16u, 18u}, kZbp[3] = {100u, 102u, 104u};
            const GSTex0Reg texA{6400u, 1u, GS_PSM_CT32, 4u, 4u, 1u, 0u, 0u, 0u, 0u, 0u, 0u};
            for (int round = 0; round < 3; ++round)
                for (int k = 0; k < 5; ++k)
                {
                    GSPrimitiveBatch sp{};
                    sp.vertexCount = 2u;
                    sp.state.prim.type = GS_PRIM_SPRITE;
                    sp.state.context.frame = {kFbp[k], 1u, GS_PSM_CT32, 0u};
                    sp.state.context.zbuf = {kZbp[k % 3], GS_PSM_Z16S, false};
                    sp.state.context.scissor = {0u, 63u, 0u, 31u};
                    if (round == 0) // the target's first draw: a flat clear of color and Z
                    {
                        sp.state.context.test = (1ull << 16u) | (1ull << 17u); // ZTE, ZTST ALWAYS
                        const uint8_t r = uint8_t(k * 40), bl = uint8_t(200 - k * 30);
                        sp.vertices[0] = {0.0f, 0.0f, 1000.0, r, 80, bl, 0x80, 1.0f, 0.0f, 0.0f, 0, 0, 0};
                        sp.vertices[1] = {64.0f, 32.0f, 1000.0, r, 80, bl, 0x80, 1.0f, 0.0f, 0.0f, 0, 0, 0};
                        all([&](GSRasterBackend &b) { b.Submit(sp); });
                    }
                    const uint64_t afail = uint64_t((k + round) % 4); // KEEP, FB_ONLY, ZB_ONLY, RGB_ONLY
                    sp.state.prim.tme = true;
                    sp.state.prim.fst = true;
                    sp.state.textureWidth = 16u;
                    sp.state.textureHeight = 16u;
                    sp.state.context.tex0 = texA;
                    sp.state.context.clamp = 5ull;
                    // ATE, ATST GEQUAL, AREF 0x40, AFAIL, ZTE, ZTST GEQUAL
                    sp.state.context.test = 1ull | (5ull << 1u) | (0x40ull << 4u) | (afail << 12u) | (1ull << 16u) | (2ull << 17u);
                    const float x0 = 4.0f + float(round * 8), y0 = 2.0f + float(round * 4);
                    const double z = 2000.0 + round * 500.0 + k * 100.0;
                    sp.vertices[0] = {x0, y0, z, 128, 128, 128, 128, 1.0f, 0.0f, 0.0f, 0, 0, 0};
                    sp.vertices[1] = {x0 + 24.0f, y0 + 20.0f, z, 128, 128, 128, 128, 1.0f, 0.0f, 0.0f, 256, 256, 0};
                    all([&](GSRasterBackend &b) { b.Submit(sp); });
                }

            std::vector<uint8_t> snapCpu, snapHw;
            cpu.SnapshotVram(snapCpu);
            hw->SnapshotVram(snapHw);
            t.Equals(snapHw == snapCpu, true, "mode C must leave the 1x VRAM of the CPU backend");
            t.IsTrue(hw->RasterBatchesForTests() >= 15u, "the textured sprites must draw on the raster");
            auto ruleC = [&](uint32_t psm, uint32_t base, uint32_t w, uint32_t h, const std::string &what) {
                std::vector<uint32_t> b, c;
                t.IsTrue(smp->ReadScaledForTests(psm, base, 1u, w, h, b) && hw->ReadScaledForTests(psm, base, 1u, w, h, c) &&
                             b.size() == c.size() && !b.empty(),
                         what + ": the 4x planes must read back");
                size_t same = 0u;
                int worst = 0;
                for (size_t i = 0; i < b.size() && b.size() == c.size(); ++i)
                {
                    int m = 0;
                    for (int k = 0; k < 4; ++k)
                        m = std::max(m, std::abs(int((b[i] >> (8 * k)) & 255u) - int((c[i] >> (8 * k)) & 255u)));
                    same += m == 0;
                    worst = std::max(worst, m);
                }
                t.IsTrue(same * 10u >= b.size() * 9u, what + ": >= 90% of subsamples equal to mode B (" + std::to_string(same) +
                                                          " of " + std::to_string(b.size()) + ")");
                t.IsTrue(worst <= 4, what + ": within 4 levels of mode B (max " + std::to_string(worst) + ")");
            };
            for (int k = 0; k < 5; ++k)
                ruleC(GS_PSM_CT32, kFbp[k] * 32u, 64u, 32u, "color target " + std::to_string(k));
            for (int k = 0; k < 3; ++k)
                ruleC(GS_PSM_Z16S, kZbp[k] * 32u, 64u, 64u, "Z buffer " + std::to_string(k));
        });

        tc.Run("GSVulkanBackend hardware texture cache follows uploads, CLUT loads and render targets", [](TestCase &t)
        {
            // Ficha gs-hibrido-c passo 3: a texture kept in the atlas across batches must be decoded again after its
            // pages, its CLUT or its render target change.
            auto b = GSVulkanBackend::CreateIfAvailable();
            if (!b || !b->HardwareRasterAvailable())
                return;
            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            b->Initialize(vram.data(), static_cast<uint32_t>(vram.size()));
            b->SetRenderScale(4u, GSScaleMode::Hardware);

            auto upload = [&](uint32_t dbp, uint32_t dbw, uint32_t psm, uint32_t w, uint32_t h, const std::vector<uint8_t> &d) {
                GSTransferCommand tr{};
                tr.direction = 0u;
                tr.bitbltbuf = {0u, 0u, 0u, dbp, static_cast<uint8_t>(dbw), static_cast<uint8_t>(psm)};
                tr.trxpos = {0u, 0u, 0u, 0u, 0u};
                tr.trxreg = {static_cast<uint16_t>(w), static_cast<uint16_t>(h)};
                b->BeginTransfer(tr);
                b->UploadImage(d.data(), static_cast<uint32_t>(d.size()));
            };
            auto solid = [](uint32_t rgba, size_t n) {
                std::vector<uint8_t> d(n * 4u);
                for (size_t i = 0; i < n; ++i)
                    std::memcpy(&d[i * 4u], &rgba, 4u);
                return d;
            };
            // A 16x16 sprite at x on frame fbp (pages), textured with tex0 (tme) or flat rgba.
            auto sprite = [&](uint32_t fbp, uint32_t fbw, float x, bool tme, const GSTex0Reg &tex0, uint32_t rgba) {
                GSPrimitiveBatch sp{};
                sp.vertexCount = 2u;
                sp.state.prim.type = GS_PRIM_SPRITE;
                sp.state.prim.tme = tme;
                sp.state.prim.fst = true;
                sp.state.textureWidth = 16u;
                sp.state.textureHeight = 16u;
                sp.state.context.frame = {fbp, fbw, GS_PSM_CT32, 0u};
                sp.state.context.zbuf = {80u, GS_PSM_Z16S, true};
                sp.state.context.scissor = {0u, static_cast<uint16_t>(fbw * 64u - 1u), 0u, 31u};
                sp.state.context.test = (1ull << 17u); // ZTST ALWAYS
                sp.state.context.clamp = 5ull;
                sp.state.context.tex0 = tex0;
                const uint8_t r = uint8_t(rgba), g = uint8_t(rgba >> 8), bl = uint8_t(rgba >> 16), a = uint8_t(rgba >> 24);
                const uint8_t c = tme ? 128u : r, cg = tme ? 128u : g, cb = tme ? 128u : bl, ca = tme ? 128u : a;
                sp.vertices[0] = {x, 0.0f, 0.0, c, cg, cb, ca, 1.0f, 0.0f, 0.0f, 0, 0, 0};
                sp.vertices[1] = {x + 16.0f, 16.0f, 0.0, c, cg, cb, ca, 1.0f, 0.0f, 0.0f, 256, 256, 0};
                b->Submit(sp);
            };
            const GSTex0Reg none{};
            // CT24 over a CT32 upload: a CT32 sprite would read the upload from staging, which the cache never keeps.
            const GSTex0Reg texA{6400u, 1u, GS_PSM_CT24, 4u, 4u, 1u, 0u, 0u, 0u, 0u, 0u, 0u};
            const GSTex0Reg texR{800u, 1u, GS_PSM_CT32, 4u, 4u, 1u, 0u, 0u, 0u, 0u, 0u, 0u}; // frame fbp 25
            const GSTex0Reg texP{6720u, 2u, GS_PSM_T8, 4u, 4u, 1u, 0u, 7040u, GS_PSM_CT32, 0u, 0u, 1u};
            const uint32_t kA = 0x80332211u, kB = 0x80665544u, kC1 = 0x80998877u, kC2 = 0x80CCBBAAu, kD = 0x80102030u,
                           kE = 0x80405060u;
            auto other = [&] { sprite(40u, 1u, 0.0f, false, none, 0x80010101u); }; // another target: the batch closes

            upload(6400u, 1u, GS_PSM_CT32, 16u, 16u, solid(kA, 256u));
            sprite(0u, 2u, 0.0f, true, texA, 0u);
            other();
            const uint64_t hits0 = b->RasterTextureHitsForTests();
            sprite(0u, 2u, 16.0f, true, texA, 0u); // the same pages: the atlas copy
            t.IsTrue(b->RasterTextureHitsForTests() > hits0, "an unchanged texture is reused across batches");
            upload(6400u, 1u, GS_PSM_CT32, 16u, 16u, solid(kB, 256u));
            sprite(0u, 2u, 32.0f, true, texA, 0u);

            // T8, every index 0, through a CT32 CLUT at block 7040.
            upload(6720u, 2u, GS_PSM_T8, 16u, 16u, std::vector<uint8_t>(256u, 0u));
            upload(7040u, 1u, GS_PSM_CT32, 16u, 16u, solid(kC1, 256u));
            b->LoadClut(texP, {});
            sprite(0u, 2u, 48.0f, true, texP, 0u);
            other();
            b->LoadClut(texP, {}); // the same palette again
            const uint64_t hits1 = b->RasterTextureHitsForTests();
            sprite(0u, 2u, 64.0f, true, texP, 0u);
            t.IsTrue(b->RasterTextureHitsForTests() > hits1, "a reload of the same CLUT keeps the texture");
            upload(7040u, 1u, GS_PSM_CT32, 16u, 16u, solid(kC2, 256u));
            b->LoadClut(texP, {});
            sprite(0u, 2u, 80.0f, true, texP, 0u);

            // A render target read as a texture, drawn again, read again.
            sprite(25u, 1u, 0.0f, false, none, kD);
            sprite(0u, 2u, 96.0f, true, texR, 0u);
            sprite(25u, 1u, 0.0f, false, none, kE);
            sprite(0u, 2u, 112.0f, true, texR, 0u);

            std::vector<uint32_t> img;
            t.IsTrue(b->ReadScaledForTests(GS_PSM_CT32, 0u, 2u, 128u, 16u, img), "read the 4x planes");
            const std::pair<float, uint32_t> want[] = {{0.0f, kA & 0xFFFFFFu}, {16.0f, kA & 0xFFFFFFu}, {32.0f, kB & 0xFFFFFFu}, {48.0f, kC1},
                                                      {64.0f, kC1}, {80.0f, kC2}, {96.0f, kD}, {112.0f, kE}};
            for (const auto &[x, c] : want)
            {
                const size_t px = static_cast<size_t>(x) + 8u, py = 8u; // the sprite's middle, subsample (1, 2)
                const uint32_t got = img.size() == 128u * 16u * 16u ? img[(py * 4u + 2u) * 128u * 4u + px * 4u + 1u] : 0u;
                t.Equals(got, c, "sprite at x " + std::to_string(int(x)));
            }
        });

        tc.Run("GSVulkanBackend matches GSCpuBackend byte-for-byte on uploads, CLUT, sprites, triangles and present", [](TestCase &t)
        {
            std::string reason;
            auto vkBackend = GSVulkanBackend::CreateIfAvailable(&reason);
            if (!vkBackend)
            {
                // Clean skip only if running on a headless machine without a Vulkan compute GPU.
                return;
            }

            std::vector<uint8_t> cpuVram(PS2_GS_VRAM_SIZE, 0u);
            std::vector<uint8_t> vkVram(PS2_GS_VRAM_SIZE, 0u);
            GSCpuBackend cpuBackend;
            cpuBackend.Initialize(cpuVram.data(), static_cast<uint32_t>(cpuVram.size()));
            vkBackend->Initialize(vkVram.data(), static_cast<uint32_t>(vkVram.size()));

            // Etapa C2: the same stream at render scale 3 and 8 (mode A) and 2 and 4 (mode B) must leave the same 1x
            // VRAM, and its scaled present must reduce to the 1x present: every subsample in mode A, subsample 0 (the
            // 1x sample point, exact at S = 2, 4) in mode B.
            struct ScaledRun
            {
                std::unique_ptr<GSVulkanBackend> backend;
                std::vector<uint8_t> vram;
                uint32_t scale = 1u;
                bool sample = false;
            };
            std::vector<ScaledRun> scaled;
            for (auto [s, sample] : {std::pair{3u, false}, std::pair{8u, false}, std::pair{2u, true}, std::pair{4u, true}})
            {
                ScaledRun run{GSVulkanBackend::CreateIfAvailable(), std::vector<uint8_t>(PS2_GS_VRAM_SIZE, 0u), s, sample};
                if (!run.backend)
                    continue;
                run.backend->Initialize(run.vram.data(), static_cast<uint32_t>(run.vram.size()));
                run.backend->SetRenderScale(s, sample ? GSScaleMode::Sample : GSScaleMode::Replicate);
                t.Equals(run.backend->RenderScale(), s, "SetRenderScale must take effect");
                scaled.push_back(std::move(run));
            }
            // Ficha gs-hibrido-b: mode C (eligible batches on the GPU raster) at 4x beside mode B's 4x run, compared
            // to it by rule (c) below; only where the device has the raster.
            ScaledRun hwRun{GSVulkanBackend::CreateIfAvailable(), std::vector<uint8_t>(PS2_GS_VRAM_SIZE, 0u), 4u, true};
            if (hwRun.backend && hwRun.backend->HardwareRasterAvailable())
            {
                hwRun.backend->Initialize(hwRun.vram.data(), static_cast<uint32_t>(hwRun.vram.size()));
                hwRun.backend->SetRenderScale(4u, GSScaleMode::Hardware);
            }
            else
                hwRun.backend.reset();

            auto runOnBoth = [&](auto &&fn)
            {
                fn(cpuBackend);
                fn(*vkBackend);
                for (ScaledRun &run : scaled)
                    fn(*run.backend);
                if (hwRun.backend)
                    fn(*hwRun.backend);
            };

            // 1. Host->Local uploads across PSMCT32, PSMT8, PSMT4, PSMCT16 and PSMZ16S.
            std::vector<uint8_t> ct32Data(16u * 16u * 4u);
            for (uint32_t i = 0u; i < 16u * 16u; ++i)
            {
                ct32Data[i * 4u + 0u] = static_cast<uint8_t>((i * 7u + 13u) & 0xFFu);
                ct32Data[i * 4u + 1u] = static_cast<uint8_t>((i * 11u + 29u) & 0xFFu);
                ct32Data[i * 4u + 2u] = static_cast<uint8_t>((i * 17u + 53u) & 0xFFu);
                ct32Data[i * 4u + 3u] = (i % 5u == 0u) ? 0u : static_cast<uint8_t>((i * 3u + 40u) & 0x7Fu);
            }
            std::vector<uint8_t> t8Data(32u * 32u);
            for (uint32_t i = 0u; i < 32u * 32u; ++i)
                t8Data[i] = static_cast<uint8_t>((i * 13u + 5u) & 0xFFu);
            std::vector<uint8_t> clutData(256u * 4u);
            for (uint32_t i = 0u; i < 256u; ++i)
            {
                clutData[i * 4u + 0u] = static_cast<uint8_t>(i);
                clutData[i * 4u + 1u] = static_cast<uint8_t>(255u - i);
                clutData[i * 4u + 2u] = static_cast<uint8_t>((i * 3u) & 0xFFu);
                clutData[i * 4u + 3u] = static_cast<uint8_t>(0x40u + (i & 0x3Fu));
            }
            std::vector<uint8_t> t4Data(16u * 16u / 2u);
            for (uint32_t i = 0u; i < t4Data.size(); ++i)
                t4Data[i] = static_cast<uint8_t>(((i * 5u) & 0x0Fu) | (((i * 9u + 3u) & 0x0Fu) << 4u));

            runOnBoth([&](GSRasterBackend &b)
            {
                GSTransferCommand tr{};
                tr.direction = 0u;
                // Upload 16x16 PSMCT32 texture at block 6400 (page 200)
                tr.bitbltbuf = {0u, 0u, 0u, 6400u, 1u, GS_PSM_CT32};
                tr.trxpos = {0u, 0u, 0u, 0u, 0u};
                tr.trxreg = {16u, 16u};
                b.BeginTransfer(tr);
                b.UploadImage(ct32Data.data(), static_cast<uint32_t>(ct32Data.size()));

                // Upload 32x32 PSMT8 texture at block 6720 (page 210)
                tr.bitbltbuf = {0u, 0u, 0u, 6720u, 2u, GS_PSM_T8};
                tr.trxreg = {32u, 32u};
                b.BeginTransfer(tr);
                b.UploadImage(t8Data.data(), static_cast<uint32_t>(t8Data.size()));

                // Upload 16x16 PSMCT32 CLUT at block 7040 (page 220)
                tr.bitbltbuf = {0u, 0u, 0u, 7040u, 1u, GS_PSM_CT32};
                tr.trxreg = {16u, 16u};
                b.BeginTransfer(tr);
                b.UploadImage(clutData.data(), static_cast<uint32_t>(clutData.size()));

                // Upload 16x16 PSMT4 texture at block 7360 (page 230)
                tr.bitbltbuf = {0u, 0u, 0u, 7360u, 2u, GS_PSM_T4};
                tr.trxreg = {16u, 16u};
                b.BeginTransfer(tr);
                b.UploadImage(t4Data.data(), static_cast<uint32_t>(t4Data.size()));

                // Load CLUT
                GSTex0Reg tex0{};
                tex0.psm = GS_PSM_T8;
                tex0.cbp = 7040u;
                tex0.cpsm = GS_PSM_CT32;
                tex0.csm = 0u;
                tex0.csa = 0u;
                tex0.cld = 1u;
                b.LoadClut(tex0, {});
            });

            // 2. Clear framebuffer (fbp=10, fbw=10, CT32) and Z-buffer (zbp=80, Z16S) via sprites.
            runOnBoth([&](GSRasterBackend &b)
            {
                GSPrimitiveBatch clr{};
                clr.vertexCount = 2u;
                clr.state.prim.type = GS_PRIM_SPRITE;
                clr.state.context.frame = {10u, 10u, GS_PSM_CT32, 0u};
                clr.state.context.zbuf = {80u, GS_PSM_Z16S, false};
                clr.state.context.scissor = {0u, 639u, 0u, 223u};
                clr.state.context.test = (1ull << 17u); // ZTEST ALWAYS
                clr.vertices[0] = {0.0f, 0.0f, 100.0, 20, 30, 40, 0x80, 1.0f, 0.0f, 0.0f, 0, 0, 0};
                clr.vertices[1] = {640.0f, 224.0f, 100.0, 20, 30, 40, 0x80, 1.0f, 0.0f, 0.0f, 0, 0, 0};
                b.Submit(clr);

                // Non-overlapping + overlapping 16x8 PSMCT32 sprites (source-alpha & fixed-alpha, Z16S).
                for (int i = 0; i < 6; ++i)
                {
                    GSPrimitiveBatch sp{};
                    sp.vertexCount = 2u;
                    sp.state.prim.type = GS_PRIM_SPRITE;
                    sp.state.prim.tme = true;
                    sp.state.prim.abe = true;
                    sp.state.prim.fst = true;
                    sp.state.textureWidth = 16u;
                    sp.state.textureHeight = 16u;
                    sp.state.context.frame = {10u, 10u, GS_PSM_CT32, 0u};
                    sp.state.context.zbuf = {80u, GS_PSM_Z16S, false};
                    sp.state.context.scissor = {0u, 639u, 0u, 223u};
                    sp.state.context.test = 0x5000Dull;
                    sp.state.context.alpha = (i % 2 == 0) ? 0x44ull : 0x4600000068ull;
                    sp.state.context.clamp = 5ull;
                    sp.state.context.tex0 = {6400u, 1u, GS_PSM_CT32, 4u, 4u, 1u, 0u, 0u, 0u, 0u, 0u, 0u};
                    // Indices 4 and 5 intentionally overlap indices 0 and 1 to exercise wave barriers!
                    const float sx = (i < 4) ? static_cast<float>(i * 16) : static_cast<float>((i - 4) * 8 + 4);
                    const float sy = (i < 4) ? 16.0f : 18.0f;
                    sp.vertices[0] = {sx, sy, 0.0, 128, 128, 128, 128, 1.0f, 0.0f, 0.0f, 0, 0, 0};
                    sp.vertices[1] = {sx + 16.0f, sy + 8.0f, static_cast<double>(200 + i * 10), 128, 128, 128, 128, 1.0f, 0.0f, 0.0f, 256, 128, 0};
                    b.Submit(sp);
                }

                // 2b. Field blend option: nearest sprites that squeeze texture rows (PSMCT32 and PSMT8 + CLUT alpha).
                for (int i = 0; i < 2; ++i)
                {
                    GSPrimitiveBatch fb{};
                    fb.vertexCount = 2u;
                    fb.state.prim.type = GS_PRIM_SPRITE;
                    fb.state.prim.tme = true;
                    fb.state.prim.abe = true;
                    fb.state.prim.fst = true;
                    fb.state.spriteFieldBlend = true;
                    fb.state.textureWidth = (i == 0) ? 16u : 32u;
                    fb.state.textureHeight = (i == 0) ? 16u : 32u;
                    fb.state.context.frame = {10u, 10u, GS_PSM_CT32, 0u};
                    fb.state.context.zbuf = {80u, GS_PSM_Z16S, false};
                    fb.state.context.scissor = {0u, 639u, 0u, 223u};
                    fb.state.context.test = (1ull << 17u); // ZTEST ALWAYS
                    fb.state.context.alpha = 0x44ull;
                    fb.state.context.clamp = 5ull;
                    if (i == 0)
                        fb.state.context.tex0 = {6400u, 1u, GS_PSM_CT32, 4u, 4u, 1u, 0u, 0u, 0u, 0u, 0u, 0u};
                    else
                        fb.state.context.tex0 = {6720u, 2u, GS_PSM_T8, 5u, 5u, 1u, 0u, 7040u, GS_PSM_CT32, 0u, 0u, 0u};
                    const float sx = 200.0f + static_cast<float>(i * 24);
                    const uint16_t rows = (i == 0) ? 16u : 24u;
                    fb.vertices[0] = {sx, 60.0f, 0.0, 128, 128, 128, 128, 1.0f, 0.0f, 0.0f, 0, 0, 0};
                    fb.vertices[1] = {sx + 16.0f, 60.0f + ((i == 0) ? 9.0f : 13.0f), 300.0, 128, 128, 128, 128, 1.0f, 0.0f, 0.0f,
                                      256, static_cast<uint16_t>(rows * 16u), 0};
                    b.Submit(fb);
                }

                // 3. Textured bilinear Gouraud + flat triangles (PSMT8 + CLUT, Z16S, alpha blend, fba, fbmsk).
                GSPrimitiveBatch tri{};
                tri.vertexCount = 3u;
                tri.state.prim.type = GS_PRIM_TRISTRIP;
                tri.state.prim.iip = true;
                tri.state.prim.tme = true;
                tri.state.prim.abe = true;
                tri.state.linearFilter = true;
                tri.state.textureWidth = 32u;
                tri.state.textureHeight = 32u;
                tri.state.context.frame = {10u, 10u, GS_PSM_CT32, 0u};
                tri.state.context.zbuf = {80u, GS_PSM_Z16S, false};
                tri.state.context.scissor = {0u, 639u, 0u, 223u};
                tri.state.context.test = 0x5000Dull;
                tri.state.context.alpha = 0x44ull;
                tri.state.context.clamp = 5ull;
                tri.state.context.fba = 1ull;
                tri.state.context.tex0 = {6720u, 2u, GS_PSM_T8, 5u, 5u, 1u, 0u, 7040u, GS_PSM_CT32, 0u, 0u, 0u};
                tri.vertices[0] = {100.0f, 40.0f, 500.0, 140, 100, 90, 0x80, 1.0f, 0.1f, 0.1f, 0, 0, 0};
                tri.vertices[1] = {140.0f, 44.0f, 600.0, 90, 150, 110, 0x60, 1.0f, 0.9f, 0.2f, 0, 0, 0};
                tri.vertices[2] = {118.0f, 82.0f, 550.0, 110, 120, 160, 0x70, 1.0f, 0.5f, 0.9f, 0, 0, 0};
                b.Submit(tri);
                // 3b. Interleaved 2-chunk 16x8 PSMCT32 scratch upload -> sprite -> overwrite -> sprite
                //     (exercises deferred scratch staging bypass and WAR safety on the same tbp0).
                std::vector<uint8_t> scratchA(16u * 8u * 4u);
                std::vector<uint8_t> scratchB(16u * 8u * 4u);
                for (uint32_t i = 0u; i < 16u * 8u; ++i)
                {
                    scratchA[i * 4u + 0u] = static_cast<uint8_t>((i * 5u + 11u) & 0xFFu);
                    scratchA[i * 4u + 1u] = static_cast<uint8_t>((i * 3u + 70u) & 0xFFu);
                    scratchA[i * 4u + 2u] = static_cast<uint8_t>((i * 7u + 20u) & 0xFFu);
                    scratchA[i * 4u + 3u] = 0x80u;
                    scratchB[i * 4u + 0u] = static_cast<uint8_t>((i * 9u + 120u) & 0xFFu);
                    scratchB[i * 4u + 1u] = static_cast<uint8_t>((i * 11u + 15u) & 0xFFu);
                    scratchB[i * 4u + 2u] = static_cast<uint8_t>((i * 13u + 90u) & 0xFFu);
                    scratchB[i * 4u + 3u] = 0x60u;
                }
                GSTransferCommand scrTr{};
                scrTr.direction = 0u;
                scrTr.bitbltbuf = {0u, 0u, 0u, 6400u, 1u, GS_PSM_CT32};
                scrTr.trxpos = {0u, 0u, 0u, 0u, 0u};
                scrTr.trxreg = {16u, 8u};
                b.BeginTransfer(scrTr);
                b.UploadImage(scratchA.data(), static_cast<uint32_t>(scratchA.size() / 2u));
                b.UploadImage(scratchA.data() + scratchA.size() / 2u, static_cast<uint32_t>(scratchA.size() / 2u));
                b.TextureFlush();

                GSPrimitiveBatch scrSp{};
                scrSp.vertexCount = 2u;
                scrSp.state.prim.type = GS_PRIM_SPRITE;
                scrSp.state.prim.tme = true;
                scrSp.state.prim.abe = true;
                scrSp.state.prim.fst = true;
                scrSp.state.textureWidth = 16u;
                scrSp.state.textureHeight = 16u;
                scrSp.state.context.frame = {10u, 10u, GS_PSM_CT32, 0u};
                scrSp.state.context.zbuf = {80u, GS_PSM_Z16S, false};
                scrSp.state.context.scissor = {0u, 639u, 0u, 223u};
                scrSp.state.context.test = 0x5000Dull;
                scrSp.state.context.alpha = 0x44ull;
                scrSp.state.context.clamp = 5ull;
                scrSp.state.context.tex0 = {6400u, 1u, GS_PSM_CT32, 4u, 4u, 1u, 0u, 0u, 0u, 0u, 0u, 0u};
                scrSp.vertices[0] = {104.0f, 48.0f, 0.0, 128, 128, 128, 128, 1.0f, 0.0f, 0.0f, 0, 0, 0};
                scrSp.vertices[1] = {120.0f, 56.0f, 650.0, 128, 128, 128, 128, 1.0f, 0.0f, 0.0f, 256, 128, 0};
                b.Submit(scrSp);

                // Overwrite exact same tbp0 with scratchB and draw another overlapping sprite.
                b.BeginTransfer(scrTr);
                b.UploadImage(scratchB.data(), static_cast<uint32_t>(scratchB.size() / 2u));
                b.UploadImage(scratchB.data() + scratchB.size() / 2u, static_cast<uint32_t>(scratchB.size() / 2u));
                b.TextureFlush();
                scrSp.vertices[0].x = 112.0f;
                scrSp.vertices[1].x = 128.0f;
                scrSp.vertices[1].z = 700.0;
                b.Submit(scrSp);

                // Partial contiguous transfer interrupted by another BeginTransfer.
                GSTransferCommand partTr{};
                partTr.direction = 0u;
                partTr.bitbltbuf = {0u, 0u, 0u, 7680u, 1u, GS_PSM_CT32};
                partTr.trxpos = {0u, 0u, 0u, 0u, 0u};
                partTr.trxreg = {8u, 4u};
                b.BeginTransfer(partTr);
                b.UploadImage(scratchA.data(), 8u * 2u * 4u); // only half of the 8x4 transfer
                b.BeginTransfer(scrTr); // aborts partial transfer; first 16 pixels must still land
                b.UploadImage(scratchB.data(), static_cast<uint32_t>(scratchB.size()));

                // 3c. PSMCT16 render target alpha bit (a=0x90 sets bit 15, a=0x50 clears it, matching GSCpuBackend::WritePixel).
                GSPrimitiveBatch rt16{};
                rt16.vertexCount = 2u;
                rt16.state.prim.type = GS_PRIM_SPRITE;
                rt16.state.context.frame = {180u, 2u, GS_PSM_CT16, 0u};
                rt16.state.context.zbuf = {80u, GS_PSM_Z16S, true};
                rt16.state.context.scissor = {0u, 127u, 0u, 63u};
                rt16.state.context.test = (1ull << 17u);
                rt16.vertices[0] = {0.0f, 0.0f, 0.0, 200, 100, 50, 0x90, 1.0f, 0.0f, 0.0f, 0, 0, 0};
                rt16.vertices[1] = {8.0f, 8.0f, 0.0, 200, 100, 50, 0x90, 1.0f, 0.0f, 0.0f, 0, 0, 0};
                b.Submit(rt16);
                rt16.vertices[0] = {8.0f, 0.0f, 0.0, 200, 100, 50, 0x50, 1.0f, 0.0f, 0.0f, 0, 0, 0};
                rt16.vertices[1] = {16.0f, 8.0f, 0.0, 200, 100, 50, 0x50, 1.0f, 0.0f, 0.0f, 0, 0, 0};
                b.Submit(rt16);
            });

            const uint64_t syncsBeforeLines = vkBackend->CpuFallbackSyncsForTests();
            runOnBoth([&](GSRasterBackend &b)
            {
                // 3d. Lines and points (Vulkan draws them as runs of the CPU line walk): Gouraud diagonal, flat
                // horizontal and vertical, steep, reversed, blended, depth GEQUAL on Z16S, with an XY offset.
                GSPrimitiveBatch ln{};
                ln.vertexCount = 2u;
                ln.state.prim.type = GS_PRIM_LINE;
                ln.state.context.frame = {10u, 10u, GS_PSM_CT32, 0u};
                ln.state.context.zbuf = {80u, GS_PSM_Z16S, false};
                ln.state.context.scissor = {0u, 639u, 0u, 223u};
                ln.state.context.xyoffset = {32u << 4u, 8u << 4u};
                ln.state.context.test = (1ull << 16u) | (2ull << 17u);
                const struct { float x0, y0, x1, y1; double z0, z1; uint8_t c0, c1; bool iip, abe; } lines[] = {
                    {40.0f, 108.0f, 140.0f, 160.0f, 300.0, 900.0, 10, 250, true, false},
                    {40.0f, 170.0f, 200.0f, 170.0f, 500.0, 500.0, 90, 90, false, false},
                    {210.0f, 110.0f, 210.0f, 200.0f, 400.0, 1200.0, 200, 30, true, true},
                    {150.0f, 200.0f, 160.0f, 110.0f, 950.0, 100.0, 60, 180, true, true},
                    {300.0f, 115.0f, 230.0f, 190.0f, 700.0, 700.0, 120, 120, false, true},
                    {10.0f, 150.0f, 90.0f, 140.0f, 600.0, 650.0, 30, 220, true, false}, // starts left of the scissor
                };
                for (const auto &l : lines)
                {
                    ln.state.prim.iip = l.iip;
                    ln.state.prim.abe = l.abe;
                    ln.state.context.alpha = 0x44ull;
                    ln.vertices[0] = {l.x0, l.y0, l.z0, l.c0, static_cast<uint8_t>(255 - l.c0), 77, 0x40, 1.0f, 0.0f, 0.0f, 0, 0, 0};
                    ln.vertices[1] = {l.x1, l.y1, l.z1, l.c1, static_cast<uint8_t>(255 - l.c1), 99, 0x70, 1.0f, 0.0f, 0.0f, 0, 0, 0};
                    b.Submit(ln);
                }
                // Fogged Gouraud line.
                ln.state.prim.fge = true;
                ln.state.fogR = 200;
                ln.state.fogG = 10;
                ln.state.fogB = 90;
                ln.vertices[0] = {60.0f, 190.0f, 800.0, 50, 60, 70, 0x80, 1.0f, 0.0f, 0.0f, 0, 0, 10};
                ln.vertices[1] = {190.0f, 205.0f, 820.0, 150, 160, 170, 0x80, 1.0f, 0.0f, 0.0f, 0, 0, 240};
                b.Submit(ln);
                ln.state.prim.fge = false;
                ln.state.prim.type = GS_PRIM_POINT;
                ln.vertexCount = 1u;
                for (int i = 0; i < 4; ++i)
                {
                    ln.vertices[0] = {static_cast<float>(50 + i * 7), 112.0f, 1000.0, 255, 0, static_cast<uint8_t>(i * 60), 0x80, 1.0f, 0.0f, 0.0f, 0, 0, 0};
                    b.Submit(ln);
                }
            });
            t.Equals(vkBackend->CpuFallbackSyncsForTests(), syncsBeforeLines, "lines and points must not read VRAM back for the CPU");

            std::vector<uint8_t> snapCpu, snapVk;
            cpuBackend.SnapshotVram(snapCpu);
            vkBackend->SnapshotVram(snapVk);
            t.Equals(snapVk.size(), snapCpu.size(), "Vulkan VRAM snapshot size must match CPU");
            if (snapVk != snapCpu)
            {
                size_t diffs = 0u, firstOff = 0u;
                for (size_t i = 0u; i < std::min(snapVk.size(), snapCpu.size()); ++i)
                {
                    if (snapVk[i] != snapCpu[i])
                    {
                        if (diffs == 0u) firstOff = i;
                        ++diffs;
                    }
                }
                std::cerr << "[vk-test] vram diffs=" << diffs << " firstOff=0x" << std::hex << firstOff
                          << " page=" << std::dec << (firstOff / 8192u)
                          << " cpu=" << int(snapCpu[firstOff]) << " vk=" << int(snapVk[firstOff]) << "\n";
            }
            t.Equals(snapVk == snapCpu, true, "Vulkan 4 MiB VRAM must match CPU byte-for-byte");

            // 4. Non-intrusive Present parity: queue a draw into an unrelated buffer (fbp=140)
            //    while presenting fbp=10, then verify both fbp=10 Present and final fbp=140 VRAM match.
            runOnBoth([&](GSRasterBackend &b)
            {
                GSPrimitiveBatch backDraw{};
                backDraw.vertexCount = 2u;
                backDraw.state.prim.type = GS_PRIM_SPRITE;
                backDraw.state.context.frame = {140u, 10u, GS_PSM_CT32, 0u};
                backDraw.state.context.zbuf = {80u, GS_PSM_Z16S, true};
                backDraw.state.context.scissor = {0u, 639u, 0u, 223u};
                backDraw.state.context.test = (1ull << 17u);
                backDraw.vertices[0] = {0.0f, 0.0f, 0.0, 99, 88, 77, 0x80, 1.0f, 0.0f, 0.0f, 0, 0, 0};
                backDraw.vertices[1] = {32.0f, 16.0f, 0.0, 99, 88, 77, 0x80, 1.0f, 0.0f, 0.0f, 0, 0, 0};
                b.Submit(backDraw);
            });

            GSPresentationRequest req{};
            req.pmode = 0x1ull;
            req.dispfb1 = 10ull | (10ull << 9u) | (static_cast<uint64_t>(GS_PSM_CT32) << 15u);
            req.display1 = (3ull << 23u) | ((640ull * 4ull - 1ull) << 32u) | (223ull << 44u);
            req.smode2 = 0x1ull; // interlaced field mode
            req.vsyncTick = 1ull;
            const PresentationFrame cpuFrame = cpuBackend.Present(req);
            const PresentationFrame vkFrame = vkBackend->Present(req);
            t.Equals(vkFrame.width, cpuFrame.width, "Vulkan present width must match CPU");
            t.Equals(vkFrame.height, cpuFrame.height, "Vulkan present height must match CPU");
            t.Equals(vkFrame.pixels == cpuFrame.pixels, true, "Vulkan 640x512 RGBA present output must match CPU byte-for-byte");

            // A scaled frame is (w*S)x(h*S); every subsample of mode A, and subsample 0 of mode B, equals its 1x pixel.
            auto reducesTo1x = [](const std::vector<uint8_t> &big, uint32_t bigW, uint32_t s, const PresentationFrame &one,
                                  bool sample = false)
            {
                if (big.size() != one.pixels.size() * s * s)
                    return false;
                for (uint32_t y = 0u; y < one.height * s; y += sample ? s : 1u)
                    for (uint32_t x = 0u; x < one.width * s; x += sample ? s : 1u)
                        if (std::memcmp(big.data() + (size_t(y) * bigW + x) * 4u,
                                        one.pixels.data() + (size_t(y / s) * one.width + x / s) * 4u, 4u) != 0)
                            return false;
                return true;
            };
            // Mode B samples edges for real: some SxS block must hold more than one color.
            auto hasSubpixelDetail = [](const PresentationFrame &big, uint32_t s)
            {
                for (size_t i = 0u; i < big.pixels.size() / 4u; ++i)
                {
                    const size_t x = i % big.width, y = i / big.width;
                    if (std::memcmp(big.pixels.data() + i * 4u,
                                    big.pixels.data() + ((y - y % s) * big.width + (x - x % s)) * 4u, 4u) != 0)
                        return true;
                }
                return false;
            };
            for (ScaledRun &run : scaled)
            {
                std::vector<uint8_t> snapScaled;
                run.backend->SnapshotVram(snapScaled);
                cpuBackend.SnapshotVram(snapCpu);
                t.Equals(snapScaled == snapCpu, true, "scaled run must leave the 1x VRAM unchanged (" + std::to_string(run.scale) + "x)");
                t.IsTrue(run.backend->ScaledPagesForTests() > 0u, "scaled run must expand the pages it draws to");
                const PresentationFrame big = run.backend->Present(req);
                t.Equals(big.width, cpuFrame.width * run.scale, "scaled present width");
                t.Equals(big.height, cpuFrame.height * run.scale, "scaled present height");
                t.IsTrue(reducesTo1x(big.pixels, big.width, run.scale, cpuFrame, run.sample),
                         "scaled present must reduce to the 1x present (" + std::to_string(run.scale) + "x)");
                if (run.sample)
                {
                    t.IsTrue(hasSubpixelDetail(big, run.scale),
                             "mode B present must show sub-pixel detail (" + std::to_string(run.scale) + "x)");
                    // Both CRTs on with one at fbp 0: the CPU fallback composes the field, and must read the planes.
                    GSPresentationRequest staged = req;
                    staged.pmode = 0x3ull;
                    staged.dispfb2 = 0ull | (10ull << 9u) | (static_cast<uint64_t>(GS_PSM_CT32) << 15u);
                    staged.display2 = req.display1;
                    t.IsTrue(hasSubpixelDetail(run.backend->Present(staged), run.scale),
                             "the mode B CPU fallback present must read the planes (" + std::to_string(run.scale) + "x)");
                }
                t.Equals(run.backend->ScaledPlaneMismatchesForTests(), 0u,
                         "every scaled plane (color, Z, off screen) must equal its 1x page (" + std::to_string(run.scale) + "x)");
            }
            if (hwRun.backend)
            {
                // Mode C: the same 1x VRAM (its 1x pass is mode B's), and the framebuffer's subsamples within rule (c)
                // of mode B's: >= 90% identical, at most 4 levels in any channel, alpha included.
                std::vector<uint8_t> snapHw;
                hwRun.backend->SnapshotVram(snapHw);
                cpuBackend.SnapshotVram(snapCpu);
                t.Equals(snapHw == snapCpu, true, "mode C must leave the 1x VRAM unchanged");
                t.IsTrue(hwRun.backend->RasterBatchesForTests() > 0u, "mode C must draw some batches on the raster");
                const auto b4 = std::find_if(scaled.begin(), scaled.end(), [](const ScaledRun &r) { return r.scale == 4u && r.sample; });
                std::vector<uint32_t> imgB, imgC;
                t.IsTrue(b4 != scaled.end() && b4->backend->ReadScaledForTests(GS_PSM_CT32, 320u, 10u, 640u, 224u, imgB) &&
                             hwRun.backend->ReadScaledForTests(GS_PSM_CT32, 320u, 10u, 640u, 224u, imgC) && imgB.size() == imgC.size(),
                         "mode B and C 4x framebuffers must read back");
                size_t same = 0u;
                int worst = 0;
                for (size_t i = 0u; i < imgB.size() && imgB.size() == imgC.size(); ++i)
                {
                    int m = 0;
                    for (int k = 0; k < 4; ++k)
                        m = std::max(m, std::abs(int((imgB[i] >> (8 * k)) & 255u) - int((imgC[i] >> (8 * k)) & 255u)));
                    same += m == 0;
                    worst = std::max(worst, m);
                }
                t.IsTrue(!imgB.empty() && same * 10u >= imgB.size() * 9u, "mode C must match mode B on >= 90% of subsamples (" +
                                                                           std::to_string(same) + " of " + std::to_string(imgB.size()) + ")");
                t.IsTrue(worst <= 4, "mode C must stay within 4 levels of mode B (max " + std::to_string(worst) + ")");
            }

            cpuBackend.SnapshotVram(snapCpu);
            vkBackend->SnapshotVram(snapVk);
            t.Equals(snapVk == snapCpu, true, "Pending unrelated buffer draw must survive non-intrusive Present");

            // The host draws PresentGpu's buffer without readback: it must hold the CPU field, both on the GPU
            // path and when the backend stages a CPU-composed field (both CRTs on with one at fbp 0 go to the CPU).
            auto gpuMatchesCpu = [&](const GSPresentationRequest &r)
            {
                const PresentationFrame cpu = cpuBackend.Present(r);
                GSGpuFrame gpu{};
                if (!vkBackend->PresentGpu(r, gpu) || !cpu || !gpu || gpu.width != cpu.width || gpu.height != cpu.height)
                    return false;
                for (uint32_t y = 0u; y < gpu.height; ++y)
                    if (std::memcmp(gpu.mapped + size_t(y) * gpu.rowPixels * 4u, cpu.pixels.data() + size_t(y) * cpu.width * 4u,
                                    size_t(cpu.width) * 4u) != 0)
                        return false;
                return true;
            };
            t.IsTrue(gpuMatchesCpu(req), "PresentGpu output must match the CPU present row by row");
            GSPresentationRequest stagedReq = req;
            stagedReq.pmode = 0x3ull;
            stagedReq.dispfb2 = 0ull | (10ull << 9u) | (static_cast<uint64_t>(GS_PSM_CT32) << 15u);
            stagedReq.display2 = req.display1;
            t.IsTrue(gpuMatchesCpu(stagedReq), "PresentGpu must stage the CPU fallback field row by row");

            // An upload over the displayed framebuffer page (which has a plane by now) must leave it stale and re-expand it.
            runOnBoth([&](GSRasterBackend &b)
            {
                GSTransferCommand tr{};
                tr.direction = 0u;
                tr.bitbltbuf = {0u, 0u, 0u, 10u * 32u, 10u, GS_PSM_CT32};
                tr.trxpos = {0u, 0u, 8u, 8u, 0u};
                tr.trxreg = {16u, 16u};
                b.BeginTransfer(tr);
                b.UploadImage(ct32Data.data(), static_cast<uint32_t>(ct32Data.size()));
            });
            {
                const PresentationFrame one = cpuBackend.Present(req);
                for (ScaledRun &run : scaled)
                {
                    const PresentationFrame big = run.backend->Present(req);
                    t.IsTrue(reducesTo1x(big.pixels, big.width, run.scale, one, run.sample), "scaled present must follow an upload over its page");
                    t.Equals(run.backend->ScaledPlaneMismatchesForTests(), 0u, "scaled planes must follow an upload over their page");
                }
            }

            // Scaled planes stay consistent after a CPU-side write (WriteVram -> whole-VRAM copy -> all stale) and
            // after going back to 1x.
            for (ScaledRun &run : scaled)
            {
                // The CPU-composed field (one circuit at fbp 0) keeps the S x size too, on both present paths.
                const PresentationFrame stagedOne = cpuBackend.Present(stagedReq);
                const PresentationFrame stagedBig = run.backend->Present(stagedReq);
                t.IsTrue(stagedBig.width == stagedOne.width * run.scale && stagedBig.height == stagedOne.height * run.scale &&
                             reducesTo1x(stagedBig.pixels, stagedBig.width, run.scale, stagedOne, run.sample),
                         "the CPU fallback present must come out scaled (" + std::to_string(run.scale) + "x)");
                GSGpuFrame stagedGpu{};
                t.IsTrue(run.backend->PresentGpu(stagedReq, stagedGpu) && stagedGpu.width == stagedBig.width &&
                             stagedGpu.height == stagedBig.height && stagedGpu.rowPixels == stagedBig.width && stagedGpu.mapped &&
                             std::memcmp(stagedGpu.mapped, stagedBig.pixels.data(), stagedBig.pixels.size()) == 0,
                         "PresentGpu must stage the scaled CPU fallback field");

                // Live switch between frames (menu or config): the other mode one scale up, a draw with fractional
                // edges on the shown buffer, then back. Planes, VRAM and present must stay consistent each time.
                const uint32_t s2 = run.scale == 8u ? 5u : run.scale + 1u;
                for (auto [ls, lsample] : {std::pair{s2, !run.sample}, std::pair{run.scale, run.sample}})
                {
                    run.backend->SetRenderScale(ls, lsample ? GSScaleMode::Sample : GSScaleMode::Replicate);
                    t.Equals(run.backend->RenderScale(), ls, "live SetRenderScale must apply");
                    // A color per leg: a partial edge over an earlier rectangle of the same color shows no detail.
                    const uint8_t lr = static_cast<uint8_t>(20u + ls * 25u), lg = static_cast<uint8_t>(run.scale * 20u);
                    runOnBoth([&](GSRasterBackend &b)
                    {
                        GSPrimitiveBatch live{};
                        live.vertexCount = 2u;
                        live.state.prim.type = GS_PRIM_SPRITE;
                        live.state.context.frame = {10u, 10u, GS_PSM_CT32, 0u};
                        live.state.context.zbuf = {80u, GS_PSM_Z16S, true};
                        live.state.context.scissor = {0u, 639u, 0u, 223u};
                        live.state.context.test = (1ull << 17u);
                        live.vertices[0] = {40.5f + ls, 30.25f, 0.0, lr, lg, 220, 0x80, 1.0f, 0.0f, 0.0f, 0, 0, 0};
                        live.vertices[1] = {70.75f + ls, 50.5f, 0.0, lr, lg, 220, 0x80, 1.0f, 0.0f, 0.0f, 0, 0, 0};
                        b.Submit(live);
                    });
                    std::vector<uint8_t> snapLive;
                    run.backend->SnapshotVram(snapLive);
                    cpuBackend.SnapshotVram(snapCpu);
                    t.Equals(snapLive == snapCpu, true, "live switch must leave the 1x VRAM unchanged");
                    const PresentationFrame liveOne = cpuBackend.Present(req);
                    const PresentationFrame liveBig = run.backend->Present(req);
                    t.IsTrue(reducesTo1x(liveBig.pixels, liveBig.width, ls, liveOne, lsample),
                             "present after a live switch must reduce to 1x (" + std::to_string(ls) + "x)");
                    if (lsample)
                        t.IsTrue(hasSubpixelDetail(liveBig, ls), "mode B after a live switch must show sub-pixel detail (" + std::to_string(run.scale) + "x to " + std::to_string(ls) + "x)");
                    t.Equals(run.backend->ScaledPlaneMismatchesForTests(), 0u, "planes must hold after a live switch");
                }

                runOnBoth([&](GSRasterBackend &b) { b.WriteVram(GS_PSM_CT32, 10u * 32u, 10u, 5u, 5u, 0xFF00FF00u); });
                const PresentationFrame one = cpuBackend.Present(req);
                const PresentationFrame big = run.backend->Present(req);
                t.IsTrue(reducesTo1x(big.pixels, big.width, run.scale, one, run.sample), "scaled present must follow a CPU VRAM write");
                run.backend->SetRenderScale(1u, GSScaleMode::Replicate);
                t.Equals(run.backend->RenderScale(), 1u, "SetRenderScale(1) must return to 1x");
                t.Equals(run.backend->ScaledPagesForTests(), 0u, "1x must hold no scaled planes");
                t.Equals(run.backend->Present(req).pixels == one.pixels, true, "1x present after scaling must match CPU");
            }
        });

        tc.Run("GSVulkanBackend double-buffered slots keep order across async flushes, presents and overflow", [](TestCase &t)
        {
            auto vkBackend = GSVulkanBackend::CreateIfAvailable();
            if (!vkBackend)
                return; // headless machine without a Vulkan compute GPU

            std::vector<uint8_t> cpuVram(PS2_GS_VRAM_SIZE, 0u);
            std::vector<uint8_t> vkVram(PS2_GS_VRAM_SIZE, 0u);
            GSCpuBackend cpuBackend;
            cpuBackend.Initialize(cpuVram.data(), static_cast<uint32_t>(cpuVram.size()));
            vkBackend->Initialize(vkVram.data(), static_cast<uint32_t>(vkVram.size()));

            auto blendSprite = [](float x, float y, float w, float h, uint8_t r, uint8_t g, uint8_t b)
            {
                GSPrimitiveBatch sp{};
                sp.vertexCount = 2u;
                sp.state.prim.type = GS_PRIM_SPRITE;
                sp.state.prim.abe = true;
                sp.state.context.frame = {10u, 10u, GS_PSM_CT32, 0u};
                sp.state.context.zbuf = {80u, GS_PSM_Z16S, true};
                sp.state.context.scissor = {0u, 639u, 0u, 223u};
                sp.state.context.test = (1ull << 17u);
                sp.state.context.alpha = 0x44ull; // (Cs - Cd) * As + Cd: result depends on draw order
                sp.vertices[0] = {x, y, 0.0, r, g, b, 0x40, 1.0f, 0.0f, 0.0f, 0, 0, 0};
                sp.vertices[1] = {x + w, y + h, 0.0, r, g, b, 0x40, 1.0f, 0.0f, 0.0f, 0, 0, 0};
                return sp;
            };

            GSPresentationRequest req{};
            req.pmode = 0x1ull;
            req.dispfb1 = 10ull | (10ull << 9u) | (static_cast<uint64_t>(GS_PSM_CT32) << 15u);
            req.display1 = (3ull << 23u) | ((640ull * 4ull - 1ull) << 32u) | (223ull << 44u);
            req.smode2 = 0x1ull;

            // A present taken while the previous slot may still be in flight must equal the CPU present.
            auto presentMatchesCpu = [&](uint64_t tick)
            {
                req.vsyncTick = tick;
                const PresentationFrame vk = vkBackend->Present(req);
                return vk.width != 0u && vk.pixels == cpuBackend.Present(req).pixels;
            };

            std::vector<uint8_t> tex(16u * 16u * 4u);
            bool presentsMatch = true;
            // Each Flush() submits one slot and records the next into the other; every step blends over the
            // pixels written by the previous submission, so a missing cross-slot dependency changes VRAM.
            for (uint32_t i = 0u; i < 9u; ++i)
            {
                for (uint32_t p = 0u; p < 16u * 16u; ++p)
                {
                    tex[p * 4u + 0u] = static_cast<uint8_t>(p * 3u + i * 29u);
                    tex[p * 4u + 1u] = static_cast<uint8_t>(p * 5u + i * 11u);
                    tex[p * 4u + 2u] = static_cast<uint8_t>(p * 7u + i * 17u);
                    tex[p * 4u + 3u] = 0x80u;
                }
                for (GSRasterBackend *b : {static_cast<GSRasterBackend *>(&cpuBackend), static_cast<GSRasterBackend *>(vkBackend.get())})
                {
                    GSTransferCommand tr{};
                    tr.direction = 0u;
                    tr.bitbltbuf = {0u, 0u, 0u, 6400u, 1u, GS_PSM_CT32};
                    tr.trxreg = {16u, 16u};
                    b->BeginTransfer(tr);
                    b->UploadImage(tex.data(), static_cast<uint32_t>(tex.size()));
                    b->TextureFlush(); // GS semantics: the CPU backend keeps its texture page cache until TEXFLUSH

                    GSPrimitiveBatch texSp = blendSprite(8.0f, 8.0f, 16.0f, 16.0f, 128, 128, 128);
                    texSp.state.prim.tme = true;
                    texSp.state.prim.fst = true;
                    texSp.state.textureWidth = 16u;
                    texSp.state.textureHeight = 16u;
                    texSp.state.context.clamp = 5ull;
                    texSp.state.context.tex0 = {6400u, 1u, GS_PSM_CT32, 4u, 4u, 1u, 0u, 0u, 0u, 0u, 0u, 0u};
                    texSp.vertices[0].a = texSp.vertices[1].a = 0x80u;
                    texSp.vertices[1].u = 256;
                    texSp.vertices[1].v = 256;
                    b->Submit(texSp);
                    b->Submit(blendSprite(0.0f, 0.0f, 64.0f, 32.0f,
                                          static_cast<uint8_t>(40u * i), static_cast<uint8_t>(255u - 25u * i), 90u));
                    b->Flush();
                }
                if (i % 2u == 1u)
                    presentsMatch = presentMatchesCpu(i) && presentsMatch;
            }
            t.Equals(presentsMatch, true, "Presents interleaved with async flushes must match the CPU present");

            auto vramMatchesCpu = [&]()
            {
                std::vector<uint8_t> snapCpu, snapVk;
                cpuBackend.SnapshotVram(snapCpu);
                vkBackend->SnapshotVram(snapVk);
                return snapVk == snapCpu;
            };
            t.Equals(vramMatchesCpu(), true, "VRAM after async flush/present slot swaps must match CPU");

            // More sprites than one slot holds (kMaxSprites = 32768): forces async overflow submits mid-batch.
            for (GSRasterBackend *b : {static_cast<GSRasterBackend *>(&cpuBackend), static_cast<GSRasterBackend *>(vkBackend.get())})
            {
                for (uint32_t i = 0u; i < 40000u; ++i)
                    b->Submit(blendSprite(static_cast<float>(i % 32u), static_cast<float>((i / 32u) % 16u), 2.0f, 2.0f,
                                          static_cast<uint8_t>(i), static_cast<uint8_t>(i >> 3u), static_cast<uint8_t>(i >> 6u)));
            }
            t.Equals(presentMatchesCpu(100u), true, "Present after slot overflow must match the CPU present");
            t.Equals(vramMatchesCpu(), true, "VRAM after many slot swaps and overflow must match CPU byte-for-byte");

            // Present runs on the UI thread and waits outside m_mutex while the EE thread keeps recording and flushing.
            std::atomic<bool> stop{false};
            std::atomic<uint32_t> presents{0u};
            std::thread ui([&]()
            {
                GSPresentationRequest uiReq = req;
                while (!stop.load())
                {
                    uiReq.vsyncTick = presents.fetch_add(1u);
                    vkBackend->Present(uiReq);
                }
            });
            while (presents.load() == 0u)
                std::this_thread::yield();
            for (uint32_t i = 0u; i < 200u; ++i)
            {
                cpuBackend.Submit(blendSprite(static_cast<float>(i % 48u), static_cast<float>(i % 24u), 16.0f, 8.0f,
                                              static_cast<uint8_t>(i * 7u), static_cast<uint8_t>(i * 3u), 200u));
                vkBackend->Submit(blendSprite(static_cast<float>(i % 48u), static_cast<float>(i % 24u), 16.0f, 8.0f,
                                              static_cast<uint8_t>(i * 7u), static_cast<uint8_t>(i * 3u), 200u));
                vkBackend->Flush();
            }
            stop.store(true);
            ui.join();
            t.Equals(vramMatchesCpu(), true, "VRAM after flushes racing a UI-thread Present must match CPU");
            t.Equals(presentMatchesCpu(300u), true, "Present after the race must match the CPU present");

            // The same race with a black display at fbp 0, read from DBY 1200 (pages 375-510, never drawn): every
            // Present takes the CPU fallback outside m_mutex while the EE thread records, and EE submissions wait for
            // its copy of VRAM.
            GSPresentationRequest blackReq = req;
            blackReq.dispfb1 = (10ull << 9u) | (static_cast<uint64_t>(GS_PSM_CT32) << 15u) | (1200ull << 43u);
            // The CPU present looks at the context frames when the display is black: point them at blank pages too.
            blackReq.contextFrames[0] = blackReq.contextFrames[1] = {400u, 1u, GS_PSM_CT32, 0u};
            const std::vector<uint8_t> blackRef = cpuBackend.Present(blackReq).pixels;
            const uint64_t fallbacksBefore = ps2x::prof::g_counters[ps2x::prof::CntFallbackTaken].load();
            // The fallback composes another frame (contextFrames) while a draw is still pending in the Vulkan
            // backend: the VRAM copy taken at the present must hold it.
            GSPresentationRequest ctxReq = blackReq;
            ctxReq.contextFrames[0] = {10u, 10u, GS_PSM_CT32, 0u};
            for (GSRasterBackend *b : {static_cast<GSRasterBackend *>(&cpuBackend), static_cast<GSRasterBackend *>(vkBackend.get())})
                b->Submit(blendSprite(4.0f, 2.0f, 20.0f, 6.0f, 200u, 40u, 90u));
            const PresentationFrame ctxVk = vkBackend->Present(ctxReq);
            t.IsTrue(ctxVk.width != 0u && ctxVk.pixels == cpuBackend.Present(ctxReq).pixels,
                     "the fallback Present must read the draws recorded before it");
            std::atomic<bool> stopBlack{false};
            std::atomic<uint32_t> blackPresents{0u};
            std::atomic<bool> blackOk{true};
            std::thread uiBlack([&]()
            {
                GSPresentationRequest r = blackReq;
                while (!stopBlack.load())
                {
                    r.vsyncTick = 0u;
                    blackPresents.fetch_add(1u);
                    if (vkBackend->Present(r).pixels != blackRef)
                        blackOk.store(false);
                }
            });
            while (blackPresents.load() == 0u)
                std::this_thread::yield();
            for (uint32_t i = 0u; i < 200u; ++i)
            {
                for (GSRasterBackend *b : {static_cast<GSRasterBackend *>(&cpuBackend), static_cast<GSRasterBackend *>(vkBackend.get())})
                    b->Submit(blendSprite(static_cast<float>(i % 40u), static_cast<float>(i % 20u), 24.0f, 12.0f,
                                          static_cast<uint8_t>(i * 5u), static_cast<uint8_t>(i * 9u), 120u));
                vkBackend->Flush();
            }
            stopBlack.store(true);
            uiBlack.join();
            t.IsTrue(!blackRef.empty(), "the black fbp 0 display composes a field on the CPU");
            t.IsTrue(blackOk.load(), "every fallback Present racing the EE thread must compose the black field");
            t.IsTrue(ps2x::prof::g_counters[ps2x::prof::CntFallbackTaken].load() > fallbacksBefore,
                     "the black display must take the CPU fallback");
            t.Equals(vramMatchesCpu(), true, "VRAM after flushes racing fallback Presents must match CPU");
            t.Equals(presentMatchesCpu(301u), true, "Present after the fallback race must match the CPU present");
        });

        tc.Run("GSVulkanBackend scaled GPU fallback (CRT1/CRT2), mode C fallbackToCpu, and disk pipeline cache", [](TestCase &t)
        {
            auto probe = GSVulkanBackend::CreateIfAvailable();
            if (!probe)
                return;
            const bool hasHw = probe->HardwareRasterAvailable();
            probe.reset();

            auto setEnvVar = [](const char *k, const char *v)
            {
#if defined(_WIN32)
                _putenv_s(k, v ? v : "");
#else
                if (v)
                    setenv(k, v, 1);
                else
                    unsetenv(k);
#endif
            };

            const std::filesystem::path cacheFile = std::filesystem::temp_directory_path() / "ps2x_gs_test_pipecache.bin";
            std::error_code ec;
            std::filesystem::remove(cacheFile, ec);
            const std::string cacheStr = cacheFile.string();
            const char *oldEnv = std::getenv("PS2X_PIPELINE_CACHE");
            const std::string savedEnv = oldEnv ? oldEnv : "";
            setEnvVar("PS2X_PIPELINE_CACHE", cacheStr.c_str());

            auto makeSprite = [](uint32_t fbp, float x0, float y0, float x1, float y1, uint8_t r, uint8_t g, uint8_t b)
            {
                GSPrimitiveBatch p{};
                p.vertexCount = 2u;
                p.state.prim.type = GS_PRIM_SPRITE;
                p.state.context.frame = {fbp, 10u, GS_PSM_CT32, 0u};
                p.state.context.zbuf = {120u, GS_PSM_Z16S, true};
                p.state.context.scissor = {0u, 639u, 0u, 223u};
                p.state.context.test = (1ull << 17u);
                p.vertices[0] = {x0, y0, 0.0, r, g, b, 0x80, 1.0f, 0.0f, 0.0f, 0, 0, 0};
                p.vertices[1] = {x1, y1, 0.0, r, g, b, 0x80, 1.0f, 0.0f, 0.0f, 0, 0, 0};
                return p;
            };
            auto sample0Matches = [](const PresentationFrame &big, uint32_t scale, const PresentationFrame &one)
            {
                if (big.width != one.width * scale || big.height != one.height * scale)
                    return false;
                for (uint32_t y = 0u; y < one.height; ++y)
                    for (uint32_t x = 0u; x < one.width; ++x)
                    {
                        const size_t o = (static_cast<size_t>(y) * one.width + x) * 4u;
                        const size_t b = (static_cast<size_t>(y * scale) * big.width + x * scale) * 4u;
                        if (std::memcmp(big.pixels.data() + b, one.pixels.data() + o, 3u) != 0)
                            return false;
                    }
                return true;
            };

            const uint32_t scale = 2u;
            const GSScaleMode mode = hasHw ? GSScaleMode::Hardware : GSScaleMode::Sample;
            std::vector<uint8_t> cpuVram(PS2_GS_VRAM_SIZE, 0u), vkVram(PS2_GS_VRAM_SIZE, 0u);
            GSCpuBackend cpu;
            cpu.Initialize(cpuVram.data(), static_cast<uint32_t>(cpuVram.size()));
            {
                auto vk = GSVulkanBackend::CreateIfAvailable();
                t.IsTrue(vk != nullptr, "Vulkan backend must initialize");
                vk->Initialize(vkVram.data(), static_cast<uint32_t>(vkVram.size()));
                vk->SetRenderScale(scale, mode);

                // Draw non-black content at fbp 80 (well past fbp 0's 64x64 display) while fbp 0 stays black.
                const GSPrimitiveBatch spr = makeSprite(80u, 8.0f, 8.0f, 40.0f, 24.0f, 210u, 90u, 45u);
                cpu.Submit(spr);
                vk->Submit(spr);

                const uint64_t disp64x64 = (static_cast<uint64_t>(63u) << 32u) | (static_cast<uint64_t>(63u) << 44u);
                const uint64_t dispfbZero = (10ull << 9u) | (static_cast<uint64_t>(GS_PSM_CT32) << 15u);

                // (a) CRT1-only and CRT2-only GPU candidate fallback via Present and PresentGpu.
                for (int crt = 1; crt <= 2; ++crt)
                {
                    GSPresentationRequest r{};
                    r.pmode = crt == 1 ? 0x1ull : 0x2ull;
                    r.smode2 = 0ull;
                    if (crt == 1)
                    {
                        r.dispfb1 = dispfbZero;
                        r.display1 = disp64x64;
                    }
                    else
                    {
                        r.dispfb2 = dispfbZero;
                        r.display2 = disp64x64;
                    }
                    r.contextFrames[0] = {80u, 10u, GS_PSM_CT32, 0u};
                    r.contextFrames[1] = {0u, 10u, GS_PSM_CT32, 0u};
                    const PresentationFrame ref = cpu.Present(r);
                    t.Equals(ref.sourceFbp, 80u, "CPU fallback baseline must switch to candidate fbp 80 (CRT" + std::to_string(crt) + ")");
                    const PresentationFrame got = vk->Present(r);
                    t.Equals(got.sourceFbp, 80u, "scaled GPU fallback Present must report candidate sourceFbp (CRT" + std::to_string(crt) + ")");
                    t.IsTrue(sample0Matches(got, scale, ref), "scaled GPU fallback Present must match CPU candidate pixels (CRT" + std::to_string(crt) + ")");
                    GSGpuFrame gpu{};
                    t.IsTrue(vk->PresentGpu(r, gpu) && gpu.sourceFbp == 80u && gpu.width == ref.width * scale && gpu.height == ref.height * scale,
                             "scaled GPU fallback PresentGpu must update gpuOut.sourceFbp (CRT" + std::to_string(crt) + ")");
                }

                // Genuinely black frame (all candidates blank) stays black with sourceFbp 0.
                {
                    GSPresentationRequest blk{};
                    blk.pmode = 0x1ull;
                    blk.dispfb1 = dispfbZero;
                    blk.display1 = disp64x64;
                    blk.contextFrames[0] = {200u, 10u, GS_PSM_CT32, 0u};
                    blk.contextFrames[1] = {0u, 10u, GS_PSM_CT32, 0u};
                    const PresentationFrame ref = cpu.Present(blk);
                    const PresentationFrame got = vk->Present(blk);
                    t.Equals(got.sourceFbp, 0u, "genuinely black screen must keep sourceFbp 0");
                    t.IsTrue(sample0Matches(got, scale, ref), "genuinely black screen must stay black");
                }

                // (b) Mode C dual-CRT fbp 0 (fallbackToCpu) must flush target images before CPU fallback reads m_scalePool.
                {
                    const GSPrimitiveBatch spr0 = makeSprite(0u, 4.0f, 4.0f, 32.0f, 20.0f, 50u, 180u, 220u);
                    cpu.Submit(spr0);
                    vk->Submit(spr0);
                    GSPresentationRequest dual{};
                    dual.pmode = 0x3ull | (0x80ull << 8u);
                    dual.dispfb1 = dispfbZero;
                    dual.dispfb2 = dispfbZero;
                    dual.display1 = disp64x64;
                    dual.display2 = disp64x64;
                    const PresentationFrame ref = cpu.Present(dual);
                    const PresentationFrame got = vk->Present(dual);
                    t.IsTrue(sample0Matches(got, scale, ref), "mode C dual-CRT fbp 0 fallbackToCpu must reflect target image draws");
                }
            }

            // (c) Disk VkPipelineCache save, reload, and corrupt-file recovery.
            if (hasHw)
            {
                t.IsTrue(std::filesystem::exists(cacheFile) && std::filesystem::file_size(cacheFile) > 32u,
                         "RasterImpl destructor must save disk pipeline cache");
                {
                    std::vector<uint8_t> v2(PS2_GS_VRAM_SIZE, 0u);
                    auto vk2 = GSVulkanBackend::CreateIfAvailable();
                    vk2->Initialize(v2.data(), static_cast<uint32_t>(v2.size()));
                    vk2->SetRenderScale(scale, GSScaleMode::Hardware);
                    vk2->Submit(makeSprite(10u, 4.0f, 4.0f, 20.0f, 16.0f, 100u, 200u, 50u));
                    vk2->Flush();
                }
                {
                    std::ofstream bad(cacheFile, std::ios::binary | std::ios::trunc);
                    const char junk[64] = "not-a-valid-pipeline-cache";
                    bad.write(junk, sizeof(junk));
                }
                {
                    std::vector<uint8_t> v3(PS2_GS_VRAM_SIZE, 0u);
                    auto vk3 = GSVulkanBackend::CreateIfAvailable();
                    vk3->Initialize(v3.data(), static_cast<uint32_t>(v3.size()));
                    vk3->SetRenderScale(scale, GSScaleMode::Hardware);
                    vk3->Submit(makeSprite(10u, 4.0f, 4.0f, 20.0f, 16.0f, 120u, 80u, 200u));
                    vk3->Flush();
                }
                uint32_t magic = 0u;
                std::ifstream check(cacheFile, std::ios::binary);
                check.read(reinterpret_cast<char *>(&magic), sizeof(magic));
                t.Equals(magic, 0x43505347u, "corrupt disk pipeline cache must be recovered and overwritten");
            }
            std::filesystem::remove(cacheFile, ec);
            setEnvVar("PS2X_PIPELINE_CACHE", oldEnv ? savedEnv.c_str() : nullptr);
        });

        tc.Run("GSVulkanBackend Estudo 19 single-source blend, exact-Z triangles, and 256B block dirty filter", [](TestCase &t)
        {
            auto setEnv = [](const char *k, const char *v) {
#ifdef _WIN32
                _putenv_s(k, v ? v : "");
#else
                if (v) setenv(k, v, 1); else unsetenv(k);
#endif
            };
            const char *oldExactZ = std::getenv("PS2X_GS_EXACT_Z");
            const std::string savedExactZ = oldExactZ ? oldExactZ : "";
            struct ExactZGuard {
                decltype(setEnv) fn; bool had; std::string prev;
                ~ExactZGuard() { fn("PS2X_GS_EXACT_Z", had ? prev.c_str() : nullptr); }
            } exactZGuard{setEnv, oldExactZ != nullptr, savedExactZ};
            setEnv("PS2X_GS_EXACT_Z", "1");

            auto vkHw = GSVulkanBackend::CreateIfAvailable();
            if (!vkHw || !vkHw->HardwareRasterAvailable())
                return;
            auto vkRef = GSVulkanBackend::CreateIfAvailable();
            t.IsTrue(vkRef != nullptr, "reference Vulkan backend must initialize");

            constexpr uint32_t kScale = 2u;
            std::vector<uint8_t> cpuVram(PS2_GS_VRAM_SIZE, 0u), hwVram(PS2_GS_VRAM_SIZE, 0u), refVram(PS2_GS_VRAM_SIZE, 0u);
            GSCpuBackend cpu;
            cpu.Initialize(cpuVram.data(), static_cast<uint32_t>(cpuVram.size()));
            vkHw->Initialize(hwVram.data(), static_cast<uint32_t>(hwVram.size()));
            vkHw->SetRenderScale(kScale, GSScaleMode::Hardware);
            vkRef->Initialize(refVram.data(), static_cast<uint32_t>(refVram.size()));
            vkRef->SetRenderScale(kScale, GSScaleMode::Sample);

            auto submitAll = [&](const GSPrimitiveBatch &b)
            {
                cpu.Submit(b);
                vkHw->Submit(b);
                vkRef->Submit(b);
            };
            auto uploadRect = [&](uint32_t dbp, uint32_t dbw, uint8_t dpsm, uint32_t w, uint32_t h, const std::vector<uint8_t> &bytes)
            {
                GSTransferCommand cmd{};
                cmd.bitbltbuf.dbp = dbp;
                cmd.bitbltbuf.dbw = dbw;
                cmd.bitbltbuf.dpsm = dpsm;
                cmd.trxreg.rrw = w;
                cmd.trxreg.rrh = h;
                cmd.direction = 0u;
                for (GSRasterBackend *b : {static_cast<GSRasterBackend *>(&cpu), static_cast<GSRasterBackend *>(vkHw.get()),
                                           static_cast<GSRasterBackend *>(vkRef.get())})
                {
                    b->BeginTransfer(cmd);
                    b->UploadImage(bytes.data(), static_cast<uint32_t>(bytes.size()));
                }
            };
            auto makeSprite = [](uint32_t fbp, uint32_t zbp, uint8_t zpsm, bool zmask, float x0, float y0, float x1, float y1,
                                 uint8_t r, uint8_t g, uint8_t b, uint8_t a, double z = 100.0)
            {
                GSPrimitiveBatch p{};
                p.vertexCount = 2u;
                p.state.prim.type = GS_PRIM_SPRITE;
                p.state.context.frame = {fbp, 10u, GS_PSM_CT32, 0u};
                p.state.context.zbuf = {zbp, zpsm, zmask};
                p.state.context.scissor = {0u, 639u, 0u, 223u};
                p.state.context.test = (1ull << 17u); // ZTE=1, ZTST=ALWAYS
                p.vertices[0] = {x0, y0, z, r, g, b, a, 1.0f, 0.0f, 0.0f, 0, 0, 0};
                p.vertices[1] = {x1, y1, z, r, g, b, a, 1.0f, 0.0f, 0.0f, 0, 0, 0};
                return p;
            };

            // (1) Single-source blend when alpha channel is masked (fbmsk = 0xFF000000) or kKeySingle (As <= 128).
            submitAll(makeSprite(0u, 140u, GS_PSM_Z16S, false, 0.0f, 0.0f, 640.0f, 224.0f, 40u, 80u, 120u, 0x55u, 1000.0));
            {
                GSPrimitiveBatch b = makeSprite(0u, 140u, GS_PSM_Z16S, true, 8.0f, 8.0f, 72.0f, 56.0f, 200u, 100u, 40u, 0x60u, 2000.0);
                b.state.prim.abe = true;
                b.state.context.alpha = 0x44ull; // (Cs - Cd) * As + Cd
                b.state.context.frame.fbmsk = 0xFF000000u; // colorMask=7 -> fsSingle without dual-source o1
                submitAll(b);

                GSPrimitiveBatch s = makeSprite(0u, 140u, GS_PSM_Z16S, true, 80.0f, 8.0f, 144.0f, 56.0f, 180u, 60u, 220u, 0x40u, 2000.0);
                s.state.prim.abe = true;
                s.state.context.alpha = 0x44ull; // kKeySingle (As <= 128, full RGBA write)
                submitAll(s);

                // noAlphaWrite single-source with ALPHA.C=FIX (0x84, FIX=0x50, As=0xC0 > 128) and FBA=1 (forces !kKeySingle).
                GSPrimitiveBatch fixB = makeSprite(0u, 140u, GS_PSM_Z16S, true, 8.0f, 60.0f, 72.0f, 96.0f, 220u, 140u, 60u, 0xC0u, 2000.0);
                fixB.state.prim.abe = true;
                fixB.state.context.alpha = 0x84ull | (0x50ull << 32u); // (Cs - Cd) * FIX + Cd
                fixB.state.context.frame.fbmsk = 0xFF000000u;
                submitAll(fixB);

                GSPrimitiveBatch fbaB = makeSprite(0u, 140u, GS_PSM_Z16S, true, 80.0f, 60.0f, 144.0f, 96.0f, 90u, 170u, 210u, 0x50u, 2000.0);
                fbaB.state.prim.abe = true;
                fbaB.state.context.fba = 1ull; // disables kKeySingle, exercises noAlphaWrite single-source path
                fbaB.state.context.alpha = 0x44ull;
                fbaB.state.context.frame.fbmsk = 0xFF000000u;
                submitAll(fbaB);
            }

            // (2) Exact-Z two-pass triangles (AFAIL=RGB_ONLY, both sloped Z and flat Z) vs mode B subsample-for-subsample.
            auto makeTri = [](float x0, float y0, double z0, uint8_t a0, float x1, float y1, double z1, uint8_t a1,
                              float x2, float y2, double z2, uint8_t a2)
            {
                GSPrimitiveBatch p{};
                p.vertexCount = 3u;
                p.state.prim.type = GS_PRIM_TRIANGLE;
                p.state.prim.iip = true;
                p.state.prim.abe = true;
                p.state.context.frame = {0u, 10u, GS_PSM_CT32, 0u};
                p.state.context.zbuf = {140u, GS_PSM_Z16S, false};
                p.state.context.scissor = {0u, 639u, 0u, 223u};
                p.state.context.alpha = 0x44ull;
                // ATE=1, ATST=GREATER(5), AREF=0x40, AFAIL=RGB_ONLY(2), ZTE=1, ZTST=GEQUAL(2)
                p.state.context.test = 1ull | (5ull << 1u) | (0x40ull << 4u) | (2ull << 12u) | (2ull << 17u);
                p.vertices[0] = {x0, y0, z0, 240u, 30u, 30u, a0, 1.0f, 0.0f, 0.0f, 0, 0, 0};
                p.vertices[1] = {x1, y1, z1, 30u, 240u, 30u, a1, 1.0f, 0.0f, 0.0f, 0, 0, 0};
                p.vertices[2] = {x2, y2, z2, 30u, 30u, 240u, a2, 1.0f, 0.0f, 0.0f, 0, 0, 0};
                return p;
            };
            submitAll(makeTri(160.25f, 10.25f, 500.0, 0x20u, 230.75f, 20.5f, 2500.0, 0x70u, 175.5f, 95.25f, 1800.0, 0x10u));
            submitAll(makeTri(240.25f, 12.25f, 1500.0, 0x18u, 305.5f, 18.25f, 1500.0, 0x68u, 255.25f, 88.75f, 1500.0, 0x58u));

            // (3) 256B block filter: Z16S at zbp=140 (640x224 = 3.5 pages) writes blocks 0..15 of pages 170..179;
            // place a 16-entry CT32 CLUT in page 170 block 16 (free half-page) and a T4 texture in page 171 block 16.
            const uint32_t clutCbp = 170u * 32u + 16u;
            const uint32_t texTbp = 171u * 32u + 16u;
            std::vector<uint8_t> clutBytes(8u * 2u * 4u, 0u);
            for (uint32_t i = 0u; i < 16u; ++i)
            {
                clutBytes[i * 4u + 0u] = static_cast<uint8_t>(20u + i * 14u);
                clutBytes[i * 4u + 1u] = static_cast<uint8_t>(240u - i * 12u);
                clutBytes[i * 4u + 2u] = static_cast<uint8_t>(60u + i * 8u);
                clutBytes[i * 4u + 3u] = 0x80u;
            }
            uploadRect(clutCbp, 1u, GS_PSM_CT32, 8u, 2u, clutBytes);
            std::vector<uint8_t> texBytes(32u * 16u / 2u, 0x5Au);
            uploadRect(texTbp, 1u, GS_PSM_T4, 32u, 16u, texBytes);

            // Re-write Z16S (top half of pages 170..179), then load CLUT + draw textured sprite from bottom half.
            submitAll(makeSprite(0u, 140u, GS_PSM_Z16S, false, 0.0f, 180.0f, 640.0f, 224.0f, 20u, 40u, 60u, 0x80u, 1200.0));
            GSTex0Reg tex0{};
            tex0.tbp0 = texTbp;
            tex0.tbw = 1u;
            tex0.psm = GS_PSM_T4;
            tex0.tw = 5u;
            tex0.th = 4u;
            tex0.tcc = 1u;
            tex0.tfx = 1u; // DECAL
            tex0.cbp = clutCbp;
            tex0.cpsm = GS_PSM_CT32;
            tex0.csm = 0u;
            tex0.cld = 1u;
            GSTexClutReg texclut{};
            for (GSRasterBackend *b : {static_cast<GSRasterBackend *>(&cpu), static_cast<GSRasterBackend *>(vkHw.get()),
                                       static_cast<GSRasterBackend *>(vkRef.get())})
                b->LoadClut(tex0, texclut);

            GSPrimitiveBatch tSpr = makeSprite(0u, 140u, GS_PSM_Z16S, true, 16.0f, 110.0f, 48.0f, 126.0f, 128u, 128u, 128u, 0x80u, 2000.0);
            tSpr.state.prim.tme = true;
            tSpr.state.prim.fst = true;
            tSpr.state.context.tex0 = tex0;
            tSpr.state.textureWidth = 32u;
            tSpr.state.textureHeight = 16u;
            tSpr.vertices[0].u = 0; tSpr.vertices[0].v = 0;
            tSpr.vertices[1].u = 32 * 16; tSpr.vertices[1].v = 16 * 16;
            submitAll(tSpr);

            // Also test real block overlap: draw to FB page 200 blocks 0..15, then sample FB page 200 as CT32 texture
            // into FB 0, and partially overwrite page 200 blocks 16..31 via upload (blocks 0..15 must survive!).
            submitAll(makeSprite(200u, 140u, GS_PSM_Z16S, true, 0.0f, 0.0f, 64.0f, 16.0f, 210u, 150u, 70u, 0x80u, 2000.0));
            std::vector<uint8_t> patch(64u * 16u * 4u, 0x33u);
            GSTransferCommand up{};
            up.bitbltbuf = {0u, 0u, 0u, 200u * 32u, 1u, GS_PSM_CT32};
            up.trxpos = {0u, 0u, 0u, 16u, 0u};
            up.trxreg = {64u, 16u};
            up.direction = 0u;
            for (GSRasterBackend *b : {static_cast<GSRasterBackend *>(&cpu), static_cast<GSRasterBackend *>(vkHw.get()),
                                       static_cast<GSRasterBackend *>(vkRef.get())})
            {
                b->BeginTransfer(up);
                b->UploadImage(patch.data(), static_cast<uint32_t>(patch.size()));
            }
            GSPrimitiveBatch fbSample = makeSprite(0u, 140u, GS_PSM_Z16S, true, 80.0f, 110.0f, 144.0f, 142.0f, 128u, 128u, 128u, 0x80u, 2000.0);
            fbSample.state.prim.tme = true;
            fbSample.state.prim.fst = true;
            fbSample.state.context.tex0.tbp0 = 200u * 32u;
            fbSample.state.context.tex0.tbw = 1u;
            fbSample.state.context.tex0.psm = GS_PSM_CT32;
            fbSample.state.context.tex0.tw = 6u;
            fbSample.state.context.tex0.th = 5u;
            fbSample.state.context.tex0.tcc = 1u;
            fbSample.state.context.tex0.tfx = 1u;
            fbSample.state.textureWidth = 64u;
            fbSample.state.textureHeight = 32u;
            fbSample.vertices[0].u = 0; fbSample.vertices[0].v = 0;
            fbSample.vertices[1].u = 64 * 16; fbSample.vertices[1].v = 32 * 16;
            submitAll(fbSample);

            GSPresentationRequest req{};
            req.pmode = 0x1ull;
            req.dispfb1 = (10ull << 9u) | (static_cast<uint64_t>(GS_PSM_CT32) << 15u);
            req.display1 = (static_cast<uint64_t>(320u - 1u) << 32u) | (static_cast<uint64_t>(224u - 1u) << 44u);
            const PresentationFrame fHw = vkHw->Present(req);
            const PresentationFrame fRef = vkRef->Present(req);
            t.Equals(fHw.width, fRef.width, "Estudo 19 HW raster width must match mode B reference");
            t.Equals(fHw.height, fRef.height, "Estudo 19 HW raster height must match mode B reference");
            t.Equals(fHw.pixels, fRef.pixels, "Estudo 19 HW raster (Passos 1-3) must match mode B at every subsample");

            // Check 1x VRAM alpha preservation under fbmsk = 0xFF000000 via ReadVram (reduces + syncs GPU->CPU).
            const uint32_t cpuPx = cpu.ReadVram(GS_PSM_CT32, 0u, 10u, 16u, 16u);
            const uint32_t hwPx = vkHw->ReadVram(GS_PSM_CT32, 0u, 10u, 16u, 16u);
            t.Equals(hwPx, cpuPx, "fbmsk=0xFF000000 single-source blend must match CPU including preserved alpha");

            // (4) Partial-word upload (CT24) over dirty page 201 must preserve alpha (not drop dirty blocks),
            // full-block CT32 upload over dirty page 202 (else branch), and Local->Local copy (dir==2) block filter.
            submitAll(makeSprite(201u, 140u, GS_PSM_Z16S, true, 0.0f, 0.0f, 64.0f, 32.0f, 10u, 20u, 30u, 0x77u, 2000.0));
            std::vector<uint8_t> ct24Bytes(64u * 32u * 3u, 0x99u);
            uploadRect(201u * 32u, 1u, GS_PSM_CT24, 64u, 32u, ct24Bytes);
            t.Equals(vkHw->ReadVram(GS_PSM_CT32, 201u * 32u, 1u, 4u, 4u),
                     cpu.ReadVram(GS_PSM_CT32, 201u * 32u, 1u, 4u, 4u),
                     "CT24 upload over dirty page must preserve dirty alpha channel");

            submitAll(makeSprite(202u, 140u, GS_PSM_Z16S, true, 0.0f, 0.0f, 64.0f, 32.0f, 11u, 22u, 33u, 0x80u, 2000.0));
            std::vector<uint8_t> fullPage(64u * 32u * 4u, 0x66u);
            uploadRect(202u * 32u, 1u, GS_PSM_CT32, 64u, 32u, fullPage);
            t.Equals(vkHw->ReadVram(GS_PSM_CT32, 202u * 32u, 1u, 12u, 12u),
                     cpu.ReadVram(GS_PSM_CT32, 202u * 32u, 1u, 12u, 12u),
                     "full-block CT32 upload over dirty page must match CPU");

            submitAll(makeSprite(203u, 140u, GS_PSM_Z16S, true, 0.0f, 0.0f, 64.0f, 16.0f, 250u, 120u, 40u, 0x80u, 2000.0));
            submitAll(makeSprite(204u, 140u, GS_PSM_Z16S, true, 0.0f, 0.0f, 64.0f, 16.0f, 30u, 90u, 210u, 0x80u, 2000.0));
            GSTransferCommand l2l{};
            l2l.bitbltbuf = {203u * 32u, 1u, GS_PSM_CT32, 204u * 32u, 1u, GS_PSM_CT32};
            l2l.trxpos = {0u, 0u, 0u, 16u, 0u};
            l2l.trxreg = {64u, 16u};
            l2l.direction = 2u;
            for (GSRasterBackend *b : {static_cast<GSRasterBackend *>(&cpu), static_cast<GSRasterBackend *>(vkHw.get())})
                b->BeginTransfer(l2l);
            t.Equals(vkHw->ReadVram(GS_PSM_CT32, 204u * 32u, 1u, 8u, 4u),
                     cpu.ReadVram(GS_PSM_CT32, 204u * 32u, 1u, 8u, 4u),
                     "Local->Local copy into bottom half must preserve dirty top half");
            t.Equals(vkHw->ReadVram(GS_PSM_CT32, 204u * 32u, 1u, 8u, 20u),
                     cpu.ReadVram(GS_PSM_CT32, 204u * 32u, 1u, 8u, 20u),
                     "Local->Local copy must read reduced dirty source blocks");

            // (5) Passo 5: upload into unused bottom half of fresh Z16S page 170 (BlockTableZ16S y=224..255 -> blocks
            // {4..7, 12..15, 20..23, 28..31}, matching CT16S 64x32 at bp=170*32+4) keeps Z16S fresh without clobbering
            // the upload on store, and a later draw reaching y >= 224 reloads stale blocks cleanly.
            submitAll(makeSprite(0u, 140u, GS_PSM_Z16S, false, 0.0f, 192.0f, 64.0f, 224.0f, 80u, 120u, 160u, 0x80u, 3000.0));
            std::vector<uint8_t> zFreeHalf(64u * 32u * 2u, 0xA5u);
            uploadRect(170u * 32u + 4u, 1u, GS_PSM_CT16S, 64u, 32u, zFreeHalf);
            submitAll(makeSprite(0u, 140u, GS_PSM_Z16S, false, 0.0f, 192.0f, 32.0f, 220.0f, 200u, 50u, 90u, 0x80u, 3500.0));
            t.Equals(vkHw->ReadVram(GS_PSM_CT16S, 170u * 32u + 4u, 1u, 4u, 4u),
                     cpu.ReadVram(GS_PSM_CT16S, 170u * 32u + 4u, 1u, 4u, 4u),
                     "store with blockMask must not clobber upload in unused half of Z16S page");
            t.Equals(vkHw->ReadVram(GS_PSM_Z16S, 140u * 32u, 10u, 8u, 200u),
                     cpu.ReadVram(GS_PSM_Z16S, 140u * 32u, 10u, 8u, 200u),
                     "top half of Z16S page must stay intact after block-masked store");
            GSPrimitiveBatch zReach = makeSprite(0u, 140u, GS_PSM_Z16S, false, 0.0f, 224.0f, 32.0f, 240.0f, 40u, 210u, 70u, 0x80u, 4000.0);
            zReach.state.context.scissor = {0u, 639u, 0u, 255u};
            zReach.state.context.test = (2ull << 17u); // ZTE=1, ZTST=GEQUAL (tests against uploaded Z bytes!)
            submitAll(zReach);
            t.Equals(vkHw->ReadVram(GS_PSM_Z16S, 140u * 32u, 10u, 8u, 230u),
                     cpu.ReadVram(GS_PSM_Z16S, 140u * 32u, 10u, 8u, 230u),
                     "draw touching stale blocks of Z16S page must reload them cleanly");
        });

        tc.Run("GS host presentation observes atomic DispEnv and 64-bit register writes", [](TestCase &t)
        {
            struct TornCheckBackend final : NullRasterBackend
            {
                std::atomic<uint64_t> presents{0};
                std::atomic<uint64_t> tornCount{0};
                GsDispEnvMem envA{};
                GsDispEnvMem envB{};
                bool checkSingleDispfbOnly = false;

                PresentationFrame Present(const GSPresentationRequest &req) override
                {
                    presents.fetch_add(1u, std::memory_order_relaxed);
                    if (checkSingleDispfbOnly)
                    {
                        if (req.dispfb2 != envA.dispfb && req.dispfb2 != envB.dispfb)
                            tornCount.fetch_add(1u, std::memory_order_relaxed);
                    }
                    else
                    {
                        auto matches = [&](const GsDispEnvMem &e)
                        {
                            return req.pmode == e.pmode && req.smode2 == e.smode2 &&
                                   req.dispfb1 == e.dispfb && req.display1 == e.display &&
                                   req.dispfb2 == e.dispfb && req.display2 == e.display &&
                                   req.bgcolor == e.bgcolor;
                        };
                        if (!matches(envA) && !matches(envB))
                            tornCount.fetch_add(1u, std::memory_order_relaxed);
                    }
                    PresentationFrame frame{};
                    frame.width = 640u;
                    frame.height = 224u;
                    frame.pixels.resize(size_t(frame.width) * frame.height * 4u, 0xFFu);
                    return frame;
                }
            };

            PS2Runtime runtime;
            t.IsTrue(runtime.memory().initialize(), "runtime memory initialize should succeed");
            t.IsTrue(runtime.syncCoreSubsystems(), "runtime subsystems should initialize");

            GsDispEnvMem envA{};
            envA.pmode = makePmode(0u, 1u, 1u, 0u, 0u, 0x80u);
            envA.smode2 = 1ull;
            envA.dispfb = makeDispFb(0u, 10u, GS_PSM_CT32, 0u, 0u) | (0x1234ull << 43);
            envA.display = makeDisplay(636u, 32u, 3u, 0u, 2559u, 223u);
            envA.bgcolor = 0x00112233ull;

            GsDispEnvMem envB{};
            envB.pmode = makePmode(0u, 1u, 1u, 0u, 0u, 0xFFu);
            envB.smode2 = 3ull;
            envB.dispfb = makeDispFb(70u, 10u, GS_PSM_CT32, 0u, 0u) | (0x0ABCull << 43);
            envB.display = makeDisplay(636u, 32u, 3u, 0u, 2559u, 447u);
            envB.bgcolor = 0x00445566ull;

            applyGsDispEnv(&runtime, envA);
            auto backendOwned = std::make_unique<TornCheckBackend>();
            TornCheckBackend *backend = backendOwned.get();
            backend->envA = envA;
            backend->envB = envB;
            runtime.gs().setRasterBackend(std::move(backendOwned));

            {
                std::atomic<bool> stop{false};
                std::thread writer([&]
                {
                    for (int i = 0; i < 6000; ++i)
                        applyGsDispEnv(&runtime, (i & 1) ? envB : envA);
                    stop.store(true, std::memory_order_release);
                });
                while (!stop.load(std::memory_order_acquire) || backend->presents.load(std::memory_order_acquire) < 200u)
                    runtime.gs().latchHostPresentationFrame();
                writer.join();
            }
            t.Equals(backend->tornCount.load(std::memory_order_acquire), uint64_t{0},
                     "applyGsDispEnv must never produce torn DispEnv snapshots during host latch");

            // Same guarantee when the EE updates DISPFB2 via PS2Memory::write64.
            applyGsDispEnv(&runtime, envA);
            backend->checkSingleDispfbOnly = true;
            backend->presents.store(0u, std::memory_order_relaxed);
            backend->tornCount.store(0u, std::memory_order_relaxed);
            {
                std::atomic<bool> stop{false};
                std::thread writer([&]
                {
                    for (int i = 0; i < 6000; ++i)
                        runtime.memory().write64(PS2_GS_BASE + 0x90u, (i & 1) ? envB.dispfb : envA.dispfb);
                    stop.store(true, std::memory_order_release);
                });
                while (!stop.load(std::memory_order_acquire) || backend->presents.load(std::memory_order_acquire) < 200u)
                    runtime.gs().latchHostPresentationFrame();
                writer.join();
            }
            t.Equals(backend->tornCount.load(std::memory_order_acquire), uint64_t{0},
                     "PS2Memory::write64 on DISPFB2 must never tear against host latch");
            runtime.gs().setRasterBackend(nullptr);
        });

        tc.Run("GS latch holds state lock until Present[Gpu]WithCommit commits, then releases before slow wait", [](TestCase &t)
        {
            struct CommitSyncBackend final : NullRasterBackend
            {
                GSHostGpuContext gpuCtx{};
                std::atomic<bool> waitForClearStart{false};
                std::atomic<bool> eeClearStarted{false};
                std::atomic<uint64_t> clearCount{0};
                std::atomic<uint64_t> clearsBeforeCommit{0};
                std::atomic<uint64_t> commitSeenClears{0};
                bool timeoutWaitingAfterCommit = false;

                const GSHostGpuContext *HostGpuContext() const override { return &gpuCtx; }
                bool ClearFramebuffer(const GSContext &, uint32_t) override
                {
                    clearCount.fetch_add(1u, std::memory_order_release);
                    return true;
                }

                void runCommitWindow(CommitCallback onCommitted, void *commitCtx)
                {
                    const uint64_t base = clearCount.load(std::memory_order_acquire);
                    waitForClearStart.store(true, std::memory_order_release);
                    waitUntil([&] { return eeClearStarted.load(std::memory_order_acquire); },
                              std::chrono::milliseconds(500));
                    // Give EE thread a brief window to contend on GS::m_stateMutex before commit.
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
                    if (clearCount.load(std::memory_order_acquire) != base)
                        clearsBeforeCommit.fetch_add(1u, std::memory_order_relaxed);
                    if (onCommitted)
                        onCommitted(commitCtx);
                    // Simulate slow GPU fence wait inside Present*WithCommit: EE clear must finish DURING this wait.
                    if (!waitUntil([&] { return clearCount.load(std::memory_order_acquire) > base; },
                                   std::chrono::milliseconds(1000)))
                    {
                        timeoutWaitingAfterCommit = true;
                    }
                    commitSeenClears.store(clearCount.load(std::memory_order_acquire), std::memory_order_release);
                }

                PresentationFrame PresentWithCommit(const GSPresentationRequest &,
                                                    CommitCallback onCommitted, void *commitCtx) override
                {
                    runCommitWindow(onCommitted, commitCtx);
                    PresentationFrame frame{};
                    frame.width = 640u;
                    frame.height = 224u;
                    frame.pixels.resize(size_t(frame.width) * frame.height * 4u, 0xFFu);
                    return frame;
                }

                bool PresentGpuWithCommit(const GSPresentationRequest &, GSGpuFrame &out,
                                          CommitCallback onCommitted, void *commitCtx) override
                {
                    runCommitWindow(onCommitted, commitCtx);
                    out.buffer = 1ull;
                    out.width = 640u;
                    out.height = 224u;
                    out.rowPixels = 640u;
                    return true;
                }
            };

            PS2Runtime runtime;
            t.IsTrue(runtime.memory().initialize(), "runtime memory initialize should succeed");
            t.IsTrue(runtime.syncCoreSubsystems(), "runtime subsystems should initialize");

            GsDispEnvMem env{};
            env.pmode = makePmode(0u, 1u, 1u, 0u, 0u, 0x80u);
            env.dispfb = makeDispFb(70u, 10u, GS_PSM_CT32, 0u, 0u);
            env.display = makeDisplay(636u, 32u, 3u, 0u, 2559u, 223u);
            applyGsDispEnv(&runtime, env);

            auto backendOwned = std::make_unique<CommitSyncBackend>();
            CommitSyncBackend *backend = backendOwned.get();
            runtime.gs().setRasterBackend(std::move(backendOwned));

            {
                std::thread ee([&]
                {
                    waitUntil([&] { return backend->waitForClearStart.load(std::memory_order_acquire); },
                              std::chrono::milliseconds(1000));
                    backend->eeClearStarted.store(true, std::memory_order_release);
                    runtime.gs().clearFramebufferContext(0u, 0x000000FFu);
                });
                runtime.gs().latchHostPresentationFrame();
                ee.join();
            }
            t.Equals(backend->clearsBeforeCommit.load(std::memory_order_acquire), uint64_t{0},
                     "EE ClearFramebuffer must stay blocked until PresentWithCommit commits");
            t.IsTrue(!backend->timeoutWaitingAfterCommit && backend->commitSeenClears.load(std::memory_order_acquire) == 1u,
                     "EE ClearFramebuffer must unblock during PresentWithCommit post-commit wait");

            backend->waitForClearStart.store(false, std::memory_order_relaxed);
            backend->eeClearStarted.store(false, std::memory_order_relaxed);
            {
                std::thread ee([&]
                {
                    waitUntil([&] { return backend->waitForClearStart.load(std::memory_order_acquire); },
                              std::chrono::milliseconds(1000));
                    backend->eeClearStarted.store(true, std::memory_order_release);
                    runtime.gs().clearFramebufferContext(0u, 0x000000FFu);
                });
                GSGpuFrame gpuOut{};
                t.IsTrue(runtime.gs().latchHostPresentationFrameGpu(0u, gpuOut),
                         "latchHostPresentationFrameGpu should succeed on GPU mock backend");
                ee.join();
            }
            t.Equals(backend->clearsBeforeCommit.load(std::memory_order_acquire), uint64_t{0},
                     "EE ClearFramebuffer must stay blocked until PresentGpuWithCommit commits");
            t.IsTrue(!backend->timeoutWaitingAfterCommit && backend->commitSeenClears.load(std::memory_order_acquire) == 2u,
                     "EE ClearFramebuffer must unblock during PresentGpuWithCommit post-commit wait");
            runtime.gs().setRasterBackend(nullptr);
        });

        tc.Run("EeScheduler presentableVSyncTick waits for VSync callback completion and survives stateIo", [](TestCase &t)
        {
            g_vsyncGateTrace.noCbCurrent.store(0u, std::memory_order_relaxed);
            g_vsyncGateTrace.noCbPresentable.store(0u, std::memory_order_relaxed);
            g_vsyncGateTrace.inCbCurrent.store(0u, std::memory_order_relaxed);
            g_vsyncGateTrace.inCbPresentable.store(0u, std::memory_order_relaxed);
            g_vsyncGateTrace.afterCbCurrent.store(0u, std::memory_order_relaxed);
            g_vsyncGateTrace.afterCbPresentable.store(0u, std::memory_order_relaxed);
            g_vsyncGateTrace.afterClearCurrent.store(0u, std::memory_order_relaxed);
            g_vsyncGateTrace.afterClearPresentable.store(0u, std::memory_order_relaxed);

            // 1. Without a VSync callback, presentableVSyncTick advances right on VBlankStart.
            {
                PS2Runtime runtime;
                t.IsTrue(runtime.memory().initialize(), "runtime memory initialize should succeed");
                std::vector<uint8_t> rdram(PS2_RAM_SIZE, 0u);
                runtime.registerFunction(kVSyncNoCbWaitPc, testVSyncNoCbWait);
                runtime.registerFunction(kVSyncNoCbDonePc, testVSyncNoCbDone);

                R5900Context mainCtx{};
                mainCtx.pc = kVSyncNoCbWaitPc;
                runtime.eeScheduler().reset(rdram.data(), mainCtx);
                runtime.eeScheduler().run();

                t.IsTrue(g_vsyncGateTrace.noCbCurrent.load(std::memory_order_acquire) > 0u,
                         "VBlank without callback should advance currentVSyncTick");
                t.Equals(g_vsyncGateTrace.noCbPresentable.load(std::memory_order_acquire),
                         g_vsyncGateTrace.noCbCurrent.load(std::memory_order_acquire),
                         "without callback, presentableVSyncTick must match currentVSyncTick");
            }

            // 2. With sceGsSyncVCallback registered, presentableVSyncTick holds behind currentVSyncTick inside
            //    the callback (with busy flag set) and catches up once it returns, as well as across mid-callback stateIo.
            std::vector<uint8_t> savedSchedulerState;
            std::vector<uint8_t> midCallbackState;
            uint64_t midCbCurrent = 0u;
            uint64_t midCbPresentable = 0u;
            bool midCbCaptured = false;
            bool midCbBusyAtSave = false;
            uint64_t expectedTick = 0u;
            {
                PS2Runtime runtime;
                t.IsTrue(runtime.memory().initialize(), "runtime memory initialize should succeed");
                std::vector<uint8_t> rdram(PS2_RAM_SIZE, 0u);
                runtime.configureGuestHeap(0x01F00000u, 0x01F00000u);
                runtime.registerFunction(kVSyncCbMainPc, testVSyncCbMain);
                runtime.registerFunction(kVSyncCbFnPc, testVSyncCbFn);
                runtime.registerFunction(kVSyncCbAfterPc, testVSyncCbAfter);
                runtime.registerFunction(kVSyncCbAfterClearPc, testVSyncCbAfterClear);

                runtime.eeScheduler().setSafePointHook([&]
                {
                    if (midCbCaptured)
                        return;
                    bool busy = false;
                    const uint64_t pTick = runtime.eeScheduler().presentableVSyncTick(&busy);
                    if (!busy)
                        return;
                    midCbCaptured = true;
                    midCbBusyAtSave = busy;
                    midCbCurrent = runtime.eeScheduler().currentVSyncTick();
                    midCbPresentable = pTick;
                    t.IsTrue(runtime.eeScheduler().stateQuiescent(),
                             "stateQuiescent must hold while GsCallback invocation is queued");
                    ps2x::state::Archive out(midCallbackState);
                    runtime.eeScheduler().stateIo(out);
                });

                R5900Context mainCtx{};
                mainCtx.pc = kVSyncCbMainPc;
                runtime.eeScheduler().reset(rdram.data(), mainCtx);
                runtime.eeScheduler().run();

                const uint64_t inCur = g_vsyncGateTrace.inCbCurrent.load(std::memory_order_acquire);
                const uint64_t inPres = g_vsyncGateTrace.inCbPresentable.load(std::memory_order_acquire);
                const uint64_t afterCur = g_vsyncGateTrace.afterCbCurrent.load(std::memory_order_acquire);
                const uint64_t afterPres = g_vsyncGateTrace.afterCbPresentable.load(std::memory_order_acquire);
                const uint64_t clearedCur = g_vsyncGateTrace.afterClearCurrent.load(std::memory_order_acquire);
                const uint64_t clearedPres = g_vsyncGateTrace.afterClearPresentable.load(std::memory_order_acquire);

                t.IsTrue(midCbCaptured && midCbBusyAtSave,
                         "safePointHook should observe busy=true mid-GsCallback");
                t.IsTrue(inCur > 0u && inPres < inCur,
                         "while VSync callback is executing, presentableVSyncTick must stay behind currentVSyncTick");
                t.Equals(afterPres, afterCur,
                         "once VSync callback returns, presentableVSyncTick must catch up to currentVSyncTick");
                t.IsTrue(clearedCur > afterCur && clearedPres == clearedCur,
                         "after clearing VSync callback, next VBlank advances presentableVSyncTick immediately");

                expectedTick = clearedCur;
                ps2x::state::Archive out(savedSchedulerState);
                runtime.eeScheduler().stateIo(out);
            }

            // 3. stateIo load mid-callback preserves busy flag and resumes cleanly to completion.
            {
                g_vsyncGateTrace.afterCbCurrent.store(0u, std::memory_order_relaxed);
                g_vsyncGateTrace.afterCbPresentable.store(0u, std::memory_order_relaxed);
                PS2Runtime midLoaded;
                t.IsTrue(midLoaded.memory().initialize(), "mid-callback loaded runtime memory initialize should succeed");
                std::vector<uint8_t> rdram(PS2_RAM_SIZE, 0u);
                midLoaded.registerFunction(kVSyncCbFnPc, testVSyncCbFn);
                midLoaded.registerFunction(kVSyncCbAfterPc, testVSyncCbAfter);
                midLoaded.registerFunction(kVSyncCbAfterClearPc, testVSyncCbAfterClear);
                R5900Context dummyCtx{};
                dummyCtx.pc = kVSyncCbMainPc;
                midLoaded.eeScheduler().reset(rdram.data(), dummyCtx);

                ps2x::state::Archive midIn(midCallbackState.data(), midCallbackState.size());
                midLoaded.eeScheduler().stateIo(midIn);
                bool loadedBusy = false;
                t.Equals(midLoaded.eeScheduler().currentVSyncTick(), midCbCurrent,
                         "mid-callback stateIo load should restore currentVSyncTick");
                t.Equals(midLoaded.eeScheduler().presentableVSyncTick(&loadedBusy), midCbPresentable,
                         "mid-callback stateIo load should restore presentableVSyncTick");
                t.IsTrue(loadedBusy, "mid-callback stateIo load must restore active callback busy flag");

                midLoaded.eeScheduler().run();
                bool postRunBusy = true;
                const uint64_t postRunTick = midLoaded.eeScheduler().presentableVSyncTick(&postRunBusy);
                t.IsTrue(!postRunBusy && postRunTick == midLoaded.eeScheduler().currentVSyncTick(),
                         "resumed mid-callback scheduler must clear busy flag and catch up");
            }

            // 4. stateIo load post-callback must restore presentableVSyncTick alongside currentVSyncTick.
            {
                PS2Runtime loaded;
                t.IsTrue(loaded.memory().initialize(), "loaded runtime memory initialize should succeed");
                std::vector<uint8_t> rdram(PS2_RAM_SIZE, 0u);
                R5900Context dummyCtx{};
                dummyCtx.pc = kVSyncCbMainPc;
                loaded.eeScheduler().reset(rdram.data(), dummyCtx);

                ps2x::state::Archive in(savedSchedulerState.data(), savedSchedulerState.size());
                loaded.eeScheduler().stateIo(in);
                bool loadedBusy = true;
                t.Equals(loaded.eeScheduler().currentVSyncTick(), expectedTick,
                         "stateIo load should restore currentVSyncTick");
                t.Equals(loaded.eeScheduler().presentableVSyncTick(&loadedBusy), expectedTick,
                         "stateIo load should restore presentableVSyncTick");
                t.IsTrue(!loadedBusy, "post-callback stateIo load should not report busy callback");
            }
        });

        tc.Run("GSVulkanBackend PresentWithCommit and PresentGpuWithCommit guard FBP 70 and FBP 0 fallback", [](TestCase &t)
        {
            auto vkOwned = GSVulkanBackend::CreateIfAvailable();
            if (!vkOwned)
                return;

            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            PS2Memory mem;
            t.IsTrue(mem.initialize(), "memory initialize should succeed");
            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), &mem.gs(), &mem.gsRegMutex());
            GSVulkanBackend *vk = vkOwned.get();
            gs.setRasterBackend(std::move(vkOwned));
            gs.setRenderScale(4u, GSScaleMode::Sample);

            gs.writeRegister(GS_REG_SCISSOR_1,
                             (639ull << 16u) | (223ull << 48u));

            // Paint both FBP 0 and FBP 70 non-black.
            gs.writeRegister(GS_REG_FRAME_1, makeFrame(0u, 10u, GS_PSM_CT32, 0u));
            t.IsTrue(gs.clearFramebufferContext(0u, 0x8030D050u), "clear FBP 0 green should succeed");
            gs.writeRegister(GS_REG_FRAME_1, makeFrame(70u, 10u, GS_PSM_CT32, 0u));
            t.IsTrue(gs.clearFramebufferContext(0u, 0x8030D050u), "clear FBP 70 green should succeed");

            // 1. Direct PresentWithCommit / PresentGpuWithCommit invoke commit callback on GPU paths
            //    (!mayFallback on FBP 70, and mayFallback + hold on single-CRT FBP 0 with alternate context frame),
            //    while synchronous fallbackToCpu (dual-CRT with FBP 0) returns valid frames directly.
            std::atomic<uint32_t> commitHits{0u};
            auto countCommit = [](void *ctx)
            {
                static_cast<std::atomic<uint32_t> *>(ctx)->fetch_add(1u, std::memory_order_relaxed);
            };

            GSPresentationRequest req70{};
            req70.pmode = makePmode(0u, 1u, 1u, 0u, 0u, 0x80u);
            req70.smode2 = 1ull;
            req70.dispfb2 = makeDispFb(70u, 10u, GS_PSM_CT32, 0u, 0u);
            req70.display2 = makeDisplay(636u, 32u, 3u, 0u, 2559u, 223u);

            const PresentationFrame cpu70 = vk->PresentWithCommit(req70, countCommit, &commitHits);
            t.IsTrue(static_cast<bool>(cpu70), "real GSVulkanBackend PresentWithCommit (FBP 70) must return frame");
            GSGpuFrame gpu70{};
            t.IsTrue(vk->PresentGpuWithCommit(req70, gpu70, countCommit, &commitHits) && static_cast<bool>(gpu70),
                     "real GSVulkanBackend PresentGpuWithCommit (FBP 70) must return GPU frame");

            GSPresentationRequest req0Hold = req70;
            req0Hold.dispfb2 = makeDispFb(0u, 10u, GS_PSM_CT32, 0u, 0u);
            req0Hold.contextFrames[0] = {70u, 10u, GS_PSM_CT32, 0u};
            const PresentationFrame cpu0 = vk->PresentWithCommit(req0Hold, countCommit, &commitHits);
            t.IsTrue(static_cast<bool>(cpu0), "real GSVulkanBackend PresentWithCommit (FBP 0 mayFallback) must return frame");
            GSGpuFrame gpu0{};
            t.IsTrue(vk->PresentGpuWithCommit(req0Hold, gpu0, countCommit, &commitHits) && static_cast<bool>(gpu0),
                     "real GSVulkanBackend PresentGpuWithCommit (FBP 0 mayFallback) must return GPU frame");
            t.Equals(commitHits.load(std::memory_order_relaxed), 4u,
                     "Present[Gpu]WithCommit must invoke commit callback in both !mayFallback and mayFallback+hold paths");

            GSPresentationRequest reqDual = req70;
            reqDual.pmode = 0x3ull;
            reqDual.dispfb1 = makeDispFb(0u, 10u, GS_PSM_CT32, 0u, 0u);
            reqDual.display1 = req70.display2;
            const PresentationFrame cpuDual = vk->PresentWithCommit(reqDual, countCommit, &commitHits);
            t.IsTrue(static_cast<bool>(cpuDual), "real GSVulkanBackend PresentWithCommit (dual CPU fallback) must return frame");
            GSGpuFrame gpuDual{};
            t.IsTrue(vk->PresentGpuWithCommit(reqDual, gpuDual, countCommit, &commitHits) && static_cast<bool>(gpuDual),
                     "real GSVulkanBackend PresentGpuWithCommit (dual CPU fallback) must return GPU frame");
            t.Equals(commitHits.load(std::memory_order_relaxed), 4u,
                     "synchronous fallbackToCpu must return valid frames without firing GPU-queue commit");

            // 2. Real double-buffered EE race against GPU latch: flipping DISPFB2 then immediately clearing
            //    the previous front buffer to black must never leak a black frame into latchHostPresentationFrameGpu.
            auto &regs = mem.gs();
            {
                std::lock_guard<std::mutex> regLock(mem.gsRegMutex());
                regs.pmode = req70.pmode;
                regs.smode2 = req70.smode2;
                regs.dispfb1 = req70.dispfb2;
                regs.display1 = req70.display2;
                regs.dispfb2 = req70.dispfb2;
                regs.display2 = req70.display2;
            }

            std::atomic<bool> stop{false};
            std::atomic<uint64_t> blackFrames{0u};
            std::atomic<uint64_t> latches{0u};
            std::thread ee([&]
            {
                for (int i = 0; i < 60; ++i)
                {
                    const uint32_t nextFront = (i & 1) ? 70u : 0u;
                    const uint32_t oldFront = (i & 1) ? 0u : 70u;
                    gs.writeRegister(GS_REG_FRAME_1, makeFrame(nextFront, 10u, GS_PSM_CT32, 0u));
                    gs.clearFramebufferContext(0u, 0x8030D050u);
                    const uint64_t nextDispfb = makeDispFb(nextFront, 10u, GS_PSM_CT32, 0u, 0u);
                    {
                        std::lock_guard<std::mutex> regLock(mem.gsRegMutex());
                        regs.dispfb1 = nextDispfb;
                        regs.dispfb2 = nextDispfb;
                    }
                    gs.writeRegister(GS_REG_FRAME_1, makeFrame(oldFront, 10u, GS_PSM_CT32, 0u));
                    gs.clearFramebufferContext(0u, 0x80000000u);
                }
                stop.store(true, std::memory_order_release);
            });

            while (!stop.load(std::memory_order_acquire) || latches.load(std::memory_order_acquire) < 30u)
            {
                GSGpuFrame out{};
                const uint64_t tick = latches.fetch_add(1u, std::memory_order_relaxed) + 1u;
                if (gs.latchHostPresentationFrameGpu(0u, out, false, tick) && out.mapped)
                {
                    const uint8_t *px = out.mapped + (size_t(16u) * out.rowPixels + 16u) * 4u;
                    if (px[0] == 0u && px[1] == 0u && px[2] == 0u)
                        blackFrames.fetch_add(1u, std::memory_order_relaxed);
                }
            }
            ee.join();
            t.Equals(blackFrames.load(std::memory_order_acquire), uint64_t{0},
                     "real GSVulkanBackend GPU latch must never present an EE-cleared black frame across DISPFB flip");
            gs.setRasterBackend(nullptr);
        });

        tc.Run("Vulkan HW scale local-to-local transfers preserve unrelated scaled framebuffer", [](TestCase &t)
        {
            auto vk = GSVulkanBackend::CreateIfAvailable();
            if (!vk || !vk->HardwareRasterAvailable())
                return;

            constexpr uint32_t kW = 128u;
            constexpr uint32_t kH = 64u;
            constexpr uint32_t kScale = 4u;
            std::vector<uint8_t> vCpu(PS2_GS_VRAM_SIZE, 0u);
            std::vector<uint8_t> vVk(PS2_GS_VRAM_SIZE, 0u);
            GSCpuBackend cpu;
            cpu.Initialize(vCpu.data(), static_cast<uint32_t>(vCpu.size()));
            vk->Initialize(vVk.data(), static_cast<uint32_t>(vVk.size()));
            vk->SetRenderScale(kScale, GSScaleMode::Hardware);

            auto both = [&](auto &&fn)
            {
                fn(static_cast<GSRasterBackend &>(cpu));
                fn(static_cast<GSRasterBackend &>(*vk));
            };

            // Paint a solid background + diagonal triangle on FBP=0 (128x64, fbw=2) so edge pixels
            // have non-uniform 4x4 subsample blocks in HW raster mode.
            GSPrimitiveBatch clearBg{};
            clearBg.vertexCount = 2u;
            clearBg.state.prim.type = GS_PRIM_SPRITE;
            clearBg.state.context.frame = {0u, 2u, GS_PSM_CT32, 0u};
            clearBg.state.context.zbuf = {100u, GS_PSM_Z16S, true};
            clearBg.state.context.scissor = {0u, kW - 1u, 0u, kH - 1u};
            clearBg.state.context.test = (1ull << 17u);
            clearBg.vertices[0] = {0.0f, 0.0f, 0.0, 16, 32, 96, 0x80, 1.0f, 0.0f, 0.0f, 0, 0, 0};
            clearBg.vertices[1] = {float(kW), float(kH), 0.0, 16, 32, 96, 0x80, 1.0f, 0.0f, 0.0f, 0, 0, 0};

            GSPrimitiveBatch diagTri = clearBg;
            diagTri.vertexCount = 3u;
            diagTri.state.prim.type = GS_PRIM_TRIANGLE;
            diagTri.vertices[0] = {8.0f, 8.0f, 0.0, 220, 48, 32, 0x80, 1.0f, 0.0f, 0.0f, 0, 0, 0};
            diagTri.vertices[1] = {120.0f, 12.0f, 0.0, 220, 48, 32, 0x80, 1.0f, 0.0f, 0.0f, 0, 0, 0};
            diagTri.vertices[2] = {12.0f, 58.0f, 0.0, 220, 48, 32, 0x80, 1.0f, 0.0f, 0.0f, 0, 0, 0};

            both([&](GSRasterBackend &b)
            {
                b.Submit(clearBg);
                b.Submit(diagTri);
            });

            GSPresentationRequest req{};
            req.pmode = makePmode(0u, 1u, 1u, 0u, 0u, 0x80u);
            req.smode2 = 1ull;
            req.dispfb2 = makeDispFb(0u, 2u, GS_PSM_CT32, 0u, 0u);
            req.display2 = makeDisplay(0u, 0u, 0u, 0u, kW - 1u, kH - 1u);

            auto hasNonUniform4x4Block = [&](const PresentationFrame &f) -> bool
            {
                if (f.width != kW * kScale || f.height != kH * kScale)
                    return false;
                for (uint32_t y = 0u; y < kH; ++y)
                {
                    for (uint32_t x = 0u; x < kW; ++x)
                    {
                        const uint8_t *ref = &f.pixels[(size_t(y * kScale) * f.width + x * kScale) * 4u];
                        for (uint32_t sy = 0u; sy < kScale; ++sy)
                            for (uint32_t sx = 0u; sx < kScale; ++sx)
                            {
                                const uint8_t *cur = &f.pixels[(size_t(y * kScale + sy) * f.width + x * kScale + sx) * 4u];
                                if (cur[0] != ref[0] || cur[1] != ref[1] || cur[2] != ref[2])
                                    return true;
                            }
                    }
                }
                return false;
            };

            const PresentationFrame initialFrame = vk->Present(req);
            t.IsTrue(hasNonUniform4x4Block(initialFrame),
                     "initial HW-scaled triangle present must contain sub-pixel 4x edges");

            // A. Same-page block-disjoint doubling blits at bp=0x2000 (Shadow Hearts dialogue font pattern).
            std::vector<uint8_t> tile16(16u * 16u);
            for (uint32_t i = 0u; i < tile16.size(); ++i)
                tile16[i] = static_cast<uint8_t>((i * 7u + 13u) & 0xFFu);

            both([&](GSRasterBackend &b)
            {
                GSTransferCommand up{};
                up.direction = 0u;
                up.bitbltbuf = {0u, 0u, 0u, 0x2000u, 4u, GS_PSM_T8};
                up.trxpos = {0u, 0u, 0u, 0u, 0u};
                up.trxreg = {16u, 16u};
                b.BeginTransfer(up);
                b.UploadImage(tile16.data(), static_cast<uint32_t>(tile16.size()));
            });

            const uint64_t syncsBeforeA = vk->CpuFallbackSyncsForTests();
            struct BlitSpec { uint16_t dsax, dsay, rrw, rrh; };
            const BlitSpec kDoublingBlits[] = {
                {16u, 0u, 16u, 16u},
                {32u, 0u, 32u, 16u},
                {64u, 0u, 64u, 16u},
                {128u, 0u, 128u, 16u},
                {0u, 16u, 256u, 16u},
                {0u, 32u, 256u, 32u},
            };
            both([&](GSRasterBackend &b)
            {
                for (const BlitSpec &bl : kDoublingBlits)
                {
                    GSTransferCommand cp{};
                    cp.direction = 2u;
                    cp.bitbltbuf = {0x2000u, 4u, GS_PSM_T8, 0x2000u, 4u, GS_PSM_T8};
                    cp.trxpos = {0u, 0u, bl.dsax, bl.dsay, 0u};
                    cp.trxreg = {bl.rrw, bl.rrh};
                    b.BeginTransfer(cp);
                }
            });

            const PresentationFrame frameAfterA = vk->Present(req);
            t.Equals(vk->CpuFallbackSyncsForTests(), syncsBeforeA,
                     "block-disjoint same-page doubling blits must stay on GPU without CPU sync");
            t.IsTrue(hasNonUniform4x4Block(frameAfterA),
                     "block-disjoint doubling blits on bp=0x2000 must preserve 4x HW FBP=0");

            std::vector<uint8_t> snapCpuA, snapVkA;
            cpu.SnapshotVram(snapCpuA);
            vk->SnapshotVram(snapVkA);
            t.IsTrue(snapCpuA == snapVkA, "block-disjoint doubling blits must match CPU VRAM");

            // B. Truly block-overlapping copies on unrelated pages must NOT drop FBP=0 back to 1x.
            both([&](GSRasterBackend &b)
            {
                GSTransferCommand up{};
                up.direction = 0u;
                up.bitbltbuf = {0u, 0u, 0u, 0x2200u, 4u, GS_PSM_T8};
                up.trxpos = {0u, 0u, 0u, 0u, 0u};
                up.trxreg = {32u, 32u};
                std::vector<uint8_t> pat(32u * 32u);
                for (size_t i = 0u; i < pat.size(); ++i)
                    pat[i] = static_cast<uint8_t>((i * 11u + 3u) & 0xFFu);
                b.BeginTransfer(up);
                b.UploadImage(pat.data(), static_cast<uint32_t>(pat.size()));
            });

            const uint64_t syncsBeforeB = vk->CpuFallbackSyncsForTests();
            both([&](GSRasterBackend &b)
            {
                GSTransferCommand ov1{};
                ov1.direction = 2u;
                ov1.bitbltbuf = {0x2000u, 4u, GS_PSM_T8, 0x2000u, 4u, GS_PSM_T8};
                ov1.trxpos = {0u, 0u, 8u, 0u, 0u};
                ov1.trxreg = {16u, 16u};
                b.BeginTransfer(ov1);

                GSTransferCommand ov2{};
                ov2.direction = 2u;
                ov2.bitbltbuf = {0x2200u, 4u, GS_PSM_T8, 0x2200u, 4u, GS_PSM_T8};
                ov2.trxpos = {0u, 0u, 4u, 4u, 3u};
                ov2.trxreg = {32u, 32u};
                b.BeginTransfer(ov2);
            });

            const PresentationFrame frameAfterB = vk->Present(req);
            t.IsTrue(vk->CpuFallbackSyncsForTests() > syncsBeforeB,
                     "truly block-overlapping copies must take the CPU overlap fallback");
            t.IsTrue(hasNonUniform4x4Block(frameAfterB),
                     "overlapping local-to-local copies on unrelated pages must preserve 4x HW FBP=0");

            std::vector<uint8_t> snapCpuB, snapVkB;
            cpu.SnapshotVram(snapCpuB);
            vk->SnapshotVram(snapVkB);
            t.IsTrue(snapCpuB == snapVkB, "overlapping local-to-local copies must match CPU VRAM");

            // C. Truly overlapping copy targeting FBP=0 itself must invalidate FBP=0 and present the copied pixels.
            both([&](GSRasterBackend &b)
            {
                GSTransferCommand selfOv{};
                selfOv.direction = 2u;
                selfOv.bitbltbuf = {0u, 2u, GS_PSM_CT32, 0u, 2u, GS_PSM_CT32};
                selfOv.trxpos = {8u, 8u, 16u, 8u, 0u};
                selfOv.trxreg = {16u, 16u};
                b.BeginTransfer(selfOv);
            });

            const PresentationFrame cpuAfterC = cpu.Present(req);
            const PresentationFrame vkAfterC = vk->Present(req);
            t.Equals(vkAfterC.width, kW * kScale, "FBP=0 self-overlap present width must stay 4x");
            t.Equals(vkAfterC.height, kH * kScale, "FBP=0 self-overlap present height must stay 4x");
            t.IsTrue(hasNonUniform4x4Block(vkAfterC),
                     "FBP=0 pages outside page 0 must keep 4x resolution after page 0 self-overlap");
            bool regionMatches = true;
            for (uint32_t y = 8u; y < 24u && regionMatches; ++y)
                for (uint32_t x = 16u; x < 32u && regionMatches; ++x)
                {
                    const size_t cOff = (size_t(y) * cpuAfterC.width + x) * 4u;
                    const size_t vOff = (size_t(y * kScale) * vkAfterC.width + x * kScale) * 4u;
                    if (std::memcmp(&vkAfterC.pixels[vOff], &cpuAfterC.pixels[cOff], 3u) != 0)
                        regionMatches = false;
                }
            t.IsTrue(regionMatches, "overlapping local-to-local copy into display FBP=0 must update presented pixels");

            // D. GSScaleMode::Sample: overlapping local-to-local copy on valid scaled page ZBP=10 must queue
            //    CmdKind::ScaleFill with write barrier before a read-only Z compute draw, while preserving FBP=0 at 4x.
            auto vkSmp = GSVulkanBackend::CreateIfAvailable();
            if (!vkSmp)
                return;
            std::vector<uint8_t> vCpuSmp(PS2_GS_VRAM_SIZE, 0u);
            std::vector<uint8_t> vVkSmp(PS2_GS_VRAM_SIZE, 0u);
            GSCpuBackend cpuSmp;
            cpuSmp.Initialize(vCpuSmp.data(), static_cast<uint32_t>(vCpuSmp.size()));
            vkSmp->Initialize(vVkSmp.data(), static_cast<uint32_t>(vVkSmp.size()));
            vkSmp->SetRenderScale(kScale, GSScaleMode::Sample);

            auto bothSmp = [&](auto &&fn)
            {
                fn(static_cast<GSRasterBackend &>(cpuSmp));
                fn(static_cast<GSRasterBackend &>(*vkSmp));
            };

            GSPrimitiveBatch smpClearFbp20 = clearBg;
            smpClearFbp20.state.context.frame = {20u, 1u, GS_PSM_CT32, 0u};
            smpClearFbp20.state.context.zbuf = {10u, GS_PSM_Z32, false};
            smpClearFbp20.state.context.scissor = {0u, 63u, 0u, 31u};
            smpClearFbp20.state.context.test = (1ull << 16u) | (1ull << 17u); // ZTE, ZTST ALWAYS
            smpClearFbp20.vertices[0] = {0.0f, 0.0f, 100.0, 10, 10, 20, 0x80, 1.0f, 0.0f, 0.0f, 0, 0, 0};
            smpClearFbp20.vertices[1] = {64.0f, 32.0f, 100.0, 10, 10, 20, 0x80, 1.0f, 0.0f, 0.0f, 0, 0, 0};

            GSPrimitiveBatch smpHighZ = smpClearFbp20;
            smpHighZ.state.context.frame = {20u, 1u, GS_PSM_CT32, 0xFFFFFFFFu};
            smpHighZ.vertices[0] = {0.0f, 0.0f, 1000.0, 0, 0, 0, 0, 1.0f, 0.0f, 0.0f, 0, 0, 0};
            smpHighZ.vertices[1] = {16.0f, 16.0f, 1000.0, 0, 0, 0, 0, 1.0f, 0.0f, 0.0f, 0, 0, 0};

            bothSmp([&](GSRasterBackend &b)
            {
                b.Submit(clearBg);
                b.Submit(diagTri);
                b.Submit(smpClearFbp20);
                b.Submit(smpHighZ);
            });

            const PresentationFrame smpInitial0 = vkSmp->Present(req);
            t.IsTrue(hasNonUniform4x4Block(smpInitial0),
                     "initial Sample-scaled triangle present must contain sub-pixel 4x edges");

            bothSmp([&](GSRasterBackend &b)
            {
                GSTransferCommand zOv{};
                zOv.direction = 2u;
                zOv.bitbltbuf = {10u * 32u, 1u, GS_PSM_Z32, 10u * 32u, 1u, GS_PSM_Z32};
                zOv.trxpos = {0u, 0u, 8u, 0u, 0u};
                zOv.trxreg = {16u, 16u};
                b.BeginTransfer(zOv);
            });

            // Read-only Z-test sprite onto FBP=20 reads ZBP=10 without expanding it, exercising ScaleFill barrier.
            GSPrimitiveBatch smpZTest = smpClearFbp20;
            smpZTest.state.context.zbuf = {10u, GS_PSM_Z32, true}; // zmask=true: read-only Z
            smpZTest.state.context.test = (1ull << 16u) | (2ull << 17u); // ZTE, ZTST GEQUAL
            smpZTest.vertices[0] = {0.0f, 0.0f, 500.0, 32, 220, 64, 0x80, 1.0f, 0.0f, 0.0f, 0, 0, 0};
            smpZTest.vertices[1] = {64.0f, 32.0f, 500.0, 32, 220, 64, 0x80, 1.0f, 0.0f, 0.0f, 0, 0, 0};
            bothSmp([&](GSRasterBackend &b) { b.Submit(smpZTest); });

            const PresentationFrame smpAfter0 = vkSmp->Present(req);
            t.IsTrue(hasNonUniform4x4Block(smpAfter0),
                     "Sample-mode scaled FBP=0 must stay 4x across ScaleFill on ZBP=10");

            GSPresentationRequest req20{};
            req20.pmode = makePmode(0u, 1u, 1u, 0u, 0u, 0x80u);
            req20.smode2 = 1ull;
            req20.dispfb2 = makeDispFb(20u, 1u, GS_PSM_CT32, 0u, 0u);
            req20.display2 = makeDisplay(0u, 0u, 0u, 0u, 63u, 63u);
            const PresentationFrame cpuSmp20 = cpuSmp.Present(req20);
            const PresentationFrame vkSmp20 = vkSmp->Present(req20);
            t.Equals(vkSmp20.width, 64u * kScale, "FBP=20 Sample-mode present width must be 4x");
            t.Equals(vkSmp20.height, 64u * kScale, "FBP=20 Sample-mode present height must be 4x");
            bool zReadMatches = true;
            for (uint32_t y = 0u; y < 32u && zReadMatches; ++y)
                for (uint32_t x = 0u; x < 64u && zReadMatches; ++x)
                {
                    const size_t cOff = (size_t(y) * cpuSmp20.width + x) * 4u;
                    const size_t vOff = (size_t(y * kScale) * vkSmp20.width + x * kScale) * 4u;
                    if (std::memcmp(&vkSmp20.pixels[vOff], &cpuSmp20.pixels[cOff], 3u) != 0)
                        zReadMatches = false;
                }
            t.IsTrue(zReadMatches,
                     "read-only Z compute draw after overlapping local-to-local copy must see updated ZBP=10");
        });

        tc.Run("Etapa J depth tracking & dual-path gs_depth_resolve (Z32/Z24/Z16/Z16S, 1x & 4x)", [](TestCase &t)
        {
            struct JReset
            {
                JReset() { ps2post::resetDefaults(); }
                ~JReset() { ps2post::resetDefaults(); }
            } jReset;

            auto vk = GSVulkanBackend::CreateIfAvailable();
            if (!vk)
            {
                std::cout << "  [skip] Vulkan compute unavailable; skipping Etapa J GS depth resolve tests" << std::endl;
                return;
            }

            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            vk->Initialize(vram.data(), static_cast<uint32_t>(vram.size()));

            auto makeSprite = [](uint32_t fbp, uint32_t zbp, uint32_t zpsm, uint64_t testReg, bool zmask,
                                 float x0, float y0, float x1, float y1, double z,
                                 GSDrawTag tag, bool fge, uint8_t fogR, uint8_t fogG, uint8_t fogB,
                                 uint32_t overrideHdId = 0u)
            {
                GSPrimitiveBatch b{};
                b.vertexCount = 2u;
                b.state.context.frame = {fbp, 1u, GS_PSM_CT32, 0u};
                b.state.context.zbuf = {zbp, static_cast<uint8_t>(zpsm), zmask};
                b.state.context.scissor = {0u, 63u, 0u, 63u};
                b.state.context.test = testReg;
                b.state.prim.type = GS_PRIM_SPRITE;
                b.state.prim.fge = fge;
                b.state.fogR = fogR;
                b.state.fogG = fogG;
                b.state.fogB = fogB;
                b.state.drawTag = tag;
                b.state.drawTagExplicit = true;
                b.state.overrideHdId = overrideHdId;
                b.vertices[0] = {x0, y0, z, 64, 64, 64, 0x80, 1.0f, 0.0f, 0.0f, 0, 0, 0};
                b.vertices[1] = {x1, y1, z, 64, 64, 64, 0x80, 1.0f, 0.0f, 0.0f, 0, 0, 0};
                return b;
            };

            GSPresentationRequest req{};
            req.pmode = makePmode(1u, 0u, 0u, 0u, 0u, 0x80u);
            req.smode2 = 0ull;
            req.dispfb1 = makeDispFb(0u, 1u, GS_PSM_CT32, 0u, 0u);
            req.display1 = makeDisplay(0u, 0u, 0u, 0u, 63u, 63u);

            // 1. Regra 1 zero-cost when J options are Off (default).
            vk->Submit(makeSprite(0u, 30u, GS_PSM_Z24, (1ull << 16u) | (2ull << 17u), false,
                                  0.0f, 0.0f, 64.0f, 64.0f, 0x100000, GSDrawTag::Scene, false, 0, 0, 0));
            GSGpuFrame gpu{};
            vk->PresentGpu(req, gpu);
            t.IsTrue(!gpu.depthValid && gpu.depthBuffer == 0u,
                     "Regra 1: PresentGpuWithCommit must not resolve depth when J options are Off");
            const auto tracked1 = vk->LastSceneZTargetForTests();
            t.IsTrue(tracked1.valid && tracked1.zbp == GSInternal::framePageBaseToBlock(30u) &&
                         tracked1.zpsm == GS_PSM_Z24 && tracked1.isReverseZ,
                     "Z target tracking captures Zbp/Zpsm/isReverseZ even when resolution is gated");

            // 2. ZTE=0 && !zmask, Ui/Wing exclusion, Dominant fog preference, and movie bypass.
            vk->Reset();
            ps2post::ao.store(static_cast<int>(ps2post::AoMode::Medium));
            // ZTE=0, ZTST=ALWAYS (bit17=1), !zmask -> writes Z, isReverseZ=false.
            vk->Submit(makeSprite(0u, 40u, GS_PSM_Z24, (1ull << 17u), false,
                                  0.0f, 0.0f, 64.0f, 64.0f, 0x400000, GSDrawTag::Scene, true, 64, 128, 192));
            // Tiny blended flash without Z write and distinct fog -> loses to Z-writing scene fog.
            vk->Submit(makeSprite(0u, 40u, GS_PSM_Z24, (1ull << 17u), true,
                                  0.0f, 0.0f, 4.0f, 4.0f, 0x400000, GSDrawTag::Scene, true, 255, 0, 0));
            // UI & widescreen wing with !zmask must NOT hijack sceneZTarget.
            vk->Submit(makeSprite(0u, 80u, GS_PSM_Z32, (1ull << 16u) | (1ull << 17u), false,
                                  0.0f, 0.0f, 64.0f, 64.0f, 0x1000, GSDrawTag::Ui, false, 0, 0, 0));
            vk->Submit(makeSprite(0u, 120u, GS_PSM_Z32, (1ull << 16u) | (1ull << 17u), false,
                                  0.0f, 0.0f, 64.0f, 64.0f, 0x1000, GSDrawTag::Background, false, 0, 0, 0, 777u));
            vk->PresentGpu(req, gpu);
            const auto tracked2 = vk->LastSceneZTargetForTests();
            t.IsTrue(tracked2.valid && tracked2.zbp == GSInternal::framePageBaseToBlock(40u) && !tracked2.isReverseZ,
                     "ZTE=0 && !zmask captured (isReverseZ=false) while Ui and widescreen wing draws are excluded");
            t.IsTrue(gpu.depthValid && gpu.depthBuffer != 0u && gpu.depthWidth == 64u && gpu.depthHeight == 64u,
                     "Active J resolves depth buffer at 1x");
            t.IsTrue(gpu.fogEnabled && std::fabs(gpu.fogB - (192.0f / 255.0f)) < 0.02f && gpu.fogR < 0.35f,
                     "Dominant Z-writing fog color wins over small non-Z flash");

            GSPresentationRequest movieReq = req;
            movieReq.movie = true;
            vk->PresentGpu(movieReq, gpu);
            t.IsTrue(!gpu.depthValid && !gpu.fogEnabled && gpu.bgSceneKey == 0u,
                     "Movie frames bypass depth resolve, fog, and bgSceneKey");

            // 3. Z32, Z24, Z16, Z16S (even x=2 & odd x=10 addrHalf16) readback verification at 1x, 4x Sample, and 4x Hardware.
            struct ZFmtCase
            {
                const char *name;
                uint32_t zpsm;
                double zEven;
                double zOdd;
                float expEven;
                float expOdd;
            };
            const ZFmtCase cases[] = {
                {"Z32",  GS_PSM_Z32,  static_cast<double>(0xA0000000u), static_cast<double>(0x40000000u),
                 static_cast<float>(0xA0000000u) / 4294967295.0f, static_cast<float>(0x40000000u) / 4294967295.0f},
                {"Z24",  GS_PSM_Z24,  static_cast<double>(0xC08040u),   static_cast<double>(0x304020u),
                 static_cast<float>(0xC08040u) / 16777215.0f, static_cast<float>(0x304020u) / 16777215.0f},
                {"Z16",  GS_PSM_Z16,  static_cast<double>(0xA55Au),     static_cast<double>(0x3C3Cu),
                 static_cast<float>(0xA55Au) / 65535.0f, static_cast<float>(0x3C3Cu) / 65535.0f},
                {"Z16S", GS_PSM_Z16S, static_cast<double>(0x9182u),     static_cast<double>(0x4567u),
                 static_cast<float>(0x9182u) / 65535.0f, static_cast<float>(0x4567u) / 65535.0f},
            };
            struct ModeCfg
            {
                const char *label;
                uint32_t scale;
                GSScaleMode mode;
            };
            const ModeCfg modes[] = {
                {"1x", 1u, GSScaleMode::Sample},
                {"4x-Sample", 4u, GSScaleMode::Sample},
                {"4x-Hardware", 4u, GSScaleMode::Hardware},
            };

            for (const ModeCfg &mc : modes)
            {
                if (mc.mode == GSScaleMode::Hardware && !vk->HardwareRasterAvailable())
                    continue;
                for (const ZFmtCase &zc : cases)
                {
                    vk->Reset();
                    vk->SetRenderScale(mc.scale, mc.mode);
                    const uint64_t alwaysZ = (1ull << 16u) | (1ull << 17u);
                    // x=0..8 hits even addrHalf16 (h&1==0); x=8..16 hits odd addrHalf16 (h&1==1).
                    vk->Submit(makeSprite(0u, 32u, zc.zpsm, alwaysZ, false,
                                          0.0f, 0.0f, 8.0f, 16.0f, zc.zEven, GSDrawTag::Scene, false, 0, 0, 0));
                    vk->Submit(makeSprite(0u, 32u, zc.zpsm, alwaysZ, false,
                                          8.0f, 0.0f, 16.0f, 16.0f, zc.zOdd, GSDrawTag::Scene, false, 0, 0, 0));
                    vk->PresentGpu(req, gpu);
                    t.IsTrue(gpu.depthValid && gpu.depthWidth == 64u * mc.scale && gpu.depthHeight == 64u * mc.scale,
                             std::string(mc.label) + " " + zc.name + " depthValid & extent");
                    std::vector<float> resolved;
                    t.IsTrue(readGpuFloatBuffer(vk->HostGpuContext(), gpu.depthBuffer,
                                                size_t(gpu.depthWidth) * gpu.depthHeight, resolved),
                             std::string(mc.label) + " " + zc.name + " GPU readback");
                    const uint32_t ry = 4u * mc.scale;
                    const float gotEven = resolved[size_t(ry) * gpu.depthWidth + (2u * mc.scale)];
                    const float gotOdd = resolved[size_t(ry) * gpu.depthWidth + (10u * mc.scale)];
                    const float tol = (zc.zpsm == GS_PSM_Z32) ? 1e-4f : 5e-5f;
                    t.IsTrue(std::fabs(gotEven - zc.expEven) < tol,
                             std::string(mc.label) + " " + zc.name + " even half-word Z");
                    t.IsTrue(std::fabs(gotOdd - zc.expOdd) < tol,
                             std::string(mc.label) + " " + zc.name + " odd half-word Z");
                }

                // 4. Shared-Z double-buffered snapshot preserved when backbuffer clears shared Z before Present.
                for (int clearKind = 0; clearKind < 2; ++clearKind)
                {
                    vk->Reset();
                    vk->SetRenderScale(mc.scale, mc.mode);
                    vk->PresentGpu(req, gpu); // latches 64x64 present size as in a real frame loop
                    const uint64_t revZ = (1ull << 16u) | (2ull << 17u); // ZTE=1, ZTST=GEQUAL
                    const uint64_t clrZ = (clearKind == 0) ? ((1ull << 16u) | (1ull << 17u)) : 0ull; // ALWAYS or ZTE=0
                    vk->Submit(makeSprite(0u, 40u, GS_PSM_Z16S, revZ, false,
                                          0.0f, 0.0f, 32.0f, 32.0f, static_cast<double>(0x9182u),
                                          GSDrawTag::Scene, false, 0, 0, 0));
                    vk->Submit(makeSprite(32u, 40u, GS_PSM_Z16S, clrZ, false,
                                          0.0f, 0.0f, 64.0f, 64.0f, 0.0,
                                          GSDrawTag::Scene, false, 0, 0, 0));
                    vk->PresentGpu(req, gpu);
                    t.IsTrue(gpu.depthValid && gpu.depthWidth == 64u * mc.scale && gpu.depthHeight == 64u * mc.scale,
                             std::string(mc.label) + " shared-Z snapshot valid (clr=" + std::to_string(clearKind) + ")");
                    std::vector<float> snapDepth;
                    t.IsTrue(readGpuFloatBuffer(vk->HostGpuContext(), gpu.depthBuffer,
                                                size_t(gpu.depthWidth) * gpu.depthHeight, snapDepth),
                             std::string(mc.label) + " shared-Z readback");
                    const float gotSnap = snapDepth[size_t(8u * mc.scale) * gpu.depthWidth + (8u * mc.scale)];
                    const float expSnap = static_cast<float>(0x9182u) / 65535.0f;
                    t.IsTrue(std::fabs(gotSnap - expSnap) < 5e-5f,
                             std::string(mc.label) + " shared-Z preserved before clear (clr=" + std::to_string(clearKind) + ")");
                }

                // 5. Off-screen staleBlocks on an active depth page must not drop clean HW depthImage blocks.
                if (mc.mode == GSScaleMode::Hardware)
                {
                    vk->Reset();
                    vk->SetRenderScale(mc.scale, mc.mode);
                    GSPresentationRequest req96 = req;
                    req96.dispfb1 = makeDispFb(0u, 2u, GS_PSM_CT32, 0u, 0u);
                    req96.display1 = makeDisplay(0u, 0u, 0u, 0u, 95u, 63u);
                    GSPrimitiveBatch sp96 = makeSprite(0u, 40u, GS_PSM_Z16S, (1ull << 16u) | (1ull << 17u), false,
                                                       0.0f, 0.0f, 96.0f, 64.0f, static_cast<double>(0x9182u),
                                                       GSDrawTag::Scene, false, 0, 0, 0);
                    sp96.state.context.frame.fbw = 2u;
                    sp96.state.context.scissor = {0u, 95u, 0u, 63u};
                    vk->Submit(sp96);
                    GSTransferCommand offUp{};
                    offUp.direction = 0u;
                    offUp.bitbltbuf = {0u, 0u, 0u, 40u * 32u, 2u, GS_PSM_Z16S};
                    offUp.trxpos = {0u, 0u, 96u, 0u, 0u};
                    offUp.trxreg = {16u, 8u};
                    std::vector<uint8_t> zeros(16u * 8u * 2u, 0u);
                    vk->BeginTransfer(offUp);
                    vk->UploadImage(zeros.data(), static_cast<uint32_t>(zeros.size()));
                    vk->PresentGpu(req96, gpu);
                    t.IsTrue(gpu.depthValid && gpu.depthWidth == 96u * mc.scale && gpu.depthHeight == 64u * mc.scale,
                             "4x-Hardware offscreen-stale Z16S depth valid");
                    std::vector<float> z96;
                    t.IsTrue(readGpuFloatBuffer(vk->HostGpuContext(), gpu.depthBuffer,
                                                size_t(gpu.depthWidth) * gpu.depthHeight, z96),
                             "4x-Hardware offscreen-stale Z16S readback");
                    const float gotOn = z96[size_t(8u * mc.scale) * gpu.depthWidth + (72u * mc.scale)];
                    const float expOn = static_cast<float>(0x9182u) / 65535.0f;
                    t.IsTrue(std::fabs(gotOn - expOn) < 5e-5f,
                             "4x-Hardware offscreen staleBlocks preserve on-screen page 41 HW depth");

                    // 6. On-screen partial staleBlocks drop a page from depthImage and must flush newer Z to scalePool.
                    vk->Reset();
                    vk->SetRenderScale(mc.scale, mc.mode);
                    vk->Submit(sp96);
                    GSTransferCommand onUp{};
                    onUp.direction = 0u;
                    onUp.bitbltbuf = {0u, 0u, 0u, 40u * 32u, 2u, GS_PSM_Z16S};
                    onUp.trxpos = {0u, 0u, 16u, 8u, 0u};
                    onUp.trxreg = {16u, 8u};
                    std::vector<uint8_t> zerosOn(16u * 8u * 2u, 0u);
                    vk->BeginTransfer(onUp);
                    vk->UploadImage(zerosOn.data(), static_cast<uint32_t>(zerosOn.size()));
                    vk->PresentGpu(req96, gpu);
                    t.IsTrue(gpu.depthValid && gpu.depthWidth == 96u * mc.scale && gpu.depthHeight == 64u * mc.scale,
                             "4x-Hardware on-screen partial staleBlocks Z16S depth valid");
                    std::vector<float> zOnStale;
                    t.IsTrue(readGpuFloatBuffer(vk->HostGpuContext(), gpu.depthBuffer,
                                                size_t(gpu.depthWidth) * gpu.depthHeight, zOnStale),
                             "4x-Hardware on-screen partial staleBlocks Z16S readback");
                    const float gotFlushed = zOnStale[size_t(24u * mc.scale) * gpu.depthWidth + (40u * mc.scale)];
                    t.IsTrue(std::fabs(gotFlushed - expOn) < 5e-5f,
                             "4x-Hardware on-screen stale page 40 flushes newer Z to scalePool instead of dropping to zero");
                }
            }
        });

        tc.Run("Vulkan HW deferred LoadClut flushes before 1x fallback draw and before VRAM overwrite", [](TestCase &t)
        {
            auto vk = GSVulkanBackend::CreateIfAvailable();
            if (!vk || !vk->HardwareRasterAvailable())
                return;

            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            vk->Initialize(vram.data(), static_cast<uint32_t>(vram.size()));
            vk->SetRenderScale(2u, GSScaleMode::Hardware);

            constexpr uint32_t kFbp = 0u;
            constexpr uint32_t kClutAPage = 10u; // block 320
            constexpr uint32_t kClutBPage = 11u; // block 352
            constexpr uint32_t kTexPage = 12u;   // block 384

            auto uploadClut = [&](uint32_t cbp, uint32_t colorRgba)
            {
                std::vector<uint32_t> entries(16u, colorRgba);
                GSTransferCommand tr{};
                tr.direction = 0u;
                tr.bitbltbuf = {0u, 0u, 0u, cbp, 1u, GS_PSM_CT32};
                tr.trxpos = {0u, 0u, 0u, 0u, 0u};
                tr.trxreg = {8u, 2u};
                vk->BeginTransfer(tr);
                vk->UploadImage(reinterpret_cast<const uint8_t *>(entries.data()),
                                static_cast<uint32_t>(entries.size() * sizeof(uint32_t)));
            };

            // Upload 16x16 PSMT4 texture where every pixel has index 1 (0x11 per byte).
            {
                std::vector<uint8_t> tex(16u * 16u / 2u, 0x11u);
                GSTransferCommand tr{};
                tr.direction = 0u;
                tr.bitbltbuf = {0u, 0u, 0u, kTexPage * 32u, 1u, GS_PSM_T4};
                tr.trxpos = {0u, 0u, 0u, 0u, 0u};
                tr.trxreg = {16u, 16u};
                vk->BeginTransfer(tr);
                vk->UploadImage(tex.data(), static_cast<uint32_t>(tex.size()));
            }

            const uint32_t kRed = 0x800000F0u;
            const uint32_t kGreen = 0x8000F000u;
            const uint32_t kBlue = 0x80F00000u;
            uploadClut(kClutAPage * 32u, kRed);
            uploadClut(kClutBPage * 32u, kGreen);

            auto makeIndexedSprite = [&](uint32_t fbp, float x0, float y0, float x1, float y1,
                                         uint32_t cbp, uint32_t cld, uint64_t colclamp)
            {
                GSPrimitiveBatch b{};
                b.vertexCount = 2u;
                b.state.prim.type = GS_PRIM_SPRITE;
                b.state.prim.tme = true;
                b.state.prim.fst = true;
                b.state.colclamp = colclamp;
                b.state.context.frame = {fbp, 1u, GS_PSM_CT32, 0u};
                b.state.context.zbuf = {100u, GS_PSM_Z16S, true};
                b.state.context.scissor = {0u, 63u, 0u, 63u};
                b.state.context.test = (1ull << 17u);
                b.state.context.tex0.tbp0 = kTexPage * 32u;
                b.state.context.tex0.tbw = 1u;
                b.state.context.tex0.psm = GS_PSM_T4;
                b.state.context.tex0.tw = 4u;
                b.state.context.tex0.th = 4u;
                b.state.context.tex0.tcc = 1u;
                b.state.context.tex0.tfx = 1u; // decal
                b.state.context.tex0.cbp = cbp;
                b.state.context.tex0.cpsm = GS_PSM_CT32;
                b.state.context.tex0.csm = 0u;
                b.state.context.tex0.csa = 0u;
                b.state.context.tex0.cld = cld;
                b.state.textureWidth = 16u;
                b.state.textureHeight = 16u;
                b.vertices[0] = {x0, y0, 0.0, 0x80, 0x80, 0x80, 0x80, 1.0f, 0.0f, 0.0f, 0u, 0u, 0};
                b.vertices[1] = {x1, y1, 0.0, 0x80, 0x80, 0x80, 0x80, 1.0f, 0.0f, 0.0f, 16u * 16u, 16u * 16u, 0};
                return b;
            };

            // (1) Load CLUT A (red) and draw a normal HW sprite at x=[0,16).
            GSTex0Reg tex0A{};
            tex0A.psm = GS_PSM_T4;
            tex0A.cbp = kClutAPage * 32u;
            tex0A.cpsm = GS_PSM_CT32;
            tex0A.cld = 1u;
            vk->LoadClut(tex0A, GSTexClutReg{});
            vk->Submit(makeIndexedSprite(kFbp, 0.0f, 0.0f, 16.0f, 16.0f, kClutAPage * 32u, 1u, 1u));

            // Now defer LoadClut B (green) and immediately draw an indexed sprite via 1x compute fallback (colclamp=0).
            GSTex0Reg tex0B = tex0A;
            tex0B.cbp = kClutBPage * 32u;
            vk->LoadClut(tex0B, GSTexClutReg{});
            vk->Submit(makeIndexedSprite(kFbp, 16.0f, 0.0f, 32.0f, 16.0f, kClutBPage * 32u, 0u, 0u));

            GSPresentationRequest req{};
            req.pmode = makePmode(0u, 1u, 1u, 0u, 0u, 0x80u);
            req.smode2 = 1ull;
            req.dispfb2 = makeDispFb(kFbp, 1u, GS_PSM_CT32, 0u, 0u);
            req.display2 = makeDisplay(0u, 0u, 0u, 0u, 63u, 63u);

            const PresentationFrame f1 = vk->Present(req);
            t.IsTrue(f1.width >= 64u && f1.height >= 64u, "deferred LoadClut 1x-fallback frame valid");
            const uint32_t s1 = f1.width / 64u;
            const uint8_t *pxA = &f1.pixels[(size_t(8u * s1) * f1.width + 8u * s1) * 4u];
            const uint8_t *pxB = &f1.pixels[(size_t(8u * s1) * f1.width + 24u * s1) * 4u];
            t.IsTrue(pxA[0] > 200u && pxA[1] < 32u, "first HW sprite uses CLUT A (red)");
            t.IsTrue(pxB[1] > 200u && pxB[0] < 32u, "1x fallback sprite sees deferred CLUT B (green), not stale CLUT A");

            // (2) Upload CLUT C (blue) at page 11, defer LoadClut C, then overwrite page 11 via a solid draw BEFORE
            // any indexed draw consumes CLUT C; the subsequent indexed draw must still see blue.
            uploadClut(kClutBPage * 32u, kBlue);
            vk->LoadClut(tex0B, GSTexClutReg{});

            GSPrimitiveBatch overwriteClut{};
            overwriteClut.vertexCount = 2u;
            overwriteClut.state.prim.type = GS_PRIM_SPRITE;
            overwriteClut.state.colclamp = 1u;
            overwriteClut.state.context.frame = {kClutBPage, 1u, GS_PSM_CT32, 0u};
            overwriteClut.state.context.zbuf = {100u, GS_PSM_Z16S, true};
            overwriteClut.state.context.scissor = {0u, 63u, 0u, 63u};
            overwriteClut.state.context.test = (1ull << 17u);
            overwriteClut.vertices[0] = {0.0f, 0.0f, 0.0, 0, 0, 0, 0x80, 1.0f, 0.0f, 0.0f, 0u, 0u, 0};
            overwriteClut.vertices[1] = {64.0f, 32.0f, 0.0, 0, 0, 0, 0x80, 1.0f, 0.0f, 0.0f, 0u, 0u, 0};
            vk->Submit(overwriteClut);

            vk->Submit(makeIndexedSprite(kFbp, 32.0f, 0.0f, 48.0f, 16.0f, kClutBPage * 32u, 0u, 1u));
            const PresentationFrame f2 = vk->Present(req);
            const uint32_t s2 = f2.width / 64u;
            const uint8_t *pxC = &f2.pixels[(size_t(8u * s2) * f2.width + 40u * s2) * 4u];
            t.IsTrue(pxC[2] > 200u && pxC[0] < 32u && pxC[1] < 32u,
                     "deferred LoadClut flushes before a batch overwrites CLUT VRAM pages");

            // (3) Savestate load clears m_fbpSceneState / m_zOwners; verify 1-slot caches are invalidated
            //     so a subsequent draw to the same fbpBlock/zbp does not dereference freed map nodes.
            std::vector<uint8_t> vkState;
            {
                ps2x::state::Archive saveAr(vkState);
                vk->stateIo(saveAr);
            }
            {
                ps2x::state::Archive loadAr(vkState.data(), vkState.size());
                vk->stateIo(loadAr);
            }
            vk->Submit(makeIndexedSprite(kFbp, 0.0f, 16.0f, 16.0f, 32.0f, kClutBPage * 32u, 0u, 1u));
            const PresentationFrame f3 = vk->Present(req);
            t.IsTrue(f3.width >= 64u && f3.height >= 64u,
                     "draw to same FBP/ZBP after GSVulkanBackend::stateIo load succeeds safely");
        });

        tc.Run("GS MTGS async GIF/SIGNAL parity and non-Vulkan HostGpuContext destructor safety", [](TestCase &t)
        {
            struct FakeGpuBackend final : GSRasterBackend
            {
                GSCpuBackend m_inner;
                const GSHostGpuContext *HostGpuContext() const override
                {
                    static const GSHostGpuContext kDummy{};
                    return &kDummy;
                }
                void Initialize(uint8_t *vram, uint32_t vramSize) override { m_inner.Initialize(vram, vramSize); }
                void Reset() override { m_inner.Reset(); }
                void Submit(const GSPrimitiveBatch &batch) override { m_inner.Submit(batch); }
                void LoadClut(const GSTex0Reg &tex0, const GSTexClutReg &texclut) override { m_inner.LoadClut(tex0, texclut); }
                void BeginTransfer(const GSTransferCommand &command) override { m_inner.BeginTransfer(command); }
                void UploadImage(const uint8_t *data, uint32_t sizeBytes) override { m_inner.UploadImage(data, sizeBytes); }
                void Flush() override { m_inner.Flush(); }
                void TextureFlush() override { m_inner.TextureFlush(); }
                void Sync(GSSyncReason reason) override { m_inner.Sync(reason); }
                PresentationFrame Present(const GSPresentationRequest &request) override { return m_inner.Present(request); }
                bool ClearFramebuffer(const GSContext &context, uint32_t rgba) override { return m_inner.ClearFramebuffer(context, rgba); }
                uint32_t ConsumeLocalToHostBytes(uint8_t *dst, uint32_t maxBytes) override { return m_inner.ConsumeLocalToHostBytes(dst, maxBytes); }
                uint32_t ReadVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y) const override { return m_inner.ReadVram(psm, base, bw, x, y); }
                void WriteVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y, uint32_t value) override { m_inner.WriteVram(psm, base, bw, x, y, value); }
                void SnapshotVram(std::vector<uint8_t> &out) const override { m_inner.SnapshotVram(out); }
                GSTransferSnapshot GetTransferSnapshot() const override { return m_inner.GetTransferSnapshot(); }
            };

            std::vector<uint8_t> vramSync(PS2_GS_VRAM_SIZE, 0u);
            std::vector<uint8_t> vramAsync(PS2_GS_VRAM_SIZE, 0u);
            GSRegisters regsSync{};
            GSRegisters regsAsync{};
            std::mutex mtxSync;
            std::mutex mtxAsync;

            GS gsSync;
            gsSync.init(vramSync.data(), static_cast<uint32_t>(vramSync.size()), &regsSync, &mtxSync);

            // Build a packed A+D GIF packet setting SIGNAL, FINISH, LABEL.
            std::vector<uint8_t> sigPkt;
            appendU64(sigPkt, makeGifTag(3u, GIF_FMT_PACKED, 1u, true));
            appendU64(sigPkt, 0x0Eull);
            appendGifAd(sigPkt, (0xFFFFFFFFull << 32) | 0x12345678ull, GS_REG_SIGNAL);
            appendGifAd(sigPkt, 1ull, GS_REG_FINISH);
            appendGifAd(sigPkt, (0xFFFFFFFFull << 32) | 0xCAFEBABEull, GS_REG_LABEL);

            const uint64_t bitblt = (1ull << 16) | (1ull << 48);
            const uint64_t trxpos = 0ull;
            const uint64_t trxreg = (2ull << 0) | (2ull << 32);
            const uint64_t trxdir = 0ull;
            const uint8_t pixels[16] = {
                0x11, 0x22, 0x33, 0x80, 0x44, 0x55, 0x66, 0x80,
                0x77, 0x88, 0x99, 0x80, 0xAA, 0xBB, 0xCC, 0x80,
            };

            gsSync.processGIFPacket(sigPkt.data(), static_cast<uint32_t>(sigPkt.size()));
            gsSync.uploadImageNative(bitblt, trxpos, trxreg, trxdir, pixels, sizeof(pixels));
            t.IsTrue(gsSync.processNativePackedGIFPacket(sigPkt.data(), static_cast<uint32_t>(sigPkt.size())),
                     "sync processNativePackedGIFPacket succeeds");

            {
                // Intentionally destroy gsAsync without calling setRasterBackend(nullptr):
                // ~GS() must stop and join GsAsyncWorker before m_backend is destroyed.
                GS gsAsync;
                gsAsync.init(vramAsync.data(), static_cast<uint32_t>(vramAsync.size()), &regsAsync, &mtxAsync);
                gsAsync.setRasterBackend(std::make_unique<FakeGpuBackend>());

                gsAsync.processGIFPacket(sigPkt.data(), static_cast<uint32_t>(sigPkt.size()));
                // SIGNAL/FINISH/LABEL must be immediately visible on GameThread even before draining the worker.
                t.Equals(regsAsync.siglblid, regsSync.siglblid, "MTGS async SIGNAL/LABEL updates privRegs synchronously");
                t.Equals(regsAsync.csr & 0x3ull, regsSync.csr & 0x3ull, "MTGS async SIGNAL/FINISH sets CSR bits synchronously");

                gsAsync.uploadImageNative(bitblt, trxpos, trxreg, trxdir, pixels, sizeof(pixels));
                t.IsTrue(gsAsync.processNativePackedGIFPacket(sigPkt.data(), static_cast<uint32_t>(sigPkt.size())),
                         "MTGS async processNativePackedGIFPacket validates and enqueues");
                t.IsFalse(gsAsync.processNativePackedGIFPacket(pixels, 4u),
                          "MTGS async processNativePackedGIFPacket rejects short packet synchronously");

                // Drain via ReadVram and verify uploaded pixels match sync exactly.
                for (uint32_t y = 0u; y < 2u; ++y)
                    for (uint32_t x = 0u; x < 2u; ++x)
                        t.Equals(gsAsync.ReadVram(GS_PSM_CT32, 0u, 1u, x, y),
                                 gsSync.ReadVram(GS_PSM_CT32, 0u, 1u, x, y),
                                 "MTGS async uploadImageNative matches sync VRAM");
            }

            // Verify FIFO-ordered committed display state prevents presenting an uncommitted DISPFB flip:
            // Frame 1 committed on FBP 0 (green); GameThread then mutates live dispfb2 to FBP 70 (black)
            // WITHOUT calling notifyDisplayFbp(70*32) yet -> Present must still show committed FBP 0 (green).
            {
                std::vector<uint8_t> vramC(PS2_GS_VRAM_SIZE, 0u);
                GSRegisters regsC{};
                std::mutex mtxC;
                regsC.pmode = makePmode(0u, 1u, 1u, 0u, 0u, 0x80u);
                regsC.smode2 = 1ull;
                regsC.dispfb2 = makeDispFb(0u, 10u, GS_PSM_CT32, 0u, 0u);
                regsC.display2 = makeDisplay(0u, 0u, 0u, 0u, 63u, 63u);

                GS gsC;
                gsC.init(vramC.data(), static_cast<uint32_t>(vramC.size()), &regsC, &mtxC);
                gsC.setRasterBackend(std::make_unique<FakeGpuBackend>());
                gsC.writeRegister(GS_REG_SCISSOR_1, (63ull << 16u) | (63ull << 48u));
                gsC.writeRegister(GS_REG_FRAME_1, makeFrame(0u, 10u, GS_PSM_CT32, 0u));
                t.IsTrue(gsC.clearFramebufferContext(0u, 0x8000E000u), "clear FBP 0 green");
                gsC.writeRegister(GS_REG_FRAME_1, makeFrame(70u, 10u, GS_PSM_CT32, 0u));
                t.IsTrue(gsC.clearFramebufferContext(0u, 0x800000E0u), "clear FBP 70 red");

                // Commit FBP 0 via notifyDisplayFbp and drain so committedDisp points to FBP 0.
                gsC.notifyDisplayFbp(0u);
                (void)gsC.ReadVram(GS_PSM_CT32, 0u, 10u, 0u, 0u); // drains worker

                // Simulate GameThread flipping live dispfb2 to FBP 70 before worker processes FBP 70's commit.
                {
                    std::lock_guard<std::mutex> lk(mtxC);
                    regsC.dispfb2 = makeDispFb(70u, 10u, GS_PSM_CT32, 0u, 0u);
                }
                gsC.latchHostPresentationFrame(0u, false, 1u);
                std::vector<uint8_t> px;
                uint32_t w = 0u, h = 0u;
                t.IsTrue(gsC.copyLatchedHostPresentationFrame(px, w, h) && w >= 64u && h >= 64u,
                         "MTGS committed display latch succeeds");
                const uint8_t *p1 = &px[(size_t(8u) * w + 8u) * 4u];
                t.IsTrue(p1[1] > 180u && p1[0] < 32u,
                         "MTGS Present stays on committed FBP 0 (green) until FBP 70 notifyDisplayFbp completes");

                // Now commit FBP 70 via notifyDisplayFbp, drain, and verify Present flips to FBP 70 (red).
                gsC.notifyDisplayFbp(70u * 32u);
                (void)gsC.ReadVram(GS_PSM_CT32, 70u * 32u, 10u, 0u, 0u);
                gsC.latchHostPresentationFrame(0u, false, 2u);
                t.IsTrue(gsC.copyLatchedHostPresentationFrame(px, w, h) && w >= 64u && h >= 64u,
                         "MTGS committed display latch after FBP 70 commit succeeds");
                const uint8_t *p2 = &px[(size_t(8u) * w + 8u) * 4u];
                t.IsTrue(p2[0] > 180u && p2[1] < 32u,
                         "MTGS Present advances to FBP 70 (red) once notifyDisplayFbp completes in order");
            }
        });

        tc.Run("GSMem WriteHostUploadRect and DecodeTextureRectToRgba32 parity across all 13 PSMs", [](TestCase &t)
        {
            std::array<uint32_t, 256> pal{};
            for (uint32_t i = 0; i < 256u; ++i)
                pal[i] = 0x80000000u | (i << 16u) | ((255u - i) << 8u) | ((i * 37u) & 0xFFu);

            const uint8_t psms[] = {
                GS_PSM_CT32, GS_PSM_CT24, GS_PSM_CT16, GS_PSM_CT16S,
                GS_PSM_T8, GS_PSM_T4, GS_PSM_T8H, GS_PSM_T4HL, GS_PSM_T4HH,
                GS_PSM_Z32, GS_PSM_Z24, GS_PSM_Z16, GS_PSM_Z16S
            };
            uint32_t rng = 0x13579BDFu;
            auto nextByte = [&]() -> uint8_t {
                rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
                return static_cast<uint8_t>(rng);
            };
            std::vector<uint8_t> refVram(PS2_GS_VRAM_SIZE), fastVram(PS2_GS_VRAM_SIZE);
            GSCpuBackend refBackend;
            refBackend.Initialize(refVram.data(), static_cast<uint32_t>(refVram.size()));
            for (uint8_t psm : psms)
            {
                for (int mode = 0; mode < 2; ++mode) // 0: odd startPx + outChangedPx, 1: even startPx + nullptr (2x P4 fast path)
                {
                    for (size_t i = 0; i < 65536u; ++i)
                        refVram[i] = fastVram[i] = nextByte();
                    const uint32_t bp = 31u, bw = 4u, dsax = 57u, dsay = 29u, rrw = 141u, rrh = 39u;
                    const uint32_t startPx = (mode == 0) ? 19u : 0u;
                    const uint32_t chunkPx = rrw * rrh - startPx;
                    std::vector<uint8_t> payload(chunkPx * 4u);
                    for (auto &b : payload) b = nextByte();

                    for (uint32_t i = 0, col = startPx % rrw, y = dsay + (startPx / rrw); i < chunkPx; ++i)
                    {
                        uint32_t v = 0u;
                        if (psm == GS_PSM_CT32 || psm == GS_PSM_Z32) std::memcpy(&v, &payload[i * 4u], 4u);
                        else if (psm == GS_PSM_CT24 || psm == GS_PSM_Z24) v = payload[i * 3u] | (payload[i * 3u + 1u] << 8u) | (payload[i * 3u + 2u] << 16u);
                        else if (psm == GS_PSM_CT16 || psm == GS_PSM_CT16S || psm == GS_PSM_Z16 || psm == GS_PSM_Z16S) { uint16_t s = 0; std::memcpy(&s, &payload[i * 2u], 2u); v = s; }
                        else if (psm == GS_PSM_T8 || psm == GS_PSM_T8H) v = payload[i];
                        else { uint8_t b = payload[i >> 1u]; v = (i & 1u) ? ((b >> 4u) & 0xFu) : (b & 0xFu); }
                        refBackend.WriteVram(psm, bp, bw, dsax + col, y, v);
                        if (++col == rrw) { col = 0; ++y; }
                    }
                    uint32_t changed1 = 0u, changed2 = 0u;
                    const bool d1 = GSMem::WriteHostUploadRect(fastVram.data(), psm, bp, bw, dsax, dsay, rrw, rrh, startPx, chunkPx, payload.data(), mode == 0 ? &changed1 : nullptr);
                    t.IsTrue(d1, "first WriteHostUploadRect marks dirty");
                    t.IsTrue(fastVram == refVram, "WriteHostUploadRect matches per-pixel WriteVram");
                    const bool d2 = GSMem::WriteHostUploadRect(fastVram.data(), psm, bp, bw, dsax, dsay, rrw, rrh, startPx, chunkPx, payload.data(), mode == 0 ? &changed2 : nullptr);
                    t.IsFalse(d2, "identical re-upload is clean");
                    if (mode == 0)
                        t.Equals(changed2, 0u, "identical re-upload reports 0 changed pixels");
                }
                std::vector<uint8_t> gotRgba(static_cast<size_t>(141u) * 39u * 4u);
                const bool indexed = (psm == GS_PSM_T8 || psm == GS_PSM_T8H || psm == GS_PSM_T4 || psm == GS_PSM_T4HL || psm == GS_PSM_T4HH);
                t.IsTrue(GSMem::DecodeTextureRectToRgba32(fastVram.data(), psm, 31u, 4u, 57u, 29u, 141u, 39u, indexed ? pal.data() : nullptr, gotRgba.data()),
                         "DecodeTextureRectToRgba32 succeeds");
                bool allMatch = true;
                for (uint32_t dy = 0; dy < 39u && allMatch; ++dy)
                {
                    for (uint32_t dx = 0; dx < 141u; ++dx)
                    {
                        const uint32_t raw = GSMem::ReadTextureDirect(fastVram.data(), psm, 31u, 4u, 57u + dx, 29u + dy);
                        uint32_t expRgba = 0u;
                        if (indexed) expRgba = pal[raw & ((psm == GS_PSM_T4 || psm == GS_PSM_T4HL || psm == GS_PSM_T4HH) ? 0xFu : 0xFFu)];
                        else if (psm == GS_PSM_CT32 || psm == GS_PSM_Z32) expRgba = raw;
                        else if (psm == GS_PSM_CT24 || psm == GS_PSM_Z24) expRgba = raw & 0x00FFFFFFu;
                        else expRgba = (((raw >> 0u) & 0x1Fu) << 3u) | ((((raw >> 5u) & 0x1Fu) << 3u) << 8u) | ((((raw >> 10u) & 0x1Fu) << 3u) << 16u) | ((((raw >> 15u) & 1u) << 7u) << 24u);
                        uint32_t got = 0u;
                        std::memcpy(&got, &gotRgba[(static_cast<size_t>(dy) * 141u + dx) * 4u], 4u);
                        if (got != expRgba) { allMatch = false; break; }
                    }
                }
                t.IsTrue(allMatch, "DecodeTextureRectToRgba32 matches ReadTextureDirect for every pixel");
            }
        });

        tc.Run("GSVulkanBackend REGION_CLAMP/REGION_REPEAT texBlockExtent prevents false page wraparound splits", [](TestCase &t)
        {
            auto hw = GSVulkanBackend::CreateIfAvailable();
            if (!hw || !hw->HardwareRasterAvailable())
                return;
            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            hw->Initialize(vram.data(), static_cast<uint32_t>(vram.size()));
            hw->SetRenderScale(2u, GSScaleMode::Hardware);

            // Busin 0 pattern: fbp=64 (pages 64..175), texture at tbp0=0x3000 (page 384), TEX0 1024x1024
            // clamped to 512x448 via REGION_CLAMP (pages 384..495, disjoint from fbp=64).
            const uint32_t kTexColor = 0x80336699u;
            std::vector<uint8_t> fill(512u * 448u * 4u);
            for (size_t i = 0; i < fill.size(); i += 4u)
                std::memcpy(&fill[i], &kTexColor, 4u);
            GSTransferCommand tr{};
            tr.direction = 0u;
            tr.bitbltbuf = {0u, 0u, 0u, 0x3000u, 8u, GS_PSM_CT32};
            tr.trxpos = {0u, 0u, 0u, 0u, 0u};
            tr.trxreg = {512u, 448u};
            hw->BeginTransfer(tr);
            hw->UploadImage(fill.data(), static_cast<uint32_t>(fill.size()));

            const uint64_t kRegionClamp512x448 =
                2ull | (2ull << 2u) | (511ull << 14u) | (447ull << 34u);
            const uint64_t kTestAlways = (1ull << 16u) | (1ull << 17u);
            const uint64_t batchesBefore = hw->RasterBatchesForTests();
            for (int row = 0; row < 14; ++row)
            {
                GSPrimitiveBatch sp{};
                sp.vertexCount = 2u;
                sp.state.prim.type = GS_PRIM_SPRITE;
                sp.state.prim.tme = true;
                sp.state.prim.fst = true;
                sp.state.textureWidth = 1024u;
                sp.state.textureHeight = 1024u;
                sp.state.context.frame = {64u, 8u, GS_PSM_CT32, 0u};
                sp.state.context.zbuf = {0u, GS_PSM_Z16S, true};
                sp.state.context.scissor = {0u, 511u, 0u, 447u};
                sp.state.context.tex0 = {0x3000u, 8u, GS_PSM_CT32, 10u, 10u, 1u, 1u, 0u, 0u, 0u, 0u, 0u};
                sp.state.context.clamp = kRegionClamp512x448;
                sp.state.context.test = kTestAlways;
                const float y0 = static_cast<float>(row * 32);
                const float y1 = static_cast<float>((row + 1) * 32);
                const uint16_t v0 = static_cast<uint16_t>(row * 32 * 16);
                const uint16_t v1 = static_cast<uint16_t>((row + 1) * 32 * 16);
                sp.vertices[0] = {0.0f, y0, 0.0, 128, 128, 128, 128, 1.0f, 0.0f, 0.0f, 0u, v0, 0};
                sp.vertices[1] = {64.0f, y1, 0.0, 128, 128, 128, 128, 1.0f, 0.0f, 0.0f, 64u * 16u, v1, 0};
                hw->Submit(sp);
            }
            // Also verify REGION_REPEAT (mask=31, fix=0 -> 32x32) does not wrap into fbp=64.
            {
                GSPrimitiveBatch sp{};
                sp.vertexCount = 2u;
                sp.state.prim.type = GS_PRIM_SPRITE;
                sp.state.prim.tme = true;
                sp.state.prim.fst = true;
                sp.state.textureWidth = 1024u;
                sp.state.textureHeight = 1024u;
                sp.state.context.frame = {64u, 8u, GS_PSM_CT32, 0u};
                sp.state.context.zbuf = {0u, GS_PSM_Z16S, true};
                sp.state.context.scissor = {0u, 511u, 0u, 447u};
                sp.state.context.tex0 = {0x3000u, 8u, GS_PSM_CT32, 10u, 10u, 1u, 1u, 0u, 0u, 0u, 0u, 0u};
                sp.state.context.clamp = 3ull | (3ull << 2u) | (31ull << 4u) | (31ull << 24u);
                sp.state.context.test = kTestAlways;
                sp.vertices[0] = {64.0f, 0.0f, 0.0, 128, 128, 128, 128, 1.0f, 0.0f, 0.0f, 0, 0, 0};
                sp.vertices[1] = {96.0f, 32.0f, 0.0, 128, 128, 128, 128, 1.0f, 0.0f, 0.0f, 32 * 16, 32 * 16, 0};
                hw->Submit(sp);
            }
            // Also verify triangle path with REGION_CLAMP 512x448 stays in the same batch.
            {
                GSPrimitiveBatch tri{};
                tri.vertexCount = 3u;
                tri.state.prim.type = GS_PRIM_TRIANGLE;
                tri.state.prim.tme = true;
                tri.state.prim.fst = true;
                tri.state.textureWidth = 1024u;
                tri.state.textureHeight = 1024u;
                tri.state.context.frame = {64u, 8u, GS_PSM_CT32, 0u};
                tri.state.context.zbuf = {0u, GS_PSM_Z16S, true};
                tri.state.context.scissor = {0u, 511u, 0u, 447u};
                tri.state.context.tex0 = {0x3000u, 8u, GS_PSM_CT32, 10u, 10u, 1u, 1u, 0u, 0u, 0u, 0u, 0u};
                tri.state.context.clamp = kRegionClamp512x448;
                tri.state.context.test = kTestAlways;
                tri.vertices[0] = {100.0f, 0.0f, 0.0, 128, 128, 128, 128, 1.0f, 0.0f, 0.0f, 0u, 0u, 0};
                tri.vertices[1] = {164.0f, 0.0f, 0.0, 128, 128, 128, 128, 1.0f, 0.0f, 0.0f, 64u * 16u, 0u, 0};
                tri.vertices[2] = {100.0f, 64.0f, 0.0, 128, 128, 128, 128, 1.0f, 0.0f, 0.0f, 0u, 64u * 16u, 0};
                hw->Submit(tri);
            }
            std::vector<uint8_t> snap;
            hw->SnapshotVram(snap);
            t.Equals(hw->RasterBatchesForTests() - batchesBefore, 1ull,
                     "REGION_CLAMP 512x448 and REGION_REPEAT 32x32 on tbp0=0x3000 must stay in 1 batch without wrapping into fbp=64");
            t.Equals(GSMem::ReadTextureDirect(snap.data(), GS_PSM_CT32, 0x800u, 8u, 10u, 10u), kTexColor,
                     "REGION_CLAMP first tile pixel matches source");
            t.Equals(GSMem::ReadTextureDirect(snap.data(), GS_PSM_CT32, 0x800u, 8u, 10u, 420u), kTexColor,
                     "REGION_CLAMP bottom tile pixel matches source");
            t.Equals(GSMem::ReadTextureDirect(snap.data(), GS_PSM_CT32, 0x800u, 8u, 70u, 10u), kTexColor,
                     "REGION_REPEAT tile pixel matches source");
            t.Equals(GSMem::ReadTextureDirect(snap.data(), GS_PSM_CT32, 0x800u, 8u, 110u, 10u), kTexColor,
                     "REGION_CLAMP triangle pixel matches source");
        });

        tc.Run("GSVulkanBackend direct scaled HW target Local->Local copy and sampling preserves RTT", [](TestCase &t)
        {
            auto hw = GSVulkanBackend::CreateIfAvailable();
            if (!hw || !hw->HardwareRasterAvailable())
                return;
            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            hw->Initialize(vram.data(), static_cast<uint32_t>(vram.size()));
            hw->SetRenderScale(2u, GSScaleMode::Hardware);

            const uint64_t kTestAlways = (1ull << 16u) | (1ull << 17u);
            // Busin 0 exact REGION_CLAMP encoding: MAXU=512 (0x200), MAXV=448 (0x1C0) on 512x448 tbw=8 buffer.
            const uint64_t kRegionClamp512x448 =
                2ull | (2ull << 2u) | (512ull << 14u) | (448ull << 34u);

            // 1. Draw solid red background + green rectangle into fbp=64 (512x448, fbw=8, CT32).
            auto drawSolid = [&](uint32_t fbp, float x0, float y0, float x1, float y1, uint8_t r, uint8_t g, uint8_t b, uint8_t a) {
                GSPrimitiveBatch sp{};
                sp.vertexCount = 2u;
                sp.state.prim.type = GS_PRIM_SPRITE;
                sp.state.context.frame = {fbp, 8u, GS_PSM_CT32, 0u};
                sp.state.context.zbuf = {0u, GS_PSM_Z16S, true};
                sp.state.context.scissor = {0u, 511u, 0u, 447u};
                sp.state.context.test = kTestAlways;
                sp.vertices[0] = {x0, y0, 0.0, r, g, b, a, 1.0f, 0.0f, 0.0f, 0u, 0u, 0};
                sp.vertices[1] = {x1, y1, 0.0, r, g, b, a, 1.0f, 0.0f, 0.0f, 0u, 0u, 0};
                hw->Submit(sp);
            };
            drawSolid(64u, 0.0f, 0.0f, 512.0f, 448.0f, 0xCCu, 0x22u, 0x11u, 0x80u);
            drawSolid(64u, 64.0f, 32.0f, 192.0f, 160.0f, 0x10u, 0xDDu, 0x30u, 0x80u);
            // Draw a sharp diagonal triangle (200,100)-(264,100)-(200,164) so 2x subpixels on the diagonal differ.
            {
                GSPrimitiveBatch tri{};
                tri.vertexCount = 3u;
                tri.state.prim.type = GS_PRIM_TRIANGLE;
                tri.state.context.frame = {64u, 8u, GS_PSM_CT32, 0u};
                tri.state.context.zbuf = {0u, GS_PSM_Z16S, true};
                tri.state.context.scissor = {0u, 511u, 0u, 447u};
                tri.state.context.test = kTestAlways;
                tri.vertices[0] = {200.0f, 100.0f, 0.0, 0xF0u, 0xF0u, 0x10u, 0x80u, 1.0f, 0.0f, 0.0f, 0u, 0u, 0};
                tri.vertices[1] = {264.0f, 100.0f, 0.0, 0xF0u, 0xF0u, 0x10u, 0x80u, 1.0f, 0.0f, 0.0f, 0u, 0u, 0};
                tri.vertices[2] = {200.0f, 164.0f, 0.0, 0xF0u, 0xF0u, 0x10u, 0x80u, 1.0f, 0.0f, 0.0f, 0u, 0u, 0};
                hw->Submit(tri);
            }

            // 2. Busin 0 Form B linear whole-page Local->Local copy: 4 chunks of sbw=dbw=1, 64x896 (28 pages each)
            // from fbp=64 (block 0x800, pages 64..175) to tbp=0x3000 (pages 384..495).
            for (uint32_t chunk = 0u; chunk < 4u; ++chunk)
            {
                GSTransferCommand cp{};
                cp.direction = 2u;
                cp.bitbltbuf = {0x800u + chunk * 28u * 32u, 1u, GS_PSM_CT32,
                                0x3000u + chunk * 28u * 32u, 1u, GS_PSM_CT32};
                cp.trxpos = {0u, 0u, 0u, 0u, 0u};
                cp.trxreg = {64u, 896u};
                hw->BeginTransfer(cp);
            }

            // 3. Overwrite fbp=64 with blue, then sample 0x3000 directly back onto fbp=64 via sprites.
            drawSolid(64u, 0.0f, 0.0f, 512.0f, 448.0f, 0x10u, 0x20u, 0xEEu, 0x80u);
            for (int row = 0; row < 14; ++row)
            {
                GSPrimitiveBatch sp{};
                sp.vertexCount = 2u;
                sp.state.prim.type = GS_PRIM_SPRITE;
                sp.state.prim.tme = true;
                sp.state.prim.fst = true;
                sp.state.textureWidth = 1024u;
                sp.state.textureHeight = 1024u;
                sp.state.context.frame = {64u, 8u, GS_PSM_CT32, 0u};
                sp.state.context.zbuf = {0u, GS_PSM_Z16S, true};
                sp.state.context.scissor = {0u, 511u, 0u, 447u};
                sp.state.context.tex0 = {0x3000u, 8u, GS_PSM_CT32, 10u, 10u, 1u, 1u, 0u, 0u, 0u, 0u, 0u};
                sp.state.context.clamp = kRegionClamp512x448;
                sp.state.context.test = kTestAlways;
                const float y0 = static_cast<float>(row * 32);
                const float y1 = static_cast<float>((row + 1) * 32);
                const uint16_t v0 = static_cast<uint16_t>(row * 32 * 16);
                const uint16_t v1 = static_cast<uint16_t>((row + 1) * 32 * 16);
                sp.vertices[0] = {0.0f, y0, 0.0, 128, 128, 128, 128, 1.0f, 0.0f, 0.0f, 0u, v0, 0};
                sp.vertices[1] = {512.0f, y1, 0.0, 128, 128, 128, 128, 1.0f, 0.0f, 0.0f, 512u * 16u, v1, 0};
                hw->Submit(sp);
            }

            // 4. Verify 2x Present preserves subpixel diagonal sharpness (would be identical 2x2 blocks if reduced to 1x).
            GSPresentationRequest req{};
            req.pmode = (1ull << 1) | (1ull << 2) | (0x80ull << 8);
            req.smode2 = 1ull;
            req.dispfb2 = 64ull | (8ull << 9) | (uint64_t(GS_PSM_CT32) << 15);
            req.display2 = 636ull | (32ull << 12) | (4ull << 23) | (2559ull << 32) | (447ull << 44);
            const PresentationFrame pf = hw->Present(req);
            t.IsTrue(pf && pf.width == 1024u && pf.height == 896u,
                     "2x Present after direct target copy+sample produces 1024x896 frame");
            if (pf && pf.width == 1024u && pf.height == 896u)
            {
                bool sawSubpixelEdge = false;
                for (uint32_t y = 104u; y < 160u && !sawSubpixelEdge; ++y)
                {
                    for (uint32_t x = 204u; x < 260u; ++x)
                    {
                        const uint8_t *tl = &pf.pixels[(size_t(y * 2u) * pf.width + x * 2u) * 4u];
                        const uint8_t *br = &pf.pixels[(size_t(y * 2u + 1u) * pf.width + x * 2u + 1u) * 4u];
                        if (tl[1] > 200u && br[1] < 80u)
                        {
                            sawSubpixelEdge = true;
                            break;
                        }
                    }
                }
                t.IsTrue(sawSubpixelEdge,
                         "Direct scaled target copy+sample must preserve 2x subpixel diagonal edge without 1x reduction");
            }

            // 5. Verify 1x VRAM snapshot reflects both copied 0x3000 and sampled-back fbp=64.
            std::vector<uint8_t> snap;
            hw->SnapshotVram(snap);
            const uint32_t kRed = 0x801122CCu;
            const uint32_t kGreen = 0x8030DD10u;
            t.Equals(GSMem::ReadTextureDirect(snap.data(), GS_PSM_CT32, 0x3000u, 8u, 10u, 10u), kRed,
                     "Form B HwCopyColor destination red pixel coherent in 1x VRAM snapshot");
            t.Equals(GSMem::ReadTextureDirect(snap.data(), GS_PSM_CT32, 0x3000u, 8u, 100u, 80u), kGreen,
                     "Form B HwCopyColor destination green pixel coherent in 1x VRAM snapshot");
            t.Equals(GSMem::ReadTextureDirect(snap.data(), GS_PSM_CT32, 0x800u, 8u, 10u, 10u), kRed,
                     "Direct target sampled red pixel matches original RTT");
            t.Equals(GSMem::ReadTextureDirect(snap.data(), GS_PSM_CT32, 0x800u, 8u, 100u, 80u), kGreen,
                     "Direct target sampled green pixel matches original RTT");
            t.Equals(GSMem::ReadTextureDirect(snap.data(), GS_PSM_CT32, 0x800u, 8u, 400u, 400u), kRed,
                     "Direct target sampled bottom-right red pixel matches original RTT");

            // 6. Form A 2D rect copy + linear sampling + 5th-target eviction pressure (4 cached targets read in one batch).
            auto drawSolid1 = [&](uint32_t fbp, uint8_t r, uint8_t g, uint8_t b) {
                GSPrimitiveBatch sp{};
                sp.vertexCount = 2u;
                sp.state.prim.type = GS_PRIM_SPRITE;
                sp.state.context.frame = {fbp, 1u, GS_PSM_CT32, 0u};
                sp.state.context.zbuf = {0u, GS_PSM_Z16S, true};
                sp.state.context.scissor = {0u, 63u, 0u, 31u};
                sp.state.context.test = kTestAlways;
                sp.vertices[0] = {0.0f, 0.0f, 0.0, r, g, b, 0x80u, 1.0f, 0.0f, 0.0f, 0u, 0u, 0};
                sp.vertices[1] = {64.0f, 32.0f, 0.0, r, g, b, 0x80u, 1.0f, 0.0f, 0.0f, 0u, 0u, 0};
                hw->Submit(sp);
            };
            // Populate 4 distinct color target slots (pages 10, 12, 14, 16).
            drawSolid1(10u, 0xA0u, 0x10u, 0x20u);
            drawSolid1(12u, 0x10u, 0xB0u, 0x20u);
            drawSolid1(14u, 0x10u, 0x20u, 0xC0u);
            // Form A 2D copy from page 14 -> page 16 (64x32, sbw=dbw=1, aligned).
            {
                GSTransferCommand cpA{};
                cpA.direction = 2u;
                cpA.bitbltbuf = {14u * 32u, 1u, GS_PSM_CT32, 16u * 32u, 1u, GS_PSM_CT32};
                cpA.trxpos = {0u, 0u, 0u, 0u, 0u};
                cpA.trxreg = {64u, 32u};
                hw->BeginTransfer(cpA);
            }
            // Sample all 4 cached targets in a single batch writing to 5th target (page 18), with linear=true.
            const uint32_t srcPages[4] = {10u, 12u, 14u, 16u};
            for (int k = 0; k < 4; ++k)
            {
                GSPrimitiveBatch sp{};
                sp.vertexCount = 2u;
                sp.state.prim.type = GS_PRIM_SPRITE;
                sp.state.prim.tme = true;
                sp.state.prim.fst = true;
                sp.state.linearFilter = true;
                sp.state.textureWidth = 64u;
                sp.state.textureHeight = 32u;
                sp.state.context.frame = {18u, 1u, GS_PSM_CT32, 0u};
                sp.state.context.zbuf = {0u, GS_PSM_Z16S, true};
                sp.state.context.scissor = {0u, 63u, 0u, 31u};
                sp.state.context.tex0 = {srcPages[k] * 32u, 1u, GS_PSM_CT32, 6u, 5u, 1u, 1u, 0u, 0u, 0u, 0u, 0u};
                sp.state.context.clamp = 5ull;
                sp.state.context.test = kTestAlways;
                const float x0 = static_cast<float>(k * 16);
                sp.vertices[0] = {x0, 0.0f, 0.0, 128, 128, 128, 128, 1.0f, 0.0f, 0.0f, 0u, 0u, 0};
                sp.vertices[1] = {x0 + 16.0f, 32.0f, 0.0, 128, 128, 128, 128, 1.0f, 0.0f, 0.0f, 64u * 16u, 32u * 16u, 0};
                hw->Submit(sp);
            }
            std::vector<uint8_t> snap2;
            hw->SnapshotVram(snap2);
            t.Equals(GSMem::ReadTextureDirect(snap2.data(), GS_PSM_CT32, 18u * 32u, 1u, 8u, 16u), 0x802010A0u,
                     "5th target draw 0 (from target slot 10) must not drop under 4-slot pressure");
            t.Equals(GSMem::ReadTextureDirect(snap2.data(), GS_PSM_CT32, 18u * 32u, 1u, 24u, 16u), 0x8020B010u,
                     "5th target draw 1 (from target slot 12) must not drop under 4-slot pressure");
            t.Equals(GSMem::ReadTextureDirect(snap2.data(), GS_PSM_CT32, 18u * 32u, 1u, 40u, 16u), 0x80C02010u,
                     "5th target draw 2 (from target slot 14) must not drop under 4-slot pressure");
            t.Equals(GSMem::ReadTextureDirect(snap2.data(), GS_PSM_CT32, 18u * 32u, 1u, 56u, 16u), 0x80C02010u,
                     "5th target draw 3 (Form A copied target slot 16) must not drop under 4-slot pressure");
        });

        tc.Run("GSVulkanBackend hwTexLastValid fast-path invalidates on sub-rect upload", [](TestCase &t)
        {
            auto hw = GSVulkanBackend::CreateIfAvailable();
            if (!hw || !hw->HardwareRasterAvailable())
                return;
            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            hw->Initialize(vram.data(), static_cast<uint32_t>(vram.size()));
            hw->SetRenderScale(2u, GSScaleMode::Hardware);
            hw->SetTextureFilter(GSTexFilter::Bilinear, 1u);

            constexpr uint32_t kTexTbp = 0x1000u;
            constexpr uint32_t kRed = 0x801020E0u;
            constexpr uint32_t kGreen = 0x8020D010u;
            constexpr uint32_t kBlue = 0x80E02010u;
            const uint64_t kTestAlways = (1ull << 16u) | (1ull << 17u);

            auto uploadSub32 = [&](uint16_t dsax, uint16_t dsay, uint32_t color) {
                GSTransferCommand tr{};
                tr.direction = 0u;
                tr.bitbltbuf = {0u, 1u, GS_PSM_CT32, kTexTbp, 1u, GS_PSM_CT32};
                tr.trxpos = {0u, 0u, dsax, dsay, 0u};
                tr.trxreg = {32u, 32u};
                hw->BeginTransfer(tr);
                std::vector<uint32_t> px(32u * 32u, color);
                hw->UploadImage(reinterpret_cast<const uint8_t *>(px.data()), static_cast<uint32_t>(px.size() * 4u));
            };
            auto drawSub = [&](float x0, float y0, uint16_t u0, uint16_t v0) {
                GSPrimitiveBatch sp{};
                sp.vertexCount = 2u;
                sp.state.prim.type = GS_PRIM_SPRITE;
                sp.state.prim.tme = true;
                sp.state.prim.fst = true;
                sp.state.linearFilter = true; // bypasses deferred CT32 staging so !staging fast-path executes
                sp.state.textureWidth = 64u;
                sp.state.textureHeight = 64u;
                sp.state.context.frame = {0u, 1u, GS_PSM_CT32, 0u};
                sp.state.context.zbuf = {0u, GS_PSM_Z16S, true};
                sp.state.context.scissor = {0u, 63u, 0u, 63u};
                sp.state.context.tex0 = {kTexTbp, 1u, GS_PSM_CT32, 6u, 6u, 1u, 1u, 0u, 0u, 0u, 0u, 0u};
                sp.state.context.clamp = 5ull; // CLAMP both U/V
                sp.state.context.test = kTestAlways;
                sp.vertices[0] = {x0, y0, 0.0, 128, 128, 128, 128, 1.0f, 0.0f, 0.0f,
                                  static_cast<uint16_t>(u0 * 16u), static_cast<uint16_t>(v0 * 16u), 0};
                sp.vertices[1] = {x0 + 32.0f, y0 + 32.0f, 0.0, 128, 128, 128, 128, 1.0f, 0.0f, 0.0f,
                                  static_cast<uint16_t>((u0 + 32u) * 16u), static_cast<uint16_t>((v0 + 32u) * 16u), 0};
                hw->Submit(sp);
            };

            uploadSub32(0u, 0u, kRed);
            drawSub(0.0f, 0.0f, 0u, 0u);  // populates m_hwTexLastValid (!staging, single sub-rect at 0,0)
            drawSub(0.0f, 32.0f, 0u, 0u); // hits m_hwTexLastValid fast-path (uvFitsSingle == true)
            drawSub(32.0f, 0.0f, 32u, 0u); // UV outside single sub-rect -> uvFitsSingle == false (must sample 0, not red)
            std::vector<uint8_t> snapBefore;
            hw->SnapshotVram(snapBefore);
            t.Equals(GSMem::ReadTextureDirect(snapBefore.data(), GS_PSM_CT32, 0u, 1u, 48u, 16u), 0u,
                     "Draw outside single uploaded sub-rect must not hit uvFitsSingle fast-path");

            uploadSub32(32u, 0u, kGreen); // bumps m_hdUploadRectsGen and adds second sub-rect
            drawSub(32.0f, 0.0f, 32u, 0u);
            uploadSub32(0u, 0u, kBlue); // overwrites first sub-rect
            drawSub(32.0f, 32.0f, 0u, 0u);

            std::vector<uint8_t> snap;
            hw->SnapshotVram(snap);
            t.Equals(GSMem::ReadTextureDirect(snap.data(), GS_PSM_CT32, 0u, 1u, 16u, 16u), kRed,
                     "First draw samples initial red sub-rect");
            t.Equals(GSMem::ReadTextureDirect(snap.data(), GS_PSM_CT32, 0u, 1u, 16u, 48u), kRed,
                     "Second consecutive draw via hwTexLastValid fast-path matches red sub-rect");
            t.Equals(GSMem::ReadTextureDirect(snap.data(), GS_PSM_CT32, 0u, 1u, 48u, 16u), kGreen,
                     "Draw after second sub-rect upload invalidates fast-path and samples green");
            t.Equals(GSMem::ReadTextureDirect(snap.data(), GS_PSM_CT32, 0u, 1u, 48u, 48u), kBlue,
                     "Draw after overwriting sub-rect samples updated blue");
        });

        tc.Run("GSVulkanBackend specialized kTexKind/kPrimKind pipelines, hoisted sprite UV and redraw strip", [](TestCase &t)
        {
            auto hwOwned = GSVulkanBackend::CreateIfAvailable();
            if (!hwOwned || !hwOwned->HardwareRasterAvailable())
                return;

            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            GSRegisters regs{};
            regs.pmode = 0x1ull;
            regs.dispfb1 = 0ull | (1ull << 9u) | (static_cast<uint64_t>(GS_PSM_CT32) << 15u);
            regs.display1 = (3ull << 23u) | ((64ull * 4ull - 1ull) << 32u) | (63ull << 44u);
            regs.smode2 = 0x3ull;

            GSVulkanBackend *hw = static_cast<GSVulkanBackend *>(hwOwned.get());
            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), &regs);
            gs.setRasterBackend(std::move(hwOwned));
            hw->SetRenderScale(2u, GSScaleMode::Hardware);

            const uint64_t kTestAlways = (1ull << 16u) | (1ull << 17u);
            constexpr uint32_t kRed = 0x801020E0u;
            constexpr uint32_t kGreen = 0x8020D010u;
            constexpr uint32_t kBlue = 0x80E02010u;
            constexpr uint32_t kYellow = 0x8010E0E0u;

            // 1. Render 4 distinct 32x32 quadrants into color target page 10 (64x64, CT32) -> direct HW target source.
            auto drawSolid = [&](uint32_t fbp, float x0, float y0, float x1, float y1, uint32_t rgba) {
                GSPrimitiveBatch sp{};
                sp.vertexCount = 2u;
                sp.state.prim.type = GS_PRIM_SPRITE;
                sp.state.context.frame = {fbp, 1u, GS_PSM_CT32, 0u};
                sp.state.context.zbuf = {0u, GS_PSM_Z16S, true};
                sp.state.context.scissor = {0u, 63u, 0u, 63u};
                sp.state.context.test = kTestAlways;
                const uint8_t r = static_cast<uint8_t>(rgba & 0xFFu);
                const uint8_t g = static_cast<uint8_t>((rgba >> 8u) & 0xFFu);
                const uint8_t b = static_cast<uint8_t>((rgba >> 16u) & 0xFFu);
                const uint8_t a = static_cast<uint8_t>((rgba >> 24u) & 0xFFu);
                sp.vertices[0] = {x0, y0, 0.0, r, g, b, a, 1.0f, 0.0f, 0.0f, 0u, 0u, 0};
                sp.vertices[1] = {x1, y1, 0.0, r, g, b, a, 1.0f, 0.0f, 0.0f, 0u, 0u, 0};
                hw->Submit(sp);
            };
            drawSolid(10u, 0.0f, 0.0f, 32.0f, 32.0f, kRed);
            drawSolid(10u, 32.0f, 0.0f, 64.0f, 32.0f, kGreen);
            drawSolid(10u, 0.0f, 32.0f, 32.0f, 64.0f, kBlue);
            drawSolid(10u, 32.0f, 32.0f, 64.0f, 64.0f, kYellow);

            // 2. Sample direct target (kTexKind=3) via scissor-cropped sprite (kPrimKind=2, hoisted vTex.xy)
            //    and triangle (kPrimKind=1) under both Nearest and Bilinear filters (canonicalPipeKey filter collapse).
            const GSTexFilter filters[2] = {GSTexFilter::Nearest, GSTexFilter::Bilinear};
            for (int fi = 0; fi < 2; ++fi)
            {
                hw->SetTextureFilter(filters[fi], 1u);
                const uint32_t dstPage = (fi == 0) ? 20u : 22u;
                drawSolid(dstPage, 0.0f, 0.0f, 64.0f, 64.0f, 0x80000000u);

                // Cropped sprite spanning x=[-8..56], y=[-8..56] clipped to scissor [8..47]x[8..47]:
                // unclippedY0=-8 != drawY0=8; pixel (12,12) maps to UV (20,20) -> kRed; (40,40) -> UV (48,48) -> kYellow.
                GSPrimitiveBatch sp{};
                sp.vertexCount = 2u;
                sp.state.prim.type = GS_PRIM_SPRITE;
                sp.state.prim.tme = true;
                sp.state.prim.fst = true;
                sp.state.linearFilter = (fi == 1);
                sp.state.textureWidth = 64u;
                sp.state.textureHeight = 64u;
                sp.state.context.frame = {dstPage, 1u, GS_PSM_CT32, 0u};
                sp.state.context.zbuf = {0u, GS_PSM_Z16S, true};
                sp.state.context.scissor = {8u, 47u, 8u, 47u};
                sp.state.context.tex0 = {10u * 32u, 1u, GS_PSM_CT32, 6u, 6u, 1u, 1u, 0u, 0u, 0u, 0u, 0u};
                sp.state.context.clamp = 5ull;
                sp.state.context.test = kTestAlways;
                sp.vertices[0] = {-8.0f, -8.0f, 0.0, 128, 128, 128, 128, 1.0f, 0.0f, 0.0f, 0u, 0u, 0};
                sp.vertices[1] = {56.0f, 56.0f, 0.0, 128, 128, 128, 128, 1.0f, 0.0f, 0.0f, 64u * 16u, 64u * 16u, 0};
                hw->Submit(sp);

                // Direct target triangle (kTexKind=3, kPrimKind=1) into [48..63]x[0..31] sampling bottom-left kBlue.
                GSPrimitiveBatch tri{};
                tri.vertexCount = 3u;
                tri.state.prim.type = GS_PRIM_TRIANGLE;
                tri.state.prim.tme = true;
                tri.state.prim.fst = true;
                tri.state.linearFilter = (fi == 1);
                tri.state.textureWidth = 64u;
                tri.state.textureHeight = 64u;
                tri.state.context.frame = {dstPage, 1u, GS_PSM_CT32, 0u};
                tri.state.context.zbuf = {0u, GS_PSM_Z16S, true};
                tri.state.context.scissor = {48u, 63u, 0u, 31u};
                tri.state.context.tex0 = {10u * 32u, 1u, GS_PSM_CT32, 6u, 6u, 1u, 1u, 0u, 0u, 0u, 0u, 0u};
                tri.state.context.clamp = 5ull;
                tri.state.context.test = kTestAlways;
                tri.vertices[0] = {48.0f, 0.0f, 0.0, 128, 128, 128, 128, 1.0f, 0.0f, 0.0f, 4u * 16u, 36u * 16u, 0};
                tri.vertices[1] = {64.0f, 0.0f, 0.0, 128, 128, 128, 128, 1.0f, 0.0f, 0.0f, 24u * 16u, 36u * 16u, 0};
                tri.vertices[2] = {48.0f, 32.0f, 0.0, 128, 128, 128, 128, 1.0f, 0.0f, 0.0f, 4u * 16u, 56u * 16u, 0};
                hw->Submit(tri);

                std::vector<uint8_t> snap;
                hw->SnapshotVram(snap);
                t.Equals(GSMem::ReadTextureDirect(snap.data(), GS_PSM_CT32, dstPage * 32u, 1u, 12u, 12u), kRed,
                         "Cropped DirectTarget sprite hoisted vTex.xy must hit top-left red quadrant");
                t.Equals(GSMem::ReadTextureDirect(snap.data(), GS_PSM_CT32, dstPage * 32u, 1u, 40u, 12u), kGreen,
                         "Cropped DirectTarget sprite hoisted vTex.xy must hit top-right green quadrant");
                t.Equals(GSMem::ReadTextureDirect(snap.data(), GS_PSM_CT32, dstPage * 32u, 1u, 12u, 40u), kBlue,
                         "Cropped DirectTarget sprite hoisted vTex.xy must hit bottom-left blue quadrant");
                t.Equals(GSMem::ReadTextureDirect(snap.data(), GS_PSM_CT32, dstPage * 32u, 1u, 40u, 40u), kYellow,
                         "Cropped DirectTarget sprite hoisted vTex.xy must hit bottom-right yellow quadrant");
                t.Equals(GSMem::ReadTextureDirect(snap.data(), GS_PSM_CT32, dstPage * 32u, 1u, 52u, 8u), kBlue,
                         "DirectTarget triangle specialized kTexKind=3/kPrimKind=1 must sample blue quadrant");
            }

            // 3. PS2 atlas texture (kTexKind=4) captured under SmoothMotion: redraw pipeKey must strip bits 20..24.
            GSTransferCommand tr{};
            tr.direction = 0u;
            tr.bitbltbuf = {0u, 1u, GS_PSM_CT32, 0x1000u, 1u, GS_PSM_CT32};
            tr.trxpos = {0u, 0u, 0u, 0u, 0u};
            tr.trxreg = {32u, 32u};
            hw->BeginTransfer(tr);
            std::vector<uint32_t> atlasPx(32u * 32u, kGreen);
            hw->UploadImage(reinterpret_cast<const uint8_t *>(atlasPx.data()), static_cast<uint32_t>(atlasPx.size() * 4u));

            ps2post::resetDefaults();
            ps2post::smoothMotion.store(true, std::memory_order_relaxed);
            GSPrimitiveBatch atlasTri{};
            atlasTri.vertexCount = 3u;
            atlasTri.state.prim.type = GS_PRIM_TRIANGLE;
            atlasTri.state.prim.tme = true;
            atlasTri.state.prim.fst = true;
            atlasTri.state.linearFilter = true;
            atlasTri.state.textureWidth = 32u;
            atlasTri.state.textureHeight = 32u;
            atlasTri.state.context.frame = {0u, 1u, GS_PSM_CT32, 0u};
            atlasTri.state.context.zbuf = {140u, GS_PSM_Z24, true};
            atlasTri.state.context.scissor = {0u, 63u, 0u, 63u};
            atlasTri.state.context.tex0 = {0x1000u, 1u, GS_PSM_CT32, 5u, 5u, 1u, 1u, 0u, 0u, 0u, 0u, 0u};
            atlasTri.state.context.clamp = 5ull;
            atlasTri.state.context.test = kTestAlways;
            atlasTri.state.drawTag = GSDrawTag::Scene;
            atlasTri.state.drawTagExplicit = true;
            atlasTri.vertices[0] = {4.0f, 4.0f, 0.0, 128, 128, 128, 128, 1.0f, 0.0f, 0.0f, 0u, 0u, 0};
            atlasTri.vertices[1] = {36.0f, 4.0f, 0.0, 128, 128, 128, 128, 1.0f, 0.0f, 0.0f, 32u * 16u, 0u, 0};
            atlasTri.vertices[2] = {4.0f, 36.0f, 0.0, 128, 128, 128, 128, 1.0f, 0.0f, 0.0f, 0u, 32u * 16u, 0};
            hw->Submit(atlasTri);

            GSPrimitiveBatch atlasSp{};
            atlasSp.vertexCount = 2u;
            atlasSp.state.prim.type = GS_PRIM_SPRITE;
            atlasSp.state.prim.tme = true;
            atlasSp.state.prim.fst = true;
            atlasSp.state.linearFilter = true;
            atlasSp.state.textureWidth = 32u;
            atlasSp.state.textureHeight = 32u;
            atlasSp.state.context = atlasTri.state.context;
            atlasSp.state.drawTag = GSDrawTag::Scene;
            atlasSp.state.drawTagExplicit = true;
            atlasSp.vertices[0] = {32.0f, 32.0f, 0.0, 128, 128, 128, 128, 1.0f, 0.0f, 0.0f, 0u, 0u, 0};
            atlasSp.vertices[1] = {60.0f, 60.0f, 0.0, 128, 128, 128, 128, 1.0f, 0.0f, 0.0f, 32u * 16u, 32u * 16u, 0};
            hw->Submit(atlasSp);

            FramePacket pkt{};
            t.IsTrue(gs.latchHostFramePacketGpu(0u, pkt, false, 1ull), "SmoothMotion frame present should succeed");
            t.IsTrue(pkt.redraw != nullptr && pkt.redraw->draws.size() == 2u,
                     "Redraw snapshot should capture textured triangle and sprite");
            if (pkt.redraw)
            {
                for (const auto &rd : pkt.redraw->draws)
                {
                    t.IsTrue(rd.hwKey >= 0, "Redraw draw hwKey must be valid HW pipeline key");
                    t.Equals(rd.hwKey & (gshw::kKeyTexKindMask | gshw::kKeyPrimKindMask), 0,
                             "pushRedrawDrawUnlocked must strip kKeyTexKindMask/kKeyPrimKindMask for generic redraw");
                }
            }
            std::vector<uint8_t> snapAtlas;
            hw->SnapshotVram(snapAtlas);
            t.Equals(GSMem::ReadTextureDirect(snapAtlas.data(), GS_PSM_CT32, 0u, 1u, 10u, 10u), kGreen,
                     "PS2 atlas specialized triangle (kTexKind=4/kPrimKind=1) must render green");
            t.Equals(GSMem::ReadTextureDirect(snapAtlas.data(), GS_PSM_CT32, 0u, 1u, 44u, 44u), kGreen,
                     "PS2 atlas specialized sprite (kTexKind=4/kPrimKind=2) must render green");
            ps2post::resetDefaults();
            gs.setRasterBackend(nullptr);
        });

        tc.Run("GSVulkanBackend direct VkImage present ring and field-mode fallback", [](TestCase &t)
        {
            auto hwOwned = GSVulkanBackend::CreateIfAvailable();
            if (!hwOwned || !hwOwned->HardwareRasterAvailable())
                return;

            std::vector<uint8_t> vram(PS2_GS_VRAM_SIZE, 0u);
            GSRegisters regs{};
            regs.pmode = 0x1ull;
            regs.dispfb1 = 10ull | (1ull << 9u) | (static_cast<uint64_t>(GS_PSM_CT32) << 15u);
            regs.display1 = (3ull << 23u) | ((64ull * 4ull - 1ull) << 32u) | (63ull << 44u);
            regs.smode2 = 0x0ull; // progressive (field == 0)

            GSVulkanBackend *hw = static_cast<GSVulkanBackend *>(hwOwned.get());
            GS gs;
            gs.init(vram.data(), static_cast<uint32_t>(vram.size()), &regs);
            gs.setRasterBackend(std::move(hwOwned));
            hw->SetRenderScale(2u, GSScaleMode::Hardware);

            auto drawRect = [&](uint8_t r, uint8_t g, uint8_t b) {
                GSPrimitiveBatch sp{};
                sp.vertexCount = 2u;
                sp.state.prim.type = GS_PRIM_SPRITE;
                sp.state.context.frame = {10u, 1u, GS_PSM_CT32, 0u};
                sp.state.context.zbuf = {0u, GS_PSM_Z16S, true};
                sp.state.context.scissor = {0u, 63u, 0u, 63u};
                sp.state.context.test = (1ull << 16u) | (1ull << 17u);
                sp.vertices[0] = {0.0f, 0.0f, 0.0, r, g, b, 128, 1.0f, 0.0f, 0.0f, 0u, 0u, 0};
                sp.vertices[1] = {64.0f, 64.0f, 0.0, r, g, b, 128, 1.0f, 0.0f, 0.0f, 0u, 0u, 0};
                hw->Submit(sp);
            };

            GSPresentationRequest req{};
            req.pmode = regs.pmode;
            req.dispfb1 = regs.dispfb1;
            req.display1 = regs.display1;
            req.smode2 = 0ull;

            // Warm target image slot (frame 0 marks slot ready, frame 1+ takes direct VkImage copy ring).
            drawRect(0x10u, 0xE0u, 0x20u);
            GSGpuFrame f0{};
            t.IsTrue(hw->PresentGpu(req, f0) && static_cast<bool>(f0), "First GPU present must succeed");

            drawRect(0x20u, 0xD0u, 0x30u);
            GSGpuFrame f1{};
            t.IsTrue(hw->PresentGpu(req, f1) && static_cast<bool>(f1), "Second GPU present must succeed");
            t.IsTrue(f1.image != 0u && f1.imageView != 0u && f1.buffer == 0u,
                     "Progressive single-CRT all-fresh HW present must take direct VkImage fast path with view");
            t.Equals(f1.width, 128u, "Direct VkImage present width must be 2x");
            t.Equals(f1.height, 128u, "Direct VkImage present height must be 2x");
            t.IsTrue(f1.imageCapW >= f1.width && f1.imageCapH >= f1.height,
                     "Direct VkImage backing capacity must cover frame dimensions");

            drawRect(0x30u, 0xC0u, 0x40u);
            GSGpuFrame f2{};
            t.IsTrue(hw->PresentGpu(req, f2) && static_cast<bool>(f2), "Third GPU present must succeed");
            t.IsTrue(f2.image != 0u && f2.imageView != 0u && f2.buffer == 0u &&
                         f2.image != f1.image && f2.imageView != f1.imageView,
                     "Consecutive direct VkImage presents must alternate 2-slot ping-pong images and views");

            // Consecutive non-overlapping Form-B local->local copies (Busin 0 4-strip pattern) must coalesce cleanly
            // and preserve exact copied RGB pixels on destination FBP.
            {
                auto drawBox = [&](uint32_t fbp, uint32_t fbw, float x0, float y0, float x1, float y1,
                                   uint8_t r, uint8_t g, uint8_t b) {
                    GSPrimitiveBatch sp{};
                    sp.vertexCount = 2u;
                    sp.state.prim.type = GS_PRIM_SPRITE;
                    sp.state.context.frame = {fbp, fbw, GS_PSM_CT32, 0u};
                    sp.state.context.zbuf = {0u, GS_PSM_Z16S, true};
                    sp.state.context.scissor = {0u, 127u, 0u, 63u};
                    sp.state.context.test = (1ull << 16u) | (1ull << 17u);
                    sp.vertices[0] = {x0, y0, 0.0, r, g, b, 128, 1.0f, 0.0f, 0.0f, 0u, 0u, 0};
                    sp.vertices[1] = {x1, y1, 0.0, r, g, b, 128, 1.0f, 0.0f, 0.0f, 0u, 0u, 0};
                    hw->Submit(sp);
                };
                // fbp=20 (block 640, fbw=2 -> 128x64 = 4 pages: 20..23) copied in 2 Form-B strips (pages 20..21 & 22..23) to fbp=30 (block 960).
                drawBox(20u, 2u, 0.0f, 0.0f, 128.0f, 32.0f, 0xAAu, 0x22u, 0x33u);
                drawBox(20u, 2u, 0.0f, 32.0f, 128.0f, 64.0f, 0x22u, 0xBBu, 0x44u);

                auto sendStrip = [&](uint32_t sbp, uint32_t dbp) {
                    GSTransferCommand tc{};
                    tc.direction = 2u;
                    tc.bitbltbuf.sbp = sbp;
                    tc.bitbltbuf.sbw = 1u;
                    tc.bitbltbuf.spsm = GS_PSM_CT32;
                    tc.bitbltbuf.dbp = dbp;
                    tc.bitbltbuf.dbw = 1u;
                    tc.bitbltbuf.dpsm = GS_PSM_CT32;
                    tc.trxpos = {0u, 0u, 0u, 0u, 0u};
                    tc.trxreg = {64u, 64u};
                    hw->BeginTransfer(tc);
                };
                sendStrip(20u * 32u, 30u * 32u);
                sendStrip(22u * 32u, 32u * 32u);

                GSPresentationRequest dstReq{};
                dstReq.pmode = 0x1ull;
                dstReq.dispfb1 = 30ull | (2ull << 9u) | (static_cast<uint64_t>(GS_PSM_CT32) << 15u);
                dstReq.display1 = (3ull << 23u) | ((128ull * 4ull - 1ull) << 32u) | (63ull << 44u);
                dstReq.smode2 = 0ull;
                const PresentationFrame copied = hw->Present(dstReq);
                t.IsTrue(static_cast<bool>(copied) && copied.width == 256u && copied.height == 128u,
                         "Coalesced 2-strip Form-B HwCopyColor present must succeed");
                if (copied && copied.pixels.size() >= 256u * 128u * 4u)
                {
                    const uint8_t *topPx = copied.pixels.data() + (16u * 256u + 64u) * 4u;
                    const uint8_t *botPx = copied.pixels.data() + (96u * 256u + 192u) * 4u;
                    t.Equals(topPx[0], uint8_t{0xAAu}, "Coalesced copy top strip R");
                    t.Equals(topPx[1], uint8_t{0x22u}, "Coalesced copy top strip G");
                    t.Equals(botPx[0], uint8_t{0x22u}, "Coalesced copy bottom strip R");
                    t.Equals(botPx[1], uint8_t{0xBBu}, "Coalesced copy bottom strip G");
                }

                // Reverse-order + horizontal Form-A merge (right half then left half) + overlapping overwrite guard:
                // second overlapping copy over the same dst rect must NOT coalesce out-of-order and must overwrite cleanly.
                drawBox(20u, 2u, 0.0f, 0.0f, 64.0f, 64.0f, 0x11u, 0x44u, 0xEEu);
                drawBox(20u, 2u, 64.0f, 0.0f, 128.0f, 64.0f, 0xEEu, 0x77u, 0x11u);
                auto sendFormA = [&](uint16_t sx, uint16_t sy, uint16_t dx, uint16_t dy, uint16_t rw, uint16_t rh) {
                    GSTransferCommand tc{};
                    tc.direction = 2u;
                    tc.bitbltbuf.sbp = 20u * 32u;
                    tc.bitbltbuf.sbw = 2u;
                    tc.bitbltbuf.spsm = GS_PSM_CT32;
                    tc.bitbltbuf.dbp = 30u * 32u;
                    tc.bitbltbuf.dbw = 2u;
                    tc.bitbltbuf.dpsm = GS_PSM_CT32;
                    tc.trxpos = {sx, sy, dx, dy, 0u};
                    tc.trxreg = {rw, rh};
                    hw->BeginTransfer(tc);
                };
                // Reverse horizontal order (right half first, then left half -> tests b.sx < a.sx horizontal merge).
                sendFormA(64u, 0u, 64u, 0u, 64u, 64u);
                sendFormA(0u, 0u, 0u, 0u, 64u, 64u);
                // Overlapping copy: overwrite right half [64..128, 0..64] with left-half blue [0..64, 0..64].
                sendFormA(0u, 0u, 64u, 0u, 64u, 64u);
                const PresentationFrame ovCopied = hw->Present(dstReq);
                t.IsTrue(static_cast<bool>(ovCopied) && ovCopied.width == 256u && ovCopied.height == 128u,
                         "Reverse horizontal + overlapping HwCopyColor present must succeed");
                if (ovCopied && ovCopied.pixels.size() >= 256u * 128u * 4u)
                {
                    const uint8_t *leftPx = ovCopied.pixels.data() + (64u * 256u + 64u) * 4u;
                    const uint8_t *rightPx = ovCopied.pixels.data() + (64u * 256u + 192u) * 4u;
                    t.Equals(leftPx[0], uint8_t{0x11u}, "Reverse-merged left half R");
                    t.Equals(leftPx[2], uint8_t{0xEEu}, "Reverse-merged left half B");
                    t.Equals(rightPx[0], uint8_t{0x11u}, "Overlapping overwrite right half R");
                    t.Equals(rightPx[2], uint8_t{0xEEu}, "Overlapping overwrite right half B");
                }
            }

            // Interlaced field mode (INT=1, FFMD=0 -> push.field=1) must fall back to gs_present.comp buffer.
            req.smode2 = 1ull;
            GSGpuFrame fField{};
            t.IsTrue(hw->PresentGpu(req, fField) && static_cast<bool>(fField), "Field-mode GPU present must succeed");
            t.IsTrue(fField.image == 0u && fField.buffer != 0u,
                     "Field-mode present must fall back to gs_present.comp buffer");
            req.smode2 = 0ull;

            // Non-opaque SDR swapchain must fall back to gs_present.comp (forces A=0xFF).
            ps2post::swapchainOpaqueAlpha.store(false, std::memory_order_relaxed);
            GSGpuFrame fNonOpaque{};
            t.IsTrue(hw->PresentGpu(req, fNonOpaque) && static_cast<bool>(fNonOpaque), "Non-opaque SDR GPU present must succeed");
            t.IsTrue(fNonOpaque.image == 0u && fNonOpaque.buffer != 0u,
                     "Non-opaque SDR swapchain must fall back to gs_present.comp buffer");
            ps2post::swapchainOpaqueAlpha.store(true, std::memory_order_relaxed);

            // SetRenderScale mid-loop must retire presentImgs via deferred garbage (not destroy synchronously in m_hwRaster)
            // and cleanly re-establish direct VkImage present once scaled back up.
            hw->SetRenderScale(1u, GSScaleMode::Hardware);
            GSGpuFrame f1x{};
            t.IsTrue(hw->PresentGpu(req, f1x) && static_cast<bool>(f1x), "1x GPU present after scale drop must succeed");
            t.IsTrue(f1x.image == 0u && f1x.buffer != 0u, "1x present must use buffer output");
            hw->SetRenderScale(2u, GSScaleMode::Hardware);
            drawRect(0x30u, 0xC0u, 0x40u);
            GSGpuFrame fWarm{};
            t.IsTrue(hw->PresentGpu(req, fWarm) && static_cast<bool>(fWarm), "Warm present after scale restore must succeed");
            drawRect(0x30u, 0xC0u, 0x40u);
            GSGpuFrame fResumed{};
            t.IsTrue(hw->PresentGpu(req, fResumed) && static_cast<bool>(fResumed), "Direct image present after scale restore must succeed");
            t.IsTrue(fResumed.image != 0u && fResumed.buffer == 0u,
                     "Direct VkImage present must resume cleanly after SetRenderScale round-trip");

            // CPU Present() readback must still work identically and read expected RGB pixels.
            req.smode2 = 0ull;
            const PresentationFrame cpuFrame = hw->Present(req);
            t.IsTrue(static_cast<bool>(cpuFrame) && cpuFrame.width == 128u && cpuFrame.height == 128u,
                     "CPU Present() after direct VkImage presents must succeed");
            if (cpuFrame && cpuFrame.pixels.size() >= 128u * 128u * 4u)
            {
                const uint8_t *px = cpuFrame.pixels.data() + (32u * 128u + 32u) * 4u;
                t.Equals(px[0], uint8_t{0x30u}, "CPU readback R must match drawn color");
                t.Equals(px[1], uint8_t{0xC0u}, "CPU readback G must match drawn color");
                t.Equals(px[2], uint8_t{0x40u}, "CPU readback B must match drawn color");
            }
            gs.setRasterBackend(nullptr);
        });
    });
}
