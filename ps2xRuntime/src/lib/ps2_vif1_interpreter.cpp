// Based on Blackline Interactive implementation
#include "runtime/ps2_memory.h"
#include "ps2_prof.h"
#include <cstdlib>
#include <cstring>
#if defined(__SSE2__) || defined(_M_X64)
#include <emmintrin.h>
#endif
#if defined(PS2X_HAS_RECOMP_ENGINE)
#include "vif_vu1/vif1_unpack.hpp"
#endif

enum VIFCmd : uint8_t
{
    VIF_NOP = 0x00,
    VIF_STCYCL = 0x01,
    VIF_OFFSET = 0x02,
    VIF_BASE = 0x03,
    VIF_ITOP = 0x04,
    VIF_STMOD = 0x05,
    VIF_MSKPATH3 = 0x06,
    VIF_MARK = 0x07,
    VIF_FLUSHE = 0x10,
    VIF_FLUSH = 0x11,
    VIF_FLUSHA = 0x13,
    VIF_MSCAL = 0x14,
    VIF_MSCALF = 0x15,
    VIF_MSCNT = 0x17,
    VIF_STMASK = 0x20,
    VIF_STROW = 0x30,
    VIF_STCOL = 0x31,
    VIF_MPG = 0x4A,
    VIF_DIRECT = 0x50,
    VIF_DIRECTHL = 0x51,
};

namespace
{
    constexpr uint8_t kGifFmtImage = 2u;

    uint32_t pendingGifImageQwc(const uint8_t *data, uint32_t sizeBytes)
    {
        if (!data || sizeBytes < 16u)
            return 0u;

        uint32_t offset = 0u;
        while (offset + 16u <= sizeBytes)
        {
            uint64_t tagLo = 0u;
            std::memcpy(&tagLo, data + offset, sizeof(tagLo));
            offset += 16u;

            const uint32_t nloop = static_cast<uint32_t>(tagLo & 0x7FFFu);
            const uint8_t flg = static_cast<uint8_t>((tagLo >> 58) & 0x3u);
            uint32_t nreg = static_cast<uint32_t>((tagLo >> 60) & 0xFu);
            if (nreg == 0u)
                nreg = 16u;

            uint64_t payloadBytes = 0u;
            if (flg == 0u) // PACKED
            {
                payloadBytes = static_cast<uint64_t>(nloop) * nreg * 16ull;
            }
            else if (flg == 1u) // REGLIST, padded to a quadword
            {
                payloadBytes = static_cast<uint64_t>(nloop) * nreg * 8ull;
                payloadBytes = (payloadBytes + 15ull) & ~15ull;
            }
            else if (flg == kGifFmtImage || flg == 3u) // FLG=3 ("disabled" in the GS manual) behaves exactly like IMAGE: NLOOP qwords of image data.
            {
                payloadBytes = static_cast<uint64_t>(nloop) * 16ull;
                const uint64_t availableBytes = sizeBytes - offset;
                if (payloadBytes > availableBytes)
                {
                    return static_cast<uint32_t>((payloadBytes - availableBytes) / 16ull);
                }
            }
            else
            {
                return 0u;
            }

            if (payloadBytes > static_cast<uint64_t>(sizeBytes - offset))
                return 0u;
            offset += static_cast<uint32_t>(payloadBytes);
        }

        return 0u;
    }
}

void PS2Memory::processVIF0Data(uint32_t srcPhys, uint32_t sizeBytes)
{
    if (sizeBytes == 0u || srcPhys >= PS2_RAM_SIZE)
        return;

    const uint64_t requestedEnd = static_cast<uint64_t>(srcPhys) + static_cast<uint64_t>(sizeBytes);
    if (requestedEnd > static_cast<uint64_t>(PS2_RAM_SIZE))
        sizeBytes = PS2_RAM_SIZE - srcPhys;

    processVIF0Data(m_rdram + srcPhys, sizeBytes);
}

void PS2Memory::processVIF0Data(const uint8_t *data, uint32_t sizeBytes)
{
    ps2x::prof::Scope profScope(ps2x::prof::PhaseVif);
    if (sizeBytes == 0u)
        return;

    uint32_t pos = 0;
    while (pos + 4 <= sizeBytes)
    {
        uint32_t cmd = 0u;
        std::memcpy(&cmd, data + pos, sizeof(cmd));
        pos += 4u;

        const uint8_t opcode = static_cast<uint8_t>((cmd >> 24) & 0x7Fu);
        const uint16_t imm = static_cast<uint16_t>(cmd & 0xFFFFu);
        const uint8_t num = static_cast<uint8_t>((cmd >> 16) & 0xFFu);
        const bool irq = (cmd & 0x80000000u) != 0u;

        vif0_regs.code = cmd;
        vif0_regs.num = num;
        if (irq)
            vif0_regs.stat |= (1u << 11);

        if (opcode == VIF_NOP)
        {
            continue;
        }
        else if (opcode == VIF_STCYCL)
        {
            vif0_regs.cycle = imm;
            continue;
        }
        else if (opcode == VIF_ITOP)
        {
            vif0_regs.itops = imm & 0x3FFu;
            continue;
        }
        else if (opcode == VIF_STMOD)
        {
            vif0_regs.mode = imm & 3u;
            continue;
        }
        else if (opcode == VIF_MARK)
        {
            vif0_regs.mark = imm;
            vif0_regs.stat |= (1u << 6);
            continue;
        }
        else if (opcode == VIF_FLUSHE || opcode == VIF_FLUSH || opcode == VIF_FLUSHA)
        {
            continue;
        }
        else if (opcode == VIF_STMASK)
        {
            if (pos + 4u > sizeBytes)
                break;
            std::memcpy(&vif0_regs.mask, data + pos, sizeof(vif0_regs.mask));
            pos += 4u;
            continue;
        }
        else if (opcode == VIF_STROW)
        {
            if (pos + 16u > sizeBytes)
                break;
            std::memcpy(vif0_regs.row, data + pos, 16u);
            pos += 16u;
            continue;
        }
        else if (opcode == VIF_STCOL)
        {
            if (pos + 16u > sizeBytes)
                break;
            std::memcpy(vif0_regs.col, data + pos, 16u);
            pos += 16u;
            continue;
        }
        else if (opcode == VIF_MPG)
        {
            const uint32_t destAddr = static_cast<uint32_t>(imm & 0x1FFu) * 8u;
            const uint32_t instructionCount = (num == 0u) ? 256u : static_cast<uint32_t>(num);
            const uint32_t mpgBytes = instructionCount * 8u;
            uint32_t copyBytes = 0u;
            if (m_vu0Code && destAddr < PS2_VU0_CODE_SIZE && mpgBytes > 0u)
            {
                copyBytes = mpgBytes;
                if (destAddr + copyBytes > PS2_VU0_CODE_SIZE)
                    copyBytes = PS2_VU0_CODE_SIZE - destAddr;
                if (pos + copyBytes <= sizeBytes)
                {
                    if (std::memcmp(m_vu0Code + destAddr, data + pos, copyBytes) != 0)
                    {
                        std::memcpy(m_vu0Code + destAddr, data + pos, copyBytes);
                        markVU0CodeModified();
                    }
                }
            }

            pos += mpgBytes;
            if (pos > sizeBytes)
                break;
            continue;
        }
        else if ((opcode & 0x60u) == 0x60u)
        {
            const uint8_t vn = static_cast<uint8_t>((opcode >> 2) & 0x3u);
            const uint8_t vl = static_cast<uint8_t>(opcode & 0x3u);
            const int components = static_cast<int>(vn) + 1;
            int bitsPerComponent = 32;
            switch (vl)
            {
            case 0:
                bitsPerComponent = 32;
                break;
            case 1:
                bitsPerComponent = 16;
                break;
            case 2:
                bitsPerComponent = 8;
                break;
            case 3:
                bitsPerComponent = (vn == 3u) ? 4 : 16;
                break;
            default:
                break;
            }
            const int bitsPerVector = (vl == 3u && vn == 3u) ? 16 : (components * bitsPerComponent);
            uint32_t bytesPerVector = static_cast<uint32_t>((bitsPerVector + 7) / 8);
            const uint32_t writeVectorCount = (num == 0u) ? 256u : static_cast<uint32_t>(num);
            uint32_t cl = vif0_regs.cycle & 0xFFu;
            uint32_t wl = (vif0_regs.cycle >> 8) & 0xFFu;
            if (cl == 0u)
                cl = 1u;
            if (wl == 0u)
                wl = 1u;
            uint32_t sourceVectorCount = writeVectorCount;
            if (cl < wl)
            {
                const uint32_t fullBlocks = writeVectorCount / wl;
                uint32_t remainder = writeVectorCount % wl;
                if (remainder > cl)
                    remainder = cl;
                sourceVectorCount = fullBlocks * cl + remainder;
            }
            uint32_t totalBytes = sourceVectorCount * bytesPerVector;
            totalBytes = (totalBytes + 3u) & ~3u;

            if (m_vu0Data && pos + totalBytes <= sizeBytes && vl == 0u)
            {
                uint32_t vuAddr = static_cast<uint32_t>(imm & 0x3FFu);
                if ((imm & 0x8000u) != 0u)
                    vuAddr = (vuAddr + (vif0_regs.tops & 0x3FFu)) & 0x3FFu;
                const uint8_t *srcBase = data + pos;
                uint32_t srcIndex = 0u;
                for (uint32_t writeIndex = 0; writeIndex < writeVectorCount; ++writeIndex)
                {
                    const uint32_t cyclePos = writeIndex % wl;
                    const bool sourceAvailable = (cl >= wl) || (cyclePos < cl);
                    uint32_t destVec = (cl >= wl) ? ((vuAddr + (writeIndex / wl) * cl + cyclePos) & 0x3FFu)
                                                  : ((vuAddr + writeIndex) & 0x3FFu);
                    const uint32_t destOff = destVec * 16u;
                    if (destOff + 16u > PS2_VU0_DATA_SIZE)
                    {
                        if (sourceAvailable && srcIndex < sourceVectorCount)
                            ++srcIndex;
                        continue;
                    }
                    if (!sourceAvailable || srcIndex >= sourceVectorCount)
                        continue;
                    const uint8_t *srcVec = srcBase + srcIndex * bytesPerVector;
                    ++srcIndex;
                    uint32_t lanes[4] = {0u, 0u, 0u, 0u};
                    std::memcpy(lanes, m_vu0Data + destOff, sizeof(lanes));
                    const uint32_t limit = (components > 4) ? 4u : static_cast<uint32_t>(components);
                    for (uint32_t c = 0; c < limit; ++c)
                    {
                        uint32_t scalar = 0u;
                        std::memcpy(&scalar, srcVec + c * 4u, sizeof(scalar));
                        lanes[c] = scalar;
                    }
                    _mm_storeu_si128(reinterpret_cast<__m128i *>(m_vu0Data + destOff), _mm_loadu_si128(reinterpret_cast<const __m128i *>(lanes)));
                }
            }
            pos += totalBytes;
            if (pos > sizeBytes)
                break;
            continue;
        }
        else
        {
            break;
        }
    }
}

void PS2Memory::processVIF1Data(uint32_t srcPhys, uint32_t sizeBytes)
{
    if (sizeBytes == 0u || srcPhys >= PS2_RAM_SIZE)
        return;

    const uint64_t requestedEnd = static_cast<uint64_t>(srcPhys) + static_cast<uint64_t>(sizeBytes);
    if (requestedEnd > static_cast<uint64_t>(PS2_RAM_SIZE))
        sizeBytes = PS2_RAM_SIZE - srcPhys;

    processVIF1Data(m_rdram + srcPhys, sizeBytes);
}

void PS2Memory::processVIF1Data(const uint8_t *data, uint32_t sizeBytes)
{
    uint32_t dummyNext = 0u;
    (void)processVIF1DataSpan(data, sizeBytes, nullptr, 0u, dummyNext);
}

void PS2Memory::processVIF1Slices(const DmaSlice *slices, size_t count)
{
    if (!slices || count == 0u)
        return;
    if (count == 1u)
    {
        processVIF1Data(slices[0].ptr, slices[0].bytes);
        return;
    }
    size_t i = 0u;
    uint32_t off = 0u;
    while (i < count)
    {
        const uint32_t rem = slices[i].bytes - off;
        if (rem == 0u)
        {
            ++i;
            off = 0u;
            continue;
        }
        const uint8_t *nextPtr = (i + 1u < count) ? slices[i + 1u].ptr : nullptr;
        const uint32_t nextLen = (i + 1u < count) ? slices[i + 1u].bytes : 0u;
        uint32_t nextConsumed = 0u;
        const uint32_t consumed = processVIF1DataSpan(slices[i].ptr + off, rem, nextPtr, nextLen, nextConsumed);
        if (consumed == rem)
        {
            ++i;
            off = nextConsumed;
            if (i < count && off >= slices[i].bytes)
            {
                ++i;
                off = 0u;
            }
            continue;
        }
        // Rare multi-tag command split: concatenate only the unconsumed tail into scratch and finish.
        std::vector<uint8_t> tail;
        tail.swap(m_dmaChainScratch);
        tail.clear();
        size_t tailBytes = rem - consumed;
        for (size_t j = i + 1u; j < count; ++j)
            tailBytes += slices[j].bytes;
        tail.reserve(tailBytes);
        tail.insert(tail.end(), slices[i].ptr + off + consumed, slices[i].ptr + slices[i].bytes);
        for (size_t j = i + 1u; j < count; ++j)
            tail.insert(tail.end(), slices[j].ptr, slices[j].ptr + slices[j].bytes);
        processVIF1Data(tail.data(), static_cast<uint32_t>(tail.size()));
        m_dmaChainScratch.swap(tail);
        break;
    }
}

uint32_t PS2Memory::processVIF1DataSpan(const uint8_t *data, uint32_t sizeBytes,
                                        const uint8_t *nextData, uint32_t nextBytes,
                                        uint32_t &nextConsumed)
{
    ps2x::prof::Scope profScope(ps2x::prof::PhaseVif);
    nextConsumed = 0u;
    if (sizeBytes == 0u)
        return 0u;

    auto submitPath2Payload = [&](const uint8_t *payload, uint32_t payloadQw, bool directHl)
    {
        uint32_t remainingQw = payloadQw;
        const uint8_t *cursor = payload;
        while (remainingQw != 0u)
        {
            if (m_vif1PendingPath2ImageQwc != 0u)
            {
                const uint32_t chunkQw = std::min<uint32_t>(m_vif1PendingPath2ImageQwc, remainingQw);
                thread_local std::vector<uint8_t> imagePacket;
                imagePacket.resize(16u + static_cast<size_t>(chunkQw) * 16u);
                const uint64_t imageTag =
                    static_cast<uint64_t>(chunkQw & 0x7FFFu) |
                    ((m_vif1PendingPath2ImageQwc == chunkQw) ? (1ull << 15) : 0ull) |
                    (static_cast<uint64_t>(kGifFmtImage) << 58);
                const uint64_t zeroHi = 0u;
                std::memcpy(imagePacket.data(), &imageTag, sizeof(imageTag));
                std::memcpy(imagePacket.data() + 8u, &zeroHi, sizeof(zeroHi));
                std::memcpy(imagePacket.data() + 16u, cursor, static_cast<size_t>(chunkQw) * 16u);
                submitGifPacket(GifPathId::Path2, imagePacket.data(), static_cast<uint32_t>(imagePacket.size()), true, directHl);

                cursor += static_cast<size_t>(chunkQw) * 16u;
                remainingQw -= chunkQw;
                m_vif1PendingPath2ImageQwc -= chunkQw;
            }
            else
            {
                const uint32_t chunkBytes = remainingQw * 16u;
                submitGifPacket(GifPathId::Path2, cursor, chunkBytes, true, directHl);
                const uint32_t pendingImageQw = pendingGifImageQwc(cursor, chunkBytes);
                if (pendingImageQw != 0u)
                    m_vif1PendingPath2ImageQwc = pendingImageQw;
                remainingQw = 0u;
            }
        }
    };

    uint32_t pos = 0;

    while (pos + 4 <= sizeBytes)
    {
        if (m_vif1PendingDirectQwc != 0u)
        {
            const uint32_t availableQw = (sizeBytes - pos) / 16u;
            if (availableQw == 0u)
                return nextData ? pos : sizeBytes;

            const uint32_t chunkQw = std::min<uint32_t>(m_vif1PendingDirectQwc, availableQw);
            submitPath2Payload(data + pos, chunkQw, m_vif1PendingPath2DirectHl);

            pos += chunkQw * 16u;
            m_vif1PendingDirectQwc -= chunkQw;
            if (m_vif1PendingDirectQwc == 0u)
                m_vif1PendingPath2DirectHl = false;
            continue;
        }

        const uint32_t cmdStart = pos;
        const uint32_t prevCode = vif1_regs.code;
        const uint32_t prevNum = vif1_regs.num;
        const uint32_t prevStat = vif1_regs.stat;
        auto rollbackIncomplete = [&]() -> uint32_t {
            vif1_regs.code = prevCode;
            vif1_regs.num = prevNum;
            vif1_regs.stat = prevStat;
            return cmdStart;
        };

        uint32_t cmd;
        memcpy(&cmd, data + pos, 4);
        pos += 4;

        uint8_t opcode = (cmd >> 24) & 0x7F;
        uint16_t imm = cmd & 0xFFFF;
        uint8_t num = (cmd >> 16) & 0xFF;
        const bool irq = (cmd & 0x80000000u) != 0u;

        // Track most-recent command for VIFn_CODE emulation.
        vif1_regs.code = cmd;
        vif1_regs.num = num;
        if (irq)
            vif1_regs.stat |= (1u << 11); // INT

        if (opcode == VIF_NOP)
        {
            continue;
        }
        else if (opcode == VIF_STCYCL)
        {
            vif1_regs.cycle = imm;
            continue;
        }
        else if (opcode == VIF_OFFSET)
        {
            // VIF double-buffer setup. OFFSET clears DBF and resets TOPS to BASE.
            // Do not rewrite BASE from the previous TOPS value.
            vif1_regs.ofst = imm & 0x3FFu;
            vif1_regs.tops = vif1_regs.base & 0x3FFu;
            vif1_regs.stat &= ~(1u << 7); // clear DBF
            continue;
        }
        else if (opcode == VIF_BASE)
        {
            // BASE only updates the base register. TOPS changes on OFFSET/MSCAL.
            vif1_regs.base = imm & 0x3FFu;
            continue;
        }
        else if (opcode == VIF_ITOP)
        {
            // ITOP VIFcode writes pending ITOPS; VU XITOP observes it after MSCAL/MSCNT.
            vif1_regs.itops = imm & 0x3FFu;
            continue;
        }
        else if (opcode == VIF_STMOD)
        {
            vif1_regs.mode = imm & 3u;
            continue;
        }
        else if (opcode == VIF_MSKPATH3)
        {
            // VIF command docs: MSKPATH3 uses IMMEDIATE bit 15.
            const bool wasMasked = m_path3Masked;
            m_path3Masked = (imm & 0x8000u) != 0u;
            if (wasMasked && !m_path3Masked)
                flushMaskedPath3Packets();
            continue;
        }
        else if (opcode == VIF_MARK)
        {
            vif1_regs.mark = imm;
            vif1_regs.stat |= (1u << 6); // MRK
            continue;
        }
        else if (opcode == VIF_FLUSHE || opcode == VIF_FLUSH || opcode == VIF_FLUSHA)
        {
            if (m_gifArbiter && (opcode == VIF_FLUSH || opcode == VIF_FLUSHA))
                m_gifArbiter->drain();
            continue;
        }
        else if (opcode == VIF_MSCAL || opcode == VIF_MSCALF)
        {
            if (m_gifArbiter)
                m_gifArbiter->drain();
            uint32_t startPC = (uint32_t)imm * 8u;

            const uint32_t runTop = vif1_regs.tops & 0x3FFu;
            const uint32_t runItop = vif1_regs.itops & 0x3FFu;
            vif1_regs.top = runTop;
            vif1_regs.itop = runItop;

            const bool dbf = (vif1_regs.stat & (1u << 7)) != 0u;
            if (dbf)
                vif1_regs.tops = vif1_regs.base & 0x3FFu;
            else
                vif1_regs.tops = (vif1_regs.base + vif1_regs.ofst) & 0x3FFu;
            vif1_regs.stat ^= (1u << 7); // toggle DBF

            if (m_vu1MscalCallback)
                m_vu1MscalCallback(startPC, runTop, runItop);
            if (m_gifArbiter)
                m_gifArbiter->drain();
            continue;
        }
        else if (opcode == VIF_MSCNT)
        {
            if (m_gifArbiter)
                m_gifArbiter->drain();
            const uint32_t runTop = vif1_regs.tops & 0x3FFu;
            const uint32_t runItop = vif1_regs.itops & 0x3FFu;
            vif1_regs.top = runTop;
            vif1_regs.itop = runItop;

            const bool dbf = (vif1_regs.stat & (1u << 7)) != 0u;
            if (dbf)
                vif1_regs.tops = vif1_regs.base & 0x3FFu;
            else
                vif1_regs.tops = (vif1_regs.base + vif1_regs.ofst) & 0x3FFu;
            vif1_regs.stat ^= (1u << 7); // toggle DBF

            if (m_vu1MscntCallback)
                m_vu1MscntCallback(runTop, runItop);
            if (m_gifArbiter)
                m_gifArbiter->drain();
            continue;
        }
        else if (opcode == VIF_STMASK)
        {
            if (pos + 4 > sizeBytes)
                return nextData ? rollbackIncomplete() : sizeBytes;
            uint32_t maskValue = 0;
            std::memcpy(&maskValue, data + pos, sizeof(maskValue));
            vif1_regs.mask = maskValue;
            pos += 4;
            continue;
        }
        else if (opcode == VIF_STROW)
        {
            if (pos + 16 > sizeBytes)
                return nextData ? rollbackIncomplete() : sizeBytes;
            std::memcpy(vif1_regs.row, data + pos, 16);
            pos += 16;
            continue;
        }
        else if (opcode == VIF_STCOL)
        {
            if (pos + 16 > sizeBytes)
                return nextData ? rollbackIncomplete() : sizeBytes;
            std::memcpy(vif1_regs.col, data + pos, 16);
            pos += 16;
            continue;
        }
        else if (opcode == VIF_MPG)
        {
            uint32_t destAddr = (uint32_t)imm * 8u;
            const uint32_t instructionCount = (num == 0u) ? 256u : static_cast<uint32_t>(num);
            const uint32_t mpgBytes = instructionCount * 8u;
            const bool fromNext = (pos == sizeBytes && nextData != nullptr && mpgBytes <= nextBytes);
            if (!fromNext && pos + mpgBytes > sizeBytes && nextData != nullptr)
                return rollbackIncomplete();
            const uint8_t *mpgSrc = fromNext ? nextData : (data + pos);
            if (m_vu1Code && destAddr < PS2_VU1_CODE_SIZE && mpgBytes > 0)
            {
                uint32_t copyBytes = mpgBytes;
                if (destAddr + copyBytes > PS2_VU1_CODE_SIZE)
                    copyBytes = PS2_VU1_CODE_SIZE - destAddr;
                if (fromNext || pos + copyBytes <= sizeBytes)
                {
                    if (std::memcmp(m_vu1Code + destAddr, mpgSrc, copyBytes) != 0)
                    {
                        std::memcpy(m_vu1Code + destAddr, mpgSrc, copyBytes);
                        markVU1CodeModified();
                    }
                }
            }
            if (fromNext)
            {
                nextConsumed = mpgBytes;
                return sizeBytes;
            }
            pos += mpgBytes;
            if (pos > sizeBytes)
                break;
            continue;
        }
        else if (opcode == VIF_DIRECT || opcode == VIF_DIRECTHL)
        {
            uint32_t requestedQw = imm;
            if (requestedQw == 0u)
                requestedQw = 65536u;
            const bool directHl = (opcode == VIF_DIRECTHL);
            if (nextData != nullptr)
            {
                const uint64_t reqBytes = static_cast<uint64_t>(requestedQw) * 16ull;
                if (pos == sizeBytes && reqBytes <= nextBytes)
                {
                    submitPath2Payload(nextData, requestedQw, directHl);
                    nextConsumed = static_cast<uint32_t>(reqBytes);
                    return sizeBytes;
                }
                if (pos < sizeBytes && ((sizeBytes - pos) & 15u) != 0u)
                    return rollbackIncomplete();
                if ((sizeBytes - pos) / 16u < requestedQw)
                    return rollbackIncomplete();
            }
            const uint32_t availableQw = (sizeBytes - pos) / 16u;
            const uint32_t consumeQw = std::min<uint32_t>(requestedQw, availableQw);

            if (consumeQw > 0u)
                submitPath2Payload(data + pos, consumeQw, directHl);

            pos += consumeQw * 16u;
            if (consumeQw < requestedQw)
            {
                m_vif1PendingDirectQwc = requestedQw - consumeQw;
                m_vif1PendingPath2DirectHl = directHl;
                pos = sizeBytes;
                break;
            }
            continue;
        }
        else if ((opcode & 0x60) == 0x60)
        {
            uint8_t vn = (opcode >> 2) & 0x3;
            uint8_t vl = opcode & 0x3;
            const bool maskEnable = (opcode & 0x10u) != 0u;
            int components = vn + 1;
            int bitsPerComponent = 32;
            switch (vl)
            {
            case 0:
                bitsPerComponent = 32;
                break;
            case 1:
                bitsPerComponent = 16;
                break;
            case 2:
                bitsPerComponent = 8;
                break;
            case 3:
                bitsPerComponent = (vn == 3) ? 4 : 16;
                break;
            default:
                break;
            }
            int bitsPerVector = (vl == 3 && vn == 3) ? 16 : (components * bitsPerComponent);
            uint32_t bytesPerVector = (bitsPerVector + 7) / 8;
            // UNPACK semantics: NUM is 8-bit and NUM==0 means 256 vectors (writes).
            const uint32_t writeVectorCount = (num == 0u) ? 256u : static_cast<uint32_t>(num);

            // STCYCL controls write cycles for UNPACK.
            uint32_t cl = vif1_regs.cycle & 0xFFu;
            uint32_t wl = (vif1_regs.cycle >> 8) & 0xFFu;
            if (cl == 0u)
                cl = 1u;
            if (wl == 0u)
                wl = 1u;

            uint32_t sourceVectorCount = writeVectorCount;
            if (cl < wl)
            {
                const uint32_t fullBlocks = writeVectorCount / wl;
                uint32_t remainder = writeVectorCount % wl;
                if (remainder > cl)
                    remainder = cl;
                sourceVectorCount = fullBlocks * cl + remainder;
            }

            uint32_t totalBytes = sourceVectorCount * bytesPerVector;
            totalBytes = (totalBytes + 3) & ~3u;

            uint32_t vuAddr = (uint32_t)imm & 0x3FFu;
            if ((imm & 0x8000u) != 0u)
                vuAddr = (vuAddr + (vif1_regs.tops & 0x3FFu)) & 0x3FFu;

            const bool zeroExtend = (imm & 0x4000u) != 0u;
            const bool fromNext = (pos == sizeBytes && nextData != nullptr && totalBytes <= nextBytes);
            if (!fromNext && pos + totalBytes > sizeBytes && nextData != nullptr)
                return rollbackIncomplete();
            const uint8_t *unpackData = fromNext ? nextData : (data + pos);
            const bool unpackFits = fromNext || (pos + totalBytes <= sizeBytes);

#if defined(PS2X_HAS_RECOMP_ENGINE)
            static const bool useVif1Avx2 = [] {
                const char *v = std::getenv("PS2X_VIF1_AVX2");
                return v && v[0] == '1';
            }();
            if (useVif1Avx2 && m_vu1Data && totalBytes > 0u && unpackFits && (vl != 3u || vn == 3u))
            {
                ps2::vif1::VIF1State avxSt{};
                avxSt.cl   = static_cast<uint8_t>(cl);
                avxSt.wl   = static_cast<uint8_t>(wl);
                avxSt.mode = static_cast<uint8_t>(vif1_regs.mode & 3u);
                avxSt.mask = vif1_regs.mask;
                avxSt.tops = static_cast<uint16_t>(vif1_regs.tops & 0x3FFu);
                std::memcpy(avxSt.row, vif1_regs.row, sizeof(avxSt.row));
                std::memcpy(avxSt.col, vif1_regs.col, sizeof(avxSt.col));
                ps2::vif1::execute_vif1_unpack(
                    avxSt,
                    reinterpret_cast<__m128i *>(m_vu1Data),
                    nullptr,
                    cmd,
                    unpackData);
                if (avxSt.mode == 2u || avxSt.mode == 3u)
                    std::memcpy(vif1_regs.row, avxSt.row, sizeof(vif1_regs.row));
                ps2x::prof::count(ps2x::prof::CntVif1Avx2Unpacks);
            }
            else
#endif
            if (m_vu1Data && totalBytes > 0 && unpackFits &&
                !maskEnable && (vif1_regs.mode & 3u) == 0u && cl >= wl && vl != 3u)
            {
                // Fast path for the common case (no mask, no row add, no fill-write): every write
                // consumes one source vector and the lanes past `components` keep their old value.
                const uint8_t *src = unpackData;
                if (cl == wl && components == 4 && vl == 0u)
                {
                    // Bulk V4_32 copy (handles 1024-qword wrap in at most 2 memcpys per 1024 qwords).
                    uint32_t rem = writeVectorCount;
                    uint32_t cur = vuAddr;
                    while (rem > 0u)
                    {
                        const uint32_t chunk = std::min(rem, 1024u - cur);
                        std::memcpy(m_vu1Data + cur * 16u, src, chunk * 16u);
                        src += chunk * 16u;
                        cur = (cur + chunk) & 0x3FFu;
                        rem -= chunk;
                    }
                }
                else
                {
                    uint32_t block = vuAddr;
                    uint32_t cyclePos = 0u;
                    auto nextDst = [&]() -> uint8_t *
                    {
                        uint8_t *dst = m_vu1Data + ((block + cyclePos) & 0x3FFu) * 16u;
                        if (++cyclePos == wl)
                        {
                            cyclePos = 0u;
                            block += cl;
                        }
                        return dst;
                    };
                    if (vl == 0u)
                    {
                        if (components == 4)
                        {
                            for (uint32_t i = 0; i < writeVectorCount; ++i, src += 16u)
                                std::memcpy(nextDst(), src, 16u);
                        }
                        else if (components == 3)
                        {
                            for (uint32_t i = 0; i < writeVectorCount; ++i, src += 12u)
                                std::memcpy(nextDst(), src, 12u);
                        }
                        else if (components == 2)
                        {
                            for (uint32_t i = 0; i < writeVectorCount; ++i, src += 8u)
                                std::memcpy(nextDst(), src, 8u);
                        }
                        else
                        {
                            for (uint32_t i = 0; i < writeVectorCount; ++i, src += 4u)
                            {
                                uint32_t v;
                                std::memcpy(&v, src, 4u);
                                const uint32_t lanes[4] = {v, v, v, v};
                                std::memcpy(nextDst(), lanes, 16u);
                            }
                        }
                    }
                    else if (vl == 1u)
                    {
#if defined(__SSE2__) || defined(_M_X64)
                        if (components == 4)
                        {
                            const __m128i zero = _mm_setzero_si128();
                            if (zeroExtend)
                            {
                                for (uint32_t i = 0; i < writeVectorCount; ++i, src += 8u)
                                {
                                    const __m128i v = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(src));
                                    _mm_storeu_si128(reinterpret_cast<__m128i *>(nextDst()), _mm_unpacklo_epi16(v, zero));
                                }
                            }
                            else
                            {
                                for (uint32_t i = 0; i < writeVectorCount; ++i, src += 8u)
                                {
                                    const __m128i v = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(src));
                                    _mm_storeu_si128(reinterpret_cast<__m128i *>(nextDst()),
                                                     _mm_srai_epi32(_mm_unpacklo_epi16(zero, v), 16));
                                }
                            }
                        }
                        else
#endif
                        for (uint32_t i = 0; i < writeVectorCount; ++i, src += bytesPerVector)
                        {
                            uint8_t *dst = nextDst();
                            uint32_t lanes[4];
                            for (int c = 0; c < components; ++c)
                            {
                                uint16_t raw;
                                std::memcpy(&raw, src + c * 2, sizeof(raw));
                                lanes[c] = zeroExtend ? raw : static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(raw)));
                            }
                            if (components == 1)
                            {
                                lanes[1] = lanes[2] = lanes[3] = lanes[0];
                                std::memcpy(dst, lanes, 16u);
                            }
                            else
                            {
                                std::memcpy(dst, lanes, static_cast<size_t>(components) * 4u);
                            }
                        }
                    }
                    else
                    {
#if defined(__SSE2__) || defined(_M_X64)
                        if (components == 4)
                        {
                            const __m128i zero = _mm_setzero_si128();
                            if (zeroExtend)
                            {
                                for (uint32_t i = 0; i < writeVectorCount; ++i, src += 4u)
                                {
                                    uint32_t raw4 = 0u;
                                    std::memcpy(&raw4, src, 4u);
                                    const __m128i v = _mm_cvtsi32_si128(static_cast<int>(raw4));
                                    _mm_storeu_si128(reinterpret_cast<__m128i *>(nextDst()),
                                                     _mm_unpacklo_epi16(_mm_unpacklo_epi8(v, zero), zero));
                                }
                            }
                            else
                            {
                                for (uint32_t i = 0; i < writeVectorCount; ++i, src += 4u)
                                {
                                    uint32_t raw4 = 0u;
                                    std::memcpy(&raw4, src, 4u);
                                    const __m128i v = _mm_cvtsi32_si128(static_cast<int>(raw4));
                                    _mm_storeu_si128(reinterpret_cast<__m128i *>(nextDst()),
                                                     _mm_srai_epi32(_mm_unpacklo_epi16(zero, _mm_unpacklo_epi8(zero, v)), 24));
                                }
                            }
                        }
                        else
#endif
                        for (uint32_t i = 0; i < writeVectorCount; ++i, src += bytesPerVector)
                        {
                            uint8_t *dst = nextDst();
                            uint32_t lanes[4];
                            for (int c = 0; c < components; ++c)
                            {
                                const uint8_t raw = src[c];
                                lanes[c] = zeroExtend ? raw : static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(raw)));
                            }
                            if (components == 1)
                            {
                                lanes[1] = lanes[2] = lanes[3] = lanes[0];
                                std::memcpy(dst, lanes, 16u);
                            }
                            else
                            {
                                std::memcpy(dst, lanes, static_cast<size_t>(components) * 4u);
                            }
                        }
                    }
                }
            }
            else if (m_vu1Data && totalBytes > 0 && unpackFits)
            {
                const uint8_t *srcBase = unpackData;
                uint32_t srcIndex = 0u;
                for (uint32_t writeIndex = 0; writeIndex < writeVectorCount; ++writeIndex)
                {
                    const uint32_t cyclePos = writeIndex % wl;
                    const bool sourceAvailable = (cl >= wl) || (cyclePos < cl);

                    uint32_t destVec = 0;
                    if (cl >= wl)
                    {
                        destVec = (vuAddr + (writeIndex / wl) * cl + cyclePos) & 0x3FFu;
                    }
                    else
                    {
                        destVec = (vuAddr + writeIndex) & 0x3FFu;
                    }

                    uint32_t destOff = destVec * 16u;
                    if (destOff + 16u > PS2_VU1_DATA_SIZE)
                    {
                        if (sourceAvailable && srcIndex < sourceVectorCount)
                            ++srcIndex;
                        continue;
                    }

                    uint32_t lanes[4] = {0u, 0u, 0u, 0u};
                    std::memcpy(lanes, m_vu1Data + destOff, sizeof(lanes));
                    uint32_t decompressed[4] = {lanes[0], lanes[1], lanes[2], lanes[3]};
                    bool decoded = false;

                    const uint8_t *srcVec = nullptr;
                    if (sourceAvailable && srcIndex < sourceVectorCount)
                    {
                        srcVec = srcBase + srcIndex * bytesPerVector;
                        ++srcIndex;
                        decoded = true;
                    }

                    auto extend16 = [&](uint16_t raw) -> uint32_t
                    {
                        if (zeroExtend)
                            return static_cast<uint32_t>(raw);
                        return static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(raw)));
                    };

                    auto extend8 = [&](uint8_t raw) -> uint32_t
                    {
                        if (zeroExtend)
                            return static_cast<uint32_t>(raw);
                        return static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(raw)));
                    };

                    bool handledFormat = true;
                    if (!decoded)
                    {
                        handledFormat = false;
                    }
                    else if (vl == 0u)
                    {
                        if (components == 1)
                        {
                            uint32_t scalar = 0;
                            std::memcpy(&scalar, srcVec, sizeof(scalar));
                            decompressed[0] = scalar;
                            decompressed[1] = scalar;
                            decompressed[2] = scalar;
                            decompressed[3] = scalar;
                        }
                        else
                        {
                            const uint32_t limit = (components > 4) ? 4u : static_cast<uint32_t>(components);
                            for (uint32_t c = 0; c < limit; ++c)
                            {
                                uint32_t scalar = 0;
                                std::memcpy(&scalar, srcVec + c * 4u, sizeof(scalar));
                                decompressed[c] = scalar;
                            }
                        }
                    }
                    else if (vl == 1u)
                    {
                        if (components == 1)
                        {
                            uint16_t raw = 0;
                            std::memcpy(&raw, srcVec, sizeof(raw));
                            const uint32_t scalar = extend16(raw);
                            decompressed[0] = scalar;
                            decompressed[1] = scalar;
                            decompressed[2] = scalar;
                            decompressed[3] = scalar;
                        }
                        else
                        {
                            const uint32_t limit = (components > 4) ? 4u : static_cast<uint32_t>(components);
                            for (uint32_t c = 0; c < limit; ++c)
                            {
                                uint16_t raw = 0;
                                std::memcpy(&raw, srcVec + c * 2u, sizeof(raw));
                                decompressed[c] = extend16(raw);
                            }
                        }
                    }
                    else if (vl == 2u)
                    {
                        if (components == 1)
                        {
                            const uint32_t scalar = extend8(srcVec[0]);
                            decompressed[0] = scalar;
                            decompressed[1] = scalar;
                            decompressed[2] = scalar;
                            decompressed[3] = scalar;
                        }
                        else
                        {
                            const uint32_t limit = (components > 4) ? 4u : static_cast<uint32_t>(components);
                            for (uint32_t c = 0; c < limit; ++c)
                            {
                                decompressed[c] = extend8(srcVec[c]);
                            }
                        }
                    }
                    else if (vl == 3u && vn == 3u)
                    {
                        // V4-5: packed color-like format in a single 16-bit value.
                        uint16_t packed = 0;
                        std::memcpy(&packed, srcVec, sizeof(packed));
                        decompressed[0] = packed & 0x1Fu;
                        decompressed[1] = (packed >> 5) & 0x1Fu;
                        decompressed[2] = (packed >> 10) & 0x1Fu;
                        decompressed[3] = (packed >> 15) & 0x01u;
                    }
                    else
                    {
                        handledFormat = false;
                    }

                    // Unknown compressed format fallback: preserve legacy raw-copy behavior.
                    if (!handledFormat && decoded && !maskEnable && (vif1_regs.mode == 0u || vif1_regs.mode == 3u))
                    {
                        uint32_t copyBytes = (bytesPerVector < 16u) ? bytesPerVector : 16u;
                        std::memcpy(m_vu1Data + destOff, srcVec, copyBytes);
                        continue;
                    }

                    const bool canAdd = (vl != 3u || vn != 3u);
                    const uint32_t mode = vif1_regs.mode & 3u;
                    const uint32_t colIdx = (cyclePos > 3u) ? 3u : cyclePos;
                    const uint32_t maskCycle = (cyclePos > 3u) ? 3u : cyclePos;

                    for (uint32_t field = 0u; field < 4u; ++field)
                    {
                        uint32_t maskSpec = 0u;
                        if (maskEnable)
                        {
                            const uint32_t shift = ((maskCycle * 4u) + field) * 2u;
                            maskSpec = (vif1_regs.mask >> shift) & 0x3u;
                        }

                        // In fill-write cycles with suspended source reads, treat raw-data selections as row-fill.
                        if (!decoded && maskSpec == 0u)
                            maskSpec = 1u;

                        uint32_t writeVal = lanes[field];
                        if (maskSpec == 0u)
                        {
                            if (handledFormat)
                            {
                                writeVal = decompressed[field];
                                if (canAdd && (mode == 1u || mode == 2u))
                                {
                                    writeVal = writeVal + vif1_regs.row[field];
                                    if (mode == 2u)
                                        vif1_regs.row[field] = writeVal;
                                }
                            }
                        }
                        else if (maskSpec == 1u)
                        {
                            writeVal = vif1_regs.row[field];
                        }
                        else if (maskSpec == 2u)
                        {
                            writeVal = vif1_regs.col[colIdx];
                        }
                        else
                        {
                            continue; // write-protect
                        }

                        lanes[field] = writeVal;
                    }

                    std::memcpy(m_vu1Data + destOff, lanes, sizeof(lanes));
                }
            }
            if (fromNext)
            {
                nextConsumed = totalBytes;
                return sizeBytes;
            }
            pos += totalBytes;

            if (pos > sizeBytes)
                break;
            continue;
        }
        else
        {
            continue;
        }
    }
    return nextData ? pos : sizeBytes;
}
