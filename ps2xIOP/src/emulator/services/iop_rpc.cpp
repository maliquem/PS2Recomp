#include "iop_rpc.h"

#include "../core/iop_cpu.h"
#include "../core/iop_kernel.h"
#include "../core/iop_memory.h"
#include "ps2x/iop/iop_host.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <vector>
#include "ps2x/state_archive.h"

namespace
{
    bool isValidIopRamRange(uint32_t address, uint32_t size) noexcept
    {
        const bool physSeg = address < ps2x::iop::detail::IopMemory::RamSize;
        const bool cachedSeg = address >= 0x80000000u && address < 0x80200000u;
        const bool uncachedSeg = address >= 0xA0000000u && address < 0xA0200000u;
        if (!physSeg && !cachedSeg && !uncachedSeg)
            return false;
        const uint32_t phys = ps2x::iop::detail::IopMemory::physicalAddress(address);
        return phys <= ps2x::iop::detail::IopMemory::RamSize &&
               size <= ps2x::iop::detail::IopMemory::RamSize - phys;
    }
}

namespace ps2x::iop::detail
{
    IopRpcBridge::IopRpcBridge(IopHost &host, IopMemory &memory, IopKernel &kernel) noexcept
        : m_host(host), m_memory(memory), m_kernel(kernel)
    {
    }

    void IopRpcBridge::reset()
    {
        m_servers.clear();
        m_nextDmaId = 1u;
        m_sifInitialized = true;
        m_nextEeRpcToken = 1u;
    }

    bool IopRpcBridge::dispatchSifManImport(uint16_t ordinal, IopCpuState &cpu)
    {
        const auto setV0 = [&](uint32_t value)
        {
            cpu.gpr[2] = value;
        };
        switch (ordinal)
        {
        case 4: // sceSifDma2Init
        case 5: // sceSifInit
            m_sifInitialized = true;
            setV0(0u);
            return true;
        case 7: // sceSifSetDma
        {
            constexpr uint32_t kDescriptorSize = 16u;
            constexpr uint32_t kMaxDescriptors = 32u;
            const uint32_t descriptorAddress = cpu.gpr[4];
            const uint32_t descriptorCount = cpu.gpr[5];
            if (descriptorAddress == 0u || descriptorCount == 0u || descriptorCount > kMaxDescriptors)
            {
                setV0(0u);
                return true;
            }

            struct PendingTransfer
            {
                uint32_t source = 0u;
                uint32_t destination = 0u;
                uint32_t size = 0u;
            };

            std::array<uint32_t, kMaxDescriptors * 4u> descriptorWords{};
            const size_t descriptorBytes = static_cast<size_t>(descriptorCount) * kDescriptorSize;
            if (!m_memory.readRam(descriptorAddress, descriptorWords.data(), descriptorBytes))
            {
                setV0(0u);
                return true;
            }

            std::array<PendingTransfer, kMaxDescriptors> pending{};
            uint32_t pendingCount = 0u;
            uint32_t largestTransfer = 0u;
            for (uint32_t i = 0u; i < descriptorCount; ++i)
            {
                const uint32_t source = descriptorWords[i * 4u + 0u];
                const uint32_t destination = descriptorWords[i * 4u + 1u];
                const int32_t signedSize = static_cast<int32_t>(descriptorWords[i * 4u + 2u]);
                if (signedSize <= 0)
                    continue;

                const uint32_t size = static_cast<uint32_t>(signedSize);
                if (!m_memory.ownsRamRange(source, size))
                {
                    setV0(0u);
                    return true;
                }
                pending[pendingCount++] = {source, destination, size};
                largestTransfer = std::max(largestTransfer, size);
            }

            // IOP-side sceSifSetDma sends IOP RAM to the EE. Validate all EE
            // destinations before committing any write so a bad chain cannot
            // partially update guest memory, but maybe we could skip this check if we trust the EE-side SIF driver to validate the chain ?!
            // TODO check later
            std::vector<uint8_t> scratch(largestTransfer);
            for (uint32_t i = 0u; i < pendingCount; ++i)
            {
                const PendingTransfer &transfer = pending[i];
                if (!m_host.readGuest(transfer.destination, scratch.data(), transfer.size))
                {
                    setV0(0u);
                    return true;
                }
            }

            for (uint32_t i = 0u; i < pendingCount; ++i)
            {
                const PendingTransfer &transfer = pending[i];
                if (!m_memory.readRam(transfer.source, scratch.data(), transfer.size) || !m_host.writeGuest(transfer.destination, scratch.data(), transfer.size))
                {
                    setV0(0u);
                    return true;
                }
            }

            const uint32_t dmaId = m_nextDmaId++;
            if (m_nextDmaId == 0u || m_nextDmaId > static_cast<uint32_t>(std::numeric_limits<int32_t>::max()))
            {
                m_nextDmaId = 1u;
            }
            setV0(dmaId);
            return true;
        }
        case 8: // sceSifDmaStat
            setV0(0xFFFFFFFFu);
            return true;
        case 29: // sceSifCheckInit
            setV0(m_sifInitialized ? 1u : 0u);
            return true;
        default:
            setV0(0u);
            return true;
        }
    }

    bool IopRpcBridge::dispatchSifCmdImport(uint16_t ordinal, IopCpuState &cpu)
    {
        const auto setV0 = [&](uint32_t value)
        {
            cpu.gpr[2] = value;
        };
        switch (ordinal)
        {
        case 4: // InitCmd
        case 5:
        case 6:
        case 7:
        case 8:
        case 9:
        case 10:
        case 11:
        case 14: // InitRpc
            setV0(0);
            return true;
        case 15: // sceSifBindRpc(cd, sid, mode)
        {
            const uint32_t clientAddress = cpu.gpr[4];
            const uint32_t sid = cpu.gpr[5];
            const uint32_t mode = cpu.gpr[6];
            if (!isValidIopRamRange(clientAddress, 40u))
            {
                setV0(-1);
                return true;
            }
            for (uint32_t off = 0u; off < 40u; off += 4u)
                m_memory.write32(clientAddress + off, 0u);
            m_memory.write32(clientAddress + 0x04u, m_nextDmaId++);
            m_memory.write32(clientAddress + 0x08u, 0xFFFFFFFFu);
            m_memory.write32(clientAddress + 0x0Cu, mode);

            uint32_t serverAddress = 0u;
            uint32_t serverBuffer = 0u;
            uint32_t serverCallbackBuffer = 0u;
            if (m_host.bindEeRpc(sid, serverAddress, serverBuffer, serverCallbackBuffer) && serverAddress != 0u)
            {
                m_memory.write32(clientAddress + 0x14u, serverBuffer);
                m_memory.write32(clientAddress + 0x18u, serverCallbackBuffer);
                m_memory.write32(clientAddress + 0x24u, serverAddress);
            }
            setV0(0);
            return true;
        }
        case 16: // sceSifCallRpc(cd, rpcNum, mode, send, ssize, recv, rsize, endFunc, endParam)
        {
            const uint32_t clientAddress = cpu.gpr[4];
            const uint32_t rpcNum = cpu.gpr[5];
            const uint32_t mode = cpu.gpr[6];
            const uint32_t sendAddress = cpu.gpr[7];
            const uint32_t sp = cpu.gpr[29];
            if (!isValidIopRamRange(clientAddress, 40u) || sp > 0xFFFFFFDCu || !isValidIopRamRange(sp + 16u, 20u))
            {
                setV0(-1);
                return true;
            }
            const uint32_t serverAddress = m_memory.read32(clientAddress + 0x24u);
            if (serverAddress == 0u)
            {
                setV0(-1);
                return true;
            }
            const uint32_t sendSize = m_memory.read32(sp + 16u);
            const uint32_t recvAddress = m_memory.read32(sp + 20u);
            const uint32_t recvSize = m_memory.read32(sp + 24u);
            const uint32_t endFunction = m_memory.read32(sp + 28u);
            const uint32_t endParameter = m_memory.read32(sp + 32u);
            if ((sendSize != 0u && !isValidIopRamRange(sendAddress, sendSize)) ||
                (recvSize != 0u && !isValidIopRamRange(recvAddress, recvSize)))
            {
                setV0(-1);
                return true;
            }

            std::vector<uint8_t> sendBuffer(sendSize);
            if (sendSize != 0u && !m_memory.readRam(sendAddress, sendBuffer.data(), sendSize))
            {
                setV0(-1);
                return true;
            }

            m_memory.write32(clientAddress + 0x0Cu, mode);
            m_memory.write32(clientAddress + 0x10u, rpcNum);
            m_memory.write32(clientAddress + 0x1Cu, endFunction);
            m_memory.write32(clientAddress + 0x20u, endParameter);

            const bool nowait = (mode & 1u) != 0u;
            uint32_t completionToken = 0u;
            if (!nowait)
            {
                completionToken = m_nextEeRpcToken++;
                if (m_nextEeRpcToken == 0u)
                    m_nextEeRpcToken = 1u;
                if (!m_kernel.blockCurrentExternal(completionToken, cpu))
                    completionToken = 0u;
            }

            const bool queued = m_host.callEeRpc(
                serverAddress,
                rpcNum,
                mode,
                sendSize != 0u ? sendBuffer.data() : nullptr,
                sendSize,
                recvAddress,
                recvSize,
                completionToken,
                endFunction,
                endParameter,
                cpu.gpr[28]);
            if (!queued)
            {
                if (completionToken != 0u)
                    (void)m_kernel.wakeExternal(completionToken);
                setV0(-1);
                return true;
            }
            setV0(0);
            return true;
        }
        case 12: // sceSifSendCmd
        case 13: // isceSifSendCmd
        {
            constexpr uint32_t kHeaderSize = 16u;
            constexpr uint32_t kMaxPacketSize = 112u;
            const uint32_t commandId = cpu.gpr[4];
            const uint32_t packetAddress = cpu.gpr[5];
            const uint32_t packetSize = cpu.gpr[6];
            const uint32_t extraSource = cpu.gpr[7];
            const uint32_t stackPointer = cpu.gpr[29];
            const uint32_t extraDestination = m_memory.read32(stackPointer + 16u);
            const int32_t signedExtraSize = static_cast<int32_t>(m_memory.read32(stackPointer + 20u));

            if (packetAddress == 0u || packetSize < kHeaderSize || packetSize > kMaxPacketSize ||
                !m_memory.ownsRamRange(packetAddress, packetSize))
            {
                setV0(0u);
                return true;
            }

            std::array<uint8_t, kMaxPacketSize> packet{};
            if (!m_memory.readRam(packetAddress, packet.data(), packetSize))
            {
                setV0(0u);
                return true;
            }

            uint32_t extraSize = 0u;
            if (signedExtraSize > 0)
            {
                extraSize = static_cast<uint32_t>(signedExtraSize);
                if (extraSource == 0u || extraDestination == 0u ||
                    !m_memory.ownsRamRange(extraSource, extraSize) ||
                    !m_host.writeGuest(extraDestination, m_memory.ram().data() + IopMemory::physicalAddress(extraSource), extraSize))
                {
                    setV0(0u);
                    return true;
                }
            }

            const uint32_t sizeWord = packetSize | (extraSize << 8u);
            std::memcpy(packet.data() + 0u, &sizeWord, sizeof(sizeWord));
            std::memcpy(packet.data() + 4u, &extraDestination, sizeof(extraDestination));
            std::memcpy(packet.data() + 8u, &commandId, sizeof(commandId));

            if (!m_host.sendSifCommand(commandId, packet.data(), packetSize))
            {
                // A command without an EE handler is still a completed DMA on  real hardware. Only malformed packets fail above.
            }

            const uint32_t dmaId = m_nextDmaId++;
            if (m_nextDmaId == 0u || m_nextDmaId > static_cast<uint32_t>(std::numeric_limits<int32_t>::max()))
                m_nextDmaId = 1u;
            setV0(dmaId);
            return true;
        }
        case 17: // sceSifRegisterRpc
        {
            RpcServer server;
            server.serverData = cpu.gpr[4];
            server.sid = cpu.gpr[5];
            server.function = cpu.gpr[6];
            server.gp = cpu.gpr[28];
            server.buffer = cpu.gpr[7];
            const uint32_t stackPointer = cpu.gpr[29];
            server.callback = m_memory.read32(stackPointer + 16u);
            server.callbackBuffer = m_memory.read32(stackPointer + 20u);
            server.queue = m_memory.read32(stackPointer + 24u);
            m_servers[server.sid] = server;
            if (server.serverData != 0u)
            {
                m_memory.write32(server.serverData + 0x20u, server.sid);
                m_memory.write32(server.serverData + 0x28u, server.function);
                m_memory.write32(server.serverData + 0x2Cu, server.buffer);
            }
            setV0(server.serverData);
            return true;
        }
        case 18:
            setV0(0);
            return true;
        case 19: // SetRpcQueue
            if (isValidIopRamRange(cpu.gpr[4], 4u))
                m_memory.write32(cpu.gpr[4], cpu.gpr[5]);
            setV0(cpu.gpr[4]);
            return true;
        case 20:
        case 21:
            setV0(0);
            return true;
        case 22: // RpcLoop
            m_kernel.sleepCurrent(cpu);
            setV0(0);
            return true;
        case 23:
            setV0(0);
            return true;
        case 24: // RemoveRpc
        {
            const uint32_t serverData = cpu.gpr[4];
            for (auto server = m_servers.begin(); server != m_servers.end(); ++server)
            {
                if (server->second.serverData == serverData)
                {
                    m_servers.erase(server);
                    break;
                }
            }
            setV0(0);
            return true;
        }
        case 25:
        case 26:
        case 27:
        case 28:
        case 29:
            setV0(0);
            return true;
        default:
            return false;
        }
    }

    RpcResult IopRpcBridge::handleRpc(const RpcRequest &request, IopGuestExecutor &executor)
    {
        RpcResult result{};
        const auto serverIt = m_servers.find(request.sid);
        if (serverIt == m_servers.end() || serverIt->second.function == 0u)
            return result;

        RpcServer &server = serverIt->second;
        if (request.send.size != 0u && server.buffer != 0u)
        {
            const uint32_t bufferPhysical = IopMemory::physicalAddress(server.buffer);
            if (bufferPhysical < IopMemory::RamSize)
            {
                const uint32_t copySize = std::min<uint32_t>(request.send.size, IopMemory::RamSize - bufferPhysical);
                if (copySize != 0u)
                {
                    std::vector<uint8_t> payload(copySize);
                    if (m_host.readGuest(request.send.address, payload.data(), payload.size()))
                        (void)m_memory.writeRam(server.buffer, payload.data(), payload.size());
                }
            }
        }

        const int32_t queueThreadId =
            (server.queue != 0u && isValidIopRamRange(server.queue, 4u))
                ? static_cast<int32_t>(m_memory.read32(server.queue))
                : 0;
        uint32_t returnPointer = executor.executeRpcFunction(server.function,
                                                             request.function,
                                                             server.buffer,
                                                             request.send.size,
                                                             0u,
                                                             server.gp,
                                                             queueThreadId);
        if (returnPointer == 0u)
            returnPointer = server.buffer;
        if (request.receive.address != 0u && request.receive.size != 0u && returnPointer != 0u)
        {
            const uint32_t physical = IopMemory::physicalAddress(returnPointer);
            if (physical < IopMemory::RamSize)
            {
                const uint32_t copySize = std::min<uint32_t>(request.receive.size, IopMemory::RamSize - physical);
                (void)m_host.writeGuest(request.receive.address, m_memory.ram().data() + physical, copySize);
                if (copySize < request.receive.size)
                    (void)m_host.zeroGuest(request.receive.address + copySize, request.receive.size - copySize);
            }
        }

        result.handled = true;
        result.resultAddress = request.receive.address;
        result.serverDispatchPolicy = ServerDispatchPolicy::Suppress;
        result.signalNowaitCompletion = true;
        result.signalCompletion = true;
        return result;
    }

    void IopRpcBridge::onSifTransfer(const SifTransfer &transfer)
    {
        // The EE SIF transport owns the actual directional memory movement.
        // Services still receive both phases through IopSubsystem, but mirroring
        // IOP bytes through an equal-numbered EE address would alias two distinct
        // PS2 address spaces and can overwrite live game data.
        (void)transfer;
    }

    void IopRpcBridge::removeServersInRange(uint32_t base, uint32_t size)
    {
        for (auto server = m_servers.begin(); server != m_servers.end();)
        {
            const uint32_t function = IopMemory::physicalAddress(server->second.function);
            if (function >= base && function < base + size)
                server = m_servers.erase(server);
            else
                ++server;
        }
    }

    bool IopRpcBridge::hasServer(uint32_t sid) const noexcept
    {
        const auto server = m_servers.find(sid);
        return server != m_servers.end() && server->second.function != 0u;
    }

    void IopRpcBridge::stateIo(ps2x::state::Archive &ar)
    {
        ar(m_servers, m_nextDmaId, m_nextEeRpcToken, m_sifInitialized);
    }
}
