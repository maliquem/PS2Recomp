#pragma once

#include "ps2_syscalls.h"

namespace ps2_syscalls
{
    void SifStopModule(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
    void SifLoadModule(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
    void SifInitRpc(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
    void SifBindRpc(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
    void SifCallRpc(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
    void SifRegisterRpc(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
    void SifCheckStatRpc(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
    void SifSetRpcQueue(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
    void SifRemoveRpcQueue(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
    void SifRemoveRpc(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
    void sceSifCallRpc(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
    void sceSifSendCmd(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
    void sceRpcGetPacket(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
    bool lookupEeRpcServer(const uint8_t *rdram,
                           uint32_t sid,
                           uint32_t &serverAddress,
                           uint32_t &serverBuffer,
                           uint32_t &serverCallbackBuffer);
    bool dispatchEeRpcFromIop(PS2Runtime *runtime,
                              uint8_t *rdram,
                              uint32_t serverAddress,
                              uint32_t function,
                              uint32_t mode,
                              const void *sendData,
                              uint32_t sendSize,
                              uint32_t receiveIopAddress,
                              uint32_t receiveSize,
                              uint32_t completionToken,
                              uint32_t endFunction,
                              uint32_t endParameter,
                              uint32_t endGp);
}
