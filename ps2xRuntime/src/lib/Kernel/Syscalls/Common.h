#include "ps2_syscalls.h"
#include "ps2_log.h"
#include "ps2_runtime.h"
#include "runtime/ee_scheduler.h"
#include "ps2_runtime_macros.h"
#include "ps2_stubs.h"
#include "ps2x/iop/ps2_path.h"
#include <iostream>
#include <algorithm>
#include <cctype>
#include <cstring>
#include <cstdio>
#include <cmath>
#include <fstream>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <thread>
#include <atomic>
#include <filesystem>
#include <chrono>
#include <ctime>
#include <memory>
#include <string>

#ifndef _WIN32
#include <unistd.h>
#include <sys/stat.h>
#endif
#include <ThreadNaming.h>

std::string translatePs2Path(const char *ps2Path);

#include "Helpers/Path.h"
#include "Helpers/State.h"
#include "Helpers/Loader.h"
#include "Helpers/Runtime.h"

inline bool resolveEeGuestRange(uint32_t address, size_t size, uint32_t &offset, bool &scratch)
{
    return ps2ResolveGuestRange(address, size, offset, scratch);
}

template <typename T>
inline const T *getEeGuestStruct(const uint8_t *rdram, uint32_t address)
{
    uint32_t offset = 0;
    bool scratch = false;
    if (!rdram || (address & (alignof(T) - 1u)) != 0u ||
        !resolveEeGuestRange(address, sizeof(T), offset, scratch))
    {
        return nullptr;
    }
    if (scratch)
    {
        const uint8_t *base = ps2GetScratchpadHostPtr();
        return base ? reinterpret_cast<const T *>(base + offset) : nullptr;
    }
    return reinterpret_cast<const T *>(rdram + offset);
}

template <typename T>
inline T *getEeGuestStruct(uint8_t *rdram, uint32_t address)
{
    return const_cast<T *>(getEeGuestStruct<T>(static_cast<const uint8_t *>(rdram), address));
}
