#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ps2x::state
{
    class Archive;
}

namespace ps2x::iop::detail
{
    class IopMemory;

    struct IopImportCall
    {
        std::string library;
        uint16_t ordinal = 0;
        uint16_t version = 0;
    };

    class IopImportRegistry
    {
    public:
        explicit IopImportRegistry(IopMemory &memory) noexcept;

        void reset();
        [[nodiscard]] std::optional<IopImportCall> decode(uint32_t pc) const;
        [[nodiscard]] bool registerExportTable(uint32_t address);
        [[nodiscard]] bool releaseExportTable(uint32_t address);
        [[nodiscard]] uint32_t findTable(std::string_view library, std::optional<uint16_t> version = std::nullopt) const;
        [[nodiscard]] uint32_t resolve(std::string_view library, uint16_t ordinal, std::optional<uint16_t> version = std::nullopt) const;
        [[nodiscard]] int32_t setRebootTimeLibraryHandlingMode(uint32_t address, uint32_t mode);
        void eraseRange(uint32_t base, uint32_t size);

        // Save state: saves or restores the guest-visible state (same executable only).
        void stateIo(ps2x::state::Archive &ar);

    private:
        struct ExportLibrary
        {
            uint32_t tableAddress = 0;
            uint16_t version = 0;
            std::string name;
            std::vector<uint32_t> functions;

            template <class A>
            void stateIo(A &ar) { ar(tableAddress, version, name, functions); }
        };

        [[nodiscard]] const ExportLibrary *findLibrary(std::string_view name, std::optional<uint16_t> version) const;

        struct DecodeCacheEntry
        {
            bool valid = false;
            bool isImport = false;
            uint32_t physPc = 0u;
            uint32_t delayWord = 0u;
            IopImportCall call{};
        };
        static constexpr size_t kDecodeCacheSize = 256u;

        IopMemory &m_memory;
        std::map<uint32_t, ExportLibrary> m_libraries;
        mutable std::array<DecodeCacheEntry, kDecodeCacheSize> m_decodeCache{};
    };
}
