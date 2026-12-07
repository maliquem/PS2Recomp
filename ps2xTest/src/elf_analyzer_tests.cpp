#include "MiniTest.h"
#include "ps2recomp/elf_analyzer.h"
#include "ps2recomp/function_classifier.h"
#include "ps2recomp/instructions.h"
#include "ps2recomp/types.h"

#include <elfio/elfio.hpp>
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <unordered_map>
#include <vector>

using namespace ps2recomp;

namespace
{
    Instruction makeInstruction(uint32_t address, uint32_t opcode)
    {
        Instruction inst;
        inst.address = address;
        inst.opcode = opcode;
        return inst;
    }
}

void register_elf_analyzer_tests()
{
    MiniTest::Case("ElfAnalyzerHeuristics", [](TestCase &tc)
                   {
                       tc.Run("library-symbol classification table", [](TestCase &t)
                              {
            ElfAnalyzer analyzer("dummy.elf");

            t.IsTrue(analyzer.isLibrarySymbolNameForHeuristics("printf"),
                     "printf should be classified as library");
            t.IsTrue(analyzer.isLibrarySymbolNameForHeuristics("_printf"),
                     "_printf should be classified as library");
            t.IsTrue(analyzer.isLibrarySymbolNameForHeuristics("sceCdRead"),
                     "sce-prefixed PS2 API should be classified as library");
            t.IsTrue(analyzer.isLibrarySymbolNameForHeuristics("SetSyscall"),
                     "SetSyscall kernel wrapper should be classified as library/runtime");
            t.IsTrue(analyzer.isLibrarySymbolNameForHeuristics("SetTLBEntry"),
                     "SetTLBEntry kernel wrapper should be classified as library/runtime");
            t.IsTrue(analyzer.isLibrarySymbolNameForHeuristics("InitTLB"),
                     "InitTLB kernel wrapper should be classified as library/runtime");
            t.IsTrue(analyzer.isLibrarySymbolNameForHeuristics("AddIntcHandler2"),
                     "AddIntcHandler2 kernel wrapper should be classified as library/runtime");
            t.IsTrue(analyzer.isLibrarySymbolNameForHeuristics("SetGsCrt"),
                     "SetGsCrt kernel wrapper should be classified as library/runtime");
            t.IsTrue(analyzer.isLibrarySymbolNameForHeuristics("__sbprintf"),
                     "optional stdio internals should be classified as library functions");

            t.IsFalse(analyzer.isLibrarySymbolNameForHeuristics("bhEne13_Brain"),
                      "named game function should not be classified as library");
            t.IsFalse(analyzer.isLibrarySymbolNameForHeuristics("ScenePrerender"),
                      "game functions beginning with Scene should not be classified as sce SDK APIs");
            t.IsFalse(analyzer.isLibrarySymbolNameForHeuristics("sub_00100C00"),
                      "unreliable auto-generated names should not be classified as library"); });

                       tc.Run("runtime handler filter keeps unsupported SDK names informational", [](TestCase &t)
                              {
            t.IsTrue(FunctionClassifier::hasRuntimeHandler("sceCdRead"),
                     "sceCdRead should resolve to a known runtime stub handler");
            t.IsTrue(FunctionClassifier::hasRuntimeHandler("_printf"),
                     "runtime handler resolution should accept leading underscore aliases");
            t.IsTrue(FunctionClassifier::hasRuntimeHandler("__ieee754_rem_pio2f"),
                     "double-underscore libm helpers should be active stubs only when the runtime knows them");
            t.IsTrue(FunctionClassifier::hasRuntimeHandler("__kernel_cosf"),
                     "runtime-known libm kernel helpers should resolve exactly");
            t.IsTrue(FunctionClassifier::hasRuntimeHandler("_realloc_r"),
                     "reentrant allocator aliases should resolve to runtime stubs");
            t.IsTrue(FunctionClassifier::hasRuntimeHandler("__malloc_lock"),
                     "newlib malloc locks should resolve to runtime stubs");
            t.IsTrue(FunctionClassifier::hasRuntimeHandler("memclr"),
                     "libdma memclr should resolve to a runtime stub");
            t.IsTrue(FunctionClassifier::hasRuntimeHandler("__divdi3"),
                     "libgcc 64-bit division should resolve to a runtime stub");
            t.IsFalse(FunctionClassifier::hasRuntimeHandler("GetRomName"),
                      "ABI-incompatible GetRomName variants must be recompiled instead of name-stubbed");
            t.IsFalse(FunctionClassifier::hasRuntimeHandler("__sbprintf"),
                      "optional stdio internals should not resolve as automatic runtime stubs");
            t.IsFalse(FunctionClassifier::hasRuntimeHandler("__sprint"),
                      "optional stdio internals should be TOML opt-in only");
            t.IsFalse(FunctionClassifier::hasRuntimeHandler("scePP1_Kick"),
                      "SDK functions without runtime handlers should not be active stubs"); });

                       tc.Run("reliable-symbol heuristic filters autogenerated names", [](TestCase &t)
                              {
            t.IsTrue(ElfAnalyzer::isReliableSymbolNameForHeuristics("bhEne13_Brain"),
                     "expected game symbol to be considered reliable");
            t.IsTrue(ElfAnalyzer::isReliableSymbolNameForHeuristics("SetupSoundDriver"),
                     "expected named function to be considered reliable");
            t.IsTrue(ElfAnalyzer::isReliableSymbolNameForHeuristics("sceCdRead"),
                     "expected PS2 API symbol to be considered reliable");

            t.IsFalse(ElfAnalyzer::isReliableSymbolNameForHeuristics("sub_00100C00"),
                      "sub_ prefix should be treated as unreliable");
            t.IsFalse(ElfAnalyzer::isReliableSymbolNameForHeuristics("func_1ABC"),
                      "func_ prefix should be treated as unreliable");
            t.IsFalse(ElfAnalyzer::isReliableSymbolNameForHeuristics("entry_001000"),
                      "entry_ prefix should be treated as unreliable");
            t.IsFalse(ElfAnalyzer::isReliableSymbolNameForHeuristics("LAB_00001234"),
                      "LAB_ prefix should be treated as unreliable");
            t.IsFalse(ElfAnalyzer::isReliableSymbolNameForHeuristics("0x00100ABC"),
                      "pure hex-style symbol should be treated as unreliable"); });

                       tc.Run("entry-point mapping handles exact inside and fallback", [](TestCase &t)
                              {
            Function f1;
            f1.name = "funcA";
            f1.start = 0x1000;
            f1.end = 0x1100;

            Function f2;
            f2.name = "funcB";
            f2.start = 0x1100;
            f2.end = 0x1200;

            Function f3;
            f3.name = "fallbackA";
            f3.start = 0x100000;
            f3.end = 0x100100;

            std::vector<Function> functions{f1, f2, f3};

            t.Equals(ElfAnalyzer::findEntryFunctionIndexForHeuristics(functions, 0x1100), 1,
                     "exact entry should map to function start");
            t.Equals(ElfAnalyzer::findEntryFunctionIndexForHeuristics(functions, 0x10F0), 0,
                     "entry inside range should map to containing function");
            t.Equals(ElfAnalyzer::findEntryFunctionIndexForHeuristics(functions, 0x2000), -1,
                     "unknown entry should return no mapping");
            t.Equals(ElfAnalyzer::findFallbackEntryFunctionIndexForHeuristics(functions), 2,
                     "fallback should find 0x100000 entry");

            Function fallbackB;
            fallbackB.name = "fallbackB";
            fallbackB.start = 0x80100000;
            fallbackB.end = 0x80100100;

            std::vector<Function> fallbackOnly{fallbackB};
            t.Equals(ElfAnalyzer::findFallbackEntryFunctionIndexForHeuristics(fallbackOnly), 0,
                     "fallback should also accept 0x80100000"); });

                       tc.Run("risk signal detection reports hardware io mmi and self modifying code", [](TestCase &t)
                              {
            // Hardware I/O signal via LUI upper address in I/O region.
            Instruction hw = makeInstruction(0x1000, OPCODE_LUI);
            hw.immediate = 0x1002; // 0x10020000
            std::vector<Instruction> hwInst{hw};
            const bool hasHardwareIO = ElfAnalyzer::hasHardwareIOSignalForHeuristics(hwInst);
            t.IsTrue(hasHardwareIO, "hardware I/O signal should be detected");

            // Large + complex MMI signal.
            std::vector<Instruction> largeMmi(501);
            largeMmi[250] = makeInstruction(0x2000, OPCODE_MMI);
            largeMmi[250].isMMI = true;
            largeMmi[250].function = MMI_MMI1;
            const bool hasLargeComplexMMI = ElfAnalyzer::hasLargeComplexMMISignalForHeuristics(largeMmi);
            t.IsTrue(hasLargeComplexMMI, "large complex MMI signal should be detected");

            // Self-modifying signal: SW into a code section, with base from preceding LUI.
            Instruction lui = makeInstruction(0x3000, OPCODE_LUI);
            lui.rt = 9;
            lui.immediate = 0x1000; // base 0x10000000
            Instruction sw = makeInstruction(0x3004, OPCODE_SW);
            sw.rs = 9;
            sw.immediate = 0x2000; // target 0x10002000
            
            std::vector<Instruction> smcInst{lui, sw};
            Section code{};
            code.name = ".text";
            code.address = 0x10002000;
            code.size = 0x100;
            code.isCode = true;
            std::vector<Section> sections{code};
            const bool hasSelfModifying = ElfAnalyzer::hasSelfModifyingSignalForHeuristics(smcInst, sections);
            t.IsTrue(hasSelfModifying, "self-modifying signal should be detected");

            (void)hasHardwareIO;
            (void)hasLargeComplexMMI;
            (void)hasSelfModifying; });

                       tc.Run("jump-table detection finds canonical sltiu/bne/lw/jr pattern", [](TestCase &t)
                              {
            // sltiu -> bne/beq bounds check -> ... -> lui/addiu base -> lw -> jr loadedReg
            Instruction sltiu = makeInstruction(0x4000, OPCODE_SLTIU);
            sltiu.immediate = 3; // number of entries
            Instruction bne = makeInstruction(0x4004, OPCODE_BNE);
            Instruction filler = makeInstruction(0x4008, OPCODE_ADDIU);
            Instruction jtLui = makeInstruction(0x400C, OPCODE_LUI);
            jtLui.rt = 8;
            jtLui.immediate = 0x2000;
            Instruction jtAddiu = makeInstruction(0x4010, OPCODE_ADDIU);
            jtAddiu.rs = 8;
            jtAddiu.rt = 9; // load base register
            jtAddiu.immediate = 0x0100;
            Instruction jtLoad = makeInstruction(0x4014, OPCODE_LW);
            jtLoad.rs = 9;
            jtLoad.rt = 10;
            Instruction jtJump = makeInstruction(0x4018, OPCODE_SPECIAL);
            jtJump.function = SPECIAL_JR;
            jtJump.rs = 10;

            std::vector<Instruction> instructions{sltiu, bne, filler, jtLui, jtAddiu, jtLoad, jtJump};

            const uint32_t base = (0x2000u << 16) | 0x0100u;
            std::unordered_map<uint32_t, uint32_t> tableMemory{
                {base + 0, 0x101000},
                {base + 4, 0x102000},
                {base + 8, 0x103000},
            };

            auto readWord = [&tableMemory](uint32_t address, uint32_t &outWord) -> bool
            {
                auto it = tableMemory.find(address);
                if (it == tableMemory.end())
                {
                    return false;
                }
                outWord = it->second;
                return true;
            };

            auto jumpTables = ElfAnalyzer::detectJumpTablesForHeuristics(instructions, std::vector<Section>(), readWord);
            t.Equals(jumpTables.size(), static_cast<size_t>(1), "one jump table should be detected");
            if (!jumpTables.empty())
            {
                t.Equals(jumpTables[0].address, base, "jump table base address should match LUI/ADDIU pattern");
                t.Equals(jumpTables[0].baseRegister, static_cast<uint32_t>(9), "base register should match LW base");
                t.Equals(jumpTables[0].entries.size(), static_cast<size_t>(3), "entry count should match SLTIU bound");
                t.Equals(jumpTables[0].entries[0].target, static_cast<uint32_t>(0x101000), "entry 0 target should match");
                t.Equals(jumpTables[0].entries[1].target, static_cast<uint32_t>(0x102000), "entry 1 target should match");
                t.Equals(jumpTables[0].entries[2].target, static_cast<uint32_t>(0x103000), "entry 2 target should match");
            }

            Instruction invalid = sltiu;
            invalid.immediate = 1001; // rejected by guard
            auto invalidTables = ElfAnalyzer::detectJumpTablesForHeuristics(
                std::vector<Instruction>{invalid, bne, filler, jtLui, jtAddiu, jtLoad, jtJump}, std::vector<Section>(),
                readWord);
            t.Equals(invalidTables.size(), static_cast<size_t>(0),
                     "bounds over guard limit should not produce a jump table"); });

                       tc.Run("A55 PS2 scratchpad range and scheduled jump table detection", [](TestCase &t)
                              {
            Instruction ps1Io = makeInstruction(0x1000, OPCODE_LUI);
            ps1Io.immediate = 0x1F80;
            t.IsFalse(ElfAnalyzer::hasHardwareIOSignalForHeuristics({ps1Io}),
                      "PS1 scratchpad 0x1F800000 must not be flagged as PS2 hardware I/O");

            Instruction ps2Spr = makeInstruction(0x1000, OPCODE_LUI);
            ps2Spr.immediate = 0x7000;
            t.IsTrue(ElfAnalyzer::hasHardwareIOSignalForHeuristics({ps2Spr}),
                     "PS2 scratchpad 0x70000000 must be detected as hardware I/O");

            // Scheduled -O2 jump table: SLL sits between LUI and ADDIU + ADDU before LW.
            Instruction slti = makeInstruction(0x4000, OPCODE_SLTI);
            slti.immediate = 2;
            Instruction beql = makeInstruction(0x4004, OPCODE_BEQL);
            Instruction jtLui = makeInstruction(0x4008, OPCODE_LUI);
            jtLui.rt = 8;
            jtLui.immediate = 0x2000;
            Instruction sll = makeInstruction(0x400C, OPCODE_SPECIAL);
            sll.function = SPECIAL_SLL;
            sll.rd = 4;
            Instruction jtAddiu = makeInstruction(0x4010, OPCODE_ADDIU);
            jtAddiu.rs = 8;
            jtAddiu.rt = 8;
            jtAddiu.immediate = 0x0200;
            Instruction addu = makeInstruction(0x4014, OPCODE_SPECIAL);
            addu.function = SPECIAL_ADDU;
            addu.rs = 4;
            addu.rt = 8;
            addu.rd = 9;
            Instruction jtLoad = makeInstruction(0x4018, OPCODE_LW);
            jtLoad.rs = 9;
            jtLoad.rt = 10;
            Instruction jtJump = makeInstruction(0x401C, OPCODE_SPECIAL);
            jtJump.function = SPECIAL_JR;
            jtJump.rs = 10;

            const uint32_t base = 0x20000200u;
            std::unordered_map<uint32_t, uint32_t> tableMemory{{base, 0x101000u}, {base + 4u, 0x102000u}};
            auto readWord = [&tableMemory](uint32_t addr, uint32_t &outWord) -> bool {
                auto it = tableMemory.find(addr);
                if (it == tableMemory.end()) return false;
                outWord = it->second;
                return true;
            };

            auto tables = ElfAnalyzer::detectJumpTablesForHeuristics(
                {slti, beql, jtLui, sll, jtAddiu, addu, jtLoad, jtJump}, {}, readWord);
            t.Equals(tables.size(), static_cast<size_t>(1),
                     "scheduled SLTI/BEQL/LUI+SLL+ADDIU+ADDU/LW/JR jump table should be detected"); });

                       tc.Run("A51 buildCFG preserves fallthrough edge on branch-likely instructions", [](TestCase &t)
                              {
            Function func;
            func.name = "likely_cfg";
            func.start = 0x1000;
            func.end = 0x1018;

            Instruction bnel = makeInstruction(0x1000, OPCODE_BNEL);
            bnel.immediate = 2; // branch target: 0x1000 + 4 + 8 = 0x100C
            bnel.isBranch = true;
            bnel.hasDelaySlot = true;

            Instruction delay = makeInstruction(0x1004, OPCODE_ADDIU);
            Instruction fallthrough = makeInstruction(0x1008, OPCODE_ADDIU);
            Instruction target = makeInstruction(0x100C, OPCODE_SPECIAL);
            target.function = SPECIAL_JR;
            target.rs = 31;
            target.isReturn = true;
            Instruction retDelay = makeInstruction(0x1010, OPCODE_ADDIU);

            const CFG cfg = ElfAnalyzer::buildCFGForHeuristics(func, {bnel, delay, fallthrough, target, retDelay});
            const auto entryIt = cfg.find(0x1000u);
            t.IsTrue(entryIt != cfg.end(), "CFG entry block should exist");
            if (entryIt != cfg.end())
            {
                const auto &succ = entryIt->second.successors;
                const bool hasTarget = std::find(succ.begin(), succ.end(), 0x100Cu) != succ.end();
                const bool hasFallthrough = std::find(succ.begin(), succ.end(), 0x1008u) != succ.end();
                t.IsTrue(hasTarget, "BNEL should link branch target successor");
                t.IsTrue(hasFallthrough, "BNEL must keep fallthrough PC+8 successor");
            } });

                       tc.Run("A51 A55 homonym isolation, _gp/MMIO detection and Ghidra map re-decode", [](TestCase &t)
                              {
            const std::string uniqueSuffix =
                std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
            const std::filesystem::path tempRoot =
                std::filesystem::temp_directory_path() / ("ps2analyzer-audit-" + uniqueSuffix);
            std::filesystem::create_directories(tempRoot);
            const std::filesystem::path elfPath = tempRoot / "analyzer_test.elf";
            const std::filesystem::path tomlPath = tempRoot / "out.toml";
            const std::filesystem::path csvPath = tempRoot / "ghidra.csv";

            auto writeWord = [](std::vector<uint8_t> &buf, uint32_t word) {
                buf.push_back(static_cast<uint8_t>(word & 0xFFu));
                buf.push_back(static_cast<uint8_t>((word >> 8) & 0xFFu));
                buf.push_back(static_cast<uint8_t>((word >> 16) & 0xFFu));
                buf.push_back(static_cast<uint8_t>((word >> 24) & 0xFFu));
            };

            ELFIO::elfio writer;
            writer.create(ELFIO::ELFCLASS32, ELFIO::ELFDATA2LSB);
            writer.set_type(ELFIO::ET_EXEC);
            writer.set_machine(ELFIO::EM_MIPS);
            writer.set_entry(0x00100000u);

            ELFIO::section *text = writer.sections.add(".text");
            text->set_type(ELFIO::SHT_PROGBITS);
            text->set_flags(ELFIO::SHF_ALLOC | ELFIO::SHF_EXECINSTR);
            text->set_addr_align(4);
            text->set_address(0x00100000u);
            std::vector<uint8_t> textBytes;
            // Function 0x00100000 (entry point also named sceCdRead): LUI v0, 0x1000; LH v0, 0x1000(v0); JR ra; NOP
            writeWord(textBytes, (OPCODE_LUI << 26) | (2u << 16) | 0x1000u);
            writeWord(textBytes, (OPCODE_LH << 26) | (2u << 21) | (2u << 16) | 0x1000u);
            writeWord(textBytes, 0x03E00008u);
            writeWord(textBytes, 0x00000000u);
            // Function 0x00100010 (homonym sceCdRead stub candidate): JR ra; NOP
            writeWord(textBytes, 0x03E00008u);
            writeWord(textBytes, 0x00000000u);
            text->set_data(reinterpret_cast<const char *>(textBytes.data()), textBytes.size());

            ELFIO::section *strtab = writer.sections.add(".strtab");
            strtab->set_type(ELFIO::SHT_STRTAB);
            strtab->set_addr_align(1);
            ELFIO::section *symtab = writer.sections.add(".symtab");
            symtab->set_type(ELFIO::SHT_SYMTAB);
            symtab->set_info(1);
            symtab->set_link(strtab->get_index());
            symtab->set_addr_align(4);
            symtab->set_entry_size(writer.get_default_entry_size(ELFIO::SHT_SYMTAB));
            ELFIO::symbol_section_accessor symbols(writer, symtab);
            ELFIO::string_section_accessor strings(strtab);
            symbols.add_symbol(strings, "", 0, 0, ELFIO::STB_LOCAL, ELFIO::STT_NOTYPE, 0, ELFIO::SHN_UNDEF);
            symbols.add_symbol(strings, "_gp", 0x00208000u, 0, ELFIO::STB_GLOBAL, ELFIO::STT_OBJECT, 0, ELFIO::SHN_ABS);
            symbols.add_symbol(strings, "sceCdRead", 0x00100000u, 0x10u, ELFIO::STB_LOCAL, ELFIO::STT_FUNC, 0, text->get_index());
            symbols.add_symbol(strings, "sceCdRead", 0x00100010u, 0x08u, ELFIO::STB_GLOBAL, ELFIO::STT_FUNC, 0, text->get_index());
            writer.save(elfPath.string());

            ElfAnalyzer analyzer(elfPath.string());
            t.IsTrue(analyzer.analyze(), "analyzer should succeed on minimal test ELF");
            t.IsTrue(analyzer.generateToml(tomlPath.string()), "analyzer should generate TOML");

            std::ifstream tomlFile(tomlPath);
            std::stringstream tomlBuf;
            tomlBuf << tomlFile.rdbuf();
            const std::string tomlText = tomlBuf.str();
            t.IsTrue(tomlText.find("sceCdRead@0x00100010") != std::string::npos,
                     "non-entry sceCdRead homonym should appear in stubs");
            t.IsTrue(tomlText.find("sceCdRead@0x00100000") == std::string::npos,
                     "entry-point homonym must not be poisoned into stubs by name collision");
            t.IsTrue(tomlText.find("\"0x100004\" = \"0x10001000\"") != std::string::npos,
                     "non-LW/SW load (LH) to EE I/O should be recorded under [mmio]");

            {
                std::ofstream csvOut(csvPath);
                csvOut << "Name,Start,End,Size\n";
                csvOut << "renamed_entry,0x00100000,0x00100010,16\n";
            }
            t.IsTrue(analyzer.importGhidraMap(csvPath.string()), "importGhidraMap should succeed");
            const auto &funcs = analyzer.getFunctions();
            auto renamedIt = std::find_if(funcs.begin(), funcs.end(),
                                          [](const Function &f) { return f.start == 0x00100000u; });
            t.IsTrue(renamedIt != funcs.end() && !renamedIt->instructions.empty(),
                     "importGhidraMap should re-decode instructions after clearing cache");

            std::error_code removeError;
            std::filesystem::remove_all(tempRoot, removeError); }); });
}
