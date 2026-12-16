//===- AIETargetLdScript.cpp -----------------------------------*- C++ -*-===//
//
// Copyright (C) 2023 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "aie/Dialect/AIE/IR/AIECoreMemory.h"
#include "aie/Dialect/AIE/IR/AIECoreSymbols.h"
#include "aie/Dialect/AIE/IR/AIEDialect.h"
#include "aie/Targets/AIETargetShared.h"
#include "aie/Targets/AIETargets.h"

#include <optional>

using namespace mlir;
using namespace xilinx;
using namespace xilinx::AIE;

// Places `name` at `address`. Given `layout`, writes placeholders for both
// and records the symbol instead.
static void placeSymbol(raw_ostream &output, llvm::StringRef name,
                        uint64_t address, LdScriptLayout *layout) {
  if (layout) {
    layout->symbols.push_back({name.str(), address});
    output << ". = @A;\n@S = .;\n";
    return;
  }
  output << ". = 0x" << llvm::utohexstr(address) << ";\n";
  output << name << " = .;\n";
}

// Output the memorymap in gnu linker format for the given buffer operations,
// with the given offset. The offset is different depending on where the buffers
// are accessed from.
static void writeLDScriptMap(raw_ostream &output, BufferOp buf, int offset,
                             LdScriptLayout *layout) {
  int bufferBaseAddr = getBufferBaseAddress(buf);
  int numBytes = buf.getAllocationSize();
  placeSymbol(output, buf.name().getValue(), offset + bufferBaseAddr, layout);
  output << ". += 0x" << llvm::utohexstr(numBytes) << ";\n";
}

///// ld.script format:
//
// MEMORY
// {
//    program (RX) : ORIGIN = 0, LENGTH = 0x0020000
//    data (!RX) : ORIGIN = 0x20000, LENGTH = 0x0020000
// }
// ENTRY(__start)
// INPUT(something.o)
// SECTIONS
// {
//   . = 0x0;
//   .text : {
//      // the __start symbol has to come at address zero.
//      *crt0.o(.text*)
//      __ctors_start__ = .;
//      __init_array_start = .;
//      KEEP(SORT(*)(.init_array))
//      __ctors_end__ = .;
//      __init_array_end = .;
//      __dtors_start__ = .;
//      __dtors_end__ = .;
//      *(.text*)
//   } > program
//   .data : { *(.data*) } > data
//   . = 0x20000;
//   _sp_start_value_DM_stack = .;
//   . = 0x24000;
//   a = .;
//   . += 1024;
//   .bss : { *(.bss*) } > data
// }
// PROVIDE(main = core_3_3);

// The script, or with `layout`, its shape, recording the symbols in `layout`.
static LogicalResult
writeLdScript(ModuleOp module, raw_ostream &output, int tileCol, int tileRow,
              llvm::StringRef deviceName, bool probe,
              llvm::function_ref<std::string(llvm::StringRef)> resolveLinkFile,
              LdScriptLayout *layout) {
  DenseMap<TileID, Operation *> tiles;
  DenseMap<Operation *, SmallVector<BufferOp, 4>> buffers;

  DeviceOp targetOp =
      AIE::DeviceOp::getForSymbolInModuleOrError(module, deviceName);

  if (!targetOp) {
    return failure();
  }
  if (!probe && failed(checkBufferAddresses(targetOp)))
    return failure();

  collectTiles(targetOp, tiles);
  collectBuffers(targetOp, buffers);

  for (auto tile : targetOp.getOps<TileOp>()) {
    if (tile.colIndex() == tileCol && tile.rowIndex() == tileRow) {
      TileID srcCoord = {tile.colIndex(), tile.rowIndex()};
      // The "data" region below holds the sections the core compiler generates
      // itself (.data, .rodata and .bss) and that nothing places explicitly. It
      // is one contiguous region, so its size bounds what the core can link,
      // and the total free memory on the tile does not.
      const auto &targetModel = getTargetModel(tile);
      MemoryRun stackRun;
      if (auto core = tile.getCoreOp()) {
        if (!probe && core.getStackBank() && !core.getStackAddress())
          return core.emitOpError(
              "stack_bank has no assigned stack_address; run "
              "--aie-assign-buffer-addresses with bank-aware allocation");
        stackRun = core.getStackRun();
      }
      MemoryRun dataRun =
          probe ? MemoryRun{stackRun.end(),
                            targetModel.getLocalMemorySize() - stackRun.end()}
                : coreDataRegion(tile, buffers[tiles[srcCoord]]);
      // The checks below all ask whether placement is stale. A probe link runs
      // before placement, so there is nothing yet to be stale.
      if (!probe) {
        if (dataRun.start < 0 ||
            dataRun.end() > targetModel.getLocalMemorySize())
          return tile.emitOpError(
              "data region runs past this tile's local memory; the buffer "
              "allocator's placement is stale. Re-run "
              "--aie-assign-buffer-addresses");
        if (dataRun.size > 0 && stackRun.size > 0 &&
            dataRun.start < stackRun.end() && stackRun.start < dataRun.end())
          return tile.emitOpError(
              "data region overlaps the stack; the buffer allocator's "
              "placement is stale. Re-run --aie-assign-buffer-addresses");

        // A pass that adds or moves a buffer after the allocator ran leaves the
        // region aliasing it, and the core compiler and that buffer would then
        // write over each other. Report the alias here.
        for (auto buf : buffers[tiles[srcCoord]]) {
          if (buf.getCoreData() || buf.getAllocationSize() == 0 ||
              dataRun.size == 0) {
            continue;
          }
          int64_t bufStart = getBufferBaseAddress(buf);
          int64_t bufEnd = bufStart + buf.getAllocationSize();
          if (bufStart < dataRun.end() && dataRun.start < bufEnd) {
            return tile.emitOpError("data region 0x")
                   << llvm::utohexstr(dataRun.start) << "-0x"
                   << llvm::utohexstr(dataRun.end() - 1) << " overlaps buffer '"
                   << buf.name().getValue() << "' at 0x"
                   << llvm::utohexstr(bufStart)
                   << "; the buffer allocator's placement is stale. Re-run "
                      "--aie-assign-buffer-addresses";
          }
        }
      }

      // Was hardcoded to 0x20000 -- eight times the real 0x4000 -- which let
      // an overflowing core link cleanly and fail much later in aie-codegen's
      // ELF loader instead of here, at the linker, naming the section.
      int origin =
          targetModel.getMemInternalBaseAddress(srcCoord) + dataRun.start;
      int length = dataRun.size;
      bool reservedData =
          !probe && llvm::any_of(buffers[tiles[srcCoord]], [](BufferOp buf) {
            return buf.getCoreData();
          });
      llvm::SmallVector<MemoryRun> bankRuns;
      if (probe) {
        // A probe measures; it does not judge. Section sizes come from the
        // objects and the garbage collection, never from how much room a region
        // offers, so every region is given the whole tile and the regions are
        // allowed to overlap. A design too big to link still probes cleanly,
        // and the real link reports it with the diagnostic that belongs there.
        int numBanks = targetModel.getNumBanks(srcCoord.col, srcCoord.row);
        int64_t bankSize =
            numBanks > 0 ? targetModel.getLocalMemorySize() / numBanks : 0;
        for (int bank = 0; bank < numBanks; ++bank)
          bankRuns.push_back(
              MemoryRun{bankSize * bank, targetModel.getLocalMemorySize()});
      } else {
        bankRuns = coreBankRegions(tile, buffers[tiles[srcCoord]],
                                   reservedData ? dataRun : MemoryRun{});
      }
      std::string dataOrigin = "0x" + llvm::utohexstr(origin);
      std::string dataEnd = "0x" + llvm::utohexstr(origin + length);
      if (!reservedData) {
        // Bank sections have fixed regions. LLD resolves their sizes before
        // assigning ordinary data, including BSS-only cores and empty banks.
        for (auto [bank, run] : llvm::enumerate(bankRuns)) {
          int64_t bankStart =
              targetModel.getMemInternalBaseAddress(srcCoord) + run.start;
          if (run.size == 0 || bankStart >= origin + length ||
              bankStart + run.size <= origin) {
            continue;
          }
          std::string sec = bankSectionName(bank);
          std::string end = "(ADDR(" + sec + ") + SIZEOF(" + sec + "))";
          dataOrigin = "MAX(" + dataOrigin + ", (SIZEOF(" + sec +
                       ") != 0 ? MIN(" + dataEnd + ", " + end + ") : 0))";
        }
      }
      output << R"THESCRIPT(
MEMORY
{
)THESCRIPT";
      output << "   program (RX) : ORIGIN = 0, LENGTH = 0x"
             << llvm::utohexstr(targetModel.getUsableProgramMemorySize())
             << "\n";
      output << "   data (!RX) : ORIGIN = " << dataOrigin << ", LENGTH = ";
      if (reservedData) {
        output << "0x" << llvm::utohexstr(length);
      } else {
        output << dataEnd << " - " << dataOrigin;
      }
      output << "\n";
      // One region per bank, for statics a kernel pins with a bank attribute.
      // A bank with nothing spare gets a zero-length region rather than being
      // left out, so a section aimed at it overflows by name instead of
      // becoming an orphan.
      for (auto [bank, run] : llvm::enumerate(bankRuns)) {
        output << "   " << bankRegionName(bank) << " (!RX) : ORIGIN = 0x"
               << llvm::utohexstr(
                      targetModel.getMemInternalBaseAddress(srcCoord) +
                      run.start)
               << ", LENGTH = 0x" << llvm::utohexstr(run.size) << "\n";
      }
      output << R"THESCRIPT(}
ENTRY(__start)
SECTIONS
{
  . = 0x0;
  .text : {
     /* the __start symbol has to come at address zero. */
     *crt0.o(.text*)
     _ctors_start = .;
     _init_array_start = .;
     KEEP(SORT(*.init_array))
     _ctors_end = .;
     _init_array_end = .;
     _dtors_start = .;
     _dtors_end = .;
     *(.text*)
  } > program
)THESCRIPT";
      // Ahead of .data and .bss: lld assigns an input section to the first
      // description that matches it, and the wildcards below would otherwise
      // take the bank-pinned ones.
      for (auto [bank, run] : llvm::enumerate(bankRuns)) {
        std::string sec = bankSectionName(bank);
        output << "  " << sec << " : { *(" << sec << " " << sec << ".*)"
               << " *(*.DM_bank" << bankLetter(bank) << "*) } > "
               << bankRegionName(bank) << "\n";
      }
      output << R"THESCRIPT(  .data : {
     *(.data*)
     *(.rodata*)
  } > data
  .comment : {
     *(.comment*)
  }
  .symtab : {
     *(.symtab)
  }
  .shstrtab : {
     *(.shstrtab)
  }
  .strtab : {
     *(.strtab)
  }
  .stack_sizes : {
     *(.stack_sizes)
  }
  /* Memory tables that Peano emits into core objects. They are not loaded.
     An object without them gets no output section, so the link is unchanged. */
  .tctmemstrtab : {
     *(.tctmemstrtab)
  }
  .tctmemtabl : {
     *(.tctmemtabl)
  }
  .tctmemtab : {
     *(.tctmemtab)
  }
  /* Bitcode an object carries for aiecc's own analysis. It describes the core
     rather than running on it, and --orphan-handling=error rejects any section
     with no home, so name it here to drop it. */
  /DISCARD/ : {
     *(.llvmbc)
     *(.llvmcmd)
  }

)THESCRIPT";
      auto doBuffer = [&](std::optional<TileID> tile, int offset,
                          const std::string &dir) {
        if (tile) {
          // A probe has no addresses yet. Each symbol stands at its memory's
          // base, a data address no function starts at, so the probe resolves
          // exactly the symbols the real link does.
          if (tiles.count(*tile)) {
            for (auto buf : buffers[tiles[*tile]]) {
              if (buf.getCoreData()) {
                continue;
              }
              if (probe && layout) {
                layout->symbols.push_back(
                    {buf.name().getValue().str(), (uint64_t)offset});
                output << "@S = @A;\n";
              } else if (probe) {
                output << buf.name().getValue() << " = 0x"
                       << llvm::utohexstr(offset) << ";\n";
              } else {
                writeLDScriptMap(output, buf, offset, layout);
              }
            }
          }
        } else {
          output << "/* No tile with memory exists to the " << dir << ". */\n";
          output << ". = 0x" << llvm::utohexstr(offset) << ";\n";
          uint32_t localMemSize = targetModel.getLocalMemorySize();
          output << ". += 0x" << llvm::utohexstr(localMemSize) << ";\n";
        }
      };

      // Stack
      if (auto core = tile.getCoreOp()) {
        MemoryRun stackRun = core.getStackRun();
        placeSymbol(output, "_sp_start_value_DM_stack",
                    targetModel.getMemInternalBaseAddress(srcCoord) +
                        stackRun.start,
                    layout);
        output << ". += 0x" << llvm::utohexstr(stackRun.size)
               << "; /* stack */\n";
      } else {
        placeSymbol(output, "_sp_start_value_DM_stack",
                    targetModel.getMemInternalBaseAddress(srcCoord), layout);
        output << "/* no stack allocated */\n";
      }

      doBuffer(targetModel.getMemSouth(srcCoord),
               targetModel.getMemSouthBaseAddress(), std::string("south"));
      doBuffer(targetModel.getMemWest(srcCoord),
               targetModel.getMemWestBaseAddress(), std::string("west"));
      doBuffer(targetModel.getMemNorth(srcCoord),
               targetModel.getMemNorthBaseAddress(), std::string("north"));
      doBuffer(targetModel.getMemEast(srcCoord),
               targetModel.getMemEastBaseAddress(), std::string("east"));

      output << "  .bss : { *(.bss*) } > data\n";
      // INPUT() directives must follow the closing brace of SECTIONS; placing
      // them inside SECTIONS is invalid linker script syntax.
      output << "}\n";
      if (auto coreOp = tile.getCoreOp()) {
        // `link_files` holds the ordinary final-link inputs (object files)
        if (auto filesAttr = coreOp.getLinkFiles()) {
          // Canonical path: link_files populated by aie-assign-core-link-files.
          for (auto f : filesAttr->getAsRange<mlir::StringAttr>()) {
            output << "INPUT("
                   << (resolveLinkFile ? resolveLinkFile(f.getValue())
                                       : f.getValue().str())
                   << ")\n";
          }
        } else if (auto fileAttr = coreOp.getLinkWith()) {
          // Deprecated fallback: core-level link_with was not migrated by
          // aie-assign-core-link-files (e.g., the pass was not run). It carries
          // no mode, so it is always an ordinary link input.
          output << "INPUT(" << fileAttr.value().str() << ")\n";
        }

        std::string main = "core_" + std::to_string(tile.getCol()) + "_" +
                           std::to_string(tile.getRow());
        if (layout) {
          layout->symbols.push_back({main, std::nullopt});
          main = "@S";
        }
        output << "PROVIDE(main = " << main << ");\n";
      }
    }
  }
  return success();
}

LogicalResult xilinx::AIE::AIETranslateToLdScript(
    ModuleOp module, raw_ostream &output, int tileCol, int tileRow,
    llvm::StringRef deviceName, bool probe,
    llvm::function_ref<std::string(llvm::StringRef)> resolveLinkFile,
    LdScriptLayout *layout) {
  if (failed(writeLdScript(module, output, tileCol, tileRow, deviceName, probe,
                           resolveLinkFile, nullptr)))
    return failure();
  if (!layout)
    return success();
  // The checks passed above, so this cannot fail.
  *layout = {};
  llvm::raw_string_ostream shape(layout->shape);
  return writeLdScript(module, shape, tileCol, tileRow, deviceName, probe,
                       resolveLinkFile, layout);
}
