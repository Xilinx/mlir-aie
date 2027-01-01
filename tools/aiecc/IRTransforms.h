//===- IRTransforms.h ------------------------------------------*- C++ -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// MLIR-IR (and LLVM-IR text) helpers: pass-pipeline builders, clone-and-mutate
// utilities, and small in-place IR walks used by aiecc's graph edges.
//
//===----------------------------------------------------------------------===//

#ifndef AIECC_IRTRANSFORMS_H
#define AIECC_IRTRANSFORMS_H

#include "Actions.h"
#include "Graph.h"
#include "StackSizeAnalysis.h"
#include "Utils.h"

#include "aie/Conversion/AIEToConfiguration/AIEToConfiguration.h"
#include "aie/Conversion/Passes.h"
#include "aie/Dialect/AIE/IR/AIECoreSymbols.h"
#include "aie/Dialect/AIE/IR/AIEDialect.h"
#include "aie/Dialect/AIE/Transforms/AIEPasses.h"
#include "aie/Dialect/AIEVec/Transforms/Passes.h"
#include "aie/Dialect/AIEX/AIEUtils.h"
#include "aie/Dialect/AIEX/IR/AIEXDialect.h"
#include "aie/Dialect/AIEX/Transforms/AIEXPasses.h"
#include "aie/Target/LLVMIR/Dialect/XLLVM/XLLVMToLLVMIRTranslation.h"
#include "aie/Targets/AIETargets.h"

#include "mlir/Conversion/FuncToLLVM/ConvertFuncToLLVMPass.h"
#include "mlir/Conversion/MemRefToLLVM/MemRefToLLVM.h"
#include "mlir/Conversion/Passes.h"
#include "mlir/Conversion/UBToLLVM/UBToLLVM.h"
#include "mlir/Conversion/VectorToLLVM/ConvertVectorToLLVMPass.h"
#include "mlir/Conversion/VectorToSCF/VectorToSCF.h"
#include "mlir/Dialect/Arith/Transforms/Passes.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/Transforms/Passes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Threading.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Export.h"
#include "mlir/Transforms/Passes.h"

#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Bitcode/BitcodeReader.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/IRReader/IRReader.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace xilinx::aiecc {

inline void registerLLVMIRTranslations(mlir::DialectRegistry &registry) {
  mlir::registerBuiltinDialectTranslation(registry);
  mlir::registerLLVMDialectTranslation(registry);
  xilinx::xllvm::registerXLLVMDialectTranslation(registry);
}

// PDI ID attribute carried on each DeviceOp; readers (load_pdi stamping,
// full-ELF config.json) consult this rather than re-deriving walk order.
constexpr llvm::StringLiteral kPdiIdAttr = "aiecc.pdi_id";

//===----------------------------------------------------------------------===//
// IR inspection
//===----------------------------------------------------------------------===//

// Detect the AIE target arch (lowercase: "aie", "aie2", "aie2p", ...).
// Falls back to "aie2".
inline std::string detectAIETarget(mlir::ModuleOp m,
                                   llvm::StringRef deviceName = "") {
  for (auto devOp : m.getOps<xilinx::AIE::DeviceOp>()) {
    if (!deviceName.empty() && devOp.getSymName() != deviceName) {
      continue;
    }
    std::string s;
    llvm::raw_string_ostream os(s);
    if (mlir::succeeded(
            xilinx::AIE::AIETranslateToTargetArch(m, os, devOp.getSymName()))) {
      while (!s.empty() && (s.back() == '\n' || s.back() == '\r' ||
                            s.back() == ' ' || s.back() == '\t')) {
        s.pop_back();
      }
      if (!s.empty()) {
        return llvm::StringRef(s).lower();
      }
    }
    break;
  }
  return "aie2";
}

// True if a device of `m` targets AIE4.
inline bool moduleHasAie4Device(mlir::ModuleOp m) {
  return llvm::any_of(
      m.getOps<xilinx::AIE::DeviceOp>(), [](xilinx::AIE::DeviceOp d) {
        return llvm::isa<xilinx::AIE::AIE4TargetModel>(d.getTargetModel());
      });
}

// Per-core key `"<devName>_core_<col>_<row>"` — shared across compiled-elfs /
// pre-baked-elfs / ldscripts nodes for bundle-by-key zips.
inline std::string coreKey(xilinx::AIE::CoreOp coreOp) {
  auto tile = mlir::cast<xilinx::AIE::TileOp>(coreOp.getTile().getDefiningOp());
  auto dev = coreOp->getParentOfType<xilinx::AIE::DeviceOp>();
  return dev.getSymName().str() + "_core_" + std::to_string(tile.getCol()) +
         "_" + std::to_string(tile.getRow());
}

//===----------------------------------------------------------------------===//
// In-place IR mutations
//===----------------------------------------------------------------------===//

// Stamp `aiecc.pdi_id` 1-based on every DeviceOp. Call once on the
// pre-split module so the attribute propagates through clones.
inline void assignDevicePdiIds(mlir::ModuleOp module) {
  mlir::Builder b(module.getContext());
  int nextId = 1;
  for (auto d : module.getOps<xilinx::AIE::DeviceOp>()) {
    d->setAttr(kPdiIdAttr, b.getI32IntegerAttr(nextId++));
  }
}

// The runtime sequence a full ELF carries on each device with a runtime
// sequence. It does nothing, so the host times a dispatch of it as the fixed
// cost of every dispatch on the ELF's hardware context.
constexpr llvm::StringLiteral kEmptySequenceName = "aiecc_empty";

// Append an empty `kEmptySequenceName` runtime sequence, after the others, to
// every DeviceOp that has a runtime sequence. Fails on a device that already
// holds a symbol of that name.
inline mlir::LogicalResult addEmptySequences(mlir::ModuleOp module) {
  for (auto d : module.getOps<xilinx::AIE::DeviceOp>()) {
    if (d.getOps<xilinx::AIE::RuntimeSequenceOp>().empty()) {
      continue;
    }
    if (mlir::SymbolTable::lookupSymbolIn(d, kEmptySequenceName)) {
      return d.emitOpError()
             << "holds a symbol named '" << kEmptySequenceName
             << "', the empty runtime sequence aiecc adds to a full ELF";
    }
    auto b = mlir::OpBuilder::atBlockTerminator(&d.getBodyRegion().front());
    auto seq = xilinx::AIE::RuntimeSequenceOp::create(
        b, d.getLoc(), kEmptySequenceName, /*emit_parameter_sync_preamble=*/{},
        /*trace_buffer=*/{}, /*trace_slices=*/{},
        /*scratchpad_parameters=*/{});
    seq.getBody().emplaceBlock();
  }
  return mlir::success();
}

// Propagate each device's `aiecc.pdi_id` onto every load_pdi referencing it.
inline void assignLoadPdiIds(mlir::ModuleOp module) {
  module.walk([&](xilinx::AIEX::NpuLoadPdiOp lp) {
    auto ref = lp.getDeviceRefAttr();
    if (!ref) {
      return;
    }
    auto dev = module.lookupSymbol<xilinx::AIE::DeviceOp>(ref.getValue());
    if (!dev) {
      return;
    }
    if (auto id = dev->getAttrOfType<mlir::IntegerAttr>(kPdiIdAttr)) {
      lp.setId(static_cast<uint32_t>(id.getInt()));
    }
  });
}

//===----------------------------------------------------------------------===//
// Clone-and-mutate helpers
//===----------------------------------------------------------------------===//

// Collect `coreOp`'s merge-mode link artifacts -- the entries of
// `link_merge_files`, populated by aie-assign-core-link-files from
// `link_with_mode = "merge"` on the func.func declaration -- resolved to
// absolute paths. These are llvm-linked into the core's LLVM module before
// codegen (see buildObjectSubgraph's peano path) and inlined, eliminating the
// func.call boundary and the separately object-linked kernel object. Routing
// is decided purely by this attribute, never by file suffix: an artifact in
// the sibling `link_files` list is an ordinary final-link input whatever its
// format. The ldscript/BCF emitters emit `link_files` only, so an artifact
// merged here is never also object-linked and each symbol is defined once.
//
// The deprecated core-level `link_with` has nowhere to carry a mode, so it can
// never request merging and is not consulted here.
inline std::vector<std::string>
collectCoreIRLinkFiles(xilinx::AIE::CoreOp coreOp, llvm::StringRef inputFile,
                       llvm::StringRef workDir) {
  std::vector<std::string> files;
  if (auto mergeAttr = coreOp.getLinkMergeFiles()) {
    for (auto f : mergeAttr->getAsRange<mlir::StringAttr>()) {
      files.push_back(resolveExternalPath(f.getValue(), inputFile, workDir));
    }
  }
  return files;
}

// Sets `stack_size = defaultStackSize` on every CoreOp without an explicit
// `stack_size`. A CoreOp with an explicit `stack_size` keeps it.
inline void populateDefaultStackSize(mlir::ModuleOp module,
                                     int64_t defaultStackSize) {
  mlir::Builder b(module.getContext());
  module.walk([&](xilinx::AIE::CoreOp coreOp) {
    if (!coreOp.getStackSizeAttr()) {
      coreOp.setStackSizeAttr(
          b.getI32IntegerAttr(static_cast<int32_t>(defaultStackSize)));
    }
  });
}

// Rejects a negative `stack_size_override`. This repeats the check in
// external_func(), which hand-written MLIR skips. It runs ahead of
// compilation, so a link failure cannot preempt the diagnostic.
inline mlir::LogicalResult verifyStackSizeOverrides(mlir::ModuleOp module) {
  mlir::LogicalResult result = mlir::success();
  module.walk([&](mlir::func::FuncOp funcOp) {
    auto attr = funcOp->getAttrOfType<mlir::IntegerAttr>("stack_size_override");
    if (attr && attr.getInt() < 0) {
      funcOp.emitError() << "stack_size_override must be >= 0, got "
                         << attr.getInt();
      result = mlir::failure();
    }
  });
  return result;
}

// Collected per device, because each DeviceOp is its own symbol table, and a
// sibling device can bind one name to a different override.
inline llvm::StringMap<int64_t>
collectStackSizeOverrides(xilinx::AIE::DeviceOp device) {
  llvm::StringMap<int64_t> overrides;
  device.walk([&](mlir::func::FuncOp funcOp) {
    if (auto attr =
            funcOp->getAttrOfType<mlir::IntegerAttr>("stack_size_override")) {
      overrides[funcOp.getName()] = attr.getInt();
    }
  });
  return overrides;
}

// 0 for a tile without banks.
inline int64_t stackBankSize(xilinx::AIE::CoreOp op) {
  auto tile = op.getTileOp();
  const auto &tm = xilinx::AIE::getTargetModel(op);
  int numBanks = tm.getNumBanks(tile.getCol(), tile.getRow());
  return numBanks > 0 ? tm.getLocalMemorySize() / numBanks : 0;
}

// The bank the core's own code keeps its stack in, or nothing when the stack
// spans banks: an address space names one bank, and claiming one for a stack
// that spans two would tell Peano's bank-conflict model that every stack access
// hits it. Measured across the stack's extent, not its size, since a stack
// smaller than a bank still spans two when it starts part-way through one. A
// `stack_bank` core has no resolved address before placement, but the verifier
// holds that case to a single bank.
inline std::optional<int> stackAddressSpaceBank(xilinx::AIE::CoreOp op) {
  int64_t bankSize = stackBankSize(op);
  // Prefer the declared `stack_bank`. Codegen needs the bank, not the address,
  // and the bank is an input attribute whereas the address is resolved later by
  // the allocator.
  if (auto stackBank = op.getStackBank()) {
    return static_cast<int>(*stackBank);
  }
  if (bankSize <= 0) {
    return 0;
  }
  xilinx::AIE::MemoryRun stackRun = op.getStackRun();
  if (stackRun.start / bankSize != (stackRun.end() - 1) / bankSize) {
    return std::nullopt;
  }
  return static_cast<int>(stackRun.start / bankSize);
}

// Measures each core's stack requirement from its probe link, ahead of
// placement, and writes it to `measured_stack_size`, which sizes the stack of a
// core that leaves `stack_size` absent. Only an exact measurement is written;
// checkStackSizeRequirements reports the rest once the real link exists.
//
// The core's own object was compiled for the stack bank stackAddressSpaceBank
// chose from the default size. Kernels in `link_files` were compiled without
// that claim, so a stack that grows past the bank is still sound while every
// frame of a function the core object defines ends inside it.
inline mlir::LogicalResult recordStackDemand(
    mlir::ModuleOp module,
    llvm::function_ref<std::string(xilinx::AIE::CoreOp)> probeForCore,
    llvm::function_ref<std::string(xilinx::AIE::CoreOp)> objectForCore) {
  mlir::LogicalResult result = mlir::success();
  for (xilinx::AIE::DeviceOp device : module.getOps<xilinx::AIE::DeviceOp>()) {
    llvm::StringMap<int64_t> overrides = collectStackSizeOverrides(device);
    device.walk([&](xilinx::AIE::CoreOp coreOp) {
      std::string probe = probeForCore(coreOp);
      if (probe.empty() || coreOp.getStackSize()) {
        return;
      }
      llvm::StringSet<> claimed =
          xilinx::aiecc::readDefinedFunctionNames(objectForCore(coreOp));
      if (claimed.empty()) {
        return;
      }
      auto stackRes =
          xilinx::aiecc::computeStackRequirement(probe, overrides, claimed);
      if (!stackRes.bytes || !stackRes.unmeasured.empty() ||
          *stackRes.bytes > INT32_MAX) {
        return;
      }
      std::optional<int> bank = stackAddressSpaceBank(coreOp);
      int64_t bankSize = stackBankSize(coreOp);
      if (coreOp.getStackBank() && bankSize > 0 && *stackRes.bytes > bankSize) {
        coreOp.emitError()
            << "this core needs a " << *stackRes.bytes
            << "-byte stack, but stack_bank pins it to memory bank "
            << static_cast<char>('A' + *bank) << ", which holds " << bankSize
            << " bytes. Omit stack_bank and stack_address so that the stack "
               "can span banks";
        result = mlir::failure();
        return;
      }
      if (bank && !coreOp.getStackBank() && bankSize > 0 &&
          stackRes.claimedFrameEnd) {
        int64_t room = (*bank + 1) * bankSize - coreOp.getStackRun().start;
        if (*stackRes.claimedFrameEnd > room) {
          coreOp.emitError()
              << "this core needs a " << *stackRes.bytes
              << "-byte stack. Its own code was compiled to keep its stack "
                 "frames in memory bank "
              << static_cast<char>('A' + *bank) << ", but those frames reach "
              << *stackRes.claimedFrameEnd << " bytes into the stack, past the "
              << room << " bytes left in that bank. Set stack_size = "
              << *stackRes.bytes
              << " (Worker(stack_size=...) in IRON) so that the core is "
                 "compiled for a stack that spans banks";
          result = mlir::failure();
          return;
        }
      }
      coreOp.setMeasuredStackSizeAttr(
          mlir::Builder(module.getContext())
              .getI32IntegerAttr(static_cast<int32_t>(*stackRes.bytes)));
    });
  }
  return result;
}

// Measures each core's stack requirement from its linked ELF and writes it to
// `measured_stack_size` unless the probe link already did. `elfForCore` returns
// the path of the linked core, or an empty string for a core this run does not
// link.
//
// A core's call chain is `__start` (crt0) -> `_main_init` (crt1) -> the core
// body -> its kernels. `_main_init`'s frame stays live across the whole call
// to the core body. The linker supplies crt1, so the linked core holds that
// frame too.
//
// A requirement above the reservation placement made fails the build, as does
// a cycle in the call graph. An unmeasurable core warns and writes no
// attribute.
inline mlir::LogicalResult checkStackSizeRequirements(
    mlir::ModuleOp module,
    llvm::function_ref<std::string(xilinx::AIE::CoreOp)> elfForCore) {
  mlir::LogicalResult result = mlir::success();

  for (xilinx::AIE::DeviceOp device : module.getOps<xilinx::AIE::DeviceOp>()) {
    llvm::StringMap<int64_t> overrides = collectStackSizeOverrides(device);

    device.walk([&](xilinx::AIE::CoreOp coreOp) {
      std::string elf = elfForCore(coreOp);
      if (elf.empty()) {
        return;
      }

      auto stackRes = xilinx::aiecc::computeStackRequirement(elf, overrides);
      if (!stackRes.bytes) {
        if (stackRes.failureKind ==
            xilinx::aiecc::StackRequirementFailure::Cycle) {
          coreOp.emitError()
              << "cannot determine this core's stack requirement: "
              << stackRes.error
              << "; set stack_size_override on the affected kernel's "
                 "external_func()/func.func declaration (Kernel(...)/"
                 "ExternalFunction(...) in IRON), or pass "
                 "--no-measure-stack-size to skip this check entirely";
          result = mlir::failure();
        } else {
          mlir::emitWarning(coreOp.getLoc())
              << "cannot determine this core's stack requirement: "
              << stackRes.error
              << "; stack_size is not being validated for this core. Set "
                 "stack_size_override on the affected kernel's "
                 "external_func()/func.func declaration (Kernel(...)/"
                 "ExternalFunction(...) in IRON) to enable it";
        }
        return;
      }

      // An unchecked narrowing to i32 wraps to a small or negative number.
      if (*stackRes.bytes > INT32_MAX) {
        mlir::emitWarning(coreOp.getLoc())
            << "stack requirement computed as " << *stackRes.bytes
            << " bytes, which does not fit in the attribute's i32; "
               "stack_size is not being validated for this core";
        return;
      }

      int64_t required = *stackRes.bytes;
      uint32_t effective = coreOp.getEffectiveStackSize();
      bool sizedByProbe =
          !coreOp.getStackSizeAttr() && coreOp.getMeasuredStackSizeAttr();
      // An unmeasured frame counted as 0, so `required` is a lower bound. A
      // lower bound still catches a core that is short. The attribute carries
      // the exact requirement, so only an exact result reaches it. A probe
      // measurement stays: placement and the link laid the tile out from it.
      if (stackRes.unmeasured.empty()) {
        if (!sizedByProbe) {
          coreOp.setMeasuredStackSizeAttr(
              mlir::Builder(module.getContext())
                  .getI32IntegerAttr(static_cast<int32_t>(required)));
        }
      } else {
        auto diag = mlir::emitWarning(coreOp.getLoc())
                    << "no stack size information for "
                    << stackRes.unmeasured.size()
                    << " function(s) this core reaches, so its requirement is "
                       "at least "
                    << required
                    << " bytes and may be higher; compile the affected "
                       "source with -fstack-size-section, or set "
                       "stack_size_override on the kernel's external_func()/"
                       "func.func declaration (Kernel(...)/ExternalFunction"
                       "(...) in IRON): ";
        for (size_t i = 0; i < stackRes.unmeasured.size(); ++i) {
          diag << (i ? ", " : "") << stackRes.unmeasured[i];
        }
      }

      if (static_cast<int64_t>(effective) < required) {
        if (sizedByProbe) {
          coreOp.emitError()
              << "internal error: placement reserved " << effective
              << " bytes of stack from this core's probe link, but its final "
                 "link needs "
              << required
              << " bytes; please report this. Setting stack_size = " << required
              << " (Worker(stack_size=...) in IRON) works around it";
        } else if (coreOp.getStackSizeAttr()) {
          coreOp.emitError() << "stack_size = " << effective
                             << " is insufficient: this core needs " << required
                             << " bytes; increase stack_size to " << required
                             << " (Worker(stack_size=...) in IRON), or pass "
                                "--no-measure-stack-size to skip this check";
        } else {
          coreOp.emitError()
              << "stack_size is absent and this core's stack could not be "
                 "measured exactly before placement, so it uses the device "
                 "default of "
              << effective << " bytes, but it needs at least " << required
              << " bytes; set stack_size = " << required
              << " (Worker(stack_size=...) in IRON), or pass "
                 "--no-measure-stack-size to skip this check";
        }
        result = mlir::failure();
      }
    });
  }
  return result;
}

// Records what each core's linked sections occupy, and reports a data_size
// that falls short of them. The linker already refuses a region too small to
// hold the sections, so this catches a reservation the core never fills.
inline mlir::LogicalResult checkDataSizeRequirements(
    mlir::ModuleOp module,
    llvm::function_ref<std::string(xilinx::AIE::CoreOp)> elfForCore) {
  mlir::LogicalResult result = mlir::success();
  module.walk([&](xilinx::AIE::CoreOp coreOp) {
    std::string elf = elfForCore(coreOp);
    if (elf.empty()) {
      return;
    }
    std::optional<int64_t> measured =
        xilinx::aiecc::measureDataSectionBytes(elf);
    if (!measured) {
      return;
    }
    coreOp.setMeasuredDataSizeAttr(
        mlir::Builder(module.getContext())
            .getI32IntegerAttr(static_cast<int32_t>(*measured)));
    auto declared = coreOp.getDataSize();
    if (declared && static_cast<int64_t>(*declared) < *measured) {
      auto tile =
          mlir::cast<xilinx::AIE::TileOp>(coreOp.getTile().getDefiningOp());
      coreOp.emitError()
          << "core (" << tile.getCol() << ", " << tile.getRow()
          << ") needs space for " << *measured
          << " bytes of static data (constant arrays such as lookup tables and "
             "strings), but data_size reserves only "
          << *declared << ". Set data_size = " << *measured << " on the core";
      result = mlir::failure();
    }
  });
  return result;
}

// Reports a symbol placed for one memory bank whose linked address is in
// another. Nothing downstream re-checks the request, so an unsatisfied one
// corrupts results with no diagnostic.
//
// Requests come from the *input* objects, not the linked ELF: the chess linker
// merges `.bss.DM_bankB` into `.bss.DM_bankA`, so the linked section names
// describe a grouping rather than a request. Only a request on a definition is
// visible this way; a bank asserted by a cast inside a kernel body is not.
inline mlir::LogicalResult checkBankPlacement(
    mlir::ModuleOp module,
    llvm::function_ref<std::string(xilinx::AIE::CoreOp)> elfForCore,
    llvm::function_ref<std::string(xilinx::AIE::CoreOp)> objectForCore,
    llvm::function_ref<std::string(llvm::StringRef)> resolvePath) {
  mlir::LogicalResult result = mlir::success();
  module.walk([&](xilinx::AIE::CoreOp coreOp) {
    std::string elf = elfForCore(coreOp);
    if (elf.empty()) {
      return;
    }
    std::vector<std::string> objects;
    std::string coreObject = objectForCore(coreOp);
    if (!coreObject.empty())
      objects.push_back(std::move(coreObject));
    if (auto filesAttr = coreOp.getLinkFiles()) {
      for (auto f : filesAttr->getAsRange<mlir::StringAttr>()) {
        objects.push_back(resolvePath(f.getValue()));
      }
    } else if (auto file = coreOp.getLinkWith()) {
      objects.push_back(resolvePath(*file));
    }

    auto tile =
        mlir::cast<xilinx::AIE::TileOp>(coreOp.getTile().getDefiningOp());
    const auto &targetModel = xilinx::AIE::getTargetModel(coreOp);
    int numBanks = targetModel.getNumBanks(tile.getCol(), tile.getRow());
    if (numBanks <= 0) {
      return;
    }
    int64_t bankSize = targetModel.getLocalMemorySize() / numBanks;
    int64_t base =
        targetModel.getMemInternalBaseAddress({tile.getCol(), tile.getRow()});

    auto assertions = xilinx::aiecc::readBankAssertionsFromObjects(objects);
    for (const auto &v : xilinx::aiecc::checkBankPlacements(
             elf, assertions, base, bankSize, numBanks)) {
      std::string wanted;
      for (int b : v.assertion.banks) {
        wanted += (wanted.empty() ? "" : " or ");
        wanted += static_cast<char>('A' + b);
      }
      auto diag = coreOp.emitError()
                  << "core (" << tile.getCol() << ", " << tile.getRow()
                  << "): '" << v.assertion.symbol
                  << "' is placed for memory bank " << wanted << " ("
                  << v.assertion.origin << "), but the linker put it at 0x"
                  << llvm::utohexstr(v.address) << ", which is bank "
                  << static_cast<char>('A' + v.actualBank);
      if (v.crossesBank) {
        diag << ", and its " << v.size
             << "-byte extent crosses that bank's boundary";
      }
      diag << ". A parallel access that relies on this table being in bank "
           << wanted << " reads the wrong bank";
      result = mlir::failure();
    }
  });
  return result;
}

inline std::string upgradeIRFromPeano(llvm::StringRef ir);

// Inspect both the optimized core IR (including merge-mode kernels) and the
// embedded IR in separately compiled objects. Missing IR or unresolved table
// placement is an error, not a successful verification.
inline mlir::LogicalResult checkLutBankSeparation(
    mlir::ModuleOp module,
    llvm::function_ref<std::string(xilinx::AIE::CoreOp)> elfForCore,
    llvm::function_ref<std::string(xilinx::AIE::CoreOp)> irForCore,
    llvm::function_ref<std::string(llvm::StringRef)> resolvePath) {
  mlir::LogicalResult result = mlir::success();
  module.walk([&](xilinx::AIE::CoreOp coreOp) {
    std::string elf = elfForCore(coreOp);
    if (elf.empty()) {
      return;
    }
    auto tile =
        mlir::cast<xilinx::AIE::TileOp>(coreOp.getTile().getDefiningOp());
    const auto &targetModel = xilinx::AIE::getTargetModel(coreOp);
    int numBanks = targetModel.getNumBanks(tile.getCol(), tile.getRow());
    if (numBanks <= 0) {
      return;
    }
    int64_t bankSize = targetModel.getLocalMemorySize() / numBanks;
    llvm::StringMap<uint64_t> sizes;
    llvm::StringMap<int64_t> addrs = xilinx::aiecc::readDataSymbolAddresses(
        elf,
        targetModel.getMemInternalBaseAddress({tile.getCol(), tile.getRow()}),
        &sizes);
    llvm::StringMap<std::pair<int64_t, uint64_t>> bufferExtents;
    for (auto buffer : coreOp->getParentOfType<xilinx::AIE::DeviceOp>()
                           .getOps<xilinx::AIE::BufferOp>()) {
      if (buffer.getTile() == coreOp.getTile() && !buffer.getCoreData() &&
          buffer.getAddress() && buffer.name()) {
        bufferExtents.try_emplace(buffer.name().getValue(),
                                  *buffer.getAddress(),
                                  buffer.getAllocationSize());
      }
    }

    auto describe = [&](const xilinx::aiecc::LutOperand &op) {
      switch (op.kind) {
      case xilinx::aiecc::LutOperand::Kind::Symbol:
        return "'" + op.symbol + "'";
      case xilinx::aiecc::LutOperand::Kind::Param:
        return "parameter " + std::to_string(op.paramIndex);
      case xilinx::aiecc::LutOperand::Kind::Stack:
        return std::string("a stack local");
      case xilinx::aiecc::LutOperand::Kind::Unknown:
        return std::string("an unresolved pointer");
      }
      return std::string("<unknown>");
    };
    // Parameter bindings and stack-local offsets are not recoverable from
    // separately compiled objects. Do not claim to have checked those banks.
    //
    // Both arms below return a bank only when the symbol's *whole* extent fits
    // inside one bank. That is what lets `resolveBroadcastBase` classify an
    // in-bounds offset by its containing object: every byte of the object
    // shares this bank, so `bank(base + K) == bank(base)`. Weakening either
    // extent test silently unsounds that walk.
    auto bankOf = [&](const xilinx::aiecc::LutOperand &op,
                      bool resolveBuffers) -> int {
      if (op.kind != xilinx::aiecc::LutOperand::Kind::Symbol) {
        return -1;
      }
      // Linker-script buffer symbols have no ELF size. Only core IR can bind
      // them unambiguously; a native object's same-named local may be
      // unrelated.
      if (resolveBuffers) {
        auto buffer = bufferExtents.find(op.symbol);
        if (buffer != bufferExtents.end()) {
          auto [address, size] = buffer->second;
          if (address >= 0 && address < bankSize * numBanks && size > 0 &&
              size <= static_cast<uint64_t>(bankSize - address % bankSize)) {
            return static_cast<int>(address / bankSize);
          }
          return -1;
        }
      }
      auto it = addrs.find(op.symbol);
      if (it == addrs.end() || it->second < 0 ||
          it->second >= bankSize * numBanks)
        return -1;
      uint64_t size = sizes.lookup(op.symbol);
      if (size == 0 ||
          size > static_cast<uint64_t>(bankSize - it->second % bankSize))
        return -1;
      return static_cast<int>(it->second / bankSize);
    };

    auto checkPairs = [&](llvm::StringRef input,
                          const std::optional<std::vector<LutPair>> &pairs,
                          bool resolveBuffers) {
      if (!pairs) {
        coreOp.emitError()
            << "core (" << tile.getCol() << ", " << tile.getRow() << "): '"
            << input
            << "' carries no readable LLVM IR, so its aie::lut tables cannot "
               "be checked. Rebuild object-linked kernels with embedded LLVM "
               "IR, or use link_with_mode = \"merge\", or drop "
               "--check-lut-banks";
        result = mlir::failure();
        return;
      }
      for (const auto &pair : *pairs) {
        using Kind = xilinx::aiecc::LutOperand::Kind;
        bool onStack = pair.a.kind == Kind::Stack || pair.b.kind == Kind::Stack;
        int bankA = bankOf(pair.a, resolveBuffers);
        int bankB = bankOf(pair.b, resolveBuffers);
        if (!onStack && bankA >= 0 && bankB >= 0 && bankA != bankB) {
          continue;
        }
        auto diag = coreOp.emitError()
                    << "core (" << tile.getCol() << ", " << tile.getRow()
                    << "): the aie::lut tables in '" << pair.function << "' ("
                    << describe(pair.a) << " and " << describe(pair.b) << ") ";
        if (onStack) {
          diag << "are on the stack, so their bank separation cannot be "
                  "verified. Use static tables pinned to different banks";
        } else if (bankA < 0 || bankB < 0) {
          diag << "have placement that cannot be verified. Use static tables "
                  "pinned to different banks, or merge the kernel IR so table "
                  "bindings can be optimized into the core";
        } else {
          diag << "are both in memory bank " << static_cast<char>('A' + bankA)
               << ". The gather reads them at once, so they must be in "
                  "different banks";
        }
        result = mlir::failure();
      }
    };

    // Peano's opt wrote the core IR.
    std::string coreIR = irForCore(coreOp);
    std::optional<std::vector<LutPair>> corePairs;
    if (auto buffer = llvm::MemoryBuffer::getFile(coreIR)) {
      corePairs = xilinx::aiecc::readLutPairsFromIRText(
          upgradeIRFromPeano((*buffer)->getBuffer()));
    }
    checkPairs(coreIR, corePairs, true);
    if (auto files = coreOp.getLinkFiles()) {
      for (auto f : files->getAsRange<mlir::StringAttr>()) {
        std::string object = resolvePath(f.getValue());
        checkPairs(f.getValue(),
                   xilinx::aiecc::readLutPairsFromObject(object, elf), false);
      }
    } else if (auto file = coreOp.getLinkWith()) {
      checkPairs(*file,
                 xilinx::aiecc::readLutPairsFromObject(resolvePath(*file), elf),
                 false);
    }
  });
  return result;
}

// Clone `src` and replace each matched CoreOp with a stub that carries
// `elf_file = <path>` and an empty body (verifier requires empty body when
// elf_file is set).
inline mlir::OwningOpRef<mlir::ModuleOp>
patchCoreElfFiles(mlir::ModuleOp src,
                  const llvm::StringMap<std::string> &elfByKey) {
  mlir::OwningOpRef<mlir::ModuleOp> cloned = src.clone();
  cloned->walk([&](xilinx::AIE::CoreOp coreOp) {
    auto it = elfByKey.find(coreKey(coreOp));
    if (it == elfByKey.end()) {
      return;
    }
    mlir::OpBuilder b(coreOp);
    auto stub = xilinx::AIE::CoreOp::create(b, coreOp.getLoc(),
                                            b.getIndexType(), coreOp.getTile());
    for (auto attr : coreOp->getAttrs()) {
      stub->setAttr(attr.getName(), attr.getValue());
    }
    stub.setElfFileAttr(b.getStringAttr(it->second));
    mlir::Block *body = b.createBlock(&stub.getBody());
    b.setInsertionPointToEnd(body);
    xilinx::AIE::EndOp::create(b, coreOp.getLoc());
    coreOp.erase();
  });
  return cloned;
}

//===----------------------------------------------------------------------===//
// LLVM-IR text post-processing
//===----------------------------------------------------------------------===//

// Rewrite the operands of every alias scope domain in textual IR. Domains are
// found through the scopes that `!alias.scope`/`!noalias` lists and
// noalias.scope.decl calls name: a loop ID has the same shape as a scope.
inline void rewriteAliasScopeDomains(
    std::string &ir,
    llvm::function_ref<void(std::vector<std::string> &)> rewrite) {
  struct Node {
    size_t begin, end, body;
    std::vector<std::string> ops;
  };
  llvm::StringMap<Node> nodes;
  for (size_t begin = 0; begin < ir.size();) {
    size_t end = ir.find('\n', begin);
    if (end == std::string::npos) {
      end = ir.size();
    }
    llvm::StringRef line = llvm::StringRef(ir).slice(begin, end).rtrim();
    size_t eq = line.find(" = ");
    llvm::StringRef rest = eq == llvm::StringRef::npos
                               ? llvm::StringRef()
                               : line.drop_front(eq + 3);
    rest.consume_front("distinct ");
    if (line.starts_with("!") && rest.starts_with("!{") &&
        rest.ends_with("}")) {
      Node node{
          begin, begin + line.size(), begin + (line.size() - rest.size()), {}};
      llvm::StringRef body = rest.drop_front(2).drop_back();
      size_t start = 0;
      int depth = 0;
      bool quoted = false;
      for (size_t i = 0; i <= body.size(); ++i) {
        char c = i < body.size() ? body[i] : ',';
        if (c == '"') {
          quoted = !quoted;
        } else if (!quoted && c == '{') {
          ++depth;
        } else if (!quoted && c == '}') {
          --depth;
        } else if (!quoted && depth == 0 && c == ',') {
          llvm::StringRef op = body.slice(start, i).trim();
          if (!op.empty()) {
            node.ops.push_back(op.str());
          }
          start = i + 1;
        }
      }
      nodes[line.take_front(eq)] = std::move(node);
    }
    begin = end + 1;
  }
  auto idAt = [&](size_t p) {
    size_t e = p + 1;
    while (e < ir.size() && std::isdigit(static_cast<unsigned char>(ir[e]))) {
      ++e;
    }
    return llvm::StringRef(ir).slice(p, e);
  };
  llvm::StringSet<> domains;
  for (llvm::StringRef use :
       {"!alias.scope !", "!noalias !",
        "@llvm.experimental.noalias.scope.decl(metadata !"}) {
    for (size_t p = 0; (p = ir.find(use.str(), p)) != std::string::npos;) {
      p += use.size() - 1;
      auto list = nodes.find(idAt(p));
      if (list == nodes.end()) {
        continue;
      }
      for (const std::string &scopeId : list->second.ops) {
        auto scope = nodes.find(scopeId);
        if (scope != nodes.end() && scope->second.ops.size() >= 2 &&
            nodes.count(scope->second.ops[1])) {
          domains.insert(scope->second.ops[1]);
        }
      }
    }
  }
  std::vector<Node *> edits;
  for (const auto &domain : domains) {
    edits.push_back(&nodes[domain.getKey()]);
  }
  llvm::sort(edits, [](Node *a, Node *b) { return a->begin > b->begin; });
  for (Node *node : edits) {
    rewrite(node->ops);
    ir.replace(node->body, node->end - node->body,
               "!{" + llvm::join(node->ops, ", ") + "}");
  }
}

// The reverse of downgradeIRForPeano, for Peano's text that aiecc's LLVM parses
// back: aiecc's LLVM requires an alias scope domain's disjoint flag and does
// not upgrade text. Bitcode is returned unchanged.
inline std::string upgradeIRFromPeano(llvm::StringRef ir) {
  std::string result = ir.str();
  if (llvm::isBitcode(ir.bytes_begin(), ir.bytes_end())) {
    return result;
  }
  rewriteAliasScopeDomains(result, [](std::vector<std::string> &ops) {
    if (ops.size() < 2 || !llvm::StringRef(ops[1]).starts_with("i1 ")) {
      ops.insert(ops.begin() + std::min<size_t>(1, ops.size()), "i1 false");
    }
  });
  return result;
}

// LLVM 23 prints a special float literal with its sign and kind: '+inf',
// '-qnan', '+snan(0x1)', '+nan(0x123)' (a quiet NaN with that payload).
// Peano's opt reads none of these, only hex: a float or a double as the
// double's bits, a half as 0xH and a bfloat as 0xR, each followed by its own
// bits. The literal's type is the last float type keyword before it on its
// line, as in 'store float +inf', 'fcmp oeq float %x, +inf',
// '<2 x float> <float +inf, float -qnan>' and 'phi float [ -inf, %bb ]'; a
// literal with none is left as it is. Strings, comments and names ('%half',
// '%-qnan', '@"float +inf"') are copied as they are.
inline std::string rewriteSpecialFloatLiterals(llvm::StringRef ir) {
  auto isWordChar = [](char c) {
    return std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '.';
  };
  auto isNameChar = [&](char c) {
    return isWordChar(c) || c == '-' || c == '$';
  };
  // The literal at the start of `text` (its sign included), its length, and
  // the string LLVM's lexer hands APFloat::convertFromString for it.
  auto lexLiteral = [&](llvm::StringRef text)
      -> std::optional<std::pair<size_t, std::string>> {
    llvm::StringRef sign = text.take_front(1);
    llvm::StringRef rest = text.drop_front();
    size_t len = 0;
    while (len < rest.size() && isWordChar(rest[len]))
      ++len;
    llvm::StringRef label = rest.take_front(len);
    if (label == "inf")
      return std::make_pair(1 + len, (sign + label).str());
    if (label == "qnan")
      return std::make_pair(1 + len, (sign == "-" ? "-nan(0)" : "nan(0)"));
    if ((label == "nan" || label == "snan") &&
        rest.drop_front(len).starts_with("(0x")) {
      size_t close = rest.find(')', len);
      if (close == llvm::StringRef::npos)
        return std::nullopt;
      std::string lit = rest.take_front(close + 1).str();
      return std::make_pair(2 + close, sign == "-" ? "-" + lit : lit);
    }
    return std::nullopt;
  };
  // `lit` of `type` in the hex LLVM printed every literal in before: a float
  // widened to a double (a signaling NaN kept signaling), a half or bfloat as
  // its own bits. "" if `type` is not a float type.
  auto toHex = [](llvm::StringRef lit, llvm::StringRef type) -> std::string {
    const llvm::fltSemantics *sem =
        llvm::StringSwitch<const llvm::fltSemantics *>(type)
            .Case("half", &llvm::APFloat::IEEEhalf())
            .Case("bfloat", &llvm::APFloat::BFloat())
            .Case("float", &llvm::APFloat::IEEEsingle())
            .Case("double", &llvm::APFloat::IEEEdouble())
            .Default(nullptr);
    if (!sem)
      return "";
    llvm::APFloat value(*sem);
    if (!value.convertFromString(lit, llvm::APFloat::rmNearestTiesToEven))
      return "";
    if (type == "half" || type == "bfloat")
      return (type == "half" ? "0xH" : "0xR") +
             llvm::utohexstr(value.bitcastToAPInt().getZExtValue(),
                             /*LowerCase=*/false, /*Width=*/4);
    if (type == "float") {
      bool snan = value.isSignaling();
      bool losesInfo;
      value.convert(llvm::APFloat::IEEEdouble(),
                    llvm::APFloat::rmNearestTiesToEven, &losesInfo);
      if (snan) {
        llvm::APInt payload = value.bitcastToAPInt();
        value = llvm::APFloat::getSNaN(llvm::APFloat::IEEEdouble(),
                                       value.isNegative(), &payload);
      }
    }
    return "0x" + llvm::utohexstr(value.bitcastToAPInt().getZExtValue(),
                                  /*LowerCase=*/false, /*Width=*/16);
  };
  std::string out;
  out.reserve(ir.size());
  llvm::StringRef type;
  for (size_t i = 0; i < ir.size();) {
    char c = ir[i];
    size_t end = i + 1;
    if (c == '"') {
      // A string (LLVM escapes a quote in one as \22).
      end = ir.find('"', end);
      end = end == llvm::StringRef::npos ? ir.size() : end + 1;
    } else if (c == ';') {
      end = ir.find('\n', end);
      end = end == llvm::StringRef::npos ? ir.size() : end;
    } else if (c == '%' || c == '@' || c == '!' || c == '#' || c == '$') {
      if (end < ir.size() && ir[end] == '"') {
        end = ir.find('"', end + 1);
        end = end == llvm::StringRef::npos ? ir.size() : end + 1;
      } else {
        while (end < ir.size() && isNameChar(ir[end]))
          ++end;
      }
    } else if (isWordChar(c)) {
      while (end < ir.size() && isWordChar(ir[end]))
        ++end;
      llvm::StringRef word = ir.slice(i, end);
      if (word == "half" || word == "bfloat" || word == "float" ||
          word == "double")
        type = word;
    } else if (c == '\n') {
      type = "";
    } else if (c == '+' || c == '-') {
      if (auto lexed = lexLiteral(ir.substr(i))) {
        std::string hex = toHex(lexed->second, type);
        if (!hex.empty()) {
          out += hex;
          i += lexed->first;
          continue;
        }
      }
    }
    out += ir.slice(i, end);
    i = end;
  }
  return out;
}

// Strip newer-LLVM features Peano's older opt/llc can't parse. aiecc's LLVM is
// 24; Peano's is 21, so the text handed between them needs the gap patched.
inline std::string downgradeIRForPeano(llvm::StringRef ir,
                                       bool stripAlign = true) {
  std::string result = rewriteSpecialFloatLiterals(ir);
  auto erasePattern = [&](llvm::StringRef pat, auto trail) {
    for (size_t p = 0; (p = result.find(pat.str(), p)) != std::string::npos;) {
      size_t end = p + pat.size();
      while (end < result.size() && trail(result[end])) {
        ++end;
      }
      result.erase(p, end - p);
    }
  };
  // Newer LLVM prints special floats as 'inf'/'-inf'/'nan'; Peano's opt only
  // accepts the hex form. Anchor the rewrite on the preceding type keyword to
  // pick the correct hex width, and require a non-identifier char before it so
  // 'float' does not match inside 'bfloat'.
  auto isIdentChar = [](char c) {
    return std::isalnum(static_cast<unsigned char>(c)) || c == '_';
  };
  auto replaceTypedLiteral = [&](llvm::StringRef from, llvm::StringRef to) {
    for (size_t p = 0; (p = result.find(from.str(), p)) != std::string::npos;) {
      if (p == 0 || !isIdentChar(result[p - 1])) {
        result.replace(p, from.size(), to.str());
        p += to.size();
      } else {
        p += from.size();
      }
    }
  };
  erasePattern("nocreateundeforpoison",
               [](char c) { return c == ' ' || c == '\t'; });
  // Upgrading older bitcode adds a target_mem location Peano cannot parse.
  // Its usual "none" suffix can be dropped; other target-specific effects
  // need the whole memory attribute removed to avoid understating accesses.
  erasePattern(", target_mem: none", [](char) { return false; });
  for (size_t p = 0; (p = result.find("memory(", p)) != std::string::npos;) {
    size_t end = result.find(')', p);
    if (end == std::string::npos) {
      break;
    }
    if (llvm::StringRef(result).slice(p, end).contains("target_mem:")) {
      result.erase(p, end + 1 - p);
    } else {
      p = end + 1;
    }
  }
  // LLVM 23 dropped the size operand of `llvm.lifetime.start`/`.end`; Peano
  // still declares it `immarg`, so the size-less form fails its verifier
  // ("immarg operand has non-immediate parameter"). Put it back -- `-1` is
  // "whole object", what LLVM's own auto-upgrade uses. Matching the marker name
  // covers every address space; already-sized calls are skipped, so this is
  // idempotent.
  for (llvm::StringRef marker :
       {"@llvm.lifetime.start.", "@llvm.lifetime.end."}) {
    for (size_t p = 0;
         (p = result.find(marker.str(), p)) != std::string::npos;) {
      size_t paren = result.find('(', p);
      size_t eol = result.find('\n', p);
      if (paren == std::string::npos ||
          (eol != std::string::npos && paren > eol)) {
        p += marker.size();
        continue;
      }
      // The size-less form is the one whose first operand is the pointer.
      size_t arg = paren + 1;
      if (arg + 3 > result.size() || result.compare(arg, 3, "ptr") != 0 ||
          (arg + 3 < result.size() && isIdentChar(result[arg + 3]))) {
        p = arg;
        continue;
      }
      size_t bol = result.rfind('\n', p);
      bol = (bol == std::string::npos) ? 0 : bol + 1;
      bool isDeclaration = llvm::StringRef(result)
                               .substr(bol, p - bol)
                               .ltrim()
                               .starts_with("declare");
      std::string sizeArg = isDeclaration ? "i64 immarg, " : "i64 -1, ";
      result.insert(arg, sizeArg);
      p = arg + sizeArg.size();
    }
  }
  // LLVM 24 gives each alias scope domain a disjoint flag as its second
  // operand, which Peano rejects. Drop it: `false` is the old meaning, and
  // reading a disjoint domain as non-disjoint only loses noalias facts.
  rewriteAliasScopeDomains(result, [](std::vector<std::string> &ops) {
    if (ops.size() >= 2 && llvm::StringRef(ops[1]).starts_with("i1 ")) {
      ops.erase(ops.begin() + 1);
    }
  });
  replaceTypedLiteral("half -inf", "half 0xHFC00");
  replaceTypedLiteral("half inf", "half 0xH7C00");
  replaceTypedLiteral("half nan", "half 0xH7E00");
  replaceTypedLiteral("bfloat -inf", "bfloat 0xRFF80");
  replaceTypedLiteral("bfloat inf", "bfloat 0xR7F80");
  replaceTypedLiteral("bfloat nan", "bfloat 0xR7FC0");
  replaceTypedLiteral("float -inf", "float 0xFFF0000000000000");
  replaceTypedLiteral("float inf", "float 0x7FF0000000000000");
  replaceTypedLiteral("float nan", "float 0x7FF8000000000000");
  replaceTypedLiteral("double -inf", "double 0xFFF0000000000000");
  replaceTypedLiteral("double inf", "double 0x7FF0000000000000");
  replaceTypedLiteral("double nan", "double 0x7FF8000000000000");
  // LLVM 23 omits the type prefix for inf/NaN constants that appear as phi
  // operands (e.g. `phi float [ -inf, %entry ]`); Peano's older LLVM needs the
  // double-widened hex form. replaceTypedLiteral() cannot be reused: it rejects
  // a match whose preceding char is an identifier char, which would skip a
  // ", -inf" whose prior operand ends in one (e.g. "%x, -inf"). Instead match
  // on token boundaries around the bare literal itself.
  {
    auto rewriteBareLiteral = [&](llvm::StringRef from, llvm::StringRef to) {
      size_t pos = 0;
      while ((pos = result.find(from.data(), pos, from.size())) !=
             std::string::npos) {
        bool okBefore =
            pos == 0 ||
            !isIdentChar(static_cast<unsigned char>(result[pos - 1]));
        size_t after = pos + from.size();
        bool okAfter = after >= result.size() ||
                       !isIdentChar(static_cast<unsigned char>(result[after]));
        if (okBefore && okAfter) {
          result.replace(pos, from.size(), to.data(), to.size());
          pos += to.size();
        } else {
          pos += from.size();
        }
      }
    };
    rewriteBareLiteral("-inf", "0xFFF0000000000000");
    rewriteBareLiteral("inf", "0x7FF0000000000000");
    rewriteBareLiteral("nan", "0x7FF8000000000000");
  }
  // Strip ', align <N>' attributes. Retaining them causes Peano's capped-O1 opt
  // to skip vectorizing the matmul K-loop, scalarizing it into ~10x more
  // program memory and overflowing AIE core memory. Do not remove without
  // confirming the i8 matmul still fits program memory.
  //
  // Pre-link only. The merged module keeps its `align`: the kernel arrives
  // already annotated by its own clang, and re-stripping demotes an
  // over-aligned alloca to the type's ABI alignment (an `aie::linear_approx`
  // LUT falls from 64 to 4) and drops the load/store alignment the kernel was
  // compiled against, which miscompiles the core.
  if (stripAlign) {
    const std::string alignPat = ", align ";
    size_t pos = 0;
    while ((pos = result.find(alignPat, pos)) != std::string::npos) {
      size_t end = pos + alignPat.size();
      while (end < result.size() && result[end] >= '0' && result[end] <= '9') {
        ++end;
      }
      if (end > pos + alignPat.size()) {
        result.erase(pos, end - pos);
      } else {
        pos = end;
      }
    }
  }
  // Rewrite 'f0x<8hex>' typed float literals (an LLVM 23 printing form) to the
  // double-widened '0x<16hex>' form Peano's older LLVM only accepts. Match only
  // at token boundaries: no identifier/sigil char before 'f' (avoids matching
  // value names like %f0xDEAD), and exactly 8 hex digits with a non-hex-digit
  // boundary after (avoids partial matches against longer hex strings).
  {
    const std::string f0xPfx = "f0x";
    size_t pos = 0;
    while ((pos = result.find(f0xPfx, pos)) != std::string::npos) {
      // Require a non-identifier, non-sigil character before 'f' to avoid
      // matching inside LLVM IR value names like '%f0xDEAD' or '@f0xBEEF'.
      if (pos > 0 && (isIdentChar(result[pos - 1]) || result[pos - 1] == '%' ||
                      result[pos - 1] == '@')) {
        pos += f0xPfx.size();
        continue;
      }
      size_t hexStart = pos + f0xPfx.size();
      size_t hexEnd = hexStart;
      while (hexEnd < result.size() && hexEnd < hexStart + 8 &&
             std::isxdigit(static_cast<unsigned char>(result[hexEnd]))) {
        ++hexEnd;
      }
      // Require exactly 8 hex digits followed by a non-hex-digit boundary.
      bool trailingOk =
          hexEnd >= result.size() ||
          !std::isxdigit(static_cast<unsigned char>(result[hexEnd]));
      if (hexEnd - hexStart == 8 && trailingOk) {
        // Decode the 32-bit float bit pattern and re-encode as a double so
        // that Peano's older opt can parse the resulting hex literal.
        uint32_t fbits = static_cast<uint32_t>(
            std::stoul(result.substr(hexStart, 8), nullptr, 16));
        float fval;
        std::memcpy(&fval, &fbits, sizeof(fval));
        double dval = static_cast<double>(fval);
        uint64_t dbits;
        std::memcpy(&dbits, &dval, sizeof(dval));
        // Format as "0x" followed by 16 uppercase hex digits.
        std::string replacement = "0x";
        for (int shift = 60; shift >= 0; shift -= 4) {
          replacement += "0123456789ABCDEF"[(dbits >> shift) & 0xFu];
        }
        result.replace(pos, hexEnd - pos, replacement);
        pos += replacement.size();
      } else {
        pos = hexEnd;
      }
    }
  }
  // LLVM 24 prints a 'float'/'half' constant as a short decimal whenever that
  // decimal round-trips in the *narrow* type; older LLVM required it to round
  // trip as a double and printed hex otherwise. Peano's parser still demands
  // exact representability, so it rejects what LLVM 24 prints ("floating point
  // constant invalid for type") in both the typed position ('float
  // 1.100000e-01') and the bare operand one ('fmul float %x, 1.100000e-01').
  //
  // llvm/llvm-project@41c214f0b115 ("[AsmWriter] Change the output syntax of
  // floating-point literals", #190649) moved that round-trip check onto the
  // value's own semantics and retired the legacy '0x<16hex>' spelling for
  // 'f0x', which the pass below this one rewrites.
  //
  // A bare operand takes its type from the instruction, so tokenize and track
  // the last type keyword seen on the line. That also keeps a mixed-type line
  // ('call void @f(float 1.1, double 2.2)') from being rewritten under the
  // wrong semantics. 'bfloat' and 'double' set the type but are left alone:
  // double decimals always round-trip, and bfloat is handled below.
  {
    enum class FPTy { None, Float, Half };
    std::string out;
    out.reserve(result.size());
    FPTy lineTy = FPTy::None;
    size_t i = 0;
    auto isNameChar = [](char c) {
      return std::isalnum(static_cast<unsigned char>(c)) || c == '_' ||
             c == '.' || c == '$' || c == '-';
    };
    while (i < result.size()) {
      char c = result[i];
      if (c == '\n') {
        lineTy = FPTy::None;
        out += c;
        ++i;
        continue;
      }
      // Copy quoted strings verbatim: they can hold anything that looks like a
      // literal (a version string, an escaped byte array). A quote inside one
      // is printed as `\22`, never `\"`, so the next bare quote terminates it.
      if (c == '"') {
        size_t end = result.find('"', i + 1);
        end = (end == std::string::npos) ? result.size() : end + 1;
        out.append(result, i, end - i);
        i = end;
        continue;
      }
      // Names (%v, @g, !12) and keywords are consumed whole, so a digit inside
      // one is never mistaken for a constant, and 'bfloat' never matches as
      // 'float'.
      if (c == '%' || c == '@' || c == '!' || c == '#' ||
          std::isalpha(static_cast<unsigned char>(c)) || c == '_') {
        size_t end = i + 1;
        while (end < result.size() && isNameChar(result[end])) {
          ++end;
        }
        llvm::StringRef word(result.data() + i, end - i);
        if (word == "float") {
          lineTy = FPTy::Float;
        } else if (word == "half") {
          lineTy = FPTy::Half;
        } else if (word == "bfloat" || word == "double") {
          lineTy = FPTy::None;
        }
        out.append(result, i, end - i);
        i = end;
        continue;
      }
      bool isNumStart =
          std::isdigit(static_cast<unsigned char>(c)) ||
          ((c == '-' || c == '+') && i + 1 < result.size() &&
           std::isdigit(static_cast<unsigned char>(result[i + 1])));
      if (!isNumStart) {
        out += c;
        ++i;
        continue;
      }
      size_t end = i + 1;
      while (end < result.size() &&
             (std::isalnum(static_cast<unsigned char>(result[end])) ||
              result[end] == '.' ||
              ((result[end] == '+' || result[end] == '-') &&
               (result[end - 1] == 'e' || result[end - 1] == 'E')))) {
        ++end;
      }
      llvm::StringRef num(result.data() + i, end - i);
      // Only decimals are at risk; the hex forms already say exactly what they
      // mean, and an integer is not a float constant.
      bool isDecimal =
          num.contains('.') || num.contains('e') || num.contains('E');
      if (lineTy == FPTy::None || !isDecimal || num.starts_with("0x")) {
        out.append(num.data(), num.size());
        i = end;
        continue;
      }
      const llvm::fltSemantics &sem = lineTy == FPTy::Half
                                          ? llvm::APFloat::IEEEhalf()
                                          : llvm::APFloat::IEEEsingle();
      llvm::APFloat val(llvm::APFloat::IEEEdouble());
      auto parsed =
          val.convertFromString(num, llvm::APFloat::rmNearestTiesToEven);
      if (!parsed) {
        llvm::consumeError(parsed.takeError());
        out.append(num.data(), num.size());
        i = end;
        continue;
      }
      bool lost = false;
      llvm::APFloat narrow = val;
      narrow.convert(sem, llvm::APFloat::rmNearestTiesToEven, &lost);
      if (!lost) {
        // Exactly representable, so Peano accepts the decimal as printed.
        out.append(num.data(), num.size());
        i = end;
        continue;
      }
      // 'half' takes its own 16-bit hex form; 'float' is spelled as the double
      // it widens to.
      uint64_t bits;
      int digits;
      if (lineTy == FPTy::Half) {
        out += "0xH";
        bits = narrow.bitcastToAPInt().getZExtValue();
        digits = 4;
      } else {
        bool ignored = false;
        llvm::APFloat wide = narrow;
        wide.convert(llvm::APFloat::IEEEdouble(),
                     llvm::APFloat::rmNearestTiesToEven, &ignored);
        out += "0x";
        bits = wide.bitcastToAPInt().getZExtValue();
        digits = 16;
      }
      for (int shift = (digits - 1) * 4; shift >= 0; shift -= 4) {
        out += "0123456789ABCDEF"[(bits >> shift) & 0xFu];
      }
      i = end;
    }
    result = std::move(out);
  }
  // Rewrite decimal bfloat16 literals ('bfloat N.NNe+NN', an LLVM 23 printing
  // form) to the bit-exact '0xR<4hex>' form Peano's older LLVM only accepts.
  // The float32->bfloat16 conversion uses round-to-nearest-even so the encoded
  // bits match the original constant exactly.
  {
    // Match "bfloat" followed by a decimal number (not already 0x-prefixed).
    const std::string bfPfx = "bfloat ";
    size_t pos = 0;
    while ((pos = result.find(bfPfx, pos)) != std::string::npos) {
      size_t numStart = pos + bfPfx.size();
      // Skip if this is already a hex constant (0x / 0xR / 0xH …).
      if (numStart + 1 < result.size() && result[numStart] == '0' &&
          result[numStart + 1] == 'x') {
        pos = numStart;
        continue;
      }
      // Collect an optional leading '-' and then digits/dot/exponent chars.
      size_t numEnd = numStart;
      if (numEnd < result.size() && result[numEnd] == '-') {
        ++numEnd;
      }
      // Must start with a digit.
      if (numEnd >= result.size() ||
          !std::isdigit(static_cast<unsigned char>(result[numEnd]))) {
        pos = numStart;
        continue;
      }
      while (numEnd < result.size() &&
             (std::isdigit(static_cast<unsigned char>(result[numEnd])) ||
              result[numEnd] == '.' || result[numEnd] == 'e' ||
              result[numEnd] == 'E' || result[numEnd] == '+' ||
              result[numEnd] == '-')) {
        ++numEnd;
      }
      std::string numStr = result.substr(numStart, numEnd - numStart);
      // Parse as float32 and convert to bfloat16 via round-to-nearest-even.
      // bfloat16 shares the float32 exponent; its 16 bits are the top 16 bits
      // of float32 (after RNE rounding).
      char *endp = nullptr;
      float fval = std::strtof(numStr.c_str(), &endp);
      // Require that strtof consumed the *entire* numStr; if it stopped early
      // (e.g. on an unexpected character) we must not rewrite the token using
      // a partially-parsed value.
      if (!endp || endp != numStr.c_str() + numStr.size()) {
        pos = numEnd;
        continue;
      }
      uint32_t f32bits;
      std::memcpy(&f32bits, &fval, sizeof(f32bits));
      // Round-to-nearest-even: add 0x7FFF + the LSB of the bfloat16 position.
      uint32_t lsb = (f32bits >> 16) & 1u;
      uint16_t bf16bits =
          static_cast<uint16_t>((f32bits + 0x7FFFu + lsb) >> 16);
      // Format as "bfloat 0xR" followed by 4 uppercase hex digits.
      std::string replacement = "bfloat 0xR";
      for (int shift = 12; shift >= 0; shift -= 4) {
        replacement += "0123456789ABCDEF"[(bf16bits >> shift) & 0xFu];
      }
      result.replace(pos, numEnd - pos, replacement);
      pos += replacement.size();
    }
  }
  // Second pass: bfloat constants without an explicit type prefix (e.g.
  // 'fmul bfloat %x, 1.445310e+00'), where LLVM 23 omits the type keyword
  // before the constant operand. Scan line-by-line; on any line whose
  // instruction type is 'bfloat', convert every bare decimal float operand.
  {
    auto convertDecimalBf = [&](uint32_t f32bits) -> std::string {
      uint32_t lsb = (f32bits >> 16) & 1u;
      uint16_t bf16bits =
          static_cast<uint16_t>((f32bits + 0x7FFFu + lsb) >> 16);
      std::string r = "0xR";
      for (int sh = 12; sh >= 0; sh -= 4) {
        r += "0123456789ABCDEF"[(bf16bits >> sh) & 0xFu];
      }
      return r;
    };
    // We need to process line-by-line, so work on a copy split into lines.
    std::string out;
    out.reserve(result.size());
    size_t lineStart = 0;
    while (lineStart <= result.size()) {
      size_t lineEnd = result.find('\n', lineStart);
      bool hasNewline = (lineEnd != std::string::npos);
      if (!hasNewline) {
        lineEnd = result.size();
      }
      std::string line = result.substr(lineStart, lineEnd - lineStart);
      // Only process lines where 'bfloat' appears as a type (i.e., the word
      // 'bfloat' is in the instruction line, not as part of an identifier).
      // Simple heuristic: look for " bfloat " or " bfloat," or "= bfloat ".
      bool hasBfloatType = line.find(" bfloat ") != std::string::npos ||
                           line.find(" bfloat,") != std::string::npos ||
                           line.find("= bfloat\n") != std::string::npos;
      if (hasBfloatType) {
        // Scan for bare decimal float literals: must be preceded by ", " (or
        // "( ") and start with an optional '-' then a digit.
        std::string newLine;
        newLine.reserve(line.size());
        size_t lp = 0;
        while (lp < line.size()) {
          // Look for ", " or "( " before a potential decimal.
          size_t sep = line.find(", ", lp);
          size_t paren = line.find("( ", lp);
          size_t next =
              (sep < paren ? sep : paren); // take whichever comes first
          if (next == std::string::npos) {
            newLine += line.substr(lp);
            break;
          }
          size_t afterSep = next + 2; // skip ", " or "( "
          newLine += line.substr(lp, afterSep - lp);
          lp = afterSep;
          // Try to parse a decimal float starting here.
          size_t numStart = lp;
          size_t numEnd = numStart;
          if (numEnd < line.size() && line[numEnd] == '-') {
            ++numEnd;
          }
          if (numEnd >= line.size() ||
              !std::isdigit(static_cast<unsigned char>(line[numEnd]))) {
            continue; // not a decimal, keep scanning
          }
          while (numEnd < line.size() &&
                 (std::isdigit(static_cast<unsigned char>(line[numEnd])) ||
                  line[numEnd] == '.' || line[numEnd] == 'e' ||
                  line[numEnd] == 'E' || line[numEnd] == '+' ||
                  line[numEnd] == '-')) {
            ++numEnd;
          }
          std::string numStr = line.substr(numStart, numEnd - numStart);
          // Skip if it already looks like an integer (no '.', 'e', or 'E').
          bool isFloat = numStr.find('.') != std::string::npos ||
                         numStr.find('e') != std::string::npos ||
                         numStr.find('E') != std::string::npos;
          if (!isFloat) {
            newLine += numStr;
            lp = numEnd;
            continue;
          }
          char *ep = nullptr;
          float fv = std::strtof(numStr.c_str(), &ep);
          if (!ep || ep != numStr.c_str() + numStr.size()) {
            newLine += numStr;
            lp = numEnd;
            continue;
          }
          uint32_t f32bits;
          std::memcpy(&f32bits, &fv, sizeof(f32bits));
          newLine += convertDecimalBf(f32bits);
          lp = numEnd;
        }
        line = std::move(newLine);
      }
      out += line;
      if (hasNewline) {
        out += '\n';
      }
      lineStart = lineEnd + (hasNewline ? 1 : result.size() + 1);
    }
    result = std::move(out);
  }
  return result;
}

// Downgrade LLVM IR for the Chess toolchain, whose LLVM is older and rejects
// modern memory/capture attributes.
inline std::string downgradeIRForChess(llvm::StringRef ir) {
  std::string result = ir.str();
  auto replaceAll = [&](llvm::StringRef from, llvm::StringRef to) {
    for (size_t p = 0; (p = result.find(from.str(), p)) != std::string::npos;) {
      result.replace(p, from.size(), to.str());
      p += to.size();
    }
  };
  replaceAll("memory(none)", "readnone");
  replaceAll("memory(read)", "readonly");
  replaceAll("memory(write)", "writeonly");
  replaceAll("memory(argmem: readwrite)", "argmemonly");
  replaceAll("memory(argmem: read)", "argmemonly readonly");
  replaceAll("memory(argmem: write)", "argmemonly writeonly");
  replaceAll("memory(inaccessiblemem: readwrite)", "inaccessiblememonly");
  replaceAll("memory(inaccessiblemem: read)", "inaccessiblememonly readonly");
  replaceAll("memory(inaccessiblemem: write)", "inaccessiblememonly writeonly");
  replaceAll("memory(argmem: readwrite, inaccessiblemem: readwrite)",
             "inaccessiblemem_or_argmemonly");
  replaceAll("memory(argmem: read, inaccessiblemem: read)",
             "inaccessiblemem_or_argmemonly readonly");
  replaceAll("memory(argmem: write, inaccessiblemem: write)",
             "inaccessiblemem_or_argmemonly writeonly");
  replaceAll("captures(none)", "nocapture");
  replaceAll("getelementptr inbounds nuw", "getelementptr inbounds");
  // Drop `nocreateundeforpoison` along with its trailing whitespace.
  for (size_t p = 0;
       (p = result.find("nocreateundeforpoison", p)) != std::string::npos;) {
    size_t end = p + llvm::StringRef("nocreateundeforpoison").size();
    while (end < result.size() && (result[end] == ' ' || result[end] == '\t')) {
      ++end;
    }
    result.erase(p, end - p);
  }
  return result;
}

inline constexpr llvm::StringLiteral canonicalGlobalPrefix = "__aiecc_canon_";

// A core's module with the names that only identify the core made positional.
struct CanonicalCoreIR {
  std::string text;
  // `names[i]` is the symbol the text calls `canonicalGlobalPrefix + i`.
  std::vector<std::string> names;
};

// Rename the external globals of a core's module (its own function, the
// buffers, locks and parameters it reads) to positional names, and drop the
// external variable declarations it never uses, so cores that run one program
// over different buffers print alike. Declared functions keep their names:
// opt and llc recognize library calls by name. Returns nullopt for a module
// that could name a symbol outside a global reference (assembly, comdats,
// aliases, ifuncs), which is compiled as it is.
inline std::optional<CanonicalCoreIR> canonicalizeCoreIR(llvm::StringRef ir) {
  llvm::LLVMContext context;
  llvm::SMDiagnostic error;
  std::string upgraded = upgradeIRFromPeano(ir);
  std::unique_ptr<llvm::Module> module =
      llvm::parseIR(llvm::MemoryBufferRef(upgraded, "core"), error, context);
  if (!module || !module->getModuleInlineAsm().empty() ||
      !module->getComdatSymbolTable().empty() || !module->alias_empty() ||
      !module->ifunc_empty())
    return std::nullopt;
  for (llvm::GlobalValue &value : module->global_values())
    if (value.getName().starts_with(canonicalGlobalPrefix))
      return std::nullopt;
  for (llvm::Function &function : *module)
    for (llvm::Instruction &inst : llvm::instructions(function))
      if (auto *call = llvm::dyn_cast<llvm::CallBase>(&inst);
          call && call->isInlineAsm())
        return std::nullopt;

  for (llvm::GlobalVariable &variable :
       llvm::make_early_inc_range(module->globals()))
    if (variable.isDeclaration() && variable.use_empty())
      variable.eraseFromParent();

  CanonicalCoreIR canonical;
  auto rename = [&](llvm::GlobalValue &value) {
    if (!value.hasName() || value.hasLocalLinkage() ||
        value.getName().starts_with("llvm."))
      return;
    canonical.names.push_back(value.getName().str());
    value.setName(canonicalGlobalPrefix +
                  llvm::Twine(canonical.names.size() - 1));
  };
  for (llvm::GlobalVariable &variable : module->globals())
    rename(variable);
  for (llvm::Function &function : *module)
    if (!function.isDeclaration())
      rename(function);

  // Printed by aiecc's LLVM, read by Peano's older opt: downgrade the reprint
  // as the in-process link does.
  std::string text;
  llvm::raw_string_ostream os(text);
  module->print(os, nullptr);
  canonical.text = downgradeIRForPeano(text, /*stripAlign=*/false);
  return canonical;
}

//===----------------------------------------------------------------------===//
// Pass-pipeline factories
//
// Each `getXyzPipeline` returns a fully-configured `PassManager` ready to be
// `run()` on the appropriate input. Returns nullptr on construction failure
// (e.g. `parsePassPipeline` rejected an option string).
//===----------------------------------------------------------------------===//

// Tile placement (`aie-place-tiles`), at module scope: it places every
// `aie.device` in order so a later one sees earlier ones' placements.
inline std::unique_ptr<mlir::PassManager> getPlacementPipeline(
    mlir::MLIRContext *ctx, int coresPerCol, xilinx::AIE::PlacerType placerType,
    int saSeed, double saEffort, int64_t placementBudget,
    llvm::ArrayRef<std::string> walkedFifos,
    llvm::ArrayRef<std::string> coreDataSizes, bool ctrlPktOverlay,
    bool adaptiveOverlay, bool packetSwObjFifos) {
  auto pm = std::make_unique<mlir::PassManager>(ctx);
  xilinx::AIE::AIEPlaceTilesOptions opts;
  opts.clPlacerType = placerType;
  opts.clCoresPerCol = coresPerCol;
  opts.clSASeed = saSeed;
  opts.clSAEffort = saEffort;
  opts.clPlacementBudget = placementBudget;
  opts.clCtrlPktOverlay = ctrlPktOverlay;
  opts.clCtrlPktOverlayAdaptive = adaptiveOverlay;
  opts.clPacketSwObjectFifos = packetSwObjFifos;
  opts.clSAWalkedFifos.assign(walkedFifos.begin(), walkedFifos.end());
  opts.clSACoreDataSizes.assign(coreDataSizes.begin(), coreDataSizes.end());
  xilinx::AIEX::addPlacementStage(*pm, opts);
  return pm;
}

// Trace flow + trace-config emission.
inline std::unique_ptr<mlir::PassManager>
getTracePipeline(mlir::MLIRContext *ctx) {
  auto pm = std::make_unique<mlir::PassManager>(ctx);
  xilinx::AIEX::addTraceStage(*pm);
  return pm;
}

// Vector → AIEVec → buffer/lock/DMA setup → control-overlay → SCF lowering.
// Operates on the whole module; the inner pipeline nests under DeviceOp.
// Inspects `mod` for target arch (drives `convert-vector-to-aievec` opts).
// `optLevel` >= 3 adds the vector pointer passes.
inline std::unique_ptr<mlir::PassManager> getInputWithAddressesPipeline(
    mlir::MLIRContext *ctx, mlir::ModuleOp mod, bool dynamicObjFifos,
    bool packetSwObjFifos, bool ctrlPktOverlay, bool bf16Emulation,
    unsigned optLevel, bool loadPdiToCtrlPkt = false,
    bool skipObjectFifoVerify = false, bool assignAddresses = true,
    llvm::ArrayRef<int> coverColumns = {}, bool adaptiveOverlay = true,
    bool checkQueueSpace = true, unsigned multicastSpan = 0,
    bool aie4Vectorization = false) {
  using namespace xilinx::AIE;
  namespace X = xilinx::AIEX;
  auto pm = std::make_unique<mlir::PassManager>(ctx);
  std::string target = detectAIETarget(mod);
  bool isAie4 = target == "aie4";
  if (target == "aie2" || target == "aieml" || target == "aie2p" ||
      (isAie4 && aie4Vectorization)) {
    // Operates on scf.for loops inside aie.core, so it must run before
    // SCF-to-CF lowering.
    if (optLevel >= 3 && !isAie4) {
      pm->addPass(createAIEHoistVectorTransferPointersPass());
    }
    // Nested under DeviceOp, where every core is, so that the devices convert
    // in parallel. Code outside the devices, such as a module-level function
    // that the cores' modules copy, needs the whole module.
    bool codeOutsideDevices =
        llvm::any_of(mod.getBody()->getOperations(), [](mlir::Operation &op) {
          return !llvm::isa<DeviceOp>(op) &&
                 llvm::any_of(op.getRegions(),
                              [](mlir::Region &r) { return !r.empty(); });
        });
    std::string options;
    if (isAie4)
      options = " aie4-flush-subnormals=true";
    else if (bf16Emulation)
      options = " bf16-emulation=true";
    if (mlir::failed(mlir::parsePassPipeline(
            llvm::formatv("convert-vector-to-aievec{{aie-target={0}{1}}",
                          target, options)
                .str(),
            codeOutsideDevices ? *pm : pm->nest<DeviceOp>()))) {
      return nullptr;
    }
  }
  // params.txt is materialized as a separate graph edge, so the scratchpad
  // lowering in this stage writes no `outputParamsFile`.
  X::addLoweringStage(*pm, dynamicObjFifos, packetSwObjFifos, ctrlPktOverlay,
                      loadPdiToCtrlPkt, skipObjectFifoVerify, coverColumns,
                      adaptiveOverlay, checkQueueSpace, multicastSpan);

  // AIE4 keeps transfers wider than a vector register n-D (see
  // canonicalize-vector-for-aievec); split them into one per row. Over the
  // whole module, since code outside the devices was vectorized too.
  if (isAie4) {
    mlir::VectorTransferToSCFOptions toScf;
    toScf.enableFullUnroll().setTargetRank(1);
    pm->addPass(mlir::createConvertVectorToSCFPass(toScf));
  }

  mlir::OpPassManager &dpm2 = pm->nest<DeviceOp>();
  if (assignAddresses) {
    dpm2.addPass(createAIEAssignBufferAddressesPass());
  }
  dpm2.addPass(createAIEAssignCoreLinkFilesPass());
  dpm2.addPass(createAIEVectorTransferLoweringPass());
  // Consumes the vector.load/store produced by the transfer lowering above,
  // and needs scf.for loops.
  if (optLevel >= 3) {
    dpm2.addPass(createAIEVectorToPointerLoopsPass());
  }
  // `index` lowers to i64, so narrow core loops and index math to i32 where
  // that is provably safe. Needs scf.for loops, and runs after the passes
  // above, which expect `index` induction variables.
  if (optLevel >= 1) {
    dpm2.addPass(createAIECoreIntRangeNarrowingPass());
  }
  pm->addPass(xilinx::AIEX::createAIESCFToControlFlowPass());
  return pm;
}

// Reads each core's probe link and records what its own sections want from each
// bank, so placement can leave room the linker will later need. A core whose
// probe is missing records nothing and is placed as before.
// Records what a prebaked `elf_file` core already holds in its tile's data
// memory, as tile-relative address/size pairs. Placement pins buffers clear of
// them, the way it would for any address the design fixed itself.
//
// A compiled core is measured the same way but only for sizes, because its
// addresses are not chosen yet; see recordBankDemand. Both read
// readCoreDataSections, so they cannot disagree about which sections occupy a
// tile's data memory.
inline void recordPrebakedRanges(
    mlir::ModuleOp module,
    llvm::function_ref<std::string(xilinx::AIE::CoreOp)> elfForCore) {
  module.walk([&](xilinx::AIE::CoreOp coreOp) {
    if (!coreOp.getElfFileAttr()) {
      return;
    }
    std::string elf = elfForCore(coreOp);
    if (elf.empty()) {
      return;
    }
    auto tile =
        mlir::cast<xilinx::AIE::TileOp>(coreOp.getTile().getDefiningOp());
    const auto &tm = xilinx::AIE::getTargetModel(coreOp);
    int64_t base = tm.getMemInternalBaseAddress({tile.getCol(), tile.getRow()});
    int64_t localMem = tm.getLocalMemorySize();
    llvm::SmallVector<int32_t> ranges;
    for (const auto &sec : xilinx::aiecc::readCoreDataSections(elf, base)) {
      // A section the linker placed outside this tile's data memory belongs to
      // program memory or a neighbor's window, and takes none of the space
      // buffers compete for.
      if (sec.size <= 0 || sec.address < 0 ||
          sec.address + sec.size > localMem) {
        continue;
      }
      ranges.push_back(static_cast<int32_t>(sec.address));
      ranges.push_back(static_cast<int32_t>(sec.size));
    }
    if (ranges.empty()) {
      return;
    }
    coreOp.setMeasuredDataRangesAttr(
        mlir::DenseI32ArrayAttr::get(coreOp.getContext(), ranges));
  });
}

template <typename Map>
inline void recordBankDemand(
    mlir::ModuleOp module,
    llvm::function_ref<std::string(xilinx::AIE::CoreOp)> probeForCore, Map &out,
    bool measureDataSize) {
  module.walk([&](xilinx::AIE::CoreOp coreOp) {
    auto tile =
        mlir::cast<xilinx::AIE::TileOp>(coreOp.getTile().getDefiningOp());
    const auto &tm = xilinx::AIE::getTargetModel(coreOp);
    int numBanks = tm.getNumBanks(tile.getCol(), tile.getRow());
    std::string probe = probeForCore(coreOp);
    if (probe.empty() || numBanks <= 0) {
      return;
    }
    // The core's unpinned .data/.rodata/.bss is measurable from the same probe,
    // and needs one contiguous run wherever it goes. Recording it lets
    // placement treat it as an extent to fit rather than as whatever is left
    // over, which is what `data_size` had to be declared for.
    if (measureDataSize) {
      if (auto data = xilinx::aiecc::measureDataSectionDemand(probe)) {
        mlir::Builder builder(coreOp.getContext());
        coreOp.setMeasuredDataSizeAttr(builder.getI32IntegerAttr(data->size));
        coreOp.setMeasuredDataAlignmentAttr(
            builder.getI32IntegerAttr(data->align));
      }
    }
    auto sizes = xilinx::aiecc::measureBankSectionBytes(probe, numBanks);
    if (llvm::all_of(sizes, [](const xilinx::aiecc::BankSectionSize &s) {
          return s.size == 0;
        })) {
      return; // nothing pinned; leave the core as it was
    }
    // The reservation must start at the measured alignment. Rounding its size
    // alone cannot cover leading padding, even when size is already aligned.
    llvm::SmallVector<int32_t> bytes, alignments;
    for (const auto &s : sizes) {
      bytes.push_back(static_cast<int32_t>(s.size));
      alignments.push_back(static_cast<int32_t>(s.align));
    }
    coreOp.setMeasuredBankSizesAttr(
        mlir::DenseI32ArrayAttr::get(coreOp.getContext(), bytes));
    coreOp.setMeasuredBankAlignmentsAttr(
        mlir::DenseI32ArrayAttr::get(coreOp.getContext(), alignments));
    std::lock_guard<std::mutex> guard(out.mutex);
    out.byCore[xilinx::aiecc::coreKey(coreOp)] = std::move(sizes);
  });
}

// Whether a runtime sequence or BD chain anywhere in the module names a buffer
// on `core`'s tile, by value or by symbol. Those are the only ways instruction
// lowering reaches a buffer's address, and placement is per tile, so the
// instructions cannot depend on how a core this returns false for is measured.
// Symbols match by name across every device: a spurious match only keeps a core
// that could have been skipped.
inline bool runtimeCodeReferencesCoreTile(xilinx::AIE::CoreOp core) {
  xilinx::AIE::TileOp tile = core.getTileOp();
  auto device = core->getParentOfType<xilinx::AIE::DeviceOp>();
  llvm::DenseSet<mlir::Operation *> buffers;
  llvm::StringSet<> names;
  device.walk([&](xilinx::AIE::BufferOp buffer) {
    if (buffer.getTileOp() == tile) {
      buffers.insert(buffer);
      names.insert(buffer.name().getValue());
    }
  });
  if (buffers.empty()) {
    return false;
  }
  auto references = [&](mlir::Operation *op) {
    for (mlir::Value v : op->getOperands()) {
      if (buffers.contains(v.getDefiningOp())) {
        return true;
      }
    }
    return op->getAttrDictionary()
        .walk([&](mlir::SymbolRefAttr ref) {
          return names.contains(ref.getLeafReference().getValue())
                     ? mlir::WalkResult::interrupt()
                     : mlir::WalkResult::advance();
        })
        .wasInterrupted();
  };
  return device->getParentOfType<mlir::ModuleOp>()
      ->walk<mlir::WalkOrder::PreOrder>([&](mlir::Operation *root) {
        if (!mlir::isa<xilinx::AIE::RuntimeSequenceOp, xilinx::AIE::BDChainOp>(
                root)) {
          return mlir::WalkResult::advance();
        }
        if (root->walk([&](mlir::Operation *op) {
                  return references(op) ? mlir::WalkResult::interrupt()
                                        : mlir::WalkResult::advance();
                })
                .wasInterrupted()) {
          return mlir::WalkResult::interrupt();
        }
        return mlir::WalkResult::skip();
      })
      .wasInterrupted();
}

// Pairs with `getInputWithAddressesPipeline(..., assignAddresses=false)`.
// Anchored on DeviceOp, so a caller can place some of a module's devices.
inline std::unique_ptr<mlir::PassManager>
getAssignBufferAddressesPipeline(mlir::MLIRContext *ctx,
                                 int64_t placementBudget) {
  using namespace xilinx::AIE;
  auto pm =
      std::make_unique<mlir::PassManager>(ctx, DeviceOp::getOperationName());
  AIEAssignBufferAddressesOptions opts;
  opts.clPlacementBudget = placementBudget;
  pm->addPass(createAIEAssignBufferAddressesPass(opts));
  return pm;
}

// Routing (`aie-create-pathfinder-flows`), nested under DeviceOp.
inline std::unique_ptr<mlir::PassManager>
getRoutingPipeline(mlir::MLIRContext *ctx) {
  auto pm = std::make_unique<mlir::PassManager>(ctx);
  xilinx::AIEX::addRoutingStage(*pm, cli::allowDeadlockProneRouting);
  return pm;
}

// Splits a store of two vectors' concatenation into a store of each vector
// (looking through bitcasts). The backend folds a conversion whose result is
// stored whole into a converting store (vst.conv); a concatenation of
// conversions would be a shuffle and a plain store instead.
struct SplitConcatStoresPass
    : public mlir::PassWrapper<SplitConcatStoresPass,
                               mlir::OperationPass<mlir::ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(SplitConcatStoresPass)
  static mlir::Value stripBitcasts(mlir::Value v) {
    while (auto bc = v.getDefiningOp<mlir::LLVM::BitcastOp>()) {
      if (!mlir::isa<mlir::VectorType>(bc.getArg().getType()))
        break;
      v = bc.getArg();
    }
    return v;
  }
  void runOnOperation() override {
    llvm::SmallVector<mlir::LLVM::StoreOp> stores;
    getOperation().walk([&](mlir::LLVM::StoreOp st) {
      if (!st.getVolatile_() &&
          st.getOrdering() == mlir::LLVM::AtomicOrdering::not_atomic)
        stores.push_back(st);
    });
    for (auto st : stores) {
      auto sh = stripBitcasts(st.getValue())
                    .getDefiningOp<mlir::LLVM::ShuffleVectorOp>();
      if (!sh || sh.getV1().getType() != sh.getV2().getType())
        continue;
      auto vt = mlir::dyn_cast<mlir::VectorType>(sh.getV1().getType());
      if (!vt || vt.getRank() != 1 || vt.isScalable())
        continue;
      int64_t n = vt.getNumElements();
      auto mask = sh.getMask();
      if (int64_t(mask.size()) != 2 * n)
        continue;
      bool concat = true;
      for (int64_t i = 0; i < 2 * n; ++i)
        concat &= mask[i] == i;
      if (!concat)
        continue;
      // Each half must occupy whole bytes to be stored on its own.
      if (!vt.getElementType().isIntOrFloat() ||
          vt.getElementType().getIntOrFloatBitWidth() % 8)
        continue;
      uint64_t elemBytes = vt.getElementType().getIntOrFloatBitWidth() / 8;
      int64_t half = vt.getNumElements() * elemBytes;
      mlir::OpBuilder b(st);
      mlir::Location loc = st.getLoc();
      // An alignment both halves have: dividing the original (or, without
      // one, the element size) and the offset of the second half.
      uint64_t align = st.getAlignment().value_or(elemBytes);
      uint64_t halfAlign =
          std::min<uint64_t>(align, uint64_t(half) & -uint64_t(half));
      mlir::Value lo = stripBitcasts(sh.getV1());
      mlir::Value hi = stripBitcasts(sh.getV2());
      if (lo.getType() != hi.getType()) {
        lo = sh.getV1();
        hi = sh.getV2();
      }
      mlir::LLVM::StoreOp::create(b, loc, lo, st.getAddr(), halfAlign);
      auto i8 = mlir::IntegerType::get(&getContext(), 8);
      mlir::Value next = mlir::LLVM::GEPOp::create(
          b, loc, st.getAddr().getType(), i8, st.getAddr(),
          llvm::ArrayRef<mlir::LLVM::GEPArg>{static_cast<int32_t>(half)});
      mlir::LLVM::StoreOp::create(b, loc, hi, next, halfAlign);
      st.erase();
    }
  }
};

// Per-core LLVM-lowering pipeline. Destructive: extracts the CoreOp at
// (col, row) and removes the `aie.device` wrapper. col/row=-1 means
// "all cores" (unified mode).
inline std::unique_ptr<mlir::PassManager>
getCoreLLVMLoweringPipeline(mlir::MLIRContext *ctx, llvm::StringRef deviceName,
                            int col, int row, llvm::StringRef aieTarget,
                            unsigned optLevel, bool aie4FlushSubnormals) {
  auto pm = std::make_unique<mlir::PassManager>(ctx);
  mlir::OpPassManager &devicePm = pm->nest<xilinx::AIE::DeviceOp>();
  devicePm.addPass(xilinx::AIE::createAIELocalizeLocksPass());
  devicePm.addPass(xilinx::AIE::createAIENormalizeAddressSpacesPass());
  devicePm.addPass(xilinx::AIEX::createAIETransformBfpTypesPass());

  xilinx::AIE::AIECoreToStandardOptions coreOpts;
  coreOpts.deviceName = deviceName.str();
  coreOpts.tileCol = col;
  coreOpts.tileRow = row;
  pm->addPass(xilinx::AIE::createAIECoreToStandardPass(coreOpts));

  pm->addPass(xilinx::AIEX::createAIEXToStandardPass());

  // Matches aievec.ups, so it must run before the AIEVec-to-LLVM lowering.
  bool chains = optLevel >= 3;
  bool wideLoads = llvm::StringRef(aieTarget).equals_insensitive("aie2p");
  if (chains || wideLoads) {
    pm->addPass(
        xilinx::aievec::createSplitVectorLoadUpsChainsPass(chains, wideLoads));
  }

  xilinx::ConvertAIEVecToLLVMOptions aievecOpts;
  aievecOpts.aieTarget = llvm::StringRef(aieTarget).lower();
  aievecOpts.aie4FlushSubnormals = aie4FlushSubnormals;
  pm->addPass(xilinx::aievec::createConvertAIEVecToLLVMPass(aievecOpts));

  pm->addPass(mlir::createCanonicalizerPass());
  pm->addPass(mlir::createCSEPass());
  pm->addPass(mlir::memref::createExpandStridedMetadataPass());
  pm->addPass(mlir::createLowerAffinePass());
  {
    // LLVM 24 moved the min/max expansion patterns behind arith-expand options
    // that default to false, on the grounds that arith-to-llvm can lower these
    // ops straight to the llvm.intr.{maxnum,minnum,...} intrinsics. Peano's
    // AIE2 GlobalISel has no rule for the resulting G_FMAXNUM/G_FMINNUM, so llc
    // aborts with "unable to legalize instruction" and the core never builds.
    // Keep the cmpf/select expansion for the floating-point ops.
    //
    // Only the float half is needed: scalar integer min/max is already taken
    // care of before this point, so include-min-max-i is left at its default.
    mlir::arith::ArithExpandOpsPassOptions arithOpts;
    arithOpts.includeMinMaxF = true;
    pm->addPass(mlir::arith::createArithExpandOpsPass(arithOpts));
  }
  pm->addPass(mlir::createFinalizeMemRefToLLVMConversionPass());
  pm->addPass(mlir::createConvertFuncToLLVMPass(
      mlir::ConvertFuncToLLVMPassOptions{/*useBarePtrCallConv=*/true}));
  {
    mlir::ConvertToLLVMPassOptions llvmOpts;
    llvmOpts.useDynamic = true;
    pm->addPass(mlir::createConvertToLLVMPass(llvmOpts));
  }
  pm->addPass(mlir::createConvertVectorToLLVMPass());
  pm->addPass(mlir::createUBToLLVMConversionPass());
  pm->addPass(mlir::createCanonicalizerPass());
  pm->addPass(mlir::createCSEPass());
  pm->addPass(std::make_unique<SplitConcatStoresPass>());
  pm->addPass(mlir::createCanonicalizerPass());
  return pm;
}

// Translate a lowered ModuleOp to textual LLVM IR. Item-shaped so it can be
// used directly as a graph map action.
inline mlir::LogicalResult
translateToLLVMIR(const Item<mlir::OwningOpRef<mlir::ModuleOp>> &item,
                  Item<std::string> &out) {
  llvm::LLVMContext llvmCtx;
  auto llvmMod = mlir::translateModuleToLLVMIR(item.get().get(), llvmCtx);
  if (!llvmMod) {
    llvm::errs() << "aiecc: translateModuleToLLVMIR failed\n";
    return mlir::failure();
  }
  std::string txt;
  llvm::raw_string_ostream os(txt);
  llvmMod->print(os, nullptr);
  out.value = std::move(txt);
  return mlir::success();
}

// Clone `src` without the devices `devName` cannot reach. The lowering erases
// every device once it has outlined `devName`'s cores, so the others would only
// cost a clone of the whole design and a run of the device-nested passes over
// each of them. Devices it references, e.g. through `aiex.configure`, stay so
// that the IR still verifies.
inline mlir::OwningOpRef<mlir::ModuleOp>
cloneWithOnlyDevice(mlir::ModuleOp src, llvm::StringRef devName) {
  llvm::StringMap<mlir::Operation *> devices;
  llvm::SmallVector<mlir::Operation *> worklist;
  llvm::DenseSet<mlir::Operation *> keep;
  for (mlir::Operation &op : *src.getBody()) {
    auto dev = mlir::dyn_cast<xilinx::AIE::DeviceOp>(op);
    if (dev && dev.getSymName() != devName) {
      devices[dev.getSymName()] = &op;
    } else if (keep.insert(&op).second) {
      worklist.push_back(&op);
    }
  }
  while (!worklist.empty()) {
    worklist.pop_back_val()->walk([&](mlir::Operation *op) {
      op->getAttrDictionary().walk([&](mlir::SymbolRefAttr ref) {
        auto it = devices.find(ref.getRootReference().getValue());
        if (it != devices.end() && keep.insert(it->second).second) {
          worklist.push_back(it->second);
        }
      });
    });
  }

  // Two passes, as in `Region::cloneInto`: an op may use a value defined below
  // it, and its clone must not use `src`'s, which other threads are cloning.
  mlir::OwningOpRef<mlir::ModuleOp> clone(
      mlir::cast<mlir::ModuleOp>(src->cloneWithoutRegions()));
  clone->getBodyRegion().emplaceBlock();
  mlir::IRMapping mapping;
  mlir::Operation::CloneOptions shallow = mlir::Operation::CloneOptions::all();
  shallow.cloneRegions(false).cloneOperands(false);
  llvm::SmallVector<std::pair<mlir::Operation *, mlir::Operation *>> cloned;
  for (mlir::Operation &op : *src.getBody()) {
    if (keep.contains(&op)) {
      mlir::Operation *copy = op.clone(mapping, shallow);
      clone->getBody()->push_back(copy);
      cloned.emplace_back(&op, copy);
    }
  }
  llvm::SmallVector<mlir::Value> operands;
  for (auto [op, copy] : cloned) {
    operands.clear();
    for (mlir::Value operand : op->getOperands()) {
      operands.push_back(mapping.lookup(operand));
    }
    copy->setOperands(operands);
    for (auto [from, to] : llvm::zip(op->getRegions(), copy->getRegions())) {
      from.cloneInto(&to, mapping);
    }
  }
  return clone;
}

// Apply the per-core LLVM lowering to a module clone. col/row=-1 means
// "all cores" (unified mode); otherwise the named core's body.
inline mlir::LogicalResult
loweringPipeline(mlir::ModuleOp src, llvm::StringRef devName, int col, int row,
                 unsigned optLevel, bool aie4FlushSubnormals,
                 Item<mlir::OwningOpRef<mlir::ModuleOp>> &out) {
  mlir::OwningOpRef<mlir::ModuleOp> clone = cloneWithOnlyDevice(src, devName);
  auto pm = getCoreLLVMLoweringPipeline(clone->getContext(), devName, col, row,
                                        detectAIETarget(src, devName), optLevel,
                                        aie4FlushSubnormals);
  if (mlir::failed(runPasses(*pm, *clone))) {
    return mlir::failure();
  }
  out.value = std::move(clone);
  return mlir::success();
}

// Lower `dev` once and carve the result into one module per core, appending
// them to `out`.
//
// The carve reads which tile owns each buffer off the pre-lowering DeviceOp,
// because `memref.global` loses any attribute hung on it once it becomes
// `llvm.mlir.global`, and it strips the initializer of a global another core
// owns so a core's object carries only its own data.
//
// A core `shouldCompile` rejects is skipped; pass the predicate `perCore`
// filters with, so this keys the same set. A device left
// with no core to compile is not lowered at all. Keys match `coreKey`.
inline mlir::LogicalResult appendLoweredCores(
    mlir::ModuleOp mod, xilinx::AIE::DeviceOp dev,
    llvm::function_ref<bool(xilinx::AIE::CoreOp)> shouldCompile,
    unsigned optLevel, bool aie4FlushSubnormals,
    std::vector<std::pair<std::string, mlir::OwningOpRef<mlir::ModuleOp>>>
        &out) {
  std::string devName = dev.getSymName().str();

  // Cores this device will actually compile, by coordinate.
  llvm::DenseSet<std::pair<int, int>> compiled;
  dev.walk([&](xilinx::AIE::CoreOp c) {
    if (!shouldCompile(c)) {
      return;
    }
    auto tile = mlir::cast<xilinx::AIE::TileOp>(c.getTile().getDefiningOp());
    compiled.insert({tile.getCol(), tile.getRow()});
  });
  if (compiled.empty()) {
    return mlir::success();
  }

  // Buffer symbol -> owning tile, read before the lowering erases the tiles.
  llvm::StringMap<std::pair<int, int>> owner;
  dev.walk([&](xilinx::AIE::BufferOp buf) {
    auto tile = mlir::cast<xilinx::AIE::TileOp>(buf.getTile().getDefiningOp());
    owner[buf.name().getValue()] = {tile.getCol(), tile.getRow()};
  });

  Item<mlir::OwningOpRef<mlir::ModuleOp>> lowered;
  if (mlir::failed(loweringPipeline(mod, devName, -1, -1, optLevel,
                                    aie4FlushSubnormals, lowered))) {
    return mlir::failure();
  }

  // `core_<col>_<row>` is what AIECoreToStandardFunc emits. Match the shape
  // rather than the prefix: a hand-written `core_helper` is not a core.
  auto coreCoords =
      [](llvm::StringRef name) -> std::optional<std::pair<int, int>> {
    if (!name.consume_front("core_")) {
      return std::nullopt;
    }
    llvm::StringRef colStr, rowStr;
    std::tie(colStr, rowStr) = name.split('_');
    int col, row;
    if (colStr.empty() || rowStr.empty() || colStr.getAsInteger(10, col) ||
        rowStr.getAsInteger(10, row)) {
      return std::nullopt;
    }
    return std::make_pair(col, row);
  };

  // Name plus coordinates, so the loop below never has to re-parse the name
  // and unwrap the optional a second time.
  llvm::SmallVector<std::pair<std::string, std::pair<int, int>>> cores;
  lowered.get().get().walk([&](mlir::LLVM::LLVMFuncOp f) {
    auto coords = coreCoords(f.getSymName());
    if (coords && compiled.contains(*coords)) {
      cores.emplace_back(f.getSymName().str(), *coords);
    }
  });

  // Each core's module is the lowered module without the other cores'
  // functions. It clones only the top-level ops it keeps, so no core's module
  // copies the other cores' bodies.
  mlir::ModuleOp loweredMod = lowered.get().get();
  for (const auto &core : cores) {
    llvm::StringRef keep = core.first;
    std::pair<int, int> keepCoords = core.second;
    mlir::OwningOpRef<mlir::ModuleOp> clone(
        mlir::cast<mlir::ModuleOp>(loweredMod->cloneWithoutRegions()));
    clone->getBodyRegion().emplaceBlock();
    mlir::OpBuilder builder = mlir::OpBuilder::atBlockEnd(clone->getBody());
    mlir::IRMapping mapping;
    for (mlir::Operation &op : *loweredMod.getBody()) {
      auto f = mlir::dyn_cast<mlir::LLVM::LLVMFuncOp>(op);
      if (!f || !coreCoords(f.getSymName()) || f.getSymName() == keep) {
        builder.clone(op, mapping);
      }
    }

    // The filter above reads only the top level, so the other cores'
    // functions in nested modules are erased here, in the walk that strips
    // the other cores' globals.
    clone->walk([&](mlir::Operation *op) {
      if (auto f = mlir::dyn_cast<mlir::LLVM::LLVMFuncOp>(op)) {
        if (coreCoords(f.getSymName()) && f.getSymName() != keep) {
          f.erase();
        }
      } else if (auto g = mlir::dyn_cast<mlir::LLVM::GlobalOp>(op)) {
        auto it = owner.find(g.getSymName());
        if (it != owner.end() && it->second != keepCoords) {
          g.removeValueAttr();
        }
      }
    });

    mlir::PassManager pm(clone->getContext());
    pm.addPass(mlir::createSymbolDCEPass());
    if (mlir::failed(runPasses(pm, *clone))) {
      return mlir::failure();
    }
    out.emplace_back(devName + "_" + keep.str(), std::move(clone));
  }
  return mlir::success();
}

// `appendLoweredCores` over every device `lowerDevice` accepts. Each device
// lowers on its own clone, so the devices lower in parallel.
inline mlir::FailureOr<
    std::vector<std::pair<std::string, mlir::OwningOpRef<mlir::ModuleOp>>>>
splitLoweredCores(mlir::ModuleOp mod,
                  llvm::function_ref<bool(xilinx::AIE::DeviceOp)> lowerDevice,
                  llvm::function_ref<bool(xilinx::AIE::CoreOp)> shouldCompile,
                  unsigned optLevel, bool aie4FlushSubnormals) {
  using Lowered =
      std::vector<std::pair<std::string, mlir::OwningOpRef<mlir::ModuleOp>>>;
  llvm::SmallVector<xilinx::AIE::DeviceOp> devices;
  mod.walk([&](xilinx::AIE::DeviceOp dev) {
    if (lowerDevice(dev)) {
      devices.push_back(dev);
    }
  });
  if (devices.empty()) {
    return Lowered{};
  }
  // A pass manager loads the dialects its passes depend on when it starts,
  // which the context cannot do while other threads are using it, so the
  // devices lower in parallel once one has lowered alone.
  std::vector<Lowered> perDevice(devices.size());
  auto lower = [&](size_t i) {
    return appendLoweredCores(mod, devices[i], shouldCompile, optLevel,
                              aie4FlushSubnormals, perDevice[i]);
  };
  size_t next = 0;
  do {
    if (mlir::failed(lower(next))) {
      return mlir::failure();
    }
  } while (perDevice[next++].empty() && next < devices.size());
  if (mlir::failed(mlir::failableParallelForEachN(mod.getContext(), next,
                                                  devices.size(), lower))) {
    return mlir::failure();
  }
  Lowered out;
  for (Lowered &lowered : perDevice) {
    for (auto &core : lowered) {
      out.push_back(std::move(core));
    }
  }
  return out;
}

// DMA→NPU lowering. Expects runtime sequences to already be materialized
// (getMaterializeRuntimeSeqPipeline).
inline std::unique_ptr<mlir::PassManager>
getNpuDmaLoweringPipeline(mlir::MLIRContext *ctx) {
  namespace X = xilinx::AIEX;
  auto pm = std::make_unique<mlir::PassManager>(ctx);
  auto &dpm = pm->nest<xilinx::AIE::DeviceOp>();
  // Region simplification stays off: a runtime sequence is one block of
  // structured ops, and the device's DMA programs keep every block they
  // declare. It was ~40% of each canonicalize here.
  mlir::GreedyRewriteConfig canonicalize;
  canonicalize.setRegionSimplificationLevel(
      mlir::GreedySimplifyRegionLevel::Disabled);
  dpm.addPass(X::createAIEResolveAddressPatchBuffersPass());
  dpm.addPass(X::createAIEMaterializeBDChainsPass());
  dpm.addPass(X::createAIESubstituteShimDMAAllocationsPass());
  dpm.addPass(X::createAIEUnrollRuntimeSequenceLoopsPass());
  dpm.addPass(mlir::createCanonicalizerPass(canonicalize));
  dpm.addPass(xilinx::AIE::createAIENormalizeDmaBdDimsPass());
  // Decompose oversized non-contiguous ND transfers (wrap/stride exceeding the
  // hardware BD field limits) into legal sub-transfers before BD lowering.
  dpm.addPass(X::createAIEDecomposeLargeDmaBdPass());
  dpm.addPass(X::createAIESplitLongRepeatsPass());
  // A runtime-bound scf.for that survived unroll takes the dynamic BD pool path
  // (rewritten to pool pop/push, ids drawn at runtime); the static allocator
  // below skips it. Straight-line sequences fall through unchanged.
  X::AIELowerDynamicBDPoolOptions poolOpts;
  poolOpts.enforceQueueDepth = !cli::noEnforceDmaQueueDepth;
  poolOpts.warnUnsafeBdReuse = cli::warnUnsafeBdReuse;
  dpm.addPass(X::createAIELowerDynamicBDPoolPass(poolOpts));
  dpm.addPass(mlir::createCanonicalizerPass(canonicalize));
  X::AIEAssignRuntimeSequenceBDIDsOptions bdIdOpts;
  bdIdOpts.chainTasks = cli::dmaChainBds;
  bdIdOpts.enforceQueueDepth = !cli::noEnforceDmaQueueDepth;
  bdIdOpts.reclaimBds = cli::reclaimRuntimeBds;
  bdIdOpts.warnUnsafeBdReuse = cli::warnUnsafeBdReuse;
  bdIdOpts.warnUnreleasedTransfers = cli::warnUnreleasedTransfers;
  bdIdOpts.warnUnprovenQuiescence = cli::warnUnprovenQuiescence;
  dpm.addPass(X::createAIEAssignRuntimeSequenceBDIDsPass(bdIdOpts));
  dpm.addPass(X::createAIEDMATasksToNPUPass());
  // Expand dma_channel_reset_for into its re-arm trio (dma_channel_reset +
  // set_lock + a START_QUEUE re-push) and lower the resulting dma_channel_reset
  // ops to maskwrite32 -- one pass. Runs before aie-dma-to-npu so the emitted
  // push_queue is lowered with the other queue pushes, and before
  // aie-lower-set- lock so the emitted set_lock ops are lowered too. The head
  // bd_id + repeat it re-pushes were folded into the objectfifo_rearm_binding
  // by aie-assign-bd-ids.
  dpm.addPass(X::createAIELowerDmaChannelResetPass());
  X::AIEDmaToNpuOptions dmaToNpuOpts;
  dmaToNpuOpts.enforceQueueDepth = !cli::noEnforceDmaQueueDepth;
  dpm.addPass(X::createAIEDmaToNpuPass(dmaToNpuOpts));
  dpm.addPass(X::createAIELowerSetLockPass());
  dpm.addPass(X::createAIELowerCoreResetPass());
  // The lowerings give each write its own constants; shared, the sequence
  // carries about half the ops into every later edge.
  dpm.addPass(mlir::createCSEPass());
  return pm;
}

// `load_pdi { device_ref }` → explicit write32 or control-packet sequences.
// With `ctrlPkt=false` the referenced device's configuration is emitted as
// `write32`/`blockwrite` ops; with `ctrlPkt=true` it is emitted as
// `aiex.npu.control_packet` ops (which a later ctrl-packet-to-dma pass streams
// in), preceded by a `load_pdi @ctrl_pkt_overlay`.
inline std::unique_ptr<mlir::PassManager>
getExpandLoadPdiPipeline(mlir::MLIRContext *ctx, bool ctrlPkt = false) {
  auto pm = std::make_unique<mlir::PassManager>(ctx);
  if (ctrlPkt) {
    auto &dpm = pm->nest<xilinx::AIE::DeviceOp>();
    dpm.addPass(xilinx::AIEX::createAIEUnrollRuntimeSequenceLoopsPass());
    mlir::GreedyRewriteConfig canonicalize;
    canonicalize.setRegionSimplificationLevel(
        mlir::GreedySimplifyRegionLevel::Disabled);
    dpm.addPass(mlir::createCanonicalizerPass(canonicalize));
  }
  auto flag = [](bool b) { return b ? "true" : "false"; };
  std::string expandPipeline =
      llvm::formatv("aie-expand-load-pdi{{ctrl-pkt={0} teardown={1} "
                    "init-entry={2}}",
                    flag(ctrlPkt), flag(cli::reconfigTeardown),
                    flag(cli::reconfigInitEntry))
          .str();
  if (mlir::failed(mlir::parsePassPipeline(expandPipeline, *pm))) {
    return nullptr;
  }
  if (ctrlPkt) {
    pm->nest<xilinx::AIE::DeviceOp>().addPass(
        xilinx::AIEX::createAIELegalizeControlPacketPass());
    xilinx::AIEX::AIEReorderCtrlPacketsByTileOptions normalize;
    normalize.addressOrder = cli::ctrlpktAddressOrder;
    normalize.eliminateDeadWrites = cli::ctrlpktEliminateDeadWrites;
    pm->addPass(xilinx::AIEX::createAIEReorderCtrlPacketsByTilePass(normalize));
    if (cli::ctrlpktMulticastSpan)
      pm->addPass(xilinx::AIEX::createAIEDedupCtrlPacketMulticastPass());
    if (cli::ctrlpktCoalesce)
      pm->nest<xilinx::AIE::DeviceOp>().addPass(
          xilinx::AIEX::createAIECoalesceControlPacketsPass());
  }
  return pm;
}

// Runtime-sequence materialization (module-level).
inline std::unique_ptr<mlir::PassManager>
getMaterializeRuntimeSeqPipeline(mlir::MLIRContext *ctx) {
  namespace X = xilinx::AIEX;
  auto pm = std::make_unique<mlir::PassManager>(ctx);
  pm->addPass(X::createAIEMaterializeRuntimeSequencesPass());
  return pm;
}

// Per-device DMA→NPU lowering, for both user DMA ops and the DMA ops lowered
// from control packets.
inline std::unique_ptr<mlir::PassManager>
getPerDeviceDmaLoweringPipeline(mlir::MLIRContext *ctx,
                                bool lowerControlPackets = false) {
  namespace X = xilinx::AIEX;
  auto pm = std::make_unique<mlir::PassManager>(ctx);
  auto &dpm = pm->nest<xilinx::AIE::DeviceOp>();
  mlir::GreedyRewriteConfig canonicalize;
  canonicalize.setRegionSimplificationLevel(
      mlir::GreedySimplifyRegionLevel::Disabled);
  if (lowerControlPackets) {
    dpm.addPass(X::createAIEUnrollRuntimeSequenceLoopsPass());
    dpm.addPass(mlir::createCanonicalizerPass(canonicalize));
    dpm.addPass(X::createAIECtrlPacketToDmaPass());
  }
  dpm.addPass(X::createAIEResolveAddressPatchBuffersPass());
  dpm.addPass(X::createAIEMaterializeBDChainsPass());
  dpm.addPass(X::createAIESubstituteShimDMAAllocationsPass());
  dpm.addPass(X::createAIESplitLongRepeatsPass());
  X::AIEAssignRuntimeSequenceBDIDsOptions bdIdOpts;
  bdIdOpts.chainTasks = cli::dmaChainBds;
  bdIdOpts.enforceQueueDepth = !cli::noEnforceDmaQueueDepth;
  bdIdOpts.reclaimBds = cli::reclaimRuntimeBds;
  bdIdOpts.warnUnsafeBdReuse = cli::warnUnsafeBdReuse;
  bdIdOpts.warnUnreleasedTransfers = cli::warnUnreleasedTransfers;
  bdIdOpts.warnUnprovenQuiescence = cli::warnUnprovenQuiescence;
  dpm.addPass(X::createAIEAssignRuntimeSequenceBDIDsPass(bdIdOpts));
  dpm.addPass(mlir::createCanonicalizerPass(canonicalize));
  dpm.addPass(xilinx::AIE::createAIENormalizeDmaBdDimsPass());
  dpm.addPass(X::createAIEDMATasksToNPUPass());
  X::AIEDmaToNpuOptions dmaToNpuOpts;
  dmaToNpuOpts.enforceQueueDepth = !cli::noEnforceDmaQueueDepth;
  dpm.addPass(X::createAIEDmaToNpuPass(dmaToNpuOpts));
  dpm.addPass(X::createAIELowerSetLockPass());
  return pm;
}

// Convert legalized control-packet ops into DMA task ops (device-nested). The
// subsequent DMA→NPU lowering is done by getPerDeviceDmaLoweringPipeline.
inline std::unique_ptr<mlir::PassManager>
getCtrlPktToDmaPipeline(mlir::MLIRContext *ctx) {
  auto pm = std::make_unique<mlir::PassManager>(ctx);
  xilinx::AIEX::AIECtrlPacketToDmaOptions opts;
  opts.chainBds = cli::dmaChainBds;
  opts.parallelShims = cli::ctrlpktParallelShims;
  pm->nest<xilinx::AIE::DeviceOp>().addPass(
      xilinx::AIEX::createAIECtrlPacketToDmaPass(opts));
  return pm;
}

// Transaction generation: `convert-aie-to-transaction{elf-dir device-name}`,
// nested at the device level. The pass embeds each core's compiled ELF; with
// absolute `elf_file` attributes already patched into the IR, `elfDir` is only
// a fallback for relative paths. Builds a `@configure` runtime sequence of
// write32/blockwrite ops describing the device configuration. Returns nullptr
// if the option string fails to parse.
inline std::unique_ptr<mlir::PassManager>
getTransactionPipeline(mlir::MLIRContext *ctx, llvm::StringRef elfDir,
                       llvm::StringRef devName) {
  auto pm = std::make_unique<mlir::PassManager>(ctx);
  std::string pipelineStr = ("convert-aie-to-transaction{elf-dir=" + elfDir +
                             " device-name=" + devName + "}")
                                .str();
  auto &dpm = pm->nest<xilinx::AIE::DeviceOp>();
  if (mlir::failed(mlir::parsePassPipeline(pipelineStr, dpm))) {
    return nullptr;
  }
  return pm;
}

// The AIE4 full-ELF pipeline: lowers `entryDevice`'s runtime sequences to one
// CERT program with a section per loaded device. Pages are filled because a
// configuration is a long run of writes. Returns nullptr on a parse failure.
inline std::unique_ptr<mlir::PassManager>
getAie4CertPipeline(mlir::MLIRContext *ctx, llvm::StringRef entryDevice) {
  auto pm = std::make_unique<mlir::PassManager>(ctx);
  std::string pipeline =
      ("aie.device(convert-aie-to-transaction), "
       "aie-npu-to-cert{device-name=" +
       entryDevice +
       " config-uc-dma=" + (cli::noConfigUcDma ? "false" : "true") +
       "}, aie.device(cert-legalize-pages{fill-pages=true}, "
       "aie-cert-per-site-sections, aie-cert-assign-pdi-ids, "
       "aie-cert-verify)")
          .str();
  if (mlir::failed(mlir::parsePassPipeline(pipeline, *pm)))
    return nullptr;
  return pm;
}

// Control-packet generation: transaction pipeline, then rewrite the
// transaction ops into control packets and legalize them — all in one device
// nest. Same `elfDir` / `devName` semantics as getTransactionPipeline. Returns
// nullptr on parse failure.
inline std::unique_ptr<mlir::PassManager>
getControlPacketPipeline(mlir::MLIRContext *ctx, llvm::StringRef elfDir,
                         llvm::StringRef devName) {
  auto pm = std::make_unique<mlir::PassManager>(ctx);
  std::string pipelineStr = ("convert-aie-to-transaction{elf-dir=" + elfDir +
                             " device-name=" + devName + "}")
                                .str();
  auto &dpm = pm->nest<xilinx::AIE::DeviceOp>();
  if (mlir::failed(mlir::parsePassPipeline(pipelineStr, dpm))) {
    return nullptr;
  }
  dpm.addPass(xilinx::AIEX::createAIETxnToControlPacketPass());
  dpm.addPass(xilinx::AIEX::createAIELegalizeControlPacketPass());
  return pm;
}

inline std::unique_ptr<mlir::PassManager>
getControlPacketDmaPipeline(mlir::MLIRContext *ctx) {
  return getPerDeviceDmaLoweringPipeline(ctx, true);
}

} // namespace xilinx::aiecc

#endif // AIECC_IRTRANSFORMS_H
