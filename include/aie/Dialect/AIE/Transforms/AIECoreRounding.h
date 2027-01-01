//===- AIECoreRounding.h ----------------------------------------*- C++ -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The rounding and saturation modes aie-standard-lowering sets for a core
// (one of each per core), from the ops the core and the functions it calls
// hold.
//
//===----------------------------------------------------------------------===//

#ifndef AIE_DIALECT_AIE_TRANSFORMS_AIECOREROUNDING_H
#define AIE_DIALECT_AIE_TRANSFORMS_AIECOREROUNDING_H

#include "aie/Dialect/AIE/IR/AIEDialect.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/SymbolTable.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/Support/ErrorHandling.h"

#include <optional>

namespace xilinx::AIE {

/// The aie::rounding_mode encoding of an arith::RoundingMode.
inline int aieRoundingMode(mlir::arith::RoundingMode mode) {
  switch (mode) {
  case mlir::arith::RoundingMode::downward:
    return 0; // floor
  case mlir::arith::RoundingMode::upward:
    return 1; // ceil
  case mlir::arith::RoundingMode::toward_zero:
    return 2; // symmetric_floor
  case mlir::arith::RoundingMode::to_nearest_away:
    return 11; // symmetric_inf
  case mlir::arith::RoundingMode::to_nearest_even:
    return 12; // conv_even
  }
  llvm_unreachable("unknown arith::RoundingMode");
}

/// What a core's ops ask of its rounding and saturation modes.
struct CoreRounding {
  bool hasSRS = false;
  /// An integer SRS that rounds (shifts by more than 0, and is not `exact`).
  bool hasIntegerSRS = false;
  /// An SRS that is only correct with saturation on (its `saturate`).
  bool needsSaturation = false;
  bool hasBF16Matmul = false;
  /// The rounding an SRS asks for (its roundingmode), and whether two of them
  /// disagree.
  std::optional<mlir::arith::RoundingMode> asked;
  bool conflict = false;

  /// Whether the core sets a rounding mode at all.
  bool rounds() const { return hasSRS || hasBF16Matmul; }

  /// The rounding mode the core runs with, in the aie::rounding_mode
  /// encoding:
  ///  - the rounding an SRS asks for, when one does;
  ///  - positive_inf (9) for an integer SRS (shift-round-saturate on integer
  ///    data, e.g., i32 to i8) that rounds, matching the external C++
  ///    kernels, unless the core has a bf16 matmul;
  ///  - conv_even (12) otherwise: a bf16 matmul (on AIE2P a bfp16 one, its
  ///    operands converted with aievec.to_bfp16) avoids floor rounding's
  ///    systematic negative bias, and a float SRS (f32 to bf16) matches
  ///    arith.truncf's round to nearest even.
  int mode() const {
    if (asked)
      return aieRoundingMode(*asked);
    return hasIntegerSRS && !hasBF16Matmul ? 9 : 12;
  }

  void add(mlir::Operation *op) {
    llvm::StringRef name = op->getName().getStringRef();
    if (name == "aievec.srs") {
      hasSRS = true;
      if (op->hasAttr("saturate"))
        needsSaturation = true;
      if (auto mode = op->getAttrOfType<mlir::arith::RoundingModeAttr>(
              "roundingmode")) {
        if (asked && *asked != mode.getValue())
          conflict = true;
        asked = mode.getValue();
      }
      // An integer SRS that shifts by 0 or drops only zero bits (`exact`)
      // rounds nothing, so it leaves the choice to the core's other ops.
      if (op->getNumResults() > 0)
        if (auto vecType =
                mlir::dyn_cast<mlir::VectorType>(op->getResult(0).getType()))
          if (vecType.getElementType().isInteger() && !op->hasAttr("exact") &&
              !mlir::matchPattern(op->getOperand(1), mlir::m_Zero()))
            hasIntegerSRS = true;
    }
    if (name == "aievec.to_bfp16" || name == "aievec.matmul_aie2p_bfp16")
      hasBF16Matmul = true;
    if ((name == "aievec.matmul" || name == "aievec.matmul_aie2p") &&
        op->getNumOperands() > 0)
      if (auto vecType =
              mlir::dyn_cast<mlir::VectorType>(op->getOperand(0).getType()))
        if (vecType.getElementType().isBF16())
          hasBF16Matmul = true;
  }
};

/// What the ops of `body` (a core, or the function it is lowered to) and of
/// the functions it calls in `device`, transitively, ask of its modes.
inline CoreRounding scanCoreRounding(mlir::Operation *body, DeviceOp device) {
  CoreRounding r;
  body->walk([&](mlir::Operation *op) { r.add(op); });
  if (!device)
    return r;
  llvm::SmallVector<mlir::func::FuncOp> worklist;
  llvm::DenseSet<mlir::Operation *> visited;
  auto addCallees = [&](mlir::Operation *root) {
    root->walk([&](mlir::func::CallOp call) {
      auto callee =
          mlir::SymbolTable::lookupNearestSymbolFrom<mlir::func::FuncOp>(
              device, call.getCalleeAttr());
      if (callee && visited.insert(callee).second)
        worklist.push_back(callee);
    });
  };
  addCallees(body);
  while (!worklist.empty()) {
    mlir::func::FuncOp callee = worklist.pop_back_val();
    callee.walk([&](mlir::Operation *op) { r.add(op); });
    addCallees(callee);
  }
  return r;
}

/// The modes of a core on AIE2 and AIE2P, which switch rounding modes only
/// between functions: each body (the core's or a function's) rounds with one
/// mode. A function whose ops ask for another mode than its caller runs in
/// that mode, set at its entry and restored at its returns; one that asks for
/// none runs in its caller's. The core starts in the mode its own ops ask
/// for, else in the one the nearest function asks for, so that no function
/// switches where none has to. Sets `core` to the core's modes, the asked one
/// its entry mode, and adds the functions that switch to `own`, with their
/// modes; fails on a body that asks for two modes.
inline mlir::LogicalResult planCoreRounding(
    mlir::Operation *body, DeviceOp device, CoreRounding &core,
    llvm::MapVector<mlir::func::FuncOp, mlir::arith::RoundingMode> &own) {
  using Mode = std::optional<mlir::arith::RoundingMode>;
  core = scanCoreRounding(body, device);
  core.asked.reset();
  core.conflict = false;
  auto callees = [&](mlir::Operation *scope) {
    llvm::SmallVector<mlir::func::FuncOp> fs;
    if (!device)
      return fs;
    scope->walk([&](mlir::func::CallOp call) {
      if (auto f =
              mlir::SymbolTable::lookupNearestSymbolFrom<mlir::func::FuncOp>(
                  device, call.getCalleeAttr()))
        fs.push_back(f);
    });
    return fs;
  };
  llvm::DenseMap<mlir::Operation *, Mode> asked;
  auto askedBy = [&](mlir::Operation *scope,
                     Mode &mode) -> mlir::LogicalResult {
    if (auto it = asked.find(scope); it != asked.end()) {
      mode = it->second;
      return mlir::success();
    }
    CoreRounding r;
    scope->walk([&](mlir::Operation *op) { r.add(op); });
    if (r.conflict)
      return scope->emitOpError(
          "rounds with more than one rounding mode, but a body rounds with "
          "one: on this target a mode switches only between functions");
    mode = asked[scope] = r.asked;
    return mlir::success();
  };

  // The core's mode: its own ops', else the nearest function's.
  Mode entry;
  if (mlir::failed(askedBy(body, entry)))
    return mlir::failure();
  llvm::SmallVector<mlir::Operation *> level = {body};
  llvm::DenseSet<mlir::Operation *> seen = {body};
  while (!entry && !level.empty()) {
    llvm::SmallVector<mlir::Operation *> next;
    for (mlir::Operation *scope : level)
      for (mlir::func::FuncOp f : callees(scope))
        if (seen.insert(f).second)
          next.push_back(f);
    for (mlir::Operation *f : next) {
      if (mlir::failed(askedBy(f, entry)))
        return mlir::failure();
      if (entry)
        break;
    }
    level = std::move(next);
  }
  if (!entry)
    return mlir::success();
  core.asked = entry;

  // Each function in the mode it is called in, once per mode.
  llvm::SmallVector<std::pair<mlir::func::FuncOp, mlir::arith::RoundingMode>>
      work;
  llvm::DenseSet<std::pair<mlir::Operation *, int>> visited;
  for (mlir::func::FuncOp f : callees(body))
    work.push_back({f, *entry});
  while (!work.empty()) {
    auto [f, caller] = work.pop_back_val();
    if (!visited.insert({f, static_cast<int>(caller)}).second)
      continue;
    Mode mode;
    if (mlir::failed(askedBy(f, mode)))
      return mlir::failure();
    mlir::arith::RoundingMode inside = caller;
    if (mode && *mode != caller) {
      inside = *mode;
      own.insert({f, inside});
    }
    for (mlir::func::FuncOp g : callees(f))
      work.push_back({g, inside});
  }
  return mlir::success();
}

} // namespace xilinx::AIE

#endif // AIE_DIALECT_AIE_TRANSFORMS_AIECOREROUNDING_H
