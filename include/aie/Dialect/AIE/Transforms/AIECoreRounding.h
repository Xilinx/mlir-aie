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

} // namespace xilinx::AIE

#endif // AIE_DIALECT_AIE_TRANSFORMS_AIECOREROUNDING_H
