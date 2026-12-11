//===- AIE4StatedModes.h - AIE4 stated rounding/saturation ------*- C++ -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The AIE4 ops that state the crRnd or crSat value they need. Core lowering
// writes the stated values at core entry and drops the statements;
// convert-aievec-to-llvm rejects any that remain. The mode convention is
// explained in AIECoreToStandard.cpp.
//
//===----------------------------------------------------------------------===//

#ifndef AIE_DIALECT_AIEVEC_IR_AIE4STATEDMODES_H
#define AIE_DIALECT_AIEVEC_IR_AIE4STATEDMODES_H

#include "aie/Dialect/AIEVec/IR/AIEVecOps.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/TypeUtilities.h"

#include "llvm/ADT/Twine.h"

#include <optional>
#include <string>

namespace xilinx::aievec {

inline std::string describeAIE4Rnd(int32_t mode) {
  return ("crRnd = " + llvm::Twine(mode) + " (" +
          stringifyAIE4RoundingMode(static_cast<AIE4RoundingMode>(mode)) + ")")
      .str();
}

inline std::string describeAIE4Sat(int32_t mode) {
  return ("crSat = " + llvm::Twine(mode) + " (" +
          stringifyAIE4SaturationMode(static_cast<AIE4SaturationMode>(mode)) +
          ")")
      .str();
}

/// The crRnd value `op` states, if any. An arith.truncf to bf16/f16 that names
/// to_nearest_even states crRnd = 12: Peano narrows to these types with a
/// crRnd-reading conversion. Without a rounding mode it reads crRnd.
inline std::optional<int32_t> getAIE4StatedRnd(mlir::Operation *op) {
  std::optional<AIE4RoundingMode> mode;
  if (auto srs = llvm::dyn_cast<AIE4SRSOp>(op)) {
    mode = srs.getRounding();
  } else if (auto conv = llvm::dyn_cast<AIE4ConvF32I32Op>(op)) {
    mode = conv.getRounding();
  } else if (auto trunc = llvm::dyn_cast<mlir::arith::TruncFOp>(op)) {
    mlir::Type elemTy = mlir::getElementTypeOrSelf(trunc.getType());
    if ((elemTy.isBF16() || elemTy.isF16()) &&
        trunc.getRoundingmode() == mlir::arith::RoundingMode::to_nearest_even)
      mode = AIE4RoundingMode::ConvEven;
  }
  if (!mode)
    return std::nullopt;
  return static_cast<int32_t>(*mode);
}

/// The crSat value `op` states, if any.
inline std::optional<int32_t> getAIE4StatedSat(mlir::Operation *op) {
  if (auto srs = llvm::dyn_cast<AIE4SRSOp>(op))
    if (std::optional<AIE4SaturationMode> mode = srs.getSaturation())
      return static_cast<int32_t>(*mode);
  return std::nullopt;
}

inline bool statesAIE4Modes(mlir::Operation *op) {
  return getAIE4StatedRnd(op) || getAIE4StatedSat(op);
}

/// Drop the modes `op` states, if any, so that it reads the current crRnd and
/// crSat. Removes what getAIE4StatedRnd and getAIE4StatedSat report.
inline void dropAIE4StatedModes(mlir::Operation *op) {
  if (auto srs = llvm::dyn_cast<AIE4SRSOp>(op)) {
    srs.removeRoundingAttr();
    srs.removeSaturationAttr();
  } else if (auto conv = llvm::dyn_cast<AIE4ConvF32I32Op>(op)) {
    conv.removeRoundingAttr();
  } else if (auto trunc = llvm::dyn_cast<mlir::arith::TruncFOp>(op)) {
    if (getAIE4StatedRnd(op))
      trunc.removeRoundingmodeAttr();
  }
}

} // namespace xilinx::aievec

#endif // AIE_DIALECT_AIEVEC_IR_AIE4STATEDMODES_H
