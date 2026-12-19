//===- AIEFoldEvaluate.h ----------------------------------------*- C++ -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The constant a value evaluates to when some values are fixed (a loop's
// counter at an unrolled iteration, say): each pure op folded on its
// operands' constants, in turn.
//
//===----------------------------------------------------------------------===//

#ifndef AIE_DIALECT_AIE_TRANSFORMS_AIEFOLDEVALUATE_H
#define AIE_DIALECT_AIE_TRANSFORMS_AIEFOLDEVALUATE_H

#include "mlir/IR/Matchers.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/STLFunctionalExtras.h"

namespace xilinx::AIE {

/// The constant `value` evaluates to: `known(value)` where that gives one, a
/// constant, or the fold of a pure single-result op on its operands' constants,
/// evaluated the same way. Null when some value it depends on has none.
inline mlir::Attribute
foldToConstant(mlir::Value value,
               llvm::function_ref<mlir::Attribute(mlir::Value)> known) {
  mlir::Attribute attr = known(value);
  mlir::Operation *def = value.getDefiningOp();
  if (attr || !def || mlir::matchPattern(value, mlir::m_Constant(&attr)))
    return attr;
  if (!mlir::isPure(def) || def->getNumResults() != 1)
    return {};
  llvm::SmallVector<mlir::Attribute> operands;
  for (mlir::Value operand : def->getOperands())
    if (!operands.emplace_back(foldToConstant(operand, known)))
      return {};
  llvm::SmallVector<mlir::OpFoldResult> folded;
  if (mlir::failed(def->fold(operands, folded)) || folded.size() != 1)
    return {};
  if (auto result = llvm::dyn_cast<mlir::Attribute>(folded.front()))
    return result;
  return foldToConstant(llvm::cast<mlir::Value>(folded.front()), known);
}

} // namespace xilinx::AIE

#endif // AIE_DIALECT_AIE_TRANSFORMS_AIEFOLDEVALUATE_H
