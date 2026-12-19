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
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLFunctionalExtras.h"

namespace xilinx::AIE {

namespace detail {
/// foldToConstant's walk: each value evaluated once (`cache`), and at most
/// `budget` ops folded in all.
inline mlir::Attribute foldToConstant(
    mlir::Value value, llvm::function_ref<mlir::Attribute(mlir::Value)> known,
    llvm::DenseMap<mlir::Value, mlir::Attribute> &cache, unsigned &budget) {
  if (auto it = cache.find(value); it != cache.end())
    return it->second;
  mlir::Attribute attr = known(value);
  mlir::Operation *def = value.getDefiningOp();
  if (attr || !def || mlir::matchPattern(value, mlir::m_Constant(&attr)))
    return cache[value] = attr;
  if (!mlir::isPure(def) || def->getNumResults() != 1 || budget == 0)
    return {};
  --budget;
  llvm::SmallVector<mlir::Attribute> operands;
  for (mlir::Value operand : def->getOperands())
    if (!operands.emplace_back(foldToConstant(operand, known, cache, budget)))
      return cache[value] = mlir::Attribute();
  llvm::SmallVector<mlir::OpFoldResult> folded;
  if (mlir::failed(def->fold(operands, folded)) || folded.size() != 1)
    return cache[value] = mlir::Attribute();
  if (auto result = llvm::dyn_cast<mlir::Attribute>(folded.front()))
    return cache[value] = result;
  return cache[value] = foldToConstant(llvm::cast<mlir::Value>(folded.front()),
                                       known, cache, budget);
}
} // namespace detail

/// The constant `value` evaluates to: `known(value)` where that gives one, a
/// constant, or the fold of a pure single-result op on its operands' constants,
/// evaluated the same way. Null when some value it depends on has none, or
/// when that takes folding more than `maxFolds` ops.
inline mlir::Attribute
foldToConstant(mlir::Value value,
               llvm::function_ref<mlir::Attribute(mlir::Value)> known,
               unsigned maxFolds = 4096) {
  llvm::DenseMap<mlir::Value, mlir::Attribute> cache;
  return detail::foldToConstant(value, known, cache, maxFolds);
}

} // namespace xilinx::AIE

#endif // AIE_DIALECT_AIE_TRANSFORMS_AIEFOLDEVALUATE_H
