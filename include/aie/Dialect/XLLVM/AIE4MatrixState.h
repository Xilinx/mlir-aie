/* Copyright (C) 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception */

//===- AIE4MatrixState.h - AIE4 MMAC matrix-state op traits --------C++ -*-===//
//
// Classify access to staging (za) and the active matrix (zb) in both dialects,
// and in direct calls to the LLVM intrinsics the XLLVM ops lower to.
// Header-only traits let AIEVec recognize XLLVM writers without linking XLLVM.
//
//===----------------------------------------------------------------------===//

#ifndef AIE_DIALECT_XLLVM_AIE4MATRIXSTATE_H
#define AIE_DIALECT_XLLVM_AIE4MATRIXSTATE_H

#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/SymbolTable.h"

#include "llvm/ADT/StringSwitch.h"

namespace xilinx::xllvm {

/// Marks an operation that writes one or more za staging chunks.
template <typename ConcreteType>
class AIE4StagingWriter
    : public mlir::OpTrait::TraitBase<ConcreteType, AIE4StagingWriter> {};

/// Marks an operation that copies staging to the active matrix.
template <typename ConcreteType>
class AIE4MatrixCommit
    : public mlir::OpTrait::TraitBase<ConcreteType, AIE4MatrixCommit> {};

/// Marks an operation that reads the active matrix.
template <typename ConcreteType>
class AIE4MatrixReader
    : public mlir::OpTrait::TraitBase<ConcreteType, AIE4MatrixReader> {};

/// How an operation accesses staging and the active matrix. `Other` is a
/// staging or matrix intrinsic without a modelled effect: it counts as matrix
/// state but clobbers both.
enum class AIE4MatrixAccess { None, StagingWrite, Commit, Read, Other };

/// The matrix-state access of the LLVM intrinsic `name`. The names the XLLVM
/// ops lower to get their precise effect; the rest of each family (MX,
/// sparse and load-from-memory variants) gets `Other`.
inline AIE4MatrixAccess getAIE4MatrixIntrinsicAccess(llvm::StringRef name) {
  AIE4MatrixAccess known = llvm::StringSwitch<AIE4MatrixAccess>(name)
                               .Cases({"llvm.aie4.insert.staging.bf16.I1024",
                                       "llvm.aie4.insert.staging.int.I1024",
                                       "llvm.aie4.insert.staging.fp8.I1024"},
                                      AIE4MatrixAccess::StagingWrite)
                               .Cases({"llvm.aie4.staging.to.matrix.I32768",
                                       "llvm.aie4.staging.to.matrix.I4.I32768",
                                       "llvm.aie4.staging.to.matrix.FP32768"},
                                      AIE4MatrixAccess::Commit)
                               .Cases({"llvm.aie4.bf16.I512.ACC2048.mmac",
                                       "llvm.aie4.I512.ACC2048.mmac",
                                       "llvm.aie4.fp8.I512.ACC2048.mmac"},
                                      AIE4MatrixAccess::Read)
                               .Default(AIE4MatrixAccess::None);
  if (known != AIE4MatrixAccess::None)
    return known;
  if (name.starts_with("llvm.aie4.insert.staging.") ||
      name.starts_with("llvm.aie4.load.staging.") ||
      name.starts_with("llvm.aie4.staging.to.matrix.") ||
      (name.starts_with("llvm.aie4.") && name.ends_with(".ACC2048.mmac")))
    return AIE4MatrixAccess::Other;
  return AIE4MatrixAccess::None;
}

/// The matrix-state access of `op`: by trait, or for a func.call, llvm.call
/// or llvm.call_intrinsic by intrinsic name. A func.call or llvm.call counts
/// only if its callee is a declaration or does not resolve; calls to
/// definitions are ordinary calls. Calls are matched by operation name, so
/// this header needs no func or LLVM dialect headers.
inline AIE4MatrixAccess getAIE4MatrixAccess(mlir::Operation *op) {
  if (op->hasTrait<AIE4StagingWriter>())
    return AIE4MatrixAccess::StagingWrite;
  if (op->hasTrait<AIE4MatrixCommit>())
    return AIE4MatrixAccess::Commit;
  if (op->hasTrait<AIE4MatrixReader>())
    return AIE4MatrixAccess::Read;
  if (!op->isRegistered())
    return AIE4MatrixAccess::None;
  llvm::StringRef name = op->getName().getStringRef();
  if (name == "llvm.call_intrinsic") {
    if (auto intrin = op->getAttrOfType<mlir::StringAttr>("intrin"))
      return getAIE4MatrixIntrinsicAccess(intrin.getValue());
    return AIE4MatrixAccess::None;
  }
  if (name != "func.call" && name != "llvm.call")
    return AIE4MatrixAccess::None;
  auto callee = op->getAttrOfType<mlir::FlatSymbolRefAttr>("callee");
  if (!callee)
    return AIE4MatrixAccess::None;
  AIE4MatrixAccess access = getAIE4MatrixIntrinsicAccess(callee.getValue());
  if (access == AIE4MatrixAccess::None)
    return access;
  mlir::Operation *def =
      mlir::SymbolTable::lookupNearestSymbolFrom(op, callee.getAttr());
  if (def && def->getNumRegions() && !def->getRegion(0).empty())
    return AIE4MatrixAccess::None;
  return access;
}

/// True for a staging or active-matrix writer with a modelled effect, in
/// XLLVM, AIEVec or a call.
inline bool isAIE4MatrixStateWriter(mlir::Operation *op) {
  AIE4MatrixAccess access = getAIE4MatrixAccess(op);
  return access == AIE4MatrixAccess::StagingWrite ||
         access == AIE4MatrixAccess::Commit;
}

} // namespace xilinx::xllvm

#endif // AIE_DIALECT_XLLVM_AIE4MATRIXSTATE_H
