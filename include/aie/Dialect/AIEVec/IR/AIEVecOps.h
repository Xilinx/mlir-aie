//===- AIEVecOps.h - AIE Vector Dialect and Operations ----------*- C++ -*-===//
//
// Copyright (C) 2022-2024 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
// This file defines the AIE vector dialect and the operations.
//===----------------------------------------------------------------------===//

#ifndef AIE_DIALECT_AIEVEC_IR_AIEVECOPS_H
#define AIE_DIALECT_AIEVEC_IR_AIEVECOPS_H

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "aie/Dialect/AIEVec/IR/AIEVecEnums.h.inc"
#define GET_ATTRDEF_CLASSES
#include "aie/Dialect/AIEVec/IR/AIEVecAttributes.h.inc"

#include "AIEVecDialect.h"

#include "aie/Dialect/XLLVM/AIE4CtrlRegResources.h"
#include "aie/Dialect/XLLVM/AIE4MatrixState.h"

#define GET_OP_CLASSES
#include "aie/Dialect/AIEVec/IR/AIEVecOps.h.inc"

namespace xilinx::aievec {
/// Row limit for the unrolled matmul lowering, which keeps M accumulator
/// rows live. Larger contractions remain generic; larger matmuls are rejected.
inline constexpr int64_t kAIE4MatMulMaxRows = 64;

/// Build the matrix_region of row MMACs that aievec.aie4.matmul expands to.
AIE4MatrixRegionOp buildAIE4MatMulRegion(mlir::OpBuilder &b, mlir::Location loc,
                                         mlir::Value lhs, mlir::Value rhs,
                                         mlir::Value acc,
                                         mlir::BoolAttr lhsSigned,
                                         mlir::BoolAttr rhsSigned);

/// True for the flat AIEVec matrix ops and the XLLVM staging, commit and MMAC
/// intrinsics, which use matrix state that persists between operations.
bool isAIE4FlatMatrixStateOp(mlir::Operation *op);

/// The scope in which the matrix state of `op` is tracked: the first proper
/// ancestor that is an aie.core, a FunctionOpInterface or IsIsolatedFromAbove,
/// skipping aie.device and builtin.module. nullptr if there is none.
mlir::Operation *getAIE4ExecutionScope(mlir::Operation *op);

/// The first call under `scope` that transitively reaches a flat matrix-state
/// op, or nullptr. Only callees that resolve to a body are followed.
mlir::Operation *findAIE4FlatMatrixStateCall(mlir::Operation *scope);

/// True if the nearest isolated-from-above ancestor of `op` (its execution
/// scope) holds an operation that reads or writes the AIE4 staging or active
/// matrix outside a matrix_region: aievec.aie4.stage, commit, mmac_active or
/// the XLLVM staging, commit and MMAC intrinsics. A matmul or matrix_region
/// there would stage its own tile and replace the matrix those ops rely on.
bool hasAIE4FlatMatrixState(mlir::Operation *op);
} // namespace xilinx::aievec

#endif // AIE_DIALECT_AIEVEC_IR_AIEVECOPS_H
