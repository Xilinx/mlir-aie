/* Copyright (C) 2024 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception */

//===- XLLVMDialect.h - External LLVM (xllvm) dialect --------------C++ -*-===//
//
//===----------------------------------------------------------------------===//
//
// This file defines the XLLVM dialect, containing LLVM intrinsic operations
// for an external LLVM compiler.
//
//===----------------------------------------------------------------------===//

#ifndef AIE_DIALECT_XLLVM_XLLVMDIALECT_H
#define AIE_DIALECT_XLLVM_XLLVMDIALECT_H

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/Dialect/LLVMIR/LLVMAttrs.h"
#include "mlir/Dialect/LLVMIR/LLVMInterfaces.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/IR/TypeSupport.h"
#include "mlir/IR/Types.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Support/ThreadLocalCache.h"
#include "mlir/Transforms/Mem2Reg.h"
#include "llvm/ADT/PointerEmbeddedInt.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Type.h"

// The generated op accessors return these enums, so they come first.
#include "aie/Dialect/XLLVM/IR/XLLVMEnums.h.inc"

#include "aie/Dialect/XLLVM/AIE4CtrlRegResources.h"
#include "aie/Dialect/XLLVM/AIE4MatrixState.h"

#define GET_OP_CLASSES
#include "aie/Dialect/XLLVM/IR/XLLVMOps.h.inc"

#include "aie/Dialect/XLLVM/IR/XLLVMDialect.h.inc"

namespace llvm {

class CallInst;
class IRBuilderBase;
class StringRef;

} // namespace llvm

namespace mlir {

class Operation;

namespace LLVM {
class ModuleTranslation;
} // namespace LLVM

} // namespace mlir

namespace xilinx::xllvm {

llvm::CallInst *createExternalLLVMIntrinsicCall(
    llvm::IRBuilderBase &builder,
    mlir::LLVM::ModuleTranslation &moduleTranslation, mlir::Operation *intrOp,
    llvm::StringRef intrinsicName);

/// Pack the elementwise-multiply conf word: bit 0 zero_acc, bits 2:1 amode,
/// bits 4:3 bmode.
uint32_t encodeAIE4MulConf(bool zeroAcc, AIE4AMode amode, AIE4BMode bmode);

/// As encodeAIE4MulConf, plus signedness bits 8 (RHS) and 9 (LHS).
uint32_t encodeAIE4MacConf(bool zeroAcc, AIE4AMode amode, AIE4BMode bmode,
                           AIE4OperandSign lhsSign, AIE4OperandSign rhsSign);

/// As encodeAIE4MulConf, plus bf16 format bits 5 (X) and 6 (Y); clear selects
/// fp16. Only bf16 x bf16 is exercised: the argument-to-buffer mapping of the
/// mixed forms is unverified.
uint32_t encodeAIE4Bf16FpConf(bool zeroAcc, AIE4AMode amode, AIE4BMode bmode,
                              bool xIsBf16, bool yIsBf16);

/// Pack a dense integer MMAC conf word: bit 0 zero_acc, bit 3 bmode (set for
/// int8x8), bit 8 Z (matrix) signed, bit 9 X (activation) signed.
uint32_t encodeAIE4MmacIntConf(bool zeroAcc, AIE4MmacIntPrecision bmode,
                               AIE4OperandSign xSign, AIE4OperandSign zSign);

/// Pack a dense fp8 MMAC configuration word: bit 0 zero_acc and bits 11:10
/// emode (fp8 X-operand NaN processing).
uint32_t encodeAIE4MmacFp8Conf(bool zeroAcc, AIE4MmacFp8EMode emode);

/// bf16 staging uses int8/bf16 data mode with the signedness bit clear.
inline constexpr uint32_t kAIE4IntMModeBf16 = 2;

/// Like `createExternalLLVMIntrinsicCall`, but appends `conf` (encoded from
/// attributes, not operands) as a trailing i32 argument.
llvm::CallInst *
createAIE4ConfIntrinsicCall(llvm::IRBuilderBase &builder,
                            mlir::LLVM::ModuleTranslation &moduleTranslation,
                            mlir::Operation *intrOp,
                            llvm::StringRef intrinsicName, uint32_t conf);

/// Append attributes as trailing i32 arguments, e.g. SRS shift then sign.
/// Operations with no result produce a void call.
llvm::CallInst *createAIE4ConfIntrinsicCall(
    llvm::IRBuilderBase &builder,
    mlir::LLVM::ModuleTranslation &moduleTranslation, mlir::Operation *intrOp,
    llvm::StringRef intrinsicName, llvm::ArrayRef<uint32_t> trailingArgs);

/// Calls llvm.aie4.set.ctrl.reg(reg, value), where `intrOp` supplies the
/// value; the register id comes first.
llvm::CallInst *
createAIE4SetCtrlRegCall(llvm::IRBuilderBase &builder,
                         mlir::LLVM::ModuleTranslation &moduleTranslation,
                         mlir::Operation *intrOp, uint32_t reg);

/// Calls native float min/max/compare through an opaque helper so crFPOrder
/// reads survive optimization; Peano's intrinsics omit that dependency.
llvm::Value *
createAIE4FPOrderIntrinsicCall(llvm::IRBuilderBase &builder,
                               mlir::LLVM::ModuleTranslation &moduleTranslation,
                               mlir::Operation *intrOp,
                               llvm::StringRef intrinsicName, uint32_t opsel);

/// Builds a lane-select call with operands (lhs, rhs, sign, 2, sel, 0).
/// `intrOp` supplies (lhs, rhs, sel); the literals encode VSEL and fporder.
llvm::CallInst *
createAIE4SelIntrinsicCall(llvm::IRBuilderBase &builder,
                           mlir::LLVM::ModuleTranslation &moduleTranslation,
                           mlir::Operation *intrOp,
                           llvm::StringRef intrinsicName, uint32_t sign);

} // namespace xilinx::xllvm

#endif // AIE_DIALECT_XLLVM_XLLVMDIALECT_H
