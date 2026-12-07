//===- AIEVecToLLVM.h - AIEVec to LLVM dialect conversion -------*- C++ -*-===//
//
// Copyright (C) 2022 Xilinx, Inc.
// Copyright (C) 2022-2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef AIE_CONVERSION_AIEVECTOLLVM_AIEVECTOLLVM_H
#define AIE_CONVERSION_AIEVECTOLLVM_AIEVECTOLLVM_H

#include "aie/Dialect/AIEVec/Utils/TargetInfo.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include <memory>

namespace mlir {
class LLVMTypeConverter;
class RewritePatternSet;
class ModuleOp;
} // namespace mlir

namespace xilinx {
namespace aievec {

enum class Aie2Fp32Emulation : uint32_t;

/// `aie4FlushSubnormals` lets AIE4 use INV and INVSQRT, which flush
/// subnormals.
void populateAIEVecToLLVMConversionPatterns(
    mlir::LLVMTypeConverter &converter, mlir::RewritePatternSet &patterns,
    Aie2Fp32Emulation aie2Fp32EmulationOption, AIEVecTargetInfo aieTarget,
    bool aie4FlushSubnormals = false);

void populateAIEVecToLLVMCommonConversionPatterns(
    mlir::LLVMTypeConverter &converter, mlir::RewritePatternSet &patterns);

void populateAIEVecToLLVMAIE2ConversionPatterns(
    mlir::LLVMTypeConverter &converter, mlir::RewritePatternSet &patterns);

void populateAIEVecToLLVMAIE2pConversionPatterns(
    mlir::LLVMTypeConverter &converter, mlir::RewritePatternSet &patterns);

void populateAIEVecToLLVMAIE4ConversionPatterns(
    mlir::LLVMTypeConverter &converter, mlir::RewritePatternSet &patterns,
    bool flushSubnormals);

std::unique_ptr<mlir::OperationPass<mlir::ModuleOp>>
createConvertAIEVecToLLVMPass();
} // namespace aievec

// Forward declare options struct from generated code (in xilinx:: namespace)
struct ConvertAIEVecToLLVMOptions;

namespace aievec {
std::unique_ptr<mlir::OperationPass<mlir::ModuleOp>>
createConvertAIEVecToLLVMPass(
    const xilinx::ConvertAIEVecToLLVMOptions &options);
} // namespace aievec
} // namespace xilinx

#endif // AIE_CONVERSION_AIEVECTOLLVM_AIEVECTOLLVM_H
