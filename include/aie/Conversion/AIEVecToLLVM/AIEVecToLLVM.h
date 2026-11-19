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
#include <optional>

namespace mlir {
class LLVMTypeConverter;
class RewritePatternSet;
class ConversionTarget;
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

/// Make illegal the arith ops that the AIE4 patterns claim.
void configureAIEVecToLLVMAIE4Legalizations(mlir::ConversionTarget &target);

/// The crRnd / crSat values that `aie4-assume-modes` states for functions
/// without `aie4.entry_modes`.
struct AIE4AssumedModes {
  std::optional<int32_t> rnd, sat;
};

/// Parse `rnd:<n>` and/or `sat:<n>`, comma-separated. Errors are reported on
/// `module`.
mlir::FailureOr<AIE4AssumedModes> parseAIE4AssumeModes(llvm::StringRef spec,
                                                       mlir::ModuleOp module);

/// Check every op that states a mode (aievec.aie4.srs, a rounding
/// aievec.aie4.conv_f32_i32) against the `aie4.entry_modes` of its function,
/// or, for a function without it, against `assumed`. An assumption also
/// requires that no function reaching the op may write the modes.
mlir::LogicalResult verifyAIE4StatedModes(mlir::ModuleOp module,
                                          const AIE4AssumedModes &assumed);

/// Lower the AIE4 matrix staging, commit and row MMAC ops to XLLVM. Run
/// expandAIE4MatMulOps and expandAIE4MatrixRegionOps first.
void populateAIEVecToLLVMAIE4MmacPatterns(mlir::LLVMTypeConverter &converter,
                                          mlir::RewritePatternSet &patterns);

/// Rewrite every aievec.aie4.matmul under `root` into an
/// aievec.aie4.matrix_region of row MMACs.
mlir::LogicalResult expandAIE4MatMulOps(mlir::Operation *root);

std::unique_ptr<mlir::OperationPass<mlir::ModuleOp>>
createAIEVecAIE4ExpandMatMulPass();

/// Rewrite every aievec.aie4.matrix_region under `root` into 32 stage ops,
/// a commit and the inlined body with mmac -> mmac_active.
mlir::LogicalResult expandAIE4MatrixRegionOps(mlir::Operation *root);

std::unique_ptr<mlir::OperationPass<mlir::ModuleOp>>
createAIEVecAIE4ExpandMatrixRegionPass();

/// Check the staging provenance of the flat AIE4 matrix-state ops in
/// `scope`, an execution scope (see aievec-aie4-check-staging). Findings
/// are errors, or warnings if `strict` is false; returns failure if there
/// was an error.
mlir::LogicalResult checkAIE4FlatStaging(mlir::Operation *scope,
                                         bool strict = true);

std::unique_ptr<mlir::Pass> createAIEVecAIE4CheckStagingPass();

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
