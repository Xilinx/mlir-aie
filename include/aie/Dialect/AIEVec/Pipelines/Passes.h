//===- Passes.h - AIE Vector pipeline entry points --------------*- C++ -*-===//
//
// Copyright (C) 2022 Xilinx, Inc.
// Copyright (C) 2022-2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This header file defines prototypes of all AIE vector pipelines.
//
//===----------------------------------------------------------------------===//
#ifndef AIE_DIALECT_AIEVEC_PIPELINES_PASSES_H
#define AIE_DIALECT_AIEVEC_PIPELINES_PASSES_H

#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassOptions.h"

namespace xilinx {
namespace aievec {

// TODO: Create a common base class for all AIEVec pipeline options.

/// Options for the "canonicalize-vector-for-aievec" pipeline.
struct CanonicalizeVectorForAIEVecOptions
    : public mlir::PassPipelineOptions<CanonicalizeVectorForAIEVecOptions> {
  PassOptions::Option<std::string> aieTarget{
      *this, "aie-target",
      llvm::cl::desc(
          "Select AIE version: \"aie\", \"aie2\", \"aie2p\", or \"aie4\". This "
          "will determine the vector size and available operations."),
      llvm::cl::init("aie")};
  PassOptions::Option<bool> enableBF16Emulation{
      *this, "bf16-emulation",
      llvm::cl::desc(
          "Run f32 vector arithmetic on the bf16 datapath: multiplies and "
          "transcendentals take inputs rounded to bf16, sums stay f32."),
      llvm::cl::init(false)};
  PassOptions::Option<bool> contractAfn{
      *this, "contract-afn",
      llvm::cl::desc(
          "AIE4 only: add `afn` to every floating-point vector.contract "
          "before matching, so that bf16 and fp8 contractions may use the "
          "MMAC, which accumulates in hardware order. The MMAC also flushes "
          "subnormals, so it needs aie4-flush-subnormals as well. Ignored "
          "for other targets. Off by default."),
      llvm::cl::init(false)};
};

/// Options for the "lower-vector-to-aievec" pipeline.
struct LowerVectorToAIEVecOptions
    : public mlir::PassPipelineOptions<LowerVectorToAIEVecOptions> {
  PassOptions::Option<std::string> aieTarget{
      *this, "aie-target",
      llvm::cl::desc(
          "Select AIE version: \"aie\", \"aie2\", \"aie2p\", or \"aie4\". This "
          "will determine the vector size and available operations."),
      llvm::cl::init("aie")};
  PassOptions::Option<bool> aie4FlushSubnormals{
      *this, "aie4-flush-subnormals",
      llvm::cl::desc(
          "AIE4 only: accept that native float operations treat subnormal "
          "inputs as zero and return zero for subnormal results, keeping "
          "the sign except in the matrix MAC, which returns +0. Without it, "
          "operations that would flush stay generic."),
      llvm::cl::init(false)};
};

/// Options for the "optimize-aievec" pipeline.
struct OptimizeAIEVecOptions
    : public mlir::PassPipelineOptions<OptimizeAIEVecOptions> {
  PassOptions::Option<std::string> aieTarget{
      *this, "aie-target",
      llvm::cl::desc(
          "Select AIE version: \"aie\", \"aie2\", \"aie2p\", or \"aie4\". This "
          "will determine the vector size and available operations."),
      llvm::cl::init("aie")};
  PassOptions::Option<unsigned> shiftParam{
      *this, "shift",
      llvm::cl::desc("Shift parameter for rounding and saturation"),
      llvm::cl::init(0)};
};

/// Options for the "convert-vector-to-aievec" pipeline.
struct ConvertVectorToAIEVecOptions
    : public mlir::PassPipelineOptions<ConvertVectorToAIEVecOptions> {
  // 'LowerVectorToAIEVec' options
  // TODO: Review the need for these options.
  PassOptions::Option<unsigned> shiftParam{
      *this, "shift",
      llvm::cl::desc("Shift parameter for rounding and saturation"),
      llvm::cl::init(0)};
  PassOptions::Option<unsigned> zeroOffset{
      *this, "zero-offset",
      llvm::cl::desc("Zero offset for indicating the location of zeroes in "
                     "convolution filter (useful for 16x16 scheme)"),
      llvm::cl::init(0)};
  PassOptions::Option<unsigned> dupFactor{
      *this, "dup-actor",
      llvm::cl::desc("Duplication factor for each value in convolution filter "
                     "(useful in 8x8 scheme)"),
      llvm::cl::init(2)};
  PassOptions::Option<std::string> aieTarget{
      *this, "aie-target",
      llvm::cl::desc(
          "Select AIE version: \"aie\", \"aie2\", \"aie2p\", or \"aie4\". This "
          "will determine the vector size and available operations."),
      llvm::cl::init("aie")};
  PassOptions::Option<bool> enableBF16Emulation{
      *this, "bf16-emulation",
      llvm::cl::desc(
          "Run f32 vector arithmetic on the bf16 datapath: multiplies and "
          "transcendentals take inputs rounded to bf16, sums stay f32."),
      llvm::cl::init(false)};
  PassOptions::Option<bool> aie4FlushSubnormals{
      *this, "aie4-flush-subnormals",
      llvm::cl::desc(
          "AIE4 only: accept that native float operations treat subnormal "
          "inputs as zero and return zero for subnormal results, keeping "
          "the sign except in the matrix MAC, which returns +0. Without it, "
          "operations that would flush stay generic."),
      llvm::cl::init(false)};
  PassOptions::Option<bool> contractAfn{
      *this, "contract-afn",
      llvm::cl::desc(
          "AIE4 only: add `afn` to every floating-point vector.contract "
          "before matching, so that bf16 and fp8 contractions may use the "
          "MMAC, which accumulates in hardware order. The MMAC also flushes "
          "subnormals, so it needs aie4-flush-subnormals as well. Ignored "
          "for other targets. Off by default."),
      llvm::cl::init(false)};

  mlir::LogicalResult parseFromString(mlir::StringRef options) {
    auto res = PassPipelineOptions::parseFromString(options);
    if (!failed(res)) {
      lowerOptions.aieTarget = aieTarget;
      lowerOptions.aie4FlushSubnormals = aie4FlushSubnormals;
      canonicalizeOptions.aieTarget = aieTarget;
      canonicalizeOptions.enableBF16Emulation = enableBF16Emulation;
      canonicalizeOptions.contractAfn = contractAfn;
      optimizeOptions.aieTarget = aieTarget;
      optimizeOptions.shiftParam = shiftParam;
    }
    return res;
  }

  const LowerVectorToAIEVecOptions &getLowerVectorToAIEVecOptions() const {
    return lowerOptions;
  }

  const CanonicalizeVectorForAIEVecOptions &
  getCanonicalizeVectorForAIEVecOptions() const {
    return canonicalizeOptions;
  }

  const OptimizeAIEVecOptions &getOptimizeAIEVecOptions() const {
    return optimizeOptions;
  }

private:
  CanonicalizeVectorForAIEVecOptions canonicalizeOptions;
  LowerVectorToAIEVecOptions lowerOptions;
  OptimizeAIEVecOptions optimizeOptions;
};

//===----------------------------------------------------------------------===//
// Building and Registering.
//===----------------------------------------------------------------------===//

/// Adds the "convert-vector-to-aievec" pipeline to the `OpPassManager`. This
/// pipeline takes `Vector` code, transforms it to make it compatible with the
/// selected `AIE` target, lowers it to `AIEVec` dialect, and performs some
/// optimizations based on the target AIE architecture.
void buildConvertVectorToAIEVec(mlir::OpPassManager &pm,
                                const ConvertVectorToAIEVecOptions &options);

void buildCanonicalizeVectorForAIEVec(
    mlir::OpPassManager &pm, const CanonicalizeVectorForAIEVecOptions &options);

void buildLowerVectorToAIEVec(mlir::OpPassManager &pm,
                              const LowerVectorToAIEVecOptions &options);

void buildOptimizeAIEVec(mlir::OpPassManager &pm,
                         const OptimizeAIEVecOptions &options);

/// Register all pipelines for the AIE Vector dialect.
void registerAIEVecPipelines();

/// Create a pass that removes unnecessary Copy operations.
std::unique_ptr<::mlir::Pass> createCopyRemovalPass();

// Create a pass that rewrites the arith dialect to enable the support of
// dynamic sized tensor/memref for the auto-vectorization to CPP flow.
std::unique_ptr<::mlir::Pass> createDynamicSizeNoImplicitBroadcastPass();

// Build a pipeline for CLI access to the pass
// `dynamic-size-no-implicit-broadcast`
void buildDynamicSizeNoImplicitBroadcastPass(mlir::OpPassManager &pm);

/// Create a pass that splits vector.load + aievec.ups chains to reduce shuffle
/// operations for AIE2p targets.
std::unique_ptr<::mlir::Pass> createSplitVectorLoadUpsChainsPass();

/// Create a pass that runs f32 vector arithmetic on the bf16 datapath:
/// multiplies and transcendentals take inputs rounded to bf16, sums stay f32.
std::unique_ptr<::mlir::Pass> createBF16EmulationPass();

/// Create a pass that lowers masked vector operations for AIE4 targets
/// (`aieTarget`); other targets are left untouched.
std::unique_ptr<::mlir::Pass>
createAIE4LowerVectorMasksPass(llvm::StringRef aieTarget);

} // namespace aievec
} // namespace xilinx

#endif // AIE_DIALECT_AIEVEC_PIPELINES_PASSES_H
