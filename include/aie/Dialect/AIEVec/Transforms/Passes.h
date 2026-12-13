//===- Passes.h - AIE Vector Passes -----------------------------*- C++ -*-===//
//
// Copyright (C) 2022 Xilinx, Inc.
// Copyright (C) 2023 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
// Register all the AIE vectorization passes
//===----------------------------------------------------------------------===//

#ifndef AIE_DIALECT_AIEVEC_TRANSFORMS_PASSES_H
#define AIE_DIALECT_AIEVEC_TRANSFORMS_PASSES_H

#include "aie/Dialect/AIEVec/AIE1/IR/AIEVecAIE1Dialect.h"
#include "aie/Dialect/AIEVec/IR/AIEVecDialect.h"

#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassOptions.h"

namespace mlir {

namespace affine {
class AffineDialect;
}

namespace func {
class FuncDialect;
} // end namespace func

namespace arith {
class ArithDialect;
} // end namespace arith

namespace memref {
class MemRefDialect;
} // end namespace memref

namespace scf {
class SCFDialect;
} // end namespace scf

namespace vector {
class VectorDialect;
} // end namespace vector

} // end namespace mlir

//===----------------------------------------------------------------------===//
// Registration
//===----------------------------------------------------------------------===//

namespace mlir {
namespace func {
class FuncOp;
} // namespace func
} // namespace mlir

namespace xilinx {
namespace aievec {

#define GEN_PASS_DECL
#include "aie/Dialect/AIEVec/Transforms/Passes.h.inc"

std::unique_ptr<mlir::Pass> createSplitVectorLoadUpsChainsPass();
// `chains`: the ups, srs and bfp16 matmul lhs chains; `wideLoads`: then
// every other 1024- and 2048-bit load (AIE2P).
std::unique_ptr<mlir::Pass> createSplitVectorLoadUpsChainsPass(bool chains,
                                                               bool wideLoads);

// Lower masked vector operations for AIE4 targets; other targets are left
// untouched. The default target is AIE4.
std::unique_ptr<mlir::Pass> createAIE4LowerVectorMasksPass();
std::unique_ptr<mlir::Pass>
createAIE4LowerVectorMasksPass(llvm::StringRef aieTarget);

/// Store-to-load forwarding and dead store elimination of vector transfers
/// under `root`, as vector::transferOpflowOpt, which also takes a core's lock
/// ops as accesses of the buffers its DMAs read and write at them (see
/// TransferFlowOpt.cpp).
void transferFlowOptAcrossLocks(mlir::RewriterBase &rewriter,
                                mlir::Operation *root);

/// Generate the code for registering passes.
#define GEN_PASS_REGISTRATION
#include "aie/Dialect/AIEVec/Transforms/Passes.h.inc"

} // end namespace aievec
} // end namespace xilinx

#endif // AIE_DIALECT_AIEVEC_TRANSFORMS_PASSES_H
