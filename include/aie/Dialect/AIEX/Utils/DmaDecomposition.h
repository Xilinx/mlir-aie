//===- DmaDecomposition.h -------------------------------------*- C++ -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Decomposition of oversized non-contiguous aiex.npu.dma_memcpy_nd access
// patterns into one or more hardware-legal ND patterns. Shared by the
// aie-decompose-large-dma-bd pass and (after integration) the op verifier.
//
//===----------------------------------------------------------------------===//

#ifndef AIE_DIALECT_AIEX_UTILS_DMADECOMPOSITION_H
#define AIE_DIALECT_AIEX_UTILS_DMADECOMPOSITION_H

#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Operation.h"
#include "mlir/Support/LogicalResult.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"

namespace xilinx::AIE {
class AIETargetModel;
class DMABDOp;
} // namespace xilinx::AIE

namespace xilinx::AIEX {

/// Number of ND addressing dimensions in the NPU DMA instruction encoding
/// (d0..d2 wrap/stride + d3 iteration/repeat).
static constexpr unsigned kNdDmaDims = 4;

/// The most patterns decomposeNdDmaPattern splits one into. Each piece costs a
/// descriptor, or a task and a queue push of its own, so a split past this is
/// refused rather than unrolled into the instruction stream.
static constexpr int64_t kMaxNdDmaPieces = 1024;

/// Innermost-first ND access pattern (d0..d3 / repeat), matching the
/// convention used by verifyStridesWraps and NpuDmaMemcpyNdOp verification.
///
/// A runtime-sequence task BD may give more than kNdDmaDims dimensions, all of
/// the ones past d2 iteration dimensions; decomposeNdDmaPattern reduces it to
/// kNdDmaDims-dimension patterns.
struct NdDmaPattern {
  llvm::SmallVector<int64_t, kNdDmaDims> offsets;
  llvm::SmallVector<int64_t, kNdDmaDims> sizes;
  llvm::SmallVector<int64_t, kNdDmaDims> strides;
  /// Elements added to the address the offsets give. Carries the position of
  /// a pattern peeled off the dimensions past kNdDmaDims, which no dimension
  /// of the peeled pattern can express.
  int64_t baseOffset = 0;
};

/// Returns true when the pattern passes verifyStridesWraps for the given tile
/// and memref element type. Diagnostics are suppressed so callers can probe
/// legality without emitting errors.
bool patternPassesVerification(mlir::Operation *forOp,
                               mlir::BaseMemRefType referencedBufType,
                               const xilinx::AIE::AIETargetModel &tm,
                               int tileCol, int tileRow,
                               const NdDmaPattern &pattern,
                               bool skipTransformationChecks = false);

/// True when the pattern is fully constant, non-contiguous, currently illegal,
/// and decomposeNdDmaPattern would produce at least one legal replacement.
bool isDecomposableNdDmaPattern(mlir::Operation *forOp,
                                mlir::BaseMemRefType referencedBufType,
                                const xilinx::AIE::AIETargetModel &targetModel,
                                int tileCol, int tileRow,
                                llvm::ArrayRef<int64_t> offsetsInnermostFirst,
                                llvm::ArrayRef<int64_t> sizesInnermostFirst,
                                llvm::ArrayRef<int64_t> stridesInnermostFirst);

/// Decompose an illegal pattern into one or more legal sub-patterns that move
/// the same data. Prefers merging contiguous dimensions, then dimension
/// factoring (single-op results); falls back to slicing (multiple ops). Returns
/// failure when no legal decomposition into at most kMaxNdDmaPieces patterns
/// exists.
///
/// A contiguous pattern is illegal only if its iteration dimension (d3) is
/// longer than a BD's, and is sliced along it.
///
/// A pattern with more than kNdDmaDims dimensions drops size-one dimensions
/// past d0, innermost first, merges the iteration dimensions past d2 where one
/// continues the next, and peels any left past d3 into one pattern per index,
/// outermost slowest. Element order is kept; the size of an execution is not,
/// since a dropped dimension can move an iteration dimension inside and a
/// peeled pattern executes a share of the original's.
mlir::FailureOr<llvm::SmallVector<NdDmaPattern>> decomposeNdDmaPattern(
    mlir::Operation *forOp, mlir::BaseMemRefType referencedBufType,
    const NdDmaPattern &pattern, const xilinx::AIE::AIETargetModel &targetModel,
    int tileCol, int tileRow);

/// Drops the unit d3 of a five-entry innermost-first pattern, as the lowering
/// does, moving its offset into d0's. Leaves the pattern as it is and returns
/// false when d0's stride cannot carry that offset.
bool dropUnitD3(llvm::SmallVectorImpl<int64_t> &offsets,
                llvm::SmallVectorImpl<int64_t> &sizes,
                llvm::SmallVectorImpl<int64_t> &strides);

/// How aie-decompose-large-dma-bd splits a runtime task's descriptor.
struct TaskBdDecomposition {
  /// The descriptor lowers as it is.
  bool legal = false;
  /// One pass over the descriptor, less the outer dimensions that only
  /// re-read the same data.
  NdDmaPattern pass;
  /// The legal patterns `pass` splits into; empty when no split fits.
  llvm::SmallVector<NdDmaPattern> pieces;
};

/// Plan the split of `bd`, a runtime task's descriptor, on tile (`tileCol`,
/// `tileRow`). Fails when `bd` has padding or a non-constant offset, length,
/// size or stride, which the pass leaves whole.
mlir::FailureOr<TaskBdDecomposition>
decomposeTaskBdPattern(xilinx::AIE::DMABDOp bd,
                       const xilinx::AIE::AIETargetModel &targetModel,
                       int tileCol, int tileRow);

} // namespace xilinx::AIEX

#endif // AIE_DIALECT_AIEX_UTILS_DMADECOMPOSITION_H
