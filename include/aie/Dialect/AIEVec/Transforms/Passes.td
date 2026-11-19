//===-- Passes.td - AIE vector pass definition file --------*- tablegen -*-===//
//
// Copyright (C) 2022 Xilinx, Inc.
// Copyright (C) 2022-2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
// This file contains definitions for passes within the AIEVec/ directory.
//===----------------------------------------------------------------------===//

#ifndef AIE_DIALECT_AIEVEC_TRANSFORMS_PASSES
#define AIE_DIALECT_AIEVEC_TRANSFORMS_PASSES

include "mlir/Pass/PassBase.td"

def SplitVectorLoadUpsChains : Pass<"aievec-split-load-ups-chains"> {
  let summary = "Split 1024-bit vector loads and stores whose halves are "
                "widened or narrowed separately";
  let description = [{
    On AIE2P, splits a 1024-bit vector access into two 512-bit accesses when
    the value is only used, or produced, one half at a time:
    - vector.load feeding aievec.ups (v64i16 -> v64i32);
    - aievec.srs (v64i32 -> v64i16) feeding vector.store;
    - vector.load of v64bf16 feeding only the LHS of bf16 8x8x8
      aievec.matmul_aie2p ops, whose lowering widens the LHS in two halves.
    Each half then gets its own memory access instead of being extracted from
    the full-width value with shuffles.
  }];
  let constructor = "xilinx::aievec::createSplitVectorLoadUpsChainsPass()";
  let dependentDialects = ["mlir::vector::VectorDialect",
                           "mlir::arith::ArithDialect",
                           "mlir::memref::MemRefDialect",
                           "mlir::affine::AffineDialect",
                           "xilinx::aievec::AIEVecDialect"];
}

def AIE4LowerVectorMasks : Pass<"aievec-aie4-lower-vector-masks"> {
  let summary = "Lower masked vector operations to AIE4 code that accesses "
                "only the active lanes";
  let description = [{
    AIE4 vector loads and stores access every lane; no instruction
    predicates a memory access by lane. On AIE4 targets (`aie-target`, default `aie4`) this pass lowers
    masked `vector.transfer_read`/`vector.transfer_write` (inside or outside
    `vector.mask`), `vector.maskedload`/`vector.maskedstore`, masked
    `vector.reduction` and 1-D `vector.multi_reduction`, and
    `vector.create_mask`, for fixed 1-D vectors of at most 64 lanes:
    - A memory access uses one vector load or store when every lane is active
      and the address is provably aligned, and otherwise loads or stores each
      active lane on its own. The alignment proof only avoids a backend
      split: an access not known to be aligned is lowered with element
      alignment, which the backend splits into per-lane accesses anyway. Inactive lanes are never accessed. Transfers
      that may run out of bounds also clip their lanes to the memref.
    - A masked reduction selects the reduction identity into inactive lanes.
    - `vector.create_mask` becomes scalar arithmetic on a packed lane mask.
    Other masked operations are left unchanged. `convert-vector-to-aievec`
    runs this pass first for AIE4 targets, before canonicalization can mark
    masked transfers in bounds. Other targets are left untouched.
  }];
  let constructor = "xilinx::aievec::createAIE4LowerVectorMasksPass()";
  let dependentDialects = ["mlir::arith::ArithDialect",
                           "mlir::memref::MemRefDialect",
                           "mlir::scf::SCFDialect",
                           "mlir::vector::VectorDialect"];
}

def AIEVecGrantContractAfn : Pass<"aievec-grant-contract-afn"> {
  let summary =
      "Add `afn` to the fastmath flags of floating-point vector.contract ops";
  let description = [{
    Adds `afn` to the fastmath flags of every `vector.contract` whose lhs
    and rhs are both `arith.extf` from bf16 or f8E4M3FN (the floating-point
    MMAC formats), keeping the flags it already has. Other contractions,
    integer ones included, are left alone.

    The AIE4 conversion treats `afn` on a floating-point contraction as an
    opt-in to the MMAC hardware reduction order and rounding (see
    `aievec.aie4.matmul`); the MMAC also needs the `aie4-flush-subnormals`
    conversion option for its subnormal handling. This is an AIE4
    lowering convention; `afn` does not generally permit reassociation.
    This pass records that opt-in in the IR for sources that cannot
    annotate their contractions directly.

    Off by default. For AIE4 targets, the `contract-afn` option of the
    `canonicalize-vector-for-aievec` and `convert-vector-to-aievec`
    pipelines runs it first.
  }];
  let dependentDialects = ["mlir::arith::ArithDialect",
                           "mlir::vector::VectorDialect"];
}

#endif // AIE_DIALECT_AIEVEC_TRANSFORMS_PASSES
