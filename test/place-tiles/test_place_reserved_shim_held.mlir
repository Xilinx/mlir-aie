//===- test_place_reserved_shim_held.mlir ----------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --split-input-file --pass-pipeline='builtin.module(aie-place-tiles,aie.device(aie-objectFifo-stateful-transform,aie-materialize-bd-chains,aie-substitute-shim-dma-allocations,aie-decompose-large-dma-bd),aie-assign-runtime-sequence-bd-ids)' %s | FileCheck %s
// RUN: aie-opt --split-input-file --pass-pipeline='builtin.module(aie-place-tiles{placer=sa_placer sa-seed=1},aie.device(aie-objectFifo-stateful-transform,aie-materialize-bd-chains,aie-substitute-shim-dma-allocations,aie-decompose-large-dma-bd),aie-assign-runtime-sequence-bd-ids)' %s | FileCheck %s
// RUN: aie-opt --split-input-file --pass-pipeline='builtin.module(aie-place-tiles{placer=sa_placer sa-seed=2},aie.device(aie-objectFifo-stateful-transform,aie-materialize-bd-chains,aie-substitute-shim-dma-allocations,aie-decompose-large-dma-bd),aie-assign-runtime-sequence-bd-ids)' %s | FileCheck %s
// RUN: aie-opt --split-input-file --pass-pipeline='builtin.module(aie-place-tiles{placer=sa_placer sa-seed=3},aie.device(aie-objectFifo-stateful-transform,aie-materialize-bd-chains,aie-substitute-shim-dma-allocations,aie-decompose-large-dma-bd),aie-assign-runtime-sequence-bd-ids)' %s | FileCheck %s
// RUN: aie-opt --split-input-file --pass-pipeline='builtin.module(aie-place-tiles{placer=sa_placer sa-seed=7},aie.device(aie-objectFifo-stateful-transform,aie-materialize-bd-chains,aie-substitute-shim-dma-allocations,aie-decompose-large-dma-bd),aie-assign-runtime-sequence-bd-ids)' %s | FileCheck %s

// Reserved ids hold where BD assignment holds them, and no further, under the
// sequential placer and SA (seeds 1, 2, 3, 7), each design placed and lowered
// through runtime-sequence BD assignment.

// A shim's sequence reserves ids 0..1 for all of it and, nested, again for a
// span: BD assignment takes the nested one, so the shim is not short on its
// own (it was refused on every tile), and its task gets id 2.
// CHECK-LABEL: module @nested
// CHECK: aie.dma_bd(%arg0 : memref<64xi32> offset = 0 len = 64) {bd_id = 2 : i32}
module @nested {
  aie.device(npu2_1col) {
    %core = aie.logical_tile<CoreTile>(?, ?)
    %feed = aie.logical_tile<ShimNOCTile>(?, ?)
    aie.objectfifo @out(%core, {%feed}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.core(%core) {
      %1 = aie.objectfifo.acquire @out(Produce, 1) : memref<64xi32>
      aie.objectfifo.release @out(Produce, 1)
      aie.end
    }
    aie.runtime_sequence(%b: memref<64xi32>) {
      aiex.reserve_bd_ids(%feed) [0, 1]
      aiex.reserve_bd_ids(%feed) [0, 1]
      aiex.release_bd_ids(%feed) [0, 1]
      %t = aiex.dma_configure_task_for @out {
        aie.dma_bd(%b : memref<64xi32> offset = 0 len = 64)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t)
      aiex.dma_await_task(%t)
    }
  }
}
