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

// -----

// %s0 reserves ids 9..15 for the rest of the sequence, which meets %s2's
// pinned id 13 on (0, 0). SA's initial pick gave (1, 0) to %s1 and refused
// %s0 by name; %s0 now starts on (0, 0), its shortfall penalized, and the
// anneal moves it to (1, 0).
// CHECK-LABEL: module @sa_initial
// CHECK-COUNT-3: aie.shim_dma_allocation
module @sa_initial {
  aie.device(npu2_2col) {
    %c0 = aie.logical_tile<CoreTile>(?, ?)
    %c1 = aie.logical_tile<CoreTile>(?, ?)
    %c2 = aie.logical_tile<CoreTile>(?, ?)
    %s0 = aie.logical_tile<ShimNOCTile>(?, ?)
    %s1 = aie.logical_tile<ShimNOCTile>(?, ?)
    %s2 = aie.logical_tile<ShimNOCTile>(0, 0)
    aie.objectfifo @f0(%c0, {%s0}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo @f1(%s1, {%c1}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo @f2(%s2, {%c2}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.core(%c0) {
      %0 = aie.objectfifo.acquire @f0(Produce, 1) : memref<64xi32>
      aie.objectfifo.release @f0(Produce, 1)
      aie.end
    }
    aie.core(%c1) {
      %0 = aie.objectfifo.acquire @f1(Consume, 1) : memref<64xi32>
      aie.objectfifo.release @f1(Consume, 1)
      aie.end
    }
    aie.core(%c2) {
      %0 = aie.objectfifo.acquire @f2(Consume, 1) : memref<64xi32>
      aie.objectfifo.release @f2(Consume, 1)
      aie.end
    }
    aie.runtime_sequence(%b: memref<4096xi32>) {
      %t2_0 = aiex.dma_configure_task_for @f2 {
        aie.dma_bd(%b : memref<4096xi32> offset = 0 len = 64) {bd_id = 13 : i32}
        aie.next_bd ^bb1
    ^bb1:
        aie.dma_bd(%b : memref<4096xi32> offset = 64 len = 64)
        aie.next_bd ^bb2
    ^bb2:
        aie.dma_bd(%b : memref<4096xi32> offset = 128 len = 64)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t2_0)
      %t0_0 = aiex.dma_configure_task_for @f0 {
        aie.dma_bd(%b : memref<4096xi32> offset = 0 len = 64)
        aie.next_bd ^bb1
    ^bb1:
        aie.dma_bd(%b : memref<4096xi32> offset = 64 len = 64)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t0_0)
      aiex.reserve_bd_ids(%s1) [9, 10]
      %t1_0 = aiex.dma_configure_task_for @f1 {
        aie.dma_bd(%b : memref<4096xi32> offset = 0 len = 64)
        aie.next_bd ^bb1
    ^bb1:
        aie.dma_bd(%b : memref<4096xi32> offset = 64 len = 64)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t1_0)
      aiex.release_bd_ids(%s1) [9, 10]
      %t1_1 = aiex.dma_configure_task_for @f1 {
        aie.dma_bd(%b : memref<4096xi32> offset = 0 len = 64)
        aie.next_bd ^bb1
    ^bb1:
        aie.dma_bd(%b : memref<4096xi32> offset = 64 len = 64)
        aie.next_bd ^bb2
    ^bb2:
        aie.dma_bd(%b : memref<4096xi32> offset = 128 len = 64)
        aie.next_bd ^bb3
    ^bb3:
        aie.dma_bd(%b : memref<4096xi32> offset = 192 len = 64)
        aie.next_bd ^bb4
    ^bb4:
        aie.dma_bd(%b : memref<4096xi32> offset = 256 len = 64)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t1_1)
      aiex.dma_await_task(%t1_0)
      aiex.reserve_bd_ids(%s0) [9, 10, 11, 12, 13, 14, 15]
      aiex.dma_await_task(%t0_0)
      aiex.dma_await_task(%t1_1)
      aiex.dma_await_task(%t2_0)
    }
  }
}

// -----

// Two tasks on @in's channel: the await of %t2 retires %t1's token, so %t2
// keeps id 1 until %t1's await, and %other's reservation of id 1 meets it on
// a shared shim. The shims go apart (both shim tiles declared), where %other
// joined %feed and BD assignment refused the reservation.
// CHECK-LABEL: module @queued
// CHECK-DAG: aie.tile(0, 0)
// CHECK-DAG: aie.tile(1, 0)
module @queued {
  aie.device(npu2_2col) {
    %core = aie.logical_tile<CoreTile>(?, ?)
    %core2 = aie.logical_tile<CoreTile>(?, ?)
    %feed = aie.logical_tile<ShimNOCTile>(?, ?)
    %other = aie.logical_tile<ShimNOCTile>(?, ?)
    aie.objectfifo @in(%feed, {%core}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo @out(%core2, {%other}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.core(%core) {
      %0 = aie.objectfifo.acquire @in(Consume, 1) : memref<64xi32>
      aie.objectfifo.release @in(Consume, 1)
      aie.end
    }
    aie.core(%core2) {
      %0 = aie.objectfifo.acquire @out(Produce, 1) : memref<64xi32>
      aie.objectfifo.release @out(Produce, 1)
      aie.end
    }
    aie.runtime_sequence(%b: memref<64xi32>, %c: memref<64xi32>) {
      %t1 = aiex.dma_configure_task_for @in {
        aie.dma_bd(%b : memref<64xi32> offset = 0 len = 64)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t1)
      %t2 = aiex.dma_configure_task_for @in {
        aie.dma_bd(%b : memref<64xi32> offset = 0 len = 64)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t2)
      aiex.dma_await_task(%t2)
      aiex.reserve_bd_ids(%other) [1]
      aiex.release_bd_ids(%other) [1]
      %u = aiex.dma_configure_task_for @out {
        aie.dma_bd(%c : memref<64xi32> offset = 0 len = 64)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%u)
      aiex.dma_await_task(%u)
      aiex.dma_await_task(%t1)
    }
  }
}

// -----

// %s0 reserves ids 3..8 for the whole sequence and %s1 ids 1..4 for a span:
// on one tile BD assignment nests the second in the first, as it does one
// shim's own, so the shims share the column's one shim tile (they were
// refused as short of 3 and 4) and %t1 gets id 0.
// CHECK-LABEL: module @two_shims_nest
// CHECK: aie.dma_bd(%arg0 : memref<4096xi32> offset = 0 len = 64) {bd_id = 0 : i32}
// CHECK: aie.dma_bd(%arg0 : memref<4096xi32> offset = 0 len = 64) {bd_id = 0 : i32}
module @two_shims_nest {
  aie.device(npu2_1col) {
    %c0 = aie.logical_tile<CoreTile>(?, ?)
    %c1 = aie.logical_tile<CoreTile>(?, ?)
    %s0 = aie.logical_tile<ShimNOCTile>(?, ?)
    %s1 = aie.logical_tile<ShimNOCTile>(?, ?)
    aie.objectfifo @f0(%s0, {%c0}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo @f1(%c1, {%s1}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.core(%c0) {
      %0 = aie.objectfifo.acquire @f0(Consume, 1) : memref<64xi32>
      aie.objectfifo.release @f0(Consume, 1)
      aie.end
    }
    aie.core(%c1) {
      %0 = aie.objectfifo.acquire @f1(Produce, 1) : memref<64xi32>
      aie.objectfifo.release @f1(Produce, 1)
      aie.end
    }
    aie.runtime_sequence(%b: memref<4096xi32>) {
      aiex.reserve_bd_ids(%s0) [3, 4, 5, 6, 7, 8]
      %t0 = aiex.dma_configure_task_for @f0 {
        aie.dma_bd(%b : memref<4096xi32> offset = 0 len = 64)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t0)
      aiex.dma_await_task(%t0)
      aiex.reserve_bd_ids(%s1) [1, 2, 3, 4]
      aiex.release_bd_ids(%s1) [1, 2, 3, 4]
      %t1 = aiex.dma_configure_task_for @f1 {
        aie.dma_bd(%b : memref<4096xi32> offset = 0 len = 64)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t1)
      aiex.dma_await_task(%t1)
    }
  }
}
