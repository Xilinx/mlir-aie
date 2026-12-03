//===- test_place_reserved_shim_own_task.mlir ------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: not aie-opt --split-input-file --aie-place-tiles %s 2>&1 | FileCheck %s
// RUN: not aie-opt --split-input-file --aie-place-tiles='placer=sa_placer sa-seed=1' %s 2>&1 | FileCheck %s
// RUN: not aie-opt --split-input-file --aie-place-tiles='placer=sa_placer sa-seed=2' %s 2>&1 | FileCheck %s

// On the column's one shim tile, %t0_0 takes ids 0..2, so %s1's own %t1_0
// takes 3 and 4, which %s1's reservation of 1..4 then needs while %t1_0 runs:
// BD assignment refuses it ("reserves buffer descriptor id 3 ... while an
// earlier transfer may still hold it"), whichever shim holds the id. No
// other shim's task meets the reservation, yet the placer refuses by name
// rather than place the shims for BD assignment to fail. %s1 alone would
// hold id 1 when it reserves, so it clashes with itself: both placers name
// it, in those words, whichever shim they were placing when they refused.
// CHECK: error: its runtime sequence reserves buffer descriptor ids that its own transfers or reservations still hold on (0, 0), where ids 1..4 are reserved by @sequence
// CHECK-NEXT: %s1 = aie.logical_tile<ShimNOCTile>
module @own_task {
  aie.device(npu2_1col) {
    %c0 = aie.logical_tile<CoreTile>(?, ?)
    %c1 = aie.logical_tile<CoreTile>(?, ?)
    %s0 = aie.logical_tile<ShimNOCTile>(?, ?)
    %s1 = aie.logical_tile<ShimNOCTile>(?, ?)
    aie.objectfifo @f0(%s0, {%c0}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo @f1(%s1, {%c1}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.core(%c0) {
      %0 = aie.objectfifo.acquire @f0(Consume, 1) : memref<64xi32>
      aie.objectfifo.release @f0(Consume, 1)
      aie.end
    }
    aie.core(%c1) {
      %0 = aie.objectfifo.acquire @f1(Consume, 1) : memref<64xi32>
      aie.objectfifo.release @f1(Consume, 1)
      aie.end
    }
    aie.runtime_sequence(%b: memref<4096xi32>) {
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
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t1_1)
      aiex.dma_await_task(%t1_1)
      %t0_0 = aiex.dma_configure_task_for @f0 {
        aie.dma_bd(%b : memref<4096xi32> offset = 0 len = 64)
        aie.next_bd ^bb1
    ^bb1:
        aie.dma_bd(%b : memref<4096xi32> offset = 64 len = 64)
        aie.next_bd ^bb2
    ^bb2:
        aie.dma_bd(%b : memref<4096xi32> offset = 128 len = 64)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t0_0)
      %t1_0 = aiex.dma_configure_task_for @f1 {
        aie.dma_bd(%b : memref<4096xi32> offset = 0 len = 64)
        aie.next_bd ^bb1
    ^bb1:
        aie.dma_bd(%b : memref<4096xi32> offset = 64 len = 64)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t1_0)
      aiex.dma_await_task(%t0_0)
      aiex.reserve_bd_ids(%s1) [1, 2, 3, 4]
      aiex.dma_await_task(%t1_0)
      aiex.release_bd_ids(%s1) [1, 2, 3, 4]
    }
  }
}

// -----

// On two columns %s1 can sit alone, and there its own %t1_0 holds id 1 when
// its reservation of 1..4 opens: it clashes with itself, wherever placed,
// and the error says so rather than that the tile is short.
// CHECK: error: its runtime sequence reserves buffer descriptor ids that its own transfers or reservations still hold on ({{[01]}}, 0), where ids 1..4 are reserved by @sequence
// CHECK-NEXT: %s1 = aie.logical_tile<ShimNOCTile>
module @own_task_2col {
  aie.device(npu2_2col) {
    %c0 = aie.logical_tile<CoreTile>(?, ?)
    %c1 = aie.logical_tile<CoreTile>(?, ?)
    %s0 = aie.logical_tile<ShimNOCTile>(?, ?)
    %s1 = aie.logical_tile<ShimNOCTile>(?, ?)
    aie.objectfifo @f0(%s0, {%c0}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo @f1(%s1, {%c1}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.core(%c0) {
      %0 = aie.objectfifo.acquire @f0(Consume, 1) : memref<64xi32>
      aie.objectfifo.release @f0(Consume, 1)
      aie.end
    }
    aie.core(%c1) {
      %0 = aie.objectfifo.acquire @f1(Consume, 1) : memref<64xi32>
      aie.objectfifo.release @f1(Consume, 1)
      aie.end
    }
    aie.runtime_sequence(%b: memref<4096xi32>) {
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
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t1_1)
      aiex.dma_await_task(%t1_1)
      %t0_0 = aiex.dma_configure_task_for @f0 {
        aie.dma_bd(%b : memref<4096xi32> offset = 0 len = 64)
        aie.next_bd ^bb1
    ^bb1:
        aie.dma_bd(%b : memref<4096xi32> offset = 64 len = 64)
        aie.next_bd ^bb2
    ^bb2:
        aie.dma_bd(%b : memref<4096xi32> offset = 128 len = 64)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t0_0)
      %t1_0 = aiex.dma_configure_task_for @f1 {
        aie.dma_bd(%b : memref<4096xi32> offset = 0 len = 64)
        aie.next_bd ^bb1
    ^bb1:
        aie.dma_bd(%b : memref<4096xi32> offset = 64 len = 64)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t1_0)
      aiex.dma_await_task(%t0_0)
      aiex.reserve_bd_ids(%s1) [1, 2, 3, 4]
      aiex.dma_await_task(%t1_0)
      aiex.release_bd_ids(%s1) [1, 2, 3, 4]
    }
  }
}
