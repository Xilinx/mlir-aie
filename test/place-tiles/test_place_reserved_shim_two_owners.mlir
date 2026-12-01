//===- test_place_reserved_shim_two_owners.mlir ----------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: not aie-opt --split-input-file --aie-place-tiles %s 2>&1 | FileCheck %s
// RUN: not aie-opt --split-input-file --aie-place-tiles='placer=sa_placer sa-seed=1' %s 2>&1 | FileCheck %s
// RUN: not aie-opt --split-input-file --aie-place-tiles='placer=sa_placer sa-seed=2' %s 2>&1 | FileCheck %s

// A reservation promises its owner's sequence programs those BD ids itself,
// so two shims holding one id at once on a tile would overwrite each other's
// BDs, whatever BD assignment, which keys reservations by tile, accepts. Both
// placers refuse by name: %s0's ids 3..8 for the whole sequence and %s1's
// 1..4 for a span, where the one column puts them together; and two
// Gather-like feeds pinned to (0, 0), each reserving 0..3 for its sequence.
// Each owner is named by the objectFIFO its shim ends.
// CHECK: error: no ShimNOCTile with DMA channels to spare has the buffer descriptor ids its runtime tasks need beside those reserved there; the nearest is (0, 0), where ids 3..8 are reserved by @sequence for the shim of @f0; ids 1..4 are reserved by @sequence for the shim of @f1{{$}}
// CHECK: error: the buffer descriptor ids its runtime tasks need are not free on (0, 0), where ids 0..3 are reserved by @sequence for the shim of @a; ids 0..3 are reserved by @sequence for the shim of @b{{$}}
module @two_owners_span {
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

// -----

module @two_gathers {
  aie.device(npu2_2col) {
    %c0 = aie.logical_tile<CoreTile>(?, ?)
    %c1 = aie.logical_tile<CoreTile>(?, ?)
    %g0 = aie.logical_tile<ShimNOCTile>(0, 0)
    %g1 = aie.logical_tile<ShimNOCTile>(0, 0)
    aie.objectfifo @a(%g0, {%c0}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo @b(%g1, {%c1}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.core(%c0) {
      %0 = aie.objectfifo.acquire @a(Consume, 1) : memref<64xi32>
      aie.objectfifo.release @a(Consume, 1)
      aie.end
    }
    aie.core(%c1) {
      %0 = aie.objectfifo.acquire @b(Consume, 1) : memref<64xi32>
      aie.objectfifo.release @b(Consume, 1)
      aie.end
    }
    aie.runtime_sequence(%x: memref<64xi32>) {
      aiex.reserve_bd_ids(%g0) [0, 1, 2, 3]
      aiex.reserve_bd_ids(%g1) [0, 1, 2, 3]
      %t = aiex.dma_configure_task_for @a {
        aie.dma_bd(%x : memref<64xi32> offset = 0 len = 64) {bd_id = 4 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t)
      aiex.dma_await_task(%t)
      %u = aiex.dma_configure_task_for @b {
        aie.dma_bd(%x : memref<64xi32> offset = 0 len = 64) {bd_id = 5 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%u)
      aiex.dma_await_task(%u)
    }
  }
}
