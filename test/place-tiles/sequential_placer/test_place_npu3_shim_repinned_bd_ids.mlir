//===- test_place_npu3_shim_repinned_bd_ids.mlir ---------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// npu3 shim: two LTOs pin the same runtime BD id, the second only after the
// first's task is awaited, so the placer lets them share a shim. BD 0 is also
// in the shim's control and trace pools; BD 17 is in the upper data bank.

// RUN: aie-opt --split-input-file --aie-place-tiles %s | FileCheck %s

// CHECK-LABEL: @repin_bd_0
// CHECK:       aie.objectfifo @in_a(%[[S:shim_noc_tile_[0-9]+_0]],
// CHECK:       aie.objectfifo @in_b(%[[S]],

// CHECK-LABEL: @repin_bd_17
// CHECK:       aie.objectfifo @in_a(%[[S:shim_noc_tile_[0-9]+_0]],
// CHECK:       aie.objectfifo @in_b(%[[S]],

module @repin_bd_0 {
  aie.device(npu3) {
    %core = aie.logical_tile<CoreTile>(0, 2)
    %shim_a = aie.logical_tile<ShimNOCTile>(?, ?)
    %shim_b = aie.logical_tile<ShimNOCTile>(?, ?)
    aie.objectfifo @in_a(%shim_a, {%core}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo @in_b(%shim_b, {%core}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.core(%core) {
      %0 = aie.objectfifo.acquire @in_a(Consume, 1) : memref<64xi32>
      aie.objectfifo.release @in_a(Consume, 1)
      %1 = aie.objectfifo.acquire @in_b(Consume, 1) : memref<64xi32>
      aie.objectfifo.release @in_b(Consume, 1)
      aie.end
    }
    aie.runtime_sequence(%a: memref<64xi32>, %b: memref<64xi32>) {
      %ta = aiex.dma_configure_task_for @in_a {
        aie.dma_bd(%a : memref<64xi32> offset = 0 len = 64) {bd_id = 0 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%ta)
      aiex.dma_await_task(%ta)
      %tb = aiex.dma_configure_task_for @in_b {
        aie.dma_bd(%b : memref<64xi32> offset = 0 len = 64) {bd_id = 0 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%tb)
      aiex.dma_await_task(%tb)
    }
  }
}

// -----

module @repin_bd_17 {
  aie.device(npu3) {
    %core = aie.logical_tile<CoreTile>(0, 2)
    %shim_a = aie.logical_tile<ShimNOCTile>(?, ?)
    %shim_b = aie.logical_tile<ShimNOCTile>(?, ?)
    aie.objectfifo @in_a(%shim_a, {%core}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo @in_b(%shim_b, {%core}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.core(%core) {
      %0 = aie.objectfifo.acquire @in_a(Consume, 1) : memref<64xi32>
      aie.objectfifo.release @in_a(Consume, 1)
      %1 = aie.objectfifo.acquire @in_b(Consume, 1) : memref<64xi32>
      aie.objectfifo.release @in_b(Consume, 1)
      aie.end
    }
    aie.runtime_sequence(%a: memref<64xi32>, %b: memref<64xi32>) {
      %ta = aiex.dma_configure_task_for @in_a {
        aie.dma_bd(%a : memref<64xi32> offset = 0 len = 64) {bd_id = 17 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%ta)
      aiex.dma_await_task(%ta)
      %tb = aiex.dma_configure_task_for @in_b {
        aie.dma_bd(%b : memref<64xi32> offset = 0 len = 64) {bd_id = 17 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%tb)
      aiex.dma_await_task(%tb)
    }
  }
}
