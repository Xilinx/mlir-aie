//===- test_place_reserved_shim_order.mlir ---------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: not aie-opt --split-input-file --aie-place-tiles %s 2>&1 | FileCheck %s
// RUN: not aie-opt --split-input-file --aie-place-tiles='placer=sa_placer sa-seed=1' %s 2>&1 | FileCheck %s
// RUN: not aie-opt --split-input-file --aie-place-tiles='placer=sa_placer sa-seed=2' %s 2>&1 | FileCheck %s

// One column's shim, two shim tile ops with no position: the one whose
// sequence reserves all 16 BD ids, and one whose task needs one in that
// span. Whichever is placed first, the other cannot join it, in either
// order of their fifos.

// CHECK: error: no ShimNOCTile with DMA channels to spare has the buffer descriptor ids its runtime tasks need beside those reserved there; the nearest is (0, 0), where ids 0..15 are reserved by @sequence
// CHECK: note: its sequence holds these ids there for the buffer descriptors it programs itself
module @reserving_second {
  aie.device(npu2_1col) {
    %core = aie.logical_tile<CoreTile>(0, 2)
    %fill = aie.logical_tile<ShimNOCTile>(?, ?)
    %feed = aie.logical_tile<ShimNOCTile>(?, ?)
    aie.objectfifo @in(%fill, {%core}, 2 : i32) : !aie.objectfifo<memref<4096xbf16>>
    aie.objectfifo @out(%core, {%feed}, 2 : i32) : !aie.objectfifo<memref<4096xbf16>>
    aie.core(%core) {
      %0 = aie.objectfifo.acquire @in(Consume, 1) : memref<4096xbf16>
      aie.objectfifo.release @in(Consume, 1)
      %1 = aie.objectfifo.acquire @out(Produce, 1) : memref<4096xbf16>
      aie.objectfifo.release @out(Produce, 1)
      aie.end
    }
    aie.runtime_sequence(%b: memref<4096xbf16>) {
      aiex.reserve_bd_ids(%feed) [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
      %t = aiex.dma_configure_task_for @in {
        aie.dma_bd(%b : memref<4096xbf16> offset = 0 len = 4096)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t)
      aiex.dma_await_task(%t)
    }
  }
}

// -----

// CHECK: error: no ShimNOCTile with DMA channels to spare has the buffer descriptor ids its runtime tasks need beside those reserved there; the nearest is (0, 0), where ids 0..15 are reserved by @sequence
module @reserving_first {
  aie.device(npu2_1col) {
    %core = aie.logical_tile<CoreTile>(0, 2)
    %feed = aie.logical_tile<ShimNOCTile>(?, ?)
    %fill = aie.logical_tile<ShimNOCTile>(?, ?)
    aie.objectfifo @out(%core, {%feed}, 2 : i32) : !aie.objectfifo<memref<4096xbf16>>
    aie.objectfifo @in(%fill, {%core}, 2 : i32) : !aie.objectfifo<memref<4096xbf16>>
    aie.core(%core) {
      %0 = aie.objectfifo.acquire @in(Consume, 1) : memref<4096xbf16>
      aie.objectfifo.release @in(Consume, 1)
      %1 = aie.objectfifo.acquire @out(Produce, 1) : memref<4096xbf16>
      aie.objectfifo.release @out(Produce, 1)
      aie.end
    }
    aie.runtime_sequence(%b: memref<4096xbf16>) {
      aiex.reserve_bd_ids(%feed) [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
      %t = aiex.dma_configure_task_for @in {
        aie.dma_bd(%b : memref<4096xbf16> offset = 0 len = 4096)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t)
      aiex.dma_await_task(%t)
    }
  }
}

// -----

// Released before the task, the ids are free again: both share the shim.

// CHECK-LABEL: module @released_before_task
// CHECK: %shim_noc_tile_0_0 = aie.tile(0, 0)
module @released_before_task {
  aie.device(npu2_1col) {
    %core = aie.logical_tile<CoreTile>(0, 2)
    %feed = aie.logical_tile<ShimNOCTile>(?, ?)
    %fill = aie.logical_tile<ShimNOCTile>(?, ?)
    aie.objectfifo @out(%core, {%feed}, 2 : i32) : !aie.objectfifo<memref<4096xbf16>>
    aie.objectfifo @in(%fill, {%core}, 2 : i32) : !aie.objectfifo<memref<4096xbf16>>
    aie.core(%core) {
      %0 = aie.objectfifo.acquire @in(Consume, 1) : memref<4096xbf16>
      aie.objectfifo.release @in(Consume, 1)
      %1 = aie.objectfifo.acquire @out(Produce, 1) : memref<4096xbf16>
      aie.objectfifo.release @out(Produce, 1)
      aie.end
    }
    aie.runtime_sequence(%b: memref<4096xbf16>) {
      aiex.reserve_bd_ids(%feed) [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
      aiex.release_bd_ids(%feed) [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
      %t = aiex.dma_configure_task_for @in {
        aie.dma_bd(%b : memref<4096xbf16> offset = 0 len = 4096)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t)
      aiex.dma_await_task(%t)
    }
  }
}
