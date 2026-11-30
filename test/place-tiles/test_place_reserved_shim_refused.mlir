//===- test_place_reserved_shim_refused.mlir -------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --split-input-file --verify-diagnostics --aie-place-tiles %s
// RUN: aie-opt --split-input-file --verify-diagnostics --aie-place-tiles='placer=sa_placer sa-seed=1' %s
// RUN: aie-opt --split-input-file --verify-diagnostics --aie-place-tiles='placer=sa_placer sa-seed=2' %s

// A sequence reserves all 16 of the only shim's BD ids (aiex.reserve_bd_ids)
// and fills a fifo from a shim with no position yet within the reservation.
// No task may take a reserved id, so the placer refuses the fill's shim and
// names the reservation, where it placed it on the reserved shim and left
// BD assignment to fail ("Too many simultaneously active buffer
// descriptors") before. The reserving shim placed by hand, and a logical one
// pinned to the column, for the sequential placer and the SA placer alike;
// and both shims pinned to the one tile, which the sequential placer placed
// there unchecked.

module @placed_reservation {
  aie.device(npu2_1col) {
    %core = aie.logical_tile<CoreTile>(0, 2)
    %feed = aie.tile(0, 0)
    // expected-error@+1 {{the nearest is (0, 0), where ids 0..15 are reserved by @sequence}}
    %shim = aie.logical_tile<ShimNOCTile>(?, ?)
    aie.objectfifo @in(%shim, {%core}, 2 : i32) : !aie.objectfifo<memref<4096xbf16>>
    aie.core(%core) {
      %0 = aie.objectfifo.acquire @in(Consume, 1) : memref<4096xbf16>
      aie.objectfifo.release @in(Consume, 1)
      aie.end
    }
    aie.runtime_sequence(%b: memref<4096xbf16>) {
      // expected-note@+1 {{its sequence holds these ids there for the buffer descriptors it programs itself}}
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

module @pinned_reservation {
  aie.device(npu2_1col) {
    %core = aie.logical_tile<CoreTile>(0, 2)
    %feed = aie.logical_tile<ShimNOCTile>(0, 0)
    // expected-error@+1 {{the nearest is (0, 0), where ids 0..15 are reserved by @sequence}}
    %shim = aie.logical_tile<ShimNOCTile>(?, ?)
    aie.objectfifo @in(%shim, {%core}, 2 : i32) : !aie.objectfifo<memref<4096xbf16>>
    aie.objectfifo @out(%core, {%feed}, 2 : i32) : !aie.objectfifo<memref<4096xbf16>>
    aie.core(%core) {
      %0 = aie.objectfifo.acquire @in(Consume, 1) : memref<4096xbf16>
      aie.objectfifo.release @in(Consume, 1)
      %1 = aie.objectfifo.acquire @out(Produce, 1) : memref<4096xbf16>
      aie.objectfifo.release @out(Produce, 1)
      aie.end
    }
    aie.runtime_sequence(%b: memref<4096xbf16>) {
      // expected-note@+1 {{its sequence holds these ids there for the buffer descriptors it programs itself}}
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

module @both_pinned {
  aie.device(npu2_1col) {
    %core = aie.logical_tile<CoreTile>(0, 2)
    // expected-error@+1 {{the buffer descriptor ids its runtime tasks need are not free on (0, 0), where ids 0..15 are reserved by @sequence}}
    %feed = aie.logical_tile<ShimNOCTile>(0, 0)
    %shim = aie.logical_tile<ShimNOCTile>(0, 0)
    aie.objectfifo @in(%shim, {%core}, 2 : i32) : !aie.objectfifo<memref<4096xbf16>>
    aie.objectfifo @out(%core, {%feed}, 2 : i32) : !aie.objectfifo<memref<4096xbf16>>
    aie.core(%core) {
      %0 = aie.objectfifo.acquire @in(Consume, 1) : memref<4096xbf16>
      aie.objectfifo.release @in(Consume, 1)
      %1 = aie.objectfifo.acquire @out(Produce, 1) : memref<4096xbf16>
      aie.objectfifo.release @out(Produce, 1)
      aie.end
    }
    aie.runtime_sequence(%b: memref<4096xbf16>) {
      // expected-note@+1 {{its sequence holds these ids there for the buffer descriptors it programs itself}}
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
