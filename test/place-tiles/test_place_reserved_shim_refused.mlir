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
// there unchecked. Last, %r's reservation already meets %f's task when a
// free %x joins with tasks of its own in its span: the sequential placer
// counted that as no new meeting and placed %x there.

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

// -----

module @already_met_1col {
  aie.device(npu2_1col) {
    %c0 = aie.logical_tile<CoreTile>(?, ?)
    %c1 = aie.logical_tile<CoreTile>(?, ?)
    %c2 = aie.logical_tile<CoreTile>(?, ?)
    %r = aie.logical_tile<ShimNOCTile>(0, 0)
    %f = aie.logical_tile<ShimNOCTile>(0, 0)
    // expected-error@+1 {{the nearest is (0, 0), where ids 0..13 are reserved by @sequence}}
    %x = aie.logical_tile<ShimNOCTile>(?, ?)
    aie.objectfifo @rf(%r, {%c0}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo @ff(%c1, {%f}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo @xf(%x, {%c2}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.core(%c0) {
      %0 = aie.objectfifo.acquire @rf(Consume, 1) : memref<64xi32>
      aie.objectfifo.release @rf(Consume, 1)
      aie.end
    }
    aie.core(%c1) {
      %0 = aie.objectfifo.acquire @ff(Produce, 1) : memref<64xi32>
      aie.objectfifo.release @ff(Produce, 1)
      aie.end
    }
    aie.core(%c2) {
      %0 = aie.objectfifo.acquire @xf(Consume, 1) : memref<64xi32>
      aie.objectfifo.release @xf(Consume, 1)
      aie.end
    }
    aie.runtime_sequence(%b: memref<4096xi32>) {
      // expected-note@+1 {{its sequence holds these ids there for the buffer descriptors it programs itself}}
      aiex.reserve_bd_ids(%r) [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]
      %t = aiex.dma_configure_task_for @ff {
        aie.dma_bd(%b : memref<4096xi32> offset = 0 len = 64)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t)
      %u = aiex.dma_configure_task_for @xf {
        aie.dma_bd(%b : memref<4096xi32> offset = 0 len = 64)
        aie.next_bd ^bb1
      ^bb1:
        aie.dma_bd(%b : memref<4096xi32> offset = 64 len = 64)
        aie.next_bd ^bb2
      ^bb2:
        aie.dma_bd(%b : memref<4096xi32> offset = 128 len = 64)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%u)
      aiex.dma_await_task(%u)
      aiex.dma_await_task(%t)
    }
  }
}
