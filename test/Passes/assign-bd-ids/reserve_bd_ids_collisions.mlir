//===- reserve_bd_ids_collisions.mlir --------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --aie-assign-runtime-sequence-bd-ids --verify-diagnostics --split-input-file %s

// A transfer naming an id its sequence reserves (aiex.reserve_bd_ids), or
// finding no id left beside the reserved ones, is told so, wherever in the
// sequence the reservation stands; within a reservation's span where an
// aiex.release_bd_ids ends it. A span may not open on an id a transfer from
// before it still holds.

module @pinned_task {
  aie.device(npu2) {
    %shim = aie.tile(0, 0)
    aie.runtime_sequence @seq(%arg0: memref<8xi32>) {
      // expected-error@+1 {{Specified buffer descriptor ID 2 is one this runtime sequence reserves on tile (0,0)}}
      %t = aiex.dma_configure_task(%shim, MM2S, 0) {
        aie.dma_bd(%arg0 : memref<8xi32> offset = 0 len = 4) {bd_id = 2 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t)
      aiex.dma_await_task(%t)
      // expected-note@+1 {{the reservation is here}}
      aiex.reserve_bd_ids(%shim) [2, 3]
    }
  }
}

// -----

module @copy {
  aie.device(npu2) {
    %shim = aie.tile(0, 0)
    aie.shim_dma_allocation @ctrl(%shim, MM2S, 1)
    aie.runtime_sequence @seq(%pkts : memref<?xi32>) {
      // expected-note@+1 {{the reservation is here}}
      aiex.reserve_bd_ids(%shim) [0]
      // expected-error@+1 {{programs buffer descriptor ID 0, which this runtime sequence reserves on tile (0,0)}}
      aiex.npu.dma_memcpy_nd(%pkts[0, 0, 0, 0][1, 1, 1, 3][0, 0, 0, 1]) {id = 0 : i64, issue_token = true, metadata = @ctrl} : memref<?xi32>
      aiex.npu.dma_wait {symbol = @ctrl}
    }
  }
}

// -----

module @none_left {
  aie.device(npu2) {
    %shim = aie.tile(0, 0)
    aie.runtime_sequence @seq(%arg0: memref<8xi32>) {
      // expected-error@+1 {{Of those, this sequence reserves ids 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 for the buffer descriptors it programs itself}}
      %t = aiex.dma_configure_task(%shim, MM2S, 0) {
        aie.dma_bd(%arg0 : memref<8xi32> offset = 0 len = 4)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t)
      aiex.dma_await_task(%t)
      aiex.reserve_bd_ids(%shim) [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
    }
  }
}

// -----

module @none_left_in_span {
  aie.device(npu2) {
    %shim = aie.tile(0, 0)
    aie.runtime_sequence @seq(%arg0: memref<8xi32>) {
      aiex.reserve_bd_ids(%shim) [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
      // expected-error@+1 {{Of those, this sequence reserves ids 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 for the buffer descriptors it programs itself}}
      %t = aiex.dma_configure_task(%shim, MM2S, 0) {
        aie.dma_bd(%arg0 : memref<8xi32> offset = 0 len = 4)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t)
      aiex.dma_await_task(%t)
      aiex.release_bd_ids(%shim) [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
    }
  }
}

// -----

module @held_across_span {
  aie.device(npu2) {
    %shim = aie.tile(0, 0)
    aie.runtime_sequence @seq(%arg0: memref<8xi32>) {
      // expected-note@+1 {{the task holding it is here}}
      %t = aiex.dma_configure_task(%shim, MM2S, 0) {
        aie.dma_bd(%arg0 : memref<8xi32> offset = 0 len = 4)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t)
      // expected-error@+1 {{reserves buffer descriptor id 0 on tile (0,0) while an earlier transfer may still hold it}}
      aiex.reserve_bd_ids(%shim) [0, 1]
      aiex.release_bd_ids(%shim) [0, 1]
      aiex.dma_await_task(%t)
    }
  }
}
