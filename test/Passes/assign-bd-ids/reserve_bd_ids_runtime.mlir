//===- reserve_bd_ids_runtime.mlir -----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --aie-assign-runtime-sequence-bd-ids %s | FileCheck %s

// A runtime sequence that writes a shim's BDs 0-3 itself (as control packets
// to its TileControl port, which no DMA task names) declares them with
// aiex.reserve_bd_ids: a task on the same tile takes id 4, wherever in the
// sequence the reservation stands, and the reservation emits nothing. It
// holds them for its own sequence only, so another sequence's task takes id
// 0.

module {
  aie.device(npu2) {
    %shim = aie.tile(0, 0)
    // CHECK-LABEL: aie.runtime_sequence @seq
    // CHECK-NOT: aiex.reserve_bd_ids
    // CHECK: aie.dma_bd({{.*}}) {bd_id = 4 : i32}
    // CHECK-NOT: aiex.reserve_bd_ids
    aie.runtime_sequence @seq(%arg0: memref<8xi32>) {
      %t = aiex.dma_configure_task(%shim, MM2S, 0) {
        aie.dma_bd(%arg0 : memref<8xi32> offset = 0 len = 4)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t)
      aiex.reserve_bd_ids(%shim) [0, 1, 2, 3]
      aiex.dma_await_task(%t)
    }
    // CHECK-LABEL: aie.runtime_sequence @other
    // CHECK: aie.dma_bd({{.*}}) {bd_id = 0 : i32}
    aie.runtime_sequence @other(%arg0: memref<8xi32>) {
      %t = aiex.dma_configure_task(%shim, MM2S, 0) {
        aie.dma_bd(%arg0 : memref<8xi32> offset = 0 len = 4)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t)
      aiex.dma_await_task(%t)
    }
  }
  aie.device(npu2) @second {
    %shim = aie.tile(0, 0)
    // CHECK-LABEL: aie.runtime_sequence @seq2
    // CHECK-NOT: aiex.reserve_bd_ids
    // CHECK: aie.dma_bd({{.*}}) {bd_id = 0 : i32}
    // CHECK: aie.dma_bd({{.*}}) {bd_id = 2 : i32}
    // CHECK-NOT: aiex.reserve_bd_ids
    aie.runtime_sequence @seq2(%arg0: memref<8xi32>) {
      aiex.reserve_bd_ids(%shim) [1]
      %t = aiex.dma_configure_task(%shim, MM2S, 0) {
        aie.dma_bd(%arg0 : memref<8xi32> offset = 0 len = 4)
        aie.next_bd ^bd1
      ^bd1:
        aie.dma_bd(%arg0 : memref<8xi32> offset = 4 len = 4)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t)
      aiex.dma_await_task(%t)
    }
  }
}
