//===- good-runtime-size-may-be-empty.mlir ---------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --aie-substitute-shim-dma-allocations --aie-dma-tasks-to-npu %s | FileCheck %s
// RUN: aie-opt --aie-substitute-shim-dma-allocations --aie-dma-tasks-to-npu --aie-dma-to-npu %s | aie-translate --aie-npu-to-cpp | FileCheck %s --check-prefix=CPP

// A runtime size of 0 empties @in's transfer, as a bounded member's rows do
// at a bound of 0: its descriptor write, with the guards on its sizes, its
// queue push and its sync go under one condition, so no 0-length descriptor
// reaches the hardware and no sync waits for a token nothing issued. @out's
// constant transfer is written, pushed and awaited as before. The token check
// of aie-dma-to-npu follows both branches on that condition alike.

// CHECK-LABEL: aie.runtime_sequence @maybe_empty
// CHECK:       %[[ZERO:.*]] = arith.constant 0 : i64
// CHECK:       %[[MOVES:.*]] = arith.cmpi ne, %{{.*}}, %[[ZERO]] : i64
// CHECK:       scf.if %[[MOVES]] {
// CHECK:         cf.assert %{{.*}}, "a runtime DMA d2 size must be in
// CHECK:         aiex.npu.blockwrite_values
// CHECK:         aiex.npu.address_patch
// CHECK-NEXT:  {{^ *}}}{{$}}
// CHECK:       scf.if %[[MOVES]] {
// CHECK-NEXT:    aiex.npu.push_queue(0, 0, MM2S : 0)
// CHECK-NEXT:  {{^ *}}}{{$}}
// CHECK:       aiex.npu.writebd {{.*}}bd_id = 1
// CHECK:       aiex.npu.push_queue(0, 0, S2MM : 0)
// CHECK-NEXT:  scf.if %[[MOVES]] {
// CHECK:         aiex.npu.sync
// CHECK-NEXT:  {{^ *}}}{{$}}
// CHECK:       aiex.npu.sync

// CPP-LABEL: generate_txn_main_maybe_empty(int64_t
// CPP:         if ([[MOVES:v[0-9]+]]) {
// CPP:           txn_refused("a runtime DMA d2 size must be in
// CPP:           aie_runtime::txn_append_blockwrite(
// CPP:           aie_runtime::txn_append_arg_patch(
// CPP:         }
// CPP-NEXT:    if ([[MOVES]]) {
// CPP:           aie_runtime::txn_append_write32(
// CPP:         }
// CPP:         aie_runtime::txn_append_blockwrite(
// CPP:         if ([[MOVES]]) {
// CPP:           aie_runtime::txn_append_sync(
// CPP:         }
// CPP:         aie_runtime::txn_append_sync(

module {
  aie.device(npu2) {
    %tile_0_0 = aie.tile(0, 0)
    aie.shim_dma_allocation @in (%tile_0_0, MM2S, 0)
    aie.shim_dma_allocation @out (%tile_0_0, S2MM, 0)
    aie.runtime_sequence @maybe_empty(%a: memref<8192xi32>, %c: memref<8192xi32>, %n: i64) {
      %t = aiex.dma_configure_task_for @in {
        aie.dma_bd(%a : memref<8192xi32> offset = 0 sizes = [1, %n, 8, 32] strides = [4096, 512, 32, 1]) {bd_id = 0 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t)
      %u = aiex.dma_configure_task_for @out {
        aie.dma_bd(%c : memref<8192xi32> offset = 0 len = 1024) {bd_id = 1 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%u)
      aiex.dma_await_task(%t)
      aiex.dma_await_task(%u)
    }
  }
}
