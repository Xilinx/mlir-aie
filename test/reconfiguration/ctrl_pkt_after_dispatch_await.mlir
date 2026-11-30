//===- ctrl_pkt_after_dispatch_await.mlir ----------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --aie-materialize-runtime-sequences --aie-expand-load-pdi='ctrl-pkt=true teardown=true' %s | FileCheck %s
// RUN: aie-opt --aie-materialize-runtime-sequences --aie-expand-load-pdi='ctrl-pkt=true' %s | FileCheck %s

// A shim gate proof scoped to a sequence (aie-objectFifo-verify) holds only
// while dispatches do not overlap: each dispatch awaits its drain before the
// host does anything next, configuring the next device included. Loaded as
// control packets, @b's configuration comes after @a's await, and @a's after
// nothing of @b's. A change that overlaps them (a true OVERLAPPED) must drop
// scoped proofs there; this test trips first. None of @b's packets (its lock
// 1 at 1835024, its BD word 131088) comes before @a's await.

// CHECK-LABEL: aie.runtime_sequence @dispatch
// CHECK-NOT:   {{address = 1835024 |131088}}
// CHECK:       aiex.control_packet
// CHECK-NOT:   {{address = 1835024 |131088}}
// CHECK:       aiex.set_lock(%barrier_a
// CHECK-NOT:   {{aiex.control_packet|aiex.npu.load_pdi}}
// CHECK:       aiex.dma_await_task
// CHECK:       aiex.control_packet
// CHECK-NOT:   aiex.dma_await_task
// CHECK:       aiex.set_lock
// CHECK-NOT:   {{aiex.control_packet|aiex.npu.load_pdi}}
// CHECK:       aiex.dma_await_task
module {
  aie.device(npu2_1col) @ctrl_pkt_overlay {
    %t = aie.tile(0, 0)
    %m = aie.tile(0, 1)
    aie.switchbox(%m) {
      aie.connect<South : 0, TileControl : 0>
    }
  } {aie.is_ctrl_pkt_overlay}

  aie.device(npu2_1col) @a {
    %t = aie.tile(0, 0)
    %m = aie.tile(0, 1)
    %barrier = aie.lock(%m, 0) {init = 0 : i32, sym_name = "barrier_a"}
    %buf = aie.buffer(%m) {address = 0 : i32, sym_name = "pool_a"} : memref<64xi32>
    %dma = aie.memtile_dma(%m) {
      %s = aie.dma_start(S2MM, 0, ^bd0, ^end)
    ^bd0:
      aie.dma_bd(%buf : memref<64xi32> offset = 0 len = 16) {bd_id = 0 : i32}
      aie.next_bd ^end
    ^end:
      aie.end
    }
    aie.shim_dma_allocation @a_out(%t, S2MM, 0)
    aie.runtime_sequence @run_a(%arg0: memref<16xi32>) {
      %one = arith.constant 1 : i32
      aiex.set_lock(%barrier, %one)
      %d = aiex.dma_configure_task_for @a_out {
        aie.dma_bd(%arg0 : memref<16xi32> offset = 0 len = 16)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%d)
      aiex.dma_await_task(%d)
    }
  } {overlay = @ctrl_pkt_overlay}

  aie.device(npu2_1col) @b {
    %t = aie.tile(0, 0)
    %m = aie.tile(0, 1)
    %barrier = aie.lock(%m, 1) {init = 0 : i32, sym_name = "barrier_b"}
    %buf = aie.buffer(%m) {address = 0 : i32, sym_name = "pool_b"} : memref<64xi32>
    %dma = aie.memtile_dma(%m) {
      %s = aie.dma_start(S2MM, 0, ^bd0, ^end)
    ^bd0:
      aie.dma_bd(%buf : memref<64xi32> offset = 16 len = 16) {bd_id = 0 : i32}
      aie.next_bd ^end
    ^end:
      aie.end
    }
    aie.shim_dma_allocation @b_out(%t, S2MM, 0)
    aie.runtime_sequence @run_b(%arg0: memref<16xi32>) {
      %one = arith.constant 1 : i32
      aiex.set_lock(%barrier, %one)
      %d = aiex.dma_configure_task_for @b_out {
        aie.dma_bd(%arg0 : memref<16xi32> offset = 0 len = 16)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%d)
      aiex.dma_await_task(%d)
    }
  } {overlay = @ctrl_pkt_overlay}

  aie.device(npu2_1col) @main {
    %t = aie.tile(0, 0)
    aie.runtime_sequence @dispatch(%arg0: memref<16xi32>) {
      aiex.configure @a {
        aiex.run @run_a(%arg0) : (memref<16xi32>)
      }
      aiex.configure @b {
        aiex.run @run_b(%arg0) : (memref<16xi32>)
      }
    }
  } {overlay = @ctrl_pkt_overlay}
}
