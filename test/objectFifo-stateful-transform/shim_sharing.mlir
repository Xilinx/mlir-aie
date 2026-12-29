//===- shim_sharing.mlir ---------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: not aie-opt --split-input-file --aie-objectFifo-stateful-transform %s > %t.out 2> %t.err
// RUN: FileCheck %s --input-file=%t.out
// RUN: FileCheck %s --check-prefix=ERR --input-file=%t.err
// stdout and stderr are checked apart: how the IR printed for one split
// interleaves with another's diagnostics depends on when stdout flushes.

// Three runtime sequences, one per member of a pack, each fills its own end and
// await nothing. One dispatch runs one sequence and finishes its transfers
// before the next starts, so any two may take turns on a channel. Only one
// pair needs to, so in_c keeps MM2S 1 to itself.
// CHECK-LABEL: module @pack
// CHECK-DAG:   aie.shim_dma_allocation @in_a__shim_alloc(%{{.*}}, MM2S, 0, <pkt_id = {{[0-9]+}}>)
// CHECK-DAG:   aie.shim_dma_allocation @in_b__shim_alloc(%{{.*}}, MM2S, 0, <pkt_id = {{[0-9]+}}>)
// CHECK-DAG:   aie.shim_dma_allocation @in_c__shim_alloc(%{{.*}}, MM2S, 1)
module @pack {
  aie.device(npu2_1col) {
    %s = aie.tile(0, 0)
    %a = aie.tile(0, 2)
    %b = aie.tile(0, 3)
    %c = aie.tile(0, 4)
    aie.objectfifo @in_a(%s, {%a}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @in_b(%s, {%b}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @in_c(%s, {%c}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.core(%a) {
      %x = aie.objectfifo.acquire @in_a(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @in_a(Consume, 1)
      aie.end
    }
    aie.core(%b) {
      %x = aie.objectfifo.acquire @in_b(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @in_b(Consume, 1)
      aie.end
    }
    aie.core(%c) {
      %x = aie.objectfifo.acquire @in_c(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @in_c(Consume, 1)
      aie.end
    }
    aie.runtime_sequence @run_a(%in : memref<16xi32>) {
      %mcpy_task_0 = aiex.dma_configure_task_for @in_a {
        aie.dma_bd(%in : memref<16xi32> offset = 0 len = 16)
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_0)
      aiex.dma_free_task(%mcpy_task_0)
    }
    aie.runtime_sequence @run_b(%in : memref<16xi32>) {
      %mcpy_task_1 = aiex.dma_configure_task_for @in_b {
        aie.dma_bd(%in : memref<16xi32> offset = 0 len = 16)
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_1)
      aiex.dma_free_task(%mcpy_task_1)
    }
    aie.runtime_sequence @run_c(%in : memref<16xi32>) {
      %mcpy_task_2 = aiex.dma_configure_task_for @in_c {
        aie.dma_bd(%in : memref<16xi32> offset = 0 len = 16)
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_2)
      aiex.dma_free_task(%mcpy_task_2)
    }
  }
}

// -----

// @pack again under names that sort the other way: the ends share by when they
// are in flight, not by name, so zz and yy take turns as in_a and in_b do.
// CHECK-LABEL: module @renamed
// CHECK-DAG:   aie.shim_dma_allocation @zz__shim_alloc(%{{.*}}, MM2S, 0, <pkt_id = {{[0-9]+}}>)
// CHECK-DAG:   aie.shim_dma_allocation @yy__shim_alloc(%{{.*}}, MM2S, 0, <pkt_id = {{[0-9]+}}>)
// CHECK-DAG:   aie.shim_dma_allocation @xx__shim_alloc(%{{.*}}, MM2S, 1)
module @renamed {
  aie.device(npu2_1col) {
    %s = aie.tile(0, 0)
    %a = aie.tile(0, 2)
    %b = aie.tile(0, 3)
    %c = aie.tile(0, 4)
    aie.objectfifo @zz(%s, {%a}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @yy(%s, {%b}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @xx(%s, {%c}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.core(%a) {
      %x = aie.objectfifo.acquire @zz(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @zz(Consume, 1)
      aie.end
    }
    aie.core(%b) {
      %x = aie.objectfifo.acquire @yy(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @yy(Consume, 1)
      aie.end
    }
    aie.core(%c) {
      %x = aie.objectfifo.acquire @xx(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @xx(Consume, 1)
      aie.end
    }
    aie.runtime_sequence @run_a(%in : memref<16xi32>) {
      %mcpy_task_0 = aiex.dma_configure_task_for @zz {
        aie.dma_bd(%in : memref<16xi32> offset = 0 len = 16)
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_0)
      aiex.dma_free_task(%mcpy_task_0)
    }
    aie.runtime_sequence @run_b(%in : memref<16xi32>) {
      %mcpy_task_1 = aiex.dma_configure_task_for @yy {
        aie.dma_bd(%in : memref<16xi32> offset = 0 len = 16)
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_1)
      aiex.dma_free_task(%mcpy_task_1)
    }
    aie.runtime_sequence @run_c(%in : memref<16xi32>) {
      %mcpy_task_2 = aiex.dma_configure_task_for @xx {
        aie.dma_bd(%in : memref<16xi32> offset = 0 len = 16)
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_2)
      aiex.dma_free_task(%mcpy_task_2)
    }
  }
}

// -----

// out_x and out_y span both loops alike, but out_x is done once its last wait
// is, while out_y is issued again in the second loop and is not. out_x's
// core waits on in_x, which the host fills only once out_c is awaited, so
// out_c takes turns with out_x whichever fifo is declared first; out_y's core
// waits on nothing and keeps a channel to itself.
// CHECK-LABEL: module @tied_x_first
// CHECK-DAG:   aie.shim_dma_allocation @out_c__shim_alloc(%{{.*}}, S2MM, [[CH:[0-9]]])
// CHECK-DAG:   aie.shim_dma_allocation @out_x__shim_alloc(%{{.*}}, S2MM, [[CH]])
// CHECK-DAG:   aie.shim_dma_allocation @out_y__shim_alloc(%{{.*}}, S2MM, {{[0-9]}})
module @tied_x_first {
  aie.device(npu2_1col) {
    %s = aie.tile(0, 0)
    %x = aie.tile(0, 2)
    %y = aie.tile(0, 3)
    %c = aie.tile(0, 4)
    aie.objectfifo @in_x(%s, {%x}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out_x(%x, {%s}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out_y(%y, {%s}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @in_c(%s, {%c}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out_c(%c, {%s}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.core(%x) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %n = arith.constant 2 : index
      scf.for %i = %c0 to %n step %c1 {
        %got = aie.objectfifo.acquire @in_x(Consume, 1) : memref<16xi32>
        %put = aie.objectfifo.acquire @out_x(Produce, 1) : memref<16xi32>
        aie.objectfifo.release @in_x(Consume, 1)
        aie.objectfifo.release @out_x(Produce, 1)
      }
      aie.end
    }
    aie.core(%y) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %n = arith.constant 2 : index
      scf.for %i = %c0 to %n step %c1 {
        %put = aie.objectfifo.acquire @out_y(Produce, 1) : memref<16xi32>
        aie.objectfifo.release @out_y(Produce, 1)
      }
      aie.end
    }
    aie.core(%c) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %n = arith.constant 1 : index
      scf.for %i = %c0 to %n step %c1 {
        %got = aie.objectfifo.acquire @in_c(Consume, 1) : memref<16xi32>
        %put = aie.objectfifo.acquire @out_c(Produce, 1) : memref<16xi32>
        aie.objectfifo.release @in_c(Consume, 1)
        aie.objectfifo.release @out_c(Produce, 1)
      }
      aie.end
    }
    aie.runtime_sequence(%in : memref<64xi32>, %out : memref<64xi32>) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      %mcpy_task_0 = aiex.dma_configure_task_for @out_c {
        aie.dma_bd(%out : memref<64xi32> offset = 0 len = 16)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_0)
      %mcpy_task_1 = aiex.dma_configure_task_for @in_c {
        aie.dma_bd(%in : memref<64xi32> offset = 0 len = 16)
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_1)
      aiex.dma_await_task(%mcpy_task_0)
      aiex.dma_free_task(%mcpy_task_1)
      %mcpy_task_2 = aiex.dma_configure_task_for @in_x {
        aie.dma_bd(%in : memref<64xi32> offset = 0 len = 32)
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_2)
      aiex.dma_free_task(%mcpy_task_2)
      %tx = aiex.dma_configure_task_for @out_x {
        aie.dma_bd(%out : memref<64xi32> offset = 0 len = 16)
        aie.end
      } {issue_token = true}
      %ty = aiex.dma_configure_task_for @out_y {
        aie.dma_bd(%out : memref<64xi32> offset = 0 len = 16)
        aie.end
      } {issue_token = true}
      scf.for %i = %c0 to %c2 step %c1 {
        aiex.dma_start_task(%tx)
        aiex.dma_start_task(%ty)
      }
      scf.for %i = %c0 to %c2 step %c1 {
        aiex.dma_await_task(%tx)
        aiex.dma_start_task(%ty)
        aiex.dma_await_task(%ty)
      }
    }
  }
}

// -----

// CHECK-LABEL: module @tied_y_first
// CHECK-DAG:   aie.shim_dma_allocation @out_c__shim_alloc(%{{.*}}, S2MM, [[CH:[0-9]]])
// CHECK-DAG:   aie.shim_dma_allocation @out_x__shim_alloc(%{{.*}}, S2MM, [[CH]])
// CHECK-DAG:   aie.shim_dma_allocation @out_y__shim_alloc(%{{.*}}, S2MM, {{[0-9]}})
module @tied_y_first {
  aie.device(npu2_1col) {
    %s = aie.tile(0, 0)
    %y = aie.tile(0, 3)
    %x = aie.tile(0, 2)
    %c = aie.tile(0, 4)
    aie.objectfifo @out_y(%y, {%s}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @in_x(%s, {%x}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out_x(%x, {%s}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @in_c(%s, {%c}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out_c(%c, {%s}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.core(%y) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %n = arith.constant 2 : index
      scf.for %i = %c0 to %n step %c1 {
        %put = aie.objectfifo.acquire @out_y(Produce, 1) : memref<16xi32>
        aie.objectfifo.release @out_y(Produce, 1)
      }
      aie.end
    }
    aie.core(%x) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %n = arith.constant 2 : index
      scf.for %i = %c0 to %n step %c1 {
        %got = aie.objectfifo.acquire @in_x(Consume, 1) : memref<16xi32>
        %put = aie.objectfifo.acquire @out_x(Produce, 1) : memref<16xi32>
        aie.objectfifo.release @in_x(Consume, 1)
        aie.objectfifo.release @out_x(Produce, 1)
      }
      aie.end
    }
    aie.core(%c) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %n = arith.constant 1 : index
      scf.for %i = %c0 to %n step %c1 {
        %got = aie.objectfifo.acquire @in_c(Consume, 1) : memref<16xi32>
        %put = aie.objectfifo.acquire @out_c(Produce, 1) : memref<16xi32>
        aie.objectfifo.release @in_c(Consume, 1)
        aie.objectfifo.release @out_c(Produce, 1)
      }
      aie.end
    }
    aie.runtime_sequence(%in : memref<64xi32>, %out : memref<64xi32>) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      %mcpy_task_0 = aiex.dma_configure_task_for @out_c {
        aie.dma_bd(%out : memref<64xi32> offset = 0 len = 16)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_0)
      %mcpy_task_1 = aiex.dma_configure_task_for @in_c {
        aie.dma_bd(%in : memref<64xi32> offset = 0 len = 16)
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_1)
      aiex.dma_await_task(%mcpy_task_0)
      aiex.dma_free_task(%mcpy_task_1)
      %mcpy_task_2 = aiex.dma_configure_task_for @in_x {
        aie.dma_bd(%in : memref<64xi32> offset = 0 len = 32)
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_2)
      aiex.dma_free_task(%mcpy_task_2)
      %tx = aiex.dma_configure_task_for @out_x {
        aie.dma_bd(%out : memref<64xi32> offset = 0 len = 16)
        aie.end
      } {issue_token = true}
      %ty = aiex.dma_configure_task_for @out_y {
        aie.dma_bd(%out : memref<64xi32> offset = 0 len = 16)
        aie.end
      } {issue_token = true}
      scf.for %i = %c0 to %c2 step %c1 {
        aiex.dma_start_task(%tx)
        aiex.dma_start_task(%ty)
      }
      scf.for %i = %c0 to %c2 step %c1 {
        aiex.dma_await_task(%tx)
        aiex.dma_start_task(%ty)
        aiex.dma_await_task(%ty)
      }
    }
  }
}

// -----

// Three shim ends need three S2MM channels on a shim tile that has two. Each
// drain is awaited before the next is issued, and the cores sending out_a and
// out_b each wait on an input the host fills in their turn, sending no more
// than is drained, so out_a and out_b take turns on S2MM 0, their routes
// packet-switched to tell them apart. out_c's core waits on nothing.
// CHECK-LABEL: module @awaited
// CHECK-DAG:   aie.shim_dma_allocation @out_a__shim_alloc(%{{.*}}, S2MM, 0)
// CHECK-DAG:   aie.shim_dma_allocation @out_b__shim_alloc(%{{.*}}, S2MM, 0)
// CHECK-DAG:   aie.shim_dma_allocation @out_c__shim_alloc(%{{.*}}, S2MM, 1)
module @awaited {
  aie.device(npu2_1col) {
    %s = aie.tile(0, 0)
    %a = aie.tile(0, 2)
    %b = aie.tile(0, 3)
    %c = aie.tile(0, 4)
    aie.objectfifo @in_a(%s, {%a}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out_a(%a, {%s}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @in_b(%s, {%b}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out_b(%b, {%s}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out_c(%c, {%s}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.core(%a) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %n = arith.constant 1 : index
      scf.for %i = %c0 to %n step %c1 {
        %got = aie.objectfifo.acquire @in_a(Consume, 1) : memref<16xi32>
        %put = aie.objectfifo.acquire @out_a(Produce, 1) : memref<16xi32>
        aie.objectfifo.release @in_a(Consume, 1)
        aie.objectfifo.release @out_a(Produce, 1)
      }
      aie.end
    }
    aie.core(%b) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %n = arith.constant 1 : index
      scf.for %i = %c0 to %n step %c1 {
        %got = aie.objectfifo.acquire @in_b(Consume, 1) : memref<16xi32>
        %put = aie.objectfifo.acquire @out_b(Produce, 1) : memref<16xi32>
        aie.objectfifo.release @in_b(Consume, 1)
        aie.objectfifo.release @out_b(Produce, 1)
      }
      aie.end
    }
    aie.core(%c) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %n = arith.constant 1 : index
      scf.for %i = %c0 to %n step %c1 {
        %put = aie.objectfifo.acquire @out_c(Produce, 1) : memref<16xi32>
        aie.objectfifo.release @out_c(Produce, 1)
      }
      aie.end
    }
    aie.runtime_sequence(%in : memref<64xi32>, %out : memref<64xi32>) {
      %mcpy_task_0 = aiex.dma_configure_task_for @out_a {
        aie.dma_bd(%out : memref<64xi32> offset = 0 len = 16)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_0)
      %mcpy_task_1 = aiex.dma_configure_task_for @in_a {
        aie.dma_bd(%in : memref<64xi32> offset = 0 len = 16)
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_1)
      aiex.dma_await_task(%mcpy_task_0)
      aiex.dma_free_task(%mcpy_task_1)
      %mcpy_task_2 = aiex.dma_configure_task_for @out_b {
        aie.dma_bd(%out : memref<64xi32> offset = 0 len = 16)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_2)
      %mcpy_task_3 = aiex.dma_configure_task_for @in_b {
        aie.dma_bd(%in : memref<64xi32> offset = 0 len = 16)
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_3)
      aiex.dma_await_task(%mcpy_task_2)
      aiex.dma_free_task(%mcpy_task_3)
      %mcpy_task_4 = aiex.dma_configure_task_for @out_c {
        aie.dma_bd(%out : memref<64xi32> offset = 0 len = 16)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_4)
      aiex.dma_await_task(%mcpy_task_4)
    }
  }
}

// -----

// Awaiting a sending end proves nothing: a shim MM2S task reports itself
// complete before its words leave the shim, so each fill may still be in
// flight when the next starts, and none share.
// ERR: :[[@LINE+3]]:10: error: 'aie.tile' op number of output DMA channel exceeded!
module @sending_awaited {
  aie.device(npu2_1col) {
    %s = aie.tile(0, 0)
    %a = aie.tile(0, 2)
    %b = aie.tile(0, 3)
    %c = aie.tile(0, 4)
    aie.objectfifo @in_a(%s, {%a}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @in_b(%s, {%b}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @in_c(%s, {%c}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.core(%a) {
      %x = aie.objectfifo.acquire @in_a(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @in_a(Consume, 1)
      aie.end
    }
    aie.core(%b) {
      %x = aie.objectfifo.acquire @in_b(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @in_b(Consume, 1)
      aie.end
    }
    aie.core(%c) {
      %x = aie.objectfifo.acquire @in_c(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @in_c(Consume, 1)
      aie.end
    }
    aie.runtime_sequence(%in : memref<16xi32>) {
      %mcpy_task_0 = aiex.dma_configure_task_for @in_a {
        aie.dma_bd(%in : memref<16xi32> offset = 0 len = 16)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_0)
      aiex.dma_await_task(%mcpy_task_0)
      %mcpy_task_1 = aiex.dma_configure_task_for @in_b {
        aie.dma_bd(%in : memref<16xi32> offset = 0 len = 16)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_1)
      aiex.dma_await_task(%mcpy_task_1)
      %mcpy_task_2 = aiex.dma_configure_task_for @in_c {
        aie.dma_bd(%in : memref<16xi32> offset = 0 len = 16)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_2)
      aiex.dma_await_task(%mcpy_task_2)
    }
  }
}

// -----

// Runtime tasks freed rather than awaited, as IRON frees a task it does not
// wait on: a free does not wait for the transfer, so in_b may reach core b
// while out_a's task still runs, and out_b's words would land in it. The
// receiving ends keep channels of their own, and the tile runs out.
// ERR: :[[@LINE+3]]:10: error: 'aie.tile' op number of input DMA channel exceeded!
module @freed {
  aie.device(npu2_1col) {
    %s = aie.tile(0, 0)
    %a = aie.tile(0, 2)
    %b = aie.tile(0, 3)
    %c = aie.tile(0, 4)
    aie.objectfifo @in_a(%s, {%a}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out_a(%a, {%s}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @in_b(%s, {%b}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out_b(%b, {%s}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out_c(%c, {%s}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.core(%a) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %n = arith.constant 1 : index
      scf.for %i = %c0 to %n step %c1 {
        %got = aie.objectfifo.acquire @in_a(Consume, 1) : memref<16xi32>
        %put = aie.objectfifo.acquire @out_a(Produce, 1) : memref<16xi32>
        aie.objectfifo.release @in_a(Consume, 1)
        aie.objectfifo.release @out_a(Produce, 1)
      }
      aie.end
    }
    aie.core(%b) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %n = arith.constant 1 : index
      scf.for %i = %c0 to %n step %c1 {
        %got = aie.objectfifo.acquire @in_b(Consume, 1) : memref<16xi32>
        %put = aie.objectfifo.acquire @out_b(Produce, 1) : memref<16xi32>
        aie.objectfifo.release @in_b(Consume, 1)
        aie.objectfifo.release @out_b(Produce, 1)
      }
      aie.end
    }
    aie.core(%c) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %n = arith.constant 1 : index
      scf.for %i = %c0 to %n step %c1 {
        %put = aie.objectfifo.acquire @out_c(Produce, 1) : memref<16xi32>
        aie.objectfifo.release @out_c(Produce, 1)
      }
      aie.end
    }
    aie.runtime_sequence(%in : memref<64xi32>, %out : memref<64xi32>) {
      %mcpy_task_0 = aiex.dma_configure_task_for @in_a {
        aie.dma_bd(%in : memref<64xi32> offset = 0 len = 16)
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_0)
      %ta = aiex.dma_configure_task_for @out_a {
        aie.dma_bd(%out : memref<64xi32> offset = 0 len = 16)
        aie.end
      }
      aiex.dma_start_task(%ta)
      aiex.dma_free_task(%ta)
      %mcpy_task_1 = aiex.dma_configure_task_for @in_b {
        aie.dma_bd(%in : memref<64xi32> offset = 0 len = 16)
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_1)
      aiex.dma_free_task(%mcpy_task_0)
      aiex.dma_free_task(%mcpy_task_1)
      %tb = aiex.dma_configure_task_for @out_b {
        aie.dma_bd(%out : memref<64xi32> offset = 0 len = 16)
        aie.end
      }
      aiex.dma_start_task(%tb)
      aiex.dma_free_task(%tb)
      %tc = aiex.dma_configure_task_for @out_c {
        aie.dma_bd(%out : memref<64xi32> offset = 0 len = 16)
        aie.end
      }
      aiex.dma_start_task(%tc)
      aiex.dma_free_task(%tc)
    }
  }
}

// -----

// Two shim tiles each run out of MM2S channels. The ends sharing one channel
// need ids that differ, but the other tile's sharing ends reuse them: the
// router keeps flows with one id apart wherever their destinations differ.
// CHECK-LABEL: module @reused_ids
// CHECK:       aie.shim_dma_allocation @in_a__shim_alloc(%{{.*}}, MM2S, 0, <pkt_id = [[ID0:[0-9]+]]>)
// CHECK:       aie.shim_dma_allocation @in_b__shim_alloc(%{{.*}}, MM2S, 0, <pkt_id = [[ID1:[0-9]+]]>)
// CHECK:       aie.shim_dma_allocation @in_c__shim_alloc(%{{.*}}, MM2S, 1)
// CHECK:       aie.shim_dma_allocation @in_d__shim_alloc(%{{.*}}, MM2S, 0, <pkt_id = [[ID0]]>)
// CHECK:       aie.shim_dma_allocation @in_e__shim_alloc(%{{.*}}, MM2S, 0, <pkt_id = [[ID1]]>)
// CHECK:       aie.shim_dma_allocation @in_f__shim_alloc(%{{.*}}, MM2S, 1)
module @reused_ids {
  aie.device(npu2) {
    %s0 = aie.tile(0, 0)
    %s1 = aie.tile(1, 0)
    %a = aie.tile(0, 2)
    %b = aie.tile(0, 3)
    %c = aie.tile(0, 4)
    %d = aie.tile(1, 2)
    %e = aie.tile(1, 3)
    %f = aie.tile(1, 4)
    aie.objectfifo @in_a(%s0, {%a}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @in_b(%s0, {%b}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @in_c(%s0, {%c}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @in_d(%s1, {%d}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @in_e(%s1, {%e}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @in_f(%s1, {%f}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.core(%a) {
      %x = aie.objectfifo.acquire @in_a(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @in_a(Consume, 1)
      aie.end
    }
    aie.core(%b) {
      %x = aie.objectfifo.acquire @in_b(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @in_b(Consume, 1)
      aie.end
    }
    aie.core(%c) {
      %x = aie.objectfifo.acquire @in_c(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @in_c(Consume, 1)
      aie.end
    }
    aie.core(%d) {
      %x = aie.objectfifo.acquire @in_d(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @in_d(Consume, 1)
      aie.end
    }
    aie.core(%e) {
      %x = aie.objectfifo.acquire @in_e(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @in_e(Consume, 1)
      aie.end
    }
    aie.core(%f) {
      %x = aie.objectfifo.acquire @in_f(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @in_f(Consume, 1)
      aie.end
    }
    aie.runtime_sequence @run_a(%in : memref<16xi32>) {
      %mcpy_task_0 = aiex.dma_configure_task_for @in_a {
        aie.dma_bd(%in : memref<16xi32> offset = 0 len = 16)
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_0)
      %mcpy_task_1 = aiex.dma_configure_task_for @in_d {
        aie.dma_bd(%in : memref<16xi32> offset = 0 len = 16)
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_1)
      aiex.dma_free_task(%mcpy_task_0)
      aiex.dma_free_task(%mcpy_task_1)
    }
    aie.runtime_sequence @run_b(%in : memref<16xi32>) {
      %mcpy_task_2 = aiex.dma_configure_task_for @in_b {
        aie.dma_bd(%in : memref<16xi32> offset = 0 len = 16)
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_2)
      %mcpy_task_3 = aiex.dma_configure_task_for @in_e {
        aie.dma_bd(%in : memref<16xi32> offset = 0 len = 16)
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_3)
      aiex.dma_free_task(%mcpy_task_2)
      aiex.dma_free_task(%mcpy_task_3)
    }
    aie.runtime_sequence @run_c(%in : memref<16xi32>) {
      %mcpy_task_4 = aiex.dma_configure_task_for @in_c {
        aie.dma_bd(%in : memref<16xi32> offset = 0 len = 16)
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_4)
      %mcpy_task_5 = aiex.dma_configure_task_for @in_f {
        aie.dma_bd(%in : memref<16xi32> offset = 0 len = 16)
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_5)
      aiex.dma_free_task(%mcpy_task_4)
      aiex.dma_free_task(%mcpy_task_5)
    }
  }
}

// -----

// out_a's transfer is never awaited, so it may still be in flight when the
// others go; out_b and out_c take turns on one channel and out_a has the other.
// CHECK-LABEL: module @partly_awaited
// CHECK-DAG:   aie.shim_dma_allocation @out_a__shim_alloc(%{{.*}}, S2MM, 0)
// CHECK-DAG:   aie.shim_dma_allocation @out_b__shim_alloc(%{{.*}}, S2MM, 1)
// CHECK-DAG:   aie.shim_dma_allocation @out_c__shim_alloc(%{{.*}}, S2MM, 1)
module @partly_awaited {
  aie.device(npu2_1col) {
    %s = aie.tile(0, 0)
    %a = aie.tile(0, 2)
    %b = aie.tile(0, 3)
    %c = aie.tile(0, 4)
    aie.objectfifo @out_a(%a, {%s}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @in_b(%s, {%b}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out_b(%b, {%s}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @in_c(%s, {%c}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out_c(%c, {%s}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.core(%a) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %n = arith.constant 1 : index
      scf.for %i = %c0 to %n step %c1 {
        %put = aie.objectfifo.acquire @out_a(Produce, 1) : memref<16xi32>
        aie.objectfifo.release @out_a(Produce, 1)
      }
      aie.end
    }
    aie.core(%b) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %n = arith.constant 1 : index
      scf.for %i = %c0 to %n step %c1 {
        %got = aie.objectfifo.acquire @in_b(Consume, 1) : memref<16xi32>
        %put = aie.objectfifo.acquire @out_b(Produce, 1) : memref<16xi32>
        aie.objectfifo.release @in_b(Consume, 1)
        aie.objectfifo.release @out_b(Produce, 1)
      }
      aie.end
    }
    aie.core(%c) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %n = arith.constant 1 : index
      scf.for %i = %c0 to %n step %c1 {
        %got = aie.objectfifo.acquire @in_c(Consume, 1) : memref<16xi32>
        %put = aie.objectfifo.acquire @out_c(Produce, 1) : memref<16xi32>
        aie.objectfifo.release @in_c(Consume, 1)
        aie.objectfifo.release @out_c(Produce, 1)
      }
      aie.end
    }
    aie.runtime_sequence(%in : memref<64xi32>, %out : memref<64xi32>) {
      %mcpy_task_0 = aiex.dma_configure_task_for @out_a {
        aie.dma_bd(%out : memref<64xi32> offset = 0 len = 16)
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_0)
      %mcpy_task_1 = aiex.dma_configure_task_for @out_b {
        aie.dma_bd(%out : memref<64xi32> offset = 0 len = 16)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_1)
      %mcpy_task_2 = aiex.dma_configure_task_for @in_b {
        aie.dma_bd(%in : memref<64xi32> offset = 0 len = 16)
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_2)
      aiex.dma_await_task(%mcpy_task_1)
      aiex.dma_free_task(%mcpy_task_0)
      aiex.dma_free_task(%mcpy_task_2)
      %mcpy_task_3 = aiex.dma_configure_task_for @out_c {
        aie.dma_bd(%out : memref<64xi32> offset = 0 len = 16)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_3)
      %mcpy_task_4 = aiex.dma_configure_task_for @in_c {
        aie.dma_bd(%in : memref<64xi32> offset = 0 len = 16)
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_4)
      aiex.dma_await_task(%mcpy_task_3)
      aiex.dma_free_task(%mcpy_task_4)
    }
  }
}

// -----

// One drain per runtime sequence. A core runs on across dispatches, so each
// still waits on an input only its own sequence fills, and every sequence
// drains all its input lets the core send.
// CHECK-LABEL: module @across_sequences
// CHECK-DAG:   aie.shim_dma_allocation @out_a__shim_alloc(%{{.*}}, S2MM, 0)
// CHECK-DAG:   aie.shim_dma_allocation @out_b__shim_alloc(%{{.*}}, S2MM, 0)
// CHECK-DAG:   aie.shim_dma_allocation @out_c__shim_alloc(%{{.*}}, S2MM, 1)
module @across_sequences {
  aie.device(npu2_1col) {
    %s = aie.tile(0, 0)
    %a = aie.tile(0, 2)
    %b = aie.tile(0, 3)
    %c = aie.tile(0, 4)
    aie.objectfifo @in_a(%s, {%a}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out_a(%a, {%s}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @in_b(%s, {%b}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out_b(%b, {%s}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @in_c(%s, {%c}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out_c(%c, {%s}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.core(%a) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %n = arith.constant 1 : index
      scf.for %i = %c0 to %n step %c1 {
        %got = aie.objectfifo.acquire @in_a(Consume, 1) : memref<16xi32>
        %put = aie.objectfifo.acquire @out_a(Produce, 1) : memref<16xi32>
        aie.objectfifo.release @in_a(Consume, 1)
        aie.objectfifo.release @out_a(Produce, 1)
      }
      aie.end
    }
    aie.core(%b) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %n = arith.constant 1 : index
      scf.for %i = %c0 to %n step %c1 {
        %got = aie.objectfifo.acquire @in_b(Consume, 1) : memref<16xi32>
        %put = aie.objectfifo.acquire @out_b(Produce, 1) : memref<16xi32>
        aie.objectfifo.release @in_b(Consume, 1)
        aie.objectfifo.release @out_b(Produce, 1)
      }
      aie.end
    }
    aie.core(%c) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %n = arith.constant 1 : index
      scf.for %i = %c0 to %n step %c1 {
        %got = aie.objectfifo.acquire @in_c(Consume, 1) : memref<16xi32>
        %put = aie.objectfifo.acquire @out_c(Produce, 1) : memref<16xi32>
        aie.objectfifo.release @in_c(Consume, 1)
        aie.objectfifo.release @out_c(Produce, 1)
      }
      aie.end
    }
    aie.runtime_sequence @run_a(%in : memref<64xi32>, %out : memref<64xi32>) {
      %mcpy_task_0 = aiex.dma_configure_task_for @out_a {
        aie.dma_bd(%out : memref<64xi32> offset = 0 len = 16)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_0)
      %mcpy_task_1 = aiex.dma_configure_task_for @in_a {
        aie.dma_bd(%in : memref<64xi32> offset = 0 len = 16)
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_1)
      aiex.dma_await_task(%mcpy_task_0)
      aiex.dma_free_task(%mcpy_task_1)
    }
    aie.runtime_sequence @run_b(%in : memref<64xi32>, %out : memref<64xi32>) {
      %mcpy_task_2 = aiex.dma_configure_task_for @out_b {
        aie.dma_bd(%out : memref<64xi32> offset = 0 len = 16)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_2)
      %mcpy_task_3 = aiex.dma_configure_task_for @in_b {
        aie.dma_bd(%in : memref<64xi32> offset = 0 len = 16)
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_3)
      aiex.dma_await_task(%mcpy_task_2)
      aiex.dma_free_task(%mcpy_task_3)
    }
    aie.runtime_sequence @run_c(%in : memref<64xi32>, %out : memref<64xi32>) {
      %mcpy_task_4 = aiex.dma_configure_task_for @out_c {
        aie.dma_bd(%out : memref<64xi32> offset = 0 len = 16)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_4)
      %mcpy_task_5 = aiex.dma_configure_task_for @in_c {
        aie.dma_bd(%in : memref<64xi32> offset = 0 len = 16)
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_5)
      aiex.dma_await_task(%mcpy_task_4)
      aiex.dma_free_task(%mcpy_task_5)
    }
  }
}

// -----

// The host awaits each drain before the next, but the cores wait on nothing:
// out_b's core may send while out_a's drain runs, and the shim channel would
// write it into out_a's buffer. None share.
// ERR: :[[@LINE+3]]:10: error: 'aie.tile' op number of input DMA channel exceeded!
module @ungated {
  aie.device(npu2_1col) {
    %s = aie.tile(0, 0)
    %a = aie.tile(0, 2)
    %b = aie.tile(0, 3)
    %c = aie.tile(0, 4)
    aie.objectfifo @out_a(%a, {%s}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out_b(%b, {%s}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out_c(%c, {%s}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.core(%a) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %n = arith.constant 1 : index
      scf.for %i = %c0 to %n step %c1 {
        %put = aie.objectfifo.acquire @out_a(Produce, 1) : memref<16xi32>
        aie.objectfifo.release @out_a(Produce, 1)
      }
      aie.end
    }
    aie.core(%b) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %n = arith.constant 1 : index
      scf.for %i = %c0 to %n step %c1 {
        %put = aie.objectfifo.acquire @out_b(Produce, 1) : memref<16xi32>
        aie.objectfifo.release @out_b(Produce, 1)
      }
      aie.end
    }
    aie.core(%c) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %n = arith.constant 1 : index
      scf.for %i = %c0 to %n step %c1 {
        %put = aie.objectfifo.acquire @out_c(Produce, 1) : memref<16xi32>
        aie.objectfifo.release @out_c(Produce, 1)
      }
      aie.end
    }
    aie.runtime_sequence(%in : memref<64xi32>, %out : memref<64xi32>) {
      %mcpy_task_0 = aiex.dma_configure_task_for @out_a {
        aie.dma_bd(%out : memref<64xi32> offset = 0 len = 16)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_0)
      aiex.dma_await_task(%mcpy_task_0)
      %mcpy_task_1 = aiex.dma_configure_task_for @out_b {
        aie.dma_bd(%out : memref<64xi32> offset = 0 len = 16)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_1)
      aiex.dma_await_task(%mcpy_task_1)
      %mcpy_task_2 = aiex.dma_configure_task_for @out_c {
        aie.dma_bd(%out : memref<64xi32> offset = 0 len = 16)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_2)
      aiex.dma_await_task(%mcpy_task_2)
    }
  }
}

// -----

// in_b is filled before out_a is awaited, so out_b's core may send during
// out_a's turn. None share.
// ERR: :[[@LINE+3]]:10: error: 'aie.tile' op number of input DMA channel exceeded!
module @gate_filled_early {
  aie.device(npu2_1col) {
    %s = aie.tile(0, 0)
    %a = aie.tile(0, 2)
    %b = aie.tile(0, 3)
    %c = aie.tile(0, 4)
    aie.objectfifo @in_a(%s, {%a}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out_a(%a, {%s}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @in_b(%s, {%b}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out_b(%b, {%s}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out_c(%c, {%s}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.core(%a) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %n = arith.constant 1 : index
      scf.for %i = %c0 to %n step %c1 {
        %got = aie.objectfifo.acquire @in_a(Consume, 1) : memref<16xi32>
        %put = aie.objectfifo.acquire @out_a(Produce, 1) : memref<16xi32>
        aie.objectfifo.release @in_a(Consume, 1)
        aie.objectfifo.release @out_a(Produce, 1)
      }
      aie.end
    }
    aie.core(%b) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %n = arith.constant 1 : index
      scf.for %i = %c0 to %n step %c1 {
        %got = aie.objectfifo.acquire @in_b(Consume, 1) : memref<16xi32>
        %put = aie.objectfifo.acquire @out_b(Produce, 1) : memref<16xi32>
        aie.objectfifo.release @in_b(Consume, 1)
        aie.objectfifo.release @out_b(Produce, 1)
      }
      aie.end
    }
    aie.core(%c) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %n = arith.constant 1 : index
      scf.for %i = %c0 to %n step %c1 {
        %put = aie.objectfifo.acquire @out_c(Produce, 1) : memref<16xi32>
        aie.objectfifo.release @out_c(Produce, 1)
      }
      aie.end
    }
    aie.runtime_sequence(%in : memref<64xi32>, %out : memref<64xi32>) {
      %mcpy_task_0 = aiex.dma_configure_task_for @out_a {
        aie.dma_bd(%out : memref<64xi32> offset = 0 len = 16)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_0)
      %mcpy_task_1 = aiex.dma_configure_task_for @in_a {
        aie.dma_bd(%in : memref<64xi32> offset = 0 len = 16)
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_1)
      %mcpy_task_2 = aiex.dma_configure_task_for @in_b {
        aie.dma_bd(%in : memref<64xi32> offset = 0 len = 16)
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_2)
      aiex.dma_await_task(%mcpy_task_0)
      aiex.dma_free_task(%mcpy_task_1)
      aiex.dma_free_task(%mcpy_task_2)
      %mcpy_task_3 = aiex.dma_configure_task_for @out_b {
        aie.dma_bd(%out : memref<64xi32> offset = 0 len = 16)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_3)
      aiex.dma_await_task(%mcpy_task_3)
      %mcpy_task_4 = aiex.dma_configure_task_for @out_c {
        aie.dma_bd(%out : memref<64xi32> offset = 0 len = 16)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_4)
      aiex.dma_await_task(%mcpy_task_4)
    }
  }
}

// -----

// in_a lets out_a's core send two objects, but the host drains one: the second
// would land in out_b's turn. None share.
// ERR: :[[@LINE+3]]:10: error: 'aie.tile' op number of input DMA channel exceeded!
module @overfilled {
  aie.device(npu2_1col) {
    %s = aie.tile(0, 0)
    %a = aie.tile(0, 2)
    %b = aie.tile(0, 3)
    %c = aie.tile(0, 4)
    aie.objectfifo @in_a(%s, {%a}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out_a(%a, {%s}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @in_b(%s, {%b}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out_b(%b, {%s}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out_c(%c, {%s}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.core(%a) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %n = arith.constant 2 : index
      scf.for %i = %c0 to %n step %c1 {
        %got = aie.objectfifo.acquire @in_a(Consume, 1) : memref<16xi32>
        %put = aie.objectfifo.acquire @out_a(Produce, 1) : memref<16xi32>
        aie.objectfifo.release @in_a(Consume, 1)
        aie.objectfifo.release @out_a(Produce, 1)
      }
      aie.end
    }
    aie.core(%b) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %n = arith.constant 1 : index
      scf.for %i = %c0 to %n step %c1 {
        %got = aie.objectfifo.acquire @in_b(Consume, 1) : memref<16xi32>
        %put = aie.objectfifo.acquire @out_b(Produce, 1) : memref<16xi32>
        aie.objectfifo.release @in_b(Consume, 1)
        aie.objectfifo.release @out_b(Produce, 1)
      }
      aie.end
    }
    aie.core(%c) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %n = arith.constant 1 : index
      scf.for %i = %c0 to %n step %c1 {
        %put = aie.objectfifo.acquire @out_c(Produce, 1) : memref<16xi32>
        aie.objectfifo.release @out_c(Produce, 1)
      }
      aie.end
    }
    aie.runtime_sequence(%in : memref<64xi32>, %out : memref<64xi32>) {
      %mcpy_task_0 = aiex.dma_configure_task_for @out_a {
        aie.dma_bd(%out : memref<64xi32> offset = 0 len = 16)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_0)
      %mcpy_task_1 = aiex.dma_configure_task_for @in_a {
        aie.dma_bd(%in : memref<64xi32> offset = 0 len = 32)
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_1)
      aiex.dma_await_task(%mcpy_task_0)
      aiex.dma_free_task(%mcpy_task_1)
      %mcpy_task_2 = aiex.dma_configure_task_for @out_b {
        aie.dma_bd(%out : memref<64xi32> offset = 0 len = 16)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_2)
      %mcpy_task_3 = aiex.dma_configure_task_for @in_b {
        aie.dma_bd(%in : memref<64xi32> offset = 0 len = 16)
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_3)
      aiex.dma_await_task(%mcpy_task_2)
      aiex.dma_free_task(%mcpy_task_3)
      %mcpy_task_4 = aiex.dma_configure_task_for @out_c {
        aie.dma_bd(%out : memref<64xi32> offset = 0 len = 16)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_4)
      aiex.dma_await_task(%mcpy_task_4)
    }
  }
}

// -----

// One drain per runtime sequence, but the cores wait on nothing and run on
// across dispatches, so each may send during another sequence's drain.
// None share.
// ERR: :[[@LINE+3]]:10: error: 'aie.tile' op number of input DMA channel exceeded!
module @across_sequences_ungated {
  aie.device(npu2_1col) {
    %s = aie.tile(0, 0)
    %a = aie.tile(0, 2)
    %b = aie.tile(0, 3)
    %c = aie.tile(0, 4)
    aie.objectfifo @out_a(%a, {%s}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out_b(%b, {%s}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out_c(%c, {%s}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.core(%a) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %n = arith.constant 1 : index
      scf.for %i = %c0 to %n step %c1 {
        %put = aie.objectfifo.acquire @out_a(Produce, 1) : memref<16xi32>
        aie.objectfifo.release @out_a(Produce, 1)
      }
      aie.end
    }
    aie.core(%b) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %n = arith.constant 1 : index
      scf.for %i = %c0 to %n step %c1 {
        %put = aie.objectfifo.acquire @out_b(Produce, 1) : memref<16xi32>
        aie.objectfifo.release @out_b(Produce, 1)
      }
      aie.end
    }
    aie.core(%c) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %n = arith.constant 1 : index
      scf.for %i = %c0 to %n step %c1 {
        %put = aie.objectfifo.acquire @out_c(Produce, 1) : memref<16xi32>
        aie.objectfifo.release @out_c(Produce, 1)
      }
      aie.end
    }
    aie.runtime_sequence @run_a(%in : memref<64xi32>, %out : memref<64xi32>) {
      %mcpy_task_0 = aiex.dma_configure_task_for @out_a {
        aie.dma_bd(%out : memref<64xi32> offset = 0 len = 16)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_0)
      aiex.dma_await_task(%mcpy_task_0)
    }
    aie.runtime_sequence @run_b(%in : memref<64xi32>, %out : memref<64xi32>) {
      %mcpy_task_1 = aiex.dma_configure_task_for @out_b {
        aie.dma_bd(%out : memref<64xi32> offset = 0 len = 16)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_1)
      aiex.dma_await_task(%mcpy_task_1)
    }
    aie.runtime_sequence @run_c(%in : memref<64xi32>, %out : memref<64xi32>) {
      %mcpy_task_2 = aiex.dma_configure_task_for @out_c {
        aie.dma_bd(%out : memref<64xi32> offset = 0 len = 16)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_2)
      aiex.dma_await_task(%mcpy_task_2)
    }
  }
}

// -----

// A loop issues each transfer again after the others' waits, so the ends
// inside it are in flight across one another's turns, and none share.
// ERR: :[[@LINE+3]]:10: error: 'aie.tile' op number of output DMA channel exceeded!
module @looped {
  aie.device(npu2_1col) {
    %s = aie.tile(0, 0)
    %a = aie.tile(0, 2)
    %b = aie.tile(0, 3)
    %c = aie.tile(0, 4)
    aie.objectfifo @in_a(%s, {%a}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @in_b(%s, {%b}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @in_c(%s, {%c}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.core(%a) {
      %x = aie.objectfifo.acquire @in_a(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @in_a(Consume, 1)
      aie.end
    }
    aie.core(%b) {
      %x = aie.objectfifo.acquire @in_b(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @in_b(Consume, 1)
      aie.end
    }
    aie.core(%c) {
      %x = aie.objectfifo.acquire @in_c(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @in_c(Consume, 1)
      aie.end
    }
    aie.runtime_sequence(%in : memref<16xi32>) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      scf.for %i = %c0 to %c2 step %c1 {
        %ta = aiex.dma_configure_task_for @in_a {
          aie.dma_bd(%in : memref<16xi32> offset = 0 len = 16)
          aie.end
        } {issue_token = true}
        aiex.dma_start_task(%ta)
        aiex.dma_await_task(%ta)
        aiex.dma_free_task(%ta)
        %tb = aiex.dma_configure_task_for @in_b {
          aie.dma_bd(%in : memref<16xi32> offset = 0 len = 16)
          aie.end
        } {issue_token = true}
        aiex.dma_start_task(%tb)
        aiex.dma_await_task(%tb)
        aiex.dma_free_task(%tb)
        %tc = aiex.dma_configure_task_for @in_c {
          aie.dma_bd(%in : memref<16xi32> offset = 0 len = 16)
          aie.end
        } {issue_token = true}
        aiex.dma_start_task(%tc)
        aiex.dma_await_task(%tc)
        aiex.dma_free_task(%tc)
      }
    }
  }
}

// -----

// Nothing is awaited, so all three may be in flight at once.
// ERR: :[[@LINE+3]]:10: error: 'aie.tile' op number of output DMA channel exceeded!
module @overlapping {
  aie.device(npu2_1col) {
    %s = aie.tile(0, 0)
    %a = aie.tile(0, 2)
    %b = aie.tile(0, 3)
    %c = aie.tile(0, 4)
    aie.objectfifo @in_a(%s, {%a}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @in_b(%s, {%b}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @in_c(%s, {%c}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.core(%a) {
      %x = aie.objectfifo.acquire @in_a(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @in_a(Consume, 1)
      aie.end
    }
    aie.core(%b) {
      %x = aie.objectfifo.acquire @in_b(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @in_b(Consume, 1)
      aie.end
    }
    aie.core(%c) {
      %x = aie.objectfifo.acquire @in_c(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @in_c(Consume, 1)
      aie.end
    }
    aie.runtime_sequence(%in : memref<16xi32>) {
      %mcpy_task_0 = aiex.dma_configure_task_for @in_a {
        aie.dma_bd(%in : memref<16xi32> offset = 0 len = 16)
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_0)
      %mcpy_task_1 = aiex.dma_configure_task_for @in_b {
        aie.dma_bd(%in : memref<16xi32> offset = 0 len = 16)
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_1)
      %mcpy_task_2 = aiex.dma_configure_task_for @in_c {
        aie.dma_bd(%in : memref<16xi32> offset = 0 len = 16)
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_2)
      aiex.dma_free_task(%mcpy_task_0)
      aiex.dma_free_task(%mcpy_task_1)
      aiex.dma_free_task(%mcpy_task_2)
    }
  }
}

// -----

// out_a is sent again by a BD chain that nothing awaits, so it stays in flight
// across the others' turns and keeps a channel to itself, as with a memcpy;
// out_b and out_c, each gated in its turn, take turns on the other.
// CHECK-LABEL: module @chain_in_flight
// CHECK-DAG:   aie.shim_dma_allocation @out_a__shim_alloc(%{{.*}}, S2MM, [[A:[0-9]]])
// CHECK-DAG:   aie.shim_dma_allocation @out_b__shim_alloc(%{{.*}}, S2MM, [[B:[0-9]]])
// CHECK-DAG:   aie.shim_dma_allocation @out_c__shim_alloc(%{{.*}}, S2MM, [[B]])
module @chain_in_flight {
  aie.device(npu2_1col) {
    %s = aie.tile(0, 0)
    %a = aie.tile(0, 2)
    %b = aie.tile(0, 3)
    %c = aie.tile(0, 4)
    aie.objectfifo @out_a(%a, {%s}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @in_b(%s, {%b}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out_b(%b, {%s}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @in_c(%s, {%c}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out_c(%c, {%s}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.core(%a) {
      %x = aie.objectfifo.acquire @out_a(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @out_a(Produce, 1)
      aie.end
    }
    aie.core(%b) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      scf.for %i = %c0 to %c1 step %c1 {
        %got = aie.objectfifo.acquire @in_b(Consume, 1) : memref<16xi32>
        %put = aie.objectfifo.acquire @out_b(Produce, 1) : memref<16xi32>
        aie.objectfifo.release @in_b(Consume, 1)
        aie.objectfifo.release @out_b(Produce, 1)
      }
      aie.end
    }
    aie.core(%c) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      scf.for %i = %c0 to %c1 step %c1 {
        %got = aie.objectfifo.acquire @in_c(Consume, 1) : memref<16xi32>
        %put = aie.objectfifo.acquire @out_c(Produce, 1) : memref<16xi32>
        aie.objectfifo.release @in_c(Consume, 1)
        aie.objectfifo.release @out_c(Produce, 1)
      }
      aie.end
    }
    aie.bd_chain @ch(%buf: memref<16xi32>) {
      aie.dma_bd(%buf : memref<16xi32> offset = 0 len = 16)
      aie.end
    }
    aie.runtime_sequence(%in : memref<16xi32>) {
      %mcpy_task_0 = aiex.dma_configure_task_for @out_a {
        aie.dma_bd(%in : memref<16xi32> offset = 0 len = 16)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_0)
      aiex.dma_await_task(%mcpy_task_0)
      %t = aiex.dma_start_bd_chain_for @ch(%in) : (memref<16xi32>) for @out_a
      %mcpy_task_1 = aiex.dma_configure_task_for @out_b {
        aie.dma_bd(%in : memref<16xi32> offset = 0 len = 16)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_1)
      %mcpy_task_2 = aiex.dma_configure_task_for @in_b {
        aie.dma_bd(%in : memref<16xi32> offset = 0 len = 16)
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_2)
      aiex.dma_await_task(%mcpy_task_1)
      aiex.dma_free_task(%mcpy_task_2)
      %mcpy_task_3 = aiex.dma_configure_task_for @out_c {
        aie.dma_bd(%in : memref<16xi32> offset = 0 len = 16)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_3)
      %mcpy_task_4 = aiex.dma_configure_task_for @in_c {
        aie.dma_bd(%in : memref<16xi32> offset = 0 len = 16)
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_4)
      aiex.dma_await_task(%mcpy_task_3)
      aiex.dma_free_task(%mcpy_task_4)
    }
  }
}

// -----

// in_b's length is the runtime parameter @n, which may let core b send more
// than out_b's task takes: out_b keeps a channel of its own.
// ERR: :[[@LINE+4]]:10: error: 'aie.tile' op number of input DMA channel exceeded!
module @gate_length_parameter {
  aiex.scratchpad_parameter @n : i32
  aie.device(npu2_1col) {
    %s = aie.tile(0, 0)
    %a = aie.tile(0, 2)
    %b = aie.tile(0, 3)
    %c = aie.tile(0, 4)
    aie.objectfifo @in_a(%s, {%a}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out_a(%a, {%s}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @in_b(%s, {%b}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out_b(%b, {%s}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out_c(%c, {%s}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.core(%a) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      scf.while : () -> () {
        %true = arith.constant true
        scf.condition(%true)
      } do {
        %got = aie.objectfifo.acquire @in_a(Consume, 1) : memref<16xi32>
        %put = aie.objectfifo.acquire @out_a(Produce, 1) : memref<16xi32>
        aie.objectfifo.release @in_a(Consume, 1)
        aie.objectfifo.release @out_a(Produce, 1)
        scf.yield
      }
      aie.end
    }
    aie.core(%b) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      scf.while : () -> () {
        %true = arith.constant true
        scf.condition(%true)
      } do {
        %got = aie.objectfifo.acquire @in_b(Consume, 1) : memref<16xi32>
        %put = aie.objectfifo.acquire @out_b(Produce, 1) : memref<16xi32>
        aie.objectfifo.release @in_b(Consume, 1)
        aie.objectfifo.release @out_b(Produce, 1)
        scf.yield
      }
      aie.end
    }
    aie.core(%c) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      scf.while : () -> () {
        %true = arith.constant true
        scf.condition(%true)
      } do {
        %put = aie.objectfifo.acquire @out_c(Produce, 1) : memref<16xi32>
        aie.objectfifo.release @out_c(Produce, 1)
        scf.yield
      }
      aie.end
    }
    aie.runtime_sequence(%in : memref<64xi32>, %out : memref<64xi32>) {
      %mcpy_task_0 = aiex.dma_configure_task_for @out_a {
        aie.dma_bd(%out : memref<64xi32> offset = 0 len = 16)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_0)
      %mcpy_task_1 = aiex.dma_configure_task_for @in_a {
        aie.dma_bd(%in : memref<64xi32> offset = 0 len = 16)
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_1)
      aiex.dma_await_task(%mcpy_task_0)
      aiex.dma_free_task(%mcpy_task_1)
      %mcpy_task_2 = aiex.dma_configure_task_for @out_b {
        aie.dma_bd(%out : memref<64xi32> offset = 0 len = 16)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_2)
      %mcpy_task_3 = aiex.dma_configure_task_for @in_b {
        aie.dma_bd(%in : memref<64xi32> offset = 0 len = 16) {length_parameter = @n, length_unit = 16 : i32}
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_3)
      aiex.dma_await_task(%mcpy_task_2)
      aiex.dma_free_task(%mcpy_task_3)
      %mcpy_task_4 = aiex.dma_configure_task_for @out_c {
        aie.dma_bd(%out : memref<64xi32> offset = 0 len = 16)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_4)
      aiex.dma_await_task(%mcpy_task_4)
    }
  }
}

// -----

// out_a drains with two transfers but the host waits once, which takes one
// token: the second may still run when in_b lets core b send, so out_b's
// words could land in it. The ends keep channels of their own.
// ERR: :[[@LINE+3]]:10: error: 'aie.tile' op number of input DMA channel exceeded!
module @second_unawaited {
  aie.device(npu2_1col) {
    %s = aie.tile(0, 0)
    %a = aie.tile(0, 2)
    %b = aie.tile(0, 3)
    %c = aie.tile(0, 4)
    aie.objectfifo @in_a(%s, {%a}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out_a(%a, {%s}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @in_b(%s, {%b}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out_b(%b, {%s}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out_c(%c, {%s}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.core(%a) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %n = arith.constant 2 : index
      scf.for %i = %c0 to %n step %c1 {
        %got = aie.objectfifo.acquire @in_a(Consume, 1) : memref<16xi32>
        %put = aie.objectfifo.acquire @out_a(Produce, 1) : memref<16xi32>
        aie.objectfifo.release @in_a(Consume, 1)
        aie.objectfifo.release @out_a(Produce, 1)
      }
      aie.end
    }
    aie.core(%b) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %n = arith.constant 1 : index
      scf.for %i = %c0 to %n step %c1 {
        %got = aie.objectfifo.acquire @in_b(Consume, 1) : memref<16xi32>
        %put = aie.objectfifo.acquire @out_b(Produce, 1) : memref<16xi32>
        aie.objectfifo.release @in_b(Consume, 1)
        aie.objectfifo.release @out_b(Produce, 1)
      }
      aie.end
    }
    aie.core(%c) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %n = arith.constant 1 : index
      scf.for %i = %c0 to %n step %c1 {
        %put = aie.objectfifo.acquire @out_c(Produce, 1) : memref<16xi32>
        aie.objectfifo.release @out_c(Produce, 1)
      }
      aie.end
    }
    aie.runtime_sequence(%in : memref<64xi32>, %out : memref<64xi32>) {
      %mcpy_task_0 = aiex.dma_configure_task_for @out_a {
        aie.dma_bd(%out : memref<64xi32> offset = 0 len = 16)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_0)
      %mcpy_task_1 = aiex.dma_configure_task_for @out_a {
        aie.dma_bd(%out : memref<64xi32> offset = 16 len = 16)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_1)
      %mcpy_task_2 = aiex.dma_configure_task_for @in_a {
        aie.dma_bd(%in : memref<64xi32> offset = 0 len = 32)
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_2)
      aiex.dma_await_task(%mcpy_task_1)
      aiex.dma_free_task(%mcpy_task_0)
      aiex.dma_free_task(%mcpy_task_2)
      %mcpy_task_3 = aiex.dma_configure_task_for @out_b {
        aie.dma_bd(%out : memref<64xi32> offset = 0 len = 16)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_3)
      %mcpy_task_4 = aiex.dma_configure_task_for @in_b {
        aie.dma_bd(%in : memref<64xi32> offset = 0 len = 16)
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_4)
      aiex.dma_await_task(%mcpy_task_3)
      aiex.dma_free_task(%mcpy_task_4)
      %mcpy_task_5 = aiex.dma_configure_task_for @out_c {
        aie.dma_bd(%out : memref<64xi32> offset = 0 len = 16)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_5)
      aiex.dma_await_task(%mcpy_task_5)
    }
  }
}

// -----

// The same with runtime tasks: two started on out_a, one awaited.
// ERR: :[[@LINE+3]]:10: error: 'aie.tile' op number of input DMA channel exceeded!
module @second_task_unawaited_tasks {
  aie.device(npu2_1col) {
    %s = aie.tile(0, 0)
    %a = aie.tile(0, 2)
    %b = aie.tile(0, 3)
    %c = aie.tile(0, 4)
    aie.objectfifo @in_a(%s, {%a}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out_a(%a, {%s}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @in_b(%s, {%b}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out_b(%b, {%s}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out_c(%c, {%s}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.core(%a) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %n = arith.constant 2 : index
      scf.for %i = %c0 to %n step %c1 {
        %got = aie.objectfifo.acquire @in_a(Consume, 1) : memref<16xi32>
        %put = aie.objectfifo.acquire @out_a(Produce, 1) : memref<16xi32>
        aie.objectfifo.release @in_a(Consume, 1)
        aie.objectfifo.release @out_a(Produce, 1)
      }
      aie.end
    }
    aie.core(%b) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %n = arith.constant 1 : index
      scf.for %i = %c0 to %n step %c1 {
        %got = aie.objectfifo.acquire @in_b(Consume, 1) : memref<16xi32>
        %put = aie.objectfifo.acquire @out_b(Produce, 1) : memref<16xi32>
        aie.objectfifo.release @in_b(Consume, 1)
        aie.objectfifo.release @out_b(Produce, 1)
      }
      aie.end
    }
    aie.core(%c) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %n = arith.constant 1 : index
      scf.for %i = %c0 to %n step %c1 {
        %put = aie.objectfifo.acquire @out_c(Produce, 1) : memref<16xi32>
        aie.objectfifo.release @out_c(Produce, 1)
      }
      aie.end
    }
    aie.runtime_sequence(%in : memref<64xi32>, %out : memref<64xi32>) {
      %t1 = aiex.dma_configure_task_for @out_a {
        aie.dma_bd(%out : memref<64xi32> offset = 0 len = 16)
        aie.end
      } {issue_token = true}
      %t2 = aiex.dma_configure_task_for @out_a {
        aie.dma_bd(%out : memref<64xi32> offset = 16 len = 16)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t1)
      aiex.dma_start_task(%t2)
      %mcpy_task_0 = aiex.dma_configure_task_for @in_a {
        aie.dma_bd(%in : memref<64xi32> offset = 0 len = 32)
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_0)
      aiex.dma_await_task(%t1)
      aiex.dma_free_task(%mcpy_task_0)
      %mcpy_task_1 = aiex.dma_configure_task_for @out_b {
        aie.dma_bd(%out : memref<64xi32> offset = 0 len = 16)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_1)
      %mcpy_task_2 = aiex.dma_configure_task_for @in_b {
        aie.dma_bd(%in : memref<64xi32> offset = 0 len = 16)
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_2)
      aiex.dma_await_task(%mcpy_task_1)
      aiex.dma_free_task(%mcpy_task_2)
      %mcpy_task_3 = aiex.dma_configure_task_for @out_c {
        aie.dma_bd(%out : memref<64xi32> offset = 0 len = 16)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_3)
      aiex.dma_await_task(%mcpy_task_3)
    }
  }
}

// -----

// Both of out_a's transfers awaited: its turn ends before in_b is filled, and
// out_a and out_b take turns on one channel.
// CHECK-LABEL: module @second_awaited
// CHECK-DAG:   aie.shim_dma_allocation @out_a__shim_alloc(%{{.*}}, S2MM, [[CH:[0-9]]])
// CHECK-DAG:   aie.shim_dma_allocation @out_b__shim_alloc(%{{.*}}, S2MM, [[CH]])
module @second_awaited {
  aie.device(npu2_1col) {
    %s = aie.tile(0, 0)
    %a = aie.tile(0, 2)
    %b = aie.tile(0, 3)
    %c = aie.tile(0, 4)
    aie.objectfifo @in_a(%s, {%a}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out_a(%a, {%s}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @in_b(%s, {%b}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out_b(%b, {%s}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out_c(%c, {%s}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.core(%a) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %n = arith.constant 2 : index
      scf.for %i = %c0 to %n step %c1 {
        %got = aie.objectfifo.acquire @in_a(Consume, 1) : memref<16xi32>
        %put = aie.objectfifo.acquire @out_a(Produce, 1) : memref<16xi32>
        aie.objectfifo.release @in_a(Consume, 1)
        aie.objectfifo.release @out_a(Produce, 1)
      }
      aie.end
    }
    aie.core(%b) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %n = arith.constant 1 : index
      scf.for %i = %c0 to %n step %c1 {
        %got = aie.objectfifo.acquire @in_b(Consume, 1) : memref<16xi32>
        %put = aie.objectfifo.acquire @out_b(Produce, 1) : memref<16xi32>
        aie.objectfifo.release @in_b(Consume, 1)
        aie.objectfifo.release @out_b(Produce, 1)
      }
      aie.end
    }
    aie.core(%c) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %n = arith.constant 1 : index
      scf.for %i = %c0 to %n step %c1 {
        %put = aie.objectfifo.acquire @out_c(Produce, 1) : memref<16xi32>
        aie.objectfifo.release @out_c(Produce, 1)
      }
      aie.end
    }
    aie.runtime_sequence(%in : memref<64xi32>, %out : memref<64xi32>) {
      %ta1 = aiex.dma_configure_task_for @out_a {
        aie.dma_bd(%out : memref<64xi32> offset = 0 len = 16)
        aie.end
      } {issue_token = true}
      %ta2 = aiex.dma_configure_task_for @out_a {
        aie.dma_bd(%out : memref<64xi32> offset = 16 len = 16)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%ta1)
      aiex.dma_start_task(%ta2)
      %mcpy_task_0 = aiex.dma_configure_task_for @in_a {
        aie.dma_bd(%in : memref<64xi32> offset = 0 len = 32)
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_0)
      aiex.dma_await_task(%ta1)
      aiex.dma_await_task(%ta2)
      %mcpy_task_1 = aiex.dma_configure_task_for @out_b {
        aie.dma_bd(%out : memref<64xi32> offset = 0 len = 16)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_1)
      %mcpy_task_2 = aiex.dma_configure_task_for @in_b {
        aie.dma_bd(%in : memref<64xi32> offset = 0 len = 16)
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_2)
      aiex.dma_await_task(%mcpy_task_1)
      aiex.dma_free_task(%mcpy_task_0)
      aiex.dma_free_task(%mcpy_task_2)
      %mcpy_task_3 = aiex.dma_configure_task_for @out_c {
        aie.dma_bd(%out : memref<64xi32> offset = 0 len = 16)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_3)
      aiex.dma_await_task(%mcpy_task_3)
    }
  }
}
