//===- shim_sharing_branches.mlir ------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: not aie-opt --split-input-file --aie-objectFifo-stateful-transform %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=ERR

// Three shim drains on a tile with two S2MM channels: out_a and out_b take
// turns only when out_b's drain is surely awaited before out_a's next one.
// shim_sharing.mlir's @awaited is the straight-line case that takes turns.

// out_b is drained every dispatch but awaited only when %flag is set: an
// await under a branch takes nothing, so out_b keeps a channel of its own.
// ERR: :[[@LINE+3]]:10: error: 'aie.tile' op number of input DMA channel exceeded!
module @await_under_if {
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
      scf.for %i = %c0 to %c1 step %c1 {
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
        %put = aie.objectfifo.acquire @out_c(Produce, 1) : memref<16xi32>
        aie.objectfifo.release @out_c(Produce, 1)
      }
      aie.end
    }
    aie.runtime_sequence(%in : memref<64xi32>, %out : memref<64xi32>, %flag : i32) {
      %zero = arith.constant 0 : i32
      %cond = arith.cmpi ne, %flag, %zero : i32
      %mcpy_task_0 = aiex.dma_configure_task_for @out_a {
        aie.dma_bd(%out : memref<64xi32> offset = 0 len = 16) {bd_id = 1 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_0)
      %mcpy_task_1 = aiex.dma_configure_task_for @in_a {
        aie.dma_bd(%in : memref<64xi32> offset = 0 len = 16) {bd_id = 0 : i32}
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_1)
      aiex.dma_await_task(%mcpy_task_0)
      aiex.dma_free_task(%mcpy_task_1)
      %mcpy_task_2 = aiex.dma_configure_task_for @in_b {
        aie.dma_bd(%in : memref<64xi32> offset = 0 len = 16) {bd_id = 2 : i32}
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_2)
      %mcpy_task_3 = aiex.dma_configure_task_for @out_b {
        aie.dma_bd(%out : memref<64xi32> offset = 0 len = 16) {bd_id = 3 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_3)
      scf.if %cond {
        aiex.dma_await_task(%mcpy_task_3)
      }
      %mcpy_task_4 = aiex.dma_configure_task_for @out_c {
        aie.dma_bd(%out : memref<64xi32> offset = 0 len = 16) {bd_id = 4 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_4)
      aiex.dma_await_task(%mcpy_task_4)
      aiex.dma_free_task(%mcpy_task_2)
    }
  }
}

// -----

// out_b is drained only when %flag is set and awaited after the branch: no
// await can take an issue that may not run, so out_b keeps a channel too.
// ERR: :[[@LINE+3]]:10: error: 'aie.tile' op number of input DMA channel exceeded!
module @issue_under_if {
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
      scf.for %i = %c0 to %c1 step %c1 {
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
        %put = aie.objectfifo.acquire @out_c(Produce, 1) : memref<16xi32>
        aie.objectfifo.release @out_c(Produce, 1)
      }
      aie.end
    }
    aie.runtime_sequence(%in : memref<64xi32>, %out : memref<64xi32>, %flag : i32) {
      %zero = arith.constant 0 : i32
      %cond = arith.cmpi ne, %flag, %zero : i32
      %mcpy_task_0 = aiex.dma_configure_task_for @out_a {
        aie.dma_bd(%out : memref<64xi32> offset = 0 len = 16) {bd_id = 1 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_0)
      %mcpy_task_1 = aiex.dma_configure_task_for @in_a {
        aie.dma_bd(%in : memref<64xi32> offset = 0 len = 16) {bd_id = 0 : i32}
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_1)
      aiex.dma_await_task(%mcpy_task_0)
      aiex.dma_free_task(%mcpy_task_1)
      %mcpy_task_2 = aiex.dma_configure_task_for @in_b {
        aie.dma_bd(%in : memref<64xi32> offset = 0 len = 16) {bd_id = 2 : i32}
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_2)
      %mcpy_task_3 = aiex.dma_configure_task_for @out_b {
        aie.dma_bd(%out : memref<64xi32> offset = 0 len = 16) {bd_id = 3 : i32}
        aie.end
      } {issue_token = true}
      scf.if %cond {
        aiex.dma_start_task(%mcpy_task_3)
      }
      aiex.dma_await_task(%mcpy_task_3)
      %mcpy_task_4 = aiex.dma_configure_task_for @out_c {
        aie.dma_bd(%out : memref<64xi32> offset = 0 len = 16) {bd_id = 4 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_4)
      aiex.dma_await_task(%mcpy_task_4)
      aiex.dma_free_task(%mcpy_task_2)
    }
  }
}
