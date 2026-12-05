//===- aie.mlir ------------------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// Each worker blocks on input from its own dispatch and produces exactly the
// awaited output. The explicit S2MM permissions rely on that synchronization.

module {
  aie.device(NPUDEVICE) {
    %s = aie.tile(0, 0)
    %a = aie.tile(0, 2)
    %b = aie.tile(0, 3)
    %c = aie.tile(0, 4)
    aie.objectfifo @in_a(%s, {%a}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out_a(%a, {%s}, 2 : i32) {aie.shareable_with = [@out_b]} : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @in_b(%s, {%b}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out_b(%b, {%s}, 2 : i32) {aie.shareable_with = [@out_a]} : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @in_c(%s, {%c}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out_c(%c, {%s}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.core(%a) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      %c16 = arith.constant 16 : index
      %k = arith.constant 1 : i32
      scf.for %i = %c0 to %c4 step %c1 {
        %x = aie.objectfifo.acquire @in_a(Consume, 1) : memref<16xi32>
        %y = aie.objectfifo.acquire @out_a(Produce, 1) : memref<16xi32>
        scf.for %j = %c0 to %c16 step %c1 {
          %v = memref.load %x[%j] : memref<16xi32>
          %w = arith.addi %v, %k : i32
          memref.store %w, %y[%j] : memref<16xi32>
        }
        aie.objectfifo.release @in_a(Consume, 1)
        aie.objectfifo.release @out_a(Produce, 1)
      }
      aie.end
    }
    aie.core(%b) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      %c16 = arith.constant 16 : index
      %k = arith.constant 2 : i32
      scf.for %i = %c0 to %c4 step %c1 {
        %x = aie.objectfifo.acquire @in_b(Consume, 1) : memref<16xi32>
        %y = aie.objectfifo.acquire @out_b(Produce, 1) : memref<16xi32>
        scf.for %j = %c0 to %c16 step %c1 {
          %v = memref.load %x[%j] : memref<16xi32>
          %w = arith.addi %v, %k : i32
          memref.store %w, %y[%j] : memref<16xi32>
        }
        aie.objectfifo.release @in_b(Consume, 1)
        aie.objectfifo.release @out_b(Produce, 1)
      }
      aie.end
    }
    aie.core(%c) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      %c16 = arith.constant 16 : index
      %k = arith.constant 3 : i32
      scf.for %i = %c0 to %c4 step %c1 {
        %x = aie.objectfifo.acquire @in_c(Consume, 1) : memref<16xi32>
        %y = aie.objectfifo.acquire @out_c(Produce, 1) : memref<16xi32>
        scf.for %j = %c0 to %c16 step %c1 {
          %v = memref.load %x[%j] : memref<16xi32>
          %w = arith.addi %v, %k : i32
          memref.store %w, %y[%j] : memref<16xi32>
        }
        aie.objectfifo.release @in_c(Consume, 1)
        aie.objectfifo.release @out_c(Produce, 1)
      }
      aie.end
    }
    aie.runtime_sequence @run_a(%in : memref<64xi32>, %out : memref<64xi32>) {
      %mcpy_task_0 = aiex.dma_configure_task_for @out_a {
        aie.dma_bd(%out : memref<64xi32> offset = 0 len = 64) {bd_id = 1 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_0)
      %mcpy_task_1 = aiex.dma_configure_task_for @in_a {
        aie.dma_bd(%in : memref<64xi32> offset = 0 len = 64) {bd_id = 0 : i32}
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_1)
      aiex.dma_free_task(%mcpy_task_1)
      aiex.dma_await_task(%mcpy_task_0)
    }
    aie.runtime_sequence @run_b(%in : memref<64xi32>, %out : memref<64xi32>) {
      %mcpy_task_2 = aiex.dma_configure_task_for @out_b {
        aie.dma_bd(%out : memref<64xi32> offset = 0 len = 64) {bd_id = 1 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_2)
      %mcpy_task_3 = aiex.dma_configure_task_for @in_b {
        aie.dma_bd(%in : memref<64xi32> offset = 0 len = 64) {bd_id = 0 : i32}
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_3)
      aiex.dma_free_task(%mcpy_task_3)
      aiex.dma_await_task(%mcpy_task_2)
    }
    aie.runtime_sequence @run_c(%in : memref<64xi32>, %out : memref<64xi32>) {
      %mcpy_task_4 = aiex.dma_configure_task_for @out_c {
        aie.dma_bd(%out : memref<64xi32> offset = 0 len = 64) {bd_id = 1 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_4)
      %mcpy_task_5 = aiex.dma_configure_task_for @in_c {
        aie.dma_bd(%in : memref<64xi32> offset = 0 len = 64) {bd_id = 0 : i32}
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_5)
      aiex.dma_free_task(%mcpy_task_5)
      aiex.dma_await_task(%mcpy_task_4)
    }
  }
}
