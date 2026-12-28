//===- cpp_aie2p_target.mlir -----------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// REQUIRES: peano

// Test AIE2P (Strix) target compilation

// RUN: aiecc --get-npu-insts --get-core-elfs --verbose %s 2>&1 | FileCheck %s

// Pipeline coverage plus AIE2p target detection, verified via the aie2p
// code-generation triple.
// CHECK: ({{[0-9]+}}/{{[0-9]+}}) input.mlir
// CHECK: ({{[0-9]+}}/{{[0-9]+}}) placed.mlir
// CHECK: ({{[0-9]+}}/{{[0-9]+}}) input_physical.mlir
// CHECK: exec:{{.*}}--march=aie2p
// CHECK: wrote edge 'insts_

module {
  aie.device(npu2) {
    %tile_0_0 = aie.tile(0, 0)
    %tile_0_2 = aie.tile(0, 2)

    aie.objectfifo @in(%tile_0_0, {%tile_0_2}, 2 : i32) : !aie.objectfifo<memref<32xi32>>
    aie.objectfifo @out(%tile_0_2, {%tile_0_0}, 2 : i32) : !aie.objectfifo<memref<32xi32>>

    %core_0_2 = aie.core(%tile_0_2) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c32 = arith.constant 32 : index

      %elem_in = aie.objectfifo.acquire @in(Consume, 1) : memref<32xi32>

      %elem_out = aie.objectfifo.acquire @out(Produce, 1) : memref<32xi32>

      scf.for %i = %c0 to %c32 step %c1 {
        %val = memref.load %elem_in[%i] : memref<32xi32>
        memref.store %val, %elem_out[%i] : memref<32xi32>
      }

      aie.objectfifo.release @in(Consume, 1)
      aie.objectfifo.release @out(Produce, 1)
      aie.end
    }

    aie.runtime_sequence(%arg_in : memref<32xi32>, %arg_out : memref<32xi32>) {
      %c0 = arith.constant 0 : i64
      %c1 = arith.constant 1 : i64
      %c32 = arith.constant 32 : i64
      %mcpy_task_0 = aiex.dma_configure_task_for @out {
        aie.dma_bd(%arg_out : memref<32xi32> offset = 0 len = 32) {bd_id = 1 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_0)
      %mcpy_task_1 = aiex.dma_configure_task_for @in {
        aie.dma_bd(%arg_in : memref<32xi32> offset = 0 len = 32) {bd_id = 0 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_1)
      aiex.dma_await_task(%mcpy_task_0)
      aiex.dma_free_task(%mcpy_task_1)
    }
  }
}
