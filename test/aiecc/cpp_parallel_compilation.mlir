//===- cpp_parallel_compilation.mlir ---------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// REQUIRES: peano

// Test parallel core compilation with -j option

// RUN: aiecc --get-npu-insts --get-core-elfs --verbose -j 2 %s 2>&1 | FileCheck %s

// Parallel compilation (-j 2): both cores are compiled and linked.
// CHECK: ({{[0-9]+}}/{{[0-9]+}}) input.mlir
// CHECK-DAG: exec:{{.*}}core_0_2
// CHECK-DAG: exec:{{.*}}core_1_2
// CHECK: wrote edge 'insts_

// Parallel per-core slicing must emit the same object as serial compilation.
// Compile the same design both ways into separate tmpdirs and diff the per-core
// objects: byte-identical objects pin the slicing equivalence claim.
// RUN: aiecc --tmpdir=%t.ser %s
// RUN: aiecc -j 2 --tmpdir=%t.par %s
// RUN: diff %t.ser/objects_main_core_0_2/objects_main_core_0_2.o %t.par/objects_main_core_0_2/objects_main_core_0_2.o
// RUN: diff %t.ser/objects_main_core_1_2/objects_main_core_1_2.o %t.par/objects_main_core_1_2/objects_main_core_1_2.o

module {
  aie.device(npu2_4col) {
    %tile_0_0 = aie.tile(0, 0)
    %tile_0_2 = aie.tile(0, 2)
    %tile_1_2 = aie.tile(1, 2)

    aie.objectfifo @in(%tile_0_0, {%tile_0_2}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @mid(%tile_0_2, {%tile_1_2}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out(%tile_1_2, {%tile_0_0}, 2 : i32) : !aie.objectfifo<memref<16xi32>>

    // First core
    %core_0_2 = aie.core(%tile_0_2) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c16 = arith.constant 16 : index

      %elem_in = aie.objectfifo.acquire @in(Consume, 1) : memref<16xi32>

      %elem_out = aie.objectfifo.acquire @mid(Produce, 1) : memref<16xi32>

      scf.for %i = %c0 to %c16 step %c1 {
        %val = memref.load %elem_in[%i] : memref<16xi32>
        memref.store %val, %elem_out[%i] : memref<16xi32>
      }

      aie.objectfifo.release @in(Consume, 1)
      aie.objectfifo.release @mid(Produce, 1)
      aie.end
    }

    // Second core
    %core_1_2 = aie.core(%tile_1_2) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c16 = arith.constant 16 : index

      %elem_in = aie.objectfifo.acquire @mid(Consume, 1) : memref<16xi32>

      %elem_out = aie.objectfifo.acquire @out(Produce, 1) : memref<16xi32>

      scf.for %i = %c0 to %c16 step %c1 {
        %val = memref.load %elem_in[%i] : memref<16xi32>
        memref.store %val, %elem_out[%i] : memref<16xi32>
      }

      aie.objectfifo.release @mid(Consume, 1)
      aie.objectfifo.release @out(Produce, 1)
      aie.end
    }

    aie.runtime_sequence(%in : memref<16xi32>, %out : memref<16xi32>) {
      %c0 = arith.constant 0 : i64
      %c1 = arith.constant 1 : i64
      %c16 = arith.constant 16 : i64
      %mcpy_task_0 = aiex.dma_configure_task_for @out {
        aie.dma_bd(%out : memref<16xi32> offset = 0 len = 16) {bd_id = 1 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_0)
      %mcpy_task_1 = aiex.dma_configure_task_for @in {
        aie.dma_bd(%in : memref<16xi32> offset = 0 len = 16) {bd_id = 0 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_1)
      aiex.dma_await_task(%mcpy_task_0)
      aiex.dma_free_task(%mcpy_task_1)
    }
  }
}
