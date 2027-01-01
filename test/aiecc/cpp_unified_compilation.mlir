//===- cpp_unified_compilation.mlir ----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// REQUIRES: peano

// Test unified compilation mode (--unified)

// RUN: aiecc --unified --get-npu-insts --get-core-elfs --verbose %s 2>&1 | FileCheck %s

// Unified mode lowers each device once, then carves that module into one
// module per core -- so the object stage stays as wide as the core count. Pin
// both halves: the lowering happens, and each core still gets its own object.
// Merging the cores into one shared object would serialize a stage that is
// otherwise fully parallel.
// CHECK: ({{[0-9]+}}/{{[0-9]+}}) lowered_{{.*}}.mlir
// CHECK-NOT: unifiedObjects_
// CHECK-DAG: objects_main_core_0_2
// CHECK-DAG: objects_main_core_1_2
// CHECK-DAG: exec:{{.*}}elfs_main_core_0_2.elf
// CHECK-DAG: exec:{{.*}}elfs_main_core_1_2.elf
// CHECK: wrote edge 'insts_

// A core's module is the lowered device without the other cores' functions,
// nested modules included: core_0_2's keeps the public nested @helper but
// neither @core_1_2 nor the public nested @core_9_9. LLVM IR translation skips
// nested modules, so only the lowered MLIR shows a leftover @core_9_9.
// RUN: rm -rf %t.prj
// RUN: aiecc --unified --get-core-elfs --dump-intermediates --tmpdir=%t.prj %s
// RUN: FileCheck %s --check-prefix=LOWERED --implicit-check-not=@core_1_2 \
// RUN:   --implicit-check-not=@core_9_9 < %t.prj/lowered_main_core_0_2.mlir
// LOWERED: llvm.func @core_0_2(
// LOWERED: module @user
// LOWERED: llvm.func @helper(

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

  module @user {
    func.func @core_9_9() {
      return
    }
    func.func @helper() {
      return
    }
  }
}
