//===- cpp_npu_and_xclbin.mlir ---------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// REQUIRES: peano

// Test NPU instruction and xclbin generation

// RUN: aiecc --get-npu-insts --get-xclbin --verbose %s 2>&1 | FileCheck %s

// Full NPU + xclbin flow: routing -> CDO -> PDI -> partition metadata ->
// xclbin, with npu instructions emitted alongside.
// CHECK: ({{[0-9]+}}/{{[0-9]+}}) input_physical.mlir
// CHECK: ({{[0-9]+}}/{{[0-9]+}}) cdo_{{.*}}
// CHECK: ({{[0-9]+}}/{{[0-9]+}}) {{.*}}.pdi
// CHECK: ({{[0-9]+}}/{{[0-9]+}}) partition_{{.*}}.json
// CHECK: ({{[0-9]+}}/{{[0-9]+}}) aie.xclbin
// CHECK-DAG: wrote edge 'insts_
// CHECK-DAG: wrote edge 'aie.xclbin'

module {
  aie.device(npu1_1col) {
    %tile_0_0 = aie.tile(0, 0)
    %tile_0_2 = aie.tile(0, 2)

    aie.objectfifo @data(%tile_0_0, {%tile_0_2}, 2 : i32) : !aie.objectfifo<memref<64xi32>>

    %core_0_2 = aie.core(%tile_0_2) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c64 = arith.constant 64 : index

      %elem = aie.objectfifo.acquire @data(Consume, 1) : memref<64xi32>

      scf.for %i = %c0 to %c64 step %c1 {
        %val = memref.load %elem[%i] : memref<64xi32>
        memref.store %val, %elem[%i] : memref<64xi32>
      }

      aie.objectfifo.release @data(Consume, 1)
      aie.end
    }

    aie.runtime_sequence(%buf : memref<64xi32>) {
      %c0 = arith.constant 0 : i64
      %c1 = arith.constant 1 : i64
      %c64 = arith.constant 64 : i64
      %mcpy_task_0 = aiex.dma_configure_task_for @data {
        aie.dma_bd(%buf : memref<64xi32> offset = 0 len = 64) {bd_id = 0 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_0)
      aiex.dma_await_task(%mcpy_task_0)
    }
  }
}
