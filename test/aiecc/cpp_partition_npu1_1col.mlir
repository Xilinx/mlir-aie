//===- cpp_partition_npu1_1col.mlir ------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// Tests that partition JSON has column_width=1 for npu1_1col.

// REQUIRES: peano

// RUN: aiecc --get-xclbin %s
// RUN: FileCheck %s --input-file=cpp_partition_npu1_1col.mlir.prj/partition_main.json

// CHECK: "column_width": 1
// CHECK: "start_columns": [
// CHECK-NEXT: 0
// CHECK-NEXT: 1
// CHECK-NEXT: 2
// CHECK-NEXT: 3
// CHECK-NEXT: ]

module {
  aie.device(npu1_1col) {
    %tile_0_0 = aie.tile(0, 0)
    %tile_0_2 = aie.tile(0, 2)
    aie.objectfifo @of(%tile_0_0, {%tile_0_2}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    %core = aie.core(%tile_0_2) {
      %object = aie.objectfifo.acquire @of (Consume, 1) : memref<16xi32>
      aie.objectfifo.release @of (Consume, 1)
      aie.end
    }
    aie.runtime_sequence(%arg0 : memref<16xi32>) {
      %c0 = arith.constant 0 : i64
      %c1 = arith.constant 1 : i64
      %c16 = arith.constant 16 : i64
      %mcpy_task_0 = aiex.dma_configure_task_for @of {
        aie.dma_bd(%arg0 : memref<16xi32> offset = 0 len = 16) {bd_id = 0 : i32}
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_0)
      aiex.dma_free_task(%mcpy_task_0)
    }
  }
}
