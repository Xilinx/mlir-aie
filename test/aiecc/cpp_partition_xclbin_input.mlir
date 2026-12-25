//===- cpp_partition_xclbin_input.mlir -------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// Tests that an xclbin extended with --xclbin-input keeps the partition of its
// widest design, whichever of the two comes first.

// REQUIRES: peano

// RUN: rm -rf %t && split-file %s %t && cd %t
// RUN: aiecc --get-xclbin --xclbin-name=narrow.xclbin narrow.mlir
// RUN: aiecc --get-xclbin --xclbin-name=wide.xclbin wide.mlir
// RUN: aiecc --get-xclbin --xclbin-input=narrow.xclbin --xclbin-kernel-name=second --xclbin-kernel-id=0x902 --xclbin-name=widened.xclbin wide.mlir
// RUN: xclbinutil --force --quiet --dump-section AIE_PARTITION:JSON:widened.json --input widened.xclbin
// RUN: FileCheck %s --input-file=widened.json
// RUN: aiecc --get-xclbin --xclbin-input=wide.xclbin --xclbin-kernel-name=second --xclbin-kernel-id=0x902 --xclbin-name=kept.xclbin narrow.mlir
// RUN: xclbinutil --force --quiet --dump-section AIE_PARTITION:JSON:kept.json --input kept.xclbin
// RUN: FileCheck %s --input-file=kept.json

// CHECK: "column_width": "4"
// CHECK-NEXT: "start_columns": [
// CHECK-NEXT: "0"
// CHECK-NEXT: ]

//--- narrow.mlir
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
      %task = aiex.dma_configure_task_for @of {
        aie.dma_bd(%arg0 : memref<16xi32> offset = 0 len = 16) {bd_id = 0 : i32}
        aie.end
      }
      aiex.dma_start_task(%task)
      aiex.dma_free_task(%task)
    }
  }
}

//--- wide.mlir
module {
  aie.device(npu1) {
    %tile_0_0 = aie.tile(0, 0)
    %tile_0_2 = aie.tile(0, 2)
    aie.objectfifo @of(%tile_0_0, {%tile_0_2}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    %core = aie.core(%tile_0_2) {
      %object = aie.objectfifo.acquire @of (Consume, 1) : memref<16xi32>
      aie.objectfifo.release @of (Consume, 1)
      aie.end
    }
    aie.runtime_sequence(%arg0 : memref<16xi32>) {
      %task = aiex.dma_configure_task_for @of {
        aie.dma_bd(%arg0 : memref<16xi32> offset = 0 len = 16) {bd_id = 0 : i32}
        aie.end
      }
      aiex.dma_start_task(%task)
      aiex.dma_free_task(%task)
    }
  }
}
