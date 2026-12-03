//===- walk_unit_dim.mlir --------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --split-input-file --aie-objectFifo-stateful-transform --aie-normalize-dma-bd-dims %s | FileCheck %s

// A core walk [2046, 5, 1] of i32 (npu1: three fields, an 8-bit wrap) fills
// every field only by its unit dimension, which aie-normalize-dma-bd-dims
// strips, moving the 2046 into a wrapped field ("Size may not exceed 255",
// as aiecc runs it). walkChain decides on the walk without unit dimensions,
// so it splits the 2046 as it does the same walk without the 1: one BD.
// CHECK-LABEL: module @unit_inner
// CHECK: aie.dma_bd(%c__buf0 : memref<10230xi32> offset = 0 len = 10230 sizes = [11, 186, 5] strides = [186, 1, 2046])
module @unit_inner {
  aie.device(npu1_1col) {
    %shim = aie.tile(0, 0)
    %core = aie.tile(0, 2)
    aie.objectfifo @c(%core dimensionsToStream [<size = 2046, stride = 1>, <size = 5, stride = 2046>, <size = 1, stride = 1>], {%shim}, 1 : i32) : !aie.objectfifo<memref<10230xi32>>
    aie.core(%core) {
      %0 = aie.objectfifo.acquire @c(Produce, 1) : memref<10230xi32>
      aie.objectfifo.release @c(Produce, 1)
      aie.end
    }
  }
}

// -----

// CHECK-LABEL: module @no_unit
// CHECK: aie.dma_bd(%c__buf0 : memref<10230xi32> offset = 0 len = 10230 sizes = [11, 186, 5] strides = [186, 1, 2046])
module @no_unit {
  aie.device(npu1_1col) {
    %shim = aie.tile(0, 0)
    %core = aie.tile(0, 2)
    aie.objectfifo @c(%core dimensionsToStream [<size = 2046, stride = 1>, <size = 5, stride = 2046>], {%shim}, 1 : i32) : !aie.objectfifo<memref<10230xi32>>
    aie.core(%core) {
      %0 = aie.objectfifo.acquire @c(Produce, 1) : memref<10230xi32>
      aie.objectfifo.release @c(Produce, 1)
      aie.end
    }
  }
}
