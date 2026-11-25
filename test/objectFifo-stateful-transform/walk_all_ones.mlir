//===- walk_all_ones.mlir --------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --split-input-file --aie-objectFifo-stateful-transform --aie-assign-bd-ids %s | FileCheck %s

// A walk of only dimensions of one size moves its object along its
// outermost's stride, whatever its depth. At a stride of 0 or 1, which the
// lowerings step as 1, that is in order: one linear descriptor, for 32-bit
// and narrower elements alike, four dimensions deep (one past a core's BD)
// or three. walk_all_ones_cdo.mlir pins the words the CDO writes.

// CHECK-LABEL: module @i32_stride0_deep
// CHECK:         aie.dma_bd(%c__buf0 : memref<16xi32> offset = 0 len = 16) {bd_id
// CHECK:         aie.dma_bd(%c__buf1 : memref<16xi32> offset = 0 len = 16) {bd_id
module @i32_stride0_deep {
  aie.device(npu2) {
    %shim = aie.tile(0, 0)
    %core = aie.tile(0, 2)
    aie.objectfifo @c(%core dimensionsToStream [<size = 1, stride = 0>, <size = 1, stride = 0>, <size = 1, stride = 0>, <size = 1, stride = 0>], {%shim}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.core(%core) {
      %0 = aie.objectfifo.acquire @c(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @c(Produce, 1)
      aie.end
    }
  }
}

// -----

// CHECK-LABEL: module @i32_stride1_three
// CHECK:         aie.dma_bd(%c__buf0 : memref<16xi32> offset = 0 len = 16) {bd_id
module @i32_stride1_three {
  aie.device(npu2) {
    %shim = aie.tile(0, 0)
    %core = aie.tile(0, 2)
    aie.objectfifo @c(%core dimensionsToStream [<size = 1, stride = 1>, <size = 1, stride = 0>, <size = 1, stride = 0>], {%shim}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.core(%core) {
      %0 = aie.objectfifo.acquire @c(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @c(Produce, 1)
      aie.end
    }
  }
}

// -----

// CHECK-LABEL: module @bf16_stride1_deep
// CHECK:         aie.dma_bd(%c__buf0 : memref<16xbf16> offset = 0 len = 16) {bd_id
module @bf16_stride1_deep {
  aie.device(npu2) {
    %shim = aie.tile(0, 0)
    %core = aie.tile(0, 2)
    aie.objectfifo @c(%core dimensionsToStream [<size = 1, stride = 1>, <size = 1, stride = 0>, <size = 1, stride = 0>, <size = 1, stride = 0>], {%shim}, 2 : i32) : !aie.objectfifo<memref<16xbf16>>
    aie.core(%core) {
      %0 = aie.objectfifo.acquire @c(Produce, 1) : memref<16xbf16>
      aie.objectfifo.release @c(Produce, 1)
      aie.end
    }
  }
}
