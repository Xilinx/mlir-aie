//===- canonicalize_linear_d3.mlir -----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --canonicalize --split-input-file %s | FileCheck %s

// A contiguous five-entry pattern folds d3 into the linear count, giving the
// four-entry linear form; the offsets collapse to one element offset,
// 1 * 24 + 1 * 12 = 36.
// CHECK-LABEL: @fold_d3
// CHECK:         aiex.npu.dma_memcpy_nd
// CHECK-SAME:      [0, 0, 0, 36][2, 1, 1, 48][96, 0, 0, 1]
module {
  aie.device(npu3) {
    aie.runtime_sequence @fold_d3(%arg0 : memref<256xi32>) {
      aiex.npu.dma_memcpy_nd (%arg0[0, 1, 1, 0, 0][2, 2, 2, 3, 4][96, 24, 12, 4, 1])
        { metadata = @of_fromMem, id = 0 : i64 } : memref<256xi32>
    }
    %tile = aie.tile(0, 0)
    aie.shim_dma_allocation @of_fromMem(%tile, MM2S, 0)
  }
}

// -----

// A d3 whose stride skips data is not contiguous.
// CHECK-LABEL: @keep_d3
// CHECK:         aiex.npu.dma_memcpy_nd
// CHECK-SAME:      [0, 0, 0, 0, 0][1, 2, 2, 3, 4][0, 32, 12, 4, 1]
module {
  aie.device(npu3) {
    aie.runtime_sequence @keep_d3(%arg0 : memref<256xi32>) {
      aiex.npu.dma_memcpy_nd (%arg0[0, 0, 0, 0, 0][1, 2, 2, 3, 4][0, 32, 12, 4, 1])
        { metadata = @of_fromMem, id = 0 : i64 } : memref<256xi32>
    }
    %tile = aie.tile(0, 0)
    aie.shim_dma_allocation @of_fromMem(%tile, MM2S, 0)
  }
}
