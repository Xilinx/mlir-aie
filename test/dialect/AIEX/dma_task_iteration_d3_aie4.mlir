//===- dma_task_iteration_d3_aie4.mlir -------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --verify-diagnostics --split-input-file %s

// AIE4 shim and memtile BDs have a d3, so four dimensions fit alongside the
// iteration attribute; five do not. npu3_d3.mlir checks the lowering.

module {
  aie.device(npu3) {
    %shim = aie.tile(0, 0)
    aie.runtime_sequence(%arg0: memref<4096xi32>) {
      %t = aiex.dma_configure_task(%shim, MM2S, 0) {
        aie.dma_bd(%arg0 : memref<4096xi32> offset = 0 len = 512 sizes = [2, 4, 8, 8] strides = [1024, 128, 16, 1]) {bd_id = 0 : i32, iteration = #aie.bd_iteration<size = 2, stride = 2048, current = 0>}
        aie.end
      }
    }
  }
}

// -----

module {
  aie.device(npu3) {
    %mem = aie.tile(0, 1)
    %buf = aie.buffer(%mem) : memref<4096xi32>
    aie.runtime_sequence(%arg0: memref<4096xi32>) {
      %t = aiex.dma_configure_task(%mem, MM2S, 0) {
        aie.dma_bd(%buf : memref<4096xi32> offset = 0 len = 512 sizes = [2, 4, 8, 8] strides = [1024, 128, 16, 1]) {bd_id = 0 : i32, iteration = #aie.bd_iteration<size = 2, stride = 2048, current = 0>}
        aie.end
      }
    }
  }
}

// -----

module {
  aie.device(npu3) {
    %shim = aie.tile(0, 0)
    aie.runtime_sequence(%arg0: memref<4096xi32>) {
      %t = aiex.dma_configure_task(%shim, MM2S, 0) {
        // expected-error @+1 {{Cannot give more than 4 dimensions for step sizes and wraps alongside the iteration attribute on this tile (got 5 dimensions).}}
        aie.dma_bd(%arg0 : memref<4096xi32> offset = 0 len = 512 sizes = [1, 2, 4, 8, 8] strides = [0, 1024, 128, 16, 1]) {bd_id = 0 : i32, iteration = #aie.bd_iteration<size = 2, stride = 2048, current = 0>}
        aie.end
      }
    }
  }
}
