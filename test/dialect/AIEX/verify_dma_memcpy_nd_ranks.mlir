//===- verify_dma_memcpy_nd_ranks.mlir -------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --split-input-file --verify-diagnostics %s

// The offsets, sizes and strides each have four entries, or five with a d3,
// and agree in number.

module {
  aie.device(npu3) {
    aie.runtime_sequence(%a: memref<64xi32>) {
      // expected-error @below {{expected as many strides as sizes, but got 4 strides and 5 sizes}}
      aiex.npu.dma_memcpy_nd(%a[0, 0, 0, 0, 0][1, 1, 1, 8, 8][0, 0, 8, 1]) {metadata = @m, id = 0 : i64} : memref<64xi32>
    }
    %t = aie.tile(0, 0)
    aie.shim_dma_allocation @m(%t, MM2S, 0)
  }
}

// -----

module {
  aie.device(npu3) {
    aie.runtime_sequence(%a: memref<64xi32>) {
      // expected-error @below {{expected mixed offsets rank to match mixed sizes rank (4 vs 5)}}
      aiex.npu.dma_memcpy_nd(%a[0, 0, 0, 0][1, 1, 1, 8, 8][0, 0, 0, 8, 1]) {metadata = @m, id = 0 : i64} : memref<64xi32>
    }
    %t = aie.tile(0, 0)
    aie.shim_dma_allocation @m(%t, MM2S, 0)
  }
}

// -----

module {
  aie.device(npu3) {
    aie.runtime_sequence(%a: memref<64xi32>) {
      // expected-error @below {{with 4 or 5 elements}}
      aiex.npu.dma_memcpy_nd(%a[0, 0, 0, 0, 0, 0][1, 1, 1, 1, 8, 8][0, 0, 0, 0, 8, 1]) {metadata = @m, id = 0 : i64} : memref<64xi32>
    }
    %t = aie.tile(0, 0)
    aie.shim_dma_allocation @m(%t, MM2S, 0)
  }
}

// -----

module {
  aie.device(npu1) {
    aie.runtime_sequence(%a: memref<64xi32>) {
      // expected-error @below {{with 4 or 5 elements}}
      aiex.npu.dma_memcpy_nd(%a[0, 0, 0][1, 8, 8][0, 8, 1]) {metadata = @m, id = 0 : i64} : memref<64xi32>
    }
    %t = aie.tile(0, 0)
    aie.shim_dma_allocation @m(%t, MM2S, 0)
  }
}
