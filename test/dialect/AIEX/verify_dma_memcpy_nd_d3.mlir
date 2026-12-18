//===- verify_dma_memcpy_nd_d3.mlir ----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --split-input-file --verify-diagnostics %s

// A five-entry pattern needs a tile whose BDs have a d3.
module {
  aie.device(npu2) {
    aie.runtime_sequence(%in : memref<128xi32>) {
      // expected-error @below {{has a five-entry access pattern [iteration, d3, d2, d1, d0], but the buffer descriptors of tile (0, 0) have no fourth addressing dimension (d3); give four entries [iteration, d2, d1, d0]}}
      aiex.npu.dma_memcpy_nd(%in[0, 0, 0, 0, 0][1, 2, 2, 3, 4][0, 32, 12, 4, 1]) {
        metadata = @of_fromMem,
        id = 0 : i64
      } : memref<128xi32>
    }
    %tile_0_0 = aie.tile(0, 0)
    aie.shim_dma_allocation @of_fromMem(%tile_0_0, MM2S, 0)
  }
}

// -----

// Even with a unit d3.
module {
  aie.device(npu1) {
    aie.runtime_sequence(%in : memref<128xi32>) {
      // expected-error @below {{buffer descriptors of tile (0, 0) have no fourth addressing dimension (d3)}}
      aiex.npu.dma_memcpy_nd(%in[0, 0, 0, 0, 0][1, 1, 2, 3, 4][0, 0, 12, 4, 1]) {
        metadata = @of_fromMem,
        id = 0 : i64
      } : memref<128xi32>
    }
    %tile_0_0 = aie.tile(0, 0)
    aie.shim_dma_allocation @of_fromMem(%tile_0_0, MM2S, 0)
  }
}

// -----

// So does one with runtime values.
module {
  aie.device(npu2) {
    aie.runtime_sequence(%in : memref<128xi32>, %n : i64) {
      // expected-error @below {{the buffer descriptors of tile (0, 0) have no fourth addressing dimension (d3)}}
      aiex.npu.dma_memcpy_nd(%in[0, 0, 0, 0, 0][1, %n, 2, 3, 4][0, 32, 12, 4, 1]) {
        metadata = @of_fromMem,
        id = 0 : i64
      } : memref<128xi32>
    }
    %tile_0_0 = aie.tile(0, 0)
    aie.shim_dma_allocation @of_fromMem(%tile_0_0, MM2S, 0)
  }
}

// -----

module {
  aiex.scratchpad_parameter @n : i32
  aie.device(npu3) {
    aie.runtime_sequence(%in : memref<1024xi32>) {
      // expected-error @below {{length_parameter is not supported with a five-entry access pattern}}
      aiex.npu.dma_memcpy_nd(%in[0, 0, 0, 0, 0][1, 2, 2, 3, 4][0, 32, 12, 4, 1]) {
        metadata = @of_fromMem,
        id = 0 : i64,
        length_parameter = @n,
        length_unit = 4 : i64
      } : memref<1024xi32>
    }
    %tile_0_0 = aie.tile(0, 0)
    aie.shim_dma_allocation @of_fromMem(%tile_0_0, MM2S, 0)
  }
}

// -----

// With a d3, d2 wraps: its size must fit D2_Wrap.
module {
  aie.device(npu3) {
    aie.runtime_sequence(%in : memref<1048576xi32>) {
      // expected-error @below {{Size 2 is 4096 (encoded as 4096), which exceeds the [0:4095] range.}}
      aiex.npu.dma_memcpy_nd(%in[0, 0, 0, 0, 0][1, 2, 4096, 3, 4][0, 65536, 12, 4, 1]) {
        metadata = @of_fromMem,
        id = 0 : i64
      } : memref<1048576xi32>
    }
    %tile_0_0 = aie.tile(0, 0)
    aie.shim_dma_allocation @of_fromMem(%tile_0_0, MM2S, 0)
  }
}

// -----

module {
  aie.device(npu3) {
    aie.runtime_sequence(%in : memref<16777216xi32>) {
      // expected-error @below {{Stride 3 is 4194304 (encoded as 4194304), which exceeds the}}
      aiex.npu.dma_memcpy_nd(%in[0, 0, 0, 0, 0][1, 2, 2, 3, 4][0, 4194304, 12, 4, 1]) {
        metadata = @of_fromMem,
        id = 0 : i64
      } : memref<16777216xi32>
    }
    %tile_0_0 = aie.tile(0, 0)
    aie.shim_dma_allocation @of_fromMem(%tile_0_0, MM2S, 0)
  }
}
