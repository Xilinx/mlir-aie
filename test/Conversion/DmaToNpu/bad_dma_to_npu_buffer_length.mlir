//===- bad_dma_to_npu_buffer_length.mlir -----------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A memcpy's buffer_length, the product of its addressing sizes, must fit the
// BD's length field. Overlapping strides keep these walks inside the buffer.
//
// RUN: aie-opt --split-input-file --verify-diagnostics --aie-dma-to-npu %s

module {
  aie.device(npu3) {
    %shim = aie.tile(0, 0)
    aie.shim_dma_allocation @a(%shim, MM2S, 0)
    aie.runtime_sequence(%arg0: memref<65536xi32>) {
      // expected-error@+2 {{buffer length 4303355904 exceeds the [0:4294967295] range of buffer descriptors on tile (0, 0)}}
      // expected-error@+1 {{failed to legalize operation 'aiex.npu.dma_memcpy_nd'}}
      aiex.npu.dma_memcpy_nd(%arg0[0, 0, 0, 0, 0][1, 513, 256, 256, 128][0, 1, 2, 3, 1]) {metadata = @a, id = 0 : i64} : memref<65536xi32>
    }
  }
}

// -----

module {
  aie.device(npu1) {
    %shim = aie.tile(0, 0)
    aie.shim_dma_allocation @a(%shim, MM2S, 0)
    aie.runtime_sequence(%arg0: memref<65536xi32>) {
      // expected-error@+2 {{buffer length 8778921541632 exceeds the [0:4294967295] range of buffer descriptors on tile (0, 0)}}
      // expected-error@+1 {{failed to legalize operation 'aiex.npu.dma_memcpy_nd'}}
      aiex.npu.dma_memcpy_nd(%arg0[0, 0, 0, 0][1, 8388608, 1023, 1023][0, 1, 1, 1]) {metadata = @a, id = 0 : i64} : memref<65536xi32>
    }
  }
}
