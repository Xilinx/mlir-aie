//===- walk_words.mlir -----------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --split-input-file --aie-objectFifo-stateful-transform %s | FileCheck %s

// What walkChain promises, aie.dma_bd's verifier takes, each walk one BD:
// the innermost size counted in 32-bit words, as the lowerings write it
// (1100 and 300 bf16 elements are 550 and 150 words), and no wrap on the
// outermost of a walk filling every field (a mem tile's D3 of 1100). A split
// keeps whole words: 4100 bf16 elements split as 5 x 820, where 4 x 1025
// left half a word. walk_d3_cdo.mlir decodes the D3 walk's BD.

// CHECK-LABEL: module @inner_1100
// CHECK: aie.dma_bd(%in__cons__buf0 : memref<4400xbf16> offset = 0 len = 4400 sizes = [2, 2, 1100] strides = [1100, 2200, 1])
module @inner_1100 {
  aie.device(npu2) {
    %shim = aie.tile(0, 0)
    %mem = aie.tile(0, 1)
    aie.objectfifo @in(%shim, {%mem}, 1 : i32) : !aie.objectfifo<memref<4400xbf16>>
    aie.objectfifo @out(%mem dimensionsToStream [<size = 2, stride = 1100>, <size = 2, stride = 2200>, <size = 1100, stride = 1>], {%shim}, 1 : i32) : !aie.objectfifo<memref<4400xbf16>>
    aie.objectfifo.link [@in] -> [@out] ([] [])
  }
}

// -----

// CHECK-LABEL: module @d3_1100_npu2
// CHECK: aie.dma_bd(%in__cons__buf0 : memref<35200xbf16> offset = 0 len = 35200 sizes = [1100, 2, 2, 8] strides = [8, 17600, 8800, 1])
module @d3_1100_npu2 {
  aie.device(npu2) {
    %shim = aie.tile(0, 0)
    %mem = aie.tile(0, 1)
    aie.objectfifo @in(%shim, {%mem}, 1 : i32) : !aie.objectfifo<memref<35200xbf16>>
    aie.objectfifo @out(%mem dimensionsToStream [<size = 1100, stride = 8>, <size = 2, stride = 17600>, <size = 2, stride = 8800>, <size = 8, stride = 1>], {%shim}, 1 : i32) : !aie.objectfifo<memref<35200xbf16>>
    aie.objectfifo.link [@in] -> [@out] ([] [])
  }
}

// -----

// CHECK-LABEL: module @core_inner300
// CHECK: aie.dma_bd(%c__buf0 : memref<1200xbf16> offset = 0 len = 1200 sizes = [2, 2, 300] strides = [300, 600, 1])
module @core_inner300 {
  aie.device(npu2) {
    %shim = aie.tile(0, 0)
    %core = aie.tile(0, 2)
    aie.objectfifo @c(%core dimensionsToStream [<size = 2, stride = 300>, <size = 2, stride = 600>, <size = 300, stride = 1>], {%shim}, 1 : i32) : !aie.objectfifo<memref<1200xbf16>>
    aie.core(%core) {
      %0 = aie.objectfifo.acquire @c(Produce, 1) : memref<1200xbf16>
      aie.objectfifo.release @c(Produce, 1)
      aie.end
    }
  }
}

// -----

// CHECK-LABEL: module @odd_split
// CHECK: aie.dma_bd(%in__cons__buf0 : memref<16400xbf16> offset = 0 len = 16400 sizes = [2, 2, 5, 820] strides = [4100, 8200, 820, 1])
module @odd_split {
  aie.device(npu2) {
    %shim = aie.tile(0, 0)
    %mem = aie.tile(0, 1)
    aie.objectfifo @in(%shim, {%mem}, 1 : i32) : !aie.objectfifo<memref<16400xbf16>>
    aie.objectfifo @out(%mem dimensionsToStream [<size = 2, stride = 4100>, <size = 2, stride = 8200>, <size = 4100, stride = 1>], {%shim}, 1 : i32) : !aie.objectfifo<memref<16400xbf16>>
    aie.objectfifo.link [@in] -> [@out] ([] [])
  }
}

