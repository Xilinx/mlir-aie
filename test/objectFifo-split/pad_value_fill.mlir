//===- pad_value_fill.mlir -------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --split-input-file --aie-objectfifo-split %s | FileCheck %s

// A pad value fills what a drain's padding adds, so it goes with the padding
// on the draining end and never onto a filling one: a mem tile filled by
// another mem tile's padded drain, and a merge filled by a padded input.

// CHECK-LABEL: module @pad_value_memtile_to_memtile
// CHECK:       aie.objectfifo.dma_endpoint @pad__prod__dma({{.*}}padValue = 7 : i32
// CHECK:       aie.objectfifo.dma_endpoint @pad__cons__dma(%{{.*}}) fills @pad__cons__pool {fifoName = "pad"}
module @pad_value_memtile_to_memtile {
  aie.device(npu2) {
    %shim = aie.tile(0, 0)
    %m0 = aie.tile(0, 1)
    %m1 = aie.tile(1, 1)
    aie.objectfifo @in(%shim, {%m0}, 2 : i32) : !aie.objectfifo<memref<56xi32>>
    aie.objectfifo @pad(%m0 dimensionsToStream [<size = 7, stride = 8>, <size = 8, stride = 1>], {%m1}, 2 : i32) {padDimensions = #aie<bd_pad_layout_array[<const_pad_before = 1, const_pad_after = 0>, <const_pad_before = 0, const_pad_after = 0>]>, padValue = 7 : i32} : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo.link [@in] -> [@pad] ([] [])
    aie.objectfifo @out(%m1, {%shim}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo.link [@pad] -> [@out] ([] [])
  }
}

// -----

// CHECK-LABEL: module @merge_input_pad_value
// CHECK:       aie.objectfifo.dma_endpoint @a__prod__dma({{.*}}padValue = 7 : i32
// CHECK:       aie.objectfifo.dma_endpoint @ab__merge__dma(%{{.*}}) fills @ab__pool {fifoName = "ab"}
module @merge_input_pad_value {
  aie.device(npu2) {
    %s0 = aie.tile(0, 0)
    %s1 = aie.tile(1, 0)
    %m0 = aie.tile(0, 1)
    %m1 = aie.tile(1, 1)
    %m2 = aie.tile(2, 1)
    aie.objectfifo @a_in(%s0, {%m0}, 2 : i32) : !aie.objectfifo<memref<56xi32>>
    aie.objectfifo @a(%m0 dimensionsToStream [<size = 7, stride = 8>, <size = 8, stride = 1>], {%m1}, 2 : i32) {padDimensions = #aie<bd_pad_layout_array[<const_pad_before = 1, const_pad_after = 0>, <const_pad_before = 0, const_pad_after = 0>]>, padValue = 7 : i32} : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo.link [@a_in] -> [@a] ([] [])
    aie.objectfifo @b(%m2, {%m1}, 2 : i32) : !aie.objectfifo<memref<64xi32>> = [dense<1> : memref<64xi32>, dense<2> : memref<64xi32>]
    aie.objectfifo @ab(%m1, {%s1}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo.link [@a, @b] -> [@ab] ([] []) {mode = #aie.link_mode<time>}
  }
}
