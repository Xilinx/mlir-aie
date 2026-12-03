//===- time_link_layout.mlir -----------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --split-input-file --aie-objectFifo-stateful-transform %s | FileCheck %s

// A dispatch whose outputs stream transposed: every turn's BD walks the
// outputs' dimensionsToStream, under its turn's header. A merge whose inputs
// arrive transposed: every BD of its filling end walks the inputs'
// dimensionsFromStream.

// CHECK-LABEL: module @dispatch_layout
// CHECK:       aie.dma_start(MM2S, 0, ^[[D0:bb[0-9]+]], ^{{bb[0-9]+}})
// CHECK:       ^[[D0]]:
// CHECK:         aie.dma_bd_packet(0, [[A:[0-9]+]])
// CHECK-NEXT:    aie.dma_bd(%[[BUF0:.*]] : memref<16xi32> offset = 0 len = 16 sizes = [4, 4] strides = [1, 4])
// CHECK:         aie.dma_bd_packet(0, [[B:[0-9]+]])
// CHECK-NEXT:    aie.dma_bd(%[[BUF1:.*]] : memref<16xi32> offset = 0 len = 16 sizes = [4, 4] strides = [1, 4])
module @dispatch_layout {
  aie.device(npu2) {
    %s0 = aie.tile(0, 0)
    %s1 = aie.tile(1, 0)
    %m = aie.tile(0, 1)
    aie.objectfifo @in(%s0, {%m}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @to_a(%m dimensionsToStream [<size = 4, stride = 1>, <size = 4, stride = 4>], {%s0}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @to_b(%m dimensionsToStream [<size = 4, stride = 1>, <size = 4, stride = 4>], {%s1}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo.link [@in] -> [@to_a, @to_b] ([] []) {mode = #aie.link_mode<time>}
  }
}

// -----

// CHECK-LABEL: module @merge_layout
// CHECK:       aie.dma_start(S2MM, 0, ^[[F0:bb[0-9]+]], ^{{bb[0-9]+}})
// CHECK:       ^[[F0]]:
// CHECK:         aie.dma_bd(%{{.*}} : memref<16xi32> offset = 0 len = 16 sizes = [4, 4] strides = [1, 4])
// CHECK:         aie.dma_bd(%{{.*}} : memref<16xi32> offset = 0 len = 16 sizes = [4, 4] strides = [1, 4])
module @merge_layout {
  aie.device(npu2) {
    %s0 = aie.tile(0, 0)
    %s1 = aie.tile(1, 0)
    %m = aie.tile(0, 1)
    aie.objectfifo @a(%s0, {%m dimensionsFromStream [<size = 4, stride = 1>, <size = 4, stride = 4>]}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @b(%s1, {%m dimensionsFromStream [<size = 4, stride = 1>, <size = 4, stride = 4>]}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @ab(%m, {%s0}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo.link [@a, @b] -> [@ab] ([] []) {mode = #aie.link_mode<time>}
  }
}
