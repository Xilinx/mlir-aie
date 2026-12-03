//===- walk_split.mlir -----------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --split-input-file --aie-objectFifo-stateful-transform --aie-assign-bd-ids %s | FileCheck %s

// A walk's dimensions must each fit their BD fields: the tile's last field,
// where the walk fills them all, has no wrap (a mem tile's D3, a core's D2),
// and the others hold 1023 steps on a mem tile and 255 on a core. A
// dimension past its field is split in two, outermost first, its inner part
// the most steps of it the field holds, and the chain peels what is then
// too deep: the fewer BDs of that or of peeling as written.

// GEMM's two column lanes into 128 rows: the 128 is the mem tile's D3, so
// one BD walks it as written.
// CHECK-LABEL: module @memtile_outer128
// CHECK:       aie.dma_bd(%in__cons__buf0 : memref<16384xbf16> offset = 0 len = 16384 sizes = [128, 2, 2, 32] strides = [32, 8192, 4096, 1]) {bd_id

// A transpose whose 2048 steps a mem tile's D2 does not hold: split into
// 4 x 512, one BD of four dimensions.
// CHECK-LABEL: module @memtile_wrap_split
// CHECK:       aie.dma_bd(%in__cons__buf0 : memref<16384xi32> offset = 0 len = 16384 sizes = [4, 512, 2, 4] strides = [512, 1, 2048, 4096]) {bd_id

// A walk whose 512 steps a core's D1 does not hold: split into 4 x 128,
// four dimensions, so the chain peels the outer 2: two BDs, where peeling
// alone would have taken 1024.
// CHECK-LABEL: module @core_wrap_chain
// CHECK:       aie.dma_bd(%c__buf0 : memref<4096xi32> offset = 0 len = 2048 sizes = [4, 128, 4] strides = [1024, 8, 2]) {bd_id = 0 : i32, next_bd_id = 1 : i32}
// CHECK:       aie.dma_bd(%c__buf0 : memref<4096xi32> offset = 1 len = 2048 sizes = [4, 128, 4] strides = [1024, 8, 2]) {bd_id = 1 : i32, next_bd_id = 0 : i32}

// A walk in order over its whole object is a linear transfer: 262144 bf16
// past one mem tile BD's length moves as two equal pieces.
// CHECK-LABEL: module @memtile_in_order_long
// CHECK:       aie.dma_bd(%in__cons__buf0 : memref<262144xbf16> offset = 0 len = 131072) {bd_id
// CHECK:       aie.dma_bd(%in__cons__buf0 : memref<262144xbf16> offset = 131072 len = 131072) {bd_id

module @memtile_outer128 {
  aie.device(npu2) {
    %shim = aie.tile(0, 0)
    %mem = aie.tile(0, 1)
    aie.objectfifo @in(%shim, {%mem}, 1 : i32) : !aie.objectfifo<memref<16384xbf16>>
    aie.objectfifo @out(%mem dimensionsToStream [<size = 128, stride = 32>, <size = 2, stride = 8192>, <size = 2, stride = 4096>, <size = 32, stride = 1>], {%shim}, 1 : i32) : !aie.objectfifo<memref<16384xbf16>>
    aie.objectfifo.link [@in] -> [@out] ([] [])
  }
}

// -----

module @memtile_wrap_split {
  aie.device(npu2) {
    %shim = aie.tile(0, 0)
    %mem = aie.tile(0, 1)
    aie.objectfifo @in(%shim, {%mem}, 1 : i32) : !aie.objectfifo<memref<16384xi32>>
    aie.objectfifo @out(%mem dimensionsToStream [<size = 2048, stride = 1>, <size = 2, stride = 2048>, <size = 4, stride = 4096>], {%shim}, 1 : i32) : !aie.objectfifo<memref<16384xi32>>
    aie.objectfifo.link [@in] -> [@out] ([] [])
  }
}

// -----

module @core_wrap_chain {
  aie.device(npu2) {
    %shim = aie.tile(0, 0)
    %core = aie.tile(0, 2)
    aie.objectfifo @c(%core dimensionsToStream [<size = 2, stride = 1>, <size = 512, stride = 8>, <size = 4, stride = 2>], {%shim}, 1 : i32) : !aie.objectfifo<memref<4096xi32>>
    aie.core(%core) {
      %0 = aie.objectfifo.acquire @c(Produce, 1) : memref<4096xi32>
      aie.objectfifo.release @c(Produce, 1)
      aie.end
    }
  }
}

// -----

module @memtile_in_order_long {
  aie.device(npu2) {
    %shim = aie.tile(0, 0)
    %mem = aie.tile(0, 1)
    aie.objectfifo @in(%shim, {%mem}, 1 : i32) : !aie.objectfifo<memref<262144xbf16>>
    aie.objectfifo @out(%mem dimensionsToStream [<size = 262144, stride = 1>], {%shim}, 1 : i32) : !aie.objectfifo<memref<262144xbf16>>
    aie.objectfifo.link [@in] -> [@out] ([] [])
  }
}
