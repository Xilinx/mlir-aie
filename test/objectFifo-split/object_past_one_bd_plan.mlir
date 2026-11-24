//===- object_past_one_bd_plan.mlir ----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --split-input-file --aie-objectfifo-split %s | FileCheck %s

// An object past one BD's length (131071 words on an npu2 mem tile, 16383 on
// a core tile) moves as a chain of BDs wherever the split's endpoint chains
// it, and the plan the placers take from plannedDmaEnd counts the same chain:
// on an end with no link, on a link carrying a packet header, and on both
// sides of a repeating link, a merge and a dispatch. A merge's fill and a
// dispatch's drain are one end made from the link's first output or input,
// with no dimensions, so its plan is that end's.

// A mem tile producer with no link: two objects, each two BDs, so its pool is
// not walked whole.
// CHECK-LABEL: module @no_link_mem_tile
// CHECK: aie.objectfifo.dma_endpoint @w__prod__dma(%{{.*}}) drains @w__pool
module @no_link_mem_tile {
  aie.device(npu2) {
    %shim = aie.tile(0, 0)
    %mem = aie.tile(0, 1)
    aie.objectfifo @w(%mem, {%shim}, 2 : i32) : !aie.objectfifo<memref<262144xbf16>> = [dense<1.0> : memref<262144xbf16>, dense<2.0> : memref<262144xbf16>]
  }
}

// -----

// A core consumer with no link: 16384 words, two BDs of 8192.
// CHECK-LABEL: module @no_link_core
// CHECK: aie.objectfifo.dma_endpoint @in__cons__dma(%{{.*}}) fills @in__cons__pool
module @no_link_core {
  aie.device(npu2) {
    %shim = aie.tile(0, 0)
    %core = aie.tile(0, 2)
    aie.objectfifo @in(%shim, {%core}, 1 : i32) : !aie.objectfifo<memref<16384xf32>>
    aie.core(%core) {
      %0 = aie.objectfifo.acquire @in(Consume, 1) : memref<16384xf32>
      aie.objectfifo.release @in(Consume, 1)
      aie.end
    }
  }
}

// -----

// CHECK-LABEL: module @packet_link
// CHECK: aie.objectfifo.dma_endpoint @in__cons__dma(%{{.*}}) fills @in__cons__pool
// CHECK: aie.objectfifo.dma_endpoint @in_fwd__prod__dma(%{{.*}}) drains @in__cons__pool
module @packet_link {
  aie.device(npu2) {
    %shim = aie.tile(0, 0)
    %mem = aie.tile(0, 1)
    aie.objectfifo @in(%shim, {%mem}, 1 : i32) {transport = #aie.transport<dma, packet = #aie.packet_info<>>} : !aie.objectfifo<memref<262144xbf16>>
    aie.objectfifo @in_fwd(%mem, {%shim}, 1 : i32) {transport = #aie.transport<dma, packet = #aie.packet_info<>>} : !aie.objectfifo<memref<262144xbf16>>
    aie.objectfifo.link [@in] -> [@in_fwd]([] [])
  }
}

// -----

// The fill takes the repeated object once, as a chain; the drain replays the
// chain.
// CHECK-LABEL: module @repeating_link
// CHECK: aie.objectfifo.dma_endpoint @in__cons__dma(%{{.*}}) fills @in__cons__pool
// CHECK: aie.objectfifo.dma_endpoint @in_fwd__prod__dma(%{{.*}}) drains @in__cons__pool
module @repeating_link {
  aie.device(npu2) {
    %shim = aie.tile(0, 0)
    %mem = aie.tile(0, 1)
    aie.objectfifo @in(%shim, {%mem}, 1 : i32) : !aie.objectfifo<memref<262144xbf16>>
    aie.objectfifo @in_fwd(%mem, {%shim}, 1 : i32) {repeat_count = 2 : i32} : !aie.objectfifo<memref<262144xbf16>>
    aie.objectfifo.link [@in] -> [@in_fwd]([] [])
  }
}

// -----

// CHECK-LABEL: module @once_link
// CHECK: aie.objectfifo.dma_endpoint @in__cons__dma(%{{.*}}) fills @in__cons__pool
// CHECK: aie.objectfifo.dma_endpoint @in_fwd__prod__dma(%{{.*}}) drains @in__cons__pool
module @once_link {
  aie.device(npu2) {
    %shim = aie.tile(0, 0)
    %mem = aie.tile(0, 1)
    aie.objectfifo @in(%shim, {%mem}, 1 : i32) : !aie.objectfifo<memref<262144xbf16>>
    aie.objectfifo @in_fwd(%mem, {%shim}, 1 : i32) {repeat_count = 1 : i32} : !aie.objectfifo<memref<262144xbf16>>
    aie.objectfifo.link [@in] -> [@in_fwd]([] [])
  }
}

// -----

// CHECK-LABEL: module @merge
// CHECK: aie.objectfifo.dma_endpoint @ab__merge__dma(%{{.*}}) fills @ab__pool
// CHECK: aie.objectfifo.dma_endpoint @ab__prod__dma(%{{.*}}) drains @ab__pool
module @merge {
  aie.device(npu2) {
    %shim0 = aie.tile(0, 0)
    %shim1 = aie.tile(1, 0)
    %mem = aie.tile(0, 1)
    aie.objectfifo @a(%shim0, {%mem}, 1 : i32) : !aie.objectfifo<memref<262144xbf16>>
    aie.objectfifo @b(%shim1, {%mem}, 1 : i32) : !aie.objectfifo<memref<262144xbf16>>
    aie.objectfifo @ab(%mem, {%shim0}, 1 : i32) : !aie.objectfifo<memref<262144xbf16>>
    aie.objectfifo.link [@a, @b] -> [@ab]([] []) {mode = #aie.link_mode<time>}
  }
}

// -----

// CHECK-LABEL: module @dispatch
// CHECK: aie.objectfifo.dma_endpoint @in__cons__dma(%{{.*}}) fills @in__cons__pool
// CHECK: aie.objectfifo.dma_endpoint @in__dispatch__dma(%{{.*}}) drains @in__cons__pool {dispatch = [@x__cons__dma, @y__cons__dma]
module @dispatch {
  aie.device(npu2) {
    %shim0 = aie.tile(0, 0)
    %shim1 = aie.tile(1, 0)
    %mem = aie.tile(0, 1)
    aie.objectfifo @in(%shim0, {%mem}, 1 : i32) : !aie.objectfifo<memref<262144xbf16>>
    aie.objectfifo @x(%mem, {%shim0}, 1 : i32) : !aie.objectfifo<memref<262144xbf16>>
    aie.objectfifo @y(%mem, {%shim1}, 1 : i32) : !aie.objectfifo<memref<262144xbf16>>
    aie.objectfifo.link [@in] -> [@x, @y]([] []) {mode = #aie.link_mode<time>}
  }
}

// -----

// CHECK-LABEL: module @merge_dims
// CHECK: aie.objectfifo.dma_endpoint @ab__merge__dma(%{{.*}}) fills @ab__pool
module @merge_dims {
  aie.device(npu2) {
    %shim0 = aie.tile(0, 0)
    %shim1 = aie.tile(1, 0)
    %mem = aie.tile(0, 1)
    aie.objectfifo @a(%shim0, {%mem dimensionsFromStream [<size = 2, stride = 131072>, <size = 131072, stride = 1>]}, 1 : i32) : !aie.objectfifo<memref<262144xbf16>>
    aie.objectfifo @b(%shim1, {%mem}, 1 : i32) : !aie.objectfifo<memref<262144xbf16>>
    aie.objectfifo @ab(%mem, {%shim0}, 1 : i32) : !aie.objectfifo<memref<262144xbf16>>
    aie.objectfifo.link [@a, @b] -> [@ab]([] []) {mode = #aie.link_mode<time>}
  }
}

// -----

// CHECK-LABEL: module @dispatch_dims
// CHECK: aie.objectfifo.dma_endpoint @in__dispatch__dma(%{{.*}}) drains @in__cons__pool
module @dispatch_dims {
  aie.device(npu2) {
    %shim0 = aie.tile(0, 0)
    %shim1 = aie.tile(1, 0)
    %mem = aie.tile(0, 1)
    aie.objectfifo @in(%shim0, {%mem}, 1 : i32) : !aie.objectfifo<memref<262144xbf16>>
    aie.objectfifo @x(%mem dimensionsToStream [<size = 2, stride = 131072>, <size = 131072, stride = 1>], {%shim0}, 1 : i32) : !aie.objectfifo<memref<262144xbf16>>
    aie.objectfifo @y(%mem, {%shim1}, 1 : i32) : !aie.objectfifo<memref<262144xbf16>>
    aie.objectfifo.link [@in] -> [@x, @y]([] []) {mode = #aie.link_mode<time>}
  }
}
