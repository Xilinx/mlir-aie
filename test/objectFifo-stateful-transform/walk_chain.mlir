//===- walk_chain.mlir -----------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --split-input-file --aie-objectFifo-stateful-transform --aie-assign-bd-ids %s | FileCheck %s

// A walk deeper than its tile's BD moves each object as a chain of BDs, one
// per index of its outer dimensions: a core's BD walks 3, so GEMM's C
// de-block [4, 8, 4, 8] / [256, 8, 64, 1] is four BDs of [8, 4, 8] /
// [8, 64, 1], 256 elements apart. The first takes the object's lock and the
// last gives it back. With A and B, the core spends 2 + 2 + 2 x 4 = 12 of its
// 16 BD ids.

// CHECK-LABEL: module @gemm_core
// CHECK:       aie.mem(%{{.*}}tile_0_2)
// CHECK:         aie.dma_start(MM2S, 0, ^[[C0:bb[0-9]+]], ^{{bb[0-9]+}})
// CHECK:       ^[[C0]]:
// CHECK:         aie.use_lock(%[[CONS:c__conslock0]], AcquireGreaterEqual, %{{.*}})
// CHECK-NEXT:    aie.dma_bd(%[[BUF:.*]] : memref<1024xbf16> offset = 0 len = 256 sizes = [8, 4, 8] strides = [8, 64, 1]) {bd_id = 4 : i32, next_bd_id = 5 : i32}
// CHECK:         aie.use_lock(%[[PROD:c__prodlock0]], Release, %c0{{.*}})
// CHECK:         aie.dma_bd(%[[BUF]] : memref<1024xbf16> offset = 256 len = 256 sizes = [8, 4, 8] strides = [8, 64, 1]) {bd_id = 5 : i32, next_bd_id = 6 : i32}
// CHECK:         aie.dma_bd(%[[BUF]] : memref<1024xbf16> offset = 512 len = 256 sizes = [8, 4, 8] strides = [8, 64, 1]) {bd_id = 6 : i32, next_bd_id = 7 : i32}
// CHECK:         aie.use_lock(%[[CONS]], AcquireGreaterEqual, %{{.*}}) {acq_en = false}
// CHECK-NEXT:    aie.dma_bd(%[[BUF]] : memref<1024xbf16> offset = 768 len = 256 sizes = [8, 4, 8] strides = [8, 64, 1]) {bd_id = 7 : i32, next_bd_id = 8 : i32}
// CHECK:         aie.use_lock(%[[PROD]], Release, %c1{{.*}})
// CHECK:         aie.dma_bd(%{{.*}}buf1 : memref<1024xbf16> offset = 768 len = 256 sizes = [8, 4, 8] strides = [8, 64, 1]) {bd_id = 11 : i32, next_bd_id = 4 : i32}
module @gemm_core {
  aie.device(npu2) {
    %shim = aie.tile(0, 0)
    %mem = aie.tile(0, 1)
    %core = aie.tile(0, 2)
    aie.objectfifo @a(%mem, {%core}, 2 : i32) : !aie.objectfifo<memref<1024xbf16>>
    aie.objectfifo @b(%mem, {%core}, 2 : i32) : !aie.objectfifo<memref<1024xbf16>>
    aie.objectfifo @c(%core dimensionsToStream [<size = 4, stride = 256>, <size = 8, stride = 8>, <size = 4, stride = 64>, <size = 8, stride = 1>], {%mem}, 2 : i32) : !aie.objectfifo<memref<1024xbf16>>
    aie.objectfifo @a_in(%shim, {%mem}, 2 : i32) : !aie.objectfifo<memref<1024xbf16>>
    aie.objectfifo.link [@a_in] -> [@a] ([] [])
    aie.objectfifo @b_in(%shim, {%mem}, 2 : i32) : !aie.objectfifo<memref<1024xbf16>>
    aie.objectfifo.link [@b_in] -> [@b] ([] [])
    aie.objectfifo @c_out(%mem, {%shim}, 2 : i32) : !aie.objectfifo<memref<1024xbf16>>
    aie.objectfifo.link [@c] -> [@c_out] ([] [])
    aie.core(%core) {
      %0 = aie.objectfifo.acquire @a(Consume, 1) : memref<1024xbf16>
      %1 = aie.objectfifo.acquire @b(Consume, 1) : memref<1024xbf16>
      %2 = aie.objectfifo.acquire @c(Produce, 1) : memref<1024xbf16>
      aie.objectfifo.release @a(Consume, 1)
      aie.objectfifo.release @b(Consume, 1)
      aie.objectfifo.release @c(Produce, 1)
      aie.end
    }
  }
}

// -----

// A mem tile's BD walks 4 dimensions: the same walk is one BD an object.
// CHECK-LABEL: module @memtile_walk
// CHECK:         aie.dma_start(MM2S, 0, ^[[M0:bb[0-9]+]], ^{{bb[0-9]+}})
// CHECK:       ^[[M0]]:
// CHECK:         aie.dma_bd(%{{.*}} : memref<1024xbf16> offset = 0 len = 1024 sizes = [4, 8, 4, 8] strides = [256, 8, 64, 1]) {bd_id = {{[0-9]+}} : i32, next_bd_id = [[NEXT:[0-9]+]] : i32}
// CHECK-NOT:     offset = 256
// CHECK:         aie.dma_bd(%{{.*}} : memref<1024xbf16> offset = 0 len = 1024 sizes = [4, 8, 4, 8] strides = [256, 8, 64, 1]) {bd_id = [[NEXT]] : i32
module @memtile_walk {
  aie.device(npu2) {
    %shim = aie.tile(0, 0)
    %mem = aie.tile(0, 1)
    aie.objectfifo @c(%shim, {%mem}, 2 : i32) : !aie.objectfifo<memref<1024xbf16>>
    aie.objectfifo @c_out(%mem dimensionsToStream [<size = 4, stride = 256>, <size = 8, stride = 8>, <size = 4, stride = 64>, <size = 8, stride = 1>], {%shim}, 2 : i32) : !aie.objectfifo<memref<1024xbf16>>
    aie.objectfifo.link [@c] -> [@c_out] ([] [])
  }
}
