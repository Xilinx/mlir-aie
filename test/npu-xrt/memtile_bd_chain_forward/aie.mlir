//===- aie.mlir ------------------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// Two objects of 131072 words each, one past npu2's 131071-word BD length and
// the whole of a mem tile, pass from DDR through a placed mem tile and back.
// The mem tile's fill and drain each move an object as two chained BDs of
// 65536 words under one lock acquire and release, and wrap to their first BD
// for the second object.

module {
  aie.device(npu2_1col) {
    %shim = aie.logical_tile<ShimNOCTile>(?, ?)
    %mem = aie.logical_tile<MemTile>(?, ?)
    aie.objectfifo @in(%shim, {%mem}, 1 : i32) : !aie.objectfifo<memref<131072xi32>>
    aie.objectfifo @out(%mem, {%shim}, 1 : i32) : !aie.objectfifo<memref<131072xi32>>
    aie.objectfifo.link [@in] -> [@out]([] [])
    aie.runtime_sequence(%a : memref<262144xi32>, %b : memref<262144xi32>) {
      aiex.npu.dma_memcpy_nd (%b[0, 0, 0, 0][1, 1, 1, 262144][0, 0, 0, 1]) {id = 1 : i64, metadata = @out, issue_token = true} : memref<262144xi32>
      aiex.npu.dma_memcpy_nd (%a[0, 0, 0, 0][1, 1, 1, 262144][0, 0, 0, 1]) {id = 0 : i64, metadata = @in} : memref<262144xi32>
      aiex.npu.dma_wait {symbol = @out}
    }
  }
}
