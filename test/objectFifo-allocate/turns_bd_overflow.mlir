//===- turns_bd_overflow.mlir ----------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: not aie-opt --aie-objectfifo-split --aie-objectfifo-allocate %s 2>&1 | FileCheck %s

// Placed by hand, @a and @b share a mem tile, their pools 5 and 7 deep and
// both drains walking dimensions, so neither can be walked whole: unrolled,
// their turns take 70 descriptors, past the channel's. Allocation refuses the
// turns and says why, where it took them and then ran out of BD ids ("needs
// 70 buffer descriptors") before.

// CHECK: error: 'aie.tile' op number of input DMA channel exceeded!
// CHECK: note: @a__cons__dma and @b__cons__dma take no turns on one channel: unrolled to whole passes over their pools, the turns take more buffer descriptors than the channel has
// CHECK-NOT: needs 70 buffer descriptors

module @deep_walk2 {
  aie.device(npu2) {
    %tile_0_2 = aie.tile(0, 2)
    %mem_tile_0_1 = aie.tile(0, 1)
    %shim_noc_tile_1_0 = aie.tile(1, 0)
    %shim_noc_tile_0_0 = aie.tile(0, 0)
    aie.objectfifo @a_in(%shim_noc_tile_0_0, {%mem_tile_0_1}, 5 : i32) : !aie.objectfifo<memref<64xi32>>  
    aie.objectfifo @a(%mem_tile_0_1 dimensionsToStream [<size = 8, stride = 8>, <size = 8, stride = 1>], {%tile_0_2}, 5 : i32) : !aie.objectfifo<memref<64xi32>>  
    aie.objectfifo.link [@a_in] -> [@a]([] [])
    aie.objectfifo @b_in(%shim_noc_tile_1_0, {%mem_tile_0_1}, 7 : i32) : !aie.objectfifo<memref<64xi32>>  
    aie.objectfifo @b(%mem_tile_0_1 dimensionsToStream [<size = 8, stride = 8>, <size = 8, stride = 1>], {%tile_0_2}, 7 : i32) : !aie.objectfifo<memref<64xi32>>  
    aie.objectfifo.link [@b_in] -> [@b]([] [])
    aie.objectfifo @c(%shim_noc_tile_0_0, {%tile_0_2}, 2 : i32) : !aie.objectfifo<memref<64xi32>>  
    %core_0_2 = aie.core(%tile_0_2) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      scf.for %arg0 = %c0 to %c4 step %c1 {
        %0 = aie.objectfifo.acquire @a(Consume, 1) : memref<64xi32>
        aie.objectfifo.release @a(Consume, 1)
        %1 = aie.objectfifo.acquire @b(Consume, 1) : memref<64xi32>
        aie.objectfifo.release @b(Consume, 1)
        %2 = aie.objectfifo.acquire @c(Consume, 1) : memref<64xi32>
        aie.objectfifo.release @c(Consume, 1)
      }
      aie.end
    }
  }
}

