//===- allocate_distribute_in_place_far_join.mlir --------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --aie-place-tiles --aie-objectfifo-split %s | FileCheck %s
// RUN: aie-opt --aie-place-tiles --aie-objectFifo-stateful-transform %s | FileCheck %s --check-prefix=LOWERED

// A fifo filling its distribute's pool in place, read also by a join on the
// mem tile: the join's pool is its output's, so @l owns one link's pool only
// and still fills it in place; the broadcast takes the join's input, and the
// whole design lowers.

// CHECK:  aie.objectfifo.core_endpoint @l__prod(%[[T:.*]]) fills @l__cons0__pool {segments = [@s0, @s1, @s2]}
// CHECK:  aie.objectfifo.dma_endpoint @l__prod__dma(%[[T]]) drains @l__cons0__pool {fifoName = "l", segments = [@s0]}
// CHECK:  aie.objectfifo.dma_endpoint @l__cons1__dma(%[[M:.*]]) fills @j__pool {fifoName = "l", segments = [@s0]}
// CHECK:  aie.route from @l__prod__dma to [@l__cons1__dma]
// CHECK:  aie.objectfifo.core_endpoint @o0__cons(%[[T]]) drains @l__cons0__pool {segments = [@s1]}

// LOWERED: aie.flow(%tile_0_2, DMA : 0, %mem_tile_0_1, DMA : 0)
// LOWERED: aie.mem(%tile_0_2)
// LOWERED: aie.dma_bd(%l__cons0__buf0 : memref<16xi32> offset = 0 len = 16)
module @far_join_fits {
  aie.device(npu2_1col) {
    %t = aie.logical_tile<CoreTile>(0, 2)
    %link = aie.logical_tile<CoreTile>(0, 2)
    %b = aie.logical_tile<CoreTile>(0, 4)
    %x = aie.logical_tile<CoreTile>(0, 3)
    %f = aie.logical_tile<CoreTile>(0, 5)
    %m = aie.logical_tile<MemTile>(0, 1)
    aie.objectfifo @l(%t, {%link, %m}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @o0(%link, {%t}, 2 : i32) : !aie.objectfifo<memref<8xi32>>
    aie.objectfifo.allocate @o0 (%link)
    aie.objectfifo @o1(%link, {%b}, 2 : i32) : !aie.objectfifo<memref<8xi32>>
    aie.objectfifo.link [@l] -> [@o0, @o1] ([] [0, 8])
    aie.objectfifo.allocate @l (%link)
    aie.objectfifo @y(%x, {%m}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @j(%m, {%f}, 2 : i32) : !aie.objectfifo<memref<32xi32>>
    aie.objectfifo.link [@l, @y] -> [@j] ([0, 16] [])
    aie.core(%t) {
      %0 = aie.objectfifo.acquire @l(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @l(Produce, 1)
      %1 = aie.objectfifo.acquire @o0(Consume, 1) : memref<8xi32>
      aie.objectfifo.release @o0(Consume, 1)
      aie.end
    }
    aie.core(%b) {
      %0 = aie.objectfifo.acquire @o1(Consume, 1) : memref<8xi32>
      aie.objectfifo.release @o1(Consume, 1)
      aie.end
    }
    aie.core(%x) {
      %0 = aie.objectfifo.acquire @y(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @y(Produce, 1)
      aie.end
    }
    aie.core(%f) {
      %0 = aie.objectfifo.acquire @j(Consume, 1) : memref<32xi32>
      aie.objectfifo.release @j(Consume, 1)
      aie.end
    }
  }
}
