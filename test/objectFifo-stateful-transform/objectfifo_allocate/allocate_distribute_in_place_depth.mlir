//===- allocate_distribute_in_place_depth.mlir -----------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --split-input-file --aie-place-tiles --aie-objectfifo-split %s | FileCheck %s

// A fifo filling its distribute's pool in place (allocate_distribute_in_place_
// broadcast.mlir), its other reader kept 6 objects per end. The pool holds what
// the ends on it keep: a reader through the broadcast keeps its 6 in a pool
// of its own, so the distribute's stays at 2; a reader in place keeps them in
// the distribute's, which takes 6.

// CHECK-LABEL: module @far_reader_keeps_its_own
// CHECK-DAG:   aie.objectfifo.pool @l__cons0__pool(%{{.*}}) {depth = 2 : i32
// CHECK-DAG:   aie.objectfifo.pool @l__cons1__pool(%{{.*}}) {depth = 6 : i32
module @far_reader_keeps_its_own {
  aie.device(npu2_1col) {
    %t = aie.tile(0, 2)
    %a = aie.tile(0, 3)
    %b = aie.tile(0, 4)
    %f = aie.tile(0, 5)
    aie.objectfifo @l(%t, {%t, %f}, [2, 2, 6]) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @o0(%t, {%a}, 2 : i32) : !aie.objectfifo<memref<8xi32>>
    aie.objectfifo @o1(%t, {%b}, 2 : i32) : !aie.objectfifo<memref<8xi32>>
    aie.objectfifo.link [@l] -> [@o0, @o1] ([] [0, 8])
    aie.objectfifo.allocate @l (%t)
    aie.core(%t) {
      %0 = aie.objectfifo.acquire @l(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @l(Produce, 1)
      aie.end
    }
    aie.core(%f) {
      %0 = aie.objectfifo.acquire @l(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @l(Consume, 1)
      aie.end
    }
  }
}

// -----

// CHECK-LABEL: module @neighbour_keeps_its_in_place
// CHECK:       aie.objectfifo.pool @l__cons0__pool(%{{.*}}) {depth = 6 : i32
module @neighbour_keeps_its_in_place {
  aie.device(npu2_1col) {
    %t = aie.tile(0, 2)
    %n = aie.tile(0, 3)
    %a = aie.tile(0, 4)
    %b = aie.tile(0, 5)
    aie.objectfifo @l(%t, {%t, %n}, [2, 2, 6]) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @o0(%t, {%a}, 2 : i32) : !aie.objectfifo<memref<8xi32>>
    aie.objectfifo @o1(%t, {%b}, 2 : i32) : !aie.objectfifo<memref<8xi32>>
    aie.objectfifo.link [@l] -> [@o0, @o1] ([] [0, 8])
    aie.objectfifo.allocate @l (%t)
    aie.core(%t) {
      %0 = aie.objectfifo.acquire @l(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @l(Produce, 1)
      aie.end
    }
    aie.core(%n) {
      %0 = aie.objectfifo.acquire @l(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @l(Consume, 1)
      aie.end
    }
  }
}

// -----

// The producer and the distribute as two tile ops at one position, as IRON
// gives each worker and link its own, the fifo allocated on the link's: still
// filled in place, its neighbouring reader draining it there, nothing received
// on the tile.

// CHECK-LABEL: module @two_tile_ops_at_one_position
// CHECK-NOT:   @l__cons0__dma
// CHECK-NOT:   @l__prod__dma
// CHECK-DAG:   aie.objectfifo.core_endpoint @l__prod(%{{.*}}) fills @l__cons0__pool {segments = [@s0, @s1, @s2]}
// CHECK-DAG:   aie.objectfifo.core_endpoint @l__cons1(%{{.*}}) drains @l__cons0__pool {segments = [@s0]}
module @two_tile_ops_at_one_position {
  aie.device(npu2_1col) {
    %t = aie.logical_tile<CoreTile>(0, 2)
    %link = aie.logical_tile<CoreTile>(0, 2)
    %n = aie.logical_tile<CoreTile>(0, 3)
    %a = aie.logical_tile<CoreTile>(0, 4)
    %b = aie.logical_tile<CoreTile>(0, 5)
    aie.objectfifo @l(%t, {%link, %n}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @o0(%link, {%a}, 2 : i32) : !aie.objectfifo<memref<8xi32>>
    aie.objectfifo @o1(%link, {%b}, 2 : i32) : !aie.objectfifo<memref<8xi32>>
    aie.objectfifo.link [@l] -> [@o0, @o1] ([] [0, 8])
    aie.objectfifo.allocate @l (%link)
    aie.core(%t) {
      %0 = aie.objectfifo.acquire @l(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @l(Produce, 1)
      aie.end
    }
    aie.core(%n) {
      %0 = aie.objectfifo.acquire @l(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @l(Consume, 1)
      aie.end
    }
    aie.core(%a) {
      %0 = aie.objectfifo.acquire @o0(Consume, 1) : memref<8xi32>
      aie.objectfifo.release @o0(Consume, 1)
      aie.end
    }
    aie.core(%b) {
      %0 = aie.objectfifo.acquire @o1(Consume, 1) : memref<8xi32>
      aie.objectfifo.release @o1(Consume, 1)
      aie.end
    }
  }
}

// -----

// The same with its other reader far off, under the sequential placer: only
// the producer and the distribute must reach the pool; the far reader gets the
// broadcast, its channels counted. The core reads the first piece in place
// too, so the tile's two sending channels carry the second piece and the
// broadcast.

// CHECK-LABEL: module @two_tile_ops_and_a_far_reader
// CHECK-NOT:   @l__cons0__dma
// CHECK-DAG:   aie.objectfifo.core_endpoint @l__prod(%{{.*}}) fills @l__cons0__pool {segments = [@s0, @s1, @s2]}
// CHECK-DAG:   aie.objectfifo.dma_endpoint @l__prod__dma(%{{.*}}) drains @l__cons0__pool {fifoName = "l", segments = [@s0]}
// CHECK-DAG:   aie.objectfifo.core_endpoint @o0__cons(%{{.*}}) drains @l__cons0__pool {segments = [@s1]}
// CHECK-DAG:   aie.route from @l__prod__dma to [@l__cons1__dma]
module @two_tile_ops_and_a_far_reader {
  aie.device(npu2_1col) {
    %t = aie.logical_tile<CoreTile>(0, 2)
    %link = aie.logical_tile<CoreTile>(0, 2)
    %b = aie.logical_tile<CoreTile>(0, 4)
    %f = aie.logical_tile<CoreTile>(0, 5)
    aie.objectfifo @l(%t, {%link, %f}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @o0(%link, {%t}, 2 : i32) : !aie.objectfifo<memref<8xi32>>
    aie.objectfifo.allocate @o0 (%link)
    aie.objectfifo @o1(%link, {%b}, 2 : i32) : !aie.objectfifo<memref<8xi32>>
    aie.objectfifo.link [@l] -> [@o0, @o1] ([] [0, 8])
    aie.objectfifo.allocate @l (%link)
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
    aie.core(%f) {
      %0 = aie.objectfifo.acquire @l(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @l(Consume, 1)
      aie.end
    }
  }
}
