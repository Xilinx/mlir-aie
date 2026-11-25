//===- allocate_distribute_in_place_reader_placed.mlir ---------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --split-input-file --aie-place-tiles --aie-objectfifo-split %s | FileCheck %s

// Where the sequential placer puts an unplaced reader of a fifo filling its
// distribute's pool in place (allocate_distribute_in_place_broadcast.mlir):
// its place decides whether it reads the pool there or the broadcast, so it is
// charged the broadcast's channels only placed out of the pool's reach.

// The reader's two receiving channels go to @x and @y: it fits only reading
// @l in place, beside the producer.

// CHECK-LABEL: module @reader_unplaced
// CHECK:       %[[R:.*]] = aie.tile(0, 3)
// CHECK:       aie.objectfifo.core_endpoint @l__cons1(%[[R]]) drains @l__cons0__pool {segments = [@s0]}
// CHECK-NOT:   @l__prod__dma
// CHECK-NOT:   @l__cons1__dma
module @reader_unplaced {
  aie.device(npu2_1col) {
    %s = aie.tile(0, 0)
    %t = aie.logical_tile<CoreTile>(0, 2)
    %link = aie.logical_tile<CoreTile>(0, 2)
    %b = aie.logical_tile<CoreTile>(0, 4)
    %f = aie.logical_tile<CoreTile>(?, ?)
    aie.objectfifo @l(%t, {%link, %f}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @o0(%link, {%t}, 2 : i32) : !aie.objectfifo<memref<8xi32>>
    aie.objectfifo.allocate @o0 (%link)
    aie.objectfifo @o1(%link, {%b}, 2 : i32) : !aie.objectfifo<memref<8xi32>>
    aie.objectfifo.link [@l] -> [@o0, @o1] ([] [0, 8])
    aie.objectfifo.allocate @l (%link)
    aie.objectfifo @x(%s, {%f}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @y(%s, {%f}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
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
      %0 = aie.objectfifo.acquire @x(Consume, 1) : memref<16xi32>
      %1 = aie.objectfifo.acquire @y(Consume, 1) : memref<16xi32>
      %2 = aie.objectfifo.acquire @l(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @x(Consume, 1)
      aie.objectfifo.release @y(Consume, 1)
      aie.objectfifo.release @l(Consume, 1)
      aie.end
    }
  }
}

// -----

// The same reader pinned beside the producer.

// CHECK-LABEL: module @reader_pinned_in_reach
// CHECK:       %[[R:.*]] = aie.tile(0, 3)
// CHECK:       aie.objectfifo.core_endpoint @l__cons1(%[[R]]) drains @l__cons0__pool {segments = [@s0]}
// CHECK-NOT:   @l__prod__dma
// CHECK-NOT:   @l__cons1__dma
module @reader_pinned_in_reach {
  aie.device(npu2_1col) {
    %s = aie.tile(0, 0)
    %t = aie.logical_tile<CoreTile>(0, 2)
    %link = aie.logical_tile<CoreTile>(0, 2)
    %b = aie.logical_tile<CoreTile>(0, 4)
    %f = aie.logical_tile<CoreTile>(0, 3)
    aie.objectfifo @l(%t, {%link, %f}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @o0(%link, {%t}, 2 : i32) : !aie.objectfifo<memref<8xi32>>
    aie.objectfifo.allocate @o0 (%link)
    aie.objectfifo @o1(%link, {%b}, 2 : i32) : !aie.objectfifo<memref<8xi32>>
    aie.objectfifo.link [@l] -> [@o0, @o1] ([] [0, 8])
    aie.objectfifo.allocate @l (%link)
    aie.objectfifo @x(%s, {%f}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @y(%s, {%f}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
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
      %0 = aie.objectfifo.acquire @x(Consume, 1) : memref<16xi32>
      %1 = aie.objectfifo.acquire @y(Consume, 1) : memref<16xi32>
      %2 = aie.objectfifo.acquire @l(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @x(Consume, 1)
      aie.objectfifo.release @y(Consume, 1)
      aie.objectfifo.release @l(Consume, 1)
      aie.end
    }
  }
}

// -----

// A reader with channels to spare lands in reach all the same, and reads in
// place.

// CHECK-LABEL: module @reader_unplaced_with_room
// CHECK:       %[[R:.*]] = aie.tile(0, 3)
// CHECK:       aie.objectfifo.core_endpoint @l__cons1(%[[R]]) drains @l__cons0__pool {segments = [@s0]}
// CHECK-NOT:   @l__prod__dma
// CHECK-NOT:   @l__cons1__dma
module @reader_unplaced_with_room {
  aie.device(npu2_1col) {
    %s = aie.tile(0, 0)
    %t = aie.logical_tile<CoreTile>(0, 2)
    %link = aie.logical_tile<CoreTile>(0, 2)
    %b = aie.logical_tile<CoreTile>(0, 4)
    %f = aie.logical_tile<CoreTile>(?, ?)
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
      %2 = aie.objectfifo.acquire @l(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @l(Consume, 1)
      aie.end
    }
  }
}

// -----

// Reach is the reader's to the producer's memory: on AIE2 a core reaches its
// west neighbour's memory, not its east one's, though that neighbour's core
// reaches its own. With (1, 2) and (1, 4) taken, the reader that must read in
// place goes east of the producer at (1, 3), not west.

// CHECK-LABEL: module @reader_east_of_producer
// CHECK:       %[[R:.*]] = aie.tile(2, 3)
// CHECK:       aie.objectfifo.core_endpoint @l__cons1(%[[R]]) drains @l__cons0__pool {segments = [@s0]}
// CHECK-NOT:   @l__prod__dma
// CHECK-NOT:   @l__cons1__dma
module @reader_east_of_producer {
  aie.device(npu2) {
    %s = aie.tile(1, 0)
    %t = aie.logical_tile<CoreTile>(1, 3)
    %link = aie.logical_tile<CoreTile>(1, 3)
    %a = aie.tile(1, 2)
    %b = aie.tile(1, 4)
    %f = aie.logical_tile<CoreTile>(?, ?)
    aie.objectfifo @l(%t, {%link, %f}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @o0(%link, {%t}, 2 : i32) : !aie.objectfifo<memref<8xi32>>
    aie.objectfifo.allocate @o0 (%link)
    aie.objectfifo @o1(%link, {%b}, 2 : i32) : !aie.objectfifo<memref<8xi32>>
    aie.objectfifo.link [@l] -> [@o0, @o1] ([] [0, 8])
    aie.objectfifo.allocate @l (%link)
    aie.objectfifo @x(%s, {%f}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @y(%s, {%f}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.core(%t) {
      %0 = aie.objectfifo.acquire @l(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @l(Produce, 1)
      %1 = aie.objectfifo.acquire @o0(Consume, 1) : memref<8xi32>
      aie.objectfifo.release @o0(Consume, 1)
      aie.end
    }
    aie.core(%a) {
      aie.end
    }
    aie.core(%b) {
      %0 = aie.objectfifo.acquire @o1(Consume, 1) : memref<8xi32>
      aie.objectfifo.release @o1(Consume, 1)
      aie.end
    }
    aie.core(%f) {
      %0 = aie.objectfifo.acquire @x(Consume, 1) : memref<16xi32>
      %1 = aie.objectfifo.acquire @y(Consume, 1) : memref<16xi32>
      %2 = aie.objectfifo.acquire @l(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @x(Consume, 1)
      aie.objectfifo.release @y(Consume, 1)
      aie.objectfifo.release @l(Consume, 1)
      aie.end
    }
  }
}

// -----

// Readers out of reach share one broadcast: with the producer's other sending
// channel taken by @out and every tile in reach of (1, 3) taken, two readers
// land apart from it and take its one remaining channel together.

// CHECK-LABEL: module @two_far_readers_one_broadcast
// CHECK:       aie.objectfifo.dma_endpoint @l__prod__dma(%{{.*}}) drains @l__cons0__pool
// CHECK:       aie.objectfifo.dma_endpoint @l__cons1__dma
// CHECK:       aie.objectfifo.dma_endpoint @l__cons2__dma
module @two_far_readers_one_broadcast {
  aie.device(npu2) {
    %s = aie.tile(1, 0)
    %t = aie.logical_tile<CoreTile>(1, 3)
    %link = aie.logical_tile<CoreTile>(1, 3)
    %a = aie.tile(1, 2)
    %b = aie.tile(1, 4)
    %c = aie.tile(2, 3)
    %f1 = aie.logical_tile<CoreTile>(?, ?)
    %f2 = aie.logical_tile<CoreTile>(?, ?)
    aie.objectfifo @l(%t, {%link, %f1, %f2}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @o0(%link, {%t}, 2 : i32) : !aie.objectfifo<memref<8xi32>>
    aie.objectfifo.allocate @o0 (%link)
    aie.objectfifo @o1(%link, {%t}, 2 : i32) : !aie.objectfifo<memref<8xi32>>
    aie.objectfifo.allocate @o1 (%link)
    aie.objectfifo.link [@l] -> [@o0, @o1] ([] [0, 8])
    aie.objectfifo.allocate @l (%link)
    aie.objectfifo @out(%t, {%s}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.core(%t) {
      %0 = aie.objectfifo.acquire @l(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @l(Produce, 1)
      %1 = aie.objectfifo.acquire @o0(Consume, 1) : memref<8xi32>
      aie.objectfifo.release @o0(Consume, 1)
      %2 = aie.objectfifo.acquire @o1(Consume, 1) : memref<8xi32>
      aie.objectfifo.release @o1(Consume, 1)
      %3 = aie.objectfifo.acquire @out(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @out(Produce, 1)
      aie.end
    }
    aie.core(%a) {
      aie.end
    }
    aie.core(%b) {
      aie.end
    }
    aie.core(%c) {
      aie.end
    }
    aie.core(%f1) {
      %0 = aie.objectfifo.acquire @l(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @l(Consume, 1)
      aie.end
    }
    aie.core(%f2) {
      %0 = aie.objectfifo.acquire @l(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @l(Consume, 1)
      aie.end
    }
  }
}
