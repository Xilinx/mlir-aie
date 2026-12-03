//===- allocate_distribute_in_place_broadcast.mlir -------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --split-input-file --aie-objectfifo-split %s | FileCheck %s --check-prefix=SPLIT

// A fifo a distribute on its producer's tile reads, with other readers too,
// allocated on that tile: its producer fills the distribute's pool in place,
// and each other reader drains a whole-object segment of its own there, in
// place where it reaches the pool, else through one broadcast. Nothing moves
// into the distribute: no receiving channel on the producer's tile
// (allocate_distribute_in_place_lowered.mlir lowers it).

// SPLIT-LABEL: module @distribute_and_a_far_reader
// SPLIT:       %[[T:.*]] = aie.tile(0, 2)
// SPLIT-NOT:   @l__cons0__dma
// SPLIT-DAG:   aie.objectfifo.pool @l__cons0__pool(%[[T]])
// SPLIT-DAG:   aie.objectfifo.segment @s0 {offset = 0 : i32, size = 16 : i32}
// SPLIT-DAG:   aie.objectfifo.segment @s1 {offset = 0 : i32, size = 8 : i32}
// SPLIT-DAG:   aie.objectfifo.segment @s2 {offset = 8 : i32, size = 8 : i32}
// SPLIT-DAG:   aie.objectfifo.core_endpoint @l__prod(%[[T]]) fills @l__cons0__pool {segments = [@s0, @s1, @s2]}
// SPLIT-DAG:   aie.objectfifo.dma_endpoint @l__prod__dma(%[[T]]) drains @l__cons0__pool {fifoName = "l", segments = [@s0]}
// SPLIT-DAG:   aie.route from @l__prod__dma to [@l__cons1__dma]
// SPLIT-DAG:   aie.objectfifo.dma_endpoint @o0__prod__dma(%[[T]]) drains @l__cons0__pool {fifoName = "o0", segments = [@s1]}
// SPLIT-DAG:   aie.objectfifo.dma_endpoint @o1__prod__dma(%[[T]]) drains @l__cons0__pool {fifoName = "o1", segments = [@s2]}
// SPLIT:       aie.core
module @distribute_and_a_far_reader {
  aie.device(npu2_1col) {
    %t = aie.tile(0, 2)
    %a = aie.tile(0, 3)
    %b = aie.tile(0, 4)
    %f = aie.tile(0, 5)
    aie.objectfifo @l(%t, {%t, %f}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @o0(%t, {%a}, 2 : i32) : !aie.objectfifo<memref<8xi32>>
    aie.objectfifo @o1(%t, {%b}, 2 : i32) : !aie.objectfifo<memref<8xi32>>
    aie.objectfifo.link [@l] -> [@o0, @o1] ([] [0, 8])
    aie.objectfifo.allocate @l (%t)
    aie.core(%t) {
      %0 = aie.objectfifo.acquire @l(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @l(Produce, 1)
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
    aie.core(%f) {
      %0 = aie.objectfifo.acquire @l(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @l(Consume, 1)
      aie.end
    }
  }
}

// -----

// A reader north of the producer reaches its memory: it drains its segment in
// place, and nothing leaves the tile but the distribute's pieces.

// SPLIT-LABEL: module @distribute_and_a_neighbour
// SPLIT-NOT:   @l__prod__dma
// SPLIT-NOT:   @l__cons0__dma
// SPLIT-DAG:   aie.objectfifo.core_endpoint @l__prod(%{{.*}}) fills @l__cons0__pool {segments = [@s0, @s1, @s2]}
// SPLIT-DAG:   aie.objectfifo.core_endpoint @l__cons1(%{{.*}}) drains @l__cons0__pool {segments = [@s0]}
// SPLIT:       aie.core
module @distribute_and_a_neighbour {
  aie.device(npu2_1col) {
    %t = aie.tile(0, 2)
    %n = aie.tile(0, 3)
    %a = aie.tile(0, 4)
    %b = aie.tile(0, 5)
    aie.objectfifo @l(%t, {%t, %n}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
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

// The producer's own core reads the fifo too, through the tile's end after
// the distribute's: it drains its segment in place.

// SPLIT-LABEL: module @distribute_and_its_own_core
// SPLIT-NOT:   @l__prod__dma
// SPLIT-NOT:   @l__cons0__dma
// SPLIT-DAG:   aie.objectfifo.core_endpoint @l__prod(%{{.*}}) fills @l__cons0__pool {segments = [@s0, @s1, @s2]}
// SPLIT-DAG:   aie.objectfifo.core_endpoint @l__cons1(%{{.*}}) drains @l__cons0__pool {segments = [@s0]}
// SPLIT:       aie.core
module @distribute_and_its_own_core {
  aie.device(npu2_1col) {
    %t = aie.tile(0, 2)
    %a = aie.tile(0, 4)
    %b = aie.tile(0, 5)
    aie.objectfifo @l(%t, {%t, %t}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @o0(%t, {%a}, 2 : i32) : !aie.objectfifo<memref<8xi32>>
    aie.objectfifo @o1(%t, {%b}, 2 : i32) : !aie.objectfifo<memref<8xi32>>
    aie.objectfifo.link [@l] -> [@o0, @o1] ([] [0, 8])
    aie.objectfifo.allocate @l (%t)
    aie.core(%t) {
      %0 = aie.objectfifo.acquire @l(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @l(Produce, 1)
      %1 = aie.objectfifo.acquire @l(Consume, 1) : memref<16xi32>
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
