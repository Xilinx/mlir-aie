//===- drain_in_pieces.mlir ------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --split-input-file --aie-objectfifo-split %s | FileCheck %s --check-prefix=SPLIT
// RUN: aie-opt --split-input-file --aie-objectFifo-stateful-transform --aie-assign-buffer-addresses %s | FileCheck %s --check-prefix=LOWER

// A consumer taking a whole number of pieces of each of the producer's objects
// (consumerElemType) drains each object in place, a piece at a time, where the
// two ends share the pool: no DMA end and no route. The pool holds the
// producer's objects; the consumer's endpoint takes `parts`. Its first piece
// of an object waits for the object, its last releases it, so the locks count
// whole objects however many pieces drain one.

// SPLIT-LABEL: module @pieces_from_a_neighbour
// SPLIT-DAG:   %[[P:.*]] = aie.tile(0, 2)
// SPLIT-DAG:   %[[C:.*]] = aie.tile(0, 3)
// SPLIT-NOT:   aie.objectfifo.dma_endpoint
// SPLIT-NOT:   aie.route
// SPLIT-DAG:   aie.objectfifo.pool @f__pool({{.*}}memref<8xi32>
// SPLIT-DAG:   aie.objectfifo.core_endpoint @f__prod(%[[P]]) fills @f__pool
// SPLIT-DAG:   aie.objectfifo.core_endpoint @f__cons(%[[C]]) drains @f__pool {parts = 4 : i64}

// LOWER-LABEL: module @pieces_from_a_neighbour
// LOWER-NOT:   aie.flow
// LOWER-DAG:   aie.buffer({{.*}}) {{{.*}}alias_of = @f__buf0, alias_offset = 0 : i32{{.*}}} : memref<32xi8>
// LOWER-DAG:   aie.buffer({{.*}}) {{{.*}}alias_of = @f__buf1, alias_offset = 0 : i32{{.*}}} : memref<32xi8>
// LOWER-DAG:   %[[PROD:.*]] = aie.lock({{.*}}) {init = 2 : i32, sym_name = "f__prodlock0"}
// LOWER-DAG:   %[[CONS:.*]] = aie.lock({{.*}}) {init = 0 : i32, sym_name = "f__conslock0"}
// LOWER:       aie.core
// LOWER:         aie.use_lock(%[[PROD]], AcquireGreaterEqual,
// LOWER:         aie.use_lock(%[[CONS]], Release,
// LOWER:       aie.core
// LOWER:         scf.for
// LOWER:           scf.if
// LOWER-NEXT:        aie.use_lock(%[[CONS]], AcquireGreaterEqual,
// LOWER:           %[[AT:.*]] = arith.index_cast
// LOWER:           %[[SHIFT:.*]] = arith.muli %[[AT]], %c8
// LOWER:           memref.view %{{.*}}[%[[SHIFT]]][] : memref<32xi8> to memref<2xi32>
// LOWER:           scf.if
// LOWER-NEXT:        aie.use_lock(%[[PROD]], Release,
module @pieces_from_a_neighbour {
  aie.device(npu2_1col) {
    %p = aie.tile(0, 2)
    %c = aie.tile(0, 3)
    aie.objectfifo @f(%p, {%c}, 2 : i32) : !aie.objectfifo<memref<8xi32>> -> !aie.objectfifo<memref<2xi32>>
    aie.core(%p) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      scf.for %i = %c0 to %c2 step %c1 {
        %0 = aie.objectfifo.acquire @f(Produce, 1) : memref<8xi32>
        aie.objectfifo.release @f(Produce, 1)
      }
      aie.end
    }
    aie.core(%c) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c8 = arith.constant 8 : index
      %s = arith.constant 0 : i32
      scf.for %i = %c0 to %c8 step %c1 {
        %0 = aie.objectfifo.acquire @f(Consume, 1) : memref<2xi32>
        %v = memref.load %0[%c0] : memref<2xi32>
        aie.objectfifo.release @f(Consume, 1)
      }
      aie.end
    }
  }
}

// -----

// One core fills its own objects whole and reads them back in pieces. The
// pool holds what each end keeps in the producer's objects: the consumer's 8
// pieces are 2 of them.

// SPLIT-LABEL: module @pieces_on_one_core
// SPLIT-DAG:   %[[T:.*]] = aie.tile(0, 2)
// SPLIT-NOT:   aie.objectfifo.dma_endpoint
// SPLIT-DAG:   aie.objectfifo.pool @f__pool(%[[T]]) {depth = 2 : i32{{.*}}} : memref<8xi32>
// SPLIT-DAG:   aie.objectfifo.core_endpoint @f__prod(%[[T]]) fills @f__pool
// SPLIT-DAG:   aie.objectfifo.core_endpoint @f__cons(%[[T]]) drains @f__pool {parts = 4 : i64}
module @pieces_on_one_core {
  aie.device(npu2_1col) {
    %t = aie.tile(0, 2)
    aie.objectfifo @f(%t, {%t}, [1, 8]) : !aie.objectfifo<memref<8xi32>> -> !aie.objectfifo<memref<2xi32>>
    aie.core(%t) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      %0 = aie.objectfifo.acquire @f(Produce, 1) : memref<8xi32>
      aie.objectfifo.release @f(Produce, 1)
      scf.for %i = %c0 to %c4 step %c1 {
        %1 = aie.objectfifo.acquire @f(Consume, 1) : memref<2xi32>
        aie.objectfifo.release @f(Consume, 1)
      }
      aie.end
    }
  }
}

// -----

// A join on a core's tile whose output that core drains a row at a time: the
// band hand-off. The join's pool, allocated on that tile, holds whole bands,
// which its inputs fill by DMA and the core reads in place, each band under
// both segments' locks.

// SPLIT-LABEL: module @band_on_the_link_tile
// SPLIT-DAG:   %[[T:.*]] = aie.tile(0, 2)
// SPLIT-NOT:   @band__cons__dma
// SPLIT-NOT:   @band__prod__dma
// SPLIT-DAG:   aie.objectfifo.core_endpoint @band__cons(%[[T]]) drains @[[POOL:.*pool]] {parts = 4 : i64, segments = [@s0, @s1]}
// SPLIT-DAG:   aie.objectfifo.dma_endpoint @in0__cons__dma(%[[T]]) fills
// SPLIT-DAG:   aie.objectfifo.dma_endpoint @in1__cons__dma(%[[T]]) fills

// LOWER-LABEL: module @band_on_the_link_tile
// LOWER:       aie.core(%{{.*}}tile_0_2)
// LOWER:         scf.if
// LOWER-NEXT:      aie.use_lock({{.*}}conslock0{{.*}}, AcquireGreaterEqual,
// LOWER-NEXT:      aie.use_lock({{.*}}conslock1{{.*}}, AcquireGreaterEqual,
// LOWER:         memref.view {{.*}} : memref<128xi8> to memref<8xi32>
// LOWER:         scf.if
// LOWER-NEXT:      aie.use_lock({{.*}}prodlock0{{.*}}, Release,
// LOWER-NEXT:      aie.use_lock({{.*}}prodlock1{{.*}}, Release,
module @band_on_the_link_tile {
  aie.device(npu2_1col) {
    %t = aie.tile(0, 2)
    %a = aie.tile(0, 4)
    %b = aie.tile(0, 5)
    aie.objectfifo @in0(%a, {%t}, 1 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @in1(%b, {%t}, 1 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @band(%t, {%t}, 1 : i32) : !aie.objectfifo<memref<32xi32>> -> !aie.objectfifo<memref<8xi32>>
    aie.objectfifo.allocate @band(%t)
    aie.objectfifo.link [@in0, @in1] -> [@band] ([0, 16] [])
    aie.core(%a) {
      %0 = aie.objectfifo.acquire @in0(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @in0(Produce, 1)
      aie.end
    }
    aie.core(%b) {
      %0 = aie.objectfifo.acquire @in1(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @in1(Produce, 1)
      aie.end
    }
    aie.core(%t) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      scf.for %i = %c0 to %c4 step %c1 {
        %0 = aie.objectfifo.acquire @band(Consume, 1) : memref<8xi32>
        %v = memref.load %0[%c0] : memref<8xi32>
        aie.objectfifo.release @band(Consume, 1)
      }
      aie.end
    }
  }
}

// -----

// The band again, its reader keeping 8 rows (per end): the pool holds whole
// bands, the 8 rows' 2 of them.

// SPLIT-LABEL: module @band_of_eight_rows
// SPLIT: aie.objectfifo.pool @{{.*}} {depth = 2 : i32{{.*}}} : memref<32xi32>
module @band_of_eight_rows {
  aie.device(npu2_1col) {
    %t = aie.tile(0, 2)
    %a = aie.tile(0, 4)
    %b = aie.tile(0, 5)
    aie.objectfifo @in0(%a, {%t}, 1 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @in1(%b, {%t}, 1 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @band(%t, {%t}, [1, 8]) : !aie.objectfifo<memref<32xi32>> -> !aie.objectfifo<memref<8xi32>>
    aie.objectfifo.allocate @band(%t)
    aie.objectfifo.link [@in0, @in1] -> [@band] ([0, 16] [])
    aie.core(%a) {
      %0 = aie.objectfifo.acquire @in0(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @in0(Produce, 1)
      aie.end
    }
    aie.core(%b) {
      %0 = aie.objectfifo.acquire @in1(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @in1(Produce, 1)
      aie.end
    }
    aie.core(%t) {
      %0 = aie.objectfifo.acquire @band(Consume, 1) : memref<8xi32>
      aie.objectfifo.release @band(Consume, 1)
      aie.end
    }
  }
}

// -----

// A consumer core taking two pieces at once cannot drain in pieces, one at a
// time: the fifo keeps its DMAs.

// SPLIT-LABEL: module @two_at_a_time
// SPLIT:       aie.objectfifo.dma_endpoint @f__prod__dma
// SPLIT-NOT:   parts =
// LOWER-LABEL: module @two_at_a_time
// LOWER:       aie.flow(%tile_0_2, DMA : 0, %tile_0_3, DMA : 0)
module @two_at_a_time {
  aie.device(npu2_1col) {
    %p = aie.tile(0, 2)
    %c = aie.tile(0, 3)
    aie.objectfifo @f(%p, {%c}, 2 : i32) : !aie.objectfifo<memref<8xi32>> -> !aie.objectfifo<memref<2xi32>>
    aie.core(%p) {
      %0 = aie.objectfifo.acquire @f(Produce, 1) : memref<8xi32>
      aie.objectfifo.release @f(Produce, 1)
      aie.end
    }
    aie.core(%c) {
      %0:2 = aie.objectfifo.acquire @f(Consume, 2) : memref<2xi32>, memref<2xi32>
      aie.objectfifo.release @f(Consume, 2)
      aie.end
    }
  }
}

// -----

// Binary locks (AIE1) cannot wait out the pieces: the fifo still moves by DMA.

// SPLIT-LABEL: module @pieces_under_binary_locks
// SPLIT:       aie.objectfifo.dma_endpoint @f__prod__dma
// SPLIT-NOT:   parts =
module @pieces_under_binary_locks {
  aie.device(xcvc1902) {
    %p = aie.tile(1, 2)
    %c = aie.tile(1, 3)
    aie.objectfifo @f(%p, {%c}, 2 : i32) : !aie.objectfifo<memref<8xi32>> -> !aie.objectfifo<memref<2xi32>>
    aie.core(%p) {
      %0 = aie.objectfifo.acquire @f(Produce, 1) : memref<8xi32>
      aie.objectfifo.release @f(Produce, 1)
      aie.end
    }
    aie.core(%c) {
      %0 = aie.objectfifo.acquire @f(Consume, 1) : memref<2xi32>
      aie.objectfifo.release @f(Consume, 1)
      aie.end
    }
  }
}
