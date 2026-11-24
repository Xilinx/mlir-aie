//===- fill_in_pieces.mlir -------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --split-input-file --aie-objectfifo-split %s | FileCheck %s --check-prefix=SPLIT
// RUN: aie-opt --split-input-file --aie-objectFifo-stateful-transform --aie-assign-buffer-addresses %s | FileCheck %s --check-prefix=LOWER

// A producer whose consumer takes several of its objects at once
// (consumerElemType) fills each of the consumer's objects in place, a piece
// at a time, where the two ends share the pool: no DMA end and no route. The
// pool holds the consumer's objects; the producer's endpoint takes `parts`.
// Its first piece of an object waits for the object, its last releases it,
// so the locks count whole objects however many pieces fill one.

// SPLIT-LABEL: module @pieces_to_a_neighbour
// SPLIT-DAG:   %[[P:.*]] = aie.tile(0, 2)
// SPLIT-DAG:   %[[C:.*]] = aie.tile(0, 3)
// SPLIT-NOT:   aie.objectfifo.dma_endpoint
// SPLIT-NOT:   aie.route
// SPLIT-DAG:   aie.objectfifo.pool @f__pool({{.*}}memref<8xi32>
// SPLIT-DAG:   aie.objectfifo.core_endpoint @f__prod(%[[P]]) fills @f__pool {parts = 4 : i64}
// SPLIT-DAG:   aie.objectfifo.core_endpoint @f__cons(%[[C]]) drains @f__pool
// SPLIT:       aie.core

// LOWER-LABEL: module @pieces_to_a_neighbour
// LOWER-NOT:   aie.flow
// LOWER-DAG:   aie.buffer({{.*}}) {{{.*}}alias_of = @f__buf0, alias_offset = 0 : i32{{.*}}} : memref<32xi8>
// LOWER-DAG:   aie.buffer({{.*}}) {{{.*}}alias_of = @f__buf1, alias_offset = 0 : i32{{.*}}} : memref<32xi8>
// LOWER-DAG:   %[[PROD:.*]] = aie.lock({{.*}}) {init = 2 : i32, sym_name = "f__prodlock0"}
// LOWER-DAG:   %[[CONS:.*]] = aie.lock({{.*}}) {init = 0 : i32, sym_name = "f__conslock0"}
// LOWER:       aie.core
// LOWER:         scf.for
// LOWER:           scf.if
// LOWER-NEXT:        aie.use_lock(%[[PROD]], AcquireGreaterEqual,
// LOWER:           %[[AT:.*]] = arith.index_cast
// LOWER:           %[[SHIFT:.*]] = arith.muli %[[AT]], %c8
// LOWER:           memref.view %{{.*}}[%[[SHIFT]]][] : memref<32xi8> to memref<2xi32>
// LOWER:           scf.if
// LOWER-NEXT:        aie.use_lock(%[[CONS]], Release,
// LOWER:       aie.core
// LOWER:         aie.use_lock(%[[CONS]], AcquireGreaterEqual,
// LOWER:         aie.use_lock(%[[PROD]], Release,
module @pieces_to_a_neighbour {
  aie.device(npu2_1col) {
    %p = aie.tile(0, 2)
    %c = aie.tile(0, 3)
    aie.objectfifo @f(%p, {%c}, 2 : i32) : !aie.objectfifo<memref<2xi32>> -> !aie.objectfifo<memref<8xi32>>
    aie.core(%p) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c8 = arith.constant 8 : index
      %v = arith.constant 7 : i32
      scf.for %i = %c0 to %c8 step %c1 {
        %0 = aie.objectfifo.acquire @f(Produce, 1) : memref<2xi32>
        memref.store %v, %0[%c0] : memref<2xi32>
        aie.objectfifo.release @f(Produce, 1)
      }
      aie.end
    }
    aie.core(%c) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      scf.for %i = %c0 to %c2 step %c1 {
        %0 = aie.objectfifo.acquire @f(Consume, 1) : memref<8xi32>
        aie.objectfifo.release @f(Consume, 1)
      }
      aie.end
    }
  }
}

// -----

// One core fills its own objects in pieces and reads them whole. The pool
// holds what each end keeps in the consumer's objects: the producer's 8
// pieces are 2 of them.

// SPLIT-LABEL: module @pieces_on_one_core
// SPLIT-DAG:   %[[T:.*]] = aie.tile(0, 2)
// SPLIT-NOT:   aie.objectfifo.dma_endpoint
// SPLIT-DAG:   aie.objectfifo.pool @f__pool(%[[T]]) {depth = 2 : i32{{.*}}} : memref<8xi32>
// SPLIT-DAG:   aie.objectfifo.core_endpoint @f__prod(%[[T]]) fills @f__pool {parts = 4 : i64}
// SPLIT-DAG:   aie.objectfifo.core_endpoint @f__cons(%[[T]]) drains @f__pool
module @pieces_on_one_core {
  aie.device(npu2_1col) {
    %t = aie.tile(0, 2)
    aie.objectfifo @f(%t, {%t}, [8, 2]) : !aie.objectfifo<memref<2xi32>> -> !aie.objectfifo<memref<8xi32>>
    aie.core(%t) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      scf.for %i = %c0 to %c4 step %c1 {
        %0 = aie.objectfifo.acquire @f(Produce, 1) : memref<2xi32>
        aie.objectfifo.release @f(Produce, 1)
      }
      %1 = aie.objectfifo.acquire @f(Consume, 1) : memref<8xi32>
      aie.objectfifo.release @f(Consume, 1)
      aie.end
    }
  }
}

// -----

// A distribute on the producer's own core: its input's pool, allocated on
// that tile, holds the consumer's objects, which the core fills in pieces in
// place; the first output is read there in place, the second leaves by DMA.

// SPLIT-LABEL: module @pieces_into_a_distribute
// SPLIT-DAG:   %[[T:.*]] = aie.tile(0, 2)
// SPLIT-NOT:   @src__prod__dma
// SPLIT-NOT:   @src__cons__dma
// SPLIT-DAG:   aie.objectfifo.core_endpoint @src__prod(%[[T]]) fills @{{.*}}pool {parts = 4 : i64
// SPLIT-DAG:   aie.objectfifo.core_endpoint @o0__cons(%[[T]]) drains
// SPLIT-DAG:   aie.objectfifo.dma_endpoint @o1__prod__dma(%[[T]])

// LOWER-LABEL: module @pieces_into_a_distribute
// LOWER-DAG:   %[[T:.*]] = aie.tile(0, 2)
// LOWER-DAG:   %[[U:.*]] = aie.tile(0, 4)
// LOWER-DAG:   aie.flow(%[[T]], DMA : 0, %[[U]], DMA : 0)
// LOWER-NOT:   aie.flow(%[[T]], DMA : 1
module @pieces_into_a_distribute {
  aie.device(npu2_1col) {
    %t = aie.tile(0, 2)
    %u = aie.tile(0, 4)
    aie.objectfifo @src(%t, {%t}, 1 : i32) : !aie.objectfifo<memref<4xi32>> -> !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @o0(%t, {%t}, 1 : i32) : !aie.objectfifo<memref<8xi32>>
    aie.objectfifo @o1(%t, {%u}, 1 : i32) : !aie.objectfifo<memref<8xi32>>
    aie.objectfifo.link [@src] -> [@o0, @o1] ([] [0, 8])
    aie.objectfifo.allocate @src (%t)
    aie.objectfifo.allocate @o0 (%t)
    aie.core(%t) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      scf.for %i = %c0 to %c4 step %c1 {
        %0 = aie.objectfifo.acquire @src(Produce, 1) : memref<4xi32>
        aie.objectfifo.release @src(Produce, 1)
      }
      %1 = aie.objectfifo.acquire @o0(Consume, 1) : memref<8xi32>
      aie.objectfifo.release @o0(Consume, 1)
      aie.end
    }
    aie.core(%u) {
      %0 = aie.objectfifo.acquire @o1(Consume, 1) : memref<8xi32>
      aie.objectfifo.release @o1(Consume, 1)
      aie.end
    }
  }
}

// -----

// A producer core taking two of its objects at once cannot fill in pieces, one
// at a time: the fifo keeps its DMAs, between neighbours as on one core.

// SPLIT-LABEL: module @two_at_a_time
// SPLIT-DAG:   aie.objectfifo.dma_endpoint @f__prod__dma
// SPLIT-DAG:   aie.objectfifo.dma_endpoint @g__prod__dma
// SPLIT-NOT:   parts =
// LOWER-LABEL: module @two_at_a_time
// LOWER-DAG:   aie.flow(%tile_0_2, DMA : 0, %tile_0_3, DMA : {{[01]}})
// LOWER-DAG:   aie.flow(%tile_0_3, DMA : 0, %tile_0_3, DMA : {{[01]}})
module @two_at_a_time {
  aie.device(npu2_1col) {
    %p = aie.tile(0, 2)
    %c = aie.tile(0, 3)
    aie.objectfifo @f(%p, {%c}, 2 : i32) : !aie.objectfifo<memref<2xi32>> -> !aie.objectfifo<memref<8xi32>>
    aie.objectfifo @g(%c, {%c}, 2 : i32) : !aie.objectfifo<memref<2xi32>> -> !aie.objectfifo<memref<8xi32>>
    aie.core(%p) {
      %0:2 = aie.objectfifo.acquire @f(Produce, 2) : memref<2xi32>, memref<2xi32>
      aie.objectfifo.release @f(Produce, 2)
      aie.end
    }
    aie.core(%c) {
      %0 = aie.objectfifo.acquire @f(Consume, 1) : memref<8xi32>
      aie.objectfifo.release @f(Consume, 1)
      %1 = aie.objectfifo.acquire @g(Produce, 1) : memref<2xi32>
      aie.objectfifo.release @g(Produce, 2)
      %2 = aie.objectfifo.acquire @g(Consume, 1) : memref<8xi32>
      aie.objectfifo.release @g(Consume, 1)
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
    aie.objectfifo @f(%p, {%c}, 2 : i32) : !aie.objectfifo<memref<2xi32>> -> !aie.objectfifo<memref<8xi32>>
    aie.core(%p) {
      %0 = aie.objectfifo.acquire @f(Produce, 1) : memref<2xi32>
      aie.objectfifo.release @f(Produce, 1)
      aie.end
    }
    aie.core(%c) {
      %0 = aie.objectfifo.acquire @f(Consume, 1) : memref<8xi32>
      aie.objectfifo.release @f(Consume, 1)
      aie.end
    }
  }
}
