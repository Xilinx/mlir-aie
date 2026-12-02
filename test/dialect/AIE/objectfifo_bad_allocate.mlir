//===- objectfifo_bad_allocate.mlir -----------------------------*- MLIR -*-===//
//
// Copyright (C) 2025 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: not aie-opt -split-input-file %s 2>&1 | FileCheck %s

// CHECK: can only be used in 1-to-1 object FIFOs

aie.device(xcve2302) {
   %tile20 = aie.tile(2, 0)
   %tile13 = aie.tile(1, 3)
   %tile23 = aie.tile(2, 3)

   aie.objectfifo @of_0 (%tile20, {%tile13, %tile23}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
   aie.objectfifo.allocate @of_0 (%tile13)
}

// -----

// CHECK: cannot allocate a shared memory module to an objectfifo that moves by DMA: it asks for a dma transport

aie.device(xcve2302) {
   %tile12 = aie.tile(1, 2)
   %tile13 = aie.tile(1, 3)

   aie.objectfifo @of_0 (%tile12, {%tile13}, 2 : i32) {transport = #aie.transport<dma>} : !aie.objectfifo<memref<16xi32>>
   aie.objectfifo.allocate @of_0 (%tile13)
}

// -----

// CHECK: cannot allocate a shared memory module to an objectfifo that moves by DMA: it repeats objects (`repeat_count`)

aie.device(xcve2302) {
   %tile12 = aie.tile(1, 2)
   %tile13 = aie.tile(1, 3)

   aie.objectfifo @of_0 (%tile12, {%tile13}, 2 : i32) {repeat_count = 2 : i32} : !aie.objectfifo<memref<16xi32>>
   aie.objectfifo.allocate @of_0 (%tile13)
}

// -----

// CHECK: cannot allocate a shared memory module to an objectfifo that moves by DMA: its producer reshapes the data (`dimensionsToStream`)

aie.device(xcve2302) {
   %tile12 = aie.tile(1, 2)
   %tile13 = aie.tile(1, 3)

   aie.objectfifo @of_0 (%tile12 dimensionsToStream [<size = 1, stride = 1>, <size = 1, stride = 1>], {%tile13}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
   aie.objectfifo.allocate @of_0 (%tile13)
}

// -----

// The fifo's consumer takes rank-2 pieces of the producer's rank-1 objects,
// which the in-place lowering does not take.
// CHECK: cannot allocate a shared memory module to an objectfifo that moves by DMA: its ends' objects are not pieces of one another the in-place lowering takes

aie.device(xcve2302) {
   %tile12 = aie.tile(1, 2)
   %tile13 = aie.tile(1, 3)

   aie.objectfifo @of_0 (%tile12, {%tile13}, 2 : i32) : !aie.objectfifo<memref<16xi32>> -> !aie.objectfifo<memref<2x4xi32>>
   aie.objectfifo.allocate @of_0 (%tile13)
}

// -----

// The consumer reshapes what it receives, which only the DMA can do.
// CHECK: cannot allocate a shared memory module to an objectfifo that moves by DMA: a consumer reshapes the data (`dimensionsFromStream`)

aie.device(xcve2302) {
   %tile12 = aie.tile(1, 2)
   %tile13 = aie.tile(1, 3)

   aie.objectfifo @of_0 (%tile12, {%tile13 dimensionsFromStream [<size = 4, stride = 4>, <size = 4, stride = 1>]}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
   aie.objectfifo.allocate @of_0 (%tile13)
}

// -----

// A link's end takes whole objects by DMA, not pieces: a link input whose
// link takes a fraction of each object at once moves by DMA.
// CHECK: cannot allocate a shared memory module to an objectfifo that moves by DMA: its ends' objects are not pieces of one another the in-place lowering takes

aie.device(npu2) {
   %tile12 = aie.tile(1, 2)
   %tile13 = aie.tile(1, 3)
   %tile14 = aie.tile(1, 4)

   aie.objectfifo @in (%tile12, {%tile13}, 2 : i32) : !aie.objectfifo<memref<32xi32>> -> !aie.objectfifo<memref<8xi32>>
   aie.objectfifo.allocate @in (%tile13)
   aie.objectfifo @out (%tile13, {%tile14}, 2 : i32) : !aie.objectfifo<memref<8xi32>>
   aie.objectfifo.link [@in] -> [@out] ([] [])
}

// -----

// Nor does a link output the link fills a piece of each object at a time.
// CHECK: cannot allocate a shared memory module to an objectfifo that moves by DMA: its ends' objects are not pieces of one another the in-place lowering takes

aie.device(npu2) {
   %tile12 = aie.tile(1, 2)
   %tile13 = aie.tile(1, 3)
   %tile14 = aie.tile(1, 4)

   aie.objectfifo @in (%tile12, {%tile13}, 2 : i32) : !aie.objectfifo<memref<8xi32>>
   aie.objectfifo @out (%tile13, {%tile14}, 2 : i32) : !aie.objectfifo<memref<8xi32>> -> !aie.objectfifo<memref<32xi32>>
   aie.objectfifo.allocate @out (%tile13)
   aie.objectfifo.link [@in] -> [@out] ([] [])
}

// -----

// A linked fifo of several readers shares its pool only with a distribute on
// its producer's tile; a forward link's input moves by DMA.
// CHECK: can only be used in 1-to-1 object FIFOs

aie.device(npu2_1col) {
   %t = aie.tile(0, 2)
   %a = aie.tile(0, 4)
   %f = aie.tile(0, 5)

   aie.objectfifo @l (%t, {%t, %f}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
   aie.objectfifo @o (%t, {%a}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
   aie.objectfifo.link [@l] -> [@o] ([] [])
   aie.objectfifo.allocate @l (%t)
}

// -----

// Two links reading one fifo on its producer's tile, both their pools the
// fifo's, would each take its pool in place, and the producer fills one pool:
// allocated, it is refused.
// CHECK: allocates a fifo 2 links read whose pools it owns, which the producer cannot fill in place for all of them

aie.device(npu2_1col) {
   %t = aie.tile(0, 2)
   %a = aie.tile(0, 3)
   %b = aie.tile(0, 4)
   %c = aie.tile(0, 5)

   aie.objectfifo @l (%t, {%t, %t}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
   aie.objectfifo @o0 (%t, {%a}, 2 : i32) : !aie.objectfifo<memref<8xi32>>
   aie.objectfifo @o1 (%t, {%b}, 2 : i32) : !aie.objectfifo<memref<8xi32>>
   aie.objectfifo @f (%t, {%c}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
   aie.objectfifo.link [@l] -> [@o0, @o1] ([] [0, 8])
   aie.objectfifo.link [@l] -> [@f] ([] [])
   aie.objectfifo.allocate @l (%t)
}

// -----

// The same with the producer's core reading its own end too: the core's end
// is the first on the tile no link claims, so the allocate refuses it.
// CHECK: allocates a fifo 2 links read whose pools it owns, which the producer cannot fill in place for all of them

aie.device(npu2_1col) {
   %t = aie.tile(0, 2)
   %a = aie.tile(0, 3)
   %b = aie.tile(0, 4)
   %c = aie.tile(0, 5)

   aie.objectfifo @l (%t, {%t, %t, %t}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
   aie.objectfifo @o0 (%t, {%a}, 2 : i32) : !aie.objectfifo<memref<8xi32>>
   aie.objectfifo @o1 (%t, {%b}, 2 : i32) : !aie.objectfifo<memref<8xi32>>
   aie.objectfifo @f (%t, {%c}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
   aie.objectfifo.link [@l] -> [@o0, @o1] ([] [0, 8])
   aie.objectfifo.link [@l] -> [@f] ([] [])
   aie.objectfifo.allocate @l (%t)
   aie.core(%t) {
     %0 = aie.objectfifo.acquire @l(Produce, 1) : memref<16xi32>
     aie.objectfifo.release @l(Produce, 1)
     %1 = aie.objectfifo.acquire @l(Consume, 1) : memref<16xi32>
     aie.objectfifo.release @l(Consume, 1)
     aie.end
   }
}

// -----

// So do two on different tiles: a forward on a mem tile, its pool the fifo's,
// beside the distribute on the producer's.
// CHECK: allocates a fifo 2 links read whose pools it owns, which the producer cannot fill in place for all of them

aie.device(npu2_1col) {
  %t = aie.tile(0, 2)
  %m = aie.tile(0, 1)
  %a = aie.tile(0, 3)
  %b = aie.tile(0, 4)
  %c = aie.tile(0, 5)
  aie.objectfifo @l(%t, {%t, %m}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
  aie.objectfifo @o0(%t, {%a}, 2 : i32) : !aie.objectfifo<memref<8xi32>>
  aie.objectfifo @o1(%t, {%b}, 2 : i32) : !aie.objectfifo<memref<8xi32>>
  aie.objectfifo @f(%m, {%c}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
  aie.objectfifo.link [@l] -> [@o0, @o1] ([] [0, 8])
  aie.objectfifo.link [@l] -> [@f] ([] [])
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
  aie.core(%c) {
    %0 = aie.objectfifo.acquire @f(Consume, 1) : memref<16xi32>
    aie.objectfifo.release @f(Consume, 1)
    aie.end
  }
}

// -----

// A producer filling its several consumers' objects in pieces fills one pool
// they all read, so the pool sits on the producer's tile, not a neighbour's.
// CHECK: can only be used in 1-to-1 object FIFOs

aie.device(npu2) {
  %p = aie.tile(1, 2)
  %n = aie.tile(1, 3)
  %r = aie.tile(3, 2)
  aie.objectfifo @L (%p, {%n, %r}, 2 : i32) : !aie.objectfifo<memref<384xbf16>> -> !aie.objectfifo<memref<768xbf16>>
  aie.objectfifo.allocate @L (%n)
}
