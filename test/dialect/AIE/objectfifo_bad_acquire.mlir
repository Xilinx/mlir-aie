//===- objectfifo_bad_acquire.mlir ------------------------------*- MLIR -*-===//
//
// Copyright (C) 2025 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: not aie-opt -split-input-file %s 2>&1 | FileCheck %s

// CHECK: 'aie.objectfifo.acquire' op must be called from inside a CoreOp

aie.device(xcve2302) {
   %tile12 = aie.tile(1, 2)
   %tile23 = aie.tile(2, 3)

   aie.objectfifo @of_0 (%tile12, {%tile23}, 2 : i32) : !aie.objectfifo<memref<16xi32>>

   %subview_obj0 = aie.objectfifo.acquire @of_0 (Produce, 1) : memref<16xi32>
}

// -----

// CHECK: 'aie.objectfifo.acquire' op acquired object type 'memref<2x2xi32>' does not match the objectFifo's 'memref<16xi32>'

aie.device(xcve2302) {
   %tile12 = aie.tile(1, 2)
   %tile23 = aie.tile(2, 3)

   aie.objectfifo @of_0 (%tile12, {%tile23}, 2 : i32) : !aie.objectfifo<memref<16xi32>>

   %core12 = aie.core(%tile12) {
      %subview_obj0 = aie.objectfifo.acquire @of_0 (Produce, 1) : memref<2x2xi32>
         
      aie.end
   }
}

// -----

// CHECK: 'aie.core' op producer port of objectFifo accessed by core running on non-producer tile

aie.device(xcve2302) {
   %tile12 = aie.tile(1, 2)
   %tile23 = aie.tile(2, 3)

   aie.objectfifo @of_0 (%tile12, {%tile23}, 2 : i32) : !aie.objectfifo<memref<16xi32>>

   %core23 = aie.core(%tile23) {
      %subview_obj0 = aie.objectfifo.acquire @of_0 (Produce, 1) : memref<16xi32>
         
      aie.end
   }
}

// -----

// CHECK: 'aie.core' op consumer port of objectFifo accessed by core running on non-consumer tile

aie.device(xcve2302) {
   %tile12 = aie.tile(1, 2)
   %tile23 = aie.tile(2, 3)

   aie.objectfifo @of_0 (%tile12, {%tile23}, 2 : i32) : !aie.objectfifo<memref<16xi32>>

   %core12 = aie.core(%tile12) {
      %subview_obj0 = aie.objectfifo.acquire @of_0 (Consume, 1) : memref<16xi32>
         
      aie.end
   }
}

// -----

// CHECK: 'aie.objectfifo.acquire' op acquires 3 objects from an objectFifo that holds 2

aie.device(xcve2302) {
   %tile12 = aie.tile(1, 2)
   %tile23 = aie.tile(2, 3)

   aie.objectfifo @of_0 (%tile12, {%tile23}, 2 : i32) : !aie.objectfifo<memref<16xi32>>

   %core23 = aie.core(%tile23) {
      %obj0, %obj1, %obj2 = aie.objectfifo.acquire @of_0 (Consume, 3) : memref<16xi32>, memref<16xi32>, memref<16xi32>

      aie.end
   }
}

// -----

// A fifo may state a depth per endpoint; the consumer's own depth is the bound.

// CHECK: 'aie.objectfifo.acquire' op acquires 4 objects from an objectFifo that holds 3

aie.device(xcve2302) {
   %tile12 = aie.tile(1, 2)
   %tile23 = aie.tile(2, 3)

   aie.objectfifo @of_0 (%tile12, {%tile23}, [2, 3]) : !aie.objectfifo<memref<16xi32>>

   %core23 = aie.core(%tile23) {
      %obj0, %obj1, %obj2, %obj3 = aie.objectfifo.acquire @of_0 (Consume, 4) : memref<16xi32>, memref<16xi32>, memref<16xi32>, memref<16xi32>

      aie.end
   }
}

// -----

// The producer's own depth is its bound too.

// CHECK: 'aie.objectfifo.acquire' op acquires 3 objects from an objectFifo that holds 2

aie.device(xcve2302) {
   %tile12 = aie.tile(1, 2)
   %tile23 = aie.tile(2, 3)

   aie.objectfifo @of_0 (%tile12, {%tile23}, [2, 4]) : !aie.objectfifo<memref<16xi32>>

   %core12 = aie.core(%tile12) {
      %obj0, %obj1, %obj2 = aie.objectfifo.acquire @of_0 (Produce, 3) : memref<16xi32>, memref<16xi32>, memref<16xi32>

      aie.end
   }
}

// -----

// A 0 is spread by the acquires of a core's end, which a mem tile has none of.

// CHECK: 'aie.objectfifo' op a depth of 0 is spread by the end's core acquires; the producer end is on a mem tile

aie.device(npu2) {
   %mem = aie.tile(1, 1)
   %tile12 = aie.tile(1, 2)

   aie.objectfifo @of_0 (%mem, {%tile12}, [0, 2]) : !aie.objectfifo<memref<16xi32>>
}

// -----

// Nor a link's end on a compute tile: the link's DMAs fill its pool.

// CHECK: 'aie.objectfifo' op a depth of 0 is spread by the end's core acquires; the consumer 0 end is a link's

aie.device(npu2) {
   %tile12 = aie.tile(1, 2)
   %tile13 = aie.tile(1, 3)
   %tile14 = aie.tile(1, 4)

   aie.objectfifo @of_0 (%tile12, {%tile13}, [3, 0]) : !aie.objectfifo<memref<16xi32>>
   aie.objectfifo @of_1 (%tile13, {%tile14}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
   aie.objectfifo.link [@of_0] -> [@of_1] ([] [])
}
