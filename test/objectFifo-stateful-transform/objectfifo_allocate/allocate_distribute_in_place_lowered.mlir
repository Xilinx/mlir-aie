//===- allocate_distribute_in_place_lowered.mlir --------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --aie-objectFifo-stateful-transform --aie-assign-buffer-addresses %s | FileCheck %s

// A distribute reading its input in place on the producer's tile, a
// neighbour reading it there too: the tile sends the distribute's two pieces
// and receives nothing, and the one pool holds a lock pair a segment (the
// neighbour's whole object and the two pieces), none for a pool of the
// distribute's own.

// CHECK:          %[[T:.*]] = aie.tile(0, 2)
// CHECK-COUNT-6:  aie.lock(%[[T]])
// CHECK-NOT:      aie.lock(%[[T]])
// CHECK-DAG:      aie.flow(%[[T]], DMA : 0, %{{.*}}, DMA : 0)
// CHECK-DAG:      aie.flow(%[[T]], DMA : 1, %{{.*}}, DMA : 0)
// CHECK-NOT:      aie.flow(%{{.*}}, DMA : {{[0-9]}}, %[[T]], DMA
// CHECK:          aie.core(%[[T]])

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
