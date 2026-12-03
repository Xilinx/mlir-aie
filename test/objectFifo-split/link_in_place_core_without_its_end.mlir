//===- link_in_place_core_without_its_end.mlir -----------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --verify-diagnostics --aie-objectfifo-split %s

// A distribute its input's producer fills in place leaves the tile's core an
// end of its own only where the fifo lists one there past the distribute's:
// here the core reads @l through the distribute's end alone, so its acquires
// would have no end to take, and the split refuses it.
module @core_without_its_end {
  aie.device(npu2_1col) {
    %t = aie.tile(0, 2)
    %a = aie.tile(0, 3)
    %b = aie.tile(0, 4)
    %f = aie.tile(0, 5)
    aie.objectfifo @l(%t, {%t, %f}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @o0(%t, {%a}, 2 : i32) : !aie.objectfifo<memref<8xi32>>
    aie.objectfifo @o1(%t, {%b}, 2 : i32) : !aie.objectfifo<memref<8xi32>>
    // expected-error@+1 {{core on the shared tile cannot access 'l': a link moves objects by DMA}}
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
    aie.core(%f) {
      %0 = aie.objectfifo.acquire @l(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @l(Consume, 1)
      aie.end
    }
  }
}
