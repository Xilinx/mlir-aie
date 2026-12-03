//===- test_place_turns_first_pair.mlir ------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --aie-place-tiles --aie-objectfifo-split --aie-objectfifo-allocate %s | FileCheck %s

// A core reading four mem tile forwards on two S2MM channels. In order, f
// pairs with b first, and then a and e cannot (cores p and q feed them);
// b with a and f with e spare both channels. The placer tries the other
// first pairs where the first leaves the core short, where it refused
// before; allocation takes the same turns.
// CHECK-DAG: turns = [@b__cons__dma, @a__cons__dma]
// CHECK-DAG: turns = [@f__cons__dma, @e__cons__dma]
module @case7 {
  aie.device(npu2) {
    %s0 = aie.logical_tile<ShimNOCTile>(?, ?)
    %s1 = aie.logical_tile<ShimNOCTile>(?, ?)
    %m = aie.logical_tile<MemTile>(?, ?)
    %core = aie.logical_tile<CoreTile>(?, ?)
    %p = aie.logical_tile<CoreTile>(?, ?)
    %q = aie.logical_tile<CoreTile>(?, ?)
    aie.objectfifo @f_in(%s0, {%m}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @f(%m, {%core}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo.link [@f_in] -> [@f] ([] [])
    aie.objectfifo @b_in(%q, {%m}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @b(%m, {%core}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo.link [@b_in] -> [@b] ([] [])
    aie.objectfifo @a_in(%q, {%m}, 3 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @a(%m, {%core}, 3 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo.link [@a_in] -> [@a] ([] [])
    aie.objectfifo @e_in(%p, {%m}, 3 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @e(%m, {%core}, 3 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo.link [@e_in] -> [@e] ([] [])
    aie.core(%p) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c8 = arith.constant 8 : index
      scf.for %i = %c0 to %c8 step %c1 {
        %pe_0 = aie.objectfifo.acquire @e_in(Produce, 1) : memref<16xi32>
        aie.objectfifo.release @e_in(Produce, 1)
      }
      aie.end
    }
    aie.core(%q) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c8 = arith.constant 8 : index
      scf.for %i = %c0 to %c8 step %c1 {
        %pa_0, %pa_1 = aie.objectfifo.acquire @a_in(Produce, 2) : memref<16xi32>, memref<16xi32>
        aie.objectfifo.release @a_in(Produce, 2)
        %pb_0, %pb_1 = aie.objectfifo.acquire @b_in(Produce, 2) : memref<16xi32>, memref<16xi32>
        aie.objectfifo.release @b_in(Produce, 2)
      }
      aie.end
    }
    aie.core(%core) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c8 = arith.constant 8 : index
      scf.for %i = %c0 to %c8 step %c1 {
        %v0_0 = aie.objectfifo.acquire @f(Consume, 1) : memref<16xi32>
        %v1_0, %v1_1 = aie.objectfifo.acquire @b(Consume, 2) : memref<16xi32>, memref<16xi32>
        aie.objectfifo.release @f(Consume, 1)
        %v3_0, %v3_1 = aie.objectfifo.acquire @a(Consume, 2) : memref<16xi32>, memref<16xi32>
        aie.objectfifo.release @b(Consume, 2)
        %v5_0 = aie.objectfifo.acquire @e(Consume, 1) : memref<16xi32>
        aie.objectfifo.release @a(Consume, 2)
        aie.objectfifo.release @e(Consume, 1)
      }
      aie.end
    }
  }
}
