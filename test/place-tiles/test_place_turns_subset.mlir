//===- test_place_turns_subset.mlir ----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --aie-place-tiles --aie-objectfifo-split --aie-objectfifo-allocate %s | FileCheck %s

// A core reads @a and @b, forwarded from the shim through %m, and @d, which
// %m joins from two inputs, through its two S2MM channels. @d's peer has two
// ends across, so it takes no turns, but @a and @b do: the placer counts the
// pair allocation takes, as planTurnSharing grows groups a pair at a time,
// and does not refuse the core for @d.

// CHECK-DAG: turns = [@a__cons__dma, @b__cons__dma]
// CHECK-DAG: turns = [@a__prod__dma, @b__prod__dma]

module @subset {
  aie.device(npu2) {
    %s0 = aie.logical_tile<ShimNOCTile>(?, ?)
    %s1 = aie.logical_tile<ShimNOCTile>(?, ?)
    %s2 = aie.logical_tile<ShimNOCTile>(?, ?)
    %s3 = aie.logical_tile<ShimNOCTile>(?, ?)
    %m = aie.logical_tile<MemTile>(?, ?)
    %core = aie.logical_tile<CoreTile>(?, ?)
    aie.objectfifo @a_in(%s0, {%m}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo @a(%m, {%core}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo.link [@a_in] -> [@a] ([] [])
    aie.objectfifo @b_in(%s1, {%m}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo @b(%m, {%core}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo.link [@b_in] -> [@b] ([] [])
    aie.objectfifo @x0(%s2, {%m}, 2 : i32) : !aie.objectfifo<memref<32xi32>>
    aie.objectfifo @x1(%s3, {%m}, 2 : i32) : !aie.objectfifo<memref<32xi32>>
    aie.objectfifo @d(%m, {%core}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo.link [@x0, @x1] -> [@d] ([0, 32] [])
    aie.core(%core) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      scf.for %i = %c0 to %c4 step %c1 {
        %0 = aie.objectfifo.acquire @a(Consume, 1) : memref<64xi32>
        aie.objectfifo.release @a(Consume, 1)
        %1 = aie.objectfifo.acquire @b(Consume, 1) : memref<64xi32>
        aie.objectfifo.release @b(Consume, 1)
        %2 = aie.objectfifo.acquire @d(Consume, 1) : memref<64xi32>
        aie.objectfifo.release @d(Consume, 1)
      }
      aie.end
    }
  }
}
