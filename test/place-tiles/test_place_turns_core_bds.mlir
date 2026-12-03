//===- test_place_turns_core_bds.mlir --------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: not aie-opt --aie-place-tiles %s 2>&1 | FileCheck %s --check-prefix=BDS

// A core reading four mem tile forwards, two S2MM channels: two joins.
// The core's own ends chain its turns too, on the BD ids its channels
// share. With @e taken twice a round beside @b, the chain past 16 ids, and
// no other join fitting, the placer refuses by name, where it placed the
// core and allocation failed on 18 BDs before.
// BDS: error: tile (0, 3) requires 3 input/0 output DMA channels
// BDS: note: its objectFIFOs take no turns on one DMA channel: on the core: unrolled to whole passes over their pools, the turns take more buffer descriptors than the channel has
module @case156 {
  aie.device(npu2) {
    %s0 = aie.logical_tile<ShimNOCTile>(?, ?)
    %s1 = aie.logical_tile<ShimNOCTile>(?, ?)
    %m = aie.logical_tile<MemTile>(?, ?)
    %core = aie.logical_tile<CoreTile>(?, ?)
    aie.objectfifo @f_in(%s0, {%m}, 3 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @f(%m, {%core}, 3 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo.link [@f_in] -> [@f] ([] [])
    aie.objectfifo @e_in(%s1, {%m}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @e(%m, {%core}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo.link [@e_in] -> [@e] ([] [])
    aie.objectfifo @a_in(%s0, {%m}, 3 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @a(%m, {%core}, 3 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo.link [@a_in] -> [@a] ([] [])
    aie.objectfifo @b_in(%s1, {%m}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @b(%m, {%core}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo.link [@b_in] -> [@b] ([] [])
    aie.core(%core) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c8 = arith.constant 8 : index
      scf.for %i = %c0 to %c8 step %c1 {
        %v0_0, %v0_1 = aie.objectfifo.acquire @e(Consume, 2) : memref<16xi32>, memref<16xi32>
        %v1_0 = aie.objectfifo.acquire @b(Consume, 1) : memref<16xi32>
        %v2_0, %v2_1 = aie.objectfifo.acquire @f(Consume, 2) : memref<16xi32>, memref<16xi32>
        aie.objectfifo.release @e(Consume, 2)
        %v4_0, %v4_1, %v4_2 = aie.objectfifo.acquire @a(Consume, 3) : memref<16xi32>, memref<16xi32>, memref<16xi32>
        aie.objectfifo.release @b(Consume, 1)
        aie.objectfifo.release @f(Consume, 2)
        aie.objectfifo.release @a(Consume, 3)
      }
      aie.end
    }
  }
}
