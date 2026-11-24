//===- test_place_turns_colocate.mlir --------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --pass-pipeline='builtin.module(aie-resource-stages{placer=sequential_placer})' %s | FileCheck %s
// RUN: not aie-opt --aie-place-tiles="merge-logical-tiles=false" %s 2>&1 | FileCheck %s --check-prefix=APART

// A core reads three fifos through its two S2MM channels, two of them
// forwarded by mem tiles of their own with no position yet. One channel
// serves those two in turns once their mem tiles are placed as one, so the
// placer counts the turns and puts both on one mem tile; @c takes the other
// channel. Kept apart, the core needs three channels.

// One mem tile receives both forwards and sends them on in turns.
// CHECK:       aie.memtile_dma(
// CHECK:         aie.dma_start(S2MM, 0,
// CHECK:         aie.dma_start(S2MM, 1,
// CHECK:         aie.dma_start(MM2S, 0,
// CHECK-NOT:   aie.memtile_dma(
// CHECK:       aie.mem(
// CHECK:         aie.dma_start(S2MM, 0, ^[[AB:bb[0-9]+]], ^{{bb[0-9]+}})
// CHECK:       ^[[AB]]:
// CHECK:         aie.dma_bd(%a__cons__buf0
// CHECK:         aie.dma_bd(%b__cons__buf0
// CHECK:         aie.dma_start(S2MM, 1, ^[[C:bb[0-9]+]], ^{{bb[0-9]+}})
// CHECK:       ^[[C]]:
// CHECK:         aie.dma_bd(%c__cons__buf0

// APART: requires 3 input/0 output DMA channels, but only 2 input/2 output available

module @two_unplaced_forwards {
  aie.device(npu2) {
    %shim0 = aie.logical_tile<ShimNOCTile>(?, ?)
    %shim1 = aie.logical_tile<ShimNOCTile>(?, ?)
    %shim2 = aie.logical_tile<ShimNOCTile>(?, ?)
    %m1 = aie.logical_tile<MemTile>(?, ?)
    %m2 = aie.logical_tile<MemTile>(?, ?)
    %core = aie.logical_tile<CoreTile>(?, ?)
    aie.objectfifo @a_in(%shim0, {%m1}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo @a(%m1, {%core}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo.link [@a_in] -> [@a] ([] [])
    aie.objectfifo @b_in(%shim1, {%m2}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo @b(%m2, {%core}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo.link [@b_in] -> [@b] ([] [])
    aie.objectfifo @c(%shim2, {%core}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.core(%core) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      scf.for %i = %c0 to %c4 step %c1 {
        %0 = aie.objectfifo.acquire @a(Consume, 1) : memref<64xi32>
        aie.objectfifo.release @a(Consume, 1)
        %1 = aie.objectfifo.acquire @b(Consume, 1) : memref<64xi32>
        aie.objectfifo.release @b(Consume, 1)
        %2 = aie.objectfifo.acquire @c(Consume, 1) : memref<64xi32>
        aie.objectfifo.release @c(Consume, 1)
      }
      aie.end
    }
  }
}
