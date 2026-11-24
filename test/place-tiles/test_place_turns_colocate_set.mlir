//===- test_place_turns_colocate_set.mlir ----------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --split-input-file --pass-pipeline='builtin.module(aie-resource-stages{placer=sequential_placer})' %s | FileCheck %s

// Mem tiles with no position yet whose forwards take turns on a core's DMA
// channel are placed as one, as many as the core needs, all at once on a mem
// tile with channels for all of them, their turns counted as one channel
// there.

// @seven_unplaced_forwards: a core reads seven forwards through its two S2MM
// channels. Six take turns on one, so six mem tiles are placed as one (six
// S2MM, one MM2S); the seventh keeps a mem tile and a core channel of its
// own. Seven would need seven S2MM on one mem tile.
// CHECK-LABEL: @seven_unplaced_forwards
// CHECK:       aie.memtile_dma(%mem_tile_0_1)
// CHECK:         aie.dma_start(S2MM, 5,
// CHECK:         aie.dma_start(MM2S, 0,
// CHECK-NOT:     aie.dma_start(MM2S, 1,
// CHECK:       aie.mem(%tile_0_2)
// CHECK:         aie.dma_start(S2MM, 0,
// CHECK-COUNT-6: aie.dma_bd(%{{[a-f]}}__cons__buf0
// CHECK:         aie.dma_start(S2MM, 1,
// CHECK-NEXT:  ^bb{{[0-9]+}}:
// CHECK-NEXT:    aie.use_lock
// CHECK-NEXT:    aie.dma_bd(%g__cons__buf0
// CHECK:       aie.memtile_dma(%mem_tile_1_1)
// CHECK:         aie.dma_start(S2MM, 0,
// CHECK:         aie.dma_start(MM2S, 0,

// @five_distributes: each mem tile distributes its input to the core and to
// a shim. Four of them are placed as one: four S2MM, and five MM2S, the
// four turns to the core one channel, which counted one each would be
// eight.
// CHECK-LABEL: @five_distributes
// CHECK:       aie.memtile_dma(%mem_tile_0_1)
// CHECK:         aie.dma_start(S2MM, 3,
// CHECK-NOT:     aie.dma_start(S2MM, 4,
// CHECK:         aie.dma_start(MM2S, 4,
// CHECK-NOT:     aie.dma_start(MM2S, 5,
// CHECK:       aie.mem(%tile_0_2)
// CHECK:         aie.dma_start(S2MM, 0,
// CHECK:         aie.dma_bd(%a__cons__buf0
// CHECK-NEXT:    aie.use_lock
// CHECK-NEXT:    aie.next_bd
// CHECK:         aie.dma_bd(%b__cons__buf0
// CHECK:         aie.dma_bd(%c__cons__buf0
// CHECK:         aie.dma_bd(%d__cons__buf0
// CHECK:         aie.dma_start(S2MM, 1,
// CHECK:         aie.dma_bd(%e__cons__buf0

module @seven_unplaced_forwards {
  aie.device(npu2) {
    %shim_a = aie.logical_tile<ShimNOCTile>(?, ?)
    %m_a = aie.logical_tile<MemTile>(?, ?)
    %shim_b = aie.logical_tile<ShimNOCTile>(?, ?)
    %m_b = aie.logical_tile<MemTile>(?, ?)
    %shim_c = aie.logical_tile<ShimNOCTile>(?, ?)
    %m_c = aie.logical_tile<MemTile>(?, ?)
    %shim_d = aie.logical_tile<ShimNOCTile>(?, ?)
    %m_d = aie.logical_tile<MemTile>(?, ?)
    %shim_e = aie.logical_tile<ShimNOCTile>(?, ?)
    %m_e = aie.logical_tile<MemTile>(?, ?)
    %shim_f = aie.logical_tile<ShimNOCTile>(?, ?)
    %m_f = aie.logical_tile<MemTile>(?, ?)
    %shim_g = aie.logical_tile<ShimNOCTile>(?, ?)
    %m_g = aie.logical_tile<MemTile>(?, ?)
    %core = aie.logical_tile<CoreTile>(?, ?)
    aie.objectfifo @a_in(%shim_a, {%m_a}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo @a(%m_a, {%core}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo.link [@a_in] -> [@a] ([] [])
    aie.objectfifo @b_in(%shim_b, {%m_b}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo @b(%m_b, {%core}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo.link [@b_in] -> [@b] ([] [])
    aie.objectfifo @c_in(%shim_c, {%m_c}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo @c(%m_c, {%core}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo.link [@c_in] -> [@c] ([] [])
    aie.objectfifo @d_in(%shim_d, {%m_d}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo @d(%m_d, {%core}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo.link [@d_in] -> [@d] ([] [])
    aie.objectfifo @e_in(%shim_e, {%m_e}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo @e(%m_e, {%core}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo.link [@e_in] -> [@e] ([] [])
    aie.objectfifo @f_in(%shim_f, {%m_f}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo @f(%m_f, {%core}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo.link [@f_in] -> [@f] ([] [])
    aie.objectfifo @g_in(%shim_g, {%m_g}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo @g(%m_g, {%core}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo.link [@g_in] -> [@g] ([] [])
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
        %3 = aie.objectfifo.acquire @d(Consume, 1) : memref<64xi32>
        aie.objectfifo.release @d(Consume, 1)
        %4 = aie.objectfifo.acquire @e(Consume, 1) : memref<64xi32>
        aie.objectfifo.release @e(Consume, 1)
        %5 = aie.objectfifo.acquire @f(Consume, 1) : memref<64xi32>
        aie.objectfifo.release @f(Consume, 1)
        %6 = aie.objectfifo.acquire @g(Consume, 1) : memref<64xi32>
        aie.objectfifo.release @g(Consume, 1)
      }
      aie.end
    }
  }
}

// -----

module @five_distributes {
  aie.device(npu2) {
    %si_a = aie.logical_tile<ShimNOCTile>(?, ?)
    %so_a = aie.logical_tile<ShimNOCTile>(?, ?)
    %m_a = aie.logical_tile<MemTile>(?, ?)
    %si_b = aie.logical_tile<ShimNOCTile>(?, ?)
    %so_b = aie.logical_tile<ShimNOCTile>(?, ?)
    %m_b = aie.logical_tile<MemTile>(?, ?)
    %si_c = aie.logical_tile<ShimNOCTile>(?, ?)
    %so_c = aie.logical_tile<ShimNOCTile>(?, ?)
    %m_c = aie.logical_tile<MemTile>(?, ?)
    %si_d = aie.logical_tile<ShimNOCTile>(?, ?)
    %so_d = aie.logical_tile<ShimNOCTile>(?, ?)
    %m_d = aie.logical_tile<MemTile>(?, ?)
    %si_e = aie.logical_tile<ShimNOCTile>(?, ?)
    %so_e = aie.logical_tile<ShimNOCTile>(?, ?)
    %m_e = aie.logical_tile<MemTile>(?, ?)
    %core = aie.logical_tile<CoreTile>(?, ?)
    aie.objectfifo @a_in(%si_a, {%m_a}, 2 : i32) : !aie.objectfifo<memref<128xi32>>
    aie.objectfifo @a(%m_a, {%core}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo @a_out(%m_a, {%so_a}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo.link [@a_in] -> [@a, @a_out] ([] [0, 64])
    aie.objectfifo @b_in(%si_b, {%m_b}, 2 : i32) : !aie.objectfifo<memref<128xi32>>
    aie.objectfifo @b(%m_b, {%core}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo @b_out(%m_b, {%so_b}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo.link [@b_in] -> [@b, @b_out] ([] [0, 64])
    aie.objectfifo @c_in(%si_c, {%m_c}, 2 : i32) : !aie.objectfifo<memref<128xi32>>
    aie.objectfifo @c(%m_c, {%core}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo @c_out(%m_c, {%so_c}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo.link [@c_in] -> [@c, @c_out] ([] [0, 64])
    aie.objectfifo @d_in(%si_d, {%m_d}, 2 : i32) : !aie.objectfifo<memref<128xi32>>
    aie.objectfifo @d(%m_d, {%core}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo @d_out(%m_d, {%so_d}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo.link [@d_in] -> [@d, @d_out] ([] [0, 64])
    aie.objectfifo @e_in(%si_e, {%m_e}, 2 : i32) : !aie.objectfifo<memref<128xi32>>
    aie.objectfifo @e(%m_e, {%core}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo @e_out(%m_e, {%so_e}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo.link [@e_in] -> [@e, @e_out] ([] [0, 64])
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
        %3 = aie.objectfifo.acquire @d(Consume, 1) : memref<64xi32>
        aie.objectfifo.release @d(Consume, 1)
        %4 = aie.objectfifo.acquire @e(Consume, 1) : memref<64xi32>
        aie.objectfifo.release @e(Consume, 1)
      }
      aie.end
    }
  }
}
