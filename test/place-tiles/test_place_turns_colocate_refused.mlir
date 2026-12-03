//===- test_place_turns_colocate_refused.mlir ------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --split-input-file --verify-diagnostics --aie-place-tiles %s

// @mem_tiles_too_busy: a core reads @a and @b, forwarded by mem tiles that
// also pass three and two other fifos between shims, and @c: in turns on
// one channel @a and @b need their mem tiles placed as one, with seven S2MM,
// which no mem tile has. The placer says so, naming the mem tiles and the
// core, where it placed one beside the other and left allocation short a
// core channel before.

module @mem_tiles_too_busy {
  aie.device(npu2) {
    %s0 = aie.logical_tile<ShimNOCTile>(?, ?)
    %s1 = aie.logical_tile<ShimNOCTile>(?, ?)
    %s2 = aie.logical_tile<ShimNOCTile>(?, ?)
    %s3 = aie.logical_tile<ShimNOCTile>(?, ?)
    %s4 = aie.logical_tile<ShimNOCTile>(?, ?)
    %s5 = aie.logical_tile<ShimNOCTile>(?, ?)
    %s6 = aie.logical_tile<ShimNOCTile>(?, ?)
    %s7 = aie.logical_tile<ShimNOCTile>(?, ?)
    %s8 = aie.logical_tile<ShimNOCTile>(?, ?)
    %s9 = aie.logical_tile<ShimNOCTile>(?, ?)
    %s10 = aie.logical_tile<ShimNOCTile>(?, ?)
    %s11 = aie.logical_tile<ShimNOCTile>(?, ?)
    // expected-error@+1 {{takes turns with 1 other mem tile(s) on a core's DMA channel, so they are placed as one, which needs 7 input/6 output DMA channels; no mem tile has them free}}
    %m1 = aie.logical_tile<MemTile>(?, ?)
    // expected-note@+1 {{a mem tile placed with it}}
    %m2 = aie.logical_tile<MemTile>(?, ?)
    %core = aie.logical_tile<CoreTile>(?, ?)
    aie.objectfifo @a_in(%s0, {%m1}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo @a(%m1, {%core}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo.link [@a_in] -> [@a] ([] [])
    aie.objectfifo @b_in(%s1, {%m2}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo @b(%m2, {%core}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo.link [@b_in] -> [@b] ([] [])
    aie.objectfifo @c(%s2, {%core}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo @pm1_0_in(%s3, {%m1}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo @pm1_0(%m1, {%s4}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo.link [@pm1_0_in] -> [@pm1_0] ([] [])
    aie.objectfifo @pm1_1_in(%s4, {%m1}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo @pm1_1(%m1, {%s5}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo.link [@pm1_1_in] -> [@pm1_1] ([] [])
    aie.objectfifo @pm1_2_in(%s5, {%m1}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo @pm1_2(%m1, {%s6}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo.link [@pm1_2_in] -> [@pm1_2] ([] [])
    aie.objectfifo @pm2_0_in(%s6, {%m2}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo @pm2_0(%m2, {%s7}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo.link [@pm2_0_in] -> [@pm2_0] ([] [])
    aie.objectfifo @pm2_1_in(%s7, {%m2}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo @pm2_1(%m2, {%s8}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo.link [@pm2_1_in] -> [@pm2_1] ([] [])
    // expected-note@+1 {{the core whose channel they take turns on}}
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

// -----

// @eight_mem_tile_sources: eight mem tiles send a core their fifos' initial
// objects, linked through nothing. Allocation turns a mem tile's fifos as
// their link moves objects across it, so these take no turns, and the
// placer refuses the core's eight channels, where it counted turns
// allocation never takes before.

module @eight_mem_tile_sources {
  aie.device(npu2) {
    %m_a = aie.logical_tile<MemTile>(?, ?)
    %m_b = aie.logical_tile<MemTile>(?, ?)
    %m_c = aie.logical_tile<MemTile>(?, ?)
    %m_d = aie.logical_tile<MemTile>(?, ?)
    %m_e = aie.logical_tile<MemTile>(?, ?)
    %m_f = aie.logical_tile<MemTile>(?, ?)
    %m_g = aie.logical_tile<MemTile>(?, ?)
    %m_h = aie.logical_tile<MemTile>(?, ?)
    // expected-error@+2 {{requires 8 input/0 output DMA channels}}
    // expected-note@+1 {{placer selected this tile}}
    %core = aie.logical_tile<CoreTile>(?, ?)
    aie.objectfifo @a(%m_a, {%core}, 2 : i32) : !aie.objectfifo<memref<64xi32>> = [dense<1> : memref<64xi32>, dense<2> : memref<64xi32>]
    aie.objectfifo @b(%m_b, {%core}, 2 : i32) : !aie.objectfifo<memref<64xi32>> = [dense<1> : memref<64xi32>, dense<2> : memref<64xi32>]
    aie.objectfifo @c(%m_c, {%core}, 2 : i32) : !aie.objectfifo<memref<64xi32>> = [dense<1> : memref<64xi32>, dense<2> : memref<64xi32>]
    aie.objectfifo @d(%m_d, {%core}, 2 : i32) : !aie.objectfifo<memref<64xi32>> = [dense<1> : memref<64xi32>, dense<2> : memref<64xi32>]
    aie.objectfifo @e(%m_e, {%core}, 2 : i32) : !aie.objectfifo<memref<64xi32>> = [dense<1> : memref<64xi32>, dense<2> : memref<64xi32>]
    aie.objectfifo @f(%m_f, {%core}, 2 : i32) : !aie.objectfifo<memref<64xi32>> = [dense<1> : memref<64xi32>, dense<2> : memref<64xi32>]
    aie.objectfifo @g(%m_g, {%core}, 2 : i32) : !aie.objectfifo<memref<64xi32>> = [dense<1> : memref<64xi32>, dense<2> : memref<64xi32>]
    aie.objectfifo @h(%m_h, {%core}, 2 : i32) : !aie.objectfifo<memref<64xi32>> = [dense<1> : memref<64xi32>, dense<2> : memref<64xi32>]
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
        %7 = aie.objectfifo.acquire @h(Consume, 1) : memref<64xi32>
        aie.objectfifo.release @h(Consume, 1)
      }
      aie.end
    }
  }
}
