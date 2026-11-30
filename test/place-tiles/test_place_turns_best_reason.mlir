//===- test_place_turns_best_reason.mlir -----------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: not aie-opt --aie-place-tiles %s 2>&1 | FileCheck %s

// A core reading five mem tile forwards on two S2MM channels needs three
// joins; allocation refuses it on fixed tiles too. The greedy first pair's
// grouping spares at most one and stops on the core's BD ids; another first
// pair spares two and stops where several cores feed the peers left. The
// note names the reason the core is left short with, the best grouping's.
// CHECK: error: tile ({{.*}}) requires 3 input/0 output DMA channels
// CHECK: note: its objectFIFOs take no turns on one DMA channel: several cores feed the peers
// CHECK-NOT: on the core:
module @best_reason {
  aie.device(npu2) {
    %s0 = aie.logical_tile<ShimNOCTile>(?, ?)
    %s1 = aie.logical_tile<ShimNOCTile>(?, ?)
    %m = aie.logical_tile<MemTile>(?, ?)
    %core = aie.logical_tile<CoreTile>(?, ?)
    %p = aie.logical_tile<CoreTile>(?, ?)
    %q = aie.logical_tile<CoreTile>(?, ?)
    aie.objectfifo @e_in(%q, {%m}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @e(%m, {%core}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo.link [@e_in] -> [@e] ([] [])
    aie.objectfifo @f_in(%q, {%m}, 3 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @f(%m, {%core}, 3 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo.link [@f_in] -> [@f] ([] [])
    aie.objectfifo @a_in(%q, {%m}, 1 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @a(%m, {%core}, 1 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo.link [@a_in] -> [@a] ([] [])
    aie.objectfifo @g_in(%p, {%m}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @g(%m, {%core}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo.link [@g_in] -> [@g] ([] [])
    aie.objectfifo @b_in(%s0, {%m}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @b(%m, {%core}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo.link [@b_in] -> [@b] ([] [])
    aie.core(%p) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c8 = arith.constant 8 : index
      scf.for %i = %c0 to %c8 step %c1 {
        %pg_0 = aie.objectfifo.acquire @g_in(Produce, 1) : memref<16xi32>
        aie.objectfifo.release @g_in(Produce, 1)
      }
      aie.end
    }
    aie.core(%q) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c8 = arith.constant 8 : index
      scf.for %i = %c0 to %c8 step %c1 {
        %pf_0 = aie.objectfifo.acquire @f_in(Produce, 1) : memref<16xi32>
        aie.objectfifo.release @f_in(Produce, 1)
        %pa_0 = aie.objectfifo.acquire @a_in(Produce, 1) : memref<16xi32>
        aie.objectfifo.release @a_in(Produce, 1)
        %pe_0, %pe_1 = aie.objectfifo.acquire @e_in(Produce, 2) : memref<16xi32>, memref<16xi32>
        aie.objectfifo.release @e_in(Produce, 2)
      }
      aie.end
    }
    aie.core(%core) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c8 = arith.constant 8 : index
      scf.for %i = %c0 to %c8 step %c1 {
        %v0_0, %v0_1 = aie.objectfifo.acquire @b(Consume, 2) : memref<16xi32>, memref<16xi32>
        %v1_0 = aie.objectfifo.acquire @g(Consume, 1) : memref<16xi32>
        %v2_0, %v2_1 = aie.objectfifo.acquire @e(Consume, 2) : memref<16xi32>, memref<16xi32>
        aie.objectfifo.release @b(Consume, 2)
        %v4_0 = aie.objectfifo.acquire @a(Consume, 1) : memref<16xi32>
        aie.objectfifo.release @g(Consume, 1)
        %v6_0 = aie.objectfifo.acquire @f(Consume, 1) : memref<16xi32>
        aie.objectfifo.release @e(Consume, 2)
        aie.objectfifo.release @f(Consume, 1)
        aie.objectfifo.release @a(Consume, 1)
      }
      aie.end
    }
  }
}
