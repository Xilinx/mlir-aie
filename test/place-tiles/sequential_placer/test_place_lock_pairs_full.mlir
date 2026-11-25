//===- test_place_lock_pairs_full.mlir -------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: not aie-opt --split-input-file --aie-place-tiles %s 2>&1 | FileCheck %s

// (0, 2) holds 16 locks and (0, 3) 15 with @g's pair. In reach of (0, 2),
// @f's pair only the two cores use has no tile both reach with room; apart,
// @f's sending pool on (0, 2) has none either. No placement fits, so the
// placer refuses rather than leave it to allocation.

// CHECK: error: no available compute tiles for placement (lock capacity unsatisfiable)
module @c2c_both_full {
  aie.device(npu2_1col) {
    %shim = aie.tile(0, 0)
    %t02 = aie.tile(0, 2)
    %t03 = aie.tile(0, 3)
    %k0 = aie.lock(%t02, 0) {sym_name = "full0"}
    %k1 = aie.lock(%t02, 1) {sym_name = "full1"}
    %k2 = aie.lock(%t02, 2) {sym_name = "full2"}
    %k3 = aie.lock(%t02, 3) {sym_name = "full3"}
    %k4 = aie.lock(%t02, 4) {sym_name = "full4"}
    %k5 = aie.lock(%t02, 5) {sym_name = "full5"}
    %k6 = aie.lock(%t02, 6) {sym_name = "full6"}
    %k7 = aie.lock(%t02, 7) {sym_name = "full7"}
    %k8 = aie.lock(%t02, 8) {sym_name = "full8"}
    %k9 = aie.lock(%t02, 9) {sym_name = "full9"}
    %k10 = aie.lock(%t02, 10) {sym_name = "full10"}
    %k11 = aie.lock(%t02, 11) {sym_name = "full11"}
    %k12 = aie.lock(%t02, 12) {sym_name = "full12"}
    %k13 = aie.lock(%t02, 13) {sym_name = "full13"}
    %h0 = aie.lock(%t03, 0) {sym_name = "held0"}
    %h1 = aie.lock(%t03, 1) {sym_name = "held1"}
    %h2 = aie.lock(%t03, 2) {sym_name = "held2"}
    %h3 = aie.lock(%t03, 3) {sym_name = "held3"}
    %h4 = aie.lock(%t03, 4) {sym_name = "held4"}
    %h5 = aie.lock(%t03, 5) {sym_name = "held5"}
    %h6 = aie.lock(%t03, 6) {sym_name = "held6"}
    %h7 = aie.lock(%t03, 7) {sym_name = "held7"}
    %h8 = aie.lock(%t03, 8) {sym_name = "held8"}
    %h9 = aie.lock(%t03, 9) {sym_name = "held9"}
    %h10 = aie.lock(%t03, 10) {sym_name = "held10"}
    %h11 = aie.lock(%t03, 11) {sym_name = "held11"}
    %h12 = aie.lock(%t03, 12) {sym_name = "held12"}
    %c1 = aie.logical_tile<CoreTile>(?, ?)
    aie.objectfifo @in(%shim, {%t02}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @f(%t02, {%c1}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @g(%c1, {%shim}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.core(%t02) {
      %0 = aie.objectfifo.acquire @in(Consume, 1) : memref<16xi32>
      %1 = aie.objectfifo.acquire @f(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @in(Consume, 1)
      aie.objectfifo.release @f(Produce, 1)
      aie.end
    }
    aie.core(%c1) {
      %0 = aie.objectfifo.acquire @f(Consume, 1) : memref<16xi32>
      %1 = aie.objectfifo.acquire @g(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @f(Consume, 1)
      aie.objectfifo.release @g(Produce, 1)
      aie.end
    }
  }
}

// -----

// Pinned to (0, 3), the core outranks the count's greedy homing but not its
// true lower bound: (0, 2) and (0, 3), the only tiles both cores reach, have
// one lock left between them for @f's pair.

// CHECK: error: tile (0, 3) and the tiles its cores reach have too few locks left for it (lock capacity unsatisfiable)
module @c2c_both_full_pinned {
  aie.device(npu2_1col) {
    %shim = aie.tile(0, 0)
    %t02 = aie.tile(0, 2)
    %t03 = aie.tile(0, 3)
    %k0 = aie.lock(%t02, 0) {sym_name = "full0"}
    %k1 = aie.lock(%t02, 1) {sym_name = "full1"}
    %k2 = aie.lock(%t02, 2) {sym_name = "full2"}
    %k3 = aie.lock(%t02, 3) {sym_name = "full3"}
    %k4 = aie.lock(%t02, 4) {sym_name = "full4"}
    %k5 = aie.lock(%t02, 5) {sym_name = "full5"}
    %k6 = aie.lock(%t02, 6) {sym_name = "full6"}
    %k7 = aie.lock(%t02, 7) {sym_name = "full7"}
    %k8 = aie.lock(%t02, 8) {sym_name = "full8"}
    %k9 = aie.lock(%t02, 9) {sym_name = "full9"}
    %k10 = aie.lock(%t02, 10) {sym_name = "full10"}
    %k11 = aie.lock(%t02, 11) {sym_name = "full11"}
    %k12 = aie.lock(%t02, 12) {sym_name = "full12"}
    %k13 = aie.lock(%t02, 13) {sym_name = "full13"}
    %h0 = aie.lock(%t03, 0) {sym_name = "held0"}
    %h1 = aie.lock(%t03, 1) {sym_name = "held1"}
    %h2 = aie.lock(%t03, 2) {sym_name = "held2"}
    %h3 = aie.lock(%t03, 3) {sym_name = "held3"}
    %h4 = aie.lock(%t03, 4) {sym_name = "held4"}
    %h5 = aie.lock(%t03, 5) {sym_name = "held5"}
    %h6 = aie.lock(%t03, 6) {sym_name = "held6"}
    %h7 = aie.lock(%t03, 7) {sym_name = "held7"}
    %h8 = aie.lock(%t03, 8) {sym_name = "held8"}
    %h9 = aie.lock(%t03, 9) {sym_name = "held9"}
    %h10 = aie.lock(%t03, 10) {sym_name = "held10"}
    %h11 = aie.lock(%t03, 11) {sym_name = "held11"}
    %h12 = aie.lock(%t03, 12) {sym_name = "held12"}
    %c1 = aie.logical_tile<CoreTile>(0, 3)
    aie.objectfifo @in(%shim, {%t02}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @f(%t02, {%c1}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @g(%c1, {%shim}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.core(%t02) {
      %0 = aie.objectfifo.acquire @in(Consume, 1) : memref<16xi32>
      %1 = aie.objectfifo.acquire @f(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @in(Consume, 1)
      aie.objectfifo.release @f(Produce, 1)
      aie.end
    }
    aie.core(%c1) {
      %0 = aie.objectfifo.acquire @f(Consume, 1) : memref<16xi32>
      %1 = aie.objectfifo.acquire @g(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @f(Consume, 1)
      aie.objectfifo.release @g(Produce, 1)
      aie.end
    }
  }
}
