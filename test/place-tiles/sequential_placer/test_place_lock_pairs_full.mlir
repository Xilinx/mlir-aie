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

// -----

// A core's barrier, a pair of one only it and the runtime sequence use, has
// no tile it reaches with room: its own 16 locks are pinned wherever it
// lands, and every other core tile holds 16 too.

// CHECK: error: no available compute tiles for placement (lock capacity unsatisfiable)
module @barrier_no_room {
  aie.device(npu2_1col) {
    %t03 = aie.tile(0, 3)
    %t04 = aie.tile(0, 4)
    %t05 = aie.tile(0, 5)
    %c = aie.logical_tile<CoreTile>(?, ?)
    %n0 = aie.lock(%t03, 0) {sym_name = "n0"}
    %n1 = aie.lock(%t03, 1) {sym_name = "n1"}
    %n2 = aie.lock(%t03, 2) {sym_name = "n2"}
    %n3 = aie.lock(%t03, 3) {sym_name = "n3"}
    %n4 = aie.lock(%t03, 4) {sym_name = "n4"}
    %n5 = aie.lock(%t03, 5) {sym_name = "n5"}
    %n6 = aie.lock(%t03, 6) {sym_name = "n6"}
    %n7 = aie.lock(%t03, 7) {sym_name = "n7"}
    %n8 = aie.lock(%t03, 8) {sym_name = "n8"}
    %n9 = aie.lock(%t03, 9) {sym_name = "n9"}
    %n10 = aie.lock(%t03, 10) {sym_name = "n10"}
    %n11 = aie.lock(%t03, 11) {sym_name = "n11"}
    %n12 = aie.lock(%t03, 12) {sym_name = "n12"}
    %n13 = aie.lock(%t03, 13) {sym_name = "n13"}
    %n14 = aie.lock(%t03, 14) {sym_name = "n14"}
    %n15 = aie.lock(%t03, 15) {sym_name = "n15"}
    %m0 = aie.lock(%t04, 0) {sym_name = "m0"}
    %m1 = aie.lock(%t04, 1) {sym_name = "m1"}
    %m2 = aie.lock(%t04, 2) {sym_name = "m2"}
    %m3 = aie.lock(%t04, 3) {sym_name = "m3"}
    %m4 = aie.lock(%t04, 4) {sym_name = "m4"}
    %m5 = aie.lock(%t04, 5) {sym_name = "m5"}
    %m6 = aie.lock(%t04, 6) {sym_name = "m6"}
    %m7 = aie.lock(%t04, 7) {sym_name = "m7"}
    %m8 = aie.lock(%t04, 8) {sym_name = "m8"}
    %m9 = aie.lock(%t04, 9) {sym_name = "m9"}
    %m10 = aie.lock(%t04, 10) {sym_name = "m10"}
    %m11 = aie.lock(%t04, 11) {sym_name = "m11"}
    %m12 = aie.lock(%t04, 12) {sym_name = "m12"}
    %m13 = aie.lock(%t04, 13) {sym_name = "m13"}
    %m14 = aie.lock(%t04, 14) {sym_name = "m14"}
    %m15 = aie.lock(%t04, 15) {sym_name = "m15"}
    %s0 = aie.lock(%t05, 0) {sym_name = "s0"}
    %s1 = aie.lock(%t05, 1) {sym_name = "s1"}
    %s2 = aie.lock(%t05, 2) {sym_name = "s2"}
    %s3 = aie.lock(%t05, 3) {sym_name = "s3"}
    %s4 = aie.lock(%t05, 4) {sym_name = "s4"}
    %s5 = aie.lock(%t05, 5) {sym_name = "s5"}
    %s6 = aie.lock(%t05, 6) {sym_name = "s6"}
    %s7 = aie.lock(%t05, 7) {sym_name = "s7"}
    %s8 = aie.lock(%t05, 8) {sym_name = "s8"}
    %s9 = aie.lock(%t05, 9) {sym_name = "s9"}
    %s10 = aie.lock(%t05, 10) {sym_name = "s10"}
    %s11 = aie.lock(%t05, 11) {sym_name = "s11"}
    %s12 = aie.lock(%t05, 12) {sym_name = "s12"}
    %s13 = aie.lock(%t05, 13) {sym_name = "s13"}
    %s14 = aie.lock(%t05, 14) {sym_name = "s14"}
    %s15 = aie.lock(%t05, 15) {sym_name = "s15"}
    %p0 = aie.lock(%c, 0) {sym_name = "p0"}
    %p1 = aie.lock(%c, 1) {sym_name = "p1"}
    %p2 = aie.lock(%c, 2) {sym_name = "p2"}
    %p3 = aie.lock(%c, 3) {sym_name = "p3"}
    %p4 = aie.lock(%c, 4) {sym_name = "p4"}
    %p5 = aie.lock(%c, 5) {sym_name = "p5"}
    %p6 = aie.lock(%c, 6) {sym_name = "p6"}
    %p7 = aie.lock(%c, 7) {sym_name = "p7"}
    %p8 = aie.lock(%c, 8) {sym_name = "p8"}
    %p9 = aie.lock(%c, 9) {sym_name = "p9"}
    %p10 = aie.lock(%c, 10) {sym_name = "p10"}
    %p11 = aie.lock(%c, 11) {sym_name = "p11"}
    %p12 = aie.lock(%c, 12) {sym_name = "p12"}
    %p13 = aie.lock(%c, 13) {sym_name = "p13"}
    %p14 = aie.lock(%c, 14) {sym_name = "p14"}
    %p15 = aie.lock(%c, 15) {sym_name = "p15"}
    %b = aie.lock(%c)
    aie.core(%c) {
      %one = arith.constant 1 : i32
      aie.use_lock(%b, AcquireGreaterEqual, %one)
      aie.end
    }
    aie.runtime_sequence() {
      %one = arith.constant 1 : i32
      aiex.set_lock(%b, %one)
    }
  }
}
