//===- aie-align-vector-accesses.mlir --------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --aie-align-vector-accesses %s | FileCheck %s

// A vector access gets the alignment that its memref's base and the offset's
// congruence prove, and nothing it does not.

// CHECK-LABEL: aie.device(npu2)
aie.device(npu2) {
  %t = aie.tile(0, 2)
  %buf = aie.buffer(%t) {sym_name = "buf"} : memref<4x32x8xi32>
  %flat = aie.buffer(%t) {sym_name = "flat"} : memref<64xf32>
  %pinned = aie.buffer(%t) {address = 1056 : i32, sym_name = "pinned"} : memref<64xf32>
  %obj0 = aie.buffer(%t) {sym_name = "obj0"} : memref<256xi8>
  %obj1 = aie.buffer(%t) {sym_name = "obj1"} : memref<256xi8>
  %idx = aie.buffer(%t) {sym_name = "idx"} : memref<4xindex>
  %indices = aie.buffer(%t) {sym_name = "indices"} : memref<64xindex>
  %vindices = aie.buffer(%t) {sym_name = "vindices"} : memref<4xvector<16xindex>>
  %obj2 = aie.buffer(%t) {address = 1040 : i32, sym_name = "obj2"} : memref<256xi8>
  %flag = aie.buffer(%t) {sym_name = "flag"} : memref<1xi1>
  %core = aie.core(%t) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %c5 = arith.constant 5 : index
    %c32 = arith.constant 32 : index
    %zero = arith.constant dense<0> : vector<16xi32>
    %fzero = arith.constant dense<0.0> : vector<16xf32>
    scf.for %i = %c1 to %c5 step %c1 {
      scf.for %j = %c1 to %c32 step %c2 {
        %a = arith.subi %i, %c1 : index
        %b = arith.subi %j, %c1 : index
        // (j - 1) is even, so the offset is a multiple of 2 * 8 * 4 bytes.
        // CHECK: vector.store %{{.*}}, %{{.*}}[%{{.*}}, %{{.*}}, %{{.*}}] alignment = 64 : memref<4x32x8xi32>, vector<16xi32>
        vector.store %zero, %buf[%a, %b, %c0] : memref<4x32x8xi32>, vector<16xi32>
        // (i - 1) can be odd, so a row of 8 x i32 is all that is known.
        // CHECK: vector.load %{{.*}}[%{{.*}}, %{{.*}}, %{{.*}}] alignment = 32 : memref<4x32x8xi32>, vector<16xi32>
        %v = vector.load %buf[%c0, %a, %c0] : memref<4x32x8xi32>, vector<16xi32>
      }
    }
    // Three floats in: no better than the element.
    // CHECK: vector.load %{{.*}}[%{{.*}}] : memref<64xf32>, vector<16xf32>
    %u = vector.load %flat[%c3] : memref<64xf32>, vector<16xf32>
    // A pinned address promises what it is divisible by: 1056 = 33 * 32.
    // CHECK: vector.store %{{.*}}, %{{.*}}[%{{.*}}] alignment = 32 : memref<64xf32>, vector<16xf32>
    vector.store %fzero, %pinned[%c0] : memref<64xf32>, vector<16xf32>
    // An index read from memory is unknown.
    // CHECK: vector.load %{{.*}}[%{{.*}}] : memref<64xf32>, vector<16xf32>
    %k = memref.load %idx[%c0] : memref<4xindex>
    %w = vector.load %flat[%k] : memref<64xf32>, vector<16xf32>

    // A view keeps the buffer's aligned pointer; its offset counts.
    // CHECK: vector.load %{{.*}}[%{{.*}}, %{{.*}}] alignment = 64 : memref<4x16xf32>, vector<16xf32>
    // CHECK: vector.load %{{.*}}[%{{.*}}, %{{.*}}] alignment = 32 : memref<4x8xf32, strided<[8, 1], offset: 8>>, vector<8xf32>
    %r = memref.reinterpret_cast %flat to offset: [0], sizes: [4, 16], strides: [16, 1] : memref<64xf32> to memref<4x16xf32>
    %rv = vector.load %r[%c2, %c0] : memref<4x16xf32>, vector<16xf32>
    %q = memref.reinterpret_cast %flat to offset: [8], sizes: [4, 8], strides: [8, 1] : memref<64xf32> to memref<4x8xf32, strided<[8, 1], offset: 8>>
    %qv = vector.load %q[%c0, %c0] : memref<4x8xf32, strided<[8, 1], offset: 8>>, vector<8xf32>

    // A view's dynamic offset counts as an index would.
    // CHECK: vector.load %{{.*}}[%{{.*}}, %{{.*}}] alignment = 64 : memref<2x16xf32, strided<[16, 1], offset: ?>>, vector<16xf32>
    // CHECK: vector.load %{{.*}}[%{{.*}}] alignment = 32 : memref<16xf32, strided<[1], offset: ?>>, vector<8xf32>
    scf.for %n = %c0 to %c2 step %c1 {
      %at = arith.muli %n, %c32 : index
      %dv = memref.reinterpret_cast %flat to offset: [%at], sizes: [2, 16], strides: [16, 1] : memref<64xf32> to memref<2x16xf32, strided<[16, 1], offset: ?>>
      %dvv = vector.load %dv[%c1, %c0] : memref<2x16xf32, strided<[16, 1], offset: ?>>, vector<16xf32>
      %c8 = arith.constant 8 : index
      %sv = memref.subview %dv[%c1, %c8] [1, 16] [1, 1] : memref<2x16xf32, strided<[16, 1], offset: ?>> to memref<16xf32, strided<[1], offset: ?>>
      %svv = vector.load %sv[%c0] : memref<16xf32, strided<[1], offset: ?>>, vector<8xf32>
    }

    // An offset carried by the loop and advanced by 32 floats, then by 4.
    // CHECK: vector.load %{{.*}}[%{{.*}}] alignment = 64 : memref<64xf32>, vector<16xf32>
    // CHECK: vector.load %{{.*}}[%{{.*}}] alignment = 16 : memref<64xf32>, vector<16xf32>
    %c4 = arith.constant 4 : index
    %off:2 = scf.for %n = %c0 to %c2 step %c1 iter_args(%o32 = %c0, %o4 = %c0) -> (index, index) {
      %ov = vector.load %flat[%o32] : memref<64xf32>, vector<16xf32>
      %ow = vector.load %flat[%o4] : memref<64xf32>, vector<16xf32>
      %n32 = arith.addi %o32, %c32 : index
      %n4 = arith.addi %o4, %c4 : index
      scf.yield %n32, %n4 : index, index
    }

    // Buffers swapped as loop-carried values keep the smaller alignment.
    // CHECK: scf.for {{.*}} iter_args(%[[X:.*]] = %{{.*}}, %[[Y:.*]] = %{{.*}})
    // CHECK: vector.load %[[X]][%{{.*}}] alignment = 32 : memref<64xf32>, vector<16xf32>
    %sw:2 = scf.for %n = %c0 to %c5 step %c1 iter_args(%x = %flat, %y = %pinned) -> (memref<64xf32>, memref<64xf32>) {
      %xv = vector.load %x[%c0] : memref<64xf32>, vector<16xf32>
      scf.yield %y, %x : memref<64xf32>, memref<64xf32>
    }

    // Either of two buffers: the smaller alignment.
    // CHECK: %[[SEL:.*]] = arith.select
    // CHECK: vector.load %[[SEL]][%{{.*}}] alignment = 32 : memref<64xf32>, vector<16xf32>
    // CHECK: %[[IF:.*]] = scf.if
    // CHECK: vector.load %[[IF]][%{{.*}}] alignment = 32 : memref<64xf32>, vector<16xf32>
    %cond = memref.load %flag[%c0] : memref<1xi1>
    %sel = arith.select %cond, %flat, %pinned : memref<64xf32>
    %selv = vector.load %sel[%c0] : memref<64xf32>, vector<16xf32>
    %if = scf.if %cond -> (memref<64xf32>) {
      scf.yield %flat : memref<64xf32>
    } else {
      scf.yield %pinned : memref<64xf32>
    }
    %ifv = vector.load %if[%c0] : memref<64xf32>, vector<16xf32>

    // An alignment already there is never lowered, only raised.
    // CHECK: vector.load %{{.*}}[%{{.*}}] alignment = 64 : memref<64xf32>, vector<16xf32>
    // CHECK: vector.load %{{.*}}[%{{.*}}] alignment = 64 : memref<64xf32>, vector<16xf32>
    %kept = vector.load %flat[%c2] alignment = 64 : memref<64xf32>, vector<16xf32>
    %raised = vector.load %flat[%c0] alignment = 8 : memref<64xf32>, vector<16xf32>

    // Offsets by subtraction: 48 - 16 n floats.
    // CHECK: vector.load %{{.*}}[%{{.*}}] alignment = 64 : memref<64xf32>, vector<16xf32>
    %c16 = arith.constant 16 : index
    %c48 = arith.constant 48 : index
    scf.for %n = %c0 to %c2 step %c1 {
      %m = arith.muli %n, %c16 : index
      %back = arith.subi %c48, %m : index
      %bv = vector.load %flat[%back] : memref<64xf32>, vector<16xf32>
    }

    // A step read from memory says nothing of the induction variable.
    // CHECK: vector.load %{{.*}}[%{{.*}}] : memref<64xf32>, vector<16xf32>
    %step = memref.load %idx[%c1] : memref<4xindex>
    scf.for %n = %c0 to %c32 step %step {
      %sv = vector.load %flat[%n] : memref<64xf32>, vector<16xf32>
    }

    // Three slots, one of which can hold a buffer pinned at 1040 = 65 * 16.
    // CHECK: %[[T0:.*]] = memref.alloca() : memref<memref<256xi8>>
    // CHECK: %[[T1:.*]] = memref.alloca() : memref<memref<256xi8>>
    // CHECK: %[[T2:.*]] = memref.alloca() : memref<memref<256xi8>>
    %t0 = memref.alloca() : memref<memref<256xi8>>
    %t1 = memref.alloca() : memref<memref<256xi8>>
    %t2 = memref.alloca() : memref<memref<256xi8>>
    memref.store %obj0, %t0[] : memref<memref<256xi8>>
    memref.store %obj1, %t1[] : memref<memref<256xi8>>
    memref.store %obj2, %t2[] : memref<memref<256xi8>>
    scf.for %n = %c0 to %c5 step %c1 {
      // CHECK: %[[P0:.*]] = memref.load %[[T0]][] : memref<memref<256xi8>>
      // CHECK: vector.load %[[P0]][%{{.*}}] alignment = 16 : memref<256xi8>, vector<64xi8>
      %p0 = memref.load %t0[] : memref<memref<256xi8>>
      %pv = vector.load %p0[%c0] : memref<256xi8>, vector<64xi8>
      %p1 = memref.load %t1[] : memref<memref<256xi8>>
      %p2 = memref.load %t2[] : memref<memref<256xi8>>
      memref.store %p1, %t0[] : memref<memref<256xi8>>
      memref.store %p2, %t1[] : memref<memref<256xi8>>
      memref.store %p0, %t2[] : memref<memref<256xi8>>
    }

    // An assumption is about where the view starts, 1056 + 8 * 4 = 1088 here,
    // not about the pointer that the view's offset counts from. At index 8 the
    // address is 1120, a multiple of 32 only, which the buffer's own does say.
    // CHECK: %[[SUB:.*]] = memref.assume_alignment %{{.*}}, 64 : memref<32xf32, strided<[1], offset: 8>>
    // CHECK: vector.load %[[SUB]][%{{.*}}] alignment = 32 : memref<32xf32, strided<[1], offset: 8>>, vector<16xf32>
    %c8 = arith.constant 8 : index
    %sub = memref.subview %pinned[8] [32] [1] : memref<64xf32> to memref<32xf32, strided<[1], offset: 8>>
    %asub = memref.assume_alignment %sub, 64 : memref<32xf32, strided<[1], offset: 8>>
    %sv = vector.load %asub[%c8] : memref<32xf32, strided<[1], offset: 8>>, vector<16xf32>
    // With offset 0 the two are the same. (An assumption is taken at its word.)
    // CHECK: %[[WHOLE:.*]] = memref.assume_alignment %{{.*}}, 64 : memref<64xf32>
    // CHECK: vector.load %[[WHOLE]][%{{.*}}] alignment = 64 : memref<64xf32>, vector<16xf32>
    %whole = memref.assume_alignment %pinned, 64 : memref<64xf32>
    %wv = vector.load %whole[%c16] : memref<64xf32>, vector<16xf32>

    // A vector of index has no width to align to.
    // CHECK: vector.load %{{.*}}[%{{.*}}] : memref<64xindex>, vector<16xindex>
    // CHECK: vector.store %{{.*}}, %{{.*}}[%{{.*}}] : memref<64xindex>, vector<16xindex>
    // CHECK: vector.load %{{.*}}[%{{.*}}] : memref<4xvector<16xindex>>, vector<16xindex>
    %ix = vector.load %indices[%c0] : memref<64xindex>, vector<16xindex>
    vector.store %ix, %indices[%c0] : memref<64xindex>, vector<16xindex>
    %vx = vector.load %vindices[%c0] : memref<4xvector<16xindex>>, vector<16xindex>

    // 2^64 + 16 doesn't fit in 64 bits, but its low bits say enough.
    // CHECK: vector.load %{{.*}}[%{{.*}}] alignment = 64 : memref<64xf32>, vector<16xf32>
    %wide = arith.constant 18446744073709551632 : i128
    %wi = arith.index_cast %wide : i128 to index
    %wiv = vector.load %flat[%wi] : memref<64xf32>, vector<16xf32>

    // An object FIFO's slots, rotated: every object they hold is a buffer.
    // CHECK: %[[S0:.*]] = memref.alloca() : memref<memref<256xi8>>
    %s0 = memref.alloca() : memref<memref<256xi8>>
    %s1 = memref.alloca() : memref<memref<256xi8>>
    memref.store %obj0, %s0[] : memref<memref<256xi8>>
    memref.store %obj1, %s1[] : memref<memref<256xi8>>
    scf.for %n = %c0 to %c5 step %c1 {
      // CHECK: %[[O:.*]] = memref.load %[[S0]][] : memref<memref<256xi8>>
      // CHECK: vector.load %[[O]][%{{.*}}] alignment = 64 : memref<256xi8>, vector<64xi8>
      %o = memref.load %s0[] : memref<memref<256xi8>>
      %x = vector.load %o[%c0] : memref<256xi8>, vector<64xi8>
      %p = memref.load %s1[] : memref<memref<256xi8>>
      memref.store %p, %s0[] : memref<memref<256xi8>>
      memref.store %o, %s1[] : memref<memref<256xi8>>
    }

    // A slot that escapes may hold anything.
    // CHECK: %[[E:.*]] = memref.alloca() : memref<memref<256xi8>>
    // CHECK: %[[EO:.*]] = memref.load %[[E]][] : memref<memref<256xi8>>
    // CHECK: vector.load %[[EO]][%{{.*}}] : memref<256xi8>, vector<64xi8>
    %e = memref.alloca() : memref<memref<256xi8>>
    memref.store %obj0, %e[] : memref<memref<256xi8>>
    func.call @escape(%e) : (memref<memref<256xi8>>) -> ()
    %eo = memref.load %e[] : memref<memref<256xi8>>
    %y = vector.load %eo[%c0] : memref<256xi8>, vector<64xi8>
    aie.end
  }
  func.func private @escape(memref<memref<256xi8>>)

  // A memref argument may be any memref, an unaligned view included.
  // CHECK-LABEL: func.func @argument
  // CHECK: vector.load %{{.*}}[%{{.*}}] : memref<64xf32>, vector<16xf32>
  func.func @argument(%m: memref<64xf32>) -> vector<16xf32> {
    %c0 = arith.constant 0 : index
    %v = vector.load %m[%c0] : memref<64xf32>, vector<16xf32>
    return %v : vector<16xf32>
  }
}
