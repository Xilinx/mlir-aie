//===- bfp16-load-streams.mlir ---------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt %s -split-input-file --optimize-aievec="aie-target=aie2p" | FileCheck %s

// Each iteration loads the next 8 blocks in order. They become one stream
// started before the loop. Only the first pop of an iteration fills the
// FIFO, since a fill provides enough data for 8 pops of a stream that starts
// at a multiple of 64 bytes. The loop carries the stream's address as a
// pointer.
// CHECK-LABEL: aie.device(npu2) @stream8
// CHECK: aievec.fifo_start %{{.*}}[%c0]
// CHECK: scf.for {{.*}} iter_args({{.*}}) -> (!llvm.ptr, vector<32xi32>, i32)
// CHECK: aievec.fifo_ld_pop_bfp16 %{{.*}}, %{{.*}}, %{{.*}} :
// CHECK-COUNT-7: aievec.fifo_ld_pop_bfp16 {{.*}} no_fill
// CHECK-NOT: aievec.load_bfp16
aie.device(npu2) @stream8 {
  %t = aie.tile(0, 2)
  %b = aie.buffer(%t) {sym_name = "b"} : memref<2304xi8>
  aie.core(%t) {
    %out = memref.alloca() : memref<64xi8>
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c576 = arith.constant 576 : index
    %c72 = arith.constant 72 : index
    %c144 = arith.constant 144 : index
    %c216 = arith.constant 216 : index
    %c288 = arith.constant 288 : index
    %c360 = arith.constant 360 : index
    %c432 = arith.constant 432 : index
    %c504 = arith.constant 504 : index
    scf.for %k = %c0 to %c4 step %c1 {
      %base = arith.muli %k, %c576 : index
      %o0 = arith.addi %base, %c0 : index
      %m0, %e0 = aievec.load_bfp16 %b[%o0] : memref<2304xi8> -> vector<64xi8>, vector<8xi8>
      %o1 = arith.addi %base, %c72 : index
      %m1, %e1 = aievec.load_bfp16 %b[%o1] : memref<2304xi8> -> vector<64xi8>, vector<8xi8>
      %x1 = arith.xori %m0, %m1 : vector<64xi8>
      %o2 = arith.addi %base, %c144 : index
      %m2, %e2 = aievec.load_bfp16 %b[%o2] : memref<2304xi8> -> vector<64xi8>, vector<8xi8>
      %x2 = arith.xori %x1, %m2 : vector<64xi8>
      %o3 = arith.addi %base, %c216 : index
      %m3, %e3 = aievec.load_bfp16 %b[%o3] : memref<2304xi8> -> vector<64xi8>, vector<8xi8>
      %x3 = arith.xori %x2, %m3 : vector<64xi8>
      %o4 = arith.addi %base, %c288 : index
      %m4, %e4 = aievec.load_bfp16 %b[%o4] : memref<2304xi8> -> vector<64xi8>, vector<8xi8>
      %x4 = arith.xori %x3, %m4 : vector<64xi8>
      %o5 = arith.addi %base, %c360 : index
      %m5, %e5 = aievec.load_bfp16 %b[%o5] : memref<2304xi8> -> vector<64xi8>, vector<8xi8>
      %x5 = arith.xori %x4, %m5 : vector<64xi8>
      %o6 = arith.addi %base, %c432 : index
      %m6, %e6 = aievec.load_bfp16 %b[%o6] : memref<2304xi8> -> vector<64xi8>, vector<8xi8>
      %x6 = arith.xori %x5, %m6 : vector<64xi8>
      %o7 = arith.addi %base, %c504 : index
      %m7, %e7 = aievec.load_bfp16 %b[%o7] : memref<2304xi8> -> vector<64xi8>, vector<8xi8>
      %x7 = arith.xori %x6, %m7 : vector<64xi8>
      vector.transfer_write %x7, %out[%c0] {in_bounds = [true]} : vector<64xi8>, memref<64xi8>
    }
    aie.end
  }
}

// -----

// The stream starts at byte 16: the first fill provides 48 bytes of it, enough
// for 6 pops only, so every pop fills.
// CHECK-LABEL: aie.device(npu2) @stream8_start16
// CHECK: aievec.fifo_start
// CHECK: scf.for {{.*}} iter_args
// CHECK-COUNT-8: aievec.fifo_ld_pop_bfp16 %{{[^ ]+}}, %{{[^ ]+}}, %{{[^ ]+}} :
// CHECK-NOT: no_fill
// CHECK-NOT: aievec.load_bfp16
aie.device(npu2) @stream8_start16 {
  %t = aie.tile(0, 2)
  %b = aie.buffer(%t) {sym_name = "b"} : memref<2560xi8>
  aie.core(%t) {
    %out = memref.alloca() : memref<64xi8>
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c16 = arith.constant 16 : index
    %c64 = arith.constant 64 : index
    %c88 = arith.constant 88 : index
    %c160 = arith.constant 160 : index
    %c232 = arith.constant 232 : index
    %c304 = arith.constant 304 : index
    %c376 = arith.constant 376 : index
    %c448 = arith.constant 448 : index
    %c520 = arith.constant 520 : index
    %c576 = arith.constant 576 : index
    scf.for %k = %c0 to %c4 step %c1 {
      %from = arith.muli %k, %c576 : index
      %o0 = arith.addi %from, %c16 : index
      %m0, %e0 = aievec.load_bfp16 %b[%o0] : memref<2560xi8> -> vector<64xi8>, vector<8xi8>
      %o1 = arith.addi %from, %c88 : index
      %m1, %e1 = aievec.load_bfp16 %b[%o1] : memref<2560xi8> -> vector<64xi8>, vector<8xi8>
      %x1 = arith.xori %m0, %m1 : vector<64xi8>
      %o2 = arith.addi %from, %c160 : index
      %m2, %e2 = aievec.load_bfp16 %b[%o2] : memref<2560xi8> -> vector<64xi8>, vector<8xi8>
      %x2 = arith.xori %x1, %m2 : vector<64xi8>
      %o3 = arith.addi %from, %c232 : index
      %m3, %e3 = aievec.load_bfp16 %b[%o3] : memref<2560xi8> -> vector<64xi8>, vector<8xi8>
      %x3 = arith.xori %x2, %m3 : vector<64xi8>
      %o4 = arith.addi %from, %c304 : index
      %m4, %e4 = aievec.load_bfp16 %b[%o4] : memref<2560xi8> -> vector<64xi8>, vector<8xi8>
      %x4 = arith.xori %x3, %m4 : vector<64xi8>
      %o5 = arith.addi %from, %c376 : index
      %m5, %e5 = aievec.load_bfp16 %b[%o5] : memref<2560xi8> -> vector<64xi8>, vector<8xi8>
      %x5 = arith.xori %x4, %m5 : vector<64xi8>
      %o6 = arith.addi %from, %c448 : index
      %m6, %e6 = aievec.load_bfp16 %b[%o6] : memref<2560xi8> -> vector<64xi8>, vector<8xi8>
      %x6 = arith.xori %x5, %m6 : vector<64xi8>
      %o7 = arith.addi %from, %c520 : index
      %m7, %e7 = aievec.load_bfp16 %b[%o7] : memref<2560xi8> -> vector<64xi8>, vector<8xi8>
      %x7 = arith.xori %x6, %m7 : vector<64xi8>
      vector.store %x7, %out[%c0] : memref<64xi8>, vector<64xi8>
    }
    aie.end
  }
}

// -----

// Starts at a multiple of 64 bytes other than 0.
// CHECK-LABEL: aie.device(npu2) @stream8_start64
// CHECK: aievec.fifo_ld_pop_bfp16 %{{.*}}, %{{.*}}, %{{.*}} :
// CHECK-COUNT-7: aievec.fifo_ld_pop_bfp16 {{.*}} no_fill
// CHECK-NOT: aievec.load_bfp16
aie.device(npu2) @stream8_start64 {
  %t = aie.tile(0, 2)
  %b = aie.buffer(%t) {sym_name = "b"} : memref<2560xi8>
  aie.core(%t) {
    %out = memref.alloca() : memref<64xi8>
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c64 = arith.constant 64 : index
    %c136 = arith.constant 136 : index
    %c208 = arith.constant 208 : index
    %c280 = arith.constant 280 : index
    %c352 = arith.constant 352 : index
    %c424 = arith.constant 424 : index
    %c496 = arith.constant 496 : index
    %c568 = arith.constant 568 : index
    %c576 = arith.constant 576 : index
    scf.for %k = %c0 to %c4 step %c1 {
      %from = arith.muli %k, %c576 : index
      %o0 = arith.addi %from, %c64 : index
      %m0, %e0 = aievec.load_bfp16 %b[%o0] : memref<2560xi8> -> vector<64xi8>, vector<8xi8>
      %o1 = arith.addi %from, %c136 : index
      %m1, %e1 = aievec.load_bfp16 %b[%o1] : memref<2560xi8> -> vector<64xi8>, vector<8xi8>
      %x1 = arith.xori %m0, %m1 : vector<64xi8>
      %o2 = arith.addi %from, %c208 : index
      %m2, %e2 = aievec.load_bfp16 %b[%o2] : memref<2560xi8> -> vector<64xi8>, vector<8xi8>
      %x2 = arith.xori %x1, %m2 : vector<64xi8>
      %o3 = arith.addi %from, %c280 : index
      %m3, %e3 = aievec.load_bfp16 %b[%o3] : memref<2560xi8> -> vector<64xi8>, vector<8xi8>
      %x3 = arith.xori %x2, %m3 : vector<64xi8>
      %o4 = arith.addi %from, %c352 : index
      %m4, %e4 = aievec.load_bfp16 %b[%o4] : memref<2560xi8> -> vector<64xi8>, vector<8xi8>
      %x4 = arith.xori %x3, %m4 : vector<64xi8>
      %o5 = arith.addi %from, %c424 : index
      %m5, %e5 = aievec.load_bfp16 %b[%o5] : memref<2560xi8> -> vector<64xi8>, vector<8xi8>
      %x5 = arith.xori %x4, %m5 : vector<64xi8>
      %o6 = arith.addi %from, %c496 : index
      %m6, %e6 = aievec.load_bfp16 %b[%o6] : memref<2560xi8> -> vector<64xi8>, vector<8xi8>
      %x6 = arith.xori %x5, %m6 : vector<64xi8>
      %o7 = arith.addi %from, %c568 : index
      %m7, %e7 = aievec.load_bfp16 %b[%o7] : memref<2560xi8> -> vector<64xi8>, vector<8xi8>
      %x7 = arith.xori %x6, %m7 : vector<64xi8>
      vector.store %x7, %out[%c0] : memref<64xi8>, vector<64xi8>
    }
    aie.end
  }
}

// -----

// The stream of the second outer iteration starts at byte 584.
// CHECK-LABEL: aie.device(npu2) @stream8_outer584
// CHECK: aievec.fifo_start
// CHECK: scf.for {{.*}} iter_args
// CHECK-COUNT-8: aievec.fifo_ld_pop_bfp16 %{{[^ ]+}}, %{{[^ ]+}}, %{{[^ ]+}} :
// CHECK-NOT: no_fill
// CHECK-NOT: aievec.load_bfp16
aie.device(npu2) @stream8_outer584 {
  %t = aie.tile(0, 2)
  %b = aie.buffer(%t) {sym_name = "b"} : memref<4096xi8>
  aie.core(%t) {
    %out = memref.alloca() : memref<64xi8>
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c64 = arith.constant 64 : index
    %c72 = arith.constant 72 : index
    %c144 = arith.constant 144 : index
    %c216 = arith.constant 216 : index
    %c288 = arith.constant 288 : index
    %c360 = arith.constant 360 : index
    %c432 = arith.constant 432 : index
    %c504 = arith.constant 504 : index
    %c576 = arith.constant 576 : index
    %c2 = arith.constant 2 : index
    %c584 = arith.constant 584 : index
    scf.for %z = %c0 to %c2 step %c1 {
      %row = arith.muli %z, %c584 : index
      scf.for %k = %c0 to %c4 step %c1 {
        %from = arith.muli %k, %c576 : index
        %at = arith.addi %from, %row : index
        %o0 = arith.addi %at, %c0 : index
        %m0, %e0 = aievec.load_bfp16 %b[%o0] : memref<4096xi8> -> vector<64xi8>, vector<8xi8>
        %o1 = arith.addi %at, %c72 : index
        %m1, %e1 = aievec.load_bfp16 %b[%o1] : memref<4096xi8> -> vector<64xi8>, vector<8xi8>
        %x1 = arith.xori %m0, %m1 : vector<64xi8>
        %o2 = arith.addi %at, %c144 : index
        %m2, %e2 = aievec.load_bfp16 %b[%o2] : memref<4096xi8> -> vector<64xi8>, vector<8xi8>
        %x2 = arith.xori %x1, %m2 : vector<64xi8>
        %o3 = arith.addi %at, %c216 : index
        %m3, %e3 = aievec.load_bfp16 %b[%o3] : memref<4096xi8> -> vector<64xi8>, vector<8xi8>
        %x3 = arith.xori %x2, %m3 : vector<64xi8>
        %o4 = arith.addi %at, %c288 : index
        %m4, %e4 = aievec.load_bfp16 %b[%o4] : memref<4096xi8> -> vector<64xi8>, vector<8xi8>
        %x4 = arith.xori %x3, %m4 : vector<64xi8>
        %o5 = arith.addi %at, %c360 : index
        %m5, %e5 = aievec.load_bfp16 %b[%o5] : memref<4096xi8> -> vector<64xi8>, vector<8xi8>
        %x5 = arith.xori %x4, %m5 : vector<64xi8>
        %o6 = arith.addi %at, %c432 : index
        %m6, %e6 = aievec.load_bfp16 %b[%o6] : memref<4096xi8> -> vector<64xi8>, vector<8xi8>
        %x6 = arith.xori %x5, %m6 : vector<64xi8>
        %o7 = arith.addi %at, %c504 : index
        %m7, %e7 = aievec.load_bfp16 %b[%o7] : memref<4096xi8> -> vector<64xi8>, vector<8xi8>
        %x7 = arith.xori %x6, %m7 : vector<64xi8>
        vector.store %x7, %out[%c0] : memref<64xi8>, vector<64xi8>
      }
    }
    aie.end
  }
}

// -----

// With 16 blocks in an iteration, two pops fill.
// CHECK-LABEL: aie.device(npu2) @stream16
// CHECK: aievec.fifo_start
// CHECK: scf.for {{.*}} iter_args
// CHECK: aievec.fifo_ld_pop_bfp16 %{{[^ ]+}}, %{{[^ ]+}}, %{{[^ ]+}} :
// CHECK-COUNT-7: aievec.fifo_ld_pop_bfp16 {{.*}} no_fill
// CHECK: aievec.fifo_ld_pop_bfp16 %{{[^ ]+}}, %{{[^ ]+}}, %{{[^ ]+}} :
// CHECK-COUNT-7: aievec.fifo_ld_pop_bfp16 {{.*}} no_fill
// CHECK-NOT: aievec.fifo_ld_pop_bfp16
// CHECK-NOT: aievec.load_bfp16
aie.device(npu2) @stream16 {
  %t = aie.tile(0, 2)
  %b = aie.buffer(%t) {sym_name = "b"} : memref<2304xi8>
  aie.core(%t) {
    %out = memref.alloca() : memref<64xi8>
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c72 = arith.constant 72 : index
    %c144 = arith.constant 144 : index
    %c216 = arith.constant 216 : index
    %c288 = arith.constant 288 : index
    %c360 = arith.constant 360 : index
    %c432 = arith.constant 432 : index
    %c504 = arith.constant 504 : index
    %c576 = arith.constant 576 : index
    %c648 = arith.constant 648 : index
    %c720 = arith.constant 720 : index
    %c792 = arith.constant 792 : index
    %c864 = arith.constant 864 : index
    %c936 = arith.constant 936 : index
    %c1008 = arith.constant 1008 : index
    %c1080 = arith.constant 1080 : index
    %c1152 = arith.constant 1152 : index
    scf.for %k = %c0 to %c2 step %c1 {
      %from = arith.muli %k, %c1152 : index
      %o0 = arith.addi %from, %c0 : index
      %m0, %e0 = aievec.load_bfp16 %b[%o0] : memref<2304xi8> -> vector<64xi8>, vector<8xi8>
      %o1 = arith.addi %from, %c72 : index
      %m1, %e1 = aievec.load_bfp16 %b[%o1] : memref<2304xi8> -> vector<64xi8>, vector<8xi8>
      %x1 = arith.xori %m0, %m1 : vector<64xi8>
      %o2 = arith.addi %from, %c144 : index
      %m2, %e2 = aievec.load_bfp16 %b[%o2] : memref<2304xi8> -> vector<64xi8>, vector<8xi8>
      %x2 = arith.xori %x1, %m2 : vector<64xi8>
      %o3 = arith.addi %from, %c216 : index
      %m3, %e3 = aievec.load_bfp16 %b[%o3] : memref<2304xi8> -> vector<64xi8>, vector<8xi8>
      %x3 = arith.xori %x2, %m3 : vector<64xi8>
      %o4 = arith.addi %from, %c288 : index
      %m4, %e4 = aievec.load_bfp16 %b[%o4] : memref<2304xi8> -> vector<64xi8>, vector<8xi8>
      %x4 = arith.xori %x3, %m4 : vector<64xi8>
      %o5 = arith.addi %from, %c360 : index
      %m5, %e5 = aievec.load_bfp16 %b[%o5] : memref<2304xi8> -> vector<64xi8>, vector<8xi8>
      %x5 = arith.xori %x4, %m5 : vector<64xi8>
      %o6 = arith.addi %from, %c432 : index
      %m6, %e6 = aievec.load_bfp16 %b[%o6] : memref<2304xi8> -> vector<64xi8>, vector<8xi8>
      %x6 = arith.xori %x5, %m6 : vector<64xi8>
      %o7 = arith.addi %from, %c504 : index
      %m7, %e7 = aievec.load_bfp16 %b[%o7] : memref<2304xi8> -> vector<64xi8>, vector<8xi8>
      %x7 = arith.xori %x6, %m7 : vector<64xi8>
      %o8 = arith.addi %from, %c576 : index
      %m8, %e8 = aievec.load_bfp16 %b[%o8] : memref<2304xi8> -> vector<64xi8>, vector<8xi8>
      %x8 = arith.xori %x7, %m8 : vector<64xi8>
      %o9 = arith.addi %from, %c648 : index
      %m9, %e9 = aievec.load_bfp16 %b[%o9] : memref<2304xi8> -> vector<64xi8>, vector<8xi8>
      %x9 = arith.xori %x8, %m9 : vector<64xi8>
      %o10 = arith.addi %from, %c720 : index
      %m10, %e10 = aievec.load_bfp16 %b[%o10] : memref<2304xi8> -> vector<64xi8>, vector<8xi8>
      %x10 = arith.xori %x9, %m10 : vector<64xi8>
      %o11 = arith.addi %from, %c792 : index
      %m11, %e11 = aievec.load_bfp16 %b[%o11] : memref<2304xi8> -> vector<64xi8>, vector<8xi8>
      %x11 = arith.xori %x10, %m11 : vector<64xi8>
      %o12 = arith.addi %from, %c864 : index
      %m12, %e12 = aievec.load_bfp16 %b[%o12] : memref<2304xi8> -> vector<64xi8>, vector<8xi8>
      %x12 = arith.xori %x11, %m12 : vector<64xi8>
      %o13 = arith.addi %from, %c936 : index
      %m13, %e13 = aievec.load_bfp16 %b[%o13] : memref<2304xi8> -> vector<64xi8>, vector<8xi8>
      %x13 = arith.xori %x12, %m13 : vector<64xi8>
      %o14 = arith.addi %from, %c1008 : index
      %m14, %e14 = aievec.load_bfp16 %b[%o14] : memref<2304xi8> -> vector<64xi8>, vector<8xi8>
      %x14 = arith.xori %x13, %m14 : vector<64xi8>
      %o15 = arith.addi %from, %c1080 : index
      %m15, %e15 = aievec.load_bfp16 %b[%o15] : memref<2304xi8> -> vector<64xi8>, vector<8xi8>
      %x15 = arith.xori %x14, %m15 : vector<64xi8>
      vector.store %x15, %out[%c0] : memref<64xi8>, vector<64xi8>
    }
    aie.end
  }
}

// -----

// The buffer is not placed at a multiple of 64 bytes.
// CHECK-LABEL: aie.device(npu2) @stream8_address
// CHECK: aievec.fifo_start
// CHECK: scf.for {{.*}} iter_args
// CHECK-COUNT-8: aievec.fifo_ld_pop_bfp16 %{{[^ ]+}}, %{{[^ ]+}}, %{{[^ ]+}} :
// CHECK-NOT: no_fill
// CHECK-NOT: aievec.load_bfp16
aie.device(npu2) @stream8_address {
  %t = aie.tile(0, 2)
  %b = aie.buffer(%t) {address = 1056 : i32, sym_name = "b"} : memref<2304xi8>
  aie.core(%t) {
    %out = memref.alloca() : memref<64xi8>
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c64 = arith.constant 64 : index
    %c72 = arith.constant 72 : index
    %c144 = arith.constant 144 : index
    %c216 = arith.constant 216 : index
    %c288 = arith.constant 288 : index
    %c360 = arith.constant 360 : index
    %c432 = arith.constant 432 : index
    %c504 = arith.constant 504 : index
    %c576 = arith.constant 576 : index
    scf.for %k = %c0 to %c4 step %c1 {
      %from = arith.muli %k, %c576 : index
      %o0 = arith.addi %from, %c0 : index
      %m0, %e0 = aievec.load_bfp16 %b[%o0] : memref<2304xi8> -> vector<64xi8>, vector<8xi8>
      %o1 = arith.addi %from, %c72 : index
      %m1, %e1 = aievec.load_bfp16 %b[%o1] : memref<2304xi8> -> vector<64xi8>, vector<8xi8>
      %x1 = arith.xori %m0, %m1 : vector<64xi8>
      %o2 = arith.addi %from, %c144 : index
      %m2, %e2 = aievec.load_bfp16 %b[%o2] : memref<2304xi8> -> vector<64xi8>, vector<8xi8>
      %x2 = arith.xori %x1, %m2 : vector<64xi8>
      %o3 = arith.addi %from, %c216 : index
      %m3, %e3 = aievec.load_bfp16 %b[%o3] : memref<2304xi8> -> vector<64xi8>, vector<8xi8>
      %x3 = arith.xori %x2, %m3 : vector<64xi8>
      %o4 = arith.addi %from, %c288 : index
      %m4, %e4 = aievec.load_bfp16 %b[%o4] : memref<2304xi8> -> vector<64xi8>, vector<8xi8>
      %x4 = arith.xori %x3, %m4 : vector<64xi8>
      %o5 = arith.addi %from, %c360 : index
      %m5, %e5 = aievec.load_bfp16 %b[%o5] : memref<2304xi8> -> vector<64xi8>, vector<8xi8>
      %x5 = arith.xori %x4, %m5 : vector<64xi8>
      %o6 = arith.addi %from, %c432 : index
      %m6, %e6 = aievec.load_bfp16 %b[%o6] : memref<2304xi8> -> vector<64xi8>, vector<8xi8>
      %x6 = arith.xori %x5, %m6 : vector<64xi8>
      %o7 = arith.addi %from, %c504 : index
      %m7, %e7 = aievec.load_bfp16 %b[%o7] : memref<2304xi8> -> vector<64xi8>, vector<8xi8>
      %x7 = arith.xori %x6, %m7 : vector<64xi8>
      vector.store %x7, %out[%c0] : memref<64xi8>, vector<64xi8>
    }
    aie.end
  }
}

// -----

// A resident buffer can still be given the address of its twin.
// CHECK-LABEL: aie.device(npu2) @stream8_resident
// CHECK: aievec.fifo_start
// CHECK: scf.for {{.*}} iter_args
// CHECK-COUNT-8: aievec.fifo_ld_pop_bfp16 %{{[^ ]+}}, %{{[^ ]+}}, %{{[^ ]+}} :
// CHECK-NOT: no_fill
// CHECK-NOT: aievec.load_bfp16
memref.global "public" @w : memref<2304xi8>
aie.device(npu2) @stream8_resident {
  %t = aie.tile(0, 2)
  %b = aie.buffer(%t) {resident = @w, sym_name = "b"} : memref<2304xi8>
  aie.core(%t) {
    %out = memref.alloca() : memref<64xi8>
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c64 = arith.constant 64 : index
    %c72 = arith.constant 72 : index
    %c144 = arith.constant 144 : index
    %c216 = arith.constant 216 : index
    %c288 = arith.constant 288 : index
    %c360 = arith.constant 360 : index
    %c432 = arith.constant 432 : index
    %c504 = arith.constant 504 : index
    %c576 = arith.constant 576 : index
    scf.for %k = %c0 to %c4 step %c1 {
      %from = arith.muli %k, %c576 : index
      %o0 = arith.addi %from, %c0 : index
      %m0, %e0 = aievec.load_bfp16 %b[%o0] : memref<2304xi8> -> vector<64xi8>, vector<8xi8>
      %o1 = arith.addi %from, %c72 : index
      %m1, %e1 = aievec.load_bfp16 %b[%o1] : memref<2304xi8> -> vector<64xi8>, vector<8xi8>
      %x1 = arith.xori %m0, %m1 : vector<64xi8>
      %o2 = arith.addi %from, %c144 : index
      %m2, %e2 = aievec.load_bfp16 %b[%o2] : memref<2304xi8> -> vector<64xi8>, vector<8xi8>
      %x2 = arith.xori %x1, %m2 : vector<64xi8>
      %o3 = arith.addi %from, %c216 : index
      %m3, %e3 = aievec.load_bfp16 %b[%o3] : memref<2304xi8> -> vector<64xi8>, vector<8xi8>
      %x3 = arith.xori %x2, %m3 : vector<64xi8>
      %o4 = arith.addi %from, %c288 : index
      %m4, %e4 = aievec.load_bfp16 %b[%o4] : memref<2304xi8> -> vector<64xi8>, vector<8xi8>
      %x4 = arith.xori %x3, %m4 : vector<64xi8>
      %o5 = arith.addi %from, %c360 : index
      %m5, %e5 = aievec.load_bfp16 %b[%o5] : memref<2304xi8> -> vector<64xi8>, vector<8xi8>
      %x5 = arith.xori %x4, %m5 : vector<64xi8>
      %o6 = arith.addi %from, %c432 : index
      %m6, %e6 = aievec.load_bfp16 %b[%o6] : memref<2304xi8> -> vector<64xi8>, vector<8xi8>
      %x6 = arith.xori %x5, %m6 : vector<64xi8>
      %o7 = arith.addi %from, %c504 : index
      %m7, %e7 = aievec.load_bfp16 %b[%o7] : memref<2304xi8> -> vector<64xi8>, vector<8xi8>
      %x7 = arith.xori %x6, %m7 : vector<64xi8>
      vector.store %x7, %out[%c0] : memref<64xi8>, vector<64xi8>
    }
    aie.end
  }
}

// -----

// A view that starts at byte 16 of its buffer.
// CHECK-LABEL: aie.device(npu2) @stream8_view16
// CHECK: aievec.fifo_start
// CHECK: scf.for {{.*}} iter_args
// CHECK-COUNT-8: aievec.fifo_ld_pop_bfp16 %{{[^ ]+}}, %{{[^ ]+}}, %{{[^ ]+}} :
// CHECK-NOT: no_fill
// CHECK-NOT: aievec.load_bfp16
aie.device(npu2) @stream8_view16 {
  %t = aie.tile(0, 2)
  %b = aie.buffer(%t) {sym_name = "b"} : memref<2560xi8>
  aie.core(%t) {
    %out = memref.alloca() : memref<64xi8>
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c64 = arith.constant 64 : index
    %c72 = arith.constant 72 : index
    %c144 = arith.constant 144 : index
    %c216 = arith.constant 216 : index
    %c288 = arith.constant 288 : index
    %c360 = arith.constant 360 : index
    %c432 = arith.constant 432 : index
    %c504 = arith.constant 504 : index
    %c576 = arith.constant 576 : index
    %v = memref.subview %b[16] [2304] [1] : memref<2560xi8> to memref<2304xi8, strided<[1], offset: 16>>
    scf.for %k = %c0 to %c4 step %c1 {
      %from = arith.muli %k, %c576 : index
      %o0 = arith.addi %from, %c0 : index
      %m0, %e0 = aievec.load_bfp16 %v[%o0] : memref<2304xi8, strided<[1], offset: 16>> -> vector<64xi8>, vector<8xi8>
      %o1 = arith.addi %from, %c72 : index
      %m1, %e1 = aievec.load_bfp16 %v[%o1] : memref<2304xi8, strided<[1], offset: 16>> -> vector<64xi8>, vector<8xi8>
      %x1 = arith.xori %m0, %m1 : vector<64xi8>
      %o2 = arith.addi %from, %c144 : index
      %m2, %e2 = aievec.load_bfp16 %v[%o2] : memref<2304xi8, strided<[1], offset: 16>> -> vector<64xi8>, vector<8xi8>
      %x2 = arith.xori %x1, %m2 : vector<64xi8>
      %o3 = arith.addi %from, %c216 : index
      %m3, %e3 = aievec.load_bfp16 %v[%o3] : memref<2304xi8, strided<[1], offset: 16>> -> vector<64xi8>, vector<8xi8>
      %x3 = arith.xori %x2, %m3 : vector<64xi8>
      %o4 = arith.addi %from, %c288 : index
      %m4, %e4 = aievec.load_bfp16 %v[%o4] : memref<2304xi8, strided<[1], offset: 16>> -> vector<64xi8>, vector<8xi8>
      %x4 = arith.xori %x3, %m4 : vector<64xi8>
      %o5 = arith.addi %from, %c360 : index
      %m5, %e5 = aievec.load_bfp16 %v[%o5] : memref<2304xi8, strided<[1], offset: 16>> -> vector<64xi8>, vector<8xi8>
      %x5 = arith.xori %x4, %m5 : vector<64xi8>
      %o6 = arith.addi %from, %c432 : index
      %m6, %e6 = aievec.load_bfp16 %v[%o6] : memref<2304xi8, strided<[1], offset: 16>> -> vector<64xi8>, vector<8xi8>
      %x6 = arith.xori %x5, %m6 : vector<64xi8>
      %o7 = arith.addi %from, %c504 : index
      %m7, %e7 = aievec.load_bfp16 %v[%o7] : memref<2304xi8, strided<[1], offset: 16>> -> vector<64xi8>, vector<8xi8>
      %x7 = arith.xori %x6, %m7 : vector<64xi8>
      vector.store %x7, %out[%c0] : memref<64xi8>, vector<64xi8>
    }
    aie.end
  }
}

// -----

// A view that starts at byte 64 of its buffer.
// CHECK-LABEL: aie.device(npu2) @stream8_view64
// CHECK: aievec.fifo_ld_pop_bfp16 %{{.*}}, %{{.*}}, %{{.*}} :
// CHECK-COUNT-7: aievec.fifo_ld_pop_bfp16 {{.*}} no_fill
// CHECK-NOT: aievec.load_bfp16
aie.device(npu2) @stream8_view64 {
  %t = aie.tile(0, 2)
  %b = aie.buffer(%t) {sym_name = "b"} : memref<2560xi8>
  aie.core(%t) {
    %out = memref.alloca() : memref<64xi8>
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c64 = arith.constant 64 : index
    %c72 = arith.constant 72 : index
    %c144 = arith.constant 144 : index
    %c216 = arith.constant 216 : index
    %c288 = arith.constant 288 : index
    %c360 = arith.constant 360 : index
    %c432 = arith.constant 432 : index
    %c504 = arith.constant 504 : index
    %c576 = arith.constant 576 : index
    %v = memref.subview %b[64] [2304] [1] : memref<2560xi8> to memref<2304xi8, strided<[1], offset: 64>>
    scf.for %k = %c0 to %c4 step %c1 {
      %from = arith.muli %k, %c576 : index
      %o0 = arith.addi %from, %c0 : index
      %m0, %e0 = aievec.load_bfp16 %v[%o0] : memref<2304xi8, strided<[1], offset: 64>> -> vector<64xi8>, vector<8xi8>
      %o1 = arith.addi %from, %c72 : index
      %m1, %e1 = aievec.load_bfp16 %v[%o1] : memref<2304xi8, strided<[1], offset: 64>> -> vector<64xi8>, vector<8xi8>
      %x1 = arith.xori %m0, %m1 : vector<64xi8>
      %o2 = arith.addi %from, %c144 : index
      %m2, %e2 = aievec.load_bfp16 %v[%o2] : memref<2304xi8, strided<[1], offset: 64>> -> vector<64xi8>, vector<8xi8>
      %x2 = arith.xori %x1, %m2 : vector<64xi8>
      %o3 = arith.addi %from, %c216 : index
      %m3, %e3 = aievec.load_bfp16 %v[%o3] : memref<2304xi8, strided<[1], offset: 64>> -> vector<64xi8>, vector<8xi8>
      %x3 = arith.xori %x2, %m3 : vector<64xi8>
      %o4 = arith.addi %from, %c288 : index
      %m4, %e4 = aievec.load_bfp16 %v[%o4] : memref<2304xi8, strided<[1], offset: 64>> -> vector<64xi8>, vector<8xi8>
      %x4 = arith.xori %x3, %m4 : vector<64xi8>
      %o5 = arith.addi %from, %c360 : index
      %m5, %e5 = aievec.load_bfp16 %v[%o5] : memref<2304xi8, strided<[1], offset: 64>> -> vector<64xi8>, vector<8xi8>
      %x5 = arith.xori %x4, %m5 : vector<64xi8>
      %o6 = arith.addi %from, %c432 : index
      %m6, %e6 = aievec.load_bfp16 %v[%o6] : memref<2304xi8, strided<[1], offset: 64>> -> vector<64xi8>, vector<8xi8>
      %x6 = arith.xori %x5, %m6 : vector<64xi8>
      %o7 = arith.addi %from, %c504 : index
      %m7, %e7 = aievec.load_bfp16 %v[%o7] : memref<2304xi8, strided<[1], offset: 64>> -> vector<64xi8>, vector<8xi8>
      %x7 = arith.xori %x6, %m7 : vector<64xi8>
      vector.store %x7, %out[%c0] : memref<64xi8>, vector<64xi8>
    }
    aie.end
  }
}

// -----

// A view whose offset is an operand, here byte 16.
// CHECK-LABEL: aie.device(npu2) @stream8_view_operand16
// CHECK: aievec.fifo_start
// CHECK: scf.for {{.*}} iter_args
// CHECK-COUNT-8: aievec.fifo_ld_pop_bfp16 %{{[^ ]+}}, %{{[^ ]+}}, %{{[^ ]+}} :
// CHECK-NOT: no_fill
// CHECK-NOT: aievec.load_bfp16
aie.device(npu2) @stream8_view_operand16 {
  %t = aie.tile(0, 2)
  %b = aie.buffer(%t) {sym_name = "b"} : memref<4096xi8>
  aie.core(%t) {
    %out = memref.alloca() : memref<64xi8>
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c64 = arith.constant 64 : index
    %c72 = arith.constant 72 : index
    %c144 = arith.constant 144 : index
    %c216 = arith.constant 216 : index
    %c288 = arith.constant 288 : index
    %c360 = arith.constant 360 : index
    %c432 = arith.constant 432 : index
    %c504 = arith.constant 504 : index
    %c576 = arith.constant 576 : index
    %c16 = arith.constant 16 : index
    %v = memref.reinterpret_cast %b to offset: [%c16], sizes: [2304], strides: [1] : memref<4096xi8> to memref<2304xi8, strided<[1], offset: ?>>
    scf.for %k = %c0 to %c4 step %c1 {
      %from = arith.muli %k, %c576 : index
      %o0 = arith.addi %from, %c0 : index
      %m0, %e0 = aievec.load_bfp16 %v[%o0] : memref<2304xi8, strided<[1], offset: ?>> -> vector<64xi8>, vector<8xi8>
      %o1 = arith.addi %from, %c72 : index
      %m1, %e1 = aievec.load_bfp16 %v[%o1] : memref<2304xi8, strided<[1], offset: ?>> -> vector<64xi8>, vector<8xi8>
      %x1 = arith.xori %m0, %m1 : vector<64xi8>
      %o2 = arith.addi %from, %c144 : index
      %m2, %e2 = aievec.load_bfp16 %v[%o2] : memref<2304xi8, strided<[1], offset: ?>> -> vector<64xi8>, vector<8xi8>
      %x2 = arith.xori %x1, %m2 : vector<64xi8>
      %o3 = arith.addi %from, %c216 : index
      %m3, %e3 = aievec.load_bfp16 %v[%o3] : memref<2304xi8, strided<[1], offset: ?>> -> vector<64xi8>, vector<8xi8>
      %x3 = arith.xori %x2, %m3 : vector<64xi8>
      %o4 = arith.addi %from, %c288 : index
      %m4, %e4 = aievec.load_bfp16 %v[%o4] : memref<2304xi8, strided<[1], offset: ?>> -> vector<64xi8>, vector<8xi8>
      %x4 = arith.xori %x3, %m4 : vector<64xi8>
      %o5 = arith.addi %from, %c360 : index
      %m5, %e5 = aievec.load_bfp16 %v[%o5] : memref<2304xi8, strided<[1], offset: ?>> -> vector<64xi8>, vector<8xi8>
      %x5 = arith.xori %x4, %m5 : vector<64xi8>
      %o6 = arith.addi %from, %c432 : index
      %m6, %e6 = aievec.load_bfp16 %v[%o6] : memref<2304xi8, strided<[1], offset: ?>> -> vector<64xi8>, vector<8xi8>
      %x6 = arith.xori %x5, %m6 : vector<64xi8>
      %o7 = arith.addi %from, %c504 : index
      %m7, %e7 = aievec.load_bfp16 %v[%o7] : memref<2304xi8, strided<[1], offset: ?>> -> vector<64xi8>, vector<8xi8>
      %x7 = arith.xori %x6, %m7 : vector<64xi8>
      vector.store %x7, %out[%c0] : memref<64xi8>, vector<64xi8>
    }
    aie.end
  }
}

// -----

// The offset is the low half of the product of two odd numbers, whose known
// divisors multiply to more than the pattern keeps.
// CHECK-LABEL: aie.device(npu2) @stream8_view_odd
// CHECK: aievec.fifo_start
// CHECK: scf.for {{.*}} iter_args
// CHECK-COUNT-8: aievec.fifo_ld_pop_bfp16 %{{[^ ]+}}, %{{[^ ]+}}, %{{[^ ]+}} :
// CHECK-NOT: no_fill
// CHECK-NOT: aievec.load_bfp16
aie.device(npu2) @stream8_view_odd {
  %t = aie.tile(0, 2)
  %b = aie.buffer(%t) {sym_name = "b"} : memref<4096xi8>
  aie.core(%t) {
    %out = memref.alloca() : memref<64xi8>
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c64 = arith.constant 64 : index
    %c72 = arith.constant 72 : index
    %c144 = arith.constant 144 : index
    %c216 = arith.constant 216 : index
    %c288 = arith.constant 288 : index
    %c360 = arith.constant 360 : index
    %c432 = arith.constant 432 : index
    %c504 = arith.constant 504 : index
    %c576 = arith.constant 576 : index
    %lb = arith.constant 32769 : index
    %ub = arith.constant 98307 : index
    scf.for %z = %lb to %ub step %lb {
      %p = arith.muli %z, %z : index
      %p16 = arith.index_cast %p : index to i16
      %at = arith.index_castui %p16 : i16 to index
      %v = memref.reinterpret_cast %b to offset: [%at], sizes: [2304], strides: [1] : memref<4096xi8> to memref<2304xi8, strided<[1], offset: ?>>
      scf.for %k = %c0 to %c4 step %c1 {
        %from = arith.muli %k, %c576 : index
        %o0 = arith.addi %from, %c0 : index
        %m0, %e0 = aievec.load_bfp16 %v[%o0] : memref<2304xi8, strided<[1], offset: ?>> -> vector<64xi8>, vector<8xi8>
        %o1 = arith.addi %from, %c72 : index
        %m1, %e1 = aievec.load_bfp16 %v[%o1] : memref<2304xi8, strided<[1], offset: ?>> -> vector<64xi8>, vector<8xi8>
        %x1 = arith.xori %m0, %m1 : vector<64xi8>
        %o2 = arith.addi %from, %c144 : index
        %m2, %e2 = aievec.load_bfp16 %v[%o2] : memref<2304xi8, strided<[1], offset: ?>> -> vector<64xi8>, vector<8xi8>
        %x2 = arith.xori %x1, %m2 : vector<64xi8>
        %o3 = arith.addi %from, %c216 : index
        %m3, %e3 = aievec.load_bfp16 %v[%o3] : memref<2304xi8, strided<[1], offset: ?>> -> vector<64xi8>, vector<8xi8>
        %x3 = arith.xori %x2, %m3 : vector<64xi8>
        %o4 = arith.addi %from, %c288 : index
        %m4, %e4 = aievec.load_bfp16 %v[%o4] : memref<2304xi8, strided<[1], offset: ?>> -> vector<64xi8>, vector<8xi8>
        %x4 = arith.xori %x3, %m4 : vector<64xi8>
        %o5 = arith.addi %from, %c360 : index
        %m5, %e5 = aievec.load_bfp16 %v[%o5] : memref<2304xi8, strided<[1], offset: ?>> -> vector<64xi8>, vector<8xi8>
        %x5 = arith.xori %x4, %m5 : vector<64xi8>
        %o6 = arith.addi %from, %c432 : index
        %m6, %e6 = aievec.load_bfp16 %v[%o6] : memref<2304xi8, strided<[1], offset: ?>> -> vector<64xi8>, vector<8xi8>
        %x6 = arith.xori %x5, %m6 : vector<64xi8>
        %o7 = arith.addi %from, %c504 : index
        %m7, %e7 = aievec.load_bfp16 %v[%o7] : memref<2304xi8, strided<[1], offset: ?>> -> vector<64xi8>, vector<8xi8>
        %x7 = arith.xori %x6, %m7 : vector<64xi8>
        vector.store %x7, %out[%c0] : memref<64xi8>, vector<64xi8>
      }
    }
    aie.end
  }
}

// -----

// The start is computed in i8, where 4 * 120 * 4 is -128, and that divided by
// 15 is 8. Without the wrap it would be 128, a multiple of 64.
// CHECK-LABEL: aie.device(npu2) @stream8_start_wraps_i8
// CHECK: aievec.fifo_start
// CHECK: scf.for {{.*}} iter_args
// CHECK-COUNT-8: aievec.fifo_ld_pop_bfp16 %{{[^ ]+}}, %{{[^ ]+}}, %{{[^ ]+}} :
// CHECK-NOT: no_fill
// CHECK-NOT: aievec.load_bfp16
aie.device(npu2) @stream8_start_wraps_i8 {
  %t = aie.tile(0, 2)
  %b = aie.buffer(%t) {sym_name = "b"} : memref<4096xi8>
  aie.core(%t) {
    %out = memref.alloca() : memref<64xi8>
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c5 = arith.constant 5 : index
    %c72 = arith.constant 72 : index
    %c144 = arith.constant 144 : index
    %c216 = arith.constant 216 : index
    %c288 = arith.constant 288 : index
    %c360 = arith.constant 360 : index
    %c432 = arith.constant 432 : index
    %c504 = arith.constant 504 : index
    %c576 = arith.constant 576 : index
    scf.for %z = %c0 to %c5 step %c4 {
      %z8 = arith.index_cast %z : index to i8
      %c120_i8 = arith.constant 120 : i8
      %c4_i8 = arith.constant 4 : i8
      %c15_i8 = arith.constant 15 : i8
      %p = arith.muli %z8, %c120_i8 : i8
      %q = arith.muli %p, %c4_i8 : i8
      %d = arith.divui %q, %c15_i8 : i8
      %start = arith.index_castui %d : i8 to index
      scf.for %k = %c0 to %c4 step %c1 {
        %tile = arith.muli %k, %c576 : index
        %from = arith.addi %tile, %start : index
        %o0 = arith.addi %from, %c0 : index
        %m0, %e0 = aievec.load_bfp16 %b[%o0] : memref<4096xi8> -> vector<64xi8>, vector<8xi8>
        %o1 = arith.addi %from, %c72 : index
        %m1, %e1 = aievec.load_bfp16 %b[%o1] : memref<4096xi8> -> vector<64xi8>, vector<8xi8>
        %x1 = arith.xori %m0, %m1 : vector<64xi8>
        %o2 = arith.addi %from, %c144 : index
        %m2, %e2 = aievec.load_bfp16 %b[%o2] : memref<4096xi8> -> vector<64xi8>, vector<8xi8>
        %x2 = arith.xori %x1, %m2 : vector<64xi8>
        %o3 = arith.addi %from, %c216 : index
        %m3, %e3 = aievec.load_bfp16 %b[%o3] : memref<4096xi8> -> vector<64xi8>, vector<8xi8>
        %x3 = arith.xori %x2, %m3 : vector<64xi8>
        %o4 = arith.addi %from, %c288 : index
        %m4, %e4 = aievec.load_bfp16 %b[%o4] : memref<4096xi8> -> vector<64xi8>, vector<8xi8>
        %x4 = arith.xori %x3, %m4 : vector<64xi8>
        %o5 = arith.addi %from, %c360 : index
        %m5, %e5 = aievec.load_bfp16 %b[%o5] : memref<4096xi8> -> vector<64xi8>, vector<8xi8>
        %x5 = arith.xori %x4, %m5 : vector<64xi8>
        %o6 = arith.addi %from, %c432 : index
        %m6, %e6 = aievec.load_bfp16 %b[%o6] : memref<4096xi8> -> vector<64xi8>, vector<8xi8>
        %x6 = arith.xori %x5, %m6 : vector<64xi8>
        %o7 = arith.addi %from, %c504 : index
        %m7, %e7 = aievec.load_bfp16 %b[%o7] : memref<4096xi8> -> vector<64xi8>, vector<8xi8>
        %x7 = arith.xori %x6, %m7 : vector<64xi8>
        vector.store %x7, %out[%c0] : memref<64xi8>, vector<64xi8>
      }
    }
    aie.end
  }
}

// -----

// The start is an i4 of -8 read as unsigned, which is 8, plus 72: byte 80. With
// the sign kept it would be byte 64.
// CHECK-LABEL: aie.device(npu2) @stream8_start_extends_i4
// CHECK: aievec.fifo_start
// CHECK: scf.for {{.*}} iter_args
// CHECK-COUNT-8: aievec.fifo_ld_pop_bfp16 %{{[^ ]+}}, %{{[^ ]+}}, %{{[^ ]+}} :
// CHECK-NOT: no_fill
// CHECK-NOT: aievec.load_bfp16
aie.device(npu2) @stream8_start_extends_i4 {
  %t = aie.tile(0, 2)
  %b = aie.buffer(%t) {sym_name = "b"} : memref<4096xi8>
  aie.core(%t) {
    %out = memref.alloca() : memref<64xi8>
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c64 = arith.constant 64 : index
    %c65 = arith.constant 65 : index
    %c72 = arith.constant 72 : index
    %c144 = arith.constant 144 : index
    %c216 = arith.constant 216 : index
    %c288 = arith.constant 288 : index
    %c360 = arith.constant 360 : index
    %c432 = arith.constant 432 : index
    %c504 = arith.constant 504 : index
    %c576 = arith.constant 576 : index
    scf.for %z = %c0 to %c65 step %c64 {
      %z4 = arith.index_cast %z : index to i4
      %cm8_i4 = arith.constant -8 : i4
      %n = arith.addi %z4, %cm8_i4 : i4
      %u = arith.index_castui %n : i4 to index
      %start = arith.addi %u, %c72 : index
      scf.for %k = %c0 to %c4 step %c1 {
        %tile = arith.muli %k, %c576 : index
        %from = arith.addi %tile, %start : index
        %o0 = arith.addi %from, %c0 : index
        %m0, %e0 = aievec.load_bfp16 %b[%o0] : memref<4096xi8> -> vector<64xi8>, vector<8xi8>
        %o1 = arith.addi %from, %c72 : index
        %m1, %e1 = aievec.load_bfp16 %b[%o1] : memref<4096xi8> -> vector<64xi8>, vector<8xi8>
        %x1 = arith.xori %m0, %m1 : vector<64xi8>
        %o2 = arith.addi %from, %c144 : index
        %m2, %e2 = aievec.load_bfp16 %b[%o2] : memref<4096xi8> -> vector<64xi8>, vector<8xi8>
        %x2 = arith.xori %x1, %m2 : vector<64xi8>
        %o3 = arith.addi %from, %c216 : index
        %m3, %e3 = aievec.load_bfp16 %b[%o3] : memref<4096xi8> -> vector<64xi8>, vector<8xi8>
        %x3 = arith.xori %x2, %m3 : vector<64xi8>
        %o4 = arith.addi %from, %c288 : index
        %m4, %e4 = aievec.load_bfp16 %b[%o4] : memref<4096xi8> -> vector<64xi8>, vector<8xi8>
        %x4 = arith.xori %x3, %m4 : vector<64xi8>
        %o5 = arith.addi %from, %c360 : index
        %m5, %e5 = aievec.load_bfp16 %b[%o5] : memref<4096xi8> -> vector<64xi8>, vector<8xi8>
        %x5 = arith.xori %x4, %m5 : vector<64xi8>
        %o6 = arith.addi %from, %c432 : index
        %m6, %e6 = aievec.load_bfp16 %b[%o6] : memref<4096xi8> -> vector<64xi8>, vector<8xi8>
        %x6 = arith.xori %x5, %m6 : vector<64xi8>
        %o7 = arith.addi %from, %c504 : index
        %m7, %e7 = aievec.load_bfp16 %b[%o7] : memref<4096xi8> -> vector<64xi8>, vector<8xi8>
        %x7 = arith.xori %x6, %m7 : vector<64xi8>
        vector.store %x7, %out[%c0] : memref<64xi8>, vector<64xi8>
      }
    }
    aie.end
  }
}

// -----

// The offsets are computed in i8 and wrap from the fourth block on, so the
// blocks are not consecutive and stay single loads.
// CHECK-LABEL: aie.device(npu2) @offsets_wrap_i8
// CHECK-NOT: aievec.fifo_start
// CHECK-COUNT-8: aievec.load_bfp16
// CHECK-NOT: aievec.fifo_ld_pop_bfp16
aie.device(npu2) @offsets_wrap_i8 {
  %t = aie.tile(0, 2)
  %b = aie.buffer(%t) {sym_name = "b"} : memref<4096xi8>
  aie.core(%t) {
    %out = memref.alloca() : memref<64xi8>
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c72_i8 = arith.constant 72 : i8
    %c0_i8 = arith.constant 0 : i8
    %c1_i8 = arith.constant 1 : i8
    %c2_i8 = arith.constant 2 : i8
    %c3_i8 = arith.constant 3 : i8
    %c4_i8 = arith.constant 4 : i8
    %c5_i8 = arith.constant 5 : i8
    %c6_i8 = arith.constant 6 : i8
    %c7_i8 = arith.constant 7 : i8
    scf.for %k = %c0 to %c4 step %c1 {
      %first = arith.muli %k, %c8 : index
      %f8 = arith.index_cast %first : index to i8
      %i0 = arith.addi %f8, %c0_i8 : i8
      %p0 = arith.muli %i0, %c72_i8 : i8
      %o0 = arith.index_castui %p0 : i8 to index
      %m0, %e0 = aievec.load_bfp16 %b[%o0] : memref<4096xi8> -> vector<64xi8>, vector<8xi8>
      %i1 = arith.addi %f8, %c1_i8 : i8
      %p1 = arith.muli %i1, %c72_i8 : i8
      %o1 = arith.index_castui %p1 : i8 to index
      %m1, %e1 = aievec.load_bfp16 %b[%o1] : memref<4096xi8> -> vector<64xi8>, vector<8xi8>
      %x1 = arith.xori %m0, %m1 : vector<64xi8>
      %i2 = arith.addi %f8, %c2_i8 : i8
      %p2 = arith.muli %i2, %c72_i8 : i8
      %o2 = arith.index_castui %p2 : i8 to index
      %m2, %e2 = aievec.load_bfp16 %b[%o2] : memref<4096xi8> -> vector<64xi8>, vector<8xi8>
      %x2 = arith.xori %x1, %m2 : vector<64xi8>
      %i3 = arith.addi %f8, %c3_i8 : i8
      %p3 = arith.muli %i3, %c72_i8 : i8
      %o3 = arith.index_castui %p3 : i8 to index
      %m3, %e3 = aievec.load_bfp16 %b[%o3] : memref<4096xi8> -> vector<64xi8>, vector<8xi8>
      %x3 = arith.xori %x2, %m3 : vector<64xi8>
      %i4 = arith.addi %f8, %c4_i8 : i8
      %p4 = arith.muli %i4, %c72_i8 : i8
      %o4 = arith.index_castui %p4 : i8 to index
      %m4, %e4 = aievec.load_bfp16 %b[%o4] : memref<4096xi8> -> vector<64xi8>, vector<8xi8>
      %x4 = arith.xori %x3, %m4 : vector<64xi8>
      %i5 = arith.addi %f8, %c5_i8 : i8
      %p5 = arith.muli %i5, %c72_i8 : i8
      %o5 = arith.index_castui %p5 : i8 to index
      %m5, %e5 = aievec.load_bfp16 %b[%o5] : memref<4096xi8> -> vector<64xi8>, vector<8xi8>
      %x5 = arith.xori %x4, %m5 : vector<64xi8>
      %i6 = arith.addi %f8, %c6_i8 : i8
      %p6 = arith.muli %i6, %c72_i8 : i8
      %o6 = arith.index_castui %p6 : i8 to index
      %m6, %e6 = aievec.load_bfp16 %b[%o6] : memref<4096xi8> -> vector<64xi8>, vector<8xi8>
      %x6 = arith.xori %x5, %m6 : vector<64xi8>
      %i7 = arith.addi %f8, %c7_i8 : i8
      %p7 = arith.muli %i7, %c72_i8 : i8
      %o7 = arith.index_castui %p7 : i8 to index
      %m7, %e7 = aievec.load_bfp16 %b[%o7] : memref<4096xi8> -> vector<64xi8>, vector<8xi8>
      %x7 = arith.xori %x6, %m7 : vector<64xi8>
      vector.store %x7, %out[%c0] : memref<64xi8>, vector<64xi8>
    }
    aie.end
  }
}

// -----

// A view at byte 64 made from a view at byte 16: the offset of a
// reinterpret_cast is from the start of the buffer, so one fill is enough for
// eight blocks.
// CHECK-LABEL: aie.device(npu2) @stream8_view_of_view
// CHECK: aievec.fifo_start
// CHECK: scf.for {{.*}} iter_args
// CHECK: aievec.fifo_ld_pop_bfp16 %{{[^ ]+}}, %{{[^ ]+}}, %{{[^ ]+}} :
// CHECK-COUNT-7: aievec.fifo_ld_pop_bfp16 {{.*}} no_fill
// CHECK-NOT: aievec.load_bfp16
aie.device(npu2) @stream8_view_of_view {
  %t = aie.tile(0, 2)
  %b = aie.buffer(%t) {sym_name = "b"} : memref<4096xi8>
  aie.core(%t) {
    %out = memref.alloca() : memref<64xi8>
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c72 = arith.constant 72 : index
    %c144 = arith.constant 144 : index
    %c216 = arith.constant 216 : index
    %c288 = arith.constant 288 : index
    %c360 = arith.constant 360 : index
    %c432 = arith.constant 432 : index
    %c504 = arith.constant 504 : index
    %c576 = arith.constant 576 : index
    %u = memref.reinterpret_cast %b to offset: [16], sizes: [3000], strides: [1] : memref<4096xi8> to memref<3000xi8, strided<[1], offset: 16>>
    %v = memref.reinterpret_cast %u to offset: [64], sizes: [2304], strides: [1] : memref<3000xi8, strided<[1], offset: 16>> to memref<2304xi8, strided<[1], offset: 64>>
    scf.for %k = %c0 to %c4 step %c1 {
      %from = arith.muli %k, %c576 : index
      %o0 = arith.addi %from, %c0 : index
      %m0, %e0 = aievec.load_bfp16 %v[%o0] : memref<2304xi8, strided<[1], offset: 64>> -> vector<64xi8>, vector<8xi8>
      %o1 = arith.addi %from, %c72 : index
      %m1, %e1 = aievec.load_bfp16 %v[%o1] : memref<2304xi8, strided<[1], offset: 64>> -> vector<64xi8>, vector<8xi8>
      %x1 = arith.xori %m0, %m1 : vector<64xi8>
      %o2 = arith.addi %from, %c144 : index
      %m2, %e2 = aievec.load_bfp16 %v[%o2] : memref<2304xi8, strided<[1], offset: 64>> -> vector<64xi8>, vector<8xi8>
      %x2 = arith.xori %x1, %m2 : vector<64xi8>
      %o3 = arith.addi %from, %c216 : index
      %m3, %e3 = aievec.load_bfp16 %v[%o3] : memref<2304xi8, strided<[1], offset: 64>> -> vector<64xi8>, vector<8xi8>
      %x3 = arith.xori %x2, %m3 : vector<64xi8>
      %o4 = arith.addi %from, %c288 : index
      %m4, %e4 = aievec.load_bfp16 %v[%o4] : memref<2304xi8, strided<[1], offset: 64>> -> vector<64xi8>, vector<8xi8>
      %x4 = arith.xori %x3, %m4 : vector<64xi8>
      %o5 = arith.addi %from, %c360 : index
      %m5, %e5 = aievec.load_bfp16 %v[%o5] : memref<2304xi8, strided<[1], offset: 64>> -> vector<64xi8>, vector<8xi8>
      %x5 = arith.xori %x4, %m5 : vector<64xi8>
      %o6 = arith.addi %from, %c432 : index
      %m6, %e6 = aievec.load_bfp16 %v[%o6] : memref<2304xi8, strided<[1], offset: 64>> -> vector<64xi8>, vector<8xi8>
      %x6 = arith.xori %x5, %m6 : vector<64xi8>
      %o7 = arith.addi %from, %c504 : index
      %m7, %e7 = aievec.load_bfp16 %v[%o7] : memref<2304xi8, strided<[1], offset: 64>> -> vector<64xi8>, vector<8xi8>
      %x7 = arith.xori %x6, %m7 : vector<64xi8>
      vector.store %x7, %out[%c0] : memref<64xi8>, vector<64xi8>
    }
    aie.end
  }
}

// -----

// In a function, the start depends on what the calls pass: an aie.buffer and an
// offset that is a multiple of 64 bytes in each of them.
// CHECK-LABEL: aie.device(npu2) @stream8_calls
// CHECK: aievec.fifo_ld_pop_bfp16 %{{.*}}, %{{.*}}, %{{.*}} :
// CHECK-COUNT-7: aievec.fifo_ld_pop_bfp16 {{.*}} no_fill
// CHECK-NOT: aievec.load_bfp16
aie.device(npu2) @stream8_calls {
  func.func private @kernel(%b: memref<2560xi8>, %off: index) {
    %out = memref.alloca() : memref<64xi8>
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c64 = arith.constant 64 : index
    %c72 = arith.constant 72 : index
    %c144 = arith.constant 144 : index
    %c216 = arith.constant 216 : index
    %c288 = arith.constant 288 : index
    %c360 = arith.constant 360 : index
    %c432 = arith.constant 432 : index
    %c504 = arith.constant 504 : index
    %c576 = arith.constant 576 : index
    scf.for %k = %c0 to %c4 step %c1 {
      %from = arith.muli %k, %c576 : index
      %s0 = arith.addi %from, %c0 : index
      %o0 = arith.addi %s0, %off : index
      %m0, %e0 = aievec.load_bfp16 %b[%o0] : memref<2560xi8> -> vector<64xi8>, vector<8xi8>
      %s1 = arith.addi %from, %c72 : index
      %o1 = arith.addi %s1, %off : index
      %m1, %e1 = aievec.load_bfp16 %b[%o1] : memref<2560xi8> -> vector<64xi8>, vector<8xi8>
      %x1 = arith.xori %m0, %m1 : vector<64xi8>
      %s2 = arith.addi %from, %c144 : index
      %o2 = arith.addi %s2, %off : index
      %m2, %e2 = aievec.load_bfp16 %b[%o2] : memref<2560xi8> -> vector<64xi8>, vector<8xi8>
      %x2 = arith.xori %x1, %m2 : vector<64xi8>
      %s3 = arith.addi %from, %c216 : index
      %o3 = arith.addi %s3, %off : index
      %m3, %e3 = aievec.load_bfp16 %b[%o3] : memref<2560xi8> -> vector<64xi8>, vector<8xi8>
      %x3 = arith.xori %x2, %m3 : vector<64xi8>
      %s4 = arith.addi %from, %c288 : index
      %o4 = arith.addi %s4, %off : index
      %m4, %e4 = aievec.load_bfp16 %b[%o4] : memref<2560xi8> -> vector<64xi8>, vector<8xi8>
      %x4 = arith.xori %x3, %m4 : vector<64xi8>
      %s5 = arith.addi %from, %c360 : index
      %o5 = arith.addi %s5, %off : index
      %m5, %e5 = aievec.load_bfp16 %b[%o5] : memref<2560xi8> -> vector<64xi8>, vector<8xi8>
      %x5 = arith.xori %x4, %m5 : vector<64xi8>
      %s6 = arith.addi %from, %c432 : index
      %o6 = arith.addi %s6, %off : index
      %m6, %e6 = aievec.load_bfp16 %b[%o6] : memref<2560xi8> -> vector<64xi8>, vector<8xi8>
      %x6 = arith.xori %x5, %m6 : vector<64xi8>
      %s7 = arith.addi %from, %c504 : index
      %o7 = arith.addi %s7, %off : index
      %m7, %e7 = aievec.load_bfp16 %b[%o7] : memref<2560xi8> -> vector<64xi8>, vector<8xi8>
      %x7 = arith.xori %x6, %m7 : vector<64xi8>
      vector.store %x7, %out[%c0] : memref<64xi8>, vector<64xi8>
    }
    return
  }
  %t = aie.tile(0, 2)
  %b = aie.buffer(%t) {sym_name = "b"} : memref<2560xi8>
  aie.core(%t) {
    %c64 = arith.constant 64 : index
    func.call @kernel(%b, %c64) : (memref<2560xi8>, index) -> ()
    %c128 = arith.constant 128 : index
    func.call @kernel(%b, %c128) : (memref<2560xi8>, index) -> ()
    aie.end
  }
}

// -----

// One call passes another offset.
// CHECK-LABEL: aie.device(npu2) @stream8_calls_differ
// CHECK: aievec.fifo_start
// CHECK: scf.for {{.*}} iter_args
// CHECK-COUNT-8: aievec.fifo_ld_pop_bfp16 %{{[^ ]+}}, %{{[^ ]+}}, %{{[^ ]+}} :
// CHECK-NOT: no_fill
// CHECK-NOT: aievec.load_bfp16
aie.device(npu2) @stream8_calls_differ {
  func.func private @kernel(%b: memref<2560xi8>, %off: index) {
    %out = memref.alloca() : memref<64xi8>
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c64 = arith.constant 64 : index
    %c72 = arith.constant 72 : index
    %c144 = arith.constant 144 : index
    %c216 = arith.constant 216 : index
    %c288 = arith.constant 288 : index
    %c360 = arith.constant 360 : index
    %c432 = arith.constant 432 : index
    %c504 = arith.constant 504 : index
    %c576 = arith.constant 576 : index
    scf.for %k = %c0 to %c4 step %c1 {
      %from = arith.muli %k, %c576 : index
      %s0 = arith.addi %from, %c0 : index
      %o0 = arith.addi %s0, %off : index
      %m0, %e0 = aievec.load_bfp16 %b[%o0] : memref<2560xi8> -> vector<64xi8>, vector<8xi8>
      %s1 = arith.addi %from, %c72 : index
      %o1 = arith.addi %s1, %off : index
      %m1, %e1 = aievec.load_bfp16 %b[%o1] : memref<2560xi8> -> vector<64xi8>, vector<8xi8>
      %x1 = arith.xori %m0, %m1 : vector<64xi8>
      %s2 = arith.addi %from, %c144 : index
      %o2 = arith.addi %s2, %off : index
      %m2, %e2 = aievec.load_bfp16 %b[%o2] : memref<2560xi8> -> vector<64xi8>, vector<8xi8>
      %x2 = arith.xori %x1, %m2 : vector<64xi8>
      %s3 = arith.addi %from, %c216 : index
      %o3 = arith.addi %s3, %off : index
      %m3, %e3 = aievec.load_bfp16 %b[%o3] : memref<2560xi8> -> vector<64xi8>, vector<8xi8>
      %x3 = arith.xori %x2, %m3 : vector<64xi8>
      %s4 = arith.addi %from, %c288 : index
      %o4 = arith.addi %s4, %off : index
      %m4, %e4 = aievec.load_bfp16 %b[%o4] : memref<2560xi8> -> vector<64xi8>, vector<8xi8>
      %x4 = arith.xori %x3, %m4 : vector<64xi8>
      %s5 = arith.addi %from, %c360 : index
      %o5 = arith.addi %s5, %off : index
      %m5, %e5 = aievec.load_bfp16 %b[%o5] : memref<2560xi8> -> vector<64xi8>, vector<8xi8>
      %x5 = arith.xori %x4, %m5 : vector<64xi8>
      %s6 = arith.addi %from, %c432 : index
      %o6 = arith.addi %s6, %off : index
      %m6, %e6 = aievec.load_bfp16 %b[%o6] : memref<2560xi8> -> vector<64xi8>, vector<8xi8>
      %x6 = arith.xori %x5, %m6 : vector<64xi8>
      %s7 = arith.addi %from, %c504 : index
      %o7 = arith.addi %s7, %off : index
      %m7, %e7 = aievec.load_bfp16 %b[%o7] : memref<2560xi8> -> vector<64xi8>, vector<8xi8>
      %x7 = arith.xori %x6, %m7 : vector<64xi8>
      vector.store %x7, %out[%c0] : memref<64xi8>, vector<64xi8>
    }
    return
  }
  %t = aie.tile(0, 2)
  %b = aie.buffer(%t) {sym_name = "b"} : memref<2560xi8>
  aie.core(%t) {
    %c64 = arith.constant 64 : index
    func.call @kernel(%b, %c64) : (memref<2560xi8>, index) -> ()
    %c8 = arith.constant 8 : index
    func.call @kernel(%b, %c8) : (memref<2560xi8>, index) -> ()
    aie.end
  }
}

// -----

// One call passes a buffer that is not at a multiple of 64 bytes.
// CHECK-LABEL: aie.device(npu2) @stream8_calls_address
// CHECK: aievec.fifo_start
// CHECK: scf.for {{.*}} iter_args
// CHECK-COUNT-8: aievec.fifo_ld_pop_bfp16 %{{[^ ]+}}, %{{[^ ]+}}, %{{[^ ]+}} :
// CHECK-NOT: no_fill
// CHECK-NOT: aievec.load_bfp16
aie.device(npu2) @stream8_calls_address {
  func.func private @kernel(%b: memref<2560xi8>, %off: index) {
    %out = memref.alloca() : memref<64xi8>
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c64 = arith.constant 64 : index
    %c72 = arith.constant 72 : index
    %c144 = arith.constant 144 : index
    %c216 = arith.constant 216 : index
    %c288 = arith.constant 288 : index
    %c360 = arith.constant 360 : index
    %c432 = arith.constant 432 : index
    %c504 = arith.constant 504 : index
    %c576 = arith.constant 576 : index
    scf.for %k = %c0 to %c4 step %c1 {
      %from = arith.muli %k, %c576 : index
      %s0 = arith.addi %from, %c0 : index
      %o0 = arith.addi %s0, %off : index
      %m0, %e0 = aievec.load_bfp16 %b[%o0] : memref<2560xi8> -> vector<64xi8>, vector<8xi8>
      %s1 = arith.addi %from, %c72 : index
      %o1 = arith.addi %s1, %off : index
      %m1, %e1 = aievec.load_bfp16 %b[%o1] : memref<2560xi8> -> vector<64xi8>, vector<8xi8>
      %x1 = arith.xori %m0, %m1 : vector<64xi8>
      %s2 = arith.addi %from, %c144 : index
      %o2 = arith.addi %s2, %off : index
      %m2, %e2 = aievec.load_bfp16 %b[%o2] : memref<2560xi8> -> vector<64xi8>, vector<8xi8>
      %x2 = arith.xori %x1, %m2 : vector<64xi8>
      %s3 = arith.addi %from, %c216 : index
      %o3 = arith.addi %s3, %off : index
      %m3, %e3 = aievec.load_bfp16 %b[%o3] : memref<2560xi8> -> vector<64xi8>, vector<8xi8>
      %x3 = arith.xori %x2, %m3 : vector<64xi8>
      %s4 = arith.addi %from, %c288 : index
      %o4 = arith.addi %s4, %off : index
      %m4, %e4 = aievec.load_bfp16 %b[%o4] : memref<2560xi8> -> vector<64xi8>, vector<8xi8>
      %x4 = arith.xori %x3, %m4 : vector<64xi8>
      %s5 = arith.addi %from, %c360 : index
      %o5 = arith.addi %s5, %off : index
      %m5, %e5 = aievec.load_bfp16 %b[%o5] : memref<2560xi8> -> vector<64xi8>, vector<8xi8>
      %x5 = arith.xori %x4, %m5 : vector<64xi8>
      %s6 = arith.addi %from, %c432 : index
      %o6 = arith.addi %s6, %off : index
      %m6, %e6 = aievec.load_bfp16 %b[%o6] : memref<2560xi8> -> vector<64xi8>, vector<8xi8>
      %x6 = arith.xori %x5, %m6 : vector<64xi8>
      %s7 = arith.addi %from, %c504 : index
      %o7 = arith.addi %s7, %off : index
      %m7, %e7 = aievec.load_bfp16 %b[%o7] : memref<2560xi8> -> vector<64xi8>, vector<8xi8>
      %x7 = arith.xori %x6, %m7 : vector<64xi8>
      vector.store %x7, %out[%c0] : memref<64xi8>, vector<64xi8>
    }
    return
  }
  %t = aie.tile(0, 2)
  %b = aie.buffer(%t) {sym_name = "b"} : memref<2560xi8>
  %b2 = aie.buffer(%t) {address = 1056 : i32, sym_name = "b2"} : memref<2560xi8>
  aie.core(%t) {
    %c64 = arith.constant 64 : index
    func.call @kernel(%b, %c64) : (memref<2560xi8>, index) -> ()
    func.call @kernel(%b2, %c64) : (memref<2560xi8>, index) -> ()
    aie.end
  }
}

// -----

// A function whose callers are not known: the argument may start anywhere.
// CHECK-LABEL: func.func @stream8_argument
// CHECK: aievec.fifo_start
// CHECK: scf.for {{.*}} iter_args
// CHECK-COUNT-8: aievec.fifo_ld_pop_bfp16 %{{[^ ]+}}, %{{[^ ]+}}, %{{[^ ]+}} :
// CHECK-NOT: no_fill
// CHECK-NOT: aievec.load_bfp16
func.func @stream8_argument(%b: memref<2304xi8>) {
  %out = memref.alloca() : memref<64xi8>
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c64 = arith.constant 64 : index
  %c72 = arith.constant 72 : index
  %c144 = arith.constant 144 : index
  %c216 = arith.constant 216 : index
  %c288 = arith.constant 288 : index
  %c360 = arith.constant 360 : index
  %c432 = arith.constant 432 : index
  %c504 = arith.constant 504 : index
  %c576 = arith.constant 576 : index
  scf.for %k = %c0 to %c4 step %c1 {
    %from = arith.muli %k, %c576 : index
    %o0 = arith.addi %from, %c0 : index
    %m0, %e0 = aievec.load_bfp16 %b[%o0] : memref<2304xi8> -> vector<64xi8>, vector<8xi8>
    %o1 = arith.addi %from, %c72 : index
    %m1, %e1 = aievec.load_bfp16 %b[%o1] : memref<2304xi8> -> vector<64xi8>, vector<8xi8>
    %x1 = arith.xori %m0, %m1 : vector<64xi8>
    %o2 = arith.addi %from, %c144 : index
    %m2, %e2 = aievec.load_bfp16 %b[%o2] : memref<2304xi8> -> vector<64xi8>, vector<8xi8>
    %x2 = arith.xori %x1, %m2 : vector<64xi8>
    %o3 = arith.addi %from, %c216 : index
    %m3, %e3 = aievec.load_bfp16 %b[%o3] : memref<2304xi8> -> vector<64xi8>, vector<8xi8>
    %x3 = arith.xori %x2, %m3 : vector<64xi8>
    %o4 = arith.addi %from, %c288 : index
    %m4, %e4 = aievec.load_bfp16 %b[%o4] : memref<2304xi8> -> vector<64xi8>, vector<8xi8>
    %x4 = arith.xori %x3, %m4 : vector<64xi8>
    %o5 = arith.addi %from, %c360 : index
    %m5, %e5 = aievec.load_bfp16 %b[%o5] : memref<2304xi8> -> vector<64xi8>, vector<8xi8>
    %x5 = arith.xori %x4, %m5 : vector<64xi8>
    %o6 = arith.addi %from, %c432 : index
    %m6, %e6 = aievec.load_bfp16 %b[%o6] : memref<2304xi8> -> vector<64xi8>, vector<8xi8>
    %x6 = arith.xori %x5, %m6 : vector<64xi8>
    %o7 = arith.addi %from, %c504 : index
    %m7, %e7 = aievec.load_bfp16 %b[%o7] : memref<2304xi8> -> vector<64xi8>, vector<8xi8>
    %x7 = arith.xori %x6, %m7 : vector<64xi8>
    vector.store %x7, %out[%c0] : memref<64xi8>, vector<64xi8>
  }
  return
}

// -----

// Blocks re-read from byte 8 on: a stream started in every iteration would fill
// for every pop, as the loads do, so they stay.
// CHECK-LABEL: aie.device(npu2) @restart8_start8
// CHECK-NOT: aievec.fifo_start
// CHECK-COUNT-8: aievec.load_bfp16
aie.device(npu2) @restart8_start8 {
  %t = aie.tile(0, 2)
  %b = aie.buffer(%t) {sym_name = "b"} : memref<584xi8>
  aie.core(%t) {
    %out = memref.alloca() : memref<64xi8>
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c64 = arith.constant 64 : index
    %c80 = arith.constant 80 : index
    %c152 = arith.constant 152 : index
    %c224 = arith.constant 224 : index
    %c296 = arith.constant 296 : index
    %c368 = arith.constant 368 : index
    %c440 = arith.constant 440 : index
    %c512 = arith.constant 512 : index
    %c576 = arith.constant 576 : index
    scf.for %k = %c0 to %c4 step %c1 {
      %m0, %e0 = aievec.load_bfp16 %b[%c8] : memref<584xi8> -> vector<64xi8>, vector<8xi8>
      %m1, %e1 = aievec.load_bfp16 %b[%c80] : memref<584xi8> -> vector<64xi8>, vector<8xi8>
      %x1 = arith.xori %m0, %m1 : vector<64xi8>
      %m2, %e2 = aievec.load_bfp16 %b[%c152] : memref<584xi8> -> vector<64xi8>, vector<8xi8>
      %x2 = arith.xori %x1, %m2 : vector<64xi8>
      %m3, %e3 = aievec.load_bfp16 %b[%c224] : memref<584xi8> -> vector<64xi8>, vector<8xi8>
      %x3 = arith.xori %x2, %m3 : vector<64xi8>
      %m4, %e4 = aievec.load_bfp16 %b[%c296] : memref<584xi8> -> vector<64xi8>, vector<8xi8>
      %x4 = arith.xori %x3, %m4 : vector<64xi8>
      %m5, %e5 = aievec.load_bfp16 %b[%c368] : memref<584xi8> -> vector<64xi8>, vector<8xi8>
      %x5 = arith.xori %x4, %m5 : vector<64xi8>
      %m6, %e6 = aievec.load_bfp16 %b[%c440] : memref<584xi8> -> vector<64xi8>, vector<8xi8>
      %x6 = arith.xori %x5, %m6 : vector<64xi8>
      %m7, %e7 = aievec.load_bfp16 %b[%c512] : memref<584xi8> -> vector<64xi8>, vector<8xi8>
      %x7 = arith.xori %x6, %m7 : vector<64xi8>
      vector.store %x7, %out[%c0] : memref<64xi8>, vector<64xi8>
    }
    aie.end
  }
}

// -----

// 16 blocks an iteration: the pops go in two groups of 8, each where the
// first load of its group was, so that the second group's blocks are not
// held in registers while the first group's are used.
// CHECK-LABEL: func.func @stream16_groups
// CHECK: scf.for {{.*}} iter_args
// CHECK-COUNT-8: aievec.fifo_ld_pop_bfp16
// CHECK-NOT: aievec.fifo_ld_pop_bfp16
// CHECK: arith.xori
// CHECK-COUNT-8: aievec.fifo_ld_pop_bfp16
// CHECK-NOT: aievec.load_bfp16
func.func @stream16_groups(%b: memref<4608xi8>) {
  %out = memref.alloca() : memref<64xi8>
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c1152 = arith.constant 1152 : index
  %c72 = arith.constant 72 : index
  %c144 = arith.constant 144 : index
  %c216 = arith.constant 216 : index
  %c288 = arith.constant 288 : index
  %c360 = arith.constant 360 : index
  %c432 = arith.constant 432 : index
  %c504 = arith.constant 504 : index
  %c576 = arith.constant 576 : index
  %c648 = arith.constant 648 : index
  %c720 = arith.constant 720 : index
  %c792 = arith.constant 792 : index
  %c864 = arith.constant 864 : index
  %c936 = arith.constant 936 : index
  %c1008 = arith.constant 1008 : index
  %c1080 = arith.constant 1080 : index
  scf.for %k = %c0 to %c4 step %c1 {
    %base = arith.muli %k, %c1152 : index
    %o0 = arith.addi %base, %c0 : index
    %m0, %e0 = aievec.load_bfp16 %b[%o0] : memref<4608xi8> -> vector<64xi8>, vector<8xi8>
    %o1 = arith.addi %base, %c72 : index
    %m1, %e1 = aievec.load_bfp16 %b[%o1] : memref<4608xi8> -> vector<64xi8>, vector<8xi8>
    %x1 = arith.xori %m0, %m1 : vector<64xi8>
    %o2 = arith.addi %base, %c144 : index
    %m2, %e2 = aievec.load_bfp16 %b[%o2] : memref<4608xi8> -> vector<64xi8>, vector<8xi8>
    %x2 = arith.xori %x1, %m2 : vector<64xi8>
    %o3 = arith.addi %base, %c216 : index
    %m3, %e3 = aievec.load_bfp16 %b[%o3] : memref<4608xi8> -> vector<64xi8>, vector<8xi8>
    %x3 = arith.xori %x2, %m3 : vector<64xi8>
    %o4 = arith.addi %base, %c288 : index
    %m4, %e4 = aievec.load_bfp16 %b[%o4] : memref<4608xi8> -> vector<64xi8>, vector<8xi8>
    %x4 = arith.xori %x3, %m4 : vector<64xi8>
    %o5 = arith.addi %base, %c360 : index
    %m5, %e5 = aievec.load_bfp16 %b[%o5] : memref<4608xi8> -> vector<64xi8>, vector<8xi8>
    %x5 = arith.xori %x4, %m5 : vector<64xi8>
    %o6 = arith.addi %base, %c432 : index
    %m6, %e6 = aievec.load_bfp16 %b[%o6] : memref<4608xi8> -> vector<64xi8>, vector<8xi8>
    %x6 = arith.xori %x5, %m6 : vector<64xi8>
    %o7 = arith.addi %base, %c504 : index
    %m7, %e7 = aievec.load_bfp16 %b[%o7] : memref<4608xi8> -> vector<64xi8>, vector<8xi8>
    %x7 = arith.xori %x6, %m7 : vector<64xi8>
    %o8 = arith.addi %base, %c576 : index
    %m8, %e8 = aievec.load_bfp16 %b[%o8] : memref<4608xi8> -> vector<64xi8>, vector<8xi8>
    %x8 = arith.xori %x7, %m8 : vector<64xi8>
    %o9 = arith.addi %base, %c648 : index
    %m9, %e9 = aievec.load_bfp16 %b[%o9] : memref<4608xi8> -> vector<64xi8>, vector<8xi8>
    %x9 = arith.xori %x8, %m9 : vector<64xi8>
    %o10 = arith.addi %base, %c720 : index
    %m10, %e10 = aievec.load_bfp16 %b[%o10] : memref<4608xi8> -> vector<64xi8>, vector<8xi8>
    %x10 = arith.xori %x9, %m10 : vector<64xi8>
    %o11 = arith.addi %base, %c792 : index
    %m11, %e11 = aievec.load_bfp16 %b[%o11] : memref<4608xi8> -> vector<64xi8>, vector<8xi8>
    %x11 = arith.xori %x10, %m11 : vector<64xi8>
    %o12 = arith.addi %base, %c864 : index
    %m12, %e12 = aievec.load_bfp16 %b[%o12] : memref<4608xi8> -> vector<64xi8>, vector<8xi8>
    %x12 = arith.xori %x11, %m12 : vector<64xi8>
    %o13 = arith.addi %base, %c936 : index
    %m13, %e13 = aievec.load_bfp16 %b[%o13] : memref<4608xi8> -> vector<64xi8>, vector<8xi8>
    %x13 = arith.xori %x12, %m13 : vector<64xi8>
    %o14 = arith.addi %base, %c1008 : index
    %m14, %e14 = aievec.load_bfp16 %b[%o14] : memref<4608xi8> -> vector<64xi8>, vector<8xi8>
    %x14 = arith.xori %x13, %m14 : vector<64xi8>
    %o15 = arith.addi %base, %c1080 : index
    %m15, %e15 = aievec.load_bfp16 %b[%o15] : memref<4608xi8> -> vector<64xi8>, vector<8xi8>
    %x15 = arith.xori %x14, %m15 : vector<64xi8>
    vector.transfer_write %x15, %out[%c0] {in_bounds = [true]} : vector<64xi8>, memref<64xi8>
  }
  return
}

// -----

// Each iteration re-reads the same 8 blocks (a tile read again for every
// output block), so they are not consecutive across iterations: a stream is
// started in the body, at the first load, every iteration. Only its first pop
// fills the FIFO, and the loop carries nothing.
// CHECK-LABEL: aie.device(npu2) @restart8
// CHECK: scf.for
// CHECK-NOT: iter_args
// CHECK: aievec.fifo_start %{{.*}}[%c0]
// CHECK: aievec.fifo_ld_pop_bfp16 %{{.*}}, %{{.*}}, %{{.*}} :
// CHECK-COUNT-7: aievec.fifo_ld_pop_bfp16 {{.*}} no_fill
// CHECK-NOT: aievec.load_bfp16
aie.device(npu2) @restart8 {
  %t = aie.tile(0, 2)
  %b = aie.buffer(%t) {sym_name = "b"} : memref<576xi8>
  aie.core(%t) {
    %out = memref.alloca() : memref<64xi8>
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c72 = arith.constant 72 : index
    %c144 = arith.constant 144 : index
    %c216 = arith.constant 216 : index
    %c288 = arith.constant 288 : index
    %c360 = arith.constant 360 : index
    %c432 = arith.constant 432 : index
    %c504 = arith.constant 504 : index
    scf.for %k = %c0 to %c4 step %c1 {
      %m0, %e0 = aievec.load_bfp16 %b[%c0] : memref<576xi8> -> vector<64xi8>, vector<8xi8>
      %m1, %e1 = aievec.load_bfp16 %b[%c72] : memref<576xi8> -> vector<64xi8>, vector<8xi8>
      %x1 = arith.xori %m0, %m1 : vector<64xi8>
      %m2, %e2 = aievec.load_bfp16 %b[%c144] : memref<576xi8> -> vector<64xi8>, vector<8xi8>
      %x2 = arith.xori %x1, %m2 : vector<64xi8>
      %m3, %e3 = aievec.load_bfp16 %b[%c216] : memref<576xi8> -> vector<64xi8>, vector<8xi8>
      %x3 = arith.xori %x2, %m3 : vector<64xi8>
      %m4, %e4 = aievec.load_bfp16 %b[%c288] : memref<576xi8> -> vector<64xi8>, vector<8xi8>
      %x4 = arith.xori %x3, %m4 : vector<64xi8>
      %m5, %e5 = aievec.load_bfp16 %b[%c360] : memref<576xi8> -> vector<64xi8>, vector<8xi8>
      %x5 = arith.xori %x4, %m5 : vector<64xi8>
      %m6, %e6 = aievec.load_bfp16 %b[%c432] : memref<576xi8> -> vector<64xi8>, vector<8xi8>
      %x6 = arith.xori %x5, %m6 : vector<64xi8>
      %m7, %e7 = aievec.load_bfp16 %b[%c504] : memref<576xi8> -> vector<64xi8>, vector<8xi8>
      %x7 = arith.xori %x6, %m7 : vector<64xi8>
      vector.transfer_write %x7, %out[%c0] {in_bounds = [true]} : vector<64xi8>, memref<64xi8>
    }
    aie.end
  }
}

// -----

// Each iteration re-reads 8 blocks, but the 5th is not the one after the 4th:
// not consecutive within an iteration either, so the loads stay.
// CHECK-LABEL: func.func @restart8_gap
// CHECK-NOT: aievec.fifo_start
// CHECK: aievec.load_bfp16
func.func @restart8_gap(%b: memref<648xi8>) {
  %out = memref.alloca() : memref<64xi8>
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c72 = arith.constant 72 : index
  %c144 = arith.constant 144 : index
  %c216 = arith.constant 216 : index
  %c360 = arith.constant 360 : index
  %c432 = arith.constant 432 : index
  %c504 = arith.constant 504 : index
  %c576 = arith.constant 576 : index
  scf.for %k = %c0 to %c4 step %c1 {
    %m0, %e0 = aievec.load_bfp16 %b[%c0] : memref<648xi8> -> vector<64xi8>, vector<8xi8>
    %m1, %e1 = aievec.load_bfp16 %b[%c72] : memref<648xi8> -> vector<64xi8>, vector<8xi8>
    %x1 = arith.xori %m0, %m1 : vector<64xi8>
    %m2, %e2 = aievec.load_bfp16 %b[%c144] : memref<648xi8> -> vector<64xi8>, vector<8xi8>
    %x2 = arith.xori %x1, %m2 : vector<64xi8>
    %m3, %e3 = aievec.load_bfp16 %b[%c216] : memref<648xi8> -> vector<64xi8>, vector<8xi8>
    %x3 = arith.xori %x2, %m3 : vector<64xi8>
    %m4, %e4 = aievec.load_bfp16 %b[%c360] : memref<648xi8> -> vector<64xi8>, vector<8xi8>
    %x4 = arith.xori %x3, %m4 : vector<64xi8>
    %m5, %e5 = aievec.load_bfp16 %b[%c432] : memref<648xi8> -> vector<64xi8>, vector<8xi8>
    %x5 = arith.xori %x4, %m5 : vector<64xi8>
    %m6, %e6 = aievec.load_bfp16 %b[%c504] : memref<648xi8> -> vector<64xi8>, vector<8xi8>
    %x6 = arith.xori %x5, %m6 : vector<64xi8>
    %m7, %e7 = aievec.load_bfp16 %b[%c576] : memref<648xi8> -> vector<64xi8>, vector<8xi8>
    %x7 = arith.xori %x6, %m7 : vector<64xi8>
    vector.transfer_write %x7, %out[%c0] {in_bounds = [true]} : vector<64xi8>, memref<64xi8>
  }
  return
}

// -----

// Each iteration loads 2 blocks but advances by 3, so the blocks are not
// consecutive and the loads stay.
// CHECK-LABEL: func.func @gaps
// CHECK-NOT: aievec.fifo_start
// CHECK: aievec.load_bfp16
func.func @gaps(%b: memref<864xi8>) {
  %out = memref.alloca() : memref<64xi8>
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c72 = arith.constant 72 : index
  %c216 = arith.constant 216 : index
  scf.for %k = %c0 to %c4 step %c1 {
    %o0 = arith.muli %k, %c216 : index
    %o1 = arith.addi %o0, %c72 : index
    %m0, %e0 = aievec.load_bfp16 %b[%o0] : memref<864xi8> -> vector<64xi8>, vector<8xi8>
    %m1, %e1 = aievec.load_bfp16 %b[%o1] : memref<864xi8> -> vector<64xi8>, vector<8xi8>
    %x = arith.xori %m0, %m1 : vector<64xi8>
    vector.transfer_write %x, %out[%c0] {in_bounds = [true]} : vector<64xi8>, memref<64xi8>
  }
  return
}

// -----

// With 4 blocks per iteration, every pop fills the FIFO first.
// CHECK-LABEL: func.func @stream4
// CHECK: aievec.fifo_start
// CHECK: scf.for
// CHECK-COUNT-4: aievec.fifo_ld_pop_bfp16 %{{.*}}, %{{.*}}, %{{.*}} :
// CHECK-NOT: no_fill
func.func @stream4(%b: memref<1152xi8>) {
  %out = memref.alloca() : memref<64xi8>
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c72 = arith.constant 72 : index
  %c144 = arith.constant 144 : index
  %c216 = arith.constant 216 : index
  %c288 = arith.constant 288 : index
  scf.for %k = %c0 to %c4 step %c1 {
    %o0 = arith.muli %k, %c288 : index
    %o1 = arith.addi %o0, %c72 : index
    %o2 = arith.addi %o0, %c144 : index
    %o3 = arith.addi %o0, %c216 : index
    %m0, %e0 = aievec.load_bfp16 %b[%o0] : memref<1152xi8> -> vector<64xi8>, vector<8xi8>
    %m1, %e1 = aievec.load_bfp16 %b[%o1] : memref<1152xi8> -> vector<64xi8>, vector<8xi8>
    %m2, %e2 = aievec.load_bfp16 %b[%o2] : memref<1152xi8> -> vector<64xi8>, vector<8xi8>
    %m3, %e3 = aievec.load_bfp16 %b[%o3] : memref<1152xi8> -> vector<64xi8>, vector<8xi8>
    %x0 = arith.xori %m0, %m1 : vector<64xi8>
    %x1 = arith.xori %m2, %m3 : vector<64xi8>
    %x = arith.xori %x0, %x1 : vector<64xi8>
    vector.transfer_write %x, %out[%c0] {in_bounds = [true]} : vector<64xi8>, memref<64xi8>
  }
  return
}

// -----

// Three buffers are read in order, but a core has only two load FIFOs, so
// no stream is formed.
// CHECK-LABEL: func.func @three_buffers
// CHECK-NOT: aievec.fifo_start
// CHECK-COUNT-3: aievec.load_bfp16
func.func @three_buffers(%a: memref<288xi8>, %b: memref<288xi8>, %c: memref<288xi8>) {
  %out = memref.alloca() : memref<64xi8>
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c72 = arith.constant 72 : index
  scf.for %k = %c0 to %c4 step %c1 {
    %o = arith.muli %k, %c72 : index
    %ma, %ea = aievec.load_bfp16 %a[%o] : memref<288xi8> -> vector<64xi8>, vector<8xi8>
    %mb, %eb = aievec.load_bfp16 %b[%o] : memref<288xi8> -> vector<64xi8>, vector<8xi8>
    %mc, %ec = aievec.load_bfp16 %c[%o] : memref<288xi8> -> vector<64xi8>, vector<8xi8>
    %x0 = arith.xori %ma, %mb : vector<64xi8>
    %x = arith.xori %x0, %mc : vector<64xi8>
    vector.transfer_write %x, %out[%c0] {in_bounds = [true]} : vector<64xi8>, memref<64xi8>
  }
  return
}

// -----

// The trip count is not known, so the order of the loads across iterations
// cannot be checked and no stream is formed.
// CHECK-LABEL: func.func @dynamic
// CHECK-NOT: aievec.fifo_start
// CHECK-COUNT-4: aievec.load_bfp16
func.func @dynamic(%b: memref<1152xi8>, %n: index) {
  %out = memref.alloca() : memref<64xi8>
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c72 = arith.constant 72 : index
  %c144 = arith.constant 144 : index
  %c216 = arith.constant 216 : index
  %c288 = arith.constant 288 : index
  scf.for %k = %c0 to %n step %c1 {
    %o0 = arith.muli %k, %c288 : index
    %o1 = arith.addi %o0, %c72 : index
    %o2 = arith.addi %o0, %c144 : index
    %o3 = arith.addi %o0, %c216 : index
    %m0, %e0 = aievec.load_bfp16 %b[%o0] : memref<1152xi8> -> vector<64xi8>, vector<8xi8>
    %m1, %e1 = aievec.load_bfp16 %b[%o1] : memref<1152xi8> -> vector<64xi8>, vector<8xi8>
    %m2, %e2 = aievec.load_bfp16 %b[%o2] : memref<1152xi8> -> vector<64xi8>, vector<8xi8>
    %m3, %e3 = aievec.load_bfp16 %b[%o3] : memref<1152xi8> -> vector<64xi8>, vector<8xi8>
    %x0 = arith.xori %m0, %m1 : vector<64xi8>
    %x1 = arith.xori %m2, %m3 : vector<64xi8>
    %x = arith.xori %x0, %x1 : vector<64xi8>
    vector.transfer_write %x, %out[%c0] {in_bounds = [true]} : vector<64xi8>, memref<64xi8>
  }
  return
}

// -----

// Each iteration of the outer loop streams its own row of blocks: the stream
// starts at an offset computed from the outer induction variable, before the
// inner loop.
// CHECK-LABEL: func.func @outer_start
// CHECK: scf.for %[[Z:.*]] = %{{.*}} to %{{.*}} step
// CHECK: %[[S:.*]] = arith.muli %[[Z]], %{{.*}} : index
// CHECK: aievec.fifo_start %{{.*}}[%[[S]]]
// CHECK: scf.for
// CHECK-COUNT-2: aievec.fifo_ld_pop_bfp16
// CHECK-NOT: aievec.load_bfp16
func.func @outer_start(%b: memref<1152xi8>) {
  %out = memref.alloca() : memref<64xi8>
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c4 = arith.constant 4 : index
  %c72 = arith.constant 72 : index
  %c144 = arith.constant 144 : index
  %c576 = arith.constant 576 : index
  scf.for %z = %c0 to %c2 step %c1 {
    %row = arith.muli %z, %c576 : index
    scf.for %k = %c0 to %c4 step %c1 {
      %o = arith.muli %k, %c144 : index
      %o0 = arith.addi %row, %o : index
      %o1 = arith.addi %o0, %c72 : index
      %m0, %e0 = aievec.load_bfp16 %b[%o0] : memref<1152xi8> -> vector<64xi8>, vector<8xi8>
      %m1, %e1 = aievec.load_bfp16 %b[%o1] : memref<1152xi8> -> vector<64xi8>, vector<8xi8>
      %x = arith.xori %m0, %m1 : vector<64xi8>
      vector.transfer_write %x, %out[%c0] {in_bounds = [true]} : vector<64xi8>, memref<64xi8>
    }
  }
  return
}

// -----

// @outer_start with the row's offset carried by the outer loop, as pointer
// hoisting leaves it: an iter_arg that starts at 0 and advances by 576 a
// trip is the outer induction variable times 576. The blocks are in order
// for each of its values.
// CHECK-LABEL: func.func @outer_carried
// CHECK: scf.for %{{.*}} = %{{.*}} to %{{.*}} step %{{.*}} iter_args(%[[ROW:.*]] = %{{.*}})
// CHECK: aievec.fifo_start %{{.*}}[%[[ROW]]]
// CHECK: scf.for
// CHECK-COUNT-2: aievec.fifo_ld_pop_bfp16
// CHECK-NOT: aievec.load_bfp16
func.func @outer_carried(%b: memref<1152xi8>) {
  %out = memref.alloca() : memref<64xi8>
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c4 = arith.constant 4 : index
  %c72 = arith.constant 72 : index
  %c144 = arith.constant 144 : index
  %c576 = arith.constant 576 : index
  %r = scf.for %z = %c0 to %c2 step %c1 iter_args(%row = %c0) -> (index) {
    scf.for %k = %c0 to %c4 step %c1 {
      %o = arith.muli %k, %c144 : index
      %o0 = arith.addi %row, %o : index
      %o1 = arith.addi %o0, %c72 : index
      %m0, %e0 = aievec.load_bfp16 %b[%o0] : memref<1152xi8> -> vector<64xi8>, vector<8xi8>
      %m1, %e1 = aievec.load_bfp16 %b[%o1] : memref<1152xi8> -> vector<64xi8>, vector<8xi8>
      %x = arith.xori %m0, %m1 : vector<64xi8>
      vector.transfer_write %x, %out[%c0] {in_bounds = [true]} : vector<64xi8>, memref<64xi8>
    }
    %next = arith.addi %row, %c576 : index
    scf.yield %next : index
  }
  return
}

// -----

// A carried offset that does not advance by a constant (here it doubles) is
// no function of the outer induction variable: the order of the blocks
// cannot be checked, and the loads stay.
// CHECK-LABEL: func.func @outer_carried_not_stepped
// CHECK-NOT: aievec.fifo_start
// CHECK: aievec.load_bfp16
func.func @outer_carried_not_stepped(%b: memref<1152xi8>) {
  %out = memref.alloca() : memref<64xi8>
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c4 = arith.constant 4 : index
  %c72 = arith.constant 72 : index
  %c144 = arith.constant 144 : index
  %c288 = arith.constant 288 : index
  %r = scf.for %z = %c0 to %c2 step %c1 iter_args(%row = %c288) -> (index) {
    scf.for %k = %c0 to %c4 step %c1 {
      %o = arith.muli %k, %c144 : index
      %o0 = arith.addi %row, %o : index
      %o1 = arith.addi %o0, %c72 : index
      %m0, %e0 = aievec.load_bfp16 %b[%o0] : memref<1152xi8> -> vector<64xi8>, vector<8xi8>
      %m1, %e1 = aievec.load_bfp16 %b[%o1] : memref<1152xi8> -> vector<64xi8>, vector<8xi8>
      %x = arith.xori %m0, %m1 : vector<64xi8>
      vector.transfer_write %x, %out[%c0] {in_bounds = [true]} : vector<64xi8>, memref<64xi8>
    }
    %next = arith.muli %row, %c2 : index
    scf.yield %next : index
  }
  return
}

// -----

// @outer_start under one more loop: the row is computed in the outer
// loop's body, two loops out, as a function the core calls computes a block
// pair's start. It still evaluates for each value of the outer induction
// variable, and the stream starts before the inner loop.
// CHECK-LABEL: func.func @start_two_loops_out
// CHECK: scf.for
// CHECK: scf.for
// CHECK: aievec.fifo_start
// CHECK: scf.for
// CHECK-COUNT-2: aievec.fifo_ld_pop_bfp16
// CHECK-NOT: aievec.load_bfp16
func.func @start_two_loops_out(%b: memref<1152xi8>) {
  %out = memref.alloca() : memref<64xi8>
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c4 = arith.constant 4 : index
  %c72 = arith.constant 72 : index
  %c144 = arith.constant 144 : index
  %c576 = arith.constant 576 : index
  scf.for %z = %c0 to %c2 step %c1 {
    %row = arith.muli %z, %c576 : index
    scf.for %y = %c0 to %c2 step %c1 {
      scf.for %k = %c0 to %c4 step %c1 {
        %o = arith.muli %k, %c144 : index
        %o0 = arith.addi %row, %o : index
        %o1 = arith.addi %o0, %c72 : index
        %m0, %e0 = aievec.load_bfp16 %b[%o0] : memref<1152xi8> -> vector<64xi8>, vector<8xi8>
        %m1, %e1 = aievec.load_bfp16 %b[%o1] : memref<1152xi8> -> vector<64xi8>, vector<8xi8>
        %x = arith.xori %m0, %m1 : vector<64xi8>
        vector.transfer_write %x, %out[%c0] {in_bounds = [true]} : vector<64xi8>, memref<64xi8>
      }
    }
  }
  return
}

// -----

// The first block depends on a value that is not the induction variable of a
// loop with static bounds, so the order of the blocks cannot be checked and
// the loads stay.
// CHECK-LABEL: func.func @unknown_start
// CHECK-NOT: aievec.fifo_start
// CHECK-COUNT-2: aievec.load_bfp16
func.func @unknown_start(%b: memref<1152xi8>, %row: index) {
  %out = memref.alloca() : memref<64xi8>
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c72 = arith.constant 72 : index
  %c144 = arith.constant 144 : index
  scf.for %k = %c0 to %c4 step %c1 {
    %o = arith.muli %k, %c144 : index
    %o0 = arith.addi %row, %o : index
    %o1 = arith.addi %o0, %c72 : index
    %m0, %e0 = aievec.load_bfp16 %b[%o0] : memref<1152xi8> -> vector<64xi8>, vector<8xi8>
    %m1, %e1 = aievec.load_bfp16 %b[%o1] : memref<1152xi8> -> vector<64xi8>, vector<8xi8>
    %x = arith.xori %m0, %m1 : vector<64xi8>
    vector.transfer_write %x, %out[%c0] {in_bounds = [true]} : vector<64xi8>, memref<64xi8>
  }
  return
}

// -----

// Every offset adds the same argument of the function (as a decode in a
// called function adds its view's offset): the blocks are consecutive whatever
// it is, and the stream starts at the first offset with it.
// CHECK-LABEL: func.func @func_arg_offset
// CHECK-SAME: %[[B:.*]]: memref<1152xi8>, %[[OFF:.*]]: index
// CHECK-DAG: %[[C144:.*]] = arith.constant 144 : index
// CHECK: %[[S:.*]] = arith.addi %[[OFF]], %[[C144]] : index
// CHECK: aievec.fifo_start %[[B]][%[[S]]]
// CHECK: scf.for
// CHECK-COUNT-2: aievec.fifo_ld_pop_bfp16
// CHECK-NOT: aievec.load_bfp16
func.func @func_arg_offset(%b: memref<1152xi8>, %off: index) {
  %out = memref.alloca() : memref<64xi8>
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c5 = arith.constant 5 : index
  %c72 = arith.constant 72 : index
  %c144 = arith.constant 144 : index
  scf.for %k = %c1 to %c5 step %c1 {
    %o = arith.muli %k, %c144 : index
    %p = arith.addi %o, %c72 : index
    %o0 = arith.addi %o, %off : index
    %o1 = arith.addi %p, %off : index
    %m0, %e0 = aievec.load_bfp16 %b[%o0] : memref<1152xi8> -> vector<64xi8>, vector<8xi8>
    %m1, %e1 = aievec.load_bfp16 %b[%o1] : memref<1152xi8> -> vector<64xi8>, vector<8xi8>
    %x = arith.xori %m0, %m1 : vector<64xi8>
    vector.transfer_write %x, %out[%c0] {in_bounds = [true]} : vector<64xi8>, memref<64xi8>
  }
  return
}

// -----

// The offsets add different arguments, or only one adds one: their order
// depends on the arguments, and the loads stay.
// CHECK-LABEL: func.func @func_arg_offsets_differ
// CHECK-NOT: aievec.fifo_start
// CHECK-COUNT-2: aievec.load_bfp16
// CHECK-LABEL: func.func @func_arg_offset_once
// CHECK-NOT: aievec.fifo_start
// CHECK-COUNT-2: aievec.load_bfp16
func.func @func_arg_offsets_differ(%b: memref<1152xi8>, %off: index, %off2: index) {
  %out = memref.alloca() : memref<64xi8>
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c72 = arith.constant 72 : index
  %c144 = arith.constant 144 : index
  scf.for %k = %c0 to %c4 step %c1 {
    %o = arith.muli %k, %c144 : index
    %p = arith.addi %o, %c72 : index
    %o0 = arith.addi %o, %off : index
    %o1 = arith.addi %p, %off2 : index
    %m0, %e0 = aievec.load_bfp16 %b[%o0] : memref<1152xi8> -> vector<64xi8>, vector<8xi8>
    %m1, %e1 = aievec.load_bfp16 %b[%o1] : memref<1152xi8> -> vector<64xi8>, vector<8xi8>
    %x = arith.xori %m0, %m1 : vector<64xi8>
    vector.transfer_write %x, %out[%c0] {in_bounds = [true]} : vector<64xi8>, memref<64xi8>
  }
  return
}
func.func @func_arg_offset_once(%b: memref<1152xi8>, %off: index) {
  %out = memref.alloca() : memref<64xi8>
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c72 = arith.constant 72 : index
  %c144 = arith.constant 144 : index
  scf.for %k = %c0 to %c4 step %c1 {
    %o = arith.muli %k, %c144 : index
    %p = arith.addi %o, %c72 : index
    %o0 = arith.addi %o, %off : index
    %m0, %e0 = aievec.load_bfp16 %b[%o0] : memref<1152xi8> -> vector<64xi8>, vector<8xi8>
    %m1, %e1 = aievec.load_bfp16 %b[%p] : memref<1152xi8> -> vector<64xi8>, vector<8xi8>
    %x = arith.xori %m0, %m1 : vector<64xi8>
    vector.transfer_write %x, %out[%c0] {in_bounds = [true]} : vector<64xi8>, memref<64xi8>
  }
  return
}

// -----

// The loop writes the buffer it reads: a pop would read ahead of the write,
// so the loads stay.
// CHECK-LABEL: func.func @written
// CHECK-NOT: aievec.fifo_start
// CHECK-COUNT-2: aievec.load_bfp16
func.func @written(%b: memref<1152xi8>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c72 = arith.constant 72 : index
  %c144 = arith.constant 144 : index
  scf.for %k = %c0 to %c4 step %c1 {
    %o0 = arith.muli %k, %c144 : index
    %o1 = arith.addi %o0, %c72 : index
    %m0, %e0 = aievec.load_bfp16 %b[%o0] : memref<1152xi8> -> vector<64xi8>, vector<8xi8>
    vector.transfer_write %m0, %b[%o1] {in_bounds = [true]} : vector<64xi8>, memref<1152xi8>
    %m1, %e1 = aievec.load_bfp16 %b[%o1] : memref<1152xi8> -> vector<64xi8>, vector<8xi8>
    %x = arith.xori %m0, %m1 : vector<64xi8>
    vector.transfer_write %x, %b[%o0] {in_bounds = [true]} : vector<64xi8>, memref<1152xi8>
  }
  return
}

// -----

// The first block depends on an outer loop with too many trips to check
// each one, so the loads stay (without enumerating the trips).
// CHECK-LABEL: func.func @huge_outer
// CHECK-NOT: aievec.fifo_start
// CHECK-COUNT-2: aievec.load_bfp16
func.func @huge_outer(%b: memref<1152xi8>) {
  %out = memref.alloca() : memref<64xi8>
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %big = arith.constant 1099511627776 : index
  %c4 = arith.constant 4 : index
  %c72 = arith.constant 72 : index
  %c144 = arith.constant 144 : index
  %c576 = arith.constant 576 : index
  scf.for %z = %c0 to %big step %c1 {
    %row = arith.muli %z, %c576 : index
    scf.for %k = %c0 to %c4 step %c1 {
      %o = arith.muli %k, %c144 : index
      %o0 = arith.addi %row, %o : index
      %o1 = arith.addi %o0, %c72 : index
      %m0, %e0 = aievec.load_bfp16 %b[%o0] : memref<1152xi8> -> vector<64xi8>, vector<8xi8>
      %m1, %e1 = aievec.load_bfp16 %b[%o1] : memref<1152xi8> -> vector<64xi8>, vector<8xi8>
      %x = arith.xori %m0, %m1 : vector<64xi8>
      vector.transfer_write %x, %out[%c0] {in_bounds = [true]} : vector<64xi8>, memref<64xi8>
    }
  }
  return
}

// -----

// Another core writes kb under locks the loop acquires: a pop could read
// ahead of the write, so the loads stay.
// CHECK-LABEL: aie.device(npu2) @other_core_stream
// CHECK-NOT: aievec.fifo_start
// CHECK: aievec.load_bfp16
aie.device(npu2) @other_core_stream {
  %t = aie.tile(0, 2)
  %t3 = aie.tile(0, 3)
  %kb = aie.buffer(%t) {sym_name = "kb"} : memref<288xi8>
  %l = aie.lock(%t, 2) {init = 0 : i32}
  %lp = aie.lock(%t, 3) {init = 1 : i32}
  %c3 = aie.core(%t3) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c72 = arith.constant 72 : index
    %one = arith.constant 1 : i32
    %v = arith.constant 1 : i8
    scf.for %j = %c0 to %c4 step %c1 {
      aie.use_lock(%lp, AcquireGreaterEqual, %one)
      %o = arith.muli %j, %c72 : index
      memref.store %v, %kb[%o] : memref<288xi8>
      aie.use_lock(%l, Release, %one)
    }
    aie.end
  }
  %c = aie.core(%t) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c72 = arith.constant 72 : index
    %one = arith.constant 1 : i32
    %a0 = arith.constant dense<0.0> : vector<8x8xf32>
    %res = scf.for %j = %c0 to %c4 step %c1 iter_args(%a = %a0) -> vector<8x8xf32> {
      aie.use_lock(%l, AcquireGreaterEqual, %one)
      %ko = arith.muli %j, %c72 : index
      %km, %ke = aievec.load_bfp16 %kb[%ko] : memref<288xi8> -> vector<64xi8>, vector<8xi8>
      aie.use_lock(%lp, Release, %one)
      %r = aievec.matmul_aie2p_bfp16 %km, %ke, %km, %ke, %a : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
      scf.yield %r : vector<8x8xf32>
    }
    aie.end
  }
}

// -----

memref.global "private" @g : memref<1152xi8>

// The loop writes the global through a second handle to it, so the loads
// stay.
// CHECK-LABEL: func.func @same_global
// CHECK-NOT: aievec.fifo_start
// CHECK-COUNT-2: aievec.load_bfp16
func.func @same_global() {
  %b = memref.get_global @g : memref<1152xi8>
  %w = memref.get_global @g : memref<1152xi8>
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c72 = arith.constant 72 : index
  %c144 = arith.constant 144 : index
  scf.for %k = %c0 to %c4 step %c1 {
    %o0 = arith.muli %k, %c144 : index
    %o1 = arith.addi %o0, %c72 : index
    %m0, %e0 = aievec.load_bfp16 %b[%o0] : memref<1152xi8> -> vector<64xi8>, vector<8xi8>
    vector.transfer_write %m0, %w[%o1] {in_bounds = [true]} : vector<64xi8>, memref<1152xi8>
    %m1, %e1 = aievec.load_bfp16 %b[%o1] : memref<1152xi8> -> vector<64xi8>, vector<8xi8>
    vector.transfer_write %m1, %w[%o0] {in_bounds = [true]} : vector<64xi8>, memref<1152xi8>
  }
  return
}

// -----

// The loop writes the buffer through the loop-carried handle it passes
// along, so the loads stay.
// CHECK-LABEL: func.func @carried_handle
// CHECK-NOT: aievec.fifo_start
// CHECK-COUNT-2: aievec.load_bfp16
func.func @carried_handle() {
  %b = memref.alloca() : memref<1152xi8>
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c72 = arith.constant 72 : index
  %c144 = arith.constant 144 : index
  %r = scf.for %k = %c0 to %c4 step %c1 iter_args(%w = %b) -> (memref<1152xi8>) {
    %o0 = arith.muli %k, %c144 : index
    %o1 = arith.addi %o0, %c72 : index
    %m0, %e0 = aievec.load_bfp16 %b[%o0] : memref<1152xi8> -> vector<64xi8>, vector<8xi8>
    vector.transfer_write %m0, %w[%o1] {in_bounds = [true]} : vector<64xi8>, memref<1152xi8>
    %m1, %e1 = aievec.load_bfp16 %b[%o1] : memref<1152xi8> -> vector<64xi8>, vector<8xi8>
    vector.transfer_write %m1, %w[%o0] {in_bounds = [true]} : vector<64xi8>, memref<1152xi8>
    scf.yield %w : memref<1152xi8>
  }
  return
}

// -----

// Each iteration stores the next 2 blocks in order, each through its own
// stream. They become one store stream started before the loop.
// CHECK-LABEL: func.func @store_stream
// CHECK: %[[A:.*]], %[[S:.*]], %[[N:.*]] = aievec.fifo_start %{{.*}}[%c0]
// CHECK: scf.for {{.*}} iter_args(%[[X:.*]] = %[[A]], %[[Y:.*]] = %[[S]], %[[Z:.*]] = %[[N]]) -> (!llvm.ptr, vector<32xi32>, i32)
// CHECK-NOT: aievec.fifo_start
// CHECK: %[[A1:.*]], %[[S1:.*]], %[[N1:.*]] = aievec.fifo_st_push_bfp16 %[[X]], %[[Y]], %[[Z]],
// CHECK: %[[A2:.*]], %[[S2:.*]], %[[N2:.*]] = aievec.fifo_st_push_bfp16 %[[A1]], %[[S1]], %[[N1]],
// CHECK: scf.yield %[[A2]], %[[S2]], %[[N2]]
func.func @store_stream(%b: memref<576xi8>, %m: vector<64xi8>, %e: vector<8xi8>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c72 = arith.constant 72 : index
  %c144 = arith.constant 144 : index
  scf.for %k = %c0 to %c4 step %c1 {
    %o0 = arith.muli %k, %c144 : index
    %a0, %s0, %n0 = aievec.fifo_start %b[%o0] : memref<576xi8> -> vector<32xi32>
    %x0:3 = aievec.fifo_st_push_bfp16 %a0, %s0, %n0, %m, %e : vector<32xi32>, vector<64xi8>, vector<8xi8> -> vector<32xi32>
    %o1 = arith.addi %o0, %c72 : index
    %a1, %s1, %n1 = aievec.fifo_start %b[%o1] : memref<576xi8> -> vector<32xi32>
    %x1:3 = aievec.fifo_st_push_bfp16 %a1, %s1, %n1, %m, %e : vector<32xi32>, vector<64xi8>, vector<8xi8> -> vector<32xi32>
  }
  return
}

// -----

// The blocks come out consecutive through a division and a remainder (as a
// block order other than the tiles' makes them): iteration k stores blocks
// 2k and 2k + 1.
// CHECK-LABEL: func.func @store_stream_div
// CHECK: aievec.fifo_start
// CHECK: scf.for {{.*}} -> (!llvm.ptr, vector<32xi32>, i32)
// CHECK-NOT: aievec.fifo_start
// CHECK-COUNT-2: aievec.fifo_st_push_bfp16
func.func @store_stream_div(%b: memref<576xi8>, %m: vector<64xi8>, %e: vector<8xi8>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c4 = arith.constant 4 : index
  %c72 = arith.constant 72 : index
  scf.for %k = %c0 to %c4 step %c1 {
    %hi = arith.divui %k, %c2 : index
    %lo = arith.remui %k, %c2 : index
    %h4 = arith.muli %hi, %c4 : index
    %l2 = arith.muli %lo, %c2 : index
    %blk = arith.addi %h4, %l2 : index
    %o0 = arith.muli %blk, %c72 : index
    %a0, %s0, %n0 = aievec.fifo_start %b[%o0] : memref<576xi8> -> vector<32xi32>
    %x0:3 = aievec.fifo_st_push_bfp16 %a0, %s0, %n0, %m, %e : vector<32xi32>, vector<64xi8>, vector<8xi8> -> vector<32xi32>
    %o1 = arith.addi %o0, %c72 : index
    %a1, %s1, %n1 = aievec.fifo_start %b[%o1] : memref<576xi8> -> vector<32xi32>
    %x1:3 = aievec.fifo_st_push_bfp16 %a1, %s1, %n1, %m, %e : vector<32xi32>, vector<64xi8>, vector<8xi8> -> vector<32xi32>
  }
  return
}

// -----

// The first block depends on an outer loop: a stream starts in each of its
// iterations, at the block the first inner iteration stores.
// CHECK-LABEL: func.func @store_outer
// CHECK: scf.for %[[J:.*]] =
// CHECK: %[[O:.*]] = arith.muli %[[J]], %c288
// CHECK: aievec.fifo_start %{{.*}}[%[[O]]]
// CHECK: scf.for {{.*}} -> (!llvm.ptr, vector<32xi32>, i32)
// CHECK-NOT: aievec.fifo_start
func.func @store_outer(%b: memref<576xi8>, %m: vector<64xi8>, %e: vector<8xi8>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c4 = arith.constant 4 : index
  %c72 = arith.constant 72 : index
  %c288 = arith.constant 288 : index
  scf.for %j = %c0 to %c2 step %c1 {
    %base = arith.muli %j, %c288 : index
    scf.for %k = %c0 to %c4 step %c1 {
      %ko = arith.muli %k, %c72 : index
      %o = arith.addi %base, %ko : index
      %a0, %s0, %n0 = aievec.fifo_start %b[%o] : memref<576xi8> -> vector<32xi32>
      %x0:3 = aievec.fifo_st_push_bfp16 %a0, %s0, %n0, %m, %e : vector<32xi32>, vector<64xi8>, vector<8xi8> -> vector<32xi32>
    }
  }
  return
}

// -----

// Each iteration stores 2 blocks but advances by 3: the stores stay.
// CHECK-LABEL: func.func @store_gaps
// CHECK: scf.for
// CHECK-COUNT-2: aievec.fifo_start
func.func @store_gaps(%b: memref<864xi8>, %m: vector<64xi8>, %e: vector<8xi8>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c72 = arith.constant 72 : index
  %c216 = arith.constant 216 : index
  scf.for %k = %c0 to %c4 step %c1 {
    %o0 = arith.muli %k, %c216 : index
    %a0, %s0, %n0 = aievec.fifo_start %b[%o0] : memref<864xi8> -> vector<32xi32>
    %x0:3 = aievec.fifo_st_push_bfp16 %a0, %s0, %n0, %m, %e : vector<32xi32>, vector<64xi8>, vector<8xi8> -> vector<32xi32>
    %o1 = arith.addi %o0, %c72 : index
    %a1, %s1, %n1 = aievec.fifo_start %b[%o1] : memref<864xi8> -> vector<32xi32>
    %x1:3 = aievec.fifo_st_push_bfp16 %a1, %s1, %n1, %m, %e : vector<32xi32>, vector<64xi8>, vector<8xi8> -> vector<32xi32>
  }
  return
}

// -----

// The stores go to two buffers, at offsets that would follow each other in
// one: they stay.
// CHECK-LABEL: func.func @store_two_buffers
// CHECK: scf.for {{.*}} step %c1 {
// CHECK-COUNT-2: aievec.fifo_start
func.func @store_two_buffers(%b: memref<576xi8>, %c: memref<576xi8>, %m: vector<64xi8>, %e: vector<8xi8>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c72 = arith.constant 72 : index
  %c144 = arith.constant 144 : index
  scf.for %k = %c0 to %c4 step %c1 {
    %o0 = arith.muli %k, %c144 : index
    %a0, %s0, %n0 = aievec.fifo_start %b[%o0] : memref<576xi8> -> vector<32xi32>
    %x0:3 = aievec.fifo_st_push_bfp16 %a0, %s0, %n0, %m, %e : vector<32xi32>, vector<64xi8>, vector<8xi8> -> vector<32xi32>
    %o1 = arith.addi %o0, %c72 : index
    %a1, %s1, %n1 = aievec.fifo_start %c[%o1] : memref<576xi8> -> vector<32xi32>
    %x1:3 = aievec.fifo_st_push_bfp16 %a1, %s1, %n1, %m, %e : vector<32xi32>, vector<64xi8>, vector<8xi8> -> vector<32xi32>
  }
  return
}

// -----

// A push in the loop continues another one's stream: the loop already has a
// stream, so its stores stay.
// CHECK-LABEL: func.func @store_chained
// CHECK: scf.for {{.*}} step %c1 {
// CHECK: aievec.fifo_start
// CHECK: aievec.fifo_st_push_bfp16
// CHECK: aievec.fifo_st_push_bfp16
func.func @store_chained(%b: memref<576xi8>, %m: vector<64xi8>, %e: vector<8xi8>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c144 = arith.constant 144 : index
  scf.for %k = %c0 to %c4 step %c1 {
    %o0 = arith.muli %k, %c144 : index
    %a0, %s0, %n0 = aievec.fifo_start %b[%o0] : memref<576xi8> -> vector<32xi32>
    %x0:3 = aievec.fifo_st_push_bfp16 %a0, %s0, %n0, %m, %e : vector<32xi32>, vector<64xi8>, vector<8xi8> -> vector<32xi32>
    %x1:3 = aievec.fifo_st_push_bfp16 %x0#0, %x0#1, %x0#2, %m, %e : vector<32xi32>, vector<64xi8>, vector<8xi8> -> vector<32xi32>
  }
  return
}

// -----

// Besides the single-block stores, the loop pushes through a stream of its
// own. A core has one store FIFO, so the stores stay.
// CHECK-LABEL: func.func @store_other_stream
// CHECK: scf.for {{.*}} step %c1 {
// CHECK-COUNT-2: aievec.fifo_start
func.func @store_other_stream(%b: memref<288xi8>, %c: memref<576xi8>, %m: vector<64xi8>, %e: vector<8xi8>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c72 = arith.constant 72 : index
  %c144 = arith.constant 144 : index
  scf.for %k = %c0 to %c4 step %c1 {
    %o0 = arith.muli %k, %c72 : index
    %a0, %s0, %n0 = aievec.fifo_start %b[%o0] : memref<288xi8> -> vector<32xi32>
    %x0:3 = aievec.fifo_st_push_bfp16 %a0, %s0, %n0, %m, %e : vector<32xi32>, vector<64xi8>, vector<8xi8> -> vector<32xi32>
    %o1 = arith.muli %k, %c144 : index
    %a1, %s1, %n1 = aievec.fifo_start %c[%o1] : memref<576xi8> -> vector<32xi32>
    %x1:3 = aievec.fifo_st_push_bfp16 %a1, %s1, %n1, %m, %e : vector<32xi32>, vector<64xi8>, vector<8xi8> -> vector<32xi32>
    %x2:3 = aievec.fifo_st_push_bfp16 %x1#0, %x1#1, %x1#2, %m, %e : vector<32xi32>, vector<64xi8>, vector<8xi8> -> vector<32xi32>
  }
  return
}

// -----

// Blocks from byte 8 on, 72 bytes apart: consecutive from the first one, so
// one stream, started at byte 8.
// CHECK-LABEL: func.func @stream_unaligned_start
// CHECK: aievec.fifo_start %{{.*}}[%c8]
// CHECK: scf.for {{.*}} iter_args
// CHECK-COUNT-2: aievec.fifo_ld_pop_bfp16
// CHECK-NOT: aievec.load_bfp16
func.func @stream_unaligned_start(%b: memref<584xi8>) {
  %out = memref.alloca() : memref<64xi8>
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c8 = arith.constant 8 : index
  %c80 = arith.constant 80 : index
  %c144 = arith.constant 144 : index
  scf.for %k = %c0 to %c4 step %c1 {
    %base = arith.muli %k, %c144 : index
    %o0 = arith.addi %base, %c8 : index
    %m0, %e0 = aievec.load_bfp16 %b[%o0] : memref<584xi8> -> vector<64xi8>, vector<8xi8>
    %o1 = arith.addi %base, %c80 : index
    %m1, %e1 = aievec.load_bfp16 %b[%o1] : memref<584xi8> -> vector<64xi8>, vector<8xi8>
    %x = arith.xori %m0, %m1 : vector<64xi8>
    vector.transfer_write %x, %out[%c0] {in_bounds = [true]} : vector<64xi8>, memref<64xi8>
  }
  return
}

// -----

// A store stream: each iteration stores one tile as the next block, its
// block index split into (pair, column) as a coalesced loop over 2-column
// tiles delinearizes it (floordivsi, and remsi made non-negative with a
// compare and a select). The stores become one stream started before the
// loop.
// CHECK-LABEL: func.func @store_floordiv
// CHECK: aievec.fifo_start
// CHECK: scf.for {{.*}} iter_args(
// CHECK-NOT: aievec.fifo_start
// CHECK: aievec.fifo_st_push_bfp16
func.func @store_floordiv(%b: memref<576xi8>, %x: vector<8x8xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c8 = arith.constant 8 : index
  %c72 = arith.constant 72 : index
  scf.for %i = %c0 to %c8 step %c1 {
    %p = arith.floordivsi %i, %c2 : index
    %r = arith.remsi %i, %c2 : index
    %neg = arith.cmpi slt, %r, %c0 : index
    %rp = arith.addi %r, %c2 : index
    %c = arith.select %neg, %rp, %r : index
    %p2 = arith.muli %p, %c2 : index
    %blk = arith.addi %p2, %c : index
    %o = arith.muli %blk, %c72 : index
    %m, %e = aievec.to_bfp16 %x : vector<8x8xf32> -> vector<64xi8>, vector<8xi8>
    %n, %s, %k = aievec.fifo_start %b[%o] : memref<576xi8> -> vector<32xi32>
    %n1, %s1, %k1 = aievec.fifo_st_push_bfp16 %n, %s, %k, %m, %e : vector<32xi32>, vector<64xi8>, vector<8xi8> -> vector<32xi32>
  }
  return
}
