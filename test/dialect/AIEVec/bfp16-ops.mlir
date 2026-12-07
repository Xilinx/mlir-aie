//===- bfp16-ops.mlir ------------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt %s | aie-opt | FileCheck %s

// CHECK-LABEL: func.func @convert_and_multiply
// CHECK: aievec.to_bfp16 %{{.*}} : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
// CHECK: aievec.to_bfp16 %{{.*}} transpose : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
// CHECK: aievec.to_bfp16 %{{.*}} : vector<4x8xbf16> -> vector<64xi8>, vector<8xi8>
// CHECK: aievec.to_bfp16 %{{.*}} transpose : vector<8x4xbf16> -> vector<64xi8>, vector<8xi8>
// CHECK: aievec.matmul_aie2p_bfp16 {{.*}} into vector<8x8xf32>
// CHECK: aievec.matmul_aie2p_bfp16 {{.*}} into vector<4x8xf32>
func.func @convert_and_multiply(%a: vector<8x8xbf16>, %b: vector<8x8xbf16>,
                                %c: vector<4x8xbf16>, %d: vector<8x4xbf16>,
                                %acc8: vector<8x8xf32>, %acc4: vector<4x8xf32>)
    -> (vector<8x8xf32>, vector<4x8xf32>) {
  %am, %ae = aievec.to_bfp16 %a : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
  %bm, %be = aievec.to_bfp16 %b transpose : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
  %cm, %ce = aievec.to_bfp16 %c : vector<4x8xbf16> -> vector<64xi8>, vector<8xi8>
  %dm, %de = aievec.to_bfp16 %d transpose : vector<8x4xbf16> -> vector<64xi8>, vector<8xi8>
  %r8 = aievec.matmul_aie2p_bfp16 %am, %ae, %bm, %be, %acc8 : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
  %r4 = aievec.matmul_aie2p_bfp16 %cm, %ce, %bm, %be, %acc4 : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<4x8xf32>
  return %r8, %r4 : vector<8x8xf32>, vector<4x8xf32>
}

// CHECK-LABEL: func.func @convert_f32
// CHECK: aievec.to_bfp16 %{{.*}} : vector<8x8xf32> -> vector<64xi8>, vector<8xi8>
// CHECK: aievec.to_bfp16 %{{.*}} : vector<4x8xf32> -> vector<64xi8>, vector<8xi8>
func.func @convert_f32(%a: vector<8x8xf32>, %c: vector<4x8xf32>)
    -> (vector<64xi8>, vector<64xi8>) {
  %am, %ae = aievec.to_bfp16 %a : vector<8x8xf32> -> vector<64xi8>, vector<8xi8>
  %cm, %ce = aievec.to_bfp16 %c : vector<4x8xf32> -> vector<64xi8>, vector<8xi8>
  return %am, %cm : vector<64xi8>, vector<64xi8>
}

// CHECK-LABEL: func.func @blocks
// CHECK: aievec.load_bfp16 %{{.*}}[%{{.*}}] : memref<576xi8> -> vector<64xi8>, vector<8xi8>
// CHECK: aievec.fifo_start %{{.*}}[%{{.*}}] : memref<576xi8> -> vector<32xi32>
// CHECK: aievec.fifo_ld_pop_bfp16 %{{.*}}, %{{.*}}, %{{.*}} : vector<32xi32> -> vector<32xi32>, vector<64xi8>, vector<8xi8>
// CHECK: aievec.fifo_ld_pop_bfp16 %{{.*}}, %{{.*}}, %{{.*}} no_fill : vector<32xi32> -> vector<32xi32>, vector<64xi8>, vector<8xi8>
// CHECK: aievec.fifo_start %{{.*}}[%{{.*}}] : memref<576xi8> -> vector<32xi32>
// CHECK: aievec.fifo_st_push_bfp16 %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : vector<32xi32>, vector<64xi8>, vector<8xi8> -> vector<32xi32>
func.func @blocks(%b: memref<576xi8>, %o: index) -> (vector<64xi8>, vector<64xi8>) {
  %m0, %e0 = aievec.load_bfp16 %b[%o] : memref<576xi8> -> vector<64xi8>, vector<8xi8>
  %a, %s, %n = aievec.fifo_start %b[%o] : memref<576xi8> -> vector<32xi32>
  %a1, %s1, %n1, %m1, %e1 = aievec.fifo_ld_pop_bfp16 %a, %s, %n : vector<32xi32> -> vector<32xi32>, vector<64xi8>, vector<8xi8>
  %a2, %s2, %n2, %m2, %e2 = aievec.fifo_ld_pop_bfp16 %a1, %s1, %n1 no_fill : vector<32xi32> -> vector<32xi32>, vector<64xi8>, vector<8xi8>
  %w, %ws, %wn = aievec.fifo_start %b[%o] : memref<576xi8> -> vector<32xi32>
  %w1, %ws1, %wn1 = aievec.fifo_st_push_bfp16 %w, %ws, %wn, %m0, %e0 : vector<32xi32>, vector<64xi8>, vector<8xi8> -> vector<32xi32>
  return %m1, %m2 : vector<64xi8>, vector<64xi8>
}

// A stream's address is a pointer, which loops and functions pass along.
// CHECK-LABEL: func.func @stream_through_loop
// CHECK-SAME: %{{.*}}: !llvm.ptr
// CHECK: scf.for {{.*}} -> (!llvm.ptr, vector<32xi32>, i32)
// CHECK: aievec.fifo_st_push_bfp16
func.func @stream_through_loop(%a: !llvm.ptr, %s: vector<32xi32>, %n: i32, %m: vector<64xi8>, %e: vector<8xi8>) -> !llvm.ptr {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %r:3 = scf.for %i = %c0 to %c4 step %c1 iter_args(%x = %a, %y = %s, %z = %n) -> (!llvm.ptr, vector<32xi32>, i32) {
    %a1, %s1, %n1 = aievec.fifo_st_push_bfp16 %x, %y, %z, %m, %e : vector<32xi32>, vector<64xi8>, vector<8xi8> -> vector<32xi32>
    scf.yield %a1, %s1, %n1 : !llvm.ptr, vector<32xi32>, i32
  }
  return %r#0 : !llvm.ptr
}

// CHECK-LABEL: func.func @encode_blocks
// CHECK: aievec.encode_bfp16_blocks %{{.*}}[%{{.*}}], %{{.*}}[%{{.*}}] {blocks = 64 : i64} : memref<64x8x8xbf16>, memref<4608xi8>
// CHECK: aievec.encode_bfp16_blocks %{{.*}}[%{{.*}}], %{{.*}}[%{{.*}}] {blocks = 2 : i64, inner = 2 : i64, stride = 256 : i64} : memref<2048xf32>, memref<4608xi8>
func.func @encode_blocks(%a: memref<64x8x8xbf16>, %b: memref<2048xf32>, %d: memref<4608xi8>, %o: index) {
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  aievec.encode_bfp16_blocks %a[%c0], %d[%c0] {blocks = 64 : i64} : memref<64x8x8xbf16>, memref<4608xi8>
  aievec.encode_bfp16_blocks %b[%c64], %d[%o] {blocks = 2 : i64, inner = 2 : i64, stride = 256 : i64} : memref<2048xf32>, memref<4608xi8>
  return
}
