//===- store-bfp16-blocks.mlir ----------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt %s -split-input-file --optimize-aievec="aie-target=aie2p" | FileCheck %s

// The core writes the two tiles of x whole and only converts what it reads
// of them: x is stored as blocks, the writes as one store stream, and the
// reads load the blocks.
// CHECK-LABEL: aie.device(npu2) @stored
// CHECK-NOT: sym_name = "x"
// CHECK: %[[XB:.*]] = aie.buffer({{.*}}) {sym_name = "x_bfp16"} : memref<144xi8>
// CHECK: %[[A:.*]], %[[S:.*]], %[[N:.*]] = aievec.fifo_start %[[XB]]
// CHECK: %[[A1:.*]], %[[S1:.*]], %[[N1:.*]] = aievec.fifo_st_push_bfp16 %[[A]], %[[S]], %[[N]]
// CHECK: aievec.fifo_st_push_bfp16 %[[A1]], %[[S1]], %[[N1]]
// CHECK-COUNT-2: aievec.load_bfp16 %[[XB]]
aie.device(npu2) @stored {
  %t = aie.tile(0, 2)
  %x = aie.buffer(%t) {sym_name = "x"} : memref<2x64xbf16>
  %wb = aie.buffer(%t) {sym_name = "wb"} : memref<72xi8>
  %acc = aie.buffer(%t) {sym_name = "acc"} : memref<64xf32>
  %c = aie.core(%t) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %bz = arith.constant 0.0 : bf16
    %fz = arith.constant 0.0 : f32
    %v = arith.constant dense<1.0> : vector<64xbf16>
    vector.transfer_write %v, %x[%c0, %c0] {in_bounds = [true]} : vector<64xbf16>, memref<2x64xbf16>
    vector.transfer_write %v, %x[%c1, %c0] {in_bounds = [true]} : vector<64xbf16>, memref<2x64xbf16>
    %wm, %we = aievec.load_bfp16 %wb[%c0] : memref<72xi8> -> vector<64xi8>, vector<8xi8>
    %av = vector.transfer_read %acc[%c0], %fz {in_bounds = [true]} : memref<64xf32>, vector<64xf32>
    %a = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
    %x0 = vector.transfer_read %x[%c0, %c0], %bz {in_bounds = [true]} : memref<2x64xbf16>, vector<64xbf16>
    %t0 = vector.shape_cast %x0 : vector<64xbf16> to vector<8x8xbf16>
    %m0, %e0 = aievec.to_bfp16 %t0 : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
    %r0 = aievec.matmul_aie2p_bfp16 %m0, %e0, %wm, %we, %a : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
    %x1 = vector.transfer_read %x[%c1, %c0], %bz {in_bounds = [true]} : memref<2x64xbf16>, vector<64xbf16>
    %t1 = vector.shape_cast %x1 : vector<64xbf16> to vector<8x8xbf16>
    %m1, %e1 = aievec.to_bfp16 %t1 : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
    %r1 = aievec.matmul_aie2p_bfp16 %m1, %e1, %wm, %we, %r0 : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
    %rv = vector.shape_cast %r1 : vector<8x8xf32> to vector<64xf32>
    vector.transfer_write %rv, %acc[%c0] {in_bounds = [true]} : vector<64xf32>, memref<64xf32>
    aie.end
  }
}

// -----

// A read of x is also used as bf16 values: x stays.
// CHECK-LABEL: aie.device(npu2) @read_unconverted
// CHECK: sym_name = "x"
// CHECK-NOT: x_bfp16
aie.device(npu2) @read_unconverted {
  %t = aie.tile(0, 2)
  %x = aie.buffer(%t) {sym_name = "x"} : memref<64xbf16>
  %y = aie.buffer(%t) {sym_name = "y"} : memref<64xbf16>
  %wb = aie.buffer(%t) {sym_name = "wb"} : memref<72xi8>
  %acc = aie.buffer(%t) {sym_name = "acc"} : memref<64xf32>
  %c = aie.core(%t) {
    %c0 = arith.constant 0 : index
    %bz = arith.constant 0.0 : bf16
    %fz = arith.constant 0.0 : f32
    %v = arith.constant dense<1.0> : vector<64xbf16>
    vector.transfer_write %v, %x[%c0] {in_bounds = [true]} : vector<64xbf16>, memref<64xbf16>
    %wm, %we = aievec.load_bfp16 %wb[%c0] : memref<72xi8> -> vector<64xi8>, vector<8xi8>
    %av = vector.transfer_read %acc[%c0], %fz {in_bounds = [true]} : memref<64xf32>, vector<64xf32>
    %a = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
    %x0 = vector.transfer_read %x[%c0], %bz {in_bounds = [true]} : memref<64xbf16>, vector<64xbf16>
    %t0 = vector.shape_cast %x0 : vector<64xbf16> to vector<8x8xbf16>
    %m0, %e0 = aievec.to_bfp16 %t0 : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
    %r0 = aievec.matmul_aie2p_bfp16 %m0, %e0, %wm, %we, %a : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
    %rv = vector.shape_cast %r0 : vector<8x8xf32> to vector<64xf32>
    vector.transfer_write %rv, %acc[%c0] {in_bounds = [true]} : vector<64xf32>, memref<64xf32>
    vector.transfer_write %x0, %y[%c0] {in_bounds = [true]} : vector<64xbf16>, memref<64xbf16>
    aie.end
  }
}

// -----

// The second write is to tile 1 of a view that starts at tile 1, which is
// tile 2 of x: its block is stored on its own, at byte 144, not after the
// first write's.
// CHECK-LABEL: aie.device(npu2) @view_write
// CHECK: %[[XB:.*]] = aie.buffer({{.*}}) {sym_name = "x_bfp16"} : memref<216xi8>
// CHECK-DAG: %[[C0:.*]] = arith.constant 0 : index
// CHECK-DAG: %[[C144:.*]] = arith.constant 144 : index
// CHECK: aievec.fifo_start %[[XB]][%[[C0]]]
// CHECK: aievec.fifo_st_push_bfp16
// CHECK: aievec.fifo_start %[[XB]][%[[C144]]]
// CHECK: aievec.fifo_st_push_bfp16
aie.device(npu2) @view_write {
  %t = aie.tile(0, 2)
  %x = aie.buffer(%t) {sym_name = "x"} : memref<3x64xbf16>
  %wb = aie.buffer(%t) {sym_name = "wb"} : memref<72xi8>
  %acc = aie.buffer(%t) {sym_name = "acc"} : memref<64xf32>
  %c = aie.core(%t) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %bz = arith.constant 0.0 : bf16
    %fz = arith.constant 0.0 : f32
    %v = arith.constant dense<1.0> : vector<64xbf16>
    %sv = memref.subview %x[1, 0] [2, 64] [1, 1] : memref<3x64xbf16> to memref<2x64xbf16, strided<[64, 1], offset: 64>>
    vector.transfer_write %v, %x[%c0, %c0] {in_bounds = [true]} : vector<64xbf16>, memref<3x64xbf16>
    vector.transfer_write %v, %sv[%c1, %c0] {in_bounds = [true]} : vector<64xbf16>, memref<2x64xbf16, strided<[64, 1], offset: 64>>
    %wm, %we = aievec.load_bfp16 %wb[%c0] : memref<72xi8> -> vector<64xi8>, vector<8xi8>
    %av = vector.transfer_read %acc[%c0], %fz {in_bounds = [true]} : memref<64xf32>, vector<64xf32>
    %a = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
    %x2 = vector.transfer_read %x[%c2, %c0], %bz {in_bounds = [true]} : memref<3x64xbf16>, vector<64xbf16>
    %t2 = vector.shape_cast %x2 : vector<64xbf16> to vector<8x8xbf16>
    %m2, %e2 = aievec.to_bfp16 %t2 : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
    %r2 = aievec.matmul_aie2p_bfp16 %m2, %e2, %wm, %we, %a : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
    %rv = vector.shape_cast %r2 : vector<8x8xf32> to vector<64xf32>
    vector.transfer_write %rv, %acc[%c0] {in_bounds = [true]} : vector<64xf32>, memref<64xf32>
    aie.end
  }
}
