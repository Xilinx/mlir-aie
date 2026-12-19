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

// -----

// Two cores share x, in the memory of the first: the first writes both tiles
// and converts tile 0, the second converts tile 1. x is stored as blocks; the
// first core's writes push them, and both cores' reads load them.
// CHECK-LABEL: aie.device(npu2) @shared
// CHECK-NOT: sym_name = "x"
// CHECK: %[[XB:.*]] = aie.buffer({{.*}}) {sym_name = "x_bfp16"} : memref<144xi8>
// CHECK: aie.core
// CHECK: aievec.fifo_start %[[XB]]
// CHECK-COUNT-2: aievec.fifo_st_push_bfp16
// CHECK: aievec.load_bfp16 %[[XB]]
// CHECK: aie.core
// CHECK-NOT: aievec.to_bfp16
// CHECK: aievec.load_bfp16 %[[XB]]
aie.device(npu2) @shared {
  %t0 = aie.tile(0, 2)
  %t1 = aie.tile(0, 3)
  %x = aie.buffer(%t0) {sym_name = "x"} : memref<2x64xf32>
  %wb0 = aie.buffer(%t0) {sym_name = "wb0"} : memref<72xi8>
  %acc0 = aie.buffer(%t0) {sym_name = "acc0"} : memref<64xf32>
  %wb1 = aie.buffer(%t1) {sym_name = "wb1"} : memref<72xi8>
  %acc1 = aie.buffer(%t1) {sym_name = "acc1"} : memref<64xf32>
  %c0_ = aie.core(%t0) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %fz = arith.constant 0.0 : f32
    %v = arith.constant dense<1.0> : vector<64xf32>
    vector.transfer_write %v, %x[%c0, %c0] {in_bounds = [true]} : vector<64xf32>, memref<2x64xf32>
    vector.transfer_write %v, %x[%c1, %c0] {in_bounds = [true]} : vector<64xf32>, memref<2x64xf32>
    %wm, %we = aievec.load_bfp16 %wb0[%c0] : memref<72xi8> -> vector<64xi8>, vector<8xi8>
    %av = vector.transfer_read %acc0[%c0], %fz {in_bounds = [true]} : memref<64xf32>, vector<64xf32>
    %a = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
    %x0 = vector.transfer_read %x[%c0, %c0], %fz {in_bounds = [true]} : memref<2x64xf32>, vector<64xf32>
    %t = vector.shape_cast %x0 : vector<64xf32> to vector<8x8xf32>
    %m, %e = aievec.to_bfp16 %t : vector<8x8xf32> -> vector<64xi8>, vector<8xi8>
    %r = aievec.matmul_aie2p_bfp16 %m, %e, %wm, %we, %a : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
    %rv = vector.shape_cast %r : vector<8x8xf32> to vector<64xf32>
    vector.transfer_write %rv, %acc0[%c0] {in_bounds = [true]} : vector<64xf32>, memref<64xf32>
    aie.end
  }
  %c1_ = aie.core(%t1) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %fz = arith.constant 0.0 : f32
    %wm, %we = aievec.load_bfp16 %wb1[%c0] : memref<72xi8> -> vector<64xi8>, vector<8xi8>
    %av = vector.transfer_read %acc1[%c0], %fz {in_bounds = [true]} : memref<64xf32>, vector<64xf32>
    %a = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
    %x1 = vector.transfer_read %x[%c1, %c0], %fz {in_bounds = [true]} : memref<2x64xf32>, vector<64xf32>
    %t = vector.shape_cast %x1 : vector<64xf32> to vector<8x8xf32>
    %m, %e = aievec.to_bfp16 %t : vector<8x8xf32> -> vector<64xi8>, vector<8xi8>
    %r = aievec.matmul_aie2p_bfp16 %m, %e, %wm, %we, %a : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
    %rv = vector.shape_cast %r : vector<8x8xf32> to vector<64xf32>
    vector.transfer_write %rv, %acc1[%c0] {in_bounds = [true]} : vector<64xf32>, memref<64xf32>
    aie.end
  }
}

// -----

// Both cores write x, a tile each: each core's write pushes its block.
// CHECK-LABEL: aie.device(npu2) @shared_writers
// CHECK: %[[XB:.*]] = aie.buffer({{.*}}) {sym_name = "x_bfp16"} : memref<144xi8>
// CHECK: aie.core
// CHECK: aievec.fifo_start %[[XB]]
// CHECK: aievec.fifo_st_push_bfp16
// CHECK: aievec.load_bfp16 %[[XB]]
// CHECK: aie.core
// CHECK: aievec.fifo_start %[[XB]]
// CHECK: aievec.fifo_st_push_bfp16
// CHECK: aievec.load_bfp16 %[[XB]]
aie.device(npu2) @shared_writers {
  %t0 = aie.tile(0, 2)
  %t1 = aie.tile(0, 3)
  %x = aie.buffer(%t0) {sym_name = "x"} : memref<2x64xf32>
  %wb0 = aie.buffer(%t0) {sym_name = "wb0"} : memref<72xi8>
  %acc0 = aie.buffer(%t0) {sym_name = "acc0"} : memref<64xf32>
  %wb1 = aie.buffer(%t1) {sym_name = "wb1"} : memref<72xi8>
  %acc1 = aie.buffer(%t1) {sym_name = "acc1"} : memref<64xf32>
  %c0_ = aie.core(%t0) {
    %c0 = arith.constant 0 : index
    %fz = arith.constant 0.0 : f32
    %v = arith.constant dense<1.0> : vector<64xf32>
    vector.transfer_write %v, %x[%c0, %c0] {in_bounds = [true]} : vector<64xf32>, memref<2x64xf32>
    %wm, %we = aievec.load_bfp16 %wb0[%c0] : memref<72xi8> -> vector<64xi8>, vector<8xi8>
    %av = vector.transfer_read %acc0[%c0], %fz {in_bounds = [true]} : memref<64xf32>, vector<64xf32>
    %a = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
    %x0 = vector.transfer_read %x[%c0, %c0], %fz {in_bounds = [true]} : memref<2x64xf32>, vector<64xf32>
    %t = vector.shape_cast %x0 : vector<64xf32> to vector<8x8xf32>
    %m, %e = aievec.to_bfp16 %t : vector<8x8xf32> -> vector<64xi8>, vector<8xi8>
    %r = aievec.matmul_aie2p_bfp16 %m, %e, %wm, %we, %a : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
    %rv = vector.shape_cast %r : vector<8x8xf32> to vector<64xf32>
    vector.transfer_write %rv, %acc0[%c0] {in_bounds = [true]} : vector<64xf32>, memref<64xf32>
    aie.end
  }
  %c1_ = aie.core(%t1) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %fz = arith.constant 0.0 : f32
    %v = arith.constant dense<2.0> : vector<64xf32>
    vector.transfer_write %v, %x[%c1, %c0] {in_bounds = [true]} : vector<64xf32>, memref<2x64xf32>
    %wm, %we = aievec.load_bfp16 %wb1[%c0] : memref<72xi8> -> vector<64xi8>, vector<8xi8>
    %av = vector.transfer_read %acc1[%c0], %fz {in_bounds = [true]} : memref<64xf32>, vector<64xf32>
    %a = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
    %x1 = vector.transfer_read %x[%c1, %c0], %fz {in_bounds = [true]} : memref<2x64xf32>, vector<64xf32>
    %t = vector.shape_cast %x1 : vector<64xf32> to vector<8x8xf32>
    %m, %e = aievec.to_bfp16 %t : vector<8x8xf32> -> vector<64xi8>, vector<8xi8>
    %r = aievec.matmul_aie2p_bfp16 %m, %e, %wm, %we, %a : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
    %rv = vector.shape_cast %r : vector<8x8xf32> to vector<64xf32>
    vector.transfer_write %rv, %acc1[%c0] {in_bounds = [true]} : vector<64xf32>, memref<64xf32>
    aie.end
  }
}

// -----

// A DMA also moves x: x stays.
// CHECK-LABEL: aie.device(npu2) @dma_moves
// CHECK: sym_name = "x"
// CHECK-NOT: x_bfp16
aie.device(npu2) @dma_moves {
  %t0 = aie.tile(0, 2)
  %x = aie.buffer(%t0) {sym_name = "x"} : memref<64xf32>
  %wb0 = aie.buffer(%t0) {sym_name = "wb0"} : memref<72xi8>
  %acc0 = aie.buffer(%t0) {sym_name = "acc0"} : memref<64xf32>
  %l = aie.lock(%t0, 0) {init = 0 : i32}
  %c0_ = aie.core(%t0) {
    %c0 = arith.constant 0 : index
    %fz = arith.constant 0.0 : f32
    %v = arith.constant dense<1.0> : vector<64xf32>
    vector.transfer_write %v, %x[%c0] {in_bounds = [true]} : vector<64xf32>, memref<64xf32>
    %wm, %we = aievec.load_bfp16 %wb0[%c0] : memref<72xi8> -> vector<64xi8>, vector<8xi8>
    %av = vector.transfer_read %acc0[%c0], %fz {in_bounds = [true]} : memref<64xf32>, vector<64xf32>
    %a = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
    %x0 = vector.transfer_read %x[%c0], %fz {in_bounds = [true]} : memref<64xf32>, vector<64xf32>
    %t = vector.shape_cast %x0 : vector<64xf32> to vector<8x8xf32>
    %m, %e = aievec.to_bfp16 %t : vector<8x8xf32> -> vector<64xi8>, vector<8xi8>
    %r = aievec.matmul_aie2p_bfp16 %m, %e, %wm, %we, %a : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
    %rv = vector.shape_cast %r : vector<8x8xf32> to vector<64xf32>
    vector.transfer_write %rv, %acc0[%c0] {in_bounds = [true]} : vector<64xf32>, memref<64xf32>
    aie.end
  }
  %m = aie.mem(%t0) {
    %0 = aie.dma_start(MM2S, 0, ^bd, ^end)
  ^bd:
    aie.dma_bd(%x : memref<64xf32> offset = 0 len = 64)
    aie.next_bd ^end
  ^end:
    aie.end
  }
}

// -----

// The core writes x's tiles through a strided view at a run-time offset, as a
// loop over column blocks writes tiles (i, j) and (i + 2, j) of x: each
// tile is still whole and on its own place, so x is stored as blocks.
// CHECK-LABEL: aie.device(npu2) @strided_view_write
// CHECK: %[[XB:.*]] = aie.buffer({{.*}}) {sym_name = "x_bfp16"} : memref<288xi8>
// CHECK: scf.for
// CHECK-COUNT-2: aievec.fifo_st_push_bfp16
// CHECK: aievec.load_bfp16 %[[XB]]
aie.device(npu2) @strided_view_write {
  %t = aie.tile(0, 2)
  %x = aie.buffer(%t) {sym_name = "x"} : memref<256xf32>
  %wb = aie.buffer(%t) {sym_name = "wb"} : memref<72xi8>
  %acc = aie.buffer(%t) {sym_name = "acc"} : memref<64xf32>
  %c = aie.core(%t) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c64 = arith.constant 64 : index
    %fz = arith.constant 0.0 : f32
    %v = arith.constant dense<1.0> : vector<1x8x8xf32>
    scf.for %i = %c0 to %c2 step %c1 {
      %o = arith.muli %i, %c64 : index
      %xv = memref.reinterpret_cast %x to offset: [%o], sizes: [2, 8, 8], strides: [128, 8, 1] : memref<256xf32> to memref<2x8x8xf32, strided<[128, 8, 1], offset: ?>>
      vector.transfer_write %v, %xv[%c0, %c0, %c0] {in_bounds = [true, true, true]} : vector<1x8x8xf32>, memref<2x8x8xf32, strided<[128, 8, 1], offset: ?>>
      vector.transfer_write %v, %xv[%c1, %c0, %c0] {in_bounds = [true, true, true]} : vector<1x8x8xf32>, memref<2x8x8xf32, strided<[128, 8, 1], offset: ?>>
    }
    %wm, %we = aievec.load_bfp16 %wb[%c0] : memref<72xi8> -> vector<64xi8>, vector<8xi8>
    %av = vector.transfer_read %acc[%c0], %fz {in_bounds = [true]} : memref<64xf32>, vector<64xf32>
    %a = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
    %x0 = vector.transfer_read %x[%c64], %fz {in_bounds = [true]} : memref<256xf32>, vector<64xf32>
    %t0 = vector.shape_cast %x0 : vector<64xf32> to vector<8x8xf32>
    %m, %e = aievec.to_bfp16 %t0 : vector<8x8xf32> -> vector<64xi8>, vector<8xi8>
    %r = aievec.matmul_aie2p_bfp16 %m, %e, %wm, %we, %a : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
    %rv = vector.shape_cast %r : vector<8x8xf32> to vector<64xf32>
    vector.transfer_write %rv, %acc[%c0] {in_bounds = [true]} : vector<64xf32>, memref<64xf32>
    aie.end
  }
}

// -----

// The core writes x's tiles and passes x, as an unranked memref, to a function
// that views it and converts what it reads: x is stored as blocks, and the
// function takes them.
// CHECK-LABEL: aie.device(npu2) @unranked_arg
// CHECK: %[[XB:.*]] = aie.buffer({{.*}}) {sym_name = "x_bfp16"} : memref<144xi8>
// CHECK: func.func private @mm(%[[B:.*]]: memref<144xi8>
// CHECK: aievec.load_bfp16 %[[B]]
aie.device(npu2) @unranked_arg {
  %t = aie.tile(0, 2)
  %x = aie.buffer(%t) {sym_name = "x"} : memref<128xf32>
  %wb = aie.buffer(%t) {sym_name = "wb"} : memref<72xi8>
  %acc = aie.buffer(%t) {sym_name = "acc"} : memref<64xf32>
  func.func private @mm(%xs: memref<*xf32>, %w: memref<72xi8>, %a: memref<64xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %fz = arith.constant 0.0 : f32
    %xv = memref.reinterpret_cast %xs to offset: [0], sizes: [2, 64], strides: [64, 1] : memref<*xf32> to memref<2x64xf32, strided<[64, 1]>>
    %wm, %we = aievec.load_bfp16 %w[%c0] : memref<72xi8> -> vector<64xi8>, vector<8xi8>
    %av = vector.transfer_read %a[%c0], %fz {in_bounds = [true]} : memref<64xf32>, vector<64xf32>
    %am = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
    %x1 = vector.transfer_read %xv[%c1, %c0], %fz {in_bounds = [true]} : memref<2x64xf32, strided<[64, 1]>>, vector<64xf32>
    %t1 = vector.shape_cast %x1 : vector<64xf32> to vector<8x8xf32>
    %m, %e = aievec.to_bfp16 %t1 : vector<8x8xf32> -> vector<64xi8>, vector<8xi8>
    %r = aievec.matmul_aie2p_bfp16 %m, %e, %wm, %we, %am : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
    %rv = vector.shape_cast %r : vector<8x8xf32> to vector<64xf32>
    vector.transfer_write %rv, %a[%c0] {in_bounds = [true]} : vector<64xf32>, memref<64xf32>
    return
  }
  %c = aie.core(%t) {
    %c0 = arith.constant 0 : index
    %c64 = arith.constant 64 : index
    %v = arith.constant dense<1.0> : vector<64xf32>
    vector.transfer_write %v, %x[%c0] {in_bounds = [true]} : vector<64xf32>, memref<128xf32>
    vector.transfer_write %v, %x[%c64] {in_bounds = [true]} : vector<64xf32>, memref<128xf32>
    %xu = memref.cast %x : memref<128xf32> to memref<*xf32>
    func.call @mm(%xu, %wb, %acc) : (memref<*xf32>, memref<72xi8>, memref<64xf32>) -> ()
    aie.end
  }
}

// -----
// As @shared, but the first core also has an integer SRS that rounds: it runs
// with positive_inf, the second core (a bfp16 matmul) with conv_even. Moved
// to the first core's writes, the conversions would round as positive_inf,
// and the first core's SRS would switch to conv_even: x stays.
// CHECK-LABEL: aie.device(npu2) @shared_rounds_differently
// CHECK: sym_name = "x"
// CHECK-NOT: x_bfp16
aie.device(npu2) @shared_rounds_differently {
  %t0 = aie.tile(0, 2)
  %t1 = aie.tile(0, 3)
  %x = aie.buffer(%t0) {sym_name = "x"} : memref<2x64xf32>
  %q = aie.buffer(%t0) {sym_name = "q"} : memref<16xi8>
  %wb1 = aie.buffer(%t1) {sym_name = "wb1"} : memref<72xi8>
  %acc1 = aie.buffer(%t1) {sym_name = "acc1"} : memref<64xf32>
  %c0_ = aie.core(%t0) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c3 = arith.constant 3 : i32
    %v = arith.constant dense<1.0> : vector<64xf32>
    vector.transfer_write %v, %x[%c0, %c0] {in_bounds = [true]} : vector<64xf32>, memref<2x64xf32>
    vector.transfer_write %v, %x[%c1, %c0] {in_bounds = [true]} : vector<64xf32>, memref<2x64xf32>
    %i = arith.constant dense<100> : vector<16xi32>
    %s = aievec.srs %i, %c3 : vector<16xi32>, i32, vector<16xi8>
    vector.transfer_write %s, %q[%c0] {in_bounds = [true]} : vector<16xi8>, memref<16xi8>
    aie.end
  }
  %c1_ = aie.core(%t1) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %fz = arith.constant 0.0 : f32
    %wm, %we = aievec.load_bfp16 %wb1[%c0] : memref<72xi8> -> vector<64xi8>, vector<8xi8>
    %av = vector.transfer_read %acc1[%c0], %fz {in_bounds = [true]} : memref<64xf32>, vector<64xf32>
    %a = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
    %x0 = vector.transfer_read %x[%c0, %c0], %fz {in_bounds = [true]} : memref<2x64xf32>, vector<64xf32>
    %t0v = vector.shape_cast %x0 : vector<64xf32> to vector<8x8xf32>
    %m0, %e0 = aievec.to_bfp16 %t0v : vector<8x8xf32> -> vector<64xi8>, vector<8xi8>
    %r0 = aievec.matmul_aie2p_bfp16 %m0, %e0, %wm, %we, %a : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
    %x1 = vector.transfer_read %x[%c1, %c0], %fz {in_bounds = [true]} : memref<2x64xf32>, vector<64xf32>
    %t1v = vector.shape_cast %x1 : vector<64xf32> to vector<8x8xf32>
    %m1, %e1 = aievec.to_bfp16 %t1v : vector<8x8xf32> -> vector<64xi8>, vector<8xi8>
    %r1 = aievec.matmul_aie2p_bfp16 %m1, %e1, %wm, %we, %r0 : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
    %rv = vector.shape_cast %r1 : vector<8x8xf32> to vector<64xf32>
    vector.transfer_write %rv, %acc1[%c0] {in_bounds = [true]} : vector<64xf32>, memref<64xf32>
    aie.end
  }
}
