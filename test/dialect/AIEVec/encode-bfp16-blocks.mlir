//===- encode-bfp16-blocks.mlir --------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt %s -split-input-file --optimize-aievec="aie-target=aie2p" | FileCheck %s

// aievec.encode_bfp16_blocks becomes a loop over its tiles: each is read (64
// values), converted and pushed as the next block of one store stream
// started at the given byte offset.
// CHECK-LABEL: func.func @encode_bf16
// CHECK-NOT: aievec.encode_bfp16_blocks
// CHECK: %[[F:.*]] = memref.collapse_shape
// CHECK: aievec.fifo_start %{{.*}}[%[[O:.*]]]
// CHECK: scf.for %[[I:.*]] = %c0 to %c64 step %c1 iter_args({{.*}}) -> (!llvm.ptr, vector<32xi32>, i32)
// CHECK: %[[AT:.*]] = arith.muli %[[I]], %c64
// CHECK: vector.transfer_read %[[F]][%[[AT]]]
// CHECK-SAME: vector<64xbf16>
// CHECK: vector.shape_cast {{.*}} to vector<8x8xbf16>
// CHECK: aievec.to_bfp16
// CHECK: aievec.fifo_st_push_bfp16
// CHECK-NOT: aievec.fifo_start
func.func @encode_bf16(%src: memref<64x8x8xbf16>, %dst: memref<9216xi8>, %o: index) {
  %c0 = arith.constant 0 : index
  aievec.encode_bfp16_blocks %src[%c0], %dst[%o] {blocks = 64 : i64} : memref<64x8x8xbf16>, memref<9216xi8>
  return
}

// -----

// f32 tiles are converted directly.
// CHECK-LABEL: func.func @encode_f32
// CHECK: aievec.fifo_start
// CHECK: scf.for {{.*}} = %c0 to %c2 step %c1
// CHECK: aievec.to_bfp16 {{.*}} : vector<8x8xf32>
// CHECK: aievec.fifo_st_push_bfp16
func.func @encode_f32(%src: memref<128xf32>, %dst: memref<144xi8>) {
  %c0 = arith.constant 0 : index
  aievec.encode_bfp16_blocks %src[%c0], %dst[%c0] {blocks = 2 : i64} : memref<128xf32>, memref<144xi8>
  return
}

// -----

// Part of the source: 4 tiles from value 128.
// CHECK-LABEL: func.func @encode_part
// CHECK: scf.for %[[I:.*]] = %c0 to %c4 step %c1
// CHECK: %[[M:.*]] = arith.muli %[[I]], %c64
// CHECK: %[[AT:.*]] = arith.addi %[[M]], %c128
// CHECK: vector.transfer_read %{{.*}}[%[[AT]]]
func.func @encode_part(%src: memref<512xbf16>, %dst: memref<288xi8>) {
  %c0 = arith.constant 0 : index
  %c128 = arith.constant 128 : index
  aievec.encode_bfp16_blocks %src[%c128], %dst[%c0] {blocks = 4 : i64} : memref<512xbf16>, memref<288xi8>
  return
}

// -----

// Runs of 2 tiles, 256 values apart: tile i is tile i mod 2 of run i / 2.
// The blocks are still consecutive in the destination: one stream.
// CHECK-LABEL: func.func @encode_runs
// CHECK: aievec.fifo_start %{{.*}}[%[[O:.*]]]
// CHECK: scf.for %[[I:.*]] = %c0 to %c8 step %c1 iter_args
// CHECK-DAG: %[[R:.*]] = arith.divui %[[I]], %c2
// CHECK-DAG: %[[T:.*]] = arith.remui %[[I]], %c2
// CHECK-DAG: %[[TV:.*]] = arith.muli %[[T]], %c64
// CHECK-DAG: %[[RV:.*]] = arith.muli %[[R]], %c256
// CHECK: %[[S:.*]] = arith.addi %[[RV]], %[[TV]]
// CHECK: %[[AT:.*]] = arith.addi %[[S]], %c64
// CHECK: vector.transfer_read %{{.*}}[%[[AT]]]
// CHECK: aievec.fifo_st_push_bfp16
func.func @encode_runs(%src: memref<2048xbf16>, %dst: memref<4608xi8>, %o: index) {
  %c64 = arith.constant 64 : index
  aievec.encode_bfp16_blocks %src[%c64], %dst[%o] {blocks = 4 : i64, inner = 2 : i64, stride = 256 : i64} : memref<2048xbf16>, memref<4608xi8>
  return
}

// -----

// Two ops on one destination, one after the other: a stream each.
// CHECK-LABEL: func.func @encode_twice
// CHECK: aievec.fifo_start %{{.*}}[%c0]
// CHECK: scf.for
// CHECK: aievec.fifo_start %{{.*}}[%c288]
// CHECK: scf.for
func.func @encode_twice(%a: memref<256xbf16>, %b: memref<256xbf16>, %dst: memref<576xi8>) {
  %c0 = arith.constant 0 : index
  %c288 = arith.constant 288 : index
  aievec.encode_bfp16_blocks %a[%c0], %dst[%c0] {blocks = 4 : i64} : memref<256xbf16>, memref<576xi8>
  aievec.encode_bfp16_blocks %b[%c0], %dst[%c288] {blocks = 4 : i64} : memref<256xbf16>, memref<576xi8>
  return
}

// -----

// The blocks need not start at a multiple of 72 bytes: one stream from byte 64.
// CHECK-LABEL: func.func @encode_offset_64
// CHECK: aievec.fifo_start %{{.*}}[%c64]
// CHECK: scf.for {{.*}} iter_args
// CHECK: aievec.fifo_st_push_bfp16
// CHECK-NOT: aievec.fifo_start
func.func @encode_offset_64(%src: memref<128xbf16>, %dst: memref<208xi8>) {
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  aievec.encode_bfp16_blocks %src[%c0], %dst[%c64] {blocks = 2 : i64} : memref<128xbf16>, memref<208xi8>
  return
}
