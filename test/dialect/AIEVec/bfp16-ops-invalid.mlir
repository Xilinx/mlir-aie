//===- bfp16-ops-invalid.mlir ----------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt %s -split-input-file -verify-diagnostics

func.func @rows_not_8_values(%a: vector<8x4xbf16>) {
  // expected-error @+1 {{expects a tile of 8 or 4 rows of 8 values, got 8x4}}
  %m, %e = aievec.to_bfp16 %a : vector<8x4xbf16> -> vector<64xi8>, vector<8xi8>
  return
}

// -----

func.func @two_rows(%a: vector<8x2xbf16>) {
  // expected-error @+1 {{expects a tile of 8 or 4 rows of 8 values, got 2x8}}
  %m, %e = aievec.to_bfp16 %a transpose : vector<8x2xbf16> -> vector<64xi8>, vector<8xi8>
  return
}

// -----

// No shuffle transposes an 8x8 f32 tile.
func.func @transposed_f32(%a: vector<8x8xf32>) {
  // expected-error @+1 {{cannot transpose a 8x8 'f32' tile}}
  %m, %e = aievec.to_bfp16 %a transpose : vector<8x8xf32> -> vector<64xi8>, vector<8xi8>
  return
}

// -----

func.func @matmul_tensor_acc(%m: vector<64xi8>, %e: vector<8xi8>, %acc: tensor<8x8xf32>) -> tensor<8x8xf32> {
  // expected-error @+1 {{must be vector of shape <8x8> of 32-bit float or vector of shape <4x8> of 32-bit float}}
  %r = aievec.matmul_aie2p_bfp16 %m, %e, %m, %e, %acc : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into tensor<8x8xf32>
  return %r : tensor<8x8xf32>
}

// -----

func.func @integer_address(%a: i32, %s: vector<32xi32>, %n: i32) {
  // expected-error @+1 {{operand #0 must be LLVM pointer in address space 0}}
  %r:5 = "aievec.fifo_ld_pop_bfp16"(%a, %s, %n) : (i32, vector<32xi32>, i32) -> (i32, vector<32xi32>, i32, vector<64xi8>, vector<8xi8>)
  return
}

// -----

func.func @encode_strided_source(%a: memref<8x64xbf16, strided<[128, 1]>>, %d: memref<576xi8>) {
  %c0 = arith.constant 0 : index
  // expected-error @+1 {{expects a source of static shape with contiguous values}}
  aievec.encode_bfp16_blocks %a[%c0], %d[%c0] {blocks = 8 : i64} : memref<8x64xbf16, strided<[128, 1]>>, memref<576xi8>
  return
}

// -----

func.func @encode_past_source(%a: memref<512xbf16>, %d: memref<4608xi8>) {
  %c64 = arith.constant 64 : index
  %c0 = arith.constant 0 : index
  // expected-error @+1 {{reads past the source: values from 64, 512 of them, of 512}}
  aievec.encode_bfp16_blocks %a[%c64], %d[%c0] {blocks = 8 : i64} : memref<512xbf16>, memref<4608xi8>
  return
}

// -----

func.func @encode_runs_past_source(%a: memref<512xbf16>, %d: memref<4608xi8>) {
  %c0 = arith.constant 0 : index
  // expected-error @+1 {{reads past the source: values from 0, 640 of them, of 512}}
  aievec.encode_bfp16_blocks %a[%c0], %d[%c0] {blocks = 2 : i64, inner = 2 : i64, stride = 512 : i64} : memref<512xbf16>, memref<4608xi8>
  return
}

// -----

func.func @encode_past_dest(%a: memref<512xbf16>, %d: memref<576xi8>) {
  %c0 = arith.constant 0 : index
  %c72 = arith.constant 72 : index
  // expected-error @+1 {{writes past the destination: bytes from 72, 576 of them, of 576}}
  aievec.encode_bfp16_blocks %a[%c0], %d[%c72] {blocks = 8 : i64} : memref<512xbf16>, memref<576xi8>
  return
}

// -----

func.func @encode_no_blocks(%a: memref<512xbf16>, %d: memref<576xi8>) {
  %c0 = arith.constant 0 : index
  // expected-error @+1 {{attribute 'blocks' failed to satisfy constraint}}
  aievec.encode_bfp16_blocks %a[%c0], %d[%c0] {blocks = 0 : i64} : memref<512xbf16>, memref<576xi8>
  return
}

// -----

func.func @encode_overflow(%a: memref<512xbf16>, %d: memref<576xi8>) {
  %c0 = arith.constant 0 : index
  // expected-error @+1 {{spans more values or bytes than an index holds}}
  aievec.encode_bfp16_blocks %a[%c0], %d[%c0] {blocks = 2 : i64, stride = 9223372036854775807 : i64} : memref<512xbf16>, memref<576xi8>
  return
}

// -----

func.func @encode_from_overflow(%a: memref<512xbf16>, %d: memref<576xi8>) {
  %big = arith.constant 9223372036854775807 : index
  %c0 = arith.constant 0 : index
  // expected-error @+1 {{reads past the source}}
  aievec.encode_bfp16_blocks %a[%big], %d[%c0] {blocks = 1 : i64} : memref<512xbf16>, memref<576xi8>
  return
}

// -----

func.func @encode_offset_overflow(%a: memref<512xbf16>, %d: memref<576xi8>) {
  %big = arith.constant 9223372036854775807 : index
  %c0 = arith.constant 0 : index
  // expected-error @+1 {{writes past the destination}}
  aievec.encode_bfp16_blocks %a[%c0], %d[%big] {blocks = 1 : i64} : memref<512xbf16>, memref<576xi8>
  return
}

// -----

func.func @encode_dest_layout(%a: memref<512xbf16>, %d: memref<576xi8, strided<[1], offset: 8>>) {
  %c0 = arith.constant 0 : index
  // expected-error @+1 {{expects a destination with an identity layout}}
  aievec.encode_bfp16_blocks %a[%c0], %d[%c0] {blocks = 1 : i64} : memref<512xbf16>, memref<576xi8, strided<[1], offset: 8>>
  return
}
