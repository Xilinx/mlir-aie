// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// AIE4 shuffles, explicit and matched from vector.transpose and
// vector.shuffle, compile with Peano to one vshuffle with the mode encoding.
// REQUIRES: peano_aie4
// RUN: rm -rf shuffle_aie4_peano && mkdir -p shuffle_aie4_peano
// RUN: aie-opt %s --convert-vector-to-aievec="aie-target=aie4" --canonicalize \
// RUN:   --convert-aievec-to-llvm="aie-target=aie4" --convert-to-llvm \
// RUN:   --reconcile-unrealized-casts \
// RUN:   | aie-translate --mlir-to-llvmir \
// RUN:   | %PEANO_INSTALL_DIR/bin/opt -S -O2 -mtriple=aie4 \
// RUN:   | %PEANO_INSTALL_DIR/bin/llc -O2 -mtriple=aie4 -mcpu=aie4b -filetype=obj -o shuffle_aie4_peano/out.o
// RUN: %PEANO_INSTALL_DIR/bin/llvm-objdump -d --no-show-raw-insn shuffle_aie4_peano/out.o | FileCheck %s

// CHECK-LABEL: <t32_4x4_f32>:
// CHECK-DAG: mova [[MODE:r[0-9]+]], #0x5a
// CHECK-DAG: vshuffle x0, [[SRC:x[0-9]+]], [[SRC]], [[MODE]]
func.func @t32_4x4_f32(%a: vector<16xf32>) -> vector<16xf32> {
  %0 = aievec.aie4.shuffle %a[mode = <t32_4x4>] : vector<16xf32>
  return %0 : vector<16xf32>
}

// CHECK-LABEL: <t32_2x16_hi_f32>:
// CHECK-DAG: mova [[MODE:r[0-9]+]], #0x43
// CHECK-DAG: vshuffle x0, {{x[0-9]+}}, {{x[0-9]+}}, [[MODE]]
func.func @t32_2x16_hi_f32(%a: vector<16xf32>, %b: vector<16xf32>) -> vector<16xf32> {
  %0 = aievec.aie4.shuffle %a, %b[mode = <t32_2x16_hi>] : vector<16xf32>
  return %0 : vector<16xf32>
}

// CHECK-LABEL: <transpose_i8>:
// CHECK-DAG: mova [[MODE:r[0-9]+]], #0x48
// CHECK-DAG: vshuffle x0, [[SRC:x[0-9]+]], [[SRC]], [[MODE]]
func.func @transpose_i8(%flat: vector<64xi8>) -> vector<64xi8> {
  %a = vector.shape_cast %flat : vector<64xi8> to vector<8x8xi8>
  %t = vector.transpose %a, [1, 0] : vector<8x8xi8> to vector<8x8xi8>
  %r = vector.shape_cast %t : vector<8x8xi8> to vector<64xi8>
  return %r : vector<64xi8>
}

// CHECK-LABEL: <interleave_lo_i32>:
// CHECK-DAG: mova [[MODE:r[0-9]+]], #0x42
// CHECK-DAG: vshuffle x0, {{x[0-9]+}}, {{x[0-9]+}}, [[MODE]]
func.func @interleave_lo_i32(%a: vector<16xi32>, %b: vector<16xi32>) -> vector<16xi32> {
  %0 = vector.shuffle %a, %b [0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23] : vector<16xi32>, vector<16xi32>
  return %0 : vector<16xi32>
}
