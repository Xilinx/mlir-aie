// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Mask lanes extracted at constant and dynamic positions, after logic on two
// native compare masks, compile with Peano. A 64-lane mask is read through its
// two i32 words, never as an <64 x i1> vector.
// REQUIRES: peano_aie4
// RUN: rm -rf mask_extract_aie4_peano && mkdir -p mask_extract_aie4_peano
// RUN: aie-opt %s --convert-vector-to-aievec="aie-target=aie4" \
// RUN:   --convert-aievec-to-llvm="aie-target=aie4" --convert-to-llvm \
// RUN:   --reconcile-unrealized-casts \
// RUN:   | aie-translate --mlir-to-llvmir \
// RUN:   | %PEANO_INSTALL_DIR/bin/opt -S -O2 -mtriple=aie4 -o mask_extract_aie4_peano/opt.ll
// RUN: FileCheck %s --check-prefix=IR --implicit-check-not='x i1>' < mask_extract_aie4_peano/opt.ll
// RUN: %PEANO_INSTALL_DIR/bin/llc -O2 -mtriple=aie4 -mcpu=aie4b -filetype=obj mask_extract_aie4_peano/opt.ll -o mask_extract_aie4_peano/out.o
// RUN: %PEANO_INSTALL_DIR/bin/llvm-objdump -d --no-show-raw-insn mask_extract_aie4_peano/out.o | FileCheck %s --check-prefix=ASM

// IR-LABEL: define { i1, i1 } @xor_i16x64(
// IR-COUNT-2: call { <64 x i16>, <2 x i32> } @llvm.aie4.vadd16.1024(
// IR: lshr i32
// IR: ret
// ASM-LABEL: <xor_i16x64>:
// ASM-COUNT-2: vlt.16
func.func @xor_i16x64(%a: vector<64xi16>, %b: vector<64xi16>, %c: vector<64xi16>, %i: index) -> (i1, i1) {
  %m = arith.cmpi slt, %a, %b : vector<64xi16>
  %n = arith.cmpi slt, %c, %b : vector<64xi16>
  %x = arith.xori %m, %n : vector<64xi1>
  %last = vector.extract %x[63] : i1 from vector<64xi1>
  %bit = vector.extract %x[%i] : i1 from vector<64xi1>
  return %last, %bit : i1, i1
}

// IR-LABEL: define { i1, i1 } @and_i8x64(
// IR-COUNT-2: call { <64 x i8>, <2 x i32> } @llvm.aie4.vadd8.512(
// IR: ret
// ASM-LABEL: <and_i8x64>:
// ASM-COUNT-2: vlt.8
func.func @and_i8x64(%a: vector<64xi8>, %b: vector<64xi8>, %c: vector<64xi8>, %i: index) -> (i1, i1) {
  %m = arith.cmpi slt, %a, %b : vector<64xi8>
  %n = arith.cmpi slt, %c, %b : vector<64xi8>
  %x = arith.andi %m, %n : vector<64xi1>
  %first = vector.extract %x[0] : i1 from vector<64xi1>
  %bit = vector.extract %x[%i] : i1 from vector<64xi1>
  return %first, %bit : i1, i1
}

// A 16-lane mask uses the low half of its i32 carrier.
// IR-LABEL: define i1 @dynamic_u32x16(
// IR: call { <16 x i32>, i32 } @llvm.aie4.vadd32.512(
// IR: and i32 {{.*}}, 65535
// IR: lshr i32
// ASM-LABEL: <dynamic_u32x16>:
// ASM: vlt.32 {{.*}}vaddsign0
func.func @dynamic_u32x16(%a: vector<16xi32>, %b: vector<16xi32>, %i: index) -> i1 {
  %m = arith.cmpi ult, %a, %b : vector<16xi32>
  %bit = vector.extract %m[%i] : i1 from vector<16xi1>
  return %bit : i1
}
