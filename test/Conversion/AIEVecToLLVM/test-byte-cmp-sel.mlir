//===- test-byte-cmp-sel.mlir ----------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt %s -split-input-file --convert-vector-to-aievec="aie-target=aie2p" --convert-aievec-to-llvm="aie-target=aie2p" | FileCheck %s
// RUN: aie-opt %s -split-input-file --convert-vector-to-aievec="aie-target=aie2" --convert-aievec-to-llvm="aie-target=aie2" | FileCheck %s

// Compares and selects of bytes use the 8-bit vmax.lt / vmin.ge and vsel8,
// whose lane masks are 64 bits (v2i32). 32 bytes are padded to a register,
// and their mask is the low 32 bits of the register's. A constant condition
// is a constant mask. (The scalar conversions of masks and their casts lower
// with the rest of the core code.)

// CHECK-LABEL: func.func @cmpi_select_v64i8
// CHECK-NOT: aievec
// CHECK: xllvm.intr.{{aie2p?}}.vmax.lt8
// CHECK: xllvm.intr.{{aie2p?}}.vsel8
// CHECK: return
func.func @cmpi_select_v64i8(%a: vector<64xi8>, %b: vector<64xi8>,
                             %x: vector<64xi8>, %y: vector<64xi8>) -> vector<64xi8> {
  %c = arith.cmpi slt, %a, %b : vector<64xi8>
  %0 = arith.select %c, %x, %y : vector<64xi1>, vector<64xi8>
  return %0 : vector<64xi8>
}

// -----

// A signed greater-than is a signed less-than with the operands swapped.
// CHECK-LABEL: func.func @cmpi_sgt_select_v64i8
// CHECK-SAME: %[[A:[^:]*]]: vector<64xi8>, %[[B:[^:]*]]: vector<64xi8>
// CHECK: %[[SIGN:.*]] = llvm.mlir.constant(1 : i32) : i32
// CHECK: xllvm.intr.{{aie2p?}}.vmax.lt8"(%[[B]], %[[A]], %[[SIGN]])
// CHECK: xllvm.intr.{{aie2p?}}.vsel8
func.func @cmpi_sgt_select_v64i8(%a: vector<64xi8>, %b: vector<64xi8>,
                                 %x: vector<64xi8>, %y: vector<64xi8>) -> vector<64xi8> {
  %c = arith.cmpi sgt, %a, %b : vector<64xi8>
  %0 = arith.select %c, %x, %y : vector<64xi1>, vector<64xi8>
  return %0 : vector<64xi8>
}

// -----

// CHECK-LABEL: func.func @cmpi_select_v32i8
// CHECK-NOT: aievec
// CHECK-DAG: xllvm.intr.{{aie2p?}}.vmin.ge8
// CHECK-DAG: arith.trunci %{{.*}} : i64 to i32
// CHECK-DAG: arith.extui %{{.*}} : i32 to i64
// CHECK: xllvm.intr.{{aie2p?}}.vsel8
// CHECK: return
func.func @cmpi_select_v32i8(%a: vector<32xi8>, %b: vector<32xi8>,
                             %x: vector<32xi8>, %y: vector<32xi8>) -> vector<32xi8> {
  %c = arith.cmpi uge, %a, %b : vector<32xi8>
  %0 = arith.select %c, %x, %y : vector<32xi1>, vector<32xi8>
  return %0 : vector<32xi8>
}

// -----

// A compare of 32 bytes choosing between bf16 lanes: its mask's low 32 bits.
// CHECK-LABEL: func.func @cmpi_v32i8_select_v32bf16
// CHECK-NOT: aievec
// CHECK: llvm.sub %{{.*}}, %{{.*}} : vector<64xi8>
// CHECK: xllvm.intr.{{aie2p?}}.vmin.ge8
// CHECK-NOT: xllvm.intr.{{aie2p?}}.vmin.ge8
// CHECK: %[[M:.*]] = arith.trunci %{{.*}} : i64 to i32
// CHECK: xllvm.intr.{{aie2p?}}.vsel16"(%{{.*}}, %{{.*}}, %[[M]])
// CHECK: return
func.func @cmpi_v32i8_select_v32bf16(%s: vector<32xi8>, %x: vector<32xbf16>,
                                     %y: vector<32xbf16>) -> vector<32xbf16> {
  %m1 = arith.constant dense<-1> : vector<32xi8>
  %c = arith.cmpi eq, %s, %m1 : vector<32xi8>
  %0 = arith.select %c, %x, %y : vector<32xi1>, vector<32xbf16>
  return %0 : vector<32xbf16>
}

// -----

// CHECK-LABEL: func.func @select_constant_mask_v32i16
// CHECK: %[[M:.*]] = arith.constant 1431655765 : i32
// CHECK: xllvm.intr.{{aie2p?}}.vsel16"(%{{.*}}, %{{.*}}, %[[M]])
// CHECK: return
func.func @select_constant_mask_v32i16(%x: vector<32xi16>, %y: vector<32xi16>) -> vector<32xi16> {
  %c = arith.constant dense<[true, false, true, false, true, false, true, false,
                             true, false, true, false, true, false, true, false,
                             true, false, true, false, true, false, true, false,
                             true, false, true, false, true, false, true, false]> : vector<32xi1>
  %0 = arith.select %c, %x, %y : vector<32xi1>, vector<32xi16>
  return %0 : vector<32xi16>
}

// -----

// 64 lanes: bits 0-7 and 63, 0x80000000000000FF.
// CHECK-LABEL: func.func @select_constant_mask_v64i8
// CHECK: %[[M:.*]] = arith.constant -9223372036854775553 : i64
// CHECK: %[[V:.*]] = llvm.bitcast %[[M]] : i64 to vector<2xi32>
// CHECK: xllvm.intr.{{aie2p?}}.vsel8"(%{{.*}}, %{{.*}}, %[[V]])
func.func @select_constant_mask_v64i8(%x: vector<64xi8>, %y: vector<64xi8>) -> vector<64xi8> {
  %c = arith.constant dense<[true, true, true, true, true, true, true, true,
                             false, false, false, false, false, false, false, false,
                             false, false, false, false, false, false, false, false,
                             false, false, false, false, false, false, false, false,
                             false, false, false, false, false, false, false, false,
                             false, false, false, false, false, false, false, false,
                             false, false, false, false, false, false, false, false,
                             false, false, false, false, false, false, false, true]> : vector<64xi1>
  %0 = arith.select %c, %x, %y : vector<64xi1>, vector<64xi8>
  return %0 : vector<64xi8>
}

// -----

// 16 lanes padded to 32: bits 0, 1 and 15, the padding's clear.
// CHECK-LABEL: func.func @select_constant_mask_v16i16
// CHECK: %[[M:.*]] = arith.constant 32771 : i32
// CHECK: xllvm.intr.{{aie2p?}}.vsel16"(%{{.*}}, %{{.*}}, %[[M]])
func.func @select_constant_mask_v16i16(%x: vector<16xi16>, %y: vector<16xi16>) -> vector<16xi16> {
  %c = arith.constant dense<[true, true, false, false, false, false, false, false,
                             false, false, false, false, false, false, false, true]> : vector<16xi1>
  %0 = arith.select %c, %x, %y : vector<16xi1>, vector<16xi16>
  return %0 : vector<16xi16>
}
