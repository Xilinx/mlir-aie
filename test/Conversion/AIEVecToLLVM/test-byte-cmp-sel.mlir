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

// -----

// A select of more than one dimension is flattened for the intrinsic, and its
// result given back its shape.
// CHECK-LABEL: func.func @sel_v2x32i8
// CHECK: vector.shape_cast %{{.*}} : vector<2x32xi8> to vector<64xi8>
// CHECK: "xllvm.intr.{{aie2p?}}.vsel8"
// CHECK: %[[R:.*]] = vector.shape_cast %{{.*}} : vector<64xi8> to vector<2x32xi8>
// CHECK: return %[[R]] : vector<2x32xi8>
func.func @sel_v2x32i8(%a: vector<2x32xi8>, %b: vector<2x32xi8>, %m: ui64) -> vector<2x32xi8> {
  %0 = aievec.sel %a, %b, %m : vector<2x32xi8>, vector<2x32xi8>, ui64, vector<2x32xi8>
  return %0 : vector<2x32xi8>
}

// -----

// CHECK-LABEL: func.func @sel_v2x16i16
// CHECK: "xllvm.intr.{{aie2p?}}.vsel16"
// CHECK: %[[R:.*]] = vector.shape_cast %{{.*}} : vector<32xi16> to vector<2x16xi16>
// CHECK: return %[[R]] : vector<2x16xi16>
func.func @sel_v2x16i16(%a: vector<2x16xi16>, %b: vector<2x16xi16>, %m: ui32) -> vector<2x16xi16> {
  %0 = aievec.sel %a, %b, %m : vector<2x16xi16>, vector<2x16xi16>, ui32, vector<2x16xi16>
  return %0 : vector<2x16xi16>
}

// -----

// 64 lanes of an 8-bit float are chosen as their bytes.
// CHECK-LABEL: func.func @cmpi_select_v64f8
// CHECK-DAG: arith.bitcast %{{.*}} : vector<64xf8E4M3FN> to vector<64xi8>
// CHECK: %[[S:.*]] = "xllvm.intr.{{aie2p?}}.vsel8"
// CHECK: %[[R:.*]] = arith.bitcast %[[S]] : vector<64xi8> to vector<64xf8E4M3FN>
// CHECK: return %[[R]]
func.func @cmpi_select_v64f8(%a: vector<64xi8>, %b: vector<64xi8>,
                             %x: vector<64xf8E4M3FN>, %y: vector<64xf8E4M3FN>) -> vector<64xf8E4M3FN> {
  %c = arith.cmpi eq, %a, %b : vector<64xi8>
  %0 = arith.select %c, %x, %y : vector<64xi1>, vector<64xf8E4M3FN>
  return %0 : vector<64xf8E4M3FN>
}

// -----

// 32 lanes of an 8-bit float are not padded: as for compares, only 8-bit
// integers are.
// CHECK-LABEL: func.func @select_v32f8
// CHECK-NOT: vsel
// CHECK: arith.select %{{.*}} : vector<32xi1>, vector<32xf8E4M3FN>
func.func @select_v32f8(%c: vector<32xi1>, %x: vector<32xf8E4M3FN>,
                        %y: vector<32xf8E4M3FN>) -> vector<32xf8E4M3FN> {
  %0 = arith.select %c, %x, %y : vector<32xi1>, vector<32xf8E4M3FN>
  return %0 : vector<32xf8E4M3FN>
}

// -----

// A scalar condition chooses a whole vector: no lane mask.
// CHECK-LABEL: func.func @select_scalar_condition
// CHECK-NOT: vsel
// CHECK: arith.select %{{.*}} : vector<32xi8>
// CHECK: arith.select %{{.*}} : vector<32xi16>
func.func @select_scalar_condition(%c: i1, %x: vector<32xi8>, %y: vector<32xi8>,
                                   %u: vector<32xi16>, %v: vector<32xi16>) -> (vector<32xi8>, vector<32xi16>) {
  %0 = arith.select %c, %x, %y : vector<32xi8>
  %1 = arith.select %c, %u, %v : vector<32xi16>
  return %0, %1 : vector<32xi8>, vector<32xi16>
}
