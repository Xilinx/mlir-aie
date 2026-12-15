// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// aievec.aie4.get_ctrl_reg and set_ctrl_reg: round trip, and effects that name
// one register each, so a write orders only the ops that read that register.
//
// RUN: aie-opt %s -split-input-file | FileCheck %s
// RUN: aie-opt %s -split-input-file | aie-opt -split-input-file | FileCheck %s
// RUN: aie-opt %s -split-input-file -cse -canonicalize | FileCheck %s --check-prefix=CSE

// CHECK-LABEL: func.func @round_trip
// CHECK: %[[A:.*]] = aievec.aie4.get_ctrl_reg crVecSat : i32
// CHECK: %[[B:.*]] = aievec.aie4.get_ctrl_reg crVecRnd : i32
// CHECK: %[[C:.*]] = aievec.aie4.get_ctrl_reg crFPConvSat : i32
// CHECK: %[[D:.*]] = aievec.aie4.get_ctrl_reg crSat : i32
// CHECK: %[[E:.*]] = aievec.aie4.get_ctrl_reg crRnd : i32
// CHECK: %[[F:.*]] = aievec.aie4.get_ctrl_reg crFPOrder : i32
// CHECK: aievec.aie4.set_ctrl_reg crVecSat, %[[A]] : i32
// CHECK: aievec.aie4.set_ctrl_reg crVecRnd, %[[B]] : i32
// CHECK: aievec.aie4.set_ctrl_reg crFPConvSat, %[[C]] : i32
// CHECK: aievec.aie4.set_ctrl_reg crSat, %[[D]] : i32
// CHECK: aievec.aie4.set_ctrl_reg crRnd, %[[E]] : i32
// CHECK: aievec.aie4.set_ctrl_reg crFPOrder, %[[F]] : i32
func.func @round_trip() {
  %a = aievec.aie4.get_ctrl_reg crVecSat : i32
  %b = aievec.aie4.get_ctrl_reg crVecRnd : i32
  %c = aievec.aie4.get_ctrl_reg crFPConvSat : i32
  %d = aievec.aie4.get_ctrl_reg crSat : i32
  %e = aievec.aie4.get_ctrl_reg crRnd : i32
  %f = aievec.aie4.get_ctrl_reg crFPOrder : i32
  aievec.aie4.set_ctrl_reg crVecSat, %a : i32
  aievec.aie4.set_ctrl_reg crVecRnd, %b : i32
  aievec.aie4.set_ctrl_reg crFPConvSat, %c : i32
  aievec.aie4.set_ctrl_reg crSat, %d : i32
  aievec.aie4.set_ctrl_reg crRnd, %e : i32
  aievec.aie4.set_ctrl_reg crFPOrder, %f : i32
  return
}

// -----

// Reads of one register merge until it is written; a write of another
// register does not separate them. An unused read goes, a write stays.
// CSE-LABEL: func.func @reads
// CSE:      %[[R0:.*]] = aievec.aie4.get_ctrl_reg crRnd : i32
// CSE-NEXT: aievec.aie4.set_ctrl_reg crSat, %{{.*}} : i32
// CSE-NEXT: aievec.aie4.set_ctrl_reg crRnd, %{{.*}} : i32
// CSE-NEXT: %[[R1:.*]] = aievec.aie4.get_ctrl_reg crRnd : i32
// CSE-NEXT: return %[[R0]], %[[R0]], %[[R1]]
func.func @reads(%v: i32) -> (i32, i32, i32) {
  %0 = aievec.aie4.get_ctrl_reg crRnd : i32
  aievec.aie4.set_ctrl_reg crSat, %v : i32
  %1 = aievec.aie4.get_ctrl_reg crRnd : i32
  %unused = aievec.aie4.get_ctrl_reg crVecRnd : i32
  aievec.aie4.set_ctrl_reg crRnd, %v : i32
  %2 = aievec.aie4.get_ctrl_reg crRnd : i32
  return %0, %1, %2 : i32, i32, i32
}

// -----

// A float min reads crFPOrder: a crFPOrder write keeps two identical ones
// apart, a crRnd write does not.
// CSE-LABEL: func.func @mode_readers
// CSE:      %[[M0:.*]] = aievec.aie4.fminmax
// CSE-NEXT: aievec.aie4.set_ctrl_reg crRnd
// CSE-NEXT: aievec.aie4.set_ctrl_reg crFPOrder
// CSE-NEXT: %[[M1:.*]] = aievec.aie4.fminmax
// CSE-NEXT: return %[[M0]], %[[M0]], %[[M1]]
func.func @mode_readers(%a: vector<16xf32>, %b: vector<16xf32>, %v: i32)
    -> (vector<16xf32>, vector<16xf32>, vector<16xf32>) {
  %0 = aievec.aie4.fminmax %a, %b[kind = <min>] : vector<16xf32>
  aievec.aie4.set_ctrl_reg crRnd, %v : i32
  %1 = aievec.aie4.fminmax %a, %b[kind = <min>] : vector<16xf32>
  aievec.aie4.set_ctrl_reg crFPOrder, %v : i32
  %2 = aievec.aie4.fminmax %a, %b[kind = <min>] : vector<16xf32>
  return %0, %1, %2 : vector<16xf32>, vector<16xf32>, vector<16xf32>
}
