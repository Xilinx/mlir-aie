// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// The mode-register ops lower to the XLLVM control-register intrinsics, which
// take the register id as an attribute; an override around an SRS keeps its
// order.
//
// RUN: aie-opt %s -convert-aievec-to-llvm="aie-target=aie4" | FileCheck %s

// CHECK-LABEL: func.func @override
// CHECK-NEXT:  %[[OLD:.*]] = "xllvm.intr.aie4.get.ctrl.reg"() <{reg = 46 : i32}> : () -> i32
// CHECK-NEXT:  "xllvm.intr.aie4.set.ctrl.reg"(%arg1) <{reg = 46 : i32}> : (i32) -> ()
// CHECK-NEXT:  %[[Y:.*]] = "xllvm.intr.aie4.I512.v64.acc32.srs"(%arg0) <{shift = 4 : i32, sign = 1 : i32}>
// CHECK-NEXT:  "xllvm.intr.aie4.set.ctrl.reg"(%[[OLD]]) <{reg = 46 : i32}> : (i32) -> ()
// CHECK-NEXT:  return %[[Y]]
func.func @override(%acc: vector<64xi32>, %mode: i32) -> vector<64xi8> {
  %old = aievec.aie4.get_ctrl_reg crRnd : i32
  aievec.aie4.set_ctrl_reg crRnd, %mode : i32
  %y = aievec.aie4.srs %acc {shift = 4 : i32, isSigned = true} : vector<64xi32> -> vector<64xi8>
  aievec.aie4.set_ctrl_reg crRnd, %old : i32
  return %y : vector<64xi8>
}

// CHECK-LABEL: func.func @register_ids
// CHECK: "xllvm.intr.aie4.set.ctrl.reg"(%arg0) <{reg = 23 : i32}>
// CHECK: "xllvm.intr.aie4.set.ctrl.reg"(%arg0) <{reg = 24 : i32}>
// CHECK: "xllvm.intr.aie4.set.ctrl.reg"(%arg0) <{reg = 44 : i32}>
// CHECK: "xllvm.intr.aie4.set.ctrl.reg"(%arg0) <{reg = 45 : i32}>
// CHECK: "xllvm.intr.aie4.get.ctrl.reg"() <{reg = 47 : i32}>
func.func @register_ids(%v: i32) -> i32 {
  aievec.aie4.set_ctrl_reg crVecSat, %v : i32
  aievec.aie4.set_ctrl_reg crVecRnd, %v : i32
  aievec.aie4.set_ctrl_reg crFPConvSat, %v : i32
  aievec.aie4.set_ctrl_reg crSat, %v : i32
  %0 = aievec.aie4.get_ctrl_reg crFPOrder : i32
  return %0 : i32
}
