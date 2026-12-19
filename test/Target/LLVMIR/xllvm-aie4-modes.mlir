// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// RUN: aie-translate %s -mlir-to-llvmir | FileCheck %s
// RUN: aie-opt %s | aie-opt | aie-translate --mlir-to-llvmir | FileCheck %s

// Names, signatures and operand order of the control-register intrinsics. The
// register id is the first argument of both; a declaration the module already
// has is used.

// CHECK:       declare void @llvm.aie4.set.ctrl.reg(i32, i32)
// CHECK-NOT:   declare {{.*}} @llvm.aie4.set.ctrl.reg
llvm.func @llvm.aie4.set.ctrl.reg(i32, i32)

// CHECK-LABEL: define void @ctrl_reg(i32 %0)
// CHECK-NEXT:    %[[OLD:.*]] = call i32 @llvm.aie4.get.ctrl.reg(i32 46)
// CHECK-NEXT:    call void @llvm.aie4.set.ctrl.reg(i32 46, i32 %0)
// CHECK-NEXT:    call void @llvm.aie4.set.ctrl.reg(i32 45, i32 3)
// CHECK-NEXT:    call void @llvm.aie4.set.ctrl.reg(i32 46, i32 %[[OLD]])
llvm.func @ctrl_reg(%v: i32) {
  %old = "xllvm.intr.aie4.get.ctrl.reg"() <{reg = 46 : i32}> : () -> i32
  "xllvm.intr.aie4.set.ctrl.reg"(%v) <{reg = 46 : i32}> : (i32) -> ()
  %r = llvm.mlir.constant(45 : i32) : i32
  %s = llvm.mlir.constant(3 : i32) : i32
  llvm.call @llvm.aie4.set.ctrl.reg(%r, %s) : (i32, i32) -> ()
  "xllvm.intr.aie4.set.ctrl.reg"(%old) <{reg = 46 : i32}> : (i32) -> ()
  llvm.return
}

// CHECK: declare i32 @llvm.aie4.get.ctrl.reg(i32)
