// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// RUN: aie-opt --aie-standard-lowering --split-input-file %s | FileCheck %s --implicit-check-not="func.func private @llvm.aie4.set.ctrl.reg"
// RUN: aie-opt --aie-standard-lowering --convert-func-to-llvm --convert-to-llvm=dynamic=true --reconcile-unrealized-casts --split-input-file %s | FileCheck %s --check-prefix=LLVM

// CHECK-LABEL: module @outer
// CHECK: llvm.func @llvm.aie4.set.ctrl.reg(i32, i32)
// CHECK: func.func @core_0_2()
// CHECK-COUNT-6: llvm.call @llvm.aie4.set.ctrl.reg
// LLVM-LABEL: module @outer
// LLVM: llvm.func @llvm.aie4.set.ctrl.reg(i32, i32)
// LLVM: llvm.func @core_0_2()
// LLVM-COUNT-6: llvm.call @llvm.aie4.set.ctrl.reg
module @outer {
  llvm.func @llvm.aie4.set.ctrl.reg(i32, i32)
  aie.device(npu3) {
    %t = aie.tile(0, 2)
    aie.core(%t) { aie.end }
  }
}

// -----

// CHECK-LABEL: module @inner
// CHECK: llvm.func @llvm.aie4.set.ctrl.reg(i32, i32)
// CHECK: func.func @core_0_2()
// CHECK-COUNT-7: llvm.call @llvm.aie4.set.ctrl.reg
// LLVM-LABEL: module @inner
// LLVM-COUNT-7: llvm.call @llvm.aie4.set.ctrl.reg
module @inner {
  aie.device(npu3) {
    llvm.func @llvm.aie4.set.ctrl.reg(i32, i32)
    %t = aie.tile(0, 2)
    aie.core(%t) {
      %r = arith.constant 46 : i32
      %v = arith.constant 1 : i32
      llvm.call @llvm.aie4.set.ctrl.reg(%r, %v) : (i32, i32) -> ()
      aie.end
    }
  }
}

// -----

// CHECK-LABEL: module @mixed
// CHECK: llvm.func @llvm.aie4.set.ctrl.reg(i32, i32)
// CHECK: func.func @core_0_2()
// CHECK-COUNT-7: llvm.call @llvm.aie4.set.ctrl.reg
// LLVM-LABEL: module @mixed
// LLVM-COUNT-7: llvm.call @llvm.aie4.set.ctrl.reg
module @mixed {
  llvm.func @llvm.aie4.set.ctrl.reg(i32, i32)
  aie.device(npu3) {
    func.func private @llvm.aie4.set.ctrl.reg(i32, i32)
    %t = aie.tile(0, 2)
    aie.core(%t) {
      %r = arith.constant 46 : i32
      %v = arith.constant 1 : i32
      func.call @llvm.aie4.set.ctrl.reg(%r, %v) : (i32, i32) -> ()
      aie.end
    }
  }
}

// -----

// CHECK-LABEL: module @reverse
// CHECK: func.func @caller
// CHECK: llvm.call @llvm.aie4.set.ctrl.reg
// CHECK: llvm.func @llvm.aie4.set.ctrl.reg(i32, i32)
// CHECK: func.func @core_0_2()
// CHECK-COUNT-6: llvm.call @llvm.aie4.set.ctrl.reg
// LLVM-LABEL: module @reverse
// LLVM-COUNT-7: llvm.call @llvm.aie4.set.ctrl.reg
module @reverse {
  func.func private @llvm.aie4.set.ctrl.reg(i32, i32)
  func.func @caller(%r: i32, %v: i32) {
    func.call @llvm.aie4.set.ctrl.reg(%r, %v) : (i32, i32) -> ()
    return
  }
  aie.device(npu3) {
    llvm.func @llvm.aie4.set.ctrl.reg(i32, i32)
    %t = aie.tile(0, 2)
    aie.core(%t) { aie.end }
  }
}

// -----

// CHECK-LABEL: module @both
// CHECK: llvm.func @llvm.aie4.set.ctrl.reg(i32, i32)
// CHECK-NOT: llvm.func @llvm.aie4.set.ctrl.reg
// CHECK: func.func @core_0_2()
// CHECK-COUNT-6: llvm.call @llvm.aie4.set.ctrl.reg
// LLVM-LABEL: module @both
// LLVM-COUNT-6: llvm.call @llvm.aie4.set.ctrl.reg
module @both {
  llvm.func @llvm.aie4.set.ctrl.reg(i32, i32)
  aie.device(npu3) {
    llvm.func @llvm.aie4.set.ctrl.reg(i32, i32)
    %t = aie.tile(0, 2)
    aie.core(%t) { aie.end }
  }
}
