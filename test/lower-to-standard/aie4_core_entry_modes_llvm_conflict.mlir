// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// RUN: aie-opt --aie-standard-lowering --verify-diagnostics --split-input-file %s

// An incompatible declaration must not silently redirect the outlined call.
module {
  llvm.func @helper(i32)
  aie.device(npu3) {
    %t = aie.tile(0, 2)
    // expected-error@+1 {{cannot outline LLVM function: module already contains symbol @helper}}
    llvm.func @helper()
    aie.core(%t) {
      llvm.call @helper() : () -> ()
      aie.end
    }
  }
}

// -----

module {
  // expected-error@+1 {{expected a declaration of @llvm.aie4.set.ctrl.reg with signature (i32, i32) -> ()}}
  llvm.func @llvm.aie4.set.ctrl.reg(i32)
  aie.device(npu3) {
    %t = aie.tile(0, 2)
    aie.core(%t) { aie.end }
  }
}

// -----

module {
  llvm.func @llvm.aie4.set.ctrl.reg(i32, i32)
  aie.device(npu3) {
    func.func private @llvm.aie4.set.ctrl.reg(i32, i32)
    %t = aie.tile(0, 2)
    aie.core(%t) {
      %r = arith.constant 46 : i32
      %v = arith.constant 0 : i32
      // expected-error@+1 {{expected a plain direct call to @llvm.aie4.set.ctrl.reg}}
      "func.call"(%r, %v) <{callee = @llvm.aie4.set.ctrl.reg, no_inline}> : (i32, i32) -> ()
      aie.end
    }
  }
}

// -----

// Keep incompatible declaration metadata visible to the user.
module {
  llvm.func @llvm.aie4.set.ctrl.reg(i32, i32)
  aie.device(npu3) {
    // expected-error@+1 {{conflicting declarations of @llvm.aie4.set.ctrl.reg}}
    llvm.func @llvm.aie4.set.ctrl.reg(i32, i32) attributes {test.marker}
    %t = aie.tile(0, 2)
    aie.core(%t) { aie.end }
  }
}
