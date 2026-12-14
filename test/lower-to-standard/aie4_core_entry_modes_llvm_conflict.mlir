// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// RUN: aie-opt --aie-standard-lowering --verify-diagnostics %s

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
