//===- configure_resident_bad.mlir -----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --verify-diagnostics %s

// A resident configure loads nothing, so an expand mode means nothing for it.

module {
  aie.device(npu2) @main {
    aie.runtime_sequence @run() {
      // expected-error @+1 {{with `resident` configures nothing, so it takes no `expand_mode`}}
      aiex.configure @callee {
      } {resident, expand_mode = 2 : i32}
    }
  }
  aie.device(npu2) @callee {
  }
}
