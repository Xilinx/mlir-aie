//===- npu3_unsupported_teardown.mlir --------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// Tearing down an AIE4 configuration through aie-codegen is refused.

// RUN: aie-opt --verify-diagnostics --aie-npu-to-cert %s

module {
  // expected-error@+1 {{'aie.device' op cannot be torn down through aie-codegen on the AIE4 architecture yet}}
  aie.device(npu3) @a {
    %t = aie.tile(0, 2)
  }
  aie.device(npu3) @main {
    aie.runtime_sequence() {
      aiex.npu.write_config @a
      // expected-error@+1 {{Failed to generate teardown operations}}
      aiex.npu.write_teardown @a
    }
  }
}
