//===- keep_resident_rejected.mlir -----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --aie-npu-to-cert --verify-diagnostics --split-input-file %s

// A kept or resident configuration relies on aie-expand-load-pdi's
// control-packet teardown; a certificate loads every configuration it runs.

module {
  aie.device(npu2) @a {}
  aie.device(npu2) @main {
    aie.runtime_sequence @kept() {
      // expected-error @+1 {{of a kept or resident configuration is not lowered to a certificate}}
      aiex.configure @a {} {keep}
    }
  }
}

// -----

module {
  aie.device(npu2) @a {}
  aie.device(npu2) @main {
    aie.runtime_sequence @run() {
      // expected-error @+1 {{of a kept or resident configuration is not lowered to a certificate}}
      aiex.configure @a {} {resident}
    }
  }
}
