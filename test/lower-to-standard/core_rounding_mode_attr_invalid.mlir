//===- core_rounding_mode_attr_invalid.mlir --------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --aie-standard-lowering --split-input-file --verify-diagnostics %s

// aie::rounding_mode has 16 encodings.
module @out_of_range {
  aie.device(npu2) {
    %t = aie.tile(0, 2)
    %c = aie.core(%t) {
      aie.end
    // expected-error@+1 {{'aie.core' op attribute 'rounding_mode' failed to satisfy constraint}}
    } {rounding_mode = 16 : i32}
  }
}

// -----

// A target that cannot set the modes at core entry rejects the attribute.
module @no_entry_modes {
  aie.device(xcve3858) {
    %t = aie.tile(2, 3)
    // expected-error@+2 {{'aie.core' op has a rounding_mode, which cannot be set at core entry on AIE2ps}}
    // expected-error@+1 {{failed to legalize operation 'aie.core' that was explicitly marked illegal}}
    %c = aie.core(%t) {
      aie.end
    } {rounding_mode = 0 : i32}
  }
}
