//===- cpp_link_with_deprecation_once.mlir ---------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// Several cores of a device carrying the deprecated core-level link_with get
// one warning between them, on the first; every core is still migrated.

// RUN: aie-opt --verify-diagnostics --aie-assign-core-link-files %s
// RUN: aie-opt --aie-assign-core-link-files %s | FileCheck %s

// CHECK-COUNT-2: link_files = ["legacy.o"]
// CHECK-NOT: link_with = "legacy.o"

module {
  aie.device(npu1_1col) {
    %tile_0_2 = aie.tile(0, 2)
    %tile_0_3 = aie.tile(0, 3)

    // expected-warning@+2 {{link_with on aie.core is deprecated; attach link_with to the func.func declaration instead}}
    // expected-note@+1 {{so do 1 more cores of this device}}
    %core_0_2 = aie.core(%tile_0_2) {
      aie.end
    } {link_with = "legacy.o"}

    %core_0_3 = aie.core(%tile_0_3) {
      aie.end
    } {link_with = "legacy.o"}

    aie.runtime_sequence() {}
  }
}
