//===- cpp_link_with_through_calls.mlir ------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// A core that reaches a kernel declaration through functions defined in the
// device links the kernel's artifact, after the artifacts of the calls before
// it. Calls are followed through each defined function once, so functions that
// call each other do not loop, and a declaration reached only through a
// wrapper is not reported as never called.

// RUN: aie-opt --verify-diagnostics --aie-assign-core-link-files %s | FileCheck %s

// CHECK-LABEL: aie.device(npu1_1col)
// CHECK: aie.core
// CHECK: link_files = ["first.o", "inner.o", "merged_outer.o"]
// CHECK-SAME: link_merge_files = ["merged.o"]

module {
  aie.device(npu1_1col) {
    %tile_0_2 = aie.tile(0, 2)

    func.func private @first() attributes {link_with = "first.o"}
    func.func private @inner() attributes {link_with = "inner.o"}
    func.func private @merged() attributes {link_with = "merged.o", link_with_mode = "merge"}
    func.func private @outer() attributes {link_with = "merged_outer.o"}

    // Defined in the device: the core calls these, not the kernels.
    func.func private @wrapper() {
      func.call @inner() : () -> ()
      func.call @ping() : () -> ()
      return
    }
    func.func private @ping() {
      func.call @merged() : () -> ()
      func.call @pong() : () -> ()
      return
    }
    func.func private @pong() {
      func.call @ping() : () -> ()
      func.call @outer() : () -> ()
      return
    }

    %core_0_2 = aie.core(%tile_0_2) {
      func.call @first() : () -> ()
      func.call @wrapper() : () -> ()
      aie.end
    }

    aie.runtime_sequence() {}
  }
}
