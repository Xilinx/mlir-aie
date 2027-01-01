//===- configure_resident.mlir ---------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --aie-materialize-runtime-sequences %s | FileCheck %s

// A configure with `resident` runs on the configuration the array already
// holds: its runs are inlined and nothing is loaded, after an aiex.set_device
// that keeps the device's static BDs reserved for the runs' tasks. A plain configure loads
// the device first; one with an empty region only loads it. A host configures
// @callee once with @configure, runs it any number of times with @run, and
// tears it down with @teardown (configure_keep.mlir: what the teardown
// expansion does with them).

module {
  aie.device(npu2) @main {
    %tile00 = aie.tile(0, 0)

    // CHECK-LABEL: aie.runtime_sequence @configure
    // CHECK-NEXT: aiex.npu.load_pdi {aiex.keep_configuration, device_ref = @callee}
    // CHECK-NEXT: }
    aie.runtime_sequence @configure() {
      aiex.configure @callee {} {keep}
    }

    aie.runtime_sequence @teardown() {
      aiex.npu.write_teardown @callee {resident}
    }

    // CHECK-LABEL: aie.runtime_sequence @run(
    // CHECK-NOT: load_pdi
    // CHECK: aiex.set_device @callee
    // CHECK-NEXT: aiex.npu.write32
    // CHECK-NOT: load_pdi
    // CHECK: }
    aie.runtime_sequence @run(%arg0: memref<16xi32>) {
      aiex.configure @callee {
        aiex.run @callee_seq(%arg0) : (memref<16xi32>)
      } {resident}
    }

    // An empty resident configure (no block) leaves only the marker.
    // CHECK-LABEL: aie.runtime_sequence @run_empty
    // CHECK-NEXT: aiex.set_device @callee
    // CHECK-NEXT: }
    aie.runtime_sequence @run_empty() {
      aiex.configure @callee {} {resident}
    }

    // CHECK-LABEL: aie.runtime_sequence @configure_and_run
    // CHECK: aiex.npu.load_pdi {device_ref = @callee}
    // CHECK: aiex.npu.write32
    aie.runtime_sequence @configure_and_run(%arg0: memref<16xi32>) {
      aiex.configure @callee {
        aiex.run @callee_seq(%arg0) : (memref<16xi32>)
      }
    }
  }

  aie.device(npu2) @callee {
    %tile10 = aie.tile(1, 0)
    aie.runtime_sequence @callee_seq(%arg0: memref<16xi32>) {
      %c0 = arith.constant 100 : i32
      %c1 = arith.constant 1 : i32
      aiex.npu.write32(%c0, %c1) {column = 0 : i32, row = 0 : i32} : i32, i32
    }
  }
}
