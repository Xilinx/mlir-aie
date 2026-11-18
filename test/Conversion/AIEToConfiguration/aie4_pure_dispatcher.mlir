//===- aie4_pure_dispatcher.mlir -------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --split-input-file --convert-aie-to-transaction="device-name=main" %s | FileCheck %s

// An AIE4 device whose program configures other devices and that configures
// nothing of its own (a pure dispatcher) gets an empty configuration: the
// devices it configures set up their own routes after their reset. So it has
// no section, and the load of the device it dispatches leads its program.
// CHECK-LABEL: aie.device(npu3_1col) {
// CHECK: aie.runtime_sequence @configure() attributes {aie.generated_configure} {
// CHECK-NEXT: }
module {
  aie.device(npu3_1col) @main {
    aie.runtime_sequence @seq(%x: memref<16xi32>) {
      aiex.npu.load_pdi {device_ref = @other}
    }
  }
  aie.device(npu3_1col) @other {
    %t = aie.tile(0, 2)
    aie.switchbox(%t) {
      aie.connect<South : 0, DMA : 0>
    }
    aie.runtime_sequence @run(%x: memref<16xi32>) {
    }
  }
}

// -----

// Routing and shim DMA allocations of its own (materialization copies those
// of the runtime sequences it calls) do not count: such a dispatcher gets an
// empty configuration too.
// CHECK-LABEL: aie.device(npu3_1col) {
// CHECK: aie.runtime_sequence @configure() attributes {aie.generated_configure} {
// CHECK-NEXT: }
module {
  aie.device(npu3_1col) @main {
    %s = aie.tile(0, 0)
    %t = aie.tile(0, 2)
    aie.switchbox(%t) {
      aie.connect<South : 0, DMA : 0>
    }
    aie.shim_dma_allocation @in (%s, MM2S, 0)
    aie.runtime_sequence @seq(%x: memref<16xi32>) {
      aiex.npu.load_pdi {device_ref = @other}
    }
  }
  aie.device(npu3_1col) @other {
    %t = aie.tile(0, 2)
    aie.switchbox(%t) {
      aie.connect<South : 0, DMA : 0>
    }
    aie.runtime_sequence @run(%x: memref<16xi32>) {
    }
  }
}

// -----

// Other targets configure a dispatcher's routing as before.
// CHECK-LABEL: aie.device(npu2) {
// CHECK: aie.runtime_sequence @configure() attributes {aie.generated_configure} {
// CHECK-NEXT: arith.constant
module {
  aie.device(npu2) @main {
    %s = aie.tile(0, 0)
    %t = aie.tile(0, 2)
    aie.switchbox(%t) {
      aie.connect<South : 0, DMA : 0>
    }
    aie.runtime_sequence @seq(%x: memref<16xi32>) {
      aiex.npu.load_pdi {device_ref = @other}
    }
  }
  aie.device(npu2) @other {
    %t = aie.tile(0, 2)
    aie.runtime_sequence @run(%x: memref<16xi32>) {
    }
  }
}
