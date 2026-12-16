//===- aie4_partition_reset.mlir -------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --split-input-file --verify-diagnostics --aie-expand-load-pdi="inline-config=true" %s | FileCheck %s

// aiex.npu.write_reset written in line on npu3_1col: the reset of the
// partition, step by step, as plain writes (a uC DMA can carry them). Core
// tiles (0, 2..5) have Core_Control at 0x6a3000, 0x7a3000, 0x8a3000 and
// 0x9a3000 (Reset 0x2, Enable 0x1), and Enable_Events 8 bytes above it.

// Clear each core's enable events (Enable_Events = 0), then hold it in
// reset, enable cleared: Core_Control = Reset.
// CHECK-LABEL: aie.device(npu3_1col)
// CHECK-DAG: memref.global "private" constant @[[RESET:.*]] : memref<1xi32> = dense<2>
// CHECK-DAG: memref.global "private" constant @[[ZERO:.*]] : memref<1xi32> = dense<0>
// CHECK-DAG: %[[R:.*]] = memref.get_global @[[RESET]]
// CHECK-DAG: %[[Z:.*]] = memref.get_global @[[ZERO]]
// CHECK: aiex.npu.blockwrite(%[[Z]]) {address = 6959112 : ui32}
// CHECK-NEXT: aiex.npu.blockwrite(%[[R]]) {address = 6959104 : ui32}
// CHECK-NEXT: aiex.npu.blockwrite(%[[Z]]) {address = 8007688 : ui32}
// CHECK-NEXT: aiex.npu.blockwrite(%[[R]]) {address = 8007680 : ui32}
// CHECK-NEXT: aiex.npu.blockwrite(%[[Z]]) {address = 9056264 : ui32}
// CHECK-NEXT: aiex.npu.blockwrite(%[[R]]) {address = 9056256 : ui32}
// CHECK-NEXT: aiex.npu.blockwrite(%[[Z]]) {address = 10104840 : ui32}
// CHECK-NEXT: aiex.npu.blockwrite(%[[R]]) {address = 10104832 : ui32}
// Read each Core_Control back.
// CHECK-NEXT: aiex.npu.maskpoll(%c6959104_i32, %c2_i32, %c3_i32)
// CHECK-NEXT: aiex.npu.maskpoll(%c8007680_i32, %c2_i32, %c3_i32)
// CHECK-NEXT: aiex.npu.maskpoll(%c9056256_i32, %c2_i32, %c3_i32)
// CHECK-NEXT: aiex.npu.maskpoll(%c10104832_i32, %c2_i32, %c3_i32)
// Zero the stream switches, one block write per run of registers.
// CHECK-NEXT: aiex.npu.blockwrite
// Assert, then release, each memtile and core-tile DMA channel reset.
// CHECK: aiex.npu.blockwrite(%[[R]]) {address = 1089024 : ui32}
// CHECK: aiex.npu.blockwrite(%[[Z]]) {address = 1089024 : ui32}
// Release the cores' reset, leaving them disabled: Core_Control = 0.
// CHECK: aiex.npu.blockwrite(%[[Z]]) {address = 6959104 : ui32}
// CHECK-NEXT: aiex.npu.blockwrite(%[[Z]]) {address = 8007680 : ui32}
// CHECK-NEXT: aiex.npu.blockwrite(%[[Z]]) {address = 9056256 : ui32}
// CHECK-NEXT: aiex.npu.blockwrite(%[[Z]]) {address = 10104832 : ui32}
// CHECK-NEXT: }
module {
  aie.device(npu3_1col) @main {
    %t00 = aie.tile(0, 0)
    aie.runtime_sequence @seq(%arg0: memref<1xi32>) {
      aiex.npu.write_reset
    }
  }
}

// -----

// Elsewhere loading an empty device resets the array, and nothing writes a
// write_reset the user placed.
module {
  // expected-error @+1 {{the partition reset is only written as registers on AIE4}}
  aie.device(npu2) @main {
    %t00 = aie.tile(0, 0)
    aie.runtime_sequence @seq(%arg0: memref<1xi32>) {
      // expected-error @+1 {{Failed to generate reset operations}}
      aiex.npu.write_reset
    }
  }
}

// -----

module {
  // expected-error @+1 {{the partition reset is only written as registers on AIE4}}
  aie.device(xcve3858) @main {
    %t10 = aie.tile(1, 0)
    aie.runtime_sequence @seq(%arg0: memref<1xi32>) {
      // expected-error @+1 {{Failed to generate reset operations}}
      aiex.npu.write_reset
    }
  }
}
