//===- aie4_partition_reset_enable_events.mlir -----------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --aie-expand-load-pdi="inline-config=true" %s | FileCheck %s

// Enable_Events (Core_Control + 8) selects an event that sets a core's Enable
// and one that clears it, and keeps its value across the rest of the reset. So
// the AIE4 partition reset writes it 0 (no event) on every core tile of the
// partition right before holding that core in reset (Core_Control = 2), in
// the same order the writes run: an event selected by an earlier design can
// then neither enable a held core nor keep its readback from passing. On npu3
// (three columns, core rows 2-5) that is twelve pairs, column 0 first, and the
// readbacks follow the last hold.

// CHECK-LABEL: aie.device(npu3)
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
// CHECK-NEXT: aiex.npu.blockwrite(%[[Z]]) {address = 40513544 : ui32}
// CHECK-NEXT: aiex.npu.blockwrite(%[[R]]) {address = 40513536 : ui32}
// CHECK-NEXT: aiex.npu.blockwrite(%[[Z]]) {address = 41562120 : ui32}
// CHECK-NEXT: aiex.npu.blockwrite(%[[R]]) {address = 41562112 : ui32}
// CHECK-NEXT: aiex.npu.blockwrite(%[[Z]]) {address = 42610696 : ui32}
// CHECK-NEXT: aiex.npu.blockwrite(%[[R]]) {address = 42610688 : ui32}
// CHECK-NEXT: aiex.npu.blockwrite(%[[Z]]) {address = 43659272 : ui32}
// CHECK-NEXT: aiex.npu.blockwrite(%[[R]]) {address = 43659264 : ui32}
// CHECK-NEXT: aiex.npu.blockwrite(%[[Z]]) {address = 74067976 : ui32}
// CHECK-NEXT: aiex.npu.blockwrite(%[[R]]) {address = 74067968 : ui32}
// CHECK-NEXT: aiex.npu.blockwrite(%[[Z]]) {address = 75116552 : ui32}
// CHECK-NEXT: aiex.npu.blockwrite(%[[R]]) {address = 75116544 : ui32}
// CHECK-NEXT: aiex.npu.blockwrite(%[[Z]]) {address = 76165128 : ui32}
// CHECK-NEXT: aiex.npu.blockwrite(%[[R]]) {address = 76165120 : ui32}
// CHECK-NEXT: aiex.npu.blockwrite(%[[Z]]) {address = 77213704 : ui32}
// CHECK-NEXT: aiex.npu.blockwrite(%[[R]]) {address = 77213696 : ui32}
// CHECK-NEXT: aiex.npu.maskpoll(%c6959104_i32, %c2_i32, %c3_i32)
// Nothing else in the reset writes Enable_Events.
// CHECK-NOT: address = 6959112 :
// CHECK-NOT: address = 8007688 :
// CHECK-NOT: address = 9056264 :
// CHECK-NOT: address = 10104840 :
// CHECK-NOT: address = 40513544 :
// CHECK-NOT: address = 41562120 :
// CHECK-NOT: address = 42610696 :
// CHECK-NOT: address = 43659272 :
// CHECK-NOT: address = 74067976 :
// CHECK-NOT: address = 75116552 :
// CHECK-NOT: address = 76165128 :
// CHECK-NOT: address = 77213704 :
// CHECK: }
module {
  aie.device(npu3) @main {
    %t00 = aie.tile(0, 0)
    aie.runtime_sequence @seq(%arg0: memref<1xi32>) {
      aiex.npu.write_reset
    }
  }
}
