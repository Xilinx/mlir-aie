//===- offset_parameter_decompose.mlir -------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --split-input-file --aie-decompose-large-dma-bd %s | FileCheck %s

// 2053 runs of 2 i32 at stride 3 (2053 is prime, so no wrap of 1023 holds it)
// split into a chain of 3 BDs, each moved by the same offset parameter in the
// same units.

// CHECK-LABEL: aie.runtime_sequence @sliced
// CHECK-COUNT-3: aie.dma_bd({{.*}}) {offset_parameter = @w, offset_unit = 4 : i32}
// CHECK-NOT: aie.dma_bd
aiex.scratchpad_parameter @w : i32
aie.device(npu2) {
  %t = aie.tile(0, 0)
  aie.runtime_sequence @sliced(%arg0 : memref<8192xi32>) {
    %task = aiex.dma_configure_task(%t, MM2S, 0) {
      aie.dma_bd(%arg0 : memref<8192xi32> offset = 0 len = 4106 sizes = [1, 1, 2053, 2] strides = [0, 0, 3, 1]) {offset_parameter = @w, offset_unit = 4 : i32}
      aie.end
    } {issue_token = true}
    aiex.dma_start_task(%task)
    aiex.dma_await_task(%task)
  }
}

// -----

// Scratchpad lowering runs first in aiecc, so the slices may see the lowered
// index rather than the parameter; each keeps that index and its unit.

// CHECK-LABEL: aie.runtime_sequence @sliced_lowered
// CHECK-COUNT-3: aie.dma_bd({{.*}}) {offset_state_table_idx = 0 : ui8, offset_unit = 4 : i32}
// CHECK-NOT: aie.dma_bd
aie.device(npu2) {
  %t = aie.tile(0, 0)
  aie.runtime_sequence @sliced_lowered(%arg0 : memref<8192xi32>) {
    %task = aiex.dma_configure_task(%t, MM2S, 0) {
      aie.dma_bd(%arg0 : memref<8192xi32> offset = 0 len = 4106 sizes = [1, 1, 2053, 2] strides = [0, 0, 3, 1]) {offset_state_table_idx = 0 : ui8, offset_unit = 4 : i32}
      aie.end
    } {issue_token = true}
    aiex.dma_start_task(%task)
    aiex.dma_await_task(%task)
  }
}
