//===- scratchpad_sync_lowered_twice.mlir ----------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// aiecc recompiling an already routed module lowers its runtime sequences
// again. A sequence whose preamble is lowered keeps its one create_scratchpad,
// though its runtime-length descriptor still reads the scratchpad.

// RUN: aie-opt --split-input-file --aie-lower-scratchpad-parameters %s | FileCheck %s
// RUN: aie-opt --aie-lower-scratchpad-parameters %s -split-input-file -o - | aie-opt --split-input-file --aie-lower-scratchpad-parameters | FileCheck %s --check-prefix=TWICE

// The sequence placing its own aiex.sync_scratchpad_parameters_from_host is
// marked once its marker is lowered.
// CHECK-LABEL: @manual
// CHECK-SAME:    attributes {emit_parameter_sync_preamble = false
// CHECK:         aiex.npu.create_scratchpad
// CHECK-NOT:     aiex.npu.create_scratchpad
// CHECK:         length_state_table_idx = 0
// TWICE-LABEL: @manual
// TWICE:         aiex.npu.create_scratchpad
// TWICE-NOT:     aiex.npu.create_scratchpad
// TWICE:         length_state_table_idx = 0
aiex.scratchpad_parameter @m : i32
aie.device(npu2) {
  %t = aie.tile(0, 0)
  aie.runtime_sequence @manual(%arg0 : memref<4096xbf16>) {
    aiex.sync_scratchpad_parameters_from_host
    %task = aiex.dma_configure_task(%t, MM2S, 0) {
      aie.dma_bd(%arg0 : memref<4096xbf16> offset = 0 len = 64) {length_parameter = @m, length_unit = 64 : i32}
      aie.end
    } {issue_token = true}
    aiex.dma_start_task(%task)
    aiex.dma_await_task(%task)
  }
}

// -----

// A sequence lowered by a compiler that left no mark, as routed modules from
// before this was fixed are, is recognized by its create_scratchpad.
// CHECK-LABEL: @lowered_unmarked
// CHECK:         aiex.npu.create_scratchpad
// CHECK-NOT:     aiex.npu.create_scratchpad
// CHECK:         length_state_table_idx = 0
// TWICE-LABEL: @lowered_unmarked
// TWICE:         aiex.npu.create_scratchpad
// TWICE-NOT:     aiex.npu.create_scratchpad
// TWICE:         length_state_table_idx = 0
aiex.scratchpad_parameter @m : i32 {kind = 1 : i32, max_value = 63 : i32, min_value = 0 : i32, state_table_idx = 0 : ui8}
aie.device(npu2) {
  %t = aie.tile(0, 0)
  aie.runtime_sequence @lowered_unmarked(%arg0 : memref<4096xbf16>) attributes {scratchpad_parameters = [@m]} {
    aiex.npu.create_scratchpad {size = 4 : ui32}
    %task = aiex.dma_configure_task(%t, MM2S, 0) {
      aie.dma_bd(%arg0 : memref<4096xbf16> offset = 0 len = 64) {length_state_table_idx = 0 : ui8, length_unit = 64 : i32}
      aie.end
    } {issue_token = true}
    aiex.dma_start_task(%task)
    aiex.dma_await_task(%task)
  }
}
