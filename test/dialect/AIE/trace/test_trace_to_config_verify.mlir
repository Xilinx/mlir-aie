//===- test_trace_to_config_verify.mlir ------------------------*- MLIR -*-===//
//
// Copyright (C) 2025 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt %s -aie-trace-to-config -split-input-file -verify-diagnostics

module {
  aie.device(npu1_1col) {
    %tile02 = aie.tile(0, 2)

    aie.trace @unknown_trace_event(%tile02) {
      // expected-error@+1 {{unknown trace event 'NOT_A_REAL_EVENT'}}
      aie.trace.event<"NOT_A_REAL_EVENT">
      aie.trace.start broadcast=15
      aie.trace.stop broadcast=14
    }
  }
}

// -----

module {
  aie.device(npu1_1col) {
    %tile02 = aie.tile(0, 2)

    aie.trace @unknown_start_event(%tile02) {
      aie.trace.event<"INSTR_EVENT_0">
      // expected-error@+1 {{unknown trace event 'ALSO_NOT_REAL'}}
      aie.trace.start event=<"ALSO_NOT_REAL">
      aie.trace.stop broadcast=14
    }
  }
}

// -----

module {
  aie.device(npu1_1col) {
    %tile02 = aie.tile(0, 2)

    aie.trace @unknown_stop_event(%tile02) {
      aie.trace.event<"INSTR_EVENT_0">
      aie.trace.start broadcast=15
      // expected-error@+1 {{unknown trace event 'STILL_NOT_REAL'}}
      aie.trace.stop event=<"STILL_NOT_REAL">
    }
  }
}

// -----

module {
  aie.device(npu1_1col) {
    %tile02 = aie.tile(0, 2)

    aie.trace @packet_without_id(%tile02) {
      aie.trace.event<"INSTR_EVENT_0">
      // expected-error@+1 {{'aie.trace.packet' op has no id; run -aie-insert-trace-flows first or give it one}}
      aie.trace.packet type=core
      aie.trace.start broadcast=15
      aie.trace.stop broadcast=14
    }
  }
}
