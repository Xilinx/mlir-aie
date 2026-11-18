//===- test_insert_trace_flows_aie4_option_ranges.mlir ---------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// On AIE4 the trace DMA is the shim's TraceS2MM engine: one channel with a
// private pool of four BDs (ids 0-3). shim-channel and default-bd-id name
// that channel and a BD of its pool; anything else is rejected rather than
// remapped.

// RUN: not aie-opt %s -aie-insert-trace-flows="shim-channel=1" 2>&1 | FileCheck %s --check-prefix=CHAN1
// RUN: not aie-opt %s -aie-insert-trace-flows="default-bd-id=4" 2>&1 | FileCheck %s --check-prefix=BD4
// RUN: not aie-opt %s -aie-insert-trace-flows="default-bd-id=-1" 2>&1 | FileCheck %s --check-prefix=BDNEG
// RUN: aie-opt %s -aie-insert-trace-flows="shim-channel=0 default-bd-id=0" | FileCheck %s --check-prefix=BD0

// CHAN1: error: shim-channel 1 is not a shim TraceS2MM channel; expected [0, 1)
// BD4: error: default-bd-id 4 is not in the BD pool of shim TraceS2MM channel 0; expected [0, 4)
// BDNEG: error: default-bd-id -1 is not in the BD pool of shim TraceS2MM channel 0; expected [0, 4)

// BD0: aiex.npu.writebd {bd_id = 0 : i32,
// BD0-SAME: channel = 0 : i32,
// BD0-SAME: direction = 3 : i32,
// BD0: aiex.npu.address_patch({{.*}}) buffer %{{.*}} {addr = 99460 : ui32}

module {
  aie.device(npu3_1col) {
    %core = aie.tile(0, 2)
    aie.trace @trace(%core) {
      aie.trace.event <"INSTR_EVENT_0">
      aie.trace.start broadcast = 3
      aie.trace.stop broadcast = 4
    }
    aie.runtime_sequence() {
      aie.trace.host_config {buffer_size = 8192 : i32}
      aie.trace.start_config @trace
    }
  }
}
