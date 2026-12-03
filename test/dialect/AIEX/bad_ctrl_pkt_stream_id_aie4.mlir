//===- bad_ctrl_pkt_stream_id_aie4.mlir ------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// The AIE4 response stream ID is the top 5 bits of the control word: a wider
// value would be truncated, so it is rejected rather than aliased.

// RUN: aie-opt --split-input-file --verify-diagnostics %s

aie.device(npu3) {
  %t = aie.tile(0, 3)
  aie.runtime_sequence() {
    aiex.control_packet {address = 0x700000 : ui32, length = 1 : i32, opcode = 1 : i32, stream_id = 0 : i32}
    aiex.control_packet {address = 0x700000 : ui32, length = 1 : i32, opcode = 1 : i32, stream_id = 31 : i32}
  }
}

// -----

aie.device(npu3) {
  %t = aie.tile(0, 3)
  aie.runtime_sequence() {
    // expected-error@+1 {{stream_id 32 does not fit the 5-bit stream ID field; expected 0 to 31}}
    aiex.control_packet {address = 0x700000 : ui32, length = 1 : i32, opcode = 1 : i32, stream_id = 32 : i32}
  }
}

// -----

aie.device(npu3) {
  %t = aie.tile(0, 3)
  aie.runtime_sequence() {
    // expected-error@+1 {{stream_id -1 does not fit the 5-bit stream ID field; expected 0 to 31}}
    aiex.control_packet {address = 0x700000 : ui32, length = 1 : i32, opcode = 1 : i32, stream_id = -1 : i32}
  }
}
