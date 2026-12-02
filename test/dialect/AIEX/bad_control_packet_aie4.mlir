//===- bad_control_packet_aie4.mlir ----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// The AIE4 control word counts up to 16 words and addresses 32-bit words.

// RUN: aie-opt --split-input-file --verify-diagnostics %s

aie.device(npu3) {
  aie.runtime_sequence @long_read() {
    // expected-error@+1 {{read control packet length 17 exceeds the maximum of 16 32-bit words}}
    aiex.control_packet {address = 0x700000 : ui32, length = 17 : i32, opcode = 1 : i32, stream_id = 0 : i32}
  }
}

// -----

aie.device(npu3) {
  aie.runtime_sequence @unaligned() {
    // expected-error@+1 {{address 0x700002 is not aligned to the 4-byte unit the target's control word addresses}}
    aiex.control_packet {address = 0x700002 : ui32, data = array<i32: 1>, opcode = 0 : i32, stream_id = 0 : i32}
  }
}

// -----

// A 16-word read and a write longer than 16 words (split by
// aie-legalize-ctrl-packet) are valid.
aie.device(npu3) {
  aie.runtime_sequence @valid() {
    aiex.control_packet {address = 0x700000 : ui32, length = 16 : i32, opcode = 1 : i32, stream_id = 0 : i32}
    aiex.control_packet {address = 0x700000 : ui32, data = array<i32: 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16>, opcode = 0 : i32, stream_id = 0 : i32}
  }
}
