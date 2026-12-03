//===- bad_control_packet_translate_aie4.mlir ------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// An AIE4 control packet carries at most 16 words; a longer write must be
// split by aie-legalize-ctrl-packet before it is translated.

// RUN: not aie-translate --aie-ctrlpkt-to-bin %s 2>&1 | FileCheck %s
// CHECK: payload is 17 words; a control packet carries at most 16 on the wire

module {
  aie.device(npu3) {
    aie.runtime_sequence @too_much_data() {
      aiex.control_packet {address = 0x700000 : ui32, opcode = 0 : i32, stream_id = 0 : i32, data = array<i32: 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16>}
    }
  }
}
