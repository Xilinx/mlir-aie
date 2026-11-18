//===- control_packets_xcvc1902.mlir ---------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// Outside AIE4 the control word's address field holds the low 20 bits of the
// absolute address, not the address within the tile's window. On AIE1, whose
// tile window is 256 KiB, that keeps two bits of the row (tile (1, 3) here).
// This pins that encoding.

// RUN: aie-translate --aie-ctrlpkt-to-bin -aie-output-binary=false %s | FileCheck %s

// CHECK: 80000000
// CHECK-NEXT: 030C0010
// CHECK-NEXT: 00000001
module {
  aie.device(xcvc1902) {
    %tile_1_3 = aie.tile(1, 3) {controller_id = #aie.packet_info<pkt_type = 0, pkt_id = 0>}
    aie.runtime_sequence() {
      aiex.control_packet {address = 0x008c0010 : ui32, data = array<i32: 1>, opcode = 0 : i32, stream_id = 3 : i32}
    }
  }
}
