//===- control_packets_aie4.mlir -------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// The AIE4 control word: bits 20-0 the 32-bit word address within the tile's
// window, 24-21 the payload words less one (up to 16 words), 26-25 the
// operation, 31-27 the response stream ID. Neither it nor the stream header
// has a parity bit.

// RUN: aie-translate --aie-ctrlpkt-to-bin -aie-output-binary=false %s | FileCheck %s

// Core tile (0, 3) is address row 7 (the tile base 0x700000): word address
// 0xAE020 / 4, 16 words, write with response, stream ID 1. The stream header
// 0x1D has even parity, but gets no parity bit.
// CHECK: 0000001D
// CHECK-NEXT: 0DE2B808
// CHECK-NEXT: 00000000
// CHECK-NEXT: 00000001
// CHECK-NEXT: 00000002
// CHECK-NEXT: 00000003
// CHECK-NEXT: 00000004
// CHECK-NEXT: 00000005
// CHECK-NEXT: 00000006
// CHECK-NEXT: 00000007
// CHECK-NEXT: 00000008
// CHECK-NEXT: 00000009
// CHECK-NEXT: 0000000A
// CHECK-NEXT: 0000000B
// CHECK-NEXT: 0000000C
// CHECK-NEXT: 0000000D
// CHECK-NEXT: 0000000E
// CHECK-NEXT: 0000000F
// Memtile (0, 1) spans address rows 1-5: 0x4C0010 is 0x3C0010 into its
// window. A 16-word read with stream ID 31, which fills bit 31.
// CHECK-NEXT: 0000001A
// CHECK-NEXT: FBEF0004
// Shim (1, 0): one word at 0x1D004, packet type 2 in the stream header.
// CHECK-NEXT: 0000200F
// CHECK-NEXT: 00007401
// CHECK-NEXT: 00000005
// The last word of the memtile's window, 0x4FFFFC into it: word address
// 0x13FFFF, which needs bit 20 of the field.
// CHECK-NEXT: 0000001A
// CHECK-NEXT: 0013FFFF
// CHECK-NEXT: 00000006
// CHECK-NOT: {{.}}

module {
  aie.device(npu3) {
    %tile_0_1 = aie.tile(0, 1) {controller_id = #aie.packet_info<pkt_type = 0, pkt_id = 26>}
    %tile_0_3 = aie.tile(0, 3) {controller_id = #aie.packet_info<pkt_type = 0, pkt_id = 29>}
    %tile_1_0 = aie.tile(1, 0) {controller_id = #aie.packet_info<pkt_type = 2, pkt_id = 15>}
    aie.runtime_sequence() {
      aiex.control_packet {address = 0x7AE020 : ui32, data = array<i32: 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15>, opcode = 2 : i32, stream_id = 1 : i32}
      aiex.control_packet {address = 0x4C0010 : ui32, length = 16 : i32, opcode = 1 : i32, stream_id = 31 : i32}
      aiex.control_packet {address = 0x201D004 : ui32, data = array<i32: 5>, opcode = 0 : i32, stream_id = 0 : i32}
      aiex.control_packet {address = 0x5FFFFC : ui32, data = array<i32: 6>, opcode = 0 : i32, stream_id = 0 : i32}
    }
  }
}
