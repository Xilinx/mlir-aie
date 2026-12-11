//===- ctrl_pkt_addr_aie4.mlir ---------------------------------*- MLIR -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// (c) Copyright 2026 Advanced Micro Devices, Inc.
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt %s -aie-legalize-ctrl-packet -aie-ctrl-packet-infer-tiles | FileCheck %s --check-prefix=DECODE
// RUN: aie-opt %s -aie-legalize-ctrl-packet -aie-ctrl-packet-infer-tiles | FileCheck %s --check-prefix=BOGUS
// RUN: aie-opt %s -aie-legalize-ctrl-packet -aie-ctrl-packet-infer-tiles | aie-translate --aie-ctrlpkt-to-bin -aie-output-binary=false | FileCheck %s --check-prefix=ENCODE

// npu3 control-packet address decode and control-word encoding. The MEM tile
// spans address rows 1-5; core rows start at address row 6. The core tiles
// are placed where taking the MEM tiles' address rows as tile rows cannot
// land, so the BOGUS checks catch that decode.

// DECODE-LABEL: aie.device(npu3)
// DECODE-DAG: aie.tile(1, 5) {controller_id = #aie.packet_info<pkt_id = 31>}
// DECODE-DAG: aie.tile(2, 2) {controller_id = #aie.packet_info<pkt_id = 27>}
// DECODE-DAG: aie.tile(1, 1) {controller_id = #aie.packet_info<pkt_id = 26>}
// DECODE-DAG: aie.tile(2, 1) {controller_id = #aie.packet_info<pkt_id = 26>}
// DECODE-DAG: aie.tile(2, 0) {controller_id = #aie.packet_info<pkt_id = 15>}
// BOGUS-NOT: aie.tile(1, 2)
// BOGUS-NOT: aie.tile(1, 3)
// BOGUS-NOT: aie.tile(1, 4)
// BOGUS-NOT: aie.tile(2, 3)
// BOGUS-NOT: aie.tile(2, 4)
// BOGUS-NOT: aie.tile(2, 5)
// BOGUS-NOT: aie.tile({{[0-9]+}}, {{[6-9]|[1-9][0-9]+}})
// DECODE: aiex.control_packet {address = 35651576 : ui32, data = array<i32: 7, 8>
// DECODE: aiex.control_packet {address = 35651584 : ui32, data = array<i32: 9, 10>
// DECODE: aiex.control_packet {address = 37748672 : ui32, data = array<i32: 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15>
// DECODE: aiex.control_packet {address = 37748736 : ui32, data = array<i32: 16>

// Core tile (1, 5).
// ENCODE-NOT: {{.}}
// ENCODE: 0000001F
// ENCODE-NEXT: 0002B800
// ENCODE-NEXT: 00000001
// Core tile (2, 2), write with response.
// ENCODE-NEXT: 0000001B
// ENCODE-NEXT: 1C02B800
// ENCODE-NEXT: 00000002
// MEM tile (1, 1), address row 1.
// ENCODE-NEXT: 0000001A
// ENCODE-NEXT: 00004000
// ENCODE-NEXT: 00000003
// MEM tile (2, 1), address row 3.
// ENCODE-NEXT: 0000001A
// ENCODE-NEXT: 00280010
// ENCODE-NEXT: 00000004
// ENCODE-NEXT: 00000005
// MEM tile (2, 1), last word of address row 5.
// ENCODE-NEXT: 0000001A
// ENCODE-NEXT: 0013FFFF
// ENCODE-NEXT: 00000006
// Split across MEM address rows 1/2.
// ENCODE-NEXT: 0000001A
// ENCODE-NEXT: 0023FFFE
// ENCODE-NEXT: 00000007
// ENCODE-NEXT: 00000008
// ENCODE-NEXT: 0000001A
// ENCODE-NEXT: 00240000
// ENCODE-NEXT: 00000009
// ENCODE-NEXT: 0000000A
// 17 words split across MEM address rows 3/4.
// ENCODE-NEXT: 0000001A
// ENCODE-NEXT: 01EBFFF0
// ENCODE-NEXT: 00000000
// ENCODE-NEXT: 00000001
// ENCODE-NEXT: 00000002
// ENCODE-NEXT: 00000003
// ENCODE-NEXT: 00000004
// ENCODE-NEXT: 00000005
// ENCODE-NEXT: 00000006
// ENCODE-NEXT: 00000007
// ENCODE-NEXT: 00000008
// ENCODE-NEXT: 00000009
// ENCODE-NEXT: 0000000A
// ENCODE-NEXT: 0000000B
// ENCODE-NEXT: 0000000C
// ENCODE-NEXT: 0000000D
// ENCODE-NEXT: 0000000E
// ENCODE-NEXT: 0000000F
// ENCODE-NEXT: 0000001A
// ENCODE-NEXT: 000C0000
// ENCODE-NEXT: 00000010
// 4-word read.
// ENCODE-NEXT: 0000001A
// ENCODE-NEXT: 126C4000
// Shim tile (2, 0).
// ENCODE-NEXT: 0000000F
// ENCODE-NEXT: 00007401
// ENCODE-NEXT: 0000000B
// ENCODE-NOT: {{.}}

module {
  aie.device(npu3) {
    aie.runtime_sequence() {
      aiex.control_packet {address = 0x29AE000 : ui32, data = array<i32: 1>, opcode = 0 : i32, stream_id = 0 : i32}
      aiex.control_packet {address = 0x46AE000 : ui32, data = array<i32: 2>, opcode = 2 : i32, stream_id = 3 : i32}
      aiex.control_packet {address = 0x2110000 : ui32, data = array<i32: 3>, opcode = 0 : i32, stream_id = 0 : i32}
      aiex.control_packet {address = 0x4300040 : ui32, data = array<i32: 4, 5>, opcode = 0 : i32, stream_id = 0 : i32}
      aiex.control_packet {address = 0x45FFFFC : ui32, data = array<i32: 6>, opcode = 0 : i32, stream_id = 0 : i32}
      aiex.control_packet {address = 0x21FFFF8 : ui32, data = array<i32: 7, 8, 9, 10>, opcode = 0 : i32, stream_id = 0 : i32}
      aiex.control_packet {address = 0x23FFFC0 : ui32, data = array<i32: 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16>, opcode = 0 : i32, stream_id = 0 : i32}
      aiex.control_packet {address = 0x2410000 : ui32, length = 4 : i32, opcode = 1 : i32, stream_id = 2 : i32}
      aiex.control_packet {address = 0x401D004 : ui32, data = array<i32: 11>, opcode = 0 : i32, stream_id = 0 : i32}
    }
  }
}
