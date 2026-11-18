//===- control_packets_npu2_stream_id.mlir ---------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// The AIE2 control word shifts the stream ID into bits 28-24 without masking
// it: a wider ID spills into the bits above (the reserved bits and the parity
// bit), as it always has. This pins that encoding.

// RUN: aie-translate --aie-ctrlpkt-to-bin -aie-output-binary=false %s | FileCheck %s

// CHECK: 80000000
// CHECK-NEXT: A8010010
// CHECK-NEXT: 00000001
// CHECK-NEXT: 80000000
// CHECK-NEXT: FF010010
// CHECK-NEXT: 00000001
module {
  aie.device(npu2) {
    %tile_1_2 = aie.tile(1, 2) {controller_id = #aie.packet_info<pkt_type = 0, pkt_id = 0>}
    aie.runtime_sequence() {
      aiex.control_packet {address = 0x02210010 : ui32, data = array<i32: 1>, opcode = 0 : i32, stream_id = 40 : i32}
      aiex.control_packet {address = 0x02210010 : ui32, data = array<i32: 1>, opcode = 0 : i32, stream_id = -1 : i32}
    }
  }
}
