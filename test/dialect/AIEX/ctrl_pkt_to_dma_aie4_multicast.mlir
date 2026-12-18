// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// RUN: aie-opt %s -aie-generate-column-control-overlay="configuration=true adaptive=false multicast-span=1" --aie-import-overlay -aie-dedup-ctrl-packet-multicast | FileCheck %s --check-prefix=DEDUP
// RUN: aie-opt %s -aie-generate-column-control-overlay="configuration=true adaptive=false multicast-span=1" --aie-import-overlay -aie-dedup-ctrl-packet-multicast -aie-ctrl-packet-to-dma | FileCheck %s
// RUN: aie-opt %s -aie-generate-column-control-overlay="configuration=true adaptive=false multicast-span=1" --aie-import-overlay -aie-dedup-ctrl-packet-multicast | aie-translate --aie-ctrlpkt-to-bin -aie-output-binary=false --aie-device-name=main | FileCheck %s --check-prefix=BIN

// Two shared writes use one multicast routing header (id 28). The
// following unicast to (0, 4) needs a new transfer and header (id 30)
// even though it uses the same ControlMM2S channel.

// DEDUP:      aiex.control_packet {address = 6292480 : ui32, data = array<i32: 1, 2, 3, 4>, multicast_id = 0 : i32
// DEDUP-NEXT: aiex.control_packet {address = 6292496 : ui32, data = array<i32: 5>, multicast_id = 0 : i32
// DEDUP-NEXT: aiex.control_packet {address = 8389632 : ui32, data = array<i32: 9>, opcode
// DEDUP:      aie.shim_dma_allocation @ctrlpkt_col0_mm2s_chan0(%{{.*}}, ControlMM2S, 0)
// DEDUP:      aie.ctrl_pkt_multicast = [{allocation = @ctrlpkt_col0_mm2s_chan0, {{.*}}, tiles = [#aie.tile<0, 2>, #aie.tile<0, 4>]}]

// BIN:      0000001C
// BIN-NEXT: 00600100
// BIN-NEXT: 00000001
// BIN-NEXT: 00000002
// BIN-NEXT: 00000003
// BIN-NEXT: 00000004
// BIN-NEXT: 00000104
// BIN-NEXT: 00000005
// BIN-NEXT: 0000001E
// BIN-NEXT: 00000100
// BIN-NEXT: 00000009

// CHECK-LABEL: aie.runtime_sequence
// CHECK: %[[TASK0:.*]] = aiex.dma_configure_task_for @ctrlpkt_col0_mm2s_chan0 {
// CHECK-NEXT: aie.dma_bd(%{{.*}} : memref<?xi32> offset = 0 len = 8)
// CHECK: aiex.dma_start_task(%[[TASK0]])
// CHECK: %[[TASK1:.*]] = aiex.dma_configure_task_for @ctrlpkt_col0_mm2s_chan0 {
// CHECK-NEXT: aie.dma_bd(%{{.*}} : memref<?xi32> offset = 8 len = 3)
// CHECK: aiex.dma_start_task(%[[TASK1]])

module {
  aie.device(npu3) @main {
    %t00 = aie.tile(0, 0)
    %t02 = aie.tile(0, 2)
    %t04 = aie.tile(0, 4)
    %c02 = aie.core(%t02) { aie.end }
    %c04 = aie.core(%t04) { aie.end }
    aie.runtime_sequence() attributes {aiex.batch_control_packets} {
      aiex.set_device @main
      aiex.control_packet_barrier {independent}
      aiex.control_packet {address = 0x600400 : ui32, data = array<i32: 1, 2, 3, 4>, opcode = 0 : i32, stream_id = 0 : i32}
      aiex.control_packet {address = 0x600410 : ui32, data = array<i32: 5>, opcode = 0 : i32, stream_id = 0 : i32}
      aiex.control_packet {address = 0x800400 : ui32, data = array<i32: 1, 2, 3, 4>, opcode = 0 : i32, stream_id = 0 : i32}
      aiex.control_packet {address = 0x800410 : ui32, data = array<i32: 5>, opcode = 0 : i32, stream_id = 0 : i32}
      aiex.control_packet {address = 0x800400 : ui32, data = array<i32: 9>, opcode = 0 : i32, stream_id = 0 : i32}
      aiex.control_packet_barrier {independent}
    }
  }
}
