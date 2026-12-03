//===- ctrl_pkt_multicast_dedup_memtile_aie4.mlir --------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// An AIE4 memtile window spans five 1 MiB address rows, so writes are only
// merged into a multicast when their offsets within the whole window match.

// RUN: aie-opt --split-input-file -aie-dedup-ctrl-packet-multicast %s | FileCheck %s

// CHECK-LABEL: module @different_offsets
// CHECK-NOT:     multicast_id
// CHECK:         aiex.control_packet {address = 2097152 : ui32, data = array<i32: 7>, opcode = 0 : i32, stream_id = 0 : i32}
// CHECK-NOT:     multicast_id
// CHECK:         aiex.control_packet {address = 36700160 : ui32, data = array<i32: 7>, opcode = 0 : i32, stream_id = 0 : i32}
// CHECK-NOT:     multicast_id
// CHECK:       aie.device(npu3) @overlay

// (0,1) at window offset 0x100000, (1,1) at 0x200000.
module @different_offsets {
  aie.device(npu3) @main {
    %s0 = aie.tile(0, 0)
    %m0 = aie.tile(0, 1) {controller_id = #aie.packet_info<pkt_type = 0, pkt_id = 27>}
    %m1 = aie.tile(1, 1) {controller_id = #aie.packet_info<pkt_type = 0, pkt_id = 26>}
    aie.shim_dma_allocation @ctrlpkt_col0_mm2s_chan0 (%s0, ControlMM2S, 0) {aie.is_ctrl_pkt_overlay}
    aie.runtime_sequence() {
      aiex.set_device @main
      aiex.control_packet_barrier {independent}
      aiex.control_packet {address = 0x200000 : ui32, data = array<i32: 7>, opcode = 0 : i32, stream_id = 0 : i32}
      aiex.control_packet {address = 0x2300000 : ui32, data = array<i32: 7>, opcode = 0 : i32, stream_id = 0 : i32}
    }
  } {overlay = @overlay}
  aie.device(npu3) @overlay {
    %shim = aie.tile(0, 0)
    aie.shim_dma_allocation @ctrlpkt_col0_mm2s_chan0 (%shim, ControlMM2S, 0) {aie.is_ctrl_pkt_overlay}
  } {aie.ctrl_pkt_multicast = [{allocation = @ctrlpkt_col0_mm2s_chan0, packet_id = 28 : i32, tiles = [#aie.tile<0, 1>, #aie.tile<1, 1>]}], aie.is_ctrl_pkt_overlay}
}

// -----

// CHECK-LABEL: module @equal_offsets
// CHECK:         aiex.control_packet {address = 2097152 : ui32, data = array<i32: 7>, multicast_id = 0 : i32, opcode = 0 : i32, stream_id = 0 : i32}
// CHECK-NOT:     aiex.control_packet
// CHECK:       aie.device(npu3) @overlay

// Both at window offset 0x100000.
module @equal_offsets {
  aie.device(npu3) @main {
    %s0 = aie.tile(0, 0)
    %m0 = aie.tile(0, 1) {controller_id = #aie.packet_info<pkt_type = 0, pkt_id = 27>}
    %m1 = aie.tile(1, 1) {controller_id = #aie.packet_info<pkt_type = 0, pkt_id = 26>}
    aie.shim_dma_allocation @ctrlpkt_col0_mm2s_chan0 (%s0, ControlMM2S, 0) {aie.is_ctrl_pkt_overlay}
    aie.runtime_sequence() {
      aiex.set_device @main
      aiex.control_packet_barrier {independent}
      aiex.control_packet {address = 0x200000 : ui32, data = array<i32: 7>, opcode = 0 : i32, stream_id = 0 : i32}
      aiex.control_packet {address = 0x2200000 : ui32, data = array<i32: 7>, opcode = 0 : i32, stream_id = 0 : i32}
    }
  } {overlay = @overlay}
  aie.device(npu3) @overlay {
    %shim = aie.tile(0, 0)
    aie.shim_dma_allocation @ctrlpkt_col0_mm2s_chan0 (%shim, ControlMM2S, 0) {aie.is_ctrl_pkt_overlay}
  } {aie.ctrl_pkt_multicast = [{allocation = @ctrlpkt_col0_mm2s_chan0, packet_id = 28 : i32, tiles = [#aie.tile<0, 1>, #aie.tile<1, 1>]}], aie.is_ctrl_pkt_overlay}
}
