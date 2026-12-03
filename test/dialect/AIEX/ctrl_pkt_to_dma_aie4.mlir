//===- ctrl_pkt_to_dma_aie4.mlir -------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// AIE4 control packets go out on each column's ControlMM2S channel. Each
// packet is a transfer of its own: AIE4 applies only the first packet of a
// transfer that holds several behind their own stream headers.

// RUN: aie-opt %s -aie-ctrl-packet-infer-tiles -aie-ctrl-packet-to-dma | FileCheck %s
// RUN: aie-opt %s -aie-ctrl-packet-infer-tiles -aie-ctrl-packet-to-dma -aie-materialize-bd-chains -aie-substitute-shim-dma-allocations -aie-assign-runtime-sequence-bd-ids -aie-dma-tasks-to-npu -aie-dma-to-npu | FileCheck %s --check-prefix=NPU

// Core tile row 3 is encoded as address row 7.
// CHECK-LABEL: aie.device(npu3) {
// CHECK-DAG: aie.tile(1, 3) {controller_id = #aie.packet_info<pkt_id = 29>}
// CHECK-DAG: aie.tile(0, 3) {controller_id = #aie.packet_info<pkt_id = 29>}
// CHECK: aie.runtime_sequence(%[[ARG0:.*]]: memref<?xi32>) {
// Two one-word writes to one tile: two 3-word transfers on column 0's
// ControlMM2S channel, each awaited before the next.
// CHECK: %[[T0:.*]] = aiex.dma_configure_task_for @ctrlpkt_col0_mm2s_chan0 {
// CHECK-NEXT: aie.dma_bd(%[[ARG0]] : memref<?xi32> offset = 0 len = 3)
// CHECK: aiex.dma_start_task(%[[T0]])
// CHECK-NEXT: aiex.dma_await_task(%[[T0]])
// CHECK: %[[T1:.*]] = aiex.dma_configure_task_for @ctrlpkt_col0_mm2s_chan0 {
// CHECK-NEXT: aie.dma_bd(%[[ARG0]] : memref<?xi32> offset = 3 len = 3)
// CHECK: aiex.dma_await_task(%[[T1]])
// A 16-word write: 18 words.
// CHECK: %[[T2:.*]] = aiex.dma_configure_task_for @ctrlpkt_col0_mm2s_chan0 {
// CHECK-NEXT: aie.dma_bd(%[[ARG0]] : memref<?xi32> offset = 6 len = 18)
// CHECK: aiex.dma_await_task(%[[T2]])
// Column 1 has its own channel.
// CHECK: %[[T3:.*]] = aiex.dma_configure_task_for @ctrlpkt_col1_mm2s_chan0 {
// CHECK-NEXT: aie.dma_bd(%[[ARG0]] : memref<?xi32> offset = 24 len = 3)
// CHECK: aiex.dma_await_task(%[[T3]])

// The transfers become ControlMM2S BD 0 of each column's channel 0
// (0x18300, and 0x2018300 in column 1), queued at 0x18564 / 0x2018564 and
// awaited on ControlMM2S (direction 2) channel 0.
// NPU-LABEL: aie.device(npu3) {
// NPU-DAG: memref.global "private" constant @blockwrite_data_0 : memref<9xi32> = dense<[0, 0, 3, 50331648, 0, 0, 0, 0, 0]>
// NPU-DAG: memref.global "private" constant @blockwrite_data_2 : memref<9xi32> = dense<[0, 24, 18, 50331648, 0, 0, 0, 0, 0]>
// NPU: aiex.npu.blockwrite(%{{.*}}) {address = 99072 : ui32}
// NPU: aiex.npu.address_patch(%{{.*}} : i32) {addr = 99076 : ui32, arg_idx = 0 : i32}
// NPU: %[[Q:.*]] = arith.constant 99684 : i32
// NPU-NEXT: aiex.npu.write32(%[[Q]], %{{.*}})
// NPU: %[[DIR:.*]] = arith.constant 2 : i32
// NPU: aiex.npu.sync(%{{.*}}, %{{.*}}, %[[DIR]], %{{.*}}, %{{.*}}, %{{.*}})
// NPU: aiex.npu.blockwrite(%{{.*}}) {address = 99072 : ui32}
// NPU: %[[OFF1:.*]] = arith.constant 12 : i32
// NPU: aiex.npu.address_patch(%[[OFF1]] : i32) {addr = 99076 : ui32, arg_idx = 0 : i32}
// NPU: aiex.npu.blockwrite(%{{.*}}) {address = 99072 : ui32}
// NPU: %[[OFF2:.*]] = arith.constant 24 : i32
// NPU: aiex.npu.address_patch(%[[OFF2]] : i32) {addr = 99076 : ui32, arg_idx = 0 : i32}
// NPU: aiex.npu.blockwrite(%{{.*}}) {address = 33653504 : ui32}
// NPU: %[[OFF3:.*]] = arith.constant 96 : i32
// NPU: aiex.npu.address_patch(%[[OFF3]] : i32) {addr = 33653508 : ui32, arg_idx = 0 : i32}
// NPU: arith.constant 33654116 : i32

aie.device(npu3) {
  %shim0 = aie.tile(0, 0)
  %shim1 = aie.tile(1, 0)
  aie.runtime_sequence() {
    aiex.control_packet {address = 0x700000 : ui32, data = array<i32: 100>, opcode = 0 : i32, stream_id = 0 : i32}
    aiex.control_packet {address = 0x700004 : ui32, data = array<i32: 200>, opcode = 0 : i32, stream_id = 0 : i32}
    aiex.control_packet {address = 0x7AE000 : ui32, data = array<i32: 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15>, opcode = 0 : i32, stream_id = 0 : i32}
    aiex.control_packet {address = 0x2700000 : ui32, data = array<i32: 300>, opcode = 0 : i32, stream_id = 0 : i32}
  }
  aie.shim_dma_allocation @ctrlpkt_col0_mm2s_chan0(%shim0, ControlMM2S, 0) {aie.is_ctrl_pkt_overlay}
  aie.shim_dma_allocation @ctrlpkt_col1_mm2s_chan0(%shim1, ControlMM2S, 0) {aie.is_ctrl_pkt_overlay}
}
