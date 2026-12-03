//===- aie4_switch32_512_bridge.mlir ---------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --aie-create-pathfinder-flows %s | FileCheck %s

// Routing across the AIE4 width bridge: the 32-bit switch's Switch512:k output
// is wired to the 512-bit switch's Switch32:k input. Both halves of a crossing
// must use the same k; a mismatch compiles but silently drops every packet.

// CHECK-LABEL: aie.device(npu3)

// Case 1: a shim-local crossing, Trace32 -> DMA:1 (trace_s2mm on the 512-bit
// switch), inside tile (0, 0).
// CHECK:      %[[shim0:.*]] = aie.tile(0, 0)
// CHECK:      aie.switchbox(%[[shim0]]) {
// CHECK-DAG:    aie.masterset(Switch512 : [[BR0:[0-9]]]
// CHECK-DAG:    aie.packet_rules(Trace32 : 0) {
// CHECK-DAG:    aie.packet_rules(Switch32 : [[BR0]]) {

// Case 2: a core trace to a shim crosses once; of the equal-cost crossings
// (memtile or shim) the shortest-path heap picks the memtile.
// CHECK:      %[[shim1:.*]] = aie.tile(1, 0)
// CHECK:      aie.switchbox(%[[shim1]]) {
// CHECK:        aie.masterset(DMA : 1,
// CHECK:        aie.packet_rules(North : {{[0-9]}}) {

// The core tile itself only touches the 32-bit switch: no bridge hop here.
// CHECK:      %[[core:.*]] = aie.tile(1, 2)
// CHECK:      aie.switchbox(%[[core]]) {
// CHECK-NOT:    Switch512
// CHECK-NOT:    Switch32
// CHECK:        aie.packet_rules(Trace32 : 0) {

// The memtile emits both index-matched halves of the required crossing.
// CHECK:      %[[mem:.*]] = aie.tile(1, 1)
// CHECK:      aie.switchbox(%[[mem]]) {
// CHECK-DAG:    aie.masterset(Switch512 : [[BR1:[0-9]]]
// CHECK-DAG:    aie.packet_rules(North32 : {{[0-9]}}) {
// CHECK-DAG:    aie.packet_rules(Switch32 : [[BR1]]) {

module {
  aie.device(npu3) {
    %shim0 = aie.tile(0, 0)
    %shim1 = aie.tile(1, 0)
    %core1 = aie.tile(1, 2)

    aie.packet_flow(1) {
      aie.packet_source<%shim0, Trace32 : 0>
      aie.packet_dest<%shim0, DMA : 1>
    } {keep_pkt_header = true}

    aie.packet_flow(2) {
      aie.packet_source<%core1, Trace32 : 0>
      aie.packet_dest<%shim1, DMA : 1>
    } {keep_pkt_header = true}
  }
}
