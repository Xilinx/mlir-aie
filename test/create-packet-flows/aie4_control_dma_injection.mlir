// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// RUN: aie-opt --split-input-file %s --aie-create-pathfinder-flows | FileCheck %s --check-prefix=ROUTE
// RUN: aie-opt --split-input-file %s --aie-create-pathfinder-flows="circuit-switch-hops=false" | FileCheck %s --check-prefix=ROUTE

// Both control DMA channels inject through their own circuit-switched ports,
// which carry the priority mark of their flows.
// ROUTE-LABEL: aie.device(npu3_1col)
// ROUTE-DAG: aie.connect<DMAControl : 0, {{.*}}> {aie.priority_route}
// ROUTE-DAG: aie.connect<DMAControl : 1, {{.*}}> {aie.priority_route}
// ROUTE-DAG: aie.masterset(TileControl : 0, {{.*}})

aie.device(npu3_1col) {
  %shim = aie.tile(0, 0)
  %mem = aie.tile(0, 1)
  %core = aie.tile(0, 3)
  aie.packet_flow(26) {
    aie.packet_source<%shim, DMAControl : 0>
    aie.packet_dest<%mem, TileControl : 0>
  } {keep_pkt_header = false, priority_route = true}
  aie.packet_flow(29) {
    aie.packet_source<%shim, DMAControl : 1>
    aie.packet_dest<%core, TileControl : 0>
  } {keep_pkt_header = false, priority_route = true}
}

// -----

// Two flows from one control DMA port share one circuit connection, emitted
// once, and split by packet id further up.
// ROUTE-LABEL: aie.device(npu3_1col)
// ROUTE: aie.switchbox(%shim_noc_tile_0_0) {
// ROUTE-NEXT: aie.connect<DMAControl : 0, NorthControl : 0>
// ROUTE-NEXT: }
// ROUTE: aie.packet_rules(SouthControl : 0)

aie.device(npu3_1col) {
  %shim = aie.tile(0, 0)
  %mem = aie.tile(0, 1)
  %core = aie.tile(0, 2)
  aie.packet_flow(3) {
    aie.packet_source<%shim, DMAControl : 0>
    aie.packet_dest<%mem, TileControl : 0>
  }
  aie.packet_flow(4) {
    aie.packet_source<%shim, DMAControl : 0>
    aie.packet_dest<%core, TileControl : 0>
  }
}

// -----

// A control DMA that reaches only its shim's own tile controller is
// packet-switched, so the masterset drops the header.
// ROUTE-LABEL: aie.device(npu3_1col)
// ROUTE-NOT: aie.connect<DMAControl
// ROUTE: %[[MSET:.*]] = aie.masterset(TileControl : 0, %[[AMSEL:[0-9]+]]) {keep_pkt_header = false}
// ROUTE-NEXT: aie.packet_rules(DMAControl : 0) {
// ROUTE-NEXT: aie.rule(31, 0, %[[AMSEL]])
// ROUTE-NEXT: }
// ROUTE-NOT: aie.connect<DMAControl

aie.device(npu3_1col) {
  %shim = aie.tile(0, 0)
  aie.packet_flow(0) {
    aie.packet_source<%shim, DMAControl : 0>
    aie.packet_dest<%shim, TileControl : 0>
  } {keep_pkt_header = false}
}

// -----

// A control DMA sending one id to its shim's own tile controller and others
// further up is split by packet rules at the shim, with no round trip
// through the memtile.
// ROUTE-LABEL: aie.device(npu3_1col)
// ROUTE-NOT: aie.connect<DMAControl
// ROUTE-NOT: {{[(<](North|South) : }}
// ROUTE: aie.switchbox(%shim_noc_tile_0_0) {
// ROUTE-DAG: aie.masterset(TileControl : 0, %[[TCT:[0-9]+]]) {keep_pkt_header = false}
// ROUTE-DAG: aie.masterset(NorthControl : 0, %[[UP:[0-9]+]])
// ROUTE: aie.packet_rules(DMAControl : 0) {
// ROUTE-DAG: aie.rule(31, 0, %[[TCT]])
// ROUTE-DAG: aie.rule(31, 1, %[[UP]])
// ROUTE-DAG: aie.rule(31, 2, %[[UP]])
// ROUTE: aie.switchbox(%mem_tile_0_1) {
// ROUTE: aie.packet_rules(SouthControl : 0) {
// ROUTE: aie.switchbox(%tile_0_2) {
// ROUTE: aie.packet_rules(SouthControl : 0) {
// ROUTE-NOT: aie.connect<DMAControl
// ROUTE-NOT: {{[(<](North|South) : }}

aie.device(npu3_1col) {
  %shim = aie.tile(0, 0)
  %mem = aie.tile(0, 1)
  %core = aie.tile(0, 2)
  aie.packet_flow(0) {
    aie.packet_source<%shim, DMAControl : 0>
    aie.packet_dest<%shim, TileControl : 0>
  } {keep_pkt_header = false}
  aie.packet_flow(1) {
    aie.packet_source<%shim, DMAControl : 0>
    aie.packet_dest<%mem, TileControl : 0>
  } {keep_pkt_header = false}
  aie.packet_flow(2) {
    aie.packet_source<%shim, DMAControl : 0>
    aie.packet_dest<%core, TileControl : 0>
  } {keep_pkt_header = false}
}
