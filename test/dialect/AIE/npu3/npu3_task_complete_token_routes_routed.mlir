//===- npu3_task_complete_token_routes_routed.mlir -------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --split-input-file --aie-assign-task-complete-token-routes --aie-create-pathfinder-flows %s | FileCheck %s
// RUN: aie-opt --split-input-file --aie-assign-task-complete-token-routes %s | FileCheck %s --check-prefix=IDS

// The tokens of three columns share one packet id and merge on the 32-bit
// network into Controller32:0 of the shim tile in column 0.

// CHECK: aie.switchbox(%{{.*}}tile_0_0) {
// CHECK: aie.masterset(Controller32 : 0, %{{.*}})
// CHECK-DAG: aie.packet_rules(East32 : 0) {
// CHECK-DAG: aie.packet_rules(Control32 : 1) {
// CHECK-DAG: aie.packet_rules(Control32 : 0) {
// CHECK: aie.switchbox(%{{.*}}tile_1_0) {
// CHECK: aie.masterset(West32 : 0, %{{.*}})
// CHECK-DAG: aie.packet_rules(East32 : 0) {
// CHECK-DAG: aie.packet_rules(Control32 : 1) {
// CHECK-DAG: aie.packet_rules(Control32 : 0) {
// CHECK: aie.switchbox(%{{.*}}tile_2_0) {
// CHECK: aie.masterset(West32 : 0, %{{.*}})
// CHECK-DAG: aie.packet_rules(Control32 : 1) {
// CHECK-DAG: aie.packet_rules(Control32 : 0) {
// CHECK-NOT: aie.packet_flow

module {
  aie.device(npu3) {
    %s0 = aie.tile(0, 0)
    %s1 = aie.tile(1, 0)
    %s2 = aie.tile(2, 0)
  }
}

// -----

// A shim without a controller id whose port the design routes to the
// controller takes the route's id, and its other port uses it too.

// IDS-LABEL: @adopts_routed_id
// IDS: %[[S0:.*]] = aie.tile(0, 0) {controller_id = #aie.packet_info<pkt_id = 1>}
// IDS: aie.packet_flow(1) {
// IDS-NEXT: aie.packet_source<%[[S0]], Control32 : 0>
// IDS: aie.packet_flow(1) {
// IDS-NEXT: aie.packet_source<%[[S0]], Control32 : 1>
// IDS-NEXT: aie.packet_dest<%[[S0]], Controller32 : 0>
// IDS-NOT: aie.packet_flow
module @adopts_routed_id {
  aie.device(npu3) {
    %s0 = aie.tile(0, 0)
    aie.packet_flow(1) {
      aie.packet_source<%s0, Control32 : 0>
      aie.packet_dest<%s0, Controller32 : 0>
    }
  }
}

// -----

// Both ports already routed: no flow is added, but the shim still takes the
// routes' id.

// IDS-LABEL: @all_ports_routed
// IDS: %[[S0:.*]] = aie.tile(0, 0) {controller_id = #aie.packet_info<pkt_id = 2>}
// IDS: aie.packet_flow(2) {
// IDS-NEXT: aie.packet_source<%[[S0]], Control32 : 0>
// IDS: aie.packet_flow(2) {
// IDS-NEXT: aie.packet_source<%[[S0]], Control32 : 1>
// IDS-NOT: aie.packet_flow
module @all_ports_routed {
  aie.device(npu3) {
    %s0 = aie.tile(0, 0)
    aie.packet_flow(2) {
      aie.packet_source<%s0, Control32 : 0>
      aie.packet_dest<%s0, Controller32 : 0>
    }
    aie.packet_flow(2) {
      aie.packet_source<%s0, Control32 : 1>
      aie.packet_dest<%s0, Controller32 : 0>
    }
  }
}
