//===- test_trace_to_config_aie4.mlir --------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt %s -aie-trace-to-config | FileCheck %s
// RUN: aie-opt %s -aie-trace-to-config -aie-trace-pack-reg-writes -aie-inline-trace-config | FileCheck %s --check-prefix=PIPE

// An AIE4 compute tile has two trace units, both in its core module: Trace0
// for core events and Trace1 for memory and DMA events. Their events, timer
// and combo/edge registers are the core module's. A memtile and a shim have
// one trace unit each, Trace_A. Broadcast channel n is BROADCAST_n on every
// AIE4 tile, the shim included.

// CHECK-LABEL: aie.trace.config @core_trace_config
// CHECK-DAG: aie.trace.reg register = "Combo_Event_Inputs_A_D" field = "eventA" value = "INSTR_EVENT_0"
// CHECK-DAG: aie.trace.reg register = "Combo_Event_Inputs_A_D" field = "eventB" value = "INSTR_VECTOR"
// CHECK-DAG: aie.trace.reg register = "Combo_Event_Control_0_2" field = "combo0" value = 0
// CHECK-DAG: aie.trace.reg register = "Edge_Detection_Event_Control_0_1" field = "Edge_Detection_Event_0" value = "LOCK_STALL"
// CHECK-DAG: aie.trace.reg register = "Edge_Detection_Event_Control_0_1" field = "Edge_Detection_0_Trigger_Rising" value = 1
// CHECK-DAG: aie.trace.reg register = "Trace0_Control0" field = "Mode" value = 0
// CHECK-DAG: aie.trace.reg register = "Trace0_Control1" field = "ID" value = 1
// CHECK-DAG: aie.trace.reg register = "Trace0_Control1" field = "Packet_Type" value = 0
// CHECK-DAG: aie.trace.reg register = "Trace0_Control0" field = "Trace_Start_Event" value = 221
// CHECK-DAG: aie.trace.reg register = "Trace0_Control0" field = "Trace_Stop_Event" value = 222
// CHECK-DAG: aie.trace.reg register = "Trace0_Event0" field = "Trace_Event0" value = "INSTR_EVENT_0"
// CHECK-DAG: aie.trace.reg register = "Trace0_Event1" field = "Trace_Event4" value = "COMBO_EVENT_0"

// CHECK-LABEL: aie.trace.config @mem_trace_config
// CHECK-NOT: field = "Mode"
// CHECK-DAG: aie.trace.reg register = "Trace1_Control1" field = "ID" value = 2
// CHECK-DAG: aie.trace.reg register = "Trace1_Control1" field = "Packet_Type" value = 1
// CHECK-DAG: aie.trace.reg register = "Trace1_Control0" field = "Trace_Start_Event" value = 221
// CHECK-DAG: aie.trace.reg register = "Trace1_Control0" field = "Trace_Stop_Event" value = 222
// CHECK-DAG: aie.trace.reg register = "Trace1_Event0" field = "Trace_Event0" value = "DMA_S2MM_0_START_TASK"

// CHECK-LABEL: aie.trace.config @memtile_trace_config
// CHECK-DAG: aie.trace.reg register = "Trace_A_Control1" field = "ID" value = 3
// CHECK-DAG: aie.trace.reg register = "Trace_A_Control1" field = "Packet_Type" value = 3
// CHECK-DAG: aie.trace.reg register = "Trace_A_Control0" field = "Trace_Start_Event" value = 180
// CHECK-DAG: aie.trace.reg register = "Trace_A_Control0" field = "Trace_Stop_Event" value = 181
// CHECK-DAG: aie.trace.reg register = "Trace_A_Event0" field = "Trace_Event0" value = "PORT_RUNNING_0"

// CHECK-LABEL: aie.trace.config @shim_trace_config
// CHECK-DAG: aie.trace.reg register = "Trace_A_Control1" field = "ID" value = 4
// CHECK-DAG: aie.trace.reg register = "Trace_A_Control1" field = "Packet_Type" value = 2
// CHECK-DAG: aie.trace.reg register = "Trace_A_Control0" field = "Trace_Start_Event" value = 235
// CHECK-DAG: aie.trace.reg register = "Trace_A_Control0" field = "Trace_Stop_Event" value = 236
// CHECK-DAG: aie.trace.reg register = "Trace_A_Event0" field = "Trace_Event0" value = "USER_EVENT_0"

// The packed registers, with the values aie-codegen writes for the same
// configuration (XAIE_DEV_GEN_AIE4).
// PIPE-LABEL: aie.runtime_sequence
// Combo_Event_Inputs_A_D (0xa0400)
// PIPE: %[[V0:.*]] = arith.constant 17982 : i32
// PIPE-NEXT: %[[A0:.*]] = arith.constant 656384 : i32
// PIPE-NEXT: aiex.npu.write32(%[[A0]], %[[V0]]) {column = 0 : i32, row = 2 : i32}
// Combo_Event_Control_0_2 (0xa0408)
// PIPE: %[[V1:.*]] = arith.constant 0 : i32
// PIPE-NEXT: %[[A1:.*]] = arith.constant 656392 : i32
// PIPE-NEXT: aiex.npu.write32(%[[A1]], %[[V1]]) {column = 0 : i32, row = 2 : i32}
// Edge_Detection_Event_Control_0_1 (0xa0410)
// PIPE: %[[V2:.*]] = arith.constant 565 : i32
// PIPE-NEXT: %[[A2:.*]] = arith.constant 656400 : i32
// PIPE-NEXT: aiex.npu.write32(%[[A2]], %[[V2]]) {column = 0 : i32, row = 2 : i32}
// Trace0_Control0 (0xa00d0)
// PIPE: %[[V3:.*]] = arith.constant -555941888 : i32
// PIPE-NEXT: %[[A3:.*]] = arith.constant 655568 : i32
// PIPE-NEXT: aiex.npu.write32(%[[A3]], %[[V3]]) {column = 0 : i32, row = 2 : i32}
// Trace0_Control1 (0xa00d4)
// PIPE: %[[V4:.*]] = arith.constant 1 : i32
// PIPE-NEXT: %[[A4:.*]] = arith.constant 655572 : i32
// PIPE-NEXT: aiex.npu.write32(%[[A4]], %[[V4]]) {column = 0 : i32, row = 2 : i32}
// Trace0_Event0 (0xa00e0)
// PIPE: %[[V5:.*]] = arith.constant 3491390 : i32
// PIPE-NEXT: %[[A5:.*]] = arith.constant 655584 : i32
// PIPE-NEXT: aiex.npu.write32(%[[A5]], %[[V5]]) {column = 0 : i32, row = 2 : i32}
// Trace0_Event1 (0xa00e4)
// PIPE: %[[V6:.*]] = arith.constant 17 : i32
// PIPE-NEXT: %[[A6:.*]] = arith.constant 655588 : i32
// PIPE-NEXT: aiex.npu.write32(%[[A6]], %[[V6]]) {column = 0 : i32, row = 2 : i32}
// Trace1_Control1 (0xa00f4)
// PIPE: %[[V7:.*]] = arith.constant 4098 : i32
// PIPE-NEXT: %[[A7:.*]] = arith.constant 655604 : i32
// PIPE-NEXT: aiex.npu.write32(%[[A7]], %[[V7]]) {column = 0 : i32, row = 2 : i32}
// Trace1_Control0 (0xa00f0)
// PIPE: %[[V8:.*]] = arith.constant -555941888 : i32
// PIPE-NEXT: %[[A8:.*]] = arith.constant 655600 : i32
// PIPE-NEXT: aiex.npu.write32(%[[A8]], %[[V8]]) {column = 0 : i32, row = 2 : i32}
// Trace1_Event0 (0xa0100)
// PIPE: %[[V9:.*]] = arith.constant 155 : i32
// PIPE-NEXT: %[[A9:.*]] = arith.constant 655616 : i32
// PIPE-NEXT: aiex.npu.write32(%[[A9]], %[[V9]]) {column = 0 : i32, row = 2 : i32}
// memtile Trace_A_Control1 (0x114)
// PIPE: %[[V10:.*]] = arith.constant 12291 : i32
// PIPE-NEXT: %[[A10:.*]] = arith.constant 276 : i32
// PIPE-NEXT: aiex.npu.write32(%[[A10]], %[[V10]]) {column = 0 : i32, row = 1 : i32}
// memtile Trace_A_Control0 (0x110)
// PIPE: %[[V11:.*]] = arith.constant -1246494720 : i32
// PIPE-NEXT: %[[A11:.*]] = arith.constant 272 : i32
// PIPE-NEXT: aiex.npu.write32(%[[A11]], %[[V11]]) {column = 0 : i32, row = 1 : i32}
// memtile Trace_A_Event0 (0x120)
// PIPE: %[[V12:.*]] = arith.constant 106 : i32
// PIPE-NEXT: %[[A12:.*]] = arith.constant 288 : i32
// PIPE-NEXT: aiex.npu.write32(%[[A12]], %[[V12]]) {column = 0 : i32, row = 1 : i32}
// shim Trace_A_Control1 (0x4124)
// PIPE: %[[V13:.*]] = arith.constant 8196 : i32
// PIPE-NEXT: %[[A13:.*]] = arith.constant 16676 : i32
// PIPE-NEXT: aiex.npu.write32(%[[A13]], %[[V13]]) {column = 0 : i32, row = 0 : i32}
// shim Trace_A_Control0 (0x4120)
// PIPE: %[[V14:.*]] = arith.constant -320143360 : i32
// PIPE-NEXT: %[[A14:.*]] = arith.constant 16672 : i32
// PIPE-NEXT: aiex.npu.write32(%[[A14]], %[[V14]]) {column = 0 : i32, row = 0 : i32}
// shim Trace_A_Event0 (0x4130)
// PIPE: %[[V15:.*]] = arith.constant 248 : i32
// PIPE-NEXT: %[[A15:.*]] = arith.constant 16688 : i32
// PIPE-NEXT: aiex.npu.write32(%[[A15]], %[[V15]]) {column = 0 : i32, row = 0 : i32}

aie.device(npu3) {
  %shim = aie.tile(0, 0)
  %mem = aie.tile(0, 1)
  %core = aie.tile(0, 2)

  aie.trace @core_trace(%core) {
    aie.trace.mode "Event-Time"
    aie.trace.packet id=1 type="core"
    aie.trace.combo_event<0> <"INSTR_EVENT_0"> AND <"INSTR_VECTOR">
    aie.trace.edge_event<0> event=<"LOCK_STALL"> trigger=RISING
    aie.trace.event<"INSTR_EVENT_0">
    aie.trace.event<"INSTR_VECTOR">
    aie.trace.event<"LOCK_STALL">
    aie.trace.event<"NONE">
    aie.trace.event<"COMBO_EVENT_0">
    aie.trace.start broadcast=3
    aie.trace.stop broadcast=4
  }

  aie.trace @mem_trace(%core) {
    aie.trace.packet id=2 type="mem"
    aie.trace.event<"DMA_S2MM_0_START_TASK">
    aie.trace.start broadcast=3
    aie.trace.stop broadcast=4
  }

  aie.trace @memtile_trace(%mem) {
    aie.trace.packet id=3 type="memtile"
    aie.trace.event<"PORT_RUNNING_0">
    aie.trace.start broadcast=3
    aie.trace.stop broadcast=4
  }

  aie.trace @shim_trace(%shim) {
    aie.trace.packet id=4 type="shimtile"
    aie.trace.event<"USER_EVENT_0">
    aie.trace.start broadcast=3
    aie.trace.stop broadcast=4
  }

  aie.runtime_sequence(%arg0: memref<16xi32>) {
    aie.trace.start_config @core_trace
    aie.trace.start_config @mem_trace
    aie.trace.start_config @memtile_trace
    aie.trace.start_config @shim_trace
  }
}
