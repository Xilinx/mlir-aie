//===- test_insert_trace_flows_aie4.mlir -----------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt %s -aie-insert-trace-flows | FileCheck %s
// RUN: aie-opt %s -aie-insert-trace-flows -aie-trace-to-config -aie-trace-pack-reg-writes -aie-inline-trace-config -aie-dma-to-npu | FileCheck %s --check-prefix=NPU

// On AIE4 the trace streams leave the trace units on Trace32 and drain
// through the shim's dedicated trace DMA (TraceS2MM channel 0, BD 3 of its
// private pool). The trace units of a compute tile share one timer. The
// register values are those aie-codegen writes for the same configuration.

// CHECK: aiex.npu.writebd {bd_id = 3 : i32,
// CHECK-SAME: buffer_length = 2048 : i32
// CHECK-SAME: channel = 0 : i32
// CHECK-SAME: direction = 3 : i32
// CHECK-SAME: enable_packet = 0 : i32
// CHECK: aie.packet_flow(1) {
// CHECK-NEXT: aie.packet_source<%[[CORE:.*]], Trace32 : 0>
// CHECK-NEXT: aie.packet_dest<%[[SHIM:.*]], DMATrace : 0>
// CHECK: aie.packet_flow(2) {
// CHECK-NEXT: aie.packet_source<%[[CORE]], Trace32 : 1>
// CHECK-NEXT: aie.packet_dest<%[[SHIM]], DMATrace : 0>
// CHECK: aie.packet_flow(3) {
// CHECK-NEXT: aie.packet_source<%{{.*}}, Trace32 : 0>
// CHECK-NEXT: aie.packet_dest<%[[SHIM]], DMATrace : 0>

// The register values equal aie-codegen's for the same configuration.
// Trace BD: 2048 words (8192 bytes), burst length 64 bytes (0), AxCache 0.
// NPU: memref.global "private" constant @[[BD:blockwrite_data_[0-9]+]] : memref<9xi32> = dense<[0, 0, 2048, 0, 0, 0, 0, 0, 0]>
// NPU-LABEL: aie.runtime_sequence
// Trace0_Control1: id 1, type core
// NPU: %[[V0:.*]] = arith.constant 1 : i32
// NPU-NEXT: %[[A0:.*]] = arith.constant 655572 : i32
// NPU-NEXT: aiex.npu.write32(%[[A0]], %[[V0]]) {column = 0 : i32, row = 2 : i32}
// Trace0_Control0: start BROADCAST_3 (221), stop BROADCAST_4 (222)
// NPU: %[[V1:.*]] = arith.constant -555941888 : i32
// NPU-NEXT: %[[A1:.*]] = arith.constant 655568 : i32
// NPU-NEXT: aiex.npu.write32(%[[A1]], %[[V1]]) {column = 0 : i32, row = 2 : i32}
// Trace0_Event0
// NPU: %[[V2:.*]] = arith.constant 62 : i32
// NPU-NEXT: %[[A2:.*]] = arith.constant 655584 : i32
// NPU-NEXT: aiex.npu.write32(%[[A2]], %[[V2]]) {column = 0 : i32, row = 2 : i32}
// Trace1_Control1: id 2, type mem
// NPU: %[[V3:.*]] = arith.constant 4098 : i32
// NPU-NEXT: %[[A3:.*]] = arith.constant 655604 : i32
// NPU-NEXT: aiex.npu.write32(%[[A3]], %[[V3]]) {column = 0 : i32, row = 2 : i32}
// Trace1_Control0
// NPU: %[[V4:.*]] = arith.constant -555941888 : i32
// NPU-NEXT: %[[A4:.*]] = arith.constant 655600 : i32
// NPU-NEXT: aiex.npu.write32(%[[A4]], %[[V4]]) {column = 0 : i32, row = 2 : i32}
// Trace1_Event0: DMA_S2MM_0_START_TASK (155)
// NPU: %[[V5:.*]] = arith.constant 155 : i32
// NPU-NEXT: %[[A5:.*]] = arith.constant 655616 : i32
// NPU-NEXT: aiex.npu.write32(%[[A5]], %[[V5]]) {column = 0 : i32, row = 2 : i32}
// memtile Trace_A_Control1: id 3, type memtile
// NPU: %[[V6:.*]] = arith.constant 12291 : i32
// NPU-NEXT: %[[A6:.*]] = arith.constant 276 : i32
// NPU-NEXT: aiex.npu.write32(%[[A6]], %[[V6]]) {column = 0 : i32, row = 1 : i32}
// memtile Trace_A_Control0: start 180, stop 181
// NPU: %[[V7:.*]] = arith.constant -1246494720 : i32
// NPU-NEXT: %[[A7:.*]] = arith.constant 272 : i32
// NPU-NEXT: aiex.npu.write32(%[[A7]], %[[V7]]) {column = 0 : i32, row = 1 : i32}
// memtile Trace_A_Event0
// NPU: %[[V8:.*]] = arith.constant 106 : i32
// NPU-NEXT: %[[A8:.*]] = arith.constant 288 : i32
// NPU-NEXT: aiex.npu.write32(%[[A8]], %[[V8]]) {column = 0 : i32, row = 1 : i32}
// core TIMER_CONTROL: reset on BROADCAST_3, once for both trace units
// NPU: %[[V9:.*]] = arith.constant 56576 : i32
// NPU-NEXT: %[[A9:.*]] = arith.constant 655632 : i32
// NPU-NEXT: aiex.npu.write32(%[[A9]], %[[V9]]) {column = 0 : i32, row = 2 : i32}
// memtile TIMER_A_CONTROL: reset on BROADCAST_3 (180)
// NPU: %[[V10:.*]] = arith.constant 46080 : i32
// NPU-NEXT: %[[A10:.*]] = arith.constant 304 : i32
// NPU-NEXT: aiex.npu.write32(%[[A10]], %[[V10]]) {column = 0 : i32, row = 1 : i32}
// Trace BD 3 at DMA_TRACE_S2MM_BD3_0 (0x18510), its address at word 1.
// NPU: %[[BDREF:.*]] = memref.get_global @[[BD]] : memref<9xi32>
// NPU-NEXT: aiex.npu.blockwrite(%[[BDREF]]) {address = 99600 : ui32}
// NPU-NEXT: arith.constant 0
// NPU-NEXT: aiex.npu.address_patch({{.*}}) buffer %{{.*}} {addr = 99604 : ui32}
// DMA_TRACE_S2MM_CTRL (0x18548): Controller_ID 15.
// NPU: %[[M13:.*]] = arith.constant 65280 : i32
// NPU-NEXT: %[[MV13:.*]] = arith.constant 3840 : i32
// NPU-NEXT: %[[MA13:.*]] = arith.constant 99656 : i32
// NPU-NEXT: aiex.npu.maskwrite32(%[[MA13]], %[[MV13]], %[[M13]]) {column = 0 : i32, row = 0 : i32}
// DMA_TRACE_S2MM_TASK_QUEUE: token issue, BD 3
// NPU: %[[V14:.*]] = arith.constant -2147483645 : i32
// NPU-NEXT: %[[A14:.*]] = arith.constant 99660 : i32
// NPU-NEXT: aiex.npu.write32(%[[A14]], %[[V14]]) {column = 0 : i32, row = 0 : i32}
// shim TIMER_A_CONTROL: reset on USER_EVENT_1 (249)
// NPU: %[[V15:.*]] = arith.constant 63744 : i32
// NPU-NEXT: %[[A15:.*]] = arith.constant 16528 : i32
// NPU-NEXT: aiex.npu.write32(%[[A15]], %[[V15]]) {column = 0 : i32, row = 0 : i32}
// EVENT_BROADCAST_A_3 <- USER_EVENT_1
// NPU: %[[V16:.*]] = arith.constant 249 : i32
// NPU-NEXT: %[[A16:.*]] = arith.constant 16572 : i32
// NPU-NEXT: aiex.npu.write32(%[[A16]], %[[V16]]) {column = 0 : i32, row = 0 : i32}
// EVENT_GENERATE_A
// NPU: %[[V17:.*]] = arith.constant 249 : i32
// NPU-NEXT: %[[A17:.*]] = arith.constant 16544 : i32
// NPU-NEXT: aiex.npu.write32(%[[A17]], %[[V17]]) {column = 0 : i32, row = 0 : i32}
// EVENT_BROADCAST_A_4 <- USER_EVENT_0 (248)
// NPU: %[[V18:.*]] = arith.constant 248 : i32
// NPU-NEXT: %[[A18:.*]] = arith.constant 16576 : i32
// NPU-NEXT: aiex.npu.write32(%[[A18]], %[[V18]]) {column = 0 : i32, row = 0 : i32}
// EVENT_GENERATE_A
// NPU: %[[V19:.*]] = arith.constant 248 : i32
// NPU-NEXT: %[[A19:.*]] = arith.constant 16544 : i32
// NPU-NEXT: aiex.npu.write32(%[[A19]], %[[V19]]) {column = 0 : i32, row = 0 : i32}

module {
  aie.device(npu3_1col) {
    %shim = aie.tile(0, 0)
    %mem = aie.tile(0, 1)
    %core = aie.tile(0, 2)
    aie.trace @core_trace(%core) {
      aie.trace.packet id = 1 type = core
      aie.trace.event <"INSTR_EVENT_0">
      aie.trace.start broadcast = 3
      aie.trace.stop broadcast = 4
    }
    aie.trace @mem_trace(%core) {
      aie.trace.packet id = 2 type = mem
      aie.trace.event <"DMA_S2MM_0_START_TASK">
      aie.trace.start broadcast = 3
      aie.trace.stop broadcast = 4
    }
    aie.trace @memtile_trace(%mem) {
      aie.trace.packet id = 3 type = memtile
      aie.trace.event <"PORT_RUNNING_0">
      aie.trace.start broadcast = 3
      aie.trace.stop broadcast = 4
    }
    aie.runtime_sequence(%out: memref<16xi32>) {
      aie.trace.host_config {buffer_size = 8192 : i32}
      aie.trace.start_config @core_trace
      aie.trace.start_config @mem_trace
      aie.trace.start_config @memtile_trace
    }
  }
}
