//===- npu3_control_mm2s.mlir ----------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// An AIE4 shim's ControlMM2S channels run BDs from private pools of 8, with a
// linear layout of their own (aie-codegen DMA_CONTROL_MM2S_<ch>_BD<n>):
// word 1 the buffer address, word 2 a 24-bit buffer length, word 3 the burst
// length, word 5 packet enable and next BD, word 8 the packet id.

// RUN: aie-opt --split-input-file --aie-dma-to-npu %s | FileCheck %s

// Channel 0 BD 0 at 0x18300 (DMA_CONTROL_MM2S_0_BD0_0), its address word
// patched at 0x18304 and the BD pushed to DMA_CONTROL_MM2S_0_TASK_QUEUE
// (0x18564) with a task-complete token. Channel 1 BD 7 at 0x58450, in the
// upper application bank, pushed at 0x58564.
// CHECK-LABEL: aie.device(npu3)
// CHECK: memref.global "private" constant @blockwrite_data_0 : memref<9xi32> = dense<[0, 0, 36, 50331648, 0, 0, 0, 0, 0]>
// CHECK: memref.global "private" constant @blockwrite_data_1 : memref<9xi32> = dense<[0, 0, 18, 50331648, 0, 0, 0, 0, 0]>
// CHECK: aie.runtime_sequence @seq
// CHECK: aiex.npu.blockwrite(%{{.*}}) {address = 99072 : ui32}
// CHECK: aiex.npu.address_patch(%{{.*}} : i32) {addr = 99076 : ui32, arg_idx = 0 : i32}
// CHECK: %[[TOKEN:.*]] = arith.constant -2147483648 : i32
// CHECK: %[[Q0:.*]] = arith.constant 99684 : i32
// CHECK: aiex.npu.write32(%[[Q0]], %[[TOKEN]])
// The wait is on ControlMM2S (direction 2) channel 0 of the shim.
// CHECK: %[[DIR:.*]] = arith.constant 2 : i32
// CHECK: aiex.npu.sync(%{{.*}}, %{{.*}}, %[[DIR]], %{{.*}}, %{{.*}}, %{{.*}})
// CHECK: aiex.npu.blockwrite(%{{.*}}) {address = 361552 : ui32}
// CHECK: %[[OFF:.*]] = arith.constant 16 : i32
// CHECK: aiex.npu.address_patch(%[[OFF]] : i32) {addr = 361556 : ui32, arg_idx = 1 : i32}
// CHECK: %[[BD7:.*]] = arith.constant 7 : i32
// CHECK: %[[Q1:.*]] = arith.constant 361828 : i32
// CHECK: aiex.npu.write32(%[[Q1]], %[[BD7]])
aie.device(npu3) {
  %shim = aie.tile(0, 0)
  aie.shim_dma_allocation @ctrl0(%shim, ControlMM2S, 0)
  aie.shim_dma_allocation @ctrl1(%shim, ControlMM2S, 1)
  aie.runtime_sequence @seq(%arg0 : memref<64xi32>, %arg1 : memref<64xi32>) {
    aiex.npu.dma_memcpy_nd(%arg0[0, 0, 0, 0][1, 1, 1, 36][0, 0, 0, 1]) {id = 0 : i64, issue_token = true, metadata = @ctrl0} : memref<64xi32>
    aiex.npu.dma_wait {symbol = @ctrl0}
    aiex.npu.dma_memcpy_nd(%arg1[0, 0, 0, 4][1, 1, 1, 18][0, 0, 0, 1]) {id = 7 : i64, metadata = @ctrl1} : memref<64xi32>
  }
}

// -----

// A packet-switched ControlMM2S BD: Enable_Packet (word 5 [31]) and the packet
// id (word 8 [4:0]). The BD has no packet type field; type 0 needs no channel
// setting.
// CHECK-LABEL: aie.device(npu3)
// CHECK: memref.global "private" constant @blockwrite_data_0 : memref<9xi32> = dense<[0, 0, 256, 50331648, 0, -2147483648, 0, 0, 3]>
// CHECK-NOT: aiex.npu.maskwrite32
// CHECK: aiex.npu.blockwrite(%{{.*}}) {address = 99168 : ui32}
aie.device(npu3) {
  %shim = aie.tile(0, 0)
  aie.shim_dma_allocation @ctrl0(%shim, ControlMM2S, 0)
  aie.runtime_sequence @pkt(%arg0 : memref<256xi32>) {
    aiex.npu.dma_memcpy_nd(%arg0[0, 0, 0, 0][1, 1, 1, 256][0, 0, 0, 1], packet = <pkt_type = 0, pkt_id = 3>) {id = 2 : i64, metadata = @ctrl0} : memref<256xi32>
  }
}
