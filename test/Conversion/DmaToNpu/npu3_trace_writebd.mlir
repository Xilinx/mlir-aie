//===- npu3_trace_writebd.mlir ---------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --aie-dma-to-npu %s | FileCheck %s

// A BD of the AIE4 shim trace DMA (TraceS2MM) is written in its own 9-word
// layout, at its channel's private pool: BD 3 of TraceS2MM 0 is at
// 0x18480 + 3 * 0x30 = 0x18510, BD 0 at 0x18480. The shim has no
// channel-local data BD ids, so these must not land on the data BDs with the
// same ids (0x18090, 0x18000). The trace BD has only a buffer address,
// length, burst length, AxCache, next BD and iteration fields; it has no
// packet-enable bit, so enable_packet must be 0 (npu3_control_mm2s_errors.mlir
// checks the refusal). Word 2 is the length in words, word 3 the burst length
// (64 bytes: 0, 512 bytes: 3).

// CHECK-LABEL: aie.device(npu3)
// CHECK: memref.global "private" constant @blockwrite_data_0 : memref<9xi32> = dense<[0, 0, 2048, 0, 0, 0, 0, 0, 0]>
// CHECK: memref.global "private" constant @blockwrite_data_1 : memref<9xi32> = dense<[0, 0, 2048, 50331648, 0, 0, 0, 0, 0]>
// CHECK: %[[D0:.*]] = memref.get_global @blockwrite_data_0
// CHECK-NEXT: aiex.npu.blockwrite(%[[D0]]) {address = 99600 : ui32}
// CHECK: %[[D1:.*]] = memref.get_global @blockwrite_data_1
// CHECK-NEXT: aiex.npu.blockwrite(%[[D1]]) {address = 99456 : ui32}
module {
  aie.device(npu3) {
    %shim = aie.tile(0, 0)
    aie.runtime_sequence(%arg0: memref<16xi32>) {
      aiex.npu.writebd {burst_length = 64 : i32, channel = 0 : i32, direction = 3 : i32, enable_packet = 0 : i32, bd_id = 3 : i32, buffer_length = 2048 : i32, buffer_offset = 0 : i32, column = 0 : i32, d0_size = 0 : i32, d0_stride = 0 : i32, d0_zero_after = 0 : i32, d0_zero_before = 0 : i32, d1_size = 0 : i32, d1_stride = 0 : i32, d1_zero_after = 0 : i32, d1_zero_before = 0 : i32, d2_size = 0 : i32, d2_stride = 0 : i32, d2_zero_after = 0 : i32, d2_zero_before = 0 : i32, iteration_current = 0 : i32, iteration_size = 0 : i32, iteration_stride = 0 : i32, lock_acq_enable = 0 : i32, lock_acq_id = 0 : i32, lock_acq_val = 0 : i32, lock_rel_id = 0 : i32, lock_rel_val = 0 : i32, next_bd = 0 : i32, out_of_order_id = 0 : i32, packet_id = 0 : i32, packet_type = 0 : i32, row = 0 : i32, use_next_bd = 0 : i32, valid_bd = 1 : i32}
      aiex.npu.writebd {burst_length = 512 : i32, channel = 0 : i32, direction = 3 : i32, enable_packet = 0 : i32, bd_id = 0 : i32, buffer_length = 2048 : i32, buffer_offset = 0 : i32, column = 0 : i32, d0_size = 0 : i32, d0_stride = 0 : i32, d0_zero_after = 0 : i32, d0_zero_before = 0 : i32, d1_size = 0 : i32, d1_stride = 0 : i32, d1_zero_after = 0 : i32, d1_zero_before = 0 : i32, d2_size = 0 : i32, d2_stride = 0 : i32, d2_zero_after = 0 : i32, d2_zero_before = 0 : i32, iteration_current = 0 : i32, iteration_size = 0 : i32, iteration_stride = 0 : i32, lock_acq_enable = 0 : i32, lock_acq_id = 0 : i32, lock_acq_val = 0 : i32, lock_rel_id = 0 : i32, lock_rel_val = 0 : i32, next_bd = 0 : i32, out_of_order_id = 0 : i32, packet_id = 0 : i32, packet_type = 0 : i32, row = 0 : i32, use_next_bd = 0 : i32, valid_bd = 1 : i32}
    }
  }
}
