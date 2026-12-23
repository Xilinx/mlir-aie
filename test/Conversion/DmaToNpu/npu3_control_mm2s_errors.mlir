//===- npu3_control_mm2s_errors.mlir ---------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// What an AIE4 ControlMM2S BD cannot express.

// RUN: aie-opt --split-input-file --verify-diagnostics --aie-dma-to-npu %s

aie.device(npu3) {
  %shim = aie.tile(0, 0)
  aie.shim_dma_allocation @ctrl0(%shim, ControlMM2S, 0)
  aie.runtime_sequence @nd(%arg0 : memref<256xi32>) {
    // expected-error@+2 {{ControlMM2S buffer descriptors have no addressing dimensions: the transfer must be contiguous}}
    // expected-error@+1 {{failed to legalize operation 'aiex.npu.dma_memcpy_nd'}}
    aiex.npu.dma_memcpy_nd(%arg0[0, 0, 0, 0][1, 1, 4, 8][0, 0, 16, 1]) {id = 0 : i64, metadata = @ctrl0} : memref<256xi32>
  }
}

// -----

aie.device(npu3) {
  %shim = aie.tile(0, 0)
  aie.shim_dma_allocation @ctrl0(%shim, ControlMM2S, 0)
  aie.runtime_sequence @long(%arg0 : memref<33554432xi32>) {
    // expected-error@+2 {{buffer length 16777216 exceeds the [0:16777215] range of ControlMM2S buffer descriptors}}
    // expected-error@+1 {{failed to legalize operation 'aiex.npu.dma_memcpy_nd'}}
    aiex.npu.dma_memcpy_nd(%arg0[0, 0, 0, 0][1, 1, 1, 16777216][0, 0, 0, 1]) {id = 0 : i64, metadata = @ctrl0} : memref<33554432xi32>
  }
}

// -----

aie.device(npu3) {
  %shim = aie.tile(0, 0)
  aie.shim_dma_allocation @ctrl0(%shim, ControlMM2S, 0)
  aie.runtime_sequence @dynamic(%arg0 : memref<256xi32>, %n : i64) {
    // A runtime size must still fold into the buffer length.
    // expected-error@+2 {{ControlMM2S buffer descriptors have no addressing dimensions: a runtime-valued transfer must be known to be contiguous}}
    // expected-error@+1 {{failed to legalize operation 'aiex.npu.dma_memcpy_nd'}}
    aiex.npu.dma_memcpy_nd(%arg0[0, 0, 0, 0][1, 1, %n, 8][0, 0, 16, 1]) {id = 0 : i64, metadata = @ctrl0} : memref<256xi32>
  }
}

// -----

aie.device(npu3) {
  %shim = aie.tile(0, 0)
  aie.shim_dma_allocation @ctrl0(%shim, ControlMM2S, 0)
  aie.runtime_sequence @dynamic_long(%arg0 : memref<67108864xi32>, %off : i64) {
    // A runtime offset still needs the length to fit the 24-bit field.
    // expected-error@+2 {{a runtime DMA transfer exceeds the 16777215-granule BD buffer_length}}
    // expected-error@+1 {{failed to legalize operation 'aiex.npu.dma_memcpy_nd'}}
    aiex.npu.dma_memcpy_nd(%arg0[0, 0, 0, %off][1, 2, 4095, 4095][0, 16769025, 4095, 1]) {id = 0 : i64, metadata = @ctrl0} : memref<67108864xi32>
  }
}

// -----

// A writebd for a ControlMM2S channel is checked against that channel's
// layout.
aie.device(npu3) {
  aie.runtime_sequence @writebd() {
    // expected-error@+1 {{ControlMM2S buffer descriptors have no lock_acq_enable field}}
    aiex.npu.writebd {bd_id = 1 : i32, buffer_length = 16 : i32, buffer_offset = 0 : i32, column = 0 : i32, row = 0 : i32, channel = 0 : i32, direction = 2 : i32, d0_size = 0 : i32, d0_stride = 0 : i32, d0_zero_after = 0 : i32, d0_zero_before = 0 : i32, d1_size = 0 : i32, d1_stride = 0 : i32, d1_zero_after = 0 : i32, d1_zero_before = 0 : i32, d2_size = 0 : i32, d2_stride = 0 : i32, d2_zero_after = 0 : i32, d2_zero_before = 0 : i32, enable_packet = 0 : i32, iteration_current = 0 : i32, iteration_size = 0 : i32, iteration_stride = 0 : i32, lock_acq_enable = 1 : i32, lock_acq_id = 3 : i32, lock_acq_val = 1 : i32, lock_rel_id = 0 : i32, lock_rel_val = 0 : i32, next_bd = 0 : i32, out_of_order_id = 0 : i32, packet_id = 0 : i32, packet_type = 0 : i32, use_next_bd = 0 : i32, valid_bd = 1 : i32}
  }
}

// -----

// So is one for a TraceS2MM channel: its BDs have no packet-enable bit.
aie.device(npu3) {
  aie.runtime_sequence @trace_writebd() {
    // expected-error@+1 {{TraceS2MM buffer descriptors have no enable_packet field}}
    aiex.npu.writebd {bd_id = 3 : i32, buffer_length = 2048 : i32, buffer_offset = 0 : i32, burst_length = 64 : i32, column = 0 : i32, row = 0 : i32, channel = 0 : i32, direction = 3 : i32, d0_size = 0 : i32, d0_stride = 0 : i32, d0_zero_after = 0 : i32, d0_zero_before = 0 : i32, d1_size = 0 : i32, d1_stride = 0 : i32, d1_zero_after = 0 : i32, d1_zero_before = 0 : i32, d2_size = 0 : i32, d2_stride = 0 : i32, d2_zero_after = 0 : i32, d2_zero_before = 0 : i32, enable_packet = 1 : i32, iteration_current = 0 : i32, iteration_size = 0 : i32, iteration_stride = 0 : i32, lock_acq_enable = 0 : i32, lock_acq_id = 0 : i32, lock_acq_val = 0 : i32, lock_rel_id = 0 : i32, lock_rel_val = 0 : i32, next_bd = 0 : i32, out_of_order_id = 0 : i32, packet_id = 0 : i32, packet_type = 0 : i32, use_next_bd = 0 : i32, valid_bd = 1 : i32}
  }
}

// -----

// A packet header without an id is a diagnostic on the runtime path too.
aie.device(npu3) {
  %shim = aie.tile(0, 0)
  aie.shim_dma_allocation @trace(%shim, TraceS2MM, 0)
  aie.runtime_sequence @unassigned_packet(%arg0 : memref<1024xi32>, %n : i64) {
    // expected-error@+2 {{packet has no pkt_id; allocation assigns one, so a header at this level must carry it}}
    // expected-error@+1 {{failed to legalize operation 'aiex.npu.dma_memcpy_nd'}}
    aiex.npu.dma_memcpy_nd(%arg0[0, 0, 0, 0][1, 1, 1, %n][0, 0, 0, 1], packet = <pkt_type = 0>) {metadata = @trace, id = 0 : i64} : memref<1024xi32>
  }
}

// -----

// A runtime-valued BD's packet id must fit the ControlMM2S layout.
aie.device(npu3) {
  %shim = aie.tile(0, 0)
  aie.shim_dma_allocation @ctrl0(%shim, ControlMM2S, 0)
  aie.runtime_sequence @packet_id(%arg0 : memref<1024xi32>, %n : i64) {
    // expected-error@+2 {{packet_id exceeds the [0:31] range of ControlMM2S buffer descriptors}}
    // expected-error@+1 {{failed to legalize operation 'aiex.npu.dma_memcpy_nd'}}
    aiex.npu.dma_memcpy_nd(%arg0[0, 0, 0, 0][1, 1, 1, %n][0, 0, 0, 1], packet = <pkt_type = 0, pkt_id = 40>) {metadata = @ctrl0, id = 0 : i64} : memref<1024xi32>
  }
}
