//===- npu3_control_mm2s.mlir ----------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// A dma_configure_task on an AIE4 ControlMM2S channel: its BDs are slots of
// the channel's private pool, so the writebd names the channel, and the BDs
// are packed with the ControlMM2S layout. The same holds for runtime-valued
// BDs and for TraceS2MM.

// RUN: aie-opt --split-input-file --verify-diagnostics --aie-dma-tasks-to-npu --aie-dma-to-npu %s | FileCheck %s

// ControlMM2S channel 1, BDs 3 -> 4 at 0x58390 and 0x583C0. BD 3 chains to
// BD 4 (word 5: Next_BD [30:27] = 4, Use_Next_BD [26]).
// CHECK-LABEL: aie.device(npu3)
// CHECK: memref.global "private" constant @blockwrite_data_0 : memref<9xi32> = dense<[0, 32, 18, 50331648, 0, 603979776, 0, 0, 0]>
// CHECK: memref.global "private" constant @blockwrite_data_1 : memref<9xi32> = dense<[0, 128, 4, 50331648, 0, 0, 0, 0, 0]>
// CHECK: aiex.npu.blockwrite(%{{.*}}) {address = 361360 : ui32}
// CHECK: aiex.npu.address_patch(%{{.*}} : i32) {addr = 361364 : ui32, arg_idx = 0 : i32}
// CHECK: aiex.npu.blockwrite(%{{.*}}) {address = 361408 : ui32}
// CHECK: aiex.npu.address_patch(%{{.*}} : i32) {addr = 361412 : ui32, arg_idx = 0 : i32}
// DMA_CONTROL_MM2S_1_TASK_QUEUE: BD 3 with a task-complete token.
// CHECK: %[[CMD:.*]] = arith.constant -2147483645 : i32
// CHECK: %[[Q:.*]] = arith.constant 361828 : i32
// CHECK: aiex.npu.write32(%[[Q]], %[[CMD]])
// CHECK: %[[DIR:.*]] = arith.constant 2 : i32
// CHECK: aiex.npu.sync(%{{.*}}, %{{.*}}, %[[DIR]], %{{.*}}, %{{.*}}, %{{.*}})
aie.device(npu3) {
  %shim = aie.tile(0, 0)
  aie.runtime_sequence @task(%arg0 : memref<64xi32>) {
    %task = aiex.dma_configure_task(%shim, ControlMM2S, 1) {
      aie.dma_bd(%arg0 : memref<64xi32> offset = 8 len = 18) {bd_id = 3 : i32}
      aie.next_bd ^bd1
    ^bd1:
      aie.dma_bd(%arg0 : memref<64xi32> offset = 32 len = 4) {bd_id = 4 : i32}
      aie.end
    } {issue_token = true}
    aiex.dma_start_task(%task)
    aiex.dma_await_task(%task)
  }
}

// -----

// A ControlMM2S BD takes no locks.
aie.device(npu3) {
  %shim = aie.tile(0, 0)
  %lock = aie.lock(%shim, 0)
  aie.runtime_sequence @locked(%arg0 : memref<64xi32>) {
    %c1 = arith.constant 1 : i32
    %task = aiex.dma_configure_task(%shim, ControlMM2S, 0) {
      aie.use_lock(%lock, AcquireGreaterEqual, %c1)
      // expected-error@+1 {{ControlMM2S buffer descriptors have no lock_acq_enable field}}
      aie.dma_bd(%arg0 : memref<64xi32> offset = 0 len = 16) {bd_id = 0 : i32}
      aie.end
    }
  }
}

// -----

// A runtime length is packed in the ControlMM2S layout, at 0x18300 in channel
// 0's pool, with a host-side check that it fits the 24-bit buffer_length.
// CHECK-LABEL: @dynamic
// CHECK: cf.assert %{{.*}}, "a runtime DMA d0 size must be in [1:16777215]"
// CHECK: %[[LEN:.*]] = arith.andi %{{.*}}, %c16777215_i32 : i32
// CHECK: aiex.npu.blockwrite_values(%c99072_i32 : i32) values %c0_i32{{[_0-9]*}}, %c0_i32{{[_0-9]*}}, %[[LEN]], %c50331648_i32, %c0_i32{{[_0-9]*}}, %c0_i32{{[_0-9]*}}, %c0_i32{{[_0-9]*}}, %c0_i32{{[_0-9]*}}, %c0_i32{{[_0-9]*}} : i32
// CHECK: aiex.npu.address_patch(%{{.*}} : i32) {addr = 99076 : ui32
aie.device(npu3) {
  %shim = aie.tile(0, 0)
  aie.runtime_sequence @dynamic(%arg0 : memref<64xi32>, %len : i32) {
    %task = aiex.dma_configure_task(%shim, ControlMM2S, 0) {
      aie.dma_bd(%arg0 : memref<64xi32> offset = 0 len = %len) {bd_id = 0 : i32}
      aie.end
    }
  }
}

// -----

// Nor does a runtime-valued one.
aie.device(npu3) {
  %shim = aie.tile(0, 0)
  %lock = aie.lock(%shim, 0)
  aie.runtime_sequence @dynamic_locked(%arg0 : memref<64xi32>, %len : i32) {
    %c1 = arith.constant 1 : i32
    %task = aiex.dma_configure_task(%shim, ControlMM2S, 0) {
      aie.use_lock(%lock, AcquireGreaterEqual, %c1)
      // expected-error@+1 {{ControlMM2S buffer descriptors have no lock_acq_enable field}}
      aie.dma_bd(%arg0 : memref<64xi32> offset = 0 len = %len) {bd_id = 0 : i32}
      aie.end
    }
  }
}

// -----

// A ControlMM2S BD has no addressing dimensions, so a runtime-valued transfer
// must be known to be contiguous.
aie.device(npu3) {
  %shim = aie.tile(0, 0)
  aie.runtime_sequence @dynamic_nd(%arg0 : memref<256xi32>, %n : i64) {
    %task = aiex.dma_configure_task(%shim, ControlMM2S, 0) {
      // expected-error@+1 {{ControlMM2S buffer descriptors have no addressing dimensions: a runtime-valued transfer must be known to be contiguous}}
      aie.dma_bd(%arg0 : memref<256xi32> offset = 0 len = 32 sizes = [%n, 8] strides = [16, 1]) {bd_id = 0 : i32}
      aie.end
    }
  }
}

// -----

// A lock the layout has no field for is an error before the lock has an ID.
aie.device(npu3) {
  %shim = aie.tile(0, 0)
  %lock = aie.lock(%shim)
  aie.runtime_sequence @dynamic_unassigned_lock(%arg0 : memref<64xi32>, %len : i32) {
    %c1 = arith.constant 1 : i32
    %task = aiex.dma_configure_task(%shim, ControlMM2S, 0) {
      aie.use_lock(%lock, AcquireGreaterEqual, %c1)
      // expected-error@+1 {{ControlMM2S buffer descriptors have no lock_acq_enable field}}
      aie.dma_bd(%arg0 : memref<64xi32> offset = 0 len = %len) {bd_id = 0 : i32}
      aie.end
    }
  }
}

// -----

// A runtime-valued BD's constant fields must fit the ControlMM2S layout, as
// the static writebd's do.
aie.device(npu3) {
  %shim = aie.tile(0, 0)
  aie.runtime_sequence @dynamic_packet_id(%arg0 : memref<256xi32>, %len : i32) {
    %task = aiex.dma_configure_task(%shim, ControlMM2S, 0) {
      // expected-error@+1 {{packet_id exceeds the [0:31] range of ControlMM2S buffer descriptors}}
      aie.dma_bd(%arg0 : memref<256xi32> offset = 0 len = %len) {bd_id = 0 : i32, packet = #aie.packet_info<pkt_type = 0, pkt_id = 33>}
      aie.end
    }
  }
}

// -----

aie.device(npu3) {
  %shim = aie.tile(0, 0)
  aie.runtime_sequence @dynamic_next_bd(%arg0 : memref<256xi32>, %len : i32) {
    %task = aiex.dma_configure_task(%shim, ControlMM2S, 0) {
      // expected-error@+1 {{next_bd exceeds the [0:15] range of ControlMM2S buffer descriptors}}
      aie.dma_bd(%arg0 : memref<256xi32> offset = 0 len = %len) {bd_id = 0 : i32, next_bd_id = 16 : i32}
      aie.end
    }
  }
}

// -----

// A TraceS2MM length of 2^32 granules does not fit its 32-bit buffer_length.
aie.device(npu3) {
  %shim = aie.tile(0, 0)
  aie.runtime_sequence @trace_too_long(%arg0 : memref<1073741824xi128>) {
    %task = aiex.dma_configure_task(%shim, TraceS2MM, 0) {
      // expected-error@+1 {{buffer length 4294967296 exceeds the [0:4294967295] range of TraceS2MM buffer descriptors}}
      aie.dma_bd(%arg0 : memref<1073741824xi128> offset = 0 len = 1073741824) {bd_id = 0 : i32}
      aie.end
    } {issue_token = true}
  }
}

// -----

// A TraceS2MM BD from the runtime sequence: BD 0 of the trace pool at 0x18480,
// linear, with no packet fields. Its task queue is at 0x1854C.
// CHECK: memref.global "private" constant @blockwrite_data_0 : memref<9xi32> = dense<[0, 0, 256, 50331648, 0, 0, 0, 0, 0]>
// CHECK-LABEL: @trace_task
// CHECK: aiex.npu.blockwrite(%{{.*}}) {address = 99456 : ui32}
// CHECK: aiex.npu.address_patch(%{{.*}} : i32) {addr = 99460 : ui32, arg_idx = 0 : i32}
// CHECK-DAG: %[[Q:.*]] = arith.constant 99660 : i32
// CHECK-DAG: %[[CMD:.*]] = arith.constant -2147483648 : i32
// CHECK: aiex.npu.write32(%[[Q]], %[[CMD]])
aie.device(npu3) {
  %shim = aie.tile(0, 0)
  aie.runtime_sequence @trace_task(%arg0 : memref<256xi32>) {
    %task = aiex.dma_configure_task(%shim, TraceS2MM, 0) {
      aie.dma_bd(%arg0 : memref<256xi32> offset = 0 len = 256) {bd_id = 0 : i32}
      aie.end
    } {issue_token = true}
    aiex.dma_start_task(%task)
    aiex.dma_await_task(%task)
  }
}

// -----

// And a runtime-valued one: BD 1 of the trace pool at 0x184B0.
// CHECK-LABEL: @trace_dynamic
// CHECK: cf.assert %{{.*}}, "a runtime DMA d0 size must be in [1:4294967295]"
// CHECK: aiex.npu.blockwrite_values(%c99504_i32 : i32) values %c0_i32{{[_0-9]*}}, %c0_i32{{[_0-9]*}}, %{{[0-9]+}}, %c50331648_i32, %c0_i32{{[_0-9]*}}, %c0_i32{{[_0-9]*}}, %c0_i32{{[_0-9]*}}, %c0_i32{{[_0-9]*}}, %c0_i32{{[_0-9]*}} : i32
// CHECK: aiex.npu.address_patch(%{{.*}} : i32) {addr = 99508 : ui32
aie.device(npu3) {
  %shim = aie.tile(0, 0)
  aie.runtime_sequence @trace_dynamic(%arg0 : memref<256xi32>, %len : i32) {
    %task = aiex.dma_configure_task(%shim, TraceS2MM, 0) {
      aie.dma_bd(%arg0 : memref<256xi32> offset = 0 len = %len) {bd_id = 1 : i32}
      aie.end
    } {issue_token = true}
    aiex.dma_start_task(%task)
    aiex.dma_await_task(%task)
  }
}
