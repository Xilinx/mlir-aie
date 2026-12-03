//===- npu3_control_mm2s.mlir ----------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// A dma_configure_task on an AIE4 ControlMM2S channel: its BDs are slots of
// the channel's private pool, so the writebd names the channel, and the BDs
// are packed with the ControlMM2S layout.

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

aie.device(npu3) {
  %shim = aie.tile(0, 0)
  aie.runtime_sequence @dynamic(%arg0 : memref<64xi32>, %len : i32) {
    %task = aiex.dma_configure_task(%shim, ControlMM2S, 0) {
      // expected-error@+1 {{runtime-valued buffer descriptor fields are not supported on a ControlMM2S channel}}
      aie.dma_bd(%arg0 : memref<64xi32> offset = 0 len = %len) {bd_id = 0 : i32}
      aie.end
    }
  }
}
