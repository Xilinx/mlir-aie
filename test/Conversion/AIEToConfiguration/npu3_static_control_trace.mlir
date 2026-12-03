//===- npu3_static_control_trace.mlir --------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// The ControlMM2S and TraceS2MM channels of an AIE4 shim draw their BDs from
// private pools: a static BD of theirs is written into its channel's pool, as
// aie-codegen's XAie_DmaWriteBdPvtBuffPool does.

// RUN: aie-opt --convert-aie-to-transaction %s | FileCheck %s

// CHECK-LABEL: aie.device(npu3)
// ControlMM2S 1 BD 5 at 0x583F0 (DMA_CONTROL_MM2S_1_BD5_0); TraceS2MM BD 3 at
// 0x18510 (DMA_TRACE_S2MM_BD3_0).
// CHECK: aiex.npu.blockwrite(%{{.*}}) {address = 361456 : ui32}
// CHECK: aiex.npu.blockwrite(%{{.*}}) {address = 361476 : ui32}
// CHECK: aiex.npu.blockwrite(%{{.*}}) {address = 99600 : ui32}
// CHECK: aiex.npu.blockwrite(%{{.*}}) {address = 99620 : ui32}
// DMA_CONTROL_MM2S_1_TASK_QUEUE: BD 5.
// CHECK: %[[Q0:.*]] = arith.constant 361828 : i32
// CHECK-NEXT: %[[V0:.*]] = arith.constant 5 : i32
// CHECK-NEXT: aiex.npu.write32(%[[Q0]], %[[V0]])
// DMA_TRACE_S2MM_TASK_QUEUE: BD 3, with a task-complete token.
// CHECK: %[[Q1:.*]] = arith.constant 99660 : i32
// CHECK-NEXT: %[[V1:.*]] = arith.constant -2147483645 : i32
// CHECK-NEXT: aiex.npu.write32(%[[Q1]], %[[V1]])
aie.device(npu3) {
  %shim = aie.tile(0, 0)
  %ext = aie.external_buffer {sym_name = "ext"} : memref<64xi32>
  aie.shim_dma(%shim) {
    %0 = aie.dma_start(ControlMM2S, 1, ^bd0, ^dma1)
  ^dma1:
    %1 = aie.dma_start(TraceS2MM, 0, ^bd1, ^end)
  ^bd0:
    aie.dma_bd(%ext : memref<64xi32> offset = 0 len = 64) {bd_id = 5 : i32}
    aie.next_bd ^end
  ^bd1:
    aie.dma_bd(%ext : memref<64xi32> offset = 0 len = 32) {bd_id = 3 : i32}
    aie.next_bd ^end
  ^end:
    aie.end
  }
}
