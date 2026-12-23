// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// RUN: aie-opt %s -aie-ctrl-packet-infer-tiles -aie-generate-column-control-overlay="configuration=true adaptive=false" --aie-import-overlay -aie-ctrl-packet-to-dma | FileCheck %s

// An AIE4 tile applies only the first control packet of a DMA transfer, so
// consecutive packets to one tile each get their own transfer: 4 + 2 words.

// CHECK-LABEL: aie.runtime_sequence
// CHECK: %[[TASK0:.*]] = aiex.dma_configure_task_for @ctrlpkt_col0_mm2s_chan0 {
// CHECK-NEXT: aie.dma_bd(%{{.*}} : memref<?xi32> offset = 0 len = 6)
// CHECK: aiex.dma_start_task(%[[TASK0]])
// CHECK-NEXT: aiex.dma_await_task(%[[TASK0]])
// CHECK: %[[TASK1:.*]] = aiex.dma_configure_task_for @ctrlpkt_col0_mm2s_chan0 {
// CHECK-NEXT: aie.dma_bd(%{{.*}} : memref<?xi32> offset = 6 len = 6)
// CHECK: aiex.dma_start_task(%[[TASK1]])
// CHECK-NEXT: aiex.dma_await_task(%[[TASK1]])

aie.device(npu3) {
  aie.runtime_sequence() {
    aiex.control_packet {address = 0x600400 : ui32, data = array<i32: 1, 2, 3, 4>, opcode = 0 : i32, stream_id = 0 : i32}
    aiex.control_packet {address = 0x600410 : ui32, data = array<i32: 5, 6, 7, 8>, opcode = 0 : i32, stream_id = 0 : i32}
  }
}
