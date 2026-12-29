// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// RUN: aie-opt --aie-annotate-shim-sharing %s | FileCheck %s
// RUN: sed '/@b(.*) DMA/s/DMA/DMA {aie.shareable_with = []}/' %s | aie-opt --aie-annotate-shim-sharing | FileCheck %s --check-prefix=EXPLICIT

// CHECK: aie.route_endpoint @a(
// CHECK-SAME: aie.shareable_with = []
// CHECK: aie.route_endpoint @b(
// CHECK-SAME: aie.shareable_with = []
// CHECK: aie.route_endpoint @c(
// CHECK-SAME: aie.shareable_with = []
// EXPLICIT: aie.route_endpoint @b(
// EXPLICIT-SAME: aie.shareable_with = []

module {
  aie.device(npu2_1col) @application {
    %shim = aie.tile(0, 0)
    %t2 = aie.tile(0, 2)
    %t3 = aie.tile(0, 3)
    aie.route_endpoint @a(%shim) DMA
    aie.route_endpoint @b(%shim) DMA
    aie.route_endpoint @c(%shim) DMA
    aie.route_endpoint @source_a(%t2) Core {channelIndex = 0 : i32}
    aie.route_endpoint @source_b(%t3) Core {channelIndex = 0 : i32}
    aie.route_endpoint @source_c(%t3) Core {channelIndex = 1 : i32}
    aie.route from @source_a to [@a]
    aie.route from @source_b to [@b]
    aie.route from @source_c to [@c]
    aie.runtime_sequence @receive(%output : memref<16xi32>) {
      %mcpy_task_0 = aiex.dma_configure_task_for @a {
        aie.dma_bd(%output : memref<16xi32> offset = 0 len = 16) {bd_id = 0 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_0)
      aiex.dma_await_task(%mcpy_task_0)
      %mcpy_task_1 = aiex.dma_configure_task_for @b {
        aie.dma_bd(%output : memref<16xi32> offset = 0 len = 16) {bd_id = 0 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_1)
      aiex.dma_await_task(%mcpy_task_1)
      %mcpy_task_2 = aiex.dma_configure_task_for @a {
        aie.dma_bd(%output : memref<16xi32> offset = 0 len = 16) {bd_id = 0 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_2)
      aiex.dma_await_task(%mcpy_task_2)
      %mcpy_task_3 = aiex.dma_configure_task_for @c {
        aie.dma_bd(%output : memref<16xi32> offset = 0 len = 16) {bd_id = 0 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_3)
      aiex.dma_await_task(%mcpy_task_3)
    }
  }
}
