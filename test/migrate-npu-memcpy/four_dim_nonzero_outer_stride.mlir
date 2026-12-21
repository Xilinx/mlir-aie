// four_dim_nonzero_outer_stride.mlir -*- MLIR -*-
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// 4-D DMA with s3=2 and t3=2048 (non-zero outer stride).
// The tool generates a 4-D aie.dma_bd (all four sizes/strides) with
// len = s0*s1*s2 and repeat_count = s3-1 = 1.
//
// See AIEDMATasksToNPU.cpp: "One push onto the task queue runs one iteration
// of a BD's iteration dimension; only a push's repeat_count runs the rest."
// So iteration_size (from sizes[0]=2) and repeat_count=1 together give 2 total
// BD iterations, each advancing by t3=2048 elements — not 2*2=4 iterations.
//
// RUN: %python %S/../../python/utils/migrate_npu_memcpy.py %s > %t.mlir
// RUN: aie-opt %t.mlir | FileCheck %s

// CHECK-LABEL: aie.runtime_sequence
// CHECK: = aiex.dma_configure_task_for @of_out {
// 4-D dma_bd: len = s0*s1*s2 = 64*8*4 = 2048, all four dims kept.
// CHECK:   aie.dma_bd(%{{.*}} : memref<8192xi32> offset = 0 len = 2048
// CHECK-SAME: sizes = [2, 4, 8, 64] strides = [2048, 512, 64, 1])
// CHECK: } {repeat_count = 1 : i32}
// CHECK: aiex.dma_start_task
// CHECK: aiex.dma_free_task

aie.device(npu2) {
  %tile_0_0 = aie.tile(0, 0)
  aie.shim_dma_allocation @of_out (%tile_0_0, S2MM, 0)
  aie.runtime_sequence @test(%out: memref<8192xi32>) {
    // s3=2 t3=2048: outer-stride is non-zero → 4-D BD with hardware iteration fields.
    aiex.npu.dma_memcpy_nd(%out[0, 0, 0, 0][2, 4, 8, 64][2048, 512, 64, 1]) {id = 1 : i64, metadata = @of_out} : memref<8192xi32>
  }
}
