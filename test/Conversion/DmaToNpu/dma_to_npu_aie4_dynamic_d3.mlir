//===- dma_to_npu_aie4_dynamic_d3.mlir -------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --split-input-file --aie-dma-to-npu --canonicalize %s | FileCheck %s

// A five-entry dma_memcpy_nd with runtime values on an AIE4 shim writes the
// words of the static one (dma_to_npu_aie4_shim_d3.mlir): D2_Wrap (word 3 bits
// 11:0) is 2, D3_Stepsize (word 8 bits 31:10) is 30 and buffer_length covers
// d0..d3.
// CHECK-LABEL: @offset_d3
// CHECK-DAG: %[[ZERO:.*]] = arith.constant 0 : i32
// CHECK-DAG: %[[LEN:.*]] = arith.constant 48 : i32
// CHECK-DAG: %[[W3:.*]] = arith.constant 50343938 : i32
// CHECK-DAG: %[[W4:.*]] = arith.constant 2097152 : i32
// CHECK-DAG: %[[W5:.*]] = arith.constant 4 : i32
// CHECK-DAG: %[[W6:.*]] = arith.constant 12 : i32
// CHECK-DAG: %[[W8:.*]] = arith.constant 30720 : i32
// CHECK: aiex.npu.blockwrite_values({{.*}}) values %[[ZERO]], %[[ZERO]], %[[LEN]], %[[W3]], %[[W4]], %[[W5]], %[[W6]], %[[ZERO]], %[[W8]] : i32
module {
 aie.device(npu3) {
  %tile = aie.tile(0, 0)
  aie.shim_dma_allocation @input (%tile, MM2S, 0)
  aie.runtime_sequence @offset_d3(%in: memref<128xi32>, %off: i64) {
   aiex.npu.dma_memcpy_nd(%in[0, 0, 0, 0, %off][1, 2, 2, 3, 4][0, 30, 12, 4, 1]) {metadata = @input, id = 0 : i64} : memref<128xi32>
  }
 }
}

// -----

// A runtime d3 stride.
// CHECK-LABEL: @stride_d3
// CHECK: cf.assert %{{.*}}, "a runtime DMA d3 stride must be in [1:4194303] when its size > 1"
// CHECK: %[[D3:.*]] = arith.shli %{{.*}}, %c10_i32 : i32
// CHECK: aiex.npu.blockwrite_values({{.*}}) values %c0_i32, %c0_i32, %c48_i32, %c50343938_i32, %c2097152_i32, %c4_i32, %c12_i32, %c0_i32, %[[D3]] : i32
module {
 aie.device(npu3) {
  %tile = aie.tile(0, 0)
  aie.shim_dma_allocation @input (%tile, MM2S, 0)
  aie.runtime_sequence @stride_d3(%in: memref<128xi32>, %n: i64) {
   aiex.npu.dma_memcpy_nd(%in[0, 0, 0, 0, 0][1, 2, 2, 3, 4][0, %n, 12, 4, 1]) {metadata = @input, id = 0 : i64} : memref<128xi32>
  }
 }
}

// -----

// Four entries keep meaning [iteration, d2, d1, d0]: no D2_Wrap, and the
// outermost entry is the iteration (word 7).
// CHECK-LABEL: @legacy_repeat
// CHECK-DAG: %[[ZERO:.*]] = arith.constant 0 : i32
// CHECK-DAG: %[[LEN:.*]] = arith.constant 24 : i32
// CHECK-DAG: %[[W3:.*]] = arith.constant 50343936 : i32
// CHECK-DAG: %[[W4:.*]] = arith.constant 2097152 : i32
// CHECK-DAG: %[[W5:.*]] = arith.constant 4 : i32
// CHECK-DAG: %[[W6:.*]] = arith.constant 16 : i32
// CHECK-DAG: %[[ITER:.*]] = arith.constant 4194404 : i32
// CHECK: aiex.npu.blockwrite_values({{.*}}) values %[[ZERO]], %[[ZERO]], %[[LEN]], %[[W3]], %[[W4]], %[[W5]], %[[W6]], %[[ITER]], %[[ZERO]] : i32
module {
 aie.device(npu3) {
  %tile = aie.tile(0, 0)
  aie.shim_dma_allocation @input (%tile, MM2S, 0)
  aie.runtime_sequence @legacy_repeat(%in: memref<256xi32>, %off: i64) {
   aiex.npu.dma_memcpy_nd(%in[0, 0, 0, %off][2, 2, 3, 4][100, 16, 4, 1]) {metadata = @input, id = 0 : i64} : memref<256xi32>
  }
 }
}

// -----

// A d3 of size 1 is dropped, as on the static path: the four-entry BD.
// CHECK-LABEL: @unit_d3
// CHECK: aiex.npu.blockwrite_values({{.*}}) values %c0_i32, %c0_i32, %c24_i32, %c50343936_i32, %c2097152_i32, %c4_i32, %c16_i32, %c0_i32, %c0_i32 : i32
module {
 aie.device(npu3) {
  %tile = aie.tile(0, 0)
  aie.shim_dma_allocation @input (%tile, MM2S, 0)
  aie.runtime_sequence @unit_d3(%in: memref<256xi32>, %off: i64) {
   aiex.npu.dma_memcpy_nd(%in[0, 0, 0, 0, %off][1, 1, 2, 3, 4][0, 30, 16, 4, 1]) {metadata = @input, id = 0 : i64} : memref<256xi32>
  }
 }
}

// -----

// A contiguous d3 folds into buffer_length, as on the static path.
// CHECK-LABEL: @contiguous_d3
// CHECK: aiex.npu.blockwrite_values({{.*}}) values %c0_i32, %c0_i32, %c48_i32, %c50331648_i32, %c0_i32, %c0_i32, %c0_i32, %c0_i32, %c0_i32 : i32
module {
 aie.device(npu3) {
  %tile = aie.tile(0, 0)
  aie.shim_dma_allocation @input (%tile, MM2S, 0)
  aie.runtime_sequence @contiguous_d3(%in: memref<256xi32>, %off: i64) {
   aiex.npu.dma_memcpy_nd(%in[0, 0, 0, 0, %off][1, 2, 2, 3, 4][0, 24, 12, 4, 1]) {metadata = @input, id = 0 : i64} : memref<256xi32>
  }
 }
}
