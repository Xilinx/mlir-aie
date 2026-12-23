//===- canonicalize_fold_bd_dims_d3.mlir -----------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A BD with runtime dims and no len moves one execution of its addressing
// dimensions. When the last runtime dim folds to a constant, the length pinned
// in its place covers d0..d3 where the pattern has a d3, and d0..d2 otherwise.
//
// RUN: aie-opt --canonicalize --split-input-file %s | FileCheck %s

// CHECK-LABEL: @memtile_d3
// CHECK:         aie.dma_bd({{.*}} offset = 0 len = 48 sizes = [1, 3, 2, 2, 4] strides = [0, 16, 8, 4, 1])
module @memtile_d3 {
  aie.device(npu1) {
    %tile = aie.tile(0, 1)
    %buf = aie.buffer(%tile) {address = 0 : i32} : memref<48xi32>
    aie.runtime_sequence() {
      %n = arith.constant 3 : i64
      %t = aiex.dma_configure_task(%tile, MM2S, 0) {
        aie.dma_bd(%buf : memref<48xi32> offset = 0 sizes = [1, %n, 2, 2, 4] strides = [0, 16, 8, 4, 1]) {bd_id = 0 : i32}
        aie.end
      }
      aiex.dma_start_task(%t)
    }
  }
}

// -----

// A core tile's BDs have no d3: the leading entries iterate.
// CHECK-LABEL: @core_no_d3
// CHECK:         aie.dma_bd({{.*}} offset = 0 len = 16 sizes = [1, 3, 2, 2, 4] strides = [0, 16, 8, 4, 1])
module @core_no_d3 {
  aie.device(npu1) {
    %tile = aie.tile(0, 2)
    %buf = aie.buffer(%tile) {address = 0 : i32} : memref<48xi32>
    aie.runtime_sequence() {
      %n = arith.constant 3 : i64
      %t = aiex.dma_configure_task(%tile, MM2S, 0) {
        aie.dma_bd(%buf : memref<48xi32> offset = 0 sizes = [1, %n, 2, 2, 4] strides = [0, 16, 8, 4, 1]) {bd_id = 0 : i32}
        aie.end
      }
      aiex.dma_start_task(%t)
    }
  }
}

// -----

// A dma_configure_task_for runs on its allocation's shim, which on AIE4 has a
// d3; four entries beside the iteration attribute are d3..d0.
// CHECK-LABEL: @aie4_shim_iteration
// CHECK:         aie.dma_bd({{.*}} offset = 0 len = 48 sizes = [3, 2, 2, 4] strides = [16, 8, 4, 1]) {iteration = #aie.bd_iteration<size = 2, stride = 48, current = 0>}
module @aie4_shim_iteration {
  aie.device(npu3) {
    %shim = aie.tile(0, 0)
    aie.shim_dma_allocation @alloc(%shim, MM2S, 0)
    aie.runtime_sequence(%arg0: memref<96xi32>) {
      %n = arith.constant 3 : i64
      %t = aiex.dma_configure_task_for @alloc {
        aie.dma_bd(%arg0 : memref<96xi32> offset = 0 sizes = [%n, 2, 2, 4] strides = [16, 8, 4, 1]) {iteration = #aie.bd_iteration<size = 2, stride = 48, current = 0>}
        aie.end
      }
      aiex.dma_start_task(%t)
    }
  }
}

// -----

// A bd_chain's BD runs on the tile each start picks, so its length is pinned
// only once the chain is materialized.
// CHECK-LABEL: @chain
// CHECK:         aie.bd_chain @c
// CHECK-NEXT:      aie.dma_bd({{.*}} offset = 0 sizes = [1, %{{.*}}, 2, 2, 4] strides = [0, 16, 8, 4, 1])
module @chain {
  aie.device(npu1) {
    %tile = aie.tile(0, 1)
    %buf = aie.buffer(%tile) {address = 0 : i32} : memref<48xi32>
    aie.bd_chain @c(%b: memref<48xi32>) {
      %n = arith.constant 3 : i64
      aie.dma_bd(%b : memref<48xi32> offset = 0 sizes = [1, %n, 2, 2, 4] strides = [0, 16, 8, 4, 1])
      aie.end
    }
    aie.runtime_sequence() {
      %t = aiex.dma_start_bd_chain @c(%buf) : (memref<48xi32>) on (%tile, MM2S, 0)
    }
  }
}

// -----

// An unplaced memtile's BDs have a d3 like a placed one's.
// CHECK-LABEL: @logical_memtile
// CHECK:         aie.dma_bd({{.*}} offset = 0 len = 48 sizes = [1, 3, 2, 2, 4] strides = [0, 16, 8, 4, 1])
module @logical_memtile {
  aie.device(npu1) {
    %tile = aie.logical_tile<MemTile>(?, ?)
    %buf = aie.buffer(%tile) : memref<48xi32>
    aie.runtime_sequence() {
      %n = arith.constant 3 : i64
      %t = aiex.dma_configure_task(%tile, MM2S, 0) {
        aie.dma_bd(%buf : memref<48xi32> offset = 0 sizes = [1, %n, 2, 2, 4] strides = [0, 16, 8, 4, 1]) {bd_id = 0 : i32}
        aie.end
      }
      aiex.dma_start_task(%t)
    }
  }
}
