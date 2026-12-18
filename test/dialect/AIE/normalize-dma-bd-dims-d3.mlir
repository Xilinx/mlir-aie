//===- normalize-dma-bd-dims-d3.mlir ---------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Five-entry runtime BDs on an AIE2 memtile, whose BDs have a d3. Where the
// length covers every entry, the unit entries are dropped as on any other
// tile, unless only a unit iteration goes: the four left would read as
// [iteration, d2, d1, d0] while the length covers d3. On AIE4, whose shim BDs
// have a d3, five entries are kept as written.
//
// RUN: aie-opt --aie-normalize-dma-bd-dims --split-input-file %s | FileCheck %s
// RUN: sed 's/npu1/npu2/' %s | aie-opt --aie-normalize-dma-bd-dims --split-input-file | FileCheck %s
// RUN: sed 's/npu1/xcve2802/' %s | aie-opt --aie-normalize-dma-bd-dims --split-input-file | FileCheck %s

// A contiguous walk with a unit d3 is one linear transfer.
// CHECK-LABEL: @contiguous_unit_d3
// CHECK:         aie.dma_bd({{.*}} offset = 0 len = 48) {bd_id = 0 : i32}
module @contiguous_unit_d3 {
  aie.device(npu1) {
    %tile = aie.tile(0, 1)
    %buf = aie.buffer(%tile) {address = 0 : i32} : memref<48xi32>
    aie.runtime_sequence() {
      %t = aiex.dma_configure_task(%tile, MM2S, 0) {
        aie.dma_bd(%buf : memref<48xi32> offset = 0 len = 48 sizes = [1, 1, 2, 3, 8] strides = [0, 0, 24, 8, 1]) {bd_id = 0 : i32}
        aie.end
      }
    }
  }
}

// -----

// The same with a d1 past the wrap field.
// CHECK-LABEL: @contiguous_wide
// CHECK:         aie.dma_bd({{.*}} offset = 0 len = 8192) {bd_id = 0 : i32}
module @contiguous_wide {
  aie.device(npu1) {
    %tile = aie.tile(0, 1)
    %buf = aie.buffer(%tile) {address = 0 : i32} : memref<8192xi32>
    aie.runtime_sequence() {
      %t = aiex.dma_configure_task(%tile, MM2S, 0) {
        aie.dma_bd(%buf : memref<8192xi32> offset = 0 len = 8192 sizes = [1, 1, 2, 1024, 4] strides = [0, 0, 4096, 4, 1]) {bd_id = 0 : i32}
        aie.end
      }
    }
  }
}

// -----

// A length covering the iteration too is no d3 BD: one linear transfer.
// CHECK-LABEL: @len_covers_iteration
// CHECK:         aie.dma_bd({{.*}} offset = 0 len = 128) {bd_id = 0 : i32}
module @len_covers_iteration {
  aie.device(npu1) {
    %tile = aie.tile(0, 1)
    %buf = aie.buffer(%tile) {address = 0 : i32} : memref<128xi32>
    aie.runtime_sequence() {
      %t = aiex.dma_configure_task(%tile, MM2S, 0) {
        aie.dma_bd(%buf : memref<128xi32> offset = 0 len = 128 sizes = [2, 1, 1, 1, 64] strides = [64, 0, 0, 0, 1]) {bd_id = 0 : i32}
        aie.end
      }
    }
  }
}

// -----

// Dropping the unit iteration would make d3 the iteration.
// CHECK-LABEL: @kept
// CHECK:         aie.dma_bd({{.*}} len = 192 sizes = [1, 2, 3, 4, 8] strides = [0, 8, 64, 16, 1])
module @kept {
  aie.device(npu1) {
    %tile = aie.tile(0, 1)
    %buf = aie.buffer(%tile) {address = 0 : i32} : memref<192xi32>
    aie.runtime_sequence() {
      %t = aiex.dma_configure_task(%tile, MM2S, 0) {
        aie.dma_bd(%buf : memref<192xi32> offset = 0 len = 192 sizes = [1, 2, 3, 4, 8] strides = [0, 8, 64, 16, 1]) {bd_id = 0 : i32}
        aie.end
      }
    }
  }
}

// -----

// A chain keeps its d3 where all its starts are on a tile with one.
// CHECK-LABEL: @chain
// CHECK:         aie.bd_chain @on_memtile
// CHECK-NEXT:      aie.dma_bd({{.*}} len = 192 sizes = [1, 2, 3, 4, 8] strides = [0, 8, 64, 16, 1])
// CHECK:         aie.bd_chain @on_shim
// CHECK-NEXT:      aie.dma_bd({{.*}} len = 192 sizes = [2, 3, 4, 8] strides = [8, 64, 16, 1])
module @chain {
  aie.device(npu1) {
    %shim = aie.tile(2, 0)
    %tile = aie.tile(2, 1)
    %buf = aie.buffer(%tile) {address = 0 : i32} : memref<192xi32>
    aie.bd_chain @on_memtile(%b: memref<192xi32>) {
      aie.dma_bd(%b : memref<192xi32> offset = 0 len = 192 sizes = [1, 2, 3, 4, 8] strides = [0, 8, 64, 16, 1])
      aie.end
    }
    aie.bd_chain @on_shim(%b: memref<192xi32>) {
      aie.dma_bd(%b : memref<192xi32> offset = 0 len = 192 sizes = [1, 2, 3, 4, 8] strides = [0, 8, 64, 16, 1])
      aie.end
    }
    aie.runtime_sequence(%arg0: memref<192xi32>) {
      %t1 = aiex.dma_start_bd_chain @on_memtile(%buf) : (memref<192xi32>) on (%tile, MM2S, 0)
      %t2 = aiex.dma_start_bd_chain @on_shim(%arg0) : (memref<192xi32>) on (%shim, MM2S, 0)
    }
  }
}

// -----

// CHECK-LABEL: @npu3_kept
// CHECK:         aie.dma_bd({{.*}} len = 48 sizes = [1, 1, 2, 3, 8] strides = [0, 0, 24, 8, 1])
module @npu3_kept {
  aie.device(npu3) {
    %tile = aie.tile(0, 1)
    %buf = aie.buffer(%tile) {address = 0 : i32} : memref<48xi32>
    aie.runtime_sequence() {
      %t = aiex.dma_configure_task(%tile, MM2S, 0) {
        aie.dma_bd(%buf : memref<48xi32> offset = 0 len = 48 sizes = [1, 1, 2, 3, 8] strides = [0, 0, 24, 8, 1]) {bd_id = 0 : i32}
        aie.end
      }
    }
  }
}

// -----

// A contiguous walk with unit d3 and d2 is one linear transfer.
// CHECK-LABEL: @contiguous_unit_d3_d2
// CHECK:         aie.dma_bd({{.*}} offset = 0 len = 8) {bd_id = 0 : i32}
module @contiguous_unit_d3_d2 {
  aie.device(npu1) {
    %tile = aie.tile(0, 1)
    %buf = aie.buffer(%tile) {address = 0 : i32} : memref<8xi32>
    aie.runtime_sequence() {
      %t = aiex.dma_configure_task(%tile, MM2S, 0) {
        aie.dma_bd(%buf : memref<8xi32> offset = 0 len = 8 sizes = [1, 1, 1, 2, 4] strides = [0, 0, 0, 4, 1]) {bd_id = 0 : i32}
        aie.end
      }
    }
  }
}
