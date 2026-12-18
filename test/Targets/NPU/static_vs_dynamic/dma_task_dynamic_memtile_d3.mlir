//===- dma_task_dynamic_memtile_d3.mlir ------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The d3 sibling of dma_task_dynamic_memtile_core.mlir: a runtime-valued
// five-entry BD on an npu2 mem tile must program the same registers as the
// static BD, D2_Wrap and D3_Stepsize included. A runtime d3 of size 1 leaves
// both 0, as the static path does when it drops such a d3.
//
//===----------------------------------------------------------------------===//

// REQUIRES: peano

// RUN: rm -rf dma_task_dynamic_memtile_d3 && mkdir -p dma_task_dynamic_memtile_d3
// RUN: aie-opt --aie-normalize-dma-bd-dims --aie-decompose-large-dma-bd \
// RUN:   --aie-dma-tasks-to-npu --aie-dma-to-npu %s \
// RUN:   -o dma_task_dynamic_memtile_d3/lowered.mlir
// RUN: aie-translate --aie-npu-to-cpp dma_task_dynamic_memtile_d3/lowered.mlir \
// RUN:   > dma_task_dynamic_memtile_d3/gen.h

// RUN: aie-translate --aie-npu-to-binary -aie-output-binary=false \
// RUN:   -aie-sequence-name=d3_size_static dma_task_dynamic_memtile_d3/lowered.mlir > dma_task_dynamic_memtile_d3/d3_size.hex
// RUN: %host_clang -std=c++17 -DDYN_STRUCTURAL -I%S/../../../../include \
// RUN:   -Idma_task_dynamic_memtile_d3 -DGEN_HDR='"gen.h"' -DSTATIC_FN=generate_txn_main_d3_size_static \
// RUN:   -DDYN_FN=generate_txn_main_d3_size_dynamic -DARGVAL=2 \
// RUN:   %S/Inputs/compare_main.cpp %host_link_flags -o dma_task_dynamic_memtile_d3/d3_size.exe
// RUN: ./dma_task_dynamic_memtile_d3/d3_size.exe dma_task_dynamic_memtile_d3/d3_size.hex

// RUN: aie-translate --aie-npu-to-binary -aie-output-binary=false \
// RUN:   -aie-sequence-name=d3_stride_static dma_task_dynamic_memtile_d3/lowered.mlir > dma_task_dynamic_memtile_d3/d3_stride.hex
// RUN: %host_clang -std=c++17 -DDYN_STRUCTURAL -I%S/../../../../include \
// RUN:   -Idma_task_dynamic_memtile_d3 -DGEN_HDR='"gen.h"' -DSTATIC_FN=generate_txn_main_d3_stride_static \
// RUN:   -DDYN_FN=generate_txn_main_d3_stride_dynamic -DARGVAL=30 \
// RUN:   %S/Inputs/compare_main.cpp %host_link_flags -o dma_task_dynamic_memtile_d3/d3_stride.exe
// RUN: ./dma_task_dynamic_memtile_d3/d3_stride.exe dma_task_dynamic_memtile_d3/d3_stride.hex

// RUN: aie-translate --aie-npu-to-binary -aie-output-binary=false \
// RUN:   -aie-sequence-name=d3_unit_static dma_task_dynamic_memtile_d3/lowered.mlir > dma_task_dynamic_memtile_d3/d3_unit.hex
// RUN: %host_clang -std=c++17 -DDYN_STRUCTURAL -I%S/../../../../include \
// RUN:   -Idma_task_dynamic_memtile_d3 -DGEN_HDR='"gen.h"' -DSTATIC_FN=generate_txn_main_d3_unit_static \
// RUN:   -DDYN_FN=generate_txn_main_d3_unit_dynamic -DARGVAL=1 \
// RUN:   %S/Inputs/compare_main.cpp %host_link_flags -o dma_task_dynamic_memtile_d3/d3_unit.exe
// RUN: ./dma_task_dynamic_memtile_d3/d3_unit.exe dma_task_dynamic_memtile_d3/d3_unit.hex

// RUN: aie-translate --aie-npu-to-binary -aie-output-binary=false \
// RUN:   -aie-sequence-name=d2_size_static dma_task_dynamic_memtile_d3/lowered.mlir > dma_task_dynamic_memtile_d3/d2_size.hex
// RUN: %host_clang -std=c++17 -DDYN_STRUCTURAL -I%S/../../../../include \
// RUN:   -Idma_task_dynamic_memtile_d3 -DGEN_HDR='"gen.h"' -DSTATIC_FN=generate_txn_main_d2_size_static \
// RUN:   -DDYN_FN=generate_txn_main_d2_size_dynamic -DARGVAL=2 \
// RUN:   %S/Inputs/compare_main.cpp %host_link_flags -o dma_task_dynamic_memtile_d3/d2_size.exe
// RUN: ./dma_task_dynamic_memtile_d3/d2_size.exe dma_task_dynamic_memtile_d3/d2_size.hex

module {
  aie.device(npu2) {
    %tile_0_1 = aie.tile(0, 1)
    %buf = aie.buffer(%tile_0_1) {address = 4096 : i32} : memref<4096xi32>

    aie.runtime_sequence @d3_size_static() {
      %t = aiex.dma_configure_task(%tile_0_1, MM2S, 1) {
        aie.dma_bd(%buf : memref<4096xi32> offset = 0 len = 48 sizes = [1, 2, 2, 3, 4] strides = [0, 64, 16, 4, 1]) {bd_id = 24 : i32}
        aie.end
      }
      aiex.dma_start_task(%t)
    }

    aie.runtime_sequence @d3_size_dynamic(%n: i64) {
      %t = aiex.dma_configure_task(%tile_0_1, MM2S, 1) {
        aie.dma_bd(%buf : memref<4096xi32> offset = 0 len = 48 sizes = [1, %n, 2, 3, 4] strides = [0, 64, 16, 4, 1]) {bd_id = 24 : i32}
        aie.end
      }
      aiex.dma_start_task(%t)
    }

    aie.runtime_sequence @d3_stride_static() {
      %t = aiex.dma_configure_task(%tile_0_1, MM2S, 1) {
        aie.dma_bd(%buf : memref<4096xi32> offset = 0 len = 48 sizes = [1, 2, 2, 3, 4] strides = [0, 30, 16, 4, 1]) {bd_id = 24 : i32}
        aie.end
      }
      aiex.dma_start_task(%t)
    }

    aie.runtime_sequence @d3_stride_dynamic(%n: i64) {
      %t = aiex.dma_configure_task(%tile_0_1, MM2S, 1) {
        aie.dma_bd(%buf : memref<4096xi32> offset = 0 len = 48 sizes = [1, 2, 2, 3, 4] strides = [0, %n, 16, 4, 1]) {bd_id = 24 : i32}
        aie.end
      }
      aiex.dma_start_task(%t)
    }

    aie.runtime_sequence @d3_unit_static() {
      %t = aiex.dma_configure_task(%tile_0_1, MM2S, 1) {
        aie.dma_bd(%buf : memref<4096xi32> offset = 0 len = 24 sizes = [1, 1, 2, 3, 4] strides = [0, 64, 16, 4, 1]) {bd_id = 24 : i32}
        aie.end
      }
      aiex.dma_start_task(%t)
    }

    aie.runtime_sequence @d3_unit_dynamic(%n: i64) {
      %t = aiex.dma_configure_task(%tile_0_1, MM2S, 1) {
        aie.dma_bd(%buf : memref<4096xi32> offset = 0 len = 24 sizes = [1, %n, 2, 3, 4] strides = [0, 64, 16, 4, 1]) {bd_id = 24 : i32}
        aie.end
      }
      aiex.dma_start_task(%t)
    }

    aie.runtime_sequence @d2_size_static() {
      %t = aiex.dma_configure_task(%tile_0_1, MM2S, 1) {
        aie.dma_bd(%buf : memref<4096xi32> offset = 0 len = 48 sizes = [1, 2, 2, 3, 4] strides = [0, 64, 16, 4, 1]) {bd_id = 24 : i32}
        aie.end
      }
      aiex.dma_start_task(%t)
    }

    aie.runtime_sequence @d2_size_dynamic(%n: i64) {
      %t = aiex.dma_configure_task(%tile_0_1, MM2S, 1) {
        aie.dma_bd(%buf : memref<4096xi32> offset = 0 len = 48 sizes = [1, 2, %n, 3, 4] strides = [0, 64, 16, 4, 1]) {bd_id = 24 : i32}
        aie.end
      }
      aiex.dma_start_task(%t)
    }
  }
}
