//===- aie4_linear_channels.mlir -------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// AIE4 ControlMM2S and TraceS2MM BDs have a linear layout of their own, in
// private BD pools. A runtime-valued BD on these channels, from a
// dma_memcpy_nd or a DMA task, must program the same registers as the static
// one. Five entries that are contiguous, or whose d3 is 1, fold into the
// length like four, and neither the length nor a runtime bd_id may leave the
// channel's fields and pool (Inputs/aie4_linear_channels_invalid.cpp).
//
//===----------------------------------------------------------------------===//

// REQUIRES: peano

// RUN: rm -rf aie4_linear_channels && mkdir -p aie4_linear_channels
// RUN: aie-opt --aie-normalize-dma-bd-dims --aie-decompose-large-dma-bd \
// RUN:   --aie-dma-tasks-to-npu --aie-dma-to-npu %s -o aie4_linear_channels/lowered.mlir
// RUN: aie-translate --aie-npu-to-cpp aie4_linear_channels/lowered.mlir > aie4_linear_channels/gen.h

// RUN: aie-translate --aie-npu-to-binary -aie-output-binary=false \
// RUN:   -aie-sequence-name=ctrl_size_static aie4_linear_channels/lowered.mlir > aie4_linear_channels/ctrl_size.hex
// RUN: %host_clang -std=c++17 -DDYN_STRUCTURAL -I%S/../../../../include \
// RUN:   -Iaie4_linear_channels -DGEN_HDR='"gen.h"' -DSTATIC_FN=generate_txn_main_ctrl_size_static \
// RUN:   -DDYN_FN=generate_txn_main_ctrl_size_dynamic -DARGVAL=4 \
// RUN:   %S/Inputs/compare_main.cpp %host_link_flags -o aie4_linear_channels/ctrl_size.exe
// RUN: ./aie4_linear_channels/ctrl_size.exe aie4_linear_channels/ctrl_size.hex

// RUN: aie-translate --aie-npu-to-binary -aie-output-binary=false \
// RUN:   -aie-sequence-name=ctrl_len_static aie4_linear_channels/lowered.mlir > aie4_linear_channels/ctrl_len.hex
// RUN: %host_clang -std=c++17 -DDYN_STRUCTURAL -I%S/../../../../include \
// RUN:   -Iaie4_linear_channels -DGEN_HDR='"gen.h"' -DSTATIC_FN=generate_txn_main_ctrl_len_static \
// RUN:   -DDYN_FN=generate_txn_main_ctrl_len_dynamic -DARGVAL=128 \
// RUN:   %S/Inputs/compare_main.cpp %host_link_flags -o aie4_linear_channels/ctrl_len.exe
// RUN: ./aie4_linear_channels/ctrl_len.exe aie4_linear_channels/ctrl_len.hex

// RUN: aie-translate --aie-npu-to-binary -aie-output-binary=false \
// RUN:   -aie-sequence-name=trace_size_static aie4_linear_channels/lowered.mlir > aie4_linear_channels/trace_size.hex
// RUN: %host_clang -std=c++17 -DDYN_STRUCTURAL -I%S/../../../../include \
// RUN:   -Iaie4_linear_channels -DGEN_HDR='"gen.h"' -DSTATIC_FN=generate_txn_main_trace_size_static \
// RUN:   -DDYN_FN=generate_txn_main_trace_size_dynamic -DARGVAL=4 \
// RUN:   %S/Inputs/compare_main.cpp %host_link_flags -o aie4_linear_channels/trace_size.exe
// RUN: ./aie4_linear_channels/trace_size.exe aie4_linear_channels/trace_size.hex

// RUN: aie-translate --aie-npu-to-binary -aie-output-binary=false \
// RUN:   -aie-sequence-name=trace_len_static aie4_linear_channels/lowered.mlir > aie4_linear_channels/trace_len.hex
// RUN: %host_clang -std=c++17 -DDYN_STRUCTURAL -I%S/../../../../include \
// RUN:   -Iaie4_linear_channels -DGEN_HDR='"gen.h"' -DSTATIC_FN=generate_txn_main_trace_len_static \
// RUN:   -DDYN_FN=generate_txn_main_trace_len_dynamic -DARGVAL=256 \
// RUN:   %S/Inputs/compare_main.cpp %host_link_flags -o aie4_linear_channels/trace_len.exe
// RUN: ./aie4_linear_channels/trace_len.exe aie4_linear_channels/trace_len.hex

// RUN: %host_clang -std=c++17 -I%S/../../../../include -Iaie4_linear_channels \
// RUN:   -DGEN_HDR='"gen.h"' %S/Inputs/aie4_linear_channels_invalid.cpp \
// RUN:   %host_link_flags -o aie4_linear_channels/invalid.exe
// RUN: ./aie4_linear_channels/invalid.exe

// RUN: aie-translate --aie-npu-to-binary -aie-output-binary=false \
// RUN:   -aie-sequence-name=ctrl5_static aie4_linear_channels/lowered.mlir > aie4_linear_channels/ctrl5.hex
// RUN: %host_clang -std=c++17 -DDYN_STRUCTURAL -I%S/../../../../include \
// RUN:   -Iaie4_linear_channels -DGEN_HDR='"gen.h"' -DSTATIC_FN=generate_txn_main_ctrl5_static \
// RUN:   -DDYN_FN=generate_txn_main_ctrl5_dynamic -DARGVAL=8 \
// RUN:   %S/Inputs/compare_main.cpp %host_link_flags -o aie4_linear_channels/ctrl5.exe
// RUN: ./aie4_linear_channels/ctrl5.exe aie4_linear_channels/ctrl5.hex

// RUN: aie-translate --aie-npu-to-binary -aie-output-binary=false \
// RUN:   -aie-sequence-name=ctrl5_task_static aie4_linear_channels/lowered.mlir > aie4_linear_channels/ctrl5_task.hex
// RUN: %host_clang -std=c++17 -DDYN_STRUCTURAL -I%S/../../../../include \
// RUN:   -Iaie4_linear_channels -DGEN_HDR='"gen.h"' -DSTATIC_FN=generate_txn_main_ctrl5_task_static \
// RUN:   -DDYN_FN=generate_txn_main_ctrl5_task_dynamic -DARGVAL=2 \
// RUN:   %S/Inputs/compare_main.cpp %host_link_flags -o aie4_linear_channels/ctrl5_task.exe
// RUN: ./aie4_linear_channels/ctrl5_task.exe aie4_linear_channels/ctrl5_task.hex

// RUN: aie-translate --aie-npu-to-binary -aie-output-binary=false \
// RUN:   -aie-sequence-name=ctrl_unit_d3_static aie4_linear_channels/lowered.mlir > aie4_linear_channels/ctrl_unit_d3.hex
// RUN: %host_clang -std=c++17 -DDYN_STRUCTURAL -I%S/../../../../include \
// RUN:   -Iaie4_linear_channels -DGEN_HDR='"gen.h"' -DSTATIC_FN=generate_txn_main_ctrl_unit_d3_static \
// RUN:   -DDYN_FN=generate_txn_main_ctrl_unit_d3_dynamic -DARGVAL=4 \
// RUN:   %S/Inputs/compare_main.cpp %host_link_flags -o aie4_linear_channels/ctrl_unit_d3.exe
// RUN: ./aie4_linear_channels/ctrl_unit_d3.exe aie4_linear_channels/ctrl_unit_d3.hex

// RUN: aie-translate --aie-npu-to-binary -aie-output-binary=false \
// RUN:   -aie-sequence-name=trace_long_static aie4_linear_channels/lowered.mlir > aie4_linear_channels/trace_long.hex
// RUN: %host_clang -std=c++17 -DDYN_STRUCTURAL -I%S/../../../../include \
// RUN:   -Iaie4_linear_channels -DGEN_HDR='"gen.h"' -DSTATIC_FN=generate_txn_main_trace_long_static \
// RUN:   -DDYN_FN=generate_txn_main_trace_long_dynamic -DARGVAL=0 \
// RUN:   %S/Inputs/compare_main.cpp %host_link_flags -o aie4_linear_channels/trace_long.exe
// RUN: ./aie4_linear_channels/trace_long.exe aie4_linear_channels/trace_long.hex

// RUN: aie-translate --aie-npu-to-binary -aie-output-binary=false \
// RUN:   -aie-sequence-name=ctrl_id_static aie4_linear_channels/lowered.mlir > aie4_linear_channels/ctrl_id.hex
// RUN: %host_clang -std=c++17 -DDYN_STRUCTURAL -I%S/../../../../include \
// RUN:   -Iaie4_linear_channels -DGEN_HDR='"gen.h"' -DSTATIC_FN=generate_txn_main_ctrl_id_static \
// RUN:   -DDYN_FN=generate_txn_main_ctrl_id_dynamic -DARGVAL=5 \
// RUN:   %S/Inputs/compare_main.cpp %host_link_flags -o aie4_linear_channels/ctrl_id.exe
// RUN: ./aie4_linear_channels/ctrl_id.exe aie4_linear_channels/ctrl_id.hex

module {
  aie.device(npu3) {
    %shim = aie.tile(0, 0)
    aie.shim_dma_allocation @ctrl(%shim, ControlMM2S, 1)
    aie.shim_dma_allocation @trace(%shim, TraceS2MM, 0)

    aie.runtime_sequence @ctrl_size_static(%in: memref<1024xi32>) {
      aiex.npu.dma_memcpy_nd(%in[0, 0, 0, 8][1, 1, 4, 32][0, 0, 32, 1]) {metadata = @ctrl, id = 3 : i64} : memref<1024xi32>
    }
    aie.runtime_sequence @ctrl_size_dynamic(%in: memref<1024xi32>, %n: i64) {
      aiex.npu.dma_memcpy_nd(%in[0, 0, 0, 8][1, 1, %n, 32][0, 0, 32, 1]) {metadata = @ctrl, id = 3 : i64} : memref<1024xi32>
    }
    aie.runtime_sequence @trace_size_static(%in: memref<1024xi32>) {
      aiex.npu.dma_memcpy_nd(%in[0, 0, 0, 0][1, 1, 4, 64][0, 0, 64, 1]) {metadata = @trace, id = 2 : i64} : memref<1024xi32>
    }
    aie.runtime_sequence @trace_size_dynamic(%in: memref<1024xi32>, %n: i64) {
      aiex.npu.dma_memcpy_nd(%in[0, 0, 0, 0][1, 1, %n, 64][0, 0, 64, 1]) {metadata = @trace, id = 2 : i64} : memref<1024xi32>
    }

    aie.runtime_sequence @ctrl_len_static(%in: memref<1024xi32>) {
      %t = aiex.dma_configure_task(%shim, ControlMM2S, 0) {
        aie.dma_bd(%in : memref<1024xi32> offset = 0 len = 128) {bd_id = 5 : i32}
        aie.end
      }
      aiex.dma_start_task(%t)
    }

    aie.runtime_sequence @ctrl_len_dynamic(%in: memref<1024xi32>, %n: i32) {
      %t = aiex.dma_configure_task(%shim, ControlMM2S, 0) {
        aie.dma_bd(%in : memref<1024xi32> offset = 0 len = %n) {bd_id = 5 : i32}
        aie.end
      }
      aiex.dma_start_task(%t)
    }

    aie.runtime_sequence @trace_len_static(%in: memref<1024xi32>) {
      %t = aiex.dma_configure_task(%shim, TraceS2MM, 0) {
        aie.dma_bd(%in : memref<1024xi32> offset = 0 len = 256) {bd_id = 1 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t)
    }

    aie.runtime_sequence @trace_len_dynamic(%in: memref<1024xi32>, %n: i32) {
      %t = aiex.dma_configure_task(%shim, TraceS2MM, 0) {
        aie.dma_bd(%in : memref<1024xi32> offset = 0 len = %n) {bd_id = 1 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t)
    }

    // Five contiguous entries, and five with a unit d3, fold into the length.
    aie.runtime_sequence @ctrl5_static(%in: memref<1024xi32>) {
      aiex.npu.dma_memcpy_nd(%in[0, 0, 0, 0, 8][1, 2, 2, 3, 4][0, 24, 12, 4, 1]) {metadata = @ctrl, id = 3 : i64} : memref<1024xi32>
    }
    aie.runtime_sequence @ctrl5_dynamic(%in: memref<1024xi32>, %n: i64) {
      aiex.npu.dma_memcpy_nd(%in[0, 0, 0, 0, %n][1, 2, 2, 3, 4][0, 24, 12, 4, 1]) {metadata = @ctrl, id = 3 : i64} : memref<1024xi32>
    }
    aie.runtime_sequence @ctrl_unit_d3_static(%in: memref<1024xi32>) {
      aiex.npu.dma_memcpy_nd(%in[0, 0, 0, 0, 0][1, 1, 1, 4, 32][0, 0, 0, 32, 1]) {metadata = @ctrl, id = 3 : i64} : memref<1024xi32>
    }
    aie.runtime_sequence @ctrl_unit_d3_dynamic(%in: memref<1024xi32>, %n: i64) {
      aiex.npu.dma_memcpy_nd(%in[0, 0, 0, 0, 0][1, 1, 1, %n, 32][0, 0, 0, 32, 1]) {metadata = @ctrl, id = 3 : i64} : memref<1024xi32>
    }

    aie.runtime_sequence @ctrl5_task_static(%in: memref<1024xi32>) {
      %t = aiex.dma_configure_task(%shim, ControlMM2S, 0) {
        aie.dma_bd(%in : memref<1024xi32> offset = 0 len = 256 sizes = [1, 2, 1, 4, 32] strides = [0, 128, 0, 32, 1]) {bd_id = 5 : i32}
        aie.end
      }
      aiex.dma_start_task(%t)
    }

    aie.runtime_sequence @ctrl5_task_dynamic(%in: memref<1024xi32>, %n: i64) {
      %t = aiex.dma_configure_task(%shim, ControlMM2S, 0) {
        aie.dma_bd(%in : memref<1024xi32> offset = 0 len = 256 sizes = [1, %n, 1, 4, 32] strides = [0, 128, 0, 32, 1]) {bd_id = 5 : i32}
        aie.end
      }
      aiex.dma_start_task(%t)
    }

    // A trace buffer longer than a data BD's d0 wrap.
    aie.runtime_sequence @trace_long_static(%in: memref<16384xi32>) {
      aiex.npu.dma_memcpy_nd(%in[0, 0, 0, 0][1, 1, 1, 8192][0, 0, 0, 1]) {metadata = @trace, id = 2 : i64} : memref<16384xi32>
    }
    aie.runtime_sequence @trace_long_dynamic(%in: memref<16384xi32>, %n: i64) {
      aiex.npu.dma_memcpy_nd(%in[0, 0, 0, %n][1, 1, 1, 8192][0, 0, 0, 1]) {metadata = @trace, id = 2 : i64} : memref<16384xi32>
    }

    aie.runtime_sequence @ctrl_id_static(%in: memref<1024xi32>) {
      %t = aiex.dma_configure_task(%shim, ControlMM2S, 0) {
        aie.dma_bd(%in : memref<1024xi32> offset = 0 len = 128) {bd_id = 5 : i32}
        aie.end
      }
      aiex.dma_start_task(%t)
    }

    aie.runtime_sequence @ctrl_id_dynamic(%in: memref<1024xi32>, %id: i32) {
      %t = aiex.dma_configure_task(%shim, ControlMM2S, 0) {
        aie.dma_bd(%in : memref<1024xi32> offset = 0 len = 128) bd_id_val %id : i32
        aie.end
      }
      aiex.dma_start_task(%t)
    }

    // Only for Inputs/aie4_linear_channels_invalid.cpp.
    aie.runtime_sequence @trace_id(%in: memref<1024xi32>, %id: i32) {
      %t = aiex.dma_configure_task(%shim, TraceS2MM, 0) {
        aie.dma_bd(%in : memref<1024xi32> offset = 0 len = 256) bd_id_val %id : i32
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t)
    }

    aie.runtime_sequence @ctrl_len_field(%in: memref<33554432xi32>, %n: i32) {
      %t = aiex.dma_configure_task(%shim, ControlMM2S, 0) {
        aie.dma_bd(%in : memref<33554432xi32> offset = 0 len = %n) {bd_id = 5 : i32}
        aie.end
      }
      aiex.dma_start_task(%t)
    }

    // The runtime d0 a linear transfer replaces must match its length.
    aie.runtime_sequence @ctrl_d0_len(%in: memref<1024xi32>, %n: i64) {
      %t = aiex.dma_configure_task(%shim, ControlMM2S, 0) {
        aie.dma_bd(%in : memref<1024xi32> offset = 0 len = 128 sizes = [1, 1, 1, %n] strides = [0, 0, 0, 1]) {bd_id = 5 : i32}
        aie.end
      }
      aiex.dma_start_task(%t)
    }
  }
}
