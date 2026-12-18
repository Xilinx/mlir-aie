//===- aie4_d3.mlir --------------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A runtime-valued BD with a fourth addressing dimension (d3) on an AIE4 shim
// and mem tile must program the same registers as the static BD, one runtime
// operand at a time: D2_Wrap and D3_Stepsize included. A runtime d3 of size 1
// leaves both 0, as the static path does when it drops such a d3, and needs
// no D2_Wrap bound on d2 then. A pattern that the static path folds into a
// linear transfer, with or without a unit d3, folds the same way with a
// runtime offset.
// Inputs/aie4_d3_invalid.cpp checks that the host builder refuses operands
// that do not fit their fields.
//
//===----------------------------------------------------------------------===//

// REQUIRES: peano

// RUN: rm -rf aie4_d3 && mkdir -p aie4_d3
// RUN: aie-opt --aie-normalize-dma-bd-dims --aie-decompose-large-dma-bd \
// RUN:   --aie-substitute-shim-dma-allocations --aie-dma-tasks-to-npu \
// RUN:   --aie-dma-to-npu %s -o aie4_d3/lowered.mlir
// RUN: aie-translate --aie-npu-to-cpp aie4_d3/lowered.mlir > aie4_d3/gen.h
// RUN: %host_clang -std=c++17 -I%S/../../../../include -Iaie4_d3 \
// RUN:   -DGEN_HDR='"gen.h"' %S/Inputs/aie4_d3_invalid.cpp \
// RUN:   %host_link_flags -o aie4_d3/invalid.exe
// RUN: ./aie4_d3/invalid.exe

// RUN: aie-translate --aie-npu-to-binary -aie-output-binary=false \
// RUN:   -aie-sequence-name=offset_static aie4_d3/lowered.mlir > aie4_d3/offset.hex
// RUN: %host_clang -std=c++17 -DDYN_STRUCTURAL -I%S/../../../../include -Iaie4_d3 \
// RUN:   -DGEN_HDR='"gen.h"' -DSTATIC_FN=generate_txn_main_offset_static \
// RUN:   -DDYN_FN=generate_txn_main_offset_dynamic -DARGVAL=3 \
// RUN:   %S/Inputs/compare_main.cpp %host_link_flags -o aie4_d3/offset.exe
// RUN: ./aie4_d3/offset.exe aie4_d3/offset.hex

// RUN: aie-translate --aie-npu-to-binary -aie-output-binary=false \
// RUN:   -aie-sequence-name=size_static aie4_d3/lowered.mlir > aie4_d3/size.hex
// RUN: %host_clang -std=c++17 -DDYN_STRUCTURAL -I%S/../../../../include -Iaie4_d3 \
// RUN:   -DGEN_HDR='"gen.h"' -DSTATIC_FN=generate_txn_main_size_static \
// RUN:   -DDYN_FN=generate_txn_main_size_dynamic -DARGVAL=3 \
// RUN:   %S/Inputs/compare_main.cpp %host_link_flags -o aie4_d3/size.exe
// RUN: ./aie4_d3/size.exe aie4_d3/size.hex

// RUN: aie-translate --aie-npu-to-binary -aie-output-binary=false \
// RUN:   -aie-sequence-name=stride_static aie4_d3/lowered.mlir > aie4_d3/stride.hex
// RUN: %host_clang -std=c++17 -DDYN_STRUCTURAL -I%S/../../../../include -Iaie4_d3 \
// RUN:   -DGEN_HDR='"gen.h"' -DSTATIC_FN=generate_txn_main_stride_static \
// RUN:   -DDYN_FN=generate_txn_main_stride_dynamic -DARGVAL=4 \
// RUN:   %S/Inputs/compare_main.cpp %host_link_flags -o aie4_d3/stride.exe
// RUN: ./aie4_d3/stride.exe aie4_d3/stride.hex

// RUN: aie-translate --aie-npu-to-binary -aie-output-binary=false \
// RUN:   -aie-sequence-name=d3_stride_static aie4_d3/lowered.mlir > aie4_d3/d3_stride.hex
// RUN: %host_clang -std=c++17 -DDYN_STRUCTURAL -I%S/../../../../include -Iaie4_d3 \
// RUN:   -DGEN_HDR='"gen.h"' -DSTATIC_FN=generate_txn_main_d3_stride_static \
// RUN:   -DDYN_FN=generate_txn_main_d3_stride_dynamic -DARGVAL=30 \
// RUN:   %S/Inputs/compare_main.cpp %host_link_flags -o aie4_d3/d3_stride.exe
// RUN: ./aie4_d3/d3_stride.exe aie4_d3/d3_stride.hex

// RUN: aie-translate --aie-npu-to-binary -aie-output-binary=false \
// RUN:   -aie-sequence-name=d3_size_static aie4_d3/lowered.mlir > aie4_d3/d3_size.hex
// RUN: %host_clang -std=c++17 -DDYN_STRUCTURAL -I%S/../../../../include -Iaie4_d3 \
// RUN:   -DGEN_HDR='"gen.h"' -DSTATIC_FN=generate_txn_main_d3_size_static \
// RUN:   -DDYN_FN=generate_txn_main_d3_size_dynamic -DARGVAL=2 \
// RUN:   %S/Inputs/compare_main.cpp %host_link_flags -o aie4_d3/d3_size.exe
// RUN: ./aie4_d3/d3_size.exe aie4_d3/d3_size.hex

// RUN: aie-translate --aie-npu-to-binary -aie-output-binary=false \
// RUN:   -aie-sequence-name=d3_unit_static aie4_d3/lowered.mlir > aie4_d3/d3_unit.hex
// RUN: %host_clang -std=c++17 -DDYN_STRUCTURAL -I%S/../../../../include -Iaie4_d3 \
// RUN:   -DGEN_HDR='"gen.h"' -DSTATIC_FN=generate_txn_main_d3_unit_static \
// RUN:   -DDYN_FN=generate_txn_main_d3_unit_dynamic -DARGVAL=1 \
// RUN:   %S/Inputs/compare_main.cpp %host_link_flags -o aie4_d3/d3_unit.exe
// RUN: ./aie4_d3/d3_unit.exe aie4_d3/d3_unit.hex

// RUN: aie-translate --aie-npu-to-binary -aie-output-binary=false \
// RUN:   -aie-sequence-name=length_static aie4_d3/lowered.mlir > aie4_d3/length.hex
// RUN: %host_clang -std=c++17 -DDYN_STRUCTURAL -I%S/../../../../include -Iaie4_d3 \
// RUN:   -DGEN_HDR='"gen.h"' -DSTATIC_FN=generate_txn_main_length_static \
// RUN:   -DDYN_FN=generate_txn_main_length_dynamic -DARGVAL=48 \
// RUN:   %S/Inputs/compare_main.cpp %host_link_flags -o aie4_d3/length.exe
// RUN: ./aie4_d3/length.exe aie4_d3/length.hex

// RUN: aie-translate --aie-npu-to-binary -aie-output-binary=false \
// RUN:   -aie-sequence-name=id_static aie4_d3/lowered.mlir > aie4_d3/id.hex
// RUN: %host_clang -std=c++17 -DDYN_STRUCTURAL -I%S/../../../../include -Iaie4_d3 \
// RUN:   -DGEN_HDR='"gen.h"' -DSTATIC_FN=generate_txn_main_id_static \
// RUN:   -DDYN_FN=generate_txn_main_id_dynamic -DARGVAL=1 \
// RUN:   %S/Inputs/compare_main.cpp %host_link_flags -o aie4_d3/id.exe
// RUN: ./aie4_d3/id.exe aie4_d3/id.hex

// RUN: aie-translate --aie-npu-to-binary -aie-output-binary=false \
// RUN:   -aie-sequence-name=mem_size_static aie4_d3/lowered.mlir > aie4_d3/mem_size.hex
// RUN: %host_clang -std=c++17 -DDYN_STRUCTURAL -I%S/../../../../include -Iaie4_d3 \
// RUN:   -DGEN_HDR='"gen.h"' -DSTATIC_FN=generate_txn_main_mem_size_static \
// RUN:   -DDYN_FN=generate_txn_main_mem_size_dynamic -DARGVAL=2 \
// RUN:   %S/Inputs/compare_main.cpp %host_link_flags -o aie4_d3/mem_size.exe
// RUN: ./aie4_d3/mem_size.exe aie4_d3/mem_size.hex

// RUN: aie-translate --aie-npu-to-binary -aie-output-binary=false \
// RUN:   -aie-sequence-name=mem_stride_static aie4_d3/lowered.mlir > aie4_d3/mem_stride.hex
// RUN: %host_clang -std=c++17 -DDYN_STRUCTURAL -I%S/../../../../include -Iaie4_d3 \
// RUN:   -DGEN_HDR='"gen.h"' -DSTATIC_FN=generate_txn_main_mem_stride_static \
// RUN:   -DDYN_FN=generate_txn_main_mem_stride_dynamic -DARGVAL=30 \
// RUN:   %S/Inputs/compare_main.cpp %host_link_flags -o aie4_d3/mem_stride.exe
// RUN: ./aie4_d3/mem_stride.exe aie4_d3/mem_stride.hex

// RUN: aie-translate --aie-npu-to-binary -aie-output-binary=false \
// RUN:   -aie-sequence-name=d2_unit_wrap_static aie4_d3/lowered.mlir > aie4_d3/d2_unit_wrap.hex
// RUN: %host_clang -std=c++17 -DDYN_STRUCTURAL -I%S/../../../../include -Iaie4_d3 \
// RUN:   -DGEN_HDR='"gen.h"' -DSTATIC_FN=generate_txn_main_d2_unit_wrap_static \
// RUN:   -DDYN_FN=generate_txn_main_d2_unit_wrap_dynamic -DARGVAL=1 \
// RUN:   %S/Inputs/compare_main.cpp %host_link_flags -o aie4_d3/d2_unit_wrap.exe
// RUN: ./aie4_d3/d2_unit_wrap.exe aie4_d3/d2_unit_wrap.hex

// RUN: aie-translate --aie-npu-to-binary -aie-output-binary=false \
// RUN:   -aie-sequence-name=contig_static aie4_d3/lowered.mlir > aie4_d3/contig.hex
// RUN: %host_clang -std=c++17 -DDYN_STRUCTURAL -I%S/../../../../include -Iaie4_d3 \
// RUN:   -DGEN_HDR='"gen.h"' -DSTATIC_FN=generate_txn_main_contig_static \
// RUN:   -DDYN_FN=generate_txn_main_contig_dynamic -DARGVAL=8 \
// RUN:   %S/Inputs/compare_main.cpp %host_link_flags -o aie4_d3/contig.exe
// RUN: ./aie4_d3/contig.exe aie4_d3/contig.hex

// RUN: aie-translate --aie-npu-to-binary -aie-output-binary=false \
// RUN:   -aie-sequence-name=unit_d3_i8_static aie4_d3/lowered.mlir > aie4_d3/unit_d3_i8.hex
// RUN: %host_clang -std=c++17 -DDYN_STRUCTURAL -I%S/../../../../include -Iaie4_d3 \
// RUN:   -DGEN_HDR='"gen.h"' -DSTATIC_FN=generate_txn_main_unit_d3_i8_static \
// RUN:   -DDYN_FN=generate_txn_main_unit_d3_i8_dynamic -DARGVAL=4 \
// RUN:   %S/Inputs/compare_main.cpp %host_link_flags -o aie4_d3/unit_d3_i8.exe
// RUN: ./aie4_d3/unit_d3_i8.exe aie4_d3/unit_d3_i8.hex

// RUN: aie-translate --aie-npu-to-binary -aie-output-binary=false \
// RUN:   -aie-sequence-name=i24_static aie4_d3/lowered.mlir > aie4_d3/i24.hex
// RUN: %host_clang -std=c++17 -DDYN_STRUCTURAL -I%S/../../../../include -Iaie4_d3 \
// RUN:   -DGEN_HDR='"gen.h"' -DSTATIC_FN=generate_txn_main_i24_static \
// RUN:   -DDYN_FN=generate_txn_main_i24_dynamic -DARGVAL=3 \
// RUN:   %S/Inputs/compare_main.cpp %host_link_flags -o aie4_d3/i24.exe
// RUN: ./aie4_d3/i24.exe aie4_d3/i24.hex

module {
  aie.device(npu3) {
    %shim = aie.tile(0, 0)
    %mem = aie.tile(0, 1)
    %mem_buf = aie.buffer(%mem) {address = 4096 : i32} : memref<4096xi32>
    aie.shim_dma_allocation @input(%shim, MM2S, 0)

    aie.runtime_sequence @offset_static(%in: memref<128xi32>) {
      aiex.npu.dma_memcpy_nd(%in[0, 0, 0, 0, 3][1, 2, 2, 3, 4][0, 30, 12, 4, 1]) {metadata = @input, id = 0 : i64} : memref<128xi32>
    }
    aie.runtime_sequence @offset_dynamic(%in: memref<128xi32>, %n: i64) {
      aiex.npu.dma_memcpy_nd(%in[0, 0, 0, 0, %n][1, 2, 2, 3, 4][0, 30, 12, 4, 1]) {metadata = @input, id = 0 : i64} : memref<128xi32>
    }

    aie.runtime_sequence @size_static(%in: memref<128xi32>) {
      %t = aiex.dma_configure_task(%shim, MM2S, 0) {
        aie.dma_bd(%in : memref<128xi32> offset = 0 len = 48 sizes = [1, 2, 2, 3, 4] strides = [0, 30, 12, 4, 1]) {bd_id = 0 : i32}
        aie.end
      }
      aiex.dma_start_task(%t)
    }

    aie.runtime_sequence @size_dynamic(%in: memref<128xi32>, %n: i64) {
      %t = aiex.dma_configure_task(%shim, MM2S, 0) {
        aie.dma_bd(%in : memref<128xi32> offset = 0 len = 48 sizes = [1, 2, 2, %n, 4] strides = [0, 30, 12, 4, 1]) {bd_id = 0 : i32}
        aie.end
      }
      aiex.dma_start_task(%t)
    }

    aie.runtime_sequence @stride_static(%in: memref<128xi32>) {
      %t = aiex.dma_configure_task(%shim, MM2S, 0) {
        aie.dma_bd(%in : memref<128xi32> offset = 0 len = 48 sizes = [1, 2, 2, 3, 4] strides = [0, 30, 12, 4, 1]) {bd_id = 0 : i32}
        aie.end
      }
      aiex.dma_start_task(%t)
    }

    aie.runtime_sequence @stride_dynamic(%in: memref<128xi32>, %n: i64) {
      %t = aiex.dma_configure_task(%shim, MM2S, 0) {
        aie.dma_bd(%in : memref<128xi32> offset = 0 len = 48 sizes = [1, 2, 2, 3, 4] strides = [0, 30, 12, %n, 1]) {bd_id = 0 : i32}
        aie.end
      }
      aiex.dma_start_task(%t)
    }

    aie.runtime_sequence @d3_stride_static(%in: memref<128xi32>) {
      %t = aiex.dma_configure_task(%shim, MM2S, 0) {
        aie.dma_bd(%in : memref<128xi32> offset = 0 len = 48 sizes = [1, 2, 2, 3, 4] strides = [0, 30, 12, 4, 1]) {bd_id = 0 : i32}
        aie.end
      }
      aiex.dma_start_task(%t)
    }

    aie.runtime_sequence @d3_stride_dynamic(%in: memref<128xi32>, %n: i64) {
      %t = aiex.dma_configure_task(%shim, MM2S, 0) {
        aie.dma_bd(%in : memref<128xi32> offset = 0 len = 48 sizes = [1, 2, 2, 3, 4] strides = [0, %n, 12, 4, 1]) {bd_id = 0 : i32}
        aie.end
      }
      aiex.dma_start_task(%t)
    }

    aie.runtime_sequence @d3_size_static(%in: memref<128xi32>) {
      %t = aiex.dma_configure_task(%shim, MM2S, 0) {
        aie.dma_bd(%in : memref<128xi32> offset = 0 len = 48 sizes = [1, 2, 2, 3, 4] strides = [0, 30, 12, 4, 1]) {bd_id = 0 : i32}
        aie.end
      }
      aiex.dma_start_task(%t)
    }

    aie.runtime_sequence @d3_size_dynamic(%in: memref<128xi32>, %n: i64) {
      %t = aiex.dma_configure_task(%shim, MM2S, 0) {
        aie.dma_bd(%in : memref<128xi32> offset = 0 len = 48 sizes = [1, %n, 2, 3, 4] strides = [0, 30, 12, 4, 1]) {bd_id = 0 : i32}
        aie.end
      }
      aiex.dma_start_task(%t)
    }

    aie.runtime_sequence @d3_unit_static(%in: memref<128xi32>) {
      %t = aiex.dma_configure_task(%shim, MM2S, 0) {
        aie.dma_bd(%in : memref<128xi32> offset = 0 len = 24 sizes = [1, 1, 2, 3, 4] strides = [0, 30, 16, 4, 1]) {bd_id = 0 : i32}
        aie.end
      }
      aiex.dma_start_task(%t)
    }

    aie.runtime_sequence @d3_unit_dynamic(%in: memref<128xi32>, %n: i64) {
      %t = aiex.dma_configure_task(%shim, MM2S, 0) {
        aie.dma_bd(%in : memref<128xi32> offset = 0 len = 24 sizes = [1, %n, 2, 3, 4] strides = [0, 30, 16, 4, 1]) {bd_id = 0 : i32}
        aie.end
      }
      aiex.dma_start_task(%t)
    }

    aie.runtime_sequence @length_static(%in: memref<128xi32>) {
      %t = aiex.dma_configure_task(%shim, MM2S, 0) {
        aie.dma_bd(%in : memref<128xi32> offset = 0 len = 48 sizes = [1, 2, 2, 3, 4] strides = [0, 30, 12, 4, 1]) {bd_id = 0 : i32}
        aie.end
      }
      aiex.dma_start_task(%t)
    }

    aie.runtime_sequence @length_dynamic(%in: memref<128xi32>, %n: i32) {
      %t = aiex.dma_configure_task(%shim, MM2S, 0) {
        aie.dma_bd(%in : memref<128xi32> offset = 0 len = %n sizes = [1, 2, 2, 3, 4] strides = [0, 30, 12, 4, 1]) {bd_id = 0 : i32}
        aie.end
      }
      aiex.dma_start_task(%t)
    }

    aie.runtime_sequence @id_static(%in: memref<128xi32>) {
      %t = aiex.dma_configure_task(%shim, MM2S, 0) {
        aie.dma_bd(%in : memref<128xi32> offset = 0 len = 48 sizes = [1, 2, 2, 3, 4] strides = [0, 30, 12, 4, 1]) {bd_id = 1 : i32}
        aie.end
      }
      aiex.dma_start_task(%t)
    }

    aie.runtime_sequence @id_dynamic(%in: memref<128xi32>, %id: i32) {
      %t = aiex.dma_configure_task(%shim, MM2S, 0) {
        aie.dma_bd(%in : memref<128xi32> offset = 0 len = 48 sizes = [1, 2, 2, 3, 4] strides = [0, 30, 12, 4, 1]) bd_id_val %id : i32
        aie.end
      }
      aiex.dma_start_task(%t)
    }

    aie.runtime_sequence @wide_length(%in: memref<128xi128>, %n: i32) {
      %t = aiex.dma_configure_task(%shim, MM2S, 0) {
        aie.dma_bd(%in : memref<128xi128> offset = 0 len = %n) {bd_id = 0 : i32}
        aie.end
      }
      aiex.dma_start_task(%t)
    }

    aie.runtime_sequence @wide_stride(%in: memref<128xi128>, %n: i64) {
      %t = aiex.dma_configure_task(%shim, MM2S, 0) {
        aie.dma_bd(%in : memref<128xi128> offset = 0 len = 48 sizes = [1, 2, 2, 3, 4] strides = [0, 30, 12, %n, 1]) {bd_id = 0 : i32}
        aie.end
      }
      aiex.dma_start_task(%t)
    }

    aie.runtime_sequence @mem_size_static() {
      %t = aiex.dma_configure_task(%mem, MM2S, 1) {
        aie.dma_bd(%mem_buf : memref<4096xi32> offset = 0 len = 48 sizes = [1, 2, 2, 3, 4] strides = [0, 30, 12, 4, 1]) {bd_id = 0 : i32}
        aie.end
      }
      aiex.dma_start_task(%t)
    }

    aie.runtime_sequence @mem_size_dynamic(%n: i64) {
      %t = aiex.dma_configure_task(%mem, MM2S, 1) {
        aie.dma_bd(%mem_buf : memref<4096xi32> offset = 0 len = 48 sizes = [1, %n, 2, 3, 4] strides = [0, 30, 12, 4, 1]) {bd_id = 0 : i32}
        aie.end
      }
      aiex.dma_start_task(%t)
    }

    aie.runtime_sequence @mem_stride_static() {
      %t = aiex.dma_configure_task(%mem, MM2S, 1) {
        aie.dma_bd(%mem_buf : memref<4096xi32> offset = 0 len = 48 sizes = [1, 2, 2, 3, 4] strides = [0, 30, 12, 4, 1]) {bd_id = 0 : i32}
        aie.end
      }
      aiex.dma_start_task(%t)
    }

    aie.runtime_sequence @mem_stride_dynamic(%n: i64) {
      %t = aiex.dma_configure_task(%mem, MM2S, 1) {
        aie.dma_bd(%mem_buf : memref<4096xi32> offset = 0 len = 48 sizes = [1, 2, 2, 3, 4] strides = [0, %n, 12, 4, 1]) {bd_id = 0 : i32}
        aie.end
      }
      aiex.dma_start_task(%t)
    }

    // A d2 past D2_Wrap is legal while the runtime d3 is 1.
    aie.runtime_sequence @d2_unit_wrap_static(%in: memref<1048576xi32>) {
      %t = aiex.dma_configure_task(%shim, MM2S, 0) {
        aie.dma_bd(%in : memref<1048576xi32> offset = 0 len = 60000 sizes = [1, 1, 5000, 3, 4] strides = [0, 80000, 16, 4, 1]) {bd_id = 0 : i32}
        aie.end
      }
      aiex.dma_start_task(%t)
    }

    aie.runtime_sequence @d2_unit_wrap_dynamic(%in: memref<1048576xi32>, %n: i64) {
      %t = aiex.dma_configure_task(%shim, MM2S, 0) {
        aie.dma_bd(%in : memref<1048576xi32> offset = 0 len = 60000 sizes = [1, %n, 5000, 3, 4] strides = [0, 80000, 16, 4, 1]) {bd_id = 0 : i32}
        aie.end
      }
      aiex.dma_start_task(%t)
    }

    // A contiguous pattern with a d2 past D2_Wrap folds into the length.
    aie.runtime_sequence @contig_static(%in: memref<1048576xi32>) {
      aiex.npu.dma_memcpy_nd(%in[0, 0, 0, 0, 8][1, 2, 4096, 1, 4][0, 16384, 4, 0, 1]) {metadata = @input, id = 0 : i64} : memref<1048576xi32>
    }
    aie.runtime_sequence @contig_dynamic(%in: memref<1048576xi32>, %n: i64) {
      aiex.npu.dma_memcpy_nd(%in[0, 0, 0, 0, %n][1, 2, 4096, 1, 4][0, 16384, 4, 0, 1]) {metadata = @input, id = 0 : i64} : memref<1048576xi32>
    }

    // A unit d3 is dropped before its stride is checked against the granule.
    aie.runtime_sequence @unit_d3_i8_static(%in: memref<128xi8>) {
      aiex.npu.dma_memcpy_nd(%in[0, 0, 0, 0, 4][1, 1, 2, 3, 4][0, 1, 12, 4, 1]) {metadata = @input, id = 0 : i64} : memref<128xi8>
    }
    aie.runtime_sequence @unit_d3_i8_dynamic(%in: memref<128xi8>, %n: i64) {
      aiex.npu.dma_memcpy_nd(%in[0, 0, 0, 0, %n][1, 1, 2, 3, 4][0, 1, 12, 4, 1]) {metadata = @input, id = 0 : i64} : memref<128xi8>
    }

    // An element that does not divide the granule: 48 i24 are 36 granules.
    aie.runtime_sequence @i24_static(%in: memref<128xi24>) {
      %t = aiex.dma_configure_task(%shim, MM2S, 0) {
        aie.dma_bd(%in : memref<128xi24> offset = 0 len = 48 sizes = [1, 2, 2, 3, 4] strides = [0, 32, 12, 4, 1]) {bd_id = 0 : i32}
        aie.end
      }
      aiex.dma_start_task(%t)
    }

    aie.runtime_sequence @i24_dynamic(%in: memref<128xi24>, %n: i64) {
      %t = aiex.dma_configure_task(%shim, MM2S, 0) {
        aie.dma_bd(%in : memref<128xi24> offset = 0 len = 48 sizes = [1, 2, 2, %n, 4] strides = [0, 32, 12, 4, 1]) {bd_id = 0 : i32}
        aie.end
      }
      aiex.dma_start_task(%t)
    }

    // Only for Inputs/aie4_d3_invalid.cpp. Without `len` and over a large
    // buffer, an operand past its field fails that field's check first.
    aie.runtime_sequence @d2_wrap(%in: memref<1048576xi32>, %n: i64) {
      %t = aiex.dma_configure_task(%shim, MM2S, 0) {
        aie.dma_bd(%in : memref<1048576xi32> offset = 0 sizes = [1, 2, %n, 3, 4] strides = [0, 60000, 12, 4, 1]) {bd_id = 0 : i32}
        aie.end
      }
      aiex.dma_start_task(%t)
    }

    aie.runtime_sequence @d2_wrap_d3(%in: memref<1048576xi32>, %n: i64) {
      %t = aiex.dma_configure_task(%shim, MM2S, 0) {
        aie.dma_bd(%in : memref<1048576xi32> offset = 0 sizes = [1, %n, 5000, 3, 4] strides = [0, 80000, 16, 4, 1]) {bd_id = 0 : i32}
        aie.end
      }
      aiex.dma_start_task(%t)
    }

    aie.runtime_sequence @d3_size_field(%in: memref<1048576xi32>, %n: i64) {
      %t = aiex.dma_configure_task(%shim, MM2S, 0) {
        aie.dma_bd(%in : memref<1048576xi32> offset = 0 sizes = [1, %n, 2, 3, 4] strides = [0, 30, 12, 4, 1]) {bd_id = 0 : i32}
        aie.end
      }
      aiex.dma_start_task(%t)
    }

    aie.runtime_sequence @d3_stride_field(%in: memref<16777216xi32>, %n: i64) {
      %t = aiex.dma_configure_task(%shim, MM2S, 0) {
        aie.dma_bd(%in : memref<16777216xi32> offset = 0 sizes = [1, 2, 2, 3, 4] strides = [0, %n, 12, 4, 1]) {bd_id = 0 : i32}
        aie.end
      }
      aiex.dma_start_task(%t)
    }

    aie.runtime_sequence @mem_size_field(%n: i64) {
      %t = aiex.dma_configure_task(%mem, MM2S, 1) {
        aie.dma_bd(%mem_buf : memref<4096xi32> offset = 0 sizes = [1, %n, 2, 3, 4] strides = [0, 30, 12, 4, 1]) {bd_id = 0 : i32}
        aie.end
      }
      aiex.dma_start_task(%t)
    }

    aie.runtime_sequence @mem_stride_field(%n: i64) {
      %t = aiex.dma_configure_task(%mem, MM2S, 1) {
        aie.dma_bd(%mem_buf : memref<4096xi32> offset = 0 sizes = [1, 2, 2, 3, 4] strides = [0, %n, 12, 4, 1]) {bd_id = 0 : i32}
        aie.end
      }
      aiex.dma_start_task(%t)
    }

    // With %off = 2^32 - 1 the walk starts at element 2^64, which a 64-bit
    // sum wraps to 0.
    aie.runtime_sequence @bounds_wrap(%in: memref<4294967296xi32>, %off: i64) {
      aiex.npu.dma_memcpy_nd(%in[0, %off, 2, 0, 1][1, 1, 1, 1, 4][0, 4294967295, 4294967295, 0, 1]) {metadata = @input, id = 0 : i64} : memref<4294967296xi32>
    }
  }
}
