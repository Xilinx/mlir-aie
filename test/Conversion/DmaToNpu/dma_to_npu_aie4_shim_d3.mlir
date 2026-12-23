//===- dma_to_npu_aie4_shim_d3.mlir ----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --split-input-file --aie-dma-to-npu %s | FileCheck %s

// A five-entry dma_memcpy_nd on an AIE4 shim is [iteration, d3, d2, d1, d0].
// D2_Wrap (word 3, bits 11:0) is 2 and D3_Stepsize (word 8, bits 31:10) is 32
// granules. buffer_length covers d0..d3: 4 * 3 * 2 * 2 = 48.
// CHECK-LABEL: aie.device(npu3)
// CHECK: memref.global "private" constant @blockwrite_data_0 : memref<9xi32> = dense<[0, 0, 48, 50343938, 2097152, 4, 12, 0, 32768]>
module {
  aie.device(npu3) {
    aie.runtime_sequence(%in : memref<128xi32>) {
      aiex.npu.dma_memcpy_nd(%in[0, 0, 0, 0, 0][1, 2, 2, 3, 4][0, 32, 12, 4, 1]) {
        metadata = @of_fromMem,
        id = 0 : i64
      } : memref<128xi32>
    }
    %tile_0_0 = aie.tile(0, 0)
    aie.shim_dma_allocation @of_fromMem(%tile_0_0, MM2S, 0)
  }
}

// -----

// The iteration is the first entry. Each field holds its actual step:
// d1 5, d2 17, d3 40 (word 8 = 40 << 10), iteration 100, with an
// iteration size of 2 - 1 (word 7 bits 27:22). The queue push repeats once
// (Repeat_Count, bits 27:16).
// CHECK-LABEL: aie.device(npu3)
// CHECK: memref.global "private" constant @blockwrite_data_0 : memref<9xi32> = dense<[0, 0, 48, 50343938, 2097152, 5, 17, 4194404, 40960]>
// CHECK: %[[PUSH:.*]] = arith.constant 65536 : i32
// CHECK: aiex.npu.write32(%{{.*}}, %[[PUSH]])
module {
  aie.device(npu3) {
    aie.runtime_sequence(%in : memref<256xi32>) {
      aiex.npu.dma_memcpy_nd(%in[0, 0, 0, 0, 0][2, 2, 2, 3, 4][100, 40, 17, 5, 1]) {
        metadata = @of_fromMem,
        id = 0 : i64
      } : memref<256xi32>
    }
    %tile_0_0 = aie.tile(0, 0)
    aie.shim_dma_allocation @of_fromMem(%tile_0_0, MM2S, 0)
  }
}

// -----

// A unit d3 is dropped: the BD is the four-entry one, without D2_Wrap.
// CHECK-LABEL: aie.device(npu3)
// CHECK: memref.global "private" constant @blockwrite_data_0 : memref<9xi32> = dense<[0, 0, 3, 50343936, 524288, 4, 0, 0, 0]>
module {
  aie.device(npu3) {
    aie.runtime_sequence(%in : memref<64xi32>) {
      aiex.npu.dma_memcpy_nd(%in[0, 0, 0, 0, 0][1, 1, 1, 3, 1][0, 7, 0, 4, 1]) {
        metadata = @of_fromMem,
        id = 0 : i64
      } : memref<64xi32>
    }
    %tile_0_0 = aie.tile(0, 0)
    aie.shim_dma_allocation @of_fromMem(%tile_0_0, MM2S, 0)
  }
}

// -----

// Byte elements: d0 is 4 bytes, one granule; d1, d2 and d3 step 8, 16 and 24
// bytes, 2, 4 and 6 granules. buffer_length is 1 * 2 * 2 * 3 = 12.
// CHECK-LABEL: aie.device(npu3)
// CHECK: memref.global "private" constant @blockwrite_data_0 : memref<9xi32> = dense<[0, 0, 12, 50339842, 524288, 2, 4, 0, 6144]>
module {
  aie.device(npu3) {
    aie.runtime_sequence(%in : memref<128xi8>) {
      aiex.npu.dma_memcpy_nd(%in[0, 0, 0, 0, 0][1, 3, 2, 2, 4][0, 24, 16, 8, 1]) {
        metadata = @of_fromMem,
        id = 0 : i64
      } : memref<128xi8>
    }
    %tile_0_0 = aie.tile(0, 0)
    aie.shim_dma_allocation @of_fromMem(%tile_0_0, MM2S, 0)
  }
}

// -----

// A contiguous five-entry pattern needs no wraps: it lowers in linear mode,
// buffer_length 4 * 3 * 2 * 2 = 48 and the offset 1 * 24 elements = 96 bytes.
// CHECK-LABEL: aie.device(npu3)
// CHECK: memref.global "private" constant @blockwrite_data_0 : memref<9xi32> = dense<[0, 0, 48, 50331648, 0, 0, 0, 0, 0]>
// CHECK: aiex.npu.address_patch
// CHECK-SAME: %c96_i32
module {
  aie.device(npu3) {
    aie.runtime_sequence(%in : memref<128xi32>) {
      aiex.npu.dma_memcpy_nd(%in[0, 1, 0, 0, 0][1, 2, 2, 3, 4][0, 24, 12, 4, 1]) {
        metadata = @of_fromMem,
        id = 0 : i64
      } : memref<128xi32>
    }
    %tile_0_0 = aie.tile(0, 0)
    aie.shim_dma_allocation @of_fromMem(%tile_0_0, MM2S, 0)
  }
}

// -----

// aiex.npu.writebd with d3_size/d3_stride writes D2_Wrap and D3_Stepsize.
// CHECK-LABEL: aie.device(npu3)
// CHECK: memref.global "private" constant @blockwrite_data_0 : memref<9xi32> = dense<[0, 0, 24, 50343938, 2097152, 2, 12, 0, 24576]>
module {
  aie.device(npu3) {
    aie.runtime_sequence() {
      aiex.npu.writebd {
        bd_id = 0 : i32, buffer_length = 24 : i32, buffer_offset = 0 : i32,
        enable_packet = 0 : i32, out_of_order_id = 0 : i32, packet_id = 0 : i32,
        packet_type = 0 : i32, column = 0 : i32, row = 0 : i32,
        d0_size = 4 : i32, d0_stride = 0 : i32, d0_zero_after = 0 : i32,
        d0_zero_before = 0 : i32, d1_size = 3 : i32, d1_stride = 2 : i32,
        d1_zero_after = 0 : i32, d1_zero_before = 0 : i32, d2_size = 2 : i32,
        d2_stride = 12 : i32, d2_zero_after = 0 : i32, d2_zero_before = 0 : i32,
        d3_size = 2 : i32, d3_stride = 24 : i32, iteration_current = 0 : i32,
        iteration_size = 0 : i32, iteration_stride = 0 : i32,
        lock_acq_enable = 0 : i32, lock_acq_id = 0 : i32, lock_acq_val = 0 : i32,
        lock_rel_id = 0 : i32, lock_rel_val = 0 : i32, next_bd = 0 : i32,
        use_next_bd = 0 : i32, valid_bd = 1 : i32, burst_length = 0 : i32
      }
    }
  }
}
