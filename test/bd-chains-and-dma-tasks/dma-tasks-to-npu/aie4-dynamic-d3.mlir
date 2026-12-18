//===- aie4-dynamic-d3.mlir ------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --split-input-file --aie-normalize-dma-bd-dims --aie-decompose-large-dma-bd \
// RUN:   --aie-substitute-shim-dma-allocations --aie-dma-tasks-to-npu --canonicalize %s \
// RUN:   | FileCheck %s

// A runtime-valued task BD with a d3 on an AIE4 shim. Its nine words are those
// of the static BD: D2_Wrap (word 3 bits 11:0) is 2 and D3_Stepsize (word 8
// bits 31:10) is 30. Each runtime operand gets a host-side check that it fits
// its field.

// CHECK-LABEL: @size
// CHECK: cf.assert %{{.*}}, "a runtime DMA d1 size must be in [1:4095]"
// CHECK: cf.assert %{{.*}}, "a runtime DMA length must equal the d0*d1*d2*d3 extent of its dimensions"
// CHECK: aiex.npu.blockwrite_values(%c98304_i32 : i32) values %c0_i32, %c0_i32, %{{.*}}, %{{.*}}, %c2097152_i32, %{{.*}}, %c12_i32, %c0_i32, %c30720_i32 : i32
module {
 aie.device(npu3) {
  %tile = aie.tile(0, 0)
  aie.shim_dma_allocation @input (%tile, MM2S, 0)
  aie.runtime_sequence @size(%in: memref<128xi32>, %n: i64) {
   %t = aiex.dma_configure_task_for @input {
    aie.dma_bd(%in : memref<128xi32> offset = 0 len = 48 sizes = [1, 2, 2, %n, 4] strides = [0, 30, 12, 4, 1]) {bd_id = 0 : i32}
    aie.end
   }
   aiex.dma_start_task(%t)
  }
 }
}

// -----

// CHECK-LABEL: @d3_stride
// CHECK: cf.assert %{{.*}}, "a runtime DMA d3 stride must be in [1:4194303] when its size > 1"
// CHECK: %[[D3:.*]] = arith.shli %{{.*}}, %c10_i32 : i32
// CHECK: aiex.npu.blockwrite_values(%c98304_i32 : i32) values %c0_i32, %c0_i32, %c48_i32, %c50343938_i32, %c2097152_i32, %c4_i32, %c12_i32, %c0_i32, %[[D3]] : i32
module {
 aie.device(npu3) {
  %tile = aie.tile(0, 0)
  aie.shim_dma_allocation @input (%tile, MM2S, 0)
  aie.runtime_sequence @d3_stride(%in: memref<128xi32>, %n: i64) {
   %t = aiex.dma_configure_task_for @input {
    aie.dma_bd(%in : memref<128xi32> offset = 0 len = 48 sizes = [1, 2, 2, 3, 4] strides = [0, %n, 12, 4, 1]) {bd_id = 0 : i32}
    aie.end
   }
   aiex.dma_start_task(%t)
  }
 }
}

// -----

// A runtime d3 size of 1 leaves D2_Wrap 0, as the static path drops such a d3.
// CHECK-LABEL: @d3_size
// CHECK: cf.assert %{{.*}}, "a runtime DMA d3 size must be in [1:4294967295]"
// CHECK: %[[WRAP:.*]] = arith.select %{{.*}}, %c2_i64, %c0_i64 : i64
// CHECK: %[[WRAP32:.*]] = arith.trunci %[[WRAP]] : i64 to i32
// CHECK: %[[MASKED:.*]] = arith.andi %[[WRAP32]], %c4095_i32 : i32
// CHECK: %[[W3:.*]] = arith.ori %[[MASKED]], %c50343936_i32 : i32
// CHECK: aiex.npu.blockwrite_values(%c98304_i32 : i32) values %c0_i32, %c0_i32, %{{.*}}, %[[W3]],
module {
 aie.device(npu3) {
  %tile = aie.tile(0, 0)
  aie.shim_dma_allocation @input (%tile, MM2S, 0)
  aie.runtime_sequence @d3_size(%in: memref<128xi32>, %n: i64) {
   %t = aiex.dma_configure_task_for @input {
    aie.dma_bd(%in : memref<128xi32> offset = 0 len = 48 sizes = [1, %n, 2, 3, 4] strides = [0, 30, 12, 4, 1]) {bd_id = 0 : i32}
    aie.end
   }
   aiex.dma_start_task(%t)
  }
 }
}

// -----

// CHECK-LABEL: @length
// CHECK: cf.assert %{{.*}}, "a runtime DMA length must be in [1:4294967295] elements"
// CHECK: cf.assert %{{.*}}, "a runtime DMA length must equal the d0*d1*d2*d3 extent of its dimensions"
// CHECK: aiex.npu.blockwrite_values(%c98304_i32 : i32) values %c0_i32, %c0_i32, %c48_i32, %c50343938_i32, %c2097152_i32, %c4_i32, %c12_i32, %c0_i32, %c30720_i32 : i32
module {
 aie.device(npu3) {
  %tile = aie.tile(0, 0)
  aie.shim_dma_allocation @input (%tile, MM2S, 0)
  aie.runtime_sequence @length(%in: memref<128xi32>, %n: i32) {
   %t = aiex.dma_configure_task_for @input {
    aie.dma_bd(%in : memref<128xi32> offset = 0 len = %n sizes = [1, 2, 2, 3, 4] strides = [0, 30, 12, 4, 1]) {bd_id = 0 : i32}
    aie.end
   }
   aiex.dma_start_task(%t)
  }
 }
}

// -----

// CHECK-LABEL: @bd_id
// CHECK: aiex.npu.blockwrite_values(%{{.*}} : i32) values %c0_i32, %c0_i32, %c48_i32, %c50343938_i32, %c2097152_i32, %c4_i32, %c12_i32, %c0_i32, %c30720_i32 : i32
module {
 aie.device(npu3) {
  %tile = aie.tile(0, 0)
  aie.shim_dma_allocation @input (%tile, MM2S, 0)
  aie.runtime_sequence @bd_id(%in: memref<128xi32>, %id: i32) {
   %t = aiex.dma_configure_task_for @input {
    aie.dma_bd(%in : memref<128xi32> offset = 0 len = 48 sizes = [1, 2, 2, 3, 4] strides = [0, 30, 12, 4, 1]) bd_id_val %id : i32
    aie.end
   }
   aiex.dma_start_task(%t)
  }
 }
}

// -----

// With the iteration attribute, four entries are [d3, d2, d1, d0] and give the
// same BD as the five-entry form.
// CHECK-LABEL: @five_entry
// CHECK: aiex.npu.blockwrite_values({{.*}}) values [[WORDS:.*%c50339843_i32, %c671088640_i32, %c2560_i32, %c3686400_i32, %c0_i32, %c5242880_i32]] : i32
module {
  aie.device(npu3) {
    %t = aie.tile(0, 0)
    aie.runtime_sequence @five_entry(%out: memref<11059200xi32>, %off: i32) {
      %0 = aiex.dma_configure_task(%t, S2MM, 0) {
        aie.dma_bd(%out : memref<11059200xi32> offset = %off len = 30720 sizes = [1, 4, 3, 2, 1280] strides = [0, 5120, 3686400, 2560, 1]) {bd_id = 0 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%0)
      aiex.dma_await_task(%0)
    }
  }
}

// -----

// CHECK-LABEL: @four_entry_iteration_attr
// CHECK: aiex.npu.blockwrite_values({{.*}}) values [[WORDS]] : i32
module {
  aie.device(npu3) {
    %t = aie.tile(0, 0)
    aie.runtime_sequence @four_entry_iteration_attr(%out: memref<11059200xi32>, %off: i32) {
      %0 = aiex.dma_configure_task(%t, S2MM, 0) {
        aie.dma_bd(%out : memref<11059200xi32> offset = %off len = 30720 sizes = [4, 3, 2, 1280] strides = [5120, 3686400, 2560, 1]) {bd_id = 0 : i32, iteration = #aie.bd_iteration<size = 1, stride = 0, current = 0>}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%0)
      aiex.dma_await_task(%0)
    }
  }
}

// -----

// The same on an AIE4 mem tile: D2_Wrap is word 10 bits 25:14 and D3_Stepsize
// word 5.
// CHECK-LABEL: @mem_tile
// CHECK: cf.assert %{{.*}}, "a runtime DMA d3 stride must be in [1:8388607] when its size > 1"
// CHECK: aiex.npu.blockwrite_values(%{{.*}} : i32) values %c0_i32, %c48_i32, %c0_i32, %c4_i32, %c12_i32, %{{.*}}, %c0_i32, %c0_i32, %c0_i32, %c1572992_i32, %c32768_i32 : i32
module {
  aie.device(npu3) {
    %mem = aie.tile(0, 1)
    %buf = aie.buffer(%mem) {address = 4096 : i32} : memref<4096xi32>
    aie.runtime_sequence @mem_tile(%n: i64) {
      %t = aiex.dma_configure_task(%mem, MM2S, 1) {
        aie.dma_bd(%buf : memref<4096xi32> offset = 0 len = 48 sizes = [1, 2, 2, 3, 4] strides = [0, %n, 12, 4, 1]) {bd_id = 0 : i32}
        aie.end
      }
      aiex.dma_start_task(%t)
    }
  }
}
