//===- offset_parameter_local_tile.mlir ------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --split-input-file --verify-diagnostics \
// RUN:   --pass-pipeline='builtin.module(aie-lower-scratchpad-parameters,aie.device(aie-assign-runtime-sequence-bd-ids,aie-dma-tasks-to-npu))' %s \
// RUN:   | FileCheck %s

// npu.update_from_scratchpad adds StateTable * func_arg into a BD register
// and clears that register's bits [1:0].

// A mem tile BD's address counts words from bit 0 of word 1, so an i32
// offset adds 1 per element there, the buffer starts on a 16-byte boundary,
// and the offset moves in steps of 4 elements.
// CHECK-LABEL: aiex.scratchpad_parameter @off
// CHECK-SAME: offset_multiple = 4 : i32
// CHECK-LABEL: aie.device(npu2) @mem
// CHECK: aiex.npu.update_from_scratchpad<mul> {address = 1703940 : ui32, func_arg = 1 : ui32
// CHECK-NOT: aiex.npu.maskwrite32
// CHECK: aiex.npu.push_queue
// expected-remark@+1 {{takes offsets in multiples of 4 elements}}
aiex.scratchpad_parameter @off : i32
aie.device(npu2) @mem {
  %t = aie.tile(0, 1)
  %buf = aie.buffer(%t) {address = 1024 : i32, sym_name = "b"} : memref<128xi32>
  aie.runtime_sequence(%a : memref<16xi32>) {
    %ta = aiex.dma_configure_task(%t, MM2S, 0) {
      aie.dma_bd(%buf : memref<128xi32> offset = 0 len = 13) {offset_parameter = @off, bd_id = 0 : i32}
      aie.end
    } {issue_token = true}
    aiex.dma_start_task(%ta)
    aiex.dma_await_task(%ta)
  }
}

// -----

// Off a 16-byte boundary, the cleared bits would move the buffer.
// expected-remark@+1 {{takes offsets in multiples of 4 elements}}
aiex.scratchpad_parameter @off : i32
aie.device(npu2) @mem_unaligned {
  %t = aie.tile(0, 1)
  %buf = aie.buffer(%t) {address = 1028 : i32, sym_name = "b"} : memref<128xi32>
  aie.runtime_sequence(%a : memref<16xi32>) {
    %ta = aiex.dma_configure_task(%t, MM2S, 0) {
      // expected-error@+1 {{a runtime offset needs the buffer at a multiple of 16 bytes}}
      aie.dma_bd(%buf : memref<128xi32> offset = 0 len = 13) {offset_parameter = @off, bd_id = 0 : i32}
      aie.end
    } {issue_token = true}
    aiex.dma_start_task(%ta)
    aiex.dma_await_task(%ta)
  }
}

// -----

// An SSA offset leaves the address unknown at compile time, aligned buffer or
// not.
// expected-remark@+1 {{takes offsets in multiples of 4 elements}}
aiex.scratchpad_parameter @off : i32
aie.device(npu2) @mem_ssa_offset {
  %t = aie.tile(0, 1)
  %buf = aie.buffer(%t) {address = 1024 : i32, sym_name = "b"} : memref<128xi32>
  aie.runtime_sequence(%a : memref<16xi32>, %o : i32) {
    %ta = aiex.dma_configure_task(%t, MM2S, 0) {
      // expected-error@+1 {{an offset_parameter on this tile needs the rest of the buffer descriptor's address known at compile time, to check it starts on a multiple of 16 bytes; this one has a runtime offset}}
      aie.dma_bd(%buf : memref<128xi32> offset = %o len = 12) {offset_parameter = @off, bd_id = 0 : i32}
      aie.end
    } {issue_token = true}
    aiex.dma_start_task(%ta)
    aiex.dma_await_task(%ta)
  }
}

// -----

// A quarter word cannot be added to a word address.
// expected-remark@+1 {{takes offsets in multiples of 8 elements}}
aiex.scratchpad_parameter @off : i32
aie.device(npu2) @mem_i16 {
  %t = aie.tile(0, 1)
  %buf = aie.buffer(%t) {address = 1024 : i32, sym_name = "b"} : memref<256xi16>
  aie.runtime_sequence(%a : memref<16xi32>) {
    %ta = aiex.dma_configure_task(%t, MM2S, 0) {
      // expected-error@+1 {{a runtime offset into 2-byte elements cannot be added to this tile's buffer descriptor address, which counts 4-byte units from bit 0}}
      aie.dma_bd(%buf : memref<256xi16> offset = 0 len = 64) {offset_parameter = @off, bd_id = 0 : i32}
      aie.end
    } {issue_token = true}
    aiex.dma_start_task(%ta)
    aiex.dma_await_task(%ta)
  }
}

// -----

// With offset_unit = 4, an i8 offset counts whole words: func_arg 1, steps of
// 4 units (16 bytes), and a range in units: 8192 i8 less the 1024 moved, in
// 4-element units, is 1792.
// CHECK-LABEL: aiex.scratchpad_parameter @off
// CHECK-SAME: max_value = 1792 : i32, min_value = 0 : i32, offset_multiple = 4 : i32
// CHECK-LABEL: aie.device(npu2) @mem_i8_unit
// CHECK: aiex.npu.update_from_scratchpad<mul> {address = 1703940 : ui32, func_arg = 1 : ui32
// CHECK-NOT: aiex.npu.maskwrite32
// expected-remark@+1 {{takes offsets in multiples of 4 units of 4 elements}}
aiex.scratchpad_parameter @off : i32
aie.device(npu2) @mem_i8_unit {
  %t = aie.tile(0, 1)
  %buf = aie.buffer(%t) {address = 1024 : i32, sym_name = "b"} : memref<8192xi8>
  aie.runtime_sequence(%a : memref<16xi32>) {
    %ta = aiex.dma_configure_task(%t, MM2S, 0) {
      aie.dma_bd(%buf : memref<8192xi8> offset = 0 len = 1024) {offset_parameter = @off, offset_unit = 4 : i32, bd_id = 0 : i32}
      aie.end
    } {issue_token = true}
    aiex.dma_start_task(%ta)
    aiex.dma_await_task(%ta)
  }
}

// -----

// A unit of 2^29 + 1 i64 is 2^32 + 8 bytes, more than the update's
// multiplier holds.
aiex.scratchpad_parameter @off : i32
aie.device(npu2) @shim_huge_unit {
  %t = aie.tile(0, 0)
  aie.runtime_sequence(%a : memref<16xi64>) {
    %ta = aiex.dma_configure_task(%t, MM2S, 0) {
      // expected-error@+1 {{a runtime offset into 4294967304-byte elements cannot be added}}
      aie.dma_bd(%a : memref<16xi64> offset = 0 len = 4) {offset_parameter = @off, offset_unit = 536870913 : i32, bd_id = 0 : i32}
      aie.end
    } {issue_token = true}
    aiex.dma_start_task(%ta)
    aiex.dma_await_task(%ta)
  }
}

// -----

// A core tile BD's word address sits at bit 14 of word 0, above its length,
// so an i32 offset adds 1 << 14 per element and moves in whole elements; the
// update clears the length's low two bits (13 = 0b1101), which a maskwrite
// puts back.
// CHECK-LABEL: aie.device(npu2) @core_i32
// CHECK: aiex.npu.update_from_scratchpad<mul> {address = [[W0:[0-9]+]] : ui32, func_arg = 16384 : ui32
// CHECK-NEXT: %[[A:.+]] = arith.constant [[W0]] : i32
// CHECK-NEXT: %[[V:.+]] = arith.constant 1 : i32
// CHECK-NEXT: %[[M:.+]] = arith.constant 3 : i32
// CHECK-NEXT: aiex.npu.maskwrite32(%[[A]], %[[V]], %[[M]])
aiex.scratchpad_parameter @off : i32
aie.device(npu2) @core_i32 {
  %t = aie.tile(0, 2)
  %buf = aie.buffer(%t) {address = 1024 : i32, sym_name = "b"} : memref<128xi32>
  aie.runtime_sequence(%a : memref<16xi32>) {
    %ta = aiex.dma_configure_task(%t, MM2S, 0) {
      aie.dma_bd(%buf : memref<128xi32> offset = 0 len = 13) {offset_parameter = @off, bd_id = 0 : i32}
      aie.end
    } {issue_token = true}
    aiex.dma_start_task(%ta)
    aiex.dma_await_task(%ta)
  }
}

// -----

// i16 moves half a word per element: 1 << 13, in steps of 2 elements.
// CHECK-LABEL: aiex.scratchpad_parameter @off
// CHECK-SAME: offset_multiple = 2 : i32
// CHECK-LABEL: aie.device(npu2) @core_i16
// CHECK: aiex.npu.update_from_scratchpad<mul> {address = {{[0-9]+}} : ui32, func_arg = 8192 : ui32
// CHECK: aiex.npu.maskwrite32
// expected-remark@+1 {{takes offsets in multiples of 2 elements}}
aiex.scratchpad_parameter @off : i32
aie.device(npu2) @core_i16 {
  %t = aie.tile(0, 2)
  %buf = aie.buffer(%t) {address = 1024 : i32, sym_name = "b"} : memref<256xi16>
  aie.runtime_sequence(%a : memref<16xi32>) {
    %ta = aiex.dma_configure_task(%t, MM2S, 0) {
      aie.dma_bd(%buf : memref<256xi16> offset = 0 len = 26) {offset_parameter = @off, bd_id = 0 : i32}
      aie.end
    } {issue_token = true}
    aiex.dma_start_task(%ta)
    aiex.dma_await_task(%ta)
  }
}

// -----

// i64 moves two words per element.
// CHECK-LABEL: aie.device(npu2) @core_i64
// CHECK: aiex.npu.update_from_scratchpad<mul> {address = {{[0-9]+}} : ui32, func_arg = 32768 : ui32
aiex.scratchpad_parameter @off : i32
aie.device(npu2) @core_i64 {
  %t = aie.tile(0, 2)
  %buf = aie.buffer(%t) {address = 1024 : i32, sym_name = "b"} : memref<64xi64>
  aie.runtime_sequence(%a : memref<16xi32>) {
    %ta = aiex.dma_configure_task(%t, MM2S, 0) {
      aie.dma_bd(%buf : memref<64xi64> offset = 0 len = 8) {offset_parameter = @off, bd_id = 0 : i32}
      aie.end
    } {issue_token = true}
    aiex.dma_start_task(%ta)
    aiex.dma_await_task(%ta)
  }
}

// -----

// A runtime len sets the length at run time, so the maskwrite puts back the
// low two bits of the length word the BD was written with, not the buffer's.
// CHECK-LABEL: aie.device(npu2) @core_runtime_len
// CHECK: aiex.npu.blockwrite_values({{.*}}) values %[[WORD0:[^,]+]],
// CHECK: aiex.npu.update_from_scratchpad<mul> {address = [[W0:[0-9]+]] : ui32, func_arg = 16384 : ui32
// CHECK-NEXT: %[[A:.+]] = arith.constant [[W0]] : i32
// CHECK-NEXT: %[[M:.+]] = arith.constant 3 : i32
// CHECK-NEXT: %[[V:.+]] = arith.andi %[[WORD0]], %[[M]] : i32
// CHECK-NEXT: aiex.npu.maskwrite32(%[[A]], %[[V]], %[[M]])
aiex.scratchpad_parameter @off : i32
aie.device(npu2) @core_runtime_len {
  %t = aie.tile(0, 2)
  %buf = aie.buffer(%t) {address = 1024 : i32, sym_name = "b"} : memref<128xi32>
  aie.runtime_sequence(%a : memref<16xi32>, %len : i32) {
    %ta = aiex.dma_configure_task(%t, MM2S, 0) {
      aie.dma_bd(%buf : memref<128xi32> offset = 0 len = %len) {offset_parameter = @off, bd_id = 0 : i32}
      aie.end
    } {issue_token = true}
    aiex.dma_start_task(%ta)
    aiex.dma_await_task(%ta)
  }
}
