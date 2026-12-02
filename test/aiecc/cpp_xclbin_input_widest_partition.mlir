//===- cpp_xclbin_input_widest_partition.mlir -------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// An xclbin extended with --xclbin-input runs every PDI it holds in its one
// partition, so the partition takes the widest design's columns: a 2-column
// design's xclbin extended with a 4-column one is 4 wide, as the 4-column
// design alone is, and extending the 4-wide one with the 2-column design keeps
// it 4 wide. A wider design in a narrower partition would reach columns outside
// its context.

// REQUIRES: peano

// RUN: aiecc --device-name=narrow --get-xclbin --tmpdir=%t.prj --xclbin-name=%t.narrow.xclbin --xclbin-kernel-name=NARROW --xclbin-kernel-id=0x901 --xclbin-instance-name=NARROWINST %s
// RUN: aiecc --device-name=wide --get-xclbin --tmpdir=%t.prj --xclbin-input=%t.narrow.xclbin --xclbin-name=%t.wide.xclbin --xclbin-kernel-name=WIDE --xclbin-kernel-id=0x902 --xclbin-instance-name=WIDEINST %s
// RUN: FileCheck %s --check-prefix=NARROW --input-file=%t.prj/partition_narrow.json
// RUN: xclbinutil --dump-section AIE_PARTITION:JSON:%t.wide.json --force --quiet --input %t.wide.xclbin
// RUN: FileCheck %s --check-prefix=XCLBIN --input-file=%t.wide.json
// RUN: FileCheck %s --check-prefix=WIDE --input-file=%t.prj/merged_partition_wide.json
// RUN: aiecc --device-name=wide --get-xclbin --tmpdir=%t.rev.prj --xclbin-name=%t.wide_alone.xclbin --xclbin-kernel-name=WIDE --xclbin-kernel-id=0x902 --xclbin-instance-name=WIDEINST %s
// RUN: aiecc --device-name=narrow --get-xclbin --tmpdir=%t.rev.prj --xclbin-input=%t.wide_alone.xclbin --xclbin-name=%t.then_narrow.xclbin --xclbin-kernel-name=NARROW --xclbin-kernel-id=0x901 --xclbin-instance-name=NARROWINST %s
// RUN: FileCheck %s --check-prefix=XCLBIN --input-file=%t.rev.prj/merged_partition_narrow.json

// NARROW:      "column_width": 2
// XCLBIN:      "column_width": "4"
// WIDE:        "column_width": 4
// WIDE-NEXT:   "start_columns": [
// WIDE-NEXT:     0
// WIDE-NEXT:   ]

module {
  aie.device(npu1_2col) @narrow {
    %tile_0_0 = aie.tile(0, 0)
    %tile_0_2 = aie.tile(0, 2)
    aie.objectfifo @of(%tile_0_0, {%tile_0_2}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    %core = aie.core(%tile_0_2) {
      %object = aie.objectfifo.acquire @of (Consume, 1) : memref<16xi32>
      aie.objectfifo.release @of (Consume, 1)
      aie.end
    }
    aie.runtime_sequence(%arg0 : memref<16xi32>) {
      %c0 = arith.constant 0 : i64
      %c1 = arith.constant 1 : i64
      %c16 = arith.constant 16 : i64
      aiex.npu.dma_memcpy_nd(%arg0[%c0,%c0,%c0,%c0][%c1,%c1,%c1,%c16][%c0,%c0,%c0,%c1]) {metadata = @of, id = 0 : i64} : memref<16xi32>
    }
  }
  aie.device(npu1) @wide {
    %tile_3_0 = aie.tile(3, 0)
    %tile_3_2 = aie.tile(3, 2)
    aie.objectfifo @of(%tile_3_0, {%tile_3_2}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    %core = aie.core(%tile_3_2) {
      %object = aie.objectfifo.acquire @of (Consume, 1) : memref<16xi32>
      aie.objectfifo.release @of (Consume, 1)
      aie.end
    }
    aie.runtime_sequence(%arg0 : memref<16xi32>) {
      %c0 = arith.constant 0 : i64
      %c1 = arith.constant 1 : i64
      %c16 = arith.constant 16 : i64
      aiex.npu.dma_memcpy_nd(%arg0[%c0,%c0,%c0,%c0][%c1,%c1,%c1,%c16][%c0,%c0,%c0,%c1]) {metadata = @of, id = 0 : i64} : memref<16xi32>
    }
  }
}
