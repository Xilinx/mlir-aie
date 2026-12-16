//===- bad_bd_blocks.mlir --------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt %s --convert-aie-to-transaction -split-input-file -verify-diagnostics

module {
  aie.device(npu1_1col) {
    %t = aie.tile(0, 2)
    %buf = aie.buffer(%t) {address = 1024 : i32, sym_name = "buf"} : memref<256xi32>
    %m = aie.mem(%t) {
      %d = aie.dma_start(S2MM, 0, ^bd0, ^end)
    ^bd0:
      // expected-error@+1 {{'aie.dma_bd' op has no bd_id; run --aie-assign-bd-ids first}}
      aie.dma_bd(%buf : memref<256xi32> offset = 0 len = 256)
      aie.next_bd ^end
    ^end:
      aie.end
    }
  }
}

// -----

module {
  aie.device(npu1_1col) {
    %t = aie.tile(0, 2)
    %buf = aie.buffer(%t) {address = 1024 : i32, sym_name = "buf"} : memref<256xi32>
    %m = aie.mem(%t) {
      %d = aie.dma_start(S2MM, 0, ^bd0, ^end)
    ^bd0:
      aie.dma_bd_packet(1, 2)
      // expected-error@+1 {{'aie.dma_bd_packet' op is a second aie.dma_bd_packet in this buffer descriptor block}}
      aie.dma_bd_packet(1, 3)
      aie.dma_bd(%buf : memref<256xi32> offset = 0 len = 256) {bd_id = 0 : i32}
      aie.next_bd ^end
    ^end:
      aie.end
    }
  }
}
