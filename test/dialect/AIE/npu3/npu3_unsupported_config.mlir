//===- npu3_unsupported_config.mlir ----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// The aie-codegen configuration of an AIE4 array covers locks, buffer initial
// values, stream switches, and DMA buffer descriptors and channels. What it
// does not cover yet is refused rather than dropped.

// RUN: aie-opt --split-input-file --verify-diagnostics --convert-aie-to-transaction %s

aie.device(npu3) {
  %core = aie.tile(0, 2)
  // expected-error@+1 {{'aie.core' op cannot be configured through aie-codegen on the AIE4 architecture yet: loading and enabling AIE4 cores is not supported}}
  aie.core(%core) {
    aie.end
  }
}

// -----

// aie-codegen writes a buffer initial value at the buffer's offset from the
// tile base, but an AIE4 memtile's data memory starts 1 MiB into its window.
aie.device(npu3) {
  %mem = aie.tile(0, 1)
  %core = aie.tile(0, 2)
  // expected-error@+1 {{initial values of buffers on tile (0, 1) cannot be written through aie-codegen on the AIE4 architecture yet: aie-codegen does not offset them by the tile's data memory base}}
  %mt = aie.buffer(%mem) {address = 4096 : i32} : memref<4xi32> = dense<[1, 2, 3, 4]>
  %ct = aie.buffer(%core) {address = 4096 : i32} : memref<4xi32> = dense<[5, 6, 7, 8]>
}
