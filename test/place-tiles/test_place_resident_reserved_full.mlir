//===- test_place_resident_reserved_full.mlir ------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// @other's buffers fill the memtile up to the bytes @fill keeps resident for
// @r: "tail", which without the residency would take those bytes, has no room.

// RUN: not aie-opt --aie-place-tiles --aie-assign-buffer-addresses %s 2>&1 | FileCheck %s

// CHECK: error: 'aie.buffer' op could not be placed: buffer "tail" needs 64 bytes and this tile has no room left for it
module @memtile_full {
  memref.global "private" @r : memref<1024xi32>
  aie.device(npu2) @fill {
    %m = aie.tile(0, 1)
    %buf = aie.buffer(%m) {sym_name = "filled", resident = @r} : memref<1024xi32>
  }
  aie.device(npu2) @other {
    %m = aie.tile(0, 1)
    %big = aie.buffer(%m) {sym_name = "big"} : memref<130048xi32>
    %tail = aie.buffer(%m) {sym_name = "tail"} : memref<16xi32>
  }
}
