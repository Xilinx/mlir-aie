//===- test_place_memtile_room.mlir ----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --aie-place-tiles --aie-objectFifo-stateful-transform="skip-verify=true" --aie-assign-buffer-addresses %s | FileCheck %s

// The edge mem tile at (0, 1) holds a 500000-byte placeholder, and its one
// neighbour at (1, 1) is full. A forward's 64 KiB pool fits neither, nor
// spills from one to the other, so the placer puts its mem tile where the
// pool fits: (2, 1), the nearest mem tile with room. Placed at (0, 1), the
// nearest by flows, allocation could not place its buffers.
// CHECK:     %[[M:.*]] = aie.tile(2, 1)
// CHECK-DAG: aie.buffer(%[[M]]) {{{.*}}sym_name = "in__cons__buf0"}
// CHECK-DAG: aie.buffer(%[[M]]) {{{.*}}sym_name = "in__cons__buf1"}
module {
  memref.global "private" @r : memref<500000xi8>
  aie.device(npu2) {
    %shim = aie.tile(0, 0)
    %held = aie.tile(0, 1)
    %kept = aie.buffer(%held) {sym_name = "kept", resident = @r} : memref<500000xi8>
    %full = aie.tile(1, 1)
    %filler = aie.buffer(%full) {sym_name = "filler"} : memref<520000xi8>
    %m = aie.logical_tile<MemTile>(?, ?)
    %c = aie.tile(0, 2)
    aie.objectfifo @in(%shim, {%m}, 2 : i32) : !aie.objectfifo<memref<32768xi8>>
    aie.objectfifo @out(%m, {%c}, 2 : i32) : !aie.objectfifo<memref<1024xi8>>
    aie.objectfifo.link [@in] -> [@out]([] [])
    aie.core(%c) {
      %0 = aie.objectfifo.acquire @out(Consume, 1) : memref<1024xi8>
      aie.objectfifo.release @out(Consume, 1)
      aie.end
    }
  }
}
