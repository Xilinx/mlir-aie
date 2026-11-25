//===- test_place_memtile_room.mlir ----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --split-input-file --aie-place-tiles --aie-objectFifo-stateful-transform="skip-verify=true" --aie-assign-buffer-addresses %s | FileCheck %s

// The edge mem tile at (0, 1) holds a 500000-byte placeholder, and its one
// neighbour at (1, 1) is full. A forward's 64 KiB pool fits neither, nor
// spills from one to the other, so the placer puts its mem tile where the
// pool fits: (2, 1), the nearest mem tile with room. Placed at (0, 1), the
// nearest by flows, allocation could not place its buffers.
// CHECK-LABEL: module @placeholder_and_full_neighbour
// CHECK:     %[[M:.*]] = aie.tile(2, 1)
// CHECK-DAG: aie.buffer(%[[M]]) {{{.*}}sym_name = "in__cons__buf0"}
// CHECK-DAG: aie.buffer(%[[M]]) {{{.*}}sym_name = "in__cons__buf1"}
module @placeholder_and_full_neighbour {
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

// -----

// A resident fifo's producer pool is the buffer resident for its global, so
// its bytes count once: the 250000 bytes at (0, 1) leave the forward's 64 KiB
// room there, beside its shim and core.
// CHECK-LABEL: module @resident_fifo_counts_its_buffer_once
// CHECK-DAG: aie.buffer(%mem_tile_0_1) {{{.*}}sym_name = "in__cons__buf0"}
// CHECK-DAG: aie.buffer(%mem_tile_0_1) {{{.*}}sym_name = "in__cons__buf1"}
module @resident_fifo_counts_its_buffer_once {
  memref.global "private" @r : memref<250000xi8>
  aie.device(npu2) {
    %shim = aie.tile(0, 0)
    %mem = aie.tile(0, 1)
    %full = aie.tile(1, 1)
    %filler = aie.buffer(%full) {sym_name = "filler"} : memref<520000xi8>
    %held = aie.buffer(%mem) {sym_name = "weights", resident = @r} : memref<250000xi8>
    %core = aie.tile(0, 2)
    %m = aie.logical_tile<MemTile>(?, ?)
    aie.objectfifo @wts(%mem, {%core}, 1 : i32) {resident = @r} : !aie.objectfifo<memref<250000xi8>> -> !aie.objectfifo<memref<1000xi8>>
    aie.objectfifo @in(%shim, {%m}, 2 : i32) : !aie.objectfifo<memref<32768xi8>>
    aie.objectfifo @out(%m, {%core}, 2 : i32) : !aie.objectfifo<memref<1024xi8>>
    aie.objectfifo.link [@in] -> [@out]([] [])
    aie.core(%core) {
      %w = aie.objectfifo.acquire @wts(Consume, 1) : memref<1000xi8>
      %o = aie.objectfifo.acquire @out(Consume, 1) : memref<1024xi8>
      aie.objectfifo.release @out(Consume, 1)
      aie.objectfifo.release @wts(Consume, 1)
      aie.end
    }
  }
}
