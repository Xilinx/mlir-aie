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

// -----

// A forward pinned at (0, 1), with room there for neither of its 32 KiB
// objects, spills them to (1, 1), and the placer charges them there: a
// second forward, near (2, 1) by its flows, then finds (2, 1) and its
// neighbours short of its 64 KiB and goes to (3, 1), whose neighbour
// (4, 1) takes its objects. Counted all at (0, 1), it went to (2, 1),
// where allocation could not place its buffers.
// CHECK-LABEL: module @overflow_charged_on_neighbour
// CHECK-DAG: aie.buffer(%mem_tile_1_1) {{{.*}}sym_name = "ain__cons__buf0"}
// CHECK-DAG: aie.buffer(%mem_tile_1_1) {{{.*}}sym_name = "ain__cons__buf1"}
// CHECK-DAG: aie.buffer(%mem_tile_4_1) {{{.*}}sym_name = "bin__cons__buf0"}
// CHECK-DAG: aie.buffer(%mem_tile_4_1) {{{.*}}sym_name = "bin__cons__buf1"}
module @overflow_charged_on_neighbour {
  aie.device(npu2) {
    %s0 = aie.tile(0, 0)
    %s2 = aie.tile(2, 0)
    %m0 = aie.tile(0, 1)
    %m1 = aie.tile(1, 1)
    %m2 = aie.tile(2, 1)
    %m3 = aie.tile(3, 1)
    %f0 = aie.buffer(%m0) {sym_name = "f0"} : memref<516096xi8>
    %f1 = aie.buffer(%m1) {sym_name = "f1"} : memref<425984xi8>
    %f2 = aie.buffer(%m2) {sym_name = "f2"} : memref<507904xi8>
    %f3 = aie.buffer(%m3) {sym_name = "f3"} : memref<520000xi8>
    %a = aie.logical_tile<MemTile>(0, 1)
    %b = aie.logical_tile<MemTile>(?, ?)
    %c0 = aie.tile(0, 2)
    %c2 = aie.tile(2, 2)
    aie.objectfifo @ain(%s0, {%a}, 2 : i32) : !aie.objectfifo<memref<32768xi8>>
    aie.objectfifo @aout(%a, {%c0}, 2 : i32) : !aie.objectfifo<memref<1024xi8>>
    aie.objectfifo.link [@ain] -> [@aout]([] [])
    aie.objectfifo @bin(%s2, {%b}, 2 : i32) : !aie.objectfifo<memref<32768xi8>>
    aie.objectfifo @bout(%b, {%c2}, 2 : i32) : !aie.objectfifo<memref<1024xi8>>
    aie.objectfifo.link [@bin] -> [@bout]([] [])
    aie.core(%c0) {
      %0 = aie.objectfifo.acquire @aout(Consume, 1) : memref<1024xi8>
      aie.objectfifo.release @aout(Consume, 1)
      aie.end
    }
    aie.core(%c2) {
      %0 = aie.objectfifo.acquire @bout(Consume, 1) : memref<1024xi8>
      aie.objectfifo.release @bout(Consume, 1)
      aie.end
    }
  }
}
