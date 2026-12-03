//===- test_place_resident_placeholder_room.mlir ---------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --aie-place-tiles --aie-objectFifo-stateful-transform="skip-verify=true" --aie-assign-buffer-addresses %s | FileCheck %s
// RUN: aie-opt --aie-place-tiles='placer=sa_placer sa-seed=1' --aie-objectFifo-stateful-transform="skip-verify=true" --aie-assign-buffer-addresses %s | FileCheck %s
// RUN: sed 's/aie.device(npu2)/aie.device(npu2_1col)/' %s | not aie-opt --aie-place-tiles --aie-objectFifo-stateful-transform="skip-verify=true" --aie-assign-buffer-addresses 2>&1 | FileCheck %s --check-prefix=FULL

// A configuration holds a placeholder pinned to the mem tile at (0, 1), keeping
// 500000 bytes resident for another configuration's data. A forward's pool of
// two 32 KiB objects does not fit beside it there: placed with it (the
// sequential placer) the pool spills to a neighbour, or placed elsewhere (the
// SA placer, which counts the placeholder's bytes); on one column, with no
// neighbour to spill to, it is refused rather than overlapping the bytes.
// CHECK:     %[[M:mem_tile_[1-9]_1]] = aie.tile({{[1-9]}}, 1)
// CHECK-DAG: aie.buffer(%[[M]]) {{{.*}}sym_name = "in__cons__buf0"}
// CHECK-DAG: aie.buffer(%[[M]]) {{{.*}}sym_name = "in__cons__buf1"}
// CHECK-DAG: aie.buffer(%mem_tile_0_1) {{{.*}}resident = @r, sym_name = "kept"}
// FULL: could not place buffers in accessible memory with available capacity
module {
  memref.global "private" @r : memref<500000xi8>
  aie.device(npu2) {
    %shim = aie.tile(0, 0)
    %held = aie.logical_tile<MemTile>(0, 1)
    %kept = aie.buffer(%held) {sym_name = "kept", resident = @r} : memref<500000xi8>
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
