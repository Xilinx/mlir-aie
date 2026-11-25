//===- test_place_resident_earlier_device.mlir -----------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --aie-place-tiles --aie-objectFifo-stateful-transform="skip-verify=true" --aie-assign-buffer-addresses %s | FileCheck %s

// @a keeps 500000 bytes resident on each of the mem tiles at (0, 1) and (1, 1).
// @b, placed after it, holds no buffer of its own for either global, yet must
// leave those bytes: the sequential placer counts them on their tiles, so @b's
// forward goes to (2, 1), the nearest mem tile with room for its 64 KiB pool,
// and its buffers allocate there.
// CHECK-LABEL: aie.device(npu2) @b
// CHECK-DAG: aie.buffer(%mem_tile_2_1) {{{.*}}sym_name = "in__cons__buf0"}
// CHECK-DAG: aie.buffer(%mem_tile_2_1) {{{.*}}sym_name = "in__cons__buf1"}
module {
  memref.global "private" @r0 : memref<500000xi8>
  memref.global "private" @r1 : memref<500000xi8>
  aie.device(npu2) @a {
    %m0 = aie.tile(0, 1)
    %m1 = aie.tile(1, 1)
    %k0 = aie.buffer(%m0) {sym_name = "k0", resident = @r0} : memref<500000xi8>
    %k1 = aie.buffer(%m1) {sym_name = "k1", resident = @r1} : memref<500000xi8>
  }
  aie.device(npu2) @b {
    %shim = aie.tile(0, 0)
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
  aie.device(npu2) @main {
    aie.runtime_sequence @run() {
      aiex.npu.load_pdi {device_ref = @a}
      aiex.npu.load_pdi {device_ref = @b}
    }
  }
}
