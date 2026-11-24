//===- test_place_resident_spill.mlir --------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --aie-place-tiles %s | FileCheck %s
// RUN: aie-opt --aie-place-tiles --aie-objectFifo-stateful-transform="skip-verify=true" --aie-assign-buffer-addresses %s | FileCheck %s --check-prefix=ALLOC

// @holder keeps @r resident on the mem tile at (0, 1). @spiller has no tile
// op there, but its mem tile at (1, 1) may spill to it, so the placer gives
// it that tile op and a reservation for @r's bytes: @large's second buffer,
// which spills there (@block fills (2, 1)), lands above them.
// CHECK-LABEL: aie.device(npu2) @spiller
// CHECK: %[[MEM:.*]] = aie.tile(0, 1)
// CHECK-NEXT: aie.buffer(%[[MEM]]) {address = 0 : i32, resident = @r, sym_name = "r_resident0"} : memref<16384xi32>
// ALLOC-LABEL: aie.device(npu2) @spiller
// ALLOC-DAG: aie.buffer(%{{.*}}) {address = 0 : i32, mem_bank = 0 : i32, resident = @r, sym_name = "r_resident0"}
// ALLOC-DAG: aie.buffer(%mem_tile_0_1) {address = 65536 : i32, {{.*}}sym_name = "large__cons__buf1"}
module {
  memref.global "private" @r : memref<16384xi32>
  aie.device(npu2) @holder {
    %m = aie.tile(0, 1)
    %held = aie.buffer(%m) {sym_name = "held", address = 0 : i32, resident = @r} : memref<16384xi32>
  }
  aie.device(npu2) @spiller {
    %shim1 = aie.tile(1, 0)
    %shim2 = aie.tile(2, 0)
    %mem1 = aie.tile(1, 1)
    %mem2 = aie.tile(2, 1)
    aie.objectfifo @block(%shim2, {%mem2}, 1 : i32) : !aie.objectfifo<memref<524000xi8>>
    aie.objectfifo @large(%shim1, {%mem1}, 2 : i32) : !aie.objectfifo<memref<400000xi8>>
  }
}
