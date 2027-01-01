//===- objectfifo_bank.mlir ------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// The memory space of the consumers' type puts both objects in bank 2. The core
// that uses them is left without that memory space.

// RUN: aie-opt %s --aie-objectFifo-stateful-transform --aie-assign-buffer-addresses --aie-normalize-address-spaces | FileCheck %s

// CHECK-DAG: aie.buffer(%{{.*}}) {address = {{.*}}, mem_bank = 2 : i32, sym_name = "of__cons__buf0"} : memref<1024xi32>
// CHECK-DAG: aie.buffer(%{{.*}}) {address = {{.*}}, mem_bank = 2 : i32, sym_name = "of__cons__buf1"} : memref<1024xi32>
// CHECK: aie.core
// CHECK-NOT: memref<1024xi32, 7>
aie.device(npu2) {
  %tile_0_0 = aie.tile(0, 0)
  %tile_0_2 = aie.tile(0, 2)
  aie.objectfifo @of(%tile_0_0, {%tile_0_2}, 2 : i32)
      : !aie.objectfifo<memref<1024xi32>> -> !aie.objectfifo<memref<1024xi32, 7>>
  %core_0_2 = aie.core(%tile_0_2) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    %zero = arith.constant 0 : i32
    scf.for %i = %c0 to %c8 step %c1 {
      %object = aie.objectfifo.acquire @of(Consume, 1) : memref<1024xi32, 7>
      memref.store %zero, %object[%i] : memref<1024xi32, 7>
      aie.objectfifo.release @of(Consume, 1)
    }
    aie.end
  }
}
