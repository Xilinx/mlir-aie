//===- shared_core_links.mlir ----------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// Four cores run one program over their own buffers. The cores whose link
// scripts differ only in their symbols' names and addresses are linked once;
// the others get that ELF reworked for their addresses and names, and it is
// the ELF lld links for them on its own.

// REQUIRES: peano

// RUN: rm -rf %t && mkdir -p %t
// RUN: cd %t && aiecc --verbose --tmpdir %t %s > %t/log 2>&1
// RUN: FileCheck %s --check-prefix=LOG < %t/log
// RUN: FileCheck %s --check-prefix=OWN < %t/log

// RUN: mkdir -p %t/own && cd %t/own && aiecc --no-share-core-objects --tmpdir %t/own %s
// RUN: cmp %t/elfs_main_core_0_2/elfs_main_core_0_2.elf %t/own/elfs_main_core_0_2/elfs_main_core_0_2.elf
// RUN: cmp %t/elfs_main_core_1_2/elfs_main_core_1_2.elf %t/own/elfs_main_core_1_2/elfs_main_core_1_2.elf
// RUN: cmp %t/elfs_main_core_2_2/elfs_main_core_2_2.elf %t/own/elfs_main_core_2_2/elfs_main_core_2_2.elf
// RUN: cmp %t/elfs_main_core_3_2/elfs_main_core_3_2.elf %t/own/elfs_main_core_3_2/elfs_main_core_3_2.elf
// RUN: cmp %t/probeElfs_main_core_0_2/probeElfs_main_core_0_2.elf %t/own/probeElfs_main_core_0_2/probeElfs_main_core_0_2.elf
// RUN: cmp %t/probeElfs_main_core_1_2/probeElfs_main_core_1_2.elf %t/own/probeElfs_main_core_1_2/probeElfs_main_core_1_2.elf
// RUN: cmp %t/probeElfs_main_core_2_2/probeElfs_main_core_2_2.elf %t/own/probeElfs_main_core_2_2/probeElfs_main_core_2_2.elf
// RUN: cmp %t/probeElfs_main_core_3_2/probeElfs_main_core_3_2.elf %t/own/probeElfs_main_core_3_2/probeElfs_main_core_3_2.elf

// Core 0_2 has no west neighbor, so its script differs from the others'. Of
// cores 1_2, 2_2 and 3_2, whichever links first is linked; the other two are
// reworked, in the probe link and in the real one.
// LOG-DAG: /elfs_main_core_{{[1-3]}}_2.elf reworked from {{.*}}/elfs_main_core_{{[1-3]}}_2.elf
// LOG-DAG: /elfs_main_core_{{[1-3]}}_2.elf reworked from {{.*}}/elfs_main_core_{{[1-3]}}_2.elf
// LOG-DAG: /probeElfs_main_core_{{[1-3]}}_2.elf reworked from {{.*}}/probeElfs_main_core_{{[1-3]}}_2.elf
// LOG-DAG: /probeElfs_main_core_{{[1-3]}}_2.elf reworked from {{.*}}/probeElfs_main_core_{{[1-3]}}_2.elf
// LOG-NOT: cannot be reworked
// OWN-NOT: core_0_2{{.*}} reworked from

module {
  aie.device(npu2) {
    %tile_0_0 = aie.tile(0, 0)
    %tile_0_2 = aie.tile(0, 2)
    %tile_1_0 = aie.tile(1, 0)
    %tile_1_2 = aie.tile(1, 2)
    %tile_2_0 = aie.tile(2, 0)
    %tile_2_2 = aie.tile(2, 2)
    %tile_3_0 = aie.tile(3, 0)
    %tile_3_2 = aie.tile(3, 2)

    aie.objectfifo @in0(%tile_0_0, {%tile_0_2}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out0(%tile_0_2, {%tile_0_0}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @in1(%tile_1_0, {%tile_1_2}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out1(%tile_1_2, {%tile_1_0}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @in2(%tile_2_0, {%tile_2_2}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out2(%tile_2_2, {%tile_2_0}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @in3(%tile_3_0, {%tile_3_2}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out3(%tile_3_2, {%tile_3_0}, 2 : i32) : !aie.objectfifo<memref<16xi32>>

    %core_0_2 = aie.core(%tile_0_2) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c16 = arith.constant 16 : index
      %elem_in = aie.objectfifo.acquire @in0(Consume, 1) : memref<16xi32>
      %elem_out = aie.objectfifo.acquire @out0(Produce, 1) : memref<16xi32>
      scf.for %i = %c0 to %c16 step %c1 {
        %val = memref.load %elem_in[%i] : memref<16xi32>
        memref.store %val, %elem_out[%i] : memref<16xi32>
      }
      aie.objectfifo.release @in0(Consume, 1)
      aie.objectfifo.release @out0(Produce, 1)
      aie.end
    }
    %core_1_2 = aie.core(%tile_1_2) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c16 = arith.constant 16 : index
      %elem_in = aie.objectfifo.acquire @in1(Consume, 1) : memref<16xi32>
      %elem_out = aie.objectfifo.acquire @out1(Produce, 1) : memref<16xi32>
      scf.for %i = %c0 to %c16 step %c1 {
        %val = memref.load %elem_in[%i] : memref<16xi32>
        memref.store %val, %elem_out[%i] : memref<16xi32>
      }
      aie.objectfifo.release @in1(Consume, 1)
      aie.objectfifo.release @out1(Produce, 1)
      aie.end
    }
    %core_2_2 = aie.core(%tile_2_2) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c16 = arith.constant 16 : index
      %elem_in = aie.objectfifo.acquire @in2(Consume, 1) : memref<16xi32>
      %elem_out = aie.objectfifo.acquire @out2(Produce, 1) : memref<16xi32>
      scf.for %i = %c0 to %c16 step %c1 {
        %val = memref.load %elem_in[%i] : memref<16xi32>
        memref.store %val, %elem_out[%i] : memref<16xi32>
      }
      aie.objectfifo.release @in2(Consume, 1)
      aie.objectfifo.release @out2(Produce, 1)
      aie.end
    }
    %core_3_2 = aie.core(%tile_3_2) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c16 = arith.constant 16 : index
      %elem_in = aie.objectfifo.acquire @in3(Consume, 1) : memref<16xi32>
      %elem_out = aie.objectfifo.acquire @out3(Produce, 1) : memref<16xi32>
      scf.for %i = %c0 to %c16 step %c1 {
        %val = memref.load %elem_in[%i] : memref<16xi32>
        memref.store %val, %elem_out[%i] : memref<16xi32>
      }
      aie.objectfifo.release @in3(Consume, 1)
      aie.objectfifo.release @out3(Produce, 1)
      aie.end
    }
  }
}
