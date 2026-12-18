//===- lut_runtime_lib_banks.mlir ---------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The runtime library's own exp tables land in separate banks.
//
// getExpBf16 builds two aie::lut<4> pairs out of exp_ilut_ab/_cd and
// exp_flut_ab/_cd. Before those definitions carried a bank request the linker
// packed each pair adjacently, into one bank, and the gather read the wrong
// port with nothing to report it. This is the case issue #3737 describes.
//
// Both explicit and default data reservations must leave room for the tables.

// REQUIRES: peano
// RUN: rm -rf %t.d && mkdir -p %t.d
// RUN: clang++ --target=aie2p-none-unknown-elf -std=c++20 -O2 -DNDEBUG -D__AIE_API_AIE_ADF_HPP__ -I%S/../../third_party/aie_api/include -I%S/../../aie_runtime_lib/AIE2P -fembed-bitcode -c %S/lut_runtime_lib_banks_kernel.cc -o %t.d/lut_runtime_lib_banks_kernel.o
// RUN: cd %t.d && aiecc --get-core-elfs --check-lut-banks %s
// RUN: llvm-readelf -s %t.d/elfs_main_core_0_2/elfs_main_core_0_2.elf | FileCheck %s
// RUN: sed 's/, data_size = 4096 : i32//' %s > %t.d/default.mlir
// RUN: cd %t.d && aiecc --get-core-elfs --check-lut-banks default.mlir
// RUN: cd %t.d && aiecc --get-core-elfs --unified --check-lut-banks default.mlir

// Local memory starts at 0x70000 and a bank is 0x4000, so an _ab in 0x70000-
// 0x73fff and its _cd in 0x74000-0x77fff are a bank apart. Match the bank, not
// an exact address: where inside a bank the reservation lands is the
// allocator's business and it moves when placement improves.
// CHECK-DAG: 0007{{[0-3][0-9a-f]+}} {{.*}} exp_ilut_ab
// CHECK-DAG: 0007{{[4-7][0-9a-f]+}} {{.*}} exp_ilut_cd
// CHECK-DAG: 0007{{[0-3][0-9a-f]+}} {{.*}} exp_flut_ab
// CHECK-DAG: 0007{{[4-7][0-9a-f]+}} {{.*}} exp_flut_cd

module {
  aie.device(npu2) {
    %tile_0_0 = aie.tile(0, 0)
    %tile_0_2 = aie.tile(0, 2)

    aie.objectfifo @of_out(%tile_0_2, {%tile_0_0}, 2 : i32) : !aie.objectfifo<memref<32xi8>>

    func.func private @classify(memref<32xi8>) attributes {link_with = "lut_runtime_lib_banks_kernel.o"}

    %core_0_2 = aie.core(%tile_0_2) {
      %e = aie.objectfifo.acquire @of_out(Produce, 1) : memref<32xi8>
      func.call @classify(%e) : (memref<32xi8>) -> ()
      aie.objectfifo.release @of_out(Produce, 1)
      aie.end
    } { stack_size = 1024 : i32, data_size = 4096 : i32 }

    aie.runtime_sequence(%out : memref<32xi8>) {
      %c0 = arith.constant 0 : i64
      %c1 = arith.constant 1 : i64
      %c32 = arith.constant 32 : i64
      %mcpy_task_0 = aiex.dma_configure_task_for @of_out {
        aie.dma_bd(%out : memref<32xi8> offset = 0 len = 32) {bd_id = 1 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_0)
      aiex.dma_await_task(%mcpy_task_0)
    }
  }
}
