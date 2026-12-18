//===- lut_banks_no_ir.mlir ----------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The same design built without -fembed-bitcode, so the object carries no IR.
//
// The check cannot see the pairing and says so. Reporting nothing would read as
// "verified", which is the failure mode this check exists to remove.

// REQUIRES: peano
// RUN: rm -rf %t.d && mkdir -p %t.d
// RUN: clang++ --target=aie2p-none-unknown-elf -std=c++20 -O2 -DNDEBUG -D__AIE_API_AIE_ADF_HPP__ -I%S/../../third_party/aie_api/include -c %S/lut_banks_same_bank_kernel.cc -o %t.d/lut_banks_same_bank_kernel.o
// RUN: cd %t.d && not aiecc --get-core-elfs --check-lut-banks %s 2>&1 | FileCheck %s

// CHECK: error: core (0, 2): 'lut_banks_same_bank_kernel.o' carries no readable LLVM IR
// CHECK-SAME: Rebuild object-linked kernels with embedded LLVM IR
module {
  aie.device(npu2) {
    %tile_0_0 = aie.tile(0, 0)
    %tile_0_2 = aie.tile(0, 2)

    aie.objectfifo @of_out(%tile_0_2, {%tile_0_0}, 2 : i32) : !aie.objectfifo<memref<64xi8>>

    func.func private @classify(memref<64xi8>) attributes {link_with = "lut_banks_same_bank_kernel.o"}

    %core_0_2 = aie.core(%tile_0_2) {
      %e = aie.objectfifo.acquire @of_out(Produce, 1) : memref<64xi8>
      func.call @classify(%e) : (memref<64xi8>) -> ()
      aie.objectfifo.release @of_out(Produce, 1)
      aie.end
    } { stack_size = 8192 : i32 }

    aie.runtime_sequence(%out : memref<64xi8>) {
      %c0 = arith.constant 0 : i64
      %c1 = arith.constant 1 : i64
      %c64 = arith.constant 64 : i64
      %mcpy_task_0 = aiex.dma_configure_task_for @of_out {
        aie.dma_bd(%out : memref<64xi8> offset = 0 len = 64) {bd_id = 1 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_0)
      aiex.dma_await_task(%mcpy_task_0)
    }
  }
}
