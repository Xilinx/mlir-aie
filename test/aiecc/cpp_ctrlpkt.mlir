//===- cpp_ctrlpkt.mlir -----------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// REQUIRES: peano

// Preprocess with overlay (matching ctrl_packet_reconfig test flow)
// RUN: aie-opt -aie-generate-column-control-overlay="configuration=true " --aie-import-overlay %s -o %t_overlay.mlir
// RUN: aiecc --get-ctrlpkt --get-locmap --dump-intermediates --tmpdir=%t_ctrlpkt_tmp --verbose --ctrlpkt-name=%t_ctrlpkt.bin --ctrlpkt-dma-seq-name=%t_dma_seq.bin %t_overlay.mlir 2>&1 | FileCheck %s
// RUN: FileCheck %s --check-prefix=DUMP < %t_ctrlpkt_tmp/ctrlpkt_lowered_main.mlir
// RUN: FileCheck %s --check-prefix=DUMP < %t_ctrlpkt_tmp/input_with_addresses.mlir
// RUN: FileCheck %s --check-prefix=DUMP < %t_ctrlpkt_tmp/ctrlpkt_lowered_main.mlir

// CHECK: ({{[0-9]+}}/{{[0-9]+}}) ctrlpkt_lowered_{{.*}}.mlir
// CHECK-DAG: wrote edge '{{.*}}ctrlpkt.bin'
// CHECK-DAG: wrote edge '{{.*}}dma_seq.bin'

// DUMP: loc(

module {
  aie.device(npu1) {
    %tile_0_0 = aie.tile(0, 0)
    %tile_0_2 = aie.tile(0, 2)

    aie.objectfifo @of_in(%tile_0_0, {%tile_0_2}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @of_out(%tile_0_2, {%tile_0_0}, 2 : i32) : !aie.objectfifo<memref<16xi32>>

    %core_0_2 = aie.core(%tile_0_2) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c16 = arith.constant 16 : index
      %c1_i32 = arith.constant 1 : i32

      %elem_in = aie.objectfifo.acquire @of_in(Consume, 1) : memref<16xi32>

      %elem_out = aie.objectfifo.acquire @of_out(Produce, 1) : memref<16xi32>

      scf.for %i = %c0 to %c16 step %c1 {
        %val = memref.load %elem_in[%i] : memref<16xi32>
        %result = arith.addi %val, %c1_i32 : i32
        memref.store %result, %elem_out[%i] : memref<16xi32>
      }

      aie.objectfifo.release @of_in(Consume, 1)
      aie.objectfifo.release @of_out(Produce, 1)
      aie.end
    }

    aie.runtime_sequence(%in : memref<16xi32>, %out : memref<16xi32>) {
      %c0 = arith.constant 0 : i64
      %c1 = arith.constant 1 : i64
      %c16 = arith.constant 16 : i64
      %mcpy_task_0 = aiex.dma_configure_task_for @of_out {
        aie.dma_bd(%out : memref<16xi32> offset = 0 len = 16) {bd_id = 1 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_0)
      %mcpy_task_1 = aiex.dma_configure_task_for @of_in {
        aie.dma_bd(%in : memref<16xi32> offset = 0 len = 16) {bd_id = 0 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_1)
      aiex.dma_await_task(%mcpy_task_0)
      aiex.dma_await_task(%mcpy_task_1)
    }

    aie.runtime_sequence @looped(%buffer : memref<16xi32>) {
      %zero = arith.constant 0 : index
      %one = arith.constant 1 : index
      %two = arith.constant 2 : index
      scf.for %iteration = %zero to %two step %one {
        %active = arith.cmpi ult, %iteration, %two : index
        scf.if %active {
          %task = aiex.dma_configure_task_for @of_in {
            aie.dma_bd(%buffer : memref<16xi32> offset = 0 len = 16)
            aie.end
          } {issue_token = true}
          aiex.dma_start_task(%task)
          aiex.dma_await_task(%task)
        }
      }
    }
  }
}
