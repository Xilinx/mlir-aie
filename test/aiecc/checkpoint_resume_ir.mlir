//===- checkpoint_resume_ir.mlir -------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// REQUIRES: peano

// Checkpoint/resume must work at intermediate *IR* cut points, not just at
// binary artifacts: the saved frontier is a `.mlir` file that a resume
// re-parses into the shared MLIRContext and continues from. Two IR cuts are
// exercised -- a whole-module edge (input_physical.mlir) and a per-op fan-out
// edge (perCore_{0}.mlir, one module shared across many focus ops) -- and each
// resumed build's insts.bin must be byte-identical to a straight-through
// reference.

// RUN: rm -rf %t && mkdir -p %t

// Straight-through reference build.
// RUN: aiecc --get-npu-insts --get-xclbin --npu-insts-name=%t/ref_insts.bin --xclbin-name=%t/ref.xclbin --tmpdir=%t/ref.prj %s

// Cut 1: the post-routing whole-module IR (a ModRef edge). The checkpoint holds
// textual MLIR, which resume re-parses before running everything downstream.
// RUN: aiecc --get-npu-insts --get-xclbin --npu-insts-name=%t/phys_insts.bin --xclbin-name=%t/phys.xclbin --tmpdir=%t/phys.prj --cut='input_physical.mlir' --checkpoint=%t/phys.ckpt %s
// RUN: cat %t/phys.ckpt/*/input_physical.mlir | FileCheck --check-prefix=IR %s
// RUN: cat %t/phys.ckpt/*/input_physical.mlir | aie-opt --mlir-print-debuginfo | FileCheck --check-prefix=IR %s
// RUN: rm -f %t/phys_insts.bin
// RUN: aiecc --resume=%t/phys.ckpt/manifest.json
// RUN: cmp %t/ref_insts.bin %t/phys_insts.bin

// Cut 2: per-core IR (an OpInModule fan-out edge). All items share one module
// and differ only in their focus op, so the checkpoint stores the module once
// (module.mlir) plus each item's focus-op index; resume parses it once and
// rebinds per item.
// RUN: aiecc --get-npu-insts --get-xclbin --npu-insts-name=%t/core_insts.bin --xclbin-name=%t/core.xclbin --tmpdir=%t/core.prj --cut='perCore_{0}.mlir' --checkpoint=%t/core.ckpt %s
// RUN: cat %t/core.ckpt/*/module.mlir | FileCheck --check-prefix=IR %s
// RUN: cat %t/core.ckpt/*/module.mlir | aie-opt --mlir-print-debuginfo | FileCheck --check-prefix=IR %s
// RUN: rm -f %t/core_insts.bin
// RUN: aiecc --resume=%t/core.ckpt/manifest.json
// RUN: cmp %t/ref_insts.bin %t/core_insts.bin

// Both serializers must preserve user provenance, including after reparsing.
// Merely checking for a non-unknown location would accept the checkpoint file's
// own line numbers if printing debug information were accidentally disabled.
// IR: aie.device
// IR: aie.tile(0, 2) {{.*}}loc(#[[TILE:loc[0-9]*]])
// IR: aie.core
// IR: #[[SOURCE:loc[0-9]*]] = loc("checkpoint_user.py":42:7)
// IR: #[[TILE]] = loc("compute_tile"(#[[SOURCE]]))

module {
  aie.device(npu1_1col) {
    %tile_0_0 = aie.tile(0, 0)
    %tile_0_2 = aie.tile(0, 2) loc("compute_tile"("checkpoint_user.py":42:7))

    aie.objectfifo @data(%tile_0_0, {%tile_0_2}, 2 : i32) : !aie.objectfifo<memref<64xi32>>

    %core_0_2 = aie.core(%tile_0_2) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c64 = arith.constant 64 : index

      %elem = aie.objectfifo.acquire @data(Consume, 1) : memref<64xi32>

      scf.for %i = %c0 to %c64 step %c1 {
        %val = memref.load %elem[%i] : memref<64xi32>
        memref.store %val, %elem[%i] : memref<64xi32>
      }

      aie.objectfifo.release @data(Consume, 1)
      aie.end
    }

    aie.runtime_sequence(%buf : memref<64xi32>) {
      %c0 = arith.constant 0 : i64
      %c1 = arith.constant 1 : i64
      %c64 = arith.constant 64 : i64
      %mcpy_task_0 = aiex.dma_configure_task_for @data {
        aie.dma_bd(%buf : memref<64xi32> offset = 0 len = 64) {bd_id = 0 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_0)
      aiex.dma_await_task(%mcpy_task_0)
    }
  }
}
