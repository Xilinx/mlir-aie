//===- aie.mlir ------------------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// Two-run xrt::runlist test where each kernel's runtime sequence has 6 host
// buffer arguments (3 in / 3 out). This is the only test that exercises the
// firmware command-chain walker (multi-run runlist) together with host buffer
// arguments beyond the first 5 -- the DDR address patches for arg_idx >= 5 fold
// in the AIE-space translation offset (see AIETargetNPU.cpp), while the chain
// walker requires each per-command slot to be correctly sized. Three add-by-
// constant lanes, one per column. The runlist cascades run0 (ADDONE, +1) into
// run1 (ADDTWO, +2), so a correct result also proves in-order chain execution.

module {
  aie.device(NPUDEVICE) @aie_add_1 {
    %s0 = aie.tile(0, 0)
    %m0 = aie.tile(0, 1)
    %c0 = aie.tile(0, 2)
    %s1 = aie.tile(1, 0)
    %m1 = aie.tile(1, 1)
    %c1 = aie.tile(1, 2)
    %s2 = aie.tile(2, 0)
    %m2 = aie.tile(2, 1)
    %c2 = aie.tile(2, 2)

    aie.objectfifo @in0 (%s0, {%m0}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @inc0(%m0, {%c0}, 2 : i32) : !aie.objectfifo<memref<8xi32>>
    aie.objectfifo.link [@in0] -> [@inc0] ([] [])
    aie.objectfifo @outc0(%c0, {%m0}, 2 : i32) : !aie.objectfifo<memref<8xi32>>
    aie.objectfifo @out0 (%m0, {%s0}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo.link [@outc0] -> [@out0] ([] [])

    aie.objectfifo @in1 (%s1, {%m1}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @inc1(%m1, {%c1}, 2 : i32) : !aie.objectfifo<memref<8xi32>>
    aie.objectfifo.link [@in1] -> [@inc1] ([] [])
    aie.objectfifo @outc1(%c1, {%m1}, 2 : i32) : !aie.objectfifo<memref<8xi32>>
    aie.objectfifo @out1 (%m1, {%s1}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo.link [@outc1] -> [@out1] ([] [])

    aie.objectfifo @in2 (%s2, {%m2}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @inc2(%m2, {%c2}, 2 : i32) : !aie.objectfifo<memref<8xi32>>
    aie.objectfifo.link [@in2] -> [@inc2] ([] [])
    aie.objectfifo @outc2(%c2, {%m2}, 2 : i32) : !aie.objectfifo<memref<8xi32>>
    aie.objectfifo @out2 (%m2, {%s2}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo.link [@outc2] -> [@out2] ([] [])

    aie.core(%c0) {
      %lb = arith.constant 0 : index
      %ub = arith.constant 8 : index
      %st = arith.constant 1 : index
      %val = arith.constant 1 : i32
      scf.for %s = %lb to %ub step %st {
        %e0 = aie.objectfifo.acquire @inc0(Consume, 1) : memref<8xi32>
        %e1 = aie.objectfifo.acquire @outc0(Produce, 1) : memref<8xi32>
        scf.for %i = %lb to %ub step %st {
          %0 = memref.load %e0[%i] : memref<8xi32>
          %1 = arith.addi %0, %val : i32
          memref.store %1, %e1[%i] : memref<8xi32>
        }
        aie.objectfifo.release @inc0(Consume, 1)
        aie.objectfifo.release @outc0(Produce, 1)
      }
      aie.end
    }
    aie.core(%c1) {
      %lb = arith.constant 0 : index
      %ub = arith.constant 8 : index
      %st = arith.constant 1 : index
      %val = arith.constant 1 : i32
      scf.for %s = %lb to %ub step %st {
        %e0 = aie.objectfifo.acquire @inc1(Consume, 1) : memref<8xi32>
        %e1 = aie.objectfifo.acquire @outc1(Produce, 1) : memref<8xi32>
        scf.for %i = %lb to %ub step %st {
          %0 = memref.load %e0[%i] : memref<8xi32>
          %1 = arith.addi %0, %val : i32
          memref.store %1, %e1[%i] : memref<8xi32>
        }
        aie.objectfifo.release @inc1(Consume, 1)
        aie.objectfifo.release @outc1(Produce, 1)
      }
      aie.end
    }
    aie.core(%c2) {
      %lb = arith.constant 0 : index
      %ub = arith.constant 8 : index
      %st = arith.constant 1 : index
      %val = arith.constant 1 : i32
      scf.for %s = %lb to %ub step %st {
        %e0 = aie.objectfifo.acquire @inc2(Consume, 1) : memref<8xi32>
        %e1 = aie.objectfifo.acquire @outc2(Produce, 1) : memref<8xi32>
        scf.for %i = %lb to %ub step %st {
          %0 = memref.load %e0[%i] : memref<8xi32>
          %1 = arith.addi %0, %val : i32
          memref.store %1, %e1[%i] : memref<8xi32>
        }
        aie.objectfifo.release @inc2(Consume, 1)
        aie.objectfifo.release @outc2(Produce, 1)
      }
      aie.end
    }
    aie.runtime_sequence(%i0: memref<64xi32>, %o0: memref<64xi32>, %i1: memref<64xi32>, %o1: memref<64xi32>, %i2: memref<64xi32>, %o2: memref<64xi32>) {
      %c0i = arith.constant 0 : i64
      %c1i = arith.constant 1 : i64
      %c64 = arith.constant 64 : i64
      %mcpy_task_0 = aiex.dma_configure_task_for @out0 {
        aie.dma_bd(%o0 : memref<64xi32> offset = 0 len = 64) {bd_id = 1 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_0)
      %mcpy_task_1 = aiex.dma_configure_task_for @in0 {
        aie.dma_bd(%i0 : memref<64xi32> offset = 0 len = 64) {bd_id = 0 : i32}
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_1)
      %mcpy_task_2 = aiex.dma_configure_task_for @out1 {
        aie.dma_bd(%o1 : memref<64xi32> offset = 0 len = 64) {bd_id = 3 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_2)
      %mcpy_task_3 = aiex.dma_configure_task_for @in1 {
        aie.dma_bd(%i1 : memref<64xi32> offset = 0 len = 64) {bd_id = 2 : i32}
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_3)
      %mcpy_task_4 = aiex.dma_configure_task_for @out2 {
        aie.dma_bd(%o2 : memref<64xi32> offset = 0 len = 64) {bd_id = 5 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_4)
      %mcpy_task_5 = aiex.dma_configure_task_for @in2 {
        aie.dma_bd(%i2 : memref<64xi32> offset = 0 len = 64) {bd_id = 4 : i32}
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_5)
      aiex.dma_await_task(%mcpy_task_0)
      aiex.dma_free_task(%mcpy_task_1)
      aiex.dma_free_task(%mcpy_task_3)
      aiex.dma_free_task(%mcpy_task_5)
      aiex.dma_await_task(%mcpy_task_2)
      aiex.dma_await_task(%mcpy_task_4)
    }
  }
  aie.device(NPUDEVICE) @aie_add_2 {
    %s0 = aie.tile(0, 0)
    %m0 = aie.tile(0, 1)
    %c0 = aie.tile(0, 2)
    %s1 = aie.tile(1, 0)
    %m1 = aie.tile(1, 1)
    %c1 = aie.tile(1, 2)
    %s2 = aie.tile(2, 0)
    %m2 = aie.tile(2, 1)
    %c2 = aie.tile(2, 2)

    aie.objectfifo @in0 (%s0, {%m0}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @inc0(%m0, {%c0}, 2 : i32) : !aie.objectfifo<memref<8xi32>>
    aie.objectfifo.link [@in0] -> [@inc0] ([] [])
    aie.objectfifo @outc0(%c0, {%m0}, 2 : i32) : !aie.objectfifo<memref<8xi32>>
    aie.objectfifo @out0 (%m0, {%s0}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo.link [@outc0] -> [@out0] ([] [])

    aie.objectfifo @in1 (%s1, {%m1}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @inc1(%m1, {%c1}, 2 : i32) : !aie.objectfifo<memref<8xi32>>
    aie.objectfifo.link [@in1] -> [@inc1] ([] [])
    aie.objectfifo @outc1(%c1, {%m1}, 2 : i32) : !aie.objectfifo<memref<8xi32>>
    aie.objectfifo @out1 (%m1, {%s1}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo.link [@outc1] -> [@out1] ([] [])

    aie.objectfifo @in2 (%s2, {%m2}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @inc2(%m2, {%c2}, 2 : i32) : !aie.objectfifo<memref<8xi32>>
    aie.objectfifo.link [@in2] -> [@inc2] ([] [])
    aie.objectfifo @outc2(%c2, {%m2}, 2 : i32) : !aie.objectfifo<memref<8xi32>>
    aie.objectfifo @out2 (%m2, {%s2}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo.link [@outc2] -> [@out2] ([] [])

    aie.core(%c0) {
      %lb = arith.constant 0 : index
      %ub = arith.constant 8 : index
      %st = arith.constant 1 : index
      %val = arith.constant 2 : i32
      scf.for %s = %lb to %ub step %st {
        %e0 = aie.objectfifo.acquire @inc0(Consume, 1) : memref<8xi32>
        %e1 = aie.objectfifo.acquire @outc0(Produce, 1) : memref<8xi32>
        scf.for %i = %lb to %ub step %st {
          %0 = memref.load %e0[%i] : memref<8xi32>
          %1 = arith.addi %0, %val : i32
          memref.store %1, %e1[%i] : memref<8xi32>
        }
        aie.objectfifo.release @inc0(Consume, 1)
        aie.objectfifo.release @outc0(Produce, 1)
      }
      aie.end
    }
    aie.core(%c1) {
      %lb = arith.constant 0 : index
      %ub = arith.constant 8 : index
      %st = arith.constant 1 : index
      %val = arith.constant 2 : i32
      scf.for %s = %lb to %ub step %st {
        %e0 = aie.objectfifo.acquire @inc1(Consume, 1) : memref<8xi32>
        %e1 = aie.objectfifo.acquire @outc1(Produce, 1) : memref<8xi32>
        scf.for %i = %lb to %ub step %st {
          %0 = memref.load %e0[%i] : memref<8xi32>
          %1 = arith.addi %0, %val : i32
          memref.store %1, %e1[%i] : memref<8xi32>
        }
        aie.objectfifo.release @inc1(Consume, 1)
        aie.objectfifo.release @outc1(Produce, 1)
      }
      aie.end
    }
    aie.core(%c2) {
      %lb = arith.constant 0 : index
      %ub = arith.constant 8 : index
      %st = arith.constant 1 : index
      %val = arith.constant 2 : i32
      scf.for %s = %lb to %ub step %st {
        %e0 = aie.objectfifo.acquire @inc2(Consume, 1) : memref<8xi32>
        %e1 = aie.objectfifo.acquire @outc2(Produce, 1) : memref<8xi32>
        scf.for %i = %lb to %ub step %st {
          %0 = memref.load %e0[%i] : memref<8xi32>
          %1 = arith.addi %0, %val : i32
          memref.store %1, %e1[%i] : memref<8xi32>
        }
        aie.objectfifo.release @inc2(Consume, 1)
        aie.objectfifo.release @outc2(Produce, 1)
      }
      aie.end
    }
    aie.runtime_sequence(%i0: memref<64xi32>, %o0: memref<64xi32>, %i1: memref<64xi32>, %o1: memref<64xi32>, %i2: memref<64xi32>, %o2: memref<64xi32>) {
      %c0i = arith.constant 0 : i64
      %c1i = arith.constant 1 : i64
      %c64 = arith.constant 64 : i64
      %mcpy_task_6 = aiex.dma_configure_task_for @out0 {
        aie.dma_bd(%o0 : memref<64xi32> offset = 0 len = 64) {bd_id = 1 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_6)
      %mcpy_task_7 = aiex.dma_configure_task_for @in0 {
        aie.dma_bd(%i0 : memref<64xi32> offset = 0 len = 64) {bd_id = 0 : i32}
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_7)
      %mcpy_task_8 = aiex.dma_configure_task_for @out1 {
        aie.dma_bd(%o1 : memref<64xi32> offset = 0 len = 64) {bd_id = 3 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_8)
      %mcpy_task_9 = aiex.dma_configure_task_for @in1 {
        aie.dma_bd(%i1 : memref<64xi32> offset = 0 len = 64) {bd_id = 2 : i32}
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_9)
      %mcpy_task_10 = aiex.dma_configure_task_for @out2 {
        aie.dma_bd(%o2 : memref<64xi32> offset = 0 len = 64) {bd_id = 5 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_10)
      %mcpy_task_11 = aiex.dma_configure_task_for @in2 {
        aie.dma_bd(%i2 : memref<64xi32> offset = 0 len = 64) {bd_id = 4 : i32}
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_11)
      aiex.dma_await_task(%mcpy_task_6)
      aiex.dma_free_task(%mcpy_task_7)
      aiex.dma_free_task(%mcpy_task_9)
      aiex.dma_free_task(%mcpy_task_11)
      aiex.dma_await_task(%mcpy_task_8)
      aiex.dma_await_task(%mcpy_task_10)
    }
  }
}
