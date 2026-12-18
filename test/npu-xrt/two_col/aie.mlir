//===- aie.mlir ------------------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2024 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
module {
  aie.device(npu1_2col) {
    %0 = aie.tile(0, 0)
    %1 = aie.tile(0, 1)
    %2 = aie.tile(0, 2)
    %3 = aie.tile(0, 3)
    %4 = aie.tile(1, 4)
    %5 = aie.tile(1, 5)
    %rtp0 = aie.buffer(%2) {sym_name = "rtp0"} : memref<16xi32>
    %rtp1 = aie.buffer(%3) {sym_name = "rtp1"} : memref<16xi32>
    %rtp2 = aie.buffer(%4) {sym_name = "rtp2"} : memref<16xi32>
    %rtp3 = aie.buffer(%5) {sym_name = "rtp3"} : memref<16xi32>
    aie.objectfifo @objFifo_in0(%0, {%1}, 2 : i32) : !aie.objectfifo<memref<512xui8>>
    aie.objectfifo @objFifo_in1(%1, {%2}, 2 : i32) : !aie.objectfifo<memref<128xui8>>
    aie.objectfifo @objFifo_in2(%1, {%3}, 2 : i32) : !aie.objectfifo<memref<128xui8>>
    aie.objectfifo @objFifo_in3(%1, {%4}, 2 : i32) : !aie.objectfifo<memref<128xui8>>
    aie.objectfifo @objFifo_in4(%1, {%5}, 2 : i32) : !aie.objectfifo<memref<128xui8>>
    aie.objectfifo.link [@objFifo_in0] -> [@objFifo_in1, @objFifo_in2, @objFifo_in3, @objFifo_in4] ([] [0, 128, 256, 384])
    aie.objectfifo @objFifo_out0(%1, {%0}, 2 : i32) : !aie.objectfifo<memref<512xui8>>
    aie.objectfifo @objFifo_out1(%2, {%1}, 2 : i32) : !aie.objectfifo<memref<128xui8>>
    aie.objectfifo @objFifo_out2(%3, {%1}, 2 : i32) : !aie.objectfifo<memref<128xui8>>
    aie.objectfifo @objFifo_out3(%4, {%1}, 2 : i32) : !aie.objectfifo<memref<128xui8>>
    aie.objectfifo @objFifo_out4(%5, {%1}, 2 : i32) : !aie.objectfifo<memref<128xui8>>
    aie.objectfifo.link [@objFifo_out1, @objFifo_out2, @objFifo_out3, @objFifo_out4] -> [@objFifo_out0] ([0, 128, 256, 384] [])
    func.func private @thresholdLine(%in: memref<128xui8>, %out: memref<128xui8>, %lineWidth: i32,  %thresholdValue: i32, %maxValue: i32, %thresholdType: i8) -> () attributes {link_with = "threshold.o"}
    %24 = aie.core(%2) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4096 = arith.constant 4096 : index
      %lineWidth = arith.constant 128 : i32
      %maxValue = arith.constant 255 : i32
      %th = arith.constant 50 : i32
      %v0 = arith.constant 0 : i32
      memref.store %th, %rtp0[%c0] : memref<16xi32>
      memref.store %v0, %rtp0[%c1] : memref<16xi32>
      scf.for %arg0 = %c0 to %c4096 step %c1 {
        %elem0 = aie.objectfifo.acquire @objFifo_in1(Consume, 1) : memref<128xui8>
        %elem1 = aie.objectfifo.acquire @objFifo_out1(Produce, 1) : memref<128xui8>
        %thresh = memref.load %rtp0[%c0] : memref<16xi32>
        %tt = memref.load %rtp0[%c1] : memref<16xi32>
        %threshType = arith.trunci %tt : i32 to i8
        func.call @thresholdLine(%elem0,%elem1,%lineWidth,%thresh,%maxValue,%threshType) : (memref<128xui8>, memref<128xui8>, i32, i32, i32, i8) -> ()
        aie.objectfifo.release @objFifo_in1(Consume, 1)
        aie.objectfifo.release @objFifo_out1(Produce, 1)
      }
      aie.end
    }
    %34 = aie.core(%3) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4096 = arith.constant 4096 : index
      %lineWidth = arith.constant 128 : i32
      %maxValue = arith.constant 255 : i32
      %th = arith.constant 50 : i32
      %v0 = arith.constant 0 : i32
      memref.store %th, %rtp1[%c0] : memref<16xi32>
      memref.store %v0, %rtp1[%c1] : memref<16xi32>
      scf.for %arg0 = %c0 to %c4096 step %c1 {
        %elem0 = aie.objectfifo.acquire @objFifo_in2(Consume, 1) : memref<128xui8>
        %elem1 = aie.objectfifo.acquire @objFifo_out2(Produce, 1) : memref<128xui8>
        %thresh = memref.load %rtp1[%c0] : memref<16xi32>
        %tt = memref.load %rtp1[%c1] : memref<16xi32>
        %threshType = arith.trunci %tt : i32 to i8
        func.call @thresholdLine(%elem0,%elem1,%lineWidth,%thresh,%maxValue,%threshType) : (memref<128xui8>, memref<128xui8>, i32, i32, i32, i8) -> ()
        aie.objectfifo.release @objFifo_in2(Consume, 1)
        aie.objectfifo.release @objFifo_out2(Produce, 1)
      }
      aie.end
    }
    %44 = aie.core(%4) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4096 = arith.constant 4096 : index
      %lineWidth = arith.constant 128 : i32
      %maxValue = arith.constant 255 : i32
      %th = arith.constant 50 : i32
      %v0 = arith.constant 0 : i32
      memref.store %th, %rtp2[%c0] : memref<16xi32>
      memref.store %v0, %rtp2[%c1] : memref<16xi32>
      scf.for %arg0 = %c0 to %c4096 step %c1 {
        %elem0 = aie.objectfifo.acquire @objFifo_in3(Consume, 1) : memref<128xui8>
        %elem1 = aie.objectfifo.acquire @objFifo_out3(Produce, 1) : memref<128xui8>
        %thresh = memref.load %rtp2[%c0] : memref<16xi32>
        %tt = memref.load %rtp2[%c1] : memref<16xi32>
        %threshType = arith.trunci %tt : i32 to i8
        func.call @thresholdLine(%elem0,%elem1,%lineWidth,%thresh,%maxValue,%threshType) : (memref<128xui8>, memref<128xui8>, i32, i32, i32, i8) -> ()
        aie.objectfifo.release @objFifo_in3(Consume, 1)
        aie.objectfifo.release @objFifo_out3(Produce, 1)
      }
      aie.end
    }
    %54 = aie.core(%5) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4096 = arith.constant 4096 : index
      %lineWidth = arith.constant 128 : i32
      %maxValue = arith.constant 255 : i32
      %th = arith.constant 50 : i32
      %v0 = arith.constant 0 : i32
      memref.store %th, %rtp3[%c0] : memref<16xi32>
      memref.store %v0, %rtp3[%c1] : memref<16xi32>
      scf.for %arg0 = %c0 to %c4096 step %c1 {
        %elem0 = aie.objectfifo.acquire @objFifo_in4(Consume, 1) : memref<128xui8>
        %elem1 = aie.objectfifo.acquire @objFifo_out4(Produce, 1) : memref<128xui8>
        %thresh = memref.load %rtp3[%c0] : memref<16xi32>
        %tt = memref.load %rtp3[%c1] : memref<16xi32>
        %threshType = arith.trunci %tt : i32 to i8
        func.call @thresholdLine(%elem0,%elem1,%lineWidth,%thresh,%maxValue,%threshType) : (memref<128xui8>, memref<128xui8>, i32, i32, i32, i8) -> ()
        aie.objectfifo.release @objFifo_in4(Consume, 1)
        aie.objectfifo.release @objFifo_out4(Produce, 1)
      }
      aie.end
    }
    aie.runtime_sequence(%in : memref<2048xi32>, %buf : memref<32xi32>, %out : memref<2048xi32>) {
      %c0 = arith.constant 0 : i64
      %c1 = arith.constant 1 : i64
      %c2048 = arith.constant 2048 : i64
      %cst_npu_0 = arith.constant 50 : i32
      aiex.npu.rtp_write(@rtp0, 0, %cst_npu_0) : i32
      %cst_npu_1 = arith.constant 50 : i32
      aiex.npu.rtp_write(@rtp1, 0, %cst_npu_1) : i32
      %cst_npu_2 = arith.constant 50 : i32
      aiex.npu.rtp_write(@rtp2, 0, %cst_npu_2) : i32
      %cst_npu_3 = arith.constant 50 : i32
      aiex.npu.rtp_write(@rtp3, 0, %cst_npu_3) : i32
      %cst_npu_4 = arith.constant 0 : i32
      aiex.npu.rtp_write(@rtp0, 1, %cst_npu_4) : i32
      %cst_npu_5 = arith.constant 0 : i32
      aiex.npu.rtp_write(@rtp1, 1, %cst_npu_5) : i32
      %cst_npu_6 = arith.constant 0 : i32
      aiex.npu.rtp_write(@rtp2, 1, %cst_npu_6) : i32
      %cst_npu_7 = arith.constant 0 : i32
      aiex.npu.rtp_write(@rtp3, 1, %cst_npu_7) : i32
      %mcpy_task_0 = aiex.dma_configure_task_for @objFifo_out0 {
        aie.dma_bd(%out : memref<2048xi32> offset = 0 len = 2048) {bd_id = 1 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_0)
      %mcpy_task_1 = aiex.dma_configure_task_for @objFifo_in0 {
        aie.dma_bd(%in : memref<2048xi32> offset = 0 len = 2048) {bd_id = 0 : i32}
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_1)
      aiex.dma_await_task(%mcpy_task_0)
      aiex.dma_free_task(%mcpy_task_1)
    }
  }
}
