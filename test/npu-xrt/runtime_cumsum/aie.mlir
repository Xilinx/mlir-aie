//===- aie.mlir ------------------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2025 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

//┌─────────────────────────────────┐
//│Input:                           │
//│[                                │
//│[1, 1, 1, 1, ..., 1, 1, 1, 1],   │
//│[0, 0, 0, 0, ..., 0, 0, 0, 0],   │
//│ .............                   │
//│]                                │
//└─────────────────────────────────┘
//┌───────────────────────────────────────┐
//│Output:                                │
//│[                                      │
//│[1, 1, 1, 1, ..., 1, 1, 1, 1],         │
//│[1, 1, 1, 1, ..., 1, 1, 1, 1],         │
//│[2, 2, 2, 2, ..., 2, 2, 2, 2],         │
//│[4, 4, 4, 4, ..., 4, 4, 4, 4],         │
//│[8, 8, 8, 8, ..., 8, 8, 8, 8],         │
//│[16, 16, 16, 16, ..., 16, 16, 16, 16], │
//│[32, 32, 32, 32, ..., 32, 32, 32, 32], │
//│[64, 64, 64, 64, ..., 64, 64, 64, 64]  │
//│]                                      │
//└───────────────────────────────────────┘

module {
    aie.device(npu1_1col) {

        // AIE Core Function declarations
        func.func private @sum(memref<16xi32>, memref<16xi32>) attributes {link_with = "sum.o"}
        func.func private @zero(memref<16xi32>) attributes {link_with = "sum.o"}

        %shim_noc_tile_0_0 = aie.tile(0, 0)
        %mem_tile_0_1 = aie.tile(0, 1)
        %tile_0_2 = aie.tile(0, 2)

        aie.objectfifo @mem_In(%shim_noc_tile_0_0, {%mem_tile_0_1}, 1 : i32) : !aie.objectfifo<memref<16xi32>>
        aie.objectfifo @act_In(%mem_tile_0_1, {%tile_0_2}, 1 : i32) : !aie.objectfifo<memref<16xi32>>
        aie.objectfifo.link [@mem_In] -> [@act_In]([] [])
        aie.objectfifo @out(%tile_0_2, {%mem_tile_0_1}, 1 : i32) : !aie.objectfifo<memref<16xi32>>
        aie.objectfifo @mem_out(%mem_tile_0_1, {%shim_noc_tile_0_0}, 1 : i32) : !aie.objectfifo<memref<16xi32>>
        aie.objectfifo.link [@out] -> [@mem_out]([] [])

        // Buffers used to hold runtime parameters
        %rtp2 = aie.buffer(%tile_0_2) {sym_name = "rtp2"} : memref<16xi32>

        %core_0_2 = aie.core(%tile_0_2) {
            %c0 = arith.constant 0 : index
            %cmax = arith.constant 294967295 : index
            %c1 = arith.constant 1 : index

            scf.for %arg0 = %c0 to %cmax step %c1 {
                %elemout = aie.objectfifo.acquire @out(Produce, 1) : memref<16xi32>

                func.call @zero(%elemout) : (memref<16xi32>) -> ()

                //A simple “do-while” loop can be represented by reducing the “after” block to a simple forwarder.
                scf.while (%arg1 = %c1) : (index) -> (index) {

                    %elemin = aie.objectfifo.acquire @act_In(Consume, 1) : memref<16xi32>

                    func.call @sum(%elemin, %elemout) : (memref<16xi32>, memref<16xi32>) -> ()

                    aie.objectfifo.release @act_In(Consume, 1)

                    // load the rtp
                    %loopnumber = memref.load %rtp2[%arg0] : memref<16xi32>
                    %loopnumber2index = arith.index_cast %loopnumber : i32 to index

                    // utilize its value to set the condition
                    %next = arith.addi %arg1, %c1 : index
                    %cond = arith.cmpi slt, %arg1, %loopnumber2index : index
                    scf.condition(%cond) %next : index
                } do {
                ^bb0(%arg2: index):
                    scf.yield %arg2: index
                }
                aie.objectfifo.release @out(Produce, 1)
            }
            aie.end
        }

        aie.runtime_sequence @sequence(%xy: memref<128xi32>) {
            %cst_npu_0 = arith.constant 1 : i32
            aiex.npu.rtp_write(@rtp2, 0, %cst_npu_0) : i32
            // read first row and write to second row
            %mcpy_task_0 = aiex.dma_configure_task_for @mem_In {
              aie.dma_bd(%xy : memref<128xi32> offset = 0 len = 16) {bd_id = 0 : i32}
              aie.end
            }
            aiex.dma_start_task(%mcpy_task_0)
            aiex.dma_free_task(%mcpy_task_0)
            %mcpy_task_1 = aiex.dma_configure_task_for @mem_out {
              aie.dma_bd(%xy : memref<128xi32> offset = 16 len = 16) {bd_id = 2 : i32}
              aie.end
            } {issue_token = true}
            aiex.dma_start_task(%mcpy_task_1)
            aiex.dma_await_task(%mcpy_task_1)
            //┌───────────────────────────────┐
            //│Output:                        │
            //│[                              │
            //│[1, 1, 1, 1, ..., 1, 1, 1, 1], │
            //│[1, 1, 1, 1, ..., 1, 1, 1, 1], │
            //│[0, 0, 0, 0, ..., 0, 0, 0, 0], │
            //│............                   │
            //│]                              │
            //└───────────────────────────────┘

            // read first two rows and write to the third row
            %cst_npu_1 = arith.constant 2 : i32
            aiex.npu.rtp_write(@rtp2, 1, %cst_npu_1) : i32
            %mcpy_task_2 = aiex.dma_configure_task_for @mem_In {
              aie.dma_bd(%xy : memref<128xi32> offset = 0 len = 32 sizes = [1, 2, 16] strides = [0, 16, 1]) {bd_id = 0 : i32}
              aie.end
            }
            aiex.dma_start_task(%mcpy_task_2)
            aiex.dma_free_task(%mcpy_task_2)
            %mcpy_task_3 = aiex.dma_configure_task_for @mem_out {
              aie.dma_bd(%xy : memref<128xi32> offset = 32 len = 16) {bd_id = 2 : i32}
              aie.end
            } {issue_token = true}
            aiex.dma_start_task(%mcpy_task_3)
            aiex.dma_await_task(%mcpy_task_3)
            //┌───────────────────────────────┐
            //│Output:                        │
            //│[                              │
            //│[1, 1, 1, 1, ..., 1, 1, 1, 1], │
            //│[1, 1, 1, 1, ..., 1, 1, 1, 1], │
            //│[2, 2, 2, 2, ..., 2, 2, 2, 2], │
            //│[0, 0, 0, 0, ..., 0, 0, 0, 0], │
            //│............                   │
            //│]                              │
            //└───────────────────────────────┘


            // read first three rows and write to the 4th row
            %cst_npu_2 = arith.constant 3 : i32
            aiex.npu.rtp_write(@rtp2, 2, %cst_npu_2) : i32
            %mcpy_task_4 = aiex.dma_configure_task_for @mem_In {
              aie.dma_bd(%xy : memref<128xi32> offset = 0 len = 48 sizes = [1, 3, 16] strides = [0, 16, 1]) {bd_id = 0 : i32}
              aie.end
            }
            aiex.dma_start_task(%mcpy_task_4)
            aiex.dma_free_task(%mcpy_task_4)
            %mcpy_task_5 = aiex.dma_configure_task_for @mem_out {
              aie.dma_bd(%xy : memref<128xi32> offset = 48 len = 16) {bd_id = 2 : i32}
              aie.end
            } {issue_token = true}
            aiex.dma_start_task(%mcpy_task_5)
            aiex.dma_await_task(%mcpy_task_5)
            %cst_npu_3 = arith.constant 4 : i32
            aiex.npu.rtp_write(@rtp2, 3, %cst_npu_3) : i32
            %mcpy_task_6 = aiex.dma_configure_task_for @mem_In {
              aie.dma_bd(%xy : memref<128xi32> offset = 0 len = 64 sizes = [1, 4, 16] strides = [0, 16, 1]) {bd_id = 0 : i32}
              aie.end
            }
            aiex.dma_start_task(%mcpy_task_6)
            aiex.dma_free_task(%mcpy_task_6)
            %mcpy_task_7 = aiex.dma_configure_task_for @mem_out {
              aie.dma_bd(%xy : memref<128xi32> offset = 64 len = 16) {bd_id = 2 : i32}
              aie.end
            } {issue_token = true}
            aiex.dma_start_task(%mcpy_task_7)
            aiex.dma_await_task(%mcpy_task_7)
            %cst_npu_4 = arith.constant 5 : i32
            aiex.npu.rtp_write(@rtp2, 4, %cst_npu_4) : i32
            %mcpy_task_8 = aiex.dma_configure_task_for @mem_In {
              aie.dma_bd(%xy : memref<128xi32> offset = 0 len = 80 sizes = [1, 5, 16] strides = [0, 16, 1]) {bd_id = 0 : i32}
              aie.end
            }
            aiex.dma_start_task(%mcpy_task_8)
            aiex.dma_free_task(%mcpy_task_8)
            %mcpy_task_9 = aiex.dma_configure_task_for @mem_out {
              aie.dma_bd(%xy : memref<128xi32> offset = 80 len = 16) {bd_id = 2 : i32}
              aie.end
            } {issue_token = true}
            aiex.dma_start_task(%mcpy_task_9)
            aiex.dma_await_task(%mcpy_task_9)
            %cst_npu_5 = arith.constant 6 : i32
            aiex.npu.rtp_write(@rtp2, 5, %cst_npu_5) : i32
            %mcpy_task_10 = aiex.dma_configure_task_for @mem_In {
              aie.dma_bd(%xy : memref<128xi32> offset = 0 len = 96 sizes = [1, 6, 16] strides = [0, 16, 1]) {bd_id = 0 : i32}
              aie.end
            }
            aiex.dma_start_task(%mcpy_task_10)
            aiex.dma_free_task(%mcpy_task_10)
            %mcpy_task_11 = aiex.dma_configure_task_for @mem_out {
              aie.dma_bd(%xy : memref<128xi32> offset = 96 len = 16) {bd_id = 2 : i32}
              aie.end
            } {issue_token = true}
            aiex.dma_start_task(%mcpy_task_11)
            aiex.dma_await_task(%mcpy_task_11)
            %cst_npu_6 = arith.constant 7 : i32
            aiex.npu.rtp_write(@rtp2, 6, %cst_npu_6) : i32
            %mcpy_task_12 = aiex.dma_configure_task_for @mem_In {
              aie.dma_bd(%xy : memref<128xi32> offset = 0 len = 112 sizes = [1, 7, 16] strides = [0, 16, 1]) {bd_id = 0 : i32}
              aie.end
            }
            aiex.dma_start_task(%mcpy_task_12)
            aiex.dma_free_task(%mcpy_task_12)
            %mcpy_task_13 = aiex.dma_configure_task_for @mem_out {
              aie.dma_bd(%xy : memref<128xi32> offset = 112 len = 16) {bd_id = 2 : i32}
              aie.end
            } {issue_token = true}
            aiex.dma_start_task(%mcpy_task_13)
            aiex.dma_await_task(%mcpy_task_13)
        }
    }
}
