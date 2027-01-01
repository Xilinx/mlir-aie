// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Inputs leave column 0's two MM2S channels through explicit allocations, @a
// packet switched and @b with a logical flow. @a is sent by
// dma_configure_task_for in configuration 1 and by dma_start_bd_chain_for in 2.

module {
  aie.device(npu2) @main {
    aie.runtime_sequence @sequence(%a : memref<32xi32>, %b : memref<32xi32>, %c : memref<32xi32>) {
      aiex.configure @cfg_add {
        %a_sub = memref.subview %a[0] [16] [1] : memref<32xi32> to memref<16xi32, strided<[1], offset: 0>>
        %a_slice = memref.reinterpret_cast %a_sub to offset: [0], sizes: [16], strides: [1] : memref<16xi32, strided<[1], offset: 0>> to memref<16xi32>
        %b_sub = memref.subview %b[0] [16] [1] : memref<32xi32> to memref<16xi32, strided<[1], offset: 0>>
        %b_slice = memref.reinterpret_cast %b_sub to offset: [0], sizes: [16], strides: [1] : memref<16xi32, strided<[1], offset: 0>> to memref<16xi32>
        %c_sub = memref.subview %c[0] [16] [1] : memref<32xi32> to memref<16xi32, strided<[1], offset: 0>>
        %c_slice = memref.reinterpret_cast %c_sub to offset: [0], sizes: [16], strides: [1] : memref<16xi32, strided<[1], offset: 0>> to memref<16xi32>
        aiex.run @run(%a_slice, %b_slice, %c_slice) : (memref<16xi32>, memref<16xi32>, memref<16xi32>)
      }
      aiex.configure @cfg_sub {
        %a_sub = memref.subview %a[16] [16] [1] : memref<32xi32> to memref<16xi32, strided<[1], offset: 16>>
        %a_slice = memref.reinterpret_cast %a_sub to offset: [0], sizes: [16], strides: [1] : memref<16xi32, strided<[1], offset: 16>> to memref<16xi32>
        %b_sub = memref.subview %b[16] [16] [1] : memref<32xi32> to memref<16xi32, strided<[1], offset: 16>>
        %b_slice = memref.reinterpret_cast %b_sub to offset: [0], sizes: [16], strides: [1] : memref<16xi32, strided<[1], offset: 16>> to memref<16xi32>
        %c_sub = memref.subview %c[16] [16] [1] : memref<32xi32> to memref<16xi32, strided<[1], offset: 16>>
        %c_slice = memref.reinterpret_cast %c_sub to offset: [0], sizes: [16], strides: [1] : memref<16xi32, strided<[1], offset: 16>> to memref<16xi32>
        aiex.run @run(%a_slice, %b_slice, %c_slice) : (memref<16xi32>, memref<16xi32>, memref<16xi32>)
      }
    }
  }

  aie.device(npu2) @cfg_add {
    %shim = aie.tile(0, 0)
    %comp = aie.tile(0, 2)
    aie.packet_flow(1) {
      aie.packet_source<%shim, DMA : 0>
      aie.packet_dest<%comp, DMA : 0>
    }
    aie.flow(%shim, DMA : 1, %comp, DMA : 1)
    aie.flow(%comp, DMA : 0, %shim, DMA : 0)
    aie.shim_dma_allocation @a(%shim, MM2S, 0, <pkt_type = 0, pkt_id = 1>)
    aie.shim_dma_allocation @b(%shim, MM2S, 1)
    aie.shim_dma_allocation @c(%shim, S2MM, 0)
    %buf_a = aie.buffer(%comp) {sym_name = "buf_a"} : memref<16xi32>
    %buf_b = aie.buffer(%comp) {sym_name = "buf_b"} : memref<16xi32>
    %buf_c = aie.buffer(%comp) {sym_name = "buf_c"} : memref<16xi32>
    %a_prod = aie.lock(%comp, 0) {init = 1 : i32, sym_name = "a_prod"}
    %a_cons = aie.lock(%comp, 1) {init = 0 : i32, sym_name = "a_cons"}
    %b_prod = aie.lock(%comp, 2) {init = 1 : i32, sym_name = "b_prod"}
    %b_cons = aie.lock(%comp, 3) {init = 0 : i32, sym_name = "b_cons"}
    %c_prod = aie.lock(%comp, 4) {init = 1 : i32, sym_name = "c_prod"}
    %c_cons = aie.lock(%comp, 5) {init = 0 : i32, sym_name = "c_cons"}
    aie.core(%comp) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %cn = arith.constant 16 : index
      %one = arith.constant 1 : i32
      %true = arith.constant true
      scf.while : () -> () {
        scf.condition(%true)
      } do {
        aie.use_lock(%a_cons, AcquireGreaterEqual, %one)
        aie.use_lock(%b_cons, AcquireGreaterEqual, %one)
        aie.use_lock(%c_prod, AcquireGreaterEqual, %one)
        scf.for %k = %c0 to %cn step %c1 {
          %va = memref.load %buf_a[%k] : memref<16xi32>
          %vb = memref.load %buf_b[%k] : memref<16xi32>
          %r = arith.addi %va, %vb : i32
          memref.store %r, %buf_c[%k] : memref<16xi32>
        }
        aie.use_lock(%a_prod, Release, %one)
        aie.use_lock(%b_prod, Release, %one)
        aie.use_lock(%c_cons, Release, %one)
        scf.yield
      }
      aie.end
    }
    aie.mem(%comp) {
      %0 = aie.dma(S2MM, 0) [{
        %c1 = arith.constant 1 : i32
        aie.use_lock(%a_prod, AcquireGreaterEqual, %c1)
        aie.dma_bd(%buf_a : memref<16xi32>)
        aie.use_lock(%a_cons, Release, %c1)
      }]
      %1 = aie.dma(S2MM, 1) [{
        %c1 = arith.constant 1 : i32
        aie.use_lock(%b_prod, AcquireGreaterEqual, %c1)
        aie.dma_bd(%buf_b : memref<16xi32>)
        aie.use_lock(%b_cons, Release, %c1)
      }]
      %2 = aie.dma(MM2S, 0) [{
        %c1 = arith.constant 1 : i32
        aie.use_lock(%c_cons, AcquireGreaterEqual, %c1)
        aie.dma_bd(%buf_c : memref<16xi32>)
        aie.use_lock(%c_prod, Release, %c1)
      }]
      aie.end
    }
    aie.runtime_sequence @run(%a : memref<16xi32>, %b : memref<16xi32>, %c : memref<16xi32>) {
      %t_a = aiex.dma_configure_task_for @a {
        aie.dma_bd(%a : memref<16xi32> offset = 0 len = 16)
        aie.end
      }
      aiex.dma_start_task(%t_a)
      %t_b = aiex.dma_configure_task_for @b {
        aie.dma_bd(%b : memref<16xi32> offset = 0 len = 16)
        aie.end
      }
      %t_c = aiex.dma_configure_task_for @c {
        aie.dma_bd(%c : memref<16xi32> offset = 0 len = 16)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t_b)
      aiex.dma_start_task(%t_c)
      aiex.dma_await_task(%t_c)
      aiex.dma_free_task(%t_a)
      aiex.dma_free_task(%t_b)
      aiex.dma_free_task(%t_c)
    }
  }

  aie.device(npu2) @cfg_sub {
    %shim = aie.tile(0, 0)
    %comp = aie.tile(0, 2)
    aie.packet_flow(1) {
      aie.packet_source<%shim, DMA : 0>
      aie.packet_dest<%comp, DMA : 0>
    }
    aie.flow(%shim, DMA : 1, %comp, DMA : 1)
    aie.flow(%comp, DMA : 0, %shim, DMA : 0)
    aie.shim_dma_allocation @a(%shim, MM2S, 0, <pkt_type = 0, pkt_id = 1>)
    aie.shim_dma_allocation @b(%shim, MM2S, 1)
    aie.shim_dma_allocation @c(%shim, S2MM, 0)
    %buf_a = aie.buffer(%comp) {sym_name = "buf_a"} : memref<16xi32>
    %buf_b = aie.buffer(%comp) {sym_name = "buf_b"} : memref<16xi32>
    %buf_c = aie.buffer(%comp) {sym_name = "buf_c"} : memref<16xi32>
    %a_prod = aie.lock(%comp, 0) {init = 1 : i32, sym_name = "a_prod"}
    %a_cons = aie.lock(%comp, 1) {init = 0 : i32, sym_name = "a_cons"}
    %b_prod = aie.lock(%comp, 2) {init = 1 : i32, sym_name = "b_prod"}
    %b_cons = aie.lock(%comp, 3) {init = 0 : i32, sym_name = "b_cons"}
    %c_prod = aie.lock(%comp, 4) {init = 1 : i32, sym_name = "c_prod"}
    %c_cons = aie.lock(%comp, 5) {init = 0 : i32, sym_name = "c_cons"}
    aie.core(%comp) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %cn = arith.constant 16 : index
      %one = arith.constant 1 : i32
      %true = arith.constant true
      scf.while : () -> () {
        scf.condition(%true)
      } do {
        aie.use_lock(%a_cons, AcquireGreaterEqual, %one)
        aie.use_lock(%b_cons, AcquireGreaterEqual, %one)
        aie.use_lock(%c_prod, AcquireGreaterEqual, %one)
        scf.for %k = %c0 to %cn step %c1 {
          %va = memref.load %buf_a[%k] : memref<16xi32>
          %vb = memref.load %buf_b[%k] : memref<16xi32>
          %r = arith.subi %va, %vb : i32
          memref.store %r, %buf_c[%k] : memref<16xi32>
        }
        aie.use_lock(%a_prod, Release, %one)
        aie.use_lock(%b_prod, Release, %one)
        aie.use_lock(%c_cons, Release, %one)
        scf.yield
      }
      aie.end
    }
    aie.mem(%comp) {
      %0 = aie.dma(S2MM, 0) [{
        %c1 = arith.constant 1 : i32
        aie.use_lock(%a_prod, AcquireGreaterEqual, %c1)
        aie.dma_bd(%buf_a : memref<16xi32>)
        aie.use_lock(%a_cons, Release, %c1)
      }]
      %1 = aie.dma(S2MM, 1) [{
        %c1 = arith.constant 1 : i32
        aie.use_lock(%b_prod, AcquireGreaterEqual, %c1)
        aie.dma_bd(%buf_b : memref<16xi32>)
        aie.use_lock(%b_cons, Release, %c1)
      }]
      %2 = aie.dma(MM2S, 0) [{
        %c1 = arith.constant 1 : i32
        aie.use_lock(%c_cons, AcquireGreaterEqual, %c1)
        aie.dma_bd(%buf_c : memref<16xi32>)
        aie.use_lock(%c_prod, Release, %c1)
      }]
      aie.end
    }
    aie.bd_chain @send(%x : memref<16xi32>) {
      aie.dma_bd(%x : memref<16xi32> offset = 0 len = 16)
      aie.end
    }
    aie.runtime_sequence @run(%a : memref<16xi32>, %b : memref<16xi32>, %c : memref<16xi32>) {
      %t_a = aiex.dma_start_bd_chain_for @send(%a) : (memref<16xi32>) for @a
      %t_b = aiex.dma_configure_task_for @b {
        aie.dma_bd(%b : memref<16xi32> offset = 0 len = 16)
        aie.end
      }
      %t_c = aiex.dma_configure_task_for @c {
        aie.dma_bd(%c : memref<16xi32> offset = 0 len = 16)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t_b)
      aiex.dma_start_task(%t_c)
      aiex.dma_await_task(%t_c)
      aiex.dma_free_task(%t_a)
      aiex.dma_free_task(%t_b)
      aiex.dma_free_task(%t_c)
    }
  }
}
