// HW: HANG
// hops: off
// ovr_r15s_res routed by a router that counts one kept header per memcpy.
module {
  aie.device(npu2) {
    %t0_0 = aie.tile(0, 0)
    %t1_0 = aie.tile(1, 0)
    %t1_1 = aie.tile(1, 1)
    %t0_2 = aie.tile(0, 2)
    aie.packet_flow(0) { aie.packet_source<%t1_0, DMA : 0> aie.packet_dest<%t0_2, DMA : 0> } {keep_pkt_header = true}
    aie.packet_flow(1) { aie.packet_source<%t0_0, DMA : 1> aie.packet_dest<%t0_2, DMA : 1> }
    aie.flow(%t1_0, DMA : 1, %t1_1, DMA : 0)
    aie.flow(%t1_1, DMA : 0, %t1_0, DMA : 0)
    aie.flow(%t0_2, DMA : 0, %t0_0, DMA : 0)
    %dl = aie.buffer(%t1_1) {sym_name = "dl"} : memref<256xi32>
    %dl_p = aie.lock(%t1_1, 0) {init = 1 : i32, sym_name = "dl_p"}
    %dl_c = aie.lock(%t1_1, 1) {init = 0 : i32, sym_name = "dl_c"}
    %i02_0 = aie.buffer(%t0_2) {sym_name = "i02_0"} : memref<256xi32>
    %i02_0_p = aie.lock(%t0_2, 0) {init = 1 : i32, sym_name = "i02_0_p"}
    %i02_0_c = aie.lock(%t0_2, 1) {init = 0 : i32, sym_name = "i02_0_c"}
    %i02_1 = aie.buffer(%t0_2) {sym_name = "i02_1"} : memref<256xi32>
    %i02_1_p = aie.lock(%t0_2, 2) {init = 1 : i32, sym_name = "i02_1_p"}
    %i02_1_c = aie.lock(%t0_2, 3) {init = 0 : i32, sym_name = "i02_1_c"}
    %o02_0 = aie.buffer(%t0_2) {sym_name = "o02_0"} : memref<256xi32>
    %o02_0_p = aie.lock(%t0_2, 4) {init = 1 : i32, sym_name = "o02_0_p"}
    %o02_0_c = aie.lock(%t0_2, 5) {init = 0 : i32, sym_name = "o02_0_c"}
    %sb_t0_2 = aie.switchbox(%t0_2) {
      %r1_0 = aie.amsel<1> (0)
      %r1_1 = aie.amsel<1> (1)
      %r1_2 = aie.amsel<1> (2)
      %r1_3 = aie.amsel<1> (3)
      %r2_0 = aie.amsel<2> (0)
      %r2_1 = aie.amsel<2> (1)
      %r2_2 = aie.amsel<2> (2)
      %r2_3 = aie.amsel<2> (3)
      %r3_0 = aie.amsel<3> (0)
      %r3_1 = aie.amsel<3> (1)
      %r3_2 = aie.amsel<3> (2)
      %r3_3 = aie.amsel<3> (3)
      %r4_0 = aie.amsel<4> (0)
      %r4_1 = aie.amsel<4> (1)
      %r4_2 = aie.amsel<4> (2)
      %r4_3 = aie.amsel<4> (3)
      %r5_0 = aie.amsel<5> (0)
      %r5_1 = aie.amsel<5> (1)
      %r5_2 = aie.amsel<5> (2)
      %r5_3 = aie.amsel<5> (3)
      %rm1 = aie.masterset(North : 0, %r1_0, %r1_1, %r1_2, %r1_3)
      %rm2 = aie.masterset(North : 1, %r2_0, %r2_1, %r2_2, %r2_3)
      %rm3 = aie.masterset(North : 2, %r3_0, %r3_1, %r3_2, %r3_3)
      %rm4 = aie.masterset(North : 3, %r4_0, %r4_1, %r4_2, %r4_3)
      %rm5 = aie.masterset(North : 4, %r5_0, %r5_1, %r5_2, %r5_3)
    }
    %core_t0_2 = aie.core(%t0_2) {
      %one = arith.constant 1 : i32
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %cn = arith.constant 1 : index
      %cb = arith.constant 256 : index
      %k = arith.constant 0 : i32
      scf.for %it = %c0 to %cn step %c1 {
        aie.use_lock(%i02_0_c, AcquireGreaterEqual, %one)
        aie.use_lock(%i02_1_c, AcquireGreaterEqual, %one)
        aie.use_lock(%o02_0_p, AcquireGreaterEqual, %one)
        scf.for %i = %c0 to %cb step %c1 {
          %a0 = arith.addi %i, %c0 : index
          %x0 = memref.load %i02_0[%a0] : memref<256xi32>
          %s0 = arith.addi %k, %x0 : i32
          %a1 = arith.addi %i, %c0 : index
          %x1 = memref.load %i02_1[%a1] : memref<256xi32>
          %s1 = arith.addi %s0, %x1 : i32
          %ao = arith.addi %i, %c0 : index
          memref.store %s1, %o02_0[%ao] : memref<256xi32>
        }
        aie.use_lock(%i02_0_p, Release, %one)
        aie.use_lock(%i02_1_p, Release, %one)
        aie.use_lock(%o02_0_c, Release, %one)
      }
      aie.end
    }
    %dma_t1_1 = aie.memtile_dma(%t1_1) {
      %one = arith.constant 1 : i32
      %d0 = aie.dma_start(S2MM, 0, ^c0b0, ^s1, repeat_count = 15)
      ^c0b0:
        aie.use_lock(%dl_p, AcquireGreaterEqual, %one)
        aie.dma_bd(%dl : memref<256xi32> offset = 0 len = 256)
        aie.use_lock(%dl_c, Release, %one)
        aie.next_bd ^end
      ^s1:
      %d1 = aie.dma_start(MM2S, 0, ^c1b0, ^end, repeat_count = 15)
      ^c1b0:
        aie.use_lock(%dl_c, AcquireGreaterEqual, %one)
        aie.dma_bd(%dl : memref<256xi32> offset = 0 len = 256)
        aie.use_lock(%dl_p, Release, %one)
        aie.next_bd ^end
      ^end:
        aie.end
    }
    %dma_t0_2 = aie.mem(%t0_2) {
      %one = arith.constant 1 : i32
      %d0 = aie.dma_start(S2MM, 0, ^c0b0, ^s1)
      ^c0b0:
        aie.use_lock(%i02_0_p, AcquireGreaterEqual, %one)
        aie.dma_bd(%i02_0 : memref<256xi32> offset = 0 len = 256)
        aie.use_lock(%i02_0_c, Release, %one)
        aie.next_bd ^end
      ^s1:
      %d1 = aie.dma_start(S2MM, 1, ^c1b0, ^s2)
      ^c1b0:
        aie.use_lock(%i02_1_p, AcquireGreaterEqual, %one)
        aie.dma_bd(%i02_1 : memref<256xi32> offset = 0 len = 256)
        aie.use_lock(%i02_1_c, Release, %one)
        aie.next_bd ^end
      ^s2:
      %d2 = aie.dma_start(MM2S, 0, ^c2b0, ^end)
      ^c2b0:
        aie.use_lock(%o02_0_c, AcquireGreaterEqual, %one)
        aie.dma_bd(%o02_0 : memref<256xi32> offset = 0 len = 256)
        aie.use_lock(%o02_0_p, Release, %one)
        aie.next_bd ^end
      ^end:
        aie.end
    }
    aie.shim_dma_allocation @inA(%t1_0, MM2S, 0)
    aie.shim_dma_allocation @inB(%t0_0, MM2S, 1)
    aie.shim_dma_allocation @dlin(%t1_0, MM2S, 1)
    aie.shim_dma_allocation @dlout(%t1_0, S2MM, 0)
    aie.shim_dma_allocation @out0(%t0_0, S2MM, 0)
    aie.runtime_sequence(%in: memref<4607xi32>, %out: memref<4352xi32>) {
      %mcpy_task_0 = aiex.dma_configure_task_for @out0 {
        aie.dma_bd(%out : memref<4352xi32> offset = 4096 len = 256) {bd_id = 0 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_0)
      %mcpy_task_1 = aiex.dma_configure_task_for @inA {
        aie.dma_bd(%in : memref<4607xi32> offset = 0 len = 17 sizes = [15, 1, 1, 17] strides = [17, 0, 0, 1]) {bd_id = 0 : i32, packet = #aie.packet_info<pkt_id = 0>}
        aie.end
      } {repeat_count = 14 : i32}
      aiex.dma_start_task(%mcpy_task_1)
      %mcpy_task_2 = aiex.dma_configure_task_for @dlout {
        aie.dma_bd(%out : memref<4352xi32> offset = 0 len = 4096) {bd_id = 1 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_2)
      %mcpy_task_3 = aiex.dma_configure_task_for @dlin {
        aie.dma_bd(%in : memref<4607xi32> offset = 511 len = 4096) {bd_id = 2 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_3)
      aiex.dma_await_task(%mcpy_task_2)
      aiex.dma_free_task(%mcpy_task_1)
      aiex.dma_free_task(%mcpy_task_3)
      %mcpy_task_4 = aiex.dma_configure_task_for @inB {
        aie.dma_bd(%in : memref<4607xi32> offset = 255 len = 256) {bd_id = 1 : i32, packet = #aie.packet_info<pkt_id = 1>}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_4)
      aiex.dma_await_task(%mcpy_task_0)
      aiex.dma_free_task(%mcpy_task_4)
    }
  }
}

// -----

module {
  aie.device(npu2) {
    %shim_noc_tile_0_0 = aie.tile(0, 0)
    %shim_noc_tile_1_0 = aie.tile(1, 0)
    %mem_tile_1_1 = aie.tile(1, 1)
    %tile_0_2 = aie.tile(0, 2)
    %switchbox_0_2 = aie.switchbox(%tile_0_2) {
      %0 = aie.amsel<1> (0)
      %1 = aie.amsel<1> (1)
      %2 = aie.amsel<1> (2)
      %3 = aie.amsel<1> (3)
      %4 = aie.amsel<2> (0)
      %5 = aie.amsel<2> (1)
      %6 = aie.amsel<2> (2)
      %7 = aie.amsel<2> (3)
      %8 = aie.amsel<3> (0)
      %9 = aie.amsel<3> (1)
      %10 = aie.amsel<3> (2)
      %11 = aie.amsel<3> (3)
      %12 = aie.amsel<4> (0)
      %13 = aie.amsel<4> (1)
      %14 = aie.amsel<4> (2)
      %15 = aie.amsel<4> (3)
      %16 = aie.amsel<5> (0)
      %17 = aie.amsel<5> (1)
      %18 = aie.amsel<5> (2)
      %19 = aie.amsel<5> (3)
      %20 = aie.masterset(North : 0, %0, %1, %2, %3)
      %21 = aie.masterset(North : 1, %4, %5, %6, %7)
      %22 = aie.masterset(North : 2, %8, %9, %10, %11)
      %23 = aie.masterset(North : 3, %12, %13, %14, %15)
      %24 = aie.masterset(North : 4, %16, %17, %18, %19)
      aie.connect<DMA : 0, South : 0>
      %25 = aie.amsel<0> (0)
      %26 = aie.amsel<0> (1)
      %27 = aie.masterset(DMA : 0, %26) {keep_pkt_header = true}
      %28 = aie.masterset(DMA : 1, %25)
      aie.packet_rules(South : 1) {
        aie.rule(31, 1, %25)
      }
      aie.packet_rules(South : 3) {
        aie.rule(31, 0, %26)
      }
    }
    %switchbox_1_0 = aie.switchbox(%shim_noc_tile_1_0) {
      aie.connect<South : 7, North : 1>
      aie.connect<North : 2, South : 2>
      %0 = aie.amsel<0> (0)
      %1 = aie.masterset(West : 2, %0)
      aie.packet_rules(South : 3) {
        aie.rule(31, 0, %0)
      }
    }
    %shim_mux_1_0 = aie.shim_mux(%shim_noc_tile_1_0) {
      aie.connect<DMA : 0, North : 3>
      aie.connect<DMA : 1, North : 7>
      aie.connect<North : 2, DMA : 0>
    }
    %switchbox_1_1 = aie.switchbox(%mem_tile_1_1) {
      aie.connect<South : 1, DMA : 0>
      aie.connect<DMA : 0, South : 2>
    }
    %switchbox_0_0 = aie.switchbox(%shim_noc_tile_0_0) {
      aie.connect<North : 0, South : 2>
      %0 = aie.amsel<0> (0)
      %1 = aie.amsel<1> (0)
      %2 = aie.masterset(North : 1, %0)
      %3 = aie.masterset(North : 3, %1)
      aie.packet_rules(South : 7) {
        aie.rule(31, 1, %0)
      }
      aie.packet_rules(East : 2) {
        aie.rule(31, 0, %1)
      }
    }
    %shim_mux_0_0 = aie.shim_mux(%shim_noc_tile_0_0) {
      aie.connect<DMA : 1, North : 7>
      aie.connect<North : 2, DMA : 0>
    }
    %mem_tile_0_1 = aie.tile(0, 1)
    %switchbox_0_1 = aie.switchbox(%mem_tile_0_1) {
      aie.connect<North : 0, South : 0>
      %0 = aie.amsel<0> (0)
      %1 = aie.amsel<1> (0)
      %2 = aie.masterset(North : 1, %0)
      %3 = aie.masterset(North : 3, %1)
      aie.packet_rules(South : 1) {
        aie.rule(31, 1, %0)
      }
      aie.packet_rules(South : 3) {
        aie.rule(31, 0, %1)
      }
    }
  }
}
