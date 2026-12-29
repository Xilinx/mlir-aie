// HW: HANG
// hops: off
// First relay leg A1 and B at the memtile: A1 stalls because the relay waits on A2.
module {
  aie.device(npu2) {
    %t0_0 = aie.tile(0, 0)
    %t0_1 = aie.tile(0, 1)
    %t0_2 = aie.tile(0, 2)
    %t0_3 = aie.tile(0, 3)
    aie.flow(%t0_0, DMA : 0, %t0_1, DMA : 0)
    aie.flow(%t0_0, DMA : 1, %t0_1, DMA : 1)
    aie.packet_flow(0) { aie.packet_source<%t0_1, DMA : 0> aie.packet_dest<%t0_2, DMA : 0> }
    aie.packet_flow(2) { aie.packet_source<%t0_2, DMA : 0> aie.packet_dest<%t0_3, DMA : 0> }
    aie.packet_flow(1) { aie.packet_source<%t0_1, DMA : 1> aie.packet_dest<%t0_3, DMA : 1> }
    aie.flow(%t0_3, DMA : 0, %t0_0, DMA : 0)
    %mtA = aie.buffer(%t0_1) {sym_name = "mtA"} : memref<1024xi32>
    %mtA_p = aie.lock(%t0_1, 0) {init = 4 : i32, sym_name = "mtA_p"}
    %mtA_c = aie.lock(%t0_1, 1) {init = 0 : i32, sym_name = "mtA_c"}
    %mtB = aie.buffer(%t0_1) {sym_name = "mtB"} : memref<1024xi32>
    %mtB_p = aie.lock(%t0_1, 2) {init = 4 : i32, sym_name = "mtB_p"}
    %mtB_c = aie.lock(%t0_1, 3) {init = 0 : i32, sym_name = "mtB_c"}
    %relay = aie.buffer(%t0_2) {sym_name = "relay"} : memref<256xi32>
    %relay_p = aie.lock(%t0_2, 0) {init = 1 : i32, sym_name = "relay_p"}
    %relay_c = aie.lock(%t0_2, 1) {init = 0 : i32, sym_name = "relay_c"}
    %i03_0 = aie.buffer(%t0_3) {sym_name = "i03_0"} : memref<256xi32>
    %i03_0_p = aie.lock(%t0_3, 0) {init = 1 : i32, sym_name = "i03_0_p"}
    %i03_0_c = aie.lock(%t0_3, 1) {init = 0 : i32, sym_name = "i03_0_c"}
    %i03_1 = aie.buffer(%t0_3) {sym_name = "i03_1"} : memref<256xi32>
    %i03_1_p = aie.lock(%t0_3, 2) {init = 1 : i32, sym_name = "i03_1_p"}
    %i03_1_c = aie.lock(%t0_3, 3) {init = 0 : i32, sym_name = "i03_1_c"}
    %o03_0 = aie.buffer(%t0_3) {sym_name = "o03_0"} : memref<256xi32>
    %o03_0_p = aie.lock(%t0_3, 4) {init = 1 : i32, sym_name = "o03_0_p"}
    %o03_0_c = aie.lock(%t0_3, 5) {init = 0 : i32, sym_name = "o03_0_c"}
    %core_t0_3 = aie.core(%t0_3) {
      %one = arith.constant 1 : i32
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %cn = arith.constant 4 : index
      %cb = arith.constant 256 : index
      %k = arith.constant 0 : i32
      scf.for %it = %c0 to %cn step %c1 {
        aie.use_lock(%i03_0_c, AcquireGreaterEqual, %one)
        aie.use_lock(%i03_1_c, AcquireGreaterEqual, %one)
        aie.use_lock(%o03_0_p, AcquireGreaterEqual, %one)
        scf.for %i = %c0 to %cb step %c1 {
          %a0 = arith.addi %i, %c0 : index
          %x0 = memref.load %i03_0[%a0] : memref<256xi32>
          %s0 = arith.addi %k, %x0 : i32
          %a1 = arith.addi %i, %c0 : index
          %x1 = memref.load %i03_1[%a1] : memref<256xi32>
          %s1 = arith.addi %s0, %x1 : i32
          %ao = arith.addi %i, %c0 : index
          memref.store %s1, %o03_0[%ao] : memref<256xi32>
        }
        aie.use_lock(%i03_0_p, Release, %one)
        aie.use_lock(%i03_1_p, Release, %one)
        aie.use_lock(%o03_0_c, Release, %one)
      }
      aie.end
    }
    %dma_t0_1 = aie.memtile_dma(%t0_1) {
      %one = arith.constant 1 : i32
      %d0 = aie.dma_start(S2MM, 0, ^c0b0, ^s1)
      ^c0b0:
        aie.use_lock(%mtA_p, AcquireGreaterEqual, %one)
        aie.dma_bd(%mtA : memref<1024xi32> offset = 0 len = 256)
        aie.use_lock(%mtA_c, Release, %one)
        aie.next_bd ^c0b1
      ^c0b1:
        aie.use_lock(%mtA_p, AcquireGreaterEqual, %one)
        aie.dma_bd(%mtA : memref<1024xi32> offset = 256 len = 256)
        aie.use_lock(%mtA_c, Release, %one)
        aie.next_bd ^c0b2
      ^c0b2:
        aie.use_lock(%mtA_p, AcquireGreaterEqual, %one)
        aie.dma_bd(%mtA : memref<1024xi32> offset = 512 len = 256)
        aie.use_lock(%mtA_c, Release, %one)
        aie.next_bd ^c0b3
      ^c0b3:
        aie.use_lock(%mtA_p, AcquireGreaterEqual, %one)
        aie.dma_bd(%mtA : memref<1024xi32> offset = 768 len = 256)
        aie.use_lock(%mtA_c, Release, %one)
        aie.next_bd ^c0b0
      ^s1:
      %d1 = aie.dma_start(MM2S, 0, ^c1b0, ^s2)
      ^c1b0:
        aie.use_lock(%mtA_c, AcquireGreaterEqual, %one)
        aie.dma_bd(%mtA : memref<1024xi32> offset = 0 len = 256) {packet = #aie.packet_info<pkt_type = 0, pkt_id = 0>}
        aie.use_lock(%mtA_p, Release, %one)
        aie.next_bd ^c1b1
      ^c1b1:
        aie.use_lock(%mtA_c, AcquireGreaterEqual, %one)
        aie.dma_bd(%mtA : memref<1024xi32> offset = 256 len = 256) {packet = #aie.packet_info<pkt_type = 0, pkt_id = 0>}
        aie.use_lock(%mtA_p, Release, %one)
        aie.next_bd ^c1b2
      ^c1b2:
        aie.use_lock(%mtA_c, AcquireGreaterEqual, %one)
        aie.dma_bd(%mtA : memref<1024xi32> offset = 512 len = 256) {packet = #aie.packet_info<pkt_type = 0, pkt_id = 0>}
        aie.use_lock(%mtA_p, Release, %one)
        aie.next_bd ^c1b3
      ^c1b3:
        aie.use_lock(%mtA_c, AcquireGreaterEqual, %one)
        aie.dma_bd(%mtA : memref<1024xi32> offset = 768 len = 256) {packet = #aie.packet_info<pkt_type = 0, pkt_id = 0>}
        aie.use_lock(%mtA_p, Release, %one)
        aie.next_bd ^c1b0
      ^s2:
      %d2 = aie.dma_start(S2MM, 1, ^c2b0, ^s3)
      ^c2b0:
        aie.use_lock(%mtB_p, AcquireGreaterEqual, %one)
        aie.dma_bd(%mtB : memref<1024xi32> offset = 0 len = 256)
        aie.use_lock(%mtB_c, Release, %one)
        aie.next_bd ^c2b1
      ^c2b1:
        aie.use_lock(%mtB_p, AcquireGreaterEqual, %one)
        aie.dma_bd(%mtB : memref<1024xi32> offset = 256 len = 256)
        aie.use_lock(%mtB_c, Release, %one)
        aie.next_bd ^c2b2
      ^c2b2:
        aie.use_lock(%mtB_p, AcquireGreaterEqual, %one)
        aie.dma_bd(%mtB : memref<1024xi32> offset = 512 len = 256)
        aie.use_lock(%mtB_c, Release, %one)
        aie.next_bd ^c2b3
      ^c2b3:
        aie.use_lock(%mtB_p, AcquireGreaterEqual, %one)
        aie.dma_bd(%mtB : memref<1024xi32> offset = 768 len = 256)
        aie.use_lock(%mtB_c, Release, %one)
        aie.next_bd ^c2b0
      ^s3:
      %d3 = aie.dma_start(MM2S, 1, ^c3b0, ^end)
      ^c3b0:
        aie.use_lock(%mtB_c, AcquireGreaterEqual, %one)
        aie.dma_bd(%mtB : memref<1024xi32> offset = 0 len = 256) {packet = #aie.packet_info<pkt_type = 0, pkt_id = 1>}
        aie.use_lock(%mtB_p, Release, %one)
        aie.next_bd ^c3b1
      ^c3b1:
        aie.use_lock(%mtB_c, AcquireGreaterEqual, %one)
        aie.dma_bd(%mtB : memref<1024xi32> offset = 256 len = 256) {packet = #aie.packet_info<pkt_type = 0, pkt_id = 1>}
        aie.use_lock(%mtB_p, Release, %one)
        aie.next_bd ^c3b2
      ^c3b2:
        aie.use_lock(%mtB_c, AcquireGreaterEqual, %one)
        aie.dma_bd(%mtB : memref<1024xi32> offset = 512 len = 256) {packet = #aie.packet_info<pkt_type = 0, pkt_id = 1>}
        aie.use_lock(%mtB_p, Release, %one)
        aie.next_bd ^c3b3
      ^c3b3:
        aie.use_lock(%mtB_c, AcquireGreaterEqual, %one)
        aie.dma_bd(%mtB : memref<1024xi32> offset = 768 len = 256) {packet = #aie.packet_info<pkt_type = 0, pkt_id = 1>}
        aie.use_lock(%mtB_p, Release, %one)
        aie.next_bd ^c3b0
      ^end:
        aie.end
    }
    %dma_t0_2 = aie.mem(%t0_2) {
      %one = arith.constant 1 : i32
      %d0 = aie.dma_start(S2MM, 0, ^c0b0, ^s1)
      ^c0b0:
        aie.use_lock(%relay_p, AcquireGreaterEqual, %one)
        aie.dma_bd(%relay : memref<256xi32> offset = 0 len = 256)
        aie.use_lock(%relay_c, Release, %one)
        aie.next_bd ^c0b0
      ^s1:
      %d1 = aie.dma_start(MM2S, 0, ^c1b0, ^end)
      ^c1b0:
        aie.use_lock(%relay_c, AcquireGreaterEqual, %one)
        aie.dma_bd(%relay : memref<256xi32> offset = 0 len = 256) {packet = #aie.packet_info<pkt_type = 0, pkt_id = 2>}
        aie.use_lock(%relay_p, Release, %one)
        aie.next_bd ^c1b0
      ^end:
        aie.end
    }
    %dma_t0_3 = aie.mem(%t0_3) {
      %one = arith.constant 1 : i32
      %d0 = aie.dma_start(S2MM, 0, ^c0b0, ^s1)
      ^c0b0:
        aie.use_lock(%i03_0_p, AcquireGreaterEqual, %one)
        aie.dma_bd(%i03_0 : memref<256xi32> offset = 0 len = 256)
        aie.use_lock(%i03_0_c, Release, %one)
        aie.next_bd ^c0b0
      ^s1:
      %d1 = aie.dma_start(S2MM, 1, ^c1b0, ^s2)
      ^c1b0:
        aie.use_lock(%i03_1_p, AcquireGreaterEqual, %one)
        aie.dma_bd(%i03_1 : memref<256xi32> offset = 0 len = 256)
        aie.use_lock(%i03_1_c, Release, %one)
        aie.next_bd ^c1b0
      ^s2:
      %d2 = aie.dma_start(MM2S, 0, ^c2b0, ^end)
      ^c2b0:
        aie.use_lock(%o03_0_c, AcquireGreaterEqual, %one)
        aie.dma_bd(%o03_0 : memref<256xi32> offset = 0 len = 256)
        aie.use_lock(%o03_0_p, Release, %one)
        aie.next_bd ^c2b0
      ^end:
        aie.end
    }
    aie.shim_dma_allocation @inA(%t0_0, MM2S, 0)
    aie.shim_dma_allocation @inB(%t0_0, MM2S, 1)
    aie.shim_dma_allocation @out(%t0_0, S2MM, 0)
    aie.runtime_sequence(%in: memref<2048xi32>, %out: memref<1024xi32>) {
      %mcpy_task_0 = aiex.dma_configure_task_for @inA {
        aie.dma_bd(%in : memref<2048xi32> offset = 0 len = 1024) {bd_id = 0 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_0)
      %mcpy_task_1 = aiex.dma_configure_task_for @out {
        aie.dma_bd(%out : memref<1024xi32> offset = 0 len = 1024) {bd_id = 1 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_1)
      aiex.dma_await_task(%mcpy_task_0)
      %mcpy_task_2 = aiex.dma_configure_task_for @inB {
        aie.dma_bd(%in : memref<2048xi32> offset = 1024 len = 1024) {bd_id = 2 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_2)
      aiex.dma_await_task(%mcpy_task_1)
      aiex.dma_free_task(%mcpy_task_2)
    }
  }
}

// -----

module {
  aie.device(npu2) {
    %shim_noc_tile_0_0 = aie.tile(0, 0)
    %mem_tile_0_1 = aie.tile(0, 1)
    %tile_0_2 = aie.tile(0, 2)
    %tile_0_3 = aie.tile(0, 3)
    %switchbox_0_0 = aie.switchbox(%shim_noc_tile_0_0) {
      aie.connect<South : 3, North : 3>
      aie.connect<South : 7, North : 5>
      aie.connect<North : 1, South : 2>
    }
    %shim_mux_0_0 = aie.shim_mux(%shim_noc_tile_0_0) {
      aie.connect<DMA : 0, North : 3>
      aie.connect<DMA : 1, North : 7>
      aie.connect<North : 2, DMA : 0>
    }
    %switchbox_0_1 = aie.switchbox(%mem_tile_0_1) {
      aie.connect<South : 3, DMA : 0>
      aie.connect<South : 5, DMA : 1>
      aie.connect<North : 1, South : 1>
      %0 = aie.amsel<0> (0)
      %1 = aie.amsel<0> (1)
      %2 = aie.masterset(North : 0, %1)
      %3 = aie.masterset(North : 1, %0)
      aie.packet_rules(DMA : 1) {
        aie.rule(31, 1, %1)
      }
      aie.packet_rules(DMA : 0) {
        aie.rule(31, 0, %0)
      }
    }
    %switchbox_0_2 = aie.switchbox(%tile_0_2) {
      aie.connect<North : 0, South : 1>
      %0 = aie.amsel<0> (0)
      %1 = aie.amsel<1> (0)
      %2 = aie.amsel<2> (0)
      %3 = aie.masterset(DMA : 0, %2)
      %4 = aie.masterset(North : 0, %0)
      %5 = aie.masterset(North : 4, %1)
      aie.packet_rules(South : 0) {
        aie.rule(31, 1, %1)
      }
      aie.packet_rules(DMA : 0) {
        aie.rule(31, 2, %0)
      }
      aie.packet_rules(South : 1) {
        aie.rule(31, 0, %2)
      }
    }
    %switchbox_0_3 = aie.switchbox(%tile_0_3) {
      aie.connect<DMA : 0, South : 0>
      %0 = aie.amsel<0> (0)
      %1 = aie.amsel<1> (0)
      %2 = aie.masterset(DMA : 0, %0)
      %3 = aie.masterset(DMA : 1, %1)
      aie.packet_rules(South : 4) {
        aie.rule(31, 1, %1)
      }
      aie.packet_rules(South : 0) {
        aie.rule(31, 2, %0)
      }
    }
  }
}
