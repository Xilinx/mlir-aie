// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// RUN: aie-opt --split-input-file --verify-diagnostics --aie-generate-column-control-overlay="configuration=true" %s

// Each case but the last holds channel 0 with a PLIO allocation and keeps
// channel 1 from being shared. The last leaves no packet id.

// -----

// expected-error @+1 {{failed to generate control overlay: no available shim MM2S channel in column 0}}
module {
  aie.device(npu2_1col) @interleaved {
    %shim = aie.tile(0, 0)
    %c2 = aie.tile(0, 2)
    aie.packet_flow(1) {
      aie.packet_source<%shim, DMA : 0>
      aie.packet_dest<%c2, DMA : 0>
    }
    aie.shim_dma_allocation @a(%shim, MM2S, 0, <pkt_type = 0, pkt_id = 1>) {plio = true}
    aie.flow(%shim, DMA : 1, %c2, DMA : 1)
    aie.shim_dma_allocation @b(%shim, MM2S, 1)
    aie.runtime_sequence @seq(%x: memref<16xi32>) {
      %t = aiex.dma_configure_task_for @b {
        aie.dma_bd(%x : memref<16xi32> offset = 0 len = 16)
        aie.end
      }
      aiex.dma_start_task(%t)
      aiex.control_packet {address = 126976 : ui32, data = array<i32: 0>, opcode = 0 : i32, stream_id = 0 : i32}
      aiex.dma_free_task(%t)
    }
  }
}

// -----

// expected-error @+1 {{failed to generate control overlay: no available shim MM2S channel in column 0}}
module {
  aie.device(npu2_1col) @dma_start {
    %shim = aie.tile(0, 0)
    %c2 = aie.tile(0, 2)
    aie.packet_flow(1) {
      aie.packet_source<%shim, DMA : 0>
      aie.packet_dest<%c2, DMA : 0>
    }
    aie.shim_dma_allocation @a(%shim, MM2S, 0, <pkt_type = 0, pkt_id = 1>) {plio = true}
    %ext = aie.external_buffer {sym_name = "ext"} : memref<16xi32>
    %shimdma = aie.shim_dma(%shim) {
      %0 = aie.dma_start(MM2S, 1, ^bb1, ^bb2)
    ^bb1:
      aie.dma_bd(%ext : memref<16xi32> offset = 0 len = 16) {bd_id = 0 : i32, next_bd_id = 0 : i32}
      aie.next_bd ^bb1
    ^bb2:
      aie.end
    }
    aie.flow(%shim, DMA : 1, %c2, DMA : 1)
    aie.shim_dma_allocation @b(%shim, MM2S, 1)
    aie.runtime_sequence @seq(%x: memref<16xi32>) {
      %t = aiex.dma_configure_task_for @b {
        aie.dma_bd(%x : memref<16xi32> offset = 0 len = 16)
        aie.end
      }
      aiex.dma_start_task(%t)
      aiex.dma_free_task(%t)
    }
  }
}

// -----

// expected-error @+1 {{failed to generate control overlay: no available shim MM2S channel in column 0}}
module {
  aie.device(npu2_1col) @dma_region {
    %shim = aie.tile(0, 0)
    %c2 = aie.tile(0, 2)
    aie.packet_flow(1) {
      aie.packet_source<%shim, DMA : 0>
      aie.packet_dest<%c2, DMA : 0>
    }
    aie.shim_dma_allocation @a(%shim, MM2S, 0, <pkt_type = 0, pkt_id = 1>) {plio = true}
    %ext = aie.external_buffer {sym_name = "ext"} : memref<16xi32>
    %lock = aie.lock(%shim, 0) {init = 1 : i32}
    %shimdma = aie.shim_dma(%shim) {
      %0 = aie.dma(MM2S, 1) [{
        %c1 = arith.constant 1 : i32
        aie.use_lock(%lock, AcquireGreaterEqual, %c1)
        aie.dma_bd(%ext : memref<16xi32> offset = 0 len = 16)
        aie.use_lock(%lock, Release, %c1)
      }]
      aie.end
    }
    aie.flow(%shim, DMA : 1, %c2, DMA : 1)
    aie.shim_dma_allocation @b(%shim, MM2S, 1)
    aie.runtime_sequence @seq(%x: memref<16xi32>) {
      %t = aiex.dma_configure_task_for @b {
        aie.dma_bd(%x : memref<16xi32> offset = 0 len = 16)
        aie.end
      }
      aiex.dma_start_task(%t)
      aiex.dma_free_task(%t)
    }
  }
}

// -----

// expected-error @+1 {{failed to generate control overlay: no available shim MM2S channel in column 0}}
module {
  aie.device(npu2_1col) @runtime_task {
    %shim = aie.tile(0, 0)
    %c2 = aie.tile(0, 2)
    aie.packet_flow(1) {
      aie.packet_source<%shim, DMA : 0>
      aie.packet_dest<%c2, DMA : 0>
    }
    aie.shim_dma_allocation @a(%shim, MM2S, 0, <pkt_type = 0, pkt_id = 1>) {plio = true}
    aie.flow(%shim, DMA : 1, %c2, DMA : 1)
    aie.shim_dma_allocation @b(%shim, MM2S, 1)
    aie.runtime_sequence @seq(%x: memref<16xi32>) {
      %t = aiex.dma_configure_task_for @b {
        aie.dma_bd(%x : memref<16xi32> offset = 0 len = 16)
        aie.end
      }
      aiex.dma_start_task(%t)
      %task = aiex.dma_configure_task(%shim, MM2S, 1) {
        aie.dma_bd(%x : memref<16xi32> offset = 0 len = 16)
        aie.end
      }
      aiex.dma_start_task(%task)
      aiex.dma_free_task(%t)
    }
  }
}

// -----

// expected-error @+1 {{failed to generate control overlay: no available shim MM2S channel in column 0}}
module {
  aie.device(npu2_1col) @bd_chain {
    %shim = aie.tile(0, 0)
    %c2 = aie.tile(0, 2)
    aie.packet_flow(1) {
      aie.packet_source<%shim, DMA : 0>
      aie.packet_dest<%c2, DMA : 0>
    }
    aie.shim_dma_allocation @a(%shim, MM2S, 0, <pkt_type = 0, pkt_id = 1>) {plio = true}
    aie.bd_chain @chain(%y: memref<16xi32>) {
      aie.dma_bd(%y : memref<16xi32> offset = 0 len = 16)
      aie.end
    }
    aie.flow(%shim, DMA : 1, %c2, DMA : 1)
    aie.shim_dma_allocation @b(%shim, MM2S, 1)
    aie.runtime_sequence @seq(%x: memref<16xi32>) {
      %t = aiex.dma_configure_task_for @b {
        aie.dma_bd(%x : memref<16xi32> offset = 0 len = 16)
        aie.end
      }
      aiex.dma_start_task(%t)
      %chain = aiex.dma_start_bd_chain @chain(%x) : (memref<16xi32>) on (%shim, MM2S, 1)
      aiex.dma_free_task(%t)
    }
  }
}

// -----

// expected-error @+1 {{failed to generate control overlay: no available shim MM2S channel in column 0}}
module {
  aie.device(npu2_1col) @push_queue {
    %shim = aie.tile(0, 0)
    %c2 = aie.tile(0, 2)
    aie.packet_flow(1) {
      aie.packet_source<%shim, DMA : 0>
      aie.packet_dest<%c2, DMA : 0>
    }
    aie.shim_dma_allocation @a(%shim, MM2S, 0, <pkt_type = 0, pkt_id = 1>) {plio = true}
    aie.flow(%shim, DMA : 1, %c2, DMA : 1)
    aie.shim_dma_allocation @b(%shim, MM2S, 1)
    aie.runtime_sequence @seq(%x: memref<16xi32>) {
      %t = aiex.dma_configure_task_for @b {
        aie.dma_bd(%x : memref<16xi32> offset = 0 len = 16)
        aie.end
      }
      aiex.dma_start_task(%t)
      %bd = arith.constant 0 : i32
      aiex.npu.push_queue(0, 0, MM2S : 1) bd_id %bd repeat %bd {issue_token = false} : i32, i32
      aiex.dma_free_task(%t)
    }
  }
}

// -----

// expected-error @+1 {{failed to generate control overlay: no available shim MM2S channel in column 0}}
module {
  aie.device(npu2_1col) @writebd {
    %shim = aie.tile(0, 0)
    %c2 = aie.tile(0, 2)
    aie.packet_flow(1) {
      aie.packet_source<%shim, DMA : 0>
      aie.packet_dest<%c2, DMA : 0>
    }
    aie.shim_dma_allocation @a(%shim, MM2S, 0, <pkt_type = 0, pkt_id = 1>) {plio = true}
    aie.flow(%shim, DMA : 1, %c2, DMA : 1)
    aie.shim_dma_allocation @b(%shim, MM2S, 1)
    aie.runtime_sequence @seq(%x: memref<16xi32>) {
      %t = aiex.dma_configure_task_for @b {
        aie.dma_bd(%x : memref<16xi32> offset = 0 len = 16)
        aie.end
      }
      aiex.dma_start_task(%t)
      aiex.npu.writebd {bd_id = 0 : i32, buffer_length = 16 : i32, buffer_offset = 0 : i32, channel = 1 : i32, column = 0 : i32, direction = 1 : i32, d0_size = 0 : i32, d0_stride = 0 : i32, d0_zero_after = 0 : i32, d0_zero_before = 0 : i32, d1_size = 0 : i32, d1_stride = 0 : i32, d1_zero_after = 0 : i32, d1_zero_before = 0 : i32, d2_size = 0 : i32, d2_stride = 0 : i32, d2_zero_after = 0 : i32, d2_zero_before = 0 : i32, enable_packet = 0 : i32, iteration_current = 0 : i32, iteration_size = 0 : i32, iteration_stride = 0 : i32, lock_acq_enable = 0 : i32, lock_acq_id = 0 : i32, lock_acq_val = 0 : i32, lock_rel_id = 0 : i32, lock_rel_val = 0 : i32, next_bd = 0 : i32, out_of_order_id = 0 : i32, packet_id = 0 : i32, packet_type = 0 : i32, row = 0 : i32, use_next_bd = 0 : i32, valid_bd = 1 : i32}
      aiex.dma_free_task(%t)
    }
  }
}

// -----

// expected-error @+1 {{failed to generate control overlay: no available shim MM2S channel in column 0}}
module {
  aie.device(npu2_1col) @memcpy_header {
    %shim = aie.tile(0, 0)
    %c2 = aie.tile(0, 2)
    aie.packet_flow(1) {
      aie.packet_source<%shim, DMA : 0>
      aie.packet_dest<%c2, DMA : 0>
    }
    aie.shim_dma_allocation @a(%shim, MM2S, 0, <pkt_type = 0, pkt_id = 1>) {plio = true}
    aie.flow(%shim, DMA : 1, %c2, DMA : 1)
    aie.shim_dma_allocation @b(%shim, MM2S, 1)
    aie.runtime_sequence @seq(%x: memref<16xi32>) {
      %t = aiex.dma_configure_task_for @b {
        aie.dma_bd(%x : memref<16xi32> offset = 0 len = 16)
        aie.end
      }
      aiex.dma_start_task(%t)
      aiex.npu.dma_memcpy_nd(%x[0, 0, 0, 0][1, 1, 1, 16][0, 0, 0, 1], packet = <pkt_type = 0, pkt_id = 2>) {id = 0 : i64, metadata = @b} : memref<16xi32>
      aiex.dma_free_task(%t)
    }
  }
}

// -----

// expected-error @+1 {{failed to generate control overlay: no available shim MM2S channel in column 0}}
module {
  aie.device(npu2_1col) @task_header {
    %shim = aie.tile(0, 0)
    %c2 = aie.tile(0, 2)
    aie.packet_flow(1) {
      aie.packet_source<%shim, DMA : 0>
      aie.packet_dest<%c2, DMA : 0>
    }
    aie.shim_dma_allocation @a(%shim, MM2S, 0, <pkt_type = 0, pkt_id = 1>) {plio = true}
    aie.flow(%shim, DMA : 1, %c2, DMA : 1)
    aie.shim_dma_allocation @b(%shim, MM2S, 1)
    aie.runtime_sequence @seq(%x: memref<16xi32>) {
      %t = aiex.dma_configure_task_for @b {
        aie.dma_bd(%x : memref<16xi32> offset = 0 len = 16)
        aie.end
      }
      aiex.dma_start_task(%t)
      %own = aiex.dma_configure_task_for @b {
        aie.dma_bd(%x : memref<16xi32> offset = 0 len = 16) {packet = #aie.packet_info<pkt_type = 0, pkt_id = 2>}
        aie.end
      }
      aiex.dma_start_task(%own)
      aiex.dma_free_task(%t)
    }
  }
}

// -----

// expected-error @+1 {{failed to generate control overlay: no available shim MM2S channel in column 0}}
module {
  aie.device(npu2_1col) @chain_header {
    %shim = aie.tile(0, 0)
    %c2 = aie.tile(0, 2)
    aie.packet_flow(1) {
      aie.packet_source<%shim, DMA : 0>
      aie.packet_dest<%c2, DMA : 0>
    }
    aie.shim_dma_allocation @a(%shim, MM2S, 0, <pkt_type = 0, pkt_id = 1>) {plio = true}
    aie.bd_chain @chain(%y: memref<16xi32>) {
      aie.dma_bd(%y : memref<16xi32> offset = 0 len = 16) {packet = #aie.packet_info<pkt_type = 0, pkt_id = 2>}
      aie.end
    }
    aie.flow(%shim, DMA : 1, %c2, DMA : 1)
    aie.shim_dma_allocation @b(%shim, MM2S, 1)
    aie.runtime_sequence @seq(%x: memref<16xi32>) {
      %t = aiex.dma_configure_task_for @b {
        aie.dma_bd(%x : memref<16xi32> offset = 0 len = 16)
        aie.end
      }
      aiex.dma_start_task(%t)
      %chain = aiex.dma_start_bd_chain_for @chain(%x) : (memref<16xi32>) for @b
      aiex.dma_free_task(%t)
    }
  }
}

// -----

// expected-error @+1 {{failed to generate control overlay: no available shim MM2S channel in column 0}}
module {
  aie.device(npu2_1col) @no_flow {
    %shim = aie.tile(0, 0)
    %c2 = aie.tile(0, 2)
    aie.packet_flow(1) {
      aie.packet_source<%shim, DMA : 0>
      aie.packet_dest<%c2, DMA : 0>
    }
    aie.shim_dma_allocation @a(%shim, MM2S, 0, <pkt_type = 0, pkt_id = 1>) {plio = true}
    aie.shim_dma_allocation @b(%shim, MM2S, 1)
    aie.runtime_sequence @seq(%x: memref<16xi32>) {
      %t = aiex.dma_configure_task_for @b {
        aie.dma_bd(%x : memref<16xi32> offset = 0 len = 16)
        aie.end
      }
      aiex.dma_start_task(%t)
      aiex.dma_free_task(%t)
    }
  }
}

// -----

// expected-error @+1 {{failed to generate control overlay: no available shim MM2S channel in column 0}}
module {
  aie.device(npu2_1col) @via {
    %shim = aie.tile(0, 0)
    %c2 = aie.tile(0, 2)
    aie.packet_flow(1) {
      aie.packet_source<%shim, DMA : 0>
      aie.packet_dest<%c2, DMA : 0>
    }
    aie.shim_dma_allocation @a(%shim, MM2S, 0, <pkt_type = 0, pkt_id = 1>) {plio = true}
    %mem = aie.tile(0, 1)
    aie.flow(%shim, DMA : 1, %c2, DMA : 1) via (%mem : South : 0 -> North : 0)
    aie.shim_dma_allocation @b(%shim, MM2S, 1)
    aie.runtime_sequence @seq(%x: memref<16xi32>) {
      %t = aiex.dma_configure_task_for @b {
        aie.dma_bd(%x : memref<16xi32> offset = 0 len = 16)
        aie.end
      }
      aiex.dma_start_task(%t)
      aiex.dma_free_task(%t)
    }
  }
}

// -----

// expected-error @+1 {{failed to generate control overlay: no available shim MM2S channel in column 0}}
module {
  aie.device(npu2_1col) @packet_alloc_and_flow {
    %shim = aie.tile(0, 0)
    %c2 = aie.tile(0, 2)
    aie.packet_flow(1) {
      aie.packet_source<%shim, DMA : 0>
      aie.packet_dest<%c2, DMA : 0>
    }
    aie.shim_dma_allocation @a(%shim, MM2S, 0, <pkt_type = 0, pkt_id = 1>) {plio = true}
    aie.flow(%shim, DMA : 1, %c2, DMA : 1)
    aie.shim_dma_allocation @b(%shim, MM2S, 1, <pkt_type = 0, pkt_id = 2>)
    aie.runtime_sequence @seq(%x: memref<16xi32>) {
      %t = aiex.dma_configure_task_for @b {
        aie.dma_bd(%x : memref<16xi32> offset = 0 len = 16)
        aie.end
      }
      aiex.dma_start_task(%t)
      aiex.dma_free_task(%t)
    }
  }
}

// -----

// expected-error @+1 {{failed to generate control overlay: no available shim MM2S channel in column 0}}
module {
  aie.device(npu2_1col) @plio {
    %shim = aie.tile(0, 0)
    %c2 = aie.tile(0, 2)
    aie.packet_flow(1) {
      aie.packet_source<%shim, DMA : 0>
      aie.packet_dest<%c2, DMA : 0>
    }
    aie.shim_dma_allocation @a(%shim, MM2S, 0, <pkt_type = 0, pkt_id = 1>) {plio = true}
    aie.flow(%shim, DMA : 1, %c2, DMA : 1)
    aie.shim_dma_allocation @b(%shim, MM2S, 1) {plio = true}
    aie.runtime_sequence @seq(%x: memref<16xi32>) {
      %t = aiex.dma_configure_task_for @b {
        aie.dma_bd(%x : memref<16xi32> offset = 0 len = 16)
        aie.end
      }
      aiex.dma_start_task(%t)
      aiex.dma_free_task(%t)
    }
  }
}

// -----

// expected-error @+1 {{failed to generate control overlay: no available shim MM2S channel in column 0}}
module {
  aie.device(npu2_1col) @shareable {
    %shim = aie.tile(0, 0)
    %c2 = aie.tile(0, 2)
    aie.packet_flow(1) {
      aie.packet_source<%shim, DMA : 0>
      aie.packet_dest<%c2, DMA : 0>
    }
    aie.shim_dma_allocation @a(%shim, MM2S, 0, <pkt_type = 0, pkt_id = 1>) {plio = true}
    aie.flow(%shim, DMA : 1, %c2, DMA : 1)
    aie.shim_dma_allocation @b(%shim, MM2S, 1) {aie.shareable_with = []}
    aie.runtime_sequence @seq(%x: memref<16xi32>) {
      %t = aiex.dma_configure_task_for @b {
        aie.dma_bd(%x : memref<16xi32> offset = 0 len = 16)
        aie.end
      }
      aiex.dma_start_task(%t)
      aiex.dma_free_task(%t)
    }
  }
}

// -----

// expected-error @+1 {{failed to generate control overlay: no available shim MM2S channel in column 0}}
module {
  aie.device(npu2_1col) @consumed_by {
    %shim = aie.tile(0, 0)
    %c2 = aie.tile(0, 2)
    aie.packet_flow(1) {
      aie.packet_source<%shim, DMA : 0>
      aie.packet_dest<%c2, DMA : 0>
    }
    aie.shim_dma_allocation @a(%shim, MM2S, 0, <pkt_type = 0, pkt_id = 1>) {plio = true}
    aie.shim_dma_allocation @out(%shim, S2MM, 0)
    aie.flow(%shim, DMA : 1, %c2, DMA : 1)
    aie.shim_dma_allocation @b(%shim, MM2S, 1) {consumed_by = [#aie.consumed_by<output = @out, input_bytes = 1, output_bytes = 1, device = @consumed_by>]}
    aie.runtime_sequence @seq(%x: memref<16xi32>) {
      %t = aiex.dma_configure_task_for @b {
        aie.dma_bd(%x : memref<16xi32> offset = 0 len = 16)
        aie.end
      }
      aiex.dma_start_task(%t)
      aiex.dma_free_task(%t)
    }
  }
}

// -----

// expected-error @+1 {{failed to generate control overlay: no available shim MM2S channel in column 0}}
module {
  aie.device(npu2_1col) @allocated {
    %shim = aie.tile(0, 0)
    %c2 = aie.tile(0, 2)
    aie.packet_flow(1) {
      aie.packet_source<%shim, DMA : 0>
      aie.packet_dest<%c2, DMA : 0>
    }
    aie.shim_dma_allocation @a(%shim, MM2S, 0, <pkt_type = 0, pkt_id = 1>) {plio = true}
    aie.flow(%shim, DMA : 1, %c2, DMA : 1)
    aie.shim_dma_allocation @b(%shim, MM2S, 1)
    aie.runtime_sequence @seq(%x: memref<16xi32>) {
      %t = aiex.dma_configure_task_for @b {
        aie.dma_bd(%x : memref<16xi32> offset = 0 len = 16)
        aie.end
      }
      aiex.dma_start_task(%t)
      aiex.dma_free_task(%t)
    }
  }
  aie.device(npu2_1col) @unallocated {
    %shim = aie.tile(0, 0)
    %c2 = aie.tile(0, 2)
    aie.flow(%shim, DMA : 1, %c2, DMA : 1)
  }
}

// -----

// expected-error @+1 {{failed to generate control overlay: no available shim MM2S channel in column 0}}
module {
  aie.device(npu2_1col) @packet_alloc_interleaved {
    %shim = aie.tile(0, 0)
    %c2 = aie.tile(0, 2)
    aie.packet_flow(1) {
      aie.packet_source<%shim, DMA : 0>
      aie.packet_dest<%c2, DMA : 0>
    }
    aie.shim_dma_allocation @a(%shim, MM2S, 0, <pkt_type = 0, pkt_id = 1>) {plio = true}
    aie.packet_flow(2) {
      aie.packet_source<%shim, DMA : 1>
      aie.packet_dest<%c2, DMA : 1>
    }
    aie.shim_dma_allocation @b(%shim, MM2S, 1, <pkt_type = 0, pkt_id = 2>)
    aie.runtime_sequence @seq(%x: memref<16xi32>) {
      %t = aiex.dma_configure_task_for @b {
        aie.dma_bd(%x : memref<16xi32> offset = 0 len = 16)
        aie.end
      }
      aiex.dma_start_task(%t)
      aiex.control_packet {address = 126976 : ui32, data = array<i32: 0>, opcode = 0 : i32, stream_id = 0 : i32}
      aiex.dma_free_task(%t)
    }
  }
}

// -----

// @b's flow on channel 1 could become packet switched, but @a's packet-switched
// transfer there is in flight while the overlay sends.

// expected-error @+1 {{failed to generate control overlay: no available shim MM2S channel in column 0}}
module {
  aie.device(npu2_1col) @packet_interleaved {
    %shim = aie.tile(0, 0)
    %c2 = aie.tile(0, 2)
    aie.packet_flow(1) {
      aie.packet_source<%shim, DMA : 0>
      aie.packet_dest<%c2, DMA : 0>
    }
    aie.shim_dma_allocation @a(%shim, MM2S, 0, <pkt_type = 0, pkt_id = 1>) {plio = true}
    aie.packet_flow(2) {
      aie.packet_source<%shim, DMA : 1>
      aie.packet_dest<%c2, DMA : 1>
    }
    aie.shim_dma_allocation @pa(%shim, MM2S, 1, <pkt_type = 0, pkt_id = 2>)
    aie.runtime_sequence @seq(%x: memref<16xi32>) {
      %t = aiex.dma_configure_task_for @pa {
        aie.dma_bd(%x : memref<16xi32> offset = 0 len = 16)
        aie.end
      }
      aiex.dma_start_task(%t)
      aiex.control_packet {address = 126976 : ui32, data = array<i32: 0>, opcode = 0 : i32, stream_id = 0 : i32}
      aiex.dma_free_task(%t)
    }
  }
  aie.device(npu2_1col) @unpacketed {
    %shim = aie.tile(0, 0)
    %c2 = aie.tile(0, 2)
    aie.packet_flow(1) {
      aie.packet_source<%shim, DMA : 0>
      aie.packet_dest<%c2, DMA : 0>
    }
    aie.shim_dma_allocation @a(%shim, MM2S, 0, <pkt_type = 0, pkt_id = 1>) {plio = true}
    aie.flow(%shim, DMA : 1, %c2, DMA : 1)
    aie.shim_dma_allocation @ub(%shim, MM2S, 1)
    aie.runtime_sequence @seq(%x: memref<16xi32>) {
      %t = aiex.dma_configure_task_for @ub {
        aie.dma_bd(%x : memref<16xi32> offset = 0 len = 16)
        aie.end
      }
      aiex.dma_start_task(%t)
      aiex.dma_free_task(%t)
    }
  }
}

// -----

// The overlay reconfigures for @c while @b's transfer is in flight.

// expected-error @+1 {{failed to generate control overlay: no available shim MM2S channel in column 0}}
module {
  aie.device(npu2_1col) @configure_interleaved {
    %shim = aie.tile(0, 0)
    %c2 = aie.tile(0, 2)
    aie.packet_flow(1) {
      aie.packet_source<%shim, DMA : 0>
      aie.packet_dest<%c2, DMA : 0>
    }
    aie.shim_dma_allocation @a(%shim, MM2S, 0, <pkt_type = 0, pkt_id = 1>) {plio = true}
    aie.flow(%shim, DMA : 1, %c2, DMA : 1)
    aie.shim_dma_allocation @b(%shim, MM2S, 1)
    aie.runtime_sequence @seq(%x: memref<16xi32>) {
      aiex.npu.dma_memcpy_nd(%x[0, 0, 0, 0][1, 1, 1, 16][0, 0, 0, 1]) {id = 0 : i64, metadata = @b} : memref<16xi32>
      aiex.configure @c {
        aiex.run @s(%x) : (memref<16xi32>)
      }
    }
  }
  aie.device(npu2_1col) @c {
    %shim = aie.tile(0, 0)
    %c2 = aie.tile(0, 2)
    aie.runtime_sequence @s(%y: memref<16xi32>) {
    }
  }
}

// -----

// The control packet targets column 2, where @b's transfer is in flight.

// expected-error @+1 {{failed to generate control overlay: no available shim MM2S channel in column 2}}
module {
  aie.device(npu2) @other_column {
    %s0 = aie.tile(0, 0)
    %shim = aie.tile(2, 0)
    %c2 = aie.tile(2, 2)
    aie.packet_flow(1) {
      aie.packet_source<%shim, DMA : 0>
      aie.packet_dest<%c2, DMA : 0>
    }
    aie.shim_dma_allocation @a(%shim, MM2S, 0, <pkt_type = 0, pkt_id = 1>) {plio = true}
    aie.flow(%shim, DMA : 1, %c2, DMA : 1)
    aie.shim_dma_allocation @b(%shim, MM2S, 1)
    aie.runtime_sequence @seq(%x: memref<16xi32>) {
      %t = aiex.dma_configure_task_for @b {
        aie.dma_bd(%x : memref<16xi32> offset = 0 len = 16)
        aie.end
      }
      aiex.dma_start_task(%t)
      aiex.control_packet {address = 67235840 : ui32, data = array<i32: 0>, opcode = 0 : i32, stream_id = 0 : i32}
      aiex.dma_free_task(%t)
    }
  }
}

// -----

// The packet-switched route end keeps its own device's flow on channel 1
// circuit switched.

// expected-error @+1 {{failed to generate control overlay: no available shim MM2S channel in column 0}}
module {
  aie.device(npu2_1col) @packet_end_and_flow {
    %shim = aie.tile(0, 0)
    %c2 = aie.tile(0, 2)
    %c3 = aie.tile(0, 3)
    aie.packet_flow(1) {
      aie.packet_source<%shim, DMA : 0>
      aie.packet_dest<%c2, DMA : 0>
    }
    aie.shim_dma_allocation @a(%shim, MM2S, 0, <pkt_type = 0, pkt_id = 1>) {plio = true}
    aie.flow(%shim, DMA : 1, %c3, DMA : 0)
    aie.shim_dma_allocation @b(%shim, MM2S, 1)
    aie.route_endpoint @in__prod__dma(%shim) DMA {channelIndex = 1 : i32, fifoName = "in"}
    aie.objectfifo.pool @in__cons__pool(%c2) {depth = 2 : i32, fifoName = "in"} : memref<16xi32> {
      aie.objectfifo.segment @s0 {offset = 0 : i32, size = 16 : i32}
    }
    aie.objectfifo.dma_endpoint @in__cons__dma(%c2) fills @in__cons__pool {fifoName = "in"}
    aie.route from @in__prod__dma to [@in__cons__dma] {packet = #aie.packet_info<>}
  }
}

// -----

// A runtime task starts @b's channel, so its packet-switched allocation is not
// shared.

// expected-error @+1 {{failed to generate control overlay: no available shim MM2S channel in column 0}}
module {
  aie.device(npu2_1col) @packet_alloc_driven {
    %shim = aie.tile(0, 0)
    %c2 = aie.tile(0, 2)
    aie.packet_flow(1) {
      aie.packet_source<%shim, DMA : 0>
      aie.packet_dest<%c2, DMA : 0>
    }
    aie.shim_dma_allocation @a(%shim, MM2S, 0, <pkt_type = 0, pkt_id = 1>) {plio = true}
    aie.packet_flow(2) {
      aie.packet_source<%shim, DMA : 1>
      aie.packet_dest<%c2, DMA : 1>
    }
    aie.shim_dma_allocation @b(%shim, MM2S, 1, <pkt_type = 0, pkt_id = 2>)
    aie.runtime_sequence @seq(%x: memref<16xi32>) {
      %t = aiex.dma_configure_task(%shim, MM2S, 1) {
        aie.dma_bd(%x : memref<16xi32> offset = 0 len = 16)
        aie.end
      }
      aiex.dma_start_task(%t)
      aiex.dma_free_task(%t)
    }
  }
}

// -----

module {
  aie.device(npu2_1col) @exhausted {
    %shim = aie.tile(0, 0)
    %c2 = aie.tile(0, 2)
    %c3 = aie.tile(0, 3)
    %c4 = aie.tile(0, 4)
    // expected-error @+1 {{shares the control overlay's shim channel, but no packet id is left}}
    aie.flow(%shim, DMA : 0, %c2, DMA : 0)
    aie.flow(%shim, DMA : 1, %c2, DMA : 1)
    aie.flow(%shim, DMA : 1, %c3, DMA : 1)
    aie.shim_dma_allocation @a(%shim, MM2S, 0)
    aie.shim_dma_allocation @b(%shim, MM2S, 1)
    aie.packet_flow(0) { aie.packet_source<%c3, Core : 0> aie.packet_dest<%c4, Core : 0> }
    aie.packet_flow(1) { aie.packet_source<%c3, Core : 0> aie.packet_dest<%c4, Core : 0> }
    aie.packet_flow(2) { aie.packet_source<%c3, Core : 0> aie.packet_dest<%c4, Core : 0> }
    aie.packet_flow(3) { aie.packet_source<%c3, Core : 0> aie.packet_dest<%c4, Core : 0> }
    aie.packet_flow(4) { aie.packet_source<%c3, Core : 0> aie.packet_dest<%c4, Core : 0> }
    aie.packet_flow(5) { aie.packet_source<%c3, Core : 0> aie.packet_dest<%c4, Core : 0> }
    aie.packet_flow(6) { aie.packet_source<%c3, Core : 0> aie.packet_dest<%c4, Core : 0> }
    aie.packet_flow(7) { aie.packet_source<%c3, Core : 0> aie.packet_dest<%c4, Core : 0> }
    aie.packet_flow(8) { aie.packet_source<%c3, Core : 0> aie.packet_dest<%c4, Core : 0> }
    aie.packet_flow(9) { aie.packet_source<%c3, Core : 0> aie.packet_dest<%c4, Core : 0> }
    aie.packet_flow(10) { aie.packet_source<%c3, Core : 0> aie.packet_dest<%c4, Core : 0> }
    aie.packet_flow(11) { aie.packet_source<%c3, Core : 0> aie.packet_dest<%c4, Core : 0> }
    aie.packet_flow(12) { aie.packet_source<%c3, Core : 0> aie.packet_dest<%c4, Core : 0> }
    aie.packet_flow(13) { aie.packet_source<%c3, Core : 0> aie.packet_dest<%c4, Core : 0> }
    aie.packet_flow(14) { aie.packet_source<%c3, Core : 0> aie.packet_dest<%c4, Core : 0> }
    aie.packet_flow(15) { aie.packet_source<%c3, Core : 0> aie.packet_dest<%c4, Core : 0> }
    aie.packet_flow(16) { aie.packet_source<%c3, Core : 0> aie.packet_dest<%c4, Core : 0> }
    aie.packet_flow(17) { aie.packet_source<%c3, Core : 0> aie.packet_dest<%c4, Core : 0> }
    aie.packet_flow(18) { aie.packet_source<%c3, Core : 0> aie.packet_dest<%c4, Core : 0> }
    aie.packet_flow(19) { aie.packet_source<%c3, Core : 0> aie.packet_dest<%c4, Core : 0> }
    aie.packet_flow(20) { aie.packet_source<%c3, Core : 0> aie.packet_dest<%c4, Core : 0> }
    aie.packet_flow(21) { aie.packet_source<%c3, Core : 0> aie.packet_dest<%c4, Core : 0> }
    aie.packet_flow(22) { aie.packet_source<%c3, Core : 0> aie.packet_dest<%c4, Core : 0> }
    aie.packet_flow(23) { aie.packet_source<%c3, Core : 0> aie.packet_dest<%c4, Core : 0> }
    aie.packet_flow(24) { aie.packet_source<%c3, Core : 0> aie.packet_dest<%c4, Core : 0> }
    aie.packet_flow(25) { aie.packet_source<%c3, Core : 0> aie.packet_dest<%c4, Core : 0> }
    aie.packet_flow(26) { aie.packet_source<%c3, Core : 0> aie.packet_dest<%c4, Core : 0> }
    aie.packet_flow(27) { aie.packet_source<%c3, Core : 0> aie.packet_dest<%c4, Core : 0> }
    aie.packet_flow(28) { aie.packet_source<%c3, Core : 0> aie.packet_dest<%c4, Core : 0> }
    aie.packet_flow(29) { aie.packet_source<%c3, Core : 0> aie.packet_dest<%c4, Core : 0> }
    aie.packet_flow(30) { aie.packet_source<%c3, Core : 0> aie.packet_dest<%c4, Core : 0> }
    aie.packet_flow(31) { aie.packet_source<%c3, Core : 0> aie.packet_dest<%c4, Core : 0> }
    aie.runtime_sequence @seq(%x: memref<16xi32>) {
      %a = aiex.dma_configure_task_for @a {
        aie.dma_bd(%x : memref<16xi32> offset = 0 len = 16)
        aie.end
      }
      aiex.dma_start_task(%a)
      aiex.dma_free_task(%a)
      %b = aiex.dma_configure_task_for @b {
        aie.dma_bd(%x : memref<16xi32> offset = 0 len = 16)
        aie.end
      }
      aiex.dma_start_task(%b)
      aiex.dma_free_task(%b)
    }
  }
}
